#!/usr/bin/env python3
"""Step 2: Causal Rank-1 ROME MLP Editing (Hop-1 AND Hop-2) on M4@300K vs M4@12K.

Implements exact closed-form Rank-1 ROME updates on GPT-2 `Conv1D` MLP `c_proj.weight`
(shape [3072, 768], output = h_act @ W + b) with float64 Cholesky covariance
precomputed over 10,000 1-hop id_atomic facts (ZERO 2-hop info in primary edits).

Suites run on BOTH M4@300K (grokked) and M4@12K (memorized control), N=50 edits each:
  - Suite A (Hop-1 edit: (h, r1, b) -> (h, r1, b')):
      * A1_ce_L4: Standard CE-only Rank-1 ROME at MLP_4 (peak Hop-1 DLA layer).
      * A1_ce_L0: Standard CE-only Rank-1 ROME at MLP_0 (earliest Hop-1 layer).
      * A2_proto1hop_L4: 1-Hop Entity-Prototype Rank-1 ROME at MLP_4 (ZERO 2-hop info;
        replaces h_L4(h, r1) with mean 1-hop residual of entity b' at MLP_4, aligning
        BOTH the unembedding readout AND the off-unembedding component of the latent bridge representation).
      Evaluates 1-hop efficacy, 2-hop causal propagation on shared id_atomic second hops
      (split train_inferred vs unseen_2hop), Bonus OOD second hops (b', r2_ood, t'_ood),
      and full specificity (200 unrelated 1-hop, 200 unrelated 2-hop, sibling (h, r1'), (h', r1))
      including exact per-example prediction flip, right->wrong, and wrong->right rates.
  - Suite B (Hop-2 edit: (b, r2, t) -> (b, r2, t')):
      * B1_pure1hop_L7_ce: Primary pure 1-hop minimal-norm CE Rank-1 ROME at MLP_7.
      * B1_pure1hop_L7_margin: Primary pure 1-hop fixed-margin (28.0) Rank-1 ROME at MLP_7.
      * B1_pure1hop_L6_L7_band: Primary pure 1-hop 2-layer band [MLP_6, MLP_7] (each margin 22.0).
      * B1_pure1hop_L6_L7_natband: Fair scale-matched 2-layer band [MLP_6, MLP_7]
        (each layer target_margin = 0.8 * natural_1hop_top1_top2_margin).
      * B2_secondary_train2hop_L7_{ce,margin,natmargin}: Secondary diagnostic editing with
        ONE train_inferred 2-hop key (src in train_inferred, held out from the remaining
        eval paths) at pos 2 (CE, M=25.0, or 1.0 * natural_1hop_top1_top2_margin).
      * B2_secondary_unseen2hop_L7_{margin,natmargin}: Secondary diagnostic editing with
        ONE genuinely unseen 2-hop key (src not in train.json AND held out from the remaining
        eval paths) at pos 2 (M=25.0 or 1.0 * natural_1hop_top1_top2_margin).
      Records exact key cosine cos(k_1hop, k_2hop), within-bridge cos(k_2hop_0, k_2hop_i),
      exact ROME transfer gain (k_2hop^T C^{-1} k_1hop)/(k_1hop^T C^{-1} k_1hop),
      same-r2/diff-b 2-hop bleed control, and per-example collateral flip rates.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rerun.mlp_kg_localize import (
    build_vocab_lookup,
    encode_1hop,
    encode_2hop,
    load_dataset_structures,
    parse_angle_parts,
    trace_forward,
)


def verify_conv1d_rome_algebra(model: GPT2LMHeadModel) -> float:
    """Assert GPT2MLP c_proj is Conv1D(3072, 768) and rank-1 ROME satisfies exact identity."""
    with torch.no_grad():
        c_proj = model.transformer.h[4].mlp.c_proj
        W0 = c_proj.weight.data.clone()
        b0 = c_proj.bias.data.clone()
        assert tuple(W0.shape) == (3072, 768), f"Unexpected c_proj shape: {W0.shape}"
        gen = torch.Generator().manual_seed(42)
        k = torch.randn(3072, generator=gen)
        k = k / k.norm() * 10.0  # match real h_act L2 norm (~10)
        dv = torch.randn(768, generator=gen)
        # Positive definite C^{-1} k
        Cinv_k = (torch.rand(3072, generator=gen) + 0.5) * k
        denom = torch.dot(k, Cinv_k)
        dW = torch.outer(Cinv_k, dv) / denom
        y_before = k @ W0 + b0
        y_after = k @ (W0 + dW) + b0
        err = float((y_after - (y_before + dv)).abs().max().item())
        assert err < 1e-5, f"Conv1D rank-1 algebra check failed: max_err={err}"
        return err


@torch.no_grad()
def precompute_covariance_cholesky(
    model: GPT2LMHeadModel,
    input_ids: torch.Tensor,
    pos: int,
    layers: List[int],
    alpha: float = 0.05,
    batch_size: int = 1000,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, float]]:
    """Compute C_l = (1/N) K^T K + lambda I in float64 and return Cholesky factors."""
    N = input_ids.shape[0]
    C_raw = {l: torch.zeros((3072, 3072), dtype=torch.float64) for l in layers}
    for s in range(0, N, batch_size):
        tr = trace_forward(model, input_ids[s : s + batch_size], record_h_act=True)
        for l in layers:
            K = tr["h_acts"][l][:, pos, :].to(torch.float64)
            C_raw[l] += K.T @ K

    chols: Dict[int, torch.Tensor] = {}
    lambdas: Dict[int, float] = {}
    eye = torch.eye(3072, dtype=torch.float64)
    for l in layers:
        C_l = C_raw[l] / float(N)
        lam = float(alpha * (torch.trace(C_l).item() / 3072.0))
        chols[l] = torch.linalg.cholesky(C_l + lam * eye)
        lambdas[l] = lam
    return chols, lambdas


def apply_rank1_update(
    model: GPT2LMHeadModel,
    layer_idx: int,
    k_vec: torch.Tensor,
    dv_vec: torch.Tensor,
    chol: torch.Tensor,
) -> torch.Tensor:
    """Apply exact rank-1 ROME update to block[layer_idx].mlp.c_proj.weight and return backup."""
    W = model.transformer.h[layer_idx].mlp.c_proj.weight.data
    backup = W.clone()
    k64 = k_vec.to(torch.float64)
    dv64 = dv_vec.to(torch.float64)
    cinv_k = torch.cholesky_solve(k64.unsqueeze(1), chol).squeeze(1)
    denom = torch.dot(k64, cinv_k)
    dW = (torch.outer(cinv_k, dv64) / denom).to(torch.float32)
    W.add_(dW)
    return backup


def restore_weights(model: GPT2LMHeadModel, backups: Dict[int, torch.Tensor]) -> None:
    for l_idx, W_orig in backups.items():
        W = model.transformer.h[l_idx].mlp.c_proj.weight.data
        W.copy_(W_orig)
        assert torch.equal(W, W_orig), f"Weight restoration mismatch at layer {l_idx}"


def optimize_dv_ce(
    model: GPT2LMHeadModel,
    input_ids: torch.Tensor,
    pos: int,
    layer_idx: int,
    target_id: int,
    p_threshold: float = 0.99,
    target_margin: Optional[float] = None,
    lr: float = 0.05,
    wd: float = 1e-3,
    max_steps: int = 120,
    max_norm: float = 40.0,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Optimize minimal residual delta dv at output of MLP_{layer_idx} at `pos`."""
    tr = model.transformer
    n_layer = len(tr.h)
    W_U = model.lm_head.weight

    with torch.no_grad():
        B, T = input_ids.shape
        pos_ids = torch.arange(T, dtype=torch.long).unsqueeze(0)
        h = tr.wte(input_ids) + tr.wpe(pos_ids)
        for l in range(layer_idx):
            blk = tr.h[l]
            h = h + blk.attn(blk.ln_1(h))[0]
            h = h + blk.mlp(blk.ln_2(h))
        blk = tr.h[layer_idx]
        h_after_attn = h + blk.attn(blk.ln_1(h))[0]
        h_act = blk.mlp.act(blk.mlp.c_fc(blk.ln_2(h_after_attn)))
        mlp_clean = blk.mlp.c_proj(h_act)
        k_star = h_act[0, pos, :].detach().clone()

    dv = torch.zeros(768, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([dv], lr=lr)
    tgt_t = torch.tensor([target_id], dtype=torch.long)

    prob = 0.0
    margin_val = -1e9
    steps_used = 0

    for st in range(max_steps):
        steps_used = st + 1
        opt.zero_grad()
        if layer_idx == n_layer - 1:
            # Fast path for final layer (MLP_7): only ln_f + lm_head at `pos`!
            h_pos = h_after_attn[0, pos, :] + mlp_clean[0, pos, :] + dv
            logits = torch.matmul(tr.ln_f(h_pos), W_U.T)
        else:
            mlp_mod = mlp_clean.clone()
            mlp_mod[0, pos, :] = mlp_mod[0, pos, :] + dv
            h_cur = h_after_attn + mlp_mod
            for l in range(layer_idx + 1, n_layer):
                b_l = tr.h[l]
                h_cur = h_cur + b_l.attn(b_l.ln_1(h_cur))[0]
                h_cur = h_cur + b_l.mlp(b_l.ln_2(h_cur))
            logits = torch.matmul(tr.ln_f(h_cur)[0, pos, :], W_U.T)

        if target_margin is not None:
            logits_other = logits.clone()
            logits_other[target_id] = -1e9
            margin = logits[target_id] - logits_other.max()
            margin_val = float(margin.detach().item())
            prob = float(F.softmax(logits.detach(), dim=-1)[target_id].item())
            if margin_val >= target_margin:
                break
            loss = F.relu((target_margin + 1.0) - margin) + wd * dv.pow(2).sum()
        else:
            prob = float(F.softmax(logits.detach(), dim=-1)[target_id].item())
            if prob >= p_threshold and st >= 2:
                break
            loss = F.cross_entropy(logits.unsqueeze(0), tgt_t) + wd * dv.pow(2).sum()

        loss.backward()
        opt.step()
        with torch.no_grad():
            nrm = dv.norm()
            if nrm > max_norm:
                dv.mul_(max_norm / nrm)

    dv_out = dv.detach().clone()
    return k_star, dv_out, {
        "dv_norm": float(dv_out.norm().item()),
        "opt_prob": prob,
        "opt_steps": steps_used,
    }


@torch.no_grad()
def eval_logits_stats(
    logits: torch.Tensor,  # [N, V]
    target_new: torch.Tensor,  # [N]
    target_old: Optional[torch.Tensor] = None,  # [N]
) -> Dict[str, Any]:
    N = logits.shape[0]
    if N == 0:
        return {"n": 0}
    idx = torch.arange(N)
    preds = logits.argmax(dim=-1)
    probs = F.softmax(logits, dim=-1)

    z_new = logits[idx, target_new]
    ranks_new = (logits > z_new.unsqueeze(1)).sum(dim=1)
    acc_new = (preds == target_new).float()
    mrr_new = 1.0 / (ranks_new.float() + 1.0)
    p_new = probs[idx, target_new]

    out: Dict[str, Any] = {
        "n": int(N),
        "acc_new": acc_new.tolist(),
        "mrr_new": mrr_new.tolist(),
        "p_new": p_new.tolist(),
    }
    if target_old is not None:
        acc_old = (preds == target_old).float()
        z_old = logits[idx, target_old]
        ranks_old = (logits > z_old.unsqueeze(1)).sum(dim=1)
        mrr_old = 1.0 / (ranks_old.float() + 1.0)
        p_old = probs[idx, target_old]
        out["acc_old"] = acc_old.tolist()
        out["mrr_old"] = mrr_old.tolist()
        out["p_old"] = p_old.tolist()
    return out


def select_edit_benchmarks(
    ds: Dict[str, Any],
    model_300k: GPT2LMHeadModel,
    vocab: Dict[str, int],
    n_edits: int,
    seed: int,
) -> Dict[str, Any]:
    """Deterministically select Suite A (N=50), Suite B (N=50), and specificity sets using M4@300K."""
    rng = np.random.default_rng(seed)
    id_list = sorted(ds["id_atomic_set"])
    id_out = ds["id_out"]
    id_in = ds["id_in"]
    ood_out = ds["ood_out"]
    train_2hop_set = ds["train_2hop_set"]
    by_r: Dict[str, List[Tuple[str, str, str]]] = {}
    for h, r, t in id_list:
        by_r.setdefault(r, []).append((h, r, t))

    # 1. Suite A: 50 independent Hop-1 edits (h, r1, b) -> (h, r1, b')
    all_ents = sorted(id_out.keys())
    suite_a: List[Dict[str, Any]] = []
    used_a_edges = set()

    for idx in rng.permutation(len(id_list)).tolist():
        h, r1, b = id_list[idx]
        if (h, r1) in used_a_edges:
            continue
        r2_b = dict(id_out.get(b, []))
        if len(r2_b) < 2:
            continue
        # Search alternative b' with >= 2 shared id_atomic outgoing relations (t != t')
        cand_bps = rng.choice(all_ents, size=25, replace=False).tolist()
        chosen = None
        for b_alt in cand_bps:
            if b_alt == b or b_alt == h or len(id_in.get(b_alt, [])) < 3:
                continue
            r2_bp = dict(id_out.get(b_alt, []))
            shared = []
            for r2 in sorted(set(r2_b.keys()) & set(r2_bp.keys())):
                t_old = r2_b[r2]
                t_new = r2_bp[r2]
                if t_old != t_new:
                    is_tr = (h, r1, r2, t_old) in train_2hop_set
                    shared.append((r2, t_old, t_new, is_tr))
            if len(shared) < 2:
                continue
            # Check unedited M4@300K gets 1-hop (h, r1) -> b AND all shared (h, r1, r2) -> t_old right
            inp1 = torch.tensor([[vocab[f"<{h}>"], vocab[f"<{r1}>"]]], dtype=torch.long)
            inp2 = torch.tensor(
                [[vocab[f"<{h}>"], vocab[f"<{r1}>"], vocab[f"<{r2}>"]] for r2, _, _, _ in shared],
                dtype=torch.long,
            )
            with torch.no_grad():
                p1 = int(trace_forward(model_300k, inp1)["logits"][0, 1].argmax())
                p2 = trace_forward(model_300k, inp2)["logits"][:, 2].argmax(dim=-1).tolist()
            if p1 != vocab[f"<{b}>"]:
                continue
            if not all(p2[j] == vocab[f"<{shared[j][1]}>"] for j in range(len(shared))):
                continue

            # Collect any ood_atomic outgoing edges of b_alt for bonus OOD hop-2 test
            ood_h2 = []
            for r2_o, t_o_new in ood_out.get(b_alt, []):
                # Verify (b, r2_o) doesn't already map to t_o_new
                t_o_old = ds["atomic_dict"].get((b, r2_o), None)
                if t_o_old != t_o_new:
                    ood_h2.append((r2_o, t_o_old, t_o_new))

            sib_h = [(h, r, t) for r, t in id_out[h] if r != r1][:10]
            sib_r = [(u, r, t) for u, r, t in by_r[r1] if u != h][:10]
            proto_edges = [(u, r, b_alt) for u, r in id_in[b_alt][:10]]

            chosen = {
                "h": h,
                "r1": r1,
                "b_old": b,
                "b_new": b_alt,
                "shared_id_r2": shared,  # list of (r2, t_old, t_new, is_train_inferred)
                "ood_r2": ood_h2,  # list of (r2_ood, t_old_or_None, t_new_ood)
                "sib_h": sib_h,
                "sib_r": sib_r,
                "proto_edges": proto_edges,
            }
            break

        if chosen is not None:
            suite_a.append(chosen)
            used_a_edges.add((h, r1))
            if len(suite_a) >= n_edits:
                break

    assert len(suite_a) == n_edits, f"Only found {len(suite_a)} Suite A edits"

    # 2. Suite B: 50 independent Hop-2 edits (b, r2, t) -> (b, r2, t')
    suite_b: List[Dict[str, Any]] = []
    used_b_edges = set()
    for idx in rng.permutation(len(id_list)).tolist():
        b, r2, t_old = id_list[idx]
        if (b, r2) in used_b_edges:
            continue
        inc = id_in.get(b, [])
        if len(inc) < 10:
            continue
        # Cap incoming paths at 20 (keeping a mix of train_inferred and unseen)
        inc_labeled = [(h, r1, (h, r1, r2, t_old) in train_2hop_set) for h, r1 in inc]
        tr_inc = [x for x in inc_labeled if x[2]]
        un_inc = [x for x in inc_labeled if not x[2]]
        if len(tr_inc) < 2 or len(un_inc) < 2:
            continue
        # Verify unedited M4@300K gets 1-hop (b, r2) -> t_old right
        inp1 = torch.tensor([[vocab[f"<{b}>"], vocab[f"<{r2}>"]]], dtype=torch.long)
        with torch.no_grad():
            if int(trace_forward(model_300k, inp1)["logits"][0, 1].argmax()) != vocab[f"<{t_old}>"]:
                continue

        # Order incoming paths: first element is held-out source for secondary diagnostic (choose an unseen path if available, or train? Use index 0 from tr_inc so others contain both train & unseen!)
        selected_inc = (tr_inc[:10] + un_inc[:10])[:20]
        t_new = f"e_{int(rng.integers(2000))}"
        while t_new in (t_old, b):
            t_new = f"e_{int(rng.integers(2000))}"

        sib_b = [(b, r, tt) for r, tt in id_out[b] if r != r2][:10]
        sib_r2 = [(u, r, tt) for u, r, tt in by_r[r2] if u != b][:10]
        suite_b.append(
            {
                "b": b,
                "r2": r2,
                "t_old": t_old,
                "t_new": t_new,
                "incoming": selected_inc,  # list of (h, r1, is_train_inferred)
                "sib_b": sib_b,
                "sib_r2": sib_r2,
            }
        )
        used_b_edges.add((b, r2))
        if len(suite_b) >= n_edits:
            break

    assert len(suite_b) == n_edits, f"Only found {len(suite_b)} Suite B edits"

    # 3. Fixed unrelated specificity probes (200 1-hop + 200 2-hop test_iid),
    #    sampled AFTER Suite A & Suite B and strictly excluding ANY edited edge.
    all_edited_edges = used_a_edges | used_b_edges
    clean_1h_pool = [e for e in id_list if (e[0], e[1]) not in all_edited_edges]
    unrel_1h = [clean_1h_pool[i] for i in rng.choice(len(clean_1h_pool), size=200, replace=False).tolist()]

    clean_2h_pool: List[Tuple[str, str, str, str, str]] = []
    for iid_it in ds["by_type"]["test_inferred_iid"]:
        h, r1, r2, t, _ = parse_angle_parts(iid_it["target_text"])
        b_mid = ds["atomic_dict"][(h, r1)]
        if (h, r1) not in all_edited_edges and (b_mid, r2) not in all_edited_edges:
            clean_2h_pool.append((h, r1, r2, b_mid, t))
    unrel_2h = [clean_2h_pool[i] for i in rng.choice(len(clean_2h_pool), size=200, replace=False).tolist()]

    # Covariance pools: 10,000 1-hop id_atomic + 5,000 2-hop train_inferred (for secondary B2 only)
    cov_1hop = [id_list[i] for i in rng.choice(len(id_list), size=10000, replace=False).tolist()]
    tr2_list = sorted(train_2hop_set)
    cov_2hop = [tr2_list[i] for i in rng.choice(len(tr2_list), size=5000, replace=False).tolist()]

    # Attach strict same-r2, diff-b 2-hop bleed controls (15 train_inferred paths/edit = 750 total),
    # strictly excluding both (b, r2) as hop-2 AND (b, r2) as hop-1.
    rng_ctrl = np.random.default_rng(seed + 12345)
    tr2_by_r2: Dict[str, List[Tuple[str, str, str, str, str]]] = {}
    for h, r1, r2, t in tr2_list:
        b_mid = ds["atomic_dict"][(h, r1)]
        tr2_by_r2.setdefault(r2, []).append((h, r1, r2, b_mid, t))
    for item in suite_b:
        b, r2, t_new = item["b"], item["r2"], item["t_new"]
        cands = [
            p
            for p in tr2_by_r2.get(r2, [])
            if p[3] != b and p[4] != t_new and (p[0], p[1]) != (b, r2)
        ]
        n_pick = min(15, len(cands))
        pick_idx = rng_ctrl.choice(len(cands), size=n_pick, replace=False).tolist()
        item["same_r2_diff_b_2hop"] = [cands[i] for i in pick_idx]

    # Hard anti-contamination assertions across ALL specificity & bleed controls
    assert len(unrel_1h) == 200, f"Expected 200 unrel_1h controls, got {len(unrel_1h)}"
    assert len(unrel_2h) == 200, f"Expected 200 unrel_2h controls, got {len(unrel_2h)}"
    assert all((h, r) not in all_edited_edges for h, r, _ in unrel_1h), (
        "Contamination detected: unrel_1h touches an edited edge!"
    )
    assert all(
        (h, r1) not in all_edited_edges and (b_mid, r2) not in all_edited_edges
        for h, r1, r2, b_mid, _ in unrel_2h
    ), "Contamination detected: unrel_2h touches an edited edge!"
    for it in suite_a:
        edited_a = (it["h"], it["r1"])
        assert all((u, r) != edited_a for u, r, _ in it["sib_h"]), "sib_h touches edited Suite A edge!"
        assert all((u, r) != edited_a for u, r, _ in it["sib_r"]), "sib_r1 touches edited Suite A edge!"
    for it in suite_b:
        edited_b = (it["b"], it["r2"])
        assert all((u, r) != edited_b for u, r, _ in it["sib_b"]), "sib_b touches edited Suite B edge!"
        assert all((u, r) != edited_b for u, r, _ in it["sib_r2"]), "sib_r2 touches edited Suite B edge!"
        assert all(
            (p[0], p[1]) != edited_b and (p[3], p[2]) != edited_b
            for p in it["same_r2_diff_b_2hop"]
        ), "same_r2_diff_b_2hop touches edited Suite B edge!"

    return {
        "unrel_1h": unrel_1h,
        "unrel_2h": unrel_2h,
        "suite_a": suite_a,
        "suite_b": suite_b,
        "cov_1hop": cov_1hop,
        "cov_2hop": cov_2hop,
    }


def _agg(vals: List[float]) -> Optional[float]:
    return round(float(np.mean(vals)), 6) if vals else None


class CollateralTracker:
    """Tracks exact per-example and per-edit prediction flips, right->wrong breakage, and wrong->right flips."""

    def __init__(self) -> None:
        self.n_total = 0
        self.n_pre_right = 0
        self.n_post_right = 0
        self.n_pred_flip = 0
        self.n_right_to_wrong = 0
        self.n_wrong_to_right = 0
        self.per_edit_right_to_wrong: List[int] = []
        self.per_edit_pred_flip: List[int] = []
        self.per_edit_wrong_to_right: List[int] = []

    def update(self, pre_preds: torch.Tensor, post_preds: torch.Tensor, targets: torch.Tensor) -> None:
        pre_ok = pre_preds == targets
        post_ok = post_preds == targets
        n_flip = int((post_preds != pre_preds).sum().item())
        n_r2w = int((pre_ok & ~post_ok).sum().item())
        n_w2r = int((~pre_ok & post_ok).sum().item())
        self.n_total += int(targets.numel())
        self.n_pre_right += int(pre_ok.sum().item())
        self.n_post_right += int(post_ok.sum().item())
        self.n_pred_flip += n_flip
        self.n_right_to_wrong += n_r2w
        self.n_wrong_to_right += n_w2r
        self.per_edit_right_to_wrong.append(n_r2w)
        self.per_edit_pred_flip.append(n_flip)
        self.per_edit_wrong_to_right.append(n_w2r)

    def summary(self) -> Dict[str, Any]:
        n_pre_wrong = self.n_total - self.n_pre_right
        return {
            "n_evals": self.n_total,
            "n_edits": len(self.per_edit_right_to_wrong),
            "pre_acc": round(self.n_pre_right / self.n_total, 6) if self.n_total else None,
            "post_acc": round(self.n_post_right / self.n_total, 6) if self.n_total else None,
            "pred_flip_rate": round(self.n_pred_flip / self.n_total, 6) if self.n_total else None,
            "right_to_wrong_rate": round(self.n_right_to_wrong / self.n_pre_right, 6) if self.n_pre_right else 0.0,
            "wrong_to_right_rate": round(self.n_wrong_to_right / n_pre_wrong, 6) if n_pre_wrong else 0.0,
            "right_to_wrong_count": self.n_right_to_wrong,
            "pre_right_count": self.n_pre_right,
            "wrong_to_right_count": self.n_wrong_to_right,
            "pre_wrong_count": n_pre_wrong,
            "max_r2w_single_edit": max(self.per_edit_right_to_wrong) if self.per_edit_right_to_wrong else 0,
            "n_edits_with_any_r2w": sum(1 for x in self.per_edit_right_to_wrong if x > 0),
            "per_edit_r2w": list(self.per_edit_right_to_wrong),
            "per_edit_flip": list(self.per_edit_pred_flip),
            "per_edit_w2r": list(self.per_edit_wrong_to_right),
        }


def run_suite_a_for_method(
    model: GPT2LMHeadModel,
    vocab: Dict[str, int],
    suite_a: List[Dict[str, Any]],
    inp_u1: torch.Tensor,
    tgt_u1: torch.Tensor,
    pre_preds_u1: torch.Tensor,
    inp_u2: torch.Tensor,
    tgt_u2: torch.Tensor,
    pre_preds_u2: torch.Tensor,
    chols_1hop: Dict[int, torch.Tensor],
    method_name: str,
    layer_idx: int,
    mode: str,  # "ce" | "proto1hop"
) -> Dict[str, Any]:
    """Run N=50 Suite A Hop-1 edits for a single method & layer."""
    t0 = time.time()
    n_u1 = inp_u1.shape[0]
    n_u2 = inp_u2.shape[0]

    # Collect per-path metrics before & after
    eff1_acc, eff1_prob = [], []
    dv_norms, cos_with_wu = [], []

    buckets = {
        "all_id": {"pre_acc_old": [], "pre_acc_new": [], "pre_mrr_new": [], "pre_p_new": [],
                   "post_acc_old": [], "post_acc_new": [], "post_mrr_new": [], "post_p_new": []},
        "train_inferred": {"pre_acc_old": [], "pre_acc_new": [], "pre_mrr_new": [], "pre_p_new": [],
                           "post_acc_old": [], "post_acc_new": [], "post_mrr_new": [], "post_p_new": []},
        "unseen_2hop": {"pre_acc_old": [], "pre_acc_new": [], "pre_mrr_new": [], "pre_p_new": [],
                        "post_acc_old": [], "post_acc_new": [], "post_mrr_new": [], "post_p_new": []},
        "ood_second_hop": {"pre_acc_new": [], "pre_mrr_new": [], "pre_p_new": [],
                           "post_acc_new": [], "post_mrr_new": [], "post_p_new": []},
    }
    spec_u1, spec_u2, spec_sib_h, spec_sib_r = [], [], [], []
    pre_sib_h, pre_sib_r = [], []
    per_edit_all_id_acc_new: List[float] = []
    ct_u1 = CollateralTracker()
    ct_u2 = CollateralTracker()
    ct_sib_h = CollateralTracker()
    ct_sib_r = CollateralTracker()

    for item in suite_a:
        h, r1, b_old, b_new = item["h"], item["r1"], item["b_old"], item["b_new"]
        b_old_id, b_new_id = vocab[f"<{b_old}>"], vocab[f"<{b_new}>"]
        inp1 = torch.tensor([[vocab[f"<{h}>"], vocab[f"<{r1}>"]]], dtype=torch.long)

        shared = item["shared_id_r2"]
        ood_r2 = item["ood_r2"]

        inp_sh_2h = torch.tensor(
            [[vocab[f"<{h}>"], vocab[f"<{r1}>"], vocab[f"<{r2}>"]] for r2, _, _, _ in shared],
            dtype=torch.long,
        )
        t_old_ids = torch.tensor([vocab[f"<{t_o}>"] for _, t_o, _, _ in shared], dtype=torch.long)
        t_new_ids = torch.tensor([vocab[f"<{t_n}>"] for _, _, t_n, _ in shared], dtype=torch.long)
        is_tr_flags = [flag for _, _, _, flag in shared]

        if ood_r2:
            inp_ood_2h = torch.tensor(
                [[vocab[f"<{h}>"], vocab[f"<{r1}>"], vocab[f"<{r2}>"]] for r2, _, _ in ood_r2],
                dtype=torch.long,
            )
            t_ood_new_ids = torch.tensor([vocab[f"<{t_n}>"] for _, _, t_n in ood_r2], dtype=torch.long)
        else:
            inp_ood_2h = None
            t_ood_new_ids = None

        inp_sib_h, tgt_sib_h = encode_1hop(item["sib_h"], vocab)
        inp_sib_r, tgt_sib_r = encode_1hop(item["sib_r"], vocab)

        # Pre-edit evaluation on shared 2-hop, ood 2-hop, and siblings
        with torch.no_grad():
            lg_pre_sh = trace_forward(model, inp_sh_2h)["logits"][:, 2, :]
            st_pre_sh = eval_logits_stats(lg_pre_sh, t_new_ids, t_old_ids)
            for j in range(len(shared)):
                for bname in ("all_id", "train_inferred" if is_tr_flags[j] else "unseen_2hop"):
                    buckets[bname]["pre_acc_old"].append(st_pre_sh["acc_old"][j])
                    buckets[bname]["pre_acc_new"].append(st_pre_sh["acc_new"][j])
                    buckets[bname]["pre_mrr_new"].append(st_pre_sh["mrr_new"][j])
                    buckets[bname]["pre_p_new"].append(st_pre_sh["p_new"][j])

            if inp_ood_2h is not None:
                lg_pre_ood = trace_forward(model, inp_ood_2h)["logits"][:, 2, :]
                st_pre_ood = eval_logits_stats(lg_pre_ood, t_ood_new_ids)
                buckets["ood_second_hop"]["pre_acc_new"].extend(st_pre_ood["acc_new"])
                buckets["ood_second_hop"]["pre_mrr_new"].extend(st_pre_ood["mrr_new"])
                buckets["ood_second_hop"]["pre_p_new"].extend(st_pre_ood["p_new"])

            pre_preds_sib_h = trace_forward(model, inp_sib_h)["logits"][:, 1].argmax(-1)
            pre_preds_sib_r = trace_forward(model, inp_sib_r)["logits"][:, 1].argmax(-1)
            pre_sib_h.append(float((pre_preds_sib_h == tgt_sib_h).float().mean()))
            pre_sib_r.append(float((pre_preds_sib_r == tgt_sib_r).float().mean()))

        # Compute k_* and dv_* strictly from 1-hop prompts!
        if mode == "ce":
            k_star, dv, _ = optimize_dv_ce(
                model, inp1, pos=1, layer_idx=layer_idx, target_id=b_new_id,
                p_threshold=0.99, lr=0.05, wd=1e-3, max_steps=120,
            )
        elif mode == "proto1hop":
            with torch.no_grad():
                tr_orig = trace_forward(model, inp1, record_h_act=True, record_components=True)
                k_star = tr_orig["h_acts"][layer_idx][0, 1, :]
                h_orig = tr_orig["after_mlp"][layer_idx][0, 1, :]
                inp_proto, _ = encode_1hop(item["proto_edges"], vocab)
                h_proto = trace_forward(model, inp_proto, record_components=True)["after_mlp"][layer_idx][:, 1, :].mean(dim=0)
                dv = h_proto - h_orig
        else:
            raise ValueError(f"Unknown mode: {mode}")

        dv_norms.append(float(dv.norm().item()))
        wu_diff = model.lm_head.weight[b_new_id] - model.lm_head.weight[b_old_id]
        cos_with_wu.append(float(F.cosine_similarity(dv.unsqueeze(0), wu_diff.unsqueeze(0)).item()))

        # Apply exact rank-1 ROME update
        backups = {layer_idx: apply_rank1_update(model, layer_idx, k_star, dv, chols_1hop[layer_idx])}

        # Batched post-edit evaluation
        with torch.no_grad():
            # Batch 1-hop: [inp1, inp_u1, inp_sib_h, inp_sib_r]
            n_sh_1 = inp_sib_h.shape[0]
            n_sr_1 = inp_sib_r.shape[0]
            b1_all = torch.cat([inp1, inp_u1, inp_sib_h, inp_sib_r], dim=0)
            lg1_all = trace_forward(model, b1_all)["logits"][:, 1, :]
            lg_1h = lg1_all[0:1]
            lg_u1 = lg1_all[1 : 1 + n_u1]
            lg_sib_h = lg1_all[1 + n_u1 : 1 + n_u1 + n_sh_1]
            lg_sib_r = lg1_all[1 + n_u1 + n_sh_1 :]

            st_1h = eval_logits_stats(lg_1h, torch.tensor([b_new_id]))
            eff1_acc.append(st_1h["acc_new"][0])
            eff1_prob.append(st_1h["p_new"][0])
            post_preds_u1 = lg_u1.argmax(-1)
            post_preds_sib_h = lg_sib_h.argmax(-1)
            post_preds_sib_r = lg_sib_r.argmax(-1)
            spec_u1.append(float((post_preds_u1 == tgt_u1).float().mean()))
            spec_sib_h.append(float((post_preds_sib_h == tgt_sib_h).float().mean()))
            spec_sib_r.append(float((post_preds_sib_r == tgt_sib_r).float().mean()))
            ct_u1.update(pre_preds_u1, post_preds_u1, tgt_u1)
            ct_sib_h.update(pre_preds_sib_h, post_preds_sib_h, tgt_sib_h)
            ct_sib_r.update(pre_preds_sib_r, post_preds_sib_r, tgt_sib_r)

            # Batch 2-hop: [inp_u2, inp_sh_2h, (inp_ood_2h)]
            parts_2h = [inp_u2, inp_sh_2h]
            if inp_ood_2h is not None:
                parts_2h.append(inp_ood_2h)
            b2_all = torch.cat(parts_2h, dim=0)
            lg2_all = trace_forward(model, b2_all)["logits"][:, 2, :]

            lg_u2 = lg2_all[:n_u2]
            lg_post_sh = lg2_all[n_u2 : n_u2 + len(shared)]
            post_preds_u2 = lg_u2.argmax(-1)
            spec_u2.append(float((post_preds_u2 == tgt_u2).float().mean()))
            ct_u2.update(pre_preds_u2, post_preds_u2, tgt_u2)

            st_post_sh = eval_logits_stats(lg_post_sh, t_new_ids, t_old_ids)
            per_edit_all_id_acc_new.append(round(float(np.mean(st_post_sh["acc_new"])), 6))
            for j in range(len(shared)):
                for bname in ("all_id", "train_inferred" if is_tr_flags[j] else "unseen_2hop"):
                    buckets[bname]["post_acc_old"].append(st_post_sh["acc_old"][j])
                    buckets[bname]["post_acc_new"].append(st_post_sh["acc_new"][j])
                    buckets[bname]["post_mrr_new"].append(st_post_sh["mrr_new"][j])
                    buckets[bname]["post_p_new"].append(st_post_sh["p_new"][j])

            if inp_ood_2h is not None:
                lg_post_ood = lg2_all[n_u2 + len(shared) :]
                st_post_ood = eval_logits_stats(lg_post_ood, t_ood_new_ids)
                buckets["ood_second_hop"]["post_acc_new"].extend(st_post_ood["acc_new"])
                buckets["ood_second_hop"]["post_mrr_new"].extend(st_post_ood["mrr_new"])
                buckets["ood_second_hop"]["post_p_new"].extend(st_post_ood["p_new"])

        restore_weights(model, backups)

    def _summarize_bucket(b: Dict[str, List[float]], has_old: bool = True) -> Dict[str, Any]:
        n = len(b["post_acc_new"])
        res = {
            "n_paths": n,
            "pre_acc_new": _agg(b["pre_acc_new"]),
            "post_acc_new": _agg(b["post_acc_new"]),
            "pre_mrr_new": _agg(b["pre_mrr_new"]),
            "post_mrr_new": _agg(b["post_mrr_new"]),
            "pre_p_new": _agg(b["pre_p_new"]),
            "post_p_new": _agg(b["post_p_new"]),
        }
        if has_old:
            res["pre_acc_old"] = _agg(b["pre_acc_old"])
            res["post_acc_old"] = _agg(b["post_acc_old"])
        return res

    summary = {
        "method": method_name,
        "layer": layer_idx,
        "mode": mode,
        "n_edits": len(suite_a),
        "elapsed_sec": round(time.time() - t0, 2),
        "mean_dv_norm": _agg(dv_norms),
        "mean_cos_dv_wu_diff": _agg(cos_with_wu),
        "efficacy_1hop": {
            "top1_new": _agg(eff1_acc),
            "mean_p_new": _agg(eff1_prob),
        },
        "propagation_2hop": {
            "all_id": {
                **_summarize_bucket(buckets["all_id"], has_old=True),
                "per_edit_acc_new": per_edit_all_id_acc_new,
            },
            "train_inferred": _summarize_bucket(buckets["train_inferred"], has_old=True),
            "unseen_2hop": _summarize_bucket(buckets["unseen_2hop"], has_old=True),
            "ood_second_hop": _summarize_bucket(buckets["ood_second_hop"], has_old=False),
        },
        "specificity": {
            "unrelated_1hop_post": _agg(spec_u1),
            "unrelated_2hop_post": _agg(spec_u2),
            "sibling_h_pre": _agg(pre_sib_h),
            "sibling_h_post": _agg(spec_sib_h),
            "sibling_r1_pre": _agg(pre_sib_r),
            "sibling_r1_post": _agg(spec_sib_r),
            "per_example": {
                "unrelated_1hop": ct_u1.summary(),
                "unrelated_2hop": ct_u2.summary(),
                "sibling_h": ct_sib_h.summary(),
                "sibling_r1": ct_sib_r.summary(),
            },
        },
    }
    p = summary["propagation_2hop"]
    pe_u2 = summary["specificity"]["per_example"]["unrelated_2hop"]
    print(
        f"  [Suite A | {method_name:16s} | L{layer_idx}] ({summary['elapsed_sec']:.1f}s) "
        f"1h_eff={summary['efficacy_1hop']['top1_new']:.3f} | "
        f"2h_flip all={p['all_id']['post_acc_new']:.3f} (old={p['all_id']['post_acc_old']:.3f}) "
        f"[tr={p['train_inferred']['post_acc_new']:.3f}, uns={p['unseen_2hop']['post_acc_new']:.3f}, "
        f"ood={p['ood_second_hop']['post_acc_new']:.3f} (n={p['ood_second_hop']['n_paths']})] | "
        f"sp: u1={summary['specificity']['unrelated_1hop_post']:.4f} "
        f"u2={summary['specificity']['unrelated_2hop_post']:.4f} "
        f"(u2 flip={pe_u2['pred_flip_rate']:.4f}, r2w={pe_u2['right_to_wrong_rate']:.4f}) "
        f"sh={summary['specificity']['sibling_h_post']:.4f} sr={summary['specificity']['sibling_r1_post']:.4f}",
        flush=True,
    )
    return summary


def run_suite_b_for_method(
    model: GPT2LMHeadModel,
    vocab: Dict[str, int],
    suite_b: List[Dict[str, Any]],
    inp_u1: torch.Tensor,
    tgt_u1: torch.Tensor,
    pre_preds_u1: torch.Tensor,
    inp_u2: torch.Tensor,
    tgt_u2: torch.Tensor,
    pre_preds_u2: torch.Tensor,
    chols_1hop: Dict[int, torch.Tensor],
    chols_2hop: Dict[int, torch.Tensor],
    method_name: str,
    layers: List[int],
    mode: str,  # "pure1hop_ce" | "pure1hop_margin" | "pure1hop_band" | "secondary_2hop_ce" | "secondary_2hop_margin"
    target_margin: Optional[float] = None,
    src_split: Optional[str] = None,  # None | "train_inferred" | "unseen_2hop"
) -> Dict[str, Any]:
    """Run N=50 Suite B Hop-2 edits for a single method."""
    t0 = time.time()
    n_u1 = inp_u1.shape[0]
    n_u2 = inp_u2.shape[0]
    is_secondary = mode.startswith("secondary_2hop")

    eff_src_acc, eff_src_prob = [], []
    back_1h_acc, back_1h_prob = [], []
    dv_norms = []
    key_cos_1h_2h, key_cos_2h_2h, transfer_gains = [], [], []

    buckets = {
        "all_incoming": {"pre_acc_old": [], "pre_acc_new": [], "pre_mrr_new": [], "pre_p_new": [],
                         "post_acc_old": [], "post_acc_new": [], "post_mrr_new": [], "post_p_new": []},
        "train_inferred": {"pre_acc_old": [], "pre_acc_new": [], "pre_mrr_new": [], "pre_p_new": [],
                           "post_acc_old": [], "post_acc_new": [], "post_mrr_new": [], "post_p_new": []},
        "unseen_2hop": {"pre_acc_old": [], "pre_acc_new": [], "pre_mrr_new": [], "pre_p_new": [],
                        "post_acc_old": [], "post_acc_new": [], "post_mrr_new": [], "post_p_new": []},
    }
    spec_u1, spec_u2, spec_sib_b, spec_sib_r2 = [], [], [], []
    pre_sib_b, pre_sib_r2 = [], []
    pre_ctrl_r2, post_ctrl_r2, bleed_ctrl_r2 = [], [], []
    per_edit_all_inc_acc_new: List[float] = []

    ct_u1 = CollateralTracker()
    ct_u2 = CollateralTracker()
    ct_sib_b = CollateralTracker()
    ct_sib_r2 = CollateralTracker()
    ct_ctrl_r2 = CollateralTracker()

    for item in suite_b:
        b, r2, t_old, t_new = item["b"], item["r2"], item["t_old"], item["t_new"]
        t_old_id, t_new_id = vocab[f"<{t_old}>"], vocab[f"<{t_new}>"]
        inp1 = torch.tensor([[vocab[f"<{b}>"], vocab[f"<{r2}>"]]], dtype=torch.long)

        inc = item["incoming"]
        if is_secondary:
            if src_split == "unseen_2hop":
                src_idx = next(i for i, x in enumerate(inc) if not x[2])
            else:
                src_idx = next(i for i, x in enumerate(inc) if x[2])
            src_h, src_r1, _ = inc[src_idx]
            eval_inc = [x for i, x in enumerate(inc) if i != src_idx]
            inp_src = torch.tensor([[vocab[f"<{src_h}>"], vocab[f"<{src_r1}>"], vocab[f"<{r2}>"]]], dtype=torch.long)
            edit_pos = 2
            edit_chols = chols_2hop
        else:
            eval_inc = inc
            inp_src = inp1
            edit_pos = 1
            edit_chols = chols_1hop

        inp_eval_2h = torch.tensor(
            [[vocab[f"<{h}>"], vocab[f"<{r1}>"], vocab[f"<{r2}>"]] for h, r1, _ in eval_inc],
            dtype=torch.long,
        )
        t_old_vec = torch.full((len(eval_inc),), t_old_id, dtype=torch.long)
        t_new_vec = torch.full((len(eval_inc),), t_new_id, dtype=torch.long)
        is_tr_flags = [flag for _, _, flag in eval_inc]

        inp_sib_b, tgt_sib_b = encode_1hop(item["sib_b"], vocab)
        inp_sib_r2, tgt_sib_r2 = encode_1hop(item["sib_r2"], vocab)
        inp_ctrl, _, tgt_ctrl = encode_2hop(item["same_r2_diff_b_2hop"], vocab)
        n_ctrl = inp_ctrl.shape[0]

        # Pre-edit eval & key diagnostics (at layers[-1])
        diag_l = layers[-1]
        with torch.no_grad():
            tr_pre_2h = trace_forward(model, inp_eval_2h, record_h_act=True)
            tr_pre_1h = trace_forward(model, inp1, record_h_act=True)
            k1_diag = tr_pre_1h["h_acts"][diag_l][0, 1, :]
            k2_diag = tr_pre_2h["h_acts"][diag_l][:, 2, :]
            key_cos_1h_2h.extend(F.cosine_similarity(k1_diag.unsqueeze(0), k2_diag, dim=-1).tolist())
            if k2_diag.shape[0] >= 2:
                key_cos_2h_2h.extend(F.cosine_similarity(k2_diag[0:1], k2_diag[1:], dim=-1).tolist())
            v_g = torch.cholesky_solve(k1_diag.to(torch.float64).unsqueeze(1), chols_1hop[diag_l]).squeeze(1)
            denom_g = torch.dot(k1_diag.to(torch.float64), v_g)
            gains = ((k2_diag.to(torch.float64) @ v_g) / denom_g).tolist()
            transfer_gains.extend(gains)

            st_pre = eval_logits_stats(tr_pre_2h["logits"][:, 2, :], t_new_vec, t_old_vec)
            for j in range(len(eval_inc)):
                for bname in ("all_incoming", "train_inferred" if is_tr_flags[j] else "unseen_2hop"):
                    buckets[bname]["pre_acc_old"].append(st_pre["acc_old"][j])
                    buckets[bname]["pre_acc_new"].append(st_pre["acc_new"][j])
                    buckets[bname]["pre_mrr_new"].append(st_pre["mrr_new"][j])
                    buckets[bname]["pre_p_new"].append(st_pre["p_new"][j])

            pre_preds_sb = trace_forward(model, inp_sib_b)["logits"][:, 1].argmax(-1)
            pre_preds_sr2 = trace_forward(model, inp_sib_r2)["logits"][:, 1].argmax(-1)
            pre_preds_ctrl = trace_forward(model, inp_ctrl)["logits"][:, 2].argmax(-1)
            pre_sib_b.append(float((pre_preds_sb == tgt_sib_b).float().mean()))
            pre_sib_r2.append(float((pre_preds_sr2 == tgt_sib_r2).float().mean()))
            pre_ctrl_r2.append(float((pre_preds_ctrl == tgt_ctrl).float().mean()))

        # Compute and apply rank-1 ROME edit(s)
        backups: Dict[int, torch.Tensor] = {}
        edit_dvs = []
        if mode == "pure1hop_ce":
            l0 = layers[0]
            k_s, dv, _ = optimize_dv_ce(
                model, inp_src, pos=edit_pos, layer_idx=l0, target_id=t_new_id,
                p_threshold=0.99, lr=0.05, wd=1e-3, max_steps=120,
            )
            edit_dvs.append(float(dv.norm().item()))
            backups[l0] = apply_rank1_update(model, l0, k_s, dv, edit_chols[l0])
        elif mode == "pure1hop_margin":
            l0 = layers[0]
            m_val = 28.0 if target_margin is None else target_margin
            k_s, dv, _ = optimize_dv_ce(
                model, inp_src, pos=edit_pos, layer_idx=l0, target_id=t_new_id,
                target_margin=m_val, lr=0.1, wd=5e-3, max_steps=150, max_norm=38.0,
            )
            edit_dvs.append(float(dv.norm().item()))
            backups[l0] = apply_rank1_update(model, l0, k_s, dv, edit_chols[l0])
        elif mode == "pure1hop_band":
            # Edit each layer in [6, 7] independently from the unedited state so each
            # layer contributes its own pure-1-hop association (combined gain ~0.73)
            m_val = 22.0 if target_margin is None else target_margin
            layer_updates = []
            for l_i in layers:
                k_s, dv, _ = optimize_dv_ce(
                    model, inp_src, pos=edit_pos, layer_idx=l_i, target_id=t_new_id,
                    target_margin=m_val, lr=0.1, wd=5e-3, max_steps=120, max_norm=32.0,
                )
                edit_dvs.append(float(dv.norm().item()))
                layer_updates.append((l_i, k_s, dv))
            for l_i, k_s, dv in layer_updates:
                backups[l_i] = apply_rank1_update(model, l_i, k_s, dv, edit_chols[l_i])
        elif mode == "secondary_2hop_ce":
            l0 = layers[0]
            k_s, dv, _ = optimize_dv_ce(
                model, inp_src, pos=edit_pos, layer_idx=l0, target_id=t_new_id,
                p_threshold=0.99, lr=0.05, wd=1e-3, max_steps=120,
            )
            edit_dvs.append(float(dv.norm().item()))
            backups[l0] = apply_rank1_update(model, l0, k_s, dv, edit_chols[l0])
        elif mode == "secondary_2hop_margin":
            l0 = layers[0]
            m_val = 25.0 if target_margin is None else target_margin
            k_s, dv, _ = optimize_dv_ce(
                model, inp_src, pos=edit_pos, layer_idx=l0, target_id=t_new_id,
                target_margin=m_val, lr=0.1, wd=5e-3, max_steps=150, max_norm=38.0,
            )
            edit_dvs.append(float(dv.norm().item()))
            backups[l0] = apply_rank1_update(model, l0, k_s, dv, edit_chols[l0])
        else:
            raise ValueError(f"Unknown Suite B mode: {mode}")

        dv_norms.append(float(np.mean(edit_dvs)))

        # Batched post-edit eval
        with torch.no_grad():
            n_sb = inp_sib_b.shape[0]
            b1_all = torch.cat([inp1, inp_u1, inp_sib_b, inp_sib_r2], dim=0)
            lg1_all = trace_forward(model, b1_all)["logits"][:, 1, :]
            lg_1h = lg1_all[0:1]
            lg_u1 = lg1_all[1 : 1 + n_u1]
            lg_sb = lg1_all[1 + n_u1 : 1 + n_u1 + n_sb]
            lg_sr2 = lg1_all[1 + n_u1 + n_sb :]

            st_1h = eval_logits_stats(lg_1h, torch.tensor([t_new_id]))
            back_1h_acc.append(st_1h["acc_new"][0])
            back_1h_prob.append(st_1h["p_new"][0])
            post_preds_u1 = lg_u1.argmax(-1)
            post_preds_sb = lg_sb.argmax(-1)
            post_preds_sr2 = lg_sr2.argmax(-1)
            spec_u1.append(float((post_preds_u1 == tgt_u1).float().mean()))
            spec_sib_b.append(float((post_preds_sb == tgt_sib_b).float().mean()))
            spec_sib_r2.append(float((post_preds_sr2 == tgt_sib_r2).float().mean()))
            ct_u1.update(pre_preds_u1, post_preds_u1, tgt_u1)
            ct_sib_b.update(pre_preds_sb, post_preds_sb, tgt_sib_b)
            ct_sib_r2.update(pre_preds_sr2, post_preds_sr2, tgt_sib_r2)

            if is_secondary:
                b2_all = torch.cat([inp_src, inp_u2, inp_ctrl, inp_eval_2h], dim=0)
                lg2_all = trace_forward(model, b2_all)["logits"][:, 2, :]
                st_src = eval_logits_stats(lg2_all[0:1], torch.tensor([t_new_id]))
                eff_src_acc.append(st_src["acc_new"][0])
                eff_src_prob.append(st_src["p_new"][0])
                lg_u2 = lg2_all[1 : 1 + n_u2]
                lg_ctrl = lg2_all[1 + n_u2 : 1 + n_u2 + n_ctrl]
                lg_post_2h = lg2_all[1 + n_u2 + n_ctrl :]
            else:
                eff_src_acc.append(st_1h["acc_new"][0])
                eff_src_prob.append(st_1h["p_new"][0])
                b2_all = torch.cat([inp_u2, inp_ctrl, inp_eval_2h], dim=0)
                lg2_all = trace_forward(model, b2_all)["logits"][:, 2, :]
                lg_u2 = lg2_all[:n_u2]
                lg_ctrl = lg2_all[n_u2 : n_u2 + n_ctrl]
                lg_post_2h = lg2_all[n_u2 + n_ctrl :]

            post_preds_u2 = lg_u2.argmax(-1)
            post_preds_ctrl = lg_ctrl.argmax(-1)
            spec_u2.append(float((post_preds_u2 == tgt_u2).float().mean()))
            post_ctrl_r2.append(float((post_preds_ctrl == tgt_ctrl).float().mean()))
            bleed_ctrl_r2.append(float((post_preds_ctrl == t_new_id).float().mean()))
            ct_u2.update(pre_preds_u2, post_preds_u2, tgt_u2)
            ct_ctrl_r2.update(pre_preds_ctrl, post_preds_ctrl, tgt_ctrl)

            st_post = eval_logits_stats(lg_post_2h, t_new_vec, t_old_vec)
            per_edit_all_inc_acc_new.append(round(float(np.mean(st_post["acc_new"])), 6))
            for j in range(len(eval_inc)):
                for bname in ("all_incoming", "train_inferred" if is_tr_flags[j] else "unseen_2hop"):
                    buckets[bname]["post_acc_old"].append(st_post["acc_old"][j])
                    buckets[bname]["post_acc_new"].append(st_post["acc_new"][j])
                    buckets[bname]["post_mrr_new"].append(st_post["mrr_new"][j])
                    buckets[bname]["post_p_new"].append(st_post["p_new"][j])

        restore_weights(model, backups)

    def _summarize_bucket(b: Dict[str, List[float]]) -> Dict[str, Any]:
        return {
            "n_paths": len(b["post_acc_new"]),
            "pre_acc_old": _agg(b["pre_acc_old"]),
            "post_acc_old": _agg(b["post_acc_old"]),
            "pre_acc_new": _agg(b["pre_acc_new"]),
            "post_acc_new": _agg(b["post_acc_new"]),
            "pre_mrr_new": _agg(b["pre_mrr_new"]),
            "post_mrr_new": _agg(b["post_mrr_new"]),
            "pre_p_new": _agg(b["pre_p_new"]),
            "post_p_new": _agg(b["post_p_new"]),
        }

    summary: Dict[str, Any] = {
        "method": method_name,
        "layers": layers,
        "mode": mode,
        "src_split": src_split,
        "target_margin": round(float(target_margin), 4) if target_margin is not None else None,
        "is_secondary_diagnostic": is_secondary,
        "n_edits": len(suite_b),
        "elapsed_sec": round(time.time() - t0, 2),
        "mean_dv_norm": _agg(dv_norms),
        "key_diagnostics": {
            "layer": layers[-1],
            "mean_cos_k1hop_k2hop": _agg(key_cos_1h_2h),
            "mean_cos_k2hop_within_bridge": _agg(key_cos_2h_2h),
            "mean_rome_transfer_gain_1h_to_2h": _agg(transfer_gains),
        },
        "efficacy_source": {
            "top1_new": _agg(eff_src_acc),
            "mean_p_new": _agg(eff_src_prob),
        },
        "efficacy_1hop_br2": {
            "top1_new": _agg(back_1h_acc),
            "mean_p_new": _agg(back_1h_prob),
        },
        "propagation_2hop": {
            "all_incoming": {
                **_summarize_bucket(buckets["all_incoming"]),
                "per_edit_acc_new": per_edit_all_inc_acc_new,
            },
            "train_inferred": _summarize_bucket(buckets["train_inferred"]),
            "unseen_2hop": _summarize_bucket(buckets["unseen_2hop"]),
        },
        "specificity": {
            "unrelated_1hop_post": _agg(spec_u1),
            "unrelated_2hop_post": _agg(spec_u2),
            "sibling_b_pre": _agg(pre_sib_b),
            "sibling_b_post": _agg(spec_sib_b),
            "sibling_r2_pre": _agg(pre_sib_r2),
            "sibling_r2_post": _agg(spec_sib_r2),
            "same_r2_diff_b_2hop_pre": _agg(pre_ctrl_r2),
            "same_r2_diff_b_2hop_post": _agg(post_ctrl_r2),
            "same_r2_diff_b_2hop_bleed_to_tnew": _agg(bleed_ctrl_r2),
            "per_example": {
                "unrelated_1hop": ct_u1.summary(),
                "unrelated_2hop": ct_u2.summary(),
                "sibling_b": ct_sib_b.summary(),
                "sibling_r2": ct_sib_r2.summary(),
                "same_r2_diff_b_2hop": ct_ctrl_r2.summary(),
            },
        },
    }
    p = summary["propagation_2hop"]
    pe_u2 = summary["specificity"]["per_example"]["unrelated_2hop"]
    print(
        f"  [Suite B | {method_name:36s} | L{layers}] ({summary['elapsed_sec']:.1f}s) "
        f"src={summary['efficacy_source']['top1_new']:.3f} 1h={summary['efficacy_1hop_br2']['top1_new']:.3f} | "
        f"2h_flip all={p['all_incoming']['post_acc_new']:.3f} (old={p['all_incoming']['post_acc_old']:.3f}, "
        f"mrr={p['all_incoming']['post_mrr_new']:.3f}) "
        f"[tr={p['train_inferred']['post_acc_new']:.3f}, uns={p['unseen_2hop']['post_acc_new']:.3f}] | "
        f"sp: u1={summary['specificity']['unrelated_1hop_post']:.4f} "
        f"u2={summary['specificity']['unrelated_2hop_post']:.4f} "
        f"(flip={pe_u2['pred_flip_rate']:.4f}, r2w={pe_u2['right_to_wrong_rate']:.4f}) "
        f"bleed={summary['specificity']['same_r2_diff_b_2hop_bleed_to_tnew']:.4f}",
        flush=True,
    )
    return summary


def evaluate_checkpoint_edits(
    ckpt_path: str,
    step: int,
    bench: Dict[str, Any],
    alpha: float,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n==================== STEP 2 ROME EDITING: M4@{step} ====================", flush=True)
    model = GPT2LMHeadModel.from_pretrained(ckpt_path).to(torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = GPT2Tokenizer.from_pretrained(ckpt_path)
    vocab, _, _, _, _ = build_vocab_lookup(tok)

    alg_err = verify_conv1d_rome_algebra(model)
    print(f"Verified Conv1D rank-1 algebra (max_err={alg_err:.2e})", flush=True)

    inp_u1, tgt_u1 = encode_1hop(bench["unrel_1h"], vocab)
    inp_u2, _, tgt_u2 = encode_2hop(bench["unrel_2h"], vocab)
    with torch.no_grad():
        lg_base_u1 = trace_forward(model, inp_u1)["logits"][:, 1, :]
        lg_base_u2 = trace_forward(model, inp_u2)["logits"][:, 2, :]
        pre_preds_u1 = lg_base_u1.argmax(-1)
        pre_preds_u2 = lg_base_u2.argmax(-1)
        base_u1 = float((pre_preds_u1 == tgt_u1).float().mean())
        base_u2 = float((pre_preds_u2 == tgt_u2).float().mean())
        top2_u1 = lg_base_u1.topk(2, dim=-1).values
        nat_margin = float((top2_u1[:, 0] - top2_u1[:, 1]).mean().item())
    print(
        f"Unedited specificity baselines: unrelated_1hop={base_u1:.4f}, unrelated_2hop={base_u2:.4f} | "
        f"natural_1hop_top1_top2_margin={nat_margin:.4f}",
        flush=True,
    )

    # Precompute 1-hop covariance Cholesky for target layers [0, 4, 6, 7]
    inp_cov1, _ = encode_1hop(bench["cov_1hop"], vocab)
    chols_1hop, lambdas_1hop = precompute_covariance_cholesky(
        model, inp_cov1, pos=1, layers=[0, 4, 6, 7], alpha=alpha
    )
    # Precompute 2-hop covariance Cholesky ONLY for secondary diagnostic B2 at layer [7]
    inp_cov2 = torch.tensor(
        [[vocab[f"<{h}>"], vocab[f"<{r1}>"], vocab[f"<{r2}>"]] for h, r1, r2, _ in bench["cov_2hop"]],
        dtype=torch.long,
    )
    chols_2hop, lambdas_2hop = precompute_covariance_cholesky(
        model, inp_cov2, pos=2, layers=[7], alpha=alpha
    )
    print(f"Precomputed Cholesky covariances in {time.time() - t0:.1f}s", flush=True)

    # Suite A (Hop-1 edits)
    suite_a_res = {
        "A1_ce_L4": run_suite_a_for_method(
            model, vocab, bench["suite_a"], inp_u1, tgt_u1, pre_preds_u1, inp_u2, tgt_u2, pre_preds_u2,
            chols_1hop, "A1_ce_L4", layer_idx=4, mode="ce",
        ),
        "A1_ce_L0": run_suite_a_for_method(
            model, vocab, bench["suite_a"], inp_u1, tgt_u1, pre_preds_u1, inp_u2, tgt_u2, pre_preds_u2,
            chols_1hop, "A1_ce_L0", layer_idx=0, mode="ce",
        ),
        "A2_proto1hop_L4": run_suite_a_for_method(
            model, vocab, bench["suite_a"], inp_u1, tgt_u1, pre_preds_u1, inp_u2, tgt_u2, pre_preds_u2,
            chols_1hop, "A2_proto1hop_L4", layer_idx=4, mode="proto1hop",
        ),
    }

    # Suite B (Hop-2 edits: all primary B1 + secondary B2 train2hop & unseen2hop variants)
    nat_band_m = round(0.8 * nat_margin, 4)
    nat_full_m = round(1.0 * nat_margin, 4)
    suite_b_res = {
        "B1_pure1hop_L7_ce": run_suite_b_for_method(
            model, vocab, bench["suite_b"], inp_u1, tgt_u1, pre_preds_u1, inp_u2, tgt_u2, pre_preds_u2,
            chols_1hop, chols_2hop, "B1_pure1hop_L7_ce", layers=[7], mode="pure1hop_ce",
        ),
        "B1_pure1hop_L7_margin": run_suite_b_for_method(
            model, vocab, bench["suite_b"], inp_u1, tgt_u1, pre_preds_u1, inp_u2, tgt_u2, pre_preds_u2,
            chols_1hop, chols_2hop, "B1_pure1hop_L7_margin", layers=[7], mode="pure1hop_margin",
            target_margin=28.0,
        ),
        "B1_pure1hop_L6_L7_band": run_suite_b_for_method(
            model, vocab, bench["suite_b"], inp_u1, tgt_u1, pre_preds_u1, inp_u2, tgt_u2, pre_preds_u2,
            chols_1hop, chols_2hop, "B1_pure1hop_L6_L7_band", layers=[6, 7], mode="pure1hop_band",
            target_margin=22.0,
        ),
        "B1_pure1hop_L6_L7_natband": run_suite_b_for_method(
            model, vocab, bench["suite_b"], inp_u1, tgt_u1, pre_preds_u1, inp_u2, tgt_u2, pre_preds_u2,
            chols_1hop, chols_2hop, "B1_pure1hop_L6_L7_natband", layers=[6, 7], mode="pure1hop_band",
            target_margin=nat_band_m,
        ),
        "B2_secondary_train2hop_L7_ce": run_suite_b_for_method(
            model, vocab, bench["suite_b"], inp_u1, tgt_u1, pre_preds_u1, inp_u2, tgt_u2, pre_preds_u2,
            chols_1hop, chols_2hop, "B2_secondary_train2hop_L7_ce", layers=[7],
            mode="secondary_2hop_ce", src_split="train_inferred",
        ),
        "B2_secondary_train2hop_L7_margin": run_suite_b_for_method(
            model, vocab, bench["suite_b"], inp_u1, tgt_u1, pre_preds_u1, inp_u2, tgt_u2, pre_preds_u2,
            chols_1hop, chols_2hop, "B2_secondary_train2hop_L7_margin", layers=[7],
            mode="secondary_2hop_margin", target_margin=25.0, src_split="train_inferred",
        ),
        "B2_secondary_train2hop_L7_natmargin": run_suite_b_for_method(
            model, vocab, bench["suite_b"], inp_u1, tgt_u1, pre_preds_u1, inp_u2, tgt_u2, pre_preds_u2,
            chols_1hop, chols_2hop, "B2_secondary_train2hop_L7_natmargin", layers=[7],
            mode="secondary_2hop_margin", target_margin=nat_full_m, src_split="train_inferred",
        ),
        "B2_secondary_unseen2hop_L7_margin": run_suite_b_for_method(
            model, vocab, bench["suite_b"], inp_u1, tgt_u1, pre_preds_u1, inp_u2, tgt_u2, pre_preds_u2,
            chols_1hop, chols_2hop, "B2_secondary_unseen2hop_L7_margin", layers=[7],
            mode="secondary_2hop_margin", target_margin=25.0, src_split="unseen_2hop",
        ),
        "B2_secondary_unseen2hop_L7_natmargin": run_suite_b_for_method(
            model, vocab, bench["suite_b"], inp_u1, tgt_u1, pre_preds_u1, inp_u2, tgt_u2, pre_preds_u2,
            chols_1hop, chols_2hop, "B2_secondary_unseen2hop_L7_natmargin", layers=[7],
            mode="secondary_2hop_margin", target_margin=nat_full_m, src_split="unseen_2hop",
        ),
    }

    return {
        "step": step,
        "checkpoint": ckpt_path,
        "elapsed_sec": round(time.time() - t0, 2),
        "conv1d_algebra_max_err": alg_err,
        "natural_1hop_top1_top2_margin": round(nat_margin, 4),
        "unedited_baselines": {
            "unrelated_1hop": round(base_u1, 6),
            "unrelated_2hop": round(base_u2, 6),
        },
        "ridge_alpha": alpha,
        "lambdas_1hop": {str(k): round(v, 6) for k, v in lambdas_1hop.items()},
        "lambdas_2hop": {str(k): round(v, 6) for k, v in lambdas_2hop.items()},
        "suite_a_hop1": suite_a_res,
        "suite_b_hop2": suite_b_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Causal Rank-1 ROME MLP Editing.")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/Users/tolgamardin/MLP_KG/clean_rerun/data/composition.2000.200.9.0_seed42",
    )
    parser.add_argument("--ckpt_dir", type=str, default="/tmp/m4_kg_probe_ckpts/m4")
    parser.add_argument("--steps", nargs="+", type=int, default=[300000, 12000])
    parser.add_argument("--n_edits", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--save_path",
        type=str,
        default="/Users/tolgamardin/MLP_KG/clean_rerun/results/mlp_kg/step2_edit.json",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Loading KG dataset from {args.data_dir}...", flush=True)
    ds = load_dataset_structures(args.data_dir)

    # Select shared deterministic edit benchmarks using M4@300K
    ckpt_300k = os.path.join(args.ckpt_dir, "checkpoint-300000")
    model_300k = GPT2LMHeadModel.from_pretrained(ckpt_300k).to(torch.float32).eval()
    tok = GPT2Tokenizer.from_pretrained(ckpt_300k)
    vocab, _, _, _, _ = build_vocab_lookup(tok)

    bench = select_edit_benchmarks(ds, model_300k, vocab, n_edits=args.n_edits, seed=args.seed)
    del model_300k

    test_iid_probe_set = set()
    for it_p in ds["by_type"]["test_inferred_iid"]:
        parts_p = parse_angle_parts(it_p["target_text"])
        test_iid_probe_set.add((parts_p[0], parts_p[1], parts_p[2], parts_p[3]))

    n_a_tr = sum(1 for it in bench["suite_a"] for _, _, _, f in it["shared_id_r2"] if f)
    n_a_un = sum(1 for it in bench["suite_a"] for _, _, _, f in it["shared_id_r2"] if not f)
    n_a_un_probe = sum(
        1
        for it in bench["suite_a"]
        for r2, t_old, _, f in it["shared_id_r2"]
        if (not f) and (it["h"], it["r1"], r2, t_old) in test_iid_probe_set
    )
    n_a_ood = sum(len(it["ood_r2"]) for it in bench["suite_a"])
    n_b_tr = sum(1 for it in bench["suite_b"] for _, _, f in it["incoming"] if f)
    n_b_un = sum(1 for it in bench["suite_b"] for _, _, f in it["incoming"] if not f)
    n_b_un_probe = sum(
        1
        for it in bench["suite_b"]
        for h, r1, f in it["incoming"]
        if (not f) and (h, r1, it["r2"], it["t_old"]) in test_iid_probe_set
    )
    print(
        f"Selected shared benchmarks (seed={args.seed}):\n"
        f"  Suite A: {len(bench['suite_a'])} edits | shared ID paths: {n_a_tr} train_inferred, "
        f"{n_a_un} unseen ({n_a_un_probe}/{n_a_un} in 3,000-item test_inferred_iid probe) | bonus OOD paths: {n_a_ood}\n"
        f"  Suite B: {len(bench['suite_b'])} edits | incoming paths: {n_b_tr} train_inferred, "
        f"{n_b_un} unseen ({n_b_un_probe}/{n_b_un} in 3,000-item test_inferred_iid probe)",
        flush=True,
    )

    results = []
    for step in args.steps:
        ckpt_path = os.path.join(args.ckpt_dir, f"checkpoint-{step}")
        res = evaluate_checkpoint_edits(ckpt_path, step, bench, alpha=args.alpha)
        results.append(res)

    payload = {
        "experiment": "step2_mlp_kg_rome_edit",
        "data_dir": os.path.abspath(args.data_dir),
        "ckpt_dir": os.path.abspath(args.ckpt_dir),
        "steps": args.steps,
        "n_edits": args.n_edits,
        "ridge_alpha": args.alpha,
        "seed": args.seed,
        "device": "cpu",
        "dtype": "float32 (float64 Cholesky)",
        "benchmark_counts": {
            "suite_a_edits": len(bench["suite_a"]),
            "suite_a_shared_train_inferred": n_a_tr,
            "suite_a_shared_unseen": n_a_un,
            "suite_a_shared_unseen_in_test_iid_probe": n_a_un_probe,
            "suite_a_ood_second_hop": n_a_ood,
            "suite_b_edits": len(bench["suite_b"]),
            "suite_b_incoming_train_inferred": n_b_tr,
            "suite_b_incoming_unseen": n_b_un,
            "suite_b_incoming_unseen_in_test_iid_probe": n_b_un_probe,
            "test_inferred_iid_probe_size": len(test_iid_probe_set),
        },
        "checkpoints": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"\nSaved Step 2 results to {args.save_path}", flush=True)


if __name__ == "__main__":
    main()
