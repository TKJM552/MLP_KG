#!/usr/bin/env python3
"""Step 1: MLP Layer Localization + ID vs. OOD Microscope on Clean-Slate M4.

Runs five mechanistic diagnostics across layers L0..L7 on M4 checkpoints
(12K, 40K, 110K, 300K) in deterministic CPU float32:
  (a) Exact Direct Logit Attribution (DLA) relative to mean entity logit +
      Cumulative Logit Lens (after attn_l and after mlp_l, ΔMRR_Attn & ΔMRR_MLP).
  (b) Causal Per-Layer MLP Knockout (Mean Ablation + Zero Ablation) at pos 1 & pos 2.
  (c) Shared-Store Neuron Reuse Test comparing post-GELU MLP activations (and MLP outputs)
      at pos 1 of 1-hop [b, r2] vs. pos 2 of 2-hop [h, r1, r2] across 4 cohorts:
      test_iid (ID-ID), mixed_id_ood (ID-OOD), mixed_ood_id (OOD-ID), test_ood (OOD-OOD).
  (d) id_atomic vs. ood_atomic Structural Contrast in MLP_0..7 (norms, sparsity,
      centroid separability, 5-fold CV linear probe accuracy).
  (e) Pos-1 Residual-Stream Counterfactual Patching Boundary Check across MLP_0..7
      on same-r2, diff-bridge test_iid pairs (exact swap rate to t', retention of t, MRR(t')).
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


def parse_angle_parts(text: str) -> List[str]:
    return text.strip().strip("><").split("><")


def load_dataset_structures(data_dir: str) -> Dict[str, Any]:
    with open(os.path.join(data_dir, "train.json"), "r", encoding="utf-8") as f:
        train_items = json.load(f)
    with open(os.path.join(data_dir, "test.json"), "r", encoding="utf-8") as f:
        test_items = json.load(f)

    atomic_dict: Dict[Tuple[str, str], str] = {}
    train_2hop_set = set()
    for item in train_items:
        parts = parse_angle_parts(item["target_text"])
        if len(parts) == 4:
            h, r, t = parts[0], parts[1], parts[2]
            atomic_dict[(h, r)] = t
        elif len(parts) == 5:
            h, r1, r2, t = parts[0], parts[1], parts[2], parts[3]
            train_2hop_set.add((h, r1, r2, t))
        else:
            raise ValueError(f"Unexpected train item: {item}")

    by_type: Dict[str, List[Dict[str, str]]] = {}
    for item in test_items:
        by_type.setdefault(item["type"], []).append(item)

    ood_atomic_set = set()
    for item in by_type["ood_atomic"]:
        parts = parse_angle_parts(item["target_text"])
        ood_atomic_set.add((parts[0], parts[1], parts[2]))

    id_atomic_set = {
        (h, r, t) for (h, r), t in atomic_dict.items() if (h, r, t) not in ood_atomic_set
    }

    # Adjacency lists for constructing mixed ID/OOD 2-hop queries
    id_in: Dict[str, List[Tuple[str, str]]] = {}
    id_out: Dict[str, List[Tuple[str, str]]] = {}
    ood_in: Dict[str, List[Tuple[str, str]]] = {}
    ood_out: Dict[str, List[Tuple[str, str]]] = {}

    for h, r, t in sorted(id_atomic_set):
        id_out.setdefault(h, []).append((r, t))
        id_in.setdefault(t, []).append((h, r))
    for h, r, t in sorted(ood_atomic_set):
        ood_out.setdefault(h, []).append((r, t))
        ood_in.setdefault(t, []).append((h, r))

    return {
        "atomic_dict": atomic_dict,
        "id_atomic_set": id_atomic_set,
        "ood_atomic_set": ood_atomic_set,
        "train_2hop_set": train_2hop_set,
        "by_type": by_type,
        "id_in": id_in,
        "id_out": id_out,
        "ood_in": ood_in,
        "ood_out": ood_out,
    }


def build_vocab_lookup(tokenizer: GPT2Tokenizer) -> Tuple[Dict[str, int], int, int, int, int]:
    vocab = tokenizer.get_vocab()
    ent_ids = [vocab[f"<e_{i}>"] for i in range(2000)]
    rel_ids = [vocab[f"<r_{i}>"] for i in range(200)]
    assert ent_ids == list(range(ent_ids[0], ent_ids[0] + 2000)), "Entity IDs not contiguous"
    assert rel_ids == list(range(rel_ids[0], rel_ids[0] + 200)), "Relation IDs not contiguous"
    return vocab, ent_ids[0], ent_ids[0] + 2000, rel_ids[0], rel_ids[0] + 200


def encode_1hop(
    edges: List[Tuple[str, str, str]], vocab: Dict[str, int]
) -> Tuple[torch.Tensor, torch.Tensor]:
    inp = torch.tensor(
        [[vocab[f"<{h}>"], vocab[f"<{r}>"]] for h, r, _ in edges], dtype=torch.long
    )
    tgt = torch.tensor([vocab[f"<{t}>"] for _, _, t in edges], dtype=torch.long)
    return inp, tgt


def encode_2hop(
    paths: List[Tuple[str, str, str, str, str]], vocab: Dict[str, int]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # paths: (h, r1, r2, b, t)
    inp = torch.tensor(
        [[vocab[f"<{h}>"], vocab[f"<{r1}>"], vocab[f"<{r2}>"]] for h, r1, r2, _, _ in paths],
        dtype=torch.long,
    )
    b_ids = torch.tensor([vocab[f"<{b}>"] for _, _, _, b, _ in paths], dtype=torch.long)
    t_ids = torch.tensor([vocab[f"<{t}>"] for _, _, _, _, t in paths], dtype=torch.long)
    return inp, b_ids, t_ids


def sample_cohorts(ds: Dict[str, Any], n_examples: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    atomic_dict = ds["atomic_dict"]
    by_type = ds["by_type"]

    def _sample_1hop(split_name: str) -> List[Tuple[str, str, str]]:
        items = by_type[split_name]
        idx = rng.choice(len(items), size=min(n_examples, len(items)), replace=False)
        out = []
        for i in idx.tolist():
            parts = parse_angle_parts(items[i]["target_text"])
            out.append((parts[0], parts[1], parts[2]))
        return out

    def _sample_2hop(split_name: str) -> List[Tuple[str, str, str, str, str]]:
        items = by_type[split_name]
        idx = rng.choice(len(items), size=min(n_examples, len(items)), replace=False)
        out = []
        for i in idx.tolist():
            parts = parse_angle_parts(items[i]["target_text"])
            h, r1, r2, t = parts[0], parts[1], parts[2], parts[3]
            b = atomic_dict[(h, r1)]
            assert atomic_dict[(b, r2)] == t
            out.append((h, r1, r2, b, t))
        return out

    id_atomic = _sample_1hop("id_atomic")
    ood_atomic = _sample_1hop("ood_atomic")
    test_iid = _sample_2hop("test_inferred_iid")
    train_inferred = _sample_2hop("train_inferred")
    test_ood = _sample_2hop("test_inferred_ood")

    # Construct mixed_id_ood: (h, r1, b) in id_atomic, (b, r2, t) in ood_atomic
    mixed_id_ood_pool: List[Tuple[str, str, str, str, str]] = []
    for b, r2, t in sorted(ds["ood_atomic_set"]):
        for h, r1 in ds["id_in"].get(b, []):
            mixed_id_ood_pool.append((h, r1, r2, b, t))
    idx_io = rng.choice(len(mixed_id_ood_pool), size=min(n_examples, len(mixed_id_ood_pool)), replace=False)
    mixed_id_ood = [mixed_id_ood_pool[i] for i in idx_io.tolist()]

    # Construct mixed_ood_id: (h, r1, b) in ood_atomic, (b, r2, t) in id_atomic
    mixed_ood_id_pool: List[Tuple[str, str, str, str, str]] = []
    for h, r1, b in sorted(ds["ood_atomic_set"]):
        for r2, t in ds["id_out"].get(b, []):
            mixed_ood_id_pool.append((h, r1, r2, b, t))
    idx_oi = rng.choice(len(mixed_ood_id_pool), size=min(n_examples, len(mixed_ood_id_pool)), replace=False)
    mixed_ood_id = [mixed_ood_id_pool[i] for i in idx_oi.tolist()]

    return {
        "id_atomic": id_atomic,
        "ood_atomic": ood_atomic,
        "test_iid": test_iid,
        "train_inferred": train_inferred,
        "test_ood": test_ood,
        "mixed_id_ood": mixed_id_ood,
        "mixed_ood_id": mixed_ood_id,
    }


@torch.no_grad()
def trace_forward(
    model: GPT2LMHeadModel,
    input_ids: torch.Tensor,
    record_h_act: bool = False,
    record_components: bool = False,
    ablate: Optional[Tuple[int, int, str, Optional[torch.Tensor]]] = None,
) -> Dict[str, Any]:
    """Exact manual GPT-2 forward pass supporting optional MLP knockout and caching.

    ablate: (layer_idx, pos_idx, mode ['zero'|'mean'], replacement_vec [768] or None)
    """
    tr = model.transformer
    B, T = input_ids.shape
    pos_ids = torch.arange(T, dtype=torch.long, device=input_ids.device).unsqueeze(0)
    h = tr.wte(input_ids) + tr.wpe(pos_ids)
    h = tr.drop(h)

    res: Dict[str, Any] = {}
    if record_components:
        res["emb"] = h.clone()
        res["attn_outs"] = []
        res["mlp_outs"] = []
        res["after_attn"] = []
        res["after_mlp"] = []
    if record_h_act:
        res["h_acts"] = []
        res["mlp_outs_only"] = []

    n_layer = len(tr.h)
    for l_idx in range(n_layer):
        block = tr.h[l_idx]
        attn_out = block.attn(block.ln_1(h))[0]
        h_after_attn = h + attn_out

        h_ln2 = block.ln_2(h_after_attn)
        h_act = block.mlp.act(block.mlp.c_fc(h_ln2))
        mlp_out = block.mlp.c_proj(h_act)
        mlp_out = block.mlp.dropout(mlp_out)

        if ablate is not None and ablate[0] == l_idx:
            _, pos_idx, mode, rep_vec = ablate
            mlp_out = mlp_out.clone()
            if mode == "zero":
                mlp_out[:, pos_idx, :] = 0.0
            elif mode == "mean":
                assert rep_vec is not None
                mlp_out[:, pos_idx, :] = rep_vec.unsqueeze(0)
            else:
                raise ValueError(f"Unknown ablation mode: {mode}")

        h_after_mlp = h_after_attn + mlp_out
        h = h_after_mlp

        if record_components:
            res["attn_outs"].append(attn_out)
            res["mlp_outs"].append(mlp_out)
            res["after_attn"].append(h_after_attn)
            res["after_mlp"].append(h_after_mlp)
        if record_h_act:
            res["h_acts"].append(h_act)
            res["mlp_outs_only"].append(mlp_out)

    res["final_pre_ln"] = h
    h_norm = tr.ln_f(h)
    res["final_post_ln"] = h_norm
    res["logits"] = torch.matmul(h_norm, model.lm_head.weight.T)
    return res


@torch.no_grad()
def verify_manual_forward(model: GPT2LMHeadModel, sample_ids: torch.Tensor) -> float:
    hf_logits = model(input_ids=sample_ids).logits
    man_logits = trace_forward(model, sample_ids)["logits"]
    max_diff = float((hf_logits - man_logits).abs().max().item())
    assert max_diff < 1e-4, f"Manual forward mismatch: {max_diff}"
    return max_diff


@torch.no_grad()
def compute_ranks_and_metrics(
    hidden_post_ln: torch.Tensor,  # [N, 768]
    W_U: torch.Tensor,  # [V, 768]
    target_ids: torch.Tensor,  # [N]
    ent_start: int,
    ent_end: int,
) -> Dict[str, Any]:
    logits = torch.matmul(hidden_post_ln, W_U.T)  # [N, V]
    N = logits.shape[0]
    tgt_logits = logits[torch.arange(N), target_ids]  # [N]
    ranks = (logits > tgt_logits.unsqueeze(1)).sum(dim=1)  # 0-indexed
    top1 = float((ranks == 0).float().mean().item())
    mrr = float((1.0 / (ranks.float() + 1.0)).mean().item())
    probs = F.softmax(logits, dim=-1)[torch.arange(N), target_ids]
    mean_prob = float(probs.mean().item())
    ent_mean = logits[:, ent_start:ent_end].mean(dim=1)
    logit_margin = float((tgt_logits - ent_mean).mean().item())
    return {
        "top1": round(top1, 6),
        "mrr": round(mrr, 6),
        "mean_prob": round(mean_prob, 6),
        "logit_margin": round(logit_margin, 6),
        "ranks": ranks,
    }


@torch.no_grad()
def diagnostic_a_dla_and_lens(
    model: GPT2LMHeadModel,
    trace: Dict[str, Any],
    pos: int,
    target_ids: torch.Tensor,
    ent_start: int,
    ent_end: int,
) -> Dict[str, Any]:
    """Exact linear DLA (relative to mean entity logit) + Cumulative Logit Lens."""
    W_U = model.lm_head.weight  # [V, 768]
    ln_f = model.transformer.ln_f
    gamma = ln_f.weight  # [768]
    beta = ln_f.bias  # [768]
    eps = ln_f.eps
    n_layer = len(model.transformer.h)

    mean_w_ent = W_U[ent_start:ent_end].mean(dim=0)  # [768]
    u_y = W_U[target_ids] - mean_w_ent.unsqueeze(0)  # [N, 768]

    h_final = trace["final_pre_ln"][:, pos, :]  # [N, 768]
    std_final = torch.sqrt(h_final.var(dim=-1, unbiased=False, keepdim=True) + eps)  # [N, 1]

    def _component_dla(comp: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        # comp: [N, 768]
        centered = comp - comp.mean(dim=-1, keepdim=True)
        normed = (centered * gamma.unsqueeze(0)) / std_final
        vals = (normed * u_y).sum(dim=-1)  # [N]
        return vals, float(vals.mean().item()), float(vals.std().item())

    emb_vals, emb_mean, emb_std = _component_dla(trace["emb"][:, pos, :])
    bias_vals = (beta.unsqueeze(0) * u_y).sum(dim=-1)  # [N]
    total_dla = emb_vals + bias_vals

    dla_attn_mean, dla_attn_std = [], []
    dla_mlp_mean, dla_mlp_std = [], []
    for l_idx in range(n_layer):
        a_v, a_m, a_s = _component_dla(trace["attn_outs"][l_idx][:, pos, :])
        m_v, m_m, m_s = _component_dla(trace["mlp_outs"][l_idx][:, pos, :])
        total_dla = total_dla + a_v + m_v
        dla_attn_mean.append(round(a_m, 6))
        dla_attn_std.append(round(a_s, 6))
        dla_mlp_mean.append(round(m_m, 6))
        dla_mlp_std.append(round(m_s, 6))

    # Verify exactness against actual final logit margin
    final_logits = trace["logits"][:, pos, :]
    N = final_logits.shape[0]
    actual_margin = (
        final_logits[torch.arange(N), target_ids]
        - final_logits[:, ent_start:ent_end].mean(dim=1)
    )
    dla_max_err = float((total_dla - actual_margin).abs().max().item())
    assert dla_max_err < 1e-3, f"DLA decomposition mismatch: {dla_max_err}"

    # Cumulative Logit Lens (emb, after_attn[0..7], after_mlp[0..7])
    emb_lens = compute_ranks_and_metrics(
        ln_f(trace["emb"][:, pos, :]), W_U, target_ids, ent_start, ent_end
    )
    prev_mrr = emb_lens["mrr"]
    lens_after_attn_mrr, lens_after_attn_top1, delta_mrr_attn = [], [], []
    lens_after_mlp_mrr, lens_after_mlp_top1, delta_mrr_mlp = [], [], []

    for l_idx in range(n_layer):
        aa = compute_ranks_and_metrics(
            ln_f(trace["after_attn"][l_idx][:, pos, :]), W_U, target_ids, ent_start, ent_end
        )
        am = compute_ranks_and_metrics(
            ln_f(trace["after_mlp"][l_idx][:, pos, :]), W_U, target_ids, ent_start, ent_end
        )
        lens_after_attn_mrr.append(aa["mrr"])
        lens_after_attn_top1.append(aa["top1"])
        delta_mrr_attn.append(round(aa["mrr"] - prev_mrr, 6))

        lens_after_mlp_mrr.append(am["mrr"])
        lens_after_mlp_top1.append(am["top1"])
        delta_mrr_mlp.append(round(am["mrr"] - aa["mrr"], 6))
        prev_mrr = am["mrr"]

    baseline = compute_ranks_and_metrics(
        trace["final_post_ln"][:, pos, :], W_U, target_ids, ent_start, ent_end
    )

    return {
        "n": int(N),
        "baseline_top1": baseline["top1"],
        "baseline_mrr": baseline["mrr"],
        "baseline_mean_prob": baseline["mean_prob"],
        "baseline_logit_margin": baseline["logit_margin"],
        "dla": {
            "emb_mean": round(emb_mean, 6),
            "emb_std": round(emb_std, 6),
            "ln_f_bias_mean": round(float(bias_vals.mean().item()), 6),
            "attn_mean": dla_attn_mean,
            "attn_std": dla_attn_std,
            "mlp_mean": dla_mlp_mean,
            "mlp_std": dla_mlp_std,
            "max_reconstruction_err": round(dla_max_err, 8),
        },
        "logit_lens": {
            "emb_mrr": emb_lens["mrr"],
            "emb_top1": emb_lens["top1"],
            "after_attn_mrr": lens_after_attn_mrr,
            "after_attn_top1": lens_after_attn_top1,
            "after_mlp_mrr": lens_after_mlp_mrr,
            "after_mlp_top1": lens_after_mlp_top1,
            "delta_mrr_attn": delta_mrr_attn,
            "delta_mrr_mlp": delta_mrr_mlp,
        },
    }


@torch.no_grad()
def diagnostic_b_mlp_knockout(
    model: GPT2LMHeadModel,
    input_ids: torch.Tensor,
    clean_trace: Dict[str, Any],
    ablate_pos: int,
    eval_pos: int,
    target_ids: torch.Tensor,
    ent_start: int,
    ent_end: int,
) -> Dict[str, Any]:
    """Per-layer MLP mean & zero ablation at `ablate_pos`, evaluated at `eval_pos`."""
    W_U = model.lm_head.weight
    n_layer = len(model.transformer.h)

    base = compute_ranks_and_metrics(
        clean_trace["final_post_ln"][:, eval_pos, :], W_U, target_ids, ent_start, ent_end
    )
    base_correct_mask = base["ranks"] == 0
    n_correct = int(base_correct_mask.sum().item())

    out: Dict[str, Any] = {
        "ablate_pos": ablate_pos,
        "eval_pos": eval_pos,
        "baseline_top1": base["top1"],
        "baseline_mrr": base["mrr"],
        "n_baseline_correct": n_correct,
        "mean_ablation": {},
        "zero_ablation": {},
    }

    for mode in ("mean", "zero"):
        acc_after_list, mrr_after_list = [], []
        acc_drop_list, mrr_drop_list = [], []
        disrupt_list = []

        for l_idx in range(n_layer):
            rep_vec = (
                clean_trace["mlp_outs"][l_idx][:, ablate_pos, :].mean(dim=0)
                if mode == "mean"
                else None
            )
            ab_trace = trace_forward(
                model,
                input_ids,
                ablate=(l_idx, ablate_pos, mode, rep_vec),
            )
            m = compute_ranks_and_metrics(
                ab_trace["final_post_ln"][:, eval_pos, :], W_U, target_ids, ent_start, ent_end
            )
            acc_after_list.append(m["top1"])
            mrr_after_list.append(m["mrr"])
            acc_drop_list.append(round(base["top1"] - m["top1"], 6))
            mrr_drop_list.append(round(base["mrr"] - m["mrr"], 6))
            if n_correct > 0:
                disrupted = float((m["ranks"][base_correct_mask] > 0).float().mean().item())
                disrupt_list.append(round(disrupted, 6))
            else:
                disrupt_list.append(None)

        out[f"{mode}_ablation"] = {
            "top1_after": acc_after_list,
            "mrr_after": mrr_after_list,
            "top1_drop": acc_drop_list,
            "mrr_drop": mrr_drop_list,
            "disruption_on_correct": disrupt_list,
        }

    return out


def _top_k_jaccard(a: torch.Tensor, b: torch.Tensor, k: int = 50) -> Tuple[float, float]:
    """Mean & std Jaccard overlap of top-k neuron indices per row between a and b [N, D]."""
    top_a = torch.topk(a, k=k, dim=-1).indices.numpy()
    top_b = torch.topk(b, k=k, dim=-1).indices.numpy()
    jacc = []
    for i in range(top_a.shape[0]):
        sa = set(top_a[i].tolist())
        sb = set(top_b[i].tolist())
        inter = len(sa & sb)
        union = len(sa | sb)
        jacc.append(inter / union if union > 0 else 0.0)
    arr = np.array(jacc, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


@torch.no_grad()
def diagnostic_c_neuron_reuse(
    model: GPT2LMHeadModel,
    paths: List[Tuple[str, str, str, str, str]],
    vocab: Dict[str, int],
    ent_start: int,
    ent_end: int,
    seed: int,
    by_r2: Optional[Dict[str, List[Tuple[str, str, str]]]] = None,
) -> Dict[str, Any]:
    """Compare post-GELU MLP activations at pos 1 of [b, r2] vs pos 2 of [h, r1, r2]."""
    W_U = model.lm_head.weight
    n_layer = len(model.transformer.h)
    N = len(paths)

    inp_2hop, b_ids, t_ids = encode_2hop(paths, vocab)
    hop2_edges = [(b, r2, t) for (_, _, r2, b, t) in paths]
    hop1_edges = [(h, r1, b) for (h, r1, _, b, _) in paths]
    inp_1hop_h2, _ = encode_1hop(hop2_edges, vocab)
    inp_1hop_h1, _ = encode_1hop(hop1_edges, vocab)

    tr_2hop = trace_forward(model, inp_2hop, record_h_act=True)
    tr_1hop_h2 = trace_forward(model, inp_1hop_h2, record_h_act=True)
    tr_1hop_h1 = trace_forward(model, inp_1hop_h1, record_h_act=False)

    tr_1hop_sr2 = None
    if by_r2 is not None:
        rng_sr2 = np.random.default_rng(seed + 1000)
        sr2_edges = []
        for (_, _, r2, b, _) in paths:
            cands = [e for e in by_r2[r2] if e[0] != b]
            sr2_edges.append(cands[int(rng_sr2.integers(len(cands)))])
        inp_1hop_sr2, _ = encode_1hop(sr2_edges, vocab)
        tr_1hop_sr2 = trace_forward(model, inp_1hop_sr2, record_h_act=True)

    m_2hop_t = compute_ranks_and_metrics(
        tr_2hop["final_post_ln"][:, 2, :], W_U, t_ids, ent_start, ent_end
    )
    m_2hop_b = compute_ranks_and_metrics(
        tr_2hop["final_post_ln"][:, 1, :], W_U, b_ids, ent_start, ent_end
    )
    m_1hop_h2 = compute_ranks_and_metrics(
        tr_1hop_h2["final_post_ln"][:, 1, :], W_U, t_ids, ent_start, ent_end
    )
    m_1hop_h1 = compute_ranks_and_metrics(
        tr_1hop_h1["final_post_ln"][:, 1, :], W_U, b_ids, ent_start, ent_end
    )

    # Deterministic derangement ensuring random baseline pairs do NOT share (b, r2)
    rng = np.random.default_rng(seed + 777)
    perm = np.arange(N)
    for _ in range(20):
        perm = rng.permutation(N)
        bad = [
            i
            for i in range(N)
            if (paths[i][3] == paths[perm[i]][3] and paths[i][2] == paths[perm[i]][2])
            or perm[i] == i
        ]
        if not bad:
            break
    perm_t = torch.from_numpy(perm).long()

    layers_out: Dict[str, List[float]] = {
        "h_act_raw_cos_mean": [],
        "h_act_raw_cos_std": [],
        "h_act_raw_cos_rand": [],
        "h_act_centered_cos_mean": [],
        "h_act_centered_cos_std": [],
        "h_act_centered_cos_rand": [],
        "h_act_top50_jaccard_mean": [],
        "h_act_top50_jaccard_std": [],
        "h_act_top50_jaccard_rand": [],
        "mlp_out_raw_cos_mean": [],
        "mlp_out_raw_cos_rand": [],
        "mlp_out_centered_cos_mean": [],
        "mlp_out_centered_cos_rand": [],
    }
    if tr_1hop_sr2 is not None:
        layers_out.update(
            {
                "h_act_raw_cos_same_r2": [],
                "h_act_centered_cos_same_r2": [],
                "h_act_centered_cos_b_excess": [],
                "h_act_top50_jaccard_same_r2": [],
                "mlp_out_centered_cos_same_r2": [],
                "mlp_out_centered_cos_b_excess": [],
            }
        )

    for l_idx in range(n_layer):
        a1 = tr_1hop_h2["h_acts"][l_idx][:, 1, :]  # [N, 3072]
        a2 = tr_2hop["h_acts"][l_idx][:, 2, :]  # [N, 3072]
        a2_rand = a2[perm_t]

        raw_cos = F.cosine_similarity(a1, a2, dim=-1)
        raw_cos_r = F.cosine_similarity(a1, a2_rand, dim=-1)

        a1_c = a1 - a1.mean(dim=0, keepdim=True)
        a2_c = a2 - a2.mean(dim=0, keepdim=True)
        c_cos = F.cosine_similarity(a1_c, a2_c, dim=-1)
        c_cos_r = F.cosine_similarity(a1_c, a2_c[perm_t], dim=-1)

        j_mean, j_std = _top_k_jaccard(a1, a2, k=50)
        j_rand, _ = _top_k_jaccard(a1, a2_rand, k=50)

        m1 = tr_1hop_h2["mlp_outs_only"][l_idx][:, 1, :]  # [N, 768]
        m2 = tr_2hop["mlp_outs_only"][l_idx][:, 2, :]  # [N, 768]
        m_raw = F.cosine_similarity(m1, m2, dim=-1)
        m_raw_r = F.cosine_similarity(m1, m2[perm_t], dim=-1)
        m1_c = m1 - m1.mean(dim=0, keepdim=True)
        m2_c = m2 - m2.mean(dim=0, keepdim=True)
        m_cen = F.cosine_similarity(m1_c, m2_c, dim=-1)
        m_cen_r = F.cosine_similarity(m1_c, m2_c[perm_t], dim=-1)

        layers_out["h_act_raw_cos_mean"].append(round(float(raw_cos.mean().item()), 6))
        layers_out["h_act_raw_cos_std"].append(round(float(raw_cos.std().item()), 6))
        layers_out["h_act_raw_cos_rand"].append(round(float(raw_cos_r.mean().item()), 6))
        layers_out["h_act_centered_cos_mean"].append(round(float(c_cos.mean().item()), 6))
        layers_out["h_act_centered_cos_std"].append(round(float(c_cos.std().item()), 6))
        layers_out["h_act_centered_cos_rand"].append(round(float(c_cos_r.mean().item()), 6))
        layers_out["h_act_top50_jaccard_mean"].append(round(j_mean, 6))
        layers_out["h_act_top50_jaccard_std"].append(round(j_std, 6))
        layers_out["h_act_top50_jaccard_rand"].append(round(j_rand, 6))
        layers_out["mlp_out_raw_cos_mean"].append(round(float(m_raw.mean().item()), 6))
        layers_out["mlp_out_raw_cos_rand"].append(round(float(m_raw_r.mean().item()), 6))
        layers_out["mlp_out_centered_cos_mean"].append(round(float(m_cen.mean().item()), 6))
        layers_out["mlp_out_centered_cos_rand"].append(round(float(m_cen_r.mean().item()), 6))
        if tr_1hop_sr2 is not None:
            a1r = tr_1hop_sr2["h_acts"][l_idx][:, 1, :]
            a1r_c = a1r - a1r.mean(dim=0, keepdim=True)
            sr2_raw = float(F.cosine_similarity(a1r, a2, dim=-1).mean().item())
            sr2_cen = float(F.cosine_similarity(a1r_c, a2_c, dim=-1).mean().item())
            sr2_j50, _ = _top_k_jaccard(a1r, a2, k=50)
            m1r = tr_1hop_sr2["mlp_outs_only"][l_idx][:, 1, :]
            m1r_c = m1r - m1r.mean(dim=0, keepdim=True)
            sr2_m_cen = float(F.cosine_similarity(m1r_c, m2_c, dim=-1).mean().item())
            layers_out["h_act_raw_cos_same_r2"].append(round(sr2_raw, 6))
            layers_out["h_act_centered_cos_same_r2"].append(round(sr2_cen, 6))
            layers_out["h_act_centered_cos_b_excess"].append(round(float(c_cos.mean().item()) - sr2_cen, 6))
            layers_out["h_act_top50_jaccard_same_r2"].append(round(sr2_j50, 6))
            layers_out["mlp_out_centered_cos_same_r2"].append(round(sr2_m_cen, 6))
            layers_out["mlp_out_centered_cos_b_excess"].append(round(float(m_cen.mean().item()) - sr2_m_cen, 6))

    return {
        "n": int(N),
        "hop1_1hop_top1": m_1hop_h1["top1"],
        "hop2_1hop_top1": m_1hop_h2["top1"],
        "twohop_pos1_b_top1": m_2hop_b["top1"],
        "twohop_pos2_t_top1": m_2hop_t["top1"],
        "twohop_pos2_t_mrr": m_2hop_t["mrr"],
        "layers": layers_out,
    }


def _cv_ridge_probe_acc(X_id: np.ndarray, X_ood: np.ndarray, seed: int, n_folds: int = 5) -> float:
    """5-fold stratified CV L2-regularized linear probe (closed-form dual/primal ridge)."""
    n_id = X_id.shape[0]
    n_ood = X_ood.shape[0]
    rng = np.random.default_rng(seed)
    p_id = rng.permutation(n_id)
    p_ood = rng.permutation(n_ood)

    folds_id = np.array_split(p_id, n_folds)
    folds_ood = np.array_split(p_ood, n_folds)

    correct = 0
    total = 0
    reg = 100.0  # strong L2 regularization suitable for D=768..3072, N=800

    for k in range(n_folds):
        val_id = X_id[folds_id[k]]
        val_ood = X_ood[folds_ood[k]]
        tr_id = X_id[np.concatenate([folds_id[j] for j in range(n_folds) if j != k])]
        tr_ood = X_ood[np.concatenate([folds_ood[j] for j in range(n_folds) if j != k])]

        X_tr = np.vstack([tr_id, tr_ood]).astype(np.float64)
        y_tr = np.concatenate([np.ones(len(tr_id)), -np.ones(len(tr_ood))])
        X_val = np.vstack([val_id, val_ood]).astype(np.float64)
        y_val = np.concatenate([np.ones(len(val_id)), -np.ones(len(val_ood))])

        # Standardize using train fold only
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        X_tr = (X_tr - mu) / sd
        X_val = (X_val - mu) / sd

        # Add bias column
        X_tr_b = np.hstack([X_tr, np.ones((len(X_tr), 1))])
        X_val_b = np.hstack([X_val, np.ones((len(X_val), 1))])

        # Use dual kernel form when D > N: w = X^T (X X^T + reg I)^{-1} y
        N_tr, D = X_tr_b.shape
        if D > N_tr:
            K = X_tr_b @ X_tr_b.T
            K[np.diag_indices(N_tr)] += reg
            alpha = np.linalg.solve(K, y_tr)
            preds = (X_val_b @ X_tr_b.T) @ alpha
        else:
            A = X_tr_b.T @ X_tr_b
            A[np.diag_indices(D)] += reg
            A[-1, -1] -= reg  # unregularized bias
            w = np.linalg.solve(A, X_tr_b.T @ y_tr)
            preds = X_val_b @ w

        correct += int(((preds >= 0) == (y_val >= 0)).sum())
        total += len(y_val)

    return float(correct / total)


def _centroid_stats(X_id: np.ndarray, X_ood: np.ndarray) -> Dict[str, float]:
    mu_id = X_id.mean(axis=0)
    mu_ood = X_ood.mean(axis=0)
    diff = mu_id - mu_ood
    dist = float(np.linalg.norm(diff))
    cos = float(np.dot(mu_id, mu_ood) / (np.linalg.norm(mu_id) * np.linalg.norm(mu_ood) + 1e-12))
    if dist > 1e-12:
        u = diff / dist
        proj_id = X_id @ u
        proj_ood = X_ood @ u
        pooled_sd = float(np.sqrt(0.5 * (proj_id.var() + proj_ood.var()) + 1e-12))
        cohens_d = float((proj_id.mean() - proj_ood.mean()) / pooled_sd)
    else:
        cohens_d = 0.0
    return {
        "centroid_cos": round(cos, 6),
        "centroid_l2_dist": round(dist, 6),
        "centroid_cohens_d": round(cohens_d, 6),
    }


@torch.no_grad()
def diagnostic_d_id_vs_ood_contrast(
    id_trace: Dict[str, Any],
    ood_trace: Dict[str, Any],
    seed: int,
) -> Dict[str, Any]:
    n_layer = len(id_trace["h_acts"])
    per_layer = []
    for l_idx in range(n_layer):
        h_id = id_trace["h_acts"][l_idx][:, 1, :].numpy()  # [N, 3072]
        h_ood = ood_trace["h_acts"][l_idx][:, 1, :].numpy()
        m_id = id_trace["mlp_outs"][l_idx][:, 1, :].numpy()  # [N, 768]
        m_ood = ood_trace["mlp_outs"][l_idx][:, 1, :].numpy()

        h_id_norm = np.linalg.norm(h_id, axis=-1)
        h_ood_norm = np.linalg.norm(h_ood, axis=-1)
        m_id_norm = np.linalg.norm(m_id, axis=-1)
        m_ood_norm = np.linalg.norm(m_ood, axis=-1)

        entry = {
            "layer": l_idx,
            "h_act_norm": {
                "id_mean": round(float(h_id_norm.mean()), 6),
                "id_std": round(float(h_id_norm.std()), 6),
                "ood_mean": round(float(h_ood_norm.mean()), 6),
                "ood_std": round(float(h_ood_norm.std()), 6),
            },
            "mlp_out_norm": {
                "id_mean": round(float(m_id_norm.mean()), 6),
                "id_std": round(float(m_id_norm.std()), 6),
                "ood_mean": round(float(m_ood_norm.mean()), 6),
                "ood_std": round(float(m_ood_norm.std()), 6),
            },
            "h_act_frac_gt_0": {
                "id_mean": round(float((h_id > 0).mean()), 6),
                "ood_mean": round(float((h_ood > 0).mean()), 6),
            },
            "h_act_frac_gt_0.1": {
                "id_mean": round(float((h_id > 0.1).mean()), 6),
                "ood_mean": round(float((h_ood > 0.1).mean()), 6),
            },
            "h_act_separability": {
                **_centroid_stats(h_id, h_ood),
                "linear_probe_5fold_acc": round(_cv_ridge_probe_acc(h_id, h_ood, seed + l_idx), 6),
            },
            "mlp_out_separability": {
                **_centroid_stats(m_id, m_ood),
                "linear_probe_5fold_acc": round(_cv_ridge_probe_acc(m_id, m_ood, seed + 100 + l_idx), 6),
            },
        }
        per_layer.append(entry)
    return {"per_layer": per_layer}


@torch.no_grad()
def select_pos1_patching_pairs(
    model: GPT2LMHeadModel,
    all_test_iid: List[Tuple[str, str, str, str, str]],
    vocab: Dict[str, int],
    n_pairs: int = 100,
    seed: int = 0,
) -> List[Tuple[Tuple[str, str, str, str, str], Tuple[str, str, str, str, str]]]:
    """Select deterministic disjoint same-r2, diff-bridge, diff-tail test_iid pairs that `model` answers accurately."""
    inp_all, _, t_all = encode_2hop(all_test_iid, vocab)
    correct_indices: List[int] = []
    batch_size = 500
    for s in range(0, len(all_test_iid), batch_size):
        lg = trace_forward(model, inp_all[s : s + batch_size])["logits"][:, 2, :]
        ok = (lg.argmax(dim=-1) == t_all[s : s + batch_size]).tolist()
        for off, flag in enumerate(ok):
            if flag:
                correct_indices.append(s + off)

    rng = np.random.default_rng(seed + 5000)
    by_r2: Dict[str, List[Tuple[str, str, str, str, str]]] = {}
    for idx in correct_indices:
        p = all_test_iid[idx]
        by_r2.setdefault(p[2], []).append(p)

    r2_keys = sorted(by_r2.keys())
    rng.shuffle(r2_keys)
    for r2 in r2_keys:
        perm = rng.permutation(len(by_r2[r2])).tolist()
        by_r2[r2] = [by_r2[r2][i] for i in perm]

    pairs: List[Tuple[Tuple[str, str, str, str, str], Tuple[str, str, str, str, str]]] = []
    used_per_r2: Dict[str, set] = {r2: set() for r2 in r2_keys}
    made_progress = True
    while len(pairs) < n_pairs and made_progress:
        made_progress = False
        for r2 in r2_keys:
            if len(pairs) >= n_pairs:
                break
            cands = by_r2[r2]
            used = used_per_r2[r2]
            recip_idx = None
            donor_idx = None
            for i in range(len(cands)):
                if i in used:
                    continue
                for j in range(i + 1, len(cands)):
                    if j in used:
                        continue
                    if cands[i][3] != cands[j][3] and cands[i][4] != cands[j][4]:
                        recip_idx, donor_idx = i, j
                        break
                if recip_idx is not None:
                    break
            if recip_idx is not None and donor_idx is not None:
                used.add(recip_idx)
                used.add(donor_idx)
                pairs.append((cands[recip_idx], cands[donor_idx]))
                made_progress = True

    return pairs


@torch.no_grad()
def eval_pos1_patching_on_pairs(
    model: GPT2LMHeadModel,
    pairs: List[Tuple[Tuple[str, str, str, str, str], Tuple[str, str, str, str, str]]],
    vocab: Dict[str, int],
    ent_start: int,
    ent_end: int,
    require_perfect_clean: bool = False,
) -> Dict[str, Any]:
    """Patch pos-1 residual stream immediately after MLP_l from donor (h', r1', r2) into
    recipient (h, r1, r2) on a specified list of same-r2, diff-bridge, diff-tail pairs."""
    tr = model.transformer
    n_layer = len(tr.h)
    W_U = model.lm_head.weight

    n_actual = len(pairs)
    if n_actual == 0:
        return {"n_pairs": 0, "per_layer": []}

    recip_paths = [p[0] for p in pairs]
    donor_paths = [p[1] for p in pairs]
    inp_recip, _, t_recip = encode_2hop(recip_paths, vocab)
    inp_donor, _, t_donor = encode_2hop(donor_paths, vocab)

    tr_recip = trace_forward(model, inp_recip, record_components=True)
    tr_donor = trace_forward(model, inp_donor, record_components=True)

    clean_recip_m = compute_ranks_and_metrics(tr_recip["final_post_ln"][:, 2, :], W_U, t_recip, ent_start, ent_end)
    clean_donor_m = compute_ranks_and_metrics(tr_donor["final_post_ln"][:, 2, :], W_U, t_donor, ent_start, ent_end)
    clean_recip_acc = clean_recip_m["top1"]
    clean_donor_acc = clean_donor_m["top1"]
    if require_perfect_clean:
        assert clean_recip_acc == 1.0 and clean_donor_acc == 1.0, (
            f"Expected 1.0 clean acc on selected pairs, got {clean_recip_acc}, {clean_donor_acc}"
        )

    swap_top1_list: List[float] = []
    retain_top1_list: List[float] = []
    mrr_donor_list: List[float] = []
    mrr_recip_list: List[float] = []
    p_donor_list: List[float] = []
    p_recip_list: List[float] = []

    for l_idx in range(n_layer):
        h = tr_recip["after_mlp"][l_idx].clone()
        h[:, 1, :] = tr_donor["after_mlp"][l_idx][:, 1, :]
        for k_idx in range(l_idx + 1, n_layer):
            blk = tr.h[k_idx]
            h = h + blk.attn(blk.ln_1(h))[0]
            h = h + blk.mlp(blk.ln_2(h))
        h_pos2 = tr.ln_f(h)[:, 2, :]

        if l_idx == n_layer - 1:
            assert torch.allclose(h_pos2, tr_recip["final_post_ln"][:, 2, :], atol=1e-6), (
                "Patching pos 1 after final MLP_7 must leave pos 2 representation invariant."
            )

        m_donor = compute_ranks_and_metrics(h_pos2, W_U, t_donor, ent_start, ent_end)
        m_recip = compute_ranks_and_metrics(h_pos2, W_U, t_recip, ent_start, ent_end)
        swap_top1_list.append(m_donor["top1"])
        retain_top1_list.append(m_recip["top1"])
        mrr_donor_list.append(m_donor["mrr"])
        mrr_recip_list.append(m_recip["mrr"])
        p_donor_list.append(m_donor["mean_prob"])
        p_recip_list.append(m_recip["mean_prob"])

    if require_perfect_clean:
        assert swap_top1_list[-1] == 0.0 and retain_top1_list[-1] == 1.0, (
            f"Expected pos-1 patch after MLP_7 to have 0% swap / 100% retention, "
            f"got swap={swap_top1_list[-1]}, retain={retain_top1_list[-1]}"
        )
    else:
        assert abs(retain_top1_list[-1] - clean_recip_acc) < 1e-6, (
            f"Expected pos-1 patch after MLP_7 retention ({retain_top1_list[-1]}) == clean_recip_acc ({clean_recip_acc})"
        )

    return {
        "n_pairs": int(n_actual),
        "n_unique_r2": int(len({p[0][2] for p in pairs})),
        "clean_recip_top1": round(clean_recip_acc, 6),
        "clean_donor_top1": round(clean_donor_acc, 6),
        "clean_recip_mrr": round(clean_recip_m["mrr"], 6),
        "clean_donor_mrr": round(clean_donor_m["mrr"], 6),
        "patch_site": "pos1_after_mlp_l",
        "swap_to_t_donor_top1": swap_top1_list,
        "retain_t_recip_top1": retain_top1_list,
        "mrr_t_donor": mrr_donor_list,
        "mrr_t_recip": mrr_recip_list,
        "mean_p_t_donor": p_donor_list,
        "mean_p_t_recip": p_recip_list,
    }


@torch.no_grad()
def diagnostic_e_pos1_patching_boundary(
    model: GPT2LMHeadModel,
    all_test_iid: List[Tuple[str, str, str, str, str]],
    vocab: Dict[str, int],
    ent_start: int,
    ent_end: int,
    n_pairs: int = 100,
    seed: int = 0,
    fixed_300k_pairs: Optional[List[Tuple[Tuple[str, str, str, str, str], Tuple[str, str, str, str, str]]]] = None,
    is_300k: bool = False,
) -> Dict[str, Any]:
    """Run pos-1 residual patching on BOTH per-checkpoint valid_pairs and fixed_300k_pairs."""
    valid_pairs = select_pos1_patching_pairs(model, all_test_iid, vocab, n_pairs=n_pairs, seed=seed)
    valid_res = eval_pos1_patching_on_pairs(
        model, valid_pairs, vocab, ent_start, ent_end, require_perfect_clean=True
    )
    out: Dict[str, Any] = {"valid_pairs": valid_res}
    if fixed_300k_pairs is not None:
        fixed_res = eval_pos1_patching_on_pairs(
            model, fixed_300k_pairs, vocab, ent_start, ent_end, require_perfect_clean=is_300k
        )
        if is_300k:
            assert valid_res == fixed_res, "At M4@300K, valid_pairs and fixed_300k_pairs must match identically!"
        out["fixed_300k_pairs"] = fixed_res
    return out


def evaluate_checkpoint(
    ckpt_path: str,
    step: int,
    cohorts: Dict[str, Any],
    by_r2: Dict[str, List[Tuple[str, str, str]]],
    all_test_iid: List[Tuple[str, str, str, str, str]],
    seed: int,
    fixed_300k_pairs: Optional[List[Tuple[Tuple[str, str, str, str, str], Tuple[str, str, str, str, str]]]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    model = GPT2LMHeadModel.from_pretrained(ckpt_path).to(torch.float32).eval()
    tokenizer = GPT2Tokenizer.from_pretrained(ckpt_path)
    assert model.lm_head.bias is None, "Expected GPT-2 lm_head without bias"

    vocab, ent_start, ent_end, rel_start, rel_end = build_vocab_lookup(tokenizer)

    inp_id, tgt_id = encode_1hop(cohorts["id_atomic"], vocab)
    inp_ood, tgt_ood = encode_1hop(cohorts["ood_atomic"], vocab)
    inp_iid, b_iid, t_iid = encode_2hop(cohorts["test_iid"], vocab)
    inp_tr, b_tr, t_tr = encode_2hop(cohorts["train_inferred"], vocab)

    # Sanity check exact manual forward parity on 8 examples
    fwd_err = verify_manual_forward(model, inp_iid[:8])

    # Run clean traces
    tr_id = trace_forward(model, inp_id, record_h_act=True, record_components=True)
    tr_ood = trace_forward(model, inp_ood, record_h_act=True, record_components=True)
    tr_iid = trace_forward(model, inp_iid, record_h_act=False, record_components=True)
    tr_tr = trace_forward(model, inp_tr, record_h_act=False, record_components=True)

    # (a) DLA + Cumulative Logit Lens
    diag_a = {
        "id_atomic": diagnostic_a_dla_and_lens(model, tr_id, 1, tgt_id, ent_start, ent_end),
        "ood_atomic": diagnostic_a_dla_and_lens(model, tr_ood, 1, tgt_ood, ent_start, ent_end),
        "test_iid_hop1": diagnostic_a_dla_and_lens(model, tr_iid, 1, b_iid, ent_start, ent_end),
        "test_iid_hop2": diagnostic_a_dla_and_lens(model, tr_iid, 2, t_iid, ent_start, ent_end),
        "train_inferred_hop1": diagnostic_a_dla_and_lens(model, tr_tr, 1, b_tr, ent_start, ent_end),
        "train_inferred_hop2": diagnostic_a_dla_and_lens(model, tr_tr, 2, t_tr, ent_start, ent_end),
    }

    # (b) Causal Per-Layer MLP Knockout (Mean + Zero)
    diag_b = {
        "id_atomic_pos1": diagnostic_b_mlp_knockout(
            model, inp_id, tr_id, ablate_pos=1, eval_pos=1, target_ids=tgt_id, ent_start=ent_start, ent_end=ent_end
        ),
        "ood_atomic_pos1": diagnostic_b_mlp_knockout(
            model, inp_ood, tr_ood, ablate_pos=1, eval_pos=1, target_ids=tgt_ood, ent_start=ent_start, ent_end=ent_end
        ),
        "test_iid_ablate_pos1_eval_t": diagnostic_b_mlp_knockout(
            model, inp_iid, tr_iid, ablate_pos=1, eval_pos=2, target_ids=t_iid, ent_start=ent_start, ent_end=ent_end
        ),
        "test_iid_ablate_pos1_eval_b": diagnostic_b_mlp_knockout(
            model, inp_iid, tr_iid, ablate_pos=1, eval_pos=1, target_ids=b_iid, ent_start=ent_start, ent_end=ent_end
        ),
        "test_iid_ablate_pos2_eval_t": diagnostic_b_mlp_knockout(
            model, inp_iid, tr_iid, ablate_pos=2, eval_pos=2, target_ids=t_iid, ent_start=ent_start, ent_end=ent_end
        ),
        "train_inferred_ablate_pos1_eval_t": diagnostic_b_mlp_knockout(
            model, inp_tr, tr_tr, ablate_pos=1, eval_pos=2, target_ids=t_tr, ent_start=ent_start, ent_end=ent_end
        ),
        "train_inferred_ablate_pos1_eval_b": diagnostic_b_mlp_knockout(
            model, inp_tr, tr_tr, ablate_pos=1, eval_pos=1, target_ids=b_tr, ent_start=ent_start, ent_end=ent_end
        ),
        "train_inferred_ablate_pos2_eval_t": diagnostic_b_mlp_knockout(
            model, inp_tr, tr_tr, ablate_pos=2, eval_pos=2, target_ids=t_tr, ent_start=ent_start, ent_end=ent_end
        ),
    }

    # (c) Shared-Store Neuron Reuse Test
    diag_c = {
        "test_iid": diagnostic_c_neuron_reuse(model, cohorts["test_iid"], vocab, ent_start, ent_end, seed, by_r2=by_r2),
        "mixed_id_ood": diagnostic_c_neuron_reuse(model, cohorts["mixed_id_ood"], vocab, ent_start, ent_end, seed + 1, by_r2=by_r2),
        "mixed_ood_id": diagnostic_c_neuron_reuse(model, cohorts["mixed_ood_id"], vocab, ent_start, ent_end, seed + 2, by_r2=by_r2),
        "test_ood": diagnostic_c_neuron_reuse(model, cohorts["test_ood"], vocab, ent_start, ent_end, seed + 3, by_r2=by_r2),
    }

    # (d) ID vs OOD Structural Contrast
    diag_d = diagnostic_d_id_vs_ood_contrast(tr_id, tr_ood, seed)

    # (e) Pos-1 Residual-Stream Counterfactual Patching Boundary Check
    diag_e = diagnostic_e_pos1_patching_boundary(
        model,
        all_test_iid,
        vocab,
        ent_start,
        ent_end,
        n_pairs=100,
        seed=seed,
        fixed_300k_pairs=fixed_300k_pairs,
        is_300k=(step == 300000),
    )

    elapsed = round(time.time() - t0, 2)
    print(
        f"[M4@{step}] done in {elapsed:.1f}s (fwd_err={fwd_err:.2e}) | "
        f"acc: id={diag_a['id_atomic']['baseline_top1']:.3f} "
        f"ood={diag_a['ood_atomic']['baseline_top1']:.3f} "
        f"tr2={diag_a['train_inferred_hop2']['baseline_top1']:.3f} "
        f"iid2={diag_a['test_iid_hop2']['baseline_top1']:.3f} "
        f"mix_io={diag_c['mixed_id_ood']['twohop_pos2_t_top1']:.3f} "
        f"mix_oi={diag_c['mixed_ood_id']['twohop_pos2_t_top1']:.3f}"
    )
    print(
        f"  MLP mean-ablation MRR drop:\n"
        f"    id_atomic(p1):  {diag_b['id_atomic_pos1']['mean_ablation']['mrr_drop']}\n"
        f"    ood_atomic(p1): {diag_b['ood_atomic_pos1']['mean_ablation']['mrr_drop']}\n"
        f"    iid_2hop(p1->t):{diag_b['test_iid_ablate_pos1_eval_t']['mean_ablation']['mrr_drop']}\n"
        f"    iid_2hop(p2->t):{diag_b['test_iid_ablate_pos2_eval_t']['mean_ablation']['mrr_drop']}\n"
        f"    tr_2hop(p1->t): {diag_b['train_inferred_ablate_pos1_eval_t']['mean_ablation']['mrr_drop']}\n"
        f"    tr_2hop(p2->t): {diag_b['train_inferred_ablate_pos2_eval_t']['mean_ablation']['mrr_drop']}"
    )
    print(
        f"  Shared-store cos (iid raw / cen / jacc50):\n"
        f"    raw:    {diag_c['test_iid']['layers']['h_act_raw_cos_mean']}\n"
        f"    cen:    {diag_c['test_iid']['layers']['h_act_centered_cos_mean']}\n"
        f"    jacc50: {diag_c['test_iid']['layers']['h_act_top50_jaccard_mean']}"
    )
    print(
        f"  ID vs OOD probe acc (h_act): "
        f"{[x['h_act_separability']['linear_probe_5fold_acc'] for x in diag_d['per_layer']]}"
    )
    vp = diag_e["valid_pairs"]
    print(
        f"  Pos-1 patch boundary [valid_pairs n={vp['n_pairs']}]: "
        f"swap={vp['swap_to_t_donor_top1']} | retain={vp['retain_t_recip_top1']}"
    )
    if "fixed_300k_pairs" in diag_e:
        fp = diag_e["fixed_300k_pairs"]
        print(
            f"  Pos-1 patch boundary [fixed_300k_pairs n={fp['n_pairs']}, clean={fp['clean_recip_top1']:.2f}/{fp['clean_donor_top1']:.2f}]: "
            f"swap={fp['swap_to_t_donor_top1']} | retain={fp['retain_t_recip_top1']}"
        )

    return {
        "step": step,
        "checkpoint": ckpt_path,
        "elapsed_sec": elapsed,
        "manual_forward_max_err": fwd_err,
        "vocab_ranges": {
            "entity": [ent_start, ent_end],
            "relation": [rel_start, rel_end],
        },
        "diag_a_dla_lens": diag_a,
        "diag_b_mlp_knockout": diag_b,
        "diag_c_neuron_reuse": diag_c,
        "diag_d_id_vs_ood": diag_d,
        "diag_e_pos1_patching_boundary": diag_e,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: MLP Layer Localization + ID vs OOD Microscope.")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/Users/tolgamardin/MLP_KG/clean_rerun/data/composition.2000.200.9.0_seed42",
    )
    parser.add_argument("--ckpt_dir", type=str, default="/tmp/m4_kg_probe_ckpts/m4")
    parser.add_argument("--steps", nargs="+", type=int, default=[12000, 40000, 110000, 300000])
    parser.add_argument("--num_examples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--save_path",
        type=str,
        default="/Users/tolgamardin/MLP_KG/clean_rerun/results/mlp_kg/step1_localize.json",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Loading KG dataset from {args.data_dir}...")
    ds = load_dataset_structures(args.data_dir)
    cohorts = sample_cohorts(ds, n_examples=args.num_examples, seed=args.seed)
    print(
        "Sampled cohorts:",
        {k: len(v) for k, v in cohorts.items()},
    )

    by_r2: Dict[str, List[Tuple[str, str, str]]] = {}
    for (u, r), v in sorted(ds["atomic_dict"].items()):
        by_r2.setdefault(r, []).append((u, r, v))

    all_test_iid: List[Tuple[str, str, str, str, str]] = []
    for item in ds["by_type"]["test_inferred_iid"]:
        parts = parse_angle_parts(item["target_text"])
        h, r1, r2, t = parts[0], parts[1], parts[2], parts[3]
        b = ds["atomic_dict"][(h, r1)]
        all_test_iid.append((h, r1, r2, b, t))

    # Select fixed N=100 same-r2, diff-bridge, diff-tail test_iid pairs once on M4@300K
    # so all 4 checkpoints (12K, 40K, 110K, 300K) can be compared on the exact same 100-pair set.
    ckpt_300k = os.path.join(args.ckpt_dir, "checkpoint-300000")
    if not os.path.isdir(ckpt_300k):
        raise FileNotFoundError(f"M4@300K checkpoint required for fixed_300k_pairs not found: {ckpt_300k}")
    model_300k = GPT2LMHeadModel.from_pretrained(ckpt_300k).to(torch.float32).eval()
    tok_300k = GPT2Tokenizer.from_pretrained(ckpt_300k)
    vocab_300k, _, _, _, _ = build_vocab_lookup(tok_300k)
    fixed_300k_pairs = select_pos1_patching_pairs(
        model_300k, all_test_iid, vocab_300k, n_pairs=100, seed=args.seed
    )
    assert len(fixed_300k_pairs) == 100, f"Expected 100 fixed_300k_pairs, got {len(fixed_300k_pairs)}"
    del model_300k
    print(f"Selected fixed_300k_pairs on M4@300K: n={len(fixed_300k_pairs)} pairs", flush=True)

    results = []
    for step in args.steps:
        ckpt_path = os.path.join(args.ckpt_dir, f"checkpoint-{step}")
        if not os.path.isdir(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        res = evaluate_checkpoint(
            ckpt_path,
            step,
            cohorts,
            by_r2=by_r2,
            all_test_iid=all_test_iid,
            seed=args.seed,
            fixed_300k_pairs=fixed_300k_pairs,
        )
        results.append(res)

    payload = {
        "experiment": "step1_mlp_kg_localize",
        "data_dir": os.path.abspath(args.data_dir),
        "ckpt_dir": os.path.abspath(args.ckpt_dir),
        "steps": args.steps,
        "num_examples": args.num_examples,
        "seed": args.seed,
        "device": "cpu",
        "dtype": "float32",
        "checkpoints": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"\nSaved Step 1 results to {args.save_path}")


if __name__ == "__main__":
    main()
