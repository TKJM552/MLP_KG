#!/usr/bin/env python3
"""Step 3: Mathematical & Geometric Form of the Knowledge Graph inside MLP_0..7
+ Cross-Graph Replication on M3-R2@100K (seed 43).

Runs 100% locally on CPU in float32 (PYTHONHASHSEED=0, seed=0):
  - Probe 3.1: Same-tail entity prototype convergence (L0..L7, ID vs OOD, h_L & h_act)
               + Graph-distance geometry + TransE vs. relation-specific ridge linear map W_r
               across M4@12K, 40K, 110K, 300K.
  - Probe 3.2: Exact closed-form relation-conditioned MLP Jacobian J_{MLP_l}(h, r)
               (verified vs torch.autograd.functional.jacobian to < 1e-5) at MLP_4, MLP_6, MLP_7
               (1-hop ID, 1-hop OOD, and 2-hop pos-2), effective rank / singular spectrum,
               M1 relation-conditioned linear approximation fidelity, and exact batched-VJP
               end-to-end Hop-1 Jacobian d(h_L4)/d(e_h) across M4@12K..300K.
  - Probe 3.3: Non-shared r2' bonus check on M4@300K vs M4@12K using exact Step 2 Suite-A edits
               (A2_proto1hop_L4 and A1_ce_L4).
  - Probe 3.4: Cross-graph replication on reconstructed M3-R2@100K (seed 43 graph, frozen M4
               attention, freshly trained MLPs + task wte): baseline sanity, Step 1 localization
               (DLA, logit lens, 2x2 mixed-hop, ID vs OOD contrast), Step 2 Suite A edits
               (shared r2, non-shared r2', OOD 2nd hop, specificity), and Step 3 geometry
               (L0..L7 prototype convergence + exact MLP & end-to-end Jacobians).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Import repo modules AFTER HuggingFace `transformers` so local `clean_rerun/transformers` does not shadow HF.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rerun.m3_freeze import reconstruct_gpt2_from_m3
from rerun.mlp_kg_edit import (
    CollateralTracker,
    _agg,
    apply_rank1_update,
    eval_logits_stats,
    optimize_dv_ce,
    precompute_covariance_cholesky,
    restore_weights,
    select_edit_benchmarks,
    verify_conv1d_rome_algebra,
)
from rerun.mlp_kg_localize import (
    build_vocab_lookup,
    diagnostic_a_dla_and_lens,
    diagnostic_c_neuron_reuse,
    diagnostic_d_id_vs_ood_contrast,
    encode_1hop,
    encode_2hop,
    load_dataset_structures,
    parse_angle_parts,
    sample_cohorts,
    trace_forward,
    verify_manual_forward,
)


def _r(x: float, ndigits: int = 6) -> float:
    return round(float(x), ndigits)


def _entity_idx(name: str) -> int:
    # "e_123" -> 123
    return int(name.split("_")[1])


def _rel_idx(name: str) -> int:
    # "r_45" -> 45
    return int(name.split("_")[1])


def _spectral_stats_from_sv(sv: np.ndarray) -> Dict[str, float]:
    """Compute effective rank metrics and top-k singular energy fractions from singular values."""
    sv = np.asarray(sv, dtype=np.float64)
    sv = sv[sv > 1e-12]
    if sv.size == 0:
        return {
            "pr_rank": 0.0,
            "entropy_rank_sv": 0.0,
            "entropy_rank_sv2": 0.0,
            "top10_energy": 0.0,
            "top50_energy": 0.0,
            "s1": 0.0,
        }
    sv2 = sv * sv
    sum_sv2 = float(sv2.sum())
    pr = float((sum_sv2 ** 2) / (float((sv2 * sv2).sum()) + 1e-30))

    p1 = sv / (float(sv.sum()) + 1e-30)
    ent1 = float(math.exp(-float((p1 * np.log(p1 + 1e-30)).sum())))

    p2 = sv2 / (sum_sv2 + 1e-30)
    ent2 = float(math.exp(-float((p2 * np.log(p2 + 1e-30)).sum())))

    top10 = float(sv2[:10].sum() / (sum_sv2 + 1e-30))
    top50 = float(sv2[:50].sum() / (sum_sv2 + 1e-30))
    return {
        "pr_rank": _r(pr, 4),
        "entropy_rank_sv": _r(ent1, 4),
        "entropy_rank_sv2": _r(ent2, 4),
        "top10_energy": _r(top10, 6),
        "top50_energy": _r(top50, 6),
        "s1": _r(float(sv[0]), 6),
    }


def _matrix_pca_stats(X: torch.Tensor) -> Dict[str, Any]:
    """Centered PCA spectrum stats for [N, D] entity matrix."""
    Xc = (X - X.mean(dim=0, keepdim=True)).to(torch.float64)
    sv = torch.linalg.svdvals(Xc).numpy()
    sv2 = sv * sv
    tot = float(sv2.sum()) + 1e-30
    st = _spectral_stats_from_sv(sv)
    st["cumvar_top10"] = _r(float(sv2[:10].sum() / tot), 6)
    st["cumvar_top50"] = _r(float(sv2[:50].sum() / tot), 6)
    st["cumvar_top100"] = _r(float(sv2[:100].sum() / tot), 6)
    st["cumvar_top200"] = _r(float(sv2[:200].sum() / tot), 6)
    return st


def _new_gelu_deriv(z: torch.Tensor) -> torch.Tensor:
    """Exact analytic derivative of HuggingFace GPT-2 NewGELUActivation."""
    c = math.sqrt(2.0 / math.pi)
    u = c * (z + 0.044715 * z.pow(3))
    th = torch.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * z.pow(2))
    return 0.5 * (1.0 + th) + 0.5 * z * (1.0 - th.pow(2)) * du


def compute_exact_mlp_jacobian(block, x: torch.Tensor) -> torch.Tensor:
    """Compute exact closed-form Jacobian d(MLP(x))/dx for GPT-2 block.

    x: [..., 768] -> returns [..., 768, 768] with J[..., j, i] = dy_j / dx_i.
    HF GPT-2 Conv1D:
      c_fc.weight:   [768, 3072], z = x @ W_fc + b_fc
      c_proj.weight: [3072, 768], y = act(z) @ W_proj + b_proj
      J = W_proj^T @ diag(g'(z)) @ W_fc^T
    """
    W_fc = block.mlp.c_fc.weight  # [768, 3072]
    b_fc = block.mlp.c_fc.bias  # [3072]
    W_proj = block.mlp.c_proj.weight  # [3072, 768]

    z = torch.matmul(x, W_fc) + b_fc  # [..., 3072]
    gp = _new_gelu_deriv(z)  # [..., 3072]
    # (W_proj.T [768, 3072] * gp [..., 1, 3072]) @ W_fc.T [3072, 768]
    # Equivalent batched form:
    # weighted_W_fc = gp.unsqueeze(-1) * W_fc.T.unsqueeze(0) -> too large; use einsum/matmul:
    # For batch [B, 3072]: (W_proj.T [None, 768, 3072] * gp[:, None, :]) @ W_fc.T -> [B, 768, 768]
    if x.ndim == 1:
        return (W_proj.T * gp.unsqueeze(0)) @ W_fc.T
    B = x.shape[0]
    W_proj_T = W_proj.T.unsqueeze(0)  # [1, 768, 3072]
    W_fc_T = W_fc.T.unsqueeze(0).expand(B, -1, -1)  # [B, 3072, 768]
    return torch.bmm(W_proj_T * gp.unsqueeze(1), W_fc_T)


def verify_exact_mlp_jacobian(
    model: GPT2LMHeadModel, sample_inputs: torch.Tensor
) -> Dict[str, float]:
    """Verify closed-form MLP Jacobian vs torch.autograd.functional.jacobian to < 1e-5."""
    errs = {}
    with torch.no_grad():
        tr = trace_forward(model, sample_inputs[:2], record_components=True)
    for l_idx in (4, 7):
        blk = model.transformer.h[l_idx]
        max_err = 0.0
        for i in range(2):
            x = blk.ln_2(tr["after_attn"][l_idx][i, 1, :]).detach().clone()
            with torch.no_grad():
                J_closed = compute_exact_mlp_jacobian(blk, x)
            J_auto = torch.autograd.functional.jacobian(lambda inp: blk.mlp(inp), x)
            err = float((J_closed - J_auto).abs().max().item())
            max_err = max(max_err, err)
        assert max_err < 1e-5, f"MLP_{l_idx} Jacobian mismatch: {max_err}"
        errs[f"mlp_{l_idx}_max_err"] = max_err
    return errs


def verify_end_to_end_vjp(
    model: GPT2LMHeadModel,
    input_ids_1: torch.Tensor,  # [1, 2]
    Q: torch.Tensor,  # [K, 768]
    target_layer: int = 4,
) -> float:
    """Verify batched VJP Q @ d(h_L4(pos=1))/d(e_h) against exact torch.autograd.functional.jacobian."""
    J_vjp = compute_end_to_end_projected_jacobians(
        model, input_ids_1, Q[:4], target_layer=target_layer
    )[0]  # [4, 768]

    tr = model.transformer
    pos_ids = torch.arange(2, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        wpe = tr.wpe(pos_ids)
        e_h0 = tr.wte(input_ids_1[:, 0]).detach().clone().squeeze(0)  # [768]
        e_r0 = tr.wte(input_ids_1[:, 1]).detach().clone()  # [1, 768]

    def _fwd_proj(e_h_vec: torch.Tensor) -> torch.Tensor:
        h = torch.stack([e_h_vec.unsqueeze(0), e_r0], dim=1) + wpe
        for l in range(target_layer + 1):
            blk = tr.h[l]
            h = h + blk.attn(blk.ln_1(h))[0]
            h = h + blk.mlp(blk.ln_2(h))
        return Q[:4] @ h[0, 1, :]

    J_auto = torch.autograd.functional.jacobian(_fwd_proj, e_h0)  # [4, 768]
    max_err = float((J_vjp - J_auto).abs().max().item())
    assert max_err < 1e-5, f"End-to-end VJP autograd mismatch: {max_err}"
    return max_err


def compute_end_to_end_projected_jacobians(
    model: GPT2LMHeadModel,
    input_ids: torch.Tensor,  # [N, 2]
    Q: torch.Tensor,  # [K, 768]
    target_layer: int = 4,
    batch_size: int = 100,
) -> torch.Tensor:
    """Exact batched VJP returning Q @ d(h_{target_layer}[pos=1])/d(e_h) of shape [N, K, 768]."""
    tr = model.transformer
    N = input_ids.shape[0]
    K = Q.shape[0]
    out = torch.empty((N, K, 768), dtype=torch.float32)
    pos_ids = torch.arange(2, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        wpe = tr.wpe(pos_ids)

    for s in range(0, N, batch_size):
        b_ids = input_ids[s : s + batch_size]
        B = b_ids.shape[0]
        with torch.no_grad():
            e_h_base = tr.wte(b_ids[:, 0]).detach().clone()
            e_r_base = tr.wte(b_ids[:, 1]).detach().clone()
        e_h = e_h_base.requires_grad_(True)
        h = torch.stack([e_h, e_r_base], dim=1) + wpe
        for l in range(target_layer + 1):
            blk = tr.h[l]
            h = h + blk.attn(blk.ln_1(h))[0]
            h = h + blk.mlp(blk.ln_2(h))
        h_pos1 = h[:, 1, :]  # [B, 768]
        for k in range(K):
            scalar = (h_pos1 * Q[k].unsqueeze(0)).sum()
            grad = torch.autograd.grad(
                scalar, e_h, retain_graph=(k < K - 1), create_graph=False
            )[0]
            out[s : s + B, k, :] = grad.detach()
    return out


# =============================================================================
# PROBE 3.1: Entity Prototype Convergence & Graph-Distance Geometry
# =============================================================================


def _eval_proto_retrieval(
    X: torch.Tensor,  # [N, D]
    tails: np.ndarray,  # [N] entity indices in 0..1999
    valid_ent_ids: np.ndarray,  # [M] sorted valid entity indices
    ent_to_col: Dict[int, int],
    proto_mat: torch.Tensor,  # [M, D]
    sum_mat: Optional[torch.Tensor] = None,  # [2000, D] float64 for exact LOO
    cnt_arr: Optional[np.ndarray] = None,  # [2000] int64 for exact LOO
    center_vec: Optional[torch.Tensor] = None,  # [D] optional global mean to subtract
) -> Dict[str, float]:
    """Compute exact (LOO if sum_mat given, else direct) cosine, rand cosine, 1-NN acc, MRR."""
    X32 = X.to(torch.float32)
    P32 = proto_mat.to(torch.float32)
    if center_vec is not None:
        c = center_vec.to(torch.float32)
        X_use = X32 - c.unsqueeze(0)
        P_use = P32 - c.unsqueeze(0)
    else:
        X_use = X32
        P_use = P32

    X_hat = F.normalize(X_use, dim=-1)
    P_hat = F.normalize(P_use, dim=-1)

    N = X_use.shape[0]
    M = P_use.shape[0]
    cols = torch.tensor([ent_to_col[int(t)] for t in tails], dtype=torch.long)

    # Batched similarity matrix [N, M]
    own_cos_list = []
    rand_cos_list = []
    top1_hits = 0
    mrr_sum = 0.0

    bs = 512
    for s in range(0, N, bs):
        e = min(N, s + bs)
        xb = X_hat[s:e]  # [B, D]
        tb = tails[s:e]
        cb = cols[s:e]
        B = e - s
        sim = xb @ P_hat.T  # [B, M]

        if sum_mat is not None and cnt_arr is not None:
            # Exact leave-one-out prototype for own tail
            t_idx_t = torch.tensor(tb, dtype=torch.long)
            denom = torch.tensor(cnt_arr[tb] - 1, dtype=torch.float64).unsqueeze(1)
            mu_loo = ((sum_mat[t_idx_t] - X[s:e].to(torch.float64)) / denom).to(torch.float32)
            if center_vec is not None:
                mu_loo = mu_loo - center_vec.to(torch.float32).unsqueeze(0)
            mu_loo_hat = F.normalize(mu_loo, dim=-1)
            own_cos = (xb * mu_loo_hat).sum(dim=-1)  # [B]
            sim[torch.arange(B), cb] = own_cos
        else:
            own_cos = sim[torch.arange(B), cb]

        rand_cos = (sim.sum(dim=1) - own_cos) / float(M - 1)
        ranks = (sim > own_cos.unsqueeze(1)).sum(dim=1)  # 0-indexed
        top1_hits += int((ranks == 0).sum().item())
        mrr_sum += float((1.0 / (ranks.float() + 1.0)).sum().item())
        own_cos_list.append(own_cos)
        rand_cos_list.append(rand_cos)

    own_all = torch.cat(own_cos_list)
    rand_all = torch.cat(rand_cos_list)
    return {
        "cos_own": _r(float(own_all.mean().item())),
        "cos_own_std": _r(float(own_all.std().item())),
        "cos_rand": _r(float(rand_all.mean().item())),
        "acc_1nn": _r(top1_hits / float(N)),
        "mrr": _r(mrr_sum / float(N)),
    }


def _transe_offset_consistency(
    E: torch.Tensor,  # [2000, D]
    id_edges: List[Tuple[str, str, str]],
) -> Dict[str, float]:
    """Exact within-relation vs across-relation pairwise cosine of offset vectors E[t] - E[h]."""
    by_r: Dict[str, List[Tuple[int, int]]] = {}
    for h, r, t in id_edges:
        by_r.setdefault(r, []).append((_entity_idx(h), _entity_idx(t)))

    sum_all = torch.zeros(E.shape[1], dtype=torch.float64)
    n_all = 0
    within_sum = 0.0
    within_pairs = 0

    for r, pairs in sorted(by_r.items()):
        if len(pairs) < 2:
            continue
        h_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        t_idx = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        d = (E[t_idx] - E[h_idx]).to(torch.float64)
        d_hat = d / (d.norm(dim=-1, keepdim=True) + 1e-12)
        s_r = d_hat.sum(dim=0)
        n_r = len(pairs)
        # sum_{i != j} <u_i, u_j> = ||sum u_i||^2 - n_r
        within_sum += float(torch.dot(s_r, s_r).item()) - float(n_r)
        within_pairs += n_r * (n_r - 1)
        sum_all += s_r
        n_all += n_r

    total_sum = float(torch.dot(sum_all, sum_all).item()) - float(n_all)
    total_pairs = n_all * (n_all - 1)
    across_sum = total_sum - within_sum
    across_pairs = total_pairs - within_pairs

    return {
        "within_r_cos": _r(within_sum / max(within_pairs, 1)),
        "across_r_cos": _r(across_sum / max(across_pairs, 1)),
        "gap": _r((within_sum / max(within_pairs, 1)) - (across_sum / max(across_pairs, 1))),
        "n_edges": int(n_all),
    }


def _eval_relation_linear_maps(
    E_in: torch.Tensor,  # [2000, D]
    E_out: torch.Tensor,  # [2000, D]
    selected_rels: List[str],
    id_by_r: Dict[str, List[Tuple[str, str, str]]],
    ood_by_r: Dict[str, List[Tuple[str, str, str]]],
    valid_ent_ids: np.ndarray,
    ent_to_col: Dict[int, int],
    seed: int,
) -> Dict[str, Any]:
    """Fit ridge affine map x -> W_r x + b_r (and TransE baseline x -> x + mean_delta_r)
    on 75% of id_atomic edges for 30 relations; evaluate on 25% held-out id_atomic & ood_atomic."""
    rng = np.random.default_rng(seed)
    E_in64 = E_in.to(torch.float64)
    E_out64 = E_out.to(torch.float64)

    # Centered normalized output gallery for retrieval across all valid entities
    valid_t = torch.tensor(valid_ent_ids, dtype=torch.long)
    G_out = E_out64[valid_t]  # [M, D]
    g_mean = G_out.mean(dim=0, keepdim=True)
    G_out_c = G_out - g_mean
    G_out_hat = F.normalize(G_out_c, dim=-1)  # [M, D]
    M = G_out.shape[0]

    alphas = [0.01, 0.05, 0.2, 1.0, 5.0]
    same_space = bool(torch.equal(E_in, E_out))

    def _score_preds(preds: torch.Tensor, t_indices: List[int]) -> Dict[str, List[float]]:
        if not t_indices:
            return {"cos_raw": [], "cos_cen": [], "rand_cen": [], "top1": [], "top10": [], "mrr": []}
        t_t = torch.tensor(t_indices, dtype=torch.long)
        y_true = E_out64[t_t]  # [N, D]
        cos_raw = F.cosine_similarity(preds, y_true, dim=-1)

        p_c = preds - g_mean
        p_hat = F.normalize(p_c, dim=-1)
        sim = p_hat @ G_out_hat.T  # [N, M]
        cols = torch.tensor([ent_to_col[int(ti)] for ti in t_indices], dtype=torch.long)
        own = sim[torch.arange(len(t_indices)), cols]
        rand = (sim.sum(dim=1) - own) / float(M - 1)
        ranks = (sim > own.unsqueeze(1)).sum(dim=1)
        return {
            "cos_raw": cos_raw.tolist(),
            "cos_cen": own.tolist(),
            "rand_cen": rand.tolist(),
            "top1": (ranks == 0).float().tolist(),
            "top10": (ranks < 10).float().tolist(),
            "mrr": (1.0 / (ranks.float() + 1.0)).tolist(),
        }

    acc_id_lin = {k: [] for k in ("cos_raw", "cos_cen", "rand_cen", "top1", "top10", "mrr")}
    acc_ood_lin = {k: [] for k in ("cos_raw", "cos_cen", "rand_cen", "top1", "top10", "mrr")}
    acc_id_transe = {k: [] for k in ("cos_raw", "cos_cen", "rand_cen", "top1", "top10", "mrr")}
    acc_ood_transe = {k: [] for k in ("cos_raw", "cos_cen", "rand_cen", "top1", "top10", "mrr")}
    chosen_alphas = []

    for r in selected_rels:
        edges_id = [(_entity_idx(h), _entity_idx(t)) for h, _, t in id_by_r[r] if _entity_idx(t) in ent_to_col]
        edges_ood = [(_entity_idx(h), _entity_idx(t)) for h, _, t in ood_by_r.get(r, []) if _entity_idx(t) in ent_to_col]
        perm = rng.permutation(len(edges_id))
        n_tr = int(round(0.75 * len(edges_id)))
        tr_e = [edges_id[i] for i in perm[:n_tr]]
        te_e = [edges_id[i] for i in perm[n_tr:]]

        X_tr = E_in64[torch.tensor([h for h, _ in tr_e], dtype=torch.long)]
        Y_tr = E_out64[torch.tensor([t for _, t in tr_e], dtype=torch.long)]
        X_te = E_in64[torch.tensor([h for h, _ in te_e], dtype=torch.long)]
        t_te = [t for _, t in te_e]

        x_mu = X_tr.mean(dim=0, keepdim=True)
        y_mu = Y_tr.mean(dim=0, keepdim=True)
        Xc = X_tr - x_mu
        Yc = Y_tr - y_mu

        # Select ridge alpha via exact fast 4-fold inner CV in dual space
        K_full = Xc @ Xc.T  # [n_tr, n_tr]
        tr_scale = float(torch.trace(K_full).item()) / float(n_tr) + 1e-12
        best_alpha = alphas[0]
        best_val = -1e9
        folds = np.array_split(np.arange(n_tr), 4)
        for alpha in alphas:
            lam = alpha * tr_scale
            cos_sum = 0.0
            for f_idx in range(4):
                va = folds[f_idx]
                tr_i = np.concatenate([folds[j] for j in range(4) if j != f_idx])
                K_sub = K_full[np.ix_(tr_i, tr_i)].clone()
                K_sub[np.arange(len(tr_i)), np.arange(len(tr_i))] += lam
                dual_w = torch.linalg.solve(K_sub, Yc[tr_i])
                pred_va = K_full[np.ix_(va, tr_i)] @ dual_w + y_mu
                cos_sum += float(F.cosine_similarity(pred_va - g_mean, Y_tr[va] - g_mean, dim=-1).sum().item())
            if cos_sum > best_val:
                best_val = cos_sum
                best_alpha = alpha
        chosen_alphas.append(best_alpha)

        lam = best_alpha * tr_scale
        K_reg = K_full.clone()
        K_reg[np.arange(n_tr), np.arange(n_tr)] += lam
        dual_W = torch.linalg.solve(K_reg, Yc)  # [n_tr, D]

        pred_te = ((X_te - x_mu) @ Xc.T) @ dual_W + y_mu
        st_id = _score_preds(pred_te, t_te)
        for k in acc_id_lin:
            acc_id_lin[k].extend(st_id[k])

        if same_space:
            mean_delta = (Y_tr - X_tr).mean(dim=0, keepdim=True)
            st_te_transe = _score_preds(X_te + mean_delta, t_te)
            for k in acc_id_transe:
                acc_id_transe[k].extend(st_te_transe[k])

        if edges_ood:
            X_ood = E_in64[torch.tensor([h for h, _ in edges_ood], dtype=torch.long)]
            t_ood = [t for _, t in edges_ood]
            pred_ood = ((X_ood - x_mu) @ Xc.T) @ dual_W + y_mu
            st_ood = _score_preds(pred_ood, t_ood)
            for k in acc_ood_lin:
                acc_ood_lin[k].extend(st_ood[k])
            if same_space:
                st_ood_transe = _score_preds(X_ood + mean_delta, t_ood)
                for k in acc_ood_transe:
                    acc_ood_transe[k].extend(st_ood_transe[k])

    def _pack(d: Dict[str, List[float]]) -> Dict[str, Any]:
        return {
            "n_eval": len(d["top1"]),
            **{k: _agg(v) for k, v in d.items()},
        }

    out = {
        "n_relations": len(selected_rels),
        "mean_selected_alpha": _r(float(np.mean(chosen_alphas)), 4),
        "ridge_affine_id_heldout": _pack(acc_id_lin),
        "ridge_affine_ood_heldout": _pack(acc_ood_lin),
    }
    if same_space:
        out["transe_id_heldout"] = _pack(acc_id_transe)
        out["transe_ood_heldout"] = _pack(acc_ood_transe)
    return out


def _top_k_jaccard_pairs(A: torch.Tensor, B: torch.Tensor, k: int = 50) -> float:
    topA = torch.topk(A, k=k, dim=-1).indices.numpy()
    topB = torch.topk(B, k=k, dim=-1).indices.numpy()
    vals = []
    for i in range(topA.shape[0]):
        sA = set(topA[i].tolist())
        sB = set(topB[i].tolist())
        vals.append(len(sA & sB) / float(len(sA | sB)))
    return float(np.mean(vals))


@torch.no_grad()
def run_probe_31_prototypes_and_graph_geometry(
    model: GPT2LMHeadModel,
    ds: Dict[str, Any],
    vocab: Dict[str, int],
    ent_start: int,
    ent_end: int,
    seed: int = 0,
) -> Dict[str, Any]:
    """Probe 3.1: Full-graph entity prototype convergence (L0..L7) + graph-distance & W_r/TransE."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_layer = len(model.transformer.h)
    id_edges = sorted(ds["id_atomic_set"])
    ood_edges = sorted(ds["ood_atomic_set"])

    # --- Pass 1: Accumulate exact full-graph ID entity prototypes across ALL id_atomic edges ---
    sum_h = torch.zeros((n_layer, 2000, 768), dtype=torch.float64)
    sum_act = torch.zeros((n_layer, 2000, 3072), dtype=torch.float64)
    cnt = np.zeros(2000, dtype=np.int64)

    inp_all_id, _ = encode_1hop(id_edges, vocab)
    tails_all_id = np.array([_entity_idx(t) for _, _, t in id_edges], dtype=np.int64)

    bs = 512
    N_all = len(id_edges)
    for s in range(0, N_all, bs):
        e = min(N_all, s + bs)
        tr = trace_forward(model, inp_all_id[s:e], record_h_act=True, record_components=True)
        tb = torch.tensor(tails_all_id[s:e], dtype=torch.long)
        np.add.at(cnt, tails_all_id[s:e], 1)
        for l in range(n_layer):
            sum_h[l].index_add_(0, tb, tr["after_mlp"][l][:, 1, :].to(torch.float64))
            sum_act[l].index_add_(0, tb, tr["h_acts"][l][:, 1, :].to(torch.float64))

    valid_ent_ids = np.where(cnt >= 5)[0]
    ent_to_col = {int(e): i for i, e in enumerate(valid_ent_ids.tolist())}
    valid_t = torch.tensor(valid_ent_ids, dtype=torch.long)
    cnt_t = torch.tensor(cnt[valid_ent_ids], dtype=torch.float64).unsqueeze(1)

    mu_h_valid = [
        (sum_h[l, valid_t] / cnt_t).to(torch.float32) for l in range(n_layer)
    ]  # each [M, 768]
    mu_act_valid = [
        (sum_act[l, valid_t] / cnt_t).to(torch.float32) for l in range(n_layer)
    ]  # each [M, 3072]

    # Full 2000-row prototype tensor at L4 (for valid entities; fallback to 0 if any entity <5)
    cnt_safe = torch.tensor(np.maximum(cnt, 1), dtype=torch.float64).unsqueeze(1)
    mu_h_all_L4 = (sum_h[4] / cnt_safe).to(torch.float32)  # [2000, 768]

    # --- Pass 2: Stratified ID eval (2 edges per valid entity, ~4000 edges) + ALL valid OOD edges ---
    by_tail_id: Dict[int, List[int]] = {}
    for idx_e, t_i in enumerate(tails_all_id.tolist()):
        if t_i in ent_to_col:
            by_tail_id.setdefault(t_i, []).append(idx_e)

    eval_id_indices: List[int] = []
    for t_i in valid_ent_ids.tolist():
        idxs = by_tail_id[t_i]
        pick = rng.choice(idxs, size=min(2, len(idxs)), replace=False).tolist()
        eval_id_indices.extend(pick)
    eval_id_edges = [id_edges[i] for i in eval_id_indices]
    eval_id_tails = np.array([_entity_idx(t) for _, _, t in eval_id_edges], dtype=np.int64)

    eval_ood_edges = [e for e in ood_edges if _entity_idx(e[2]) in ent_to_col]
    eval_ood_tails = np.array([_entity_idx(t) for _, _, t in eval_ood_edges], dtype=np.int64)

    inp_ev_id, _ = encode_1hop(eval_id_edges, vocab)
    inp_ev_ood, _ = encode_1hop(eval_ood_edges, vocab)

    def _collect_eval_reps(inp: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        hs = [[] for _ in range(n_layer)]
        acts = [[] for _ in range(n_layer)]
        for s in range(0, inp.shape[0], bs):
            tr = trace_forward(model, inp[s : s + bs], record_h_act=True, record_components=True)
            for l in range(n_layer):
                hs[l].append(tr["after_mlp"][l][:, 1, :].clone())
                acts[l].append(tr["h_acts"][l][:, 1, :].clone())
        return [torch.cat(x, dim=0) for x in hs], [torch.cat(x, dim=0) for x in acts]

    id_h_eval, id_act_eval = _collect_eval_reps(inp_ev_id)
    ood_h_eval, ood_act_eval = _collect_eval_reps(inp_ev_ood)

    W_ent = model.transformer.wte.weight[ent_start:ent_end].detach().clone()  # [2000, 768]
    W_ent_valid = W_ent[valid_t]
    W_ent_c = W_ent_valid - W_ent_valid.mean(dim=0, keepdim=True)
    ln_f = model.transformer.ln_f

    proto_per_layer = []
    for l in range(n_layer):
        g_h = mu_h_valid[l].mean(dim=0)
        g_act = mu_act_valid[l].mean(dim=0)

        id_h_raw = _eval_proto_retrieval(
            id_h_eval[l], eval_id_tails, valid_ent_ids, ent_to_col, mu_h_valid[l], sum_h[l], cnt, None
        )
        id_h_cen = _eval_proto_retrieval(
            id_h_eval[l], eval_id_tails, valid_ent_ids, ent_to_col, mu_h_valid[l], sum_h[l], cnt, g_h
        )
        ood_h_raw = _eval_proto_retrieval(
            ood_h_eval[l], eval_ood_tails, valid_ent_ids, ent_to_col, mu_h_valid[l], None, None, None
        )
        ood_h_cen = _eval_proto_retrieval(
            ood_h_eval[l], eval_ood_tails, valid_ent_ids, ent_to_col, mu_h_valid[l], None, None, g_h
        )

        id_act_raw = _eval_proto_retrieval(
            id_act_eval[l], eval_id_tails, valid_ent_ids, ent_to_col, mu_act_valid[l], sum_act[l], cnt, None
        )
        id_act_cen = _eval_proto_retrieval(
            id_act_eval[l], eval_id_tails, valid_ent_ids, ent_to_col, mu_act_valid[l], sum_act[l], cnt, g_act
        )
        ood_act_raw = _eval_proto_retrieval(
            ood_act_eval[l], eval_ood_tails, valid_ent_ids, ent_to_col, mu_act_valid[l], None, None, None
        )
        ood_act_cen = _eval_proto_retrieval(
            ood_act_eval[l], eval_ood_tails, valid_ent_ids, ent_to_col, mu_act_valid[l], None, None, g_act
        )

        # Alignment of mu_id(t; L) with wte[t] and inter-entity prototype cosines
        mu_l = mu_h_valid[l]
        mu_l_c = mu_l - g_h.unsqueeze(0)
        mu_l_ln = ln_f(mu_l)
        mu_l_ln_c = mu_l_ln - mu_l_ln.mean(dim=0, keepdim=True)

        cos_mu_et_raw = float(F.cosine_similarity(mu_l, W_ent_valid, dim=-1).mean().item())
        cos_mu_et_cen = float(F.cosine_similarity(mu_l_c, W_ent_c, dim=-1).mean().item())
        cos_ln_mu_et_raw = float(F.cosine_similarity(mu_l_ln, W_ent_valid, dim=-1).mean().item())
        cos_ln_mu_et_cen = float(F.cosine_similarity(mu_l_ln_c, W_ent_c, dim=-1).mean().item())

        # Unrelated prototype cosine: exact mean over all t != t'
        M = mu_l.shape[0]
        u_raw = F.normalize(mu_l, dim=-1)
        s_raw = u_raw.sum(dim=0)
        inter_raw = (float(torch.dot(s_raw, s_raw).item()) - M) / float(M * (M - 1))

        u_cen = F.normalize(mu_l_c, dim=-1)
        s_cen = u_cen.sum(dim=0)
        inter_cen = (float(torch.dot(s_cen, s_cen).item()) - M) / float(M * (M - 1))

        # Unrelated cos(mu_id(t; L), e_{t'})
        ew_raw = F.normalize(W_ent_valid, dim=-1)
        sim_mu_w = u_raw @ ew_raw.T
        cos_mu_et_rand = float((sim_mu_w.sum() - sim_mu_w.diag().sum()).item()) / float(M * (M - 1))

        proto_per_layer.append(
            {
                "layer": l,
                "h_L": {
                    "id_loo_raw": id_h_raw,
                    "id_loo_centered": id_h_cen,
                    "ood_to_id_raw": ood_h_raw,
                    "ood_to_id_centered": ood_h_cen,
                },
                "h_act": {
                    "id_loo_raw": id_act_raw,
                    "id_loo_centered": id_act_cen,
                    "ood_to_id_raw": ood_act_raw,
                    "ood_to_id_centered": ood_act_cen,
                },
                "proto_vs_wte": {
                    "cos_mu_et_raw": _r(cos_mu_et_raw),
                    "cos_mu_et_centered": _r(cos_mu_et_cen),
                    "cos_mu_et_rand_raw": _r(cos_mu_et_rand),
                    "cos_ln_f_mu_et_raw": _r(cos_ln_mu_et_raw),
                    "cos_ln_f_mu_et_centered": _r(cos_ln_mu_et_cen),
                    "inter_proto_cos_raw": _r(inter_raw),
                    "inter_proto_cos_centered": _r(inter_cen),
                },
            }
        )

    # --- Part 2: Graph-distance geometry in wte and L4 entity prototypes ---
    adj_1hop: Dict[int, set] = {i: set() for i in range(2000)}
    dir_1hop_pairs: List[Tuple[int, int]] = []
    for h, _, t in id_edges:
        hi, ti = _entity_idx(h), _entity_idx(t)
        if hi != ti:
            adj_1hop[hi].add(ti)
            dir_1hop_pairs.append((hi, ti))

    # Sample 5000 1-hop, 5000 2-hop (not 1-hop), 5000 random (not 1-hop or 2-hop)
    p1_idx = rng.choice(len(dir_1hop_pairs), size=min(5000, len(dir_1hop_pairs)), replace=False)
    pairs_1hop = [dir_1hop_pairs[i] for i in p1_idx.tolist()]

    pairs_2hop: List[Tuple[int, int]] = []
    valid_list = valid_ent_ids.tolist()
    while len(pairs_2hop) < 5000:
        u = int(rng.choice(valid_list))
        nbrs = list(adj_1hop[u])
        if not nbrs:
            continue
        b = int(rng.choice(nbrs))
        nbrs2 = list(adj_1hop[b])
        if not nbrs2:
            continue
        v = int(rng.choice(nbrs2))
        if v != u and v not in adj_1hop[u] and v in ent_to_col:
            pairs_2hop.append((u, v))

    pairs_rand: List[Tuple[int, int]] = []
    while len(pairs_rand) < 5000:
        u = int(rng.choice(valid_list))
        v = int(rng.choice(valid_list))
        if u == v or v in adj_1hop[u]:
            continue
        # Check not 2-hop
        if any(v in adj_1hop[b] for b in adj_1hop[u]):
            continue
        pairs_rand.append((u, v))

    def _pair_cos_stats(E: torch.Tensor, pairs: List[Tuple[int, int]]) -> Dict[str, float]:
        u = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        v = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        raw = F.cosine_similarity(E[u], E[v], dim=-1)
        Ec = E - E[valid_t].mean(dim=0, keepdim=True)
        cen = F.cosine_similarity(Ec[u], Ec[v], dim=-1)
        return {
            "raw_mean": _r(float(raw.mean().item())),
            "raw_std": _r(float(raw.std().item())),
            "cen_mean": _r(float(cen.mean().item())),
            "cen_std": _r(float(cen.std().item())),
        }

    graph_dist_geom = {
        "wte": {
            "1hop_neighbors": _pair_cos_stats(W_ent, pairs_1hop),
            "2hop_neighbors": _pair_cos_stats(W_ent, pairs_2hop),
            "random_non_neighbors": _pair_cos_stats(W_ent, pairs_rand),
            "pca_spectrum": _matrix_pca_stats(W_ent_valid),
        },
        "L4_proto": {
            "1hop_neighbors": _pair_cos_stats(mu_h_all_L4, pairs_1hop),
            "2hop_neighbors": _pair_cos_stats(mu_h_all_L4, pairs_2hop),
            "random_non_neighbors": _pair_cos_stats(mu_h_all_L4, pairs_rand),
            "pca_spectrum": _matrix_pca_stats(mu_h_valid[4]),
        },
    }

    # --- Edge-pair geometry at L4 (h_L4 & MLP_4 h_act Top-50 Jaccard) ---
    by_h: Dict[str, List[int]] = {}
    by_r: Dict[str, List[int]] = {}
    by_t: Dict[str, List[int]] = {}
    for idx_e, (h, r, t) in enumerate(id_edges):
        by_h.setdefault(h, []).append(idx_e)
        by_r.setdefault(r, []).append(idx_e)
        by_t.setdefault(t, []).append(idx_e)

    def _sample_edge_pairs(group_dict: Dict[str, List[int]], n_pairs: int, filter_fn) -> List[Tuple[int, int]]:
        keys = [k for k, v in group_dict.items() if len(v) >= 2]
        out_p = []
        tries = 0
        while len(out_p) < n_pairs and tries < n_pairs * 20:
            tries += 1
            k = keys[int(rng.integers(len(keys)))]
            arr = group_dict[k]
            i1, i2 = rng.choice(arr, size=2, replace=False).tolist()
            if filter_fn(id_edges[i1], id_edges[i2]):
                out_p.append((i1, i2))
        return out_p

    ep_same_t = _sample_edge_pairs(by_t, 1500, lambda a, b: a[0] != b[0] and a[1] != b[1])
    ep_same_h = _sample_edge_pairs(by_h, 1500, lambda a, b: a[1] != b[1] and a[2] != b[2])
    ep_same_r = _sample_edge_pairs(by_r, 1500, lambda a, b: a[0] != b[0] and a[2] != b[2])

    ep_chain = []
    h_keys = list(by_h.keys())
    while len(ep_chain) < 1500:
        b_ent = h_keys[int(rng.integers(len(h_keys)))]
        if b_ent not in by_t or not by_h[b_ent]:
            continue
        i1 = int(rng.choice(by_t[b_ent]))
        i2 = int(rng.choice(by_h[b_ent]))
        if id_edges[i1][0] != id_edges[i2][2]:
            ep_chain.append((i1, i2))

    ep_rand = []
    while len(ep_rand) < 1500:
        i1 = int(rng.integers(N_all))
        i2 = int(rng.integers(N_all))
        a, b = id_edges[i1], id_edges[i2]
        if a[0] != b[0] and a[1] != b[1] and a[2] != b[2] and a[2] != b[0]:
            ep_rand.append((i1, i2))

    uniq_edge_idxs = sorted(
        {i for grp in (ep_same_t, ep_same_h, ep_same_r, ep_chain, ep_rand) for pair in grp for i in pair}
    )
    eidx_to_local = {orig: loc for loc, orig in enumerate(uniq_edge_idxs)}
    inp_ep, _ = encode_1hop([id_edges[i] for i in uniq_edge_idxs], vocab)
    h4_list, act4_list = [], []
    for s in range(0, inp_ep.shape[0], bs):
        tr = trace_forward(model, inp_ep[s : s + bs], record_h_act=True, record_components=True)
        h4_list.append(tr["after_mlp"][4][:, 1, :].clone())
        act4_list.append(tr["h_acts"][4][:, 1, :].clone())
    H4_ep = torch.cat(h4_list, dim=0)
    A4_ep = torch.cat(act4_list, dim=0)
    H4_ep_c = H4_ep - H4_ep.mean(dim=0, keepdim=True)
    A4_ep_c = A4_ep - A4_ep.mean(dim=0, keepdim=True)

    edge_pair_geom = {}
    for gname, plist in (
        ("same_tail", ep_same_t),
        ("same_head", ep_same_h),
        ("same_relation", ep_same_r),
        ("one_hop_chain", ep_chain),
        ("random_edges", ep_rand),
    ):
        u = torch.tensor([eidx_to_local[a] for a, _ in plist], dtype=torch.long)
        v = torch.tensor([eidx_to_local[b] for _, b in plist], dtype=torch.long)
        edge_pair_geom[gname] = {
            "n_pairs": len(plist),
            "h_L4_cos_raw": _r(float(F.cosine_similarity(H4_ep[u], H4_ep[v], dim=-1).mean().item())),
            "h_L4_cos_cen": _r(float(F.cosine_similarity(H4_ep_c[u], H4_ep_c[v], dim=-1).mean().item())),
            "h_act4_cos_raw": _r(float(F.cosine_similarity(A4_ep[u], A4_ep[v], dim=-1).mean().item())),
            "h_act4_cos_cen": _r(float(F.cosine_similarity(A4_ep_c[u], A4_ep_c[v], dim=-1).mean().item())),
            "h_act4_top50_jaccard": _r(_top_k_jaccard_pairs(A4_ep[u], A4_ep[v], k=50)),
        }

    # --- Part 3: TransE vs Relation-Specific Linear Map W_r ---
    id_by_r: Dict[str, List[Tuple[str, str, str]]] = {}
    ood_by_r: Dict[str, List[Tuple[str, str, str]]] = {}
    for e in id_edges:
        id_by_r.setdefault(e[1], []).append(e)
    for e in ood_edges:
        ood_by_r.setdefault(e[1], []).append(e)

    cand_rels = sorted([r for r, lst in id_by_r.items() if len(lst) >= 150 and len(ood_by_r.get(r, [])) >= 5])
    if len(cand_rels) < 30:
        cand_rels = sorted([r for r, lst in id_by_r.items() if len(lst) >= 150])
    sel_idx = rng.choice(len(cand_rels), size=min(30, len(cand_rels)), replace=False)
    selected_30_rels = sorted([cand_rels[i] for i in sel_idx.tolist()])

    transe_vs_wr = {
        "transe_offset_consistency": {
            "wte": _transe_offset_consistency(W_ent, id_edges),
            "L4_proto": _transe_offset_consistency(mu_h_all_L4, id_edges),
        },
        "relation_linear_map_30rels": {
            "selected_relations": selected_30_rels,
            "wte_to_wte": _eval_relation_linear_maps(
                W_ent, W_ent, selected_30_rels, id_by_r, ood_by_r, valid_ent_ids, ent_to_col, seed + 11
            ),
            "L4_to_L4": _eval_relation_linear_maps(
                mu_h_all_L4, mu_h_all_L4, selected_30_rels, id_by_r, ood_by_r, valid_ent_ids, ent_to_col, seed + 12
            ),
            "wte_to_L4": _eval_relation_linear_maps(
                W_ent, mu_h_all_L4, selected_30_rels, id_by_r, ood_by_r, valid_ent_ids, ent_to_col, seed + 13
            ),
        },
    }

    elapsed = round(time.time() - t0, 2)
    return {
        "elapsed_sec": elapsed,
        "n_total_id_edges": N_all,
        "n_valid_entities": int(len(valid_ent_ids)),
        "min_in_degree_valid": int(cnt[valid_ent_ids].min()),
        "mean_in_degree_valid": _r(float(cnt[valid_ent_ids].mean()), 3),
        "n_eval_id_edges": len(eval_id_edges),
        "n_eval_ood_edges": len(eval_ood_edges),
        "prototype_convergence_per_layer": proto_per_layer,
        "graph_distance_geometry": graph_dist_geom,
        "edge_pair_geometry_L4": edge_pair_geom,
        "transe_vs_linear_operator": transe_vs_wr,
    }


# =============================================================================
# PROBE 3.2: Exact Relation-Conditioned MLP Jacobian & End-to-End Hop-1 Jacobian
# =============================================================================


def build_jacobian_bundle(ds: Dict[str, Any], seed: int = 0) -> Dict[str, Any]:
    """Deterministically select 20 relations x 15 ID heads (300) + 5 OOD heads (100) + 15 2-hop paths (300)."""
    rng = np.random.default_rng(seed + 302)
    id_by_r: Dict[str, List[Tuple[str, str, str]]] = {}
    ood_by_r: Dict[str, List[Tuple[str, str, str]]] = {}
    for e in sorted(ds["id_atomic_set"]):
        id_by_r.setdefault(e[1], []).append(e)
    for e in sorted(ds["ood_atomic_set"]):
        ood_by_r.setdefault(e[1], []).append(e)

    # Also group valid 2-hop ID-ID paths by r2
    twohop_by_r2: Dict[str, List[Tuple[str, str, str, str, str]]] = {}
    for item in ds["by_type"]["test_inferred_iid"]:
        parts = item["target_text"].strip().strip("><").split("><")
        h, r1, r2, t = parts[0], parts[1], parts[2], parts[3]
        b = ds["atomic_dict"][(h, r1)]
        twohop_by_r2.setdefault(r2, []).append((h, r1, r2, b, t))

    # Augment from id_in / id_out if any relation has < 15 test_iid paths
    for r2, lst in id_by_r.items():
        if len(twohop_by_r2.get(r2, [])) < 20:
            cur = set(twohop_by_r2.get(r2, []))
            for b, _, t in lst:
                for h, r1 in ds["id_in"].get(b, []):
                    cand = (h, r1, r2, b, t)
                    if cand not in cur:
                        cur.add(cand)
                        twohop_by_r2.setdefault(r2, []).append(cand)
                    if len(twohop_by_r2[r2]) >= 40:
                        break
                if len(twohop_by_r2[r2]) >= 40:
                    break

    eligible = sorted(
        [
            r
            for r in id_by_r
            if len(id_by_r[r]) >= 15 and len(ood_by_r.get(r, [])) >= 5 and len(twohop_by_r2.get(r, [])) >= 15
        ]
    )
    assert len(eligible) >= 20, f"Only {len(eligible)} eligible relations for Jacobian probe"
    pick_r = sorted([eligible[i] for i in rng.choice(len(eligible), size=20, replace=False).tolist()])

    id_edges_300: List[Tuple[str, str, str]] = []
    ood_edges_100: List[Tuple[str, str, str]] = []
    twohop_300: List[Tuple[str, str, str, str, str]] = []
    id_edges_e2e_200: List[Tuple[str, str, str]] = []
    ood_edges_e2e_60: List[Tuple[str, str, str]] = []

    for r in pick_r:
        id_lst = id_by_r[r]
        idx_id = rng.choice(len(id_lst), size=15, replace=False).tolist()
        sel_id = [id_lst[i] for i in idx_id]
        id_edges_300.extend(sel_id)
        id_edges_e2e_200.extend(sel_id[:10])

        ood_lst = ood_by_r[r]
        idx_ood = rng.choice(len(ood_lst), size=5, replace=False).tolist()
        sel_ood = [ood_lst[i] for i in idx_ood]
        ood_edges_100.extend(sel_ood)
        ood_edges_e2e_60.extend(sel_ood[:3])

        th_lst = twohop_by_r2[r]
        idx_th = rng.choice(len(th_lst), size=15, replace=False).tolist()
        twohop_300.extend([th_lst[i] for i in idx_th])

    return {
        "relations": pick_r,
        "id_edges_300": id_edges_300,
        "ood_edges_100": ood_edges_100,
        "twohop_300": twohop_300,
        "id_edges_e2e_200": id_edges_e2e_200,
        "ood_edges_e2e_60": ood_edges_e2e_60,
    }


def _jacobian_block_cosine_stats(
    J_flat: torch.Tensor,  # [N_rel * per_rel, F]
    n_rel: int,
    per_rel: int,
) -> Dict[str, float]:
    """Exact within-relation vs across-relation cosine (both raw and mean-centered)."""
    N = n_rel * per_rel
    assert J_flat.shape[0] == N

    def _compute(M: torch.Tensor) -> Tuple[float, float]:
        U = F.normalize(M, dim=-1)
        G = U @ U.T  # [N, N]
        rel_ids = torch.arange(n_rel).repeat_interleave(per_rel)
        same = rel_ids.unsqueeze(0) == rel_ids.unsqueeze(1)
        eye = torch.eye(N, dtype=torch.bool)
        w_mask = same & (~eye)
        a_mask = ~same
        return float(G[w_mask].mean().item()), float(G[a_mask].mean().item())

    raw_w, raw_a = _compute(J_flat)
    J_cen = J_flat - J_flat.mean(dim=0, keepdim=True)
    cen_w, cen_a = _compute(J_cen)
    return {
        "raw_within_r": _r(raw_w),
        "raw_across_r": _r(raw_a),
        "raw_gap": _r(raw_w - raw_a),
        "centered_within_r": _r(cen_w),
        "centered_across_r": _r(cen_a),
        "centered_gap": _r(cen_w - cen_a),
    }


def _cross_jacobian_alignment(
    J_query: torch.Tensor,  # [n_rel * q_per_rel, F]
    J_ref_means: torch.Tensor,  # [n_rel, F]
    ref_global_mean: torch.Tensor,  # [1, F]
    query_global_mean: Optional[torch.Tensor],  # if None, subtract ref_global_mean
    n_rel: int,
    q_per_rel: int,
) -> Dict[str, float]:
    """Centered cosine & 20-way relation retrieval accuracy between query Jacobians and reference relation means."""
    R_c = F.normalize(J_ref_means - ref_global_mean, dim=-1)  # [n_rel, F]
    q_mean = ref_global_mean if query_global_mean is None else query_global_mean
    Q_c = F.normalize(J_query - q_mean, dim=-1)  # [N, F]
    sim = Q_c @ R_c.T  # [N, n_rel]
    rel_idx = torch.arange(n_rel).repeat_interleave(q_per_rel)
    own = sim[torch.arange(sim.shape[0]), rel_idx]
    rand = (sim.sum(dim=1) - own) / float(n_rel - 1)
    acc = float((sim.argmax(dim=1) == rel_idx).float().mean().item())
    return {
        "centered_cos_same_r": _r(float(own.mean().item())),
        "centered_cos_diff_r": _r(float(rand.mean().item())),
        "centered_gap": _r(float((own - rand).mean().item())),
        "rel_20way_acc": _r(acc),
    }


def _evaluate_mlp_layer_jacobians(
    block,
    x_id: torch.Tensor,  # [300, 768]
    y_id: torch.Tensor,  # [300, 768]
    x_ood: torch.Tensor,  # [100, 768]
    y_ood: torch.Tensor,  # [100, 768]
    x_2hop: Optional[torch.Tensor] = None,  # [300, 768]
    n_rel: int = 20,
) -> Dict[str, Any]:
    """Compute exact J_MLP statistics, effective rank, and M1 linear-approximation fidelity."""
    with torch.no_grad():
        # Compute Jacobians in mini-batches of 50 to keep peak memory tiny
        def _batched_jac(X: torch.Tensor) -> torch.Tensor:
            parts = []
            for s in range(0, X.shape[0], 50):
                parts.append(compute_exact_mlp_jacobian(block, X[s : s + 50]))
            return torch.cat(parts, dim=0)  # [N, 768, 768]

        J_id = _batched_jac(x_id)  # [300, 768, 768]
        J_id_flat = J_id.reshape(300, -1)
        id_cos = _jacobian_block_cosine_stats(J_id_flat, n_rel=n_rel, per_rel=15)

        J_id_global = J_id.mean(dim=0)  # [768, 768]
        J_id_rel_means = J_id.reshape(n_rel, 15, 768, 768).mean(dim=1)  # [20, 768, 768]

        # Spectral stats on 40 individual ID Jacobians (2 per relation) & all 20 relation means (raw & centered)
        indiv_stats = []
        for r in range(n_rel):
            for h_i in range(2):
                sv = torch.linalg.svdvals(J_id[r * 15 + h_i]).numpy()
                indiv_stats.append(_spectral_stats_from_sv(sv))

        relmean_stats = [
            _spectral_stats_from_sv(torch.linalg.svdvals(J_id_rel_means[r]).numpy())
            for r in range(n_rel)
        ]
        relmean_cen_stats = [
            _spectral_stats_from_sv(torch.linalg.svdvals(J_id_rel_means[r] - J_id_global).numpy())
            for r in range(n_rel)
        ]

        def _avg_dict(lst: List[Dict[str, float]]) -> Dict[str, float]:
            return {k: _r(float(np.mean([d[k] for d in lst])), 4) for k in lst[0]}

        # M1 Relation-conditioned linear approximation fidelity: 10 train heads -> 5 held-out ID heads + 5 OOD heads
        x_id_r = x_id.reshape(n_rel, 15, 768)
        y_id_r = y_id.reshape(n_rel, 15, 768)
        J_id_r = J_id.reshape(n_rel, 15, 768, 768)

        J_tr_rel = J_id_r[:, :10].mean(dim=1)  # [20, 768, 768]
        J_tr_glob = J_id_r[:, :10].reshape(-1, 768, 768).mean(dim=0)  # [768, 768]
        x_tr_mean = x_id_r[:, :10].mean(dim=1)  # [20, 768]
        y_tr_mean = y_id_r[:, :10].mean(dim=1)  # [20, 768]
        y_glob_mean = y_id_r[:, :10].reshape(-1, 768).mean(dim=0, keepdim=True)  # [1, 768]

        def _eval_m1(x_eval_r: torch.Tensor, y_eval_r: torch.Tensor) -> Dict[str, float]:
            # x_eval_r, y_eval_r: [20, K, 768]
            dx = x_eval_r - x_tr_mean.unsqueeze(1)  # [20, K, 768]
            dy_true = y_eval_r - y_tr_mean.unsqueeze(1)  # [20, K, 768]
            # y_hat = (dx @ J^T) + y_tr_mean
            dy_rel = torch.bmm(dx, J_tr_rel.transpose(1, 2))
            dy_glob = torch.matmul(dx, J_tr_glob.T)
            y_hat_rel = dy_rel + y_tr_mean.unsqueeze(1)
            y_hat_glob = dy_glob + y_tr_mean.unsqueeze(1)

            y_f = y_eval_r.reshape(-1, 768)
            yh_rel = y_hat_rel.reshape(-1, 768)
            yh_glob = y_hat_glob.reshape(-1, 768)
            dy_t = dy_true.reshape(-1, 768)
            dy_r = dy_rel.reshape(-1, 768)
            dy_g = dy_glob.reshape(-1, 768)

            ss_within = float(dy_t.pow(2).sum().item()) + 1e-12
            ss_total = float((y_f - y_glob_mean).pow(2).sum().item()) + 1e-12
            err_rel = float((y_f - yh_rel).pow(2).sum().item())
            err_glob = float((y_f - yh_glob).pow(2).sum().item())

            return {
                "within_r_R2_rel_J": _r(1.0 - err_rel / ss_within),
                "within_r_R2_glob_J": _r(1.0 - err_glob / ss_within),
                "total_R2_rel_J": _r(1.0 - err_rel / ss_total),
                "total_R2_glob_J": _r(1.0 - err_glob / ss_total),
                "raw_cos_rel_J": _r(float(F.cosine_similarity(y_f, yh_rel, dim=-1).mean().item())),
                "raw_cos_glob_J": _r(float(F.cosine_similarity(y_f, yh_glob, dim=-1).mean().item())),
                "within_r_delta_cos_rel_J": _r(float(F.cosine_similarity(dy_t, dy_r, dim=-1).mean().item())),
                "within_r_delta_cos_glob_J": _r(float(F.cosine_similarity(dy_t, dy_g, dim=-1).mean().item())),
            }

        m1_id_heldout = _eval_m1(x_id_r[:, 10:], y_id_r[:, 10:])
        m1_ood = _eval_m1(x_ood.reshape(n_rel, 5, 768), y_ood.reshape(n_rel, 5, 768))

        # OOD Jacobians & alignment with ID relation means
        J_ood = _batched_jac(x_ood)  # [100, 768, 768]
        J_ood_flat = J_ood.reshape(100, -1)
        ood_cos = _jacobian_block_cosine_stats(J_ood_flat, n_rel=n_rel, per_rel=5)
        ood_to_id = _cross_jacobian_alignment(
            J_query=J_ood_flat,
            J_ref_means=J_id_rel_means.reshape(n_rel, -1),
            ref_global_mean=J_id_global.reshape(1, -1),
            query_global_mean=None,
            n_rel=n_rel,
            q_per_rel=5,
        )

        out: Dict[str, Any] = {
            "id_1hop_cosine": id_cos,
            "ood_1hop_cosine": ood_cos,
            "ood_to_id_alignment": ood_to_id,
            "spectrum": {
                "individual_id_mean": _avg_dict(indiv_stats),
                "relation_mean_J_r": _avg_dict(relmean_stats),
                "relation_mean_centered_J_r": _avg_dict(relmean_cen_stats),
            },
            "m1_linear_approx": {
                "id_heldout_5per_rel": m1_id_heldout,
                "ood_5per_rel": m1_ood,
            },
        }

        if x_2hop is not None:
            J_2h = _batched_jac(x_2hop)  # [300, 768, 768]
            J_2h_flat = J_2h.reshape(300, -1)
            th_cos = _jacobian_block_cosine_stats(J_2h_flat, n_rel=n_rel, per_rel=15)
            th_to_1h = _cross_jacobian_alignment(
                J_query=J_2h_flat,
                J_ref_means=J_id_rel_means.reshape(n_rel, -1),
                ref_global_mean=J_id_global.reshape(1, -1),
                query_global_mean=J_2h_flat.mean(dim=0, keepdim=True),
                n_rel=n_rel,
                q_per_rel=15,
            )
            out["twohop_pos2_cosine"] = th_cos
            out["twohop_pos2_to_1hop_alignment"] = th_to_1h

        return out


def run_probe_32_mlp_jacobians(
    model: GPT2LMHeadModel,
    vocab: Dict[str, int],
    jbundle: Dict[str, Any],
    probe_Q: torch.Tensor,
) -> Dict[str, Any]:
    """Probe 3.2: Exact MLP_4, MLP_6, MLP_7 Jacobians + End-to-End L0..L4 Hop-1 Jacobian."""
    t0 = time.time()
    inp_id, _ = encode_1hop(jbundle["id_edges_300"], vocab)
    inp_ood, _ = encode_1hop(jbundle["ood_edges_100"], vocab)
    inp_2h, _, _ = encode_2hop(jbundle["twohop_300"], vocab)
    inp_e2e_id, _ = encode_1hop(jbundle["id_edges_e2e_200"], vocab)
    inp_e2e_ood, _ = encode_1hop(jbundle["ood_edges_e2e_60"], vocab)

    # Exact verification vs torch.autograd.functional.jacobian (< 1e-5) and finite-diff VJP (< 1e-3)
    autograd_errs = verify_exact_mlp_jacobian(model, inp_id[:2])
    vjp_err = verify_end_to_end_vjp(model, inp_e2e_id[:1], probe_Q, target_layer=4)

    with torch.no_grad():
        tr_id = trace_forward(model, inp_id, record_components=True)
        tr_ood = trace_forward(model, inp_ood, record_components=True)
        tr_2h = trace_forward(model, inp_2h, record_components=True)

    layer_results = {}
    for l_idx in (4, 6, 7):
        blk = model.transformer.h[l_idx]
        with torch.no_grad():
            x_id = blk.ln_2(tr_id["after_attn"][l_idx][:, 1, :])
            y_id = tr_id["mlp_outs"][l_idx][:, 1, :]
            x_ood = blk.ln_2(tr_ood["after_attn"][l_idx][:, 1, :])
            y_ood = tr_ood["mlp_outs"][l_idx][:, 1, :]
            x_2h = blk.ln_2(tr_2h["after_attn"][l_idx][:, 2, :]) if l_idx in (6, 7) else None
        layer_results[f"MLP_{l_idx}"] = _evaluate_mlp_layer_jacobians(
            blk, x_id, y_id, x_ood, y_ood, x_2hop=x_2h, n_rel=20
        )

    # End-to-end Hop-1 Jacobian Q @ d(h_L4)/d(e_h)
    J_e2e_id = compute_end_to_end_projected_jacobians(model, inp_e2e_id, probe_Q, target_layer=4)  # [200, 48, 768]
    J_e2e_ood = compute_end_to_end_projected_jacobians(model, inp_e2e_ood, probe_Q, target_layer=4)  # [60, 48, 768]
    J_e2e_id_flat = J_e2e_id.reshape(200, -1)
    J_e2e_ood_flat = J_e2e_ood.reshape(60, -1)

    e2e_id_cos = _jacobian_block_cosine_stats(J_e2e_id_flat, n_rel=20, per_rel=10)
    e2e_ood_cos = _jacobian_block_cosine_stats(J_e2e_ood_flat, n_rel=20, per_rel=3)
    e2e_id_means = J_e2e_id_flat.reshape(20, 10, -1).mean(dim=1)
    e2e_id_glob = J_e2e_id_flat.mean(dim=0, keepdim=True)
    e2e_ood_to_id = _cross_jacobian_alignment(
        J_query=J_e2e_ood_flat,
        J_ref_means=e2e_id_means,
        ref_global_mean=e2e_id_glob,
        query_global_mean=None,
        n_rel=20,
        q_per_rel=3,
    )

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "verification": {
            **{k: float(f"{v:.3e}") for k, v in autograd_errs.items()},
            "e2e_vjp_autograd_max_err": float(f"{vjp_err:.3e}"),
        },
        "n_relations": 20,
        "probe_Q_dim": int(probe_Q.shape[0]),
        "mlp_layers": layer_results,
        "end_to_end_L0_L4": {
            "id_cosine": e2e_id_cos,
            "ood_cosine": e2e_ood_cos,
            "ood_to_id_alignment": e2e_ood_to_id,
        },
    }


# =============================================================================
# PROBE 3.3 & 3.4 SUITE A: Extended Suite A including Non-Shared r2'
# =============================================================================


def enrich_suite_a_with_nonshared(
    suite_a: List[Dict[str, Any]], ds: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Attach non-shared id_atomic second hops (b_new, r2', t_new') where b_old has NO r2' at all."""
    id_out = ds["id_out"]
    atomic_dict = ds["atomic_dict"]
    enriched = []
    for item in suite_a:
        b_old = item["b_old"]
        b_new = item["b_new"]
        nonshared = []
        for r2p, t_new_p in id_out.get(b_new, []):
            if (b_old, r2p) not in atomic_dict:
                nonshared.append((r2p, t_new_p))
        rec = dict(item)
        rec["nonshared_id_r2"] = nonshared
        enriched.append(rec)
    return enriched


def run_suite_a_extended(
    model: GPT2LMHeadModel,
    vocab: Dict[str, int],
    suite_a: List[Dict[str, Any]],
    inp_u1: torch.Tensor,
    tgt_u1: torch.Tensor,
    inp_u2: torch.Tensor,
    tgt_u2: torch.Tensor,
    chols_1hop: Dict[int, torch.Tensor],
    method_name: str,
    layer_idx: int,
    mode: str,  # "ce" | "proto1hop"
    eval_full_suite: bool = True,
) -> Dict[str, Any]:
    """Run N=50 Suite A Hop-1 edits evaluating shared r2, NON-SHARED r2', OOD 2nd hop, and specificity."""
    t0 = time.time()
    n_u1 = inp_u1.shape[0]
    n_u2 = inp_u2.shape[0]

    eff1_acc, eff1_prob, dv_norms, cos_with_wu = [], [], [], []
    buckets = {
        "all_id_shared": {"pre_acc_old": [], "pre_acc_new": [], "pre_mrr_new": [], "pre_p_new": [],
                          "post_acc_old": [], "post_acc_new": [], "post_mrr_new": [], "post_p_new": []},
        "train_inferred": {"pre_acc_old": [], "pre_acc_new": [], "pre_mrr_new": [], "pre_p_new": [],
                           "post_acc_old": [], "post_acc_new": [], "post_mrr_new": [], "post_p_new": []},
        "unseen_2hop": {"pre_acc_old": [], "pre_acc_new": [], "pre_mrr_new": [], "pre_p_new": [],
                        "post_acc_old": [], "post_acc_new": [], "post_mrr_new": [], "post_p_new": []},
        "nonshared_r2": {"pre_acc_new": [], "pre_mrr_new": [], "pre_p_new": [],
                         "post_acc_new": [], "post_mrr_new": [], "post_p_new": []},
        "ood_second_hop": {"pre_acc_new": [], "pre_mrr_new": [], "pre_p_new": [],
                           "post_acc_new": [], "post_mrr_new": [], "post_p_new": []},
    }
    spec_u1, spec_u2, spec_sib_h, spec_sib_r = [], [], [], []
    pre_sib_h, pre_sib_r = [], []
    per_edit_all_id_acc_new: List[float] = []
    per_edit_ns_acc_new: List[Optional[float]] = []
    ct_u1 = CollateralTracker()
    ct_u2 = CollateralTracker()
    ct_sib_h = CollateralTracker()
    ct_sib_r = CollateralTracker()

    if eval_full_suite:
        with torch.no_grad():
            pre_preds_u1 = trace_forward(model, inp_u1)["logits"][:, 1].argmax(-1)
            pre_preds_u2 = trace_forward(model, inp_u2)["logits"][:, 2].argmax(-1)
    else:
        pre_preds_u1 = None
        pre_preds_u2 = None

    for item in suite_a:
        h, r1, b_old, b_new = item["h"], item["r1"], item["b_old"], item["b_new"]
        b_old_id, b_new_id = vocab[f"<{b_old}>"], vocab[f"<{b_new}>"]
        inp1 = torch.tensor([[vocab[f"<{h}>"], vocab[f"<{r1}>"]]], dtype=torch.long)

        shared = item["shared_id_r2"]
        nonshared = item["nonshared_id_r2"]
        ood_r2 = item["ood_r2"]

        inp_sh_2h = torch.tensor(
            [[vocab[f"<{h}>"], vocab[f"<{r1}>"], vocab[f"<{r2}>"]] for r2, _, _, _ in shared],
            dtype=torch.long,
        )
        t_old_ids = torch.tensor([vocab[f"<{t_o}>"] for _, t_o, _, _ in shared], dtype=torch.long)
        t_new_ids = torch.tensor([vocab[f"<{t_n}>"] for _, _, t_n, _ in shared], dtype=torch.long)
        is_tr_flags = [flag for _, _, _, flag in shared]

        if nonshared:
            inp_ns_2h = torch.tensor(
                [[vocab[f"<{h}>"], vocab[f"<{r1}>"], vocab[f"<{r2p}>"]] for r2p, _ in nonshared],
                dtype=torch.long,
            )
            t_ns_ids = torch.tensor([vocab[f"<{tp}>"] for _, tp in nonshared], dtype=torch.long)
        else:
            inp_ns_2h, t_ns_ids = None, None

        if ood_r2:
            inp_ood_2h = torch.tensor(
                [[vocab[f"<{h}>"], vocab[f"<{r1}>"], vocab[f"<{r2}>"]] for r2, _, _ in ood_r2],
                dtype=torch.long,
            )
            t_ood_new_ids = torch.tensor([vocab[f"<{t_n}>"] for _, _, t_n in ood_r2], dtype=torch.long)
        else:
            inp_ood_2h, t_ood_new_ids = None, None

        inp_sib_h, tgt_sib_h = encode_1hop(item["sib_h"], vocab)
        inp_sib_r, tgt_sib_r = encode_1hop(item["sib_r"], vocab)

        # Pre-edit evaluation
        with torch.no_grad():
            if eval_full_suite:
                lg_pre_sh = trace_forward(model, inp_sh_2h)["logits"][:, 2, :]
                st_pre_sh = eval_logits_stats(lg_pre_sh, t_new_ids, t_old_ids)
                for j in range(len(shared)):
                    for bname in ("all_id_shared", "train_inferred" if is_tr_flags[j] else "unseen_2hop"):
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

            if inp_ns_2h is not None:
                lg_pre_ns = trace_forward(model, inp_ns_2h)["logits"][:, 2, :]
                st_pre_ns = eval_logits_stats(lg_pre_ns, t_ns_ids)
                buckets["nonshared_r2"]["pre_acc_new"].extend(st_pre_ns["acc_new"])
                buckets["nonshared_r2"]["pre_mrr_new"].extend(st_pre_ns["mrr_new"])
                buckets["nonshared_r2"]["pre_p_new"].extend(st_pre_ns["p_new"])

        # Compute k_* and dv_* strictly from 1-hop prompts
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

        backups = {layer_idx: apply_rank1_update(model, layer_idx, k_star, dv, chols_1hop[layer_idx])}

        with torch.no_grad():
            if eval_full_suite:
                n_sh_1 = inp_sib_h.shape[0]
                b1_all = torch.cat([inp1, inp_u1, inp_sib_h, inp_sib_r], dim=0)
                lg1_all = trace_forward(model, b1_all)["logits"][:, 1, :]
                st_1h = eval_logits_stats(lg1_all[0:1], torch.tensor([b_new_id]))
                eff1_acc.append(st_1h["acc_new"][0])
                eff1_prob.append(st_1h["p_new"][0])
                post_preds_u1 = lg1_all[1 : 1 + n_u1].argmax(-1)
                post_preds_sib_h = lg1_all[1 + n_u1 : 1 + n_u1 + n_sh_1].argmax(-1)
                post_preds_sib_r = lg1_all[1 + n_u1 + n_sh_1 :].argmax(-1)
                spec_u1.append(float((post_preds_u1 == tgt_u1).float().mean()))
                spec_sib_h.append(float((post_preds_sib_h == tgt_sib_h).float().mean()))
                spec_sib_r.append(float((post_preds_sib_r == tgt_sib_r).float().mean()))
                ct_u1.update(pre_preds_u1, post_preds_u1, tgt_u1)
                ct_sib_h.update(pre_preds_sib_h, post_preds_sib_h, tgt_sib_h)
                ct_sib_r.update(pre_preds_sib_r, post_preds_sib_r, tgt_sib_r)

                parts_2h = [inp_u2, inp_sh_2h]
                if inp_ns_2h is not None:
                    parts_2h.append(inp_ns_2h)
                if inp_ood_2h is not None:
                    parts_2h.append(inp_ood_2h)
                lg2_all = trace_forward(model, torch.cat(parts_2h, dim=0))["logits"][:, 2, :]

                off = 0
                post_preds_u2 = lg2_all[off : off + n_u2].argmax(-1)
                spec_u2.append(float((post_preds_u2 == tgt_u2).float().mean()))
                ct_u2.update(pre_preds_u2, post_preds_u2, tgt_u2)
                off += n_u2
                st_post_sh = eval_logits_stats(lg2_all[off : off + len(shared)], t_new_ids, t_old_ids)
                per_edit_all_id_acc_new.append(round(float(np.mean(st_post_sh["acc_new"])), 6))
                off += len(shared)
                for j in range(len(shared)):
                    for bname in ("all_id_shared", "train_inferred" if is_tr_flags[j] else "unseen_2hop"):
                        buckets[bname]["post_acc_old"].append(st_post_sh["acc_old"][j])
                        buckets[bname]["post_acc_new"].append(st_post_sh["acc_new"][j])
                        buckets[bname]["post_mrr_new"].append(st_post_sh["mrr_new"][j])
                        buckets[bname]["post_p_new"].append(st_post_sh["p_new"][j])
                if inp_ns_2h is not None:
                    n_ns = inp_ns_2h.shape[0]
                    st_post_ns = eval_logits_stats(lg2_all[off : off + n_ns], t_ns_ids)
                    per_edit_ns_acc_new.append(round(float(np.mean(st_post_ns["acc_new"])), 6))
                    off += n_ns
                    buckets["nonshared_r2"]["post_acc_new"].extend(st_post_ns["acc_new"])
                    buckets["nonshared_r2"]["post_mrr_new"].extend(st_post_ns["mrr_new"])
                    buckets["nonshared_r2"]["post_p_new"].extend(st_post_ns["p_new"])
                else:
                    per_edit_ns_acc_new.append(None)
                if inp_ood_2h is not None:
                    st_post_ood = eval_logits_stats(lg2_all[off:], t_ood_new_ids)
                    buckets["ood_second_hop"]["post_acc_new"].extend(st_post_ood["acc_new"])
                    buckets["ood_second_hop"]["post_mrr_new"].extend(st_post_ood["mrr_new"])
                    buckets["ood_second_hop"]["post_p_new"].extend(st_post_ood["p_new"])
            else:
                st_1h = eval_logits_stats(trace_forward(model, inp1)["logits"][:, 1, :], torch.tensor([b_new_id]))
                eff1_acc.append(st_1h["acc_new"][0])
                eff1_prob.append(st_1h["p_new"][0])
                if inp_ns_2h is not None:
                    lg_post_ns = trace_forward(model, inp_ns_2h)["logits"][:, 2, :]
                    st_post_ns = eval_logits_stats(lg_post_ns, t_ns_ids)
                    per_edit_ns_acc_new.append(round(float(np.mean(st_post_ns["acc_new"])), 6))
                    buckets["nonshared_r2"]["post_acc_new"].extend(st_post_ns["acc_new"])
                    buckets["nonshared_r2"]["post_mrr_new"].extend(st_post_ns["mrr_new"])
                    buckets["nonshared_r2"]["post_p_new"].extend(st_post_ns["p_new"])
                else:
                    per_edit_ns_acc_new.append(None)

        restore_weights(model, backups)

    def _summarize(b: Dict[str, List[float]], has_old: bool) -> Dict[str, Any]:
        res = {
            "n_paths": len(b["post_acc_new"]),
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

    out: Dict[str, Any] = {
        "method": method_name,
        "layer": layer_idx,
        "mode": mode,
        "n_edits": len(suite_a),
        "elapsed_sec": round(time.time() - t0, 2),
        "mean_dv_norm": _agg(dv_norms),
        "mean_cos_dv_wu_diff": _agg(cos_with_wu),
        "efficacy_1hop": {"top1_new": _agg(eff1_acc), "mean_p_new": _agg(eff1_prob)},
        "nonshared_r2": {
            **_summarize(buckets["nonshared_r2"], has_old=False),
            "per_edit_acc_new": per_edit_ns_acc_new,
        },
    }
    if eval_full_suite:
        out["propagation_2hop"] = {
            "all_id": {
                **_summarize(buckets["all_id_shared"], has_old=True),
                "per_edit_acc_new": per_edit_all_id_acc_new,
            },
            "train_inferred": _summarize(buckets["train_inferred"], has_old=True),
            "unseen_2hop": _summarize(buckets["unseen_2hop"], has_old=True),
            "nonshared_r2": {
                **_summarize(buckets["nonshared_r2"], has_old=False),
                "per_edit_acc_new": per_edit_ns_acc_new,
            },
            "ood_second_hop": _summarize(buckets["ood_second_hop"], has_old=False),
        }
        out["specificity"] = {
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
        }
    return out


# =============================================================================
# PROBE 3.4: Cross-Graph Replication on M3-R2@100K (seed 43)
# =============================================================================


def run_probe_34_m3_r2_replication(
    m3_pt_path: str,
    body_ckpt: str,
    seed43_data_dir: str,
    probe_Q: torch.Tensor,
    seed: int = 0,
) -> Dict[str, Any]:
    """Full Step 1 + Step 2 Suite A + Step 3 geometry replication on M3-R2@100K (seed 43)."""
    t0 = time.time()
    print("\n=== Probe 3.4: Reconstructing M3-R2@100K (seed 43) ===", flush=True)
    model, tok = reconstruct_gpt2_from_m3(
        m3_pt_path=m3_pt_path,
        body_ckpt=body_ckpt,
        device="cpu",
        verify_frozen=True,
    )
    model = model.to(torch.float32).eval()
    vocab, ent_start, ent_end, rel_start, rel_end = build_vocab_lookup(tok)

    ds43 = load_dataset_structures(seed43_data_dir)
    cohorts43 = sample_cohorts(ds43, n_examples=500, seed=seed)

    inp_id, tgt_id = encode_1hop(cohorts43["id_atomic"], vocab)
    inp_ood, tgt_ood = encode_1hop(cohorts43["ood_atomic"], vocab)
    inp_iid, b_iid, t_iid = encode_2hop(cohorts43["test_iid"], vocab)
    inp_tr, b_tr, t_tr = encode_2hop(cohorts43["train_inferred"], vocab)
    inp_tood, _, t_tood = encode_2hop(cohorts43["test_ood"], vocab)

    fwd_err = verify_manual_forward(model, inp_iid[:8])
    conv_err = verify_conv1d_rome_algebra(model)

    # 1. Baseline sanity + Step 1 localization (DLA, logit lens, mixed-hop 2x2, ID vs OOD contrast)
    with torch.no_grad():
        tr_id = trace_forward(model, inp_id, record_h_act=True, record_components=True)
        tr_ood = trace_forward(model, inp_ood, record_h_act=True, record_components=True)
        tr_iid = trace_forward(model, inp_iid, record_h_act=False, record_components=True)
        tr_tr = trace_forward(model, inp_tr, record_h_act=False, record_components=True)
        tood_acc = float((trace_forward(model, inp_tood)["logits"][:, 2].argmax(-1) == t_tood).float().mean().item())

    diag_a = {
        "id_atomic": diagnostic_a_dla_and_lens(model, tr_id, 1, tgt_id, ent_start, ent_end),
        "ood_atomic": diagnostic_a_dla_and_lens(model, tr_ood, 1, tgt_ood, ent_start, ent_end),
        "test_iid_hop1": diagnostic_a_dla_and_lens(model, tr_iid, 1, b_iid, ent_start, ent_end),
        "test_iid_hop2": diagnostic_a_dla_and_lens(model, tr_iid, 2, t_iid, ent_start, ent_end),
        "train_inferred_hop1": diagnostic_a_dla_and_lens(model, tr_tr, 1, b_tr, ent_start, ent_end),
        "train_inferred_hop2": diagnostic_a_dla_and_lens(model, tr_tr, 2, t_tr, ent_start, ent_end),
    }

    by_r2_43: Dict[str, List[Tuple[str, str, str]]] = {}
    for (u, r), v in sorted(ds43["atomic_dict"].items()):
        by_r2_43.setdefault(r, []).append((u, r, v))

    diag_c = {
        "test_iid": diagnostic_c_neuron_reuse(model, cohorts43["test_iid"], vocab, ent_start, ent_end, seed, by_r2=by_r2_43),
        "mixed_id_ood": diagnostic_c_neuron_reuse(model, cohorts43["mixed_id_ood"], vocab, ent_start, ent_end, seed + 1, by_r2=by_r2_43),
        "mixed_ood_id": diagnostic_c_neuron_reuse(model, cohorts43["mixed_ood_id"], vocab, ent_start, ent_end, seed + 2, by_r2=by_r2_43),
        "test_ood": diagnostic_c_neuron_reuse(model, cohorts43["test_ood"], vocab, ent_start, ent_end, seed + 3, by_r2=by_r2_43),
    }
    diag_d = diagnostic_d_id_vs_ood_contrast(tr_id, tr_ood, seed)

    baseline_sanity = {
        "id_atomic_top1": diag_a["id_atomic"]["baseline_top1"],
        "ood_atomic_top1": diag_a["ood_atomic"]["baseline_top1"],
        "train_inferred_top1": diag_a["train_inferred_hop2"]["baseline_top1"],
        "test_inferred_iid_top1": diag_a["test_iid_hop2"]["baseline_top1"],
        "test_inferred_ood_top1": _r(tood_acc),
        "mixed_2x2_top1": {
            "ID_ID": diag_c["test_iid"]["twohop_pos2_t_top1"],
            "ID_OOD": diag_c["mixed_id_ood"]["twohop_pos2_t_top1"],
            "OOD_ID": diag_c["mixed_ood_id"]["twohop_pos2_t_top1"],
            "OOD_OOD": diag_c["test_ood"]["twohop_pos2_t_top1"],
        },
        "manual_forward_max_err": float(f"{fwd_err:.3e}"),
        "conv1d_rome_max_err": float(f"{conv_err:.3e}"),
    }
    print(
        f"  [M3-R2@100K sanity] id={baseline_sanity['id_atomic_top1']:.3f} "
        f"ood={baseline_sanity['ood_atomic_top1']:.3f} tr2={baseline_sanity['train_inferred_top1']:.3f} "
        f"iid2={baseline_sanity['test_inferred_iid_top1']:.3f} tood={baseline_sanity['test_inferred_ood_top1']:.3f} | "
        f"2x2={baseline_sanity['mixed_2x2_top1']}",
        flush=True,
    )
    assert baseline_sanity["id_atomic_top1"] >= 0.99, "M3-R2 id_atomic sanity check failed!"
    assert baseline_sanity["test_inferred_iid_top1"] >= 0.90, "M3-R2 test_iid sanity check failed!"

    # 2. Step 2 Suite A Hop-1 Edit on seed 43 (N=50 edits) across L2, L3, L4
    print("  [M3-R2@100K] Running Step 2 Suite A edits (N=50, L2/L3/L4)...", flush=True)
    bench43 = select_edit_benchmarks(ds43, model, vocab, n_edits=50, seed=seed)
    suite_a43 = enrich_suite_a_with_nonshared(bench43["suite_a"], ds43)
    test_iid_probe_set_43 = {
        tuple(parse_angle_parts(it_p["target_text"])[:4])
        for it_p in ds43["by_type"]["test_inferred_iid"]
    }
    n43_tr = sum(1 for it in suite_a43 for _, _, _, f in it["shared_id_r2"] if f)
    n43_un = sum(1 for it in suite_a43 for _, _, _, f in it["shared_id_r2"] if not f)
    n43_un_probe = sum(
        1
        for it in suite_a43
        for r2, t_old, _, f in it["shared_id_r2"]
        if (not f) and (it["h"], it["r1"], r2, t_old) in test_iid_probe_set_43
    )
    n43_ns = sum(len(it["nonshared_id_r2"]) for it in suite_a43)
    n43_ood = sum(len(it["ood_r2"]) for it in suite_a43)
    bench_counts_43 = {
        "suite_a_edits": len(suite_a43),
        "suite_a_shared_train_inferred": n43_tr,
        "suite_a_shared_unseen": n43_un,
        "suite_a_shared_unseen_in_test_iid_probe": n43_un_probe,
        "suite_a_nonshared_id_r2": n43_ns,
        "suite_a_ood_second_hop": n43_ood,
        "test_inferred_iid_probe_size": len(test_iid_probe_set_43),
    }
    print(
        f"  [M3-R2@100K Suite A counts] tr={n43_tr}, uns={n43_un} "
        f"({n43_un_probe}/{n43_un} in 3,000-item test_inferred_iid probe), ns={n43_ns}, ood={n43_ood}",
        flush=True,
    )
    inp_u1, tgt_u1 = encode_1hop(bench43["unrel_1h"], vocab)
    inp_u2, _, tgt_u2 = encode_2hop(bench43["unrel_2h"], vocab)
    inp_cov1, _ = encode_1hop(bench43["cov_1hop"], vocab)
    chols_1hop, cov_lambdas = precompute_covariance_cholesky(
        model, inp_cov1, pos=1, layers=[2, 3, 4], alpha=0.05
    )

    suite_a_res = {
        "benchmark_counts": bench_counts_43,
        "cov_lambdas": {f"L{l}": _r(cov_lambdas[l], 6) for l in (2, 3, 4)},
        "A2_proto1hop_L2": run_suite_a_extended(
            model, vocab, suite_a43, inp_u1, tgt_u1, inp_u2, tgt_u2, chols_1hop,
            method_name="A2_proto1hop_L2", layer_idx=2, mode="proto1hop", eval_full_suite=True,
        ),
        "A2_proto1hop_L3": run_suite_a_extended(
            model, vocab, suite_a43, inp_u1, tgt_u1, inp_u2, tgt_u2, chols_1hop,
            method_name="A2_proto1hop_L3", layer_idx=3, mode="proto1hop", eval_full_suite=True,
        ),
        "A2_proto1hop_L4": run_suite_a_extended(
            model, vocab, suite_a43, inp_u1, tgt_u1, inp_u2, tgt_u2, chols_1hop,
            method_name="A2_proto1hop_L4", layer_idx=4, mode="proto1hop", eval_full_suite=True,
        ),
        "A1_ce_L2": run_suite_a_extended(
            model, vocab, suite_a43, inp_u1, tgt_u1, inp_u2, tgt_u2, chols_1hop,
            method_name="A1_ce_L2", layer_idx=2, mode="ce", eval_full_suite=True,
        ),
        "A1_ce_L4": run_suite_a_extended(
            model, vocab, suite_a43, inp_u1, tgt_u1, inp_u2, tgt_u2, chols_1hop,
            method_name="A1_ce_L4", layer_idx=4, mode="ce", eval_full_suite=True,
        ),
    }
    for mkey in ("A2_proto1hop_L2", "A2_proto1hop_L3", "A2_proto1hop_L4", "A1_ce_L2", "A1_ce_L4"):
        p_m = suite_a_res[mkey]["propagation_2hop"]
        print(
            f"  [M3-R2@100K Suite A | {mkey}] shared={p_m['all_id']['post_acc_new']:.3f} "
            f"(tr={p_m['train_inferred']['post_acc_new']:.3f}, uns={p_m['unseen_2hop']['post_acc_new']:.3f}), "
            f"nonshared={p_m['nonshared_r2']['post_acc_new']:.3f} (n={p_m['nonshared_r2']['n_paths']}), "
            f"ood={p_m['ood_second_hop']['post_acc_new']:.3f}",
            flush=True,
        )

    # 3. Step 3 geometry on M3-R2@100K
    print("  [M3-R2@100K] Running Probe 3.1 (prototypes & graph geometry)...", flush=True)
    p31_m3 = run_probe_31_prototypes_and_graph_geometry(model, ds43, vocab, ent_start, ent_end, seed=seed)
    L4_p = p31_m3["prototype_convergence_per_layer"][4]["h_L"]
    print(
        f"  [M3-R2@100K P3.1 L4] ID_LOO cos(raw/cen)={L4_p['id_loo_raw']['cos_own']:.3f}/{L4_p['id_loo_centered']['cos_own']:.3f} "
        f"1NN={L4_p['id_loo_centered']['acc_1nn']:.3f} | "
        f"OOD->ID cos(raw/cen)={L4_p['ood_to_id_raw']['cos_own']:.3f}/{L4_p['ood_to_id_centered']['cos_own']:.3f} "
        f"1NN={L4_p['ood_to_id_centered']['acc_1nn']:.3f}",
        flush=True,
    )

    print("  [M3-R2@100K] Running Probe 3.2 (exact MLP & end-to-end Jacobians)...", flush=True)
    jbundle43 = build_jacobian_bundle(ds43, seed=seed)
    p32_m3 = run_probe_32_mlp_jacobians(model, vocab, jbundle43, probe_Q)
    m4_j = p32_m3["mlp_layers"]["MLP_4"]["id_1hop_cosine"]
    m7_j = p32_m3["mlp_layers"]["MLP_7"]["id_1hop_cosine"]
    print(
        f"  [M3-R2@100K P3.2] MLP_4 cen(w/a)={m4_j['centered_within_r']:.3f}/{m4_j['centered_across_r']:.3f} | "
        f"MLP_7 cen(w/a)={m7_j['centered_within_r']:.3f}/{m7_j['centered_across_r']:.3f} | "
        f"E2E cen(w/a)={p32_m3['end_to_end_L0_L4']['id_cosine']['centered_within_r']:.3f}/"
        f"{p32_m3['end_to_end_L0_L4']['id_cosine']['centered_across_r']:.3f}",
        flush=True,
    )

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "m3_pt_path": os.path.abspath(m3_pt_path),
        "body_ckpt": os.path.abspath(body_ckpt),
        "seed43_data_dir": os.path.abspath(seed43_data_dir),
        "baseline_sanity": baseline_sanity,
        "step1_localization": {
            "diag_a_dla_lens": diag_a,
            "diag_c_neuron_reuse": diag_c,
            "diag_d_id_vs_ood": diag_d,
        },
        "step2_suite_a": suite_a_res,
        "step3_probe31_geometry": p31_m3,
        "step3_probe32_jacobians": p32_m3,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 3: Mathematical & Geometric Form of the MLP KG + M3-R2@100K Replication."
    )
    parser.add_argument(
        "--data_dir_seed42",
        type=str,
        default="/Users/tolgamardin/MLP_KG/clean_rerun/data/composition.2000.200.9.0_seed42",
    )
    parser.add_argument(
        "--data_dir_seed43",
        type=str,
        default="/Users/tolgamardin/MLP_KG/clean_rerun/data/composition.2000.200.9.0_seed43",
    )
    parser.add_argument("--m4_ckpt_dir", type=str, default="/tmp/m4_kg_probe_ckpts/m4")
    parser.add_argument("--m4_steps", nargs="+", type=int, default=[12000, 40000, 110000, 300000])
    parser.add_argument(
        "--m3_pt_path",
        type=str,
        default="/tmp/m4_kg_probe_ckpts/m3_r2/checkpoint-100000/m3_trainable.pt",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--save_path",
        type=str,
        default="/Users/tolgamardin/MLP_KG/clean_rerun/results/mlp_kg/step3_geometry_and_m3.json",
    )
    parser.add_argument(
        "--update_m3_suite_a_only",
        action="store_true",
        help="Re-run only Probe 3.4 M3-R2@100K Suite A edits and update existing save_path JSON in place.",
    )
    args = parser.parse_args()

    t_global = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.update_m3_suite_a_only:
        with open(args.save_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        ckpt_300k = os.path.join(args.m4_ckpt_dir, "checkpoint-300000")
        print(f"=== Fast update: M3-R2@100K Suite A only ({args.m3_pt_path}) ===", flush=True)
        model, tok = reconstruct_gpt2_from_m3(
            m3_pt_path=args.m3_pt_path, body_ckpt=ckpt_300k, device="cpu", verify_frozen=True
        )
        model = model.to(torch.float32).eval()
        vocab, _, _, _, _ = build_vocab_lookup(tok)
        ds43 = load_dataset_structures(args.data_dir_seed43)
        bench43 = select_edit_benchmarks(ds43, model, vocab, n_edits=50, seed=args.seed)
        suite_a43 = enrich_suite_a_with_nonshared(bench43["suite_a"], ds43)
        test_iid_probe_set_43 = {
            tuple(parse_angle_parts(it_p["target_text"])[:4])
            for it_p in ds43["by_type"]["test_inferred_iid"]
        }
        n43_tr = sum(1 for it in suite_a43 for _, _, _, f in it["shared_id_r2"] if f)
        n43_un = sum(1 for it in suite_a43 for _, _, _, f in it["shared_id_r2"] if not f)
        n43_un_probe = sum(
            1
            for it in suite_a43
            for r2, t_old, _, f in it["shared_id_r2"]
            if (not f) and (it["h"], it["r1"], r2, t_old) in test_iid_probe_set_43
        )
        bench_counts_43 = {
            "suite_a_edits": len(suite_a43),
            "suite_a_shared_train_inferred": n43_tr,
            "suite_a_shared_unseen": n43_un,
            "suite_a_shared_unseen_in_test_iid_probe": n43_un_probe,
            "suite_a_nonshared_id_r2": sum(len(it["nonshared_id_r2"]) for it in suite_a43),
            "suite_a_ood_second_hop": sum(len(it["ood_r2"]) for it in suite_a43),
            "test_inferred_iid_probe_size": len(test_iid_probe_set_43),
        }
        inp_u1, tgt_u1 = encode_1hop(bench43["unrel_1h"], vocab)
        inp_u2, _, tgt_u2 = encode_2hop(bench43["unrel_2h"], vocab)
        inp_cov1, _ = encode_1hop(bench43["cov_1hop"], vocab)
        chols_1hop, cov_lambdas = precompute_covariance_cholesky(
            model, inp_cov1, pos=1, layers=[2, 3, 4], alpha=0.05
        )
        suite_a_res = {
            "benchmark_counts": bench_counts_43,
            "cov_lambdas": {f"L{l}": _r(cov_lambdas[l], 6) for l in (2, 3, 4)},
            "A2_proto1hop_L2": run_suite_a_extended(
                model, vocab, suite_a43, inp_u1, tgt_u1, inp_u2, tgt_u2, chols_1hop,
                method_name="A2_proto1hop_L2", layer_idx=2, mode="proto1hop", eval_full_suite=True,
            ),
            "A2_proto1hop_L3": run_suite_a_extended(
                model, vocab, suite_a43, inp_u1, tgt_u1, inp_u2, tgt_u2, chols_1hop,
                method_name="A2_proto1hop_L3", layer_idx=3, mode="proto1hop", eval_full_suite=True,
            ),
            "A2_proto1hop_L4": run_suite_a_extended(
                model, vocab, suite_a43, inp_u1, tgt_u1, inp_u2, tgt_u2, chols_1hop,
                method_name="A2_proto1hop_L4", layer_idx=4, mode="proto1hop", eval_full_suite=True,
            ),
            "A1_ce_L2": run_suite_a_extended(
                model, vocab, suite_a43, inp_u1, tgt_u1, inp_u2, tgt_u2, chols_1hop,
                method_name="A1_ce_L2", layer_idx=2, mode="ce", eval_full_suite=True,
            ),
            "A1_ce_L4": run_suite_a_extended(
                model, vocab, suite_a43, inp_u1, tgt_u1, inp_u2, tgt_u2, chols_1hop,
                method_name="A1_ce_L4", layer_idx=4, mode="ce", eval_full_suite=True,
            ),
        }
        for mkey in ("A2_proto1hop_L2", "A2_proto1hop_L3", "A2_proto1hop_L4", "A1_ce_L2", "A1_ce_L4"):
            pe_u1 = suite_a_res[mkey]["specificity"]["per_example"]["unrelated_1hop"]
            pe_u2 = suite_a_res[mkey]["specificity"]["per_example"]["unrelated_2hop"]
            print(
                f"  [M3-R2 {mkey}] u1={pe_u1['post_acc']:.4f} (flip={pe_u1['pred_flip_rate']:.4f}, r2w={pe_u1['right_to_wrong_rate']:.4f}) | "
                f"u2={pe_u2['post_acc']:.4f} (flip={pe_u2['pred_flip_rate']:.4f}, r2w={pe_u2['right_to_wrong_rate']:.4f}, w2r={pe_u2['wrong_to_right_rate']:.4f})",
                flush=True,
            )
        payload["probe_34_m3_r2_seed43"]["step2_suite_a"] = suite_a_res
        with open(args.save_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        print(f"Updated M3-R2 Suite A in {args.save_path} in {time.time() - t_global:.1f}s", flush=True)
        return

    # Fixed orthonormal probe matrix Q [48, 768] for end-to-end VJP Jacobian
    g_q = torch.Generator().manual_seed(args.seed + 999)
    raw_q = torch.randn(768, 48, generator=g_q)
    probe_Q = torch.linalg.qr(raw_q, mode="reduced").Q.T.contiguous()  # [48, 768], rows orthonormal
    assert float((probe_Q @ probe_Q.T - torch.eye(48)).abs().max().item()) < 1e-5

    print(f"Loading seed 42 KG dataset from {args.data_dir_seed42}...", flush=True)
    ds42 = load_dataset_structures(args.data_dir_seed42)
    jbundle42 = build_jacobian_bundle(ds42, seed=args.seed)

    # Pre-select exact Step 2 Suite A benchmark using M4@300K so Probe 3.3 uses bit-identical 50 edits!
    ckpt_300k = os.path.join(args.m4_ckpt_dir, "checkpoint-300000")
    print(f"Selecting exact Step 2 Suite A benchmark on {ckpt_300k}...", flush=True)
    m4_300k_tmp = GPT2LMHeadModel.from_pretrained(ckpt_300k).to(torch.float32).eval()
    tok42 = GPT2Tokenizer.from_pretrained(ckpt_300k)
    vocab42, ent_start, ent_end, rel_start, rel_end = build_vocab_lookup(tok42)
    bench42 = select_edit_benchmarks(ds42, m4_300k_tmp, vocab42, n_edits=50, seed=args.seed)
    suite_a42 = enrich_suite_a_with_nonshared(bench42["suite_a"], ds42)
    del m4_300k_tmp

    inp_u1_42, tgt_u1_42 = encode_1hop(bench42["unrel_1h"], vocab42)
    inp_u2_42, _, tgt_u2_42 = encode_2hop(bench42["unrel_2h"], vocab42)
    inp_cov1_42, _ = encode_1hop(bench42["cov_1hop"], vocab42)

    m4_probe31 = {}
    m4_probe32 = {}
    m4_probe33_nonshared = {}

    for step in args.m4_steps:
        ckpt_path = os.path.join(args.m4_ckpt_dir, f"checkpoint-{step}")
        print(f"\n=== Evaluating M4@{step} ({ckpt_path}) ===", flush=True)
        model = GPT2LMHeadModel.from_pretrained(ckpt_path).to(torch.float32).eval()

        # Probe 3.1
        p31 = run_probe_31_prototypes_and_graph_geometry(
            model, ds42, vocab42, ent_start, ent_end, seed=args.seed
        )
        m4_probe31[str(step)] = p31
        L4_p = p31["prototype_convergence_per_layer"][4]["h_L"]
        L7_p = p31["prototype_convergence_per_layer"][7]["h_L"]
        wr_L4 = p31["transe_vs_linear_operator"]["relation_linear_map_30rels"]["L4_to_L4"]
        tr_L4 = p31["transe_vs_linear_operator"]["transe_offset_consistency"]["L4_proto"]
        print(
            f"  [M4@{step} P3.1 ({p31['elapsed_sec']:.1f}s)] "
            f"L4 ID_LOO cos(raw/cen)={L4_p['id_loo_raw']['cos_own']:.3f}/{L4_p['id_loo_centered']['cos_own']:.3f} "
            f"1NN={L4_p['id_loo_centered']['acc_1nn']:.3f} | "
            f"L4 OOD->ID cos(cen)={L4_p['ood_to_id_centered']['cos_own']:.3f} 1NN={L4_p['ood_to_id_centered']['acc_1nn']:.3f} | "
            f"L7 OOD->ID 1NN={L7_p['ood_to_id_centered']['acc_1nn']:.3f} | "
            f"TransE_L4 gap={tr_L4['gap']:.4f} | W_r_L4 ID_1NN={wr_L4['ridge_affine_id_heldout']['top1']:.3f} "
            f"(cos_cen={wr_L4['ridge_affine_id_heldout']['cos_cen']:.3f})",
            flush=True,
        )

        # Probe 3.2
        p32 = run_probe_32_mlp_jacobians(model, vocab42, jbundle42, probe_Q)
        m4_probe32[str(step)] = p32
        j4 = p32["mlp_layers"]["MLP_4"]
        j7 = p32["mlp_layers"]["MLP_7"]
        e2e = p32["end_to_end_L0_L4"]["id_cosine"]
        print(
            f"  [M4@{step} P3.2 ({p32['elapsed_sec']:.1f}s)] ver={p32['verification']} | "
            f"MLP_4 cen(w/a)={j4['id_1hop_cosine']['centered_within_r']:.3f}/{j4['id_1hop_cosine']['centered_across_r']:.3f} "
            f"M1_withinR2(rel/glob)={j4['m1_linear_approx']['id_heldout_5per_rel']['within_r_R2_rel_J']:.3f}/"
            f"{j4['m1_linear_approx']['id_heldout_5per_rel']['within_r_R2_glob_J']:.3f} "
            f"PR={j4['spectrum']['individual_id_mean']['pr_rank']:.1f} | "
            f"MLP_7 cen(w/a)={j7['id_1hop_cosine']['centered_within_r']:.3f}/{j7['id_1hop_cosine']['centered_across_r']:.3f} "
            f"2h->1h={j7['twohop_pos2_to_1hop_alignment']['centered_cos_same_r']:.3f} | "
            f"E2E cen(w/a)={e2e['centered_within_r']:.3f}/{e2e['centered_across_r']:.3f}",
            flush=True,
        )

        # Probe 3.3 on M4@300K and M4@12K
        if step in (12000, 300000):
            chols_42, _ = precompute_covariance_cholesky(model, inp_cov1_42, pos=1, layers=[4], alpha=0.05)
            ns_a2 = run_suite_a_extended(
                model, vocab42, suite_a42, inp_u1_42, tgt_u1_42, inp_u2_42, tgt_u2_42, chols_42,
                method_name="A2_proto1hop_L4", layer_idx=4, mode="proto1hop", eval_full_suite=False,
            )
            ns_a1 = run_suite_a_extended(
                model, vocab42, suite_a42, inp_u1_42, tgt_u1_42, inp_u2_42, tgt_u2_42, chols_42,
                method_name="A1_ce_L4", layer_idx=4, mode="ce", eval_full_suite=False,
            )
            m4_probe33_nonshared[str(step)] = {
                "A2_proto1hop_L4": ns_a2,
                "A1_ce_L4": ns_a1,
            }
            print(
                f"  [M4@{step} P3.3 Non-shared r2'] "
                f"A2_proto1hop_L4: pre={ns_a2['nonshared_r2']['pre_acc_new']:.4f} -> "
                f"post={ns_a2['nonshared_r2']['post_acc_new']:.4f} "
                f"(MRR={ns_a2['nonshared_r2']['post_mrr_new']:.4f}, p={ns_a2['nonshared_r2']['post_p_new']:.4f}, n={ns_a2['nonshared_r2']['n_paths']}) | "
                f"A1_ce_L4: post={ns_a1['nonshared_r2']['post_acc_new']:.4f} "
                f"(MRR={ns_a1['nonshared_r2']['post_mrr_new']:.4f})",
                flush=True,
            )
        del model

    # Probe 3.4: Cross-graph replication on M3-R2@100K (seed 43)
    m3_rep = run_probe_34_m3_r2_replication(
        m3_pt_path=args.m3_pt_path,
        body_ckpt=ckpt_300k,
        seed43_data_dir=args.data_dir_seed43,
        probe_Q=probe_Q,
        seed=args.seed,
    )

    payload = {
        "experiment": "step3_mlp_kg_geometry_and_m3_replication",
        "seed": args.seed,
        "device": "cpu",
        "dtype": "float32",
        "total_elapsed_sec": round(time.time() - t_global, 2),
        "m4_steps": args.m4_steps,
        "probe_31_m4": m4_probe31,
        "probe_32_m4": m4_probe32,
        "probe_33_nonshared_r2_m4": m4_probe33_nonshared,
        "probe_34_m3_r2_seed43": m3_rep,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"\nSaved Step 3 results to {args.save_path} (total {payload['total_elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
