#!/usr/bin/env python3
"""Exact graph-neighborhood message passing (MP) engine for tied entity embeddings.

Computes the exact decomposition of the cross-entropy gradient on the tied entity
embedding matrix E = W[entity_start_id : entity_start_id + num_entities] over any
edge set S subset D = D_1 U D_2:

  - M_in(u)     [Role A, incoming edges (h, rho, u) in N_in(u)]:
      sum_{(h,rho,u) in N_in(u)} (1 - p(u | h, rho)) * z_{h,rho}
  - M_out(u)    [Role C, outgoing edges (u, rho, t) in N_out(u)]:
      sum_{(u,rho,t) in N_out(u)} J_{u,rho}^T (e_t - e_bar_{u,rho})
      computed via a single VJP on detached `inputs_embeds` (never materializing the
      d x d Jacobian and never accumulating `.grad` on model parameters).
  - M_global(u) [Role B, negative softmax repulsion over S \\ N_in(u)]:
      sum_{(h,rho,t) in S \\ N_in(u)} p(u | h, rho) * z_{h,rho}
      computed via `probs_ent_masked.T @ z_q`.

Combined exact negative-gradient message:
  M_net = M_in + M_out - M_global
  grad_E_mp = -M_net / N_edges        (when include_eos=False, literal PDF tail-only MP)
  grad_E_mp = -M_net / (2 * N_edges)  (when include_eos=True, full M4 tail + </a> loss)

Numerical safeguards:
  - Cancellation-free `1 - p_tail` and `v_q` computed via explicit non-tail sum
    (`probs_non_tail.sum()` and `one_minus_p_tail * e_tail - probs_non_tail @ W`),
    preserving full fp32 precision down to `tail_loss <= 1e-10`.
  - Default mixed-precision mode `bf16` (on bf16-capable GPUs) or `fp32` avoids
    fp16 VJP underflow; when `mp_dtype="fp16"` and `include_eos=False`, per-edge
    unit-norm VJP rescaling preserves exact linearity without underflow.
"""

import math
import time
from typing import Any, Dict, Optional, Union

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from rerun.kg_graph import (
    KGGraph,
    SPLIT_ID_ATOMIC,
    SPLIT_OOD_ATOMIC,
    SPLIT_TRAIN_INFERRED,
    SPLIT_UNKNOWN_ATOMIC,
)

VALID_MP_DTYPES = ("auto", "bf16", "fp32", "fp16")


def resolve_mp_dtype(
    mp_dtype: Optional[str],
    device: torch.device,
    fp16: bool = False,
) -> str:
    """Resolve `mp_dtype` into one of ('fp32', 'bf16', 'fp16')."""
    if mp_dtype is None:
        raw = "fp16" if fp16 else "fp32"
    else:
        raw = mp_dtype.lower()

    if raw not in VALID_MP_DTYPES:
        raise ValueError(f"Unsupported mp_dtype={mp_dtype!r}; expected one of {VALID_MP_DTYPES}.")

    if raw == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return "bf16"
        return "fp32"
    return raw


def _norm_stats(mat: torch.Tensor, denom: float) -> Dict[str, float]:
    """Lightweight norm summary for an (E, d) float32 message matrix."""
    row_norms = torch.linalg.vector_norm(mat, dim=-1)
    frob = float(torch.linalg.matrix_norm(mat, ord="fro").item())
    return {
        "frob_norm": frob,
        "grad_frob_norm": frob / denom if denom > 0 else 0.0,
        "mean_row_norm": float(row_norms.mean().item()),
        "std_row_norm": float(row_norms.std(unbiased=False).item()),
        "max_row_norm": float(row_norms.max().item()),
    }


def _cosine_stats(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> Dict[str, Any]:
    """Entity-wise and global flattened cosine similarity between two (E, d) matrices.

    Returns JSON-safe `None` (never `NaN`) when no valid non-zero pairs exist.
    """
    na = torch.linalg.vector_norm(a, dim=-1)
    nb = torch.linalg.vector_norm(b, dim=-1)
    valid = (na > eps) & (nb > eps)
    n_valid = int(valid.sum().item())
    if n_valid > 0:
        dots = (a[valid] * b[valid]).sum(dim=-1)
        cos = (dots / (na[valid] * nb[valid])).clamp(-1.0, 1.0)
        mean_cos: Optional[float] = float(cos.mean().item())
        median_cos: Optional[float] = float(cos.median().item())
        std_cos: Optional[float] = float(cos.std(unbiased=False).item())
    else:
        mean_cos = None
        median_cos = None
        std_cos = None

    fa = float(torch.linalg.matrix_norm(a, ord="fro").item())
    fb = float(torch.linalg.matrix_norm(b, ord="fro").item())
    if fa > eps and fb > eps:
        global_cos: Optional[float] = max(-1.0, min(1.0, float(((a * b).sum().item()) / (fa * fb))))
    else:
        global_cos = None

    return {
        "mean": mean_cos,
        "median": median_cos,
        "std": std_cos,
        "global": global_cos,
        "n_valid": n_valid,
    }


def _embedding_geometry_stats(E: torch.Tensor) -> Dict[str, float]:
    """Entity embedding norm and singular-value effective rank telemetry."""
    E_f32 = E.detach().float()
    row_norms = torch.linalg.vector_norm(E_f32, dim=-1)
    frob = float(torch.linalg.matrix_norm(E_f32, ord="fro").item())

    sv = torch.linalg.svdvals(E_f32)
    sv_pos = sv.clamp(min=1e-12)
    p = sv_pos / sv_pos.sum()
    entropy = float((-(p * torch.log(p)).sum()).item())
    eff_rank_entropy = float(math.exp(entropy))

    sv_sq = sv * sv
    total_energy = float(sv_sq.sum().item())
    if total_energy > 1e-24:
        pr = float((total_energy * total_energy) / float((sv_sq * sv_sq).sum().item()))
        top1_frac = float(sv_sq[0].item() / total_energy)
        top10_frac = float(sv_sq[: min(10, sv_sq.numel())].sum().item() / total_energy)
    else:
        pr = 0.0
        top1_frac = 0.0
        top10_frac = 0.0

    return {
        "frob_norm": frob,
        "mean_row_norm": float(row_norms.mean().item()),
        "std_row_norm": float(row_norms.std(unbiased=False).item()),
        "min_row_norm": float(row_norms.min().item()),
        "max_row_norm": float(row_norms.max().item()),
        "effective_rank_entropy": eff_rank_entropy,
        "effective_rank_pr": pr,
        "top1_energy_frac": top1_frac,
        "top10_energy_frac": top10_frac,
        "sv_max": float(sv[0].item()),
        "sv_min": float(sv[-1].item()),
    }


def _pack_role_norms(
    M_in: torch.Tensor,
    M_out: torch.Tensor,
    M_global: torch.Tensor,
    denom: float,
) -> Dict[str, Dict[str, float]]:
    M_net = M_in + M_out - M_global
    return {
        "M_in": _norm_stats(M_in, denom),
        "M_out": _norm_stats(M_out, denom),
        "M_global": _norm_stats(M_global, denom),
        "M_net": _norm_stats(M_net, denom),
    }


def _extract_edge_dict(
    edge_tensors: Union[KGGraph, Dict[str, torch.Tensor]],
    entity_start_id: int,
    num_entities: int,
    hop_types: Optional[torch.Tensor],
    edge_splits: Optional[torch.Tensor],
) -> tuple:
    if isinstance(edge_tensors, KGGraph):
        et = edge_tensors.as_edge_tensors()
        ent_start = edge_tensors.entity_start_id
        n_ent = edge_tensors.num_entities
    elif isinstance(edge_tensors, dict):
        et = edge_tensors
        ent_start = entity_start_id
        n_ent = num_entities
    else:
        raise TypeError(f"Expected KGGraph or dict of tensors, got {type(edge_tensors)}")

    h_types = hop_types if hop_types is not None else et.get("hop_type", None)
    e_splits = edge_splits if edge_splits is not None else et.get("edge_split", None)
    return et, ent_start, n_ent, h_types, e_splits


def compute_mp_messages(
    model: GPT2LMHeadModel,
    edge_tensors: Union[KGGraph, Dict[str, torch.Tensor]],
    entity_start_id: int = 50257,
    num_entities: int = 2000,
    chunk_size: int = 2048,
    fp16: bool = False,
    mp_dtype: Optional[str] = None,
    include_eos: bool = False,
    hop_types: Optional[torch.Tensor] = None,
    edge_splits: Optional[torch.Tensor] = None,
    return_telemetry: bool = True,
    eval_mode: bool = True,
) -> Dict[str, Any]:
    """Compute exact MP messages (M_in, M_out, M_global, M_net) and grad_E_mp.

    Args:
        model: Tied GPT2LMHeadModel (`wte.weight.data_ptr() == lm_head.weight.data_ptr()`).
        edge_tensors: `KGGraph` or dict with keys `input_ids`, `head_local`,
            `tail_local`, `pred_pos` (and `eos_pos` if `include_eos=True`).
        entity_start_id: First entity token ID in tokenizer vocab (default 50257).
        num_entities: Number of entity rows (default 2000).
        chunk_size: Number of edges processed per streaming chunk.
        fp16: Legacy boolean alias used only when `mp_dtype is None`.
        mp_dtype: Transformer forward/VJP precision: one of `'auto'`, `'bf16'`,
            `'fp32'`, `'fp16'`. Messages always accumulate in `float32`.
            When `'fp16'` and `include_eos=False`, per-edge unit-norm rescaling
            prevents VJP underflow at small losses.
        include_eos: If False (default), computes literal PDF tail-entity MP
            normalized by N_edges. If True, adds the `</a>` position's exact
            input-side VJP on h and t plus output-side negative softmax on
            entities, normalized by 2 * N_edges (exact M4 CrossEntropyLoss grad).
        hop_types: Optional (N,) tensor of hop types (1 or 2).
        edge_splits: Optional (N,) tensor of SPLIT_* codes for ID/OOD telemetry.
        return_telemetry: Whether to compute and return interpretability telemetry.
        eval_mode: Switch model to eval() during MP pass (default True; restores
            prior train/eval state on exit).

    Returns:
        Dict with keys:
          - `M_in`, `M_out`, `M_global`, `M_net`, `grad_E_mp`: (num_entities, d) float32 tensors on model device
          - `num_edges`: int
          - `include_eos`: bool
          - `mp_dtype`: resolved dtype string ('fp32', 'bf16', or 'fp16')
          - `telemetry`: dict (if return_telemetry=True, else None)
    """
    t0 = time.perf_counter()

    wte = model.transformer.wte
    lm_head = model.lm_head
    if wte.weight.data_ptr() != lm_head.weight.data_ptr():
        raise RuntimeError(
            "compute_mp_messages requires tied wte and lm_head weights "
            f"(got ptrs {wte.weight.data_ptr()} vs {lm_head.weight.data_ptr()})."
        )

    et, ent_start, n_ent, h_types, e_splits = _extract_edge_dict(
        edge_tensors, entity_start_id, num_entities, hop_types, edge_splits
    )
    ent_end = ent_start + n_ent

    input_ids_all = et["input_ids"]
    head_local_all = et["head_local"]
    tail_local_all = et["tail_local"]
    pred_pos_all = et["pred_pos"]
    eos_pos_all = et.get("eos_pos", None)
    if include_eos and eos_pos_all is None:
        raise ValueError("`eos_pos` tensor is required in edge_tensors when include_eos=True.")

    n_edges = int(input_ids_all.shape[0])
    if n_edges == 0:
        raise ValueError("edge_tensors contains 0 edges.")

    device = wte.weight.device
    embed_dim = int(wte.weight.shape[1])
    resolved_dtype = resolve_mp_dtype(mp_dtype=mp_dtype, device=device, fp16=fp16)

    if resolved_dtype == "bf16":
        amp_enabled = True
        amp_dtype = torch.bfloat16
    elif resolved_dtype == "fp16":
        amp_enabled = True
        amp_dtype = torch.float16
    else:
        amp_enabled = False
        amp_dtype = torch.float32

    use_fp16_vjp_rescale = bool(resolved_dtype == "fp16" and not include_eos)

    # Disjoint breakdown buckets for zero-redundant-FLOP telemetry partitioning
    track_splits = bool(return_telemetry and e_splits is not None)
    track_hops = bool(return_telemetry and (h_types is not None or track_splits))

    def _zero_buf() -> torch.Tensor:
        return torch.zeros((n_ent, embed_dim), dtype=torch.float32, device=device)

    if track_splits:
        buckets = {
            "id_atomic": (_zero_buf(), _zero_buf(), _zero_buf()),
            "ood_atomic": (_zero_buf(), _zero_buf(), _zero_buf()),
            "unk_atomic": (_zero_buf(), _zero_buf(), _zero_buf()),
            "hop2": (_zero_buf(), _zero_buf(), _zero_buf()),
        }
        bucket_counts = {k: 0 for k in buckets}
        bucket_loss_sum = {k: 0.0 for k in buckets}
        bucket_correct_sum = {k: 0 for k in buckets}
    elif track_hops:
        buckets = {
            "hop1": (_zero_buf(), _zero_buf(), _zero_buf()),
            "hop2": (_zero_buf(), _zero_buf(), _zero_buf()),
        }
        bucket_counts = {k: 0 for k in buckets}
        bucket_loss_sum = {k: 0.0 for k in buckets}
        bucket_correct_sum = {k: 0 for k in buckets}
    else:
        M_in = _zero_buf()
        M_out = _zero_buf()
        M_global = _zero_buf()

    total_tail_loss_sum = 0.0
    total_eos_loss_sum = 0.0
    total_tail_correct = 0

    was_training = model.training
    saved_req_grad = [p.requires_grad for p in model.parameters()]

    try:
        if eval_mode:
            model.eval()
        # Temporarily disable requires_grad on model weights so autograd.grad
        # skips saving weight-gradient activations and cannot touch param.grad.
        for p in model.parameters():
            p.requires_grad_(False)

        W_full = wte.weight.detach()
        W_full_f32 = W_full.float()

        for start in range(0, n_edges, chunk_size):
            end = min(start + chunk_size, n_edges)
            B = end - start

            ids_c = input_ids_all[start:end].to(device=device, non_blocking=True)
            h_loc = head_local_all[start:end].to(device=device, non_blocking=True)
            t_loc = tail_local_all[start:end].to(device=device, non_blocking=True)
            p_pos = pred_pos_all[start:end].to(device=device, non_blocking=True)
            e_pos = (
                eos_pos_all[start:end].to(device=device, non_blocking=True)
                if include_eos
                else None
            )

            # In eval mode (no dropout), GPT-2 is strictly causal so slicing to
            # max needed position + 1 is mathematically identical and ~3x faster.
            if not model.training:
                max_pos = int((e_pos if include_eos else p_pos).max().item())
                ids_in = ids_c[:, : max_pos + 1]
            else:
                ids_in = ids_c

            batch_idx = torch.arange(B, device=device)

            with torch.no_grad():
                inputs_embeds = F.embedding(ids_in, W_full)
            inputs_embeds = inputs_embeds.detach().requires_grad_(True)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_enabled,
            ):
                transformer_out = model.transformer(
                    inputs_embeds=inputs_embeds,
                    use_cache=False,
                )
                hidden_states = transformer_out[0]

            z_q = hidden_states[batch_idx, p_pos, :]  # (B, d)
            z_q_det = z_q.detach().float()

            with torch.no_grad():
                logits = F.linear(z_q_det, W_full_f32)  # (B, V)
                log_probs = F.log_softmax(logits, dim=-1)
                probs = log_probs.exp()

                tail_ids = ent_start + t_loc
                p_tail = probs[batch_idx, tail_ids].clone()  # (B,)
                tail_corr_vec = logits.argmax(dim=-1) == tail_ids

                # Cancellation-free non-tail probability mass & target vector
                probs[batch_idx, tail_ids] = 0.0  # probs is now probs_non_tail in-place
                one_minus_p_tail = probs.sum(dim=-1)  # (B,)

                tail_loss_vec = torch.where(
                    p_tail > 0.99,
                    torch.log1p(one_minus_p_tail / p_tail.clamp(min=1e-38)),
                    -log_probs[batch_idx, tail_ids],
                )

                total_tail_loss_sum += float(tail_loss_vec.sum().item())
                total_tail_correct += int(tail_corr_vec.sum().item())

                msg_in_edge = one_minus_p_tail.unsqueeze(-1) * z_q_det  # (B, d)

                # Clone only the (B, E) entity slice so full (B, V) storage can be freed immediately
                probs_ent_masked = probs[:, ent_start:ent_end].clone()  # (B, E)

                e_tail = W_full_f32[tail_ids]  # (B, d)
                v_q = one_minus_p_tail.unsqueeze(-1) * e_tail - (probs @ W_full_f32)  # (B, d)

                del logits, log_probs, probs

            if include_eos:
                z_eos = hidden_states[batch_idx, e_pos, :]  # (B, d)
                z_eos_det = z_eos.detach().float()
                with torch.no_grad():
                    eos_targets = ids_c[batch_idx, e_pos + 1]
                    logits_eos = F.linear(z_eos_det, W_full_f32)
                    log_probs_eos = F.log_softmax(logits_eos, dim=-1)
                    probs_eos = log_probs_eos.exp()

                    p_eos = probs_eos[batch_idx, eos_targets].clone()
                    probs_eos[batch_idx, eos_targets] = 0.0  # probs_non_eos in-place
                    one_minus_p_eos = probs_eos.sum(dim=-1)

                    eos_loss_vec = torch.where(
                        p_eos > 0.99,
                        torch.log1p(one_minus_p_eos / p_eos.clamp(min=1e-38)),
                        -log_probs_eos[batch_idx, eos_targets],
                    )
                    total_eos_loss_sum += float(eos_loss_vec.sum().item())

                    probs_eos_ent = probs_eos[:, ent_start:ent_end].clone()  # (B, E)
                    e_eos = W_full_f32[eos_targets]
                    v_eos = one_minus_p_eos.unsqueeze(-1) * e_eos - (probs_eos @ W_full_f32)

                    del logits_eos, log_probs_eos, probs_eos

            # Single VJP w.r.t. detached inputs_embeds (outside autocast).
            # For fp16 + include_eos=False, rescale v_q per-edge to unit norm before
            # backward and multiply back by v_norm afterward to prevent fp16 underflow.
            if use_fp16_vjp_rescale:
                v_norm_raw = torch.linalg.vector_norm(v_q, dim=-1, keepdim=True)  # (B, 1)
                v_nonzero = v_norm_raw > 0.0
                v_denom = v_norm_raw.clamp(min=1e-30)
                v_q_vjp = torch.where(v_nonzero, v_q / v_denom, torch.zeros_like(v_q))
                scalar = (z_q.float() * v_q_vjp).sum()
            else:
                scalar = (z_q.float() * v_q).sum()
                if include_eos:
                    scalar = scalar + (z_eos.float() * v_eos).sum()

            grad_inputs = torch.autograd.grad(
                scalar,
                inputs_embeds,
                retain_graph=False,
                create_graph=False,
            )[0]

            msg_out_head = grad_inputs[:, 0, :].detach().float()  # (B, d)
            if use_fp16_vjp_rescale:
                msg_out_head = msg_out_head * torch.where(
                    v_nonzero, v_norm_raw, torch.zeros_like(v_norm_raw)
                )

            if include_eos:
                msg_out_tail_eos = grad_inputs[batch_idx, e_pos, :].detach().float()

            def _accum_mask(
                mask: torch.Tensor,
                b_in: torch.Tensor,
                b_out: torch.Tensor,
                b_glob: torch.Tensor,
            ) -> None:
                b_in.index_add_(0, t_loc[mask], msg_in_edge[mask])
                b_out.index_add_(0, h_loc[mask], msg_out_head[mask])
                b_glob.addmm_(probs_ent_masked[mask].T, z_q_det[mask])
                if include_eos:
                    b_out.index_add_(0, t_loc[mask], msg_out_tail_eos[mask])
                    b_glob.addmm_(probs_eos_ent[mask].T, z_eos_det[mask])

            with torch.no_grad():
                if track_splits:
                    sp_c = e_splits[start:end].to(device=device, non_blocking=True)
                    mask_map = (
                        ("id_atomic", sp_c == SPLIT_ID_ATOMIC),
                        ("ood_atomic", sp_c == SPLIT_OOD_ATOMIC),
                        ("unk_atomic", sp_c == SPLIT_UNKNOWN_ATOMIC),
                        ("hop2", sp_c == SPLIT_TRAIN_INFERRED),
                    )
                    for name, m in mask_map:
                        cnt = int(m.sum().item())
                        if cnt == 0:
                            continue
                        b_in, b_out, b_glob = buckets[name]
                        _accum_mask(m, b_in, b_out, b_glob)
                        bucket_counts[name] += cnt
                        bucket_loss_sum[name] += float(tail_loss_vec[m].sum().item())
                        bucket_correct_sum[name] += int(tail_corr_vec[m].sum().item())
                elif track_hops:
                    hp_c = h_types[start:end].to(device=device, non_blocking=True)
                    for name, m in (("hop1", hp_c == 1), ("hop2", hp_c == 2)):
                        cnt = int(m.sum().item())
                        if cnt == 0:
                            continue
                        b_in, b_out, b_glob = buckets[name]
                        _accum_mask(m, b_in, b_out, b_glob)
                        bucket_counts[name] += cnt
                        bucket_loss_sum[name] += float(tail_loss_vec[m].sum().item())
                        bucket_correct_sum[name] += int(tail_corr_vec[m].sum().item())
                else:
                    M_in.index_add_(0, t_loc, msg_in_edge)
                    M_out.index_add_(0, h_loc, msg_out_head)
                    M_global.addmm_(probs_ent_masked.T, z_q_det)
                    if include_eos:
                        M_out.index_add_(0, t_loc, msg_out_tail_eos)
                        M_global.addmm_(probs_eos_ent.T, z_eos_det)

        # Assemble total and hop-level matrices from disjoint buckets
        if track_splits:
            assert sum(bucket_counts.values()) == n_edges, (
                f"Split bucket count mismatch: {sum(bucket_counts.values())} != {n_edges} "
                f"(counts={bucket_counts})"
            )
            id_in, id_out, id_glob = buckets["id_atomic"]
            ood_in, ood_out, ood_glob = buckets["ood_atomic"]
            unk_in, unk_out, unk_glob = buckets["unk_atomic"]
            h2_in, h2_out, h2_glob = buckets["hop2"]

            h1_in = id_in + ood_in + unk_in
            h1_out = id_out + ood_out + unk_out
            h1_glob = id_glob + ood_glob + unk_glob

            M_in = h1_in + h2_in
            M_out = h1_out + h2_out
            M_global = h1_glob + h2_glob
        elif track_hops:
            assert sum(bucket_counts.values()) == n_edges, (
                f"Hop bucket count mismatch: {sum(bucket_counts.values())} != {n_edges} "
                f"(counts={bucket_counts})"
            )
            h1_in, h1_out, h1_glob = buckets["hop1"]
            h2_in, h2_out, h2_glob = buckets["hop2"]

            M_in = h1_in + h2_in
            M_out = h1_out + h2_out
            M_global = h1_glob + h2_glob

        M_net = M_in + M_out - M_global
        denom = float(2 * n_edges) if include_eos else float(n_edges)
        grad_E_mp = -M_net / denom

        telemetry: Optional[Dict[str, Any]] = None
        if return_telemetry:
            with torch.no_grad():
                E_mat = W_full_f32[ent_start:ent_end]
                mean_tail_loss = total_tail_loss_sum / n_edges
                mean_tail_acc = total_tail_correct / n_edges
                mean_full_loss = (
                    (total_tail_loss_sum + total_eos_loss_sum) / (2.0 * n_edges)
                    if include_eos
                    else mean_tail_loss
                )

                cosines: Dict[str, Any] = {
                    "cos_in_out": _cosine_stats(M_in, M_out),
                    "cos_in_neg_global": _cosine_stats(M_in, -M_global),
                    "cos_out_neg_global": _cosine_stats(M_out, -M_global),
                }

                breakdown: Dict[str, Any] = {}
                if track_hops:
                    h1_net = h1_in + h1_out - h1_glob
                    h2_net = h2_in + h2_out - h2_glob
                    n_h1 = (
                        bucket_counts["id_atomic"]
                        + bucket_counts["ood_atomic"]
                        + bucket_counts["unk_atomic"]
                        if track_splits
                        else bucket_counts["hop1"]
                    )
                    n_h2 = bucket_counts["hop2"]
                    d_h1 = float(2 * n_h1 if include_eos else n_h1) if n_h1 > 0 else 1.0
                    d_h2 = float(2 * n_h2 if include_eos else n_h2) if n_h2 > 0 else 1.0

                    if n_h1 > 0:
                        h1_loss = (
                            (
                                bucket_loss_sum["id_atomic"]
                                + bucket_loss_sum["ood_atomic"]
                                + bucket_loss_sum["unk_atomic"]
                            )
                            / n_h1
                            if track_splits
                            else bucket_loss_sum["hop1"] / n_h1
                        )
                        h1_acc = (
                            (
                                bucket_correct_sum["id_atomic"]
                                + bucket_correct_sum["ood_atomic"]
                                + bucket_correct_sum["unk_atomic"]
                            )
                            / n_h1
                            if track_splits
                            else bucket_correct_sum["hop1"] / n_h1
                        )
                        breakdown["hop1"] = {
                            "num_edges": n_h1,
                            "tail_loss": h1_loss,
                            "tail_acc": h1_acc,
                            "norms": _pack_role_norms(h1_in, h1_out, h1_glob, d_h1),
                        }
                    if n_h2 > 0:
                        breakdown["hop2"] = {
                            "num_edges": n_h2,
                            "tail_loss": bucket_loss_sum["hop2"] / n_h2,
                            "tail_acc": bucket_correct_sum["hop2"] / n_h2,
                            "norms": _pack_role_norms(h2_in, h2_out, h2_glob, d_h2),
                        }
                    if n_h1 > 0 and n_h2 > 0:
                        cosines["cos_1hop_2hop"] = _cosine_stats(h1_net, h2_net)
                        cosines["cos_1hop_2hop_in"] = _cosine_stats(h1_in, h2_in)
                        cosines["cos_1hop_2hop_out"] = _cosine_stats(h1_out, h2_out)

                if track_splits:
                    n_id = bucket_counts["id_atomic"]
                    n_ood = bucket_counts["ood_atomic"]
                    if n_id > 0:
                        d_id = float(2 * n_id if include_eos else n_id)
                        breakdown["id_atomic"] = {
                            "num_edges": n_id,
                            "tail_loss": bucket_loss_sum["id_atomic"] / n_id,
                            "tail_acc": bucket_correct_sum["id_atomic"] / n_id,
                            "norms": _pack_role_norms(id_in, id_out, id_glob, d_id),
                        }
                    if n_ood > 0:
                        d_ood = float(2 * n_ood if include_eos else n_ood)
                        breakdown["ood_atomic"] = {
                            "num_edges": n_ood,
                            "tail_loss": bucket_loss_sum["ood_atomic"] / n_ood,
                            "tail_acc": bucket_correct_sum["ood_atomic"] / n_ood,
                            "norms": _pack_role_norms(ood_in, ood_out, ood_glob, d_ood),
                        }
                    if n_id > 0 and n_ood > 0:
                        id_net = id_in + id_out - id_glob
                        ood_net = ood_in + ood_out - ood_glob
                        cosines["cos_id1_ood1"] = _cosine_stats(id_net, ood_net)

                telemetry = {
                    "num_edges": n_edges,
                    "include_eos": include_eos,
                    "mp_dtype": resolved_dtype,
                    "wall_sec": round(time.perf_counter() - t0, 4),
                    "loss": {
                        "tail_loss": mean_tail_loss,
                        "full_loss": mean_full_loss,
                        "eos_loss": (total_eos_loss_sum / n_edges) if include_eos else None,
                        "tail_acc": mean_tail_acc,
                    },
                    "norms": _pack_role_norms(M_in, M_out, M_global, denom),
                    "cosines": cosines,
                    "breakdown": breakdown,
                    "embedding_geometry": _embedding_geometry_stats(E_mat),
                }

        return {
            "M_in": M_in,
            "M_out": M_out,
            "M_global": M_global,
            "M_net": M_net,
            "grad_E_mp": grad_E_mp,
            "num_edges": n_edges,
            "include_eos": include_eos,
            "mp_dtype": resolved_dtype,
            "telemetry": telemetry,
        }
    finally:
        for p, req in zip(model.parameters(), saved_req_grad):
            p.requires_grad_(req)
        model.train(was_training)
