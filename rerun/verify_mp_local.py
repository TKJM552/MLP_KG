#!/usr/bin/env python3
"""Comprehensive local CPU verification suite for M4-MP (Phase 0 & Phase 1).

Verifies:
  1. KGGraph construction on seed-42 dataset (or deterministic fallback), adjacency
     consistency, zero test leakage (+ negative leakage test), and exact M4 GPT-2
     initialization parity (`vocab_size=52464`, tied weights, param counts).
  2. Exact algebraic gradient identity (`max_abs_diff < 1e-5` in fp32) for BOTH:
       (a) `include_eos=False` (literal PDF tail-entity MP)
       (b) `include_eos=True`  (unmodified M4 CrossEntropyLoss over tail + `</a>`)
     including self-loops, multi-chunk streaming, zero model `.grad` pollution, and
     exact hop-breakdown additivity.
  3. Body-step isolation: 5 body steps with high lr & wd=0.1 leave entity rows
     bit-for-bit identical while updating body & relation rows.
  4. Explicit MP step: updates entity rows via `opt_entity`, keeps body & relation
     rows bit-for-bit identical, preserves `wte`/`lm_head` pointer tying, and emits
     finite, consistent telemetry.
  5. End-to-end Save + `--resume` exact parity: 4 steps + resume 4 steps matches
     8 uninterrupted steps (with MP steps firing both before and after resume).
  6. HuggingFace checkpoint load + `rerun/eval_curves.py` + `rerun/circuit_eval.py`
     compatibility + `train_m4_mp.py --dry_run`.
  7. Low-loss (`tail_loss ~ 1e-6` and `~ 1e-7`) numerical stability vs fp64 ground truth
     for `mp_dtype="fp32"`, `"bf16"`, and unit-rescaled `"fp16"` (proving cancellation-free
     `1 - p_tail`, `v_q`, `tail_loss`, and VJP stay accurate without zero-collapse).
  8. Mid-checkpoint crash + `--resume` telemetry truncation, strict JSON validation
     (zero bare NaN/Infinity), `--keep_latest_state_only` pruning, resume CLI mismatch
     warnings, and EOS probe truncation.
"""

import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rerun.circuit_eval import build_graph_lookup, evaluate_checkpoint
from rerun.eval_curves import aggregate_run
from rerun.gen_data import generate_composition_dataset
from rerun.kg_graph import (
    SPLIT_ID_ATOMIC,
    SPLIT_OOD_ATOMIC,
    SPLIT_TRAIN_INFERRED,
    load_kg_graph,
)
from rerun.mp_engine import _cosine_stats, compute_mp_messages
from rerun.train_m4_mp import (
    body_step,
    build_body_optimizer_and_scheduler,
    build_entity_optimizer_and_scheduler,
    evaluate_probes,
    init_m4_model_and_tokenizer,
    mp_entity_step,
    parse_args,
    run_training,
)


def _banner(title: str) -> None:
    print(f"\n{'=' * 74}\n[TEST] {title}\n{'=' * 74}")


def _make_tiny_dataset(out_dir: str, seed: int = 123) -> str:
    """Create a small, fast, fully structured composition KG dataset."""
    generate_composition_dataset(
        out_dir=out_dir,
        seed=seed,
        num_entities=48,
        num_relations=12,
        out_degree=4,
        ood_ratio=0.10,
        iid_test_prob=0.10,
        phi=1.5,
        test_size=40,
    )
    return out_dir


def test_1_kg_graph_and_m4_init(tiny_dir: str) -> dict:
    _banner("1. KGGraph Construction, Zero Leakage, & M4 Init Parity")
    full_data_dir = os.path.join(REPO_ROOT, "data", "composition.2000.200.9.0_seed42")
    used_full = os.path.isfile(os.path.join(full_data_dir, "train.json"))
    target_dir = full_data_dir if used_full else tiny_dir

    graph, tok = load_kg_graph(target_dir, check_test_leakage=True)
    summary = graph.summary_dict()
    print(f"  Loaded KGGraph from {'full seed-42' if used_full else 'tiny fallback'}: {target_dir}")
    print(
        f"  edges={graph.num_edges} (1hop={graph.num_1hop}, 2hop={graph.num_2hop}, "
        f"id_atomic={graph.num_id_atomic}, ood_atomic={graph.num_ood_atomic})"
    )

    if used_full:
        assert graph.num_entities == 2000
        assert graph.num_relations == 200
        assert graph.entity_start_id == 50257
        assert graph.entity_end_id == 52257
        assert graph.relation_start_id == 52257
        assert graph.relation_end_id == 52457
        assert graph.eos_answer_token_id == 52460
        assert graph.pad_token_id == 50256
        assert graph.tokenizer_vocab_size == 52463
        assert graph.num_edges == 382000
        assert graph.num_1hop == 40000
        assert graph.num_2hop == 342000
        assert graph.num_id_atomic == 38000
        assert graph.num_ood_atomic == 2000

    assert graph.leakage_checked is True
    assert all(v == 0 for v in graph.leakage_counts.values()), f"Leakage found: {graph.leakage_counts}"

    # Adjacency consistency check
    assert len(graph.N_in) == graph.num_entities
    assert len(graph.N_out) == graph.num_entities
    assert sum(len(adj) for adj in graph.N_in) == graph.num_edges
    assert sum(len(adj) for adj in graph.N_out) == graph.num_edges
    for u in range(min(50, graph.num_entities)):
        for e in graph.N_in[u]:
            assert int(graph.tail_local[e].item()) == u
        for e in graph.N_out[u]:
            assert int(graph.head_local[e].item()) == u

    # Negative test: verify leakage detection raises RuntimeError if a test item is injected into train
    with tempfile.TemporaryDirectory() as leak_dir:
        for fname in ("vocab.json", "test.json"):
            with open(os.path.join(tiny_dir, fname), "r", encoding="utf-8") as f:
                data = json.load(f)
            with open(os.path.join(leak_dir, fname), "w", encoding="utf-8") as f:
                json.dump(data, f)
        with open(os.path.join(tiny_dir, "train.json"), "r", encoding="utf-8") as f:
            tr = json.load(f)
        with open(os.path.join(tiny_dir, "test.json"), "r", encoding="utf-8") as f:
            te = json.load(f)
        leaked_item = next(x for x in te if x["type"] == "test_inferred_iid")
        tr.append({"input_text": leaked_item["input_text"], "target_text": leaked_item["target_text"]})
        with open(os.path.join(leak_dir, "train.json"), "w", encoding="utf-8") as f:
            json.dump(tr, f)
        caught = False
        try:
            load_kg_graph(leak_dir, check_test_leakage=True)
        except RuntimeError as e:
            caught = "leakage" in str(e).lower()
        assert caught, "Expected RuntimeError on leaked test_inferred_iid item!"

    # Verify M4 init parity on vocab size, padding to multiple of 8, and weight tying
    vocab_path = os.path.join(target_dir, "vocab.json")
    model_m4, tok_m4 = init_m4_model_and_tokenizer(vocab_path, manual_seed=42, n_layer=2, n_head=12)
    padded_v = model_m4.transformer.wte.weight.shape[0]
    assert padded_v % 8 == 0
    if used_full:
        assert len(tok_m4) == 52463
        assert padded_v == 52464
    assert model_m4.transformer.wte.weight.data_ptr() == model_m4.lm_head.weight.data_ptr()
    assert model_m4.config.embd_pdrop == 0.1
    assert model_m4.config.attn_pdrop == 0.1
    assert model_m4.config.resid_pdrop == 0.1

    print(
        f"  [PASS] KGGraph validated (0 leakage, negative leakage caught, "
        f"vocab={len(tok_m4)} -> padded={padded_v}, tied wte/lm_head)."
    )
    return {"used_full_seed42": used_full, "vocab_padded": padded_v, "num_edges": graph.num_edges}


def test_2_exact_gradient_identity(tiny_dir: str) -> dict:
    _banner("2. Exact Algebraic Gradient Identity (include_eos=False & include_eos=True)")
    graph, _ = load_kg_graph(tiny_dir, check_test_leakage=True)
    vocab_path = os.path.join(tiny_dir, "vocab.json")

    model, _ = init_m4_model_and_tokenizer(vocab_path, manual_seed=42, n_layer=2, n_head=12)
    model.eval()

    # Build a subset of ~120 edges (mix of 1-hop & 2-hop) PLUS an explicit self-loop (h == t)
    hop1_idx = torch.where(graph.hop_type == 1)[0][:60]
    hop2_idx = torch.where(graph.hop_type == 2)[0][:60]
    sub_idx = torch.cat([hop1_idx, hop2_idx], dim=0)
    et = graph.as_edge_tensors(sub_idx)

    # Inject a synthetic self-loop on edge 0 (h == t) to stress-test repeated entity tokens
    et = {k: v.clone() for k, v in et.items()}
    h0 = int(et["head_local"][0].item())
    h0_tok = graph.entity_start_id + h0
    p0 = int(et["pred_pos"][0].item())
    et["tail_local"][0] = h0
    et["input_ids"][0, p0 + 1] = h0_tok
    et["lm_labels"][0, p0 + 1] = h0_tok

    ent_s, ent_e = graph.entity_start_id, graph.entity_end_id

    # --- Case A: include_eos=False (literal PDF tail-entity MP) ---
    # Reference autograd on tail-only labels (mask out </a> token)
    tail_only_labels = et["lm_labels"].clone()
    batch_ar = torch.arange(tail_only_labels.shape[0])
    tail_only_labels[batch_ar, et["eos_pos"] + 1] = -100

    model.zero_grad(set_to_none=True)
    out_tail = model(input_ids=et["input_ids"], labels=tail_only_labels)
    out_tail.loss.backward()
    ref_grad_tail = model.transformer.wte.weight.grad[ent_s:ent_e].detach().clone()

    # Sentinel check: ensure compute_mp_messages NEVER modifies existing model `.grad`
    model.zero_grad(set_to_none=True)
    mp_tail = compute_mp_messages(
        model=model,
        edge_tensors=et,
        entity_start_id=ent_s,
        num_entities=graph.num_entities,
        chunk_size=19,  # intentionally non-dividing chunk size
        fp16=False,
        include_eos=False,
        return_telemetry=True,
        eval_mode=True,
    )
    for name, p in model.named_parameters():
        assert p.grad is None, f"compute_mp_messages polluted .grad on {name}!"

    diff_tail = (mp_tail["grad_E_mp"] - ref_grad_tail).abs()
    max_abs_tail = float(diff_tail.max().item())
    rel_tail = float(
        torch.linalg.matrix_norm(mp_tail["grad_E_mp"] - ref_grad_tail).item()
        / max(1e-12, torch.linalg.matrix_norm(ref_grad_tail).item())
    )
    print(f"  [include_eos=False] max_abs_diff={max_abs_tail:.3e}, rel_frob_diff={rel_tail:.3e}")
    assert max_abs_tail < 1e-5, f"Tail-only MP gradient mismatch: {max_abs_tail:.3e}"

    # Verify loss value parity too
    ref_loss_tail = float(out_tail.loss.item())
    mp_loss_tail = float(mp_tail["telemetry"]["loss"]["tail_loss"])
    assert abs(ref_loss_tail - mp_loss_tail) < 1e-5, (
        f"Tail loss mismatch: {ref_loss_tail} vs {mp_loss_tail}"
    )

    # --- Case B: include_eos=True (exact unmodified M4 CrossEntropyLoss over tail + </a>) ---
    model.zero_grad(set_to_none=True)
    out_full = model(input_ids=et["input_ids"], labels=et["lm_labels"])
    out_full.loss.backward()
    ref_grad_full = model.transformer.wte.weight.grad[ent_s:ent_e].detach().clone()

    model.zero_grad(set_to_none=True)
    mp_full = compute_mp_messages(
        model=model,
        edge_tensors=et,
        entity_start_id=ent_s,
        num_entities=graph.num_entities,
        chunk_size=23,  # non-dividing chunk size
        fp16=False,
        include_eos=True,
        return_telemetry=True,
        eval_mode=True,
    )
    for name, p in model.named_parameters():
        assert p.grad is None, f"compute_mp_messages(include_eos=True) polluted .grad on {name}!"

    diff_full = (mp_full["grad_E_mp"] - ref_grad_full).abs()
    max_abs_full = float(diff_full.max().item())
    rel_full = float(
        torch.linalg.matrix_norm(mp_full["grad_E_mp"] - ref_grad_full).item()
        / max(1e-12, torch.linalg.matrix_norm(ref_grad_full).item())
    )
    print(f"  [include_eos=True ] max_abs_diff={max_abs_full:.3e}, rel_frob_diff={rel_full:.3e}")
    assert max_abs_full < 1e-5, f"Full M4 MP gradient mismatch: {max_abs_full:.3e}"

    ref_loss_full = float(out_full.loss.item())
    mp_loss_full = float(mp_full["telemetry"]["loss"]["full_loss"])
    assert abs(ref_loss_full - mp_loss_full) < 1e-5, (
        f"Full loss mismatch: {ref_loss_full} vs {mp_loss_full}"
    )

    # Verify algebraic identity M_net == M_in + M_out - M_global
    recon = mp_tail["M_in"] + mp_tail["M_out"] - mp_tail["M_global"]
    assert torch.allclose(recon, mp_tail["M_net"], atol=1e-6)

    print("  [PASS] Both include_eos=False and include_eos=True match PyTorch autograd (< 1e-5).")
    return {
        "max_abs_diff_tail_only": max_abs_tail,
        "rel_frob_diff_tail_only": rel_tail,
        "max_abs_diff_full_m4": max_abs_full,
        "rel_frob_diff_full_m4": rel_full,
    }


def test_3_body_step_isolation(tiny_dir: str) -> None:
    _banner("3. Body-Step Isolation (Bit-Exact Zero Grad & Zero Weight-Decay Leak)")
    graph, _ = load_kg_graph(tiny_dir, check_test_leakage=True)
    vocab_path = os.path.join(tiny_dir, "vocab.json")

    model, _ = init_m4_model_and_tokenizer(vocab_path, manual_seed=42, n_layer=2, n_head=12)
    # High lr + real wd=0.1 + 0 warmup so any leak would be large and unmistakable
    opt_body, sched_body = build_body_optimizer_and_scheduler(
        model, learning_rate=1e-3, weight_decay=0.1, warmup_steps=0
    )

    ent_s, ent_e = graph.entity_start_id, graph.entity_end_id
    rel_s, rel_e = graph.relation_start_id, graph.relation_end_id

    ent_before = model.transformer.wte.weight.data[ent_s:ent_e].clone()
    rel_before = model.transformer.wte.weight.data[rel_s:rel_e].clone()
    mlp_before = model.transformer.h[0].mlp.c_fc.weight.data.clone()

    for step in range(5):
        sl = slice(step * 16, (step + 1) * 16)
        info = body_step(
            model=model,
            batch_input_ids=graph.input_ids[sl],
            batch_lm_labels=graph.lm_labels[sl],
            opt_body=opt_body,
            sched_body=sched_body,
            entity_start=ent_s,
            entity_end=ent_e,
            max_grad_norm=1.0,
            fp16=False,
            scaler=None,
        )
        assert math.isfinite(info["loss"])

    ent_after = model.transformer.wte.weight.data[ent_s:ent_e]
    rel_after = model.transformer.wte.weight.data[rel_s:rel_e]
    mlp_after = model.transformer.h[0].mlp.c_fc.weight.data

    assert torch.equal(ent_before, ent_after), (
        f"Entity rows changed during body steps! max_diff={(ent_before - ent_after).abs().max().item()}"
    )
    assert not torch.equal(rel_before, rel_after), "Relation rows did not update during body steps!"
    assert not torch.equal(mlp_before, mlp_after), "MLP weights did not update during body steps!"
    assert model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr()

    print(
        f"  [PASS] After 5 body steps (lr=1e-3, wd=0.1): entity rows bit-identical "
        f"(max_diff=0.0), rel max_diff={(rel_before - rel_after).abs().max().item():.3e}, "
        f"mlp max_diff={(mlp_before - mlp_after).abs().max().item():.3e}."
    )


def _assert_all_finite_numbers(obj, prefix: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_numbers(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite_numbers(v, f"{prefix}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite telemetry float at {prefix}: {obj}"


def test_4_explicit_mp_step(tiny_dir: str) -> None:
    _banner("4. Explicit MP Step (Entity Update, Body Freeze, Tying, Telemetry)")
    graph, _ = load_kg_graph(tiny_dir, check_test_leakage=True)
    vocab_path = os.path.join(tiny_dir, "vocab.json")

    model, _ = init_m4_model_and_tokenizer(vocab_path, manual_seed=42, n_layer=2, n_head=12)
    ent_s, ent_e = graph.entity_start_id, graph.entity_end_id
    rel_s, rel_e = graph.relation_start_id, graph.relation_end_id

    entity_param, opt_entity, sched_entity = build_entity_optimizer_and_scheduler(
        model,
        entity_start=ent_s,
        entity_end=ent_e,
        mp_lr=1e-2,
        mp_wd=0.1,
        mp_warmup_steps=2,
    )

    ent_before = model.transformer.wte.weight.data[ent_s:ent_e].clone()
    rel_before = model.transformer.wte.weight.data[rel_s:rel_e].clone()
    mlp_before = model.transformer.h[0].mlp.c_fc.weight.data.clone()

    for _ in range(2):
        res = mp_entity_step(
            model=model,
            graph=graph,
            entity_param=entity_param,
            opt_entity=opt_entity,
            sched_entity=sched_entity,
            chunk_size=64,
            fp16=False,
            include_eos=False,
            max_grad_norm=1.0,
            return_telemetry=True,
        )

    ent_after = model.transformer.wte.weight.data[ent_s:ent_e]
    rel_after = model.transformer.wte.weight.data[rel_s:rel_e]
    mlp_after = model.transformer.h[0].mlp.c_fc.weight.data

    assert not torch.equal(ent_before, ent_after), "Entity rows did not update during MP step!"
    assert torch.equal(rel_before, rel_after), "Relation rows unexpectedly changed during MP step!"
    assert torch.equal(mlp_before, mlp_after), "Body MLP weights unexpectedly changed during MP step!"
    assert model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr()

    tel = res["telemetry"]
    assert tel is not None
    _assert_all_finite_numbers(tel)
    for key in ("cos_in_out", "cos_in_neg_global", "cos_out_neg_global", "cos_1hop_2hop"):
        assert key in tel["cosines"], f"Missing cosine telemetry key: {key}"
    for key in ("hop1", "hop2", "id_atomic", "ood_atomic"):
        assert key in tel["breakdown"], f"Missing breakdown telemetry key: {key}"
    geom = tel["embedding_geometry"]
    assert 1.0 <= geom["effective_rank_entropy"] <= min(graph.num_entities, 768)

    print(
        f"  [PASS] MP steps updated entities (delta_frob={res['entity_delta_frob_norm']:.4f}), "
        f"preserved body/relations bit-identically & wte/lm_head tying, "
        f"eff_rank={geom['effective_rank_entropy']:.2f}, "
        f"cos(1hop,2hop)={tel['cosines']['cos_1hop_2hop']['mean']:.4f}."
    )


def test_5_save_resume_exact_parity(tiny_dir: str) -> tuple:
    _banner("5. Save + --resume Exact Parity (4 + 4 == 8 Uninterrupted Steps)")
    tmp_root = tempfile.mkdtemp(prefix="m4_mp_resume_test_")
    dir_uninterrupted = os.path.join(tmp_root, "run_8")
    dir_resumed = os.path.join(tmp_root, "run_4_plus_4")

    common = [
        "--data_dir", tiny_dir,
        "--manual_seed", "42",
        "--n_layer", "2",
        "--n_head", "12",
        "--train_batch_size", "32",
        "--eval_batch_size", "64",
        "--learning_rate", "1e-3",
        "--weight_decay", "0.1",
        "--warmup_steps", "2",
        "--mp_every", "2",
        "--mp_inner_steps", "1",
        "--mp_chunk_size", "64",
        "--mp_lr", "1e-2",
        "--mp_wd", "0.1",
        "--mp_warmup_steps", "2",
        "--save_step_dense", "-1",
        "--log_every", "100",
        "--no_cuda",
    ]

    # Run A: 8 uninterrupted steps
    args_a = parse_args(common + [
        "--output_dir", dir_uninterrupted,
        "--max_steps", "8",
        "--save_step", "8",
        "--overwrite_output_dir",
    ])
    run_training(args_a)

    # Run B part 1: 4 steps -> saves checkpoint-4
    args_b1 = parse_args(common + [
        "--output_dir", dir_resumed,
        "--max_steps", "4",
        "--save_step", "4",
        "--overwrite_output_dir",
    ])
    run_training(args_b1)

    # Run B part 2: resume from checkpoint-4 -> train to step 8
    args_b2 = parse_args(common + [
        "--output_dir", dir_resumed,
        "--max_steps", "8",
        "--save_step", "4",
        "--resume",
    ])
    run_training(args_b2)

    # Compare every weight tensor in checkpoint-8
    ckpt_a = os.path.join(dir_uninterrupted, "checkpoint-8")
    ckpt_b = os.path.join(dir_resumed, "checkpoint-8")
    m_a = GPT2LMHeadModel.from_pretrained(ckpt_a)
    m_b = GPT2LMHeadModel.from_pretrained(ckpt_b)

    max_param_diff = 0.0
    for (na, pa), (nb, pb) in zip(m_a.named_parameters(), m_b.named_parameters()):
        assert na == nb
        d = float((pa - pb).abs().max().item())
        max_param_diff = max(max_param_diff, d)

    print(f"  checkpoint-8 max_param_diff (uninterrupted vs 4+4 resume): {max_param_diff:.3e}")
    assert max_param_diff < 1e-6, f"Resume parity mismatch: max_param_diff={max_param_diff:.3e}"

    # Verify telemetry line counts (4 MP steps: at body steps 2, 4, 6, 8)
    with open(os.path.join(dir_uninterrupted, "mp_telemetry.jsonl"), "r", encoding="utf-8") as f:
        tel_a = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(dir_resumed, "mp_telemetry.jsonl"), "r", encoding="utf-8") as f:
        tel_b = [json.loads(line) for line in f if line.strip()]
    assert len(tel_a) == 4 and len(tel_b) == 4
    assert [r["global_step"] for r in tel_b] == [2, 4, 6, 8]
    assert [r["mp_step"] for r in tel_b] == [1, 2, 3, 4]
    loss_diff = abs(
        tel_a[-1]["telemetry"]["loss"]["tail_loss"] - tel_b[-1]["telemetry"]["loss"]["tail_loss"]
    )
    assert loss_diff < 1e-6, f"Telemetry tail_loss diverged after resume: {loss_diff:.3e}"

    print(
        f"  [PASS] 4+4 resume matches 8 uninterrupted steps "
        f"(max_param_diff={max_param_diff:.3e}, telemetry_loss_diff={loss_diff:.3e})."
    )
    return tmp_root, dir_resumed, ckpt_b


def test_6_hf_eval_curves_circuit_compat(tiny_dir: str, run_dir: str, ckpt_dir: str) -> None:
    _banner("6. HF Checkpoint + eval_curves.py + circuit_eval.py + --dry_run Compatibility")

    # 1) Direct HF load & weight tying
    model = GPT2LMHeadModel.from_pretrained(ckpt_dir)
    tokenizer = GPT2Tokenizer.from_pretrained(ckpt_dir)
    assert model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr()

    # 2) rerun/eval_curves.py aggregation
    curves = aggregate_run(run_dir)
    assert curves["summary"]["num_checkpoints"] == 2
    assert curves["summary"]["first_step"] == 4
    assert curves["summary"]["last_step"] == 8
    for row in curves["curves"]:
        assert row["eval_loss"] is not None and row["eval_loss"] > 0
        for split in ("id_atomic", "ood_atomic", "train_inferred", "test_inferred_iid"):
            assert row[split] is not None, f"Missing split {split} in eval_curves row"

    # 3) rerun/circuit_eval.py compatibility on the saved HF checkpoint
    atomic_dict, h2rt_train = build_graph_lookup(tiny_dir)
    with open(os.path.join(tiny_dir, "test.json"), "r", encoding="utf-8") as f:
        test_data = json.load(f)
    train_inf = [x for x in test_data if x["type"] == "train_inferred"]
    n_probe = min(6, len(train_inf))
    summary, raw = evaluate_checkpoint(
        model=model,
        tokenizer=tokenizer,
        queries=train_inf,
        indices=list(range(n_probe)),
        atomic_dict=atomic_dict,
        h2rt_train=h2rt_train,
        device=torch.device("cpu"),
    )
    assert summary["n_examples"] == n_probe
    assert "1" in summary["logit_lens"]["b_pos1_mrr"]
    assert "1" in summary["causal_tracing"]["h"]["mrr_drop"]

    # 4) CLI --dry_run smoke test
    train_script = os.path.join(REPO_ROOT, "rerun", "train_m4_mp.py")
    proc = subprocess.run(
        [
            sys.executable,
            train_script,
            "--data_dir", tiny_dir,
            "--output_dir", os.path.join(run_dir, "dry_run_unused"),
            "--n_layer", "2",
            "--no_cuda",
            "--dry_run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Dry run summary" in proc.stdout

    print(
        f"  [PASS] HF load, eval_curves ({curves['summary']['num_checkpoints']} ckpts), "
        f"circuit_eval (n={n_probe}, baseline_mrr={summary['baseline_mrr']:.4f}), "
        f"and --dry_run CLI all passed."
    )


def _strict_json_loads(s: str):
    def _reject_constant(val: str):
        raise ValueError(f"Non-standard JSON constant found: {val!r}")

    return json.loads(s, parse_constant=_reject_constant)


def test_7_low_loss_precision_and_vjp_stability(tiny_dir: str) -> dict:
    _banner("7. Low-Loss Precision (tail_loss ~1e-6 & ~1e-7) vs fp64 Ground Truth")
    graph, _ = load_kg_graph(tiny_dir, check_test_leakage=True)
    vocab_path = os.path.join(tiny_dir, "vocab.json")
    ent_s, ent_e = graph.entity_start_id, graph.entity_end_id

    # Pick 12 edges with distinct tails that are disjoint from all chosen heads
    # so boosting W[tail] along z_q sets exact target tail_loss without perturbing z_q.
    chosen_indices = []
    used_heads = set()
    used_tails = set()
    for idx in range(graph.num_edges):
        h = int(graph.head_local[idx].item())
        t = int(graph.tail_local[idx].item())
        if h == t or t in used_tails or t in used_heads or h in used_tails:
            continue
        chosen_indices.append(idx)
        used_heads.add(h)
        used_tails.add(t)
        if len(chosen_indices) >= 12:
            break
    assert len(chosen_indices) >= 8, "Could not select disjoint-tail edge subset."
    sub_idx = torch.tensor(chosen_indices, dtype=torch.long)
    et = graph.as_edge_tensors(sub_idx)
    B = len(chosen_indices)
    batch_ar = torch.arange(B)

    results_by_target = {}

    for label, target_loss in (("1e-6", 1e-6), ("1e-7", 1e-7)):
        model, _ = init_m4_model_and_tokenizer(vocab_path, manual_seed=42, n_layer=2, n_head=12)
        model.eval()
        vocab_size = model.transformer.wte.weight.shape[0]
        target_logit = math.log(vocab_size / target_loss)

        # Compute z_q once, then set the B tail rows via exact Gram inverse so
        # z_q[i]^T e_{t_i} = target_logit and z_q[i]^T e_{t_j} = 0 for all j != i.
        with torch.no_grad():
            z_all = model.transformer(input_ids=et["input_ids"], use_cache=False)[0]
            Z_q = z_all[batch_ar, et["pred_pos"], :].double()  # (B, d)
            gram = Z_q @ Z_q.T + 1e-12 * torch.eye(B, dtype=torch.float64)
            W_tails = target_logit * torch.linalg.solve(gram, Z_q)  # (B, d)
            for i in range(B):
                t_id = ent_s + int(et["tail_local"][i].item())
                model.transformer.wte.weight.data[t_id].copy_(W_tails[i].float())

        # Exact fp64 ground truth via PyTorch autograd on tail-only CrossEntropyLoss
        model_f64 = copy.deepcopy(model).double().eval()
        tail_only_labels = et["lm_labels"].clone()
        tail_only_labels[batch_ar, et["eos_pos"] + 1] = -100
        model_f64.zero_grad(set_to_none=True)
        out_f64 = model_f64(input_ids=et["input_ids"], labels=tail_only_labels)
        out_f64.loss.backward()
        ref_loss_f64 = float(out_f64.loss.item())
        assert ref_loss_f64 < 5.0 * target_loss and ref_loss_f64 > 0.1 * target_loss, (
            f"Expected actual tail_loss near {target_loss:.1e}, got {ref_loss_f64:.3e}"
        )
        ref_grad_f64 = model_f64.transformer.wte.weight.grad[ent_s:ent_e].detach()
        ref_grad_norm = float(torch.linalg.matrix_norm(ref_grad_f64).item())

        # Also extract exact fp64 M_out on heads (disjoint from tails, so ref_grad_f64[heads]
        # equals -(M_out - M_global)/B, and we can isolate M_out directly via inputs_embeds VJP in fp64)
        with torch.no_grad():
            W64 = model_f64.transformer.wte.weight.detach()
            ie64 = torch.nn.functional.embedding(et["input_ids"][:, :4], W64)
        ie64 = ie64.detach().requires_grad_(True)
        z64 = model_f64.transformer(inputs_embeds=ie64, use_cache=False)[0][batch_ar, et["pred_pos"], :]
        with torch.no_grad():
            l64 = torch.nn.functional.linear(z64.detach(), W64)
            p64 = torch.softmax(l64, dim=-1)
            t_ids = ent_s + et["tail_local"]
            p64_nt = p64.clone()
            p64_nt[batch_ar, t_ids] = 0.0
            omp64 = p64_nt.sum(dim=-1)
            vq64 = omp64.unsqueeze(-1) * W64[t_ids] - (p64_nt @ W64)
        g_in64 = torch.autograd.grad((z64 * vq64).sum(), ie64)[0][:, 0, :].detach()
        M_out_f64 = torch.zeros((graph.num_entities, W64.shape[1]), dtype=torch.float64)
        M_out_f64.index_add_(0, et["head_local"], g_in64)
        m_out_f64_norm = float(torch.linalg.matrix_norm(M_out_f64).item())
        assert m_out_f64_norm > 0.0, "fp64 M_out unexpectedly zero!"

        print(f"  [target ~{label}] actual fp64 tail_loss={ref_loss_f64:.3e}, ||grad_E||_F={ref_grad_norm:.3e}, ||M_out||_F={m_out_f64_norm:.3e}")

        # Verify fp32, bf16, and rescaled fp16 modes
        mode_stats = {}
        for dtype_mode, grad_tol, mout_cos_min in (
            ("fp32", 1e-4, 0.999999),
            ("bf16", 0.05, 0.99),
            ("fp16", 0.02, 0.995),
        ):
            mp_res = compute_mp_messages(
                model=model,
                edge_tensors=et,
                entity_start_id=ent_s,
                num_entities=graph.num_entities,
                chunk_size=5,
                mp_dtype=dtype_mode,
                include_eos=False,
                return_telemetry=True,
                eval_mode=True,
            )
            g_mp = mp_res["grad_E_mp"].double()
            m_out_mp = mp_res["M_out"].double()
            loss_mp = mp_res["telemetry"]["loss"]["tail_loss"]

            rel_grad = float(torch.linalg.matrix_norm(g_mp - ref_grad_f64).item() / max(1e-30, ref_grad_norm))
            rel_loss = abs(loss_mp - ref_loss_f64) / max(1e-30, ref_loss_f64)
            m_out_norm = float(torch.linalg.matrix_norm(m_out_mp).item())
            m_out_cos = float(
                (m_out_mp * M_out_f64).sum().item()
                / max(1e-30, m_out_norm * m_out_f64_norm)
            )
            rel_mout = float(
                torch.linalg.matrix_norm(m_out_mp - M_out_f64).item()
                / max(1e-30, m_out_f64_norm)
            )

            print(
                f"    mp_dtype={dtype_mode:4s}: rel_loss={rel_loss:.3e}, "
                f"rel_grad={rel_grad:.3e}, rel_M_out={rel_mout:.3e}, cos(M_out,f64)={m_out_cos:.6f}"
            )
            assert m_out_norm > 0.0, f"M_out collapsed to zero under mp_dtype={dtype_mode} at loss ~{label}!"
            assert rel_grad < grad_tol, (
                f"Low-loss grad error too large ({rel_grad:.3e} >= {grad_tol}) for mp_dtype={dtype_mode} at ~{label}"
            )
            assert m_out_cos > mout_cos_min, (
                f"Low-loss M_out cosine too low ({m_out_cos:.6f} <= {mout_cos_min}) for mp_dtype={dtype_mode} at ~{label}"
            )
            if dtype_mode == "fp32":
                assert rel_loss < 1e-4, f"fp32 low-loss tail_loss error too large: {rel_loss:.3e}"
            mode_stats[dtype_mode] = {
                "rel_loss": rel_loss,
                "rel_grad": rel_grad,
                "rel_M_out": rel_mout,
                "cos_M_out": m_out_cos,
            }
        results_by_target[label] = mode_stats

    print("  [PASS] Cancellation-free fp32, bf16, and unit-rescaled fp16 all stay accurate at loss 1e-6 & 1e-7.")
    return results_by_target


def test_8_crash_resume_pruning_strict_json_and_eos_eval(tiny_dir: str) -> None:
    _banner("8. Crash+Resume Telemetry Truncation, State Pruning, Strict JSON, & EOS Eval")

    # 1) Strict JSON guarantee on _cosine_stats when one matrix is all-zeros
    z = torch.zeros((8, 16), dtype=torch.float32)
    x = torch.randn((8, 16), dtype=torch.float32)
    cs = _cosine_stats(z, x)
    assert cs["mean"] is None and cs["median"] is None and cs["std"] is None and cs["global"] is None
    strict_dump = json.dumps(cs, allow_nan=False)
    _strict_json_loads(strict_dump)

    # 2) Run 4 steps with save_step=2, mp_every=2 (default --keep_latest_state_only=True)
    tmp_dir = tempfile.mkdtemp(prefix="m4_mp_audit_reg_")
    try:
        common = [
            "--data_dir", tiny_dir,
            "--output_dir", tmp_dir,
            "--manual_seed", "42",
            "--n_layer", "2",
            "--n_head", "12",
            "--train_batch_size", "32",
            "--eval_batch_size", "64",
            "--learning_rate", "1e-3",
            "--weight_decay", "0.1",
            "--warmup_steps", "2",
            "--mp_every", "2",
            "--mp_chunk_size", "64",
            "--mp_lr", "1e-2",
            "--mp_warmup_steps", "2",
            "--save_step", "2",
            "--save_step_dense", "-1",
            "--log_every", "100",
            "--no_cuda",
        ]

        run_training(parse_args(common + ["--max_steps", "4", "--overwrite_output_dir"]))

        ckpt2 = os.path.join(tmp_dir, "checkpoint-2")
        ckpt4 = os.path.join(tmp_dir, "checkpoint-4")
        assert not os.path.isfile(os.path.join(ckpt2, "mp_state.pt")), (
            "checkpoint-2/mp_state.pt should have been pruned by --keep_latest_state_only!"
        )
        assert os.path.isfile(os.path.join(ckpt2, "config.json"))
        assert os.path.isfile(os.path.join(ckpt2, "all_items.json"))
        assert (
            os.path.isfile(os.path.join(ckpt2, "model.safetensors"))
            or os.path.isfile(os.path.join(ckpt2, "pytorch_model.bin"))
        ), "checkpoint-2 model weights must be preserved after state pruning!"
        assert os.path.isfile(os.path.join(ckpt4, "mp_state.pt"))

        # 3) Simulate a mid-checkpoint crash after step 4: append post-checkpoint + corrupted line
        tel_path = os.path.join(tmp_dir, "mp_telemetry.jsonl")
        with open(tel_path, "a", encoding="utf-8") as tf:
            tf.write(json.dumps({"global_step": 6, "mp_step": 999, "stale": True}) + "\n")
            tf.write('{"global_step": 8, "truncated_mid_crash": [1, 2\n')

        # Resume to step 6 -> must discard stale step-6 & corrupted line, then write clean step-6
        run_training(parse_args(common + ["--max_steps", "6", "--resume"]))

        ckpt6 = os.path.join(tmp_dir, "checkpoint-6")
        assert not os.path.isfile(os.path.join(ckpt4, "mp_state.pt")), (
            "checkpoint-4/mp_state.pt should have been pruned after checkpoint-6 saved!"
        )
        assert os.path.isfile(os.path.join(ckpt6, "mp_state.pt"))

        with open(tel_path, "r", encoding="utf-8") as tf:
            raw_lines = [ln for ln in tf if ln.strip()]
        parsed = [_strict_json_loads(ln) for ln in raw_lines]
        assert [r["global_step"] for r in parsed] == [2, 4, 6], (
            f"Unexpected global_steps in telemetry after crash+resume: {[r['global_step'] for r in parsed]}"
        )
        assert all("stale" not in r for r in parsed), "Stale post-crash telemetry line survived resume!"

        # 4) Verify resume CLI arg mismatch warning fires
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run_training(parse_args(common + ["--max_steps", "6", "--mp_lr", "0.05", "--resume"]))
        mismatch_warns = [w for w in caught if "mp_lr" in str(w.message)]
        assert len(mismatch_warns) >= 1, "Expected resume CLI arg mismatch warning for --mp_lr!"

        # 5) Verify evaluate_probes stops/truncates strictly at eos_token_id (50256)
        model = GPT2LMHeadModel.from_pretrained(ckpt6).eval()
        tokenizer = GPT2Tokenizer.from_pretrained(ckpt6)
        vocab = tokenizer.get_vocab()
        eos_id = int(tokenizer.eos_token_id)
        eos_ans_id = int(vocab["</a>"])

        # Force lm_head bias/weights so step 1 predicts eos_token_id (50256) for every probe
        with torch.no_grad():
            model.transformer.wte.weight.zero_()
            model.transformer.wte.weight[eos_id].fill_(10.0)
            model.transformer.ln_f.bias.fill_(1.0)
        probe_subset = [
            {"input_text": "<e_0><r_0>", "target_text": "<e_0><r_0><e_1></a>", "type": "id_atomic"},
            {"input_text": "<e_1><r_1>", "target_text": "<e_1><r_1><e_2></a>", "type": "id_atomic"},
        ]
        items_out, _ = evaluate_probes(
            model=model,
            tokenizer=tokenizer,
            test_items=probe_subset,
            eos_answer_token_id=eos_ans_id,
            max_length=10,
            eval_batch_size=8,
        )
        assert items_out[0]["model_output"] == "<e_0><r_0></a>", (
            f"Expected truncation at EOS token, got {items_out[0]['model_output']!r}"
        )
        assert items_out[1]["model_output"] == "<e_1><r_1></a>", (
            f"Expected truncation at EOS token, got {items_out[1]['model_output']!r}"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(
        "  [PASS] Crash+resume telemetry truncation, strict JSON (0 NaN/Inf), "
        "--keep_latest_state_only pruning, resume arg warning, and EOS probe truncation all passed."
    )


def main() -> None:
    print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__}")
    with tempfile.TemporaryDirectory(prefix="m4_mp_tiny_data_") as tiny_dir:
        _make_tiny_dataset(tiny_dir, seed=123)

        r1 = test_1_kg_graph_and_m4_init(tiny_dir)
        r2 = test_2_exact_gradient_identity(tiny_dir)
        test_3_body_step_isolation(tiny_dir)
        test_4_explicit_mp_step(tiny_dir)
        tmp_root, run_dir, ckpt_dir = test_5_save_resume_exact_parity(tiny_dir)
        try:
            test_6_hf_eval_curves_circuit_compat(tiny_dir, run_dir, ckpt_dir)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
        r7 = test_7_low_loss_precision_and_vjp_stability(tiny_dir)
        test_8_crash_resume_pruning_strict_json_and_eos_eval(tiny_dir)

    print("\n" + "=" * 74)
    print("ALL 8/8 LOCAL M4-MP VERIFICATION TESTS PASSED!")
    print(
        f"  Gradient parity (fp32): "
        f"include_eos=False max_abs={r2['max_abs_diff_tail_only']:.3e} | "
        f"include_eos=True max_abs={r2['max_abs_diff_full_m4']:.3e}"
    )
    print(
        f"  Low-loss (~1e-7) rel_grad vs fp64: "
        f"fp32={r7['1e-7']['fp32']['rel_grad']:.3e} | "
        f"bf16={r7['1e-7']['bf16']['rel_grad']:.3e} | "
        f"fp16(scaled)={r7['1e-7']['fp16']['rel_grad']:.3e}"
    )
    print("=" * 74)


if __name__ == "__main__":
    main()
