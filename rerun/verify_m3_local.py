#!/usr/bin/env python3
"""Comprehensive local CPU verification suite for M3 (Frozen Attention, Train MLPs + Embeddings).

Verifies:
  1. Exact entity + relation token ID contiguity (2,200 rows: [50257, 52457)), exact
     8-layer GPT-2 parameter counts (frozen=58,300,416 vs trainable=39,482,880), and
     exact GPT-2 initialization scales (c_fc std=0.02, c_proj std=0.02/sqrt(2*n_layer),
     zero biases, ln_2/ln_f weight=1 bias=0, task rows std=0.02).
  2. Forward & backward numerical equivalence with standard tied GPT-2 (max_diff < 1e-5)
     across logits and ALL trainable parameter gradients (mlp.*, ln_2.*, ln_f.*, wte).
  3. After 5 real AdamW steps (lr=1e-2, wd=0.1): ALL frozen tensors (attn.*, wpe, ln_1.*,
     attn causal buffers, base GPT-2 rows, special tokens, padding row) are BIT-IDENTICAL
     (`frozen_tensors_sha256` unchanged), while ALL trainable tensors (mlp.*, ln_2.*,
     ln_f.*, entity rows, AND relation rows) actually updated.
  4. R3 frozen attention + wpe + ln_1 + frozen vocab rows match fresh seed-42 M4 step-0
     init bit-for-bit; R2 & R3 start from bit-identical initial MLPs + LNs + task
     embeddings (`initial_trainable_sha256` identical across R2 and R3).
  5. End-to-end M3 R2 & R3 short CPU train (step 2) -> save `m3_trainable.pt` ->
     `--resume` -> step 4 (no step-counter reset, exact stop at max_steps) ->
     `eval_curves.py` -> `reconstruct_gpt2_from_m3()` (with frozen SHA-256 check) ->
     `circuit_eval.py`.
  6. Launcher defaults (`train_m3.py --dry_run`): R2=seed43, R3=seed43, R1=seed42,
     and 26-checkpoint schedule for 100K steps.
"""

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import torch
from torch.optim import AdamW

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from simpletransformers.seq2seq import Seq2SeqModel
from rerun.eval_curves import aggregate_run
from rerun.m3_freeze import (
    compute_m3_frozen_fingerprint_from_model,
    reconstruct_gpt2_from_m3,
)


def _banner(title: str) -> None:
    print(f"\n{'=' * 72}\n[M3 TEST] {title}\n{'=' * 72}")


def _ensure_datasets():
    gen_script = os.path.join(REPO_ROOT, "rerun", "gen_data.py")
    data_42 = os.path.join(REPO_ROOT, "data", "composition.2000.200.9.0_seed42")
    data_43 = os.path.join(REPO_ROOT, "data", "composition.2000.200.9.0_seed43")
    for seed, out_dir in [(42, data_42), (43, data_43)]:
        if not os.path.isfile(os.path.join(out_dir, "vocab.json")):
            subprocess.run(
                [sys.executable, gen_script, "--seed", str(seed), "--phi", "9.0", "--out_dir", out_dir],
                check=True,
            )
    return data_42, data_43


def _make_seq2seq_cpu(
    vocab_tokens,
    n_layer=8,
    manual_seed=42,
    m3_freeze_attn=False,
    m3_load_body=None,
    m3_init_seed=0,
):
    ddp_args = {
        "local_rank": -1,
        "rank": -1,
        "gpu": None,
        "world_size": -1,
        "dist_url": "env://",
        "dist_backend": "nccl",
    }
    model_args = {
        "max_seq_length": 10,
        "max_length": 10,
        "block_size": 10,
        "manual_seed": manual_seed,
        "fp16": False,
        "n_layer": n_layer,
        "n_head": 12,
        "silent": True,
        "no_cache": True,
    }
    return Seq2SeqModel(
        model_type="gpt2",
        model_name="gpt2",
        args=model_args,
        ddp_args=ddp_args,
        use_cuda=False,
        new_tokens=vocab_tokens,
        init_weights=(m3_load_body is None),
        m3_freeze_attn=m3_freeze_attn,
        m3_load_body=m3_load_body,
        m3_init_seed=m3_init_seed,
    )


def test_1_token_ranges_param_counts_and_gpt2_init(vocab_tokens):
    _banner("1. Exact Entity+Relation Contiguity, 8-Layer Param Counts & GPT-2 Init")
    m3 = _make_seq2seq_cpu(
        vocab_tokens, n_layer=8, manual_seed=42, m3_freeze_attn=True, m3_load_body=None, m3_init_seed=0
    )
    ctrl = m3.m3_controller
    lm = m3.language_model
    info = ctrl.build_info_dict()

    # Exact token ranges
    assert info["entity_count"] == 2000
    assert info["relation_count"] == 200
    assert info["trainable_token_count"] == 2200
    assert info["entity_token_id_range"] == [50257, 52257]
    assert info["relation_token_id_range"] == [52257, 52457]
    assert info["trainable_token_id_range"] == [50257, 52457]
    assert ctrl.split_wte.prefix_weight.shape == (50257, 768)
    assert ctrl.split_wte.trainable_weight.shape == (2200, 768)
    assert ctrl.split_wte.suffix_weight.shape == (7, 768)  # 6 special tokens + 1 padding row

    # Exact 8-layer GPT-2 parameter breakdown:
    #   Frozen: wpe (786,432) + 8*ln_1 (12,288) + 8*attn (18,898,944) + frozen wte (38,602,752) = 58,300,416
    #   Trainable: 8*mlp (37,779,456) + 8*ln_2 (12,288) + ln_f (1,536) + task wte (1,689,600)   = 39,482,880
    #   Total = 97,783,296
    assert info["frozen_param_count"] == 58_300_416, f"Unexpected frozen count: {info['frozen_param_count']}"
    assert info["trainable_param_count"] == 39_482_880, f"Unexpected trainable count: {info['trainable_param_count']}"
    assert info["frozen_param_count"] + info["trainable_param_count"] == 97_783_296

    # Verify exact GPT-2 reinitialization statistics
    expected_resid_std = 0.02 / math.sqrt(2 * 8)  # 0.005
    for i in range(8):
        blk = lm.transformer.h[i]
        assert torch.all(blk.ln_2.weight == 1.0) and torch.all(blk.ln_2.bias == 0.0)
        assert torch.all(blk.mlp.c_fc.bias == 0.0) and torch.all(blk.mlp.c_proj.bias == 0.0)
        fc_std = blk.mlp.c_fc.weight.std().item()
        proj_std = blk.mlp.c_proj.weight.std().item()
        assert abs(fc_std - 0.02) < 5e-4, f"Layer {i} c_fc std {fc_std} != 0.02"
        assert abs(proj_std - expected_resid_std) < 2e-4, (
            f"Layer {i} c_proj std {proj_std} != {expected_resid_std}"
        )
    assert torch.all(lm.transformer.ln_f.weight == 1.0) and torch.all(lm.transformer.ln_f.bias == 0.0)
    wte_std = ctrl.split_wte.trainable_weight.std().item()
    assert abs(wte_std - 0.02) < 5e-4, f"Task wte std {wte_std} != 0.02"

    # Verify AdamW decay vs no_decay grouping matches seq2seq_model.py
    no_decay = ["bias", "LayerNorm.weight", "ln"]
    decay_names = [n for n, p in lm.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)]
    no_decay_names = [n for n, p in lm.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)]
    assert "transformer.wte.trainable_weight" in decay_names
    assert len(decay_names) == 1 + 8 * 2  # trainable_weight + 8*(c_fc.weight, c_proj.weight)
    assert len(no_decay_names) == 8 * 4 + 2  # 8*(c_fc.bias, c_proj.bias, ln_2.w, ln_2.b) + ln_f.{w,b}

    print(
        f"  [PASS] 8-layer M3 exact counts: frozen={info['frozen_param_count']:,}, "
        f"trainable={info['trainable_param_count']:,}, total=97,783,296; "
        f"task rows=[50257, 52457) (2,200 rows); GPT-2 init scales exact."
    )


def test_2_forward_backward_equivalence_and_3_zero_decay_and_4_r3_identity(vocab_tokens):
    _banner("2. Forward/Backward Equivalence + 3. AdamW Bit-Identical Freeze + 4. R3 & R2/R3 Init Identity")
    m4_base = _make_seq2seq_cpu(vocab_tokens, n_layer=2, manual_seed=42)
    r3_model = _make_seq2seq_cpu(
        vocab_tokens, n_layer=2, manual_seed=42, m3_freeze_attn=True, m3_load_body=None, m3_init_seed=0
    )
    ctrl_r3 = r3_model.m3_controller
    t_start, t_end = ctrl_r3.split_wte.trainable_start, ctrl_r3.split_wte.trainable_end

    # Test 4a: R3 frozen attention + wpe + ln_1 + frozen vocab rows match fresh seed-42 M4 step-0 bit-for-bit
    assert torch.equal(
        m4_base.language_model.transformer.wte.weight[:t_start],
        ctrl_r3.split_wte.prefix_weight,
    ), "R3 prefix_weight does not match seed-42 M4 init!"
    assert torch.equal(
        m4_base.language_model.transformer.wte.weight[t_end:],
        ctrl_r3.split_wte.suffix_weight,
    ), "R3 suffix_weight does not match seed-42 M4 init!"

    m4_params = dict(m4_base.language_model.named_parameters())
    for name, p in r3_model.language_model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p, m4_params[name]), f"R3 frozen param mismatch vs M4 step-0: {name}"
    m4_fp = compute_m3_frozen_fingerprint_from_model(m4_base.language_model, t_start, t_end, split_wte=None)
    assert m4_fp == ctrl_r3.frozen_tensors_sha256, "M4 step-0 frozen fingerprint != R3 frozen fingerprint!"
    print("  [PASS] R3 frozen attn/wpe/ln_1/vocab-prefix/suffix match seed-42 M4 step-0 bit-for-bit.")

    # Test 4b: Distinct body (seed 99) with m3_init_seed=0 has BIT-IDENTICAL initial MLPs + LNs + task rows
    other_body = _make_seq2seq_cpu(
        vocab_tokens, n_layer=2, manual_seed=99, m3_freeze_attn=True, m3_load_body=None, m3_init_seed=0
    )
    assert ctrl_r3.frozen_tensors_sha256 != other_body.m3_controller.frozen_tensors_sha256
    assert ctrl_r3.initial_trainable_sha256 == other_body.m3_controller.initial_trainable_sha256
    other_params = dict(other_body.language_model.named_parameters())
    for name, p in r3_model.language_model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p, other_params[name]), f"Initial trainable mismatch for {name}"
    print("  [PASS] Bit-identical initial MLPs + ln_2 + ln_f + task embeddings across distinct bodies (m3_init_seed=0).")

    # Test 2: Forward + backward numerical equivalence with standard tied GPT-2
    ref_lm = copy.deepcopy(m4_base.language_model)
    ref_named = dict(ref_lm.named_parameters())
    with torch.no_grad():
        ref_lm.transformer.wte.weight[t_start:t_end].copy_(ctrl_r3.split_wte.trainable_weight)
        for name, p in r3_model.language_model.named_parameters():
            if p.requires_grad and name != "transformer.wte.trainable_weight":
                ref_named[name].copy_(p)

    ref_lm.eval()
    r3_model.language_model.eval()
    tok = r3_model.lm_tokenizer
    # Include both entity and relation tokens as targets so grads hit both slices!
    ids = tok(
        ["<e_0><r_5><r_12><e_10></a>", "<e_1><r_7><e_20></a>"],
        max_length=10,
        padding="max_length",
        return_tensors="pt",
    )["input_ids"]
    labels = ids.clone()
    labels[labels == tok.pad_token_id] = -100
    labels[:, :1] = -100  # supervise relation tokens AND entity tokens

    out_ref = ref_lm(ids, labels=labels)
    out_m3 = r3_model.language_model(ids, labels=labels)
    max_logit_diff = (out_ref.logits - out_m3.logits).abs().max().item()
    assert max_logit_diff < 1e-5, f"Logit diff too large: {max_logit_diff}"

    out_ref.loss.backward()
    out_m3.loss.backward()

    max_grad_diff = (
        ref_lm.transformer.wte.weight.grad[t_start:t_end] - ctrl_r3.split_wte.trainable_weight.grad
    ).abs().max().item()
    assert max_grad_diff < 1e-5, f"Task wte grad diff too large: {max_grad_diff}"

    max_mlp_ln_grad_diff = 0.0
    for name, p in r3_model.language_model.named_parameters():
        if p.requires_grad and name != "transformer.wte.trainable_weight":
            diff = (ref_named[name].grad - p.grad).abs().max().item()
            max_mlp_ln_grad_diff = max(max_mlp_ln_grad_diff, diff)
            assert diff < 1e-5, f"Grad diff too large for {name}: {diff}"

    print(
        f"  [PASS] SplitTiedSliceEmbedding/LMHead matches tied GPT-2 exactly "
        f"(max_logit_diff={max_logit_diff:.2e}, max_wte_grad_diff={max_grad_diff:.2e}, "
        f"max_mlp_ln_grad_diff={max_mlp_ln_grad_diff:.2e})."
    )

    # Test 3: 5 real AdamW steps (lr=1e-2, wd=0.1) -> frozen BIT-IDENTICAL, ALL trainable updated!
    r3_model.language_model.zero_grad()
    no_decay = ["bias", "LayerNorm.weight", "ln"]
    decay_params = [
        p for n, p in r3_model.language_model.named_parameters()
        if p.requires_grad and not any(nd in n for nd in no_decay)
    ]
    no_decay_params = [
        p for n, p in r3_model.language_model.named_parameters()
        if p.requires_grad and any(nd in n for nd in no_decay)
    ]

    frozen_param_snap = {
        n: p.detach().clone()
        for n, p in r3_model.language_model.named_parameters()
        if not p.requires_grad
    }
    frozen_buf_snap = {
        n: b.detach().clone()
        for n, b in r3_model.language_model.named_buffers()
    }
    trainable_snap = {
        n: p.detach().clone()
        for n, p in r3_model.language_model.named_parameters()
        if p.requires_grad
    }
    fp_before = ctrl_r3.compute_frozen_fingerprint()

    opt = AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=1e-2,
    )
    r3_model.language_model.train()
    for _ in range(5):
        opt.zero_grad()
        loss = r3_model.language_model(ids, labels=labels)[0]
        loss.backward()
        opt.step()

    # Every frozen param & buffer must be BIT-IDENTICAL
    for n, p in r3_model.language_model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p.detach(), frozen_param_snap[n]), f"Frozen param mutated: {n}"
    for n, b in r3_model.language_model.named_buffers():
        assert torch.equal(b.detach(), frozen_buf_snap[n]), f"Frozen buffer mutated: {n}"
    ctrl_r3.verify_frozen_unchanged()
    assert ctrl_r3.compute_frozen_fingerprint() == fp_before

    # Every trainable param must have actually updated, including BOTH entity rows and relation rows!
    for n, p in r3_model.language_model.named_parameters():
        if p.requires_grad:
            assert not torch.equal(p.detach(), trainable_snap[n]), f"Trainable param did NOT update: {n}"

    ent_slice_before = trainable_snap["transformer.wte.trainable_weight"][:2000]
    rel_slice_before = trainable_snap["transformer.wte.trainable_weight"][2000:]
    ent_slice_after = ctrl_r3.split_wte.trainable_weight.detach()[:2000]
    rel_slice_after = ctrl_r3.split_wte.trainable_weight.detach()[2000:]
    assert not torch.equal(ent_slice_before, ent_slice_after), "Entity rows did not update!"
    assert not torch.equal(rel_slice_before, rel_slice_after), "Relation rows did not update!"

    print(
        "  [PASS] After 5 real AdamW steps (lr=1e-2, wd=0.1): ALL frozen tensors (attn.*, wpe, "
        "ln_1.*, attn buffers, base vocab, special tokens, padding row) are BIT-IDENTICAL; "
        "ALL trainable tensors (mlp.*, ln_2.*, ln_f.*, entities, AND relations) updated."
    )


def test_5_end_to_end_r2_r3_resume_reconstruct_circuit(data_42: str, data_43: str):
    _banner("5. End-to-End M3 R2 & R3 CPU Train -> Save -> Resume -> Eval -> Reconstruct -> Circuit")
    with open(os.path.join(data_42, "train.json"), "r", encoding="utf-8") as f:
        full_train_42 = json.load(f)
    with open(os.path.join(data_42, "valid.json"), "r", encoding="utf-8") as f:
        full_valid_42 = json.load(f)
    with open(os.path.join(data_42, "test.json"), "r", encoding="utf-8") as f:
        full_test_42 = json.load(f)
    with open(os.path.join(data_42, "vocab.json"), "r", encoding="utf-8") as f:
        vocab = json.load(f)

    with open(os.path.join(data_43, "train.json"), "r", encoding="utf-8") as f:
        full_train_43 = json.load(f)
    with open(os.path.join(data_43, "valid.json"), "r", encoding="utf-8") as f:
        full_valid_43 = json.load(f)
    with open(os.path.join(data_43, "test.json"), "r", encoding="utf-8") as f:
        full_test_43 = json.load(f)

    def _write_mini(dst, tr, va, te):
        os.makedirs(dst, exist_ok=True)
        atom = [x for x in tr if len(x["target_text"].strip("><").split("><")) == 4]
        twoh = [x for x in tr if len(x["target_text"].strip("><").split("><")) == 5]
        by_type = {}
        for item in te:
            by_type.setdefault(item["type"], []).append(item)
        mini_te = []
        for t in ("id_atomic", "ood_atomic", "train_inferred", "test_inferred_iid", "test_inferred_ood"):
            mini_te.extend(by_type[t][:2])
        with open(os.path.join(dst, "train.json"), "w", encoding="utf-8") as f:
            json.dump(atom[:32] + twoh[:32], f)
        with open(os.path.join(dst, "valid.json"), "w", encoding="utf-8") as f:
            json.dump(va[:8], f)
        with open(os.path.join(dst, "test.json"), "w", encoding="utf-8") as f:
            json.dump(mini_te, f)
        with open(os.path.join(dst, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(vocab, f)

    with tempfile.TemporaryDirectory() as tmpdir:
        mini_42 = os.path.join(tmpdir, "mini_42")
        mini_43 = os.path.join(tmpdir, "mini_43")
        _write_mini(mini_42, full_train_42, full_valid_42, full_test_42)
        _write_mini(mini_43, full_train_43, full_valid_43, full_test_43)

        # Build a 2-layer M4 checkpoint to serve as frozen attention source for R2
        m4_out = os.path.join(tmpdir, "m4_run")
        train_m4_py = os.path.join(REPO_ROOT, "rerun", "train_m4.py")
        subprocess.run(
            [
                sys.executable, train_m4_py,
                "--data_dir", mini_42,
                "--output_dir", m4_out,
                "--n_layer", "2",
                "--train_batch_size", "16",
                "--eval_batch_size", "16",
                "--max_steps", "2",
                "--save_step", "2",
                "--save_step_dense", "-1",
                "--warmup_steps", "2",
                "--no_cuda",
            ],
            check=True,
        )
        m4_ckpt2 = os.path.join(m4_out, "checkpoint-2")
        assert os.path.isfile(os.path.join(m4_ckpt2, "model.safetensors"))

        train_m3_py = os.path.join(REPO_ROOT, "rerun", "train_m3.py")
        circuit_py = os.path.join(REPO_ROOT, "rerun", "circuit_eval.py")

        infos = {}
        for arm in ("R2", "R3"):
            arm_out = os.path.join(tmpdir, f"m3_{arm}")
            base_cmd = [
                sys.executable, train_m3_py,
                "--run_name", arm,
                "--data_dir", mini_43,
                "--output_dir", arm_out,
                "--n_layer", "2",
                "--train_batch_size", "16",
                "--eval_batch_size", "16",
                "--save_step", "2",
                "--save_step_dense", "-1",
                "--warmup_steps", "2",
                "--no_cuda",
            ]
            if arm == "R2":
                base_cmd.extend(["--load_body", m4_ckpt2])

            # Train steps 0 -> 2
            subprocess.run(base_cmd + ["--max_steps", "2"], check=True)
            info_path = os.path.join(arm_out, "m3_info.json")
            assert os.path.isfile(info_path), f"Missing m3_info.json for {arm}"
            with open(info_path, "r", encoding="utf-8") as f:
                infos[arm] = json.load(f)

            ckpt2 = os.path.join(arm_out, "checkpoint-2")
            assert os.path.isfile(os.path.join(ckpt2, "m3_trainable.pt"))
            assert os.path.isfile(os.path.join(ckpt2, "all_items.json"))
            assert not os.path.exists(os.path.join(ckpt2, "model.safetensors")), (
                f"M3 {arm} should only save m3_trainable.pt, not full model.safetensors!"
            )

            # Resume steps 2 -> 4
            subprocess.run(base_cmd + ["--max_steps", "4", "--resume"], check=True)
            ckpt4 = os.path.join(arm_out, "checkpoint-4")
            assert os.path.isfile(os.path.join(ckpt4, "m3_trainable.pt"))
            assert os.path.isfile(os.path.join(ckpt4, "all_items.json"))
            assert not os.path.exists(os.path.join(arm_out, "checkpoint-6")), (
                f"M3 {arm} trained past max_steps=4!"
            )

            # eval_curves.py aggregation
            curves = aggregate_run(arm_out)
            steps = [r["step"] for r in curves["curves"]]
            assert steps == [2, 4], f"Expected steps [2, 4] for {arm}, got {steps}"

            # reconstruct_gpt2_from_m3() with frozen SHA-256 verification
            recon_model, recon_tok = reconstruct_gpt2_from_m3(
                m3_pt_path=os.path.join(ckpt4, "m3_trainable.pt"),
                body_ckpt=m4_ckpt2 if arm == "R2" else None,
                vocab_json=os.path.join(mini_43, "vocab.json"),
                n_layer=2,
                manual_seed=42,
                device="cpu",
                verify_frozen=True,
            )
            assert recon_model.transformer.wte.weight.data_ptr() == recon_model.lm_head.weight.data_ptr()

            # Negative test: wrong body / wrong seed must fail frozen fingerprint verification!
            try:
                reconstruct_gpt2_from_m3(
                    m3_pt_path=os.path.join(ckpt4, "m3_trainable.pt"),
                    body_ckpt=None if arm == "R2" else m4_ckpt2,
                    vocab_json=os.path.join(mini_43, "vocab.json"),
                    n_layer=2,
                    manual_seed=42,
                    device="cpu",
                    verify_frozen=True,
                )
                raise AssertionError(f"Expected frozen fingerprint mismatch error for {arm}!")
            except RuntimeError as e:
                assert "mismatch" in str(e).lower()

            # circuit_eval.py directly on M3 m3_trainable.pt checkpoint!
            circuit_json = os.path.join(tmpdir, f"circuit_{arm}.json")
            ccmd = [
                sys.executable, circuit_py,
                "--data_dir", data_43,
                "--checkpoints", ckpt4,
                "--n_layer", "2",
                "--num_examples", "2",
                "--device", "cpu",
                "--save_path", circuit_json,
            ]
            if arm == "R2":
                ccmd.extend(["--m3_body", m4_ckpt2])
            subprocess.run(ccmd, check=True)
            with open(circuit_json, "r", encoding="utf-8") as f:
                cres = json.load(f)
            s0 = cres["results"][0]["summary"]
            assert "baseline_top1_acc" in s0 and "1" in s0["logit_lens"]["b_pos1_mrr"]
            assert "1" in s0["causal_tracing"]["h"]["mrr_drop"]

            print(
                f"  [PASS] M3 {arm}: train(0->2) -> save m3_trainable.pt -> resume(2->4) -> "
                f"eval_curves(steps={steps}) -> reconstruct(verified) -> circuit_eval PASSED."
            )

        # Cross-arm provenance assertions (R2 vs R3)
        assert infos["R2"]["body_source"] == "pretrained_m4"
        assert infos["R2"]["body_model_safetensors_sha256"] is not None
        assert infos["R3"]["body_source"] == "random_init"
        assert infos["R3"]["body_model_safetensors_sha256"] is None
        assert infos["R2"]["frozen_tensors_sha256"] != infos["R3"]["frozen_tensors_sha256"]
        assert infos["R2"]["initial_trainable_sha256"] == infos["R3"]["initial_trainable_sha256"], (
            "R2 and R3 must have BIT-IDENTICAL initial MLPs + LNs + task embeddings!"
        )
        print(
            "  [PASS] Cross-arm provenance verified: R2 & R3 have identical initial_trainable_sha256 "
            f"({infos['R2']['initial_trainable_sha256'][:16]}...) and distinct frozen_tensors_sha256."
        )


def test_6_launcher_defaults():
    _banner("6. Launcher Defaults (R2/R3=seed43, R1=seed42, 26-ckpt 100K schedule)")
    train_m3_py = os.path.join(REPO_ROOT, "rerun", "train_m3.py")

    for arm, extra, expected_data in [
        ("R2", ["--load_body", "/tmp/fake_m4"], "data/composition.2000.200.9.0_seed43"),
        ("R3", [], "data/composition.2000.200.9.0_seed43"),
        ("R1", ["--load_body", "/tmp/fake_m4"], "data/composition.2000.200.9.0_seed42"),
    ]:
        res = subprocess.run(
            [sys.executable, train_m3_py, "--run_name", arm, "--dry_run"] + extra,
            check=True,
            capture_output=True,
            text=True,
        )
        out = res.stdout
        assert f"--data_dir {expected_data}" in out, f"{arm} wrong default data_dir:\n{out}"
        assert "--max_steps 100000" in out
        assert "--save_step 10000" in out
        assert "--save_step_dense 40000" in out
        assert "--save_step_dense_interval 2000" in out
        assert "--m3_freeze_attn" in out
        assert "--m3_init_seed 0" in out
        assert "--manual_seed 42" in out
        assert "--weight_decay 0.1" in out
        assert "--learning_rate 0.0001" in out
        assert "--scheduler constant_schedule_with_warmup" in out

    # Confirm 26 checkpoints math for 100K schedule
    ckpts = [
        s for s in range(1, 100001)
        if (s % 10000 == 0) or (s <= 40000 and s % 2000 == 0)
    ]
    assert len(ckpts) == 26, f"Expected 26 checkpoints, got {len(ckpts)}"
    print(f"  [PASS] Launcher defaults verified (R2/R3->seed43, R1->seed42, {len(ckpts)} ckpts for 100K).")


def main():
    t0 = time.time()
    data_42, data_43 = _ensure_datasets()
    with open(os.path.join(data_42, "vocab.json"), "r", encoding="utf-8") as f:
        vocab_tokens = json.load(f)

    test_1_token_ranges_param_counts_and_gpt2_init(vocab_tokens)
    test_2_forward_backward_equivalence_and_3_zero_decay_and_4_r3_identity(vocab_tokens)
    test_5_end_to_end_r2_r3_resume_reconstruct_circuit(data_42, data_43)
    test_6_launcher_defaults()

    elapsed = time.time() - t0
    print(f"\n{'=' * 72}")
    print(f"ALL 6 M3 LOCAL VERIFICATION TESTS PASSED in {elapsed:.1f}s!")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
