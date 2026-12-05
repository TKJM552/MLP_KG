#!/usr/bin/env python3
"""Comprehensive local CPU verification suite for M3-inv (Frozen MLPs + Embeddings, Train Attention).

Verifies:
  1. Exact 8-layer GPT-2 parameter counts (frozen=78,085,632 vs trainable=19,697,664,
     total=97,783,296), preserved weight tying on frozen wte/lm_head, exact GPT-2
     initialization scales (wpe std=0.02, c_attn std=0.02, c_proj std=0.02/sqrt(2*n_layer),
     zero biases, ln_1 weight=1 bias=0), and exact AdamW decay/no_decay split.
  2. After 5 real AdamW steps (lr=1e-2, wd=0.1): ALL frozen tensors (mlp.*, ln_2.*,
     ln_f.*, full tied wte/lm_head, and attn causal buffers) are BIT-IDENTICAL
     (`frozen_tensors_sha256` unchanged), while ALL trainable tensors (wpe, ln_1.*,
     attn.c_attn.*, attn.c_proj.*) actually updated.
  3. R3 frozen MLPs + ln_2 + ln_f + full tied wte match fresh seed-42 M4 step-0 init
     bit-for-bit; distinct bodies with `m3_init_seed=0` start from bit-identical initial
     attention + ln_1 + wpe (`initial_trainable_sha256` identical across R2 and R3).
  4. End-to-end M3-inv R2 & R3 short CPU train (step 2) -> save `m3_inv_trainable.pt` ->
     `--resume` -> step 4 (no step-counter reset, exact stop at max_steps) ->
     `eval_curves.py` -> `reconstruct_gpt2_from_m3_inv()` (positive & negative SHA-256
     verification) -> `circuit_eval.py`.
  5. Launcher defaults (`train_m3_inv.py --dry_run`): R2/R3=seed43, R1=seed42,
     26-checkpoint 100K schedule.
"""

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
from rerun.m3_inv_freeze import (
    compute_m3_inv_frozen_fingerprint_from_model,
    reconstruct_gpt2_from_m3_inv,
)


def _banner(title: str) -> None:
    print(f"\n{'=' * 72}\n[M3-INV TEST] {title}\n{'=' * 72}")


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
    m3_inv_freeze_mlp=False,
    m3_inv_load_body=None,
    m3_inv_init_seed=0,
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
        init_weights=(m3_inv_load_body is None),
        m3_inv_freeze_mlp=m3_inv_freeze_mlp,
        m3_inv_load_body=m3_inv_load_body,
        m3_inv_init_seed=m3_inv_init_seed,
    )


def test_1_param_counts_tying_and_gpt2_init(vocab_tokens):
    _banner("1. Exact 8-Layer Param Counts, Tied Frozen wte/lm_head & GPT-2 Init")
    m3_inv = _make_seq2seq_cpu(
        vocab_tokens,
        n_layer=8,
        manual_seed=42,
        m3_inv_freeze_mlp=True,
        m3_inv_load_body=None,
        m3_inv_init_seed=0,
    )
    ctrl = m3_inv.m3_inv_controller
    lm = m3_inv.language_model
    info = ctrl.build_info_dict()

    # Exact tied & frozen wte/lm_head
    assert lm.transformer.wte.weight is lm.lm_head.weight
    assert lm.transformer.wte.weight.data_ptr() == lm.lm_head.weight.data_ptr()
    assert not lm.transformer.wte.weight.requires_grad
    assert not lm.lm_head.weight.requires_grad
    assert info["wte_lm_head_tied"] is True

    # Exact 8-layer GPT-2 counts (exact complement of M3 body + full frozen wte):
    #   Frozen:    8*mlp (37,779,456) + 8*ln_2 (12,288) + ln_f (1,536) + full wte (40,292,352) = 78,085,632
    #   Trainable: 8*attn (18,898,944) + 8*ln_1 (12,288) + wpe (786,432)                       = 19,697,664
    #   Total = 97,783,296
    assert info["frozen_param_count"] == 78_085_632, f"Unexpected frozen count: {info['frozen_param_count']}"
    assert info["trainable_param_count"] == 19_697_664, f"Unexpected trainable count: {info['trainable_param_count']}"
    assert info["frozen_param_count"] + info["trainable_param_count"] == 97_783_296

    # Verify exact GPT-2 reinitialization statistics
    expected_resid_std = 0.02 / math.sqrt(2 * 8)  # 0.005
    wpe_std = lm.transformer.wpe.weight.std().item()
    assert abs(wpe_std - 0.02) < 5e-4, f"wpe std {wpe_std} != 0.02"
    for i in range(8):
        blk = lm.transformer.h[i]
        assert torch.all(blk.ln_1.weight == 1.0) and torch.all(blk.ln_1.bias == 0.0)
        assert torch.all(blk.attn.c_attn.bias == 0.0) and torch.all(blk.attn.c_proj.bias == 0.0)
        qkv_std = blk.attn.c_attn.weight.std().item()
        proj_std = blk.attn.c_proj.weight.std().item()
        assert abs(qkv_std - 0.02) < 5e-4, f"Layer {i} c_attn std {qkv_std} != 0.02"
        assert abs(proj_std - expected_resid_std) < 2e-4, (
            f"Layer {i} c_proj std {proj_std} != {expected_resid_std}"
        )

    # Verify AdamW decay vs no_decay grouping matches seq2seq_model.py
    no_decay = ["bias", "LayerNorm.weight", "ln"]
    decay_names = [n for n, p in lm.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)]
    no_decay_names = [n for n, p in lm.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)]
    assert "transformer.wpe.weight" in decay_names
    assert len(decay_names) == 1 + 8 * 2  # wpe.weight + 8*(c_attn.weight, c_proj.weight)
    assert len(no_decay_names) == 8 * 4   # 8*(c_attn.bias, c_proj.bias, ln_1.weight, ln_1.bias)

    print(
        f"  [PASS] 8-layer M3-inv exact counts: frozen={info['frozen_param_count']:,}, "
        f"trainable={info['trainable_param_count']:,}, total=97,783,296; "
        f"wte/lm_head tied & frozen; GPT-2 init scales & AdamW split exact."
    )


def test_2_adamw_zero_decay_and_3_r3_identity(vocab_tokens):
    _banner("2. AdamW Bit-Identical Freeze (lr=1e-2, wd=0.1) + 3. R3 & R2/R3 Init Identity")
    m4_base = _make_seq2seq_cpu(vocab_tokens, n_layer=2, manual_seed=42)
    r3_model = _make_seq2seq_cpu(
        vocab_tokens,
        n_layer=2,
        manual_seed=42,
        m3_inv_freeze_mlp=True,
        m3_inv_load_body=None,
        m3_inv_init_seed=0,
    )
    ctrl_r3 = r3_model.m3_inv_controller

    # Test 3a: R3 frozen MLPs + ln_2 + ln_f + full tied wte match fresh seed-42 M4 step-0 bit-for-bit
    m4_params = dict(m4_base.language_model.named_parameters())
    for name, p in r3_model.language_model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p, m4_params[name]), f"R3 frozen param mismatch vs M4 step-0: {name}"
    m4_fp = compute_m3_inv_frozen_fingerprint_from_model(m4_base.language_model)
    assert m4_fp == ctrl_r3.frozen_tensors_sha256, "M4 step-0 frozen fingerprint != R3 frozen fingerprint!"
    print("  [PASS] R3 frozen mlp.*/ln_2.*/ln_f.*/wte match seed-42 M4 step-0 bit-for-bit.")

    # Test 3b: Distinct body (seed 99) with m3_init_seed=0 has BIT-IDENTICAL initial attn + ln_1 + wpe
    other_body = _make_seq2seq_cpu(
        vocab_tokens,
        n_layer=2,
        manual_seed=99,
        m3_inv_freeze_mlp=True,
        m3_inv_load_body=None,
        m3_inv_init_seed=0,
    )
    assert ctrl_r3.frozen_tensors_sha256 != other_body.m3_inv_controller.frozen_tensors_sha256
    assert ctrl_r3.initial_trainable_sha256 == other_body.m3_inv_controller.initial_trainable_sha256
    other_params = dict(other_body.language_model.named_parameters())
    for name, p in r3_model.language_model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p, other_params[name]), f"Initial trainable mismatch for {name}"
    print("  [PASS] Bit-identical initial attn + ln_1 + wpe across distinct bodies (m3_init_seed=0).")

    # Test 2: 5 real AdamW steps (lr=1e-2, wd=0.1) -> frozen BIT-IDENTICAL, ALL trainable updated!
    tok = r3_model.lm_tokenizer
    ids = tok(
        ["<e_0><r_5><r_12><e_10></a>", "<e_1><r_7><e_20></a>"],
        max_length=10,
        padding="max_length",
        return_tensors="pt",
    )["input_ids"]
    labels = ids.clone()
    labels[labels == tok.pad_token_id] = -100
    labels[:, :2] = -100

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
    assert r3_model.language_model.transformer.wte.weight is r3_model.language_model.lm_head.weight
    ctrl_r3.verify_frozen_unchanged()
    assert ctrl_r3.compute_frozen_fingerprint() == fp_before

    # Every trainable param must have actually updated
    for n, p in r3_model.language_model.named_parameters():
        if p.requires_grad:
            assert not torch.equal(p.detach(), trainable_snap[n]), f"Trainable param did NOT update: {n}"

    print(
        "  [PASS] After 5 real AdamW steps (lr=1e-2, wd=0.1): ALL frozen tensors (mlp.*, ln_2.*, "
        "ln_f.*, full tied wte/lm_head, attn causal buffers) are BIT-IDENTICAL; "
        "ALL trainable tensors (wpe, ln_1.*, attn.c_attn.*, attn.c_proj.*) updated."
    )


def test_4_end_to_end_r2_r3_resume_reconstruct_circuit(data_42: str, data_43: str):
    _banner("4. End-to-End M3-inv R2 & R3 CPU Train -> Save -> Resume -> Eval -> Reconstruct -> Circuit")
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

        # Build a 2-layer M4 checkpoint to serve as frozen MLP+wte source for R2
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

        train_m3_inv_py = os.path.join(REPO_ROOT, "rerun", "train_m3_inv.py")
        circuit_py = os.path.join(REPO_ROOT, "rerun", "circuit_eval.py")

        infos = {}
        for arm in ("R2", "R3"):
            arm_out = os.path.join(tmpdir, f"m3_inv_{arm}")
            base_cmd = [
                sys.executable, train_m3_inv_py,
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
            info_path = os.path.join(arm_out, "m3_inv_info.json")
            assert os.path.isfile(info_path), f"Missing m3_inv_info.json for {arm}"
            with open(info_path, "r", encoding="utf-8") as f:
                infos[arm] = json.load(f)

            ckpt2 = os.path.join(arm_out, "checkpoint-2")
            assert os.path.isfile(os.path.join(ckpt2, "m3_inv_trainable.pt"))
            assert os.path.isfile(os.path.join(ckpt2, "all_items.json"))
            assert not os.path.exists(os.path.join(ckpt2, "model.safetensors")), (
                f"M3-inv {arm} should only save m3_inv_trainable.pt, not full model.safetensors!"
            )

            # Resume steps 2 -> 4
            subprocess.run(base_cmd + ["--max_steps", "4", "--resume"], check=True)
            ckpt4 = os.path.join(arm_out, "checkpoint-4")
            assert os.path.isfile(os.path.join(ckpt4, "m3_inv_trainable.pt"))
            assert os.path.isfile(os.path.join(ckpt4, "all_items.json"))
            assert not os.path.exists(os.path.join(arm_out, "checkpoint-6")), (
                f"M3-inv {arm} trained past max_steps=4!"
            )

            # eval_curves.py aggregation
            curves = aggregate_run(arm_out)
            steps = [r["step"] for r in curves["curves"]]
            assert steps == [2, 4], f"Expected steps [2, 4] for {arm}, got {steps}"

            # reconstruct_gpt2_from_m3_inv() with frozen SHA-256 verification
            recon_model, _ = reconstruct_gpt2_from_m3_inv(
                m3_inv_pt_path=os.path.join(ckpt4, "m3_inv_trainable.pt"),
                body_ckpt=m4_ckpt2 if arm == "R2" else None,
                vocab_json=os.path.join(mini_43, "vocab.json"),
                n_layer=2,
                manual_seed=42,
                device="cpu",
                verify_frozen=True,
            )
            assert recon_model.transformer.wte.weight is recon_model.lm_head.weight

            # Negative test: wrong body / wrong seed must fail frozen fingerprint verification!
            try:
                reconstruct_gpt2_from_m3_inv(
                    m3_inv_pt_path=os.path.join(ckpt4, "m3_inv_trainable.pt"),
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

            # circuit_eval.py directly on M3-inv m3_inv_trainable.pt checkpoint!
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
                ccmd.extend(["--m3_inv_body", m4_ckpt2])
            subprocess.run(ccmd, check=True)
            with open(circuit_json, "r", encoding="utf-8") as f:
                cres = json.load(f)
            s0 = cres["results"][0]["summary"]
            assert "baseline_top1_acc" in s0 and "1" in s0["logit_lens"]["b_pos1_mrr"]
            assert "1" in s0["causal_tracing"]["h"]["mrr_drop"]

            print(
                f"  [PASS] M3-inv {arm}: train(0->2) -> save m3_inv_trainable.pt -> resume(2->4) -> "
                f"eval_curves(steps={steps}) -> reconstruct(verified) -> circuit_eval PASSED."
            )

        # Cross-arm provenance assertions (R2 vs R3)
        assert infos["R2"]["body_source"] == "pretrained_m4"
        assert infos["R2"]["body_model_safetensors_sha256"] is not None
        assert infos["R3"]["body_source"] == "random_init"
        assert infos["R3"]["body_model_safetensors_sha256"] is None
        assert infos["R2"]["frozen_tensors_sha256"] != infos["R3"]["frozen_tensors_sha256"]
        assert infos["R2"]["initial_trainable_sha256"] == infos["R3"]["initial_trainable_sha256"], (
            "R2 and R3 must have BIT-IDENTICAL initial attn + ln_1 + wpe!"
        )
        print(
            "  [PASS] Cross-arm provenance verified: R2 & R3 have identical initial_trainable_sha256 "
            f"({infos['R2']['initial_trainable_sha256'][:16]}...) and distinct frozen_tensors_sha256."
        )


def test_5_launcher_defaults():
    _banner("5. Launcher Defaults (R2/R3=seed43, R1=seed42, 26-ckpt 100K schedule)")
    train_m3_inv_py = os.path.join(REPO_ROOT, "rerun", "train_m3_inv.py")

    for arm, extra, expected_data in [
        ("R2", ["--load_body", "/tmp/fake_m4"], "data/composition.2000.200.9.0_seed43"),
        ("R3", [], "data/composition.2000.200.9.0_seed43"),
        ("R1", ["--load_body", "/tmp/fake_m4"], "data/composition.2000.200.9.0_seed42"),
    ]:
        res = subprocess.run(
            [sys.executable, train_m3_inv_py, "--run_name", arm, "--dry_run"] + extra,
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
        assert "--m3_inv_freeze_mlp" in out
        assert "--m3_init_seed 0" in out
        assert "--manual_seed 42" in out
        assert "--weight_decay 0.1" in out
        assert "--learning_rate 0.0001" in out
        assert "--scheduler constant_schedule_with_warmup" in out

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

    test_1_param_counts_tying_and_gpt2_init(vocab_tokens)
    test_2_adamw_zero_decay_and_3_r3_identity(vocab_tokens)
    test_4_end_to_end_r2_r3_resume_reconstruct_circuit(data_42, data_43)
    test_5_launcher_defaults()

    elapsed = time.time() - t0
    print(f"\n{'=' * 72}")
    print(f"ALL 5 M3-INV LOCAL VERIFICATION TESTS PASSED in {elapsed:.1f}s!")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
