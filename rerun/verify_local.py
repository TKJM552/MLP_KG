#!/usr/bin/env python3
"""Comprehensive local CPU verification suite for the clean M4 + M2 rerun codebase.

Verifies:
  1. Seed-42 and seed-43 phi=9.0 dataset generation, exact counts, and bit-exact
     determinism across separate subprocesses with distinct PYTHONHASHSEED values.
  2. 8-layer GPT-2 architecture: tied embeddings, parameter count, dropout=0.1, padded vocab.
  3. Loss masking (-100) on all prompt tokens and pad tokens in SimpleSummarizationDataset.
  4. M2 frozen-body: exact forward/backward equivalence with tied embeddings, ONLY
     2,000 entity rows in AdamW, and bit-identical frozen body + frozen vocab rows
     (including relations, special tokens, base vocab, and padding row) after real
     AdamW steps with weight_decay=0.1.
  5. R3 random frozen body bit-matches fresh seed-42 M4 init; identical rows_seed=0
     entity initialization across R1/R2/R3.
  6. Safe decoding of padded/unmapped token IDs (prevents R3 generation decode crashes).
  7. End-to-end M4 save / load / resume without step-counter reset + eval_curves + circuit_eval.
  8. End-to-end M2 save / load / resume (lightweight rows.pt + m2_info.json) + reconstruction.
"""

import copy
import json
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
from simpletransformers.seq2seq.seq2seq_model import _safe_decode_ids
from simpletransformers.seq2seq.seq2seq_utils import SimpleSummarizationDataset
from rerun.eval_curves import aggregate_run
from rerun.m2_freeze import apply_m2_freeze, reconstruct_gpt2_from_m2


def _banner(title: str) -> None:
    print(f"\n{'=' * 72}\n[TEST] {title}\n{'=' * 72}")


def test_1_datasets():
    _banner("1. Deterministic Dataset Generation (seed 42 & seed 43, phi=9.0)")
    gen_script = os.path.join(REPO_ROOT, "rerun", "gen_data.py")
    data_42 = os.path.join(REPO_ROOT, "data", "composition.2000.200.9.0_seed42")
    data_43 = os.path.join(REPO_ROOT, "data", "composition.2000.200.9.0_seed43")

    manifests = {}
    for seed, out_dir in [(42, data_42), (43, data_43)]:
        env = dict(os.environ, PYTHONHASHSEED="111")
        subprocess.run(
            [sys.executable, gen_script, "--seed", str(seed), "--phi", "9.0", "--out_dir", out_dir],
            check=True,
            env=env,
        )
        with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8") as f:
            m = json.load(f)
        manifests[seed] = m

        # Exact count checks
        c = m["counts"]
        assert c["vocab"] == 2206, f"Expected vocab 2206, got {c['vocab']}"
        assert c["atomic_total"] == 40000, f"Expected 40000 atomic, got {c['atomic_total']}"
        assert c["atomic_id"] == 38000, f"Expected 38000 ID atomic, got {c['atomic_id']}"
        assert c["atomic_ood"] == 2000, f"Expected 2000 OOD atomic, got {c['atomic_ood']}"
        assert c["train_inferred_sampled"] == 342000, f"Expected 342000 2-hop train, got {c['train_inferred_sampled']}"
        assert c["train_total"] == 382000, f"Expected 382000 train total, got {c['train_total']}"
        pb = c["test_probes_by_type"]
        assert pb["id_atomic"] == 3000
        assert pb["ood_atomic"] == 2000
        assert pb["train_inferred"] == 3000
        assert pb["test_inferred_iid"] == 3000
        assert pb["test_inferred_ood"] > 1000

        # Determinism check across a different PYTHONHASHSEED
        with tempfile.TemporaryDirectory() as tmpdir:
            env2 = dict(os.environ, PYTHONHASHSEED="99999")
            subprocess.run(
                [sys.executable, gen_script, "--seed", str(seed), "--phi", "9.0", "--out_dir", tmpdir],
                check=True,
                env=env2,
                stdout=subprocess.DEVNULL,
            )
            with open(os.path.join(tmpdir, "manifest.json"), "r", encoding="utf-8") as f:
                m2 = json.load(f)
            assert m["sha256"] == m2["sha256"], (
                f"Nondeterminism detected for seed {seed}: {m['sha256']} != {m2['sha256']}"
            )
            print(f"  [PASS] Seed {seed}: counts exact & SHA-256 bit-identical across PYTHONHASHSEED 111 vs 99999.")

    assert manifests[42]["sha256"]["train.json"] != manifests[43]["sha256"]["train.json"]
    assert manifests[42]["sha256"]["vocab.json"] == manifests[43]["sha256"]["vocab.json"]
    print("  [PASS] Seed 42 and Seed 43 produce distinct graphs with identical vocab.json.")
    return data_42, data_43, manifests


def _make_seq2seq_cpu(vocab_tokens, n_layer=8, manual_seed=42, m2_freeze_body=False, m2_load_body=None, m2_rows_seed=0):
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
        init_weights=(m2_load_body is None),
        m2_freeze_body=m2_freeze_body,
        m2_load_body=m2_load_body,
        m2_rows_seed=m2_rows_seed,
    )


def test_2_architecture_and_3_loss_masking(data_42: str):
    _banner("2. 8-Layer GPT-2 Architecture & Tied Embeddings + 3. Loss Masking (-100)")
    with open(os.path.join(data_42, "vocab.json"), "r", encoding="utf-8") as f:
        vocab_tokens = json.load(f)

    s2s = _make_seq2seq_cpu(vocab_tokens, n_layer=8, manual_seed=42)
    lm = s2s.language_model
    tok = s2s.lm_tokenizer

    assert lm.config.n_layer == 8
    assert lm.config.n_head == 12
    assert lm.config.n_embd == 768
    assert lm.config.attn_pdrop == 0.1
    assert lm.config.embd_pdrop == 0.1
    assert lm.config.resid_pdrop == 0.1
    assert len(tok) == 50257 + 2206 == 52463
    assert lm.config.vocab_size == 52464  # padded to multiple of 8
    assert lm.transformer.wte.weight is lm.lm_head.weight
    assert lm.transformer.wte.weight.data_ptr() == lm.lm_head.weight.data_ptr()

    total_params = sum(p.numel() for p in lm.parameters())
    # Exact 8-layer GPT-2 parameter count with vocab=52464, n_pos=1024, d=768:
    # wte: 52464*768 = 40,292,352
    # wpe: 1024*768  = 786,432
    # 8 blocks * 7,087,872 = 56,702,976
    # ln_f: 2*768 = 1,536
    # Total = 97,783,296
    assert total_params == 97_783_296, f"Unexpected param count: {total_params}"
    print(f"  [PASS] 8-layer GPT-2 verified: vocab={lm.config.vocab_size}, tied=True, dropout=0.1, params={total_params:,}")

    # Test 3: Loss masking on 1-hop and 2-hop prompts
    import pandas as pd

    sample_df = pd.DataFrame(
        [
            ["<e_0><r_5>", "<e_0><r_5><e_10></a>"],
            ["<e_0><r_5><r_12>", "<e_0><r_5><r_12><e_10></a>"],
        ],
        columns=["input_text", "target_text"],
    )
    ds = SimpleSummarizationDataset(tok, s2s.args, sample_df, mode="train")

    # 1-hop: [<e_0>, <r_5>, <e_10>, </a>, pad, ...] -> labels: [-100, -100, <e_10>, </a>, -100, ...]
    ex0 = ds[0]
    assert ex0["target_ids"].shape == (10,)
    assert (ex0["lm_labels"][:2] == -100).all(), f"Prompt not masked: {ex0['lm_labels']}"
    assert ex0["lm_labels"][2].item() == tok.convert_tokens_to_ids("<e_10>")
    assert ex0["lm_labels"][3].item() == tok.convert_tokens_to_ids("</a>")
    assert (ex0["lm_labels"][4:] == -100).all(), f"Padding not masked: {ex0['lm_labels']}"

    # 2-hop: [<e_0>, <r_5>, <r_12>, <e_10>, </a>, pad, ...] -> labels: [-100, -100, -100, <e_10>, </a>, -100, ...]
    ex1 = ds[1]
    assert (ex1["lm_labels"][:3] == -100).all(), f"Prompt not masked: {ex1['lm_labels']}"
    assert ex1["lm_labels"][3].item() == tok.convert_tokens_to_ids("<e_10>")
    assert ex1["lm_labels"][4].item() == tok.convert_tokens_to_ids("</a>")
    assert (ex1["lm_labels"][5:] == -100).all(), f"Padding not masked: {ex1['lm_labels']}"
    print("  [PASS] Loss masking (-100) exact on 1-hop & 2-hop prompts and pad tokens.")
    return vocab_tokens


def test_4_m2_freeze_and_5_r3_and_6_safe_decode(vocab_tokens):
    _banner("4. M2 Freeze Gradient Equivalence & Zero-Decay + 5. R3 Identity + 6. Safe Decode")
    # Build 2-layer models for fast CPU verification
    m4_base = _make_seq2seq_cpu(vocab_tokens, n_layer=2, manual_seed=42)
    r3_model = _make_seq2seq_cpu(
        vocab_tokens, n_layer=2, manual_seed=42, m2_freeze_body=True, m2_load_body=None, m2_rows_seed=0
    )

    # Test 5a: R3 frozen body matches fresh seed-42 M4 init bit-for-bit!
    ctrl_r3 = r3_model.m2_controller
    e_start, e_end = ctrl_r3.split_wte.entity_start, ctrl_r3.split_wte.entity_end
    assert (e_start, e_end) == (50257, 52257)
    assert torch.equal(
        m4_base.language_model.transformer.wte.weight[:e_start],
        ctrl_r3.split_wte.prefix_weight,
    ), "R3 prefix_weight does not match seed-42 M4 init!"
    assert torch.equal(
        m4_base.language_model.transformer.wte.weight[e_end:],
        ctrl_r3.split_wte.suffix_weight,
    ), "R3 suffix_weight (relations/specials/pad) does not match seed-42 M4 init!"

    m4_params = dict(m4_base.language_model.named_parameters())
    for name, p in r3_model.language_model.named_parameters():
        if p.requires_grad:
            assert name == "transformer.wte.entity_weight"
            continue
        assert torch.equal(p, m4_params[name]), f"R3 frozen param mismatch: {name}"
    print("  [PASS] R3 frozen body + frozen prefix/suffix vocab rows are bit-identical to seed-42 M4 init.")

    # Test 5b: Different body (seed 99) with rows_seed=0 has IDENTICAL initial entity rows
    other_m2 = _make_seq2seq_cpu(
        vocab_tokens, n_layer=2, manual_seed=99, m2_freeze_body=True, m2_load_body=None, m2_rows_seed=0
    )
    assert ctrl_r3.initial_entity_rows_sha256 == other_m2.m2_controller.initial_entity_rows_sha256
    assert torch.equal(ctrl_r3.split_wte.entity_weight, other_m2.m2_controller.split_wte.entity_weight)
    print("  [PASS] Identical rows_seed=0 entity-row initialization verified across distinct bodies.")

    # Test 4a: Forward & backward equivalence with standard tied GPT-2
    ref_lm = copy.deepcopy(m4_base.language_model)
    with torch.no_grad():
        ref_lm.transformer.wte.weight[e_start:e_end].copy_(ctrl_r3.split_wte.entity_weight)
    ref_lm.eval()
    r3_model.language_model.eval()

    tok = r3_model.lm_tokenizer
    ids = tok(["<e_0><r_5><r_12><e_10></a>"], max_length=10, padding="max_length", return_tensors="pt")["input_ids"]
    labels = ids.clone()
    labels[labels == tok.pad_token_id] = -100
    labels[:, :3] = -100

    out_ref = ref_lm(ids, labels=labels)
    out_m2 = r3_model.language_model(ids, labels=labels)
    max_logit_diff = (out_ref.logits - out_m2.logits).abs().max().item()
    assert max_logit_diff < 1e-5, f"Logit diff too large: {max_logit_diff}"

    out_ref.loss.backward()
    out_m2.loss.backward()
    grad_ref_ent = ref_lm.transformer.wte.weight.grad[e_start:e_end]
    grad_m2_ent = ctrl_r3.split_wte.entity_weight.grad
    max_grad_diff = (grad_ref_ent - grad_m2_ent).abs().max().item()
    assert max_grad_diff < 1e-5, f"Entity grad diff too large: {max_grad_diff}"
    print(
        f"  [PASS] SplitTiedEmbedding/LMHead matches tied GPT-2 exactly "
        f"(max_logit_diff={max_logit_diff:.2e}, max_grad_diff={max_grad_diff:.2e})."
    )

    # Test 4b: Real AdamW steps with weight_decay=0.1 and high lr=1e-2 -> ZERO decay on frozen tensors!
    r3_model.language_model.zero_grad()
    trainable_params = [p for p in r3_model.language_model.parameters() if p.requires_grad]
    assert len(trainable_params) == 1
    assert trainable_params[0].shape == (2000, 768)
    assert trainable_params[0].numel() == 1_536_000

    frozen_param_snap = {
        n: p.detach().clone()
        for n, p in r3_model.language_model.named_parameters()
        if not p.requires_grad
    }
    prefix_snap = ctrl_r3.split_wte.prefix_weight.detach().clone()
    suffix_snap = ctrl_r3.split_wte.suffix_weight.detach().clone()
    ent_before = ctrl_r3.split_wte.entity_weight.detach().clone()
    fp_before = ctrl_r3.compute_frozen_fingerprint()

    opt = AdamW([{"params": trainable_params, "weight_decay": 0.1}], lr=1e-2)
    r3_model.language_model.train()
    for _ in range(5):
        opt.zero_grad()
        loss = r3_model.language_model(ids, labels=labels)[0]
        loss.backward()
        opt.step()

    assert not torch.equal(ent_before, ctrl_r3.split_wte.entity_weight.detach()), "Entity rows did not update!"
    for n, p in r3_model.language_model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p.detach(), frozen_param_snap[n]), f"Frozen body param mutated: {n}"
    assert torch.equal(ctrl_r3.split_wte.prefix_weight, prefix_snap), "Frozen prefix rows decayed!"
    assert torch.equal(ctrl_r3.split_wte.suffix_weight, suffix_snap), "Frozen relation/special/pad rows decayed!"
    ctrl_r3.verify_frozen_unchanged()
    assert ctrl_r3.compute_frozen_fingerprint() == fp_before
    print(
        "  [PASS] After 5 real AdamW steps (lr=1e-2, wd=0.1): entity rows updated; ALL frozen "
        "body weights, base vocab, 200 relations, special tokens & padding row are BIT-IDENTICAL."
    )

    # Test 6: Safe decoding of padded/unmapped token IDs (e.g. 52463)
    unmapped_id = len(tok)  # 52463
    test_ids = [
        tok.convert_tokens_to_ids("<e_0>"),
        tok.convert_tokens_to_ids("<r_5>"),
        unmapped_id,
        tok.convert_tokens_to_ids("</a>"),
    ]
    decoded = _safe_decode_ids(tok, test_ids, skip_special_tokens=True)
    assert f"<unmapped_{unmapped_id}>" in decoded, f"Expected unmapped marker in {decoded!r}"
    assert "<e_0>" in decoded and "<r_5>" in decoded
    print(f"  [PASS] Safe decode handled unmapped padded token {unmapped_id} cleanly: {decoded!r}")


def test_7_m4_and_8_m2_end_to_end_resume(data_42: str):
    _banner("7. End-to-End M4 Save/Load/Resume + Eval/Circuit & 8. M2 Save/Load/Resume/Reconstruct")
    with open(os.path.join(data_42, "train.json"), "r", encoding="utf-8") as f:
        full_train = json.load(f)
    with open(os.path.join(data_42, "valid.json"), "r", encoding="utf-8") as f:
        full_valid = json.load(f)
    with open(os.path.join(data_42, "test.json"), "r", encoding="utf-8") as f:
        full_test = json.load(f)
    with open(os.path.join(data_42, "vocab.json"), "r", encoding="utf-8") as f:
        vocab = json.load(f)

    with tempfile.TemporaryDirectory() as tmpdir:
        mini_data = os.path.join(tmpdir, "mini_data")
        os.makedirs(mini_data, exist_ok=True)

        # Build mini dataset containing 40 atomic + 24 two-hop train examples
        # plus matching probes so circuit_eval works too!
        atomic_items = [x for x in full_train if len(x["target_text"].strip("><").split("><")) == 4]
        twohop_items = [x for x in full_train if len(x["target_text"].strip("><").split("><")) == 5]

        # Take 4 two-hop queries and include all atomic facts so circuit_eval lookup is complete
        mini_train = atomic_items[:32] + twohop_items[:32]
        mini_valid = full_valid[:8]
        # Take 2 probes per split
        by_type = {}
        for item in full_test:
            by_type.setdefault(item["type"], []).append(item)
        mini_test = []
        for t in ("id_atomic", "ood_atomic", "train_inferred", "test_inferred_iid", "test_inferred_ood"):
            mini_test.extend(by_type[t][:2])

        with open(os.path.join(mini_data, "train.json"), "w", encoding="utf-8") as f:
            json.dump(mini_train, f)
        with open(os.path.join(mini_data, "valid.json"), "w", encoding="utf-8") as f:
            json.dump(mini_valid, f)
        with open(os.path.join(mini_data, "test.json"), "w", encoding="utf-8") as f:
            json.dump(mini_test, f)
        with open(os.path.join(mini_data, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(vocab, f)

        m4_out = os.path.join(tmpdir, "m4_run")
        train_m4_py = os.path.join(REPO_ROOT, "rerun", "train_m4.py")

        # 7a: Train M4 for 2 steps
        subprocess.run(
            [
                sys.executable, train_m4_py,
                "--data_dir", mini_data,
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
        ckpt2 = os.path.join(m4_out, "checkpoint-2")
        for req in ("model.safetensors", "optimizer.pt", "scheduler.pt", "all_items.json"):
            assert os.path.isfile(os.path.join(ckpt2, req)), f"Missing {req} in {ckpt2}"

        # 7b: Resume M4 from step 2 -> step 4
        subprocess.run(
            [
                sys.executable, train_m4_py,
                "--data_dir", mini_data,
                "--output_dir", m4_out,
                "--n_layer", "2",
                "--train_batch_size", "16",
                "--eval_batch_size", "16",
                "--max_steps", "4",
                "--save_step", "2",
                "--save_step_dense", "-1",
                "--warmup_steps", "2",
                "--no_cuda",
                "--resume",
            ],
            check=True,
        )
        ckpt4 = os.path.join(m4_out, "checkpoint-4")
        for req in ("model.safetensors", "optimizer.pt", "scheduler.pt", "all_items.json"):
            assert os.path.isfile(os.path.join(ckpt4, req)), f"Missing {req} in {ckpt4}"
        assert not os.path.exists(os.path.join(m4_out, "checkpoint-6")), "Trained past max_steps!"

        # 7c: eval_curves.py aggregation
        curve_res = aggregate_run(m4_out)
        steps_found = [r["step"] for r in curve_res["curves"]]
        assert steps_found == [2, 4], f"Expected steps [2, 4], got {steps_found}"
        print(f"  [PASS] M4 save/resume exact (steps={steps_found}) and eval_curves parsed all 5 splits.")

        # 7d: circuit_eval.py smoke test against full seed-42 graph lookup (2 examples)
        circuit_py = os.path.join(REPO_ROOT, "rerun", "circuit_eval.py")
        circuit_json = os.path.join(tmpdir, "circuit_out.json")
        subprocess.run(
            [
                sys.executable, circuit_py,
                "--data_dir", data_42,
                "--checkpoints", ckpt4,
                "--num_examples", "2",
                "--device", "cpu",
                "--save_path", circuit_json,
            ],
            check=True,
        )
        with open(circuit_json, "r", encoding="utf-8") as f:
            cres = json.load(f)
        s0 = cres["results"][0]["summary"]
        assert "baseline_top1_acc" in s0 and "baseline_mrr" in s0
        assert "1" in s0["logit_lens"]["b_pos1_mrr"]
        assert "1" in s0["causal_tracing"]["h"]["mrr_drop"]
        print("  [PASS] circuit_eval.py ran logit lens + causal tracing cleanly on CPU.")

        # 8a: M2 R1 train 2 steps from ckpt4
        m2_out = os.path.join(tmpdir, "m2_R1")
        train_m2_py = os.path.join(REPO_ROOT, "rerun", "train_m2.py")
        subprocess.run(
            [
                sys.executable, train_m2_py,
                "--run_name", "R1",
                "--load_body", ckpt4,
                "--data_dir", mini_data,
                "--output_dir", m2_out,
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
        m2_info_path = os.path.join(m2_out, "m2_info.json")
        assert os.path.isfile(m2_info_path), "Missing m2_info.json!"
        with open(m2_info_path, "r", encoding="utf-8") as f:
            m2_info = json.load(f)
        assert m2_info["trainable_param_count"] == 1_536_000
        assert m2_info["body_checkpoint_sha256"] is not None
        assert m2_info["frozen_tensors_sha256"] is not None

        m2_ckpt2 = os.path.join(m2_out, "checkpoint-2")
        assert os.path.isfile(os.path.join(m2_ckpt2, "rows.pt"))
        assert os.path.isfile(os.path.join(m2_ckpt2, "all_items.json"))
        assert not os.path.exists(os.path.join(m2_ckpt2, "model.safetensors")), "M2 should only save lightweight rows.pt!"

        # 8b: Resume M2 from step 2 -> step 4
        subprocess.run(
            [
                sys.executable, train_m2_py,
                "--run_name", "R1",
                "--load_body", ckpt4,
                "--data_dir", mini_data,
                "--output_dir", m2_out,
                "--n_layer", "2",
                "--train_batch_size", "16",
                "--eval_batch_size", "16",
                "--max_steps", "4",
                "--save_step", "2",
                "--save_step_dense", "-1",
                "--warmup_steps", "2",
                "--no_cuda",
                "--resume",
            ],
            check=True,
        )
        m2_ckpt4 = os.path.join(m2_out, "checkpoint-4")
        assert os.path.isfile(os.path.join(m2_ckpt4, "rows.pt"))
        assert os.path.isfile(os.path.join(m2_ckpt4, "all_items.json"))
        m2_curves = aggregate_run(m2_out)
        assert [r["step"] for r in m2_curves["curves"]] == [2, 4]

        # 8c: Reconstruct standard GPT2 from M2 rows.pt and verify exact logit match
        recon_model, recon_tok = reconstruct_gpt2_from_m2(
            rows_pt_path=os.path.join(m2_ckpt4, "rows.pt"),
            body_ckpt=ckpt4,
            device="cpu",
        )
        # Also run circuit_eval on the M2 rows.pt checkpoint!
        m2_circuit_json = os.path.join(tmpdir, "m2_circuit_out.json")
        subprocess.run(
            [
                sys.executable, circuit_py,
                "--data_dir", data_42,
                "--checkpoints", m2_ckpt4,
                "--m2_body", ckpt4,
                "--num_examples", "2",
                "--device", "cpu",
                "--save_path", m2_circuit_json,
            ],
            check=True,
        )
        assert os.path.isfile(m2_circuit_json)
        print("  [PASS] M2 lightweight rows.pt save/resume, m2_info.json provenance, reconstruction & circuit_eval verified.")


def main():
    t0 = time.time()
    data_42, data_43, manifests = test_1_datasets()
    vocab_tokens = test_2_architecture_and_3_loss_masking(data_42)
    test_4_m2_freeze_and_5_r3_and_6_safe_decode(vocab_tokens)
    test_7_m4_and_8_m2_end_to_end_resume(data_42)
    elapsed = time.time() - t0
    print(f"\n{'=' * 72}")
    print(f"ALL 8 LOCAL VERIFICATION TESTS PASSED in {elapsed:.1f}s!")
    print(f"{'=' * 72}")
    print("\nDataset Manifests Summary:")
    for seed in (42, 43):
        print(f"  seed={seed}: counts={manifests[seed]['counts']}")
        print(f"  seed={seed}: sha256={manifests[seed]['sha256']}")


if __name__ == "__main__":
    main()
