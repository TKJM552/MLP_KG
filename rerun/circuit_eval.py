#!/usr/bin/env python3
"""Clean, deterministic Logit Lens + Causal Tracing replication (Wang et al., 2024).

Ports `causal_tracing_composition.py` with:
  - Device-agnostic execution (auto CUDA / CPU, no hardcoded cuda:5).
  - Deterministic counterfactual sampling (`sorted(...)` instead of Python `set` iteration).
  - Support for standard M4 checkpoints, M2 `rows.pt`, M3 `m3_trainable.pt`, and M3-inv `m3_inv_trainable.pt` checkpoints.
  - Explicit reporting of BOTH baseline top-1 accuracy / MRR AND layer-wise logit-lens MRR
    plus causal-tracing intervention scores (MRR after intervention, disruption rate on
    baseline-correct examples, and MRR drop).
"""

import argparse
import json
import os
import random
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import GPT2LMHeadModel, GPT2Tokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rerun.m2_freeze import reconstruct_gpt2_from_m2
from rerun.m3_freeze import reconstruct_gpt2_from_m3
from rerun.m3_inv_freeze import reconstruct_gpt2_from_m3_inv


def fast_token_rank(hidden_vec: torch.Tensor, word_embedding: torch.Tensor, token_id: int) -> int:
    """Return 0-indexed descending rank of `token_id` under dot product with `word_embedding`."""
    logits = torch.matmul(hidden_vec, word_embedding.T)
    target_val = logits[token_id]
    return int((logits > target_val).sum().item())


def build_graph_lookup(data_dir: str):
    with open(os.path.join(data_dir, "train.json"), "r", encoding="utf-8") as f:
        train_items = json.load(f)

    all_atomic = set()
    atomic_dict: Dict[Tuple[str, str], str] = {}
    for item in train_items:
        parts = item["target_text"].strip("><").split("><")
        if len(parts) != 4:
            continue
        h, r, t = parts[0], parts[1], parts[2]
        atomic_dict[(h, r)] = t
        all_atomic.add((h, r, t))

    id_atomic = set()
    for item in train_items:
        parts = item["target_text"].strip("><").split("><")
        if len(parts) == 4:
            continue
        h, r1, r2, t = parts[0], parts[1], parts[2], parts[3]
        b = atomic_dict[(h, r1)]
        assert atomic_dict[(b, r2)] == t
        id_atomic.add((h, r1, b))
        id_atomic.add((b, r2, t))

    h2rt_train: Dict[str, List[Tuple[str, str]]] = {}
    for (h, r, t) in sorted(id_atomic):
        h2rt_train.setdefault(h, []).append((r, t))

    return atomic_dict, h2rt_train


def _run_from_layer(model: GPT2LMHeadModel, hidden_states: torch.Tensor, start_layer: int, n_layer: int) -> torch.Tensor:
    with torch.no_grad():
        for i in range(start_layer, n_layer):
            f_layer = model.transformer.h[i]
            residual = hidden_states
            hidden_states = f_layer.ln_1(hidden_states)
            attn_output = f_layer.attn(hidden_states)[0]
            hidden_states = attn_output + residual

            residual = hidden_states
            hidden_states = f_layer.ln_2(hidden_states)
            ff = f_layer.mlp.c_proj(f_layer.mlp.act(f_layer.mlp.c_fc(hidden_states)))
            hidden_states = residual + ff
        hidden_states = model.transformer.ln_f(hidden_states)
    return hidden_states


def evaluate_checkpoint(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    queries: List[Dict[str, str]],
    indices: List[int],
    atomic_dict: Dict[Tuple[str, str], str],
    h2rt_train: Dict[str, List[Tuple[str, str]]],
    device: torch.device,
) -> Dict:
    model.eval()
    n_layer = int(model.config.n_layer)
    word_embedding = model.lm_head.weight.data

    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = model.config.eos_token_id

    sorted_heads = sorted(h2rt_train.keys())
    per_example: List[Dict[str, int]] = []

    for index in tqdm(indices, desc="Circuit eval", leave=False):
        rng = random.Random(index)
        res_dict: Dict[str, int] = {"index": int(index)}

        query = queries[index]["input_text"]
        h, r1, r2 = query.strip("><").split("><")
        b = atomic_dict[(h, r1)]
        t = atomic_dict[(b, r2)]

        t_id = tokenizer(f"<{t}>")["input_ids"][0]
        b_id = tokenizer(f"<{b}>")["input_ids"][0]
        r2_id = tokenizer(f"<{r2}>")["input_ids"][0]

        enc = tokenizer([query], return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
            )
        all_hidden = outputs["hidden_states"]

        # Baseline prediction rank at final position
        res_dict["rank_before"] = fast_token_rank(all_hidden[n_layer][0, -1, :], word_embedding, t_id)

        # Logit lens across intermediate layers 1 .. n_layer-1
        for layer_ind in range(1, n_layer):
            with torch.no_grad():
                normed = model.transformer.ln_f(all_hidden[layer_ind])
            res_dict[f"b_rank_pos1_{layer_ind}"] = fast_token_rank(normed[0, 1, :], word_embedding, b_id)
            res_dict[f"r2_rank_pos2_{layer_ind}"] = fast_token_rank(normed[0, 2, :], word_embedding, r2_id)

        # 1. Perturb head entity h (position 0)
        alt_heads = []
        for head in sorted_heads:
            if (head, r1) not in atomic_dict:
                alt_heads.append(head)
                continue
            tail = atomic_dict[(head, r1)]
            if (tail, r2) not in atomic_dict or atomic_dict[(tail, r2)] != t:
                alt_heads.append(head)
        cf_h_query = f"<{rng.choice(alt_heads)}>"
        cf_enc = tokenizer([cf_h_query], return_tensors="pt", padding=True)
        with torch.no_grad():
            cf_hidden = model(
                input_ids=cf_enc["input_ids"].to(device),
                attention_mask=cf_enc["attention_mask"].to(device),
                output_hidden_states=True,
            )["hidden_states"]
        for layer_i in range(1, n_layer):
            hs = all_hidden[layer_i].clone()
            hs[0, 0, :] = cf_hidden[layer_i][0, 0, :]
            hs_out = _run_from_layer(model, hs, layer_i, n_layer)
            res_dict[f"h_{layer_i}"] = fast_token_rank(hs_out[0, -1, :], word_embedding, t_id)

        # 2. Perturb first relation r1 (position 1)
        alt_r1s = sorted({
            rel for (rel, tail) in h2rt_train[h]
            if (tail, r2) not in atomic_dict or atomic_dict[(tail, r2)] != t
        })
        cf_r1_query = f"<{h}><{rng.choice(alt_r1s)}>"
        cf_enc = tokenizer([cf_r1_query], return_tensors="pt", padding=True)
        with torch.no_grad():
            cf_hidden = model(
                input_ids=cf_enc["input_ids"].to(device),
                attention_mask=cf_enc["attention_mask"].to(device),
                output_hidden_states=True,
            )["hidden_states"]
        for layer_i in range(1, n_layer):
            hs = all_hidden[layer_i].clone()
            hs[0, 1, :] = cf_hidden[layer_i][0, 1, :]
            hs_out = _run_from_layer(model, hs, layer_i, n_layer)
            res_dict[f"r1_{layer_i}"] = fast_token_rank(hs_out[0, -1, :], word_embedding, t_id)

        # 3. Perturb second relation r2 (position 2)
        alt_r2s = sorted({rel for (rel, tail) in h2rt_train[b] if tail != t})
        cf_r2_query = f"<{h}><{r1}><{rng.choice(alt_r2s)}>"
        cf_enc = tokenizer([cf_r2_query], return_tensors="pt", padding=True)
        with torch.no_grad():
            cf_hidden = model(
                input_ids=cf_enc["input_ids"].to(device),
                attention_mask=cf_enc["attention_mask"].to(device),
                output_hidden_states=True,
            )["hidden_states"]
        for layer_i in range(1, n_layer):
            hs = all_hidden[layer_i].clone()
            hs[0, 2, :] = cf_hidden[layer_i][0, 2, :]
            hs_out = _run_from_layer(model, hs, layer_i, n_layer)
            res_dict[f"r2_{layer_i}"] = fast_token_rank(hs_out[0, -1, :], word_embedding, t_id)

        per_example.append(res_dict)

    return summarize_metrics(per_example, n_layer=n_layer), per_example


def summarize_metrics(per_example: List[Dict[str, int]], n_layer: int) -> Dict:
    n = len(per_example)
    ranks_before = [x["rank_before"] for x in per_example]
    baseline_top1 = sum(1 for r in ranks_before if r == 0) / n
    baseline_mrr = sum(1.0 / (r + 1) for r in ranks_before) / n
    correct_subset = [x for x in per_example if x["rank_before"] == 0]

    logit_lens = {"b_pos1_mrr": {}, "b_pos1_top1": {}, "r2_pos2_mrr": {}, "r2_pos2_top1": {}}
    causal_tracing = {
        slot: {"mrr_after": {}, "top1_after": {}, "mrr_drop": {}, "disruption_on_correct": {}}
        for slot in ("h", "r1", "r2")
    }

    for L in range(1, n_layer):
        b_ranks = [x[f"b_rank_pos1_{L}"] for x in per_example]
        r2_ranks = [x[f"r2_rank_pos2_{L}"] for x in per_example]
        logit_lens["b_pos1_mrr"][str(L)] = round(sum(1.0 / (r + 1) for r in b_ranks) / n, 6)
        logit_lens["b_pos1_top1"][str(L)] = round(sum(1 for r in b_ranks if r == 0) / n, 6)
        logit_lens["r2_pos2_mrr"][str(L)] = round(sum(1.0 / (r + 1) for r in r2_ranks) / n, 6)
        logit_lens["r2_pos2_top1"][str(L)] = round(sum(1 for r in r2_ranks if r == 0) / n, 6)

        for slot in ("h", "r1", "r2"):
            key = f"{slot}_{L}"
            after_ranks = [x[key] for x in per_example]
            mrr_after = sum(1.0 / (r + 1) for r in after_ranks) / n
            top1_after = sum(1 for r in after_ranks if r == 0) / n
            causal_tracing[slot]["mrr_after"][str(L)] = round(mrr_after, 6)
            causal_tracing[slot]["top1_after"][str(L)] = round(top1_after, 6)
            causal_tracing[slot]["mrr_drop"][str(L)] = round(baseline_mrr - mrr_after, 6)
            if correct_subset:
                disrupted = sum(1 for x in correct_subset if x[key] > 0) / len(correct_subset)
                causal_tracing[slot]["disruption_on_correct"][str(L)] = round(disrupted, 6)
            else:
                causal_tracing[slot]["disruption_on_correct"][str(L)] = None

    return {
        "n_examples": n,
        "n_baseline_correct": len(correct_subset),
        "baseline_top1_acc": round(baseline_top1, 6),
        "baseline_mrr": round(baseline_mrr, 6),
        "logit_lens": logit_lens,
        "causal_tracing": causal_tracing,
    }


def _resolve_checkpoints(args: argparse.Namespace) -> List[str]:
    if args.checkpoints:
        return args.checkpoints
    if not args.run_dir:
        raise ValueError("Provide either --checkpoints or --run_dir.")
    all_ckpts = []
    for name in os.listdir(args.run_dir):
        m = re.match(r"^checkpoint-(\d+)$", name)
        if m:
            all_ckpts.append((int(m.group(1)), os.path.join(args.run_dir, name)))
    all_ckpts.sort(key=lambda x: x[0])
    if args.steps:
        step_set = set(args.steps)
        return [p for s, p in all_ckpts if s in step_set]
    return [p for _, p in all_ckpts]


def main() -> None:
    parser = argparse.ArgumentParser(description="Logit lens + causal tracing circuit replication.")
    parser.add_argument("--data_dir", required=True, type=str)
    parser.add_argument("--checkpoints", nargs="+", default=None, help="Explicit checkpoint paths.")
    parser.add_argument("--run_dir", default=None, type=str, help="Run directory containing checkpoint-* dirs.")
    parser.add_argument("--steps", nargs="+", type=int, default=None, help="Selected steps under --run_dir.")
    parser.add_argument("--split", default="train_inferred", type=str, choices=["train_inferred", "test_inferred_iid"])
    parser.add_argument("--num_examples", default=300, type=int)
    parser.add_argument("--sample_seed", default=0, type=int)
    parser.add_argument("--device", default="auto", type=str)
    parser.add_argument("--save_path", required=True, type=str)
    parser.add_argument("--save_raw", action="store_true", help="Also store per-example raw ranks in JSON.")
    # Optional M2 / M3 reconstruction arguments
    parser.add_argument("--m2_body", default=None, type=str, help="M4 body checkpoint when evaluating M2 rows.pt checkpoints.")
    parser.add_argument("--m2_random_seed", default=42, type=int, help="Manual seed for M2 R3 random body reconstruction.")
    parser.add_argument("--m3_body", default=None, type=str, help="M4 body checkpoint when evaluating M3 m3_trainable.pt checkpoints.")
    parser.add_argument("--m3_random_seed", default=42, type=int, help="Manual seed for M3 R3 random attention reconstruction.")
    parser.add_argument("--m3_inv_body", default=None, type=str, help="M4 body checkpoint when evaluating M3-inv m3_inv_trainable.pt checkpoints.")
    parser.add_argument("--m3_inv_random_seed", default=42, type=int, help="Manual seed for M3-inv R3 random MLP+wte reconstruction.")
    parser.add_argument("--n_layer", default=8, type=int)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ckpt_paths = _resolve_checkpoints(args)
    if not ckpt_paths:
        raise SystemExit("No checkpoints matched.")

    atomic_dict, h2rt_train = build_graph_lookup(args.data_dir)
    with open(os.path.join(args.data_dir, "test.json"), "r", encoding="utf-8") as f:
        pred_data = json.load(f)
    by_type: Dict[str, List[Dict[str, str]]] = {}
    for item in pred_data:
        by_type.setdefault(item["type"], []).append(item)

    queries = by_type[args.split]
    rng = np.random.default_rng(args.sample_seed)
    n_eval = min(args.num_examples, len(queries))
    rand_inds = rng.choice(len(queries), size=n_eval, replace=False).tolist()

    vocab_json = os.path.join(args.data_dir, "vocab.json")
    all_summaries = []

    for ckpt in ckpt_paths:
        rows_pt = os.path.join(ckpt, "rows.pt")
        m3_pt = os.path.join(ckpt, "m3_trainable.pt")
        m3_inv_pt = os.path.join(ckpt, "m3_inv_trainable.pt")
        if os.path.isfile(rows_pt):
            model, tokenizer = reconstruct_gpt2_from_m2(
                rows_pt_path=rows_pt,
                body_ckpt=args.m2_body,
                vocab_json=vocab_json,
                n_layer=args.n_layer,
                manual_seed=args.m2_random_seed,
                device=str(device),
            )
        elif os.path.isfile(m3_pt):
            model, tokenizer = reconstruct_gpt2_from_m3(
                m3_pt_path=m3_pt,
                body_ckpt=args.m3_body or args.m2_body,
                vocab_json=vocab_json,
                n_layer=args.n_layer,
                manual_seed=args.m3_random_seed,
                device=str(device),
            )
        elif os.path.isfile(m3_inv_pt):
            model, tokenizer = reconstruct_gpt2_from_m3_inv(
                m3_inv_pt_path=m3_inv_pt,
                body_ckpt=args.m3_inv_body or args.m3_body or args.m2_body,
                vocab_json=vocab_json,
                n_layer=args.n_layer,
                manual_seed=args.m3_inv_random_seed,
                device=str(device),
            )
        else:
            model = GPT2LMHeadModel.from_pretrained(ckpt).to(device)
            tokenizer = GPT2Tokenizer.from_pretrained(ckpt)

        summary, raw = evaluate_checkpoint(
            model=model,
            tokenizer=tokenizer,
            queries=queries,
            indices=rand_inds,
            atomic_dict=atomic_dict,
            h2rt_train=h2rt_train,
            device=device,
        )
        entry = {
            "checkpoint": ckpt,
            "name": os.path.basename(os.path.normpath(ckpt)),
            "split": args.split,
            "summary": summary,
        }
        if args.save_raw:
            entry["raw"] = raw
        all_summaries.append(entry)

        b_mrrs = summary["logit_lens"]["b_pos1_mrr"]
        h_drop = summary["causal_tracing"]["h"]["mrr_drop"]
        r1_drop = summary["causal_tracing"]["r1"]["mrr_drop"]
        r2_drop = summary["causal_tracing"]["r2"]["mrr_drop"]
        print(
            f"[{entry['name']}] baseline_acc={summary['baseline_top1_acc']:.4f} "
            f"baseline_mrr={summary['baseline_mrr']:.4f} | "
            f"b_pos1_mrr={b_mrrs} | mrr_drop(h)={h_drop} | mrr_drop(r1)={r1_drop} | mrr_drop(r2)={r2_drop}"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "data_dir": os.path.abspath(args.data_dir),
                "split": args.split,
                "num_examples": n_eval,
                "sample_seed": args.sample_seed,
                "results": all_summaries,
            },
            f,
            indent=2,
        )
        f.write("\n")
    print(f"Saved circuit analysis to {args.save_path}")


if __name__ == "__main__":
    main()
