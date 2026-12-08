#!/usr/bin/env python3
"""M4-MP: 8-layer GPT-2 composition training with decoupled explicit full-KG
message passing (MP) + AdamW on the 2,000 tied entity embeddings.

Exact M4 architecture & body hyperparameters (Wang et al., 2024):
  - 8 layers, d=768, 12 heads, tied wte/lm_head, dropout 0.1, fresh GPT-2 init
  - Vocab: 50,257 base + 2,000 entities [50257, 52257) + 200 relations [52257, 52457)
    + 6 specials [52457, 52463), padded to multiple of 8 -> 52,464
  - Body optimizer: AdamW(lr=1e-4, wd=0.1, betas=(0.9, 0.999), eps=1e-8),
    2,000 warmup steps then constant, max_grad_norm=1.0, batch_size=512, fp16

Decoupled update schedule:
  1. Body step (every global_step):
     Standard M4 minibatch forward+backward on train.json, but zeroes
     `wte.weight.grad[entity_start:entity_end]` BEFORE gradient clipping,
     snapshots `wte.weight.data[entity_start:entity_end]` before `opt_body.step()`,
     and restores it right after — guaranteeing bit-exact zero gradient AND
     zero weight-decay leak into entity rows during body steps.
  2. Explicit full-KG MP step (every `--mp_every K` body steps, default K=100):
     Runs `compute_mp_messages` over the full D = D_1 U D_2 training graph,
     feeds exact `grad_E_mp` into a dedicated `opt_entity` (AdamW, default
     mp_lr=1e-3, mp_wd=0.1, mp_warmup_steps=20, max_grad_norm=1.0), updates
     `wte.weight.data[entity_start:entity_end]` in-place (preserving exact
     wte/lm_head pointer tying), and appends telemetry to `mp_telemetry.jsonl`.
"""

import argparse
import csv
import inspect
import json
import os
import random
import re
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    GPT2Tokenizer,
    get_constant_schedule_with_warmup,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from eval_qa import eval_items
from rerun.kg_graph import KGGraph, build_m4_tokenizer, load_kg_graph
from rerun.mp_engine import VALID_MP_DTYPES, compute_mp_messages, resolve_mp_dtype

SPLIT_ORDER = [
    "id_atomic",
    "ood_atomic",
    "train_inferred",
    "test_inferred_iid",
    "test_inferred_ood",
]


def _torch_load(path: str, map_location: str = "cpu") -> Any:
    sig = inspect.signature(torch.load)
    if "weights_only" in sig.parameters:
        return torch.load(path, map_location=map_location, weights_only=False)
    return torch.load(path, map_location=map_location)


def _make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _atomic_write_json(path: str, obj: Any, indent: Optional[int] = 2) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent)
        if indent is not None:
            f.write("\n")
    os.replace(tmp, path)


def _safe_decode_ids(
    tokenizer: GPT2Tokenizer,
    token_ids,
    skip_special_tokens: bool = True,
) -> str:
    """Safely decode token IDs including out-of-vocab padded rows (e.g. 52463)."""
    vocab_len = len(tokenizer)
    ids = [int(t) for t in token_ids]
    if all(0 <= tid < vocab_len for tid in ids):
        return tokenizer.decode(
            ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=True,
        )
    pieces: List[str] = []
    span: List[int] = []
    for tid in ids:
        if 0 <= tid < vocab_len:
            span.append(tid)
        else:
            if span:
                pieces.append(
                    tokenizer.decode(
                        span,
                        skip_special_tokens=skip_special_tokens,
                        clean_up_tokenization_spaces=True,
                    )
                )
                span = []
            pieces.append(f"<unmapped_{tid}>")
    if span:
        pieces.append(
            tokenizer.decode(
                span,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=True,
            )
        )
    return "".join(pieces)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    cpu_state = state["torch_cpu"]
    if not isinstance(cpu_state, torch.ByteTensor):
        cpu_state = torch.as_tensor(cpu_state, dtype=torch.uint8)
    torch.set_rng_state(cpu_state)
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        cuda_states = [
            s if isinstance(s, torch.ByteTensor) else torch.as_tensor(s, dtype=torch.uint8)
            for s in state["torch_cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def init_m4_model_and_tokenizer(
    vocab_json_path: str,
    manual_seed: int = 42,
    n_layer: int = 8,
    n_head: int = 12,
    base_model_name: str = "gpt2",
) -> Tuple[GPT2LMHeadModel, GPT2Tokenizer]:
    """Initialize GPT2LMHeadModel + GPT2Tokenizer matching M4 (`main.py --init_weights --add_tokens`)."""
    seed_everything(manual_seed)

    tokenizer = build_m4_tokenizer(vocab_json_path, base_model_name=base_model_name)

    config = GPT2Config.from_pretrained(base_model_name)
    config.no_ln = False
    config.no_mlp = False
    config.share_mlp = False
    config.vocab_size = len(tokenizer)
    config.n_layer = n_layer
    config.n_head = n_head

    model = GPT2LMHeadModel(config)
    model.config = config
    model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=8)
    model.config.vocab_size = model.get_input_embeddings().weight.shape[0]
    model.config.pad_token_id = tokenizer.pad_token_id

    assert model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr(), (
        "Expected tied wte and lm_head weights after GPT-2 initialization."
    )
    return model, tokenizer


def build_body_optimizer_and_scheduler(
    model: GPT2LMHeadModel,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.1,
    warmup_steps: int = 2000,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
) -> Tuple[AdamW, Any]:
    """Match M4's exact AdamW parameter groups (`no_decay` on bias/ln) and warmup schedule."""
    no_decay = ["bias", "LayerNorm.weight", "ln"]
    decay_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not any(nd in n for nd in no_decay)
    ]
    no_decay_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and any(nd in n for nd in no_decay)
    ]
    groups = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})

    opt_body = AdamW(groups, lr=learning_rate, betas=betas, eps=eps)
    sched_body = get_constant_schedule_with_warmup(opt_body, num_warmup_steps=warmup_steps)
    return opt_body, sched_body


def build_entity_optimizer_and_scheduler(
    model: GPT2LMHeadModel,
    entity_start: int,
    entity_end: int,
    mp_lr: float = 1e-3,
    mp_wd: float = 0.1,
    mp_warmup_steps: int = 20,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
) -> Tuple[nn.Parameter, AdamW, LambdaLR]:
    """Build dedicated float32 AdamW + linear-warmup-to-constant scheduler for entity rows."""
    device = model.transformer.wte.weight.device
    entity_param = nn.Parameter(
        model.transformer.wte.weight.data[entity_start:entity_end]
        .detach()
        .float()
        .clone()
        .to(device)
    )
    opt_entity = AdamW(
        [entity_param],
        lr=mp_lr,
        weight_decay=mp_wd,
        betas=betas,
        eps=eps,
    )

    def _warmup_lambda(step: int) -> float:
        if mp_warmup_steps <= 0:
            return 1.0
        # Start at 1/mp_warmup_steps on MP step 0 so the first full-KG pass is non-zero
        return min(1.0, float(step + 1) / float(mp_warmup_steps))

    sched_entity = LambdaLR(opt_entity, lr_lambda=_warmup_lambda)
    return entity_param, opt_entity, sched_entity


def body_step(
    model: GPT2LMHeadModel,
    batch_input_ids: torch.Tensor,
    batch_lm_labels: torch.Tensor,
    opt_body: AdamW,
    sched_body: Any,
    entity_start: int,
    entity_end: int,
    max_grad_norm: float = 1.0,
    fp16: bool = False,
    scaler: Optional[Any] = None,
) -> Dict[str, float]:
    """Execute one M4 body minibatch update with bit-exact entity-row isolation.

    Zeroes `wte.weight.grad[entity_start:entity_end]` BEFORE gradient clipping,
    snapshots `wte.weight.data[entity_start:entity_end]` before `opt_body.step()`,
    and restores it immediately after — preventing both gradient and AdamW weight-decay
    updates to entity rows.
    """
    model.train()
    device = model.transformer.wte.weight.device
    use_amp = bool(fp16 and device.type == "cuda")

    input_ids = batch_input_ids.to(device=device, non_blocking=True)
    lm_labels = batch_lm_labels.to(device=device, non_blocking=True)

    opt_body.zero_grad(set_to_none=True)

    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        out = model(input_ids=input_ids, labels=lm_labels)
        loss = out.loss

    loss_val = float(loss.detach().item())

    if use_amp and scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(opt_body)
    else:
        loss.backward()

    wte_weight = model.transformer.wte.weight
    if wte_weight.grad is not None:
        wte_weight.grad[entity_start:entity_end].zero_()

    grad_norm = float(
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            max_grad_norm,
        ).item()
    )

    # Snapshot entity rows to cancel AdamW decoupled weight decay bit-for-bit
    saved_entity_rows = wte_weight.data[entity_start:entity_end].clone()

    if use_amp and scaler is not None:
        scaler.step(opt_body)
        scaler.update()
    else:
        opt_body.step()

    with torch.no_grad():
        wte_weight.data[entity_start:entity_end].copy_(saved_entity_rows)

    lr_used = float(opt_body.param_groups[0]["lr"])
    sched_body.step()
    opt_body.zero_grad(set_to_none=True)

    return {
        "loss": loss_val,
        "grad_norm": grad_norm,
        "lr": lr_used,
    }


def mp_entity_step(
    model: GPT2LMHeadModel,
    graph: KGGraph,
    entity_param: nn.Parameter,
    opt_entity: AdamW,
    sched_entity: LambdaLR,
    chunk_size: int = 4096,
    fp16: bool = False,
    mp_dtype: Optional[str] = None,
    include_eos: bool = False,
    max_grad_norm: float = 1.0,
    return_telemetry: bool = True,
) -> Dict[str, Any]:
    """Execute one explicit full-KG message-passing update on the tied entity rows."""
    wte_weight = model.transformer.wte.weight
    lm_head_weight = model.lm_head.weight
    if wte_weight.data_ptr() != lm_head_weight.data_ptr():
        raise RuntimeError("wte and lm_head weights are not tied before MP step!")

    ent_start = graph.entity_start_id
    ent_end = graph.entity_end_id

    mp_out = compute_mp_messages(
        model=model,
        edge_tensors=graph,
        entity_start_id=ent_start,
        num_entities=graph.num_entities,
        chunk_size=chunk_size,
        fp16=fp16,
        mp_dtype=mp_dtype,
        include_eos=include_eos,
        return_telemetry=return_telemetry,
        eval_mode=True,
    )

    grad_E_mp = mp_out["grad_E_mp"]
    if not torch.isfinite(grad_E_mp).all():
        raise RuntimeError("Non-finite values detected in grad_E_mp!")

    with torch.no_grad():
        entity_param.data.copy_(wte_weight.data[ent_start:ent_end].float())
        before = entity_param.data.clone()

    opt_entity.zero_grad(set_to_none=True)
    entity_param.grad = grad_E_mp.to(device=entity_param.device, dtype=entity_param.dtype)

    grad_norm_before_clip = float(
        torch.nn.utils.clip_grad_norm_([entity_param], max_grad_norm).item()
    )
    mp_lr_used = float(opt_entity.param_groups[0]["lr"])

    opt_entity.step()
    sched_entity.step()
    opt_entity.zero_grad(set_to_none=True)

    with torch.no_grad():
        delta = entity_param.data - before
        delta_frob = float(torch.linalg.matrix_norm(delta, ord="fro").item())
        delta_mean_row = float(torch.linalg.vector_norm(delta, dim=-1).mean().item())
        wte_weight.data[ent_start:ent_end].copy_(
            entity_param.data.to(device=wte_weight.device, dtype=wte_weight.dtype)
        )

    assert wte_weight.data_ptr() == lm_head_weight.data_ptr(), (
        "wte/lm_head weight tying broken after MP step!"
    )

    return {
        "mp_lr": mp_lr_used,
        "grad_norm_before_clip": grad_norm_before_clip,
        "entity_delta_frob_norm": delta_frob,
        "entity_delta_mean_row_norm": delta_mean_row,
        "telemetry": mp_out["telemetry"],
    }


@torch.no_grad()
def evaluate_probes(
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    test_items: List[Dict[str, str]],
    eos_answer_token_id: int,
    max_length: int = 10,
    eval_batch_size: int = 512,
    fp16: bool = False,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Fast batched KV-cached greedy decoding on test.json probes (fp32, grouped by prefix length).

    Always runs in fp32 (matching `Seq2SeqModel.predict` exactly) and stops/masks
    generation at the first `tokenizer.eos_token_id` (50256) as well as `</a>` (52460)
    so post-EOS tokens can never be decoded or scored.
    """
    del fp16  # evaluate_probes always runs in fp32 to match Seq2SeqModel.predict
    was_training = model.training
    model.eval()
    device = model.transformer.wte.weight.device
    eos_tok_id = int(tokenizer.eos_token_id)

    vocab_map = tokenizer.get_vocab()

    # Tokenize input prefixes and group by length so no padding is needed
    by_len: Dict[int, List[Tuple[int, List[int]]]] = {}
    for idx, item in enumerate(test_items):
        s = item["input_text"].strip()
        parts = [f"<{p}>" for p in s[1:-1].split("><")]
        tok_ids = [vocab_map[t] for t in parts]
        by_len.setdefault(len(tok_ids), []).append((idx, tok_ids))

    decoded_outputs: List[Optional[str]] = [None] * len(test_items)

    try:
        for prefix_len, entries in sorted(by_len.items()):
            max_new = max(1, max_length - prefix_len)
            for start in range(0, len(entries), eval_batch_size):
                batch_entries = entries[start : start + eval_batch_size]
                B = len(batch_entries)
                cur_ids = torch.tensor(
                    [toks for _, toks in batch_entries],
                    dtype=torch.long,
                    device=device,
                )
                generated = [cur_ids]
                finished = torch.zeros(B, dtype=torch.bool, device=device)
                past_key_values = None

                for step_i in range(max_new):
                    model_in = cur_ids if step_i == 0 else cur_ids[:, -1:]
                    out = model(
                        input_ids=model_in,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = out.past_key_values
                    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (B, 1)
                    # Mask already-finished sequences to eos_tok_id
                    next_tok = torch.where(
                        finished.unsqueeze(-1),
                        torch.full_like(next_tok, eos_tok_id),
                        next_tok,
                    )
                    generated.append(next_tok)
                    cur_ids = next_tok
                    next_flat = next_tok.squeeze(-1)
                    finished |= (next_flat == eos_answer_token_id) | (next_flat == eos_tok_id)
                    if bool(finished.all().item()):
                        break

                seqs = torch.cat(generated, dim=1).cpu().tolist()
                for (orig_idx, _), seq in zip(batch_entries, seqs):
                    # Truncate strictly at the first generated eos_tok_id so post-EOS tokens cannot be scored
                    gen_tail = seq[prefix_len:]
                    if eos_tok_id in gen_tail:
                        cut = prefix_len + gen_tail.index(eos_tok_id)
                        seq = seq[:cut]
                    text = _safe_decode_ids(tokenizer, seq, skip_special_tokens=True)
                    text = text.split("</a>")[0].strip() + "</a>"
                    text = "".join(text.split())
                    decoded_outputs[orig_idx] = text
    finally:
        model.train(was_training)

    all_items: List[Dict[str, str]] = []
    for item, pred in zip(test_items, decoded_outputs):
        item_copy = dict(item)
        item_copy["model_output"] = pred if pred is not None else ""
        all_items.append(item_copy)

    acc_lists = eval_items(all_items)
    metrics: Dict[str, Any] = {}
    for split in SPLIT_ORDER:
        if split in acc_lists and len(acc_lists[split]) > 0:
            metrics[split] = round(sum(acc_lists[split]) / len(acc_lists[split]), 6)
            metrics[f"{split}_n"] = len(acc_lists[split])
        else:
            metrics[split] = None
            metrics[f"{split}_n"] = 0
    for split, vals in sorted(acc_lists.items()):
        if split not in SPLIT_ORDER and len(vals) > 0:
            metrics[split] = round(sum(vals) / len(vals), 6)
            metrics[f"{split}_n"] = len(vals)

    return all_items, metrics


@torch.no_grad()
def evaluate_valid_loss(
    model: GPT2LMHeadModel,
    valid_input_ids: torch.Tensor,
    valid_lm_labels: torch.Tensor,
    eval_batch_size: int = 512,
    fp16: bool = False,
) -> float:
    was_training = model.training
    model.eval()
    device = model.transformer.wte.weight.device
    use_amp = bool(fp16 and device.type == "cuda")
    total_loss = 0.0
    n_batches = 0
    try:
        n = valid_input_ids.shape[0]
        for start in range(0, n, eval_batch_size):
            end = min(start + eval_batch_size, n)
            ids = valid_input_ids[start:end].to(device=device, non_blocking=True)
            lbl = valid_lm_labels[start:end].to(device=device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                loss = model(input_ids=ids, labels=lbl).loss
            total_loss += float(loss.item())
            n_batches += 1
    finally:
        model.train(was_training)
    return total_loss / max(1, n_batches)


def _encode_items_to_tensors(
    items: List[Dict[str, str]],
    tokenizer: GPT2Tokenizer,
    max_length: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    vocab_map = tokenizer.get_vocab()
    pad_id = int(tokenizer.pad_token_id)
    n = len(items)
    ids_np = np.full((n, max_length), pad_id, dtype=np.int64)
    lbl_np = np.full((n, max_length), -100, dtype=np.int64)
    for i, item in enumerate(items):
        inp = item["input_text"].strip()
        tgt = item["target_text"].strip()
        inp_toks = [f"<{p}>" for p in inp[1:-1].split("><")]
        tgt_toks = [f"<{p}>" for p in tgt[1:-1].split("><")]
        tok_ids = [vocab_map[t] for t in tgt_toks]
        ids_np[i, : len(tok_ids)] = tok_ids
        lbl_np[i, len(inp_toks) : len(tok_ids)] = tok_ids[len(inp_toks) :]
    return torch.from_numpy(ids_np), torch.from_numpy(lbl_np)


def find_latest_mp_checkpoint(output_dir: str) -> Optional[Tuple[str, int]]:
    if not os.path.isdir(output_dir):
        return None
    hits: List[Tuple[int, str]] = []
    for name in os.listdir(output_dir):
        m = re.match(r"^checkpoint-(\d+)$", name)
        if not m:
            continue
        ckpt_dir = os.path.join(output_dir, name)
        if os.path.isfile(os.path.join(ckpt_dir, "mp_state.pt")):
            hits.append((int(m.group(1)), ckpt_dir))
    if not hits:
        return None
    hits.sort(key=lambda x: x[0])
    step, path = hits[-1]
    return path, step


def save_mp_checkpoint(
    ckpt_dir: str,
    model: GPT2LMHeadModel,
    tokenizer: GPT2Tokenizer,
    opt_body: AdamW,
    sched_body: Any,
    scaler: Optional[Any],
    entity_param: nn.Parameter,
    opt_entity: AdamW,
    sched_entity: LambdaLR,
    global_step: int,
    mp_step: int,
    epoch: int,
    step_in_epoch: int,
    rng_state: Dict[str, Any],
    graph: KGGraph,
    args_dict: Dict[str, Any],
) -> str:
    """Save HF-compatible GPT2LMHeadModel checkpoint + atomic `mp_state.pt`."""
    os.makedirs(ckpt_dir, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    payload = {
        "global_step": int(global_step),
        "mp_step": int(mp_step),
        "epoch": int(epoch),
        "step_in_epoch": int(step_in_epoch),
        "opt_body_state_dict": opt_body.state_dict(),
        "sched_body_state_dict": sched_body.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "entity_param": entity_param.detach().cpu().clone(),
        "opt_entity_state_dict": opt_entity.state_dict(),
        "sched_entity_state_dict": sched_entity.state_dict(),
        "rng_state": rng_state,
        "entity_start_id": graph.entity_start_id,
        "num_entities": graph.num_entities,
        "args": args_dict,
    }
    state_path = os.path.join(ckpt_dir, "mp_state.pt")
    tmp_path = state_path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, state_path)
    return state_path


def load_mp_checkpoint(
    ckpt_dir: str,
    device: torch.device,
    learning_rate: float,
    weight_decay: float,
    warmup_steps: int,
    mp_lr: float,
    mp_wd: float,
    mp_warmup_steps: int,
    use_fp16: bool,
) -> Dict[str, Any]:
    """Load HF checkpoint + `mp_state.pt` and reconstruct optimizers, schedulers, and RNG."""
    state_path = os.path.join(ckpt_dir, "mp_state.pt")
    if not os.path.isfile(state_path):
        raise FileNotFoundError(f"mp_state.pt not found in {ckpt_dir}")

    model = GPT2LMHeadModel.from_pretrained(ckpt_dir).to(device)
    tokenizer = GPT2Tokenizer.from_pretrained(ckpt_dir)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    assert model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr(), (
        "Loaded GPT2LMHeadModel does not have tied wte/lm_head weights!"
    )

    payload = _torch_load(state_path, map_location="cpu")
    ent_start = int(payload["entity_start_id"])
    ent_end = ent_start + int(payload["num_entities"])

    opt_body, sched_body = build_body_optimizer_and_scheduler(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
    )
    opt_body.load_state_dict(payload["opt_body_state_dict"])
    sched_body.load_state_dict(payload["sched_body_state_dict"])

    scaler = _make_grad_scaler(enabled=use_fp16) if use_fp16 else None
    if scaler is not None and payload.get("scaler_state_dict") is not None:
        scaler.load_state_dict(payload["scaler_state_dict"])

    entity_param, opt_entity, sched_entity = build_entity_optimizer_and_scheduler(
        model,
        entity_start=ent_start,
        entity_end=ent_end,
        mp_lr=mp_lr,
        mp_wd=mp_wd,
        mp_warmup_steps=mp_warmup_steps,
    )
    with torch.no_grad():
        entity_param.data.copy_(payload["entity_param"].to(device=device, dtype=entity_param.dtype))
    opt_entity.load_state_dict(payload["opt_entity_state_dict"])
    sched_entity.load_state_dict(payload["sched_entity_state_dict"])

    return {
        "model": model,
        "tokenizer": tokenizer,
        "opt_body": opt_body,
        "sched_body": sched_body,
        "scaler": scaler,
        "entity_param": entity_param,
        "opt_entity": opt_entity,
        "sched_entity": sched_entity,
        "global_step": int(payload["global_step"]),
        "mp_step": int(payload["mp_step"]),
        "epoch": int(payload["epoch"]),
        "step_in_epoch": int(payload["step_in_epoch"]),
        "rng_state": payload["rng_state"],
        "saved_args": payload.get("args", {}),
    }


def _prune_older_mp_states(output_dir: str, keep_step: int) -> List[str]:
    """Delete `mp_state.pt` from all older `checkpoint-<step>` dirs (< keep_step).

    Retains `model.safetensors`, `config.json`, tokenizer files, and `all_items.json`
    so `eval_curves.py` and `circuit_eval.py` remain 100% functional while bounding disk usage.
    """
    pruned: List[str] = []
    if not os.path.isdir(output_dir):
        return pruned
    for name in os.listdir(output_dir):
        m = re.match(r"^checkpoint-(\d+)$", name)
        if not m:
            continue
        step = int(m.group(1))
        if step >= keep_step:
            continue
        state_path = os.path.join(output_dir, name, "mp_state.pt")
        if os.path.isfile(state_path):
            os.remove(state_path)
            pruned.append(state_path)
    return pruned


def _clean_telemetry_jsonl(
    telemetry_path: str,
    max_global_step: Optional[int],
) -> None:
    """Truncate `mp_telemetry.jsonl` on fresh run, or crash-safely filter on resume."""
    if max_global_step is None:
        if os.path.isfile(telemetry_path):
            os.remove(telemetry_path)
        return
    if not os.path.isfile(telemetry_path):
        return

    kept_lines: List[str] = []
    with open(telemetry_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # Discard truncated/corrupted trailing line from a mid-write crash
                continue
            if not isinstance(rec, dict):
                continue
            try:
                step = int(rec.get("global_step", -1))
            except (TypeError, ValueError):
                continue
            if step <= max_global_step:
                kept_lines.append(json.dumps(rec, allow_nan=False) + "\n")

    tmp_path = telemetry_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.writelines(kept_lines)
    os.replace(tmp_path, telemetry_path)


def _epoch_permutation(num_edges: int, manual_seed: int, epoch: int) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(manual_seed) + int(epoch) * 1000003)
    return torch.randperm(num_edges, generator=g)


def _should_save_step(
    global_step: int,
    max_steps: int,
    save_step: int,
    save_step_dense: int,
    save_step_dense_interval: int,
) -> bool:
    if global_step <= 0:
        return False
    if save_step > 0 and global_step % save_step == 0:
        return True
    if (
        save_step_dense > 0
        and save_step_dense_interval > 0
        and global_step <= save_step_dense
        and global_step % save_step_dense_interval == 0
    ):
        return True
    if max_steps > 0 and global_step == max_steps:
        return True
    return False


def _write_progress_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    fieldnames = ["global_step", "epoch", "eval_loss", "train_loss"]
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, -1.0) for k in fieldnames})
    os.replace(tmp, path)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train M4-MP (8-layer GPT-2 with decoupled explicit full-KG MP on tied entity embeddings)."
    )
    p.add_argument(
        "--data_dir",
        type=str,
        default="data/composition.2000.200.9.0_seed42",
        help="Path to composition KG dataset directory.",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="saved_models/m4_mp_seed42_phi9.0_wd0.1_L8",
        help="Output directory for checkpoints, telemetry, and eval logs.",
    )
    p.add_argument("--manual_seed", type=int, default=42)
    p.add_argument("--n_layer", type=int, default=8)
    p.add_argument("--n_head", type=int, default=12)
    p.add_argument("--max_length", type=int, default=10)

    # Body optimizer hyperparameters (exact M4 defaults)
    p.add_argument("--train_batch_size", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=2000)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=300000)

    # Explicit full-KG MP hyperparameters
    p.add_argument(
        "--mp_every",
        type=int,
        default=100,
        help="Run explicit full-KG MP update every K body steps (0 disables MP steps).",
    )
    p.add_argument(
        "--mp_inner_steps",
        type=int,
        default=1,
        help="Number of consecutive full-KG MP updates per trigger.",
    )
    p.add_argument("--mp_chunk_size", type=int, default=4096)
    p.add_argument("--mp_lr", type=float, default=1e-3)
    p.add_argument("--mp_wd", type=float, default=0.1)
    p.add_argument("--mp_warmup_steps", type=int, default=20)
    p.add_argument(
        "--mp_dtype",
        type=str,
        choices=list(VALID_MP_DTYPES),
        default="auto",
        help="Precision for MP transformer forward/VJP ('auto' -> bf16 on supported CUDA else fp32).",
    )
    p.add_argument(
        "--mp_include_eos",
        action="store_true",
        help="Include '</a>' position in MP messages (default False = literal PDF tail-entity MP).",
    )

    # Checkpointing, logging, and evaluation
    p.add_argument("--save_step", type=int, default=10000)
    p.add_argument("--save_step_dense", type=int, default=40000)
    p.add_argument("--save_step_dense_interval", type=int, default=2000)
    p.add_argument(
        "--keep_latest_state_only",
        dest="keep_latest_state_only",
        action="store_true",
        default=True,
        help="After saving checkpoint-<step>/mp_state.pt, delete mp_state.pt from older checkpoints (default True).",
    )
    p.add_argument(
        "--keep_all_states",
        dest="keep_latest_state_only",
        action="store_false",
        help="Retain mp_state.pt in every checkpoint directory.",
    )
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_cutoff", type=int, default=None, help="Optional cap on test.json probes for smoke tests.")
    p.add_argument("--skip_eval", action="store_true", help="Skip probe and valid-loss eval at checkpoints.")

    # Execution control
    p.add_argument("--no_cuda", action="store_true")
    p.add_argument("--no_fp16", action="store_true", help="Disable fp16 even on CUDA.")
    p.add_argument("--overwrite_output_dir", action="store_true")
    p.add_argument("--resume", action="store_true", help="Resume from newest checkpoint-* in output_dir.")
    p.add_argument("--resume_from", type=str, default=None, help="Explicit checkpoint directory to resume from.")
    p.add_argument("--dry_run", action="store_true", help="Validate setup and exit without training.")
    return p.parse_args(argv)


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    use_cuda = (not args.no_cuda) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    use_fp16 = bool(use_cuda and not args.no_fp16)
    mp_dtype_resolved = resolve_mp_dtype(args.mp_dtype, device=device)

    resume_ckpt: Optional[str] = None
    if args.resume_from:
        resume_ckpt = args.resume_from
    elif args.resume:
        hit = find_latest_mp_checkpoint(args.output_dir)
        if hit is not None:
            resume_ckpt, hit_step = hit
            print(f"[train_m4_mp] Found local checkpoint to resume: {resume_ckpt} (step {hit_step})")

    if (
        resume_ckpt is None
        and not args.dry_run
        and os.path.exists(args.output_dir)
        and os.listdir(args.output_dir)
        and not args.overwrite_output_dir
    ):
        raise ValueError(
            f"Output directory ({args.output_dir}) already exists and is not empty. "
            "Use --overwrite_output_dir or --resume."
        )

    vocab_json_path = os.path.join(args.data_dir, "vocab.json")
    test_json_path = os.path.join(args.data_dir, "test.json")
    valid_json_path = os.path.join(args.data_dir, "valid.json")

    # Initialize or load model & optimizers
    if resume_ckpt is not None:
        loaded = load_mp_checkpoint(
            ckpt_dir=resume_ckpt,
            device=device,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            mp_lr=args.mp_lr,
            mp_wd=args.mp_wd,
            mp_warmup_steps=args.mp_warmup_steps,
            use_fp16=use_fp16,
        )
        model = loaded["model"]
        tokenizer = loaded["tokenizer"]
        opt_body = loaded["opt_body"]
        sched_body = loaded["sched_body"]
        scaler = loaded["scaler"]
        entity_param = loaded["entity_param"]
        opt_entity = loaded["opt_entity"]
        sched_entity = loaded["sched_entity"]
        global_step = loaded["global_step"]
        mp_step = loaded["mp_step"]
        epoch = loaded["epoch"]
        step_in_epoch = loaded["step_in_epoch"]
        saved_rng_state = loaded["rng_state"]
        saved_args = loaded.get("saved_args") or {}
        cur_args = vars(args)
        for key in ("manual_seed", "train_batch_size", "mp_every", "mp_lr", "mp_warmup_steps", "mp_dtype"):
            if key in saved_args and saved_args[key] != cur_args.get(key):
                msg = (
                    f"Resume CLI arg mismatch for '--{key}': "
                    f"checkpoint has {saved_args[key]!r}, current run has {cur_args.get(key)!r}."
                )
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
                print(f"[train_m4_mp] WARNING: {msg}")
        graph, _ = load_kg_graph(
            args.data_dir,
            tokenizer=tokenizer,
            max_length=args.max_length,
            check_test_leakage=True,
        )
    else:
        model, tokenizer = init_m4_model_and_tokenizer(
            vocab_json_path=vocab_json_path,
            manual_seed=args.manual_seed,
            n_layer=args.n_layer,
            n_head=args.n_head,
        )
        model.to(device)
        graph, _ = load_kg_graph(
            args.data_dir,
            tokenizer=tokenizer,
            max_length=args.max_length,
            check_test_leakage=True,
        )
        opt_body, sched_body = build_body_optimizer_and_scheduler(
            model,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
        )
        scaler = _make_grad_scaler(enabled=use_fp16) if use_fp16 else None
        entity_param, opt_entity, sched_entity = build_entity_optimizer_and_scheduler(
            model,
            entity_start=graph.entity_start_id,
            entity_end=graph.entity_end_id,
            mp_lr=args.mp_lr,
            mp_wd=args.mp_wd,
            mp_warmup_steps=args.mp_warmup_steps,
        )
        global_step = 0
        mp_step = 0
        epoch = 0
        step_in_epoch = 0
        saved_rng_state = None

    # Load optional probe & valid sets
    test_items: Optional[List[Dict[str, str]]] = None
    if not args.skip_eval and os.path.isfile(test_json_path):
        with open(test_json_path, "r", encoding="utf-8") as f:
            test_items = json.load(f)
        if args.eval_cutoff is not None:
            test_items = test_items[: args.eval_cutoff]

    valid_tensors: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    if not args.skip_eval and os.path.isfile(valid_json_path):
        with open(valid_json_path, "r", encoding="utf-8") as f:
            valid_items = json.load(f)
        if args.eval_cutoff is not None:
            valid_items = valid_items[: args.eval_cutoff]
        if valid_items:
            valid_tensors = _encode_items_to_tensors(valid_items, tokenizer, max_length=args.max_length)

    total_params = sum(p.numel() for p in model.parameters())
    entity_params = graph.num_entities * int(model.transformer.wte.weight.shape[1])

    run_summary = {
        "device": str(device),
        "fp16": use_fp16,
        "mp_dtype_requested": args.mp_dtype,
        "mp_dtype_resolved": mp_dtype_resolved,
        "vocab_size_tokenizer": len(tokenizer),
        "vocab_size_padded": int(model.transformer.wte.weight.shape[0]),
        "total_params": int(total_params),
        "entity_params": int(entity_params),
        "tied_weights": model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr(),
        "resume_ckpt": resume_ckpt,
        "start_step": global_step,
        "args": vars(args),
        "graph": graph.summary_dict(),
    }

    if args.dry_run:
        print("[train_m4_mp] Dry run summary:")
        print(json.dumps(run_summary, indent=2))
        return run_summary

    os.makedirs(args.output_dir, exist_ok=True)
    _atomic_write_json(os.path.join(args.output_dir, "run_config.json"), run_summary)

    telemetry_path = os.path.join(args.output_dir, "mp_telemetry.jsonl")
    eval_history_path = os.path.join(args.output_dir, "eval_history.json")
    progress_csv_path = os.path.join(args.output_dir, "training_progress_scores.csv")

    eval_history: List[Dict[str, Any]] = []
    progress_rows: List[Dict[str, Any]] = []
    if resume_ckpt is not None:
        _clean_telemetry_jsonl(telemetry_path, max_global_step=global_step)
        if os.path.isfile(eval_history_path):
            with open(eval_history_path, "r", encoding="utf-8") as f:
                prev_hist = json.load(f)
            eval_history = [r for r in prev_hist if int(r.get("step", -1)) <= global_step]
        if os.path.isfile(progress_csv_path):
            with open(progress_csv_path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    try:
                        if int(float(row["global_step"])) <= global_step:
                            progress_rows.append(row)
                    except (KeyError, ValueError):
                        continue
    else:
        _clean_telemetry_jsonl(telemetry_path, max_global_step=None)

    if global_step >= args.max_steps:
        print(f"[train_m4_mp] Already at global_step={global_step} >= max_steps={args.max_steps}. Done.")
        return {"global_step": global_step, "mp_step": mp_step, "eval_history": eval_history}

    # Restore exact RNG state right before entering the training loop
    if saved_rng_state is not None:
        restore_rng_state(saved_rng_state)

    n_train = graph.num_edges
    batch_size = args.train_batch_size
    steps_per_epoch = (n_train + batch_size - 1) // batch_size

    perm = _epoch_permutation(n_train, args.manual_seed, epoch)
    running_loss = 0.0
    running_count = 0
    t_start = time.perf_counter()

    print(
        f"[train_m4_mp] Starting from step {global_step}/{args.max_steps} "
        f"(mp_step={mp_step}, epoch={epoch}, step_in_epoch={step_in_epoch}, "
        f"device={device}, body_fp16={use_fp16}, mp_dtype={mp_dtype_resolved}, mp_every={args.mp_every})"
    )

    while global_step < args.max_steps:
        if step_in_epoch >= steps_per_epoch:
            epoch += 1
            step_in_epoch = 0
            perm = _epoch_permutation(n_train, args.manual_seed, epoch)

        b_start = step_in_epoch * batch_size
        b_end = min(b_start + batch_size, n_train)
        batch_idx = perm[b_start:b_end]
        step_in_epoch += 1

        b_info = body_step(
            model=model,
            batch_input_ids=graph.input_ids[batch_idx],
            batch_lm_labels=graph.lm_labels[batch_idx],
            opt_body=opt_body,
            sched_body=sched_body,
            entity_start=graph.entity_start_id,
            entity_end=graph.entity_end_id,
            max_grad_norm=args.max_grad_norm,
            fp16=use_fp16,
            scaler=scaler,
        )
        global_step += 1
        running_loss += b_info["loss"]
        running_count += 1

        # Trigger explicit full-KG MP update(s) every mp_every body steps
        if args.mp_every > 0 and global_step % args.mp_every == 0:
            for inner_i in range(args.mp_inner_steps):
                mp_info = mp_entity_step(
                    model=model,
                    graph=graph,
                    entity_param=entity_param,
                    opt_entity=opt_entity,
                    sched_entity=sched_entity,
                    chunk_size=args.mp_chunk_size,
                    mp_dtype=mp_dtype_resolved,
                    include_eos=args.mp_include_eos,
                    max_grad_norm=args.max_grad_norm,
                    return_telemetry=True,
                )
                mp_step += 1
                record = {
                    "global_step": global_step,
                    "mp_step": mp_step,
                    "inner_step": inner_i,
                    "epoch": epoch,
                    "body_loss_recent": running_loss / max(1, running_count),
                    "body_lr": b_info["lr"],
                    "mp_lr": mp_info["mp_lr"],
                    "mp_grad_norm_before_clip": mp_info["grad_norm_before_clip"],
                    "entity_delta_frob_norm": mp_info["entity_delta_frob_norm"],
                    "entity_delta_mean_row_norm": mp_info["entity_delta_mean_row_norm"],
                    "telemetry": mp_info["telemetry"],
                }
                with open(telemetry_path, "a", encoding="utf-8") as tf:
                    tf.write(json.dumps(record, allow_nan=False) + "\n")
                    tf.flush()

                tel = mp_info["telemetry"]
                print(
                    f"[MP step {mp_step} @ body {global_step}] "
                    f"tail_loss={tel['loss']['tail_loss']:.4f} "
                    f"tail_acc={tel['loss']['tail_acc']:.4f} "
                    f"||M_in||={tel['norms']['M_in']['grad_frob_norm']:.4f} "
                    f"||M_out||={tel['norms']['M_out']['grad_frob_norm']:.4f} "
                    f"||M_glob||={tel['norms']['M_global']['grad_frob_norm']:.4f} "
                    f"dE={mp_info['entity_delta_frob_norm']:.4f} "
                    f"({tel['wall_sec']:.1f}s)"
                )

        if args.log_every > 0 and global_step % args.log_every == 0:
            avg_loss = running_loss / max(1, running_count)
            elapsed = time.perf_counter() - t_start
            print(
                f"[step {global_step}/{args.max_steps}] "
                f"loss={avg_loss:.4f} lr={b_info['lr']:.2e} "
                f"grad_norm={b_info['grad_norm']:.3f} elapsed={elapsed:.1f}s"
            )
            running_loss = 0.0
            running_count = 0

        if _should_save_step(
            global_step=global_step,
            max_steps=args.max_steps,
            save_step=args.save_step,
            save_step_dense=args.save_step_dense,
            save_step_dense_interval=args.save_step_dense_interval,
        ):
            # Capture RNG state BEFORE eval so resume matches uninterrupted training bit-for-bit
            rng_snapshot = capture_rng_state()
            ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{global_step}")
            save_mp_checkpoint(
                ckpt_dir=ckpt_dir,
                model=model,
                tokenizer=tokenizer,
                opt_body=opt_body,
                sched_body=sched_body,
                scaler=scaler,
                entity_param=entity_param,
                opt_entity=opt_entity,
                sched_entity=sched_entity,
                global_step=global_step,
                mp_step=mp_step,
                epoch=epoch,
                step_in_epoch=step_in_epoch,
                rng_state=rng_snapshot,
                graph=graph,
                args_dict=vars(args),
            )
            if args.keep_latest_state_only:
                _prune_older_mp_states(args.output_dir, keep_step=global_step)

            eval_loss = -1.0
            if valid_tensors is not None:
                eval_loss = evaluate_valid_loss(
                    model=model,
                    valid_input_ids=valid_tensors[0],
                    valid_lm_labels=valid_tensors[1],
                    eval_batch_size=args.eval_batch_size,
                    fp16=use_fp16,
                )

            probe_metrics: Dict[str, Any] = {}
            if test_items is not None:
                all_items, probe_metrics = evaluate_probes(
                    model=model,
                    tokenizer=tokenizer,
                    test_items=test_items,
                    eos_answer_token_id=graph.eos_answer_token_id,
                    max_length=args.max_length,
                    eval_batch_size=args.eval_batch_size,
                    fp16=use_fp16,
                )
                _atomic_write_json(os.path.join(ckpt_dir, "all_items.json"), all_items, indent=None)

            eval_entry = {
                "step": global_step,
                "mp_step": mp_step,
                "epoch": epoch,
                "eval_loss": eval_loss if eval_loss >= 0 else None,
                "train_loss_recent": b_info["loss"],
                **probe_metrics,
            }
            eval_history.append(eval_entry)
            _atomic_write_json(eval_history_path, eval_history)

            progress_rows.append(
                {
                    "global_step": global_step,
                    "epoch": epoch,
                    "eval_loss": eval_loss,
                    "train_loss": b_info["loss"],
                }
            )
            _write_progress_csv(progress_csv_path, progress_rows)

            print(
                f"[checkpoint-{global_step}] saved | eval_loss={eval_loss:.4f} | "
                f"id_atom={probe_metrics.get('id_atomic')} "
                f"ood_atom={probe_metrics.get('ood_atomic')} "
                f"trn_inf={probe_metrics.get('train_inferred')} "
                f"iid_tst={probe_metrics.get('test_inferred_iid')} "
                f"ood_tst={probe_metrics.get('test_inferred_ood')}"
            )

            # Restore RNG snapshot after eval so checkpointing cannot alter training trajectory
            restore_rng_state(rng_snapshot)

    return {
        "global_step": global_step,
        "mp_step": mp_step,
        "eval_history": eval_history,
        "output_dir": args.output_dir,
    }


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    main()
