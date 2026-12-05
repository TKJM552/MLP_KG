#!/usr/bin/env python3
"""M3 frozen-attention adapter for Wang et al. (2024) GPT-2 composition experiments.

Freezes the attention routing backbone and all non-task vocabulary rows:
  - All self-attention blocks (`transformer.h.{i}.attn.*` + causal mask buffers)
  - Positional embeddings (`transformer.wpe.weight`)
  - Pre-attention LayerNorms (`transformer.h.{i}.ln_1.*`)
  - Non-task rows of tied `wte` / `lm_head`: base GPT-2 vocab (`0..50256`),
    special tokens (`<mask>`, `<sep>`, `<a>`, `</a>`, `<q>`, `</q>`), and padding rows.

Reinitializes from scratch (exact GPT-2 initialization via deterministic CPU generator
seeded by `m3_init_seed`) and trains:
  - All MLP blocks (`transformer.h.{i}.mlp.c_fc.*`, `c_proj.*` with residual-scaled
    `std = 0.02 / sqrt(2 * n_layer)` on `c_proj.weight`)
  - Post-attention and final LayerNorms (`transformer.h.{i}.ln_2.*`, `transformer.ln_f.*`,
    reset to `weight=1.0, bias=0.0`)
  - Task token rows of tied `wte` / `lm_head`: all 2,000 entity tokens (`<e_0>..<e_1999>`)
    AND all 200 relation tokens (`<r_0>..<r_199>`), reinitialized via `normal(0, 0.02)`.

All frozen parameters have `requires_grad=False` and are strictly excluded from AdamW
parameter groups (and frozen `wte` rows are registered buffers), so decoupled weight decay
(`0.1`) CANNOT modify any frozen parameter or frozen vocabulary row.
"""

import hashlib
import json
import math
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

from rerun.m2_freeze import (
    _find_checkpoint_weight_sha256,
    _hash_tensor_into,
    _torch_load,
)


def find_task_token_ids(tokenizer) -> Tuple[List[int], List[int], int, int]:
    """Return sorted entity IDs, relation IDs, and their contiguous union [start, end).

    Dynamically inspects `tokenizer.get_vocab()` and asserts:
      - `<e_0>..<e_{Ne-1}>` have contiguous indices and contiguous token IDs.
      - `<r_0>..<r_{Nr-1}>` have contiguous indices and contiguous token IDs.
      - Entity + relation token IDs together form a single contiguous range `[start, end)`
        containing ONLY entity and relation tokens (no base vocab or special tokens).
    """
    vocab = tokenizer.get_vocab()
    ent_pat = re.compile(r"^<e_(\d+)>$")
    rel_pat = re.compile(r"^<r_(\d+)>$")

    entity_pairs: List[Tuple[int, int]] = []
    relation_pairs: List[Tuple[int, int]] = []

    for tok, tid in vocab.items():
        me = ent_pat.match(tok)
        if me:
            entity_pairs.append((int(me.group(1)), int(tid)))
            continue
        mr = rel_pat.match(tok)
        if mr:
            relation_pairs.append((int(mr.group(1)), int(tid)))

    if not entity_pairs:
        raise ValueError("No entity tokens matching '<e_i>' found in tokenizer vocabulary.")
    if not relation_pairs:
        raise ValueError("No relation tokens matching '<r_j>' found in tokenizer vocabulary.")

    entity_pairs.sort(key=lambda x: x[0])
    relation_pairs.sort(key=lambda x: x[0])

    if [idx for idx, _ in entity_pairs] != list(range(len(entity_pairs))):
        raise ValueError(f"Entity indices are not contiguous 0..{len(entity_pairs) - 1}.")
    if [idx for idx, _ in relation_pairs] != list(range(len(relation_pairs))):
        raise ValueError(f"Relation indices are not contiguous 0..{len(relation_pairs) - 1}.")

    entity_ids = [tid for _, tid in entity_pairs]
    relation_ids = [tid for _, tid in relation_pairs]

    if entity_ids != list(range(entity_ids[0], entity_ids[-1] + 1)):
        raise ValueError(
            f"Entity token IDs are not contiguous (min={min(entity_ids)}, max={max(entity_ids)})."
        )
    if relation_ids != list(range(relation_ids[0], relation_ids[-1] + 1)):
        raise ValueError(
            f"Relation token IDs are not contiguous (min={min(relation_ids)}, max={max(relation_ids)})."
        )

    combined = sorted(entity_ids + relation_ids)
    trainable_start = combined[0]
    trainable_end = combined[-1] + 1
    if combined != list(range(trainable_start, trainable_end)):
        raise ValueError(
            f"Combined entity+relation token IDs are not contiguous: "
            f"entities=[{entity_ids[0]}, {entity_ids[-1] + 1}), "
            f"relations=[{relation_ids[0]}, {relation_ids[-1] + 1})."
        )

    # Confirm no non-task token in the tokenizer occupies [trainable_start, trainable_end)
    task_id_set = set(combined)
    for tok, tid in vocab.items():
        if trainable_start <= int(tid) < trainable_end and int(tid) not in task_id_set:
            raise ValueError(f"Unexpected non-task token {tok!r} (id={tid}) inside trainable range.")

    return entity_ids, relation_ids, trainable_start, trainable_end


class SplitTiedSliceEmbedding(nn.Module):
    """Tied input embedding with only `[trainable_start, trainable_end)` trainable; all other rows frozen buffers."""

    def __init__(
        self,
        full_weight: torch.Tensor,
        trainable_start: int,
        trainable_end: int,
        trainable_init_weight: torch.Tensor,
    ):
        super().__init__()
        vocab_size, embed_dim = full_weight.shape
        num_trainable = trainable_end - trainable_start
        if trainable_init_weight.shape != (num_trainable, embed_dim):
            raise ValueError(
                f"Expected trainable_init_weight shape {(num_trainable, embed_dim)}, "
                f"got {tuple(trainable_init_weight.shape)}"
            )

        self.num_embeddings = vocab_size
        self.embedding_dim = embed_dim
        self.trainable_start = trainable_start
        self.trainable_end = trainable_end
        self.num_trainable = num_trainable

        self.trainable_weight = nn.Parameter(trainable_init_weight.detach().clone())

        prefix = full_weight[:trainable_start].detach().clone()
        suffix = full_weight[trainable_end:].detach().clone()
        frozen_full = full_weight.detach().clone()
        frozen_full[trainable_start:trainable_end].zero_()

        self.register_buffer("prefix_weight", prefix)
        self.register_buffer("suffix_weight", suffix)
        self.register_buffer("frozen_full_weight", frozen_full)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        is_trainable = (input_ids >= self.trainable_start) & (input_ids < self.trainable_end)
        frozen_emb = F.embedding(input_ids, self.frozen_full_weight)
        tr_idx = (input_ids - self.trainable_start).clamp(0, self.num_trainable - 1)
        tr_emb = F.embedding(tr_idx, self.trainable_weight)
        return torch.where(is_trainable.unsqueeze(-1), tr_emb, frozen_emb)

    @torch.no_grad()
    def materialize_full_weight(self) -> torch.Tensor:
        return torch.cat(
            [self.prefix_weight, self.trainable_weight.detach(), self.suffix_weight], dim=0
        )


class SplitTiedSliceLMHead(nn.Module):
    """Tied LM head sharing SplitTiedSliceEmbedding's trainable slice and frozen buffers."""

    def __init__(self, split_wte: SplitTiedSliceEmbedding):
        super().__init__()
        # Store in a 1-tuple to avoid registering a duplicate submodule/parameters.
        self._split_wte_ref = (split_wte,)
        self.in_features = split_wte.embedding_dim
        self.out_features = split_wte.num_embeddings

    @property
    def trainable_weight(self) -> nn.Parameter:
        return self._split_wte_ref[0].trainable_weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        wte = self._split_wte_ref[0]
        parts = []
        if wte.prefix_weight.shape[0] > 0:
            parts.append(F.linear(hidden_states, wte.prefix_weight))
        parts.append(F.linear(hidden_states, wte.trainable_weight))
        if wte.suffix_weight.shape[0] > 0:
            parts.append(F.linear(hidden_states, wte.suffix_weight))
        return torch.cat(parts, dim=-1)


def _is_m3_frozen_param_name(name: str) -> bool:
    if name == "transformer.wpe.weight":
        return True
    if re.match(r"^transformer\.h\.\d+\.ln_1\.(weight|bias)$", name):
        return True
    if re.match(r"^transformer\.h\.\d+\.attn\..+$", name):
        return True
    return False


def _is_m3_trainable_non_wte_param_name(name: str) -> bool:
    if re.match(r"^transformer\.h\.\d+\.mlp\..+$", name):
        return True
    if re.match(r"^transformer\.h\.\d+\.ln_2\.(weight|bias)$", name):
        return True
    if name in ("transformer.ln_f.weight", "transformer.ln_f.bias"):
        return True
    return False


def _is_m3_frozen_buffer_name(name: str) -> bool:
    return bool(re.match(r"^transformer\.h\.\d+\.attn\..+$", name))


def compute_m3_frozen_fingerprint_from_model(
    language_model: GPT2LMHeadModel,
    trainable_start: int,
    trainable_end: int,
    split_wte: Optional[SplitTiedSliceEmbedding] = None,
) -> str:
    """Deterministic SHA-256 over all M3 frozen params, attn buffers, and frozen wte prefix/suffix."""
    h = hashlib.sha256()
    frozen_items: List[Tuple[str, torch.Tensor]] = []

    for name, param in language_model.named_parameters():
        if _is_m3_frozen_param_name(name):
            frozen_items.append((f"param:{name}", param))

    for name, buf in language_model.named_buffers():
        if _is_m3_frozen_buffer_name(name):
            frozen_items.append((f"buffer:{name}", buf))

    if split_wte is not None:
        frozen_items.append(("buffer:wte.prefix_weight", split_wte.prefix_weight))
        frozen_items.append(("buffer:wte.suffix_weight", split_wte.suffix_weight))
    else:
        wte_w = language_model.transformer.wte.weight
        frozen_items.append(("buffer:wte.prefix_weight", wte_w[:trainable_start]))
        frozen_items.append(("buffer:wte.suffix_weight", wte_w[trainable_end:]))

    frozen_items.sort(key=lambda x: x[0])
    for name, tensor in frozen_items:
        _hash_tensor_into(h, name, tensor)
    return h.hexdigest()


def compute_m3_trainable_fingerprint(language_model: GPT2LMHeadModel) -> str:
    """Deterministic SHA-256 over all M3 trainable parameters."""
    h = hashlib.sha256()
    trainable_items: List[Tuple[str, torch.Tensor]] = [
        (name, param)
        for name, param in language_model.named_parameters()
        if param.requires_grad
    ]
    trainable_items.sort(key=lambda x: x[0])
    for name, tensor in trainable_items:
        _hash_tensor_into(h, name, tensor)
    return h.hexdigest()


class M3FreezeController:
    """Manages M3 frozen-attention provenance, m3_trainable.pt checkpoints, and verification."""

    def __init__(
        self,
        language_model: GPT2LMHeadModel,
        split_wte: SplitTiedSliceEmbedding,
        entity_token_ids: List[int],
        relation_token_ids: List[int],
        m3_init_seed: int,
        manual_seed: int,
        load_body: Optional[str],
        body_model_safetensors_sha256: Optional[str],
        initial_trainable_sha256: str,
    ):
        self.language_model = language_model
        self.split_wte = split_wte
        self.entity_token_ids = entity_token_ids
        self.relation_token_ids = relation_token_ids
        self.m3_init_seed = m3_init_seed
        self.manual_seed = manual_seed
        self.load_body = load_body
        self.body_model_safetensors_sha256 = body_model_safetensors_sha256
        self.initial_trainable_sha256 = initial_trainable_sha256
        self.frozen_tensors_sha256 = self.compute_frozen_fingerprint()

    def compute_frozen_fingerprint(self) -> str:
        return compute_m3_frozen_fingerprint_from_model(
            language_model=self.language_model,
            trainable_start=self.split_wte.trainable_start,
            trainable_end=self.split_wte.trainable_end,
            split_wte=self.split_wte,
        )

    def verify_frozen_unchanged(self) -> None:
        current = self.compute_frozen_fingerprint()
        if current != self.frozen_tensors_sha256:
            raise RuntimeError(
                f"M3 frozen-attention integrity violation! Expected {self.frozen_tensors_sha256}, "
                f"got {current}."
            )

    def _trainable_non_wte_params(self) -> Dict[str, nn.Parameter]:
        return {
            name: param
            for name, param in self.language_model.named_parameters()
            if param.requires_grad and name != "transformer.wte.trainable_weight"
        }

    def build_info_dict(self) -> Dict[str, Any]:
        trainable_named = [
            (n, p) for n, p in self.language_model.named_parameters() if p.requires_grad
        ]
        frozen_named = [
            (n, p) for n, p in self.language_model.named_parameters() if not p.requires_grad
        ]
        trainable_params = sum(p.numel() for _, p in trainable_named)
        frozen_params = (
            sum(p.numel() for _, p in frozen_named)
            + self.split_wte.prefix_weight.numel()
            + self.split_wte.suffix_weight.numel()
        )
        n_layer = int(self.language_model.config.n_layer)
        init_std = float(getattr(self.language_model.config, "initializer_range", 0.02))
        return {
            "mode": "m3_freeze_attn",
            "body_source": "pretrained_m4" if self.load_body else "random_init",
            "load_body": os.path.abspath(self.load_body) if self.load_body else None,
            "body_model_safetensors_sha256": self.body_model_safetensors_sha256,
            "manual_seed": self.manual_seed,
            "m3_init_seed": self.m3_init_seed,
            "init_std": init_std,
            "mlp_c_proj_init_std": init_std / math.sqrt(2 * n_layer),
            "n_layer": n_layer,
            "n_head": int(self.language_model.config.n_head),
            "embed_dim": self.split_wte.embedding_dim,
            "vocab_size_padded": self.split_wte.num_embeddings,
            "entity_count": len(self.entity_token_ids),
            "relation_count": len(self.relation_token_ids),
            "trainable_token_count": self.split_wte.num_trainable,
            "entity_token_id_range": [self.entity_token_ids[0], self.entity_token_ids[-1] + 1],
            "relation_token_id_range": [
                self.relation_token_ids[0],
                self.relation_token_ids[-1] + 1,
            ],
            "trainable_token_id_range": [
                self.split_wte.trainable_start,
                self.split_wte.trainable_end,
            ],
            "trainable_param_count": int(trainable_params),
            "frozen_param_count": int(frozen_params),
            "frozen_tensors_sha256": self.frozen_tensors_sha256,
            "initial_trainable_sha256": self.initial_trainable_sha256,
            "trainable_param_names": sorted(n for n, _ in trainable_named),
            "frozen_param_names": sorted(n for n, _ in frozen_named),
        }

    def write_info(self, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "m3_info.json")
        info = self.build_info_dict()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, sort_keys=True)
            f.write("\n")
        return path

    def verify_against_info(self, output_dir: str) -> None:
        info_path = os.path.join(output_dir, "m3_info.json")
        if not os.path.isfile(info_path):
            return
        with open(info_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        if prev.get("frozen_tensors_sha256") != self.frozen_tensors_sha256:
            raise RuntimeError(
                "Frozen attention fingerprint mismatch on M3 resume! "
                f"m3_info.json has {prev.get('frozen_tensors_sha256')}, "
                f"current model has {self.frozen_tensors_sha256}."
            )

    def save_trainable_checkpoint(
        self,
        ckpt_dir: str,
        global_step: int,
        optimizer=None,
        scheduler=None,
        scaler=None,
    ) -> str:
        os.makedirs(ckpt_dir, exist_ok=True)
        trainable_state_dict = {
            name: param.detach().cpu().clone()
            for name, param in sorted(self._trainable_non_wte_params().items())
        }
        payload = {
            "global_step": int(global_step),
            "trainable_state_dict": trainable_state_dict,
            "trainable_wte_weight": self.split_wte.trainable_weight.detach().cpu().clone(),
            "trainable_start": self.split_wte.trainable_start,
            "trainable_end": self.split_wte.trainable_end,
            "entity_token_ids": self.entity_token_ids,
            "relation_token_ids": self.relation_token_ids,
            "frozen_tensors_sha256": self.frozen_tensors_sha256,
            "m3_init_seed": self.m3_init_seed,
            "initial_trainable_sha256": self.initial_trainable_sha256,
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        }
        out_path = os.path.join(ckpt_dir, "m3_trainable.pt")
        tmp_path = out_path + ".tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, out_path)
        return out_path

    def load_trainable_checkpoint(
        self,
        ckpt_dir: str,
        optimizer=None,
        scheduler=None,
        scaler=None,
    ) -> int:
        ckpt_path = os.path.join(ckpt_dir, "m3_trainable.pt")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"M3 trainable checkpoint not found: {ckpt_path}")
        payload = _torch_load(ckpt_path, map_location="cpu")

        if payload.get("frozen_tensors_sha256") != self.frozen_tensors_sha256:
            raise RuntimeError(
                "Frozen attention fingerprint mismatch when loading m3_trainable.pt! "
                f"m3_trainable.pt={payload.get('frozen_tensors_sha256')}, "
                f"current={self.frozen_tensors_sha256}"
            )

        if (
            int(payload["trainable_start"]) != self.split_wte.trainable_start
            or int(payload["trainable_end"]) != self.split_wte.trainable_end
        ):
            raise ValueError(
                f"Trainable token range mismatch in m3_trainable.pt: "
                f"got [{payload['trainable_start']}, {payload['trainable_end']}), "
                f"expected [{self.split_wte.trainable_start}, {self.split_wte.trainable_end})."
            )

        loaded_wte = payload["trainable_wte_weight"]
        if loaded_wte.shape != self.split_wte.trainable_weight.shape:
            raise ValueError(
                f"Shape mismatch for trainable_wte_weight: expected "
                f"{tuple(self.split_wte.trainable_weight.shape)}, got {tuple(loaded_wte.shape)}"
            )

        loaded_state: Dict[str, torch.Tensor] = payload["trainable_state_dict"]
        current_params = self._trainable_non_wte_params()
        if set(loaded_state.keys()) != set(current_params.keys()):
            missing = sorted(set(current_params.keys()) - set(loaded_state.keys()))
            extra = sorted(set(loaded_state.keys()) - set(current_params.keys()))
            raise ValueError(
                f"Trainable state_dict key mismatch in m3_trainable.pt: "
                f"missing={missing}, extra={extra}"
            )

        with torch.no_grad():
            self.split_wte.trainable_weight.copy_(
                loaded_wte.to(
                    device=self.split_wte.trainable_weight.device,
                    dtype=self.split_wte.trainable_weight.dtype,
                )
            )
            for name, param in current_params.items():
                src = loaded_state[name]
                if src.shape != param.shape:
                    raise ValueError(
                        f"Shape mismatch for {name}: expected {tuple(param.shape)}, got {tuple(src.shape)}"
                    )
                param.copy_(src.to(device=param.device, dtype=param.dtype))

        if optimizer is not None and payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None and payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if scaler is not None and payload.get("scaler_state_dict") is not None:
            scaler.load_state_dict(payload["scaler_state_dict"])

        return int(payload["global_step"])


def apply_m3_freeze(
    language_model: GPT2LMHeadModel,
    tokenizer,
    m3_init_seed: int = 0,
    manual_seed: int = 42,
    load_body: Optional[str] = None,
) -> M3FreezeController:
    """Freeze attention + wpe + ln_1 + non-task wte rows; GPT-2 reinit MLPs + ln_2 + ln_f + task rows."""
    wte = language_model.transformer.wte
    lm_head = language_model.lm_head
    if not isinstance(wte, nn.Embedding) or not isinstance(lm_head, nn.Linear):
        raise TypeError("Expected standard GPT2 nn.Embedding and nn.Linear before M3 freeze.")
    if wte.weight.data_ptr() != lm_head.weight.data_ptr():
        raise RuntimeError("Source GPT2LMHeadModel does not have tied wte and lm_head weights!")

    entity_ids, relation_ids, trainable_start, trainable_end = find_task_token_ids(tokenizer)
    full_weight = wte.weight.detach().clone()
    num_trainable_tokens = trainable_end - trainable_start
    embed_dim = full_weight.shape[1]

    n_layer = int(language_model.config.n_layer)
    init_std = float(getattr(language_model.config, "initializer_range", 0.02))
    resid_std = init_std / math.sqrt(2 * n_layer)

    # First freeze everything; then selectively unfreeze & reinitialize M3 trainable params.
    for param in language_model.parameters():
        param.requires_grad = False

    # Deterministic CPU generator so R1/R2/R3 start from bit-identical MLPs, LNs, and task rows
    # regardless of body source or CPU vs CUDA device.
    gen = torch.Generator(device="cpu")
    gen.manual_seed(m3_init_seed)

    # 1. Reinitialize all MLP blocks & post-attention LayerNorms in canonical layer order.
    with torch.no_grad():
        for layer_idx in range(n_layer):
            block = language_model.transformer.h[layer_idx]

            # ln_2: reset to weight=1.0, bias=0.0
            block.ln_2.weight.fill_(1.0)
            block.ln_2.bias.zero_()
            block.ln_2.weight.requires_grad = True
            block.ln_2.bias.requires_grad = True

            # mlp.c_fc: normal(0, 0.02) weight, zero bias
            fc_w = torch.empty(block.mlp.c_fc.weight.shape, dtype=block.mlp.c_fc.weight.dtype)
            fc_w.normal_(mean=0.0, std=init_std, generator=gen)
            block.mlp.c_fc.weight.copy_(fc_w.to(device=block.mlp.c_fc.weight.device))
            block.mlp.c_fc.bias.zero_()
            block.mlp.c_fc.weight.requires_grad = True
            block.mlp.c_fc.bias.requires_grad = True

            # mlp.c_proj: residual-scaled normal(0, 0.02 / sqrt(2 * n_layer)) weight, zero bias
            proj_w = torch.empty(
                block.mlp.c_proj.weight.shape, dtype=block.mlp.c_proj.weight.dtype
            )
            proj_w.normal_(mean=0.0, std=resid_std, generator=gen)
            block.mlp.c_proj.weight.copy_(proj_w.to(device=block.mlp.c_proj.weight.device))
            block.mlp.c_proj.bias.zero_()
            block.mlp.c_proj.weight.requires_grad = True
            block.mlp.c_proj.bias.requires_grad = True

        # 2. Final LayerNorm ln_f: reset to weight=1.0, bias=0.0
        language_model.transformer.ln_f.weight.fill_(1.0)
        language_model.transformer.ln_f.bias.zero_()
        language_model.transformer.ln_f.weight.requires_grad = True
        language_model.transformer.ln_f.bias.requires_grad = True

    # 3. Reinitialize task token rows (entities + relations) with normal(0, 0.02)
    init_task_rows = torch.empty(num_trainable_tokens, embed_dim, dtype=full_weight.dtype)
    init_task_rows.normal_(mean=0.0, std=init_std, generator=gen)

    split_wte = SplitTiedSliceEmbedding(
        full_weight=full_weight,
        trainable_start=trainable_start,
        trainable_end=trainable_end,
        trainable_init_weight=init_task_rows.to(device=full_weight.device),
    )
    split_lm_head = SplitTiedSliceLMHead(split_wte)

    language_model.transformer.wte = split_wte
    language_model.lm_head = split_lm_head

    # Exhaustive sanity checks on every single parameter in the model
    for name, param in language_model.named_parameters():
        if name == "transformer.wte.trainable_weight":
            if not param.requires_grad:
                raise RuntimeError("transformer.wte.trainable_weight must have requires_grad=True!")
        elif _is_m3_trainable_non_wte_param_name(name):
            if not param.requires_grad:
                raise RuntimeError(f"Expected M3 trainable parameter {name} to have requires_grad=True!")
        elif _is_m3_frozen_param_name(name):
            if param.requires_grad:
                raise RuntimeError(f"Expected M3 frozen parameter {name} to have requires_grad=False!")
        else:
            raise RuntimeError(f"Unclassified GPT-2 parameter in M3 freeze: {name}")

    initial_trainable_sha256 = compute_m3_trainable_fingerprint(language_model)
    body_sha = _find_checkpoint_weight_sha256(load_body)

    return M3FreezeController(
        language_model=language_model,
        split_wte=split_wte,
        entity_token_ids=entity_ids,
        relation_token_ids=relation_ids,
        m3_init_seed=m3_init_seed,
        manual_seed=manual_seed,
        load_body=load_body,
        body_model_safetensors_sha256=body_sha,
        initial_trainable_sha256=initial_trainable_sha256,
    )


def reconstruct_gpt2_from_m3(
    m3_pt_path: str,
    body_ckpt: Optional[str] = None,
    vocab_json: Optional[str] = None,
    n_layer: int = 8,
    n_head: Optional[int] = None,
    manual_seed: int = 42,
    base_model_name: str = "gpt2",
    device: str = "cpu",
    verify_frozen: bool = True,
) -> Tuple[GPT2LMHeadModel, GPT2Tokenizer]:
    """Reconstruct a standard tied GPT2LMHeadModel from an M3 `m3_trainable.pt` checkpoint."""
    payload = _torch_load(m3_pt_path, map_location="cpu")

    if body_ckpt:
        model = GPT2LMHeadModel.from_pretrained(body_ckpt)
        tokenizer = GPT2Tokenizer.from_pretrained(body_ckpt)
    else:
        if vocab_json is None:
            raise ValueError(
                "vocab_json is required when reconstructing a random-attention (R3) M3 model."
            )
        random.seed(manual_seed)
        np.random.seed(manual_seed)
        torch.manual_seed(manual_seed)
        config = GPT2Config.from_pretrained(base_model_name)
        tokenizer = GPT2Tokenizer.from_pretrained(base_model_name)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        with open(vocab_json, "r", encoding="utf-8") as f:
            new_tokens = json.load(f)
        tokenizer.add_tokens(new_tokens)
        config.vocab_size = len(tokenizer)
        config.n_layer = n_layer
        if n_head is not None:
            config.n_head = n_head
        model = GPT2LMHeadModel(config)
        model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=8)
        model.config.vocab_size = model.get_input_embeddings().weight.shape[0]

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = model.config.eos_token_id

    trainable_start = int(payload["trainable_start"])
    trainable_end = int(payload["trainable_end"])

    if verify_frozen and payload.get("frozen_tensors_sha256"):
        actual_fp = compute_m3_frozen_fingerprint_from_model(
            language_model=model,
            trainable_start=trainable_start,
            trainable_end=trainable_end,
            split_wte=None,
        )
        if actual_fp != payload["frozen_tensors_sha256"]:
            raise RuntimeError(
                "Frozen attention fingerprint mismatch during reconstruct_gpt2_from_m3! "
                f"Checkpoint expects {payload['frozen_tensors_sha256']}, "
                f"base body has {actual_fp}. Check --m3_body / --manual_seed / --n_layer."
            )

    trainable_wte_weight = payload["trainable_wte_weight"]
    trainable_state_dict: Dict[str, torch.Tensor] = payload["trainable_state_dict"]
    named_params = dict(model.named_parameters())

    with torch.no_grad():
        model.transformer.wte.weight[trainable_start:trainable_end].copy_(
            trainable_wte_weight.to(dtype=model.transformer.wte.weight.dtype)
        )
        for name, tensor in trainable_state_dict.items():
            if name not in named_params:
                raise KeyError(f"Parameter {name!r} from m3_trainable.pt not found in GPT2LMHeadModel.")
            named_params[name].copy_(tensor.to(dtype=named_params[name].dtype))

    # Confirm weight tying is preserved
    assert model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr()

    model.to(device)
    model.eval()
    return model, tokenizer
