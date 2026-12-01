#!/usr/bin/env python3
"""M2 frozen-body adapter for Wang et al. (2024) GPT-2 composition experiments.

Splits the tied embedding / LM-head matrix into:
  - Frozen `prefix_weight` buffer (base GPT-2 tokens 0..entity_start-1)
  - Trainable `entity_weight` nn.Parameter (2,000 entity tokens <e_0>..<e_{N-1}>)
  - Frozen `suffix_weight` buffer (relations, special tokens, and padding rows)

All transformer body parameters are frozen (`requires_grad=False`) and excluded
from optimizer parameter groups so AdamW decoupled weight decay CANNOT modify
any frozen transformer weight or any frozen embedding row (including relations,
special tokens, base vocab, and padding rows).
"""

import hashlib
import inspect
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer


def _torch_load(path: str, map_location: str = "cpu") -> Any:
    sig = inspect.signature(torch.load)
    if "weights_only" in sig.parameters:
        return torch.load(path, map_location=map_location, weights_only=False)
    return torch.load(path, map_location=map_location)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_tensor_into(hasher: "hashlib._Hash", name: str, tensor: torch.Tensor) -> None:
    arr = tensor.detach().cpu().contiguous().numpy()
    hasher.update(name.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(str(tuple(arr.shape)).encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(str(arr.dtype).encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(arr.tobytes())


def sha256_tensor(name: str, tensor: torch.Tensor) -> str:
    h = hashlib.sha256()
    _hash_tensor_into(h, name, tensor)
    return h.hexdigest()


def find_entity_token_ids(tokenizer) -> Tuple[List[int], int, int]:
    """Return sorted entity token IDs (<e_0>, <e_1>, ...) and contiguous [start, end)."""
    added_vocab = tokenizer.get_vocab()
    entity_pairs: List[Tuple[int, int]] = []
    pattern = re.compile(r"^<e_(\d+)>$")
    for tok, tid in added_vocab.items():
        m = pattern.match(tok)
        if m:
            entity_pairs.append((int(m.group(1)), int(tid)))
    if not entity_pairs:
        raise ValueError("No entity tokens matching '<e_i>' found in tokenizer vocabulary.")
    entity_pairs.sort(key=lambda x: x[0])
    indices = [idx for idx, _ in entity_pairs]
    expected_indices = list(range(len(entity_pairs)))
    if indices != expected_indices:
        raise ValueError(
            f"Entity indices are not contiguous 0..{len(entity_pairs)-1}: first mismatch."
        )
    token_ids = [tid for _, tid in entity_pairs]
    start = token_ids[0]
    end = token_ids[-1] + 1
    if token_ids != list(range(start, end)):
        raise ValueError(
            f"Entity token IDs are not contiguous in tokenizer vocab (min={min(token_ids)}, max={max(token_ids)})."
        )
    return token_ids, start, end


class SplitTiedEmbedding(nn.Module):
    """Tied input embedding with only entity rows trainable and all other rows frozen buffers."""

    def __init__(
        self,
        full_weight: torch.Tensor,
        entity_start: int,
        entity_end: int,
        entity_init_weight: torch.Tensor,
    ):
        super().__init__()
        vocab_size, embed_dim = full_weight.shape
        num_entities = entity_end - entity_start
        if entity_init_weight.shape != (num_entities, embed_dim):
            raise ValueError(
                f"Expected entity_init_weight shape {(num_entities, embed_dim)}, "
                f"got {tuple(entity_init_weight.shape)}"
            )

        self.num_embeddings = vocab_size
        self.embedding_dim = embed_dim
        self.entity_start = entity_start
        self.entity_end = entity_end
        self.num_entities = num_entities

        self.entity_weight = nn.Parameter(entity_init_weight.detach().clone())

        prefix = full_weight[:entity_start].detach().clone()
        suffix = full_weight[entity_end:].detach().clone()
        frozen_full = full_weight.detach().clone()
        frozen_full[entity_start:entity_end].zero_()

        self.register_buffer("prefix_weight", prefix)
        self.register_buffer("suffix_weight", suffix)
        self.register_buffer("frozen_full_weight", frozen_full)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        is_entity = (input_ids >= self.entity_start) & (input_ids < self.entity_end)
        frozen_emb = F.embedding(input_ids, self.frozen_full_weight)
        ent_idx = (input_ids - self.entity_start).clamp(0, self.num_entities - 1)
        ent_emb = F.embedding(ent_idx, self.entity_weight)
        return torch.where(is_entity.unsqueeze(-1), ent_emb, frozen_emb)

    @torch.no_grad()
    def materialize_full_weight(self) -> torch.Tensor:
        return torch.cat(
            [self.prefix_weight, self.entity_weight.detach(), self.suffix_weight], dim=0
        )


class SplitTiedLMHead(nn.Module):
    """Tied LM head sharing SplitTiedEmbedding's trainable entity rows and frozen buffers."""

    def __init__(self, split_wte: SplitTiedEmbedding):
        super().__init__()
        # Store in a 1-tuple to avoid registering a duplicate submodule/parameters.
        self._split_wte_ref = (split_wte,)
        self.in_features = split_wte.embedding_dim
        self.out_features = split_wte.num_embeddings

    @property
    def entity_weight(self) -> nn.Parameter:
        return self._split_wte_ref[0].entity_weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        wte = self._split_wte_ref[0]
        parts = []
        if wte.prefix_weight.shape[0] > 0:
            parts.append(F.linear(hidden_states, wte.prefix_weight))
        parts.append(F.linear(hidden_states, wte.entity_weight))
        if wte.suffix_weight.shape[0] > 0:
            parts.append(F.linear(hidden_states, wte.suffix_weight))
        return torch.cat(parts, dim=-1)


class M2FreezeController:
    """Manages M2 frozen-body provenance, lightweight rows.pt checkpoints, and verification."""

    def __init__(
        self,
        language_model: GPT2LMHeadModel,
        split_wte: SplitTiedEmbedding,
        entity_token_ids: List[int],
        rows_seed: int,
        manual_seed: int,
        load_body: Optional[str],
        body_checkpoint_sha256: Optional[str],
        initial_entity_rows_sha256: str,
    ):
        self.language_model = language_model
        self.split_wte = split_wte
        self.entity_token_ids = entity_token_ids
        self.rows_seed = rows_seed
        self.manual_seed = manual_seed
        self.load_body = load_body
        self.body_checkpoint_sha256 = body_checkpoint_sha256
        self.initial_entity_rows_sha256 = initial_entity_rows_sha256
        self.frozen_tensors_sha256 = self.compute_frozen_fingerprint()

    def compute_frozen_fingerprint(self) -> str:
        """Deterministic SHA-256 across all frozen body params and frozen embedding rows."""
        h = hashlib.sha256()
        frozen_items: List[Tuple[str, torch.Tensor]] = []
        for name, param in self.language_model.named_parameters():
            if not param.requires_grad:
                frozen_items.append((f"param:{name}", param))
        frozen_items.append(("buffer:wte.prefix_weight", self.split_wte.prefix_weight))
        frozen_items.append(("buffer:wte.suffix_weight", self.split_wte.suffix_weight))
        frozen_items.sort(key=lambda x: x[0])
        for name, tensor in frozen_items:
            _hash_tensor_into(h, name, tensor)
        return h.hexdigest()

    def verify_frozen_unchanged(self) -> None:
        current = self.compute_frozen_fingerprint()
        if current != self.frozen_tensors_sha256:
            raise RuntimeError(
                f"M2 frozen-body integrity violation! Expected {self.frozen_tensors_sha256}, "
                f"got {current}."
            )

    def build_info_dict(self) -> Dict[str, Any]:
        trainable_params = sum(
            p.numel() for p in self.language_model.parameters() if p.requires_grad
        )
        frozen_params = (
            sum(p.numel() for p in self.language_model.parameters() if not p.requires_grad)
            + self.split_wte.prefix_weight.numel()
            + self.split_wte.suffix_weight.numel()
        )
        return {
            "mode": "m2_frozen_body",
            "body_source": "pretrained_m4" if self.load_body else "random_init",
            "load_body": os.path.abspath(self.load_body) if self.load_body else None,
            "body_checkpoint_sha256": self.body_checkpoint_sha256,
            "manual_seed": self.manual_seed,
            "rows_seed": self.rows_seed,
            "rows_init_std": 0.02,
            "entity_count": self.split_wte.num_entities,
            "entity_token_id_range": [self.split_wte.entity_start, self.split_wte.entity_end],
            "vocab_size_padded": self.split_wte.num_embeddings,
            "embed_dim": self.split_wte.embedding_dim,
            "trainable_param_count": int(trainable_params),
            "frozen_param_count": int(frozen_params),
            "frozen_tensors_sha256": self.frozen_tensors_sha256,
            "initial_entity_rows_sha256": self.initial_entity_rows_sha256,
        }

    def write_info(self, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "m2_info.json")
        info = self.build_info_dict()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, sort_keys=True)
            f.write("\n")
        return path

    def verify_against_info(self, output_dir: str) -> None:
        info_path = os.path.join(output_dir, "m2_info.json")
        if not os.path.isfile(info_path):
            return
        with open(info_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        if prev.get("frozen_tensors_sha256") != self.frozen_tensors_sha256:
            raise RuntimeError(
                "Frozen body fingerprint mismatch on M2 resume! "
                f"m2_info.json has {prev.get('frozen_tensors_sha256')}, "
                f"current model has {self.frozen_tensors_sha256}."
            )

    def save_rows_checkpoint(
        self,
        ckpt_dir: str,
        global_step: int,
        optimizer=None,
        scheduler=None,
        scaler=None,
    ) -> str:
        os.makedirs(ckpt_dir, exist_ok=True)
        payload = {
            "global_step": int(global_step),
            "entity_weight": self.split_wte.entity_weight.detach().cpu().clone(),
            "entity_token_ids": self.entity_token_ids,
            "entity_start": self.split_wte.entity_start,
            "entity_end": self.split_wte.entity_end,
            "frozen_tensors_sha256": self.frozen_tensors_sha256,
            "rows_seed": self.rows_seed,
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        }
        out_path = os.path.join(ckpt_dir, "rows.pt")
        tmp_path = out_path + ".tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, out_path)
        return out_path

    def load_rows_checkpoint(
        self,
        ckpt_dir: str,
        optimizer=None,
        scheduler=None,
        scaler=None,
    ) -> int:
        rows_path = os.path.join(ckpt_dir, "rows.pt")
        if not os.path.isfile(rows_path):
            raise FileNotFoundError(f"M2 rows checkpoint not found: {rows_path}")
        payload = _torch_load(rows_path, map_location="cpu")
        if payload.get("frozen_tensors_sha256") != self.frozen_tensors_sha256:
            raise RuntimeError(
                "Frozen body fingerprint mismatch when loading rows.pt! "
                f"rows.pt={payload.get('frozen_tensors_sha256')}, "
                f"current={self.frozen_tensors_sha256}"
            )
        loaded_rows = payload["entity_weight"]
        if loaded_rows.shape != self.split_wte.entity_weight.shape:
            raise ValueError(
                f"Shape mismatch in rows.pt: expected {tuple(self.split_wte.entity_weight.shape)}, "
                f"got {tuple(loaded_rows.shape)}"
            )
        with torch.no_grad():
            self.split_wte.entity_weight.copy_(
                loaded_rows.to(
                    device=self.split_wte.entity_weight.device,
                    dtype=self.split_wte.entity_weight.dtype,
                )
            )
        if optimizer is not None and payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None and payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if scaler is not None and payload.get("scaler_state_dict") is not None:
            scaler.load_state_dict(payload["scaler_state_dict"])
        return int(payload["global_step"])


def _find_checkpoint_weight_sha256(ckpt_dir: Optional[str]) -> Optional[str]:
    if not ckpt_dir:
        return None
    for candidate in ("model.safetensors", "pytorch_model.bin"):
        p = os.path.join(ckpt_dir, candidate)
        if os.path.isfile(p):
            return sha256_file(p)
    return None


def apply_m2_freeze(
    language_model: GPT2LMHeadModel,
    tokenizer,
    rows_seed: int = 0,
    manual_seed: int = 42,
    load_body: Optional[str] = None,
    init_std: float = 0.02,
) -> M2FreezeController:
    """Freeze entire GPT-2 body + non-entity vocab rows; reinit 2,000 entity rows."""
    wte = language_model.transformer.wte
    lm_head = language_model.lm_head
    if not isinstance(wte, nn.Embedding) or not isinstance(lm_head, nn.Linear):
        raise TypeError("Expected standard GPT2 nn.Embedding and nn.Linear before M2 freeze.")
    if wte.weight.data_ptr() != lm_head.weight.data_ptr():
        raise RuntimeError("Source GPT2LMHeadModel does not have tied wte and lm_head weights!")

    entity_token_ids, entity_start, entity_end = find_entity_token_ids(tokenizer)
    full_weight = wte.weight.detach().clone()
    num_entities = entity_end - entity_start
    embed_dim = full_weight.shape[1]

    # Freeze all existing parameters in the transformer body.
    for param in language_model.parameters():
        param.requires_grad = False

    # Reinitialize the 2,000 entity rows identically across R1/R2/R3 via explicit CPU Generator.
    gen = torch.Generator(device="cpu")
    gen.manual_seed(rows_seed)
    init_rows = torch.empty(num_entities, embed_dim, dtype=full_weight.dtype)
    init_rows.normal_(mean=0.0, std=init_std, generator=gen)
    init_rows_sha = sha256_tensor("initial_entity_rows", init_rows)

    split_wte = SplitTiedEmbedding(
        full_weight=full_weight,
        entity_start=entity_start,
        entity_end=entity_end,
        entity_init_weight=init_rows.to(device=full_weight.device),
    )
    split_lm_head = SplitTiedLMHead(split_wte)

    language_model.transformer.wte = split_wte
    language_model.lm_head = split_lm_head

    # Sanity assertions
    trainable = [n for n, p in language_model.named_parameters() if p.requires_grad]
    if trainable != ["transformer.wte.entity_weight"]:
        raise RuntimeError(f"Unexpected trainable parameters after M2 freeze: {trainable}")

    body_sha = _find_checkpoint_weight_sha256(load_body)
    return M2FreezeController(
        language_model=language_model,
        split_wte=split_wte,
        entity_token_ids=entity_token_ids,
        rows_seed=rows_seed,
        manual_seed=manual_seed,
        load_body=load_body,
        body_checkpoint_sha256=body_sha,
        initial_entity_rows_sha256=init_rows_sha,
    )


def reconstruct_gpt2_from_m2(
    rows_pt_path: str,
    body_ckpt: Optional[str] = None,
    vocab_json: Optional[str] = None,
    n_layer: int = 8,
    n_head: Optional[int] = None,
    manual_seed: int = 42,
    base_model_name: str = "gpt2",
    device: str = "cpu",
) -> Tuple[GPT2LMHeadModel, GPT2Tokenizer]:
    """Reconstruct a standard tied GPT2LMHeadModel from an M2 rows.pt checkpoint."""
    payload = _torch_load(rows_pt_path, map_location="cpu")

    if body_ckpt:
        model = GPT2LMHeadModel.from_pretrained(body_ckpt)
        tokenizer = GPT2Tokenizer.from_pretrained(body_ckpt)
    else:
        if vocab_json is None:
            raise ValueError("vocab_json is required when reconstructing a random-body (R3) M2 model.")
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

    entity_start = int(payload["entity_start"])
    entity_end = int(payload["entity_end"])
    entity_weight = payload["entity_weight"]

    with torch.no_grad():
        model.transformer.wte.weight[entity_start:entity_end].copy_(
            entity_weight.to(dtype=model.transformer.wte.weight.dtype)
        )
    # Confirm tying is preserved
    assert model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr()

    model.to(device)
    model.eval()
    return model, tokenizer
