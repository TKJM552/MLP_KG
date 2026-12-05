#!/usr/bin/env python3
"""M3-inv (literal mirror of M3): freeze MLPs + ln_2 + ln_f + tied wte/lm_head; train attention + ln_1 + wpe.

Freezes the factual memory & vocabulary modules (78,085,632 params for 8-layer GPT-2):
  - All MLP blocks (`transformer.h.{i}.mlp.*`)
  - Post-attention and final LayerNorms (`transformer.h.{i}.ln_2.*`, `transformer.ln_f.*`)
  - Full tied token embedding / LM-head matrix (`transformer.wte.weight` / `lm_head.weight`,
    preserving exact weight tying `lm_head.weight is transformer.wte.weight`).

Reinitializes from scratch (exact GPT-2 initialization via deterministic CPU generator
seeded by `m3_init_seed`) and trains (19,697,664 params for 8-layer GPT-2):
  - All self-attention blocks (`transformer.h.{i}.attn.c_attn.*` with `std = 0.02`,
    `c_proj.*` with residual-scaled `std = 0.02 / sqrt(2 * n_layer)`, zero biases;
    causal `bias` / `masked_bias` buffers preserved intact)
  - Pre-attention LayerNorms (`transformer.h.{i}.ln_1.*`, reset to `weight=1.0, bias=0.0`)
  - Positional embeddings (`transformer.wpe.weight`, `normal(0, 0.02)`).

All frozen parameters have `requires_grad=False` and are strictly excluded from AdamW
parameter groups so decoupled weight decay (`0.1`) CANNOT modify any frozen parameter.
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
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

from rerun.m2_freeze import (
    _find_checkpoint_weight_sha256,
    _hash_tensor_into,
    _torch_load,
)


def _is_m3_inv_frozen_param_name(name: str) -> bool:
    if name == "transformer.wte.weight":
        return True
    if re.match(r"^transformer\.h\.\d+\.mlp\..+$", name):
        return True
    if re.match(r"^transformer\.h\.\d+\.ln_2\.(weight|bias)$", name):
        return True
    if name in ("transformer.ln_f.weight", "transformer.ln_f.bias"):
        return True
    return False


def _is_m3_inv_trainable_param_name(name: str) -> bool:
    if name == "transformer.wpe.weight":
        return True
    if re.match(r"^transformer\.h\.\d+\.ln_1\.(weight|bias)$", name):
        return True
    if re.match(r"^transformer\.h\.\d+\.attn\..+$", name):
        return True
    return False


def _is_m3_inv_frozen_buffer_name(name: str) -> bool:
    return bool(re.match(r"^transformer\.h\.\d+\.attn\..+$", name))


def compute_m3_inv_frozen_fingerprint_from_model(language_model: GPT2LMHeadModel) -> str:
    """Deterministic SHA-256 over all M3-inv frozen params (wte, mlp.*, ln_2.*, ln_f.*) and attn causal buffers."""
    h = hashlib.sha256()
    frozen_items: List[Tuple[str, torch.Tensor]] = []

    for name, param in language_model.named_parameters():
        if _is_m3_inv_frozen_param_name(name):
            frozen_items.append((f"param:{name}", param))

    for name, buf in language_model.named_buffers():
        if _is_m3_inv_frozen_buffer_name(name):
            frozen_items.append((f"buffer:{name}", buf))

    frozen_items.sort(key=lambda x: x[0])
    for name, tensor in frozen_items:
        _hash_tensor_into(h, name, tensor)
    return h.hexdigest()


def compute_m3_inv_trainable_fingerprint(language_model: GPT2LMHeadModel) -> str:
    """Deterministic SHA-256 over all M3-inv trainable parameters (wpe, ln_1.*, attn.*)."""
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


class M3InvFreezeController:
    """Manages M3-inv frozen-MLP/embedding provenance, m3_inv_trainable.pt checkpoints, and verification."""

    def __init__(
        self,
        language_model: GPT2LMHeadModel,
        m3_init_seed: int,
        manual_seed: int,
        load_body: Optional[str],
        body_model_safetensors_sha256: Optional[str],
        initial_trainable_sha256: str,
    ):
        self.language_model = language_model
        self.m3_init_seed = m3_init_seed
        self.manual_seed = manual_seed
        self.load_body = load_body
        self.body_model_safetensors_sha256 = body_model_safetensors_sha256
        self.initial_trainable_sha256 = initial_trainable_sha256
        self.frozen_tensors_sha256 = self.compute_frozen_fingerprint()

    def compute_frozen_fingerprint(self) -> str:
        return compute_m3_inv_frozen_fingerprint_from_model(self.language_model)

    def verify_frozen_unchanged(self) -> None:
        if (
            self.language_model.transformer.wte.weight.data_ptr()
            != self.language_model.lm_head.weight.data_ptr()
        ):
            raise RuntimeError("M3-inv weight tying violation: wte.weight and lm_head.weight are untied!")
        current = self.compute_frozen_fingerprint()
        if current != self.frozen_tensors_sha256:
            raise RuntimeError(
                f"M3-inv frozen-MLP/wte integrity violation! Expected {self.frozen_tensors_sha256}, "
                f"got {current}."
            )

    def _trainable_params(self) -> Dict[str, nn.Parameter]:
        return {
            name: param
            for name, param in self.language_model.named_parameters()
            if param.requires_grad
        }

    def build_info_dict(self) -> Dict[str, Any]:
        trainable_named = [
            (n, p) for n, p in self.language_model.named_parameters() if p.requires_grad
        ]
        frozen_named = [
            (n, p) for n, p in self.language_model.named_parameters() if not p.requires_grad
        ]
        trainable_params = sum(p.numel() for _, p in trainable_named)
        frozen_params = sum(p.numel() for _, p in frozen_named)
        n_layer = int(self.language_model.config.n_layer)
        init_std = float(getattr(self.language_model.config, "initializer_range", 0.02))
        wte_shape = tuple(self.language_model.transformer.wte.weight.shape)
        return {
            "mode": "m3_inv_freeze_mlp",
            "body_source": "pretrained_m4" if self.load_body else "random_init",
            "load_body": os.path.abspath(self.load_body) if self.load_body else None,
            "body_model_safetensors_sha256": self.body_model_safetensors_sha256,
            "manual_seed": self.manual_seed,
            "m3_init_seed": self.m3_init_seed,
            "init_std": init_std,
            "attn_c_proj_init_std": init_std / math.sqrt(2 * n_layer),
            "n_layer": n_layer,
            "n_head": int(self.language_model.config.n_head),
            "embed_dim": int(wte_shape[1]),
            "vocab_size_padded": int(wte_shape[0]),
            "wte_lm_head_tied": (
                self.language_model.transformer.wte.weight.data_ptr()
                == self.language_model.lm_head.weight.data_ptr()
            ),
            "trainable_param_count": int(trainable_params),
            "frozen_param_count": int(frozen_params),
            "frozen_tensors_sha256": self.frozen_tensors_sha256,
            "initial_trainable_sha256": self.initial_trainable_sha256,
            "trainable_param_names": sorted(n for n, _ in trainable_named),
            "frozen_param_names": sorted(n for n, _ in frozen_named),
        }

    def write_info(self, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "m3_inv_info.json")
        info = self.build_info_dict()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, sort_keys=True)
            f.write("\n")
        return path

    def verify_against_info(self, output_dir: str) -> None:
        info_path = os.path.join(output_dir, "m3_inv_info.json")
        if not os.path.isfile(info_path):
            return
        with open(info_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        if prev.get("frozen_tensors_sha256") != self.frozen_tensors_sha256:
            raise RuntimeError(
                "Frozen MLP/wte fingerprint mismatch on M3-inv resume! "
                f"m3_inv_info.json has {prev.get('frozen_tensors_sha256')}, "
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
            for name, param in sorted(self._trainable_params().items())
        }
        payload = {
            "global_step": int(global_step),
            "trainable_state_dict": trainable_state_dict,
            "frozen_tensors_sha256": self.frozen_tensors_sha256,
            "m3_init_seed": self.m3_init_seed,
            "initial_trainable_sha256": self.initial_trainable_sha256,
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        }
        out_path = os.path.join(ckpt_dir, "m3_inv_trainable.pt")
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
        ckpt_path = os.path.join(ckpt_dir, "m3_inv_trainable.pt")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"M3-inv trainable checkpoint not found: {ckpt_path}")
        payload = _torch_load(ckpt_path, map_location="cpu")

        if payload.get("frozen_tensors_sha256") != self.frozen_tensors_sha256:
            raise RuntimeError(
                "Frozen MLP/wte fingerprint mismatch when loading m3_inv_trainable.pt! "
                f"m3_inv_trainable.pt={payload.get('frozen_tensors_sha256')}, "
                f"current={self.frozen_tensors_sha256}"
            )

        loaded_state: Dict[str, torch.Tensor] = payload["trainable_state_dict"]
        current_params = self._trainable_params()
        if set(loaded_state.keys()) != set(current_params.keys()):
            missing = sorted(set(current_params.keys()) - set(loaded_state.keys()))
            extra = sorted(set(loaded_state.keys()) - set(current_params.keys()))
            raise ValueError(
                f"Trainable state_dict key mismatch in m3_inv_trainable.pt: "
                f"missing={missing}, extra={extra}"
            )

        with torch.no_grad():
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


def apply_m3_inv_freeze(
    language_model: GPT2LMHeadModel,
    m3_init_seed: int = 0,
    manual_seed: int = 42,
    load_body: Optional[str] = None,
) -> M3InvFreezeController:
    """Freeze MLPs + ln_2 + ln_f + full tied wte/lm_head; GPT-2 reinit attn + ln_1 + wpe."""
    wte = language_model.transformer.wte
    lm_head = language_model.lm_head
    if not isinstance(wte, nn.Embedding) or not isinstance(lm_head, nn.Linear):
        raise TypeError("Expected standard GPT2 nn.Embedding and nn.Linear before M3-inv freeze.")
    if wte.weight is not lm_head.weight or wte.weight.data_ptr() != lm_head.weight.data_ptr():
        raise RuntimeError("Source GPT2LMHeadModel does not have tied wte and lm_head weights!")

    n_layer = int(language_model.config.n_layer)
    init_std = float(getattr(language_model.config, "initializer_range", 0.02))
    resid_std = init_std / math.sqrt(2 * n_layer)

    # First freeze everything; then selectively unfreeze & reinitialize M3-inv trainable params.
    for param in language_model.parameters():
        param.requires_grad = False

    # Deterministic CPU generator so R1/R2/R3 start from bit-identical wpe, ln_1, and attn
    # regardless of body source or CPU vs CUDA device.
    gen = torch.Generator(device="cpu")
    gen.manual_seed(m3_init_seed)

    with torch.no_grad():
        # 1. Positional embeddings wpe: normal(0, 0.02)
        wpe_w = torch.empty(
            language_model.transformer.wpe.weight.shape,
            dtype=language_model.transformer.wpe.weight.dtype,
        )
        wpe_w.normal_(mean=0.0, std=init_std, generator=gen)
        language_model.transformer.wpe.weight.copy_(
            wpe_w.to(device=language_model.transformer.wpe.weight.device)
        )
        language_model.transformer.wpe.weight.requires_grad = True

        # 2. All pre-attention LayerNorms (ln_1) & self-attention blocks (attn) in canonical order.
        for layer_idx in range(n_layer):
            block = language_model.transformer.h[layer_idx]

            # ln_1: reset to weight=1.0, bias=0.0
            block.ln_1.weight.fill_(1.0)
            block.ln_1.bias.zero_()
            block.ln_1.weight.requires_grad = True
            block.ln_1.bias.requires_grad = True

            # attn.c_attn: normal(0, 0.02) weight, zero bias
            qkv_w = torch.empty(
                block.attn.c_attn.weight.shape, dtype=block.attn.c_attn.weight.dtype
            )
            qkv_w.normal_(mean=0.0, std=init_std, generator=gen)
            block.attn.c_attn.weight.copy_(qkv_w.to(device=block.attn.c_attn.weight.device))
            block.attn.c_attn.bias.zero_()
            block.attn.c_attn.weight.requires_grad = True
            block.attn.c_attn.bias.requires_grad = True

            # attn.c_proj: residual-scaled normal(0, 0.02 / sqrt(2 * n_layer)) weight, zero bias
            proj_w = torch.empty(
                block.attn.c_proj.weight.shape, dtype=block.attn.c_proj.weight.dtype
            )
            proj_w.normal_(mean=0.0, std=resid_std, generator=gen)
            block.attn.c_proj.weight.copy_(proj_w.to(device=block.attn.c_proj.weight.device))
            block.attn.c_proj.bias.zero_()
            block.attn.c_proj.weight.requires_grad = True
            block.attn.c_proj.bias.requires_grad = True

    # Confirm weight tying is preserved and frozen
    assert language_model.transformer.wte.weight is language_model.lm_head.weight
    assert not language_model.transformer.wte.weight.requires_grad
    assert not language_model.lm_head.weight.requires_grad

    # Exhaustive sanity checks on every single parameter in the model
    for name, param in language_model.named_parameters():
        if _is_m3_inv_trainable_param_name(name):
            if not param.requires_grad:
                raise RuntimeError(
                    f"Expected M3-inv trainable parameter {name} to have requires_grad=True!"
                )
        elif _is_m3_inv_frozen_param_name(name):
            if param.requires_grad:
                raise RuntimeError(
                    f"Expected M3-inv frozen parameter {name} to have requires_grad=False!"
                )
        else:
            raise RuntimeError(f"Unclassified GPT-2 parameter in M3-inv freeze: {name}")

    initial_trainable_sha256 = compute_m3_inv_trainable_fingerprint(language_model)
    body_sha = _find_checkpoint_weight_sha256(load_body)

    return M3InvFreezeController(
        language_model=language_model,
        m3_init_seed=m3_init_seed,
        manual_seed=manual_seed,
        load_body=load_body,
        body_model_safetensors_sha256=body_sha,
        initial_trainable_sha256=initial_trainable_sha256,
    )


def reconstruct_gpt2_from_m3_inv(
    m3_inv_pt_path: str,
    body_ckpt: Optional[str] = None,
    vocab_json: Optional[str] = None,
    n_layer: int = 8,
    n_head: Optional[int] = None,
    manual_seed: int = 42,
    base_model_name: str = "gpt2",
    device: str = "cpu",
    verify_frozen: bool = True,
) -> Tuple[GPT2LMHeadModel, GPT2Tokenizer]:
    """Reconstruct a standard tied GPT2LMHeadModel from an M3-inv `m3_inv_trainable.pt` checkpoint."""
    payload = _torch_load(m3_inv_pt_path, map_location="cpu")

    if body_ckpt:
        model = GPT2LMHeadModel.from_pretrained(body_ckpt)
        tokenizer = GPT2Tokenizer.from_pretrained(body_ckpt)
    else:
        if vocab_json is None:
            raise ValueError(
                "vocab_json is required when reconstructing a random-MLP/wte (R3) M3-inv model."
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

    if verify_frozen and payload.get("frozen_tensors_sha256"):
        actual_fp = compute_m3_inv_frozen_fingerprint_from_model(model)
        if actual_fp != payload["frozen_tensors_sha256"]:
            raise RuntimeError(
                "Frozen MLP/wte fingerprint mismatch during reconstruct_gpt2_from_m3_inv! "
                f"Checkpoint expects {payload['frozen_tensors_sha256']}, "
                f"base body has {actual_fp}. Check --m3_inv_body / --manual_seed / --n_layer."
            )

    trainable_state_dict: Dict[str, torch.Tensor] = payload["trainable_state_dict"]
    named_params = dict(model.named_parameters())

    with torch.no_grad():
        for name, tensor in trainable_state_dict.items():
            if name not in named_params:
                raise KeyError(
                    f"Parameter {name!r} from m3_inv_trainable.pt not found in GPT2LMHeadModel."
                )
            named_params[name].copy_(tensor.to(dtype=named_params[name].dtype))

    # Confirm weight tying is preserved
    assert model.transformer.wte.weight is model.lm_head.weight
    assert model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr()

    model.to(device)
    model.eval()
    return model, tokenizer
