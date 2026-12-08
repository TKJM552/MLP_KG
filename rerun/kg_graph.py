#!/usr/bin/env python3
"""Explicit directed multi-relational KG representation for M4-MP.

Constructs a `KGGraph` strictly from `train.json` + `vocab.json` using the exact
GPT-2 tokenizer configuration of `main.py` / `train_m4.py` (`gpt2` + `add_tokens(vocab.json)`,
`pad_token = eos_token = 50256`, sequence length 10).

Optionally inspects `test.json` ONLY to:
  1. Assert zero leakage of `test_inferred_iid` and `test_inferred_ood` into `train.json`.
  2. Tag 1-hop training edges as `id_atomic` (0) vs `ood_atomic` (1) for read-only
     interpretability telemetry (never altering training edges or objectives).
"""

import json
import os
import re
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import GPT2Tokenizer

# Edge split codes for read-only interpretability telemetry
SPLIT_UNKNOWN_ATOMIC = -1
SPLIT_ID_ATOMIC = 0
SPLIT_OOD_ATOMIC = 1
SPLIT_TRAIN_INFERRED = 2


def build_m4_tokenizer(
    vocab_json_path: str,
    base_model_name: str = "gpt2",
) -> GPT2Tokenizer:
    """Create the exact GPT-2 tokenizer used by M4 (`main.py` / `Seq2SeqModel`)."""
    with open(vocab_json_path, "r", encoding="utf-8") as f:
        vocab_tokens: List[str] = json.load(f)

    tokenizer = GPT2Tokenizer.from_pretrained(base_model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.add_tokens(vocab_tokens)
    return tokenizer


def _find_contiguous_prefixed_ids(
    tokenizer: GPT2Tokenizer,
    prefix: str,
) -> Tuple[int, int]:
    """Find contiguous [start, end) token IDs for `<{prefix}_0>`, `<{prefix}_1>`, ..."""
    vocab = tokenizer.get_vocab()
    pattern = re.compile(rf"^<{re.escape(prefix)}_(\d+)>$")
    pairs: List[Tuple[int, int]] = []
    for tok, tid in vocab.items():
        m = pattern.match(tok)
        if m:
            pairs.append((int(m.group(1)), int(tid)))
    if not pairs:
        raise ValueError(f"No tokens matching '<{prefix}_i>' found in tokenizer vocabulary.")
    pairs.sort(key=lambda x: x[0])
    indices = [idx for idx, _ in pairs]
    if indices != list(range(len(pairs))):
        raise ValueError(
            f"Indices for '<{prefix}_i>' are not contiguous 0..{len(pairs) - 1}."
        )
    token_ids = [tid for _, tid in pairs]
    start = token_ids[0]
    end = token_ids[-1] + 1
    if token_ids != list(range(start, end)):
        raise ValueError(
            f"Token IDs for '<{prefix}_i>' are not contiguous in tokenizer vocab "
            f"(min={min(token_ids)}, max={max(token_ids)})."
        )
    return start, end


def _split_angle_tokens(text: str) -> List[str]:
    """Parse concatenated angle-bracket tokens like '<e_0><r_1><e_2></a>'."""
    s = text.strip()
    if not (s.startswith("<") and s.endswith(">")):
        raise ValueError(f"Unexpected KG token string format: {text!r}")
    return [f"<{part}>" for part in s[1:-1].split("><")]


def _degree_summary(counts: np.ndarray) -> Dict[str, float]:
    return {
        "min": int(counts.min()),
        "mean": float(counts.mean()),
        "median": float(np.median(counts)),
        "max": int(counts.max()),
        "std": float(counts.std()),
        "num_zero": int((counts == 0).sum()),
    }


@dataclass
class KGGraph:
    """Vectorized directed multi-relational KG + explicit entity adjacency lists."""

    # Token & vocabulary layout
    entity_start_id: int
    num_entities: int
    relation_start_id: int
    num_relations: int
    eos_answer_token_id: int  # token ID for "</a>"
    pad_token_id: int  # GPT-2 eos/pad token ID (50256)
    tokenizer_vocab_size: int  # unpadded len(tokenizer), e.g. 52463
    max_length: int

    # Vectorized per-edge tensors (all length N_edges, CPU torch.long)
    input_ids: torch.Tensor  # (N, max_length)
    lm_labels: torch.Tensor  # (N, max_length)
    head_local: torch.Tensor  # (N,) in [0, num_entities)
    tail_local: torch.Tensor  # (N,) in [0, num_entities)
    pred_pos: torch.Tensor  # (N,) 1 for 1-hop, 2 for 2-hop
    eos_pos: torch.Tensor  # (N,) 2 for 1-hop, 3 for 2-hop
    hop_type: torch.Tensor  # (N,) 1 or 2
    edge_split: torch.Tensor  # (N,) SPLIT_* codes

    # Explicit adjacency lists over edge indices 0..N_edges-1
    N_in: List[List[int]]  # N_in[u] = incoming edges (h, rho, u)
    N_out: List[List[int]]  # N_out[u] = outgoing edges (u, rho, t)

    # Metadata & leakage check results
    data_dir: str
    num_edges: int
    num_1hop: int
    num_2hop: int
    num_id_atomic: int
    num_ood_atomic: int
    leakage_checked: bool
    leakage_counts: Dict[str, int]
    degree_stats: Dict[str, Any]

    @property
    def entity_end_id(self) -> int:
        return self.entity_start_id + self.num_entities

    @property
    def relation_end_id(self) -> int:
        return self.relation_start_id + self.num_relations

    def as_edge_tensors(
        self,
        indices: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return vectorized edge tensor dict (full graph or indexed subset)."""
        if indices is None:
            return {
                "input_ids": self.input_ids,
                "lm_labels": self.lm_labels,
                "head_local": self.head_local,
                "tail_local": self.tail_local,
                "pred_pos": self.pred_pos,
                "eos_pos": self.eos_pos,
                "hop_type": self.hop_type,
                "edge_split": self.edge_split,
            }
        return {
            "input_ids": self.input_ids[indices],
            "lm_labels": self.lm_labels[indices],
            "head_local": self.head_local[indices],
            "tail_local": self.tail_local[indices],
            "pred_pos": self.pred_pos[indices],
            "eos_pos": self.eos_pos[indices],
            "hop_type": self.hop_type[indices],
            "edge_split": self.edge_split[indices],
        }

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "data_dir": os.path.abspath(self.data_dir),
            "num_entities": self.num_entities,
            "num_relations": self.num_relations,
            "entity_id_range": [self.entity_start_id, self.entity_end_id],
            "relation_id_range": [self.relation_start_id, self.relation_end_id],
            "eos_answer_token_id": self.eos_answer_token_id,
            "pad_token_id": self.pad_token_id,
            "tokenizer_vocab_size": self.tokenizer_vocab_size,
            "max_length": self.max_length,
            "num_edges": self.num_edges,
            "num_1hop": self.num_1hop,
            "num_2hop": self.num_2hop,
            "num_id_atomic": self.num_id_atomic,
            "num_ood_atomic": self.num_ood_atomic,
            "leakage_checked": self.leakage_checked,
            "leakage_counts": self.leakage_counts,
            "degree_stats": self.degree_stats,
        }


def load_kg_graph(
    data_dir: str,
    tokenizer: Optional[GPT2Tokenizer] = None,
    base_model_name: str = "gpt2",
    max_length: int = 10,
    check_test_leakage: bool = True,
    verify_tokenizer_samples: int = 64,
) -> Tuple[KGGraph, GPT2Tokenizer]:
    """Build `KGGraph` strictly from `train.json` + `vocab.json` in `data_dir`.

    If `check_test_leakage=True` and `test.json` exists in `data_dir`, verifies
    zero leakage of `test_inferred_iid` and `test_inferred_ood` into `train.json`,
    and tags 1-hop training edges as `id_atomic` vs `ood_atomic` for telemetry.
    """
    train_path = os.path.join(data_dir, "train.json")
    vocab_path = os.path.join(data_dir, "vocab.json")
    test_path = os.path.join(data_dir, "test.json")

    if not os.path.isfile(train_path):
        raise FileNotFoundError(f"train.json not found in {data_dir}")
    if not os.path.isfile(vocab_path):
        raise FileNotFoundError(f"vocab.json not found in {data_dir}")

    if tokenizer is None:
        tokenizer = build_m4_tokenizer(vocab_path, base_model_name=base_model_name)
    else:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    entity_start, entity_end = _find_contiguous_prefixed_ids(tokenizer, "e")
    relation_start, relation_end = _find_contiguous_prefixed_ids(tokenizer, "r")
    num_entities = entity_end - entity_start
    num_relations = relation_end - relation_start

    vocab_map = tokenizer.get_vocab()
    if "</a>" not in vocab_map:
        raise ValueError("Token '</a>' not found in tokenizer vocabulary.")
    eos_answer_id = int(vocab_map["</a>"])
    pad_token_id = int(tokenizer.pad_token_id)

    with open(train_path, "r", encoding="utf-8") as f:
        train_items: List[Dict[str, str]] = json.load(f)

    n_edges = len(train_items)
    if n_edges == 0:
        raise ValueError(f"train.json in {data_dir} is empty.")

    # Optional read-only inspection of test.json for leakage assertion & 1-hop split tags
    ood_atomic_targets: Optional[set] = None
    id_atomic_probe_targets: Optional[set] = None
    leakage_checked = False
    leakage_counts: Dict[str, int] = {}

    if check_test_leakage and os.path.isfile(test_path):
        with open(test_path, "r", encoding="utf-8") as f:
            test_items: List[Dict[str, str]] = json.load(f)

        train_target_set = {item["target_text"].strip() for item in train_items}
        train_input_set = {item["input_text"].strip() for item in train_items}

        ood_atomic_targets = set()
        id_atomic_probe_targets = set()
        for split_name in ("test_inferred_iid", "test_inferred_ood"):
            leakage_counts[f"{split_name}_pair_overlap"] = 0
            leakage_counts[f"{split_name}_input_overlap"] = 0

        for item in test_items:
            split = item.get("type", "")
            inp = item["input_text"].strip()
            tgt = item["target_text"].strip()
            if split in ("test_inferred_iid", "test_inferred_ood"):
                if tgt in train_target_set:
                    leakage_counts[f"{split}_pair_overlap"] += 1
                if inp in train_input_set:
                    leakage_counts[f"{split}_input_overlap"] += 1
            elif split == "ood_atomic":
                ood_atomic_targets.add(tgt)
            elif split == "id_atomic":
                id_atomic_probe_targets.add(tgt)

        total_leak = sum(leakage_counts.values())
        if total_leak > 0:
            raise RuntimeError(
                f"Test leakage detected in {data_dir}! Counts: {leakage_counts}"
            )
        if not ood_atomic_targets.issubset(train_target_set):
            missing = len(ood_atomic_targets - train_target_set)
            raise RuntimeError(
                f"{missing} ood_atomic test probes were not found in train.json!"
            )
        if not ood_atomic_targets.isdisjoint(id_atomic_probe_targets):
            raise RuntimeError("ood_atomic and id_atomic probes overlap in test.json!")
        leakage_checked = True

    # Preallocate vectorized numpy arrays
    input_ids_np = np.full((n_edges, max_length), pad_token_id, dtype=np.int64)
    lm_labels_np = np.full((n_edges, max_length), -100, dtype=np.int64)
    head_local_np = np.empty(n_edges, dtype=np.int64)
    tail_local_np = np.empty(n_edges, dtype=np.int64)
    pred_pos_np = np.empty(n_edges, dtype=np.int64)
    eos_pos_np = np.empty(n_edges, dtype=np.int64)
    hop_type_np = np.empty(n_edges, dtype=np.int64)
    edge_split_np = np.empty(n_edges, dtype=np.int64)

    N_in: List[List[int]] = [[] for _ in range(num_entities)]
    N_out: List[List[int]] = [[] for _ in range(num_entities)]

    in_deg_1 = np.zeros(num_entities, dtype=np.int64)
    out_deg_1 = np.zeros(num_entities, dtype=np.int64)
    in_deg_2 = np.zeros(num_entities, dtype=np.int64)
    out_deg_2 = np.zeros(num_entities, dtype=np.int64)

    sample_1hop_indices: List[int] = []
    sample_2hop_indices: List[int] = []

    for idx, item in enumerate(train_items):
        inp_text = item["input_text"].strip()
        tgt_text = item["target_text"].strip()
        inp_toks = _split_angle_tokens(inp_text)
        tgt_toks = _split_angle_tokens(tgt_text)

        prefix_len = len(inp_toks)
        tgt_len = len(tgt_toks)

        if tgt_toks[:prefix_len] != inp_toks:
            raise ValueError(
                f"Target does not start with input at train idx {idx}: {inp_text!r} vs {tgt_text!r}"
            )
        if tgt_len != prefix_len + 2 or tgt_toks[-1] != "</a>":
            raise ValueError(
                f"Expected '<prefix><tail></a>' at train idx {idx}: got {tgt_text!r}"
            )
        if prefix_len == 2:
            hop = 1
            if len(sample_1hop_indices) < verify_tokenizer_samples:
                sample_1hop_indices.append(idx)
        elif prefix_len == 3:
            hop = 2
            if len(sample_2hop_indices) < verify_tokenizer_samples:
                sample_2hop_indices.append(idx)
        else:
            raise ValueError(
                f"Expected 1-hop (prefix len 2) or 2-hop (prefix len 3) at idx {idx}, got {prefix_len}"
            )
        if tgt_len > max_length:
            raise ValueError(
                f"Target token length {tgt_len} exceeds max_length={max_length}."
            )

        tok_ids = [vocab_map[t] for t in tgt_toks]
        h_id = tok_ids[0]
        t_id = tok_ids[prefix_len]
        end_id = tok_ids[prefix_len + 1]

        if not (entity_start <= h_id < entity_end):
            raise ValueError(f"Head token {tgt_toks[0]} (id={h_id}) is not an entity.")
        if not (entity_start <= t_id < entity_end):
            raise ValueError(f"Tail token {tgt_toks[prefix_len]} (id={t_id}) is not an entity.")
        for r_pos in range(1, prefix_len):
            r_id = tok_ids[r_pos]
            if not (relation_start <= r_id < relation_end):
                raise ValueError(
                    f"Relation token {tgt_toks[r_pos]} (id={r_id}) at pos {r_pos} is not a relation."
                )
        if end_id != eos_answer_id:
            raise ValueError(f"Expected '</a>' id {eos_answer_id}, got {end_id}.")

        input_ids_np[idx, :tgt_len] = tok_ids
        # Matches preprocess_data_bart: mask prefix and pad tokens with -100
        lm_labels_np[idx, prefix_len:tgt_len] = tok_ids[prefix_len:tgt_len]

        h_loc = h_id - entity_start
        t_loc = t_id - entity_start
        head_local_np[idx] = h_loc
        tail_local_np[idx] = t_loc
        pred_pos_np[idx] = prefix_len - 1  # 1 for 1-hop, 2 for 2-hop
        eos_pos_np[idx] = prefix_len  # 2 for 1-hop, 3 for 2-hop
        hop_type_np[idx] = hop

        if hop == 2:
            edge_split_np[idx] = SPLIT_TRAIN_INFERRED
            in_deg_2[t_loc] += 1
            out_deg_2[h_loc] += 1
        else:
            if ood_atomic_targets is not None:
                edge_split_np[idx] = (
                    SPLIT_OOD_ATOMIC if tgt_text in ood_atomic_targets else SPLIT_ID_ATOMIC
                )
            else:
                edge_split_np[idx] = SPLIT_UNKNOWN_ATOMIC
            in_deg_1[t_loc] += 1
            out_deg_1[h_loc] += 1

        N_in[t_loc].append(idx)
        N_out[h_loc].append(idx)

    # Cross-verify fast table lookup against real HuggingFace GPT2Tokenizer calls
    for idx in sample_1hop_indices + sample_2hop_indices:
        item = train_items[idx]
        enc_tgt = tokenizer(
            [item["target_text"].strip()],
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
            truncation=True,
        )["input_ids"].squeeze(0)
        enc_pre = tokenizer(
            [item["input_text"].strip()],
            return_tensors="pt",
        )["input_ids"].squeeze(0)
        expected_labels = enc_tgt.clone()
        expected_labels[expected_labels == pad_token_id] = -100
        expected_labels[: len(enc_pre)] = -100
        if not np.array_equal(input_ids_np[idx], enc_tgt.numpy()):
            raise RuntimeError(
                f"Tokenizer parity mismatch on input_ids at idx {idx}: "
                f"{input_ids_np[idx].tolist()} != {enc_tgt.tolist()}"
            )
        if not np.array_equal(lm_labels_np[idx], expected_labels.numpy()):
            raise RuntimeError(
                f"Tokenizer parity mismatch on lm_labels at idx {idx}: "
                f"{lm_labels_np[idx].tolist()} != {expected_labels.tolist()}"
            )

    in_deg_total = in_deg_1 + in_deg_2
    out_deg_total = out_deg_1 + out_deg_2
    degree_stats = {
        "total_in": _degree_summary(in_deg_total),
        "total_out": _degree_summary(out_deg_total),
        "hop1_in": _degree_summary(in_deg_1),
        "hop1_out": _degree_summary(out_deg_1),
        "hop2_in": _degree_summary(in_deg_2),
        "hop2_out": _degree_summary(out_deg_2),
    }

    num_1hop = int((hop_type_np == 1).sum())
    num_2hop = int((hop_type_np == 2).sum())
    num_id_atomic = int((edge_split_np == SPLIT_ID_ATOMIC).sum())
    num_ood_atomic = int((edge_split_np == SPLIT_OOD_ATOMIC).sum())

    manifest_path = os.path.join(data_dir, "manifest.json")
    if leakage_checked and os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as mf:
                manifest = json.load(mf)
            expected_ood = manifest.get("counts", {}).get("atomic_ood")
            if expected_ood is not None and int(expected_ood) != num_ood_atomic:
                warnings.warn(
                    f"KGGraph tagged num_ood_atomic={num_ood_atomic} from test.json, "
                    f"which differs from manifest.json counts.atomic_ood={expected_ood} "
                    "(test_size may have subsampled ood_atomic probes).",
                    RuntimeWarning,
                    stacklevel=2,
                )
        except Exception as exc:
            warnings.warn(
                f"Failed to cross-check manifest.json at {manifest_path}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    graph = KGGraph(
        entity_start_id=entity_start,
        num_entities=num_entities,
        relation_start_id=relation_start,
        num_relations=num_relations,
        eos_answer_token_id=eos_answer_id,
        pad_token_id=pad_token_id,
        tokenizer_vocab_size=len(tokenizer),
        max_length=max_length,
        input_ids=torch.from_numpy(input_ids_np),
        lm_labels=torch.from_numpy(lm_labels_np),
        head_local=torch.from_numpy(head_local_np),
        tail_local=torch.from_numpy(tail_local_np),
        pred_pos=torch.from_numpy(pred_pos_np),
        eos_pos=torch.from_numpy(eos_pos_np),
        hop_type=torch.from_numpy(hop_type_np),
        edge_split=torch.from_numpy(edge_split_np),
        N_in=N_in,
        N_out=N_out,
        data_dir=data_dir,
        num_edges=n_edges,
        num_1hop=num_1hop,
        num_2hop=num_2hop,
        num_id_atomic=num_id_atomic,
        num_ood_atomic=num_ood_atomic,
        leakage_checked=leakage_checked,
        leakage_counts=leakage_counts,
        degree_stats=degree_stats,
    )
    return graph, tokenizer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect and validate KGGraph.")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/composition.2000.200.9.0_seed42",
    )
    args = parser.parse_args()
    g, _ = load_kg_graph(args.data_dir)
    print(json.dumps(g.summary_dict(), indent=2))
