#!/usr/bin/env python3
"""Deterministic generator for the Wang et al. (2024) two-hop composition KG dataset.

Faithfully ports `composition.ipynb` with explicit PCG64 seeding (`np.random.default_rng`)
and strictly deterministic list ordering (no Python `set` iteration).
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np


SPECIAL_TOKENS = ["<mask>", "<sep>", "<a>", "</a>", "<q>", "</q>"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def form_item(prefix_tokens: Sequence[str], tail_token: str) -> Dict[str, str]:
    input_text = "".join(prefix_tokens)
    target_text = input_text + tail_token + "</a>"
    return {"input_text": input_text, "target_text": target_text}


def deterministic_choose(
    arr: Sequence, ratio_or_count, rng: np.random.Generator
) -> List:
    if isinstance(ratio_or_count, float):
        num = round(ratio_or_count * len(arr))
    elif isinstance(ratio_or_count, int):
        num = ratio_or_count
    else:
        raise TypeError(f"Expected int or float, got {type(ratio_or_count)}")
    if num >= len(arr):
        return list(arr)
    rand_inds = rng.choice(len(arr), size=num, replace=False).tolist()
    return [arr[i] for i in rand_inds]


def deterministic_split(
    arr: Sequence, count: int, rng: np.random.Generator
) -> Tuple[List, List]:
    """Split `arr` into (selected, remainder) preserving canonical order."""
    selected_idx = set(rng.choice(len(arr), size=count, replace=False).tolist())
    selected, remainder = [], []
    for i, elem in enumerate(arr):
        if i in selected_idx:
            selected.append(elem)
        else:
            remainder.append(elem)
    return selected, remainder


def generate_composition_dataset(
    out_dir: str,
    seed: int = 42,
    num_entities: int = 2000,
    num_relations: int = 200,
    out_degree: int = 20,
    ood_ratio: float = 0.05,
    iid_test_prob: float = 0.005,
    phi: float = 9.0,
    test_size: int = 3000,
) -> Dict:
    rng = np.random.default_rng(seed)

    entities = [f"<e_{i}>" for i in range(num_entities)]
    relations = [f"<r_{i}>" for i in range(num_relations)]

    atomic_dict: Dict[str, List[Tuple[str, str]]] = {e: [] for e in entities}
    atomics: List[Tuple[str, str, str]] = []

    for i in range(num_entities):
        selected_rels = rng.choice(num_relations, size=out_degree, replace=False).tolist()
        h = entities[i]
        for r_idx in selected_rels:
            t_idx = int(rng.integers(0, num_entities))
            r = relations[r_idx]
            t = entities[t_idx]
            atomics.append((h, r, t))
            atomic_dict[h].append((r, t))

    # Deterministic ID / OOD atomic split (never iterate over Python sets!)
    ood_count = round(len(atomics) * ood_ratio)
    ood_facts_list, id_facts_list = deterministic_split(atomics, ood_count, rng)
    ood_facts_set = set(ood_facts_list)

    id_atomic_facts = [form_item((h, r), t) for (h, r, t) in id_facts_list]
    ood_atomic_facts = [form_item((h, r), t) for (h, r, t) in ood_facts_list]

    train_inferred_pool: List[Dict[str, str]] = []
    test_inferred_iid_pool: List[Dict[str, str]] = []
    test_inferred_ood_pool: List[Dict[str, str]] = []

    for ent in entities:
        for (r1, b) in atomic_dict[ent]:
            first_ood = (ent, r1, b) in ood_facts_set
            for (r2, t) in atomic_dict[b]:
                second_ood = (b, r2, t) in ood_facts_set
                if first_ood or second_ood:
                    if first_ood and second_ood:
                        test_inferred_ood_pool.append(form_item((ent, r1, r2), t))
                    continue
                if rng.random() > iid_test_prob:
                    train_inferred_pool.append(form_item((ent, r1, r2), t))
                else:
                    test_inferred_iid_pool.append(form_item((ent, r1, r2), t))

    vocab = entities + relations + SPECIAL_TOKENS
    assert len(vocab) == len(set(vocab)), "Duplicate tokens in vocab!"

    id_atomic_ds = deterministic_choose(id_atomic_facts, test_size, rng)
    ood_atomic_ds = deterministic_choose(ood_atomic_facts, test_size, rng)
    test_inferred_iid_ds = deterministic_choose(test_inferred_iid_pool, test_size, rng)
    test_inferred_ood_ds = deterministic_choose(test_inferred_ood_pool, test_size, rng)

    all_atomics = id_atomic_facts + ood_atomic_facts
    target_train_inferred = round(phi * len(id_atomic_facts))
    train_inferred_ds = deterministic_choose(train_inferred_pool, target_train_inferred, rng)
    train_inferred_probe = deterministic_choose(train_inferred_ds, test_size, rng)

    probes: List[Dict[str, str]] = []
    for item in id_atomic_ds:
        probes.append({**item, "type": "id_atomic"})
    for item in ood_atomic_ds:
        probes.append({**item, "type": "ood_atomic"})
    for item in train_inferred_probe:
        probes.append({**item, "type": "train_inferred"})
    for item in test_inferred_iid_ds:
        probes.append({**item, "type": "test_inferred_iid"})
    for item in test_inferred_ood_ds:
        probes.append({**item, "type": "test_inferred_ood"})

    train_data = all_atomics + train_inferred_ds

    os.makedirs(out_dir, exist_ok=True)
    files_to_write = {
        "train.json": train_data,
        "valid.json": test_inferred_ood_ds,
        "test.json": probes,
        "vocab.json": vocab,
    }
    sha256s: Dict[str, str] = {}
    for fname, obj in files_to_write.items():
        fpath = os.path.join(out_dir, fname)
        with open(fpath, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        sha256s[fname] = sha256_file(fpath)

    probe_counts = dict(Counter(p["type"] for p in probes))
    manifest = {
        "generator": "rerun/gen_data.py",
        "rng": "numpy.random.default_rng (PCG64)",
        "seed": seed,
        "params": {
            "num_entities": num_entities,
            "num_relations": num_relations,
            "out_degree": out_degree,
            "ood_ratio": ood_ratio,
            "iid_test_prob": iid_test_prob,
            "phi": phi,
            "test_size": test_size,
        },
        "counts": {
            "vocab": len(vocab),
            "atomic_total": len(all_atomics),
            "atomic_id": len(id_atomic_facts),
            "atomic_ood": len(ood_atomic_facts),
            "train_inferred_pool": len(train_inferred_pool),
            "train_inferred_sampled": len(train_inferred_ds),
            "train_total": len(train_data),
            "valid_total": len(test_inferred_ood_ds),
            "test_inferred_iid_pool": len(test_inferred_iid_pool),
            "test_inferred_ood_pool": len(test_inferred_ood_pool),
            "test_probes_total": len(probes),
            "test_probes_by_type": probe_counts,
        },
        "sha256": sha256s,
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic composition KG dataset.")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed (42 for M4/R1/R3, 43 for R2).")
    parser.add_argument("--num_entities", type=int, default=2000)
    parser.add_argument("--num_relations", type=int, default=200)
    parser.add_argument("--out_degree", type=int, default=20)
    parser.add_argument("--ood_ratio", type=float, default=0.05)
    parser.add_argument("--iid_test_prob", type=float, default=0.005)
    parser.add_argument("--phi", type=float, default=9.0)
    parser.add_argument("--test_size", type=int, default=3000)
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output directory. Defaults to data/composition.<E>.<R>.<phi>_seed<seed>.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = os.path.join(
            "data",
            f"composition.{args.num_entities}.{args.num_relations}.{args.phi}_seed{args.seed}",
        )
    manifest = generate_composition_dataset(
        out_dir=out_dir,
        seed=args.seed,
        num_entities=args.num_entities,
        num_relations=args.num_relations,
        out_degree=args.out_degree,
        ood_ratio=args.ood_ratio,
        iid_test_prob=args.iid_test_prob,
        phi=args.phi,
        test_size=args.test_size,
    )
    print(f"Generated dataset at: {out_dir}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
