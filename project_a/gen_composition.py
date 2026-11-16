"""Seeded, deterministic port of composition.ipynb (Wang et al. 2024).

Run from the repo root:
    python project_a/gen_composition.py            # seed 42, writes data/composition.2000.200.<phi>/

Differences from the notebook (nothing else is changed):
  1. np.random.seed(SEED) and random.seed(SEED) are set at the top. The notebook sets no seed.
  2. ID and OOD atomic facts are listed in graph order, not by iterating a Python set.
     Set order over strings changes on every Python launch (hash randomisation), so the
     notebook gives different data each run even with a seed. The split itself is the same.
  3. Writes stats.json and sha256sums.txt next to each dataset, and runs sanity checks.
"""
import argparse
import hashlib
import json
import os
import random
from copy import deepcopy

import numpy as np

PHIS = [18.0, 12.6, 9.0, 7.2, 5.4, 3.6]  # same order as the notebook: the order consumes the random stream
NUM_ENTITY_IN = 2000
NUM_RELATION = 200
OUT_DEGREE = 20
OOD_RATIO = 0.05
TEST_SIZE = 3000


def choose(arr, ratio_or_count):
    if type(ratio_or_count) == float:
        num = round(ratio_or_count * len(arr))
    elif type(ratio_or_count) == int:
        num = ratio_or_count
    else:
        assert False
    if num >= len(arr):
        return arr
    rand_inds = np.random.choice(len(arr), num, replace=False).tolist()
    return [arr[i] for i in rand_inds]


def split(arr, count):
    """Returns [chosen, rest], both in the original order of arr (as in the notebook)."""
    rand_inds = set(np.random.choice(len(arr), count, replace=False).tolist())
    chosen, rest = [], []
    for i in range(len(arr)):
        (chosen if i in rand_inds else rest).append(arr[i])
    return [chosen, rest]


def form_items(c, t):
    input_text = "".join(c)
    return {"input_text": input_text, "target_text": input_text + "".join([t, "</a>"])}


def build_dataset(num_entities, num_relations, out_degree):
    entities = ["<e_{}>".format(i) for i in range(num_entities)]
    relations = ["<r_{}>".format(i) for i in range(num_relations)]

    atomic_dict = dict()  # head entity -> list of (r, t)
    atomics = []
    for i in range(num_entities):
        selected_rows = np.random.choice(num_relations, size=out_degree, replace=False).tolist()
        for row_idx in selected_rows:
            col_idx = np.random.randint(num_entities)
            h, r, t = entities[i], relations[row_idx], entities[col_idx]
            atomics.append((h, r, t))
            atomic_dict.setdefault(h, []).append((r, t))

    # split ID/OOD. Lists keep graph order (deterministic); sets are used for lookup only.
    ood_list, id_list = split(atomics, round(len(atomics) * OOD_RATIO))
    ood_set = set(ood_list)

    id_atomic_facts = [form_items([h, r], t) for (h, r, t) in id_list]
    ood_atomic_facts = [form_items([h, r], t) for (h, r, t) in ood_list]

    train_inferred, test_inferred_iid, test_inferred_ood = [], [], []
    n_mixed = 0  # two-hop facts with exactly one OOD hop: dropped, as in the notebook
    for ent in entities:
        for (r1, b) in atomic_dict[ent]:
            for (r2, t) in atomic_dict[b]:
                first_ood = (ent, r1, b) in ood_set
                second_ood = (b, r2, t) in ood_set
                if first_ood or second_ood:
                    if first_ood and second_ood:
                        test_inferred_ood.append(form_items([ent, r1, r2], t))
                    else:
                        n_mixed += 1
                    continue
                if np.random.uniform() > 0.005:
                    train_inferred.append(form_items([ent, r1, r2], t))
                else:
                    test_inferred_iid.append(form_items([ent, r1, r2], t))

    return (entities, relations, id_atomic_facts, ood_atomic_facts,
            train_inferred, test_inferred_iid, test_inferred_ood, n_mixed)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)

    (entities, relations, id_atomic, ood_atomic, train_inferred,
     test_inferred_iid_all, test_inferred_ood_all, n_mixed) = build_dataset(NUM_ENTITY_IN, NUM_RELATION, OUT_DEGREE)

    vocab = entities + relations + ["<mask>", "<sep>", "<a>", "</a>", "<q>", "</q>"]
    assert len(vocab) == len(set(vocab))

    id_atomic_ds = choose(id_atomic, TEST_SIZE)
    ood_atomic_ds = choose(ood_atomic, TEST_SIZE)
    test_inferred_iid = choose(test_inferred_iid_all, TEST_SIZE)
    test_inferred_ood = choose(test_inferred_ood_all, TEST_SIZE)
    all_atomics = id_atomic + ood_atomic

    # ---- sanity checks on the graph ----
    n_atomic = len(all_atomics)
    assert n_atomic == NUM_ENTITY_IN * OUT_DEGREE, n_atomic
    assert len(ood_atomic) == round(n_atomic * OOD_RATIO)
    key = lambda item: item["target_text"]
    train_inferred_keys = set(map(key, train_inferred))
    assert not (train_inferred_keys & set(map(key, test_inferred_iid_all))), "ID test leaks into train"
    assert not (train_inferred_keys & set(map(key, test_inferred_ood_all))), "OOD test leaks into train"
    assert len(set(i["input_text"] for i in all_atomics)) == n_atomic, "duplicate (h, r)"

    base_stats = {
        "seed": args.seed,
        "numpy_version": np.__version__,
        "num_entities": NUM_ENTITY_IN,
        "num_relations": NUM_RELATION,
        "out_degree": OUT_DEGREE,
        "vocab_size": len(vocab),
        "atomic_total": n_atomic,
        "atomic_id": len(id_atomic),
        "atomic_ood": len(ood_atomic),
        "inferred_id_id_train_pool": len(train_inferred),
        "inferred_id_id_heldout_pool": len(test_inferred_iid_all),
        "inferred_ood_ood_pool": len(test_inferred_ood_all),
        "inferred_mixed_dropped": n_mixed,
    }
    print(json.dumps(base_stats, indent=2))

    for phi in PHIS:
        name = "composition.{}.{}.{}".format(NUM_ENTITY_IN, NUM_RELATION, phi)
        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)

        want = round(phi * len(id_atomic))
        train_inferred_ds = choose(train_inferred, want)
        assert len(train_inferred_ds) == want, "phi={} needs {} two-hop facts, pool has {}".format(phi, want, len(train_inferred))

        probes = []
        for items, typ in [
            (id_atomic_ds, "id_atomic"),
            (ood_atomic_ds, "ood_atomic"),
            (choose(train_inferred_ds, TEST_SIZE), "train_inferred"),
            (test_inferred_iid, "test_inferred_iid"),
            (test_inferred_ood, "test_inferred_ood"),
        ]:
            for item in items:
                probes.append(deepcopy(item))
                probes[-1]["type"] = typ

        files = {
            "train.json": all_atomics + train_inferred_ds,
            "valid.json": test_inferred_ood,
            "test.json": probes,
            "vocab.json": vocab,
        }
        for fn, obj in files.items():
            with open(os.path.join(d, fn), "w", encoding="utf-8") as f:
                json.dump(obj, f)

        probe_counts = {}
        for p in probes:
            probe_counts[p["type"]] = probe_counts.get(p["type"], 0) + 1
        stats = dict(base_stats, phi=phi, train_inferred=len(train_inferred_ds), train_total=len(files["train.json"]),
                     valid=len(test_inferred_ood), test_probes=probe_counts,
                     phi_realised=round(len(train_inferred_ds) / len(id_atomic), 4))
        with open(os.path.join(d, "stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
        with open(os.path.join(d, "sha256sums.txt"), "w") as f:
            for fn in sorted(files):
                f.write("{}  {}\n".format(sha256(os.path.join(d, fn)), fn))
        print("{}: train={} (atomic {} + two-hop {}), probes={}".format(
            name, stats["train_total"], n_atomic, len(train_inferred_ds), probe_counts))


if __name__ == "__main__":
    main()
