"""Accuracy over training steps for one run. Reads the all_items.json that training writes into each checkpoint.

    python project_a/curve.py --dir saved_models/composition.2000.200.9.0_0.1_8

Prints a table, writes <dir>/curve.csv, and prints the replication summary:
when training accuracy and ID test accuracy first pass 99%, the highest OOD accuracy, and steps per second.

Probe types (from the data script):
    train_inferred     two-hop facts seen in training            -> "train accuracy"
    test_inferred_iid  held-out two-hop facts, both hops ID       -> "ID test accuracy"
    test_inferred_ood  two-hop facts where both hops are OOD      -> "OOD test accuracy"
    id_atomic / ood_atomic   one-hop facts (both are in the training set)
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval_qa import eval_items  # noqa: E402

TYPES = ["id_atomic", "ood_atomic", "train_inferred", "test_inferred_iid", "test_inferred_ood"]


def load(dir_):
    rows = []
    for name in os.listdir(dir_):
        parts = name.split("-")
        path = os.path.join(dir_, name, "all_items.json")
        if parts[0] != "checkpoint" or len(parts) != 2 or not os.path.isfile(path):
            continue
        with open(path) as f:
            acc = eval_items(json.load(f))
        row = {"step": int(parts[1]), "mtime": os.path.getmtime(path)}
        for t in TYPES:
            row[t] = sum(acc[t]) / len(acc[t]) if t in acc else float("nan")
        rows.append(row)
    rows.sort(key=lambda r: r["step"])
    return rows


def first_step(rows, key, thresh):
    for r in rows:
        if r[key] >= thresh:
            return r["step"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()

    rows = load(args.dir)
    if not rows:
        print("no evaluated checkpoints in", args.dir)
        return

    # steps per second between consecutive checkpoints (includes time spent saving and evaluating)
    rates = []
    for a, b in zip(rows, rows[1:]):
        dt = b["mtime"] - a["mtime"]
        b["steps_per_s"] = (b["step"] - a["step"]) / dt if dt > 0 else float("nan")
        if dt > 0:
            rates.append(b["steps_per_s"])
    rows[0]["steps_per_s"] = float("nan")

    cols = ["step"] + TYPES + ["steps_per_s"]
    with open(os.path.join(args.dir, "curve.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r["step"]] + ["{:.4f}".format(r[c]) for c in cols[1:]])

    print("{:>8} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8}".format("step", "id_atom", "ood_atom", "train", "ID_test", "OOD_test", "steps/s"))
    for r in rows:
        print("{:>8} {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f} {:>8.1f}".format(
            r["step"], r["id_atomic"], r["ood_atomic"], r["train_inferred"], r["test_inferred_iid"], r["test_inferred_ood"], r["steps_per_s"]))

    last = rows[-1]
    print("\nsummary at step {}:".format(last["step"]))
    print("  train accuracy first >= 99%:   step", first_step(rows, "train_inferred", 0.99))
    print("  ID test accuracy first >= 99%: step", first_step(rows, "test_inferred_iid", 0.99),
          "(now {:.1%})".format(last["test_inferred_iid"]))
    print("  highest OOD test accuracy:     {:.1%}".format(max(r["test_inferred_ood"] for r in rows)))
    if rates:
        rates.sort()
        print("  steps per second (median):     {:.1f}".format(rates[len(rates) // 2]))
    print("  wrote", os.path.join(args.dir, "curve.csv"))


if __name__ == "__main__":
    main()
