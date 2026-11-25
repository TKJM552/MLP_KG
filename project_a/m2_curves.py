"""Curves for M2 runs: training loss per step (from the log) and accuracy per checkpoint (curve.py).

    python project_a/m2_curves.py --runs r1=saved_models/m2-cpu-r1 r2=saved_models/m2-cpu-r2 r3=saved_models/m2-cpu-r3 \
        --out project_a/results/m2-build

Reads <dir>.log (the tqdm lines "LM: <loss>", one per step), <dir>/checkpoint-*/all_items.json.
Writes <out>/curves.csv, <out>/loss_steps.csv, <out>/curves.png and prints a table.
"""
import argparse
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from project_a.curve import TYPES, load  # noqa: E402

LM = re.compile(r"LM:\s+([0-9.]+):\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)")


def step_losses(log):
    """Loss of each optimizer step. tqdm prints each step's loss before its counter ticks, so take the last
    'LM' value seen for each (epoch, counter) and number steps across epochs."""
    text = open(log, errors="replace").read().replace("\r", "\n")
    out, epoch_base, last_n, seen = [], 0, -1, {}
    for m in LM.finditer(text):
        loss, n, total = float(m.group(1)), int(m.group(2)), int(m.group(3))
        if n < last_n:              # new epoch
            epoch_base += total
        last_n = n
        seen[epoch_base + n] = loss  # loss printed at counter n belongs to step n+1
    return [(s + 1, l) for s, l in sorted(seen.items())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = dict(r.split("=", 1) for r in args.runs)

    rows, losses = [], {}
    for name, d in runs.items():
        for r in load(d):
            rows.append({"run": name, "step": r["step"], **{t: r[t] for t in TYPES}})
        losses[name] = step_losses(d.rstrip("/") + ".log")
    with open(os.path.join(args.out, "curves.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "step"] + TYPES)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "loss_steps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "step", "train_loss"])
        for name, ls in losses.items():
            w.writerows([name, s, l] for s, l in ls)

    print("{:4s} {:>6s} {:>9s} | ".format("run", "step", "loss~") + " ".join("{:>17s}".format(t) for t in TYPES))
    for r in rows:
        ls = [l for s, l in losses[r["run"]] if r["step"] - 50 < s <= r["step"]]
        avg = sum(ls) / len(ls) if ls else float("nan")
        print("{:4s} {:6d} {:9.3f} | ".format(r["run"], r["step"], avg) + " ".join("{:17.3f}".format(r[t]) for t in TYPES))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, ls in losses.items():
        if ls:
            s, l = zip(*ls)
            k = 25
            sm = [sum(l[max(0, i - k):i + 1]) / len(l[max(0, i - k):i + 1]) for i in range(len(l))]
            ax[0].plot(s, sm, label=name)
    ax[0].set(title="training loss (25-step mean)", xlabel="step", ylabel="loss")
    for i, t in enumerate(["id_atomic", "train_inferred"]):
        for name in runs:
            pts = [(r["step"], r[t]) for r in rows if r["run"] == name]
            if pts:
                ax[i + 1].plot(*zip(*pts), marker="o", label=name)
        ax[i + 1].set(title={"id_atomic": "one-hop accuracy (id_atomic)", "train_inferred": "two-hop accuracy (train_inferred)"}[t],
                      xlabel="step", ylim=(0, 1))
    for a in ax:
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "curves.png"), dpi=120)
    print("wrote", os.path.join(args.out, "curves.png"))


if __name__ == "__main__":
    main()
