"""Plots and summary numbers for M1 check 1 (Wang et al. 2024, §3.3, Fig. 4 and Fig. 9), from the output of
project_a/causal_tracing_composition.py. Same definitions as visualization.ipynb:
  MRR             = mean over examples of 1 / (rank + 1)                 (keys containing "rank")
  causal strength = 1 - mean over examples of [rank after corruption == 0] (keys h_L, r1_L, r2_L)
                    i.e. the share of examples where swapping in the corrupted state at (layer L, position)
                    changes the model's top-1 answer.

    python project_a/m1_circuit_plots.py --dir project_a/results/m4-phi9/m1-circuit --curve project_a/results/m4-phi9/curve.csv
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

POS = ["h", "r1", "r2"]
LAYERS = range(1, 8)


def summarise(examples):
    keys = examples[0].keys()
    out = {}
    for k in keys:
        v = np.array([e[k] for e in examples])
        out[k] = float(np.mean(1 / (v + 1))) if "rank" in k else float(1 - np.mean(v == 0))
    out["accuracy"] = float(np.mean(np.array([e["rank_before"] for e in examples]) == 0))
    return out


def strength_matrix(s):
    return np.array([[s["{}_{}".format(p, L)] for p in POS] for L in LAYERS])


def heatmap(ax, mat, title):
    cmap = mcolors.LinearSegmentedColormap.from_list("orange_green", ["orange", "white", "green"], N=256)
    norm = mcolors.TwoSlopeNorm(vmin=-1.0, vmax=1.0, vcenter=0)
    im = ax.matshow(mat, cmap=cmap, norm=norm)
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, "{:.2f}".format(v), ha="center", va="center", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(["$h$", "$r_1$", "$r_2$"], fontsize=12)
    ax.set_yticks(range(7)); ax.set_yticklabels(["Layer {}".format(L) for L in LAYERS], fontsize=9)
    ax.set_title(title, fontsize=10, pad=24)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--curve", required=True)
    ap.add_argument("--start", type=int, default=12000, help="'start of grokking' = training accuracy saturated")
    a = ap.parse_args()

    results = json.load(open(os.path.join(a.dir, "causal_tracing.json")))
    names = json.load(open(os.path.join(a.dir, "causal_tracing.json.checkpoints.json")))
    steps = [int(n.split("-")[1]) for n in names]
    S = {st: summarise(ex) for st, ex in zip(steps, results)}
    idtest = {int(r["step"]): float(r["test_inferred_iid"]) for r in csv.DictReader(open(a.curve))}

    summary = {}
    for st in steps:
        s = S[st]
        summary[st] = {
            "n_examples": len(results[steps.index(st)]),
            "sanity_accuracy_train_inferred": s["accuracy"],
            "id_test_accuracy": idtest.get(st),
            "mrr_b_at_r1_by_layer": {L: s["b_rank_pos1_{}".format(L)] for L in LAYERS},
            "mrr_r2_at_r2_by_layer": {L: s["r2_rank_pos2_{}".format(L)] for L in LAYERS},
            "causal_strength": {p: {L: s["{}_{}".format(p, L)] for L in LAYERS} for p in POS},
        }
    json.dump(summary, open(os.path.join(a.dir, "summary.json"), "w"), indent=1)

    # 1-2. logit lens by layer, one line per checkpoint
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(steps)))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in [(axs[0], "b_rank_pos1_{}", "MRR of bridge entity $b$ at the $r_1$ position"),
                           (axs[1], "r2_rank_pos2_{}", "MRR of $r_2$ at the $r_2$ position")]:
        for c, st in zip(cols, steps):
            ax.plot(list(LAYERS), [S[st][key.format(L)] for L in LAYERS], "o-", color=c, label="step {:,}".format(st))
        ax.set_xlabel("layer (logit lens)"); ax.set_ylim(-0.02, 1.02); ax.set_title(title, fontsize=10); ax.grid(alpha=0.3)
    axs[1].legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(a.dir, "logit_lens_by_layer.png"), dpi=150); plt.close(fig)

    # 3. Fig. 4(c) style: layer 5 over training
    x = np.array(steps) / 1e5
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(x, [S[s]["b_rank_pos1_5"] for s in steps], "o-", label="MRR($b$) at $S[5, r_1]$", lw=2)
    ax.plot(x, [S[s]["r2_rank_pos2_5"] for s in steps], "o-", label="MRR($r_2$) at $S[5, r_2]$", lw=2)
    cs = sorted(idtest)
    ax.plot(np.array(cs) / 1e5, [idtest[c] for c in cs], "--", label="Test (ID)", color="green")
    ax.axvline(a.start / 1e5, color="grey", lw=0.8); ax.text(a.start / 1e5, 1.03, " training saturates", fontsize=8)
    ax.set_xlabel("Optimization step (1e5)"); ax.set_ylim(-0.02, 1.08); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(a.dir, "fig4c_layer5_over_training.png"), dpi=150); plt.close(fig)

    # 4. causal-strength maps per checkpoint
    fig, axs = plt.subplots(1, len(steps), figsize=(2.6 * len(steps), 4.2), squeeze=False); axs = axs[0]
    for ax, st in zip(axs, steps):
        im = heatmap(ax, strength_matrix(S[st]), "step {:,}".format(st))
    fig.colorbar(im, ax=axs, fraction=0.02)
    fig.savefig(os.path.join(a.dir, "causal_strength_by_checkpoint.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # 5. Fig. 9 style: start, change, end
    end = max(steps)
    fig, axs = plt.subplots(1, 3, figsize=(9, 4.2))
    heatmap(axs[0], strength_matrix(S[a.start]), "start: step {:,}".format(a.start))
    heatmap(axs[1], strength_matrix(S[end]) - strength_matrix(S[a.start]), "change")
    im = heatmap(axs[2], strength_matrix(S[end]), "end: step {:,}".format(end))
    fig.colorbar(im, ax=axs, fraction=0.03)
    fig.savefig(os.path.join(a.dir, "fig9_start_change_end.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    for st in steps:
        s = summary[st]
        print("step {:>6}: sanity acc {:.3f} | ID test {} | MRR(b)@S[L,r1] L1..7 {} | MRR(r2)@S[L,r2] {}".format(
            st, s["sanity_accuracy_train_inferred"], s["id_test_accuracy"],
            " ".join("{:.2f}".format(v) for v in s["mrr_b_at_r1_by_layer"].values()),
            " ".join("{:.2f}".format(v) for v in s["mrr_r2_at_r2_by_layer"].values())))
    for st in steps:
        print("causal strength step {} (rows layer 1..7, cols h r1 r2):".format(st))
        print(np.array2string(strength_matrix(S[st]), precision=2, suppress_small=True))


if __name__ == "__main__":
    main()
