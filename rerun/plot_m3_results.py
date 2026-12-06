#!/usr/bin/env python3
"""Generate publication-quality figures for the M3 & M3-inv double dissociation.

Reads exclusively from `results/` JSON and CSV artifacts and writes PNGs to
`results/figures/`:
  1. m3_double_dissociation_curves.png
  2. m3_circuit_comparison.png
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np


# Okabe-Ito colorblind-safe palette (consistent with rerun/plot_results.py)
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SLATE = "#2F3640"
C_GRAY = "#7F8C8D"
C_LIGHTGRAY = "#BDC3C7"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 250,
        }
    )


def load_curves_csv(path: Path) -> Dict[str, np.ndarray]:
    rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    cols = [
        "step",
        "eval_loss",
        "id_atomic",
        "ood_atomic",
        "train_inferred",
        "test_inferred_iid",
        "test_inferred_ood",
    ]
    return {c: np.array([float(r[c]) for r in rows], dtype=float) for c in cols}


def plot_m3_double_dissociation_curves(results_dir: Path, out_path: Path) -> None:
    m3_r2 = load_curves_csv(results_dir / "m3" / "R2" / "curves.csv")
    m3_r3 = load_curves_csv(results_dir / "m3" / "R3" / "curves.csv")
    inv_r2 = load_curves_csv(results_dir / "m3_inv" / "R2" / "curves.csv")
    inv_r3 = load_curves_csv(results_dir / "m3_inv" / "R3" / "curves.csv")
    m4 = load_curves_csv(results_dir / "m4" / "curves.csv")
    m2_r2 = load_curves_csv(results_dir / "m2" / "R2" / "curves.csv")

    m4_mask = m4["step"] <= 100000
    m2_mask = m2_r2["step"] <= 100000

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), sharey=True)
    fig.subplots_adjust(wspace=0.14, top=0.77)

    # Order for clean 3x2 top legend
    main_series = [
        (
            "M3-R2: Frozen M4 attn + train MLPs/wte (seed-43)",
            m3_r2["step"] / 1000.0,
            m3_r2,
            C_BLUE,
            "-",
            2.6,
            "o",
            3.6,
            2,
            6,
        ),
        (
            "M3-R3: Frozen rand attn + train MLPs/wte (seed-43)",
            m3_r3["step"] / 1000.0,
            m3_r3,
            C_ORANGE,
            "-",
            2.3,
            "s",
            3.4,
            2,
            5,
        ),
        (
            "M3-inv-R2: Frozen M4 MLPs+wte + train attn (seed-43)",
            inv_r2["step"] / 1000.0,
            inv_r2,
            C_VERMILION,
            "-",
            2.2,
            "^",
            3.6,
            2,
            4,
        ),
        (
            "M3-inv-R3: Frozen rand MLPs+wte + train attn (seed-43)",
            inv_r3["step"] / 1000.0,
            inv_r3,
            C_PURPLE,
            "-",
            2.1,
            "D",
            3.1,
            2,
            4,
        ),
    ]

    ref_series = [
        (
            "M4 ref: Full training from scratch (seed-42, 0–100K)",
            m4["step"][m4_mask] / 1000.0,
            {k: v[m4_mask] for k, v in m4.items()},
            C_SLATE,
            "--",
            1.9,
            3,
        ),
        (
            "M2-R2 ref: Frozen M4 body + train entity rows (seed-43)",
            m2_r2["step"][m2_mask] / 1000.0,
            {k: v[m2_mask] for k, v in m2_r2.items()},
            C_GREEN,
            (0, (4, 2.2)),
            1.8,
            3,
        ),
    ]

    # Panel (a): One-hop atomic accuracy
    for label, xk, d, color, ls, lw, mk, ms, me, zo in main_series:
        ax1.plot(
            xk,
            100.0 * d["id_atomic"],
            color=color,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=ms,
            markevery=me,
            label=label,
            zorder=zo,
        )
    for label, xk, d, color, ls, lw, zo in ref_series:
        ax1.plot(
            xk,
            100.0 * d["id_atomic"],
            color=color,
            ls=ls,
            lw=lw,
            label=label,
            zorder=zo,
        )

    ax1.set_title("(a) One-Hop Atomic Accuracy (id_atomic)")
    ax1.set_xlabel("Training Steps (thousands)")
    ax1.set_ylabel("Exact-Match Accuracy (%)")
    ax1.set_xlim(0.0, 128.0)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylim(-5.0, 107.0)

    # Clean endpoint labels on Panel (a)
    ax1.annotate(
        "M3-R2/R3, M4,\nM3-inv-R2:\n99.7–100%",
        xy=(100.0, 99.9),
        xytext=(103.5, 90.0),
        fontsize=8.1,
        color=C_SLATE,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.8),
    )
    ax1.text(
        102.0,
        64.7,
        "M3-inv-R3:\n64.7%",
        color=C_PURPLE,
        fontsize=8.3,
        fontweight="bold",
        va="center",
    )
    ax1.text(
        102.0,
        41.8,
        "M2-R2:\n41.8%",
        color=C_GREEN,
        fontsize=8.3,
        fontweight="bold",
        va="center",
    )

    # Panel (b): Held-out two-hop generalization
    for label, xk, d, color, ls, lw, mk, ms, me, zo in main_series:
        ax2.plot(
            xk,
            100.0 * d["test_inferred_iid"],
            color=color,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=ms,
            markevery=me,
            label=label,
            zorder=zo,
        )
    for label, xk, d, color, ls, lw, zo in ref_series:
        ax2.plot(
            xk,
            100.0 * d["test_inferred_iid"],
            color=color,
            ls=ls,
            lw=lw,
            label=label,
            zorder=zo,
        )

    ax2.set_title("(b) Held-Out Two-Hop Generalization (test_inferred_iid)")
    ax2.set_xlabel("Training Steps (thousands)")
    ax2.set_xlim(0.0, 130.0)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])

    # Mid-curve contrast callout in open whitespace region
    ax2.annotate(
        "M3-R2 beats M4 scratch\n(82.0% vs. 57.8% @ 40K)",
        xy=(40.0, 82.03),
        xytext=(46.0, 39.0),
        fontsize=8.4,
        color=C_BLUE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_BLUE, alpha=0.95),
    )

    # Clean 100K IID endpoint annotations (all 6 values cleanly separated)
    ax2.annotate(
        "M3-R2: 95.5%",
        xy=(100.0, 95.50),
        xytext=(103.5, 97.5),
        fontsize=8.5,
        color=C_BLUE,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.8),
    )
    ax2.annotate(
        "M4 ref: 88.4%",
        xy=(100.0, 88.37),
        xytext=(103.5, 86.5),
        fontsize=8.4,
        color=C_SLATE,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_SLATE, lw=0.8),
    )
    ax2.annotate(
        "M3-R3: 22.3%",
        xy=(100.0, 22.27),
        xytext=(103.5, 25.0),
        fontsize=8.5,
        color=C_ORANGE,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_ORANGE, lw=0.8),
    )
    # Bottom cluster fanned cleanly with leader lines
    ax2.annotate(
        "M3-inv-R3: 2.8%",
        xy=(100.0, 2.80),
        xytext=(103.5, 13.5),
        fontsize=8.2,
        color=C_PURPLE,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_PURPLE, lw=0.8),
    )
    ax2.annotate(
        "M3-inv-R2: 2.5%",
        xy=(100.0, 2.47),
        xytext=(103.5, 5.5),
        fontsize=8.2,
        color=C_VERMILION,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_VERMILION, lw=0.8),
    )
    ax2.annotate(
        "M2-R2: 2.1%",
        xy=(100.0, 2.13),
        xytext=(103.5, -2.2),
        fontsize=8.2,
        color=C_GREEN,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_GREEN, lw=0.8),
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        edgecolor=C_LIGHTGRAY,
        fontsize=8.9,
        columnspacing=1.5,
    )
    fig.suptitle(
        "M3 vs. M3-inv Double Dissociation on Fresh KG (seed 43, φ = 9.0, 0–100K Steps)",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_m3_circuit_comparison(results_dir: Path, out_path: Path) -> None:
    arms = [
        (
            "M3-R2",
            "M3-R2 (Frozen M4 Attn)\nIID = 95.5%",
            "L1–L4 → L5 routing",
            results_dir / "m3" / "R2" / "circuit_results.json",
            results_dir / "m3" / "R2" / "curves.csv",
        ),
        (
            "M3-R3",
            "M3-R3 (Frozen Rand Attn)\nIID = 22.3%",
            "r1 = 0.00 bypass",
            results_dir / "m3" / "R3" / "circuit_results.json",
            results_dir / "m3" / "R3" / "curves.csv",
        ),
        (
            "M3-inv-R2",
            "M3-inv-R2 (Frozen M4 MLPs+wte)\nIID = 2.5%",
            "Diffuse late memorization",
            results_dir / "m3_inv" / "R2" / "circuit_results.json",
            results_dir / "m3_inv" / "R2" / "curves.csv",
        ),
        (
            "M3-inv-R3",
            "M3-inv-R3 (Frozen Rand MLPs+wte)\nIID = 2.8%",
            "Diffuse partial mem.",
            results_dir / "m3_inv" / "R3" / "circuit_results.json",
            results_dir / "m3_inv" / "R3" / "curves.csv",
        ),
    ]

    layers_desc = [7, 6, 5, 4, 3, 2, 1]
    positions = ["h", "r1", "r2"]
    step_labels = ["12K", "40K", "100K"]
    x = np.arange(len(step_labels))

    def extract_causal_matrix(entry: Dict) -> np.ndarray:
        mat = np.zeros((len(layers_desc), len(positions)), dtype=float)
        ct = entry["summary"]["causal_tracing"]
        for i, layer in enumerate(layers_desc):
            for j, pos in enumerate(positions):
                mat[i, j] = ct[pos]["mrr_drop"][str(layer)]
        return mat

    fig = plt.figure(figsize=(15.0, 8.6))
    gs = gridspec.GridSpec(
        2,
        5,
        height_ratios=[1.05, 1.38],
        width_ratios=[1.0, 1.0, 1.0, 1.0, 0.085],
        hspace=0.40,
        wspace=0.22,
        top=0.81,
        bottom=0.06,
    )

    top_axes: List[plt.Axes] = []
    im_ref = None

    for col, (short_name, col_title, hm_subtitle, cpath, curve_path) in enumerate(arms):
        with open(cpath, "r", encoding="utf-8") as f:
            cdata = json.load(f)
        by_step = {int(r["name"].split("-")[-1]): r for r in cdata["results"]}
        steps = [12000, 40000, 100000]

        base_acc = [by_step[s]["summary"]["baseline_top1_acc"] for s in steps]
        b_l5 = [by_step[s]["summary"]["logit_lens"]["b_pos1_mrr"]["5"] for s in steps]
        r2_l5 = [by_step[s]["summary"]["logit_lens"]["r2_pos2_mrr"]["5"] for s in steps]

        # Top row subplot
        ax_top = fig.add_subplot(gs[0, col], sharey=top_axes[0] if top_axes else None)
        top_axes.append(ax_top)

        ax_top.plot(
            x,
            base_acc,
            color=C_GRAY,
            lw=1.7,
            ls=":",
            marker="x",
            ms=6.5,
            label="Baseline top-1 acc (train_inferred, n=300)",
            zorder=2,
        )
        ax_top.plot(
            x,
            b_l5,
            color=C_GREEN,
            lw=2.3,
            marker="o",
            ms=6.2,
            label="Logit Lens: b MRR at S[5, r1]",
            zorder=4,
        )
        ax_top.plot(
            x,
            r2_l5,
            color=C_BLUE,
            lw=2.5,
            marker="s",
            ms=6.2,
            label="Logit Lens: r2 MRR at S[5, r2]",
            zorder=5,
        )

        # Clean, arm-specific numeric annotations at 100K (and key milestones)
        if short_name == "M3-R2":
            ax_top.text(2.0, 0.999 + 0.04, "1.00", ha="center", va="bottom", fontsize=8.1, color=C_GREEN, fontweight="bold")
            ax_top.text(2.0, 0.636 + 0.05, "0.64", ha="center", va="bottom", fontsize=8.3, color=C_BLUE, fontweight="bold")
            ax_top.text(1.0, 0.061 + 0.05, "0.06", ha="center", va="bottom", fontsize=7.9, color=C_BLUE)
        elif short_name == "M3-R3":
            ax_top.text(2.0, 0.983 - 0.05, "0.98", ha="center", va="top", fontsize=8.1, color=C_GREEN, fontweight="bold")
            ax_top.text(2.0, 0.088 + 0.05, "0.09", ha="center", va="bottom", fontsize=8.3, color=C_BLUE, fontweight="bold")
        elif short_name == "M3-inv-R2":
            ax_top.text(2.0, 1.000 + 0.04, "1.00", ha="center", va="bottom", fontsize=8.0, color=C_GRAY, fontweight="bold")
            ax_top.text(2.0, 0.498 + 0.05, "0.50", ha="center", va="bottom", fontsize=8.1, color=C_GREEN, fontweight="bold")
            ax_top.text(2.0, 0.018 + 0.05, "0.02", ha="center", va="bottom", fontsize=8.3, color=C_BLUE, fontweight="bold")
        elif short_name == "M3-inv-R3":
            ax_top.text(2.0, 0.710 + 0.05, "0.71", ha="center", va="bottom", fontsize=8.0, color=C_GRAY, fontweight="bold")
            ax_top.text(2.0, 0.360 + 0.05, "0.36", ha="center", va="bottom", fontsize=8.1, color=C_GREEN, fontweight="bold")
            ax_top.text(2.0, 0.007 + 0.05, "0.01", ha="center", va="bottom", fontsize=8.3, color=C_BLUE, fontweight="bold")

        ax_top.set_xticks(x)
        ax_top.set_xticklabels(step_labels, fontsize=9.0)
        ax_top.set_xlim(-0.22, 2.25)
        ax_top.set_ylim(-0.08, 1.15)
        ax_top.set_title(col_title, fontsize=9.6, fontweight="bold", pad=8)
        if col == 0:
            ax_top.set_ylabel("Layer-5 MRR / Acc")
        else:
            plt.setp(ax_top.get_yticklabels(), visible=False)

        # Bottom row subplot: 100K causal tracing heatmap
        ax_bot = fig.add_subplot(gs[1, col])
        mat = extract_causal_matrix(by_step[100000])
        im = ax_bot.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
        im_ref = im

        ax_bot.grid(False)
        ax_bot.spines["top"].set_visible(True)
        ax_bot.spines["right"].set_visible(True)
        ax_bot.set_xticks(range(len(positions)))
        ax_bot.set_xticklabels(positions, fontsize=9.6, fontweight="bold")
        ax_bot.set_yticks(range(len(layers_desc)))
        if col == 0:
            ax_bot.set_yticklabels([f"L{l}" for l in layers_desc], fontsize=9.2)
            ax_bot.set_ylabel("Transformer Layer (100K)")
        else:
            ax_bot.set_yticklabels([])
        ax_bot.set_title(f"100K Causal Drop\n({hm_subtitle})", fontsize=9.8, fontweight="bold", pad=7)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                color = "white" if val > 0.56 else "#111111"
                bold_cell = (
                    (short_name == "M3-R2" and j == 1 and layers_desc[i] in (1, 2, 3, 4))
                    or (short_name == "M3-R3" and j == 1)
                )
                ax_bot.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    color=color,
                    fontweight="bold" if bold_cell else "normal",
                )

    # Shared colorbar on bottom row right
    cax = fig.add_subplot(gs[1, 4])
    cb = fig.colorbar(im_ref, cax=cax)
    cb.set_label("Causal Tracing MRR Drop", fontsize=9.2)
    cb.ax.tick_params(labelsize=8.6)

    # Shared legend for top row
    handles, labels = top_axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.48, 0.93),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        edgecolor=C_LIGHTGRAY,
        fontsize=9.1,
    )

    fig.suptitle(
        "M3 vs. M3-inv Circuit Analysis (train_inferred, n=300): Layer-5 Logit Lens & 100K Causal Tracing",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Generate M3 & M3-inv double-dissociation figures.")
    p.add_argument("--results_dir", type=Path, default=repo_root / "results")
    p.add_argument("--out_dir", type=Path, default=repo_root / "results" / "figures")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    outputs = [
        ("m3_double_dissociation_curves.png", plot_m3_double_dissociation_curves),
        ("m3_circuit_comparison.png", plot_m3_circuit_comparison),
    ]
    for filename, fn in outputs:
        out_path = args.out_dir / filename
        fn(args.results_dir, out_path)
        size_kb = os.path.getsize(out_path) / 1024.0
        print(f"[plot_m3_results] Wrote {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
