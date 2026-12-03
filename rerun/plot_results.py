#!/usr/bin/env python3
"""Generate publication-quality figures for the clean M4 + M2 rerun.

Reads exclusively from `results/` JSON and CSV artifacts and writes PNGs to
`results/figures/`:
  1. m4_grokking_curve.png
  2. m4_circuit_replication.png
  3. m2_curves_r1_r2_r3.png
  4. m2_entity_alignment.png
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
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


# Okabe-Ito colorblind-safe palette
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
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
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
    out: Dict[str, np.ndarray] = {}
    for c in cols:
        out[c] = np.array([float(r[c]) for r in rows], dtype=float)
    return out


def load_train_loss_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    steps, losses = [], []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tl = float(row["train_loss"])
            if tl >= 0.0:
                steps.append(float(row["global_step"]))
                losses.append(tl)
    return np.array(steps, dtype=float), np.array(losses, dtype=float)


def plot_m4_grokking_curve(results_dir: Path, out_path: Path) -> None:
    m4 = load_curves_csv(results_dir / "m4" / "curves.csv")
    tl_steps, tl_vals = load_train_loss_csv(
        results_dir / "m4" / "training_progress_scores.csv"
    )
    steps_k = m4["step"] / 1000.0

    fig = plt.figure(figsize=(9.8, 6.4))
    gs = gridspec.GridSpec(2, 1, height_ratios=[2.45, 1.05], hspace=0.14)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    # Top panel: accuracy curves (%)
    ax1.plot(
        steps_k,
        100.0 * m4["id_atomic"],
        color=C_GREEN,
        lw=1.9,
        label="id_atomic (1-hop ID, n=3,000)",
        zorder=3,
    )
    ax1.plot(
        steps_k,
        100.0 * m4["ood_atomic"],
        color=C_ORANGE,
        lw=1.9,
        ls="--",
        label="ood_atomic (1-hop OOD, n=2,000)",
        zorder=3,
    )
    ax1.plot(
        steps_k,
        100.0 * m4["train_inferred"],
        color=C_PURPLE,
        lw=1.8,
        ls="-.",
        label="train_inferred (2-hop train, n=3,000)",
        zorder=3,
    )
    ax1.plot(
        steps_k,
        100.0 * m4["test_inferred_iid"],
        color=C_BLUE,
        lw=2.7,
        marker="o",
        ms=3.5,
        markevery=2,
        label="test_inferred_iid (2-hop held-out ID, n=3,000)",
        zorder=5,
    )
    ax1.plot(
        steps_k,
        100.0 * m4["test_inferred_ood"],
        color=C_VERMILION,
        lw=1.9,
        label="test_inferred_ood (2-hop OOD, n=2,078)",
        zorder=4,
    )

    # Milestone guides & annotations
    ax1.axvline(12.0, color=C_GRAY, lw=1.0, ls=":", alpha=0.75)
    ax1.axvline(160.0, color=C_LIGHTGRAY, lw=1.0, ls=":", alpha=0.9)
    ax1.text(
        162.5,
        14.0,
        "clean resume\n(160K)",
        fontsize=8.2,
        color=C_GRAY,
        va="bottom",
    )

    # Specific milestone callouts
    ax1.annotate(
        "12K: memorized\n(99.6% ID, 13.3% IID)",
        xy=(12.0, 13.33),
        xytext=(24.0, 19.0),
        fontsize=8.5,
        color=C_SLATE,
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_LIGHTGRAY, alpha=0.92),
    )
    ax1.annotate(
        "110K: 90.1% IID",
        xy=(110.0, 90.07),
        xytext=(120.0, 74.0),
        fontsize=8.5,
        color=C_BLUE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_BLUE, alpha=0.92),
    )
    ax1.annotate(
        "300K: 98.4% IID",
        xy=(300.0, 98.43),
        xytext=(248.0, 81.0),
        fontsize=8.8,
        color=C_BLUE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_BLUE, alpha=0.95),
    )

    ax1.set_ylim(-3.5, 106.0)
    ax1.set_xlim(0.0, 306.0)
    ax1.set_ylabel("Exact-Match Accuracy (%)")
    ax1.set_title(
        "M4 Grokking Curve: 8-Layer GPT-2 on Composition KG (seed 42, φ = 9.0, wd = 0.1)"
    )
    ax1.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.43),
        frameon=True,
        framealpha=0.94,
        edgecolor=C_LIGHTGRAY,
    )
    plt.setp(ax1.get_xticklabels(), visible=False)

    # Bottom panel: eval_loss (left axis) + train_loss (right axis)
    l1 = ax2.plot(
        steps_k,
        m4["eval_loss"],
        color=C_VERMILION,
        lw=2.1,
        marker="s",
        ms=2.8,
        markevery=3,
        label="eval_loss (valid.json / OOD 2-hop)",
    )
    ax2.set_ylabel("Eval Loss (OOD)", color=C_VERMILION)
    ax2.tick_params(axis="y", labelcolor=C_VERMILION)
    ax2.set_ylim(3.6, 7.35)
    ax2.set_xlabel("Training Steps (thousands)")
    ax2.axvline(12.0, color=C_GRAY, lw=1.0, ls=":", alpha=0.75)
    ax2.axvline(160.0, color=C_LIGHTGRAY, lw=1.0, ls=":", alpha=0.9)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    l2 = ax2_r.plot(
        tl_steps / 1000.0,
        tl_vals,
        color=C_SLATE,
        lw=1.4,
        alpha=0.8,
        label="train_loss (epoch mean)",
    )
    ax2_r.set_ylabel("Train Loss", color=C_SLATE)
    ax2_r.tick_params(axis="y", labelcolor=C_SLATE)
    ax2_r.set_ylim(-0.2, 5.0)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(
        lines,
        labels,
        loc="center right",
        bbox_to_anchor=(0.99, 0.56),
        frameon=True,
        framealpha=0.92,
        edgecolor=C_LIGHTGRAY,
        fontsize=8.6,
    )

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_m4_circuit_replication(results_dir: Path, out_path: Path) -> None:
    with open(results_dir / "m4" / "circuit_results.json", "r", encoding="utf-8") as f:
        cdata = json.load(f)
    m4 = load_curves_csv(results_dir / "m4" / "curves.csv")
    iid_by_step = {int(s): float(v) for s, v in zip(m4["step"], m4["test_inferred_iid"])}

    ckpts = cdata["results"]
    steps = [int(r["name"].split("-")[-1]) for r in ckpts]
    x = np.arange(len(steps))

    b_l5 = [r["summary"]["logit_lens"]["b_pos1_mrr"]["5"] for r in ckpts]
    r2_l5 = [r["summary"]["logit_lens"]["r2_pos2_mrr"]["5"] for r in ckpts]
    r1_drop_l5 = [r["summary"]["causal_tracing"]["r1"]["mrr_drop"]["5"] for r in ckpts]
    base_acc = [r["summary"]["baseline_top1_acc"] for r in ckpts]

    # Build 7x3 matrices (layers 7 down to 1 so layer 1 is at bottom)
    layers_desc = [7, 6, 5, 4, 3, 2, 1]
    positions = ["h", "r1", "r2"]

    def extract_matrix(entry: Dict) -> np.ndarray:
        mat = np.zeros((len(layers_desc), len(positions)), dtype=float)
        ct = entry["summary"]["causal_tracing"]
        for i, layer in enumerate(layers_desc):
            for j, pos in enumerate(positions):
                mat[i, j] = ct[pos]["mrr_drop"][str(layer)]
        return mat

    by_step = {int(r["name"].split("-")[-1]): r for r in ckpts}
    mat_12k = extract_matrix(by_step[12000])
    mat_300k = extract_matrix(by_step[300000])
    mat_delta = mat_300k - mat_12k

    fig = plt.figure(figsize=(14.0, 5.4))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.52], wspace=0.24)

    # Panel (a): Layer-5 circuit emergence
    ax_a = fig.add_subplot(outer[0])
    ax_a.plot(
        x,
        base_acc,
        color=C_GRAY,
        lw=1.5,
        ls=":",
        marker="x",
        ms=6,
        label="Baseline top-1 acc (train_inferred, n=300)",
        zorder=2,
    )
    ax_a.plot(
        x,
        b_l5,
        color=C_GREEN,
        lw=2.3,
        marker="o",
        ms=6.5,
        label="Logit Lens: b MRR at S[5, r1]",
        zorder=4,
    )
    ax_a.plot(
        x,
        r2_l5,
        color=C_BLUE,
        lw=2.5,
        marker="s",
        ms=6.5,
        label="Logit Lens: r2 MRR at S[5, r2]",
        zorder=5,
    )
    ax_a.plot(
        x,
        r1_drop_l5,
        color=C_VERMILION,
        lw=2.5,
        marker="D",
        ms=6.2,
        label="Causal Tracing: S[5, r1] MRR drop",
        zorder=5,
    )

    # Annotate key points cleanly
    for idx in range(len(steps)):
        if idx >= 1:
            ax_a.text(
                x[idx],
                r1_drop_l5[idx] + (0.04 if idx < 5 else 0.035),
                f"{r1_drop_l5[idx]:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=C_VERMILION,
                fontweight="bold",
            )
        if idx in (2, 3, 5):
            if idx == 2:
                dy, va, dx = -0.055, "top", 0.0
            elif idx == 3:
                dy, va, dx = 0.04, "bottom", -0.05
            else:
                dy, va, dx = -0.065, "top", 0.0
            ax_a.text(
                x[idx] + dx,
                r2_l5[idx] + dy,
                f"{r2_l5[idx]:.2f}",
                ha="center",
                va=va,
                fontsize=8.2,
                color=C_BLUE,
                fontweight="bold",
            )

    def fmt_base(ba: float) -> str:
        pct = 100.0 * ba
        if pct >= 99.95:
            return "100%"
        return f"{pct:.1f}%"

    tick_labels = [
        f"{s // 1000}K\nbase {fmt_base(ba)}\nIID {100*iid_by_step[s]:.1f}%"
        for s, ba in zip(steps, base_acc)
    ]
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(tick_labels, fontsize=8.3)
    ax_a.set_ylim(-0.10, 1.12)
    ax_a.set_ylabel("MRR / MRR Drop / Accuracy")
    ax_a.set_title("(a) Layer-5 Circuit Emergence Across Training")
    ax_a.legend(
        loc="center left",
        bbox_to_anchor=(0.01, 0.56),
        frameon=True,
        framealpha=0.93,
        edgecolor=C_LIGHTGRAY,
        fontsize=8.3,
    )

    # Panel (b): 3 heatmaps (12K, 300K, Delta) + well-separated colorbars
    inner = gridspec.GridSpecFromSubplotSpec(
        1,
        6,
        subplot_spec=outer[1],
        width_ratios=[1.0, 1.0, 0.10, 0.42, 1.0, 0.10],
        wspace=0.14,
    )
    ax_h1 = fig.add_subplot(inner[0])
    ax_h2 = fig.add_subplot(inner[1])
    cax_seq = fig.add_subplot(inner[2])
    ax_h3 = fig.add_subplot(inner[4])
    cax_div = fig.add_subplot(inner[5])

    im1 = ax_h1.imshow(mat_12k, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    im2 = ax_h2.imshow(mat_300k, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    im3 = ax_h3.imshow(mat_delta, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")

    heatmap_specs = [
        (ax_h1, mat_12k, "12K\n(Memorized)", False),
        (ax_h2, mat_300k, "300K\n(Grokked)", False),
        (ax_h3, mat_delta, "Δ (300K − 12K)\nCircuit Shift", True),
    ]
    for ax_h, mat, title, is_delta in heatmap_specs:
        ax_h.grid(False)
        ax_h.spines["top"].set_visible(True)
        ax_h.spines["right"].set_visible(True)
        ax_h.set_xticks(range(len(positions)))
        ax_h.set_xticklabels(positions, fontsize=9.5, fontweight="bold")
        ax_h.set_yticks(range(len(layers_desc)))
        if ax_h is ax_h1:
            ax_h.set_yticklabels([f"L{l}" for l in layers_desc], fontsize=9.2)
            ax_h.set_ylabel("Transformer Layer")
        else:
            ax_h.set_yticklabels([])
        ax_h.set_title(title, fontsize=10.2, fontweight="bold", pad=8)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if is_delta:
                    txt = f"{val:+.2f}"
                    color = "white" if abs(val) > 0.36 else "#111111"
                else:
                    txt = f"{val:.2f}"
                    color = "white" if val > 0.58 else "#111111"
                ax_h.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=8.3,
                    color=color,
                    fontweight="bold" if (is_delta and abs(val) > 0.25) else "normal",
                )

    cb1 = fig.colorbar(im2, cax=cax_seq)
    cb1.set_label("MRR drop", fontsize=8.8)
    cb1.ax.tick_params(labelsize=8.2)

    cb2 = fig.colorbar(im3, cax=cax_div)
    cb2.set_label("Δ MRR drop", fontsize=8.8)
    cb2.ax.tick_params(labelsize=8.2)

    fig.suptitle(
        "M4 Circuit Replication (Wang et al., 2024): Logit Lens & Causal Tracing (train_inferred, n=300)",
        fontsize=12.2,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_m2_curves(results_dir: Path, out_path: Path) -> None:
    r1 = load_curves_csv(results_dir / "m2" / "R1" / "curves.csv")
    r2 = load_curves_csv(results_dir / "m2" / "R2" / "curves.csv")
    r3 = load_curves_csv(results_dir / "m2" / "R3" / "curves.csv")
    m4 = load_curves_csv(results_dir / "m4" / "curves.csv")

    m4_mask = m4["step"] <= 100000
    m4_steps_k = m4["step"][m4_mask] / 1000.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), sharey=True)
    fig.subplots_adjust(wspace=0.14, top=0.80)

    series = [
        ("R1: Frozen M4 body + seed-42 (same graph)", r1["step"] / 1000.0, r1, C_BLUE, "-", 2.4),
        ("R2: Frozen M4 body + seed-43 (fresh graph)", r2["step"] / 1000.0, r2, C_ORANGE, "-", 2.3),
        ("R3: Frozen random body + seed-42", r3["step"] / 1000.0, r3, C_VERMILION, "-", 2.1),
    ]

    # Panel 1: id_atomic
    for label, xk, d, color, ls, lw in series:
        ax1.plot(xk, 100.0 * d["id_atomic"], color=color, ls=ls, lw=lw, label=label)
    ax1.plot(
        m4_steps_k,
        100.0 * m4["id_atomic"][m4_mask],
        color=C_SLATE,
        ls="--",
        lw=1.9,
        label="M4: Full training from scratch (seed-42, 0–100K)",
    )
    ax1.set_title("(a) One-Hop Atomic Accuracy (id_atomic)")
    ax1.set_xlabel("Training Steps (thousands)")
    ax1.set_ylabel("Exact-Match Accuracy (%)")
    ax1.set_xlim(0.0, 114.0)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylim(-3.5, 106.0)

    # Endpoint annotations (Panel 1)
    ax1.text(101.5, 100.0, "100%", color=C_BLUE, fontsize=8.5, fontweight="bold", va="center")
    ax1.text(101.5, 41.8, "41.8%", color=C_ORANGE, fontsize=8.5, fontweight="bold", va="center")
    ax1.text(101.5, 2.5, "1.7%", color=C_VERMILION, fontsize=8.5, fontweight="bold", va="center")

    # Zoomed inset for early dynamics (0-15K) in Panel 1
    ax_ins = ax1.inset_axes([0.36, 0.48, 0.54, 0.40])
    for _, xk, d, color, ls, lw in series:
        m = xk <= 15.0
        ax_ins.plot(xk[m], 100.0 * d["id_atomic"][m], color=color, ls=ls, lw=1.9)
    m4_early = m4["step"] <= 16000
    ax_ins.plot(
        m4["step"][m4_early] / 1000.0,
        100.0 * m4["id_atomic"][m4_early],
        color=C_SLATE,
        ls="--",
        lw=1.6,
    )
    ax_ins.set_xlim(0.0, 15.0)
    ax_ins.set_ylim(-4.0, 105.0)
    ax_ins.set_xticks([0, 3, 6, 10, 15])
    ax_ins.set_yticks([0, 50, 100])
    ax_ins.tick_params(labelsize=8.0)
    ax_ins.set_title("Early zoom (0–15K steps)", fontsize=8.5, fontweight="bold", pad=3)
    ax_ins.grid(True, alpha=0.25, ls="--")
    for sp in ("top", "right"):
        ax_ins.spines[sp].set_visible(False)

    # Panel 2: test_inferred_iid
    for label, xk, d, color, ls, lw in series:
        ax2.plot(xk, 100.0 * d["test_inferred_iid"], color=color, ls=ls, lw=lw, label=label)
    ax2.plot(
        m4_steps_k,
        100.0 * m4["test_inferred_iid"][m4_mask],
        color=C_SLATE,
        ls="--",
        lw=1.9,
        label="M4: Full training from scratch (seed-42, 0–100K)",
    )
    ax2.set_title("(b) Held-Out Two-Hop Generalization (test_inferred_iid)")
    ax2.set_xlabel("Training Steps (thousands)")
    ax2.set_xlim(0.0, 114.0)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])

    # Callouts in Panel 2
    ax2.annotate(
        "R1: 94.1% @ 3.5K\n98.4% @ 5K",
        xy=(4.0, 96.9),
        xytext=(14.0, 74.0),
        fontsize=8.6,
        color=C_BLUE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_BLUE, alpha=0.93),
    )
    ax2.annotate(
        "M4 scratch @ 100K: 88.4%\n(reaches 98.4% at 300K)",
        xy=(100.0, 88.37),
        xytext=(43.0, 44.0),
        fontsize=8.4,
        color=C_SLATE,
        arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_LIGHTGRAY, alpha=0.94),
    )
    ax2.text(101.5, 99.7, "99.7%", color=C_BLUE, fontsize=8.5, fontweight="bold", va="center")
    ax2.text(101.5, 88.4, "88.4%", color=C_SLATE, fontsize=8.3, fontweight="bold", va="center")
    ax2.text(101.5, 4.8, "2.1%", color=C_ORANGE, fontsize=8.5, fontweight="bold", va="center")
    ax2.text(101.5, -1.2, "1.0%", color=C_VERMILION, fontsize=8.5, fontweight="bold", va="center")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        edgecolor=C_LIGHTGRAY,
        fontsize=9.2,
    )
    fig.suptitle(
        "M2 Frozen-Body Entity-Only Training (1.54M / 97.78M Params Trainable): R1 vs. R2 vs. R3",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_m2_entity_alignment(results_dir: Path, out_path: Path) -> None:
    with open(
        results_dir / "m2" / "entity_row_alignment.json", "r", encoding="utf-8"
    ) as f:
        align = json.load(f)

    pairs = align["pairs"]
    norms = align["l2_norms"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.6))
    fig.subplots_adjust(wspace=0.32, top=0.83)

    # Panel (a): Same-entity vs Off-diagonal cosine similarity with M4 (300K)
    arms = ["R1 vs M4\n(same graph)", "R2 vs M4\n(fresh graph)", "R3 vs M4\n(rand body)"]
    pair_keys = ["R1_vs_M4", "R2_vs_M4", "R3_vs_M4"]
    x = np.arange(len(arms))
    w = 0.35

    same_means = [pairs[k]["mean_same_entity_cosine"] for k in pair_keys]
    same_stds = [pairs[k]["std_same_entity_cosine"] for k in pair_keys]
    off_means = [pairs[k]["mean_off_diag_cosine"] for k in pair_keys]
    off_stds = [pairs[k]["std_off_diag_cosine"] for k in pair_keys]

    b1 = ax1.bar(
        x - w / 2,
        same_means,
        w,
        yerr=same_stds,
        capsize=4,
        color=C_BLUE,
        edgecolor="white",
        label="Same-entity (diag)",
        zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2,
        off_means,
        w,
        yerr=off_stds,
        capsize=4,
        color=C_LIGHTGRAY,
        edgecolor=C_GRAY,
        label="Off-diagonal",
        zorder=3,
    )
    ax1.axhline(0.0, color=C_SLATE, lw=0.8)
    for rect, val, sd in zip(b1, same_means, same_stds):
        y_txt = val + sd + 0.03 if val >= 0 else val - sd - 0.035
        va = "bottom" if val >= 0 else "top"
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            y_txt,
            f"{val:.3f}",
            ha="center",
            va=va,
            fontsize=8.6,
            fontweight="bold",
            color=C_BLUE if val > 0.5 else C_SLATE,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, fontsize=8.8)
    ax1.set_ylim(-0.15, 1.03)
    ax1.set_ylabel("Cosine Similarity (±1 SD)")
    ax1.set_title("(a) Cosine Similarity vs. M4", fontsize=10.8)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor=C_LIGHTGRAY, fontsize=8.3)

    # Panel (b): Top-1 Nearest-Neighbor Identity Recovery (%)
    nn_pcts = [pairs[k]["top1_nn_pct"] for k in pair_keys]
    nn_counts = [pairs[k]["top1_nn_matches"] for k in pair_keys]
    bar_colors = [C_BLUE, C_ORANGE, C_VERMILION]
    bars_nn = ax2.bar(x, nn_pcts, width=0.52, color=bar_colors, edgecolor="white", zorder=3)
    ax2.axhline(0.05, color=C_GRAY, ls="--", lw=1.0, label="Chance = 0.05% (1/2,000)")
    for rect, pct, cnt in zip(bars_nn, nn_pcts, nn_counts):
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            pct + 2.5,
            f"{pct:.2f}%\n({cnt}/2000)",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=C_SLATE,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(arms, fontsize=8.8)
    ax2.set_ylim(0.0, 118.0)
    ax2.set_ylabel("Top-1 NN Match Rate (%)")
    ax2.set_title("(b) Top-1 NN Match vs. M4 (n=2,000)", fontsize=10.8)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor=C_LIGHTGRAY, fontsize=8.3)

    # Panel (c): Mean Entity-Row L2 Norms
    norm_keys = ["init_rows_seed0", "M4_300K", "R1_100K", "R2_100K", "R3_100K"]
    norm_labels = ["Init\n(seed 0)", "M4\n(300K)", "R1\n(100K)", "R2\n(100K)", "R3\n(100K)"]
    norm_colors = [C_LIGHTGRAY, C_SLATE, C_BLUE, C_ORANGE, C_VERMILION]
    n_means = [norms[k]["mean_l2_norm"] for k in norm_keys]
    n_stds = [norms[k]["std_l2_norm"] for k in norm_keys]
    x3 = np.arange(len(norm_keys))

    bars_n = ax3.bar(
        x3,
        n_means,
        width=0.58,
        yerr=n_stds,
        capsize=4,
        color=norm_colors,
        edgecolor="white",
        zorder=3,
    )
    ax3.axhline(
        norms["M4_300K"]["mean_l2_norm"],
        color=C_SLATE,
        ls=":",
        lw=1.1,
        alpha=0.8,
        label="M4 300K norm (0.733)",
    )
    for rect, val, sd in zip(bars_n, n_means, n_stds):
        ax3.text(
            rect.get_x() + rect.get_width() / 2,
            val + sd + 0.06,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=C_SLATE,
        )
    ax3.set_xticks(x3)
    ax3.set_xticklabels(norm_labels, fontsize=8.6)
    ax3.set_ylim(0.0, 2.75)
    ax3.set_ylabel("Mean Row L2 Norm (±1 SD)")
    ax3.set_title("(c) Learned Entity-Row L2 Norms", fontsize=10.8)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor=C_LIGHTGRAY, fontsize=8.3)

    fig.suptitle(
        "M2 Entity-Row Geometric Alignment Against M4 (step 100K vs. M4 step 300K, 2,000 tied entity rows)",
        fontsize=11.8,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Generate clean rerun result figures.")
    p.add_argument("--results_dir", type=Path, default=repo_root / "results")
    p.add_argument("--out_dir", type=Path, default=repo_root / "results" / "figures")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    outputs = [
        ("m4_grokking_curve.png", plot_m4_grokking_curve),
        ("m4_circuit_replication.png", plot_m4_circuit_replication),
        ("m2_curves_r1_r2_r3.png", plot_m2_curves),
        ("m2_entity_alignment.png", plot_m2_entity_alignment),
    ]
    for filename, fn in outputs:
        out_path = args.out_dir / filename
        fn(args.results_dir, out_path)
        size_kb = os.path.getsize(out_path) / 1024.0
        print(f"[plot_results] Wrote {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
