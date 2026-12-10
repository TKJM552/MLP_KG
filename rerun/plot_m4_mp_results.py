#!/usr/bin/env python3
"""Generate publication-quality figures for the M4-MP explicit message-passing suite.

Reads derived artifacts from `results/{m4,m4_mp,m4_mp_wd1.0}/` and writes 3 PNGs to
`results/figures/`:
  1. m4_mp_vs_m4_curves.png      -- 3-way M4 vs M4-MP (wd=0.1) vs M4-MP (wd=1.0) curves
  2. m4_mp_telemetry_xray.png    -- Entity norm/rank geometry, role norms, message cosines
  3. m4_mp_circuit_comparison.png -- Two-hop bridge circuit comparison across layers L1-L7
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Okabe-Ito colorblind-safe palette (consistent with plot_results.py & plot_m3_results.py)
C_BLUE = "#0072B2"       # M4-MP (wd=1.0) primary highlight
C_ORANGE = "#E69F00"     # M4-MP (wd=0.1)
C_VERMILION = "#D55E00"  # Accent / M_global / OOD
C_GREEN = "#009E73"      # M_out / 1-hop / secondary accent
C_PURPLE = "#CC79A7"     # Effective rank / secondary cosine
C_SLATE = "#2F3640"      # Clean-slate M4 reference
C_GRAY = "#7F8C8D"
C_LIGHTGRAY = "#BDC3C7"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.3,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.6,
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
        for row in csv.DictReader(f):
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


def load_telemetry_jsonl(path: Path) -> Dict[str, np.ndarray]:
    steps: List[float] = []
    frob: List[float] = []
    eff_rank: List[float] = []
    m_in: List[float] = []
    m_out: List[float] = []
    m_glob: List[float] = []
    cos_12in: List[float] = []
    cos_id_ood: List[float] = []
    cos_in_out: List[float] = []
    cos_in_ng: List[float] = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            t = rec["telemetry"]
            eg = t["embedding_geometry"]
            nm = t["norms"]
            cs = t["cosines"]
            steps.append(float(rec["global_step"]))
            frob.append(float(eg["frob_norm"]))
            eff_rank.append(float(eg["effective_rank_entropy"]))
            m_in.append(float(nm["M_in"]["grad_frob_norm"]))
            m_out.append(float(nm["M_out"]["grad_frob_norm"]))
            m_glob.append(float(nm["M_global"]["grad_frob_norm"]))
            cos_12in.append(
                float(cs["cos_1hop_2hop_in"]["mean"])
                if cs["cos_1hop_2hop_in"]["mean"] is not None
                else np.nan
            )
            cos_id_ood.append(
                float(cs["cos_id1_ood1"]["mean"])
                if cs["cos_id1_ood1"]["mean"] is not None
                else np.nan
            )
            cos_in_out.append(
                float(cs["cos_in_out"]["mean"])
                if cs["cos_in_out"]["mean"] is not None
                else np.nan
            )
            cos_in_ng.append(
                float(cs["cos_in_neg_global"]["mean"])
                if cs["cos_in_neg_global"]["mean"] is not None
                else np.nan
            )

    return {
        "step": np.array(steps, dtype=float),
        "frob": np.array(frob, dtype=float),
        "eff_rank": np.array(eff_rank, dtype=float),
        "m_in": np.array(m_in, dtype=float),
        "m_out": np.array(m_out, dtype=float),
        "m_glob": np.array(m_glob, dtype=float),
        "cos_12in": np.array(cos_12in, dtype=float),
        "cos_id_ood": np.array(cos_id_ood, dtype=float),
        "cos_in_out": np.array(cos_in_out, dtype=float),
        "cos_in_ng": np.array(cos_in_ng, dtype=float),
    }


def smooth_moving_avg(arr: np.ndarray, window: int = 7) -> np.ndarray:
    if window <= 1 or len(arr) < window:
        return arr
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode="edge")
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(padded, kernel, mode="valid")


# ---------------------------------------------------------------------------
# Figure 1: 3-Way M4 vs M4-MP (wd=0.1) vs M4-MP (wd=1.0) Curves
# ---------------------------------------------------------------------------
def plot_m4_mp_vs_m4_curves(results_dir: Path, out_path: Path) -> None:
    m4 = load_curves_csv(results_dir / "m4" / "curves.csv")
    mp01 = load_curves_csv(results_dir / "m4_mp" / "curves.csv")
    mp10 = load_curves_csv(results_dir / "m4_mp_wd1.0" / "curves.csv")

    m4_150_mask = m4["step"] <= 150000
    m4_150 = {k: v[m4_150_mask] for k, v in m4.items()}
    m4_300_iid = 100.0 * float(m4["test_inferred_iid"][m4["step"] == 300000][0])
    m4_300_loss = float(m4["eval_loss"][m4["step"] == 300000][0])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.2))
    fig.subplots_adjust(wspace=0.28, top=0.77, bottom=0.13)

    # Panel A: Held-out 2-hop IID grokking curves
    ax1.plot(
        mp10["step"] / 1000.0,
        100.0 * mp10["test_inferred_iid"],
        color=C_BLUE,
        lw=2.6,
        marker="o",
        ms=3.6,
        markevery=2,
        label="M4-MP (mp_wd = 1.0, full-KG MP)",
        zorder=5,
    )
    ax1.plot(
        m4_150["step"] / 1000.0,
        100.0 * m4_150["test_inferred_iid"],
        color=C_SLATE,
        lw=2.2,
        ls="--",
        marker="^",
        ms=3.4,
        markevery=2,
        label="M4 baseline (AdamW wd = 0.1, end-to-end)",
        zorder=4,
    )
    ax1.plot(
        mp01["step"] / 1000.0,
        100.0 * mp01["test_inferred_iid"],
        color=C_ORANGE,
        lw=2.3,
        marker="s",
        ms=3.3,
        markevery=2,
        label="M4-MP (mp_wd = 0.1, full-KG MP)",
        zorder=4,
    )

    # Reference lines: 90%, 95%, M4 @ 300K
    ax1.axhline(90.0, color=C_LIGHTGRAY, lw=0.9, ls=":", zorder=1)
    ax1.axhline(95.0, color=C_LIGHTGRAY, lw=0.9, ls=":", zorder=1)
    ax1.axhline(m4_300_iid, color=C_SLATE, lw=1.0, ls=":", alpha=0.65, zorder=2)
    ax1.text(
        4.0,
        m4_300_iid + 1.4,
        f"M4 @ 300K ref: {m4_300_iid:.2f}%",
        fontsize=7.9,
        color=C_SLATE,
        style="italic",
    )

    # Milestone markers & callouts (90% and 95% crossings)
    # MP1.0: 90.87% @ 100K, 95.07% @ 130K; M4: 90.07% @ 110K, 95.07% @ 150K
    ax1.scatter([100.0, 130.0], [90.87, 95.07], color=C_BLUE, s=36, zorder=6, edgecolor="white", lw=0.7)
    ax1.scatter([110.0, 150.0], [90.07, 95.07], color=C_SLATE, s=34, zorder=6, edgecolor="white", lw=0.7)

    ax1.annotate(
        "wd=1.0:\n90% @ 100K\n95% @ 130K (−20K)",
        xy=(100.0, 90.87),
        xytext=(4.0, 77.5),
        fontsize=7.6,
        color=C_BLUE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_BLUE, alpha=0.95),
    )
    ax1.annotate(
        "M4: 90% @ 110K\n95% @ 150K",
        xy=(110.0, 90.07),
        xytext=(78.0, 26.0),
        fontsize=7.9,
        color=C_SLATE,
        arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_LIGHTGRAY, alpha=0.95),
    )

    # Clean endpoint callouts at 150K
    ax1.annotate(
        "96.90%",
        xy=(150.0, 96.90),
        xytext=(155.0, 99.5),
        fontsize=8.5,
        color=C_BLUE,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.8),
    )
    ax1.annotate(
        "95.07%",
        xy=(150.0, 95.07),
        xytext=(155.0, 92.2),
        fontsize=8.4,
        color=C_SLATE,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_SLATE, lw=0.8),
    )
    ax1.annotate(
        "88.17%",
        xy=(150.0, 88.17),
        xytext=(155.0, 84.5),
        fontsize=8.5,
        color=C_ORANGE,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_ORANGE, lw=0.8),
    )

    ax1.set_title("(a) Held-Out Two-Hop (test_inferred_iid)", fontsize=10.5)
    ax1.set_xlabel("Training Steps (thousands)")
    ax1.set_ylabel("Exact-Match Accuracy (%)")
    ax1.set_xlim(0.0, 178.0)
    ax1.set_xticks([0, 30, 60, 90, 120, 150])
    ax1.set_ylim(-3.5, 107.0)

    # Panel B: Memorized splits (id_atomic, ood_atomic, train_inferred) & OOD 2-hop (~0%)
    runs_b = [
        (mp10, C_BLUE, 2.0, 4),
        (m4_150, C_SLATE, 1.7, 3),
        (mp01, C_ORANGE, 1.8, 3),
    ]
    split_styles = [
        ("id_atomic", "-", "id_atomic (1-hop ID)"),
        ("ood_atomic", "--", "ood_atomic (1-hop OOD)"),
        ("train_inferred", ":", "train_inferred (2-hop train)"),
        ("test_inferred_ood", "-.", "test_inferred_ood (2-hop OOD ≈ 0%)"),
    ]
    for d, color, lw, zo in runs_b:
        xk = d["step"] / 1000.0
        for skey, ls, _ in split_styles:
            ax2.plot(xk, 100.0 * d[skey], color=color, ls=ls, lw=lw, alpha=0.92, zorder=zo)

    # Compact legend for line styles (splits)
    style_handles = [
        plt.Line2D([0], [0], color=C_SLATE, ls=ls, lw=1.9, label=lbl)
        for _, ls, lbl in split_styles
    ]
    ax2.legend(
        handles=style_handles,
        loc="center right",
        bbox_to_anchor=(0.99, 0.25),
        frameon=True,
        framealpha=0.94,
        edgecolor=C_LIGHTGRAY,
        fontsize=7.9,
        title="Split (color = run)",
        title_fontsize=8.0,
    )

    # Early zoom inset (0-20K) in open upper-middle whitespace
    ax_ins = ax2.inset_axes([0.33, 0.45, 0.62, 0.43])
    for d, color, lw, zo in runs_b:
        xk = d["step"] / 1000.0
        m = xk <= 20.0
        ax_ins.plot(xk[m], 100.0 * d["id_atomic"][m], color=color, ls="-", lw=1.6, zorder=zo)
        ax_ins.plot(xk[m], 100.0 * d["ood_atomic"][m], color=color, ls="--", lw=1.4, zorder=zo)
        ax_ins.plot(xk[m], 100.0 * d["train_inferred"][m], color=color, ls=":", lw=1.5, zorder=zo)
    ax_ins.set_xlim(0.0, 20.0)
    ax_ins.set_ylim(-4.0, 105.0)
    ax_ins.set_xticks([0, 6, 12, 16, 20])
    ax_ins.set_yticks([0, 50, 100])
    ax_ins.tick_params(labelsize=7.7)
    ax_ins.set_title("Memorization zoom (0–20K)", fontsize=8.1, fontweight="bold", pad=3)
    ax_ins.grid(True, alpha=0.25, ls="--")
    for sp in ("top", "right"):
        ax_ins.spines[sp].set_visible(False)

    ax2.text(
        98.0,
        4.2,
        "All 3 runs: OOD 2-hop = 0.00–0.24%",
        fontsize=7.9,
        color=C_VERMILION,
        fontweight="bold",
        ha="center",
    )

    ax2.set_title("(b) Memorized Splits & OOD Two-Hop", fontsize=10.5)
    ax2.set_xlabel("Training Steps (thousands)")
    ax2.set_ylabel("Exact-Match Accuracy (%)")
    ax2.set_xlim(0.0, 156.0)
    ax2.set_xticks([0, 30, 60, 90, 120, 150])
    ax2.set_ylim(-3.5, 107.0)

    # Panel C: eval_loss (OOD 2-hop validation loss)
    ax3.plot(
        mp10["step"] / 1000.0,
        mp10["eval_loss"],
        color=C_BLUE,
        lw=2.5,
        marker="o",
        ms=3.4,
        markevery=2,
        zorder=5,
    )
    ax3.plot(
        m4_150["step"] / 1000.0,
        m4_150["eval_loss"],
        color=C_SLATE,
        lw=2.1,
        ls="--",
        marker="^",
        ms=3.3,
        markevery=2,
        zorder=4,
    )
    ax3.plot(
        mp01["step"] / 1000.0,
        mp01["eval_loss"],
        color=C_ORANGE,
        lw=2.3,
        marker="s",
        ms=3.2,
        markevery=2,
        zorder=4,
    )

    # Reference line for M4 @ 300K eval_loss
    ax3.axhline(m4_300_loss, color=C_SLATE, lw=0.95, ls=":", alpha=0.65, zorder=2)
    ax3.text(
        62.0,
        m4_300_loss - 0.14,
        f"M4 @ 300K ref: {m4_300_loss:.3f}",
        fontsize=7.8,
        color=C_SLATE,
        style="italic",
        va="top",
    )

    # Clean endpoint labels at 150K
    ax3.annotate(
        "7.497",
        xy=(150.0, 7.497),
        xytext=(155.0, 7.50),
        fontsize=8.5,
        color=C_ORANGE,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_ORANGE, lw=0.8),
    )
    ax3.annotate(
        "6.490",
        xy=(150.0, 6.490),
        xytext=(155.0, 6.49),
        fontsize=8.4,
        color=C_SLATE,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_SLATE, lw=0.8),
    )
    ax3.annotate(
        "5.715",
        xy=(150.0, 5.715),
        xytext=(155.0, 5.71),
        fontsize=8.5,
        color=C_BLUE,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.8),
    )

    ax3.annotate(
        "wd=1.0 reverses OOD\noverconfidence (−1.78 vs wd=0.1)",
        xy=(100.0, 5.673),
        xytext=(38.0, 4.35),
        fontsize=8.0,
        color=C_BLUE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_BLUE, alpha=0.94),
    )

    ax3.set_title("(c) OOD Validation Loss (eval_loss)", fontsize=10.5)
    ax3.set_xlabel("Training Steps (thousands)")
    ax3.set_ylabel("Cross-Entropy Loss (valid.json)")
    ax3.set_xlim(0.0, 178.0)
    ax3.set_xticks([0, 30, 60, 90, 120, 150])
    ax3.set_ylim(3.75, 7.90)

    # Shared top legend from Panel A
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        edgecolor=C_LIGHTGRAY,
        fontsize=9.1,
    )
    fig.suptitle(
        "Explicit Full-KG Message Passing (M4-MP) vs. End-to-End M4 Baseline (seed 42, φ = 9.0, 0–150K Steps)",
        fontsize=12.4,
        fontweight="bold",
        y=0.995,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Explicit Message-Passing Telemetry X-Ray
# ---------------------------------------------------------------------------
def plot_m4_mp_telemetry_xray(results_dir: Path, out_path: Path) -> None:
    p01 = results_dir / "m4_mp" / "mp_telemetry.jsonl"
    p10 = results_dir / "m4_mp_wd1.0" / "mp_telemetry.jsonl"
    if not (p01.is_file() and p10.is_file()):
        raise FileNotFoundError(
            f"Telemetry JSONL files required for X-ray figure not found: {p01}, {p10}"
        )

    t01 = load_telemetry_jsonl(p01)
    t10 = load_telemetry_jsonl(p10)
    x01 = t01["step"] / 1000.0
    x10 = t10["step"] / 1000.0

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.6, 5.3))
    fig.subplots_adjust(wspace=0.39, top=0.81, bottom=0.13)

    # Panel A: ||E||_F radial compression + flat spectral-entropy effective_rank
    l1 = ax1.plot(
        x10,
        t10["frob"],
        color=C_BLUE,
        lw=2.5,
        label="||E||_F  (mp_wd = 1.0)",
        zorder=5,
    )
    l2 = ax1.plot(
        x01,
        t01["frob"],
        color=C_ORANGE,
        lw=2.3,
        label="||E||_F  (mp_wd = 0.1)",
        zorder=4,
    )
    ax1.axvspan(0.0, 12.0, color=C_LIGHTGRAY, alpha=0.22, zorder=1)
    ax1.text(6.0, 68.5, "Mem.", ha="center", va="top", fontsize=7.8, color=C_GRAY, fontweight="bold")

    # Annotations for radial compression (placed cleanly in open middle-right wedge)
    ax1.annotate(
        "wd=0.1: 54.2 → 51.3 (−5.3%)",
        xy=(148.0, 51.35),
        xytext=(62.0, 44.0),
        fontsize=7.9,
        color=C_ORANGE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.23", fc="white", ec=C_ORANGE, alpha=0.95),
    )
    ax1.annotate(
        "wd=1.0: 50.2 → 19.3\n(−61.6% radial compression)",
        xy=(148.0, 19.4),
        xytext=(79.0, 32.5),
        fontsize=7.8,
        color=C_BLUE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.23", fc="white", ec=C_BLUE, alpha=0.95),
    )

    ax1.set_title("(a) Entity Norm & Effective Rank", fontsize=10.6)
    ax1.set_xlabel("Training Steps (thousands)")
    ax1.set_ylabel("Entity Matrix Norm ||E||_F", color=C_SLATE)
    ax1.set_xlim(0.0, 154.0)
    ax1.set_xticks([0, 30, 60, 90, 120, 150])
    ax1.set_ylim(10.0, 70.0)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.grid(False)
    l3 = ax1_r.plot(
        x10,
        t10["eff_rank"],
        color=C_PURPLE,
        lw=2.0,
        ls="--",
        label="eff. rank (mp_wd = 1.0)",
        zorder=3,
    )
    l4 = ax1_r.plot(
        x01,
        t01["eff_rank"],
        color=C_PURPLE,
        lw=1.6,
        ls=":",
        alpha=0.85,
        label="eff. rank (mp_wd = 0.1)",
        zorder=3,
    )
    ax1_r.set_ylabel("Spectral-Entropy Effective Rank (max 768)", color=C_PURPLE)
    ax1_r.tick_params(axis="y", labelcolor=C_PURPLE)
    ax1_r.set_ylim(280.0, 760.0)
    ax1_r.text(
        92.0,
        694.0,
        "~665 flat (zero rank collapse)",
        fontsize=7.9,
        color=C_PURPLE,
        fontweight="bold",
        ha="center",
    )

    lines_a = l1 + l2 + l3 + l4
    ax1.legend(
        lines_a,
        [l.get_label() for l in lines_a],
        loc="lower left",
        bbox_to_anchor=(0.01, 0.01),
        frameon=True,
        framealpha=0.95,
        edgecolor=C_LIGHTGRAY,
        fontsize=7.6,
    )

    # Panel B: Log-scale message-role norms (wd=1.0)
    ax2.axvspan(0.0, 12.0, color=C_LIGHTGRAY, alpha=0.25, zorder=1)
    ax2.axvline(12.0, color=C_GRAY, lw=0.95, ls=":", zorder=2)

    # Raw faint + lightly smoothed curves so step-to-step jitter doesn't obscure equilibrium
    ax2.semilogy(x10, t10["m_in"], color=C_BLUE, lw=0.6, alpha=0.25, zorder=3)
    ax2.semilogy(x10, t10["m_out"], color=C_GREEN, lw=0.6, alpha=0.25, zorder=3)
    ax2.semilogy(x10, t10["m_glob"], color=C_VERMILION, lw=0.6, alpha=0.25, zorder=3)

    ax2.semilogy(
        x10,
        smooth_moving_avg(t10["m_in"], 9),
        color=C_BLUE,
        lw=2.3,
        label="||M_in|| / |D|  (incoming tail)",
        zorder=5,
    )
    ax2.semilogy(
        x10,
        smooth_moving_avg(t10["m_out"], 9),
        color=C_GREEN,
        lw=2.1,
        label="||M_out|| / |D|  (outgoing head VJP)",
        zorder=5,
    )
    ax2.semilogy(
        x10,
        smooth_moving_avg(t10["m_glob"], 9),
        color=C_VERMILION,
        lw=2.0,
        ls="--",
        label="||M_global|| / |D|  (softmax repulsion)",
        zorder=5,
    )

    ax2.text(
        13.5,
        1.55,
        "Mem. (0–12K)",
        ha="left",
        va="top",
        fontsize=7.8,
        color=C_GRAY,
        fontweight="bold",
    )
    ax2.text(
        102.0,
        1.55,
        "Grokking (20K–150K)",
        ha="center",
        va="top",
        fontsize=8.2,
        color=C_SLATE,
        fontweight="bold",
    )
    ax2.annotate(
        "Equilibrium:\nM_in ≈ M_out ≈ M_global\n(~3–4 × 10⁻³)",
        xy=(95.0, 0.0036),
        xytext=(55.0, 0.032),
        fontsize=8.0,
        color=C_SLATE,
        arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_LIGHTGRAY, alpha=0.94),
    )

    ax2.set_title("(b) Message-Role Norms (mp_wd = 1.0)", fontsize=10.6)
    ax2.set_xlabel("Training Steps (thousands)")
    ax2.set_ylabel("Gradient-Scaled Frobenius Norm (log)")
    ax2.set_xlim(0.0, 154.0)
    ax2.set_xticks([0, 30, 60, 90, 120, 150])
    ax2.set_ylim(7e-4, 2.2)
    ax2.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.87),
        frameon=True,
        framealpha=0.94,
        edgecolor=C_LIGHTGRAY,
        fontsize=7.8,
    )

    # Panel C: Key message-space cosines over training
    ax3.axhline(0.0, color=C_SLATE, lw=0.9, ls="-", alpha=0.55, zorder=2)
    ax3.axvspan(0.0, 12.0, color=C_LIGHTGRAY, alpha=0.22, zorder=1)

    ax3.plot(
        x10,
        smooth_moving_avg(t10["cos_12in"], 9),
        color=C_BLUE,
        lw=2.4,
        label="cos(1hop_in, 2hop_in)  [wd=1.0]",
        zorder=5,
    )
    ax3.plot(
        x01,
        smooth_moving_avg(t01["cos_12in"], 9),
        color=C_ORANGE,
        lw=1.9,
        ls="--",
        label="cos(1hop_in, 2hop_in)  [wd=0.1]",
        zorder=4,
    )
    ax3.plot(
        x10,
        smooth_moving_avg(t10["cos_id_ood"], 9),
        color=C_VERMILION,
        lw=2.0,
        label="cos(id_atomic, ood_atomic) ≈ 0",
        zorder=4,
    )
    ax3.plot(
        x10,
        smooth_moving_avg(t10["cos_in_out"], 9),
        color=C_GREEN,
        lw=1.9,
        ls="-.",
        label="cos(M_in, M_out) ≈ 0",
        zorder=4,
    )
    ax3.plot(
        x10,
        smooth_moving_avg(t10["cos_in_ng"], 9),
        color=C_PURPLE,
        lw=2.2,
        label="cos(M_in, −M_global)  [wd=1.0]",
        zorder=4,
    )

    # Endpoint annotations for clarity
    ax3.text(151.5, 0.424, "+0.42", color=C_BLUE, fontsize=8.0, fontweight="bold", va="center")
    ax3.text(151.5, 0.259, "+0.26", color=C_ORANGE, fontsize=8.0, fontweight="bold", va="center")
    ax3.text(151.5, 0.019, "≈0.02", color=C_SLATE, fontsize=7.8, fontweight="bold", va="center")
    ax3.text(151.5, -0.450, "−0.45", color=C_PURPLE, fontsize=8.0, fontweight="bold", va="center")

    ax3.annotate(
        "ID vs OOD atomic messages\northogonal (→ 0% OOD 2-hop)",
        xy=(92.0, 0.008),
        xytext=(42.0, -0.27),
        fontsize=7.8,
        color=C_VERMILION,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERMILION, alpha=0.93),
    )

    ax3.set_title("(c) Message-Space Cosine Alignment", fontsize=10.6)
    ax3.set_xlabel("Training Steps (thousands)")
    ax3.set_ylabel("Mean Entity-Wise Cosine Similarity")
    ax3.set_xlim(0.0, 168.0)
    ax3.set_xticks([0, 30, 60, 90, 120, 150])
    ax3.set_ylim(-1.08, 1.06)
    ax3.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        frameon=True,
        framealpha=0.93,
        edgecolor=C_LIGHTGRAY,
        fontsize=7.6,
    )

    fig.suptitle(
        "Explicit Full-KG Message-Passing X-Ray: Entity Geometry, Role Norms & Message Cosines (1,500 MP Steps)",
        fontsize=12.4,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Two-Hop Bridge Circuit Comparison Across Layers L1-L7
# ---------------------------------------------------------------------------
def _by_step(path: Path) -> Dict[int, Dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(r["name"].split("-")[-1]): r["summary"] for r in data["results"]}


def _layer_vec(d: Dict[str, float], layers: List[int]) -> np.ndarray:
    return np.array([float(d[str(l)]) for l in layers], dtype=float)


def plot_m4_mp_circuit_comparison(results_dir: Path, out_path: Path) -> None:
    m4_tr = _by_step(results_dir / "m4" / "circuit_results.json")
    mp01_tr = _by_step(results_dir / "m4_mp" / "circuit_results.json")
    mp01_iid = _by_step(results_dir / "m4_mp" / "circuit_results_iid.json")
    mp10_tr = _by_step(results_dir / "m4_mp_wd1.0" / "circuit_results.json")
    mp10_iid = _by_step(results_dir / "m4_mp_wd1.0" / "circuit_results_iid.json")

    layers = [1, 2, 3, 4, 5, 6, 7]
    x = np.array(layers, dtype=float)
    xlabels = [f"L{l}" for l in layers]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.8, 5.4), sharey=True)
    fig.subplots_adjust(wspace=0.16, top=0.73, bottom=0.13)

    # Panel A: Bridge entity logit lens b_pos1_mrr (train_inferred: 40K -> 150K shift + M4 ref)
    ax1.plot(
        x,
        _layer_vec(mp10_tr[40000]["logit_lens"]["b_pos1_mrr"], layers),
        color=C_BLUE,
        lw=1.8,
        ls="--",
        marker="o",
        ms=4.5,
        alpha=0.75,
        label="M4-MP (wd=1.0) @ 40K (train)",
        zorder=4,
    )
    ax1.plot(
        x,
        _layer_vec(mp10_tr[150000]["logit_lens"]["b_pos1_mrr"], layers),
        color=C_BLUE,
        lw=2.6,
        ls="-",
        marker="o",
        ms=5.8,
        label="M4-MP (wd=1.0) @ 150K (train)",
        zorder=6,
    )
    ax1.plot(
        x,
        _layer_vec(mp10_iid[150000]["logit_lens"]["b_pos1_mrr"], layers),
        color=C_GREEN,
        lw=2.1,
        ls="-.",
        marker="D",
        ms=4.8,
        label="M4-MP (wd=1.0) @ 150K (IID)",
        zorder=5,
    )
    ax1.plot(
        x,
        _layer_vec(mp01_tr[40000]["logit_lens"]["b_pos1_mrr"], layers),
        color=C_ORANGE,
        lw=1.6,
        ls="--",
        marker="s",
        ms=4.0,
        alpha=0.75,
        label="M4-MP (wd=0.1) @ 40K (train)",
        zorder=3,
    )
    ax1.plot(
        x,
        _layer_vec(mp01_tr[150000]["logit_lens"]["b_pos1_mrr"], layers),
        color=C_ORANGE,
        lw=2.3,
        ls="-",
        marker="s",
        ms=5.2,
        label="M4-MP (wd=0.1) @ 150K (train)",
        zorder=4,
    )
    ax1.plot(
        x,
        _layer_vec(m4_tr[110000]["logit_lens"]["b_pos1_mrr"], layers),
        color=C_SLATE,
        lw=1.6,
        ls=":",
        marker="^",
        ms=4.3,
        label="M4 ref @ 110K (train)",
        zorder=3,
    )
    ax1.plot(
        x,
        _layer_vec(m4_tr[300000]["logit_lens"]["b_pos1_mrr"], layers),
        color=C_SLATE,
        lw=2.0,
        ls="-",
        marker="^",
        ms=4.8,
        label="M4 ref @ 300K (train)",
        zorder=4,
    )

    # Callout highlighting upward bridge sharpening at L3
    ax1.annotate(
        "",
        xy=(3.0, 0.535),
        xytext=(3.0, 0.818),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=2.0),
        zorder=7,
    )
    ax1.annotate(
        "wd=1.0 upward sharpening:\nL3: 0.832 (40K) → 0.521 (150K)\n(absent in wd=0.1: 0.842 → 0.824)",
        xy=(3.05, 0.521),
        xytext=(3.55, 0.20),
        fontsize=7.9,
        color=C_BLUE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_BLUE, alpha=0.95),
    )

    ax1.set_title("(a) Bridge Entity Logit Lens (b_pos1_mrr)")
    ax1.set_xlabel("Transformer Layer")
    ax1.set_ylabel("MRR / Causal MRR Drop")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_xlim(0.7, 7.3)
    ax1.set_ylim(-0.04, 1.08)

    # Panel B & C shared series (150K train & IID + M4 110K/300K)
    series_bc = [
        ("M4-MP (wd=1.0) @ 150K (train)", mp10_tr[150000], C_BLUE, "-", "o", 2.5, 5.6, 6),
        ("M4-MP (wd=1.0) @ 150K (IID)", mp10_iid[150000], C_GREEN, "-.", "D", 2.3, 5.2, 6),
        ("M4-MP (wd=0.1) @ 150K (train)", mp01_tr[150000], C_ORANGE, "-", "s", 2.2, 5.0, 4),
        ("M4-MP (wd=0.1) @ 150K (IID)", mp01_iid[150000], C_VERMILION, "--", "s", 2.0, 4.6, 4),
        ("M4 ref @ 110K (train)", m4_tr[110000], C_SLATE, ":", "^", 1.7, 4.3, 3),
        ("M4 ref @ 300K (train)", m4_tr[300000], C_SLATE, "-", "^", 2.0, 4.8, 5),
    ]

    # Panel B: mrr_drop(h) across layers
    for label, entry, color, ls, mk, lw, ms, zo in series_bc:
        ax2.plot(
            x,
            _layer_vec(entry["causal_tracing"]["h"]["mrr_drop"], layers),
            color=color,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=ms,
            label=label,
            zorder=zo,
        )

    ax2.annotate(
        "L2 shortcut collapse (wd=1.0):\n0.002 train / 0.063 IID\n(vs wd=0.1: 0.010 / 0.110)",
        xy=(2.0, 0.063),
        xytext=(2.65, 0.42),
        fontsize=8.0,
        color=C_BLUE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_BLUE, alpha=0.95),
    )
    ax2.text(
        5.0,
        0.09,
        "L3–L7 ≈ 0.00 across\nall grokked models",
        ha="center",
        fontsize=7.9,
        color=C_SLATE,
        style="italic",
    )

    ax2.set_title("(b) Causal Tracing: Position h MRR Drop")
    ax2.set_xlabel("Transformer Layer")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_xlim(0.7, 7.3)

    # Panel C: mrr_drop(r1) across layers
    for label, entry, color, ls, mk, lw, ms, zo in series_bc:
        ax3.plot(
            x,
            _layer_vec(entry["causal_tracing"]["r1"]["mrr_drop"], layers),
            color=color,
            ls=ls,
            lw=lw,
            marker=mk,
            ms=ms,
            label=label,
            zorder=zo,
        )

    ax3.annotate(
        "wd=1.0 IID @ 150K:\nL4 = 0.895, L5 = 0.564\n(matches M4 300K L4 = 0.892)",
        xy=(4.0, 0.895),
        xytext=(0.92, 0.43),
        fontsize=7.9,
        color=C_GREEN,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_GREEN, alpha=0.95),
    )
    ax3.text(
        0.92,
        0.04,
        "L5 r2 retention (train / IID @ 150K):\nwd=1.0: 0.973 / 0.980\nwd=0.1: 0.461 / 0.587\nM4 ref: 0.724 @ 110K, 0.988 @ 300K",
        ha="left",
        va="bottom",
        fontsize=7.4,
        color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.26", fc="#F8F9FA", ec=C_LIGHTGRAY, alpha=0.96),
    )

    ax3.set_title("(c) Causal Tracing: Bridge Position r1 MRR Drop")
    ax3.set_xlabel("Transformer Layer")
    ax3.set_xticks(x)
    ax3.set_xticklabels(xlabels)
    ax3.set_xlim(0.7, 7.3)

    # Build combined unified legend above panels (de-duplicated across Panel A & B/C)
    seen = {}
    for ax in (ax1, ax2):
        h_list, l_list = ax.get_legend_handles_labels()
        for h, l in zip(h_list, l_list):
            if l not in seen:
                seen[l] = h
    fig.legend(
        list(seen.values()),
        list(seen.keys()),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=4,
        frameon=True,
        framealpha=0.95,
        edgecolor=C_LIGHTGRAY,
        fontsize=8.3,
        columnspacing=1.2,
    )
    fig.suptitle(
        "Wang et al. (2024) Two-Hop Bridge Circuit Comparison Across Layers L1–L7 (n = 300 per split)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Generate M4-MP explicit message-passing figures.")
    p.add_argument("--results_dir", type=Path, default=repo_root / "results")
    p.add_argument("--out_dir", type=Path, default=repo_root / "results" / "figures")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    outputs = [
        ("m4_mp_vs_m4_curves.png", plot_m4_mp_vs_m4_curves),
        ("m4_mp_telemetry_xray.png", plot_m4_mp_telemetry_xray),
        ("m4_mp_circuit_comparison.png", plot_m4_mp_circuit_comparison),
    ]
    for filename, fn in outputs:
        out_path = args.out_dir / filename
        fn(args.results_dir, out_path)
        size_kb = os.path.getsize(out_path) / 1024.0
        print(f"[plot_m4_mp_results] Wrote {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
