#!/usr/bin/env python3
"""Generate publication-quality summary figures for MLP-KG Steps 1 & 2.

Reads:
  - results/mlp_kg/step1_localize.json
  - results/mlp_kg/step2_edit.json

Writes to results/figures/:
  1. mlp_kg_step1_localization.png
  2. mlp_kg_step2_causal_edits.png
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colorblind-safe palette (matching plot_m4_mp_results.py)
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_SLATE = "#2F3640"
C_GRAY = "#7F8C8D"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.1,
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


def plot_step1(step1_path: Path, out_path: Path) -> None:
    with open(step1_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    by_step = {ck["step"]: ck for ck in data["checkpoints"]}
    ck12 = by_step[12000]
    ck40 = by_step[40000]
    ck110 = by_step[110000]
    ck300 = by_step[300000]
    layers = np.arange(8)
    layer_labels = [f"L{i}" for i in range(8)]

    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.5))
    plt.subplots_adjust(wspace=0.28, hspace=0.37, left=0.052, right=0.942, top=0.905, bottom=0.075)

    # --- Panel A: Exact MLP DLA at M4@300K ---
    ax = axes[0, 0]
    ax.axvspan(1.65, 4.35, color=C_BLUE, alpha=0.07, label="_nolegend_")
    ax.axvspan(4.65, 7.35, color=C_GREEN, alpha=0.07, label="_nolegend_")
    a300 = ck300["diag_a_dla_lens"]
    ax.plot(layers, a300["id_atomic"]["dla"]["mlp_mean"], "-o", color=C_BLUE, lw=2.2, ms=5.5, label="1-hop ID (pos 1)")
    ax.plot(layers, a300["ood_atomic"]["dla"]["mlp_mean"], "--s", color=C_VERMILION, lw=2.0, ms=5.0, label="1-hop OOD (pos 1)")
    ax.plot(layers, a300["test_iid_hop1"]["dla"]["mlp_mean"], ":^", color=C_SKY, lw=1.8, ms=5.0, label="2-hop IID Hop-1 (pos 1→b)")
    ax.plot(layers, a300["test_iid_hop2"]["dla"]["mlp_mean"], "-D", color=C_GREEN, lw=2.2, ms=5.5, label="2-hop IID Hop-2 (pos 2→t)")
    ax.text(3.2, 7.55, "Hop-1 Band", color=C_BLUE, fontsize=8.3, ha="center", fontweight="bold")
    ax.text(6.0, 7.55, "Hop-2 Band", color=C_GREEN, fontsize=8.3, ha="center", fontweight="bold")
    ax.set_title("A. Exact MLP Direct Logit Attribution (M4@300K)")
    ax.set_xlabel("MLP Layer")
    ax.set_ylabel("Mean DLA (Target − Mean Entity Logit)")
    ax.set_xticks(layers)
    ax.set_xticklabels(layer_labels)
    ax.set_ylim(-0.3, 8.2)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.6)

    # --- Panel B: Cumulative Logit-Lens MRR (12K vs 300K) ---
    ax = axes[0, 1]
    a12 = ck12["diag_a_dla_lens"]
    ax.plot(layers, a300["id_atomic"]["logit_lens"]["after_mlp_mrr"], "-o", color=C_BLUE, lw=2.2, ms=5, label="300K: 1-hop ID")
    ax.plot(layers, a300["ood_atomic"]["logit_lens"]["after_mlp_mrr"], "--s", color=C_VERMILION, lw=2.0, ms=5, label="300K: 1-hop OOD (2L late)")
    ax.plot(layers, a300["test_iid_hop2"]["logit_lens"]["after_mlp_mrr"], "-D", color=C_GREEN, lw=2.2, ms=5, label="300K: 2-hop IID Hop-2")
    ax.plot(layers, a12["train_inferred_hop2"]["logit_lens"]["after_mlp_mrr"], "-.^", color=C_ORANGE, lw=1.9, ms=5, label="12K: train_inferred (shortcut)")
    ax.plot(layers, a12["test_iid_hop2"]["logit_lens"]["after_mlp_mrr"], ":v", color=C_GRAY, lw=1.8, ms=4.8, label="12K: test_iid Hop-2")
    ax.set_title("B. Cumulative Logit-Lens MRR After MLP (12K vs 300K)")
    ax.set_xlabel("After MLP Layer")
    ax.set_ylabel("Full-Vocab Logit-Lens MRR")
    ax.set_xticks(layers)
    ax.set_xticklabels(layer_labels)
    ax.set_ylim(-0.03, 1.12)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.4)

    # --- Panel C: Causal MLP Mean-Ablation MRR Drop (M4@300K) ---
    ax = axes[0, 2]
    b300 = ck300["diag_b_mlp_knockout"]
    w = 0.20
    ax.bar(layers - 1.5 * w, b300["id_atomic_pos1"]["mean_ablation"]["mrr_drop"], width=w, color=C_BLUE, label="1-hop ID (pos 1)")
    ax.bar(layers - 0.5 * w, b300["ood_atomic_pos1"]["mean_ablation"]["mrr_drop"], width=w, color=C_VERMILION, label="1-hop OOD (pos 1)")
    ax.bar(layers + 0.5 * w, b300["test_iid_ablate_pos1_eval_t"]["mean_ablation"]["mrr_drop"], width=w, color=C_ORANGE, label="2-hop IID (ablate p1 → t)")
    ax.bar(layers + 1.5 * w, b300["test_iid_ablate_pos2_eval_t"]["mean_ablation"]["mrr_drop"], width=w, color=C_GREEN, label="2-hop IID (ablate p2 → t)")
    ax.axhline(0, color="black", lw=0.8)
    ax.annotate("L0 embeds r1/r2\nfor all downstream", xy=(0.3, 0.41), xytext=(1.5, 0.36),
                arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.9), fontsize=7.9, color=C_SLATE)
    ax.set_title("C. Causal MLP Mean-Ablation MRR Drop (M4@300K)")
    ax.set_xlabel("Ablated MLP Layer")
    ax.set_ylabel("MRR Drop (Clean − Ablated)")
    ax.set_xticks(layers)
    ax.set_xticklabels(layer_labels)
    ax.set_ylim(-0.02, 0.46)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="none")

    # --- Panel D: Evolution of Hop-2 MLP DLA across Training (12K -> 300K) ---
    ax = axes[1, 0]
    for st, ck, col, mk, ls in [
        ("12K (16.6% IID)", ck12, C_GRAY, "v", ":"),
        ("40K (60.0% IID)", ck40, C_ORANGE, "^", "-."),
        ("110K (92.0% IID)", ck110, C_SKY, "s", "--"),
        ("300K (98.8% IID)", ck300, C_GREEN, "D", "-"),
    ]:
        ax.plot(layers, ck["diag_a_dla_lens"]["test_iid_hop2"]["dla"]["mlp_mean"],
                linestyle=ls, marker=mk, color=col, lw=2.0, ms=5.2, label=st)
    ax.set_title("D. Grokking of Upper-MLP Hop-2 Store (12K → 300K)")
    ax.set_xlabel("MLP Layer (at pos 2)")
    ax.set_ylabel("test_iid Hop-2 MLP DLA")
    ax.set_xticks(layers)
    ax.set_xticklabels(layer_labels)
    ax.set_ylim(-0.2, 6.4)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="none")

    # --- Panel E: Shared-Store Neuron Reuse (b-specific cosine excess at 300K) ---
    ax = axes[1, 1]
    c300 = ck300["diag_c_neuron_reuse"]
    for key, label, col, mk, ls in [
        ("test_iid", f"ID-ID (test_iid: {100*c300['test_iid']['twohop_pos2_t_top1']:.1f}%)", C_BLUE, "o", "-"),
        ("mixed_id_ood", f"ID-OOD (mix: {100*c300['mixed_id_ood']['twohop_pos2_t_top1']:.1f}%)", C_PURPLE, "D", "--"),
        ("mixed_ood_id", f"OOD-ID (mix: {100*c300['mixed_ood_id']['twohop_pos2_t_top1']:.1f}%)", C_ORANGE, "^", "-."),
        ("test_ood", f"OOD-OOD (test_ood: {100*c300['test_ood']['twohop_pos2_t_top1']:.1f}%)", C_VERMILION, "s", ":"),
    ]:
        ax.plot(layers, c300[key]["layers"]["h_act_centered_cos_b_excess"],
                linestyle=ls, marker=mk, color=col, lw=2.1, ms=5.2, label=label)
    ax.axhline(0, color="black", lw=0.8, alpha=0.6)
    ax.annotate("OOD Hop-1 fails to\ndeliver b to pos 2", xy=(5.7, 0.032), xytext=(4.85, 0.112),
                arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.95),
                fontsize=7.7, color=C_VERMILION, ha="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.85))
    ax.set_title("E. Shared-Store Neuron Reuse: (b, r2) Cosine Excess (300K)")
    ax.set_xlabel("MLP Layer (1-hop [b,r2]@p1 vs 2-hop [h,r1,r2]@p2)")
    ax.set_ylabel("Centered Cosine Excess (Match − Same-r2)")
    ax.set_xticks(layers)
    ax.set_xticklabels(layer_labels)
    ax.set_ylim(-0.02, 0.28)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="none")

    # --- Panel F: ID vs OOD Structural Contrast (MLP_out norm + 5-fold linear probe) ---
    ax = axes[1, 2]
    d300 = ck300["diag_d_id_vs_ood"]["per_layer"]
    d12 = ck12["diag_d_id_vs_ood"]["per_layer"]
    probe_300 = [x["h_act_separability"]["linear_probe_5fold_acc"] * 100 for x in d300]
    probe_12 = [x["h_act_separability"]["linear_probe_5fold_acc"] * 100 for x in d12]
    norm_id_300 = [x["mlp_out_norm"]["id_mean"] for x in d300]
    norm_ood_300 = [x["mlp_out_norm"]["ood_mean"] for x in d300]

    l1 = ax.plot(layers, probe_300, "-o", color=C_BLUE, lw=2.2, ms=5.5, label="300K: ID/OOD Probe Acc (%)")
    l2 = ax.plot(layers, probe_12, "--v", color=C_GRAY, lw=1.8, ms=4.8, label="12K: ID/OOD Probe Acc (%)")
    ax.axhline(50.0, color=C_GRAY, lw=0.9, ls=":", alpha=0.8)
    ax.set_ylabel("5-Fold Linear Probe Accuracy (%)", color=C_BLUE)
    ax.tick_params(axis="y", labelcolor=C_BLUE)
    ax.set_ylim(44, 71)
    ax.set_xticks(layers)
    ax.set_xticklabels(layer_labels)
    ax.set_xlabel("MLP Layer (1-hop pos 1)")
    ax.set_title("F. ID vs. OOD Structural Divergence in MLP_0..7")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l3 = ax2.plot(layers, norm_id_300, "-s", color=C_GREEN, lw=1.9, ms=4.8, alpha=0.88, label="300K: ID ||MLP_out||₂")
    l4 = ax2.plot(layers, norm_ood_300, ":^", color=C_VERMILION, lw=1.9, ms=4.8, alpha=0.88, label="300K: OOD ||MLP_out||₂")
    ax2.set_ylabel("Mean ||MLP_out||₂ Norm (300K)", color=C_SLATE)
    ax2.set_ylim(5.0, 13.5)

    lines = l1 + l2 + l3 + l4
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper left", frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.6)

    fig.suptitle(
        "Step 1 — MLP Layer Localization & ID vs. OOD Microscope on Clean-Slate M4 (Seed 42, N=500/split)",
        fontsize=13.0,
        fontweight="bold",
        y=0.968,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_step2(step2_path: Path, out_path: Path) -> None:
    with open(step2_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    by_step = {ck["step"]: ck for ck in data["checkpoints"]}
    ck12 = by_step[12000]
    ck300 = by_step[300000]

    fig, axes = plt.subplots(1, 2, figsize=(17.4, 6.8))
    plt.subplots_adjust(wspace=0.19, left=0.050, right=0.985, top=0.835, bottom=0.20)

    def _annotate_bars(ax, rects, x_shift=0.0, fontsize=7.3):
        for r in rects:
            h = r.get_height()
            label = "100%" if h >= 99.95 else f"{h:.1f}%"
            ax.text(
                r.get_x() + r.get_width() / 2.0 + x_shift,
                h + 1.5,
                label,
                ha="center",
                va="bottom",
                fontsize=fontsize,
                fontweight="bold",
                color=C_SLATE,
            )

    # --- Panel A: Suite A (Hop-1 Edit (h,r1,b) -> (h,r1,b') at MLP_4, N=50) ---
    ax = axes[0]
    a12 = ck12["suite_a_hop1"]
    a300 = ck300["suite_a_hop1"]

    cats_a = [
        "1-Hop Efficacy\n[h,r1]→b'",
        "CE-ROME (L4)\n2-Hop Flip",
        "Proto-ROME (L4)\nTrain 2-Hop",
        "Proto-ROME (L4)\nUnseen ID–ID 2h",
        "Proto-ROME (L4)\nOOD 2nd Hop",
        "Specificity\nUnrel. 1-Hop",
        "Specificity\nSibling (h,r1')",
    ]
    vals_12_a = [
        100 * a12["A2_proto1hop_L4"]["efficacy_1hop"]["top1_new"],
        100 * a12["A1_ce_L4"]["propagation_2hop"]["all_id"]["post_acc_new"],
        100 * a12["A2_proto1hop_L4"]["propagation_2hop"]["train_inferred"]["post_acc_new"],
        100 * a12["A2_proto1hop_L4"]["propagation_2hop"]["unseen_2hop"]["post_acc_new"],
        100 * a12["A2_proto1hop_L4"]["propagation_2hop"]["ood_second_hop"]["post_acc_new"],
        100 * a12["A2_proto1hop_L4"]["specificity"]["unrelated_1hop_post"],
        100 * a12["A2_proto1hop_L4"]["specificity"]["sibling_h_post"],
    ]
    vals_300_a = [
        100 * a300["A2_proto1hop_L4"]["efficacy_1hop"]["top1_new"],
        100 * a300["A1_ce_L4"]["propagation_2hop"]["all_id"]["post_acc_new"],
        100 * a300["A2_proto1hop_L4"]["propagation_2hop"]["train_inferred"]["post_acc_new"],
        100 * a300["A2_proto1hop_L4"]["propagation_2hop"]["unseen_2hop"]["post_acc_new"],
        100 * a300["A2_proto1hop_L4"]["propagation_2hop"]["ood_second_hop"]["post_acc_new"],
        100 * a300["A2_proto1hop_L4"]["specificity"]["unrelated_1hop_post"],
        100 * a300["A2_proto1hop_L4"]["specificity"]["sibling_h_post"],
    ]

    x = np.arange(len(cats_a))
    w = 0.36
    r1 = ax.bar(x - w / 2, vals_12_a, width=w, color=C_ORANGE, edgecolor="white", lw=0.8, label="M4@12K (Memorized Control)")
    r2 = ax.bar(x + w / 2, vals_300_a, width=w, color=C_BLUE, edgecolor="white", lw=0.8, label="M4@300K (Grokked)")
    _annotate_bars(ax, r1, x_shift=-0.03, fontsize=7.3)
    _annotate_bars(ax, r2, x_shift=+0.03, fontsize=7.3)

    ax.axvline(4.5, color=C_GRAY, ls="--", lw=1.0, alpha=0.7)
    ax.text(5.5, 108.5, "Collateral Retention", fontsize=8.2, color=C_SLATE, ha="center", style="italic")
    cos_wu_a1 = a300["A1_ce_L4"]["mean_cos_dv_wu_diff"]
    u2_post_a2 = 100 * a300["A2_proto1hop_L4"]["specificity"]["unrelated_2hop_post"]
    u2_base_300 = 100 * ck300["unedited_baselines"]["unrelated_2hop"]
    ax.text(
        1.0,
        48.0,
        f"CE-only misses orthogonal\nlatent bridge subspace\n(cos w/ W_U ≈ {cos_wu_a1:.2f})",
        fontsize=7.7,
        color=C_VERMILION,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F0", ec=C_VERMILION, alpha=0.85, lw=0.8),
    )
    ax.annotate("", xy=(1.18, 4.0), xytext=(1.0, 35.0), arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.0))

    ax.set_title(
        f"A. Suite A — Hop-1 Rank-1 Edit (h, r1, b) → (h, r1, b') @ MLP_4\n"
        f"(Pure 1-Hop Edit Only; Unrel. 2-Hop @300K: {u2_post_a2:.1f}% vs {u2_base_300:.1f}% base)"
    )
    ax.set_ylabel("Top-1 Accuracy / Flip Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats_a, rotation=18, ha="right")
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=8.2)

    # --- Panel B: Suite B (Hop-2 Edit (b,r2,t) -> (b,r2,t') at MLP_6..7, N=50) ---
    ax = axes[1]
    b12 = ck12["suite_b_hop2"]
    b300 = ck300["suite_b_hop2"]

    cats_b = [
        "1-Hop Efficacy\n[b,r2]→t'",
        "Pure 1-Hop [L6,7]\nNat-Margin 2h",
        "Pure 1-Hop [L6,7]\nFixed M=22 2h",
        "2h (train src)→2h\nNat-Margin (L7)",
        "2h (train src)→2h\nM=25 (L7)",
        "2h (unseen src)→2h\nM=25 (L7)",
        "Specificity\nSame-r2 Diff-b 2h",
        "Specificity\nUnrel. 1-Hop",
    ]
    vals_12_b = [
        100 * b12["B1_pure1hop_L6_L7_natband"]["efficacy_1hop_br2"]["top1_new"],
        100 * b12["B1_pure1hop_L6_L7_natband"]["propagation_2hop"]["all_incoming"]["post_acc_new"],
        100 * b12["B1_pure1hop_L6_L7_band"]["propagation_2hop"]["all_incoming"]["post_acc_new"],
        100 * b12["B2_secondary_train2hop_L7_natmargin"]["propagation_2hop"]["all_incoming"]["post_acc_new"],
        100 * b12["B2_secondary_train2hop_L7_margin"]["propagation_2hop"]["all_incoming"]["post_acc_new"],
        100 * b12["B2_secondary_unseen2hop_L7_margin"]["propagation_2hop"]["all_incoming"]["post_acc_new"],
        100 * b12["B1_pure1hop_L6_L7_natband"]["specificity"]["same_r2_diff_b_2hop_post"],
        100 * b12["B1_pure1hop_L6_L7_natband"]["specificity"]["unrelated_1hop_post"],
    ]
    vals_300_b = [
        100 * b300["B1_pure1hop_L6_L7_natband"]["efficacy_1hop_br2"]["top1_new"],
        100 * b300["B1_pure1hop_L6_L7_natband"]["propagation_2hop"]["all_incoming"]["post_acc_new"],
        100 * b300["B1_pure1hop_L6_L7_band"]["propagation_2hop"]["all_incoming"]["post_acc_new"],
        100 * b300["B2_secondary_train2hop_L7_natmargin"]["propagation_2hop"]["all_incoming"]["post_acc_new"],
        100 * b300["B2_secondary_train2hop_L7_margin"]["propagation_2hop"]["all_incoming"]["post_acc_new"],
        100 * b300["B2_secondary_unseen2hop_L7_margin"]["propagation_2hop"]["all_incoming"]["post_acc_new"],
        100 * b300["B1_pure1hop_L6_L7_natband"]["specificity"]["same_r2_diff_b_2hop_post"],
        100 * b300["B1_pure1hop_L6_L7_natband"]["specificity"]["unrelated_1hop_post"],
    ]

    x = np.arange(len(cats_b))
    w_b = 0.38
    r1 = ax.bar(x - w_b / 2, vals_12_b, width=w_b, color=C_ORANGE, edgecolor="white", lw=0.8, label="M4@12K (Memorized Control)")
    r2 = ax.bar(x + w_b / 2, vals_300_b, width=w_b, color=C_GREEN, edgecolor="white", lw=0.8, label="M4@300K (Grokked)")
    _annotate_bars(ax, r1, x_shift=-0.03, fontsize=6.8)
    _annotate_bars(ax, r2, x_shift=+0.03, fontsize=6.8)

    bleed_pct = 100 * b300["B1_pure1hop_L6_L7_natband"]["specificity"]["same_r2_diff_b_2hop_bleed_to_tnew"]
    nat_m12 = ck12["natural_1hop_top1_top2_margin"]
    gain_300 = b300["B1_pure1hop_L7_margin"]["key_diagnostics"]["mean_rome_transfer_gain_1h_to_2h"]
    l7_m28_flip = 100 * b300["B1_pure1hop_L7_margin"]["propagation_2hop"]["all_incoming"]["post_acc_new"]
    ax.axvline(5.5, color=C_GRAY, ls="--", lw=1.0, alpha=0.7)
    ax.text(6.5, 108.5, f"Bleed = {bleed_pct:.2f}%", fontsize=8.2, color=C_SLATE, ha="center", style="italic")
    ax.text(
        2.0,
        96.5,
        f"*M=22 is {22.0 / nat_m12:.1f}× 12K's\nnatural margin ({nat_m12:.1f})",
        fontsize=7.2,
        color=C_SLATE,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFDF5", ec=C_ORANGE, alpha=0.9, lw=0.8),
    )

    ax.set_title(
        f"B. Suite B — Hop-2 Rank-1 Edit (b, r2, t) → (b, r2, t') @ MLP_6..7\n"
        f"(Key Transfer Gain 1h→2h: {gain_300:.2f} @300K; Single-Layer L7 M=28: {l7_m28_flip:.1f}% flip)"
    )
    ax.set_ylabel("Top-1 Accuracy / Flip Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats_b, rotation=18, ha="right")
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=8.2)

    fig.suptitle(
        "Step 2 — Causal Rank-1 ROME MLP Editing: Grokked M4@300K vs. Memorized Control M4@12K (N=50 Edits/Suite)",
        fontsize=13.0,
        fontweight="bold",
        y=0.965,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Step 1 & Step 2 MLP-KG figures.")
    parser.add_argument(
        "--step1_json",
        type=str,
        default="/Users/tolgamardin/MLP_KG/clean_rerun/results/mlp_kg/step1_localize.json",
    )
    parser.add_argument(
        "--step2_json",
        type=str,
        default="/Users/tolgamardin/MLP_KG/clean_rerun/results/mlp_kg/step2_edit.json",
    )
    parser.add_argument(
        "--fig_dir",
        type=str,
        default="/Users/tolgamardin/MLP_KG/clean_rerun/results/figures",
    )
    args = parser.parse_args()

    configure_style()
    fig_dir = Path(args.fig_dir)
    plot_step1(Path(args.step1_json), fig_dir / "mlp_kg_step1_localization.png")
    plot_step2(Path(args.step2_json), fig_dir / "mlp_kg_step2_causal_edits.png")


if __name__ == "__main__":
    main()
