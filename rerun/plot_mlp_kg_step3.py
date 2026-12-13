#!/usr/bin/env python3
"""Generate publication-quality summary figures for MLP-KG Step 3.

Reads:
  - results/mlp_kg/step1_localize.json
  - results/mlp_kg/step2_edit.json
  - results/mlp_kg/step3_geometry_and_m3.json

Writes to results/figures/:
  1. mlp_kg_step3_geometry.png
  2. mlp_kg_step3_m3_replication.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colorblind-safe palette (consistent with Steps 1 & 2)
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
            "font.size": 9.6,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.6,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "legend.fontsize": 7.9,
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


def plot_step3_geometry(step3: dict, out_path: Path) -> None:
    p31 = step3["probe_31_m4"]
    p32 = step3["probe_32_m4"]
    steps_str = ["12000", "40000", "110000", "300000"]
    step_labels = ["12K", "40K", "110K", "300K"]
    layers = np.arange(8)
    layer_labels = [f"L{i}" for i in range(8)]

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.65))
    plt.subplots_adjust(wspace=0.31, left=0.048, right=0.968, top=0.845, bottom=0.145)

    # =========================================================================
    # Panel A: Same-Tail Entity Prototype Convergence (L0..L7, ID vs OOD)
    # =========================================================================
    ax = axes[0]
    ax.axvspan(3.6, 4.4, color=C_BLUE, alpha=0.09, label="_nolegend_")

    def _series_1nn(step_k: str, rep: str, branch: str) -> list[float]:
        return [
            100.0 * x[rep][branch]["acc_1nn"]
            for x in p31[step_k]["prototype_convergence_per_layer"]
        ]

    ax.plot(layers, _series_1nn("300000", "h_L", "id_loo_centered"), "-o", color=C_BLUE, lw=2.4, ms=5.5, label="300K: ID LOO (h_L)")
    ax.plot(layers, _series_1nn("300000", "h_act", "id_loo_centered"), "-D", color=C_GREEN, lw=1.9, ms=4.6, label="300K: ID LOO (MLP h_act)")
    ax.plot(layers, _series_1nn("110000", "h_L", "id_loo_centered"), "-.^", color=C_SKY, lw=1.7, ms=4.5, label="110K: ID LOO (h_L)")
    ax.plot(layers, _series_1nn("40000", "h_L", "id_loo_centered"), ":v", color=C_ORANGE, lw=1.7, ms=4.5, label="40K: ID LOO (h_L)")
    ax.plot(layers, _series_1nn("12000", "h_L", "id_loo_centered"), ":s", color=C_GRAY, lw=1.6, ms=4.3, label="12K: ID LOO (h_L)")
    ax.plot(layers, _series_1nn("300000", "h_L", "ood_to_id_centered"), "--s", color=C_VERMILION, lw=2.3, ms=5.5, label="300K: OOD → μ_id(t) (h_L)")
    ax.plot(layers, _series_1nn("40000", "h_L", "ood_to_id_centered"), "--x", color=C_PURPLE, lw=1.5, ms=5.0, label="40K: OOD → μ_id(t) (h_L)")

    id4_300 = p31["300000"]["prototype_convergence_per_layer"][4]["h_L"]["id_loo_centered"]
    ood4_300 = p31["300000"]["prototype_convergence_per_layer"][4]["h_L"]["ood_to_id_centered"]
    pr12 = p31["12000"]["graph_distance_geometry"]["L4_proto"]["pca_spectrum"]["pr_rank"]
    pr300 = p31["300000"]["graph_distance_geometry"]["L4_proto"]["pca_spectrum"]["pr_rank"]
    wte12 = p31["12000"]["prototype_convergence_per_layer"][4]["proto_vs_wte"]["cos_mu_et_centered"]
    wte300 = p31["300000"]["prototype_convergence_per_layer"][4]["proto_vs_wte"]["cos_mu_et_centered"]

    ax.annotate(
        f"L4 ID: {100*id4_300['acc_1nn']:.1f}% (cos {id4_300['cos_own']:.2f})\n"
        f"L4 PCA PR: {pr12:.0f} → {pr300:.0f}\n"
        f"cos(μ_L4, e_t): {wte12:.2f} → {wte300:.2f}",
        xy=(4.0, 100 * id4_300["acc_1nn"]),
        xytext=(0.05, 82.0),
        fontsize=7.4,
        color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F4F8FB", ec=C_BLUE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, connectionstyle="arc3,rad=-0.10"),
    )
    ax.annotate(
        f"L4 OOD→μ_id:\n{100*ood4_300['acc_1nn']:.1f}% (cos {ood4_300['cos_own']:.2f})",
        xy=(4.0, 100 * ood4_300["acc_1nn"]),
        xytext=(4.35, 39.0),
        fontsize=7.4,
        color=C_VERMILION,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec=C_VERMILION, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.1, connectionstyle="arc3,rad=0.12"),
    )

    ax.set_title("A. Same-Tail Prototype Convergence (2,000-Way 1-NN)")
    ax.set_xlabel("Transformer Layer (Post-MLP pos 1)")
    ax.set_ylabel("2,000-Way Entity 1-NN Retrieval (%)")
    ax.set_xticks(layers)
    ax.set_xticklabels(layer_labels)
    ax.set_ylim(-4, 111)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor="#DDDDDD", fontsize=6.8, ncol=1)

    # =========================================================================
    # Panel B: Exact MLP & End-to-End Jacobians across 12K -> 300K
    # =========================================================================
    ax = axes[1]
    x_s = np.arange(len(steps_str))

    mlp4_w = [p32[s]["mlp_layers"]["MLP_4"]["id_1hop_cosine"]["centered_within_r"] for s in steps_str]
    mlp7_w = [p32[s]["mlp_layers"]["MLP_7"]["id_1hop_cosine"]["centered_within_r"] for s in steps_str]
    e2e_w = [p32[s]["end_to_end_L0_L4"]["id_cosine"]["centered_within_r"] for s in steps_str]
    th_align = [p32[s]["mlp_layers"]["MLP_7"]["twohop_pos2_to_1hop_alignment"]["centered_cos_same_r"] for s in steps_str]
    mlp4_a = [p32[s]["mlp_layers"]["MLP_4"]["id_1hop_cosine"]["centered_across_r"] for s in steps_str]
    mlp4_pr = [p32[s]["mlp_layers"]["MLP_4"]["spectrum"]["individual_id_mean"]["pr_rank"] for s in steps_str]
    mlp7_pr = [p32[s]["mlp_layers"]["MLP_7"]["spectrum"]["individual_id_mean"]["pr_rank"] for s in steps_str]

    l1 = ax.plot(x_s, th_align, "-D", color=C_GREEN, lw=2.2, ms=5.5, label="MLP_7: 2-hop→1-hop (100% 20-way)")
    l2 = ax.plot(x_s, mlp4_w, "-o", color=C_BLUE, lw=2.2, ms=5.5, label="MLP_4: within-r (centered)")
    l3 = ax.plot(x_s, mlp7_w, "-^", color=C_SKY, lw=1.9, ms=5.2, label="MLP_7: within-r (centered)")
    l4 = ax.plot(x_s, e2e_w, "-s", color=C_PURPLE, lw=1.9, ms=5.0, label="E2E L0..L4: within-r (centered)")
    l5 = ax.plot(x_s, mlp4_a, ":", color=C_GRAY, lw=1.7, label="Across-r baseline (≈ −0.01)")
    ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)

    ax.set_title("B. Exact MLP & E2E Jacobians (Autograd Err ≤ 1.6e-7)")
    ax.set_xlabel("M4 Training Checkpoint")
    ax.set_ylabel("Mean-Centered Jacobian Cosine", color=C_SLATE)
    ax.set_xticks(x_s)
    ax.set_xticklabels(step_labels)
    ax.set_ylim(-0.07, 0.58)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_VERMILION)
    l6 = ax2.plot(x_s, mlp4_pr, "--o", color=C_VERMILION, lw=2.2, ms=5.5, label="MLP_4 Effective Rank (PR, right)")
    l7 = ax2.plot(x_s, mlp7_pr, "--^", color=C_ORANGE, lw=1.7, ms=4.8, label="MLP_7 Effective Rank (PR, right)")
    ax2.set_ylabel("Jacobian Participation Ratio (Rank)", color=C_VERMILION)
    ax2.tick_params(axis="y", colors=C_VERMILION)
    ax2.set_ylim(20, 145)

    # Annotate MLP_4 rank collapse
    ax2.annotate(
        f"MLP_4 rank: {mlp4_pr[0]:.0f}→{mlp4_pr[-1]:.0f}\n(2.3× compression)",
        xy=(3.0, mlp4_pr[-1]),
        xytext=(1.15, 43.0),
        fontsize=7.5,
        color=C_VERMILION,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F0", ec=C_VERMILION, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.1),
    )

    lines = l1 + l2 + l3 + l4 + l5 + l6 + l7
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="upper right", frameon=True, framealpha=0.93, edgecolor="#DDDDDD", fontsize=6.7)

    # =========================================================================
    # Panel C: Graph-Distance, Edge-Pair & TransE vs. Ridge W_r (12K vs 300K)
    # =========================================================================
    ax = axes[2]
    cats = [
        "L4 Same\nTail (t)",
        "L4 Same\nHead (h)",
        "L4 Same\nRel (r)",
        "1-Hop\nNbr (L4)",
        "2-Hop\nNbr (L4)",
        "TransE\nOffset",
        "Ridge W_r\n(wte→L4)",
    ]

    def _vals_for(step_k: str) -> list[float]:
        ep = p31[step_k]["edge_pair_geometry_L4"]
        gd = p31[step_k]["graph_distance_geometry"]["L4_proto"]
        tv = p31[step_k]["transe_vs_linear_operator"]
        return [
            ep["same_tail"]["h_L4_cos_cen"],
            ep["same_head"]["h_L4_cos_cen"],
            ep["same_relation"]["h_L4_cos_cen"],
            gd["1hop_neighbors"]["cen_mean"],
            gd["2hop_neighbors"]["cen_mean"],
            tv["transe_offset_consistency"]["L4_proto"]["within_r_cos"],
            tv["relation_linear_map_30rels"]["wte_to_L4"]["ridge_affine_id_heldout"]["cos_cen"],
        ]

    v12 = _vals_for("12000")
    v300 = _vals_for("300000")
    x_c = np.arange(len(cats))
    w = 0.36

    b1 = ax.bar(x_c - w / 2, v12, width=w, color=C_ORANGE, alpha=0.88, edgecolor="white", label="M4@12K (Memorized)")
    b2 = ax.bar(x_c + w / 2, v300, width=w, color=C_BLUE, alpha=0.95, edgecolor="white", label="M4@300K (Grokked)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                max(h, 0) + 0.011,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=C_SLATE,
            )

    ax.axhline(0.0, color="black", lw=0.7)
    ax.text(
        0.52,
        0.74,
        "Grokking inversion at L4:\n"
        "• Same-Tail overtakes Head & Rel\n"
        "• Entities orthogonal (2-hop ≈ 0.000)\n"
        "• Not TransE (1-NN = 0.07%)\n"
        "• W_r ID 0.22 vs OOD 0.03 (1-NN 1.5%)",
        transform=ax.transAxes,
        fontsize=7.4,
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FA", ec="#CCCCCC", lw=0.9),
    )

    ax.set_title("C. Graph Geometry: Tail Manifold vs. TransE / W_r")
    ax.set_ylabel("Mean-Centered Cosine Similarity")
    ax.set_xticks(x_c)
    ax.set_xticklabels(cats, fontsize=7.9)
    ax.set_ylim(-0.02, 0.51)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="#DDDDDD", fontsize=7.8)

    fig.suptitle(
        "Step 3: Mathematical & Geometric Form of the Knowledge Graph Inside MLP_0..7 (M4@12K → 300K)",
        fontsize=12.6,
        fontweight="bold",
        y=0.965,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_step3_m3_replication(step1: dict, step2: dict, step3: dict, out_path: Path) -> None:
    s1_300 = {ck["step"]: ck for ck in step1["checkpoints"]}[300000]
    m3 = step3["probe_34_m3_r2_seed43"]
    p31_m4 = step3["probe_31_m4"]["300000"]
    p31_m3 = m3["step3_probe31_geometry"]

    layers = np.arange(8)
    layer_labels = [f"L{i}" for i in range(8)]

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.65))
    plt.subplots_adjust(wspace=0.28, left=0.048, right=0.975, top=0.845, bottom=0.145)

    # =========================================================================
    # Panel A: Two-Stage MLP_0..7 DLA — M4@300K (seed 42) vs M3-R2@100K (seed 43)
    # =========================================================================
    ax = axes[0]
    ax.axvspan(1.65, 4.35, color=C_BLUE, alpha=0.06, label="_nolegend_")
    ax.axvspan(4.65, 7.35, color=C_GREEN, alpha=0.06, label="_nolegend_")

    a_m4 = s1_300["diag_a_dla_lens"]
    a_m3 = m3["step1_localization"]["diag_a_dla_lens"]

    ax.plot(layers, a_m4["id_atomic"]["dla"]["mlp_mean"], "-o", color=C_BLUE, lw=2.2, ms=5.2, label="M4@300K: 1-hop ID (pos 1)")
    ax.plot(layers, a_m4["ood_atomic"]["dla"]["mlp_mean"], "-s", color=C_VERMILION, lw=1.9, ms=4.8, label="M4@300K: 1-hop OOD (pos 1)")
    ax.plot(layers, a_m4["test_iid_hop2"]["dla"]["mlp_mean"], "-D", color=C_GREEN, lw=2.2, ms=5.2, label="M4@300K: 2-hop IID Hop-2")

    ax.plot(layers, a_m3["id_atomic"]["dla"]["mlp_mean"], "--o", color=C_BLUE, lw=1.9, ms=5.0, mfc="white", mew=1.5, label="M3-R2@100K: 1-hop ID (seed 43)")
    ax.plot(layers, a_m3["ood_atomic"]["dla"]["mlp_mean"], "--s", color=C_VERMILION, lw=1.7, ms=4.8, mfc="white", mew=1.5, label="M3-R2@100K: 1-hop OOD (seed 43)")
    ax.plot(layers, a_m3["test_iid_hop2"]["dla"]["mlp_mean"], "--D", color=C_GREEN, lw=1.9, ms=5.0, mfc="white", mew=1.5, label="M3-R2@100K: 2-hop IID Hop-2")

    san = m3["baseline_sanity"]
    mx = san["mixed_2x2_top1"]
    ax.text(
        0.03,
        0.96,
        f"M3-R2@100K (seed 43) 2×2 Acc:\n"
        f"ID-ID {100*mx['ID_ID']:.1f}% | OOD-ID {100*mx['OOD_ID']:.1f}%\n"
        f"ID-OOD {100*mx['ID_OOD']:.1f}% | OOD-OOD {100*mx['OOD_OOD']:.1f}%",
        transform=ax.transAxes,
        fontsize=7.3,
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F7F9FA", ec="#CCCCCC", lw=0.85),
    )

    ax.set_title("A. Two-Stage MLP DLA: M4 (seed 42) vs. M3-R2 (seed 43)")
    ax.set_xlabel("MLP Layer")
    ax.set_ylabel("Mean DLA (Target − Mean Entity Logit)")
    ax.set_xticks(layers)
    ax.set_xticklabels(layer_labels)
    ax.set_ylim(-0.2, 8.2)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.77), frameon=True, framealpha=0.92, edgecolor="#DDDDDD", fontsize=6.9)

    # =========================================================================
    # Panel B: A2_proto1hop Causal Hop-1 Edit Propagation & Non-Shared r2'
    # =========================================================================
    ax = axes[1]
    s2_by_step = {ck["step"]: ck for ck in step2["checkpoints"]}
    m4_s2_300 = s2_by_step[300000]["suite_a_hop1"]["A2_proto1hop_L4"]
    m4_s2_12 = s2_by_step[12000]["suite_a_hop1"]["A2_proto1hop_L4"]
    m4_ns_300 = step3["probe_33_nonshared_r2_m4"]["300000"]["A2_proto1hop_L4"]["nonshared_r2"]
    m4_ns_12 = step3["probe_33_nonshared_r2_m4"]["12000"]["A2_proto1hop_L4"]["nonshared_r2"]

    m3_l2 = m3["step2_suite_a"]["A2_proto1hop_L2"]
    m3_l4 = m3["step2_suite_a"]["A2_proto1hop_L4"]

    metrics = ["Shared r2\n(All ID)", "Non-Shared\nr2' (New)", "OOD\n2nd Hop", "Unrel. 2-Hop\nSpecificity"]
    vals_m4_300 = [
        100.0 * m4_s2_300["propagation_2hop"]["all_id"]["post_acc_new"],
        100.0 * m4_ns_300["post_acc_new"],
        100.0 * m4_s2_300["propagation_2hop"]["ood_second_hop"]["post_acc_new"],
        100.0 * m4_s2_300["specificity"]["unrelated_2hop_post"],
    ]
    vals_m3_l2 = [
        100.0 * m3_l2["propagation_2hop"]["all_id"]["post_acc_new"],
        100.0 * m3_l2["propagation_2hop"]["nonshared_r2"]["post_acc_new"],
        100.0 * m3_l2["propagation_2hop"]["ood_second_hop"]["post_acc_new"],
        100.0 * m3_l2["specificity"]["unrelated_2hop_post"],
    ]
    vals_m3_l4 = [
        100.0 * m3_l4["propagation_2hop"]["all_id"]["post_acc_new"],
        100.0 * m3_l4["propagation_2hop"]["nonshared_r2"]["post_acc_new"],
        100.0 * m3_l4["propagation_2hop"]["ood_second_hop"]["post_acc_new"],
        100.0 * m3_l4["specificity"]["unrelated_2hop_post"],
    ]
    vals_m4_12 = [
        100.0 * m4_s2_12["propagation_2hop"]["all_id"]["post_acc_new"],
        100.0 * m4_ns_12["post_acc_new"],
        100.0 * m4_s2_12["propagation_2hop"]["ood_second_hop"]["post_acc_new"],
        100.0 * m4_s2_12["specificity"]["unrelated_2hop_post"],
    ]

    x_m = np.arange(len(metrics))
    w = 0.20
    bars_spec = [
        (x_m - 1.5 * w, vals_m4_300, C_BLUE, "M4@300K: A2 @ L4"),
        (x_m - 0.5 * w, vals_m3_l2, C_GREEN, "M3-R2@100K: A2 @ L2 (handoff)"),
        (x_m + 0.5 * w, vals_m3_l4, C_SKY, "M3-R2@100K: A2 @ L4 (post-read)"),
        (x_m + 1.5 * w, vals_m4_12, C_ORANGE, "M4@12K: A2 @ L4 (control)"),
    ]
    for xpos, vals, col, lbl in bars_spec:
        bs = ax.bar(xpos, vals, width=w, color=col, edgecolor="white", label=lbl)
        for b in bs:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 1.4,
                f"{h:.1f}" if h < 99.95 else "100",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color=C_SLATE,
                rotation=0,
            )

    ax.annotate(
        f"Frozen M4 attn reads pos 1\nby L3–L4 on M3-R2 → editing\nL2 hits {vals_m3_l2[0]:.1f}% / {vals_m3_l2[1]:.1f}%!",
        xy=(1.0 - 0.5 * w, vals_m3_l2[1]),
        xytext=(1.42, 70.0),
        fontsize=7.2,
        color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F2FAF6", ec=C_GREEN, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1, connectionstyle="arc3,rad=0.14"),
    )

    ax.set_title("B. Causal Hop-1 Prototype Edit (N=50, Shared & Non-Shared r2')")
    ax.set_ylabel("Post-Edit Top-1 Accuracy (%)")
    ax.set_xticks(x_m)
    ax.set_xticklabels(metrics, fontsize=8.3)
    ax.set_ylim(0, 122)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True, framealpha=0.93, edgecolor="#DDDDDD", fontsize=6.9)

    # =========================================================================
    # Panel C: L0..L7 Prototype Convergence (ID vs OOD) — M4@300K vs M3-R2@100K
    # =========================================================================
    ax = axes[2]
    ax.axvspan(1.65, 2.35, color=C_GREEN, alpha=0.09, label="_nolegend_")
    ax.axvspan(3.65, 4.35, color=C_BLUE, alpha=0.09, label="_nolegend_")

    def _s1nn(p31_obj: dict, branch: str) -> list[float]:
        return [100.0 * x["h_L"][branch]["acc_1nn"] for x in p31_obj["prototype_convergence_per_layer"]]

    m4_id = _s1nn(p31_m4, "id_loo_centered")
    m4_ood = _s1nn(p31_m4, "ood_to_id_centered")
    m3_id = _s1nn(p31_m3, "id_loo_centered")
    m3_ood = _s1nn(p31_m3, "ood_to_id_centered")

    ax.plot(layers, m4_id, "-o", color=C_BLUE, lw=2.3, ms=5.5, label="M4@300K (seed 42): ID LOO")
    ax.plot(layers, m3_id, "--o", color=C_GREEN, lw=2.3, ms=5.5, mfc="white", mew=1.6, label="M3-R2@100K (seed 43): ID LOO")
    ax.plot(layers, m4_ood, "-s", color=C_VERMILION, lw=2.1, ms=5.2, label="M4@300K (seed 42): OOD → μ_id")
    ax.plot(layers, m3_ood, "--s", color=C_ORANGE, lw=2.1, ms=5.2, mfc="white", mew=1.6, label="M3-R2@100K (seed 43): OOD → μ_id")

    ax.annotate(
        f"M3-R2 reaches {m3_id[2]:.1f}%\n1-NN already at L2!",
        xy=(2.0, m3_id[2]),
        xytext=(0.05, 92.0),
        fontsize=7.4,
        color=C_GREEN,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F2FAF6", ec=C_GREEN, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1, connectionstyle="arc3,rad=-0.10"),
    )
    ax.annotate(
        f"L4 OOD chasm replicated:\nM4 {m4_id[4]:.1f}% vs {m4_ood[4]:.1f}%\nM3-R2 {m3_id[4]:.1f}% vs {m3_ood[4]:.1f}%",
        xy=(4.0, m3_ood[4]),
        xytext=(2.35, 31.0),
        fontsize=7.3,
        color=C_VERMILION,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5F0", ec=C_VERMILION, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    ax.set_title("C. Entity Manifold Convergence (ID vs. OOD, 2,000-Way)")
    ax.set_xlabel("Transformer Layer (Post-MLP pos 1)")
    ax.set_ylabel("2,000-Way Entity 1-NN Retrieval (%)")
    ax.set_xticks(layers)
    ax.set_xticklabels(layer_labels)
    ax.set_ylim(-4, 112)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.72), frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=7.2)

    fig.suptitle(
        "Step 3: Independent Cross-Graph Replication — M4@300K (seed 42) vs. M3-R2@100K (seed 43, Frozen Attention)",
        fontsize=12.4,
        fontweight="bold",
        y=0.965,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Step 3 MLP-KG geometry & M3-R2 replication figures.")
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
        "--step3_json",
        type=str,
        default="/Users/tolgamardin/MLP_KG/clean_rerun/results/mlp_kg/step3_geometry_and_m3.json",
    )
    parser.add_argument(
        "--fig_dir",
        type=str,
        default="/Users/tolgamardin/MLP_KG/clean_rerun/results/figures",
    )
    args = parser.parse_args()

    configure_style()
    with open(args.step1_json, "r", encoding="utf-8") as f:
        step1 = json.load(f)
    with open(args.step2_json, "r", encoding="utf-8") as f:
        step2 = json.load(f)
    with open(args.step3_json, "r", encoding="utf-8") as f:
        step3 = json.load(f)

    fig_dir = Path(args.fig_dir)
    plot_step3_geometry(step3, fig_dir / "mlp_kg_step3_geometry.png")
    plot_step3_m3_replication(step1, step2, step3, fig_dir / "mlp_kg_step3_m3_replication.png")


if __name__ == "__main__":
    main()
