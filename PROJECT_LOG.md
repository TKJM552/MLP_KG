# MLP_KG Clean Rerun — Project Log

Clean, from-scratch replication and frozen-body intervention study built on [`OSU-NLP-Group/GrokkedTransformer`](https://github.com/OSU-NLP-Group/GrokkedTransformer) (upstream commit `734ca65`, rerun suite commit `2a622e7`).

---

## Experiment Logs

1. **[M4 Clean Rerun ($\phi = 9.0$) & Wang et al. Circuit Replication](logs/2026-12-02-m4-phi9-and-circuit.md)**
   - 8-layer GPT-2 trained `300K` steps on `seed-42` composition KG (`|E|=2,000, |R|=200, φ=9.0, wd=0.1`).
   - Memorizes training splits by `12K` (`99.6%` ID atomic, `13.3%` held-out IID) and groks held-out two-hop composition to **`98.43%`** at `300K`.
   - Replicates Wang et al. (2024) mid-layer circuit shift (`12K -> 300K`): Layer-5 `r2` logit-lens MRR surges `0.002 -> 0.988` and $S[5, r_1]$ causal `mrr_drop` climbs nearly 10× (`0.068 -> 0.631`; disruption `11.7% -> 75.3%`).
2. **[M2 Frozen-Body Entity-Only Intervention (R1, R2, R3)](logs/2026-12-03-m2-frozen-body.md)**
   - Freezes `98.43%` of weights (`96.25M` params) and retrains only the `2,000` tied entity rows (`1.54M` params) from identical random init (`rows_seed=0`) for `100K` steps.
   - **R1 (M4 body, same `seed-42` graph):** Hits `94.1%` IID at `3.5K`, `98.43%` at `5K` (**60× faster** than M4 scratch), and **`99.73%`** at `100K`, recovering M4's exact entity geometry (**`0.8541`** mean cosine, **`2,000/2,000` (100.0%)** exact top-1 nearest-neighbor match).
   - **R2 (M4 body, fresh `seed-43` graph):** Reaches `41.80%` one-hop (`id_atomic`, still creeping at `100K`) but fails on held-out two-hop (**`2.13%`** IID, `-0.0049` cosine to M4).
   - **R3 (Random `seed-42` body, `seed-42` graph):** Fails on both one-hop (`1.73%`) and two-hop (`0.97%` IID; row L2 norm blows up >3× to `2.330`).

---

## Summary Figures

| Figure | Description |
| --- | --- |
| [`results/figures/m4_grokking_curve.png`](results/figures/m4_grokking_curve.png) | M4 accuracy across all 5 evaluation splits over `300K` steps + OOD `eval_loss` / `train_loss` panel |
| [`results/figures/m4_circuit_replication.png`](results/figures/m4_circuit_replication.png) | Layer-5 logit-lens & causal emergence across `2K..300K` + `12K` vs `300K` vs `Δ` causal heatmaps |
| [`results/figures/m2_curves_r1_r2_r3.png`](results/figures/m2_curves_r1_r2_r3.png) | R1 vs R2 vs R3 one-hop & held-out two-hop curves over `100K` steps with M4 scratch overlay |
| [`results/figures/m2_entity_alignment.png`](results/figures/m2_entity_alignment.png) | Entity-row cosine similarity, top-1 NN recovery rate, and L2 norm geometry vs M4 (`300K`) |

Reproduce all figures from derived JSON/CSV files:
```bash
python rerun/plot_results.py
```

---

## Derived Results & Dataset Manifests (Tracked in Git)

- **Dataset Manifests:**
  - [`results/manifests/seed42_phi9.0_manifest.json`](results/manifests/seed42_phi9.0_manifest.json)
  - [`results/manifests/seed43_phi9.0_manifest.json`](results/manifests/seed43_phi9.0_manifest.json)
- **M4 Derived Results:**
  - [`results/m4/curves.csv`](results/m4/curves.csv), [`results/m4/curves.json`](results/m4/curves.json), [`results/m4/training_progress_scores.csv`](results/m4/training_progress_scores.csv), [`results/m4/circuit_results.json`](results/m4/circuit_results.json)
- **M2 Derived Results:**
  - [`results/m2/R1/{m2_info.json,curves.csv,curves.json}`](results/m2/R1/m2_info.json)
  - [`results/m2/R2/{m2_info.json,curves.csv,curves.json}`](results/m2/R2/m2_info.json)
  - [`results/m2/R3/{m2_info.json,curves.csv,curves.json}`](results/m2/R3/m2_info.json)
  - [`results/m2/entity_row_alignment.json`](results/m2/entity_row_alignment.json)

---

## Checkpoint Archive Locations (Not Committed to Git)

- **M4 (`46/46` full checkpoints):**
  - Google Drive: `MyDrive/MLP_KG_rerun/m4/`
  - Hugging Face (private): `TKJM552/mlp-kg-rerun-checkpoints/m4/`
  - `checkpoint-300000/model.safetensors` SHA-256: `973e45707934098c1ccf28de5e5777b9ff9cc0c2eed3c2cc77c02579cd8036b8`
- **M2 (`240/240` lightweight `rows.pt` checkpoints: 80 each for R1, R2, R3):**
  - Google Drive: `MyDrive/MLP_KG_rerun/m2/{R1,R2,R3}/`
- **Derived Bundle Snapshot:**
  - Google Drive: `MyDrive/MLP_KG_rerun/results_bundle/`
