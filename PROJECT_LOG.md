# MLP_KG Clean Rerun — Project Log

Clean, from-scratch replication and component-freezing intervention suite built on [`OSU-NLP-Group/GrokkedTransformer`](https://github.com/OSU-NLP-Group/GrokkedTransformer) (upstream commit `734ca65`, M4+M2 commit `2a622e7`, M3 commit `59e1fb5`, M3-inv commit `fd9b023`).

---

## Experiment Logs

1. **[M4 Clean Rerun ($\phi = 9.0$) & Wang et al. Circuit Replication](logs/2026-12-02-m4-phi9-and-circuit.md)**
   - 8-layer GPT-2 trained `300K` steps on `seed-42` composition KG (`|E|=2,000, |R|=200, φ=9.0, wd=0.1`).
   - Memorizes training splits by `12K` (`99.6%` ID atomic, `13.3%` held-out IID) and groks held-out two-hop composition to **`98.43%`** at `300K`.
   - Replicates Wang et al. (2024) mid-layer circuit shift (`12K -> 300K`): Layer-5 `r2` logit-lens MRR surges `0.002 -> 0.988` and $S[5, r_1]$ causal `mrr_drop` climbs nearly 10× (`0.068 -> 0.631`; disruption `11.7% -> 75.3%`).
2. **[M2 Frozen-Body Entity-Only Intervention (R1, R2, R3)](logs/2026-12-03-m2-frozen-body.md)**
   - Freezes `98.43%` of weights (`96.25M` params) and retrains only the `2,000` tied entity rows (`1.54M` params) from identical random init (`rows_seed=0`) for `100K` steps.
   - **R1 (M4 body, same `seed-42` graph):** Hits `94.1%` IID at `3.5K`, `98.43%` at `5K` (**60× faster** than M4 scratch), and **`99.73%`** at `100K`, recovering M4's exact entity geometry (**`0.8541`** mean cosine, **`2,000/2,000` (100.0%)** exact top-1 nearest-neighbor match).
   - **R2 (M4 body, fresh `seed-43` graph):** Reaches `41.80%` one-hop (`id_atomic`) but fails on held-out two-hop (**`2.13%`** IID, `-0.0049` cosine to M4).
   - **R3 (Random `seed-42` body, `seed-42` graph):** Fails on both one-hop (`1.73%`) and two-hop (`0.97%` IID; row L2 norm blows up >3× to `2.330`).
3. **[M3 & M3-inv Double Dissociation: Attention vs. MLPs+Embeddings on Fresh `seed-43` KG](logs/2026-12-06-m3-and-m3-inv.md)**
   - **M3 (Frozen attention, train MLPs + task `wte`; `39.48M` trainable / `58.30M` frozen):**
     - **M3-R2 (Frozen M4 attention):** Reaches **`95.50%`** held-out IID at `100K` (outpacing full M4 from scratch: `88.37% @ 100K`, `+24.2 pp` ahead at `40K`), reconstructing a crisp L1–L4→L5 routing circuit (`b_L5 = 1.000`, `r2_L5 = 0.636`, `r1` causal drop `L1–L4 = 0.923 -> 0.290`, `h = 0.000` at L2–L7).
     - **M3-R3 (Frozen random attention):** Memorizes training (`99.93%` `id_atomic`, `100.0%` `train_inferred`) but stalls at **`22.27%`** IID (`-73.23 pp` behind `M3-R2`), exhibiting total `r1` causal bypass (`0.000` across L1–L7; `r2_L5 = 0.088`).
   - **M3-inv (Frozen MLPs + full `wte`, train attention + `ln_1` + `wpe`; `19.70M` trainable / `78.09M` frozen):**
     - **M3-inv-R2 (Frozen M4 MLPs+`wte`):** Memorizes `seed-43` training (`99.67%` `id_atomic`, `99.97%` `train_inferred`) but fails on held-out two-hop (**`2.47%`** IID; diffuse late-layer causal drop, `r2_L5 = 0.018`).
     - **M3-inv-R3 (Frozen random MLPs+`wte`):** Partially memorizes (`64.73%` `id_atomic`, `73.97%` `train_inferred`) and fails on held-out two-hop (**`2.80%`** IID; `r2_L5 = 0.007`).
   - **Verdict:** Clean double dissociation — grokked **attention** carries a graph-agnostic compositional routing algorithm that transfers across KGs, while **MLPs + embeddings** store graph-specific factual knowledge.

---

## Summary Figures

| Figure | Description |
| --- | --- |
| [`results/figures/m4_grokking_curve.png`](results/figures/m4_grokking_curve.png) | M4 accuracy across all 5 evaluation splits over `300K` steps + OOD `eval_loss` / `train_loss` panel |
| [`results/figures/m4_circuit_replication.png`](results/figures/m4_circuit_replication.png) | Layer-5 logit-lens & causal emergence across `2K..300K` + `12K` vs `300K` vs `Δ` causal heatmaps |
| [`results/figures/m2_curves_r1_r2_r3.png`](results/figures/m2_curves_r1_r2_r3.png) | M2 R1 vs R2 vs R3 one-hop & held-out two-hop curves over `100K` steps with M4 scratch overlay |
| [`results/figures/m2_entity_alignment.png`](results/figures/m2_entity_alignment.png) | Entity-row cosine similarity, top-1 NN recovery rate, and L2 norm geometry vs M4 (`300K`) |
| [`results/figures/m3_double_dissociation_curves.png`](results/figures/m3_double_dissociation_curves.png) | M3 (`R2/R3`) vs M3-inv (`R2/R3`) 1-hop & held-out 2-hop curves on fresh `seed-43` KG (`0–100K`) with `M4` & `M2-R2` overlays |
| [`results/figures/m3_circuit_comparison.png`](results/figures/m3_circuit_comparison.png) | Layer-5 logit lens (`12K/40K/100K`) & `100K` causal-tracing `mrr_drop` heatmaps across all 4 M3 / M3-inv arms |

Reproduce all figures from derived JSON/CSV files:
```bash
python rerun/plot_results.py
python rerun/plot_m3_results.py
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
- **M3 Derived Results:**
  - [`results/m3/R2/{m3_info.json,curves.csv,curves.json,training_progress_scores.csv,circuit_results.json}`](results/m3/R2/m3_info.json)
  - [`results/m3/R3/{m3_info.json,curves.csv,curves.json,training_progress_scores.csv,circuit_results.json}`](results/m3/R3/m3_info.json)
- **M3-inv Derived Results:**
  - [`results/m3_inv/R2/{m3_inv_info.json,curves.csv,curves.json,training_progress_scores.csv,circuit_results.json}`](results/m3_inv/R2/m3_inv_info.json)
  - [`results/m3_inv/R3/{m3_inv_info.json,curves.csv,curves.json,training_progress_scores.csv,circuit_results.json}`](results/m3_inv/R3/m3_inv_info.json)

---

## Checkpoint Archive Locations (Not Committed to Git)

- **M4 (`46/46` full checkpoints):**
  - Google Drive: `MyDrive/MLP_KG_rerun/m4/`
  - Hugging Face (private): `TKJM552/mlp-kg-rerun-checkpoints/m4/`
  - `checkpoint-300000/model.safetensors` SHA-256: `973e45707934098c1ccf28de5e5777b9ff9cc0c2eed3c2cc77c02579cd8036b8`
- **M2 (`240/240` lightweight `rows.pt` checkpoints: 80 each for R1, R2, R3):**
  - Google Drive: `MyDrive/MLP_KG_rerun/m2/{R1,R2,R3}/`
- **M3 (`52/52` checkpoints: 26 each for R2, R3):**
  - Google Drive: `MyDrive/MLP_KG_rerun/m3/{R2,R3}/`
- **M3-inv (derived artifacts + `12K/40K/100K` checkpoints for R2, R3):**
  - Google Drive: `MyDrive/MLP_KG_rerun/m3_inv/{R2,R3}/`
- **Derived Bundle Snapshot:**
  - Google Drive: `MyDrive/MLP_KG_rerun/results_bundle/`
