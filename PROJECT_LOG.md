# MLP_KG Clean Rerun — Project Log

Clean, from-scratch replication and component-freezing intervention suite built on [`OSU-NLP-Group/GrokkedTransformer`](https://github.com/OSU-NLP-Group/GrokkedTransformer) (upstream commit `734ca65`, M4+M2 commit `2a622e7`, M3 commit `59e1fb5`, M3-inv commit `fd9b023`, M4-MP commit `087710d`).

---

## Experiment Logs

1. **[M4 Clean Rerun ($\phi = 9.0$) & Wang et al. Circuit Replication](logs/2026-12-02-m4-phi9-and-circuit.md)**
   - 8-layer GPT-2 trained `300K` steps on `seed-42` composition KG (`|E|=2,000, |R|=200, φ=9.0, wd=0.1`).
   - Memorizes training splits by `12K` (`99.6%` ID atomic, `13.3%` held-out IID) and groks held-out two-hop composition to **`98.43%`** at `300K`.
   - Replicates Wang et al. (2024) mid-layer circuit shift (`12K -> 300K`): Layer-5 `r2` logit-lens MRR surges `0.002 -> 0.988` and $S[5, r_1]$ causal `mrr_drop` climbs nearly 10× (`0.068 -> 0.631`; disruption `11.7% -> 75.3%`).
2. **[M2 Frozen-Body Entity-Only Intervention (R1, R2, R3)](logs/2026-12-03-m2-frozen-body.md)**
   - Freezes `98.43%` of weights (`96.25M` params) and retrains only the `2,000` tied entity rows (`1.54M` params) from identical random init (`rows_seed=0`) for `100K` steps.
   - **R1 (M4 body, same `seed-42` graph):** Hits `94.1%` IID at `3.5K`, `98.43%` at `5K` (**60× faster** than M4 scratch), and **`99.73%`** at `100K`, achieving **`100.0%` (`2,000/2,000`) exact 1-to-1 nearest-neighbor identity recovery** vs. M4 at **`0.8541`** mean cosine (`~31.3°` angular separation, L2 norm `0.769` vs `0.733`; reproduced via `rerun/m2_entity_alignment.py`).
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
4. **[M4-MP Explicit Full-KG Message Passing (`mp_wd=0.1` & `mp_wd=1.0`)](logs/2026-12-10-m4-explicit-mp.md)**
   - Decouples the `2,000` tied entity rows ($E_{\mathcal{E}}$, `1.54M` params) from minibatch autograd and updates them exclusively via explicit 3-term full-KG ($\mathcal{D}_1 \cup \mathcal{D}_2$, `382,000` edges) message passing (`M_in + M_out - M_global`, `mp_every=100`, `mp_lr=1e-3`, `cs=4096`, unit-rescaled `fp16` VJP, `seed 42`, $\phi=9.0$, `0 -> 150K` steps; verified `8/8` locally before launch).
   - **`M4-MP (mp_wd=0.1)`** (10× weaker cumulative entity decay): Reaches **`88.17%`** IID at 150K (`OOD valid.json eval_loss = 7.497`), with entity norm barely decaying (`||E||_F`: `54.2 -> 51.3`, `-5.3%`) and no Layer-3 bridge sharpening (`b_L3`: `0.842 -> 0.824`).
   - **`M4-MP (mp_wd=1.0)`** (matched cumulative entity decay): Overtakes clean-slate M4 at `90K`, crosses `90%` (`100K` vs `110K`) and `95%` (`130K` vs `150K`) **10K–20K steps faster**, and reaches **`96.90%`** IID at 150K (**`+1.83 pp`** over M4's `95.07%`; `OOD valid.json eval_loss = 5.715` vs `6.490`).
   - **Message-passing X-ray & circuit:** Pure radial norm compression (`||E||_F`: `50.2 -> 19.3`, `-61.6%`) with flat spectral-entropy effective rank (`~665 / 768`, zero rank collapse); message roles collapse ~100× into balanced `M_in ≈ M_out ≈ M_global` equilibrium (`~3–4.6 × 10^-3`); `cos(1hop_in, 2hop_in) ≈ +0.42` stays aligned while `cos(id_atomic, ood_atomic) ≈ 0` (explaining `0%` OOD two-hop); Wang et al. circuit sharpens upward (`b_L3`: `0.832 -> 0.521`, `r2_L5 = 0.973` train / `0.980` IID, `L2` $h$-drop `0.002` train / `0.063` IID, `L4` $r_1$-drop `0.895` IID).
5. **[MLP-KG Localization, ID vs. OOD Microscope & Causal Rank-1 ROME MLP Edits (Steps 1 & 2)](logs/2026-12-10-mlp-kg-localization-and-edits.md)**
   - **Step 1 (MLP Localization & ID vs. OOD Microscope on `M4@12K/40K/110K/300K`, `N=500`/split, local CPU `$0`):**
     - **10× MLP dominance & two-stage MLP KG:** At `M4@300K`, MLPs supply `10.7×` more direct logit margin than attention (`26.25` vs `2.45` on `id_atomic`; `26.41` vs `2.29` on `test_iid_hop1`) and separate into a **Hop-1 store (`MLP_2..4`, peak `MLP_4`, `99.4–99.7%` MRR)** and **Hop-2 store (`MLP_5..7`, peak `MLP_6..7`)** bridged by `L5` attention (`diag_e_pos1_patching_boundary`, `N = 100` `test_iid` pairs: `95–99%` swap after `MLP_1..3`, `82.0%` after `MLP_4` → **`5.0%`** after `MLP_5` → `0.0%` after `MLP_6..7`), replacing `12K`'s early `L2..4` shortcut.
     - **Shared-store `(b, r2)` neuron reuse & double-miss OOD explanation:** On `ID-ID` (`98.8%`), pos-2 `(b, r2)` activations reuse the standalone 1-hop `[b, r2]` store (`b`-excess centered cosine `+0.163..+0.179` over strict `same-r2, diff-b` control; Top-50 Jaccard `~3×` over `same-r2`, `~11×` over random). OOD failure is a clean **double miss**: `OOD-ID` (`5.8%`) resolves Hop-1 ~2 layers late (`L5..7`), missing `L5` attention amid a `+42.3%` `L4` ID norm bulge (`66.2%` linear separability); `ID-OOD` (`1.4%`) delivers `b` cleanly (`b`-excess `+0.211..+0.240`) yet `MLP_5..7` fails to retrieve `t` from the pos-2 attended state; `OOD-OOD` (`0.0%`) hits both misses.
   - **Step 2 (Causal Rank-1 ROME MLP Edits — Strictly 1-Hop Prompts, Exact Top-1 Target `t'` Hit out of `52,464` Tokens, `N=50`/suite):**
     - **Suite A — Hop-1 edit `(h, r1, b) -> (h, r1, b')` in `MLP_4.c_proj` (`134` ID paths = `70` `train_inferred` + `64` unseen ID–ID 2-hop [not in `train.json`; drawn i.i.d. with `test_inferred_iid`]; `39` OOD 2nd hops):** Standard CE-only ROME (`A1_ce_L4`) achieves `100%` 1-hop eff yet **`0.0%`** 2-hop flip (`100%` old) because $\delta v$ aligns with logit readout `W_U` (`cos = 0.660`), missing the orthogonal latent bridge subspace. Pure 1-hop Entity Prototype ROME (`A2_proto1hop_L4`, `cos = 0.327` with $\Delta W_U$) flips **`100.0%` (`134/134`, `MRR=1.000`, `p(t')=0.9978`)** with **0.00% `right → wrong` breakage** (`u1=100.0%` [`0/10,000`], `sib=100.0%` [`0/500`], `u2=97.74%` vs `97.50%` base [`0.26%` flip, `0/9,750` `r→w`]) at `M4@300K`, vs **`8.2%`** (`2.9%` train / `14.1%` unseen ID–ID; `4.94%` `u2` `r→w`) at `M4@12K` and **`0.0%`** (`0/39`) on OOD 2nd hops.
     - **Suite B — Hop-2 edit `(b, r2, t) -> (b, r2, t')` in `MLP_6..7.c_proj` (`854` incoming paths = `416` `train_inferred` + `438` unseen ID–ID 2-hop):** Pure 1-hop `[MLP_6, 7]` achieves **`50.0%`** (`50.2%` train / `49.8%` unseen ID–ID, `MRR=0.597`, `0.00%` bleed, `0.00%` `u2` `r→w`) at `300K` vs **`24.8%`** (`MRR=0.353`) at `12K` under fair scale-matched natural margin, and **`75.3%`** (`74.3%` train / `76.3%` unseen ID–ID, `MRR=0.823`, `0.00%` bleed, `100%` sibling retention) at fixed `M=22`. Secondary diagnostics at `MLP_7` (`N=804` remaining paths, `0.00%` bleed & `0.00%` `u2` `r→w` @ `300K`): editing with 1 `train_inferred` source key (`B2_secondary_train2hop`) flips **`81.0%`** vs **`14.4%`** at `M=25` (`40.9%` vs `0.1%` natural margin), and editing with 1 **genuinely unseen** source key (`src ∉ train.json`, `B2_secondary_unseen2hop`) flips **`75.7%`** (`72.1%` train / `79.6%` remaining unseen, `MRR=0.847`) vs **`6.1%`** at `M=25` (`37.2%` vs `0.1%` natural margin), tracking within-bridge key convergence (`cos: 0.358 -> 0.630`).
6. **[Mathematical & Geometric Form of the Knowledge Graph inside `MLP_0..7` + Cross-Graph Replication on `M3-R2@100K` (Step 3)](logs/2026-12-12-mlp-kg-geometry-and-m3.md)**
   - **Probe 3.1 (Entity Prototype Manifold, Orthogonal Bridge Rotation & Graph Geometry on `M4@12K..300K`, local CPU `$0`):**
     - **Compressed canonical ID manifold & grokking inversion:** At `M4@300K`, `L4` ID edges converge onto a canonical entity prototype $\mu_{\mathrm{id}}(t; L_4)$ with **`99.5%`** 2,000-way LOO 1-NN (`cos: 0.271 -> 0.597`) and **`94.1%`** directly inside `MLP_4 h_act` (up from `7.7%` at `12K`). PCA PR halves `152.5 -> 77.7` (`74.1%` variance in top 50 PCs) while `wte` stays full-rank (`PR 400.4`, orthogonal simplex `-0.0005`). `same_tail` (`0.105 -> 0.393`) overtakes both `same_head` (`0.301 -> 0.229`) and `same_relation` (`0.436 -> 0.171`).
     - **Orthogonal bridge rotation & OOD manifold chasm:** `cos(μ_id(t; L4), e_t)` rotates down `0.725 (12K) -> 0.436 (300K)` (explaining `A1_ce_L4 = 0%` vs `A2_proto1hop_L4 = 100%`), while `ood_atomic -> μ_id(t; L4)` sits at only **`3.5%`** 1-NN (`cos 0.127`; `h_act` `1.7%`; `18.0%` at `L7`). The KG is **not** TransE (`0.07%` 1-NN), **not** a smooth graph-distance metric (`1-hop 0.023`, `2-hop 0.0001`), and **not** a single global linear matrix $W_r$ (`1.5%` 1-NN, `14.6%` Top-10).
   - **Probe 3.2 (Exact Closed-Form MLP Jacobians `< 1.6e-7` & End-to-End `L0..L4` VJP `0.0` err):** `100%` 20-way relation identifiability across ID, OOD, and 2-hop pos-2 $\to$ 1-hop pos-1 (`cos = 0.305` at `300K`). Individual `MLP_4` Jacobian effective rank compresses **2.3×** (`PR: 90.6 -> 39.7`, Top-50 energy `52.0% -> 68.8%`) while within-relation Jacobian consistency *drops* (`0.295 -> 0.096`, held-out $R^2$: `0.551 -> 0.303` vs global `0.188`), proving `MLP_4` is a **sparse, `(h, r)`-specific piecewise-linear associative dictionary** projecting onto the shared `~78`-dim canonical node manifold. (Direct data-free `k = 0` jet / parameter-space weight extraction remains an explicit open next step.)
   - **Probe 3.3 (Non-Shared `r2'` Bonus Check):** `A2_proto1hop_L4` hits **`819/821 = 99.76%`** exact Top-1 on brand-new `r2'` paths (`MRR 0.9980`, `p 0.9932`) on `M4@300K` vs `12.18%` at `12K` and `0.37%` for CE-only ROME.
   - **Probe 3.4 (Independent Cross-Graph Replication on `M3-R2@100K`, `seed 43`, `verify_frozen=True`):** Prioritized cross-graph replication (`M4-MP` tracked separately): `ID-ID = 96.0%`, `ID-OOD = 0.2%`, `OOD-ID = 3.8%`, `OOD-OOD = 0.2%`; `L4` prototype 1-NN **`96.8%` ID vs `5.1%` OOD** (`PR = 77.3`); earlier Hop-1 handoff (`L2` already `89.8%` 1-NN under frozen M4 attention), so `A2_proto1hop_L2` hits **`100.0%` (`134/134`)** shared `r2`, **`99.38%` (`796/801`)** non-shared `r2'`, **`0.0%` (`0/60`)** OOD 2nd hop, and near-zero collateral damage (`u1=100.0%` [`0/10,000`], `sib=100.0%` [`0/500`], `u2=95.88%` vs `96.00%` base [`0.20%` flip, `13/9,600 = 0.14%` `r→w`]; `A1_ce = 0.0%`).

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
| [`results/figures/m4_mp_vs_m4_curves.png`](results/figures/m4_mp_vs_m4_curves.png) | 3-way M4 vs M4-MP (`mp_wd=0.1`, `mp_wd=1.0`) IID grokking curves, memorized/OOD splits, and OOD `eval_loss` (`0–150K`) |
| [`results/figures/m4_mp_telemetry_xray.png`](results/figures/m4_mp_telemetry_xray.png) | Explicit full-KG MP X-ray: `||E||_F` radial compression vs flat `effective_rank`, log-scale role norms, and message cosines |
| [`results/figures/m4_mp_circuit_comparison.png`](results/figures/m4_mp_circuit_comparison.png) | Two-hop bridge circuit across layers L1–L7 (`b_pos1_mrr`, `mrr_drop(h)`, `mrr_drop(r1)`) on `train_inferred` & `test_inferred_iid` |
| [`results/figures/mlp_kg_step1_localization.png`](results/figures/mlp_kg_step1_localization.png) | Step 1 MLP layer localization: exact DLA, logit-lens MRR (`12K` vs `300K`), knockout, Hop-2 grokking, `(b, r2)` neuron reuse & ID/OOD structural divergence |
| [`results/figures/mlp_kg_step2_causal_edits.png`](results/figures/mlp_kg_step2_causal_edits.png) | Step 2 causal Rank-1 ROME MLP edits (`M4@300K` vs `M4@12K`): Suite A Hop-1 (`100%` proto-ROME vs `0%` CE-only) & Suite B Hop-2 (`50–81%`, `0%` bleed) |
| [`results/figures/mlp_kg_step3_geometry.png`](results/figures/mlp_kg_step3_geometry.png) | Step 3 KG geometry inside `MLP_0..7` (`M4@12K -> 300K`): 2,000-way prototype convergence & OOD chasm, exact MLP/E2E Jacobians & 2.3× rank compression, and tail manifold vs TransE / $W_r$ |
| [`results/figures/mlp_kg_step3_m3_replication.png`](results/figures/mlp_kg_step3_m3_replication.png) | Step 3 cross-graph replication on `M3-R2@100K` (`seed 43`, frozen M4 attention): two-stage DLA, `100%` / `99.4%` causal prototype edits at `L2` handoff, and `L4` ID vs OOD manifold chasm |

Reproduce all figures from derived JSON/CSV files:
```bash
python rerun/plot_results.py
python rerun/plot_m3_results.py
python rerun/plot_m4_mp_results.py
python rerun/plot_mlp_kg_steps12.py
python rerun/plot_mlp_kg_step3.py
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
- **M4-MP Derived Results:**
  - [`results/m4_mp/{run_config.json,curves.csv,curves.json,eval_history.json,training_progress_scores.csv,circuit_results.json,circuit_results_iid.json}`](results/m4_mp/run_config.json)
  - [`results/m4_mp_wd1.0/{run_config.json,curves.csv,curves.json,eval_history.json,training_progress_scores.csv,circuit_results.json,circuit_results_iid.json}`](results/m4_mp_wd1.0/run_config.json)
- **MLP-KG Steps 1–3 Derived Results:**
  - [`results/mlp_kg/step1_localize.json`](results/mlp_kg/step1_localize.json), [`results/mlp_kg/step2_edit.json`](results/mlp_kg/step2_edit.json), [`results/mlp_kg/step3_geometry_and_m3.json`](results/mlp_kg/step3_geometry_and_m3.json)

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
- **M4-MP (`31/31` checkpoints + `mp_telemetry.jsonl` + logs per arm):**
  - `M4-MP (mp_wd=0.1)`: Google Drive folder ID `1rqqQWDFrMWLhPRreQg0LgNY8Xhai4_VM`
  - `M4-MP (mp_wd=1.0)`: Google Drive folder ID `1hSV6SZI4Bp2EewiKwWdiLCmPyASurCSc`
- **Derived Bundle Snapshot:**
  - Google Drive: `MyDrive/MLP_KG_rerun/results_bundle/`
