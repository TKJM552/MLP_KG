# Experiment Log: Mathematical & Geometric Form of the Knowledge Graph inside `MLP_0..7` + Cross-Graph Replication on `M3-R2@100K` (Step 3)

- **Date:** 2026-12-12
- **Status:** Complete & verified (run 100% locally on deterministic Apple Silicon CPU `float32` / `float64` Cholesky at `$0` compute; `576.9s` total runtime; all exact Jacobian / VJP / forward / Conv1D / anti-contamination assertions passed)
- **Scripts:** [`rerun/mlp_kg_geometry.py`](../rerun/mlp_kg_geometry.py), [`rerun/plot_mlp_kg_step3.py`](../rerun/plot_mlp_kg_step3.py)
- **Checkpoints Analyzed:**
  - Clean-slate **M4** (`seed 42`, $\phi=9.0$, `wd=0.1`, 8-layer GPT-2, `n_head=12, d_model=768, d_ff=3072`, tied `wte`/`lm_head`, `vocab_size_padded=52,464`): `12K`, `40K`, `110K`, `300K` (`checkpoint-300000/model.safetensors` SHA-256: `973e45707934098c1ccf28de5e5777b9ff9cc0c2eed3c2cc77c02579cd8036b8`)
  - Independent fresh-graph **M3-R2@100K** (`seed 43`, frozen M4 attention + freshly trained MLPs & task `wte` from `m3_trainable.pt`, reconstructed with `verify_frozen=True`, `test_inferred_iid = 96.0%`)
- **Datasets:**
  - `seed42_phi9.0` (`|E|=2,000, |R|=200, φ=9.0`) — [`results/manifests/seed42_phi9.0_manifest.json`](../results/manifests/seed42_phi9.0_manifest.json) (`train.json` SHA-256: `1f4c061be690e5627b91c4d57f6642a679ba41781865682cc7e2378edd1fb8d5`)
  - `seed43_phi9.0` (`|E|=2,000, |R|=200, φ=9.0`) — [`results/manifests/seed43_phi9.0_manifest.json`](../results/manifests/seed43_phi9.0_manifest.json) (`train.json` SHA-256: `db6626231d457a32fda6cdc6f862103db5074410f0add3da3c491541e96b60b9`)
- **Derived Artifacts:**
  - [`results/mlp_kg/step3_geometry_and_m3.json`](../results/mlp_kg/step3_geometry_and_m3.json) (SHA-256: `986eee25c0b96a7b4322be309cb30bdede0622c57770c2e9b39cdc5bf229cb1a`)
  - [`results/figures/mlp_kg_step3_geometry.png`](../results/figures/mlp_kg_step3_geometry.png)
  - [`results/figures/mlp_kg_step3_m3_replication.png`](../results/figures/mlp_kg_step3_m3_replication.png)

---

## 1. Objective & Verification / Provenance

Steps 1 and 2 established *where* facts live in clean-slate M4 (a `10.7×` MLP-dominated two-stage store: `MLP_2..4` Hop-1 bridged by `L5` attention to `MLP_5..7` Hop-2) and proved causally that strictly 1-hop Rank-1 ROME edits rewrite downstream two-hop predictions (`98.5%` shared / `99.9%` non-shared via `A2_proto1hop_L4` vs. `0.0%` via `A1_ce_L4`). Step 3 asks the two deeper questions:

1. **What exact mathematical & geometric object is the Knowledge Graph inside `MLP_0..7`?** Is it a TransE translation space, a smooth graph-distance embedding, a relation-specific global linear operator $W_r$, or a **sparse, `(h, r)`-specific piecewise-linear associative dictionary projecting onto a compressed canonical entity-prototype manifold**?
2. **Do the localization, geometry, OOD manifold chasm, and `100%` causal prototype-ROME editing replicate on a completely independent graph (`seed 43`) with freshly trained MLPs (`M3-R2@100K`)?**

### Numerical & Provenance Verification
- **Checkpoint & graph provenance:** Verified `M4@300K` (`checkpoint-300000/model.safetensors` SHA-256 `973e4570...8036b8`), `seed 42` `train.json` (`1f4c061b...`), `seed 43` `train.json` (`db662623...`), and `M3-R2@100K` reconstruction via `reconstruct_gpt2_from_m3(..., verify_frozen=True)` confirming bit-exact frozen M4 attention (`id_atomic = 100.0%`, `ood_atomic = 100.0%`, `train_inferred = 100.0%`, `test_inferred_iid = 96.0%`, `test_inferred_ood = 0.2%`).
- **Exact operator algebra verification:**
  - Closed-form MLP Jacobians $J_{\mathrm{MLP}_l}(x) = W_{\mathrm{proj}}^\top \operatorname{diag}(\mathrm{GELU}'(z)) W_{\mathrm{fc}}^\top J_{\mathrm{LN}_2}(x)$ verified against `torch.autograd.functional.jacobian` to **`< 1.6e-7`** max absolute error across every checkpoint (`M4@12K`: `8.57e-8` / `1.01e-7`; `40K`: `1.27e-7` / `1.57e-7`; `110K`: `1.01e-7` / `1.53e-7`; `300K`: `1.16e-7` / `1.08e-7`; `M3-R2@100K`: `1.12e-7` / `1.08e-7` for `MLP_4` / `MLP_7`).
  - Batched end-to-end `L0..L4` Hop-1 VJP $\partial(Q^\top h_{L_4})/\partial e_h$ (`probe_Q_dim = 48`) verified against autograd to **`0.0`** max absolute error on all five models.
  - `M3-R2@100K` manual forward trace verified to **`0.0`** max error and `Conv1D` Rank-1 ROME algebra verified to **`4.768e-06`** max error.

---

## 2. Probe 3.1 — Entity Prototype Convergence, Compression, Reduced Unembedding Alignment & Graph Geometry (`M4@12K → 300K`)

Computed over all `38,000` `id_atomic` edges (`2,000` valid entities, mean in-degree `19.0`, min `5`), evaluated on `4,000` ID edges (exact leave-one-out [LOO] prototypes $\mu_{\mathrm{id}}^{(-i)}(t; L)$) and `2,000` `ood_atomic` edges queried against the ID prototype bank $\mu_{\mathrm{id}}(t; L)$.  
Figure: [`results/figures/mlp_kg_step3_geometry.png`](../results/figures/mlp_kg_step3_geometry.png) (Panels A & C)

### 2.1 Grokking Builds a Compressed Canonical `L4` Entity Manifold — and Excludes OOD

| M4 Checkpoint | `L4 h_L` ID LOO 1-NN (Cos / MRR) | `L4 h_act` ID LOO 1-NN (Cos) | `L4` OOD $\to \mu_{\mathrm{id}}$ 1-NN (`h_L` / `h_act`) | `L7` OOD $\to \mu_{\mathrm{id}}$ 1-NN (`h_L`) | `cos(μ_id(t; L4), e_t)` (Cen) | `L4` Proto PCA PR (`Top-50 Var`) | `wte` PCA PR (`Top-50 Var`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M4@12K` | `28.1%` (`0.271` / `0.429`) | `7.7%` (`0.118`) | `1.4%` (`0.120`) / `0.5%` | `25.9%` (`0.235`) | **`0.725`** | `152.5` (`48.0%`) | `341.5` (`26.3%`) |
| `M4@40K` | `77.7%` (`0.349` / `0.852`) | `32.1%` (`0.157`) | `3.4%` (`0.135`) / `0.8%` | `62.0%` (`0.264`) | `0.639` | `116.4` (`56.8%`) | `387.9` (`23.5%`) |
| `M4@110K` | `96.4%` (`0.422` / `0.978`) | `58.1%` (`0.193`) | `3.4%` (`0.126`) / `0.9%` | `48.8%` (`0.240`) | `0.554` | `89.8` (`66.1%`) | `412.2` (`23.0%`) |
| **`M4@300K`** | **`99.5%`** (**`0.597`** / **`0.997`**) | **`94.1%`** (**`0.439`**) | **`3.5%` (`0.127`) / `1.7%`** | **`18.1%`** (`0.201`) | **`0.436`** | **`77.7` (`74.1%`)** | **`400.4` (`24.2%`)** |

**Per-layer `M4@300K` manifold progression (`L0 → L7`, centered 2,000-way 1-NN):**
- `h_L` ID LOO: `L0 0.5% → L1 14.3% → L2 80.7% → L3 98.4% → L4 99.5% → L5 99.6% → L6 99.7% → L7 99.7%`.
- `MLP h_act` ID LOO: `L0 0.03% → L1 2.0% → L2 13.0% → L3 66.5% → L4 94.1% → L5 93.7% → L6 87.3% → L7 86.3%`.
- `h_L` OOD $\to \mu_{\mathrm{id}}(t)$: `L0 0.05% → L1 0.4% → L2 1.0% → L3 1.8% → L4 3.5% → L5 4.7% → L6 8.9% → L7 18.0%` (`h_act` at `L4`: `1.7%`).

**Key geometric discoveries:**
1. **Canonical ID node convergence & 2× subspace compression:** During grokking, all ~19 incoming ID edges $(h_i, r_i) \to t$ collapse onto a single canonical entity prototype $\mu_{\mathrm{id}}(t; L_4)$ with **`99.5%`** 2,000-way LOO 1-NN accuracy on `h_L4` (`cos: 0.271 → 0.597`) and **`94.1%`** directly inside the 3,072-d `MLP_4` post-GELU activation `h_act` (up from `7.7%` at `12K`). Simultaneously, the `L4` prototype manifold compresses by **2×** in PCA participation ratio (`PR: 152.5 → 77.7`, packing **`74.1%`** of variance into the top 50 PCs and `87.1%` into top 100), while `wte` stays full-rank (`PR: 400.4`, top-50 variance `24.2%`, inter-entity centered cosine `-0.0005`, an isotropic orthogonal simplex).
2. **Grokking inversion at `L4` (`12K → 300K`, `n = 1,500` edge pairs/type):** At `12K`, `L4` representations group by input tokens — `same_relation` (`0.436`) and `same_head` (`0.301`) dominate `same_tail` (`0.105`). By `300K`, grokking completely inverts the hierarchy: **`same_tail` surges to `0.393`** (`h_act`: `0.036 → 0.237`), overtaking both `same_head` (`0.301 → 0.229`) and `same_relation` (`0.436 → 0.171`), while `one_hop_chain` (`0.020`) and `random_edges` (`-0.003`) stay near zero.
3. **Reduced alignment with the unembedding explains Step 2's `0% vs 98.5%` ROME gap:** Over `12K → 300K`, alignment between the `L4` entity prototype and the tied unembedding vector `cos(μ_id(t; L4), e_t)` drops steadily from **`0.725` to `0.436`** (centered; raw `0.683 → 0.427`; identical after `ln_f`), leaving a substantial off-unembedding component. Grokking shifts the Hop-1 bridge code away from the logit readout `W_U` into a latent communication channel for `L5` attention with reduced alignment with the unembedding — explaining geometrically why CE-only `A1_ce_L4` (`cos(δv, ΔW_U) = 0.665`) hits `0%` 2-hop propagation while `A2_proto1hop_L4` (`cos = 0.333`) hits **`98.5%`** shared / **`99.9%`** non-shared.
4. **Killer `ID vs. OOD` manifold chasm:** Even though `M4@300K` gets `100.0%` on standalone `ood_atomic` 1-hop facts, OOD edges **never enter the `L4` canonical ID node manifold**: `ood_atomic → μ_id(t; L4)` achieves only **`3.5%`** 1-NN (`cos = 0.127`, `h_act` **`1.7%`**) vs. **`99.5%`** (`94.1%`) for ID — and reaches only **`18.1%`** even at `L7` (down from `62.0%` at `40K` as late grokking pulls the ID manifold further away from `W_U`).

### 2.2 What the Graph Is *Not*: Neither TransE, Nor Smooth Graph-Distance Metric, Nor a Global Linear Matrix $W_r$

Evaluated at `M4@300K` across `30` relations (`1,436` held-out ID edges, `309` OOD edges, ridge $\alpha$ cross-validated):

| Candidate Graph Geometry (`M4@300K`) | Metric | Observed Value | Verdict |
| --- | --- | ---: | --- |
| **Smooth graph-distance metric (`L4` proto)** | 1-hop / 2-hop / random neighbor cen-cos | **`0.0230`** / **`0.00007`** / `-0.00053` | **No** (entities remain orthogonal simplex; `wte`: `0.0259 / 0.0011 / -0.0005`) |
| **TransE translation (`t - h ≈ r`)** | Within-$r$ offset cos (`wte` / `L4`); held-out 1-NN | `0.0064` / `0.0163`; **`0.07%`** (`Top-10: 1.6%–4.1%`) | **No** (essentially chance `0.05%`) |
| **Global relation linear map $W_r$ (`wte → L4`)** | Held-out ID 1-NN / Top-10 / MRR (cen-cos) | **`1.53%`** / **`14.55%`** / `0.062` (`0.219`) | **Weak / insufficient** (OOD: `0.32%` 1-NN, `1.62%` Top-10, `0.038` cos) |
| **Global relation linear map $W_r$ (`L4 → L4` / `wte → wte`)** | Held-out ID 1-NN / Top-10 / MRR | `0.91% / 7.17% / 0.035` (`wte`: `0.63% / 4.60% / 0.029`) | **No** (cannot explain `99.5%` recall) |

---

## 3. Probe 3.2 — Exact Closed-Form MLP Jacobians & End-to-End `L0..L4` VJP (`M4@12K → 300K`)

Computed across `20` relations (`15` ID edges/rel = `300`, `5` OOD edges/rel = `100`, `15` 2-hop pos-2 paths/rel = `300`, plus `200` ID + `60` OOD edges for exact batched-VJP end-to-end `L0..L4` Jacobians).  
Figure: [`results/figures/mlp_kg_step3_geometry.png`](../results/figures/mlp_kg_step3_geometry.png) (Panel B)

| M4 Checkpoint | `MLP_4` Within-$r$ Cen-Cos (Across-$r$) | `MLP_4` Individual PR (`Top-50` Energy) | `MLP_4` Held-Out $R^2$: Rel $\bar{J}_r$ vs. Global $\bar{J}$ | `MLP_7` Within-$r$ Cen-Cos (PR) | `MLP_7` 2-Hop $\to$ 1-Hop Cen-Cos (`20`-Way Acc) | OOD $\to$ ID `20`-Way Acc (`MLP_4/6/7/E2E`) | E2E `L0..L4` Within-$r$ Cen-Cos (Across-$r$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M4@12K` | `0.295` (`-0.017`) | `90.6` (`52.0%`) | `0.551` vs `0.233` | `0.250` (`116.5`) | `0.488` (**`100%`**) | **`100%`** (all 4) | `0.284` (`-0.019`) |
| `M4@40K` | `0.230` (`-0.015`) | `89.9` (`53.7%`) | `0.472` vs `0.222` | `0.211` (`112.7`) | `0.439` (**`100%`**) | **`100%`** (all 4) | `0.221` (`-0.016`) |
| `M4@110K` | `0.178` (`-0.012`) | `76.9` (`58.5%`) | `0.364` vs `0.168` | `0.197` (`100.6`) | `0.381` (**`100%`**) | **`100%`** (all 4) | `0.192` (`-0.014`) |
| **`M4@300K`** | **`0.096`** (`-0.008`) | **`39.7` (`68.8%`)** | **`0.303` vs `0.188`** | **`0.134`** (`91.9`) | **`0.305`** (**`100%`**) | **`100%`** (all 4) | **`0.133`** (`-0.012`) |

*(At `M4@300K`, `MLP_6` closely tracks `MLP_7`: within-$r$ `0.137`, individual PR `86.7` [`58.5%` Top-50], 2-hop $\to$ 1-hop cen-cos **`0.305`** at **`100%`** 20-way accuracy.)*

**Mechanistic interpretation (reconciling Probe 3.1 + Probe 3.2):**
1. **`100%` relation identifiability across ID, OOD, and 2-hop $\to$ 1-hop:** Local MLP and end-to-end Jacobians retain a crisp relation-specific signature — `100.0%` 20-way relation classification across ID, OOD $\to$ ID, and 2-hop pos-2 $\to$ 1-hop pos-1 (`cos = 0.305` at `MLP_6/7`, confirming the shared Hop-2 operator between 1-hop and 2-hop queries).
2. **2.3× per-fact rank compression + *dropping* within-relation linearity proves a sparse piecewise-linear associative dictionary:** If grokking turned `MLP_4` into a single global relation matrix $W_r$, within-relation Jacobian consistency and held-out $R^2$ of the relation-mean Jacobian $\bar{J}_r$ would *increase* toward `1.0`. Instead, both **drop** sharply (`within_r cos: 0.295 → 0.096`; held-out $R^2$: `0.551 → 0.303` vs. global `0.188`), while each *individual* `(h, r)` Jacobian collapses **2.3×** in effective rank (`PR: 90.6 → 39.7`, Top-50 singular energy `52.0% → 68.8%`) and `L4` outputs collapse onto the `~78`-dim canonical prototype manifold (`99.5%` 1-NN). Together, Probes 3.1 and 3.2 establish that `MLP_4` is **not** a global linear operator per relation, but a **sparse, `(h, r)`-specific piecewise-linear associative dictionary** whose individual low-rank local Jacobians project each fact $(h, r_1)$ onto the shared `~78`-dim canonical entity manifold $\mu_{\mathrm{id}}(b; L_4)$.

---

## 4. Probe 3.3 — Non-Shared `r2'` Bonus Check (`M4@300K` vs. `M4@12K`)

In Step 2 Suite A, the `135` evaluated 2-hop paths shared an `r2` that existed for both `b` and `b'`. Probe 3.3 removes that restriction and tests **all `803` non-shared `r2'` paths** — relations `r2'` outgoing from the new bridge `b'` that were **not** outgoing from `b` (never valid for the original `(h, r1)` pair prior to the edit) — using the exact same `N = 50` strictly 1-hop edits:

| Method (`N = 50` 1-Hop Edits) | Ckpt | 1-Hop Eff | **Non-Shared `r2'` Exact Top-1 `t'` (`N = 803`)** | Post `MRR(t')` | Post `p(t')` | `cos(δv, ΔW_U)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`A2_proto1hop_L4`** | **`300K`** | **100.0%** | **`99.88%` (802 / 803)** | **`0.9994`** | **`0.9962`** | **`0.333`** |
| `A1_ce_L4` (CE-only ROME) | `300K` | 100.0% | `1.25%` (10 / 803) | `0.0320` | `0.0084` | `0.665` |
| `A2_proto1hop_L4` (mem. control) | `12K` | 100.0% | `18.68%` (150 / 803) | `0.2996` | `0.1126` | `0.374` |
| `A1_ce_L4` (CE-only control) | `12K` | 100.0% | `2.24%` (18 / 803) | `0.0736` | `0.0149` | `0.639` |

*(Pre-edit baseline on `t'` is `0.75%` [`6/803`] at `300K` and `0.37%` [`3/803`] at `12K`.)*  
Even for completely **brand-new two-hop queries `(h, r1, r2')`** whose relation `r2'` never co-occurred with `b`, a single strictly 1-hop Rank-1 prototype edit in `MLP_4` synthesizes the exact counterfactual target `t'` on **`802 / 803` (`99.88%`)** paths (`MRR = 0.9994`, `p(t') = 0.9962`), proving full compositional generalization over the live MLP KG.

---

## 5. Probe 3.4 — Independent Cross-Graph Replication on `M3-R2@100K` (`seed 43`, Frozen M4 Attention)

To rule out single-graph or single-run artifacts, we ran the full Step 1 + Step 2 Suite A + Step 3 geometry & Jacobian suite on reconstructed **`M3-R2@100K`** (`seed 43` fresh KG, frozen M4 attention, freshly trained MLPs + task `wte`; `255.15s` CPU).  
Figure: [`results/figures/mlp_kg_step3_m3_replication.png`](../results/figures/mlp_kg_step3_m3_replication.png)

### 5.1 Localization, 2×2 Mixed-Hop Double Miss & Manifold Geometry Replication

- **2×2 Mixed-Hop Accuracy (`N = 500`/split):** `ID-ID = 96.0%` (`MRR = 0.974`), `ID-OOD = 0.2%` (`MRR = 0.039`), `OOD-ID = 3.8%` (`MRR = 0.098`), `OOD-OOD = 0.2%` (`MRR = 0.009`), with `100.0%` on both `id_atomic` and `ood_atomic` 1-hop facts.
- **12× MLP dominance & shared-store `(b, r2)` neuron reuse:** MLP/Attn DLA ratio is **`12.08×`** on `id_atomic` (`25.09` vs `2.08`), `12.57×` on `test_iid_hop1` (`25.12` vs `2.00`), and `10.58×` on `test_iid_hop2` (`20.56` vs `1.94`). Pos-2 `b`-excess centered cosine over strict `same-r2, diff-b` control across `L5 / L6 / L7` cleanly replicates the double-miss signature: **`ID-ID` `+0.235 / +0.242 / +0.248`**, **`ID-OOD` `+0.215 / +0.202 / +0.195`** (delivers `b` cleanly yet fails readout), **`OOD-ID` `+0.038 / +0.036 / +0.039`**, **`OOD-OOD` `+0.027 / +0.026 / +0.027`**.
- **Earlier Hop-1 convergence (pre-trained frozen M4 attention effect) + exact `L4` manifold & OOD chasm:**
  - Because `M3-R2` inherits pre-trained grokked M4 attention from step 0, its freshly trained lower MLPs lock onto the canonical entity manifold **earlier** than scratch M4: `h_L` ID LOO 1-NN already hits **`57.8%` at `L1`** and **`89.8%` at `L2`** (vs. `14.3%` / `80.7%` on M4), reaching **`95.5%` at `L3`**, **`96.8%` at `L4`** (`cos = 0.434`), and **`99.5%` at `L7`**.
  - Meanwhile, the **`ID vs. OOD` manifold chasm** replicates identically: `OOD → μ_id(t)` is only **`1.3%` at `L2`**, **`2.4%` at `L3`**, and **`5.1%` at `L4`** (`cos = 0.147`) vs. `96.8%` ID!
  - `L4` prototype PCA compresses to the **exact same effective dimension**: **`PR = 77.3`** (`69.4%` Top-50 variance; `wte PR = 386.8`, `24.0%` Top-50) vs. M4's `PR = 77.7` (`74.1%`). Graph distance (`1-hop: 0.056`, `2-hop: 0.0005`), TransE (`0.07%` 1-NN), and global linear $W_r$ (`wte → L4`: `0.91%` 1-NN, `7.39%` Top-10) all fail identically.
  - Exact Jacobians replicate **`100%`** 20-way relation identifiability across `MLP_4/6/7` and E2E `L0..L4` (2-hop $\to$ 1-hop `MLP_6/7` cen-cos `0.387 / 0.377`, `100%` 20-way acc; `MLP_4` held-out $R^2$: `0.429` vs global `0.186`).

### 5.2 Causal Suite A Hop-1 Edits on `M3-R2@100K` (`N = 50` Edits, `seed 43`)

Because `M3-R2`'s pre-trained frozen M4 attention begins reading the pos-1 bridge state by `L3–L4` (consistent with its earlier `L2 = 89.8%` prototype convergence and earlier `M3-R2` `r1` causal curve in `logs/2026-12-06-m3-and-m3-inv.md`), editing at `MLP_2` (the exact pre-read handoff layer) replicates `99.2%–99.5%` causal propagation across `133` shared ID paths (`70` `train_inferred` + `63` unseen ID–ID 2-hop compositions [absent from `train.json`; `1/63` falling in the 3,000-item `test_inferred_iid` probe]) and `819` brand-new non-shared `r2'` paths, with **zero `u2` `r→w` breakage** on uncontaminated specificity controls:

| `M3-R2@100K` Method (`N = 50` 1-Hop Edits) | 1-Hop Eff | **Shared `r2` All ID (`N = 133`)** | Train (`70`) / Unseen ID–ID (`63`) | **Non-Shared `r2'` (`N = 819`)** | OOD 2nd Hop (`N = 42`) | `cos(δv, ΔW_U)` | Specificity (`u1 / u2 / sib`; `u2` flip / `r→w` [max/edit]) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`A2_proto1hop_L2`** *(handoff layer)* | **100.0%** | **`99.25%` (132/133)** (`MRR 0.996, p 0.989`) | **98.6% / 100.0%** | **`99.51%` (815/819)** (`MRR 0.997, p 0.990`) | `7.1%` (3/42) | **`0.231`** | **`100.0% / 96.50% / 99.8%`** (`0.01%` / **`0/9,650 = 0.00%`** [`0`]) |
| `A2_proto1hop_L3` | 100.0% | `93.23%` (124/133) (`MRR 0.961, p 0.901`) | `88.6% / 98.4%` | `95.36%` (781/819) (`MRR 0.972`) | `0.0%` (0/42) | `0.276` | `100.0% / 96.50% / 99.8%` (`0.00%` / **`0/9,650 = 0.00%`** [`0`]) |
| `A2_proto1hop_L4` *(post-read)* | 100.0% | `30.08%` (40/133) (`MRR 0.508, p 0.256`) | `20.0% / 41.3%` | `50.43%` (413/819) (`MRR 0.632`) | `0.0%` (0/42) | `0.317` | `100.0% / 96.49% / 99.8%` (`0.03%` / `1/9,650 = 0.01%` [`1`]) |
| **`A1_ce_L2`** *(CE-only control)* | 100.0% | **`0.0%` (0/133)** (`94.0%` old) | `0.0% / 0.0%` | `1.47%` (12/819) | `0.0%` (0/42) | `0.490` | `100.0% / 96.50% / 99.8%` (`0.00%` / `0/9,650 = 0.00%` [`0`]) |
| **`A1_ce_L4`** *(CE-only control)* | 100.0% | **`0.0%` (0/133)** (`97.7%` old) | `0.0% / 0.0%` | `0.61%` (5/819) | `0.0%` (0/42) | `0.607` | `100.0% / 96.50% / 99.8%` (`0.00%` / `0/9,650 = 0.00%` [`0`]) |

*(Unedited `M3-R2@100K` uncontaminated unrelated 2-hop baseline is `96.50%`; `A2_proto1hop_L2` preserves `u1 = 100.0%` [`0.00%` flip, `0/10,000` `r→w`], `sib_h = 99.8%` [`1/500`], `sib_r1 = 100.0%` [`0/500`], and `u2 = 96.50%` with `0.01%` per-example flip and **`0/9,650 = 0.00%` `right → wrong` breakage** [`max_r2w_single_edit = 0`, `n_edits_with_any_r2w = 0`].)*

---

## 6. Synthesis, Honest Limitations & Next Steps

### Unified Picture of the MLP Knowledge Graph (Steps 1–3)
Across two independent graphs (`seed 42` scratch M4 and `seed 43` frozen-attention `M3-R2`), grokking organizes the MLP knowledge graph into a remarkably crisp mathematical structure:
1. **Not TransE, not a metric graph embedding, and not a single linear map $W_r$ per relation.**
2. **Sparse, `(h, r)`-specific piecewise-linear associative dictionary $\to$ compressed `~78`-dim canonical entity-prototype manifold:** Lower MLPs compute low-rank, fact-specific local Jacobians (`MLP_4` individual PR `90.6 → 39.7`) that map all incoming ID edges $(h_i, r_i) \to b$ onto a single canonical entity prototype $\mu_{\mathrm{id}}(b)$ (`99.5%` LOO 1-NN on M4 `L4`, `96.8%` on `M3-R2` `L4`, `PR ≈ 77–78`) rotated away from `W_U` (`cos: 0.725 → 0.436`).
3. **Why standard CE-only ROME fails multi-hop ripple effects — and how 1-hop prototype ROME fixes it to `98.5%–99.9%`:** Because the bridge code is rotated away from `W_U`, CE-only edits write into the readout subspace (`cos = 0.665`) and get `0.0%` 2-hop propagation; targeting the 1-hop entity prototype hits **`98.5%–99.2%`** shared `r2` and **`99.5%–99.9%`** brand-new non-shared `r2'` with near-zero per-example collateral damage on strictly uncontaminated controls (`M4@300K`: `0/10,000` `u1`, `2/9,850 = 0.02%` `u2` `r→w` [`max 1/edit`], `0/500` siblings; `M3-R2@100K` at `L2`: `0/10,000` `u1`, **`0/9,650 = 0.00%`** `u2` `r→w` [`0.01%` flip, `max 0/edit`], `1/500` `sib_h`, `0/500` `sib_r1`).
4. **Why OOD 2-hop composition stays `0%`:** Even when `ood_atomic` 1-hop accuracy is `100%`, OOD edges completely miss the canonical ID node manifold (`3.5%` on M4, `5.1%` on `M3-R2`) — confirming the structural double-miss explanation across both graphs.

### Honest Limitations & Scope Shifts from Step 1–2 Plan
1. **Two graphs (`seed 42`, `seed 43`), single `φ = 9.0` regime:** Both are `|E|=2,000, |R|=200` synthetic composition KGs; natural-language multi-hop KGs may have noisier prototype clusters.
2. **Stage-2 Hop-2 editing on `M3-R2`:** Probe 3.4 ran Suite A (Hop-1 across `L2/L3/L4`, shared + non-shared + OOD) rather than repeating Suite B (Hop-2) on `M3-R2`.
3. **Explicit scope reconciliation with Step 1–2's "Next (Step 3)" note:**
   - **Exact local Jacobians vs. data-free `k = 0` jet expansions:** Probe 3.2 used exact closed-form input-conditioned MLP Jacobians (verified to `< 1.6e-7`) and exact end-to-end `L0..L4` VJPs (`0.0` error) rather than data-free `k = 0` jet paths, since raw token embeddings bypass `L0..L3` contextualization.
   - **Cross-graph `M3-R2@100K` replication vs. `M4-MP`:** Step 3 prioritized independent cross-graph replication on fresh-graph `M3-R2@100K` (`seed 43`) to test whether the MLP KG geometry generalizes beyond `seed 42`; `M4-MP` (`mp_wd = 1.0`) remains parked on the separate gradient-descent / message-passing branch.
   - **Direct data-free parameter-space weight extraction:** Extracting the KG directly from raw MLP weight matrices without prompt activations remains an explicit open next step beyond Step 3.

---

## 7. Provenance, Environment & Reproducibility

- **Compute:** Local Apple Silicon CPU (`torch.float32`, `float64` Cholesky, `PYTHONHASHSEED=0`, `seed=0`), total runtime **`576.9s`** (`~9.6 min`), cost **`$0`**.
- **Artifact SHA-256:** `results/mlp_kg/step3_geometry_and_m3.json` = `986eee25c0b96a7b4322be309cb30bdede0622c57770c2e9b39cdc5bf229cb1a`.
- **Reproduce:**
  ```bash
  PYTHONHASHSEED=0 python rerun/mlp_kg_geometry.py
  python rerun/plot_mlp_kg_step3.py
  ```
