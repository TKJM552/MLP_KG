# Experiment Log: M2 Frozen-Body Entity-Only Intervention (R1, R2, R3)

- **Date:** 2026-12-03
- **Status:** Complete & verified (`240/240` checkpoints synced to Google Drive; entity alignment computed)
- **Code Commit:** `2a622e7` (`TKJM552/MLP_KG`, branch `main`)
- **Frozen Body Source (R1/R2):** M4 `checkpoint-300000` (`973e45707934098c1ccf28de5e5777b9ff9cc0c2eed3c2cc77c02579cd8036b8`)

---

## 1. Objective & Design

Test whether a grokked 8-layer transformer body (`M4`, step `300K`) acts as a **graph-agnostic compositional reasoner** or instead stores **graph-specific relational operators / edge-table geometry** that tightly pin entity coordinates.

Across all three arms (`R1`, `R2`, `R3`), we freeze **98.43%** of model parameters (`96,247,296` params: all 8 transformer blocks, layer norms, positional embeddings, and all non-entity vocabulary rows, including the 200 relation embeddings, with zero weight decay on frozen tensors) and reinitialize **only the 2,000 tied entity rows** (`token IDs 50,257..52,256`, `2,000 × 768 = 1,536,000` trainable params = `1.57%`) identically via $\mathcal{N}(0, 0.02^2)$ with `rows_seed=0`. Each arm trains for `100,000` steps (`AdamW`, `lr=1e-4`, `wd=0.1`, `warmup=2,000`, `bs=512`, `fp16`), saving `80` lightweight `rows.pt` + `all_items.json` checkpoints (every `500` steps to `20K`, every `2K` to `100K`).

- **R1 (Same-Graph Recovery):** Frozen grokked M4 body + `seed-42` graph (same graph M4 trained on).
- **R2 (Fresh-Graph Transfer):** Frozen grokked M4 body + `seed-43` graph (same $|E|, |R|, \phi=9.0$, fresh PCG64 graph).
- **R3 (Random-Body Control):** Frozen randomly initialized `seed-42` body (`--init_weights`, no `--load_body`) + `seed-42` graph.

---

## 2. Provenance, Hardware & Storage

Exact provenance recorded in `results/m2/{R1,R2,R3}/m2_info.json`:

| Field | R1 | R2 | R3 |
| --- | --- | --- | --- |
| `body_source` | `pretrained_m4` | `pretrained_m4` | `random_init` |
| `body_checkpoint_sha256` | `973e4570...36b8` | `973e4570...36b8` | `null` |
| `frozen_tensors_sha256` | `763b07bf...b0474` | `763b07bf...b0474` | `1186593b...efa2f` |
| `initial_entity_rows_sha256` | `e56e1aa5...0db30c5` | `e56e1aa5...0db30c5` | `e56e1aa5...0db30c5` |
| Dataset (`manifest`) | `seed42_phi9.0` | `seed43_phi9.0` | `seed42_phi9.0` |
| Trainable / Frozen Params | `1,536,000` / `96,247,296` | `1,536,000` / `96,247,296` | `1,536,000` / `96,247,296` |

- **Full SHA-256 verification:**
  - M4 body checkpoint: `973e45707934098c1ccf28de5e5777b9ff9cc0c2eed3c2cc77c02579cd8036b8`
  - R1/R2 frozen tensors: `763b07bf1dcad8faded04863260b630adb67f5a78a5d1d5a44577417554b0474`
  - R3 random frozen tensors: `1186593b507b13776819c773d779734f81984bc19d703f3e87535219dfdefa2f`
  - Shared `rows_seed=0` initial entity matrix: `e56e1aa52c752273d8746150157a9c9be0db706e38242eb085ddf09ca0db30c5`
  - `seed43_phi9.0` manifest ([`results/manifests/seed43_phi9.0_manifest.json`](../results/manifests/seed43_phi9.0_manifest.json)): `train.json` `db6626231d457a32fda6cdc6f862103db5074410f0add3da3c491541e96b60b9`, `valid.json` `594253939f04b2b86bd1a6371c8d80ebbb766ea6347632dbb83890ecba0e5fe7`, `test.json` `19f8b1fc3834f734837dcc947d55fabd88d4dbc0172661f2467cd075413c040f`, `vocab.json` `0c529d0a075a78bb2f7285cd323e5ac308f2743b6709f55a68338bd36ff10241` (identical vocabulary).
- **Hardware:** Colab NVIDIA L4 for R1 (`0 -> 88K`), Colab NVIDIA A100-SXM4-40GB for R1 (`88K -> 100K`), R2 (`0 -> 100K`), and R3 (`0 -> 100K`).
- **Storage:** Google Drive `MyDrive/MLP_KG_rerun/m2/{R1,R2,R3}/` (`80 × 3 = 240/240` checkpoints verified).

---

## 3. Learning Dynamics: R1 vs. R2 vs. R3 (with M4 Scratch Reference)

Derived curves: [`R1/curves.csv`](../results/m2/R1/curves.csv) | [`R2/curves.csv`](../results/m2/R2/curves.csv) | [`R3/curves.csv`](../results/m2/R3/curves.csv)  
Figure: [`results/figures/m2_curves_r1_r2_r3.png`](../results/figures/m2_curves_r1_r2_r3.png)

| Arm | Step | `id_atomic` | `ood_atomic` | `train_inferred` | `test_inferred_iid` | `test_inferred_ood` | `eval_loss (OOD valid.json)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **R1** (M4 body, seed-42) | 3.5K | 99.77% | 85.90% | 99.77% | **94.10%** | 0.19% | 5.243 |
| **R1** (M4 body, seed-42) | 5K | 100.00% | 99.75% | 100.00% | **98.43%** | 0.19% | 5.347 |
| **R1** (M4 body, seed-42) | 20K | 100.00% | 100.00% | 100.00% | **99.73%** | 0.10% | 5.923 |
| **R1** (M4 body, seed-42) | 100K | **100.00%** | **100.00%** | **100.00%** | **99.73%** | 0.14% | 6.168 |
| **R2** (M4 body, seed-43) | 20K | 24.10% | 1.90% | 18.10% | 1.13% | 0.05% | 5.049 |
| **R2** (M4 body, seed-43) | 50K | 37.87% | 2.95% | 25.80% | 1.70% | 0.00% | 5.173 |
| **R2** (M4 body, seed-43) | 100K | **41.80%** | 3.20% | 28.67% | **2.13%** | 0.00% | 5.271 |
| **R3** (Random body, seed-42) | 20K | 1.27% | 0.10% | 1.93% | 0.97% | 0.24% | 5.208 |
| **R3** (Random body, seed-42) | 100K | **1.73%** | 0.20% | 2.57% | **0.97%** | 0.05% | 5.045 |
| *M4 scratch (reference)* | *100K* | *100.00%* | *100.00%* | *99.93%* | *88.37%* | *0.14%* | *6.662* |
| *M4 scratch (reference)* | *300K* | *99.97%* | *99.95%* | *99.90%* | *98.43%* | *0.24%* | *6.462* |

*(Note: `eval_loss` is evaluated on `valid.json`, which equals `test_inferred_ood` — inherited verbatim from upstream Wang et al.'s `composition.ipynb`.)*

**Key contrast:**
- **R1 eliminates grokking delay:** Re-learning only the 2,000 entity rows on the frozen M4 body reaches `94.1%` held-out two-hop accuracy by `3.5K` steps and `98.43%` by `5K` steps (matching M4's `300K` accuracy in **60× fewer steps**), peaking at `99.73%` (`+1.30 pp` above M4 `300K`).
- **R2 fails to transfer two-hop composition to a fresh graph:** On `seed-43`, `test_inferred_iid` stalls at `2.13%` (with `ood_atomic=3.20%`), even though `id_atomic` reaches `41.80%`.
- **R3 confirms the random body has negligible capacity via entity rows alone:** Both one-hop (`1.73%`) and held-out two-hop (`0.97%`) stay near random chance.

---

## 4. Entity-Row Geometric Alignment vs. M4 (300K)

Derived analysis: [`results/m2/entity_row_alignment.json`](../results/m2/entity_row_alignment.json) (reproduced via [`rerun/m2_entity_alignment.py`](../rerun/m2_entity_alignment.py), which transparently logs both the locally regenerated `rows_seed=0` init hash `ab3181e2d0b3a9c5...` and the recorded Colab training init hash `e56e1aa52c752273...` with `init_rows_sha256_match: false`: regenerated tensor SHA-256 differs from the recorded Colab training hash while all numerical alignment statistics agree within `1.24e-8` — plausibly a cross-architecture or PyTorch-version floating-point rounding difference in `normal_()`, though not independently verified on the original runtime) | Figure: [`results/figures/m2_entity_alignment.png`](../results/figures/m2_entity_alignment.png)

| Comparison (`100K` vs. `M4 300K`) | Same-Entity Cosine (mean ± SD) | Off-Diagonal Cosine (mean ± SD) | Top-1 NN Match | Reverse Top-1 NN | Mean Row L2 Norm (± SD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **R1 vs. M4** | **0.8541 ± 0.0133** (min 0.7884) | 0.0020 ± 0.0438 | **2,000 / 2,000 (100.0%)** | **2,000 / 2,000 (100.0%)** | **0.7686 ± 0.0230** |
| **R2 vs. M4** | -0.0049 ± 0.0362 | -0.0042 ± 0.0369 | 1 / 2,000 (0.05%) | 0 / 2,000 (0.00%) | 0.6831 ± 0.0150 |
| **R3 vs. M4** | 0.0080 ± 0.0357 | -0.0023 ± 0.0357 | 4 / 2,000 (0.20%) | 9 / 2,000 (0.45%) | 2.3305 ± 0.0650 |
| *R1 vs. Init (`rows_seed=0`)* | *0.0650 ± 0.0371* | *0.0002 ± 0.0361* | *134 / 2,000 (6.70%)* | *134 / 2,000 (6.70%)* | *Init: 0.5539 ± 0.0139* |
| *M4 (`300K`) reference* | — | — | — | — | *M4: 0.7329 ± 0.0156* |

Starting from completely random entity rows (`cosine = 0.0013` with M4 at init), R1 achieves **`100.0%` (`2,000/2,000`) exact 1-to-1 forward and reverse nearest-neighbor identity recovery** at **`0.8541` mean cosine** (`~31.3°` mean angular separation, min `0.7884`, off-diagonal `0.0020 ± 0.0438`) and closely matched L2 norm (`0.769` vs `0.733`). In contrast, R2 shows zero alignment with M4 (`-0.0049`), and R3 inflates entity norms >3× (`2.330`) without recovering either accuracy or geometry.

---

## 5. Interpretation & Explicit Caveats

**Interpretation:** Together, `R1 >> R2 >> R3` plus R1's `100.0%` (`2,000/2,000`) exact 1-to-1 nearest-neighbor identity recovery (`0.8541` mean cosine, `~31.3°` angular separation, L2 norm `0.769` vs `0.733`) demonstrate that M4's frozen transformer body does **not** implement a graph-independent compositional algorithm that transfers to arbitrary new KGs via entity-embedding re-indexing alone. Instead, the grokked transformer body encodes a highly specific relational-operator geometry coupled to the `seed-42` graph — rigid enough to act as a 1-to-1 inverse map pinning all 2,000 entity embeddings back into M4's strongly aligned per-entity directions within a few thousand steps.

**Explicit caveats:**
1. **R2 one-hop accuracy is still slowly creeping at `100K`:** R2's `id_atomic` rises from `37.9%` (`50K`) to `40.0%` (`80K`) to `41.8%` (`100K`) and has not completely plateaued, though held-out `test_inferred_iid` stays flat at `2.1%–2.5%` throughout `60K–100K`.
2. **Frozen M4 relation rows reused in R2:** In R2, the 200 relation token embeddings remained frozen from M4 (`seed-42`). Testing whether unfreezing relation rows alongside entity rows improves fresh-graph transfer is a natural next control.
3. **Single seed per run:** Each experimental arm (`M4`, `R1`, `R2`, `R3`) uses a single training/init seed (`manual_seed=42`, `rows_seed=0`).
