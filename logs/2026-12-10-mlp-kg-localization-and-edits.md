# Experiment Log: MLP-KG Localization, ID vs. OOD Microscope & Causal Rank-1 ROME MLP Edits (Steps 1 & 2)

- **Date:** 2026-12-10
- **Status:** Complete & verified (Steps 1 & 2 run locally on deterministic CPU `float32` / `float64` Cholesky at `$0` compute; all JSON summaries and publication figures verified)
- **Scripts:** [`rerun/mlp_kg_localize.py`](../rerun/mlp_kg_localize.py), [`rerun/mlp_kg_edit.py`](../rerun/mlp_kg_edit.py), [`rerun/plot_mlp_kg_steps12.py`](../rerun/plot_mlp_kg_steps12.py)
- **Checkpoints Analyzed:** Clean-slate **M4** (`seed 42`, $\phi=9.0$, `wd=0.1`, 8-layer GPT-2, `n_head=12, d_model=768, d_ff=3072`, tied `wte`/`lm_head`, `vocab_size_padded=52,464`):
  - Step 1: `12K`, `40K`, `110K`, `300K` (`checkpoint-300000/model.safetensors` SHA-256: `973e45707934098c1ccf28de5e5777b9ff9cc0c2eed3c2cc77c02579cd8036b8`)
  - Step 2: `300K` (grokked) vs. `12K` (memorized control)
- **Dataset:** `seed42_phi9.0` (`|E|=2,000, |R|=200, φ=9.0`) — [`results/manifests/seed42_phi9.0_manifest.json`](../results/manifests/seed42_phi9.0_manifest.json)
  - `train.json` SHA-256: `1f4c061be690e5627b91c4d57f6642a679ba41781865682cc7e2378edd1fb8d5` (`38,000` `id_atomic` + `2,000` `ood_atomic` + `342,000` `train_inferred`)
- **Derived Artifacts:**
  - [`results/mlp_kg/step1_localize.json`](../results/mlp_kg/step1_localize.json) (SHA-256 `5a29bed5...b617e8dc`)
  - [`results/mlp_kg/step2_edit.json`](../results/mlp_kg/step2_edit.json) (SHA-256 `5b9b19f4...f34c185a`)
  - [`results/figures/mlp_kg_step1_localization.png`](../results/figures/mlp_kg_step1_localization.png)
  - [`results/figures/mlp_kg_step2_causal_edits.png`](../results/figures/mlp_kg_step2_causal_edits.png)

---

## 1. Objective

Following our `M3` / `M3-inv` asymmetric component dissociation on a fresh KG independently sampled from the same generative distribution (`seed 43`) showing that grokked **attention** transfers compositional routing while **MLPs + embeddings** store graph-specific facts, Steps 1 and 2 test the stronger mechanistic claim: **do the MLPs of clean-slate M4 physically implement a two-stage factual Knowledge Graph (KG) store that can be localized layer-by-layer, explains OOD failure structurally, and can be causally rewritten with rank-1 MLP weight edits using strictly 1-hop prompts (zero 2-hop information)?**

---

## 2. Step 1 — MLP Layer Localization, Shared-Store Reuse & ID vs. OOD Microscope

Evaluated across `12K / 40K / 110K / 300K` (`N = 500` examples per split, `seed = 0`, exact manual residual-stream trace verified to `manual_forward_max_err = 0.0` at every checkpoint).  
Figure: [`results/figures/mlp_kg_step1_localization.png`](../results/figures/mlp_kg_step1_localization.png)

### 2.1 10× MLP vs. Attention DLA Dominance & Two-Stage MLP KG Architecture

Direct Logit Attribution (DLA, measured as target entity logit minus mean logit over all `2,000` entities, max exact residual reconstruction error $\le 3.1 \times 10^{-5}$) and cumulative full-vocabulary logit lens (`52,464` tokens) at `M4@300K`:

| Split (`M4@300K`, `N=500`) | Top-1 | MRR | $\sum \mathrm{DLA}_{\mathrm{MLP}}$ | $\sum \mathrm{DLA}_{\mathrm{Attn}}$ | MLP / Attn Ratio | Peak MLP Layers (DLA) | Logit-Lens MRR after `L4` / `L5` / `L6` / `L7` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `id_atomic` (pos 1) | 99.8% | 99.9% | **26.25** | **2.45** | **10.71×** | `L3–L4` (`4.63`, **`6.82`**) | **`99.7%`** / `100.0%` / `100.0%` / `99.9%` |
| `test_iid` Hop-1 (pos 1 $\to b$) | 100.0% | 100.0% | **26.41** | **2.29** | **11.53×** | `L3–L4` (`4.86`, **`6.88`**) | **`99.4%`** / `99.8%` / `100.0%` / `100.0%` |
| `train_inferred` Hop-1 (pos 1 $\to b$) | 100.0% | 100.0% | **26.50** | **2.53** | **10.46×** | `L3–L4` (`4.84`, **`6.85`**) | **`99.5%`** / `100.0%` / `100.0%` / `100.0%` |
| `ood_atomic` (pos 1) | 100.0% | 100.0% | **24.16** | **2.23** | **10.83×** | `L5–L7` (`3.71`, **`3.98`**, `3.57`) | **`84.4%`** / `94.1%` / `99.6%` / `100.0%` |
| `test_iid` Hop-2 (pos 2 $\to t$) | 98.8% | 99.2% | **18.36** | **6.74** | **2.72×** | `L5–L7` (`3.68`, `5.01`, **`5.68`**) | `16.6%` / `51.3%` / `92.6%` / **`99.2%`** |
| `train_inferred` Hop-2 (pos 2 $\to t$) | 99.8% | 99.9% | **20.19** | **7.73** | **2.61×** | `L5–L7` (`4.31`, `5.49`, **`6.25`**) | `21.9%` / `63.9%` / `97.8%` / **`99.9%`** |

**Key architectural findings:**
1. **10× MLP dominance for atomic fact retrieval:** Across all 1-hop splits at `M4@300K`, MLPs contribute **`10.5×–11.5×`** more direct logit margin than attention (`26.25` vs `2.45` on `id_atomic`; `26.41` vs `2.29` on `test_iid_hop1`), growing sharply from `2.82×` (`12.33` vs `4.37`) at `12K` to `10.71×` at `300K` as grokking concentrates factual recall in MLPs.
2. **Clean two-stage MLP KG bridged by `L5` attention:**
   - **Stage 1 — Hop-1 Store (`MLP_2..4`, peak `MLP_4`):** Resolves ID atomic facts $(h, r_1) \to b$ at pos 1 with `MLP_4` DLA peaking at `6.82–6.88` and cumulative logit-lens MRR reaching **`99.4%–99.7%`** after `MLP_4` (`98.8%–99.4%` Top-1). In our saved pos-1 residual-stream counterfactual patching boundary check (`diag_e_pos1_patching_boundary`, `N = 100` same-`r2`, diff-bridge, diff-tail `test_iid` pairs across `100` distinct `r2` relations, `seed = 0`), we log **both** per-checkpoint `valid_pairs` and a strictly matched **`fixed_300k_pairs`** cohort selected once on `M4@300K` and evaluated identically across all 4 checkpoints (`12K → 40K → 110K → 300K`):
     - On `fixed_300k_pairs` (unedited clean recip/donor acc `11%/11% @ 12K → 60%/58% @ 40K → 92%/87% @ 110K → 100%/100% @ 300K`), patching pos 1 after `MLP_ℓ` reveals the emergence of the `L5` attention handoff cliff:
       - **`M4@12K`:** swap `[1%, 1%, 1%, 2%, 0%, 0%, 0%, 0%]` (peak `MRR(t') = 0.099` at `L3`; on `12K` `valid_pairs`, peak is `17.0%` at `L1` and `7.0%` at `L4`).
       - **`M4@40K`:** swap `[4%, 26%, 27%, 24%, 9%, 0%, 0%, 0%]` (peak `MRR = 0.441` at `L2`; `valid_pairs` peaks `56.0%` at `L2`, `25.0%` at `L4 → 6.0%` at `L5`).
       - **`M4@110K`:** swap `[14%, 65%, 82%, 72%, 39%, 4%, 1%, 1%]` (peak `MRR = 0.878` at `L2`; `valid_pairs` peaks `88.0%` at `L2`, `35.0%` at `L4 → 1.0%` at `L5`).
       - **`M4@300K`:** swap **`52.0%` (`L0`) → `95.0%` (`L1`) → `99.0%` (`L2`, `MRR = 0.995`) → `97.0%` (`L3`) → `82.0%` (`L4`, `MRR = 0.890`, `9.0%` retention)**, then plunges **`-77 pp`** across `L5` attention to **`5.0%` after `MLP_5`** (`81.0%` retention, `MRR = 0.215`) and **`0.0%` after `MLP_6..7`** (`100.0%` retention) — pinpointing `L5` attention as the dominant inter-stage handoff boundary.
   - **Stage 2 — Hop-2 Store (`MLP_5..7`, peak `MLP_6..7`):** On grokked `test_iid` Hop-2 at `300K`, lower MLPs `L1–L3` contribute almost zero DLA (`0.43, 0.20, 0.35`; MRR after `L3` is only `5.3%`), then `MLP_5..7` surge to **`3.68, 5.01, 5.68`** (MRR climbs `16.6% [L4] -> 51.3% [L5] -> 92.6% [L6] -> 99.2% [L7]`). By contrast, at `12K`, `train_inferred` uses an **early direct shortcut** (`MLP_2..4` push MRR to `72.7%` by `L4` with `test_iid` stuck at `16.6%`), whereas grokking (`12K -> 40K -> 110K -> 300K`) extinguishes the early shortcut (`train_inferred` `L4` MRR drops `72.7% -> 21.9%`) and builds the staged upper-MLP Hop-2 store (`test_iid` `MLP_7` DLA rises `0.52 -> 1.63 -> 3.36 -> 5.68`).
3. **Single-layer knockout redundancy (`diag_b_mlp_knockout`):** Single-layer mean ablation at `L1..L7` produces small individual drops (`0.0–0.059` MRR at pos 1, `0.001–0.042` MRR at pos 2) because each stage spans a redundant 3-layer additive band (`MLP_2..4` and `MLP_5..7`), whereas `MLP_0` ablation causes a massive drop (`0.413` MRR / `78.4%` Top-1 at pos 2) because `MLP_0` transforms token embeddings for all downstream layers.

### 2.2 Shared-Store `(b, r2)` Neuron Reuse & Complete Double-Miss Explanation of OOD Failure

Comparing post-GELU `3,072`-d MLP activations (and `768`-d MLP outputs) at pos 1 of standalone 1-hop `[b, r2]` against pos 2 of 2-hop `[h, r1, r2]` across all four ID/OOD hop combinations at `M4@300K` (`N = 500` each):

| 2-Hop Cohort (`M4@300K`) | 1-Hop `h1` / `h2` Acc | 2-Hop `t` Top-1 (MRR) | `h_act` Centered Cos (`L5 / L6 / L7`) | Strict `same-r2, diff-b` Control (`L5 / L6 / L7`) | **`b`-Excess Centered Cos (`L5 / L6 / L7`)** | Top-50 Jaccard vs. `same-r2` / `rand` at `L6` |
| --- | ---: | ---: | --- | --- | --- | --- |
| **`ID-ID`** (`test_iid`) | 100.0% / 100.0% | **98.8%** (`99.2%`) | `0.241 / 0.254 / 0.250` | `0.078 / 0.075 / 0.079` | **`+0.163 / +0.179 / +0.171`** | **`0.109`** vs `0.038` (**2.9×**) / `0.0095` (**11.5×**) |
| **`ID-OOD`** (`mixed_id_ood`) | 100.0% / 100.0% | **1.4%** (`6.0%`) | `0.307 / 0.315 / 0.291` | `0.079 / 0.075 / 0.080` | **`+0.228 / +0.240 / +0.211`** | **`0.131`** vs `0.038` (**3.4×**) / `0.0102` (**12.8×**) |
| **`OOD-ID`** (`mixed_ood_id`) | 100.0% / 100.0% | **5.8%** (`12.8%`) | `0.114 / 0.125 / 0.132` | `0.089 / 0.097 / 0.104` | **`+0.025 / +0.028 / +0.028`** | `0.056` vs `0.047` (1.2×) / `0.0093` (6.0×) |
| **`OOD-OOD`** (`test_ood`) | 100.0% / 99.8% | **0.0%** (`1.4%`) | `0.157 / 0.166 / 0.170` | `0.092 / 0.095 / 0.102` | `+0.065 / +0.071 / +0.068` | `0.070` vs `0.045` (1.6×) / `0.0093` (7.6×) |

*(Note: `mlp_out` `b`-excess centered cosine on `ID-ID` is even higher: `+0.191 / +0.205 / +0.193` across `L5 / L6 / L7`, and `+0.250 / +0.267 / +0.230` on `ID-OOD`.)*

**Structural `id_atomic` vs. `ood_atomic` contrast (`diag_d_id_vs_ood` at `MLP_4`, pos 1):**

| Checkpoint | ID `||MLP_4_out||_2` | OOD `||MLP_4_out||_2` | ID vs. OOD Norm Gap | 5-Fold CV Linear Probe (`MLP_4_out` / `h_act`) |
| --- | ---: | ---: | ---: | ---: |
| `M4@12K` | `5.83` | `5.68` | `+2.7%` | `46.6%` / `49.2%` *(chance)* |
| `M4@40K` | `9.68` | `9.35` | `+3.5%` | `50.8%` / `48.9%` *(chance)* |
| `M4@110K` | `10.35` | `9.77` | `+5.8%` | `50.5%` / `50.6%` *(chance)* |
| **`M4@300K`** | **`11.89`** | **`8.35`** | **`+42.3%`** | **`66.2%`** / **`65.4%`** |

**Complete double-miss structural explanation of OOD 2-hop failure (`0.0%`):**
- **Miss 1 — Why `OOD-ID` fails (`5.8%`):** Although M4 knows `100.0%` of `ood_atomic` 1-hop facts by `300K`, OOD Hop-1 resolves **~2 layers late** (`L5..7` peak DLA `3.98` at `L6`, only `84.4%` MRR / `75.2%` Top-1 at `L4`, vs `99.7%` MRR / `99.4%` Top-1 for ID), missing the `L5` attention bridge window. Simultaneously, grokking builds a **`+42.3%` `L4` ID output-norm bulge** (`11.89` vs `8.35`, flipping to `OOD > ID` at `L6..7`: `8.89 vs 7.85`, `9.39 vs 8.31`) and **`66.2%`** linear ID/OOD separability at `L4`. Consequently, pos-2 `b`-excess reuse collapses to `+0.025..+0.028` (`OOD-ID` fails to deliver `b` across `L5` attention).
- **Miss 2 — Why `ID-OOD` fails (`1.4%`):** Here Hop 1 is ID and delivers bridge entity `b` cleanly across `L5` attention — pos-2 `(b, r2)` neuron reuse is actually *stronger* than on `ID-ID` (`b`-excess **`+0.228..+0.240`** across `L5..7`, `3.4×` Top-50 Jaccard over `same-r2`) — yet `MLP_5..7` still fails to output `t` (`1.4%` Top-1, `6.0%` MRR) because the OOD 2nd-hop fact $(b, r_2, t)$ was never trained inside the pos-2 attended representation subspace of `MLP_5..7` (and receives orthogonal message pressure `cos(id_atomic, ood_atomic) ≈ 0` in M4-MP).
- **Combined (`OOD-OOD = 0.0%`):** Suffers both misses simultaneously — confirming that OOD atomic facts are stored in a late-resolving, non-compositional MLP regime.

---

## 3. Step 2 — Causal Rank-1 ROME MLP Editing (Strictly 1-Hop Prompts ONLY)

To prove causally that the localized MLP bands *are* the live KG store read during two-hop reasoning, we apply exact closed-form Rank-1 ROME updates to GPT-2 `Conv1D` `c_proj.weight` (`shape [3072, 768]`, output $h_{\mathrm{act}} W + b$):
$$\Delta W = \frac{(C_l^{-1} k^*) \, (\delta v^*)^\top}{(k^*)^\top C_l^{-1} k^*}, \qquad C_l = \frac{1}{N} K^\top K + \lambda_l I, \quad \lambda_l = \alpha \frac{\mathrm{tr}(C_l)}{3072} \; (\alpha = 0.05),$$
with $C_l$ precomputed in `float64` Cholesky over `10,000` **1-hop `id_atomic` facts only** (zero 2-hop examples in any primary edit; `Conv1D` rank-1 identity verified to max abs error **`5.25e-06`** at `300K` and `5.96e-06` at `12K`, with bit-exact weight restoration after every edit).

> [!IMPORTANT]
> **Strict exact-target scoring:** Every 2-hop propagation accuracy below measures **exact Top-1 hit on the specific counterfactual target entity `t'`** across all `52,464` vocabulary tokens (`2,000` entities) — **not** merely "output changed from `t_old`".

Figure: [`results/figures/mlp_kg_step2_causal_edits.png`](../results/figures/mlp_kg_step2_causal_edits.png)

### 3.1 Suite A — Hop-1 Edit `(h, r1, b) -> (h, r1, b')` in `MLP_4.c_proj`

`N = 50` edits per method on both `M4@300K` and `M4@12K`. Evaluated on all `135` shared ID 2-hop paths `(h, r1, r2) -> t'` (`57` `train_inferred` + `78` unseen ID–ID 2-hop compositions [absent from `train.json`; `0/78` falling in the 3,000-item `test_inferred_iid` probe]), plus `57` OOD 2nd-hop paths `(b', r2_ood, t'_ood)`, `200` uncontaminated unrelated 1-hop (`u1`), `200` uncontaminated unrelated 2-hop (`u2`, unedited baseline `98.5%` @ `300K` / `12.0%` @ `12K`), and sibling edges `(h, r1')` / `(h', r1)` — with hard assertions enforcing `0` overlap between any specificity control and any edited edge in Suite A or Suite B, and compact per-edit worst-case `r→w` counts (`max_r2w_single_edit`, `n_edits_with_any_r2w`, plus full 50-edit lists) recorded in `step2_edit.json`:

| Method (Strictly 1-Hop Edit) | Ckpt | 1-Hop Eff | **All ID 2-Hop Flip (`N=135`)** | Train (`57`) / Unseen ID–ID (`78`) | Post `MRR(t')` / `p(t')` | `t_old` Post | OOD 2nd Hop (`57`) | `cos(δv, ΔW_U)` | Specificity (`u1 / u2 / sib`; `u2` flip / `r→w` [max/edit]) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`A1_ce_L4`** (CE-only @ `MLP_4`) | `300K` | 100.0% | **0.0%** (0/135) | 0.0% / 0.0% | `0.026` / `1e-4` | 99.3% | 0.0% | `0.665` | `100.0% / 98.50% / 100.0%` (`0.00%` / `0/9,850 = 0.00%` [`0`]) |
| `A1_ce_L0` (CE-only @ `MLP_0`) | `300K` | 100.0% | 12.6% (17/135) | 7.0% / 16.7% | `0.216` / `0.113` | 22.2% | 0.0% | `0.420` | `100.0% / 98.50% / 100.0%` (`0.00%` / `0/9,850 = 0.00%` [`0`]) |
| **`A2_proto1hop_L4`** (1-Hop Proto @ `MLP_4`) | **`300K`** | **100.0%** | **98.5% (133/135)** | **100.0% / 97.4%** | **`0.993` / `0.9835`** | **0.0%** | **0.0%** (0/57) | **`0.333`** | **`100.0% / 98.48% / 100.0%`** (`0.02%` / **`2/9,850 = 0.02%`** [`max 1`, `2/50` edits]) |
| `A1_ce_L4` (CE-only @ `MLP_4`) | `12K` | 100.0% | 0.7% (1/135) | 0.0% / 1.3% | `0.058` / `0.010` | 46.7% | 0.0% | `0.639` | `99.0% / 12.20% / 99.4%` (`0.58%` / `0/1,200 = 0.00%` [`0`]) |
| `A1_ce_L0` (CE-only @ `MLP_0`) | `12K` | 100.0% | 11.1% (15/135) | 8.8% / 12.8% | `0.213` / `0.065` | 25.2% | 0.0% | `0.372` | `99.0% / 12.36% / 99.4%` (`1.91%` / `1/1,200 = 0.08%` [`1`]) |
| **`A2_proto1hop_L4`** (1-Hop Proto @ `MLP_4`) | **`12K`** | **100.0%** | **15.6% (21/135)** | **8.8% / 20.5%** | **`0.277` / `0.087`** | 38.5% | **0.0%** (0/57) | `0.374` | `99.0% / 12.43% / 99.4%` (`2.01%` / `0/1,200 = 0.00%` [`0`]) |

**Why standard CE-only ROME gets `0.0%` while 1-Hop Entity Prototype ROME gets `98.5%` (explaining the ROME multi-hop ripple-effect gap):**
- Standard CE-only ROME (`A1_ce_L4`) minimizes $\|\delta v\|$ to maximize `p(b')` at the unembedding head, so $\delta v$ aligns heavily with the readout direction $W_U[b'] - W_U[b]$ (`cos = 0.665`, $\|\delta v\| = 10.60$). That flips the 1-hop logit (`100.0%`) while leaving the **off-unembedding component of the latent bridge representation** read by `L5` attention (which shows reduced alignment with the unembedding, `cos: 0.725 → 0.436`) largely intact — hence `99.3%` of 2-hop paths still predict `t_old` (`0.0%` ripple propagation).
- By replacing only the optimization target with the **pure 1-hop entity prototype** at `L4`, $\delta v = \mu_{\mathrm{1hop}}(b'; L_4) - h_{L_4}(h, r_1)$ (mean post-`MLP_4` residual across other 1-hop ID facts whose tail is `b'`, zero 2-hop data; `cos` with $\Delta W_U$ is only `0.333`, reflecting `L4`'s reduced alignment with the unembedding [`cos: 0.725 → 0.436`, leaving a substantial off-unembedding component]), a **single rank-1 update in `MLP_4.c_proj`** flips **`133/135` (`98.52%`)** of downstream 2-hop queries (`57/57 = 100.0%` memorized `train_inferred` AND `76/78 = 97.44%` unseen ID–ID 2-hop compositions [absent from `train.json`; `0/78` in the 3,000-item `test_inferred_iid` probe]) to the exact new answer `t'` with **`MRR = 0.9926`**, mean **`p(t') = 0.9835`** (up from `~1e-6`), and near-zero collateral damage on uncontaminated specificity suites: `u1 = 100.0%` (`0.00%` flip, **`0/10,000` `r→w`**), `sib_h = 100.0%` (`0/500`), `sib_r1 = 100.0%` (`0/500`), and `u2 = 98.48%` vs `98.50%` baseline (`0.02%` per-example flip, **`2/9,850 = 0.02%` `r→w`**, `max_r2w_single_edit = 1` across `2/50` edits).
- On memorized **`M4@12K`**, the identical edit yields only **`15.6%`** (`8.8%` train / `20.5%` unseen ID–ID), proving that surgical causal propagation is a direct consequence of the grokked two-stage circuit. And on **OOD 2nd hops**, even `M4@300K` gets **`0.0%` (`0/57`)**, causally confirming Step 1's `ID-OOD` second-stage miss!

### 3.2 Suite B — Hop-2 Edit `(b, r2, t) -> (b, r2, t')` in `MLP_6..7.c_proj`

`N = 50` edits per method on both `M4@300K` and `M4@12K`. Evaluated on all `857` incoming 2-hop paths `(h_i, r1_i, r2) -> t'` (`422` `train_inferred` + `435` unseen ID–ID 2-hop compositions [absent from `train.json`; `3/435` falling in the 3,000-item `test_inferred_iid` probe]; `807` remaining eval paths in secondary diagnostics `B2` after holding out 1 source 2-hop prompt per edit: `372 + 435` for `B2_secondary_train2hop` where `src ∈ train_inferred`, and `422 + 385` for `B2_secondary_unseen2hop` where `src ∉ train.json`), plus strict uncontaminated `same-r2, diff-b` 2-hop bleed control (`15` `train_inferred` control paths/edit = `750` total; unedited `99.73%` @ `300K` / `99.33%` @ `12K`):

- **Layer-7 Key Alignment Geometry:**
  - `M4@300K`: `cos(k_1hop, k_2hop) = 0.252`, **`cos(k_2hop_within_bridge) = 0.624`**, ROME transfer gain $(k_{\mathrm{2h}}^\top C^{-1} k_{\mathrm{1h}})/(k_{\mathrm{1h}}^\top C^{-1} k_{\mathrm{1h}}) = \mathbf{0.388}$, natural 1-hop top1–top2 logit margin = **`13.66`** (`13.6625` on `u1`).
  - `M4@12K`: `cos(k_1hop, k_2hop) = 0.387`, **`cos(k_2hop_within_bridge) = 0.353`**, ROME transfer gain = `0.237`, natural 1-hop top1–top2 logit margin = **`6.30`** (`6.3023` on `u1`).

| Method | Ckpt | Target Margin | 1-Hop Eff | **All Incoming 2-Hop Flip** | Train / Unseen ID–ID Flip | Post `MRR(t')` / `p(t')` | `same-r2, diff-b` Bleed (Post Acc) | Specificity (`u1 / u2`; `u2` flip / `r→w` [max/edit]) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `B1_pure1hop_L7_ce` (`[L7]`) | `300K` | CE `p≥0.99` | 100.0% | 1.1% (9/857) | 1.2% / 0.9% | `0.066` / `0.010` | **0.00%** (`99.73%`) | **`100.0%` / `98.50%`** (`0.00%` / `0/9,850` [`0`]) |
| `B1_pure1hop_L7_margin` (`[L7]`) | `300K` | `M = 28.0` | 100.0% | 30.2% (259/857) | 28.2% / 32.2% | `0.456` / `0.295` | **0.00%** (`99.73%`) | **`100.0%` / `98.48%`** (`0.02%` / `2/9,850` [`1`]) |
| **`B1_pure1hop_L6_L7_natband`** *(fair scale-matched)* | **`300K`** | **`10.93`** *(0.8× nat)* | **100.0%** | **55.7% (477/857)** | **56.6% / 54.7%** | **`0.667` / `0.516`** | **0.00%** (`99.73%`) | **`100.0%` / `98.48%`** (`0.02%` / **`2/9,850 = 0.02%`** [`1`]) |
| **`B1_pure1hop_L6_L7_natband`** *(fair scale-matched)* | **`12K`** | **`5.04`** *(0.8× nat)* | **100.0%** | **28.7% (246/857)** | **39.8% / 17.9%** | **`0.376` / `0.190`** | `0.13%` (`99.07%`) | `99.00% / 12.31%` (`1.26%` / `0/1,200 = 0.00%` [`0`]) |
| **`B1_pure1hop_L6_L7_band`** *(fixed `M=22`)* | **`300K`** | `22.0` *(1.6× nat)* | **100.0%** | **82.5% (707/857)** | **83.4% / 81.6%** | **`0.882` / `0.810`** | **0.00%** (`99.73%`) | **`100.0%` / `98.47%`** (`0.03%` / **`3/9,850 = 0.03%`** [`1`]) |
| `B1_pure1hop_L6_L7_band` *(fixed `M=22`)* | `12K` | `22.0` *(3.5× nat!)* | 100.0% | 84.2%* (722/857) | 93.6% / 75.2% | `0.878` / `0.788` | `2.27%`* (`96.93%`) | `98.99% / 12.40%` (`2.80%` / `2/1,200 = 0.17%` [`1`]) |
| `B2_secondary_train2hop_L7_natmargin` *(src ∈ train)* | **`300K`** | **`13.66`** *(1.0× nat)* | 0.0%† | **48.3% (390/807)** | **43.5% / 52.4%** | **`0.649` / `0.447`** | **0.00%** (`99.73%`) | **`100.0%` / `98.50%`** (`0.00%` / `0/9,850` [`0`]) |
| `B2_secondary_train2hop_L7_natmargin` *(src ∈ train)* | `12K` | `6.30` *(1.0× nat)* | 0.0%† | **0.0% (0/807)** | 0.0% / 0.0% | `0.015` / `0.002` | **0.00%** (`99.33%`) | `99.00% / 12.13%` (`0.47%` / `0/1,200` [`0`]) |
| **`B2_secondary_train2hop_L7_margin`** *(src ∈ train)* | **`300K`** | **`25.0`** | 2.0%† | **87.6% (707/807)** | **85.8% / 89.2%** | **`0.922` / `0.851`** | **0.00%** (`99.73%`) | **`100.0%` / `98.47%`** (`0.03%` / **`3/9,850 = 0.03%`** [`1`]) |
| `B2_secondary_train2hop_L7_margin` *(src ∈ train)* | `12K` | `25.0` | 12.0%† | **16.7% (135/807)** | 16.7% / 16.8% | `0.275` / `0.129` | `0.13%` (`99.07%`) | `99.00% / 12.37%` (`1.77%` / `0/1,200` [`0`]) |
| **`B2_secondary_unseen2hop_L7_natmargin`** *(src ∉ train)* | **`300K`** | **`13.66`** *(1.0× nat)* | 0.0%† | **30.6% (247/807)** | **27.7% / 33.8%** | **`0.515` / `0.292`** | **0.00%** (`99.73%`) | **`100.0%` / `98.50%`** (`0.00%` / **`0/9,850`** [`0`]) |
| `B2_secondary_unseen2hop_L7_natmargin` *(src ∉ train)* | `12K` | `6.30` *(1.0× nat)* | 0.0%† | **0.1% (1/807)** | 0.2% / 0.0% | `0.011` / `0.001` | **0.00%** (`99.33%`) | `99.00% / 12.16%` (`0.54%` / `1/1,200` [`1`]) |
| **`B2_secondary_unseen2hop_L7_margin`** *(src ∉ train)* | **`300K`** | **`25.0`** | 2.0%† | **74.5% (601/807)** | **69.2% / 80.3%** | **`0.852` / `0.731`** | **0.00%** (`99.73%`) | **`100.0%` / `98.50%`** (`0.00%` / **`0/9,850`** [`0`]) |
| `B2_secondary_unseen2hop_L7_margin` *(src ∉ train)* | `12K` | `25.0` | 0.0%† | **5.5% (44/807)** | 1.4% / 9.9% | `0.143` / `0.049` | `0.40%` (`98.93%`) | `99.00% / 12.30%` (`1.53%` / `2/1,200` [`1`]) |

*(Note: After eliminating control contamination, **all nine** `M4@300K` Suite B methods achieve **`0/10,000 = 0.00%` `r→w` on `u1`** [`max_r2w_single_edit = 0`], **`0/500 = 0.00%` `r→w`** on both `sib_b` and `sib_r2`, **`0.00%` bleed**, and **`0–3 / 9,850` (`≤0.03%`, `max_r2w_single_edit ≤ 1`) `r→w` on `u2`**. Minimal-CE `B2_secondary_train2hop_L7_ce` achieves `7.4%` [`60/807`, `MRR = 0.245`] at `300K` vs `0.0%` [`0/807`] at `12K`.)*

*\*Why scale-matched natural margin (`natband`) is the fair `300K vs. 12K` comparison:* At `12K`, the model's natural 1-hop logit margin is only `6.30` (vs `13.66` at `300K`), so fixed `M = 22.0` injects a **`3.49×` over-scaled** perturbation into `12K` (versus `1.61×` into `300K`) — causing **`2.27%` bleed to `t_new`** on `same-r2, diff-b` controls and sibling breakage (`sib_b`: `13/499`, `sib_r2`: `6/498`, whereas `300K` retains `0/500` on both siblings, `0.00%` bleed, `0/10,000` `u1`, and `3/9,850 = 0.03%` `u2` `r→w` [`max 1/edit`]). Under scale-matched natural margin (`0.8×` natural margin per layer), pure 1-hop editing in `[MLP_6, MLP_7]` achieves **`55.7%`** exact Top-1 flip (`56.6%` train / `54.7%` unseen ID–ID, `MRR = 0.667`) at `300K` — nearly **2× higher** than `12K`'s `28.7%` (`39.8%` train / `17.9%` unseen ID–ID, `MRR = 0.376`) — with **`0.00%` bleed**, **`0/10,000` `u1`**, and **`2/9,850 = 0.02%` `u2` `r→w`**. At fixed `M = 22.0`, pure 1-hop `[MLP_6, MLP_7]` editing reaches **`82.5%`** (`83.4%` train / `81.6%` unseen ID–ID, `MRR = 0.882`, `0.00%` bleed, `100.0%` sibling retention) on `M4@300K`.

*†Secondary diagnostic (`B2`, both `train_inferred` and genuinely `unseen` source keys):* Editing `MLP_7` with a **single** `train_inferred` 2-hop key `(h_0, r1_0, r2)` held out from the remaining eval paths (`B2_secondary_train2hop`) transfers across all other incoming bridges at **`48.3%` vs. `0.0%`** (natural margin) and **`87.6%` vs. `16.7%`** (`M = 25.0`, `MRR = 0.922`, `0.00%` bleed) for `300K` vs `12K`. Crucially, repeating the exact same intervention with a **genuinely unseen** 2-hop source prompt (`src ∉ train.json`, held out from both training and the remaining eval paths; `B2_secondary_unseen2hop`) transfers cleanly at **`30.6%` vs. `0.1%`** (natural margin) and **`74.5%` vs. `5.5%`** (`M = 25.0`, `69.2%` train / `80.3%` remaining unseen ID–ID, `MRR = 0.852`, `0.00%` bleed, **`0/9,850 = 0.00%` `u2` `r→w`**) — a **13.7×** grokking advantage tracking within-bridge key collapse (`cos: 0.353 -> 0.624`). Back-transfer from pos-2 `MLP_7` to 1-hop pos-1 `[b, r2]` is `0.0%–2.0%` at `300K`, reflecting the geometric offset (`cos(k_1hop, k_2hop) = 0.252`) between pos-1 `[b, r2]` and pos-2 attended `[h, r1, r2]` keys inside the shared `MLP_6..7` store.

---

## 4. Honest Limitations & Next Step (Reconciled with Step 3)

1. **Single model & seed in Steps 1–2 (resolved via `M3-R2@100K` in Step 3):** Steps 1–2 analyzed clean-slate `M4` (`seed 42`, $\phi=9.0$). Step 3 ([`2026-12-12-mlp-kg-geometry-and-m3.md`](2026-12-12-mlp-kg-geometry-and-m3.md)) prioritized independent cross-graph replication on fresh-graph **`M3-R2@100K`** (`seed 43`, frozen M4 attention + freshly trained MLPs & task `wte`) alongside activation-conditioned geometry and exact closed-form local Jacobians (`< 1.6e-7` error); the `M4-MP` explicit message-passing runs are tracked separately on the gradient-descent branch ([`2026-12-10-m4-explicit-mp.md`](2026-12-10-m4-explicit-mp.md)).
2. **Suite A prototype uses other 1-hop facts for `b'`:** `A2_proto1hop_L4` uses strictly 1-hop prompts (zero 2-hop information), estimating `μ_1hop(b'; L4)` from other 1-hop `id_atomic` edges whose tail is `b'` (available in any known KG).
3. **Suite B 1-hop-to-2-hop key offset (`cos = 0.252`, transfer gain `0.388`):** Because pos-2 `MLP_6..7` keys combine the `L5`-attended bridge state with `r2` rather than raw token `b`, a single-layer CE-only edit at `MLP_7` transfers weakly (`1.1%`), requiring either a 2-layer band (`[MLP_6, MLP_7]`: `55.7%` natural margin / `82.5%` `M=22`) or a 2-hop key (`B2`: `87.6%` train src / `74.5%` unseen src).
4. **Open beyond Step 3:** Direct data-free parameter-space KG extraction / `k = 0` jet-expansion readout from MLP weights (without running 1-hop prompt activations) remains an open follow-up to Step 3's activation-conditioned geometry and exact local Jacobians.

---

## 5. Provenance, Environment & Reproducibility

- **Compute:** Local Apple Silicon CPU (`torch.float32` forward/edit, `torch.float64` Cholesky), total runtime `~4.4 min` (Step 1) + `~7.0 min` (Step 2), cost **`$0`**.
- **Checkpoints:** Verified clean-slate `M4` (`checkpoint-300000/model.safetensors` SHA-256 `973e45707934098c1ccf28de5e5777b9ff9cc0c2eed3c2cc77c02579cd8036b8`), `seed 42` `train.json` SHA-256 `1f4c061be690e5627b91c4d57f6642a679ba41781865682cc7e2378edd1fb8d5`.
- **Reproduce:**
  ```bash
  python rerun/mlp_kg_localize.py
  python rerun/mlp_kg_edit.py
  python rerun/plot_mlp_kg_steps12.py
  ```
