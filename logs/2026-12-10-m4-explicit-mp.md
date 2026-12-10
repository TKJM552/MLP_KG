# Experiment Log: M4-MP Explicit Full-KG Message Passing (`mp_wd=0.1` & `mp_wd=1.0`)

- **Date:** 2026-12-10
- **Status:** Complete & verified (`31/31` checkpoints per arm over `0 -> 150K` steps; full `train_inferred` & `test_inferred_iid` circuit evals complete; all artifacts synced to Google Drive)
- **Code Commit:** `087710d` (`TKJM552/MLP_KG`, branch `main` — `rerun/kg_graph.py`, `rerun/mp_engine.py`, `rerun/train_m4_mp.py`, `rerun/verify_mp_local.py`)
- **Dataset:** `seed42_phi9.0` (`|E|=2,000, |R|=200, φ=9.0`, identical to clean-slate M4) — [`results/manifests/seed42_phi9.0_manifest.json`](../results/manifests/seed42_phi9.0_manifest.json)
  - `train.json` SHA-256: `1f4c061be690e5627b91c4d57f6642a679ba41781865682cc7e2378edd1fb8d5` (`382,000` edges: `38,000` `id_atomic` + `2,000` `ood_atomic` + `342,000` `train_inferred`)

---

## 1. Objective & Exact Mathematical Formulation

To directly test and inspect the ReFactor-GNN view of training as **Level-2 message passing** over the training knowledge graph $\mathcal{D} = \mathcal{D}_1 \cup \mathcal{D}_2$ (`382,000` directed edges), we decouple entity-embedding optimization from standard transformer backpropagation in **M4-MP**:

1. **Body step (minibatch SGD / AdamW, zero autograd into entity rows):**
   - Standard 8-layer GPT-2 (`n_layer=8, n_head=12, d_model=768`, tied `wte`/`lm_head`, `vocab_size_padded=52,464`, `97,783,296` total params; `1,536,000` entity params across token IDs `50,257..52,256`).
   - On every minibatch (`batch_size=512`, `AdamW`, `lr=1e-4`, `wd=0.1`, `warmup=2,000`, `fp16`, `max_grad_norm=1.0`, `manual_seed=42`), the body optimizer updates all non-entity parameters (attention, MLPs, LayerNorms, positional embeddings, relation rows, special/unused rows) while strictly masking out gradients and weight decay on the `2,000` tied entity rows $E_{\mathcal{E}} \in \mathbb{R}^{2000 \times 768}$.
2. **Explicit full-KG message-passing step (every `mp_every=100` body steps):**
   - Holding the transformer body fixed, `rerun/mp_engine.py` streams over **all `382,000` training edges** (`mp_chunk_size=4096`, `mp_dtype="fp16"`, `mp_include_eos=False`) and constructs the exact 3-term tail-entity cross-entropy negative gradient on $E_{\mathcal{E}}$:
     - **Incoming tail attraction ($M_{\mathrm{in}}$):**
       $$M_{\mathrm{in}}(u) = \sum_{(h,\rho,u) \in \mathcal{N}_{\mathrm{in}}(u)} \bigl(1 - p(u \mid h,\rho)\bigr)\, z_{h,\rho}$$
     - **Outgoing head VJP ($M_{\mathrm{out}}$):**
       $$M_{\mathrm{out}}(u) = \sum_{(u,\rho,t) \in \mathcal{N}_{\mathrm{out}}(u)} J_{u,\rho}^{\top}\bigl(e_t - \bar{e}_{u,\rho}\bigr)$$
       computed via a single vector-Jacobian product on detached `inputs_embeds` with per-edge unit-norm VJP rescaling in `fp16` (preserving exact linearity without fp16 underflow, and accumulating zero `.grad` on model parameters).
     - **Global negative softmax repulsion ($M_{\mathrm{global}}$):**
       $$M_{\mathrm{global}}(u) = \sum_{(h,\rho,t) \in \mathcal{D} \setminus \mathcal{N}_{\mathrm{in}}(u)} p(u \mid h,\rho)\, z_{h,\rho}$$
   - Combined exact gradient:
     $$M_{\mathrm{net}} = M_{\mathrm{in}} + M_{\mathrm{out}} - M_{\mathrm{global}}, \qquad \nabla_{E_{\mathcal{E}}} \mathcal{L}_{\mathrm{tail}} = -\frac{M_{\mathrm{net}}}{|\mathcal{D}|}.$$
   - A dedicated entity `AdamW` (`mp_lr=1e-3`, `mp_warmup_steps=20` = `2,000` body steps, `1,500` total MP steps over `150K` body steps) steps $E_{\mathcal{E}}$ directly from $\nabla_{E_{\mathcal{E}}} \mathcal{L}_{\mathrm{tail}}$ under two decoupled weight-decay settings:
     - **`M4-MP (mp_wd=0.1)`:** nominal `wd=0.1` on the MP optimizer (resulting in **10× lower** cumulative decoupled decay per body step than M4, since $\mathrm{lr}_{\mathrm{mp}}\cdot \mathrm{wd}_{\mathrm{mp}} / \mathrm{mp\_every} = 10^{-3}\cdot 0.1 / 100 = 10^{-6}$ vs. M4's $10^{-4}\cdot 0.1 = 10^{-5}$).
     - **`M4-MP (mp_wd=1.0)`:** decay-matched control restoring cumulative entity decay to $10^{-3}\cdot 1.0 / 100 = 10^{-5}$ per body step, matching M4.

---

## 2. Local Verification & Independent Audit Summary

Before GPU launch, `rerun/verify_mp_local.py` (commit `087710d`) passed **8/8** end-to-end verification tests on CPU:
1. **`KGGraph` & M4 init parity:** Verified `382,000` edges (`40,000` 1-hop + `342,000` 2-hop), zero overlap with `test_inferred_iid` / `test_inferred_ood` (plus negative leakage test), and exact M4 GPT-2 parameter/tying parity (`97,783,296` params, `vocab_size_padded=52,464`).
2. **Exact algebraic gradient identity:** Verified `max_abs_diff < 1e-5` (fp32) against standard PyTorch autograd for both `include_eos=False` and `include_eos=True`, including self-loops, multi-chunk streaming, zero `.grad` leakage onto body parameters, and exact hop-split additivity.
3. **Body-step entity isolation:** 5 body steps with `wd=0.1` left all `2,000` entity rows bit-for-bit identical while updating body & relation rows.
4. **MP-step body isolation & tying:** Explicit MP step updated only $E_{\mathcal{E}}$, kept body & relation rows bit-for-bit identical, preserved `wte.weight is lm_head.weight`, and emitted finite telemetry.
5. **Exact save/resume parity:** 4 steps + `--resume` 4 steps matched 8 uninterrupted steps bit-for-bit across MP boundaries.
6. **Downstream tool compatibility:** Verified HuggingFace checkpoint loading, `rerun/eval_curves.py`, `rerun/circuit_eval.py`, and `--dry_run`.
7. **Low-loss cancellation-free precision (`tail_loss ~ 1e-6` and `1e-7`):** Explicit non-tail probability summation (`1 - p_tail = sum_{v != t} p_v`) and unit-rescaled `fp16` VJP verified against `fp64` ground truth without catastrophic cancellation or fp16 underflow.
8. **Crash-recovery hygiene:** Verified mid-checkpoint crash telemetry truncation, strict JSON validation (zero bare `NaN`/`Infinity`), `--keep_latest_state_only` pruning, and resume CLI mismatch warnings.

---

## 3. Three-Way Learning Curves (`M4` vs. `M4-MP wd=0.1` vs. `M4-MP wd=1.0`)

Derived data: [`results/m4/curves.csv`](../results/m4/curves.csv) | [`results/m4_mp/curves.csv`](../results/m4_mp/curves.csv) | [`results/m4_mp_wd1.0/curves.csv`](../results/m4_mp_wd1.0/curves.csv)  
Figure: [`results/figures/m4_mp_vs_m4_curves.png`](../results/figures/m4_mp_vs_m4_curves.png)

| Step | Run | `id_atomic` | `ood_atomic` | `train_inferred` | `test_inferred_iid` | `test_inferred_ood` | `eval_loss` (OOD) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **12K** | M4 (`wd=0.1`, end-to-end) | 99.60% | 75.65% | 99.50% | **13.33%** | 0.05% | 5.410 |
| **12K** | M4-MP (`mp_wd=0.1`) | 99.33% | 72.80% | 99.13% | 7.83% | 0.05% | 5.501 |
| **12K** | M4-MP (`mp_wd=1.0`) | 99.47% | 71.20% | 99.23% | 8.53% | 0.14% | 5.481 |
| **40K** | M4 (`wd=0.1`, end-to-end) | 99.80% | 99.95% | 99.97% | **57.80%** | 0.10% | 6.825 |
| **40K** | M4-MP (`mp_wd=0.1`) | 100.00% | 99.95% | 99.90% | 40.03% | 0.05% | 6.912 |
| **40K** | M4-MP (`mp_wd=1.0`) | 99.93% | 100.00% | 99.97% | 47.43% | 0.10% | 6.237 |
| **100K** | M4 (`wd=0.1`, end-to-end) | 100.00% | 100.00% | 99.93% | 88.37% | 0.14% | 6.662 |
| **100K** | M4-MP (`mp_wd=0.1`) | 99.97% | 100.00% | 99.93% | 78.73% | 0.24% | 7.360 |
| **100K** | M4-MP (`mp_wd=1.0`) | 99.97% | 100.00% | 99.93% | **90.87%** | 0.05% | **5.673** |
| **150K** | M4 (`wd=0.1`, end-to-end) | 99.97% | 99.85% | 100.00% | 95.07% | 0.19% | 6.490 |
| **150K** | M4-MP (`mp_wd=0.1`) | 99.97% | 99.95% | 99.93% | 88.17% | 0.14% | 7.497 |
| **150K** | M4-MP (`mp_wd=1.0`) | **100.00%** | **100.00%** | 99.97% | **96.90%** | 0.00% | **5.715** |
| *300K* | *M4 ref (`wd=0.1`)* | *99.97%* | *99.95%* | *99.90%* | *98.43%* | *0.24%* | *6.462* |

**Grokking milestones (`test_inferred_iid` first crossing):**

| Run | ≥ 50% | ≥ 80% | ≥ 90% | ≥ 95% | 150K Endpoint |
| --- | ---: | ---: | ---: | ---: | ---: |
| **M4** (`wd=0.1`) | 34K (`50.50%`) | 80K (`81.60%`) | 110K (`90.07%`) | 150K (`95.07%`) | `95.07%` |
| **M4-MP** (`mp_wd=0.1`) | 60K (`57.50%`) | 110K (`80.00%`) | — *(not reached)* | — *(not reached)* | `88.17%` |
| **M4-MP** (`mp_wd=1.0`) | 50K (`56.87%`) | 80K (`81.37%`) | **100K (`90.87%`)** | **130K (`95.07%`)** | **`96.90%` (+1.83 pp vs M4)** |

---

## 4. Wang et al. (2024) Circuit Replication (`train_inferred` & `test_inferred_iid`)

Evaluated with `rerun/circuit_eval.py` (`n=300`, `sample_seed=0`) at `12K / 40K / 100K / 150K` on both `train_inferred` and held-out `test_inferred_iid` (M4 baseline evaluated on `train_inferred`).  
Derived results: [`m4_mp/circuit_results.json`](../results/m4_mp/circuit_results.json) | [`m4_mp/circuit_results_iid.json`](../results/m4_mp/circuit_results_iid.json) | [`m4_mp_wd1.0/circuit_results.json`](../results/m4_mp_wd1.0/circuit_results.json) | [`m4_mp_wd1.0/circuit_results_iid.json`](../results/m4_mp_wd1.0/circuit_results_iid.json)  
Figure: [`results/figures/m4_mp_circuit_comparison.png`](../results/figures/m4_mp_circuit_comparison.png)

| Run (Split) | Step | Base Acc | `b` @ L3 | `b` @ L5 | `r2` @ L5 | Drop $h$ @ L1 | Drop $h$ @ L2 | Drop $r_1$ @ L4 | Drop $r_1$ @ L5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M4-MP `wd=1.0`** (`train_inferred`) | 40K | 100.0% | 0.832 | 0.998 | 0.065 | 0.620 | 0.068 | 0.356 | 0.081 |
| **M4-MP `wd=1.0`** (`train_inferred`) | 100K | 100.0% | 0.558 | 0.990 | 0.910 | 0.568 | 0.022 | 0.656 | 0.166 |
| **M4-MP `wd=1.0`** (`train_inferred`) | **150K** | **100.0%** | **0.521** | 0.958 | **0.973** | 0.576 | **0.002** | **0.757** | 0.266 |
| **M4-MP `wd=1.0`** (`test_inferred_iid`) | 100K | 91.7% | 0.545 | 0.976 | 0.971 | 0.758 | 0.120 | 0.817 | 0.497 |
| **M4-MP `wd=1.0`** (`test_inferred_iid`) | **150K** | **96.7%** | **0.485** | 0.936 | **0.980** | 0.734 | **0.063** | **0.895** | **0.564** |
| **M4-MP `wd=0.1`** (`train_inferred`) | 40K | 100.0% | 0.842 | 0.994 | 0.011 | 0.608 | 0.080 | 0.348 | 0.091 |
| **M4-MP `wd=0.1`** (`train_inferred`) | 150K | 100.0% | 0.824 | 0.990 | 0.461 | 0.554 | 0.010 | 0.733 | 0.227 |
| **M4-MP `wd=0.1`** (`test_inferred_iid`) | 150K | 88.3% | 0.812 | 0.997 | 0.587 | 0.682 | 0.110 | 0.812 | 0.534 |
| *M4 ref* (`train_inferred`) | 110K | 100.0% | 0.770 | 0.998 | 0.724 | 0.494 | 0.005 | 0.658 | 0.192 |
| *M4 ref* (`train_inferred`) | 300K | 100.0% | 0.646 | 0.993 | 0.988 | 0.265 | 0.000 | 0.892 | 0.631 |

**Key circuit findings:**
- **Upward bridge sharpening occurs only under radial norm compression (`wd=1.0`):** In `M4-MP (wd=1.0)`, early Layer-3 bridge readout (`b_pos1_mrr` at L3) sharpens dramatically upward from `0.832` (40K) → `0.558` (100K) → `0.521` (150K; `0.485` on IID), paralleling and exceeding M4's `0.891` (40K) → `0.646` (300K) shift, while Layer-5 deferred `r2` retention surges to `0.973` (train) / `0.980` (IID) — nearly matching M4's `300K` value (`0.988`) in half the steps. By contrast, `M4-MP (wd=0.1)` shows virtually **no** L3 sharpening (`0.842 -> 0.824`) and lags on L5 `r2` retention (`0.461` train / `0.587` IID).
- **Direct $h$-shortcut collapse & strong $r_1$ causal bottleneck:** At 150K, `M4-MP (wd=1.0)` drives `mrr_drop(h)` at L2 down to `0.002` (train) / `0.063` (IID, vs `0.110` for `wd=0.1`) and achieves `mrr_drop(r1) = 0.895` at L4 (`0.564` at L5) on held-out `test_inferred_iid`, matching M4's 300K L4 bottleneck (`0.892`).

---

## 5. Explicit Message-Passing Telemetry X-Ray (`1,500` Full-KG MP Passes)

Source: `mp_telemetry.jsonl` (`1,500` passes per arm, every 100 body steps; archived on Google Drive & local `results/{m4_mp,m4_mp_wd1.0}/mp_telemetry.jsonl`, excluded from git due to ~9.5 MB/file size).  
Figure: [`results/figures/m4_mp_telemetry_xray.png`](../results/figures/m4_mp_telemetry_xray.png)

| Metric | `M4-MP (wd=0.1)` (Init → Peak → 150K) | `M4-MP (wd=1.0)` (Init → Peak → 150K) |
| --- | --- | --- |
| Entity Frobenius norm `||E||_F` | `24.77` → `54.18` (26.3K) → `51.31` (**−5.3%**) | `24.77` → `50.17` (14.2K) → `19.26` (**−61.6%**) |
| Mean entity row L2 norm | `0.554` → `1.209` (20K) → `1.147` | `0.554` → `1.116` (16K) → `0.430` |
| Spectral-entropy `effective_rank` (max 768) | `726.1` → `669.1` (18K) → `673.7` (**flat**) | `726.1` → `664.1` (22K) → `664.6` (**flat**) |
| `||M_in||_F / |D|` | `0.621` (0.1K) → `0.028` (12K) → `0.0037` (150K) | `0.621` (0.1K) → `0.030` (12K) → `0.0046` (150K) |
| `||M_out||_F / |D|` | `0.030` → `0.033` (10K) → `0.0029` (150K) | `0.030` → `0.035` (10K) → `0.0043` (150K) |
| `||M_global||_F / |D|` | `0.035` → `0.417` (1K) → `0.0036` (150K) | `0.035` → `0.418` (1K) → `0.0044` (150K) |
| `cos(1hop_in, 2hop_in)` (mean over 2,000 entities) | `+0.976` → `+0.448` (20K) → `+0.259` (150K) | `+0.976` → `+0.489` (20K) → **`+0.424`** (150K) |
| `cos(1hop_out, 2hop_out)` | `+0.420` → `+0.120` (20K) → `+0.101` (150K) | `+0.420` → `+0.130` (20K) → **`+0.209`** (150K) |
| `cos(id_atomic, ood_atomic)` | `≈ 0` (`+0.000` @ 12K, `+0.018` @ 150K) | `≈ 0` (`+0.001` @ 12K, `+0.017` @ 150K) |
| `cos(M_in, M_out)` | `≈ 0` (`-0.002` @ 12K, `+0.000` @ 150K) | `≈ 0` (`-0.001` @ 12K, `+0.020` @ 150K) |
| `cos(M_in, -M_global)` | `-0.999` (0.1K) → `-0.513` (20K) → `-0.250` (150K) | `-0.999` (0.1K) → `-0.564` (20K) → `-0.450` (150K) |

**Three mechanistic takeaways from the X-ray:**
1. **Pure radial compression, zero rank collapse:** Under `wd=1.0`, entity embeddings undergo a massive **−61.6%** Frobenius norm contraction (`50.17 -> 19.26`) during grokking while spectral-entropy effective rank stays completely flat at **`~665 / 768`** (and participation ratio even recovers slightly from `255` → `301`). Grokking does **not** collapse entity dimensionality; it compresses entity vectors radially while preserving full isotropic angular capacity.
2. **Two-order-of-magnitude collapse into 3-way message equilibrium:** During memorization (`0–12K`), `M_in` and `M_global` dominate `M_out` by ~10× (`~0.3–0.6` vs `~0.03`). Once training splits saturate (`tail_acc > 99.8%`, `tail_loss ~ 10^-2` → `10^-3`), all three message roles collapse by ~100× into a tight, balanced equilibrium (`||M_in|| ≈ ||M_out|| ≈ ||M_global|| ≈ 3–4.6 × 10^-3`) that persists across `20K–150K`.
3. **Hop alignment vs. ID/OOD orthogonality in message space:** Throughout grokking (`20K–150K`), incoming 1-hop and 2-hop messages remain substantially aligned (`cos(1hop_in, 2hop_in) ≈ +0.42–+0.49` under `wd=1.0`, with outgoing 1-hop/2-hop alignment rising to `+0.21`), whereas `id_atomic` and `ood_atomic` messages are strictly orthogonal (`cos ≈ 0.00–0.02`) and incoming vs. outgoing role messages are orthogonal (`cos(M_in, M_out) ≈ 0`).

---

## 6. Scientific Interpretation & Honest Limitations

- **Why `M4-MP` lags early (`0–60K`) yet overtakes `M4` under matched decay (`wd=1.0`):** Updating entity embeddings only once every `mp_every=100` body steps creates an early coordination lag while the body rapidly memorizes (`12K` IID: `8.5%` vs M4 `13.3%`; `40K`: `47.4%` vs `57.8%`). Once memorization saturates, full-KG exact gradients eliminate minibatch variance across all `382,000` edges, and when entity weight decay is properly matched to M4's cumulative per-step decay (`mp_wd=1.0`), `M4-MP` overtakes M4 at `90K` (`86.67%` vs `85.40%`), crosses `90%` (`100K` vs `110K`) and `95%` (`130K` vs `150K`) **10K–20K steps earlier**, finishes **`+1.83 pp` higher** at 150K (`96.90%` vs `95.07%`), and lowers OOD validation loss by `0.78` nats vs M4 (`5.715` vs `6.490`) and `1.78` nats vs `wd=0.1` (`7.497`).
- **Algebraic equivalence explains why OOD stays `0%`:** Because the 3-term MP update computes the exact cross-entropy gradient over $\mathcal{D}_1 \cup \mathcal{D}_2$, explicit MP is **not** a new inductive bias beyond full-batch entity optimization; it therefore does not induce OOD two-hop generalization (`0.00%–0.14%`), and the telemetry directly diagnoses why: `cos(id_atomic, ood_atomic) ≈ 0`, meaning OOD atomic edges receive orthogonal message pressure to ID atomic edges.
- **Explicit caveats & limitations:**
  1. Single seed (`seed 42`) and `150K`-step budget (vs `300K` for M4).
  2. `mp_include_eos=False` (entity MP uses literal tail-entity cross-entropy only, whereas M4 includes `</a>` loss on entity rows — though body steps still train `</a>` normally).
  3. `mp_every=100` and `mp_lr=1e-3` were fixed (not swept across `mp_every ∈ {10, 50, 200}`).
  4. M4 baseline `circuit_eval.py` was run on `train_inferred` only (not `test_inferred_iid`), so IID circuit comparisons at `150K` are direct between `wd=1.0` and `wd=0.1` and anchored against M4's `train_inferred` `110K`/`300K` curves.

---

## 7. Provenance, Hardware, Cost & Storage

| Arm | Hardware & Execution | Cost | Google Drive Folder ID | Key Derived SHA-256 (`curves.csv` / `circuit_results_iid.json`) |
| --- | --- | ---: | --- | --- |
| **M4-MP (`mp_wd=0.1`)** | RunPod `1× RTX 4090` (`0->4K` smoke + clean resume `4K->150K` [`7.93h`] + evals/circuit; `~10.8s`/MP pass) | `$7.60` | `1rqqQWDFrMWLhPRreQg0LgNY8Xhai4_VM` | `4f25b7fc...7294c8f` / `632a2ce4...738f020` |
| **M4-MP (`mp_wd=1.0`)** | RunPod `1× RTX 4090` (`0->10K` [`0.67h`] + clean resume `10K->150K` [`7.62h`] + evals/circuit; `~10.8s`/MP pass) | `$10.57` | `1hSV6SZI4Bp2EewiKwWdiLCmPyASurCSc` | `06bf38be...0ae6539` / `a914cfb4...eec1cda` |

- **Local derived result directories (compact summaries tracked in git; `mp_telemetry.jsonl` [~9.5 MB each], `*.log`, and `checkpoint-*/all_items.json` archived on Google Drive & kept untracked locally):**
  - `results/m4_mp/{run_config.json,curves.csv,curves.json,eval_history.json,training_progress_scores.csv,circuit_results.json,circuit_results_iid.json}`
  - `results/m4_mp_wd1.0/{run_config.json,curves.csv,curves.json,eval_history.json,training_progress_scores.csv,circuit_results.json,circuit_results_iid.json}`
