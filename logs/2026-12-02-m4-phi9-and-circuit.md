# Experiment Log: M4 Clean Rerun ($\phi = 9.0$) and Circuit Replication

- **Date:** 2026-12-02
- **Status:** Complete & verified (`46/46` checkpoints synced to Google Drive & Hugging Face; circuit eval complete)
- **Upstream Base:** `OSU-NLP-Group/GrokkedTransformer` @ commit `734ca65`
- **Rerun Code Commit:** `2a622e7` (`TKJM552/MLP_KG`, branch `main`)

---

## 1. Objective

Reproduce the 8-layer GPT-2 compositional grokking result and internal two-hop circuit emergence of Wang et al. (2024) from a 100% clean clone of the upstream repository, saving dense checkpoints with exact optimizer/scheduler/scaler resume state so that the final grokked checkpoint (`checkpoint-300000`) serves as the verified frozen body for the M2 experiments.

---

## 2. Dataset & Provenance

Generated deterministically via `rerun/gen_data.py` using `numpy.random.default_rng` (PCG64), `seed=42`:
- Graph parameters: $|E| = 2{,}000$, $|R| = 200$, `out_degree = 20`, $\phi = 9.0$, `ood_ratio = 0.05`, `iid_test_prob = 0.005`.
- Splits: `train.json` (`382,000` examples: `38,000` atomic ID + `2,000` atomic OOD + `342,000` sampled 2-hop from `718,269` pool), `valid.json` (`2,078` OOD 2-hop), `test.json` (`13,078` probes: `3,000` `id_atomic`, `2,000` `ood_atomic`, `3,000` `train_inferred`, `3,000` `test_inferred_iid`, `2,078` `test_inferred_ood`), `vocab.json` (`2,206` tokens).

Manifest: [`results/manifests/seed42_phi9.0_manifest.json`](../results/manifests/seed42_phi9.0_manifest.json)

| File | SHA-256 |
| --- | --- |
| `train.json` | `1f4c061be690e5627b91c4d57f6642a679ba41781865682cc7e2378edd1fb8d5` |
| `valid.json` | `f0ebe921510f4fc2d49d71155e6fd9af4c8c95a6751e0cea6ea6d9c695fa6e72` |
| `test.json` | `d0d55ef8498184a672e6f9122a730728510db286caa0dd51f2bcba89fa659dd6` |
| `vocab.json` | `0c529d0a075a78bb2f7285cd323e5ac308f2743b6709f55a68338bd36ff10241` |

---

## 3. Model, Training & Storage

- **Architecture:** 8-layer GPT-2 (`n_layer=8`, `n_head=12`, `d_model=768`, tied `wte`/`lm_head`, dropout `0.1`, `--init_weights`, `vocab_size_padded=52,464`, `97,783,296` total parameters).
- **Optimization:** `AdamW`, `lr=1e-4`, `weight_decay=0.1`, `warmup_steps=2,000` then constant schedule, `batch_size=512`, `fp16`, `max_seq_length=10`, `max_steps=300,000`, `manual_seed=42`.
- **Hardware & Execution:** Google Colab NVIDIA L4 GPU, PyTorch `2.14.1+cu130`. Completed with **1 clean resume at step `160,000`** (exact optimizer/scheduler/GradScaler state restored; zero discontinuity in `train_loss` or `eval_loss`).
- **Checkpoints (`46/46`):** Every `2K` from `2K` to `40K` (20 checkpoints) + every `10K` from `50K` to `300K` (26 checkpoints).
  - **Google Drive:** `MyDrive/MLP_KG_rerun/m4/` (`46/46` verified)
  - **Hugging Face (private):** `TKJM552/mlp-kg-rerun-checkpoints/m4/` (`46/46` verified)
  - **`checkpoint-300000/model.safetensors` SHA-256:** `973e45707934098c1ccf28de5e5777b9ff9cc0c2eed3c2cc77c02579cd8036b8`

---

## 4. Grokking Trajectory

Derived curve data: [`results/m4/curves.csv`](../results/m4/curves.csv) | [`results/m4/training_progress_scores.csv`](../results/m4/training_progress_scores.csv)  
Figure: [`results/figures/m4_grokking_curve.png`](../results/figures/m4_grokking_curve.png)

| Step | `eval_loss` (OOD) | `id_atomic` | `ood_atomic` | `train_inferred` | `test_inferred_iid` | `test_inferred_ood` | Milestone |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2K | 3.979 | 0.80% | 0.00% | 0.97% | 0.47% | 0.00% | Warmup complete |
| 8K | 4.603 | 73.43% | 1.85% | 56.13% | 3.00% | 0.05% | Rapid 1-hop memorization |
| 12K | 5.410 | 99.60% | 75.65% | 99.50% | 13.33% | 0.05% | Training splits memorized |
| 16K | 6.019 | 99.63% | 99.65% | 99.80% | 24.20% | 0.05% | OOD atomic memorized |
| 34K | 6.769 | 99.80% | 99.95% | 99.90% | 50.50% | 0.05% | Held-out IID crosses 50% |
| 40K | 6.825 | 99.80% | 99.95% | 99.97% | 57.80% | 0.10% | End of dense window |
| 60K | 6.908 | 99.97% | 99.85% | 99.93% | 74.53% | 0.24% | `eval_loss` peaks |
| 100K | 6.662 | 100.00% | 100.00% | 99.93% | 88.37% | 0.14% | Reference for M2 horizon |
| 110K | 6.549 | 99.97% | 100.00% | 99.93% | 90.07% | 0.00% | Held-out IID crosses 90% |
| 150K | 6.490 | 99.97% | 99.85% | 100.00% | 95.07% | 0.19% | Held-out IID crosses 95% |
| 240K | 6.378 | 99.97% | 99.95% | 99.93% | 97.80% | 0.14% | Late grokking plateau |
| 300K | 6.462 | 99.97% | 99.95% | 99.90% | **98.43%** | 0.24% | Final grokked model (M4) |

Training splits (`id_atomic`, `train_inferred`) reach `>99.5%` by `12K` steps while held-out `test_inferred_iid` is only `13.3%`, then slowly groks over the next `288K` steps to `98.43%`. As expected for this composition setup, `test_inferred_ood` remains near zero (`0.24%`), which explains why `eval_loss` (computed on `valid.json` = OOD 2-hop) rises during memorization before gently easing from `6.91` (60K) to `6.46` (300K).

---

## 5. Wang et al. (2024) Circuit Replication

Evaluated with `rerun/circuit_eval.py` across 6 checkpoints on `train_inferred` (`n=300`, `sample_seed=0`).  
Derived results: [`results/m4/circuit_results.json`](../results/m4/circuit_results.json) | Figure: [`results/figures/m4_circuit_replication.png`](../results/figures/m4_circuit_replication.png)

| Checkpoint | Baseline Acc (MRR) | `test_inferred_iid` | Logit Lens `b` @ $S[5,r_1]$ | Logit Lens `r2` @ $S[5,r_2]$ | Causal Drop $S[1,h]$ | Causal Drop $S[2,h]$ | Causal Drop $S[5,r_1]$ | Disruption on Correct $S[5,r_1]$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `checkpoint-2000` | 0.67% (0.048) | 0.47% | 0.033 | 0.001 | -0.002 | -0.002 | -0.003 | 0.0% |
| `checkpoint-12000` | 100.00% (1.000) | 13.33% | 0.978 | 0.002 | 0.672 | 0.209 | 0.068 | 11.7% |
| `checkpoint-40000` | 100.00% (1.000) | 57.80% | 0.998 | 0.023 | 0.598 | 0.050 | 0.098 | 15.3% |
| `checkpoint-110000` | 100.00% (1.000) | 90.07% | 0.998 | 0.724 | 0.494 | 0.005 | 0.192 | 27.3% |
| `checkpoint-240000` | 99.67% (0.998) | 97.80% | 0.995 | 0.986 | 0.304 | 0.000 | 0.428 | 55.5% |
| `checkpoint-300000` | 100.00% (1.000) | 98.43% | 0.993 | 0.988 | 0.265 | 0.000 | **0.631** | **75.3%** |

**Key findings:**
1. **Baseline accuracy context:** At `2K`, baseline top-1 accuracy on `train_inferred` is only `0.67%` (`2/300`), so near-zero causal drops reflect an untrained model. From `12K` onward, baseline accuracy is `99.7%–100.0%`, making causal shifts between `12K` and `300K` directly comparable.
2. **Circuit crystallization during grokking (`12K -> 300K`):**
   - **Deferred `r2` retention:** Logit-lens MRR of `r2` at $S[5, r_2]$ jumps from `0.002` (`12K`) to `0.724` (`110K`) and `0.988` (`300K`), showing that the grokked model preserves the second relation identity all the way through Layer 5 rather than prematurely mixing it in early layers.
   - **Mid-layer bridge bottleneck at $S[5, r_1]$:** While the bridge entity $b$ is already decodable at $S[5, r_1]$ by `12K` (`0.978`), its *causal necessity* at Layer 5 grows nearly 10× during grokking — `mrr_drop` rises from `0.068` (`12K`) to `0.631` (`300K`), and top-1 disruption on correct examples rises from `11.7%` to `75.3%`.
   - **Early compression of $h$:** Conversely, causal reliance on position $h$ drops sharply (`L1`: `0.672 -> 0.265`, `L2`: `0.209 -> 0.000`), confirming that the grokked circuit completes hop 1 $(h, r_1) \to b$ in Layers 1–5 and executes hop 2 $(b, r_2) \to t$ in Layers 6–8, cleanly replicating Wang et al. (2024).
