# Experiment log: M1 check 1, does our M4 have Wang's circuit?

**Date:** 2026-11-22 (started and finished)
**Run:** analysis only, on the Mac CPU (torch 2.1.2, env `grok21`). No GPU, no rental. Model: M4 ϕ = 9.0, seed 42 (`project_a/logs/2026-11-16-m4-phi9.md`). Brief: `project-a-m1-circuit-check.md`.

## Hypothesis
Our M4 has the generalizing circuit of Wang et al. 2024, §3.3, Fig. 4 and Appendix D, Fig. 9. Layers 0–5 do the first hop and put the bridge entity b at layer 5, r1 position, S[5, r1]. Layers 5–8 do the second hop from S[5, r1] and S[5, r2]. It would be wrong if b is not readable at S[5, r1] after grokking, or if S[5, r1] has no causal effect on the answer at step 300K.

## Setup
- **Code:** `project_a/causal_tracing_composition.py`, a copy of upstream `causal_tracing_composition.py`; the original is untouched. Plots and summary come from `project_a/m1_circuit_plots.py`, which uses the same definitions as the causal-tracing cells of `visualization.ipynb`.
- **Data:** our seed-42 ϕ = 9.0 data; all 24 sha256 fingerprints match `project_a/data_sha256sums.txt`.
- **Checkpoints:** 2000, 12000, 40000, 110000, 240000 and 300000, downloaded from `TKJM552/mlp-kg-m4-checkpoints`. Weights, config and tokenizer only (0.39 GB each, 2.2 GB in total), into `~/mlp-kg-ckpts`, outside the repo.
- **Examples:** 300 from the `train_inferred` split, chosen with `np.random.seed(0)`, as upstream.
- **Logit lens:** at layers 1–7, pass the hidden state through the final layer norm and the output layer. Report the rank of b at the r1 position and of r2 at the r2 position. MRR is the mean of 1/(rank+1); 1.0 means always first.
- **Causal tracing:** at layers 1–7 and each position (h, r1, r2), swap in the hidden state from a corrupted input, run the upper layers again, and look at the answer at S[8, r2]. Causal strength is the share of examples whose top-1 answer changes. This is the notebook's `1 - mean(rank == 0)`.
- **Command:** `PYTHONHASHSEED=0 python project_a/causal_tracing_composition.py --dataset composition.2000.200.9.0 --model_dir ~/mlp-kg-ckpts --save_path project_a/results/m4-phi9/m1-circuit/causal_tracing.json --device cpu`
- **Then:** `python project_a/m1_circuit_plots.py --dir project_a/results/m4-phi9/m1-circuit --curve project_a/results/m4-phi9/curve.csv`
- **Run time:** 13.8 min for all six checkpoints on CPU, about 2.3 min each. The original code would have taken about 4.2 h.

### Changed lines in the copy, vs upstream
| Line(s) | Change | Reason |
|---|---|---|
| 4 | `sys.path.insert(0, <repo root>)` | The copy lives in `project_a/`, so `from eval_qa import ...` needs the repo root on the path. |
| 26 | new `--device` argument, default `cpu` | The device was hard-coded. |
| 33 | `torch.device(args.device)` instead of `torch.device('cuda:5')` | Same. |
| 85–93 | `return_rank`: a vectorised count replaces sorting a Python list of all 52,464 vocabulary entries. Rank = number of tokens with a higher logit, plus tied tokens earlier in the vocabulary. That is exactly what Python's stable descending sort gives. | Speed. The original took 8.5 s per example, about 4.2 h for the run, over the brief's 3 h limit. Checked identical to the original on 10 examples × 36 ranks (same hash seed); about 8× faster. |
| 300–301 | also write `<save_path>.checkpoints.json` | Records which checkpoint each entry of the results is. |

### Environment changes and checks
- **`grok21` installs:** `jsonlines` 4.0.0 (imported but unused by the script) and `matplotlib` 3.10.9. Nothing else changed.
- **Upstream reproducibility bug, worked around without a code change:** the script picks each corrupted input with `random.choice(list(<set of strings>))`. Python orders a set of strings differently in each process (hash randomisation), so the corrupted inputs, and therefore the causal-tracing numbers, change from run to run despite `random.seed(index)`. The logit lens and the sanity ranks are not affected. Fixed by running with `PYTHONHASHSEED=0`; two runs then gave identical output. The paper's own numbers came from some unknown hash order, so exact numbers cannot match theirs, only the pattern.
- **Manual re-run check:** the script re-runs layers k..7 by hand after the swap. With no swap, this reproduced the model's own final hidden state exactly (difference 0, 20 examples × 7 start layers) at checkpoint 300000. The model is in eval mode, so dropout is off.

## Expected
From the paper (§3.3, Fig. 4, Appendix D, Fig. 9). The paper gives no numbers for these, only pictures, so the comparisons below are described, not quoted.
- **Fig. 4(c), MRR(b) at S[5, r1]:** near 0 at step 0, near 1.0 by the start of grokking (when training accuracy saturates), and about 1.0 after that. The paper says S[5, r1] "has a large component of the bridge entity b throughout grokking".
- **Fig. 4(c), MRR(r2) at S[5, r2]:** near 0 at the start of grokking, rising after about 0.4e5 steps to about 0.65 at 1.0e5 and about 0.92 at 1.5e5, then near 1.0.
- **Fig. 9, causal strength at the start of grokking:**
  - h: strong in layer 1, fading by layer 3.
  - r1: strong in layers 1–3, weaker in 4, light at 5.
  - r2: full in every layer.
- **Fig. 9, at the end:**
  - h: partial in layer 1 only.
  - r1: dark in layers 1–5, light at 6, none at 7.
  - r2: full.
- **Fig. 9, change:** largest at S[5, r1], then layer 4, smaller at layer 3. Negative (orange) for h in layers 1–3.
- **Note on the brief:** the brief says the circuit is "absent at the point where training accuracy saturates". The paper says something narrower. The first hop, b at S[5, r1], is already there at that point. What forms during grokking is the second hop: the causal link from S[5, r1] to the answer, and r2 at S[5, r2].

## Observed
Plots and raw output are in `project_a/results/m4-phi9/m1-circuit/`:
- `fig4c_layer5_over_training.png`
- `fig9_start_change_end.png`
- `causal_strength_by_checkpoint.png`
- `logit_lens_by_layer.png`
- `summary.json`
- `causal_tracing.json` (raw ranks)

**Sanity check, checkpoint 300000:** the model ranks the right answer t first on **300 of 300** sampled `train_inferred` examples (100.0%). It is 299/300 at 240K, 300/300 at 12K, and 3/300 at 2K.

**Logit lens.** MRR of b at the r1 position, S[L, r1]:
| step | ID test | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|---|
| 2,000 | 0.9% | 0.03 | 0.04 | 0.04 | 0.04 | 0.04 | 0.04 | 0.04 |
| 12,000 | 14.7% | 0.09 | 0.49 | 0.79 | 0.92 | **0.97** | 0.99 | 1.00 |
| 40,000 | 59.0% | 0.10 | 0.55 | 0.88 | 0.98 | **1.00** | 1.00 | 1.00 |
| 110,000 | 91.1% | 0.13 | 0.38 | 0.77 | 0.96 | **1.00** | 1.00 | 1.00 |
| 240,000 | 98.3% | 0.12 | 0.32 | 0.64 | 0.92 | **0.99** | 1.00 | 1.00 |
| 300,000 | 98.5% | 0.11 | 0.32 | 0.63 | 0.93 | **1.00** | 1.00 | 1.00 |

MRR of r2 at the r2 position, S[L, r2]:
| step | L1 | L2 | L3 | L4 | L5 | L6 | L7 |
|---|---|---|---|---|---|---|---|
| 2,000 | 0.14 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 12,000 | 0.02 | 0.01 | 0.00 | 0.00 | **0.00** | 0.00 | 0.00 |
| 40,000 | 0.89 | 0.40 | 0.14 | 0.05 | **0.03** | 0.01 | 0.01 |
| 110,000 | 1.00 | 1.00 | 1.00 | 0.98 | **0.76** | 0.35 | 0.16 |
| 240,000 | 1.00 | 1.00 | 1.00 | 1.00 | **0.98** | 0.67 | 0.29 |
| 300,000 | 1.00 | 1.00 | 1.00 | 1.00 | **0.98** | 0.74 | 0.30 |

**Causal strength**, layers 1–7, shown as h / r1 / r2:
| layer | 12,000 (start) | 300,000 (end) | change |
|---|---|---|---|
| 1 | 0.77 / 0.93 / 1.00 | 0.38 / 0.99 / 1.00 | −0.39 / +0.06 / 0 |
| 2 | 0.33 / 0.82 / 1.00 | 0.00 / 0.99 / 1.00 | −0.33 / +0.17 / 0 |
| 3 | 0.11 / 0.67 / 1.00 | 0.00 / 0.99 / 1.00 | −0.11 / +0.32 / 0 |
| 4 | 0.04 / 0.40 / 1.00 | 0.00 / 0.96 / 1.00 | −0.04 / +0.56 / 0 |
| 5 | 0.01 / 0.14 / 1.00 | 0.00 / **0.76** / 1.00 | −0.01 / **+0.61** / 0 |
| 6 | 0.01 / 0.05 / 1.00 | 0.00 / 0.04 / 1.00 | −0.01 / −0.01 / 0 |
| 7 | 0.01 / 0.01 / 1.00 | 0.00 / 0.00 / 1.00 | −0.01 / −0.01 / 0 |

S[5, r1] causal strength over training: 0.14 (12K), 0.15 (40K), 0.28 (110K), 0.59 (240K), 0.76 (300K). At step 2,000 every cell is about 0.99. That is not a circuit: the model is wrong on 97% of examples there, so almost any swap "changes" a wrong top-1 answer. Causal strength means little before the model is right.

**Answers to the brief:**
1. **Is b readable at S[5, r1] at 300K, and from which layer?** Yes. MRR 0.93 at layer 4 and 1.00 from layer 5 onwards. Layer 5 is the first layer at ≥ 0.99, as in the paper.
2. **Is it absent, or much weaker, at 12K?** No, it is already there: MRR 0.97 at layer 5. This matches the paper (Fig. 4(c)) but not the brief's wording. What is absent at 12K is the second-hop machinery:
   - r2 at S[5, r2]: MRR 0.00 at 12K, 0.98 at 300K.
   - The causal effect of S[5, r1] on the answer: 0.14 at 12K, 0.76 at 300K.
3. **Does the causal-strength map at 300K match the paper's pattern?** Yes, cell for cell in shape:
   - h only in layer 1.
   - r1 strong through layer 5 and gone from layer 6.
   - r2 full in every layer.
   - The biggest change is at S[5, r1], then layer 4. Negative change for h in layers 1–3.
4. **Differences from the paper:**
   - **S[5, r1] at 300K is 0.76.** The paper's Fig. 9(c) cell looks darker, perhaps 0.85–0.9 (read off the colour scale, so a guess). It was still rising: 0.59 at 240K, 0.76 at 300K. That fits ID test still creeping up.
   - **The r2 MRR at layer 5 rises a little later than the paper's:** 0.76 at 110K against roughly 0.65 at 100K and 0.92 at 150K read off their plot. That is close enough given six checkpoints. We cannot say more without the paper's numbers.
   - **At 300K, r2 fades from S[L, r2] after layer 5:** MRR 0.74 at layer 6 and 0.30 at layer 7. The paper plots layer 5 only, so there is nothing to compare. Guess: the upper layers overwrite it with t.
   - **h layer 1 at the end:** 0.38 here, against a light-to-mid green in the paper. Same pattern.

## Gut feeling
N/A (replication).
