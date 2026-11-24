# Project A: M1 check 1, does our M4 have Wang's circuit? (instructions for Claude Code, 2026-11-22)

Follows `PROJECT_LOG.md`. M4 is trained and verified on Hugging Face. The pod must be **terminated** before this starts, if it isn't already. This brief needs **no GPU and no rental**: run everything on the Mac.

## Why
Wang et al. (§3.3, Fig. 4) find a specific circuit after grokking, at ϕ = 9.0, the same setting as ours:
- Layers 0–5 do the first hop. The **bridge entity b** becomes readable at **layer 5, at the r1 position**.
- Layers 5–8 do the second hop.
- This circuit forms during grokking and is absent at the point where training accuracy saturates.

M2 and M3 will start from our M4 body. If our M4 does not have this circuit, everything built on it needs rethinking. So check it before anything else.

This is a **replication check, not new analysis**. Do not add MLP-vs-attention localisation, freezing, gradient tests or anything that depends on Yihong's open questions.

## Housekeeping first
- The experiment log's "Gut feeling" field: Tolga says it is not needed for a replication run. Mark it "N/A (replication)" in `project_a/logs/2026-11-16-m4-phi9.md`.
- Confirm by a RunPod read that pod `mvs1knduybo08h` is gone. If it still exists, stop and tell Tolga. Do not create any pod.

## Steps
1. **Read** `causal_tracing_composition.py` and the causal-tracing cells of `visualization.ipynb` fully before running anything. Known issues from a first read:
   - `device = torch.device('cuda:5')` is hard-coded. Make the device an argument (`cpu` default; try `mps` only if CPU is too slow, and check results match CPU on a few examples).
   - It loads every `checkpoint-*` folder in `<model_dir>/<dataset>_<wd>_<num_layer>`. We will only have a subset locally (step 2).
   - It reads data from `data/<dataset>/`. Use our seed-42 ϕ = 9.0 data; verify fingerprints first.
   - It samples 300 examples from the `train_inferred` split with `np.random.seed(0)`. Keep that, so the setup matches the paper.
   Make the smallest changes needed. List every changed line in the log, with the reason. Keep the original file untouched; put the edited copy in `project_a/`.

2. **Download a subset of checkpoints** from `TKJM552/mlp-kg-m4-checkpoints`. The Mac has about 30 GB free, so download **model weights, config and tokenizer files only** (no optimizer or scheduler state). That should be well under 0.5 GB per checkpoint; check before downloading.
   Checkpoints: **2000, 12000** (training accuracy saturated, ID test about 15%), **40000, 110000** (ID test about 90%), **240000, 300000** (grokked).
   Put them outside the git repo, or confirm `.gitignore` covers the folder. Don't commit them.

3. **Sanity check** on checkpoint 300000: the model predicts the right answer t on the 300 sampled `train_inferred` examples. Expect about 100%. Report the exact number.

4. **Run logit lens + causal tracing** on all six checkpoints. The logit lens passes each layer's hidden state through the final layer norm and output layer to see which token it "points at". Causal tracing swaps in a hidden state from a corrupted input and measures which layers and positions restore the right answer.
   Time one checkpoint first and report the time. If the full run would take more than about 3 hours on CPU, stop and ask Tolga.

5. **Compare with the paper.** Make the plots the notebook makes: rank or MRR of b at the r1 position by layer, rank or MRR of r2 at the r2 position by layer, and the causal-strength map for each checkpoint, plus the change between an early and the final checkpoint. MRR, mean reciprocal rank, is the average of 1/rank of the correct token; 1.0 means always ranked first.
   Put the paper's Fig. 4 numbers beside ours where the paper gives them. Don't invent paper numbers; if the paper only shows a picture, describe it.
   Answer plainly:
   - At checkpoint 300000, is b readable at the r1 position, and from which layer? Is it layer 5, as in the paper?
   - Is it absent, or much weaker, at 12000?
   - Does the causal-strength map at 300000 match the paper's pattern?
   - Anything that differs from the paper, with your best explanation. Mark guesses as guesses.

6. **Write it up** as a new experiment log page in `project_a/logs/` (date, hypothesis, setup, expected, observed). Expected = the paper's circuit. Save plots and raw result JSON in `project_a/results/m4-phi9/m1-circuit/`. Update `PROJECT_LOG.md`. Commit and push.

7. **Report to Tolga:** the yes/no answers from step 5, run time, and the plots. Keep it short.

## Not in scope (waiting on Yihong)
Untied embeddings, M2/M3 starting point, the L2 test, the localisation method, cutting the token table. If the results raise a question for Yihong, add it to the log's "Waiting on Yihong" list instead of acting on it.
