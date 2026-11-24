# Project A: build M2 on the Mac (instructions for Claude Code, 2026-11-24)

Follows `PROJECT_LOG.md` and `project-a-m1-circuit-check.md`. **No GPU, no pod.** Everything here runs on the Mac. GPU runs come after Tolga's call with Yihong (Fri 27 Nov) and Tolga's go.

## 0. Fix the log first
- `PROJECT_LOG.md` has a duplicated, stale "Next steps" block (the one asking Tolga to terminate the pod and fill in "Gut feeling"). Remove it.
- The "Waiting on Yihong" list is out of date. Yihong answered on 12 Nov (email). Replace the list with:
  - **Answered (Yihong, 2026-11-12):** M2/M3 = freeze the trained M4 body, retrain embeddings on a fresh knowledge graph, with a randomly initialised frozen body as control. M1 = ablation and activation patching now, jet paths later. Localisation first; MLP-to-knowledge-graph later (see the Hebbian-MLP paper, arXiv 2607.10034). L2 = decompose the gradient on a subject's embedding into per-neighbour terms (maths preferred), or test whether updates correlate more with neighbours than with other entities.
  - **Decided (Tolga, 2026-11-24): M2 keeps input and output embeddings tied**, as in M4. Reason: M2 then differs from M4 only in what is frozen; the body was trained with one shared table. Consequence for L2: the gradient on an entity's row has a term from incoming neighbours (the entity as object), as well as outgoing ones. To be confirmed with Yihong as a check.
  - **Still open for Yihong:** cut the 50,257 unused GPT-2 rows for M2 and the L2 test? And see 2.3 below.
- Commit and push.

## 1. What M2 is
Freeze the trained M4 body. Re-initialise the entity rows of the token table and train only those, on a knowledge graph. Then ask: does the frozen body act as a fixed "reasoner" that new entity vectors can plug into?

## 2. Design

### 2.1 Runs
| Run | Body | Graph | Purpose |
|---|---|---|---|
| R1 | M4 checkpoint 300000, frozen | M4's own graph (seed 42), entity rows re-initialised | Can new entity vectors find the facts the body already holds? |
| R2 | M4 checkpoint 300000, frozen | **New random graph** (same generator and sizes, different seed, e.g. 43) | Can entity vectors alone hold facts the body has never seen? |
| R3 | **Random init, frozen** (same architecture, fixed seed) | M4's graph | Control: how far do trained entity vectors get with a body that knows nothing? |

Why there is no separate "relabelled graph" run: entity rows are re-initialised at random, so entity names carry no information. A relabelled copy of the M4 graph is therefore the same experiment as R1. Say this in the log. (Claude in chat had proposed a relabelled run; this supersedes it.)

Reading the results:
- R1 high, R2 low, R3 low: the body stores M4's facts. Entity vectors mostly act as addresses.
- R1 and R2 both high: entity vectors can hold facts themselves, with the body as a general reasoner.
- R3 as high as R1: the body is not doing much. Re-check the setup.
- Also report two-hop accuracy. If R1 recovers two-hop composition, the frozen body's circuit works on new vectors.

### 2.2 What is trained and what is frozen
- **Trained:** only the 2,000 entity rows of the token table (ids 50257–52256 in `project_a/token_ids.json`). The table is tied, so these rows are used both as input and as output.
- **Frozen:** all attention, MLP and layer-norm weights, position embeddings, the 200 relation rows (kept at their M4 values in R1 and R2; random in R3), special-token rows, and all 50,257 unused GPT-2 rows.
- Implement row-level freezing with a gradient mask on the table (or by splitting the table), not by freezing the whole table. Extend `freezing.py`, and add a flag to `main.py`.
- Weight decay must not touch frozen rows. Check AdamW's behaviour: zero gradient alone does not stop decay. Test it.

### 2.3 Choice to flag, not change: relation rows
Relation rows stay frozen. Reasoning: in Yihong's framing of M2 (DistMult-like), relations are part of the "predicate", which is the frozen reasoner. In R2 this means the new graph uses M4's relation vectors with new meanings. That is intended, but add it to the "Still open for Yihong" list in the log.

### 2.4 Data
- Same construction as M4 for every graph: 2,000 entities, 200 relations, 20 per entity, 5% OOD, ϕ = 9.0, same test probes.
- R2's graph uses `gen_composition.py` with a new seed. Add its fingerprints to the checksum file.
- Same input format and loss mask as M4.

### 2.5 Training settings
- Same as M4 where possible: AdamW, lr 1e-4, weight decay 0.1 (trained rows only), batch 512, fp16 on GPU, dropout 0.1.
- Embedding-only training may need a higher learning rate. Do not change it yet. Report what the CPU test suggests, and Tolga decides.
- Step budget: unknown. Estimate it from the CPU test (2.6), then propose one.

### 2.6 Saving, for the L2 test later
- Save only what is trained: the 2,000 entity rows plus their AdamW state. That is about 6 MB per checkpoint plus optimizer state. Save often: every 500 steps to 20K, then every 2K. Confirm the sizes.
- Do not save the body again. Record which M4 checkpoint it came from, with its sha256.
- The L2 test needs raw gradients, not parameter changes, because AdamW rescales updates. These can be recomputed later from saved rows plus the data, so do not log gradients during training. Do write and test a small script that loads a saved checkpoint and computes the exact gradient on each entity row for a given batch.
- Uploads: put M2 under an `m2/` folder in the existing Hugging Face repo `TKJM552/mlp-kg-m4-checkpoints`. Tolga's token is scoped to that repo only.

## 3. Tests on the Mac (CPU), all before any GPU
1. After 200 steps: all frozen parameters are bit-identical to the start, including the unused GPT-2 rows, relation rows and the whole body. Only entity rows change.
2. Tying is still in place: `lm_head.weight is transformer.wte.weight`.
3. R3's random body really is random (not M4), and its seed is recorded.
4. A short CPU run of R1, R2 and R3 (for example 2,000 steps each): report loss and one-hop accuracy curves, time per step, and a projected GPU time and cost per run at the A40 speed measured for M4. This is not a result, just a check that learning happens.
5. The gradient-recompute script runs on one saved checkpoint.

## 4. Stop and report to Tolga
Report: what changed in code (every line in `main.py` and `freezing.py`), the test results, the CPU curves, the proposed step budget, learning rate and GPU cost per run. Then **wait**. Tolga will decide after the Yihong call.

When GPU runs happen later: terminate the pod automatically once `--verify` passes (lesson from M4: idle time cost as much as training).

## Not in scope
M3, localisation, the L2 analysis itself, cutting unused rows.
