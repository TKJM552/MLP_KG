# Project A log

Running record of what has been done and what comes next. Claude updates this at the end of every stage.
Brief: `project-a-m4-kickoff.md`. Code: `GrokkedTransformer/` (our additions in `GrokkedTransformer/project_a/`, start with its `README.md`).

## Status (updated 2026-11-16)
**Stage:** no-GPU work finished. **Blocked on:** Tolga renting the GPU box and giving SSH access.

## Next steps
| # | Step | Who | Status |
|---|---|---|---|
| 1 | Rent a vast.ai box: Ampere GPU (3090, A6000 or A100), image `pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime`, at least 100 GB disk. Give Claude the SSH port and host | Tolga | **to do now** |
| 2 | Decide where the ~54 GB of checkpoints go after the run (Mac has 30 GB free). Claude's suggestion: private Hugging Face repo. Must be settled before the box is destroyed | Tolga | open |
| 3 | Push code and data to the box, run `vast_setup.sh` | Claude | waiting on 1 |
| 4 | GPU smoke test: one epoch (747 steps), resume check, runtime checks. Measure steps per second | Claude | waiting on 3 |
| 5 | Launch M4: 300K steps, `launch_m4.sh` | Claude | waiting on 4 |
| 6 | Replication check from `curve.py`. If ID test accuracy has not grokked by 300K, report it, do not extend | Claude | waiting on 5 |
| 7 | Move checkpoints to their home (see 2), then Tolga destroys the box | Both | waiting on 6 |
| 8 | Final report: seed, data stats, runtime checks, GPU type, cost per hour, steps per second, grokking curve. Fill in "Observed" in the experiment log | Claude | waiting on 6 |
| 9 | Add a dated note to the wiki's Project A page with a link to the code repo | Claude | waiting on 8 |
| 10 | Commit the code. Nothing is committed yet, and there is no remote repo of our own | Tolga to ask | open |

Waiting on Yihong (not ours to decide): untie embeddings for M2? Do M2 and M3 start from the M4 body? Which L2 test? Which localisation method?

## Done

### 2026-11-16: no-GPU steps (brief steps 1, 2, 8)
- **Clone and read.** Cloned upstream at commit `734ca65` into `MLP_KG/GrokkedTransformer`. Read `main.py`, `composition.ipynb`, `eval_qa.py` and the training loop.
- **Seeded data.** `project_a/gen_composition.py`, seed 42. All six ϕ datasets generated. A rerun gives byte-identical files, also across numpy 1.26 and 2.3.
  - 40,000 one-hop facts: 38,000 ID, 2,000 OOD (95:5).
  - ϕ = 9.0 training set: 382,000 examples (40,000 one-hop + 342,000 two-hop).
  - Test probes: 3,000 each of ID one-hop, training two-hop and ID held-out two-hop; 2,000 OOD one-hop; 1,986 OOD two-hop.
- **Local environment.** Conda env `grok`: Python 3.10, CPU torch 1.13.1, vendored packages. Tested versions pinned in `project_a/constraints.txt`.
- **Runtime checks on CPU, all passed.** Tied embeddings: True. Loss mask correct (loss only on the answer and `</a>`). Optimizer and scheduler state saved in each checkpoint. Resume works: eval loss 6.072 resumed vs 6.058 uninterrupted at the same step.
- **Scripts written.** `train.sh`, `launch_m4.sh`, `smoke_test.sh`, `runtime_checks.py`, `curve.py`, `vast_setup.sh`, `push_to_vast.sh`. The training path ran end to end on CPU. `vast_setup.sh`, `launch_m4.sh` and `push_to_vast.sh` are only syntax-checked until there is a box.
- **Freezing code.** `project_a/freezing.py` plus `main.py --freeze`. Components: `wte`, `wpe`, `attn`, `mlp`, `ln`. Tested: frozen parts do not move under AdamW with weight decay, the rest do.
- **Experiment log.** Template and this run's page in `project_a/logs/`. "Observed" and "Gut feeling" are empty.

### Findings that differ from the brief
1. **97.8M parameters, not 57–60M.** Blocks are 57.5M. The token table adds 40.3M because upstream keeps all 50,257 GPT-2 word rows. Left as is, to match the paper. Relevant to M2: "train the embeddings" includes 38.6M parameters in unused rows.
2. **Checkpoints are 1.18 GB, not 0.7 GB.** 46 checkpoints, so about 54 GB.
3. **The notebook is not repeatable with a seed alone.** It loops over a Python set of strings, whose order changes each launch. Fixed by listing facts in graph order.
4. **`--max_steps` is not exact.** Training stops only at an epoch end (747 steps). The run ends at step 300,294; the last checkpoint is at 300,000.
5. **Resume needs care.** No `--init_weights`, and no trailing slash on the checkpoint path (it silently resets the step counter). `train.sh` handles both.

## Decisions (Tolga)
- 2026-11-11: vast.ai Ampere GPU, repo's pinned versions. ϕ = 9.0. 300K steps with optimizer state. Tied embeddings.
- 2026-11-16: checkpoints every 2K steps to 40K, then every 10K to 300K.
- 2026-11-16: keep this log and update it at every stage.
