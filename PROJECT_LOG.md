# Project A log

Running record of what has been done and what comes next. Claude updates this at the end of every stage.
Briefs: `project-a-m4-kickoff.md`, `project-a-next-git-and-storage.md`. Code: this repo, https://github.com/TKJM552/MLP_KG (our additions in `project_a/`, start with its `README.md`).

## Status (updated 2026-11-16, second pass)
**Stage:** git, strict resume check and upload script finished. **Blocked on:** Tolga, for two things: a Hugging Face **write** token, and the GPU box.

## Next steps
| # | Step | Who | Status |
|---|---|---|---|
| 1 | Hugging Face write token. The Mac's saved login is read-only ("403: no rights to create a model"), so the upload self-test could not run. Make a token with write access and use it for `huggingface-cli login` on the box (and on the Mac if you want the test run here first) | Tolga | **to do now** |
| 2 | Rent a vast.ai box: Ampere GPU (3090, A6000 or A100), image `pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime`, at least 100 GB disk. Give Claude the SSH port and host | Tolga | **to do now** |
| 3 | Push code and data to the box, run `vast_setup.sh` | Claude | waiting on 2 |
| 4 | GPU smoke test (one epoch, 747 steps), `resume_check.py` with fp16, runtime checks. Measure steps per second | Claude | waiting on 3 |
| 5 | Tolga logs in to Hugging Face on the box. Claude runs `hf_upload.py --selftest` (1 MB dummy file) | Both | waiting on 1, 3 |
| 6 | Launch M4: `launch_m4.sh`. Starts training and the uploader. Each checkpoint is uploaded and verified as soon as it is saved | Claude | waiting on 4, 5 |
| 7 | Replication check from `curve.py`. If ID test accuracy has not grokked by 300K, report it, do not extend | Claude | waiting on 6 |
| 8 | `hf_upload.py --verify`: all 46 checkpoints, file list, sizes and sha256, plus log, curves, launch command and token ids. Only then tell Tolga the box can be destroyed | Claude | waiting on 7 |
| 9 | Final report: seed, data stats, runtime checks, GPU type, cost per hour, steps per second, grokking curve. Fill in "Observed" in the experiment log | Claude | waiting on 7 |
| 10 | Add a dated note to the wiki's Project A page with a link to https://github.com/TKJM552/MLP_KG. Use 97.8M parameters there | Claude | waiting on 9 |

Waiting on Yihong (not ours to decide):
- Untie embeddings for M2?
- Do M2 and M3 start from the M4 body?
- Which L2 test? Which localisation method?
- **New:** for M2 and the L2 test, should the token table be cut to the real tokens only? 50,257 of its 52,464 rows are GPT-2 word rows that are never an input or a target. They still get gradient through the softmax (the output layer that scores every row) and get weight decay.

## Done

### 2026-11-16 (second pass): git, strict resume check, upload script
Instructions: `project-a-next-git-and-storage.md`.
- **Git.** `MLP_KG/` is now the repo root (the clone's contents moved up one level, so the log and briefs sit in the repo). Remotes: `upstream` = Wang's repo, `origin` = https://github.com/TKJM552/MLP_KG (private). Our work is committed on top of upstream history and pushed. Upstream `LICENSE` kept; the README's first lines credit the source. `.gitignore` excludes data, checkpoints, env folders, raw logs and key/token files. Staged diff scanned for secrets before each commit: none.
- **Data is not in git.** `project_a/data_sha256sums.txt` holds the fingerprint of all 24 generated files. Verify a regeneration with `shasum -a 256 -c project_a/data_sha256sums.txt`.
- **Strict resume check** (`project_a/resume_check.py`, run on CPU). It resumes through the real training code, stops just before the first update, and compares memory with the checkpoint files:
  - Model weights: exactly equal (100 tensors).
  - AdamW running averages and step counts: exactly equal (300 values).
  - Optimizer settings and scheduler step: equal.
  - **Data order is not restored.** The first batch after resume differs from the batch the uninterrupted run used at that step.
  - **Dropout randomness is not restored.** Dropout is on at 0.1, and no random-number state is saved in a checkpoint. The fp16 scaler state is not saved either.
  - So the earlier gap (eval loss 6.072 resumed vs 6.058 uninterrupted) is explained: same state, different random batches and dropout masks afterwards. Training behaviour was not changed. Still to do: repeat on the GPU with fp16.
- **Finding: dropout is on.** GPT-2's default 0.1 on attention, embeddings and residual paths. The upstream command does not pass `--no_dropout`, so this matches the replication. Left as is.
- **Upload script** (`project_a/hf_upload.py`). Uploads each checkpoint once it is complete, checks sizes and sha256 against Hugging Face, and marks it done. Also uploads the training log, launch command, eval curves and token ids. `--verify` checks all 46 expected checkpoints and prints "SAFE TO DESTROY THE BOX" or the problems. `launch_m4.sh` now refuses to start unless the upload self-test passes. **Not tested yet:** the Mac's Hugging Face login is read-only. Planned repo name: `TKJM552/mlp-kg-m4-checkpoints` (private, created on first use).
- **Token ids** saved in `project_a/token_ids.json`: entities 50257–52256, relations 52257–52456, `</a>` 52460, padding 50256.
- **Launch command** is recorded in `<run>.run_info.txt`, with the code commit and data fingerprints.

### 2026-11-16: no-GPU steps (brief steps 1, 2, 8)
- **Clone and read.** Cloned upstream at commit `734ca65` (first into `MLP_KG/GrokkedTransformer`, later moved up to `MLP_KG/`). Read `main.py`, `composition.ipynb`, `eval_qa.py` and the training loop.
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
- 2026-11-16: private GitHub repo. Commit and push at the end of every stage.
- 2026-11-16: keep all 46 full checkpoints (~54 GB) in a private Hugging Face model repo, uploaded during training. Verify all of them before the box is destroyed.
- 2026-11-16: leave the unused GPT-2 word rows in the token table for the replication. Do not make resume bit-exact unless Tolga asks.
