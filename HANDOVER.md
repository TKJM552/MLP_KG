# Handover for the next Claude Code session (written 2026-11-24)

Read this first, then `PROJECT_LOG.md`, then the brief you are given (next: `project-a-m2-build.md`).

## Who, what
- **Tolga**, working with **Yihong Chen** (Oxford). This is **Project A**: replicate Wang et al. 2024, "Grokked Transformers are Implicit Reasoners" (arXiv 2405.15071), then study where facts live and whether training acts like message passing over the knowledge graph.
- **Tolga's style:** short sentences, no flattery, push back when something doesn't make sense, explain jargon in plain English. Memory files in `~/.claude/projects/-Users-tolgamardin-MLP-KG/memory/` say the same.
- **Standing rules:**
  - Update `PROJECT_LOG.md` at the end of every stage, then commit and push to `origin`.
  - Never commit secrets or data. Check the staged diff for tokens before every commit.
  - Ask before anything that starts billing (RunPod).
  - Never ask Tolga to paste a token into the chat.
  - The wiki at `~/Documents/llm-wiki/wiki` is read-only unless asked. Follow its `CLAUDE.md` when adding notes.
  - Briefs from Tolga are `project-a-*.md` in the repo root. Do exactly what they say. Flag disagreements instead of silently changing the plan.

## Where things are
| What | Where |
|---|---|
| Code repo | `~/MLP_KG`, git `origin` https://github.com/TKJM552/MLP_KG (private). `upstream` = Wang's repo at `734ca65` |
| Our additions | `project_a/`. Read `project_a/README.md` for every script and how to run it |
| Project log (status, next steps, decisions, history) | `PROJECT_LOG.md` |
| Experiment logs | `project_a/logs/`: `2026-11-16-m4-phi9.md` (M4 training), `2026-11-22-m1-circuit-check.md` (circuit check), `TEMPLATE.md` |
| Results | `project_a/results/m4-phi9/`: accuracy curve, run info; `m1-circuit/` holds plots, `summary.json` and raw ranks |
| M4 checkpoints | Hugging Face `TKJM552/mlp-kg-m4-checkpoints` (private), folder `composition.2000.200.9.0_0.1_8/checkpoint-<step>/`. All 46 full checkpoints with optimizer state, verified by sha256 |
| Local copies (weights, config, tokenizer only; no optimizer) | `~/mlp-kg-ckpts/composition.2000.200.9.0_0.1_8/checkpoint-{2000,12000,40000,110000,240000,300000}`, outside the repo |
| Data | `data/composition.2000.200.9.0/` (git-ignored). Regenerate with `project_a/gen_composition.py --seed 42`. Verify with `shasum -a 256 -c project_a/data_sha256sums.txt` (24 files) |
| Python envs (Mac, CPU) | `/opt/anaconda3/envs/grok21` (torch 2.1.2; **use this one**; also has matplotlib and jsonlines). `/opt/anaconda3/envs/grok` (torch 1.13.1, old, only for comparison) |
| Paper PDF | `~/Documents/llm-wiki/raw/Wang_2024_Grokked_Transformers_are_Implicit_Reasoners.pdf` |
| Wiki project page | `~/Documents/llm-wiki/wiki/projects/mlp-to-knowledge-graph.md` |

## Done so far
1. **M4 trained** at ϕ = 9.0, seed 42, 300K steps, tied embeddings, on a RunPod A40 ($0.59/h, 7.4 steps/s, 11 h 11 min).
   - Grokking replicated: train two-hop ≥ 99% at 12K steps.
   - ID test accuracy: 90% at 110K, 98.5% at 300K. It never reached 99% and the run was not extended.
   - OOD test accuracy ≤ 0.4%.
   - 97.8M parameters, not ~60M: 40.3M of them are the token table, which includes 50,257 unused GPT-2 rows.
   - Pod billed $14.71 in total. About half of that was idle time after the run.
2. **Pod terminated** (by Tolga, 2026-11-22). RunPod showed no pods. Nothing is billing.
3. **M1 check 1:** Wang's circuit is present in our M4.
   - b is readable at the layer-5 r1 position (MRR 1.00 at 300K, already 0.97 at 12K, as the paper says).
   - r2 at layer 5, r2 position: 0.00 at 12K, 0.98 at 300K.
   - Causal strength of the layer-5 r1 state on the answer: 0.14 at 12K, 0.76 at 300K.
   - The map's shape matches the paper's Fig. 9.
4. **Wiki** Project A page updated with the M4 result (2026-11-22).

## Next: M2 (`project-a-m2-build.md`, Mac only, no GPU)
The brief starts with a log clean-up (step 0), then builds and tests M2 on CPU, then stops and reports. GPU runs wait for Tolga's call with Yihong on Fri 27 Nov and his go. M2 decisions are already in the brief: tied embeddings, train only the 2,000 entity rows, runs R1/R2/R3. Don't re-ask them.

## Gotchas learned the hard way
**Training code (vendored `simpletransformers` seq2seq):**
- **Loading from a checkpoint folder also resumes it.**
  - If `--model_name_or_path` points at a folder that has `optimizer.pt` and `scheduler.pt`, training loads the AdamW and scheduler state (`seq2seq_model.py:667`).
  - It also takes the step count and epoch from a folder name like `checkpoint-300000` (`seq2seq_model.py:714`).
  - For M2 you want **M4's weights, not its optimizer or step count**. So either load the weights yourself into a fresh model, or point at a folder with weights and config only and a name without `checkpoint-N`. The `~/mlp-kg-ckpts` copies have no optimizer files, but their folder names still end in `-N`.
  - A trailing slash on the path resets the step counter to 0. `train.sh` strips it on purpose.
- **Training only stops at the end of an epoch.** One epoch at ϕ = 9.0 is 747 steps, so a "300K" run ends at 300,294.
- **fp16 step counts can differ.** The GradScaler skips updates whose gradients overflow, so the optimizer's step count can be a little below the scheduler's. `runtime_checks.py` allows for this.
- **AdamW applies weight decay even when the gradient is zero.** The M2 brief already says to test this.

**Analysis:**
- **The upstream causal-tracing script is not reproducible across runs.** It picks corrupted inputs from Python sets of strings, whose order changes per process. Always run it with `PYTHONHASHSEED=0`.
- **Causal strength in that script is `1 - mean(rank of t == 0)` after the swap.** It never checks whether the model was right before the swap. So it is meaningless on checkpoints that get most examples wrong (all cells were about 0.99 at step 2K). It is fine from 12K on, where the sanity accuracy is 100%. If M2/M3 analyses use partly trained models, filter to examples that are correct before the swap.
- **Upstream `return_rank` is a slow Python sort over 52,464 tokens.** Our copy `project_a/causal_tracing_composition.py` has an exact vectorised version, 8× faster.

**RunPod (for when GPU runs come back):**
- `/workspace` was network storage and about 100× slower for small files, so the Python environment lives on the container disk at `/root/grok`. `project_a/env.sh` and `box_setup.sh` handle this. A pod restart wipes `/root`; rerun `box_setup.sh`.
- Don't use GPUs that need torch ≥ 2.7 (RTX 5090, RTX PRO 6000/5000/4500, B200, B300). `box_setup.sh` refuses them.
- Prepaid balance was about $21 on 2026-11-22. H100/A100 for a full 300K run did not fit the budget; the A40 did.
- Run training and the uploader in tmux. `launch_m4.sh` shows the pattern. It is M4-specific (run name, 46-checkpoint schedule), so M2 needs its own launcher or a generalised one. The same goes for `hf_upload.py`'s expected steps.
- **Terminate the pod as soon as `hf_upload.py --verify` prints "SAFE TO DESTROY THE BOX".** Last time the idle pod cost as much as the training. The M2 brief asks for this to happen automatically.

**Mac:**
- The SSH key has a passphrase in the Keychain. After a reboot: `ssh-add --apple-use-keychain ~/.ssh/id_ed25519`.
- The Mac's Hugging Face token is **read-only**. Downloads work; uploads from the Mac fail with 403. Tolga's write token lived only on the pod.
- Disk was about 19 GB free after the downloads.
- There is no `pdftotext` or poppler. To read the paper, use a scratch venv with `pymupdf`.

## Open for Yihong
See the "Waiting on Yihong" list in `PROJECT_LOG.md`. Step 0 of the M2 brief replaces it with the answered and decided version.
