# Project A log

Running record of what has been done and what comes next. Claude updates this at the end of every stage.
Briefs: `project-a-m4-kickoff.md`, `project-a-next-git-and-storage.md`, `project-a-switch-to-runpod.md`, `project-a-port-to-modern-pytorch.md`, `project-a-m1-circuit-check.md`, `project-a-m2-build.md`. Code: this repo, https://github.com/TKJM552/MLP_KG (our additions in `project_a/`, start with its `README.md`).

## Status (updated 2026-11-25, 20:20 UTC)
**Stage:** M2 GPU runs done. All 240 checkpoints verified on Hugging Face (`m2/`). Pod `fxetzmps8mvwlr` deleted (confirmed). Cost $6.24. **Result:** R1 (M4 body, M4 graph) recovers M4 fully by step 4K; R2 (M4 body, new graph) reaches 45% one-hop and 1.7% two-hop at 100K; R3 (random body) about 1–2% everywhere. The body holds the facts; entity vectors act as addresses. Log: `project_a/logs/2026-11-25-m2-gpu.md`.

## Next steps
| # | Step | Who | Status |
|---|---|---|---|
| 1 | Build and test M2 on the Mac CPU (brief `project-a-m2-build.md`), then report | Claude | done 2026-11-25 |
| 2 | M2 GPU runs R1, R2, R3, 100K steps each (Tolga's go, 2026-11-25) | Claude | done 2026-11-25 |
| 3 | Delete the pod once `PIPELINE DONE` / all three verified; confirm by a RunPod read | Claude | done 2026-11-25 (pod deleted 20:16 UTC, $6.24) |
| 4 | Call with Yihong: M2 results and the open points below | Tolga | Fri 27 Nov |

Questions for Yihong:
- **Answered (Yihong, 2026-11-12):** M2/M3 = freeze the trained M4 body, retrain embeddings on a fresh knowledge graph, with a randomly initialised frozen body as control. M1 = ablation and activation patching now, jet paths later. Localisation first; MLP-to-knowledge-graph later (see the Hebbian-MLP paper, arXiv 2607.10034). L2 = decompose the gradient on a subject's embedding into per-neighbour terms (maths preferred), or test whether updates correlate more with neighbours than with other entities.
- **Decided (Tolga, 2026-11-24): M2 keeps input and output embeddings tied**, as in M4. Reason: M2 then differs from M4 only in what is frozen; the body was trained with one shared table. Consequence for L2: the gradient on an entity's row has a term from incoming neighbours (the entity as object), as well as outgoing ones. To be confirmed with Yihong as a check.
- **Still open for Yihong:**
  - Cut the 50,257 unused GPT-2 rows for M2 and the L2 test? They are never an input or a target, but they get gradient through the softmax (the output layer that scores every row). In M2 they are frozen either way.
  - Relation rows stay frozen in M2, as part of the frozen "reasoner" (the predicate, in the DistMult-like framing). So in R2 the new graph reuses M4's relation vectors with new meanings. Intended, but to be confirmed.
  - R3's "random" body is exactly M4's step-0 weights (same seed, same code path). Kept: it is M4 minus its training. A different seed is the alternative.
  - L2 with tied embeddings: every entity row gets gradient from every example through the softmax, not only from its neighbours. The per-neighbour decomposition needs a term for that.

## Done

### 2026-11-25: M2 GPU runs done (100K steps each, A40)
- **Pipeline:** R1 10:05–13:18, R2 –16:31, R3 –19:47 UTC; all three verified 80/80 checkpoints on Hugging Face (`m2/m2-r?/`). Pod deleted from the Mac via the RunPod tools (it could not end itself). Cost $6.24.
- **Two-hop ID test at 100K:** R1 99.7% (97.1% already at 4K; M4 from scratch: 0.8% at 4K, 89.6% at 100K, 98.5% at 300K), R2 1.7%, R3 1.1%. One-hop: R1 100%, R2 44.6% (still rising), R3 1.6%. OOD two-hop at chance in all runs, as in M4.
- **R1 rebuilt M4's entity vectors:** cosine 0.855 per entity with M4's rows; for all 2,000 entities the closest M4 row is its own. The body fixes where each entity vector must sit.
- **Reading:** the frozen M4 body stores M4's facts and composition; new entity vectors only need to find their addresses. On a new graph the rows alone carry part of the one-hop facts but no composition. Caveats (R2 still learning, reused relation vectors, one seed) in `project_a/logs/2026-11-25-m2-gpu.md`.
- **Files:** `project_a/results/m2-gpu/` (curves.csv, loss_steps.csv, curves.png). Logs and eval outputs copied to `saved_models/m2-gpu/` (not in git).

### 2026-11-25: M2 GPU runs launched (Tolga's go: 100K steps, A40, everything as M4)
- **Settings as M4:** lr 1e-4, warm-up 2,000, weight decay 0.1 (entity rows only), batch 512, fp16, dropout 0.1, seed 42. 100K steps (upstream ends at 100,098). Checkpoints every 500 to 20K, then every 2K: 80 per run, a superset of M4's checkpoint steps up to 100K.
- **Pod:** `fxetzmps8mvwlr`, A40, EU-SE-1, $0.59/h, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (as M4). Box setup passed; data 8/8; body copied from the Mac, sha256 `909d13f8…` OK.
- **GPU smoke run (one epoch of R1):** clean, 7.6 steps/s including evals, loss as on CPU, body fingerprint identical to the Mac's. Real run: about 9 steps/s.
- **Code:** `launch_m2.sh` + `m2_pipeline.sh` (three runs, uploads, verify, then end the pod); `hf_upload.py` gained `--prefix` and `--need`.
- **Self-termination does not work yet:** the pod's built-in `RUNPOD_API_KEY` is Unauthorized for runpodctl, and Tolga has no RunPod API key. The pipeline checks at the end: with a working key it deletes the pod (or stops it on failure); without one it writes "PIPELINE DONE" and Claude deletes it via the RunPod tools. A Mac-side watcher (`saved_models/m2_watch.sh`) checks every 10 min.

### 2026-11-24/25: M2 built and tested on the Mac (brief `project-a-m2-build.md`)
- **Log clean-up (step 0):** stale "Next steps" block removed; Yihong's answers, the tied-embedding decision and the open questions recorded.
- **Code:** row-level freezing by splitting the tied table into frozen / trained / frozen parts (`freezing.py`); `main.py --train_rows --load_body --rows_seed`; `project_a/m2.py`, `m2_run.sh`, `m2_checks.py`, `m2_grad.py`, `m2_curves.py`. A gradient mask was rejected: AdamW decays rows with zero gradient (tested).
- **R2 graph:** `gen_composition.py --seed 43`, ϕ = 9.0, fingerprints added (28/28 OK). Shares 2 of 40,000 one-hop facts with M4's graph.
- **Tests: all pass.** After 200 steps only entity rows change, all frozen tensors bit-identical; tying kept; R3 body is not M4 (it is M4's step-0 init); gradient script agrees with finite differences (≤ 4.2e-6). Checkpoint = 18.4 MB `rows.pt` + 2.1 MB `all_items.json`.
- **CPU runs, 2,241 steps each (all inside the 2,000-step warm-up):** loss R1 5.44 → 4.07, R2 5.43 → 4.49, R3 10.84 → 8.04. One-hop accuracy at 2K: R1 1.0%, R2 0.2%, R3 0.0%. R1 matches M4-from-scratch at 2K (0.9% one-hop): no head start yet.
- **GPU projection:** 7.3–10 steps/s on an A40; 50K steps ≈ 1.4–1.9 h ≈ $0.80–1.15 per run.
- **Fixes on the way:** the R3 random body predicted the token-less padding row (id 52463) and upstream's decoder crashed; such outputs now decode to a placeholder and count as wrong. R3 rerun.
- **Log:** `project_a/logs/2026-11-24-m2-build.md`. Results in `project_a/results/m2-build/`.

### 2026-11-22 (evening): M1 check 1, circuit check on M4 (brief `project-a-m1-circuit-check.md`)
- **Housekeeping:** "Gut feeling" set to "N/A (replication)" in the M4 log. Pod `mvs1knduybo08h` is gone (RunPod `list-pods` is empty). No pod created.
- **Setup:** weights, config and tokenizer only (0.39 GB each) for 2K, 12K, 40K, 110K, 240K and 300K, downloaded to `~/mlp-kg-ckpts`, outside the repo. Data fingerprints 24/24 OK. Ran on the Mac CPU in 13.8 min.
- **Code:** `project_a/causal_tracing_composition.py` is a copy of upstream with 4 changes: an import path, `--device` (was `cuda:5`), a vectorised `return_rank` (checked identical; 8× faster, since the original would take about 4.2 h), and a sidecar file listing the checkpoints. `project_a/m1_circuit_plots.py` makes the plots and `summary.json`. Every changed line is in the experiment log.
- **Upstream bug found:** corrupted inputs are picked from a Python set of strings, whose order changes per process, so causal-tracing numbers are not reproducible between runs. Run with `PYTHONHASHSEED=0`.
- **Result: the circuit is there.**
  - Sanity: 300/300 correct at 300K.
  - b at S[5, r1]: MRR 1.00 from layer 5 at 300K. Already 0.97 at 12K, as the paper says ("throughout grokking"); the brief's "absent at saturation" was too strong.
  - r2 at S[5, r2]: 0.00 at 12K, 0.98 at 300K.
  - Causal strength of S[5, r1] on the answer: 0.14 at 12K, 0.76 at 300K.
  - The causal map at 300K matches Fig. 9(c) in shape.
- **Log:** `project_a/logs/2026-11-22-m1-circuit-check.md`. Results in `project_a/results/m4-phi9/m1-circuit/`.


### 2026-11-22: M4 finished, checks done
- **Training finished cleanly:** all 402 epochs (300,294 steps) in 11 h 11 min, 16:46 to 03:58 UTC. No NaN, no errors. 46 checkpoints on disk (54 GB).
- **Uploader:** all 46 uploaded and verified as they were saved. Two uploads failed briefly (03:15 and 03:38 UTC, Hugging Face request errors) and went through on retry. Training was not affected.
- **`hf_upload.py --verify`: 46 of 46 checkpoints match** (13 files each, 1.18 GB, sizes and sha256), plus `train.log`, `run_info.txt`, `training_progress_scores.csv`, `curve.csv`, `token_ids.json`. Printed "SAFE TO DESTROY THE BOX".
- **Replication: yes.** Training two-hop accuracy passed 99% at step 12K. ID test accuracy was 14.7% then, passed 90% at 110K and 98% at 240K, and ended at 98.5% (highest 98.9% at 270K). It never reached 99%. OOD test accuracy stayed between 0.0% and 0.4%. Full numbers in the experiment log and `project_a/results/m4-phi9/`.
- **Not extended**, as the brief says. Whether ID test passes 99% with more steps is open.
- **Cost:** $14.71 billed for the pod so far. The idle time after the run (03:58 UTC until now) cost about as much as the training. Lesson: next time, stop or terminate automatically once the verify passes.


### 2026-11-21: M4 launched
- **Hugging Face:** Tolga logged in on the pod. Self-test passed (1 MB file uploaded, size and sha256 verified, deleted; repo private). Upload speed measured with a 300 MB file: 60.5 MB/s, so about 20 s per 1.18 GB checkpoint. The 100 kB/s shown by the self-test was start-up time on a tiny file.
- **Tolga's go** for the 300K-step run on the A40 (estimate about 11.3 h, about $6.70).
- **Launched** 16:46:55 UTC with `launch_m4.sh`: training in tmux `m4`, uploader in tmux `m4-upload`. The command, settings and data fingerprints are in `saved_models/composition.2000.200.9.0_0.1_8.run_info.txt` (also uploaded).
- **First checkpoints:** step 2000 uploaded and verified at 16:54:07, step 4000 at 16:58:19. Speed 7.3 steps/s including checkpoints. No NaN in the log.
- Accuracy at step 4000 (as expected this early): ID one-hop 1.7%, training two-hop 2.1%, ID test 0.8%, OOD test 0.2%.
- Note: `run_info.txt` records code commit `7ee8439`. That is the last commit before the pod push; the pushed code also had the fp16 step-check fix (committed later as `93e5878`). Training code is the same in both.


### 2026-11-21: A40 pod, setup and GPU smoke test
- **RunPod reads (MCP):** balance $16.48 prepaid. No pods, no network volumes. Community Cloud had no stock for any usable card; Secure Cloud did. Tolga chose the A40 ($0.59/h, Ampere, same chip family as the paper's A6000) and approved renting for setup and the smoke test only.
- **Pod created:** `mvs1knduybo08h`, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (from RunPod's official "Pytorch 2.8.0" template; we use our own torch 2.1.2 anyway). Host driver 595.112.07 (CUDA 13.2). 96 CPUs, 503 GB RAM.
- **SSH blocked at first:** the Mac's key has a passphrase and the SSH agent was empty. Fixed by Tolga with `ssh-add --apple-use-keychain ~/.ssh/id_ed25519`.
- **Disk:** `/workspace` is NFS. 200 small files: 870 ms there, 48 ms on the container disk. Large-file speed fine. The Python environment stays on the container disk, as decided on 2026-11-17.
- **Setup passed:** Python 3.10.18, torch `2.1.2+cu121`, CUDA available, A40 accepted, fp16 forward and backward pass, vendored transformers in use, data fingerprints verified.
- **GPU smoke test (full ϕ = 9.0 data, one epoch):**
  - Runtime checks: tied embeddings, loss mask, freezing, checkpoint contents (1.18 GB) all ok.
  - fp16 trains: loss fell from 10.97 to 3.64 over the epoch. No NaN anywhere in the log.
  - Resume: eval loss 3.9006 resumed vs 3.8942 uninterrupted at step 500 (from 4.5704 at step 250). Passes.
  - `resume_check.py` with fp16 on the GPU: weights, AdamW state, optimizer settings and scheduler restored exactly. Data order and dropout not restored, as on CPU.
  - **Speed:** 7.55 steps/s while training. 5.8 steps/s over a 250-step stretch that includes one save and evaluation, so each checkpoint costs about 10 s. GPU memory is not a constraint.
- **Check fixed:** `runtime_checks.py` expected the optimizer's update count to equal the checkpoint step. With fp16 the loss scaler skips updates whose gradients overflow (here 1 skip, at the start), and the scheduler still counts them. The check now allows a few skipped updates and reports them. Training behaviour unchanged.
- **Estimate for 300K steps:** 300,000 / 7.55 = 11.0 h of training, plus about 8 min for 46 checkpoints and a few minutes of start-up: **about 11.3 h, about $6.70** at $0.59/h, plus a little for the 100 GB volume.


### 2026-11-16/17: part B started on a RunPod H100
- **Pod checked:** NVIDIA H100 80GB (Tolga switched from the planned L40/4090). 208 CPU cores, tmux, rsync and curl already present. System Python is 3.12 (not used).
- **Code and data pushed** to `/workspace/MLP_KG`. Data fingerprints verified on the pod.
- **Setup passed** (`box_setup.sh`): Python 3.10.22, torch `2.1.2+cu121`, CUDA available, H100 accepted, fp16 forward and backward pass ok, vendored transformers in use.
- **Problem found: `/workspace` on this pod is a network disk and is very slow for small files.** Measured: 200 small files take 4.1 s there and 0.04 s on the local disk (100 times slower). Large files are fine: 275 MB/s, so checkpoints are not affected. Building the Python environment on `/workspace` did not finish in 15 minutes.
- **Change (Tolga agreed, 2026-11-17): the Python environment lives on the pod's local disk** (`/root/grok`), not `/workspace`. Data, checkpoints, logs, the pip cache and the Hugging Face login stay on `/workspace`. Cost: after a pod restart, `box_setup.sh` must rebuild the environment (about 15 minutes; the slow part is installing the vendored packages from the network disk). This replaces "everything under `/workspace`" from the RunPod brief.
- **Two script bugs fixed during the first push:** `push_to_box.sh` now extracts with `--no-same-owner` (the network disk refuses the Mac's file owner), and `box_setup.sh` no longer pipes `rsync --version` into `head` (that killed the script under strict error mode).
- **Not done yet:** runtime checks, smoke test, resume check, Hugging Face login and self-test. No GPU training has run. Steps per second and cost are still unknown.
- **Open risk to watch tomorrow:** the repo's source files are also on the slow disk (300 files read in 4.9 s), so each Python start will take longer. If that slows the smoke test's start-up badly, copy the code to the local disk and keep only data and checkpoints on `/workspace`.


### 2026-11-16 (fourth pass): port to PyTorch 2.1.2, part A
Instructions: `project-a-port-to-modern-pytorch.md`.
- **New env `grok21`:** Python 3.10, CPU `torch==2.1.2`, the vendored packages, and every other pin unchanged (all 92 still resolve). torch 2.1.2 adds three helper packages: sympy, networkx, mpmath. The old `grok` env (1.13.1) is kept.
- **Everything that passed under 1.13.1 passes under 2.1.2:** data regeneration (all 24 fingerprints match), `runtime_checks.py` (tied, 97,783,296 parameters, loss mask, freezing), the CPU training path (`smoke_test.sh`), `resume_check.py` (state restored exactly).
- **Changed lines in model or training code: none.** Nothing broke. No fp16, `torch.load`, numpy or deprecation error appeared. The only edits are to setup: the torch version and wheel index in `box_setup.sh`, the version check in `launch_m4.sh`, the GPU check (now a block-list of cards that need torch 2.7+), and the new pin file.
- **Equivalence check, 1.13.1 vs 2.1.2** (`project_a/equiv_check.py`; CPU, seed 42, no fp16, dropout off for this test only, same 20 batches in the same order, real training loop):
  - Initial weights: **identical**, bit for bit. No need to copy weights across.
  - Loss per step: identical on 16 of 20 steps. Largest difference 9.5e-7 (one unit in the last digit of a 32-bit number), on a loss of about 10.
  - Final weights after 20 steps: largest difference 1.1e-8.
  - Better than the 1e-5 target. The port did not change the maths.
  - Side note: the CPU smoke test gave the same eval losses under both versions to four decimals (6.2852, 6.0577, 6.0720), with dropout on and shuffling on.
- **Forward-pass route:** the vendored GPT-2 computes attention with its own explicit code (`_attn`: matrix product, causal mask, softmax, dropout). The file has no call to PyTorch 2's fused attention kernel (`scaled_dot_product_attention`), and nothing uses `torch.compile`. So the route is the same as under 1.13.1.
- **One thing that can only be checked on the GPU:** on CUDA, PyTorch 2.x's AdamW updates all tensors in one batched call by default ("foreach") instead of a loop. Same formula, possibly different last-digit rounding. Not a concern, but it is a difference.
- **Pins:** `project_a/constraints-torch21.txt`. `box_setup.sh` installs `torch==2.1.2+cu121` and expects exactly that version.


### 2026-11-16 (third pass): switch to RunPod, part A
Instructions: `project-a-switch-to-runpod.md`. No pod needed for this part.
- **Provider-neutral scripts.** `vast_setup.sh` is now `box_setup.sh`; `push_to_vast.sh` is now `push_to_box.sh` and takes host, port and key path. Nothing hard-coded.
- **Everything under `/workspace`.** New `project_a/env.sh`, sourced by every script: repo at `/workspace/MLP_KG`, Python environment, checkpoints, logs, temp files, and the pip, uv and Hugging Face caches. On the Mac it does nothing.
- **Own Python environment.** `box_setup.sh` installs Python 3.10 with uv (a small Python installer) into `/workspace`, then `torch==1.13.1+cu116` (since changed to `2.1.2+cu121`, see fourth pass), the vendored packages, and every pin in `constraints.txt`. The template's Python and PyTorch are never used.
- **Loud checks.** Setup stops unless: Python is 3.10, torch is `1.13.1+cu116`, CUDA is available, the GPU is an Ampere card, a small fp16 forward and backward pass runs, the vendored transformers is the one imported, the data fingerprints match, and 70 GB is free.
- **Disconnects.** Training and the uploader each run in a tmux session (`m4`, `m4-upload`). Reattach: `tmux attach -t m4`.
- **Pod restart.** `box_setup.sh` is safe to rerun and reinstalls tmux and rsync. `bash project_a/launch_m4.sh resume` continues from the newest complete checkpoint using `/workspace` alone. Commands are in the README.
- **Hugging Face.** The script no longer creates the repo; `TKJM552/mlp-kg-m4-checkpoints` exists (Tolga). The login is stored under `/workspace`, so it survives a restart.
- **Uploader behaviour, confirmed by reading the code:** it is a separate process, so a Hugging Face outage cannot stop training. A failed upload is caught and retried every 60 seconds, without limit. It never deletes local files. Checkpoints stay on the pod until `--verify` passes.
- **Not tested, needs the pod:** `box_setup.sh`, `push_to_box.sh`, `launch_m4.sh` (syntax-checked only), and any real upload. The Mac's Hugging Face login is still read-only.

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
- 2026-11-16: compute moved from vast.ai to RunPod (vast.ai did not work for Tolga). One RTX 3090, On-Demand. Report speed and cost and wait for a go before launching.
- 2026-11-16: drop the `torch==1.13.1+cu116` pin; run on `torch==2.1.2+cu121` with a modern card (L40 or L40S preferred). Ampere GPUs were too hard to find. Supersedes the 2026-11-11 decision to keep the pinned versions. Vendored `transformers` and `simpletransformers` stay as they are.
- 2026-11-17: on the pod, the Python environment goes on the local disk because `/workspace` is too slow for small files. Everything else stays on `/workspace`.
- 2026-11-21: GPU is a RunPod Secure Cloud A40 ($0.59/h). Balance $16.48 prepaid rules out H100 and A100 for the full run.
- 2026-11-21: go for the 300K-step M4 run on the A40.
