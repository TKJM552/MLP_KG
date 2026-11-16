# Project A: switch from vast.ai to RunPod (instructions for Claude Code, 2026-11-16)

Follows `project-a-m4-kickoff.md`, `project-a-next-git-and-storage.md` and `PROJECT_LOG.md`.
Decision (Tolga, 2026-11-16): vast.ai did not work for him. Compute is now **RunPod**. Everything else in the plan is unchanged.

Do part A now, on the Mac, before Tolga rents the pod. He is billed from the minute it starts.

## What the box will be
- RunPod pod, single **RTX 3090**, On-Demand (not Spot), with a public IP.
- Template: a current "RunPod PyTorch 2.x" image. RunPod no longer lists a PyTorch 1.13 template. So the system Python and system PyTorch are too new. **Do not use them.**
- Storage: container disk 20 GB (wiped whenever the pod stops), volume 100 GB mounted at `/workspace` (survives a stop).
- Access: SSH over exposed TCP, as `root`, with Tolga's key. He will give the command, like `ssh root@<ip> -p <port> -i ~/.ssh/<key>`.

## Part A: change the scripts now (no pod needed)
1. **Rename and rewrite the provider scripts.** `vast_setup.sh` and `push_to_vast.sh` become provider-neutral names (for example `box_setup.sh`, `push_to_box.sh`). They take host, port and key path as arguments or environment variables. Nothing hard-coded.
2. **Everything lives under `/workspace`:** the repo, the data, the Python environment, checkpoints, logs, pip and Hugging Face caches (`HF_HOME`, `PIP_CACHE_DIR`). Nothing important on the container disk. Check `train.sh`, `launch_m4.sh`, `smoke_test.sh` and `hf_upload.py` for paths that assume otherwise.
3. **Build our own Python 3.10 environment** in `/workspace` with miniconda or uv. Install `torch==1.13.1+cu116` from the PyTorch cu116 wheel index, then the vendored `transformers` and `simpletransformers`, then everything in `project_a/constraints.txt`. Same recipe as the Mac's `grok` env, but the CUDA build. The cu116 wheel bundles its own CUDA 11.6 libraries, so the image's newer CUDA does not matter.
4. **Setup must fail loudly** unless all of these hold, and print them: Python is 3.10; `torch.__version__` is `1.13.1+cu116`; `torch.cuda.is_available()` is True; the GPU name is a 3090 (or another Ampere card); a tiny fp16 forward and backward pass runs on the GPU.
5. **Survive disconnects.** Training and the uploader must run inside `tmux` (or `nohup`), so an SSH drop or Tolga's Mac sleeping does not kill the run. Setup installs `tmux` and `rsync` if missing. Document how to reattach.
6. **Survive a pod restart.** A restart wipes the container disk, so anything installed with `apt` is gone. `box_setup.sh` must be safe to rerun, and resuming training after a restart must work from `/workspace` alone. Write the resume command into the README.
7. **Hugging Face.** The repo `TKJM552/mlp-kg-m4-checkpoints` already exists (Tolga created it, private). Skip any "create on first use" step. Tolga logs in on the pod himself with a fine-grained write token. Never ask him to paste the token into the chat, and never write it to a file in the repo. With `HF_HOME` under `/workspace`, the login survives a restart.
8. **Confirm uploader behaviour** and state it in the log: a Hugging Face outage must not stop training (retry later); local checkpoints stay on the pod until `hf_upload.py --verify` passes.
9. **Update the records.** `PROJECT_LOG.md`: status, next-steps table, and a dated decision "2026-11-16: compute moved from vast.ai to RunPod". README and experiment log: replace vast.ai. Commit and push.

## Part B: once Tolga gives the SSH command
1. Connect. Run `nvidia-smi`. Confirm the card and that `/workspace` has about 100 GB free.
2. Push code and data. Verify data with `shasum -a 256 -c project_a/data_sha256sums.txt` (or regenerate on the pod and verify).
3. Run setup. All checks in A4 must pass.
4. Runtime checks, GPU smoke test (one epoch, 747 steps), `resume_check.py` with fp16.
5. Tolga logs in to Hugging Face on the pod. Run `hf_upload.py --selftest`.
6. **Stop and report to Tolga before launching:** steps per second, estimated total hours for 300K steps, pod price per hour, estimated total cost. Wait for his go.
7. On go: `launch_m4.sh`. Then follow the log's plan (replication check, verify uploads, final report, wiki note).
8. Only after `--verify` prints that it is safe: tell Tolga to **Terminate** the pod (not Stop; a stopped pod still bills for the volume).

## Unchanged
ϕ = 9.0, seed 42, 300K steps, tied embeddings, checkpoint schedule, dropout 0.1, all 46 full checkpoints to Hugging Face, no bit-exact resume. If ID test accuracy has not grokked by 300K, report it and do not extend.
