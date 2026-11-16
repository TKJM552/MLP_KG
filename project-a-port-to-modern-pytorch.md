# Project A: port to modern PyTorch (instructions for Claude Code, 2026-11-16)

Follows `project-a-switch-to-runpod.md`. Everything there still applies except the PyTorch version and the GPU type.

**Decision (Tolga, 2026-11-16):** Ampere GPUs are too hard to find. Drop the `torch==1.13.1+cu116` pin and run on a modern card. This supersedes the 2026-11-11 decision to keep the repo's pinned versions.

## Target
- **`torch==2.1.2`**, CUDA 12.1 build (`+cu121`) on the pod. Reason: it is from the same months as the vendored `transformers 4.37.0.dev0`, so that library was developed against it. It supports Ada and Hopper cards.
- Python 3.10, as now.
- Keep the vendored `transformers` and `simpletransformers`. Do not upgrade them. They hold the authors' changes.
- GPU: **L40 or L40S** on RunPod (Ada generation). Also fine: 4090, H100, any Ampere card. **Not** RTX 5090, RTX PRO 6000, RTX PRO 4500, B200, B300: these need torch 2.7 or newer. If Tolga can only get one of those, stop and ask.

## Part A: on the Mac, before any pod (free)
1. Make a second conda env, `grok21`: Python 3.10, CPU `torch==2.1.2`, vendored packages, same other pins where they still resolve. Keep the old `grok` env for comparison.
2. Run everything that passed under 1.13.1: `runtime_checks.py`, the CPU training path, `resume_check.py`, the freezing tests, data regeneration with the sha256 check.
3. **Fix only what breaks,** with the smallest change. List every changed line in the log, with the reason. Likely spots: fp16/AMP calls, `torch.load` behaviour, numpy version, deprecation errors. Warnings are fine; do not chase them.
4. **Equivalence check, old vs new.** Same seed, same data, CPU, no fp16, dropout off for this test only:
   - Compare initial weights between `grok` (1.13.1) and `grok21` (2.1.2). Report whether they are identical.
   - If they differ, load the 1.13.1 initial weights into 2.1.2 so both start equal.
   - Run the same 20 batches in the same order in both. Compare the loss at each step and the weights at the end. Report the largest difference. Expect agreement to about 1e-5 or better. A large gap means the port changed the maths: stop and report.
5. Confirm nothing in the model's forward pass changed route: GPT-2 in the vendored `transformers` should still use its own attention code, not a new fused kernel. Say what you found.
6. Write `project_a/constraints-torch21.txt`. Make the setup script install from it, with the `+cu121` wheel on the pod. Setup's loud checks now expect `2.1.2+cu121`.
7. Update `PROJECT_LOG.md` (decision, findings, changed lines), the README and the experiment log's setup section. Commit and push.

## Part B: on the pod
As in `project-a-switch-to-runpod.md` part B, with the new version. In addition:
- Repeat the short equivalence idea on the GPU only as a sanity check that fp16 trains: loss falls over the smoke-test epoch and no NaNs appear.
- Still stop and report speed, hours and cost before launching. Wait for Tolga's go.

## What to record as differences from the paper
PyTorch 2.1.2 instead of 1.13.1, CUDA 12.1 instead of 11.6, and the GPU model. Model code, hyperparameters, data, seed, dropout and checkpoint plan are unchanged.
