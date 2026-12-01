#!/usr/bin/env python3
"""Launcher for M4: 8-layer GPT-2 composition training (Wang et al., 2024).

Exact paper hyperparameters:
  - 8 layers, d=768, 12 heads, tied wte/lm_head, dropout 0.1, --init_weights
  - Seed 42, AdamW lr=1e-4, wd=0.1, 2,000 warmup steps then constant
  - Batch size 512, fp16, seq length 10, 300,000 steps
  - 46 checkpoints: every 2K to 40K (20 ckpts) + every 10K to 300K (26 ckpts)
  - Full optimizer + scheduler + scaler state saved for exact resume
"""

import argparse
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from rerun.hf_sync import (
    download_latest_checkpoint,
    find_latest_local_checkpoint,
    get_hf_repo,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Launch or safely resume M4 8-layer GPT-2 training.")
    p.add_argument(
        "--data_dir",
        type=str,
        default="data/composition.2000.200.9.0_seed42",
        help="Path to seed-42 dataset directory.",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="saved_models/m4_seed42_phi9.0_wd0.1_L8",
        help="Output directory for checkpoints and logs.",
    )
    p.add_argument("--manual_seed", type=int, default=42)
    p.add_argument("--n_layer", type=int, default=8)
    p.add_argument("--n_head", type=int, default=12)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=2000)
    p.add_argument("--train_batch_size", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=300000)
    p.add_argument("--save_step", type=int, default=10000)
    p.add_argument("--save_step_dense", type=int, default=40000)
    p.add_argument("--save_step_dense_interval", type=int, default=2000)
    p.add_argument("--dataloader_num_workers", type=int, default=0)
    p.add_argument("--no_cuda", action="store_true")
    p.add_argument("--overwrite_output_dir", action="store_true")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from newest local checkpoint, or fetch newest from HF if --hf_repo/HF_REPO is set.",
    )
    p.add_argument("--hf_repo", type=str, default=None, help="Private HF repo ID (or HF_REPO env var).")
    p.add_argument("--hf_prefix", type=str, default="m4", help="Remote path prefix inside HF repo.")
    p.add_argument("--prune_local", action="store_true", help="Prune older verified checkpoints locally.")
    p.add_argument("--dry_run", action="store_true", help="Print command and exit.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    hf_repo = get_hf_repo(args.hf_repo)

    resume_ckpt = None
    resume_step = 0
    if args.resume:
        local_hit = find_latest_local_checkpoint(args.output_dir, mode="m4")
        if local_hit is not None:
            resume_ckpt, resume_step = local_hit
            print(f"[train_m4] Found local checkpoint to resume: {resume_ckpt} (step {resume_step})")
        elif hf_repo:
            print(f"[train_m4] No local checkpoint found; checking HF {hf_repo}/{args.hf_prefix}...")
            remote_hit = download_latest_checkpoint(
                repo_id=hf_repo,
                remote_run_prefix=args.hf_prefix,
                local_output_dir=args.output_dir,
                mode="m4",
            )
            if remote_hit is not None:
                resume_ckpt, resume_step = remote_hit
                print(f"[train_m4] Downloaded HF checkpoint to resume: {resume_ckpt} (step {resume_step})")

        if resume_ckpt is not None and resume_step >= args.max_steps:
            print(f"[train_m4] Checkpoint at step {resume_step} already reached max_steps={args.max_steps}. Done.")
            return

    main_py = os.path.join(REPO_ROOT, "main.py")
    cmd = [
        sys.executable,
        main_py,
        "--data_dir", args.data_dir,
        "--output_dir", args.output_dir,
        "--model_type", "gpt2",
        "--n_layer", str(args.n_layer),
        "--n_head", str(args.n_head),
        "--manual_seed", str(args.manual_seed),
        "--max_seq_length", "10",
        "--max_length", "10",
        "--block_size", "10",
        "--train_batch_size", str(args.train_batch_size),
        "--eval_batch_size", str(args.eval_batch_size),
        "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
        "--learning_rate", str(args.learning_rate),
        "--weight_decay", str(args.weight_decay),
        "--warmup_steps", str(args.warmup_steps),
        "--scheduler", "constant_schedule_with_warmup",
        "--max_steps", str(args.max_steps),
        "--save_step", str(args.save_step),
        "--save_step_dense", str(args.save_step_dense),
        "--save_step_dense_interval", str(args.save_step_dense_interval),
        "--dataloader_num_workers", str(args.dataloader_num_workers),
        "--do_train",
        "--evaluate_during_training",
        "--predict_during_training",
    ]

    if not args.no_cuda:
        cmd.append("--fp16")
    else:
        cmd.append("--no_cuda")

    if resume_ckpt is not None:
        cmd.extend(["--model_name_or_path", resume_ckpt, "--overwrite_output_dir"])
    else:
        cmd.extend(["--model_name_or_path", "gpt2", "--init_weights", "--add_tokens"])
        if args.overwrite_output_dir:
            cmd.append("--overwrite_output_dir")

    if hf_repo:
        cmd.extend(["--hf_repo", hf_repo, "--hf_prefix", args.hf_prefix])
        if args.prune_local:
            cmd.append("--prune_local")

    print("[train_m4] Command:")
    print("  " + " ".join(cmd))
    if args.dry_run:
        return

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
