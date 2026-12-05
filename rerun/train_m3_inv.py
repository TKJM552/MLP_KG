#!/usr/bin/env python3
"""Launcher for M3-inv (frozen MLPs + ln_2 + ln_f + tied wte/lm_head; train attn + ln_1 + wpe).

Literal complement of M3:
  - R2 (primary):    Frozen M4 MLPs + ln_2 + ln_f + tied wte (--load_body <m4_ckpt>) + seed-43 graph
  - R3 (control):    Frozen random seed-42 MLPs + ln_2 + ln_f + wte (no --load_body) + seed-43 graph
  - R1 (diagnostic): Frozen M4 MLPs + ln_2 + ln_f + tied wte (--load_body <m4_ckpt>) + seed-42 graph

All arms freeze all 8 MLP blocks (`mlp.*`), `ln_2.*`, `ln_f.*`, and the entire tied
token embedding / LM-head matrix (`wte` / `lm_head`), strictly excluded from AdamW so
weight decay (0.1) cannot touch them. All 8 attention blocks (`attn.*`), `ln_1.*`, and
positional embeddings (`wpe`) are reinitialized identically via exact GPT-2 init
(`--m3_init_seed 0`) and trained with M4 hyperparameters.

Default checkpoint schedule: every 2,000 steps up to 40,000, then every 10,000 steps up
to `max_steps` (26 checkpoints for 100K), cleanly extendable to 200K/300K via `--resume`.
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
    p = argparse.ArgumentParser(
        description="Launch or safely resume an M3-inv (frozen MLPs + embeddings, train attention) run."
    )
    p.add_argument(
        "--run_name",
        type=str,
        required=True,
        choices=["R2", "R3", "R1"],
        help="M3-inv arm: R2 (M4 MLPs+wte + seed43), R3 (random seed-42 MLPs+wte + seed43), R1 (M4 MLPs+wte + seed42).",
    )
    p.add_argument(
        "--load_body",
        type=str,
        default=None,
        help="Path to M4 checkpoint directory (required for R2/R1; must be omitted for R3).",
    )
    p.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Dataset directory (defaults to seed43 for R2/R3, seed42 for R1).",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (defaults to saved_models/m3_inv_<run_name>).",
    )
    p.add_argument("--manual_seed", type=int, default=42)
    p.add_argument("--m3_init_seed", type=int, default=0)
    p.add_argument("--n_layer", type=int, default=8)
    p.add_argument("--n_head", type=int, default=12)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=2000)
    p.add_argument("--train_batch_size", type=int, default=512)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=100000)
    p.add_argument("--save_step", type=int, default=10000)
    p.add_argument("--save_step_dense", type=int, default=40000)
    p.add_argument("--save_step_dense_interval", type=int, default=2000)
    p.add_argument("--dataloader_num_workers", type=int, default=0)
    p.add_argument("--no_cuda", action="store_true")
    p.add_argument("--overwrite_output_dir", action="store_true")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from newest local m3_inv_trainable.pt checkpoint, or fetch newest from HF if --hf_repo/HF_REPO is set.",
    )
    p.add_argument("--hf_repo", type=str, default=None, help="Private HF repo ID (or HF_REPO env var).")
    p.add_argument("--hf_prefix", type=str, default=None, help="Remote prefix in HF repo (defaults to m3_inv_<run_name>).")
    p.add_argument("--prune_local", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.run_name in ("R2", "R1") and not args.load_body:
        raise SystemExit(f"ERROR: --load_body <m4_checkpoint> is required for {args.run_name}.")
    if args.run_name == "R3" and args.load_body:
        raise SystemExit("ERROR: R3 uses a fresh random seed-42 MLP+embedding body; do NOT pass --load_body.")

    default_seed = 42 if args.run_name == "R1" else 43
    data_dir = args.data_dir or f"data/composition.2000.200.9.0_seed{default_seed}"
    output_dir = args.output_dir or f"saved_models/m3_inv_{args.run_name}"
    hf_prefix = args.hf_prefix or f"m3_inv_{args.run_name}"
    hf_repo = get_hf_repo(args.hf_repo)

    resume_ckpt = None
    resume_step = 0
    if args.resume:
        local_hit = find_latest_local_checkpoint(output_dir, mode="m3_inv")
        if local_hit is not None:
            resume_ckpt, resume_step = local_hit
            print(f"[train_m3_inv:{args.run_name}] Found local M3-inv checkpoint: {resume_ckpt} (step {resume_step})")
        elif hf_repo:
            print(f"[train_m3_inv:{args.run_name}] No local checkpoint; checking HF {hf_repo}/{hf_prefix}...")
            remote_hit = download_latest_checkpoint(
                repo_id=hf_repo,
                remote_run_prefix=hf_prefix,
                local_output_dir=output_dir,
                mode="m3_inv",
            )
            if remote_hit is not None:
                resume_ckpt, resume_step = remote_hit
                print(f"[train_m3_inv:{args.run_name}] Downloaded HF M3-inv checkpoint: {resume_ckpt} (step {resume_step})")

        if resume_ckpt is not None and resume_step >= args.max_steps:
            print(f"[train_m3_inv:{args.run_name}] Step {resume_step} already >= max_steps={args.max_steps}. Done.")
            return

    main_py = os.path.join(REPO_ROOT, "main.py")
    cmd = [
        sys.executable,
        main_py,
        "--data_dir", data_dir,
        "--output_dir", output_dir,
        "--model_type", "gpt2",
        "--model_name_or_path", "gpt2",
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
        "--m3_inv_freeze_mlp",
        "--m3_init_seed", str(args.m3_init_seed),
    ]

    if args.load_body:
        cmd.extend(["--load_body", args.load_body])
    else:
        cmd.extend(["--init_weights", "--add_tokens"])

    if not args.no_cuda:
        cmd.append("--fp16")
    else:
        cmd.append("--no_cuda")

    if resume_ckpt is not None:
        cmd.extend(["--resume_m3_inv", resume_ckpt, "--overwrite_output_dir"])
    elif args.overwrite_output_dir:
        cmd.append("--overwrite_output_dir")

    if hf_repo:
        cmd.extend(["--hf_repo", hf_repo, "--hf_prefix", hf_prefix])
        if args.prune_local:
            cmd.append("--prune_local")

    print(f"[train_m3_inv:{args.run_name}] Command:")
    print("  " + " ".join(cmd))
    if args.dry_run:
        return

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
