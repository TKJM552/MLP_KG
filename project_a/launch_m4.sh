#!/usr/bin/env bash
# Start (or continue) the M4 run inside tmux, with the checkpoint uploader. Survives SSH drops and a sleeping Mac.
#   bash project_a/launch_m4.sh            fresh run. Refuses if the run folder already exists
#   bash project_a/launch_m4.sh resume     continue from the newest complete checkpoint (use after a pod restart,
#                                          after rerunning box_setup.sh)
# Decisions (Tolga, 2026-11-11 and 2026-11-16): phi = 9.0, 300K steps, tied embeddings, weight decay 0.1, 8 layers.
# Checkpoints: every 2K steps up to 40K, then every 10K up to 300K = 46 checkpoints, about 1.2 GB each.
#
# Reattach:  tmux attach -t m4         (training)      detach again with Ctrl-b then d
#            tmux attach -t m4-upload  (uploader)
set -euo pipefail
cd "$(dirname "$0")/.."
source project_a/env.sh
MODE=${1:-fresh}

NAME=composition.2000.200.9.0_0.1_8          # upstream naming: <dataset>_<weight_decay>_<layers>
OUT=saved_models/$NAME
LOG=saved_models/$NAME.log
mkdir -p saved_models

command -v tmux >/dev/null || { echo "tmux missing. Run: bash project_a/box_setup.sh"; exit 1; }
tmux has-session -t m4 2>/dev/null && { echo "a tmux session 'm4' is already running. Attach with: tmux attach -t m4"; exit 1; }
python -c "import torch, sys; sys.exit(0 if torch.__version__ == '1.13.1+cu116' and torch.cuda.is_available() else 1)" \
  || { echo "wrong Python/torch or no GPU. Run: bash project_a/box_setup.sh"; exit 1; }

# checkpoints go to a private Hugging Face repo as they are saved. Fail now, not at step 2000, if that cannot work.
: "${HF_REPO:?set HF_REPO=<user>/<repo>}"
python project_a/hf_upload.py --selftest || { echo "Hugging Face upload self-test failed. Logged in with a write token? (huggingface-cli login)"; exit 1; }

SCHEDULE="MAX_STEPS=300000 SAVE_STEP=10000 DENSE_UNTIL=40000 DENSE_EVERY=2000"
if [ "$MODE" = resume ]; then
  # newest checkpoint that finished saving and evaluating (all_items.json is written last)
  LAST=$(ls -d "$OUT"/checkpoint-*/all_items.json 2>/dev/null | sed -E 's|.*/checkpoint-([0-9]+)/.*|\1|' | sort -n | tail -1)
  [ -n "$LAST" ] || { echo "no complete checkpoint in $OUT to resume from"; exit 1; }
  CMD="OUT=$OUT RESUME_FROM=$OUT/checkpoint-$LAST $SCHEDULE bash project_a/train.sh"
  [ -f "$LOG" ] && mv "$LOG" "saved_models/$NAME.upto-$LAST.log"
  echo "resuming from step $LAST"
else
  [ -e "$OUT" ] && { echo "$OUT already exists. To continue it: bash project_a/launch_m4.sh resume"; exit 1; }
  FREE_GB=$(df -Pk saved_models | awk 'NR==2 {print int($4 / 1048576)}')
  [ "$FREE_GB" -ge 70 ] || { echo "only ${FREE_GB} GB free; the run needs about 55 GB of checkpoints. Aborting."; exit 1; }
  CMD="OUT=$OUT $SCHEDULE bash project_a/train.sh"
fi

{
  echo "started ($MODE): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "command: $CMD"
  echo "train.sh defaults: DATA=data/composition.2000.200.9.0 BATCH=512 WEIGHT_DECAY=0.1 N_LAYER=8 lr=1e-4 warmup=2000 fp16 seed=42"
  echo "code commit: $(git rev-parse HEAD 2>/dev/null || cat project_a/COMMIT 2>/dev/null || echo unknown)"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
  echo "data sha256:"; cat data/composition.2000.200.9.0/sha256sums.txt
  echo
} >> saved_models/$NAME.run_info.txt

tmux new-session -d -s m4 "$CMD > $LOG 2>&1"
tmux kill-session -t m4-upload 2>/dev/null || true
tmux new-session -d -s m4-upload "source project_a/env.sh && python project_a/hf_upload.py --watch --dir $OUT >> saved_models/$NAME.upload.txt 2>&1"
echo "training: tmux session 'm4'        | log: $LOG"
echo "uploader: tmux session 'm4-upload' | log: saved_models/$NAME.upload.txt"
echo "progress: python project_a/curve.py --dir $OUT"
echo "after the run: python project_a/hf_upload.py --verify --dir $OUT"
