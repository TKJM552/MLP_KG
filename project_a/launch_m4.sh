#!/usr/bin/env bash
# Launch the M4 run (train everything) in the background. Survives SSH disconnects.
#   bash project_a/launch_m4.sh
# Decisions (Tolga, 2026-11-11 and 2026-11-16): phi = 9.0, 300K steps, tied embeddings, weight decay 0.1, 8 layers.
# Checkpoints: every 2K steps up to 40K, then every 10K up to 300K = 46 checkpoints, about 1.2 GB each.
set -euo pipefail
cd "$(dirname "$0")/.."

NAME=composition.2000.200.9.0_0.1_8          # upstream naming: <dataset>_<weight_decay>_<layers>
OUT=saved_models/$NAME
LOG=saved_models/$NAME.log
mkdir -p saved_models

FREE_GB=$(df -Pk saved_models | awk 'NR==2 {print int($4 / 1048576)}')
[ "$FREE_GB" -ge 70 ] || { echo "only ${FREE_GB} GB free; the run needs about 55 GB of checkpoints. Aborting."; exit 1; }
[ -e "$OUT" ] && { echo "$OUT already exists. To continue a run use RESUME_FROM with project_a/train.sh."; exit 1; }

# checkpoints go to a private Hugging Face repo as they are saved. Fail now, not at step 2000, if that cannot work.
: "${HF_REPO:?set HF_REPO=<user>/<repo> (after: huggingface-cli login)}"
python project_a/hf_upload.py --selftest || { echo "Hugging Face upload self-test failed. Is the token a write token?"; exit 1; }

CMD="OUT=$OUT MAX_STEPS=300000 SAVE_STEP=10000 DENSE_UNTIL=40000 DENSE_EVERY=2000 bash project_a/train.sh"
{
  echo "started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "command: $CMD"
  echo "train.sh defaults: DATA=data/composition.2000.200.9.0 BATCH=512 WEIGHT_DECAY=0.1 N_LAYER=8 lr=1e-4 warmup=2000 fp16 seed=42"
  echo "code commit: $(git rev-parse HEAD 2>/dev/null || cat project_a/COMMIT 2>/dev/null || echo unknown)"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
  echo "data sha256:"; cat data/composition.2000.200.9.0/sha256sums.txt
} > saved_models/$NAME.run_info.txt

OUT=$OUT MAX_STEPS=300000 SAVE_STEP=10000 DENSE_UNTIL=40000 DENSE_EVERY=2000 \
  nohup bash project_a/train.sh > "$LOG" 2>&1 &
echo "training pid $! | log: $LOG"
nohup python project_a/hf_upload.py --watch --dir "$OUT" > saved_models/$NAME.upload.txt 2>&1 &
echo "uploader pid $! | log: saved_models/$NAME.upload.txt"
echo "after the run: python project_a/hf_upload.py --verify --dir $OUT"
echo "watch:    tail -c 300 $LOG"
echo "progress: python project_a/curve.py --dir $OUT"
