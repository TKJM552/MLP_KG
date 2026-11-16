#!/usr/bin/env bash
# One place for the training command. Paper hyperparameters are fixed here.
# Everything that varies between runs comes from environment variables.
#
#   OUT=saved_models/x bash project_a/train.sh                    fresh run
#   OUT=... RESUME_FROM=.../checkpoint-300000 MAX_STEPS=2000000 bash project_a/train.sh   continue a run
#
# Note: the upstream loop only stops at the end of an epoch. It trains
# (MAX_STEPS // steps_per_epoch + 1) full epochs, so it overshoots MAX_STEPS by up to one epoch.
set -euo pipefail
cd "$(dirname "$0")/.."
source project_a/env.sh

: "${OUT:?set OUT to the output directory}"
: "${DATA:=data/composition.2000.200.9.0}"
: "${MAX_STEPS:=300000}"
: "${SAVE_STEP:=10000}"        # regular checkpoint interval
: "${DENSE_UNTIL:=40000}"      # extra checkpoints every DENSE_EVERY steps up to this step
: "${DENSE_EVERY:=2000}"
: "${BATCH:=512}"
: "${WEIGHT_DECAY:=0.1}"
: "${N_LAYER:=8}"
: "${RESUME_FROM:=}"           # checkpoint directory; empty means fresh weights
: "${CPU:=}"                   # CPU=1 for local smoke tests (no fp16)
: "${EXTRA:=}"                 # extra flags, e.g. EXTRA="--freeze attn,mlp"
: "${PYTHON:=python}"

if [ -n "$RESUME_FROM" ]; then
  RESUME_FROM="${RESUME_FROM%/}"   # a trailing slash makes upstream restart the step counter at 0
  [ -f "$RESUME_FROM/optimizer.pt" ] || { echo "no optimizer.pt in $RESUME_FROM"; exit 1; }
  STEP="${RESUME_FROM##*-}"
  # upstream rewrites this file from scratch on every launch: keep the old one
  [ -f "$OUT/training_progress_scores.csv" ] && cp "$OUT/training_progress_scores.csv" "$OUT/training_progress_scores.upto-$STEP.csv"
  INIT=(--model_name_or_path "$RESUME_FROM" --overwrite_output_dir)
else
  INIT=(--model_name_or_path gpt2 --init_weights)
fi
if [ -n "$CPU" ]; then DEV=(--no_cuda); else DEV=(--fp16); fi

# shellcheck disable=SC2086
exec "$PYTHON" main.py \
  --data_dir "$DATA/" \
  "${INIT[@]}" \
  --add_tokens \
  --n_layer "$N_LAYER" \
  --weight_decay "$WEIGHT_DECAY" \
  --output_dir "$OUT" \
  --max_seq_length 10 --max_length 10 --block_size 10 \
  --train_batch_size "$BATCH" --eval_batch_size "$BATCH" \
  --learning_rate 1e-4 \
  --gradient_accumulation_steps 1 \
  --scheduler constant_schedule_with_warmup \
  --save_step "$SAVE_STEP" \
  --save_step_dense "$DENSE_UNTIL" --save_step_dense_interval "$DENSE_EVERY" \
  --max_steps "$MAX_STEPS" \
  --do_train --evaluate_during_training --predict_during_training \
  "${DEV[@]}" $EXTRA
