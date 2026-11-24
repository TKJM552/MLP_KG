#!/usr/bin/env bash
# One M2 run (brief project-a-m2-build.md). Settings as M4 (train.sh); only the entity rows train.
#
#   BODY=<M4 checkpoint-300000 folder> bash project_a/m2_run.sh r1      frozen M4 body, M4's graph
#   BODY=...                           bash project_a/m2_run.sh r2      frozen M4 body, new graph (seed 43)
#                                      bash project_a/m2_run.sh r3      frozen random body (seed 42), M4's graph
#
# Env: OUT (default saved_models/m2-<run>), MAX_STEPS, CPU=1, PYTHON, LR (default 1e-4, as M4).
# Checkpoints: rows only, every 500 steps to 20K, then every 2K (DENSE_EVERY / DENSE_UNTIL / SAVE_STEP).
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="${1:?r1, r2 or r3}"
case "$RUN" in
  r1) DATA=data/composition.2000.200.9.0;                LOAD=(--load_body "${BODY:?set BODY}") ;;
  r2) DATA=data/seed43/composition.2000.200.9.0;         LOAD=(--load_body "${BODY:?set BODY}") ;;
  r3) DATA=data/composition.2000.200.9.0;                LOAD=() ;;
  *) echo "unknown run $RUN"; exit 1 ;;
esac
export DATA
export OUT="${OUT:-saved_models/m2-$RUN}"
export SAVE_STEP="${SAVE_STEP:-2000}" DENSE_UNTIL="${DENSE_UNTIL:-20000}" DENSE_EVERY="${DENSE_EVERY:-500}"
export EXTRA="--train_rows 50257:52257 --rows_seed 0 ${LOAD[*]:-} ${EXTRA:-}"
[ -n "${LR:-}" ] && export EXTRA="$EXTRA --learning_rate $LR"   # argparse: the last --learning_rate wins
exec bash project_a/train.sh
