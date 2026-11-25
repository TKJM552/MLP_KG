#!/usr/bin/env bash
# M2 on the GPU box: R1, R2, R3 one after another in tmux 'm2', one uploader per run in tmux 'm2-up-<run>'.
#   bash project_a/launch_m2.sh
# Decisions (Tolga, 2026-11-25): 100K steps per run, A40, everything else as M4 (train.sh defaults:
# lr 1e-4, warm-up 2000, weight decay 0.1, batch 512, fp16, dropout 0.1, seed 42).
# Checkpoints (rows only, ~20 MB): every 500 steps to 20K, then every 2K. This contains every M4 checkpoint step up to 100K.
#
# At the end (project_a/m2_pipeline.sh): wait for all uploads, run hf_upload.py --verify for each run.
#   all three SAFE -> the pod deletes itself (env -u RUNPOD_API_KEY runpodctl pod delete).
#   anything else  -> the pod stops itself (env -u RUNPOD_API_KEY runpodctl pod stop): GPU billing ends, /workspace is kept.
set -euo pipefail
cd "$(dirname "$0")/.."
source project_a/env.sh
# RunPod puts RUNPOD_POD_ID in the main process only, not in SSH or tmux shells: read it from there.
# The pod's own RUNPOD_API_KEY cannot control the pod (Unauthorized, 2026-11-25), so runpodctl must use a key
# set with `runpodctl config --apiKey ...` (Tolga's), and never the env one.
for v in RUNPOD_POD_ID; do
  [ -n "${!v:-}" ] || { val=$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n "s/^$v=//p" | head -1); [ -n "$val" ] && export "$v=$val"; }
done
pod_ctl() {   # pod_ctl get|stop|delete : new runpodctl syntax, then the old one
  case "$1" in
    get)    env -u RUNPOD_API_KEY runpodctl pod get "$RUNPOD_POD_ID" >/dev/null 2>&1 || env -u RUNPOD_API_KEY runpodctl get pod "$RUNPOD_POD_ID" >/dev/null 2>&1 ;;
    stop)   env -u RUNPOD_API_KEY runpodctl pod stop "$RUNPOD_POD_ID" || env -u RUNPOD_API_KEY runpodctl stop pod "$RUNPOD_POD_ID" ;;
    delete) env -u RUNPOD_API_KEY runpodctl pod delete "$RUNPOD_POD_ID" || env -u RUNPOD_API_KEY runpodctl remove pod "$RUNPOD_POD_ID" ;;
  esac
}
export MAX_STEPS="${MAX_STEPS:-100000}"
BODY_DIR="$WORKSPACE/m4-body"

command -v tmux >/dev/null || { echo "tmux missing. Run: bash project_a/box_setup.sh"; exit 1; }
tmux has-session -t m2 2>/dev/null && { echo "tmux session 'm2' already running"; exit 1; }
python -c "import torch, sys; sys.exit(0 if torch.__version__ == '2.1.2+cu121' and torch.cuda.is_available() else 1)" \
  || { echo "wrong Python/torch or no GPU. Run: bash project_a/box_setup.sh"; exit 1; }
for r in r1 r2 r3; do [ -e "saved_models/m2-$r" ] && { echo "saved_models/m2-$r exists; refusing"; exit 1; }; done

# the pod must be able to delete/stop itself, or it bills idle after the run
# SELF_END=0: the pod does not end itself (no RunPod key on the pod); someone must watch m2_pipeline.txt for
# "PIPELINE DONE" and delete or stop the pod from outside.
export SELF_END="${SELF_END:-1}"
if [ "$SELF_END" = 1 ]; then
[ -n "${RUNPOD_POD_ID:-}" ] || { echo "RUNPOD_POD_ID not set: cannot self-terminate"; exit 1; }
command -v runpodctl >/dev/null || { echo "runpodctl missing: cannot self-terminate"; exit 1; }
pod_ctl get || { echo "runpodctl cannot read this pod. Set a key that can: runpodctl config --apiKey <key>"; exit 1; }
fi

: "${HF_REPO:?set HF_REPO}"
python project_a/hf_upload.py --selftest || { echo "Hugging Face self-test failed. Logged in with a write token? (huggingface-cli login)"; exit 1; }

# frozen body: M4 checkpoint-300000 weights, checked against the sha256 recorded on the Mac and on Hugging Face
BODY_SHA=909d13f8a9020703d12dda012b4416567a886d9807845a75c9e57da7df1ca2ef
if [ ! -f "$BODY_DIR/model.safetensors" ]; then
  python - <<EOF
from huggingface_hub import hf_hub_download
import shutil, os
p = hf_hub_download("$HF_REPO", "composition.2000.200.9.0_0.1_8/checkpoint-300000/model.safetensors")
os.makedirs("$BODY_DIR", exist_ok=True); shutil.copy(p, "$BODY_DIR/model.safetensors")
EOF
fi
echo "$BODY_SHA  $BODY_DIR/model.safetensors" | sha256sum -c - || { echo "body sha256 mismatch"; exit 1; }
sha256sum -c project_a/data_sha256sums.txt 2>/dev/null | grep -E "composition.2000.200.9.0/" | grep -v ": OK" && { echo "data fingerprint mismatch"; exit 1; }
sha256sum -c project_a/data_sha256sums.txt 2>/dev/null | grep -cE "composition.2000.200.9.0/.*: OK" | grep -qx 8 || { echo "expected 8 data files OK (M4 graph + seed-43 graph)"; exit 1; }

mkdir -p saved_models
for r in r1 r2 r3; do
  {
    echo "started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "command: OUT=saved_models/m2-$r BODY=$BODY_DIR MAX_STEPS=$MAX_STEPS bash project_a/m2_run.sh $r"
    echo "train.sh defaults: BATCH=512 WEIGHT_DECAY=0.1 N_LAYER=8 lr=1e-4 warmup=2000 fp16 seed=42; M2: --train_rows 50257:52257 --rows_seed 0"
    echo "body: M4 checkpoint-300000 model.safetensors sha256 $BODY_SHA"
    echo "code commit: $(cat project_a/COMMIT 2>/dev/null || git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "gpu: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
  } > saved_models/m2-$r.run_info.txt
done

UP="--prefix m2/ --need rows.pt --save_step 2000 --dense_until 20000 --dense_every 500 --max_steps $MAX_STEPS"
for r in r1 r2 r3; do
  tmux kill-session -t m2-up-$r 2>/dev/null || true
  tmux new-session -d -s m2-up-$r "source project_a/env.sh && python project_a/hf_upload.py --watch --dir saved_models/m2-$r $UP >> saved_models/m2-$r.upload.txt 2>&1"
done
tmux new-session -d -s m2 "SELF_END=$SELF_END BODY_DIR=$BODY_DIR MAX_STEPS=$MAX_STEPS UP='$UP' bash project_a/m2_pipeline.sh >> saved_models/m2_pipeline.txt 2>&1"
echo "training: tmux 'm2' | pipeline log saved_models/m2_pipeline.txt | run logs saved_models/m2-r?.log"
echo "uploaders: tmux 'm2-up-r1/2/3' | saved_models/m2-r?.upload.txt"
