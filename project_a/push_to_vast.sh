#!/usr/bin/env bash
# Run on the Mac. Copies the code and the phi=9.0 dataset to the GPU box.
#   bash project_a/push_to_vast.sh <ssh-port> <ssh-host>          e.g.  ... 41234 root@ssh5.vast.ai
# Uses tar over ssh, so the box needs neither git nor rsync.
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=$1; HOST=$2
: "${REMOTE_DIR:=/workspace/GrokkedTransformer}"

git rev-parse HEAD > project_a/COMMIT   # the box has no .git; record which commit it runs
COPYFILE_DISABLE=1 tar czf - \
  --exclude .git --exclude saved_models --exclude runs --exclude cache_dir --exclude '__pycache__' --exclude '*.egg-info' \
  --exclude 'data/composition.2000.200.18.0' --exclude 'data/composition.2000.200.12.6' \
  --exclude 'data/composition.2000.200.7.2' --exclude 'data/composition.2000.200.5.4' --exclude 'data/composition.2000.200.3.6' \
  . | ssh -p "$PORT" "$HOST" "mkdir -p $REMOTE_DIR && tar xzf - -C $REMOTE_DIR"
echo "pushed to $HOST:$REMOTE_DIR"
echo "next, on the box:  cd $REMOTE_DIR && bash project_a/vast_setup.sh"
