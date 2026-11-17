#!/usr/bin/env bash
# Run on the Mac. Copies the code and the phi=9.0 dataset to the GPU box.
#   bash project_a/push_to_box.sh <host> <port> <key path>      e.g.  ... root@203.0.113.7 22022 ~/.ssh/id_ed25519
# or set BOX_HOST, BOX_PORT, BOX_KEY. Uses tar over ssh, so the box needs neither git nor rsync yet.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=${1:-${BOX_HOST:?give the host, e.g. root@1.2.3.4}}
PORT=${2:-${BOX_PORT:?give the ssh port}}
KEY=${3:-${BOX_KEY:?give the path to the ssh private key}}
: "${REMOTE_DIR:=/workspace/MLP_KG}"

git rev-parse HEAD > project_a/COMMIT   # the box has no .git; record which commit it runs
COPYFILE_DISABLE=1 tar czf - \
  --exclude .git --exclude saved_models --exclude runs --exclude cache_dir --exclude '__pycache__' --exclude '*.egg-info' \
  --exclude 'data/composition.2000.200.18.0' --exclude 'data/composition.2000.200.12.6' \
  --exclude 'data/composition.2000.200.7.2' --exclude 'data/composition.2000.200.5.4' --exclude 'data/composition.2000.200.3.6' \
  . | ssh -p "$PORT" -i "$KEY" "$HOST" "mkdir -p $REMOTE_DIR && tar xzf - --no-same-owner -C $REMOTE_DIR"
echo "pushed to $HOST:$REMOTE_DIR"
echo "next, on the box:  cd $REMOTE_DIR && bash project_a/box_setup.sh"
