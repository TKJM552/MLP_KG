#!/usr/bin/env bash
# Run on the GPU box, from the repo root (/workspace/MLP_KG):   bash project_a/box_setup.sh
# Safe to rerun. Rerun it after every pod restart: a restart wipes everything outside /workspace,
# including tmux, rsync and the Python environment (rebuilt here from the pip cache on /workspace).
# Data, checkpoints, logs, caches and the Hugging Face login live in /workspace and survive.
#
# Builds our own Python 3.10 + torch 2.1.2+cu121 environment on the local disk (/root/grok; see env.sh for why).
# The image's own Python and PyTorch are never used. The cu121 wheel installs its own CUDA 12.1 libraries
# into the environment, so the image's CUDA version does not matter.
# (Ported from the paper's torch 1.13.1+cu116 on 2026-11-16; see PROJECT_LOG.md for the equivalence check.)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d "${WORKSPACE:=/workspace}" ] || { echo "FAIL: $WORKSPACE does not exist. Is the volume mounted?"; exit 1; }
case "$PWD" in "$WORKSPACE"/*) ;; *) echo "FAIL: the repo must live under $WORKSPACE (it is at $PWD)"; exit 1;; esac
source project_a/env.sh

echo "== system tools (reinstalled after each restart) =="
MISSING=""
for t in tmux rsync; do command -v $t >/dev/null || MISSING="$MISSING $t"; done
if [ -n "$MISSING" ]; then apt-get update -qq && apt-get install -y -qq $MISSING; fi
tmux -V; echo "rsync: $(command -v rsync)"

echo "== Python 3.10 environment in $VENV =="
if [ ! -x "$VENV/bin/python" ]; then
  if [ ! -x "$LOCAL_ENV/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$LOCAL_ENV/bin" UV_NO_MODIFY_PATH=1 sh
  fi
  "$LOCAL_ENV/bin/uv" venv --python 3.10 --seed "$VENV"
fi
PY="$VENV/bin/python"
"$PY" -c "import torch, sys; sys.exit(0 if torch.__version__ == '2.1.2+cu121' else 1)" 2>/dev/null \
  || "$PY" -m pip install torch==2.1.2+cu121 --extra-index-url https://download.pytorch.org/whl/cu121
# vendored packages, then the exact versions that passed on the Mac
"$PY" -m pip install -c project_a/constraints-torch21.txt -e transformers -e simpletransformers
"$PY" -m pip install -r project_a/constraints-torch21.txt

echo "== checks (all must pass) =="
"$PY" - <<'PYEOF'
import os, sys, torch
def need(cond, msg):
    print(("[ok]   " if cond else "[FAIL] ") + msg)
    if not cond:
        sys.exit(1)
need(sys.version_info[:2] == (3, 10), "Python is 3.10 (found {})".format(sys.version.split()[0]))
need(sys.prefix.startswith(os.environ["LOCAL_ENV"]), "Python is our own environment ({})".format(sys.prefix))
need(torch.__version__ == "2.1.2+cu121", "torch is 2.1.2+cu121 (found {})".format(torch.__version__))
need(torch.cuda.is_available(), "torch.cuda.is_available() is True")
name = torch.cuda.get_device_name(0)
# torch 2.1.2 supports Ampere, Ada (L40, L40S, 4090) and Hopper (H100). These newer cards need torch 2.7+: stop and ask Tolga.
too_new = ["5090", "5080", "5070", "5060", "PRO 6000", "PRO 5000", "PRO 4500", "B200", "B300"]
need(not any(t in name for t in too_new), "GPU is supported by torch 2.1.2 (found: {})".format(name))
# tiny fp16 forward and backward pass, same mechanism as training
m = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 8)).cuda()
opt = torch.optim.AdamW(m.parameters()); scaler = torch.cuda.amp.GradScaler()
with torch.cuda.amp.autocast():
    loss = torch.nn.functional.cross_entropy(m(torch.randn(32, 64, device="cuda")), torch.randint(0, 8, (32,), device="cuda"))
scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
need(torch.isfinite(loss).item(), "fp16 forward and backward pass on the GPU (loss {:.3f})".format(loss.item()))
import transformers, simpletransformers
need(transformers.__version__ == "4.37.0.dev0" and os.getcwd() in transformers.__file__, "vendored transformers in use ({})".format(transformers.__version__))
print("GPU memory GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
PYEOF

echo "== data =="
grep 'composition.2000.200.9.0/' project_a/data_sha256sums.txt | sha256sum -c -

echo "== disk =="
df -h "$WORKSPACE" | tail -1
FREE_GB=$(df -Pk "$WORKSPACE" | awk 'NR==2 {print int($4 / 1048576)}')
[ "$FREE_GB" -ge 70 ] || { echo "FAIL: only ${FREE_GB} GB free on $WORKSPACE; the run needs about 55 GB of checkpoints"; exit 1; }
echo "SETUP OK. Next: bash project_a/smoke_test.sh"
