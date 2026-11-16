#!/usr/bin/env bash
# Run on the GPU box, from the repo root (/workspace/MLP_KG):   bash project_a/box_setup.sh
# Safe to rerun. Rerun it after every pod restart: a restart wipes everything outside /workspace,
# including tmux and rsync. The Python environment, data, caches and checkpoints live in /workspace and survive.
#
# Builds our own Python 3.10 + torch 1.13.1+cu116 environment in /workspace/venv.
# The image's own Python and PyTorch are too new and are never used.
# The cu116 wheel carries its own CUDA 11.6 libraries, so the image's CUDA version does not matter.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d "${WORKSPACE:=/workspace}" ] || { echo "FAIL: $WORKSPACE does not exist. Is the volume mounted?"; exit 1; }
case "$PWD" in "$WORKSPACE"/*) ;; *) echo "FAIL: the repo must live under $WORKSPACE (it is at $PWD)"; exit 1;; esac
source project_a/env.sh

echo "== system tools (reinstalled after each restart) =="
MISSING=""
for t in tmux rsync; do command -v $t >/dev/null || MISSING="$MISSING $t"; done
if [ -n "$MISSING" ]; then apt-get update -qq && apt-get install -y -qq $MISSING; fi
tmux -V; rsync --version | head -1

echo "== Python 3.10 environment in $VENV =="
if [ ! -x "$VENV/bin/python" ]; then
  if [ ! -x "$WORKSPACE/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$WORKSPACE/bin" UV_NO_MODIFY_PATH=1 sh
  fi
  "$WORKSPACE/bin/uv" venv --python 3.10 --seed "$VENV"
fi
PY="$VENV/bin/python"
"$PY" -c "import torch, sys; sys.exit(0 if torch.__version__ == '1.13.1+cu116' else 1)" 2>/dev/null \
  || "$PY" -m pip install torch==1.13.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116
# vendored packages, then the exact versions that passed on the Mac
"$PY" -m pip install -c project_a/constraints.txt -e transformers -e simpletransformers
"$PY" -m pip install -r project_a/constraints.txt

echo "== checks (all must pass) =="
"$PY" - <<'PYEOF'
import os, sys, torch
def need(cond, msg):
    print(("[ok]   " if cond else "[FAIL] ") + msg)
    if not cond:
        sys.exit(1)
need(sys.version_info[:2] == (3, 10), "Python is 3.10 (found {})".format(sys.version.split()[0]))
need(sys.prefix.startswith(os.environ["WORKSPACE"]), "Python lives under /workspace ({})".format(sys.prefix))
need(torch.__version__ == "1.13.1+cu116", "torch is 1.13.1+cu116 (found {})".format(torch.__version__))
need(torch.cuda.is_available(), "torch.cuda.is_available() is True")
name = torch.cuda.get_device_name(0)
ampere = ["3090", "3080", "3070", "3060", "A100", "A6000", "A5000", "A4000", "A40", "A30", "A10"]
need(any(a in name for a in ampere) or os.environ.get("ALLOW_ANY_GPU"), "GPU is an Ampere card (found: {})".format(name))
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
