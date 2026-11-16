#!/usr/bin/env bash
# Run once on the rented GPU box, from the repo root:   bash project_a/vast_setup.sh
# Expects an image with torch 1.13.1 + CUDA 11.6, e.g. pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime
set -euo pipefail
cd "$(dirname "$0")/.."

python - <<'EOF'
import sys
assert (3, 8) <= sys.version_info[:2] <= (3, 10), "need Python 3.8-3.10, found " + sys.version
print("python", sys.version.split()[0])
EOF

# torch: keep the image's build if it is already 1.13.1
python -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('1.13.1') else 1)" 2>/dev/null \
  || pip install torch==1.13.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116

# vendored packages. Constraints = the versions that passed the smoke test on the Mac.
# If a pinned version has no Linux build, fall back to unpinned.
pip install -c project_a/constraints.txt -e transformers -e simpletransformers \
  || pip install "numpy<2" -e transformers -e simpletransformers

python - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA not available"
name = torch.cuda.get_device_name(0)
print("torch", torch.__version__, "| GPU:", name, "| memory GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
# CUDA 11.6 builds have no kernels for 40-series / H100 cards: this tiny op fails there
x = torch.randn(64, 64, device="cuda"); (x @ x).sum().item()
print("GPU op ok")
EOF

# data arrived intact?
( cd data/composition.2000.200.9.0 && sha256sum -c sha256sums.txt )

df -h . | tail -1
echo "SETUP OK. Next: bash project_a/smoke_test.sh"
