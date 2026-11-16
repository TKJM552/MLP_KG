# Sourced by every script. On the GPU box it points everything at the persistent volume.
# On the Mac (no /workspace) it does nothing.
: "${WORKSPACE:=/workspace}"
if [ -d "$WORKSPACE" ]; then
  export WORKSPACE
  export HF_HOME="$WORKSPACE/cache/huggingface"      # Hugging Face login and model cache: survive a pod restart
  export PIP_CACHE_DIR="$WORKSPACE/cache/pip"
  export UV_CACHE_DIR="$WORKSPACE/cache/uv"
  export UV_PYTHON_INSTALL_DIR="$WORKSPACE/uv/python"
  export TMPDIR="$WORKSPACE/tmp"
  export VENV="$WORKSPACE/venv"
  mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$TMPDIR" "$WORKSPACE/bin"
  export PATH="$VENV/bin:$WORKSPACE/bin:$PATH"       # our Python 3.10 first. Never the image's Python or PyTorch
  : "${HF_REPO:=TKJM552/mlp-kg-m4-checkpoints}"
  export HF_REPO
fi
