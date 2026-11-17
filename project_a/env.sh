# Sourced by every script. On the GPU box it points data, checkpoints, logs and caches at the persistent volume.
# On the Mac (no /workspace) it does nothing.
#
# The Python environment is the one exception: it lives on the pod's local disk (LOCAL_ENV, default /root/grok).
# RunPod's /workspace is a network disk: about 20 ms per small file, so an environment of ~60,000 files takes
# hours to build there. The local disk is wiped on a pod restart; box_setup.sh rebuilds the environment in a few
# minutes from the pip cache, which is kept on /workspace.
: "${WORKSPACE:=/workspace}"
if [ -d "$WORKSPACE" ]; then
  export WORKSPACE
  : "${LOCAL_ENV:=/root/grok}"
  export LOCAL_ENV
  export HF_HOME="$WORKSPACE/cache/huggingface"      # Hugging Face login and model cache: survive a pod restart
  export PIP_CACHE_DIR="$WORKSPACE/cache/pip"
  export UV_CACHE_DIR="$LOCAL_ENV/uv-cache"
  export UV_PYTHON_INSTALL_DIR="$LOCAL_ENV/python"
  export TMPDIR="$WORKSPACE/tmp"
  export VENV="$LOCAL_ENV/venv"
  mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$TMPDIR" "$LOCAL_ENV/bin"
  export PATH="$VENV/bin:$LOCAL_ENV/bin:$PATH"       # our Python 3.10 first. Never the image's Python or PyTorch
  : "${HF_REPO:=TKJM552/mlp-kg-m4-checkpoints}"
  export HF_REPO
fi
