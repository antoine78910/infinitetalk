#!/usr/bin/env bash
# Machine entrypoint. Start command (set by the MassContent server; the stock image has no git; rm first so a
# restarted container clones again):
#   bash -c "(command -v git >/dev/null || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends git ca-certificates)) && rm -rf /opt/infinitetalk && git clone --depth 1 https://github.com/antoine78910/infinitetalk /opt/infinitetalk && bash /opt/infinitetalk/scripts/boot.sh"
# The machine runs the public stock image pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel: this script installs the system
# tools, then setup-prod.sh builds ComfyUI, the nodes and SageAttention (nvcc comes with the devel image) before pulling
# the models. On the prebuilt image (Dockerfile) both steps find everything in place and skip.
# Serves /workspace/logs (and nothing else) on :8189, runs setup-prod.sh, then the worker loop.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LOGS=/workspace/logs
PY=/workspace/venv/bin/python
mkdir -p "$LOGS"
exec > >(tee -a "$LOGS/boot.log") 2>&1

# The system python: the venv does not exist yet while a fresh machine installs. Both need only the standard library.
nohup python3 -m http.server 8189 --directory "$LOGS" > /dev/null 2>&1 &
stop_machine() {
  echo "asking the server to stop this machine ($1)"
  python3 "$HERE/worker.py" --terminate "$1"
  exit 1
}

if ! command -v ffmpeg > /dev/null; then  # the system tools of the Dockerfile's runtime stage
  echo "installing the system tools"
  { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      git ffmpeg aria2 wget curl libgl1 libglib2.0-0 libsm6 libxext6 libxrender1; } || stop_machine error
fi

# A machine has at least 32 GB of RAM (sizing.ts in MassContent): 4 nvcc jobs fit, against 2 on the CI runner.
export MAX_JOBS=${MAX_JOBS:-4} PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
bash "$HERE/setup-prod.sh"
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "setup-prod.sh failed (exit $rc)"
  [ "$rc" -eq 3 ] && stop_machine comfyui-failed
  stop_machine error
fi
exec "$PY" -u "$HERE/worker.py"
