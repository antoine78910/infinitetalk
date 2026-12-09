#!/usr/bin/env bash
# Idempotent setup of the InfiniteTalk worker: skips whatever is already in place.
#   IT_ENV_ONLY=1 (image build): ComfyUI, venv, the 4 custom nodes, SageAttention 2 (sm_120), huggingface_hub.
#   default (pod boot): checks that environment, pulls the 7 models, starts ComfyUI on 127.0.0.1:8188.
# Exit codes: 1 = environment or download failure, 3 = ComfyUI did not start.
set -euo pipefail

WS=/workspace
COMFY=$WS/ComfyUI
PY=$WS/venv/bin/python
LOGS=$WS/logs
PIDFILE=$WS/comfyui.pid
export PATH="$WS/venv/bin:$PATH"

COMFY_SHA=4ff9e8438fef74e5953a852e9ce22b738f0c837a  # ComfyUI v0.47.0
SAGE_SHA=eed55afe8c3213a2e32a7d6aec150fd79d6e49f5   # SageAttention 2.2.0; its setup.py honours TORCH_CUDA_ARCH_LIST
NODES="kijai/ComfyUI-WanVideoWrapper@a7439db30bed0c5b5fa437d77ae8a7bb220dfd00
kijai/ComfyUI-KJNodes@7e3db9e2f50d5ac05dfe1d317fdd8baaf10c6365
Kosinkadink/ComfyUI-VideoHelperSuite@775ae691ecbab6a6d09a2c186f95d130cf8a10d3
Fannovel16/ComfyUI-Frame-Interpolation@26545cc2dd95bc3d27f056016300673bdeee78f5"
STAMP="$COMFY_SHA $SAGE_SHA $NODES"

clone_at() {  # <owner/repo> <commit> <dir>: shallow checkout of exactly that commit
  [ "$(git -C "$3" rev-parse HEAD 2>/dev/null)" = "$2" ] && return 0
  rm -rf "$3"
  git init -q "$3"
  git -C "$3" fetch -q --depth 1 "https://github.com/$1" "$2"
  git -C "$3" checkout -q FETCH_HEAD
}

setup_env() {
  if [ "$(cat "$WS/.it-env" 2>/dev/null)" = "$STAMP" ]; then echo "environment already installed"; return 0; fi
  local spec dir
  local reqs=(-r "$COMFY/requirements.txt")
  clone_at comfyanonymous/ComfyUI "$COMFY_SHA" "$COMFY"
  while read -r spec; do
    dir=$COMFY/custom_nodes/$(basename "${spec%@*}")
    clone_at "${spec%@*}" "${spec#*@}" "$dir"
    # Frame-Interpolation ships a no-cupy list: RIFE does not need cupy.
    if [ -f "$dir/requirements-no-cupy.txt" ]; then reqs+=(-r "$dir/requirements-no-cupy.txt"); else reqs+=(-r "$dir/requirements.txt"); fi
  done <<< "$NODES"

  [ -x "$PY" ] || python3 -m venv --system-site-packages "$WS/venv"
  # The image's CUDA build of torch stays: nothing installed below may replace it.
  "$PY" -m pip list --format=freeze | grep -iE '^(torch|torchvision|torchaudio)==' > /tmp/torch-pins.txt
  local pip=("$PY" -m pip install -c /tmp/torch-pins.txt)

  if ! "$PY" -c "import sageattention" 2>/dev/null; then
    clone_at thu-ml/SageAttention "$SAGE_SHA" /tmp/SageAttention
    "${pip[@]}" "setuptools>=62,<75" "wheel>=0.38,<0.44" "packaging>=21,<24" ninja  # its pyproject build pins
    # Arch set by hand: the build host has no GPU to detect. EXT_PARALLEL=1 keeps nvcc within the runner's RAM.
    (cd /tmp/SageAttention && TORCH_CUDA_ARCH_LIST=12.0 EXT_PARALLEL=1 MAX_JOBS="${MAX_JOBS:-2}" \
      "${pip[@]}" --no-build-isolation .)
    rm -rf /tmp/SageAttention
  fi
  "$PY" -c "import glob, os, sageattention as s; assert glob.glob(os.path.dirname(s.__file__) + '/_qattn_sm89*.so'), 'SageAttention sm_120 kernels missing'"

  "${pip[@]}" "${reqs[@]}" "huggingface_hub[cli,hf_xet]>=0.32"
  "$PY" -c "import sageattention, hf_xet"
  printf '%s' "$STAMP" > "$WS/.it-env"
}

present() {  # <file> <floor bytes>: a .aria2 next to it means unfinished; the floor catches truncated files
  [ -f "$1" ] && [ ! -e "$1.aria2" ] && [ "$(stat -c %s "$1")" -ge "$2" ]
}

fetch() {  # <repo> <path in repo> <models subdir> <floor bytes>
  local dir=$COMFY/models/$3 name=${2##*/}
  local f=$dir/$name
  if present "$f" "$4"; then echo "model present: $3/$name"; return 0; fi
  mkdir -p "$dir"
  [ -e "$f.aria2" ] || rm -f "$f"  # without its control file a partial file cannot be resumed safely
  echo "downloading $1/$2"
  aria2c -x16 -s16 -c --file-allocation=none --console-log-level=warn --show-console-readout=false \
    --summary-interval=60 -d "$dir" -o "$name" "https://huggingface.co/$1/resolve/main/$2" || true
  if present "$f" "$4"; then return 0; fi
  echo "aria2c did not complete $name, falling back to huggingface_hub"
  rm -rf "$f" "$f.aria2" "$dir/.hf"
  "$PY" - "$1" "$2" "$dir/.hf" <<'EOF'
import os, sys
from huggingface_hub import hf_hub_download
repo, path, local_dir = sys.argv[1:]
hf_hub_download(repo, path, local_dir=local_dir, token=os.environ.get("HF_TOKEN") or None)
EOF
  mv "$dir/.hf/$2" "$f"
  rm -rf "$dir/.hf"
  present "$f" "$4" || { echo "download failed: $3/$name"; return 1; }
}

download_models() {  # 33 GB, never in the image
  fetch Kijai/WanVideo_comfy_fp8_scaled I2V/Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors diffusion_models 14000000000
  fetch Kijai/WanVideo_comfy_fp8_scaled InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors diffusion_models/InfiniteTalk 1000000000
  fetch Kijai/wav2vec2_safetensors wav2vec2-chinese-base_fp16.safetensors wav2vec2 100000000
  fetch Kijai/WanVideo_comfy umt5-xxl-enc-bf16.safetensors text_encoders 5000000000
  fetch Kijai/WanVideo_comfy Wan2_1_VAE_bf16.safetensors vae 100000000
  fetch Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/clip_vision/clip_vision_h.safetensors clip_vision 1000000000
  fetch Kijai/WanVideo_comfy Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors loras 100000000
}

comfy_up() { curl -fsS -o /dev/null --max-time 5 http://127.0.0.1:8188/system_stats 2>/dev/null; }

start_comfy() {  # bound to 127.0.0.1 only: never exposed outside the machine
  if ! comfy_up && ! kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; then
    echo "starting ComfyUI on 127.0.0.1:8188"
    (cd "$COMFY" && nohup "$PY" -u main.py --listen 127.0.0.1 --port 8188 >> "$LOGS/comfyui.log" 2>&1 & echo $! > "$PIDFILE")
  fi
  local waited=0
  until comfy_up; do
    if ! kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null || [ "$waited" -ge "${COMFY_START_TIMEOUT:-600}" ]; then
      echo "ComfyUI did not start; last lines of $LOGS/comfyui.log:"
      tail -n 30 "$LOGS/comfyui.log" || true
      exit 3
    fi
    sleep 2
    waited=$((waited + 2))
  done
  echo "ComfyUI is up on 127.0.0.1:8188"
}

mkdir -p "$LOGS"
setup_env
if [ "${IT_ENV_ONLY:-0}" = 1 ]; then echo "environment ready (IT_ENV_ONLY=1)"; exit 0; fi
download_models
start_comfy
