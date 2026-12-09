# InfiniteTalk GPU worker image: ComfyUI + 4 custom nodes + SageAttention 2 built for Blackwell (sm_120).
# The 7 models (33 GB) are never baked in: scripts/setup-prod.sh pulls them from Hugging Face at boot.

FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel AS build
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY scripts/setup-prod.sh /tmp/setup-prod.sh
RUN IT_ENV_ONLY=1 bash /tmp/setup-prod.sh \
 && /workspace/venv/bin/python -c "import sageattention, hf_xet; print('build imports ok')"

FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
LABEL org.opencontainers.image.source=https://github.com/antoine78910/infinitetalk \
      org.opencontainers.image.description="ComfyUI InfiniteTalk worker for MassContent (models pulled at boot)"
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      git ffmpeg aria2 wget curl libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /workspace /workspace
# Fail the build rather than publish an image whose libraries do not load.
RUN /workspace/venv/bin/python -c "import cv2, hf_xet, sageattention; print('runtime imports ok, cv2', cv2.__version__)"
