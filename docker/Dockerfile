# Production 8xH100 + 188 CPU + 1600GB RAM container for sc-rl (SC-MoE-Former)
FROM nvcr.io/nvidia/pytorch:24.10-py3

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    SC2PATH=/opt/StarCraftII \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    wget unzip curl git xvfb libgl1 libglib2.0-0 htop tmux \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/sc-rl

COPY requirements.txt /workspace/sc-rl/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir pysc2>=4.0.0 burnysc2>=6.5.0 onnx>=1.16.0 onnxruntime>=1.18.0

COPY . /workspace/sc-rl

# Recommended run command on 8xH100 host (mount SC2.4.10 + large /dev/shm for 1.6TB RAM cache):
# docker run --gpus all --ipc=host --shm-size=800g \
#   -v /data/StarCraftII:/opt/StarCraftII \
#   -v /data/sc2_replays:/data/sc2_replays \
#   -it sc-rl:latest bash
CMD ["python", "scripts/check_env.py"]
