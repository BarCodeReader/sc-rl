#!/usr/bin/env bash
# One-click Phase 0 setup script for 8xH100 + 188 CPU + 1600GB RAM Linux node.
set -euo pipefail

SC2_ROOT="${SC2PATH:-/opt/StarCraftII}"
TMP_DIR="/tmp/sc2_setup"
mkdir -p "${TMP_DIR}"

echo "=== [1/4] Checking Linux node hardware & /dev/shm ==="
nproc
free -h
df -h /dev/shm
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

echo "=== [2/4] Installing Blizzard Linux Headless SC2.4.10.0 ==="
if [ ! -d "${SC2_ROOT}/Versions" ]; then
  SC2_ZIP="${TMP_DIR}/SC2.4.10.zip"
  if [ ! -f "${SC2_ZIP}" ]; then
    echo "Downloading SC2.4.10 (~4 GB)..."
    wget -c -O "${SC2_ZIP}" "http://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip"
  fi
  echo "Extracting SC2.4.10 to ${SC2_ROOT} (requires accepting Blizzard ML EULA)..."
  mkdir -p "$(dirname "${SC2_ROOT}")"
  unzip -P iagreetotheeula -q "${SC2_ZIP}" -d "$(dirname "${SC2_ROOT}")"
else
  echo "SC2 already present at ${SC2_ROOT}"
fi

echo "=== [3/4] Installing Official Melee & Ladder Map Packs ==="
mkdir -p "${SC2_ROOT}/Maps"
for PACK in "Melee.zip" "Ladder2019Season1.zip"; do
  URL="http://blzdistsc2-a.akamaihd.net/MapPacks/${PACK}"
  DEST="${TMP_DIR}/${PACK}"
  if [ ! -f "${DEST}" ]; then
    wget -c -O "${DEST}" "${URL}" || echo "Warning: failed to download ${PACK}, please verify mirror."
  fi
  if [ -f "${DEST}" ]; then
    unzip -P iagreetotheeula -o -q "${DEST}" -d "${SC2_ROOT}/Maps/" || true
  fi
done

echo "=== [4/4] Installing Python RL/SC2 deps & Running Phase 0 Verification ==="
export SC2PATH="${SC2_ROOT}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

pip install -q -r requirements.txt pysc2 s2clientprotocol || true
python scripts/check_env.py
python -m unittest discover -s tests -v
python scripts/bench_model_throughput.py

echo "=== Phase 0 Cluster Setup Complete! ==="
echo "Next: run 160-core SC2 scaling benchmark:"
echo "  python scripts/bench_sc2_workers.py --backend pysc2 --workers 16,32,64,128,160 --steps 200"
