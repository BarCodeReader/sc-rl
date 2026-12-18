#!/usr/bin/env bash
# One-click Phase 0 setup script for 8xH100 + 188 CPU + 1600GB RAM Linux node.
#
# Usage:
#   bash scripts/setup_cluster.sh                             # Full setup: SC2.4.10 + 2018-2019 maps + deps + tests
#   bash scripts/setup_cluster.sh --maps-only                 # Install/update ALL official 2018-2019 Blizzard maps only
#   bash scripts/setup_cluster.sh --add-sc2 "4.9.3 4.8.3"     # Install isolated SC2 builds at ${SC2PATH}_<ver>
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SC_RL_STORAGE="${SC_RL_STORAGE:-${ROOT_DIR}/data}"
SC2_ROOT="${SC2PATH:-${SC_RL_STORAGE}/sc2/StarCraftII}"
TMP_DIR="${SC2_TMP_DIR:-${SC_RL_STORAGE}/sc2/.setup_tmp}"
mkdir -p "${TMP_DIR}" "$(dirname "${SC2_ROOT}")"

MAPS_ONLY=0
EXTRA_SC2_VERSIONS=""

while [ $# -gt 0 ]; do
  case "$1" in
    --maps-only)
      MAPS_ONLY=1
      shift
      ;;
    --add-sc2)
      EXTRA_SC2_VERSIONS="${2:-}"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: bash scripts/setup_cluster.sh [--maps-only] [--add-sc2 \"4.9.3 4.8.3\"]"
      exit 1
      ;;
  esac
done

install_map_packs() {
  echo "=== Installing Official Blizzard Melee & 2017-2019 Ladder Map Packs -> ${SC2_ROOT}/Maps ==="
  mkdir -p "${SC2_ROOT}/Maps"
  local PACKS=(
    "Melee.zip"
    "Ladder2017Season1.zip"
    "Ladder2017Season2.zip"
    "Ladder2017Season3_Updated.zip"
    "Ladder2017Season4.zip"
    "Ladder2018Season1.zip"
    "Ladder2018Season2_Updated.zip"
    "Ladder2018Season3.zip"
    "Ladder2018Season4.zip"
    "Ladder2019Season1.zip"
    "Ladder2019Season2.zip"
    "Ladder2019Season3.zip"
  )
  for PACK in "${PACKS[@]}"; do
    local URL="http://blzdistsc2-a.akamaihd.net/MapPacks/${PACK}"
    local DEST="${TMP_DIR}/${PACK}"
    if [ ! -f "${DEST}" ]; then
      echo "  [map] Downloading ${PACK}..."
      wget -c -q --show-progress -O "${DEST}" "${URL}" || wget -c -O "${DEST}" "${URL}" || echo "Warning: failed to download ${PACK}"
    fi
    if [ -f "${DEST}" ]; then
      unzip -P iagreetotheeula -o -q "${DEST}" -d "${SC2_ROOT}/Maps/" || true
    fi
  done
  local MAP_COUNT
  MAP_COUNT=$( (find "${SC2_ROOT}/Maps" -iname "*.SC2Map" 2>/dev/null || true) | wc -l | tr -d ' ')
  echo "=== Installed ${MAP_COUNT} .SC2Map files under ${SC2_ROOT}/Maps ==="
}

install_sc2_version() {
  local VER="$1"
  local TARGET_DIR="$2"
  local ZIP_NAME="SC2.${VER}.zip"
  local URL="http://blzdistsc2-a.akamaihd.net/Linux/${ZIP_NAME}"
  local DEST="${TMP_DIR}/${ZIP_NAME}"
  local STAGE_DIR="${TMP_DIR}/stage_${VER}"

  if [ -d "${TARGET_DIR}/Versions" ]; then
    echo "=== SC2 ${VER} already installed at ${TARGET_DIR} ==="
    ls -1 "${TARGET_DIR}/Versions" || true
    return 0
  fi

  echo "=== Installing Blizzard Linux Headless SC2 ${VER} -> ${TARGET_DIR} ==="
  if [ ! -f "${DEST}" ]; then
    echo "Downloading ${URL} (~4 GB)..."
    wget -c -O "${DEST}" "${URL}"
  fi

  rm -rf "${STAGE_DIR}"
  mkdir -p "${STAGE_DIR}" "$(dirname "${TARGET_DIR}")"
  echo "Extracting ${ZIP_NAME} (isolated CASC data)..."
  unzip -P iagreetotheeula -q "${DEST}" -d "${STAGE_DIR}"
  local FOUND_VERSIONS
  FOUND_VERSIONS=$(find "${STAGE_DIR}" -maxdepth 4 -type d -name "Versions" -print -quit 2>/dev/null || true)
  if [ -n "${FOUND_VERSIONS}" ]; then
    rm -rf "${TARGET_DIR}"
    mv "$(dirname "${FOUND_VERSIONS}")" "${TARGET_DIR}"
  else
    rm -rf "${TARGET_DIR}"
    mv "${STAGE_DIR}" "${TARGET_DIR}"
  fi
  rm -rf "${STAGE_DIR}" "${DEST}"

  # Ensure SC2_x64 binaries have executable permissions (Blizzard 4.8-4.9 zips omit +x)
  chmod +x "${TARGET_DIR}"/Versions/Base*/SC2_x64 2>/dev/null || true

  # Share the unified Maps directory from primary SC2_ROOT
  if [ "${TARGET_DIR}" != "${SC2_ROOT}" ] && [ -d "${SC2_ROOT}/Maps" ]; then
    rm -rf "${TARGET_DIR}/Maps"
    ln -s "${SC2_ROOT}/Maps" "${TARGET_DIR}/Maps"
  fi

  echo "Installed SC2 ${VER} at ${TARGET_DIR}:"
  ls -1 "${TARGET_DIR}/Versions" || true
}

if [ "${MAPS_ONLY}" -eq 1 ]; then
  install_map_packs
  exit 0
fi

if [ -n "${EXTRA_SC2_VERSIONS}" ]; then
  local_maps=0
  if [ -d "${SC2_ROOT}/Maps" ]; then
    local_maps=$( (find "${SC2_ROOT}/Maps" -iname '*.SC2Map' 2>/dev/null || true) | wc -l | tr -d ' ')
  fi
  if [ "${local_maps}" -lt 20 ]; then
    install_map_packs
  fi
  for VER in ${EXTRA_SC2_VERSIONS}; do
    install_sc2_version "${VER}" "${SC2_ROOT}_${VER}"
  done
  echo "=== Multi-version SC2 installations ready ==="
  ls -d "${SC2_ROOT}" "${SC2_ROOT}"_* 2>/dev/null || true
  exit 0
fi

echo "=== [1/4] Checking Linux node hardware & /dev/shm ==="
nproc
free -h
df -h /dev/shm
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

echo "=== [2/4] Installing Blizzard Linux Headless SC2.4.10.0 ==="
install_sc2_version "4.10" "${SC2_ROOT}"

echo "=== [3/4] Installing Official Melee & 2018-2019 Ladder Map Packs ==="
install_map_packs

echo "=== [4/4] Installing Python RL/SC2 deps & Running Phase 0 Verification ==="
export SC2PATH="${SC2_ROOT}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

pip install -q -r requirements.txt pysc2 s2clientprotocol mpyq || true
python scripts/check_env.py
python -m unittest discover -s tests -v
python scripts/bench_model_throughput.py

echo "=== Phase 0 Cluster Setup Complete! ==="
echo "Next: run 160-core SC2 scaling benchmark:"
echo "  python scripts/bench_sc2_workers.py --backend pysc2 --workers 16,32,64,128,160 --steps 200"
