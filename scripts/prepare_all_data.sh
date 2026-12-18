#!/usr/bin/env bash
# All-in-One Idempotent Data Pipeline for sc-rl (8xH100 + 188 CPU + 1600GB RAM).
#
# Handles everything in one command (safe to re-run; skips anything already installed/cached):
#   1. Verify Python SC2/MPQ/LZ4 dependencies
#   2. Install all official Blizzard 2018-2019 Ladder & Melee .SC2Map packs
#   3. Install isolated multi-version Linux SC2 binaries (4.8.2/4.8.3/4.8.6/4.9.2/4.9.3/4.10) + chmod +x
#   4. Download 2019 pro tournament replays (Kaszanas/SC2ReSet) + build manifest + MPQ audit
#   5. Parallel decode -> /dev/shm/sc_rl_shards + persistent backup to data/shards_backup (ByteNAS)
#
# Usage:
#   bash scripts/prepare_all_data.sh                        # Full idempotent run (auto-restores backup if present)
#   DECODE_WORKERS=96 bash scripts/prepare_all_data.sh      # Custom decode parallelism
#   FORCE_REDECODE=1 bash scripts/prepare_all_data.sh       # Force re-decoding even if backup exists
#   SKIP_BACKUP=1 bash scripts/prepare_all_data.sh          # Skip copying /dev/shm shards to persistent disk
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

export SC2PATH="${SC2PATH:-/opt/StarCraftII}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}"

SC2_VERSIONS="${SC2_VERSIONS:-4.8.2 4.8.3 4.8.6 4.9.2 4.9.3 4.10}"
REPLAY_SOURCE="${REPLAY_SOURCE:-sc2reset-hf}"
REPLAY_YEARS="${REPLAY_YEARS:-2019}"
MAX_PACKS="${MAX_PACKS:-10}"
RAW_REPLAY_DIR="${RAW_REPLAY_DIR:-data/raw_replays}"
MANIFEST_PATH="${MANIFEST_PATH:-data/manifest.jsonl}"
MIN_MMR="${MIN_MMR:-4200}"
DECODE_WORKERS="${DECODE_WORKERS:-64}"
EPISODES_PER_SHARD="${EPISODES_PER_SHARD:-32}"
FORCE_REDECODE="${FORCE_REDECODE:-0}"
SKIP_BACKUP="${SKIP_BACKUP:-0}"
BACKUP_DIR="${BACKUP_DIR:-data/shards_backup}"

SHARD_DIR="${SHARD_DIR:-/dev/shm/sc_rl_shards}"
if [ ! -d "/dev/shm" ] || [ ! -w "/dev/shm" ]; then
  SHARD_DIR="data/shards"
fi

_index_has_episodes() {
  local idx="$1"
  [ -f "${idx}" ] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('total_episodes',0)>0 else 1)" "${idx}" 2>/dev/null
}

# Fast path: restore already-decoded shards from persistent ByteNAS backup into /dev/shm
if [ "${FORCE_REDECODE}" != "1" ] && [ "${SHARD_DIR}" != "${BACKUP_DIR}" ] && _index_has_episodes "${BACKUP_DIR}/index.json"; then
  echo "=== [fast-restore] Found decoded shards in ${BACKUP_DIR}; syncing -> ${SHARD_DIR} ==="
  mkdir -p "${SHARD_DIR}"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --info=progress2 "${BACKUP_DIR}/" "${SHARD_DIR}/"
  else
    cp -a "${BACKUP_DIR}/." "${SHARD_DIR}/"
  fi
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f'[ready] shards={d[\"num_shards\"]} episodes={d[\"total_episodes\"]} steps={d[\"total_steps\"]} size={d[\"total_size_mb\"]}MB races={d[\"race_totals\"]}')" "${SHARD_DIR}/index.json"
  echo "Tip: set FORCE_REDECODE=1 to re-decode from raw replays."
  exit 0
fi

echo "=== [1/5] Checking Python dependencies (pysc2 / s2clientprotocol / mpyq / lz4) ==="
python3 -c "import pysc2, s2clientprotocol, mpyq, lz4" 2>/dev/null || \
  pip install -q pysc2 s2clientprotocol mpyq lz4

echo "=== [2/5] Ensuring Blizzard 2018-2019 Official Ladder Map Packs (${SC2PATH}/Maps) ==="
MAP_COUNT=$(find "${SC2PATH}/Maps" -iname "*.SC2Map" 2>/dev/null | wc -l | tr -d ' ')
if [ "${MAP_COUNT}" -lt 60 ]; then
  bash scripts/setup_cluster.sh --maps-only
else
  echo "Maps already installed (${MAP_COUNT} .SC2Map files)."
fi

echo "=== [3/5] Ensuring Isolated Multi-Version Linux SC2 Binaries (${SC2_VERSIONS}) ==="
SC2_PARENT="$(dirname "${SC2PATH}")"
_ver_to_base() {
  case "$1" in
    4.8.2) echo "Base71663" ;;
    4.8.3) echo "Base72282" ;;
    4.8.4) echo "Base73286" ;;
    4.8.6) echo "Base73620" ;;
    4.9.0) echo "Base74071" ;;
    4.9.1) echo "Base74456" ;;
    4.9.2) echo "Base74741" ;;
    4.9.3) echo "Base75025" ;;
    4.10|4.10.0) echo "Base75689" ;;
    *) echo "" ;;
  esac
}

MISSING_VERS=""
for VER in ${SC2_VERSIONS}; do
  BASE="$(_ver_to_base "${VER}")"
  if [ -n "${BASE}" ] && [ -n "$(find "${SC2_PARENT}" -maxdepth 5 -path "*/Versions/${BASE}/SC2_x64" 2>/dev/null | head -n 1)" ]; then
    echo "  [ok] SC2 ${VER} (${BASE}) already installed."
  else
    MISSING_VERS="${MISSING_VERS} ${VER}"
  fi
done

MISSING_VERS="$(echo "${MISSING_VERS}" | xargs || true)"
if [ -n "${MISSING_VERS}" ]; then
  echo "Installing missing SC2 version(s): ${MISSING_VERS}"
  bash scripts/setup_cluster.sh --add-sc2 "${MISSING_VERS}"
fi

# Always ensure executable permissions on all SC2_x64 binaries (Blizzard 4.8-4.9 zips omit +x)
find "${SC2_PARENT}" -maxdepth 5 -name "SC2_x64" -exec chmod +x {} + 2>/dev/null || true

echo "=== [4/5] Downloading 2019 Pro Replays & Auditing Manifest ==="
python3 scripts/download_replays.py \
  --source "${REPLAY_SOURCE}" \
  --years "${REPLAY_YEARS}" \
  --max-packs "${MAX_PACKS}" \
  --out-dir "${RAW_REPLAY_DIR}" \
  --manifest "${MANIFEST_PATH}" \
  --min-mmr "${MIN_MMR}"

python3 scripts/prepare_dataset.py \
  --manifest "${MANIFEST_PATH}" \
  --out-dir "${SHARD_DIR}" \
  --config configs/base.yaml \
  --backend pysc2 \
  --inspect-only

echo "=== [5/5] Parallel SC2 Decode (${DECODE_WORKERS} workers) -> ${SHARD_DIR} ==="
python3 scripts/prepare_dataset.py \
  --manifest "${MANIFEST_PATH}" \
  --out-dir "${SHARD_DIR}" \
  --config configs/base.yaml \
  --backend pysc2 \
  --num-workers "${DECODE_WORKERS}" \
  --episodes-per-shard "${EPISODES_PER_SHARD}"

if [ "${SKIP_BACKUP}" != "1" ] && [ "${SHARD_DIR}" != "${BACKUP_DIR}" ] && _index_has_episodes "${SHARD_DIR}/index.json"; then
  echo "=== [backup] Persisting decoded shards ${SHARD_DIR} -> ${BACKUP_DIR} ==="
  mkdir -p "${BACKUP_DIR}"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a "${SHARD_DIR}/" "${BACKUP_DIR}/"
  else
    cp -a "${SHARD_DIR}/." "${BACKUP_DIR}/"
  fi
  echo "Backup complete: ${BACKUP_DIR}"
fi

echo "=== All-in-One Data Preparation Complete! ==="
echo "Next step: launch 8xH100 DDP All-Race SL:"
echo "  BATCH_SIZE=16 MAX_STEPS=20000 bash scripts/launch_8xh100.sh sl sl_allrace_v1"
