#!/usr/bin/env bash
# All-in-One Idempotent Data Pipeline for sc-rl (8xH100 + 188 CPU + 1600GB RAM).
#
# Presets (DATA_PRESET):
#   blizzard-3.16 (DEFAULT): Official Blizzard 3.16.1-Pack_1-fix.zip (2.6GB, ~60k ZERO-MOD ladder games)
#                            + SC2.3.16.1 + Ladder2017-2019 maps -> 10k-20k clean All-Race trajectories!
#   mixed                  : Combines Blizzard 3.16.1 Pack 1 + 2019 pro tournament SC2ReSet packs.
#   sc2reset-2019          : 2019 pro tournament SC2ReSet packs only (SC2 4.8.2-4.10).
#
# Usage:
#   bash scripts/prepare_all_data.sh                                    # Default: Blizzard 3.16 Pack 1 (8000 games -> ~16k trajs)
#   MAX_REPLAYS=15000 DECODE_WORKERS=128 bash scripts/prepare_all_data.sh
#   DATA_PRESET=mixed FORCE_REDECODE=1 bash scripts/prepare_all_data.sh # Mix 3.16 Pack 1 + 2019 Pro replays
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Unified persistent storage root (defaults to repo's data/ on ByteNAS; override via SC_RL_STORAGE=/mnt/bn/.../sc_rl_store)
export SC_RL_STORAGE="${SC_RL_STORAGE:-${ROOT_DIR}/data}"
export SC2PATH="${SC2PATH:-${SC_RL_STORAGE}/sc2/StarCraftII}"
export SC2_TMP_DIR="${SC2_TMP_DIR:-${SC_RL_STORAGE}/sc2/.setup_tmp}"
mkdir -p "${SC_RL_STORAGE}/sc2"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}"

DATA_PRESET="${DATA_PRESET:-blizzard-3.16}"
case "${DATA_PRESET}" in
  blizzard-3.16)
    SC2_VERSIONS="${SC2_VERSIONS:-3.16.1 4.10}"
    REPLAY_SOURCE="${REPLAY_SOURCE:-blizzard-3.16-pack1}"
    MAX_REPLAYS="${MAX_REPLAYS:-8000}"
    BACKUP_DIR="${BACKUP_DIR:-${SC_RL_STORAGE}/shards_backup_316}"
    ;;
  blizzard-3.16-pack2)
    SC2_VERSIONS="${SC2_VERSIONS:-3.16.1 4.10}"
    REPLAY_SOURCE="${REPLAY_SOURCE:-blizzard-3.16-pack2}"
    MAX_REPLAYS="${MAX_REPLAYS:-20000}"
    BACKUP_DIR="${BACKUP_DIR:-${SC_RL_STORAGE}/shards_backup_316_p2}"
    ;;
  mixed)
    SC2_VERSIONS="${SC2_VERSIONS:-3.16.1 4.8.2 4.8.3 4.8.6 4.9.2 4.9.3 4.10}"
    REPLAY_SOURCE="${REPLAY_SOURCE:-blizzard-3.16-pack1}"
    MAX_REPLAYS="${MAX_REPLAYS:-10000}"
    BACKUP_DIR="${BACKUP_DIR:-${SC_RL_STORAGE}/shards_backup_mixed}"
    ;;
  sc2reset-2019)
    SC2_VERSIONS="${SC2_VERSIONS:-4.8.2 4.8.3 4.8.6 4.9.2 4.9.3 4.10}"
    REPLAY_SOURCE="${REPLAY_SOURCE:-sc2reset-hf}"
    MAX_REPLAYS="${MAX_REPLAYS:-0}"
    BACKUP_DIR="${BACKUP_DIR:-${SC_RL_STORAGE}/shards_backup}"
    ;;
  *)
    echo "Unknown DATA_PRESET=${DATA_PRESET}. Use: blizzard-3.16 | blizzard-3.16-pack2 | mixed | sc2reset-2019"
    exit 1
    ;;
esac

REPLAY_YEARS="${REPLAY_YEARS:-2019}"
MAX_PACKS="${MAX_PACKS:-10}"
RAW_REPLAY_DIR="${RAW_REPLAY_DIR:-${SC_RL_STORAGE}/raw_replays}"
MANIFEST_PATH="${MANIFEST_PATH:-${SC_RL_STORAGE}/manifest_${DATA_PRESET}.jsonl}"
MIN_MMR="${MIN_MMR:-4200}"
DECODE_WORKERS="${DECODE_WORKERS:-128}"
EPISODES_PER_SHARD="${EPISODES_PER_SHARD:-48}"
FORCE_REDECODE="${FORCE_REDECODE:-0}"
SKIP_BACKUP="${SKIP_BACKUP:-0}"

echo "=== [storage] Persistent Root: SC_RL_STORAGE=${SC_RL_STORAGE} | SC2PATH=${SC2PATH} ==="

SHARD_DIR="${SHARD_DIR:-/dev/shm/sc_rl_shards}"
if [ ! -d "/dev/shm" ] || [ ! -w "/dev/shm" ]; then
  SHARD_DIR="${SC_RL_STORAGE}/shards"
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
    rsync -a --delete --info=progress2 "${BACKUP_DIR}/" "${SHARD_DIR}/"
  else
    rm -rf "${SHARD_DIR:?}/"*
    cp -a "${BACKUP_DIR}/." "${SHARD_DIR}/"
  fi
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(f'[ready] shards={d[\"num_shards\"]} episodes={d[\"total_episodes\"]} steps={d[\"total_steps\"]} size={d[\"total_size_mb\"]}MB races={d[\"race_totals\"]}')" "${SHARD_DIR}/index.json"
  echo "Tip: set FORCE_REDECODE=1 to re-decode from raw replays."
  exit 0
fi

echo "=== [1/5] Checking Python dependencies (pysc2 / s2clientprotocol / mpyq / lz4) ==="
python3 -c "import pysc2, s2clientprotocol, mpyq, lz4" 2>/dev/null || \
  pip install -q pysc2 s2clientprotocol mpyq lz4

echo "=== [2/5] Ensuring Blizzard 2017-2019 Official Ladder Map Packs (${SC2PATH}/Maps) ==="
MAP_COUNT=0
if [ -d "${SC2PATH}/Maps" ]; then
  MAP_COUNT=$( (find "${SC2PATH}/Maps" -iname "*.SC2Map" 2>/dev/null || true) | wc -l | tr -d ' ')
fi
if [ "${MAP_COUNT}" -lt 95 ]; then
  bash scripts/setup_cluster.sh --maps-only
else
  echo "Maps already installed (${MAP_COUNT} .SC2Map files)."
fi

echo "=== [3/5] Ensuring Isolated Multi-Version Linux SC2 Binaries (${SC2_VERSIONS}) ==="
SC2_PARENT="$(dirname "${SC2PATH}")"
_ver_to_base() {
  case "$1" in
    3.16.1) echo "Base55958" ;;
    3.17) echo "Base56787" ;;
    4.0.2) echo "Base59587" ;;
    4.7.1) echo "Base70154" ;;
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
  FOUND_BIN=""
  if [ -n "${BASE}" ] && [ -d "${SC2_PARENT}" ]; then
    FOUND_BIN=$(find "${SC2_PARENT}" -maxdepth 5 -path "*/Versions/${BASE}/SC2_x64" -print -quit 2>/dev/null || true)
  fi
  if [ -n "${FOUND_BIN}" ]; then
    echo "  [ok] SC2 ${VER} (${BASE}) already installed at ${FOUND_BIN}."
  else
    MISSING_VERS="${MISSING_VERS} ${VER}"
  fi
done

MISSING_VERS="$(echo "${MISSING_VERS}" | xargs || true)"
if [ -n "${MISSING_VERS}" ]; then
  echo "Installing missing SC2 version(s): ${MISSING_VERS}"
  bash scripts/setup_cluster.sh --add-sc2 "${MISSING_VERS}"
fi

# Always ensure executable permissions on all SC2_x64 binaries
find "${SC2_PARENT}" -maxdepth 5 -name "SC2_x64" -exec chmod +x {} + 2>/dev/null || true

echo "=== [4/5] Downloading Replays (preset=${DATA_PRESET}, source=${REPLAY_SOURCE}) & Auditing Manifest ==="
python3 scripts/download_replays.py \
  --source "${REPLAY_SOURCE}" \
  --years "${REPLAY_YEARS}" \
  --max-packs "${MAX_PACKS}" \
  --out-dir "${RAW_REPLAY_DIR}" \
  --manifest "${MANIFEST_PATH}" \
  --min-mmr "${MIN_MMR}" \
  --max-replays "${MAX_REPLAYS}"

python3 scripts/prepare_dataset.py \
  --manifest "${MANIFEST_PATH}" \
  --out-dir "${SHARD_DIR}" \
  --config configs/base.yaml \
  --backend pysc2 \
  --inspect-only

echo "=== [5/5] Parallel SC2 Decode (${DECODE_WORKERS} workers) -> ${SHARD_DIR} ==="
rm -rf "${SHARD_DIR:?}/"*.bin "${SHARD_DIR}/index.json" 2>/dev/null || true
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
    rsync -a --delete "${SHARD_DIR}/" "${BACKUP_DIR}/"
  else
    rm -rf "${BACKUP_DIR:?}/"*
    cp -a "${SHARD_DIR}/." "${BACKUP_DIR}/"
  fi
  echo "Backup complete: ${BACKUP_DIR}"
fi

echo "=== All-in-One Data Preparation Complete (${DATA_PRESET})! ==="
echo "Next step: launch 8xH100 DDP All-Race SL (with 90/10 Val split & Early Stopping):"
echo "  BATCH_SIZE=16 MAX_STEPS=20000 bash scripts/launch_8xh100.sh sl sl_allrace_v3"
