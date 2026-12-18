#!/usr/bin/env bash
# Unified launcher for Lumios / Merlin 8xH100 + 188 CPU + 1600GB RAM training jobs.
#
# Usage:
#   export LARK_WEBHOOK_URL="https://open.feishu.cn/open-apis/bot/v2/hook/xxxx"
#   export LARK_WEBHOOK_SECRET="optional_secret"
#
#   bash scripts/launch_8xh100.sh smoke                     # 2-min end-to-end GPU + Lark verification
#   bash scripts/launch_8xh100.sh data                      # All-in-one: maps + SC2 builds + download + decode + backup
#   bash scripts/launch_8xh100.sh download                  # Download 2019 pro replay packs + manifest only
#   bash scripts/launch_8xh100.sh inspect                   # Fast MPQ audit vs installed SC2 builds & maps
#   bash scripts/launch_8xh100.sh prepare                   # Parallel SC2 decode -> /dev/shm shards
#   bash scripts/launch_8xh100.sh sl [run_id]               # 8xH100 DDP All-Race SL training
#   bash scripts/launch_8xh100.sh rl [run_id] [sl_ckpt]     # Phase 2 PFSP League RL training
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

MODE="${1:-smoke}"
RUN_ID="${2:-sc_rl_${MODE}_$(date +%Y%m%d_%H%M)}"
SL_CKPT="${3:-checkpoints/sl/best.pt}"

export SC_RL_STORAGE="${SC_RL_STORAGE:-${ROOT_DIR}/data}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}"
export SC2PATH="${SC2PATH:-${SC_RL_STORAGE}/sc2/StarCraftII}"

NGPUS="${NGPUS:-$(nvidia-smi --list-gpus 2>/dev/null | wc -l | tr -d ' ')}"
NGPUS="${NGPUS:-1}"
if [ "${NGPUS}" -lt 1 ]; then NGPUS=1; fi

SHARD_DIR="${SHARD_DIR:-/dev/shm/sc_rl_shards}"
if [ ! -d "/dev/shm" ] || [ ! -w "/dev/shm" ]; then
  SHARD_DIR="${SC_RL_STORAGE}/shards"
fi

case "${MODE}" in
  smoke)
    echo "=== [smoke] Running 8xH100 + Lark End-to-End Smoke Test (NGPUS=${NGPUS}) ==="
    python scripts/check_env.py
    python scripts/download_replays.py --synthetic --synthetic-episodes 48 --manifest data/smoke_manifest.jsonl
    python scripts/prepare_dataset.py \
      --manifest data/smoke_manifest.jsonl \
      --out-dir data/smoke_shards \
      --arch base \
      --backend synthetic \
      --num-workers 8 \
      --episodes-per-shard 6 \
      --synthetic-steps 64
    torchrun --standalone --nproc_per_node="${NGPUS}" algos/sl_train.py \
      --config configs/base.yaml \
      --data-dir data/smoke_shards \
      --run-id "${RUN_ID}" \
      --batch-size 2 \
      --unroll-length 64 \
      --max-steps 20 \
      --log-interval 5 \
      --save-interval 20 \
      --lark-interval-sec 10
    ;;

  data)
    bash scripts/prepare_all_data.sh
    ;;

  download)
    echo "=== [download] Downloading Verified SC2ReSet Pro Tournament Replay Packs & Building Manifest ==="
    python scripts/download_replays.py \
      --source "${REPLAY_SOURCE:-sc2reset-hf}" \
      --years "${REPLAY_YEARS:-2019}" \
      --max-packs "${MAX_PACKS:-10}" \
      --out-dir "${RAW_REPLAY_DIR:-data/raw_replays}" \
      --manifest "${MANIFEST_PATH:-data/manifest.jsonl}" \
      --min-mmr "${MIN_MMR:-4200}"
    ;;

  inspect)
    echo "=== [inspect] Fast MPQ Audit of Replays vs Installed SC2 Versions & Maps ==="
    python scripts/prepare_dataset.py \
      --manifest "${MANIFEST_PATH:-data/manifest.jsonl}" \
      --out-dir "${SHARD_DIR}" \
      --config configs/base.yaml \
      --backend pysc2 \
      --inspect-only
    ;;

  prepare)
    echo "=== [prepare] Parallel SC2 Decode (map_data override) -> ${SHARD_DIR} ==="
    python scripts/prepare_dataset.py \
      --manifest "${MANIFEST_PATH:-data/manifest.jsonl}" \
      --out-dir "${SHARD_DIR}" \
      --config configs/base.yaml \
      --backend pysc2 \
      --num-workers "${DECODE_WORKERS:-160}" \
      --episodes-per-shard 32
    ;;

  sl)
    # On a fresh container where /dev/shm is empty, auto-restore decoded shards from persistent NAS backup
    if [ ! -f "${SHARD_DIR}/index.json" ]; then
      for CAND_BK in "${BACKUP_DIR:-}" "${SC_RL_STORAGE}/shards_backup_316" "${SC_RL_STORAGE}/shards_backup"; do
        if [ -n "${CAND_BK}" ] && [ -f "${CAND_BK}/index.json" ] && [ "${SHARD_DIR}" != "${CAND_BK}" ]; then
          echo "=== [sl] Auto-restoring decoded shards from NAS (${CAND_BK}) -> ${SHARD_DIR} ==="
          mkdir -p "${SHARD_DIR}"
          if command -v rsync >/dev/null 2>&1; then
            rsync -a --info=progress2 "${CAND_BK}/" "${SHARD_DIR}/"
          else
            cp -a "${CAND_BK}/." "${SHARD_DIR}/"
          fi
          break
        fi
      done
    fi
    echo "=== [sl] Launching ${NGPUS}xH100 DDP All-Race SL (${RUN_ID}) ==="
    torchrun --standalone --nproc_per_node="${NGPUS}" algos/sl_train.py \
      --config configs/base.yaml \
      --data-dir "${SHARD_DIR}" \
      --run-id "${RUN_ID}" \
      --mode "${TRAIN_MODE:-all-race}" \
      --strategy-tag "${STRATEGY_TAG:-pure-transformer-dual-moe-bc}" \
      --batch-size "${BATCH_SIZE:-16}" \
      --unroll-length "${UNROLL_LENGTH:-64}" \
      --max-steps "${MAX_STEPS:-50000}" \
      --lr "${LR:-4e-4}" \
      --num-workers "${DATALOADER_WORKERS:-6}" \
      --val-ratio "${VAL_RATIO:-0.1}" \
      --eval-interval "${EVAL_INTERVAL:-500}" \
      --early-stop-patience "${EARLY_STOP_PATIENCE:-6}" \
      --log-interval 50 \
      --save-interval 1000 \
      --lark-interval-sec 300 \
      --compile
    ;;

  rl)
    echo "=== [rl] Launching Phase 2 All-Race PFSP League (${RUN_ID}, sl_ckpt=${SL_CKPT}) ==="
    python algos/rl_league_train.py \
      --config configs/base.yaml \
      --sl-checkpoint "${SL_CKPT}" \
      --backend "${RL_BACKEND:-pysc2}" \
      --num-envs "${NUM_ENVS:-160}" \
      --unroll-length 64 \
      --max-updates "${MAX_UPDATES:-50000}" \
      --run-id "${RUN_ID}" \
      --mode "${TRAIN_MODE:-all-race-pfsp-league}" \
      --strategy-tag "${STRATEGY_TAG:-vtrace-upgo-kl-sl-dual-moe}" \
      --log-interval 10 \
      --snapshot-interval 500 \
      --lark-interval-sec 300
    ;;

  *)
    echo "Unknown mode: ${MODE}. Use one of: smoke | data | download | inspect | prepare | sl | rl"
    exit 1
    ;;
esac
