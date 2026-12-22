#!/usr/bin/env bash
# ==============================================================================
# sc-rl Unified Launcher (8xH100 + 188 CPU + 1600GB RAM + Persistent ByteNAS)
# ==============================================================================
# Optional persistent config (survives container restarts on ByteNAS):
#   Create `.env.local` in repo root (gitignored):
#     export SC_RL_STORAGE="/mnt/bn/bytenas-yunyike/sc-rl-main/data"
#     export LARK_WEBHOOK_URL="https://open.larkoffice.com/open-apis/bot/v2/hook/xxxx"
#
# Commands:
#   bash scripts/launch_8xh100.sh tmux auto [run_id]   # ★ Recommended: run data -> SL unattended in tmux
#   bash scripts/launch_8xh100.sh auto [run_id]        # Run data prep (or NAS fast-restore) -> Phase 1 SL
#   bash scripts/launch_8xh100.sh data                 # Prepare / restore dataset on persistent NAS + /dev/shm
#   bash scripts/launch_8xh100.sh sl [run_id]          # Phase 1: 8xH100 DDP All-Race SL (full run, Val-best best.pt)
#   bash scripts/launch_8xh100.sh rl [run_id] [ckpt]   # Phase 2: All-Race PFSP League RL (from SL best.pt)
#   bash scripts/launch_8xh100.sh smoke                # 2-min 8xH100 + Lark end-to-end smoke check
#   bash scripts/launch_8xh100.sh status               # Check shards, processes, GPU usage & latest run
#   bash scripts/launch_8xh100.sh stop                 # Cleanly stop running decode / train / SC2 processes
#   bash scripts/launch_8xh100.sh report               # Rebuild web/report_data.js from results/
#   bash scripts/launch_8xh100.sh progress [sec]       # Live progress bar & ETA for unzip / decode / train
#   bash scripts/launch_8xh100.sh dataset              # Inspect current dataset composition, SC2 versions & sync HTML
#   bash scripts/launch_8xh100.sh inspect              # Fast MPQ audit of replays vs installed SC2 builds
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Auto-load optional persistent local env (LARK_WEBHOOK_URL, SC_RL_STORAGE, etc.)
if [ -f "${ROOT_DIR}/.env.local" ]; then
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.env.local"
fi

MODE="${1:-help}"
RUN_ID="${2:-sc_rl_${MODE}_$(date +%Y%m%d_%H%M)}"
SL_CKPT="${3:-}"

export SC_RL_STORAGE="${SC_RL_STORAGE:-${ROOT_DIR}/data}"
export SC2PATH="${SC2PATH:-${SC_RL_STORAGE}/sc2/StarCraftII}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}"

NGPUS="${NGPUS:-$( (nvidia-smi --list-gpus 2>/dev/null || true) | wc -l | tr -d ' ')}"
NGPUS="${NGPUS:-1}"
if [ "${NGPUS}" -lt 1 ]; then NGPUS=1; fi

SHARD_DIR="${SHARD_DIR:-/dev/shm/sc_rl_shards}"
if [ ! -d "/dev/shm" ] || [ ! -w "/dev/shm" ]; then
  SHARD_DIR="${SC_RL_STORAGE}/shards"
fi

_restore_shards_if_needed() {
  if [ -f "${SHARD_DIR}/index.json" ]; then
    return 0
  fi
  for CAND_BK in "${BACKUP_DIR:-}" "${SC_RL_STORAGE}/shards_backup_316_12k" "${SC_RL_STORAGE}/shards_backup_316" "${SC_RL_STORAGE}/shards_backup"; do
    if [ -n "${CAND_BK}" ] && [ -f "${CAND_BK}/index.json" ] && [ "${SHARD_DIR}" != "${CAND_BK}" ]; then
      echo "=== [fast-restore] Syncing decoded shards from NAS (${CAND_BK}) -> ${SHARD_DIR} ==="
      mkdir -p "${SHARD_DIR}"
      if command -v rsync >/dev/null 2>&1; then
        rsync -a --info=progress2 "${CAND_BK}/" "${SHARD_DIR}/"
      else
        cp -a "${CAND_BK}/." "${SHARD_DIR}/"
      fi
      return 0
    fi
  done
}

_print_help() {
  cat <<'EOF'
sc-rl Unified 8xH100 Launcher
=============================
Persistent Root : SC_RL_STORAGE (default: <repo>/data on ByteNAS)
Optional Config : .env.local (auto-loaded; put LARK_WEBHOOK_URL / SC_RL_STORAGE here once)

Usage:
  bash scripts/launch_8xh100.sh tmux auto [run_id]    ★ Unattended data -> Phase 1 SL in tmux session "scrl"
  bash scripts/launch_8xh100.sh auto [run_id]         Run data prep (or NAS fast-restore) -> Phase 1 SL
  bash scripts/launch_8xh100.sh data                  Prepare / decode / restore shards (NAS persistent)
  bash scripts/launch_8xh100.sh sl [run_id]           Phase 1: 8xH100 DDP All-Race SL (full run, Val-best best.pt)
  bash scripts/launch_8xh100.sh rl [run_id] [ckpt]    Phase 2: PFSP League RL (warmstart from SL best.pt)
  bash scripts/launch_8xh100.sh smoke                 2-min 8xH100 + Lark end-to-end smoke check
  bash scripts/launch_8xh100.sh status                Inspect shards, GPUs, running jobs & latest run
  bash scripts/launch_8xh100.sh stop                  Cleanly stop decode / train / SC2 worker processes
  bash scripts/launch_8xh100.sh progress [sec]        Live progress bar & ETA (optional refresh interval in sec)
  bash scripts/launch_8xh100.sh blindtest [args...]   Zero-leakage same-exam blind test (v3 vs v4 on unseen games)
  bash scripts/launch_8xh100.sh dataset               Inspect dataset versions, composition & export to HTML
  bash scripts/launch_8xh100.sh report                Refresh web/report_data.js from results/

Common overrides:
  MAX_REPLAYS=3000 DECODE_WORKERS=128 EPISODES_PER_SHARD=16 FORCE_REDECODE=1
  BATCH_SIZE=16 MAX_STEPS=30000 EVAL_INTERVAL=500 EARLY_STOP_PATIENCE=0
EOF
}

case "${MODE}" in
  help|-h|--help)
    _print_help
    ;;

  tmux)
    SUB_MODE="${2:-auto}"
    SUB_RUN_ID="${3:-sl_allrace_v3_blizz316}"
    SUB_EXTRA="${4:-}"
    SESSION="${TMUX_SESSION:-scrl}"
    if ! command -v tmux >/dev/null 2>&1; then
      echo "Error: tmux is not installed. Run directly: bash scripts/launch_8xh100.sh ${SUB_MODE} ${SUB_RUN_ID}" >&2
      exit 1
    fi
    mkdir -p "${ROOT_DIR}/results"
    LOG_FILE="${ROOT_DIR}/results/tmux_${SUB_MODE}_${SUB_RUN_ID}.log"
    if tmux has-session -t "${SESSION}" 2>/dev/null; then
      echo "tmux session '${SESSION}' already exists! Attach with: tmux attach -t ${SESSION}"
      echo "Or stop it first: bash scripts/launch_8xh100.sh stop && tmux kill-session -t ${SESSION}"
      exit 1
    fi
    CMD="cd '${ROOT_DIR}' && bash scripts/launch_8xh100.sh '${SUB_MODE}' '${SUB_RUN_ID}' '${SUB_EXTRA}' 2>&1 | tee -a '${LOG_FILE}'"
    tmux new-session -d -s "${SESSION}" "${CMD}"
    echo "=== [tmux] Launched '${SUB_MODE}' (${SUB_RUN_ID}) in background tmux session '${SESSION}' ==="
    echo "  Attach live : tmux attach -t ${SESSION}   (detach: Ctrl+B then D)"
    echo "  Tail log    : tail -f ${LOG_FILE}"
    echo "  Quick status: bash scripts/launch_8xh100.sh status"
    ;;

  status)
    echo "=== sc-rl Node Status ==="
    echo "Storage Root : ${SC_RL_STORAGE}"
    echo "SC2PATH      : ${SC2PATH}"
    echo "Shard Dir    : ${SHARD_DIR}"
    echo "Lark Webhook : ${LARK_WEBHOOK_URL:+configured}${LARK_WEBHOOK_URL:-NOT SET (put in .env.local)}"
    echo ""
    echo "--- /dev/shm Shards ---"
    SHARD_CNT=$( (find "${SHARD_DIR}" -maxdepth 1 -name "shard_*.bin" 2>/dev/null || true) | wc -l | tr -d ' ')
    echo "Shards: ${SHARD_CNT} | Size: $(du -sh "${SHARD_DIR}" 2>/dev/null | awk '{print $1}' || echo 0)"
    if [ -f "${SHARD_DIR}/index.json" ]; then
      python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(f"Index: episodes={d.get(\"total_episodes\")} steps={d.get(\"total_steps\")} size={d.get(\"total_size_mb\")}MB races={d.get(\"race_totals\")}")' "${SHARD_DIR}/index.json" 2>/dev/null || true
    fi
    echo ""
    echo "--- Active Processes ---"
    echo "SC2_x64 workers  : $(pgrep -fc SC2_x64 2>/dev/null || echo 0)"
    echo "prepare_dataset  : $(pgrep -fc prepare_dataset.py 2>/dev/null || echo 0)"
    echo "sl_train / rl    : $(pgrep -fc 'algos/(sl_train|rl_league_train)\.py' 2>/dev/null || echo 0)"
    tmux ls 2>/dev/null || echo "tmux sessions    : none"
    echo ""
    echo "--- GPUs ---"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "No NVIDIA GPU detected"
    ;;

  stop)
    echo "=== [stop] Stopping sc-rl decode / train / SC2 processes ==="
    pkill -f "prepare_all_data.sh|prepare_dataset.py|algos/sl_train.py|algos/rl_league_train.py|SC2_x64" 2>/dev/null || true
    sleep 2
    # Force-kill any orphaned headless SC2_x64 (Linux renames comm to Main_Thread)
    pkill -9 -f "SC2_x64" 2>/dev/null || true
    sleep 1
    echo "Remaining processes: $(pgrep -fc 'prepare_dataset.py|sl_train.py|rl_league_train.py|SC2_x64' 2>/dev/null || echo 0)"
    ;;

  auto)
    echo "=== [auto] Step 1/2: Persistent NAS Data Prep / Fast Restore ==="
    bash scripts/prepare_all_data.sh
    echo "=== [auto] Step 2/2: Launching Phase 1 8xH100 DDP SL (${RUN_ID}) ==="
    bash scripts/launch_8xh100.sh sl "${RUN_ID}"
    ;;

  smoke)
    echo "=== [smoke] Running ${NGPUS}xH100 + Lark End-to-End Smoke Test ==="
    python3 scripts/check_env.py
    python3 scripts/download_replays.py --synthetic --synthetic-episodes 48 --manifest "${SC_RL_STORAGE}/smoke_manifest.jsonl"
    python3 scripts/prepare_dataset.py \
      --manifest "${SC_RL_STORAGE}/smoke_manifest.jsonl" \
      --out-dir "${SC_RL_STORAGE}/smoke_shards" \
      --arch base \
      --backend synthetic \
      --num-workers 8 \
      --episodes-per-shard 6 \
      --synthetic-steps 64
    torchrun --standalone --nproc_per_node="${NGPUS}" algos/sl_train.py \
      --config configs/base.yaml \
      --data-dir "${SC_RL_STORAGE}/smoke_shards" \
      --run-id "${RUN_ID}" \
      --checkpoints-dir "checkpoints/smoke/${RUN_ID}" \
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
    echo "=== [download] Downloading Replay Packs (${REPLAY_SOURCE:-blizzard-3.16-pack1}) & Building Manifest ==="
    python3 scripts/download_replays.py \
      --source "${REPLAY_SOURCE:-blizzard-3.16-pack1}" \
      --years "${REPLAY_YEARS:-2019}" \
      --max-packs "${MAX_PACKS:-10}" \
      --out-dir "${RAW_REPLAY_DIR:-${SC_RL_STORAGE}/raw_replays}" \
      --manifest "${MANIFEST_PATH:-${SC_RL_STORAGE}/manifest_blizzard-3.16.jsonl}" \
      --min-mmr "${MIN_MMR:-4200}" \
      --max-replays "${MAX_REPLAYS:-3000}"
    ;;

  inspect)
    echo "=== [inspect] Fast MPQ Audit of Replays vs Installed SC2 Versions & Maps ==="
    python3 scripts/prepare_dataset.py \
      --manifest "${MANIFEST_PATH:-${SC_RL_STORAGE}/manifest_blizzard-3.16.jsonl}" \
      --out-dir "${SHARD_DIR}" \
      --config configs/base.yaml \
      --backend pysc2 \
      --inspect-only
    ;;

  prepare)
    echo "=== [prepare] Parallel SC2 Decode (.s2ma CDN cache) -> ${SHARD_DIR} ==="
    python3 scripts/prepare_dataset.py \
      --manifest "${MANIFEST_PATH:-${SC_RL_STORAGE}/manifest_blizzard-3.16.jsonl}" \
      --out-dir "${SHARD_DIR}" \
      --config configs/base.yaml \
      --backend pysc2 \
      --num-workers "${DECODE_WORKERS:-128}" \
      --episodes-per-shard "${EPISODES_PER_SHARD:-16}"
    ;;

  sl)
    _restore_shards_if_needed
    SL_CKPT_DIR="${SL_CKPT_DIR:-checkpoints/sl/${RUN_ID}}"
    CAUSAL_ARGS=()
    if [ "${CAUSAL_ALIGN:-1}" = "1" ]; then
      CAUSAL_ARGS+=(--causal-align)
    fi
    if [ "${ZERO_IS_SELECTED:-1}" = "1" ]; then
      CAUSAL_ARGS+=(--zero-is-selected)
    fi
    echo "=== [sl] Launching ${NGPUS}xH100 DDP All-Race SL (${RUN_ID} -> ${SL_CKPT_DIR}) ==="
    echo "  Sim2Real Causal : CAUSAL_ALIGN=${CAUSAL_ALIGN:-1} ZERO_IS_SELECTED=${ZERO_IS_SELECTED:-1} LAST_ACTION_DROPOUT=${LAST_ACTION_DROPOUT:-0.5}"
    torchrun --standalone --nproc_per_node="${NGPUS}" algos/sl_train.py \
      --config configs/base.yaml \
      --data-dir "${SHARD_DIR}" \
      --run-id "${RUN_ID}" \
      --checkpoints-dir "${SL_CKPT_DIR}" \
      --mode "${TRAIN_MODE:-all-race}" \
      --strategy-tag "${STRATEGY_TAG:-pure-transformer-dual-moe-causal-bc}" \
      --batch-size "${BATCH_SIZE:-16}" \
      --unroll-length "${UNROLL_LENGTH:-64}" \
      --max-steps "${MAX_STEPS:-30000}" \
      --lr "${LR:-3e-4}" \
      --min-lr "${MIN_LR:-3e-5}" \
      --warmup-steps "${WARMUP_STEPS:-1000}" \
      --dropout "${DROPOUT:-0.1}" \
      --weight-decay "${WEIGHT_DECAY:-0.05}" \
      --last-action-dropout "${LAST_ACTION_DROPOUT:-0.5}" \
      --num-workers "${DATALOADER_WORKERS:-6}" \
      --val-ratio "${VAL_RATIO:-0.1}" \
      --eval-interval "${EVAL_INTERVAL:-500}" \
      --early-stop-patience "${EARLY_STOP_PATIENCE:-0}" \
      --log-interval 50 \
      --save-interval 1000 \
      --lark-interval-sec 300 \
      --compile \
      "${CAUSAL_ARGS[@]}"
    ;;

  rl)
    # Auto-select best causal SL checkpoint (v5_causal > v4_latest > v4_best > v3_best)
    if [ -z "${SL_CKPT}" ]; then
      for CAND in \
        "checkpoints/sl/sl_allrace_v5_causal/best.pt" \
        "checkpoints/sl/sl_allrace_v5_causal/latest.pt" \
        "checkpoints/sl/sl_allrace_v4_12k_reg/latest.pt" \
        "checkpoints/sl/sl_allrace_v4_12k_reg/best.pt" \
        "checkpoints/sl/sl_allrace_v3_blizz316/best.pt" \
        "checkpoints/sl/best.pt"; do
        if [ -f "${CAND}" ]; then
          SL_CKPT="${CAND}"
          break
        fi
      done
    fi
    if [ -z "${SL_ANCHOR_CKPT:-}" ]; then
      if [ -f "checkpoints/sl/sl_allrace_v5_causal/best.pt" ]; then
        SL_ANCHOR_CKPT="checkpoints/sl/sl_allrace_v5_causal/best.pt"
      elif [ -f "checkpoints/sl/sl_allrace_v4_12k_reg/best.pt" ]; then
        SL_ANCHOR_CKPT="checkpoints/sl/sl_allrace_v4_12k_reg/best.pt"
      else
        SL_ANCHOR_CKPT="${SL_CKPT}"
      fi
    fi

    # Ensure at least one Linux SC2 binary + official 1v1 ladder maps exist on persistent NAS
    SC2_PARENT="$(dirname "${SC2PATH}")"
    if [ "${RL_BACKEND:-pysc2}" = "pysc2" ]; then
      ANY_SC2="$(find "${SC2_PARENT}" -maxdepth 5 -path '*/Versions/Base*/SC2_x64' -print -quit 2>/dev/null || true)"
      if [ -z "${ANY_SC2}" ]; then
        echo "=== [rl] Installing SC2 4.10 on persistent NAS (${SC2_PARENT}) for live Self-Play ==="
        bash scripts/setup_cluster.sh --add-sc2 "4.10"
      fi
      MAP_CNT=$( (find "${SC2_PARENT}" -maxdepth 5 -iname '*.SC2Map' 2>/dev/null || true) | wc -l | tr -d ' ')
      if [ "${MAP_CNT}" -lt 3 ]; then
        echo "=== [rl] Installing official Blizzard 1v1 Melee/Ladder Maps -> ${SC2PATH}/Maps ==="
        bash scripts/setup_cluster.sh --maps-only
      fi
    fi

    RL_CKPT_DIR="${RL_CKPT_DIR:-checkpoints/rl/${RUN_ID}}"
    RESUME_ARGS=()
    if [ -n "${RL_RESUME:-}" ] && [ -f "${RL_RESUME}" ]; then
      RESUME_ARGS=(--resume "${RL_RESUME}")
    fi
    echo "=== [rl] Launching Phase 2 All-Race Real Self-Play & PFSP League (${RUN_ID}) ==="
    echo "  Actor Warmstart : ${SL_CKPT}"
    echo "  KL-to-SL Anchor : ${SL_ANCHOR_CKPT}"
    echo "  Checkpoints Dir : ${RL_CKPT_DIR}"
    echo "  Workers         : NUM_ENVS=${NUM_ENVS:-48} (BOT_ENVS=${BOT_ENVS:-12}, difficulty=${BOT_DIFFICULTY:-4})"
    python3 -u algos/rl_league_train.py \
      --config configs/base.yaml \
      --sl-checkpoint "${SL_CKPT}" \
      --sl-anchor-checkpoint "${SL_ANCHOR_CKPT}" \
      --checkpoints-dir "${RL_CKPT_DIR}" \
      --backend "${RL_BACKEND:-pysc2}" \
      --match-mode "${RL_MATCH_MODE:-selfplay}" \
      --num-envs "${NUM_ENVS:-48}" \
      --bot-envs "${BOT_ENVS:-12}" \
      --bot-difficulty "${BOT_DIFFICULTY:-4}" \
      --maps "${RL_MAPS:-Simple64,Catalyst,Acropolis,CyberForest}" \
      --max-episode-steps "${MAX_EP_STEPS:-1400}" \
      --shaping-coef "${SHAPING_COEF:-0.001}" \
      --unroll-length "${UNROLL_LENGTH:-64}" \
      --max-updates "${MAX_UPDATES:-20000}" \
      --lr "${LR:-2e-5}" \
      --critic-lr "${CRITIC_LR:-3e-4}" \
      --critic-warmup-updates "${CRITIC_WARMUP:-80}" \
      --actor-lr-warmup "${ACTOR_LR_WARMUP:-200}" \
      --kl-coef "${KL_COEF:-0.08}" \
      --router-warmup-freeze "${ROUTER_WARMUP_FREEZE:-300}" \
      --selfplay-sync-interval "${SELFPLAY_SYNC_INTERVAL:-25}" \
      --selfplay-latest-prob "${SELFPLAY_LATEST_PROB:-0.35}" \
      --run-id "${RUN_ID}" \
      --mode "${TRAIN_MODE:-all-race-pfsp-selfplay}" \
      --strategy-tag "${STRATEGY_TAG:-dual-ckpt-vtrace-upgo-kl-selfplay}" \
      --log-interval "${LOG_INTERVAL:-10}" \
      --snapshot-interval "${SNAPSHOT_INTERVAL:-250}" \
      --lark-interval-sec "${LARK_INTERVAL_SEC:-300}" \
      "${RESUME_ARGS[@]}"
    ;;

  progress)
    WATCH_SEC="${2:-0}"
    python3 scripts/watch_progress.py --watch "${WATCH_SEC}"
    ;;

  blindtest)
    shift || true
    echo "=== [blindtest] Running Zero-Leakage Same-Exam SL Blind Test (v3 vs v4) ==="
    python3 scripts/blind_test_sl.py \
      --skip-replays "${BLIND_SKIP_REPLAYS:-12000}" \
      --num-replays "${BLIND_NUM_REPLAYS:-600}" \
      --decode-workers "${DECODE_WORKERS:-128}" \
      --batch-size "${BLIND_BATCH_SIZE:-64}" \
      --max-batches "${BLIND_MAX_BATCHES:-0}" \
      "$@"
    ;;

  dataset)
    echo "=== [dataset] Inspecting Current Dataset Composition, SC2 Versions & Syncing HTML ==="
    python3 scripts/inspect_dataset.py --rebuild-report
    ;;

  report)
    python3 scripts/build_report.py
    ;;

  *)
    echo "Unknown mode: ${MODE}" >&2
    _print_help
    exit 1
    ;;
esac
