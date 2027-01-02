#!/usr/bin/env bash
# ==============================================================================
# sc-rl Unified Operations & Experiment Launcher (Single Source of Truth)
# ==============================================================================
# Launcher Version : v6.1 (2026-12-30)
# Tracking Ledger  : results/launch_history.jsonl (every sync/prepare/sl/arena/rl/record/stop logged!)
# Persistent Config: .env.local (gitignored, auto-loaded):
#     export SC_RL_STORAGE="/mnt/bn/bytenas-yunyike/sc-rl-main/data"
#     export LARK_WEBHOOK_URL="https://open.larkoffice.com/open-apis/bot/v2/hook/xxxx"
#
# Revision History (Launcher & Training Evolution):
#   v1.0 (Dec 13) : Initial 8xH100 DDP SL + mock RL launcher + Lark telemetry.
#   v2.0 (Dec 18) : Blizzard 3.16.1 zero-Mod pack + .s2ma CDN cache + 15x LZ4 chunk RAM.
#   v3.0 (Dec 20) : 90/10 held-out Val split + Val-best checkpoint + blindtest + dataset audit.
#   v4.0 (Dec 22) : Real Headless SC2 4.10 1v1 LAN Self-Play + Auto-Ascending AI Ladder +
#                   AlphaStar 3-phase Critic->Actor->Router warmup + disjoint LAN ports.
#   v5.0 (Dec 22) : Sim2Real Causal SL (1-frame obs[t]->act[t+1] + zero is_selected +
#                   last_action_dropout=0.5 + NO-OP arg gating), zero-loss RL speedup
#                   (fp16 IPC + dual-GPU concurrent inference + unpinned cores),
#                   unified `sync` / `record` / `watch-record` / `history` & targeted `stop`.
#   v5.1 (Dec 22) : Pure end-to-end ops hardening (zero heuristic crutches! SC2 ActionResult
#                   accept/build telemetry, atomic checkpoints + 500-step resume LR re-warmup,
#                   SL_RESUME=auto guard, eval_sl_live --race & mtime cache, pgrep double-zero fix).
#   v6.0 (Dec 24) : SC-MoE-Former v6 full stack (`prepare-v6` & `sl-v6` presets):
#                   Spatial Vision 2.0 (128x128 bitplane+u8 compact, 1-bpp terrain unpack,
#                   footprint/pylon-power/open-geyser, 8x8 Fine Skip), zero-pollution exact target
#                   gating, collision-free 640-action & 320-unit vocab, D1 canonical monotonic
#                   selected_units pointer, Hybrid 4-Head 2D RoPE + 2-Head NoPE (pure exact NLL).
#   v6.1 (Dec 30) : Standalone Offline Built-in AI Ladder Arena (`arena` mode, Easy/Hard/Elite d=2/5/7)
#                   with 18-worker parallel SC2 4.10 full games, strict 1:1:1 race balance,
#                   SC2 ActionResult rejection code diagnostics, and HTML Leaderboard export.
#   v7.0 (Dec 30) : SC-MoE-Former v7 unified Sim2Real + Pure End-to-End upgrade (`prepare-v7` & `sl-v7`):
#                   non-square minimap aspect-ratio crop, auto-polarity pathing_grid, Blizzard-native
#                   RequestQuery(abilities) dynamic action_type_mask (80B/step), <NO_UNIT/USE_POINT>
#                   target token, sel_summary/n_picked + GRU sel_hidden, 10x10 Fine Depthwise Conv,
#                   priority multi-command extraction, cross-version vocab (261<->3755), & streaming loader.
#   v8.0 (Jan 02) : SC-MoE-Former v8 Spatial Vision 3.0 + 13x13 Dilated Fine RF + Localized Entity Scatter +
#                   Border-Only Pos + K=64/E=384 + RetinaNet Prior & Legal Logit Z-Loss + Grad-Accum DDP +
#                   Gate 0 Dual-Engine Verifier (`gate0`, `prepare-v8`, `sl-v8`, perspective `--only-races`).
# ==============================================================================
set -euo pipefail

LAUNCHER_VERSION="v8.0-20270102"
REPO_SLUG="${SC_RL_REPO:-BarCodeReader/sc-rl}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Auto-load optional persistent local env (LARK_WEBHOOK_URL, SC_RL_STORAGE, etc.)
if [ -f "${ROOT_DIR}/.env.local" ]; then
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.env.local"
fi

MODE="${1:-help}"
RUN_ID="${2:-sc_rl_${MODE}_$(date +%Y%m%d_%H%M)}"
ARG3="${3:-}"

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

SYNC_FILES=(
  "configs/base.yaml"
  "configs/v6.yaml"
  "configs/v7.yaml"
  "configs/v8.yaml"
  "common/telemetry.py"
  "common/models/__init__.py"
  "common/models/config.py"
  "common/models/blocks.py"
  "common/models/embeddings.py"
  "common/models/moe.py"
  "common/models/action_heads.py"
  "common/models/sc_moe_former.py"
  "data/shard_dataset.py"
  "envs/protocol.py"
  "envs/sc2_vocab.py"
  "envs/raw_extractor.py"
  "envs/sc2_worker_pool.py"
  "algos/sl_train.py"
  "algos/rl_losses.py"
  "algos/rl_league_train.py"
  "scripts/launch_8xh100.sh"
  "scripts/download_replays.py"
  "scripts/prepare_all_data.sh"
  "scripts/prepare_dataset.py"
  "scripts/eval_sl_live.py"
  "scripts/eval_ai_ladder.py"
  "scripts/verify_v8_parity.py"
  "scripts/blind_test_sl.py"
  "scripts/build_report.py"
  "scripts/inspect_dataset.py"
  "scripts/watch_progress.py"
  "scripts/render_3d_replay.py"
)

_pgrep_count() {
  local c
  c="$(pgrep -fc "$1" 2>/dev/null || true)"
  echo "${c:-0}"
}

_current_commit() {
  if [ -d "${ROOT_DIR}/.git" ]; then
    git rev-parse --short HEAD 2>/dev/null || echo "unknown"
  elif [ -f "${ROOT_DIR}/.synced_commit" ]; then
    tr -d ' \n\r' < "${ROOT_DIR}/.synced_commit"
  else
    echo "untracked"
  fi
}

_track_launch() {
  local tr_mode="$1"
  local tr_run="$2"
  local tr_note="${3:-}"
  mkdir -p "${ROOT_DIR}/results"
  local hist_file="${ROOT_DIR}/results/launch_history.jsonl"
  local cur_sha
  cur_sha="$(_current_commit)"
  python3 - "${hist_file}" "${tr_mode}" "${tr_run}" "${cur_sha}" "${LAUNCHER_VERSION}" "${tr_note}" <<'PY' 2>/dev/null || true
import json, os, socket, sys, time
hist_file, mode, run_id, sha, lver, note = sys.argv[1:7]
env_keys = [
    "BATCH_SIZE", "MAX_STEPS", "LR", "DROPOUT", "WEIGHT_DECAY",
    "CAUSAL_ALIGN", "ZERO_IS_SELECTED", "LAST_ACTION_DROPOUT",
    "NUM_ENVS", "BOT_ENVS", "BOT_DIFFICULTY", "MAX_UPDATES", "KL_COEF",
    "CRITIC_WARMUP", "GAMES", "MAX_EP_STEPS", "WATCH_EVERY_STEPS", "STOP_AT_STEP",
]
overrides = {k: os.environ[k] for k in env_keys if k in os.environ}
rec = {
    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
    "host": socket.gethostname(),
    "launcher": lver,
    "commit": sha,
    "mode": mode,
    "run_id": run_id,
    "pid": os.getpid(),
    "overrides": overrides,
    "note": note,
}
with open(hist_file, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
PY
}

_resolve_sl_ckpt() {
  local explicit="$1"
  local run_hint="${2:-}"
  if [ -n "${explicit}" ] && [ -f "${explicit}" ]; then
    echo "${explicit}"
    return 0
  fi
  for CAND in \
    "checkpoints/sl/${run_hint}/best.pt" \
    "checkpoints/sl/${run_hint}/latest.pt" \
    "checkpoints/sl/sl_allrace_v8/best.pt" \
    "checkpoints/sl/sl_allrace_v8/latest.pt" \
    "checkpoints/sl/sl_allrace_v7/best.pt" \
    "checkpoints/sl/sl_allrace_v7/latest.pt" \
    "checkpoints/sl/sl_allrace_v6_spatial128/best.pt" \
    "checkpoints/sl/sl_allrace_v6_spatial128/latest.pt" \
    "checkpoints/sl/sl_allrace_v5_causal/best.pt" \
    "checkpoints/sl/sl_allrace_v5_causal/latest.pt" \
    "checkpoints/sl/sl_allrace_v4_12k_reg/latest.pt" \
    "checkpoints/sl/sl_allrace_v4_12k_reg/best.pt" \
    "checkpoints/sl/sl_allrace_v3_blizz316/best.pt" \
    "checkpoints/sl/best.pt"; do
    if [ -n "${CAND}" ] && [ -f "${CAND}" ]; then
      echo "${CAND}"
      return 0
    fi
  done
  echo ""
}

_restore_shards_if_needed() {
  if [ -f "${SHARD_DIR}/index.json" ]; then
    return 0
  fi
  for CAND_BK in \
    "${BACKUP_DIR:-}" \
    "${SC_RL_STORAGE}/shards_backup_316_12k" \
    "${SC_RL_STORAGE}/shards_backup_316" \
    "${SC_RL_STORAGE}/shards_backup"; do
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
  cat <<EOF
sc-rl Unified 8xH100 Launcher (${LAUNCHER_VERSION} | commit $(_current_commit))
================================================================================
Persistent Root : ${SC_RL_STORAGE}
Tracking Ledger : results/launch_history.jsonl

Core Workflow Commands:
  sync [sha|main]                 ★ Pull latest (or pinned SHA) code from GitHub (bypasses CDN!)
  gate0                           ★ 30-sec v8 dual-engine (3.16.1 + 4.10) contract & peak-VRAM verifier
  prepare-v8                      ★ Decode v8 24ch compact + dynamic mask shards (supports ONLY_RACES=zerg,protoss)
  sl-v8 [run_id]                  ★ Phase 1 v8: DDP (24ch + 13x13 RF + LocalScatter + K=64 + GradAccum + Z-Loss)
  tmux <mode> [run_id] [ckpt]     ★ Run prepare-v8 / sl-v8 / rl / watch-record in tmux + log
  prepare-v6                      ★ Re-decode 12k replays into compact v6 128x128 bitplane shards
  sl-v6 [run_id]                  ★ Phase 1 v6: 8xH100 DDP (128x128 + RoPE + FineSkip + Monotonic)
  auto-v6 [run_id]                ★ Full unattended pipeline: prepare-v6 -> watch-record -> sl-v6
  arena [models...]               ★ Offline Built-in AI Ladder (Easy/Hard/Elite d=2,5,7 -> real WR + Elo)
  sl [run_id]                     Phase 1 legacy: 8xH100 DDP Causal SL (configs/base.yaml)
  record [run_id] [ckpt]          One-shot live SC2 4.10 3-race eval -> saves .SC2Replay + 2D JSON
  watch-record [run_id] [ckpt]    Sidecar milestone recorder (cuda:7, every +5k steps -> .SC2Replay + 2D)
  rl [run_id] [ckpt]              Phase 2: 48-env Real 1v1 Self-Play + Auto-Ascending AI Ladder
  status                          Full node status (commit, GPUs, tmux, replays, latest launches)
  history [n]                     Show last N tracked launches/syncs from results/launch_history.jsonl
  stop [all|sl|rl|rec|data]       Cleanly stop all or targeted processes (default: all)

Data & Analysis Commands:
  auto [run_id]                   Data prep (or NAS fast-restore) -> Phase 1 SL
  data / download / inspect / prepare
  smoke                           2-min 8xH100 + Lark end-to-end smoke check
  progress [sec]                  Live progress bar & ETA
  blindtest [args...]             Zero-leakage same-exam SL blind test
  dataset                         Inspect dataset versions & sync HTML
  report                          Rebuild web/report_data.js from results/

Quick Examples:
  bash scripts/launch_8xh100.sh sync
  bash scripts/launch_8xh100.sh tmux sl sl_allrace_v5_causal
  bash scripts/launch_8xh100.sh tmux watch-record sl_allrace_v5_causal
  bash scripts/launch_8xh100.sh tmux rl rl_selfplay_v2_from_v5
  bash scripts/launch_8xh100.sh status && bash scripts/launch_8xh100.sh history 10
EOF
}

case "${MODE}" in
  help|-h|--help)
    _print_help
    ;;

  sync) {
    REF="${2:-main}"
    RESOLVED_SHA="${REF}"
    if [ "${REF}" = "main" ] || [ "${REF}" = "latest" ]; then
      echo "=== [sync] Resolving latest commit SHA for ${REPO_SLUG}@main via GitHub API ==="
      RESOLVED_SHA="$(python3 - "${REPO_SLUG}" <<'PY' 2>/dev/null || echo "main"
import json, sys, urllib.request
slug = sys.argv[1]
req = urllib.request.Request(f"https://api.github.com/repos/{slug}/commits/main", headers={"User-Agent": "sc-rl-sync"})
with urllib.request.urlopen(req, timeout=15) as r:
    print(json.loads(r.read().decode("utf-8"))["sha"][:7])
PY
)"
    fi
    echo "=== [sync] Syncing ${#SYNC_FILES[@]} tracked files from ${REPO_SLUG}@${RESOLVED_SHA} ==="
    for f in "${SYNC_FILES[@]}"; do
      mkdir -p "$(dirname "${f}")"
      curl -fsSL "https://raw.githubusercontent.com/${REPO_SLUG}/${RESOLVED_SHA}/${f}" -o "${f}.sync_tmp"
      mv "${f}.sync_tmp" "${f}"
    done
    chmod +x scripts/launch_8xh100.sh scripts/prepare_all_data.sh scripts/eval_sl_live.py scripts/eval_ai_ladder.py scripts/render_3d_replay.py 2>/dev/null || true
    echo "${RESOLVED_SHA}" > "${ROOT_DIR}/.synced_commit"
    _track_launch "sync" "${RESOLVED_SHA}" "synced ${#SYNC_FILES[@]} files from ${REPO_SLUG}@${RESOLVED_SHA}"
    echo "✅ Synced cleanly to commit ${RESOLVED_SHA} (recorded in .synced_commit & results/launch_history.jsonl)"
    exit 0
  } ;;

  history)
    N_ROWS="${2:-15}"
    HIST_FILE="${ROOT_DIR}/results/launch_history.jsonl"
    if [ ! -f "${HIST_FILE}" ]; then
      echo "No launch history yet (${HIST_FILE})."
      exit 0
    fi
    python3 - "${HIST_FILE}" "${N_ROWS}" <<'PY'
import json, sys
path, n = sys.argv[1], int(sys.argv[2])
lines = [l for l in open(path, encoding="utf-8") if l.strip()]
print(f"=== sc-rl Launch & Revision History (last {min(n, len(lines))} of {len(lines)}) ===")
print(f"{'Timestamp':19s} | {'Commit':8s} | {'Mode':12s} | {'Run ID':26s} | Details")
print("-" * 105)
for l in lines[-n:]:
    d = json.loads(l)
    ov = " ".join(f"{k}={v}" for k, v in (d.get("overrides") or {}).items())
    detail = " | ".join(x for x in [d.get("note", ""), ov] if x)
    print(f"{d.get('ts',''):19s} | {d.get('commit',''):8s} | {d.get('mode',''):12s} | {d.get('run_id',''):26s} | {detail}")
PY
    ;;

  tmux)
    SUB_MODE="${2:-sl-v6}"
    SUB_RUN_ID="${3:-sl_allrace_v6_spatial128}"
    SUB_EXTRA="${4:-}"
    case "${SUB_MODE}" in
      sl|sl-v6|sl-v7|sl-v8|auto-v6) DEFAULT_SESSION="scrl_sl" ;;
      prepare|prepare-v6|prepare-v7|prepare-v8) DEFAULT_SESSION="scrl_prep" ;;
      rl)           DEFAULT_SESSION="scrl_rl" ;;
      arena)        DEFAULT_SESSION="scrl_arena" ;;
      record|watch-record) DEFAULT_SESSION="scrl_rec" ;;
      *)            DEFAULT_SESSION="scrl" ;;
    esac
    SESSION="${TMUX_SESSION:-${DEFAULT_SESSION}}"
    if ! command -v tmux >/dev/null 2>&1; then
      echo "Error: tmux is not installed. Run directly: bash scripts/launch_8xh100.sh ${SUB_MODE} ${SUB_RUN_ID}" >&2
      exit 1
    fi
    mkdir -p "${ROOT_DIR}/results"
    LOG_FILE="${ROOT_DIR}/results/tmux_${SUB_MODE}_${SUB_RUN_ID}.log"
    if tmux has-session -t "${SESSION}" 2>/dev/null; then
      echo "tmux session '${SESSION}' already exists! Attach with: tmux attach -t ${SESSION}"
      echo "Or stop it first: bash scripts/launch_8xh100.sh stop ${SUB_MODE} && tmux kill-session -t ${SESSION}"
      exit 1
    fi
    # Forward explicit env overrides cleanly into tmux shell (even if tmux server already exists)
    ENV_PREFIX=""
    for K in \
      BATCH_SIZE GRAD_ACCUM MAX_STEPS LR MIN_LR WARMUP_STEPS DROPOUT WEIGHT_DECAY DATALOADER_WORKERS \
      CAUSAL_ALIGN ZERO_IS_SELECTED LAST_ACTION_DROPOUT EVAL_INTERVAL EVAL_BATCHES EARLY_STOP_PATIENCE \
      SL_RESUME SL_CKPT_DIR SHARD_DIR V6_SHARD_DIR V6_BACKUP_DIR V7_SHARD_DIR V7_BACKUP_DIR V8_SHARD_DIR ONLY_RACES \
      MANIFEST_PATH DECODE_WORKERS EPISODES_PER_SHARD BACKUP_V6_SHARDS BACKUP_V7_SHARDS STREAMING_SHARDS WINNER_WEIGHT \
      NUM_ENVS BOT_ENVS BOT_DIFFICULTY MAX_UPDATES MAX_EP_STEPS KL_COEF CRITIC_LR CRITIC_WARMUP \
      ACTOR_LR_WARMUP ROUTER_WARMUP_FREEZE RL_RESUME RL_CKPT_DIR SL_ANCHOR_CKPT RL_MAPS \
      LOG_INTERVAL SNAPSHOT_INTERVAL \
      ARENA_MODELS ARENA_DIFFS ARENA_GAMES ARENA_WORKERS ARENA_MAX_STEPS ARENA_MAPS ARENA_DEVICE ARENA_DETERMINISTIC ARENA_TEMPERATURE ARENA_ARG_TEMPERATURE ARENA_ABLATE_NEUTRAL ARENA_OUT \
      REC_GAMES REC_RACE REC_DIFFICULTY REC_MAX_STEPS REC_DEVICE WATCH_EVERY_STEPS STOP_AT_STEP REC_DETERMINISTIC; do
      if [ -n "${!K+x}" ]; then
        ENV_PREFIX="${ENV_PREFIX}${K}=$(printf '%q' "${!K}") "
      fi
    done
    CMD="cd '${ROOT_DIR}' && ${ENV_PREFIX}bash scripts/launch_8xh100.sh '${SUB_MODE}' '${SUB_RUN_ID}' '${SUB_EXTRA}' 2>&1 | tee -a '${LOG_FILE}'"
    tmux new-session -d -s "${SESSION}" "${CMD}"
    _track_launch "tmux:${SUB_MODE}" "${SUB_RUN_ID}" "session=${SESSION} log=${LOG_FILE}"
    echo "=== [tmux] Launched '${SUB_MODE}' (${SUB_RUN_ID}) in tmux session '${SESSION}' (commit $(_current_commit)) ==="
    echo "  Attach live : tmux attach -t ${SESSION}   (detach: Ctrl+B then D)"
    echo "  Tail log    : tail -f ${LOG_FILE}"
    echo "  Node status : bash scripts/launch_8xh100.sh status"
    ;;

  status)
    echo "=== sc-rl Node Status (${LAUNCHER_VERSION} | commit $(_current_commit)) ==="
    echo "Storage Root : ${SC_RL_STORAGE}"
    echo "SC2PATH      : ${SC2PATH}"
    echo "Shard Dir    : ${SHARD_DIR}"
    if [ -n "${LARK_WEBHOOK_URL:-}" ]; then
      echo "Lark Webhook : configured (hidden)"
    else
      echo "Lark Webhook : NOT SET (put in .env.local)"
    fi
    echo ""
    echo "--- /dev/shm Shards ---"
    SHARD_CNT=$( (find "${SHARD_DIR}" -maxdepth 1 -name "shard_*.bin" 2>/dev/null || true) | wc -l | tr -d ' ')
    echo "Shards: ${SHARD_CNT} | Size: $(du -sh "${SHARD_DIR}" 2>/dev/null | awk '{print $1}' || echo 0)"
    if [ -f "${SHARD_DIR}/index.json" ]; then
      python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(f"Index: episodes={d.get(\"total_episodes\")} steps={d.get(\"total_steps\")} size={d.get(\"total_size_mb\")}MB causal={d.get(\"causal_aligned\", False)} races={d.get(\"race_totals\")}")' "${SHARD_DIR}/index.json" 2>/dev/null || true
    fi
    echo ""
    echo "--- Active Processes & Recorded Replays ---"
    echo "SC2_x64 workers  : $(_pgrep_count SC2_x64)"
    echo "prepare_dataset  : $(_pgrep_count prepare_dataset.py)"
    echo "sl_train         : $(_pgrep_count 'algos/sl_train\.py')"
    echo "rl_league_train  : $(_pgrep_count 'algos/rl_league_train\.py')"
    echo "eval_sl_live rec : $(_pgrep_count 'scripts/eval_sl_live\.py')"
    echo "eval_ai_ladder   : $(_pgrep_count 'scripts/eval_ai_ladder\.py')"
    SC2_REP_CNT=$( (find "${ROOT_DIR}/results/sc2_replays" -name "*.SC2Replay" 2>/dev/null || true) | wc -l | tr -d ' ')
    REP2D_CNT=$( (find "${ROOT_DIR}/results/replays_2d" -name "*.json" ! -name "index.json" 2>/dev/null || true) | wc -l | tr -d ' ')
    echo "Archived Replays : ${SC2_REP_CNT} native .SC2Replay | ${REP2D_CNT} playable 2D JSON"
    tmux ls 2>/dev/null || echo "tmux sessions    : none"
    echo ""
    echo "--- GPUs ---"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "No NVIDIA GPU detected"
    if [ -f "${ROOT_DIR}/results/launch_history.jsonl" ]; then
      echo ""
      bash "${ROOT_DIR}/scripts/launch_8xh100.sh" history 5
    fi
    ;;

  stop)
    TARGET="${2:-all}"
    echo "=== [stop] Stopping sc-rl target='${TARGET}' ==="
    case "${TARGET}" in
      sl|sl-v6|sl-v7)
        pkill -f "algos/sl_train.py" 2>/dev/null || true
        ;;
      rl)
        pkill -f "algos/rl_league_train.py|SC2_x64" 2>/dev/null || true
        sleep 2
        pkill -9 -f "SC2_x64" 2>/dev/null || true
        ;;
      rec|record|watch-record)
        pkill -f "scripts/eval_sl_live.py" 2>/dev/null || true
        (tmux kill-session -t scrl_rec 2>/dev/null || true)
        ;;
      arena)
        pkill -f "scripts/eval_ai_ladder.py|SC2_x64" 2>/dev/null || true
        sleep 2
        pkill -9 -f "SC2_x64" 2>/dev/null || true
        (tmux kill-session -t scrl_arena 2>/dev/null || true)
        ;;
      data)
        pkill -f "prepare_all_data.sh|prepare_dataset.py" 2>/dev/null || true
        ;;
      all|*)
        pkill -f "prepare_all_data.sh|prepare_dataset.py|algos/sl_train.py|algos/rl_league_train.py|scripts/eval_sl_live.py|scripts/eval_ai_ladder.py|SC2_x64" 2>/dev/null || true
        sleep 2
        pkill -9 -f "SC2_x64" 2>/dev/null || true
        ;;
    esac
    sleep 1
    _track_launch "stop" "${TARGET}" "stopped target=${TARGET}"
    echo "Remaining processes: $(_pgrep_count 'prepare_dataset.py|sl_train.py|rl_league_train.py|eval_sl_live.py|SC2_x64')"
    ;;

  auto)
    _track_launch "auto" "${RUN_ID}" "data + sl"
    echo "=== [auto] Step 1/2: Persistent NAS Data Prep / Fast Restore ==="
    bash scripts/prepare_all_data.sh
    echo "=== [auto] Step 2/2: Launching Phase 1 8xH100 DDP SL (${RUN_ID}) ==="
    bash scripts/launch_8xh100.sh sl "${RUN_ID}"
    ;;

  smoke)
    _track_launch "smoke" "${RUN_ID}" "8xH100 smoke"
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
    _track_launch "data" "prepare_all_data" "SC_RL_STORAGE=${SC_RL_STORAGE}"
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

  prepare-v6)
    V6_SHARD_DIR="${V6_SHARD_DIR:-/dev/shm/sc_rl_shards_v6}"
    if [ ! -d "/dev/shm" ] || [ ! -w "/dev/shm" ]; then
      V6_SHARD_DIR="${SC_RL_STORAGE}/shards_v6"
    fi
    V6_BACKUP_DIR="${V6_BACKUP_DIR:-${SC_RL_STORAGE}/shards_backup_316_12k_v6}"
    # Auto-detect the largest real manifest (>=1000 lines, e.g. 12k) under SC_RL_STORAGE unless MANIFEST_PATH is explicit
    MANIFEST_V6="${MANIFEST_PATH:-}"
    if [ -z "${MANIFEST_V6}" ]; then
      MANIFEST_V6="$(python3 - "${SC_RL_STORAGE}" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
best, best_n = "", -1
for p in sorted(root.glob("manifest*.jsonl")):
    if "smoke" in p.name or "blind" in p.name:
        continue
    try:
        n = sum(1 for line in p.open(encoding="utf-8") if line.strip())
    except Exception:
        continue
    if n > best_n:
        best_n, best = n, str(p)
print(best)
PY
)"
    fi
    if [ -z "${MANIFEST_V6}" ] || [ ! -f "${MANIFEST_V6}" ]; then
      echo "Error: No replay manifest found under ${SC_RL_STORAGE}/manifest*.jsonl! Pass MANIFEST_PATH=/path/to/manifest.jsonl." >&2
      exit 1
    fi
    MANIFEST_LINES="$(wc -l < "${MANIFEST_V6}" | tr -d ' ')"
    _track_launch "prepare-v6" "shards_v6" "manifest=${MANIFEST_V6} (${MANIFEST_LINES} games) out=${V6_SHARD_DIR} workers=${DECODE_WORKERS:-128}"
    echo "=== [prepare-v6] Parallel SC2 Decode (128x128 1-bpp + Power/Footprint/Geyser + Collision-Free Vocab) ==="
    echo "  Manifest   : ${MANIFEST_V6} (${MANIFEST_LINES} replays)"
    echo "  Output Dir : ${V6_SHARD_DIR} (compact bitplane+u8 ~144 KB/frame)"
    echo "  NAS Backup : ${V6_BACKUP_DIR}"
    df -h /dev/shm 2>/dev/null || true
    python3 -u scripts/prepare_dataset.py \
      --manifest "${MANIFEST_V6}" \
      --out-dir "${V6_SHARD_DIR}" \
      --config configs/v6.yaml \
      --backend pysc2 \
      --num-workers "${DECODE_WORKERS:-128}" \
      --episodes-per-shard "${EPISODES_PER_SHARD:-16}"
    if [ "${BACKUP_V6_SHARDS:-1}" = "1" ] && [ -f "${V6_SHARD_DIR}/index.json" ] && [ "${V6_SHARD_DIR}" != "${V6_BACKUP_DIR}" ]; then
      echo "=== [prepare-v6] Persisting v6 shards to NAS (${V6_BACKUP_DIR}) ==="
      mkdir -p "${V6_BACKUP_DIR}"
      if command -v rsync >/dev/null 2>&1; then
        rsync -a --info=progress2 "${V6_SHARD_DIR}/" "${V6_BACKUP_DIR}/"
      else
        cp -a "${V6_SHARD_DIR}/." "${V6_BACKUP_DIR}/"
      fi
    fi
    ;;

  auto-v6)
    V6_RUN="${2:-sl_allrace_v6_spatial128}"
    V6_SHARD_DIR="${V6_SHARD_DIR:-/dev/shm/sc_rl_shards_v6}"
    V6_BACKUP_DIR="${V6_BACKUP_DIR:-${SC_RL_STORAGE}/shards_backup_316_12k_v6}"
    _track_launch "auto-v6" "${V6_RUN}" "prepare-v6 -> watch-record -> sl-v6"
    if [ ! -f "${V6_SHARD_DIR}/index.json" ] && [ ! -f "${V6_BACKUP_DIR}/index.json" ]; then
      echo "=== [auto-v6] Step 1/3: Decoding v6 128x128 compact shards ==="
      bash "${ROOT_DIR}/scripts/launch_8xh100.sh" prepare-v6 shards_v6
    else
      echo "=== [auto-v6] Step 1/3: Reusing existing v6 shards (${V6_SHARD_DIR} / ${V6_BACKUP_DIR}) ==="
    fi
    echo "=== [auto-v6] Step 2/3: Starting cuda:7 milestone recorder sidecar (scrl_rec) ==="
    (tmux kill-session -t scrl_rec 2>/dev/null || true)
    bash "${ROOT_DIR}/scripts/launch_8xh100.sh" tmux watch-record "${V6_RUN}" "checkpoints/sl/${V6_RUN}/best.pt" || true
    echo "=== [auto-v6] Step 3/3: Starting 8xH100 DDP SL v6 (${V6_RUN}) ==="
    bash "${ROOT_DIR}/scripts/launch_8xh100.sh" sl-v6 "${V6_RUN}"
    ;;

  sl-v6)
    V6_SHARD_DIR="${V6_SHARD_DIR:-/dev/shm/sc_rl_shards_v6}"
    V6_BACKUP_DIR="${V6_BACKUP_DIR:-${SC_RL_STORAGE}/shards_backup_316_12k_v6}"
    if [ ! -f "${V6_SHARD_DIR}/index.json" ] && [ -f "${V6_BACKUP_DIR}/index.json" ]; then
      echo "=== [sl-v6] Fast-restoring v6 shards from NAS (${V6_BACKUP_DIR}) -> ${V6_SHARD_DIR} ==="
      mkdir -p "${V6_SHARD_DIR}"
      rsync -a --info=progress2 "${V6_BACKUP_DIR}/" "${V6_SHARD_DIR}/" 2>/dev/null || cp -a "${V6_BACKUP_DIR}/." "${V6_SHARD_DIR}/"
    fi
    if [ ! -f "${V6_SHARD_DIR}/index.json" ]; then
      echo "Error: v6 shards not found at ${V6_SHARD_DIR}/index.json! Run: bash scripts/launch_8xh100.sh tmux prepare-v6" >&2
      exit 1
    fi
    SL_CKPT_DIR="${SL_CKPT_DIR:-checkpoints/sl/${RUN_ID}}"
    SL_RESUME_ARGS=()
    RESOLVED_SL_RESUME="${SL_RESUME:-}"
    if [ "${RESOLVED_SL_RESUME}" = "auto" ] || [ "${RESOLVED_SL_RESUME}" = "1" ]; then
      if [ -f "${SL_CKPT_DIR}/latest.pt" ]; then
        RESOLVED_SL_RESUME="${SL_CKPT_DIR}/latest.pt"
      elif [ -f "${SL_CKPT_DIR}/best.pt" ]; then
        RESOLVED_SL_RESUME="${SL_CKPT_DIR}/best.pt"
      else
        echo "Error: SL_RESUME=${SL_RESUME} requested, but no checkpoint in ${SL_CKPT_DIR}!" >&2
        exit 1
      fi
    fi
    if [ -n "${RESOLVED_SL_RESUME}" ]; then
      [ -f "${RESOLVED_SL_RESUME}" ] || { echo "Error: SL_RESUME missing: ${RESOLVED_SL_RESUME}" >&2; exit 1; }
      SL_RESUME_ARGS=(--resume "${RESOLVED_SL_RESUME}")
    fi
    _track_launch "sl-v6" "${RUN_ID}" "config=configs/v6.yaml shards=${V6_SHARD_DIR} max_steps=${MAX_STEPS:-30000} resume=${RESOLVED_SL_RESUME:-none}"
    echo "=== [sl-v6] Launching ${NGPUS}xH100 DDP SC-MoE-Former v6 (${RUN_ID} -> ${SL_CKPT_DIR}) ==="
    echo "  Commit   : $(_current_commit) | Launcher ${LAUNCHER_VERSION}"
    echo "  Features : 128x128 1-bpp + FineSkip + 640-Vocab + Monotonic-Pointer + 4H-2D-RoPE/2H-NoPE (pure NLL)"
    torchrun --standalone --nproc_per_node="${NGPUS}" algos/sl_train.py \
      --config configs/v6.yaml \
      --data-dir "${V6_SHARD_DIR}" \
      --run-id "${RUN_ID}" \
      --checkpoints-dir "${SL_CKPT_DIR}" \
      --mode "${TRAIN_MODE:-all-race}" \
      --strategy-tag "${STRATEGY_TAG:-v6-spatial128-rope2d-monotonic}" \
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
      --causal-align \
      --zero-is-selected \
      "${SL_RESUME_ARGS[@]}"
    ;;

  gate0)
    _track_launch "gate0" "v8_parity" "config=configs/v8.yaml"
    python3 -u scripts/verify_v8_parity.py \
      --config configs/v8.yaml \
      --manifest "${MANIFEST_PATH:-${SC_RL_STORAGE}/manifest_blizzard-3.16.jsonl}" \
      --sc2-316 "${SC2_316_PATH:-${SC_RL_STORAGE}/sc2/StarCraftII_3.16.1}" \
      --sc2-410 "${SC2_410_PATH:-${SC_RL_STORAGE}/sc2/StarCraftII_4.10}"
    ;;

  prepare-v8)
    V8_SHARD_DIR="${V8_SHARD_DIR:-${SC_RL_STORAGE}/shards_v8_spatial24}"
    MANIFEST_V8="${MANIFEST_PATH:-${SC_RL_STORAGE}/manifest_v7_mmr4200_bal_12k.jsonl}"
    if [ ! -f "${MANIFEST_V8}" ]; then
      MANIFEST_V8="${SC_RL_STORAGE}/manifest_blizzard-3.16.jsonl"
    fi
    if [ ! -f "${MANIFEST_V8}" ]; then
      echo "Error: Replay manifest not found (${MANIFEST_V8})! Pass MANIFEST_PATH=/path/to/manifest.jsonl." >&2
      exit 1
    fi
    PREP_EXTRA=()
    if [ -n "${ONLY_RACES:-}" ]; then
      PREP_EXTRA+=(--only-races "${ONLY_RACES}")
    fi
    MANIFEST_LINES="$(wc -l < "${MANIFEST_V8}" | tr -d ' ')"
    _track_launch "prepare-v8" "${RUN_ID}" "manifest=${MANIFEST_V8} (${MANIFEST_LINES} games) out=${V8_SHARD_DIR} only_races=${ONLY_RACES:-all} workers=${DECODE_WORKERS:-112}"
    echo "=== [prepare-v8] Parallel SC2 Decode (24ch 2B-BitPack + Native DynMask + K=64 + E=384) ==="
    echo "  Manifest   : ${MANIFEST_V8} (${MANIFEST_LINES} replays) | ONLY_RACES=${ONLY_RACES:-all}"
    echo "  Output Dir : ${V8_SHARD_DIR}"
    python3 -u scripts/prepare_dataset.py \
      --manifest "${MANIFEST_V8}" \
      --out-dir "${V8_SHARD_DIR}" \
      --config configs/v8.yaml \
      --backend pysc2 \
      --query-abilities \
      --num-workers "${DECODE_WORKERS:-112}" \
      --episodes-per-shard "${EPISODES_PER_SHARD:-16}" \
      "${PREP_EXTRA[@]}"
    ;;

  sl-v8)
    V8_SHARD_DIR="${V8_SHARD_DIR:-${SC_RL_STORAGE}/shards_v8_spatial24}"
    if [ ! -f "${V8_SHARD_DIR}/index.json" ]; then
      echo "Error: v8 shards not found at ${V8_SHARD_DIR}/index.json! Run: bash scripts/launch_8xh100.sh tmux prepare-v8" >&2
      exit 1
    fi
    SL_CKPT_DIR="${SL_CKPT_DIR:-checkpoints/sl/${RUN_ID}}"
    SL_EXTRA=()
    RESOLVED_SL_RESUME="${SL_RESUME:-}"
    if [ "${RESOLVED_SL_RESUME}" = "auto" ] || [ "${RESOLVED_SL_RESUME}" = "1" ]; then
      if [ -f "${SL_CKPT_DIR}/latest.pt" ]; then
        RESOLVED_SL_RESUME="${SL_CKPT_DIR}/latest.pt"
      elif [ -f "${SL_CKPT_DIR}/best.pt" ]; then
        RESOLVED_SL_RESUME="${SL_CKPT_DIR}/best.pt"
      else
        echo "Error: SL_RESUME=${SL_RESUME} requested, but no checkpoint in ${SL_CKPT_DIR}!" >&2
        exit 1
      fi
    fi
    if [ -n "${RESOLVED_SL_RESUME}" ]; then
      [ -f "${RESOLVED_SL_RESUME}" ] || { echo "Error: SL_RESUME missing: ${RESOLVED_SL_RESUME}" >&2; exit 1; }
      SL_EXTRA+=(--resume "${RESOLVED_SL_RESUME}")
    fi
    if [ "${STREAMING_SHARDS:-0}" = "1" ]; then
      SL_EXTRA+=(--streaming-shards)
    fi
    if [ -n "${WINNER_WEIGHT:-}" ]; then
      SL_EXTRA+=(--winner-weight "${WINNER_WEIGHT}")
    fi
    _track_launch "sl-v8" "${RUN_ID}" "config=configs/v8.yaml shards=${V8_SHARD_DIR} bs=${BATCH_SIZE:-8} ga=${GRAD_ACCUM:-2} max_steps=${MAX_STEPS:-48000} resume=${RESOLVED_SL_RESUME:-none}"
    echo "=== [sl-v8] Launching ${NGPUS}xGPU DDP SC-MoE-Former v8 (${RUN_ID} -> ${SL_CKPT_DIR}) ==="
    echo "  Commit   : $(_current_commit) | Launcher ${LAUNCHER_VERSION}"
    echo "  Features : 24ch Spatial3.0 + 13x13 Dilated FineRF + LocalScatter(13MB) + BorderOnlyPos + K=64/E=384 + Prior(-6)/ZLoss + GradAccum(${GRAD_ACCUM:-2})"
    torchrun --standalone --nproc_per_node="${NGPUS}" algos/sl_train.py \
      --config configs/v8.yaml \
      --data-dir "${V8_SHARD_DIR}" \
      --run-id "${RUN_ID}" \
      --checkpoints-dir "${SL_CKPT_DIR}" \
      --mode "${TRAIN_MODE:-all-race}" \
      --strategy-tag "${STRATEGY_TAG:-v8-spatial24-rf13-localscatter-k64}" \
      --batch-size "${BATCH_SIZE:-8}" \
      --grad-accum "${GRAD_ACCUM:-2}" \
      --unroll-length "${UNROLL_LENGTH:-64}" \
      --max-steps "${MAX_STEPS:-48000}" \
      --lr "${LR:-2.1e-4}" \
      --min-lr "${MIN_LR:-2.1e-5}" \
      --warmup-steps "${WARMUP_STEPS:-1200}" \
      --dropout "${DROPOUT:-0.1}" \
      --weight-decay "${WEIGHT_DECAY:-0.05}" \
      --last-action-dropout "${LAST_ACTION_DROPOUT:-0.5}" \
      --num-workers "${DATALOADER_WORKERS:-2}" \
      --val-ratio "${VAL_RATIO:-0.1}" \
      --eval-interval "${EVAL_INTERVAL:-500}" \
      --eval-batches "${EVAL_BATCHES:-64}" \
      --early-stop-patience "${EARLY_STOP_PATIENCE:-0}" \
      --log-interval 50 \
      --save-interval 1000 \
      --lark-interval-sec 300 \
      --compile \
      --causal-align \
      --zero-is-selected \
      "${SL_EXTRA[@]}"
    ;;

  prepare-v7)
    V7_SHARD_DIR="${V7_SHARD_DIR:-${SC_RL_STORAGE}/shards_v7_dynmask}"
    V7_BACKUP_DIR="${V7_BACKUP_DIR:-${SC_RL_STORAGE}/shards_backup_v7_dynmask}"
    MANIFEST_V7="${MANIFEST_PATH:-}"
    if [ -z "${MANIFEST_V7}" ]; then
      MANIFEST_V7="$(python3 - "${SC_RL_STORAGE}" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
best, best_n = "", -1
for p in sorted(root.glob("manifest*.jsonl")):
    if "smoke" in p.name or "blind" in p.name:
        continue
    try:
        n = sum(1 for line in p.open(encoding="utf-8") if line.strip())
    except Exception:
        continue
    if n > best_n:
        best_n, best = n, str(p)
print(best)
PY
)"
    fi
    if [ -z "${MANIFEST_V7}" ] || [ ! -f "${MANIFEST_V7}" ]; then
      echo "Error: No replay manifest found under ${SC_RL_STORAGE}/manifest*.jsonl! Pass MANIFEST_PATH=/path/to/manifest.jsonl." >&2
      exit 1
    fi
    MANIFEST_LINES="$(wc -l < "${MANIFEST_V7}" | tr -d ' ')"
    _track_launch "prepare-v7" "shards_v7" "manifest=${MANIFEST_V7} (${MANIFEST_LINES} games) out=${V7_SHARD_DIR} workers=${DECODE_WORKERS:-96} query_abilities=1"
    echo "=== [prepare-v7] Parallel SC2 Decode (Aspect-Cropped 128² + Auto-Polarity Pathable + Native RequestQuery Mask + Priority Cmd) ==="
    echo "  Manifest   : ${MANIFEST_V7} (${MANIFEST_LINES} replays)"
    echo "  Output Dir : ${V7_SHARD_DIR}"
    python3 -u scripts/prepare_dataset.py \
      --manifest "${MANIFEST_V7}" \
      --out-dir "${V7_SHARD_DIR}" \
      --config configs/v7.yaml \
      --backend pysc2 \
      --query-abilities \
      --num-workers "${DECODE_WORKERS:-96}" \
      --episodes-per-shard "${EPISODES_PER_SHARD:-16}"
    if [ "${BACKUP_V7_SHARDS:-0}" = "1" ] && [ -f "${V7_SHARD_DIR}/index.json" ] && [ "${V7_SHARD_DIR}" != "${V7_BACKUP_DIR}" ]; then
      mkdir -p "${V7_BACKUP_DIR}"
      rsync -a --info=progress2 "${V7_SHARD_DIR}/" "${V7_BACKUP_DIR}/" 2>/dev/null || cp -a "${V7_SHARD_DIR}/." "${V7_BACKUP_DIR}/"
    fi
    ;;

  sl-v7)
    V7_SHARD_DIR="${V7_SHARD_DIR:-${SC_RL_STORAGE}/shards_v7_dynmask}"
    if [ ! -f "${V7_SHARD_DIR}/index.json" ]; then
      echo "Error: v7 shards not found at ${V7_SHARD_DIR}/index.json! Run: bash scripts/launch_8xh100.sh tmux prepare-v7" >&2
      exit 1
    fi
    SL_CKPT_DIR="${SL_CKPT_DIR:-checkpoints/sl/${RUN_ID}}"
    SL_EXTRA=()
    RESOLVED_SL_RESUME="${SL_RESUME:-}"
    if [ "${RESOLVED_SL_RESUME}" = "auto" ] || [ "${RESOLVED_SL_RESUME}" = "1" ]; then
      if [ -f "${SL_CKPT_DIR}/latest.pt" ]; then
        RESOLVED_SL_RESUME="${SL_CKPT_DIR}/latest.pt"
      elif [ -f "${SL_CKPT_DIR}/best.pt" ]; then
        RESOLVED_SL_RESUME="${SL_CKPT_DIR}/best.pt"
      else
        echo "Error: SL_RESUME=${SL_RESUME} requested, but no checkpoint in ${SL_CKPT_DIR}!" >&2
        exit 1
      fi
    fi
    if [ -n "${RESOLVED_SL_RESUME}" ]; then
      [ -f "${RESOLVED_SL_RESUME}" ] || { echo "Error: SL_RESUME missing: ${RESOLVED_SL_RESUME}" >&2; exit 1; }
      SL_EXTRA+=(--resume "${RESOLVED_SL_RESUME}")
    fi
    if [ "${STREAMING_SHARDS:-0}" = "1" ]; then
      SL_EXTRA+=(--streaming-shards)
    fi
    if [ -n "${WINNER_WEIGHT:-}" ]; then
      SL_EXTRA+=(--winner-weight "${WINNER_WEIGHT}")
    fi
    _track_launch "sl-v7" "${RUN_ID}" "config=configs/v7.yaml shards=${V7_SHARD_DIR} max_steps=${MAX_STEPS:-48000} resume=${RESOLVED_SL_RESUME:-none}"
    echo "=== [sl-v7] Launching ${NGPUS}xGPU DDP SC-MoE-Former v7 (${RUN_ID} -> ${SL_CKPT_DIR}) ==="
    echo "  Commit   : $(_current_commit) | Launcher ${LAUNCHER_VERSION}"
    echo "  Features : Aspect-Crop 128² + Auto-Polarity + Native DynMask + <NO_UNIT> + SelState + 10x10 FineConv + v7-Vocab"
    torchrun --standalone --nproc_per_node="${NGPUS}" algos/sl_train.py \
      --config configs/v7.yaml \
      --data-dir "${V7_SHARD_DIR}" \
      --run-id "${RUN_ID}" \
      --checkpoints-dir "${SL_CKPT_DIR}" \
      --mode "${TRAIN_MODE:-all-race}" \
      --strategy-tag "${STRATEGY_TAG:-v7-sim2real-dynmask-nounit-fineconv}" \
      --batch-size "${BATCH_SIZE:-16}" \
      --unroll-length "${UNROLL_LENGTH:-64}" \
      --max-steps "${MAX_STEPS:-48000}" \
      --lr "${LR:-2.1e-4}" \
      --min-lr "${MIN_LR:-2.1e-5}" \
      --warmup-steps "${WARMUP_STEPS:-1200}" \
      --dropout "${DROPOUT:-0.1}" \
      --weight-decay "${WEIGHT_DECAY:-0.05}" \
      --last-action-dropout "${LAST_ACTION_DROPOUT:-0.5}" \
      --num-workers "${DATALOADER_WORKERS:-2}" \
      --val-ratio "${VAL_RATIO:-0.1}" \
      --eval-interval "${EVAL_INTERVAL:-500}" \
      --eval-batches "${EVAL_BATCHES:-64}" \
      --early-stop-patience "${EARLY_STOP_PATIENCE:-0}" \
      --log-interval 50 \
      --save-interval 1000 \
      --lark-interval-sec 300 \
      --compile \
      --causal-align \
      --zero-is-selected \
      "${SL_EXTRA[@]}"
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
    SL_RESUME_ARGS=()
    RESOLVED_SL_RESUME="${SL_RESUME:-}"
    if [ "${RESOLVED_SL_RESUME}" = "auto" ] || [ "${RESOLVED_SL_RESUME}" = "1" ]; then
      if [ -f "${SL_CKPT_DIR}/latest.pt" ]; then
        RESOLVED_SL_RESUME="${SL_CKPT_DIR}/latest.pt"
      elif [ -f "${SL_CKPT_DIR}/best.pt" ]; then
        RESOLVED_SL_RESUME="${SL_CKPT_DIR}/best.pt"
      else
        echo "Error: SL_RESUME=${SL_RESUME} requested, but neither latest.pt nor best.pt exists in ${SL_CKPT_DIR}!" >&2
        exit 1
      fi
    fi
    if [ -n "${RESOLVED_SL_RESUME}" ]; then
      if [ ! -f "${RESOLVED_SL_RESUME}" ]; then
        echo "Error: SL_RESUME path does not exist: ${RESOLVED_SL_RESUME} (refusing to start from step 0!)" >&2
        exit 1
      fi
      SL_RESUME_ARGS=(--resume "${RESOLVED_SL_RESUME}")
    fi
    _track_launch "sl" "${RUN_ID}" "ckpt_dir=${SL_CKPT_DIR} max_steps=${MAX_STEPS:-30000} resume=${RESOLVED_SL_RESUME:-none} causal=${CAUSAL_ALIGN:-1}"
    echo "=== [sl] Launching ${NGPUS}xH100 DDP All-Race Causal SL (${RUN_ID} -> ${SL_CKPT_DIR}) ==="
    echo "  Commit          : $(_current_commit) | Launcher ${LAUNCHER_VERSION}"
    echo "  Sim2Real Causal : CAUSAL_ALIGN=${CAUSAL_ALIGN:-1} ZERO_IS_SELECTED=${ZERO_IS_SELECTED:-1} LAST_ACTION_DROPOUT=${LAST_ACTION_DROPOUT:-0.5}"
    if [ -n "${RESOLVED_SL_RESUME}" ]; then
      echo "  Resume From     : ${RESOLVED_SL_RESUME} -> MAX_STEPS=${MAX_STEPS:-30000}"
    fi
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
      "${CAUSAL_ARGS[@]}" \
      "${SL_RESUME_ARGS[@]}"
    ;;

  record|watch-record)
    if [ "${MODE}" = "watch-record" ] && [ -n "${ARG3}" ]; then
      REC_CKPT="${ARG3}"
    else
      REC_CKPT="$(_resolve_sl_ckpt "${ARG3}" "${RUN_ID}")"
    fi
    if [ -z "${REC_CKPT}" ]; then
      echo "Error: No SL checkpoint found for '${RUN_ID}'. Pass explicit path as 3rd arg." >&2
      exit 1
    fi
    REC_CFG="${REC_CONFIG:-configs/base.yaml}"
    if [[ "${RUN_ID}" == *v8* ]] || [[ "${REC_CKPT}" == *v8* ]]; then
      REC_CFG="${REC_CONFIG:-configs/v8.yaml}"
    elif [[ "${RUN_ID}" == *v7* ]] || [[ "${REC_CKPT}" == *v7* ]]; then
      REC_CFG="${REC_CONFIG:-configs/v7.yaml}"
    elif [[ "${RUN_ID}" == *v6* ]] || [[ "${REC_CKPT}" == *v6* ]]; then
      REC_CFG="${REC_CONFIG:-configs/v6.yaml}"
    fi
    REC_EXTRA=()
    if [ "${MODE}" = "watch-record" ]; then
      REC_EXTRA+=(--watch-every-steps "${WATCH_EVERY_STEPS:-5000}" --stop-at-step "${STOP_AT_STEP:-30000}")
    fi
    if [ "${REC_DETERMINISTIC:-0}" = "1" ]; then
      REC_EXTRA+=(--deterministic)
    fi
    if [ -n "${REC_DEVICE:-}" ]; then
      REC_EXTRA+=(--device "${REC_DEVICE}")
    fi
    if [ -n "${REC_RACE:-}" ]; then
      REC_EXTRA+=(--race "${REC_RACE}")
    fi
    if [ -f "/dev/shm/sc_rl_blind_test_shards/index.json" ] && [ "${MODE}" = "record" ]; then
      REC_EXTRA+=(--parity-shard-dir "/dev/shm/sc_rl_blind_test_shards")
    fi
    _track_launch "${MODE}" "${RUN_ID}" "cfg=${REC_CFG} ckpt=${REC_CKPT} games=${REC_GAMES:-3} diff=${REC_DIFFICULTY:-2} max_steps=${REC_MAX_STEPS:-1200}"
    echo "=== [${MODE}] Live SC2 4.10 Evaluator & .SC2Replay / 2D Recorder (${RUN_ID}) ==="
    echo "  Config     : ${REC_CFG}"
    echo "  Checkpoint : ${REC_CKPT}"
    echo "  Replays -> : results/sc2_replays/${RUN_ID}/ & results/replays_2d/"
    python3 -u scripts/eval_sl_live.py \
      --config "${REC_CFG}" \
      --checkpoint "${REC_CKPT}" \
      --run-tag "${RUN_ID}" \
      --sc2-path "${SC2PATH}" \
      --games "${REC_GAMES:-3}" \
      --difficulty "${REC_DIFFICULTY:-2}" \
      --max-steps "${REC_MAX_STEPS:-1200}" \
      "${REC_EXTRA[@]}"
    ;;

  arena)
    # Offline Parallel Built-in AI Ladder Benchmark (Easy d=2 -> Hard d=5 -> Elite d=7)
    ARENA_SPEC_LIST=()
    if [ -n "${ARENA_MODELS:-}" ]; then
      read -r -a ARENA_SPEC_LIST <<< "${ARENA_MODELS}"
    elif [ "$#" -ge 2 ] && [ "${2}" != "all" ] && [ "${2}" != "default" ] && [[ "${2}" == *=* || -f "${2}" ]]; then
      shift || true
      ARENA_SPEC_LIST=("$@")
    else
      # Auto-discover canonical milestone checkpoints present on ByteNAS
      for PAIR in \
        "v4_latest=checkpoints/sl/sl_allrace_v4_12k_reg/latest.pt" \
        "v5_best=checkpoints/sl/sl_allrace_v5_causal/best.pt" \
        "v6_best=checkpoints/sl/sl_allrace_v6_spatial128/best.pt" \
        "v7_best=checkpoints/sl/sl_allrace_v7/best.pt"; do
        P_PATH="${PAIR#*=}"
        if [ -f "${P_PATH}" ]; then
          ARENA_SPEC_LIST+=("${PAIR}")
        fi
      done
    fi
    if [ "${#ARENA_SPEC_LIST[@]}" -eq 0 ]; then
      echo "Error: No checkpoints found for 'arena'! Pass ARENA_MODELS='v5=ckpt1.pt v6=ckpt2.pt'." >&2
      exit 1
    fi
    ARENA_EXTRA=()
    if [ "${ARENA_DETERMINISTIC:-0}" = "1" ]; then
      ARENA_EXTRA+=(--deterministic)
    fi
    if [ -n "${ARENA_TEMPERATURE:-}" ]; then
      ARENA_EXTRA+=(--temperature "${ARENA_TEMPERATURE}")
    fi
    if [ -n "${ARENA_ARG_TEMPERATURE:-}" ]; then
      ARENA_EXTRA+=(--arg-temperature "${ARENA_ARG_TEMPERATURE}")
    fi
    if [ "${ARENA_ABLATE_NEUTRAL:-0}" = "1" ]; then
      ARENA_EXTRA+=(--ablate-no-neutral-attack-hijack)
    fi
    if [ -n "${ARENA_DEVICE:-}" ]; then
      ARENA_EXTRA+=(--device "${ARENA_DEVICE}")
    fi
    _track_launch "arena" "ai_ladder" "models=${ARENA_SPEC_LIST[*]} diffs=${ARENA_DIFFS:-2,3,5,7} games=${ARENA_GAMES:-18} workers=${ARENA_WORKERS:-18} max_steps=${ARENA_MAX_STEPS:-4200}"
    echo "=== [arena] Offline Parallel Built-in AI Ladder (Easy -> Medium -> Hard -> Elite) ==="
    echo "  Models       : ${ARENA_SPEC_LIST[*]}"
    echo "  Difficulties : ${ARENA_DIFFS:-2,3,5,7} (2=Easy, 3=Medium, 5=Hard, 7=Elite)"
    echo "  Games / Tier : ${ARENA_GAMES:-18} (strict 1:1:1 Z/T/P) | Workers: ${ARENA_WORKERS:-18}"
    echo "  Max Steps    : ${ARENA_MAX_STEPS:-4200} (~25 min full games)"
    echo "  Output JSON  : ${ARENA_OUT:-results/ai_ladder_benchmark.json}"
    python3 -u scripts/eval_ai_ladder.py \
      --models "${ARENA_SPEC_LIST[@]}" \
      --difficulties "${ARENA_DIFFS:-2,3,5,7}" \
      --games-per-diff "${ARENA_GAMES:-18}" \
      --num-workers "${ARENA_WORKERS:-18}" \
      --max-steps "${ARENA_MAX_STEPS:-4200}" \
      --maps "${ARENA_MAPS:-Catalyst,Acropolis,CyberForest,KairosJunction}" \
      --sc2-path "${SC2PATH}" \
      --out "${ARENA_OUT:-results/ai_ladder_benchmark.json}" \
      "${ARENA_EXTRA[@]}"
    ;;

  rl)
    SL_CKPT="$(_resolve_sl_ckpt "${ARG3}" "")"
    if [ -z "${SL_CKPT}" ]; then
      echo "Error: No SL checkpoint found to warmstart RL!" >&2
      exit 1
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
    _track_launch "rl" "${RUN_ID}" "actor=${SL_CKPT} anchor=${SL_ANCHOR_CKPT} envs=${NUM_ENVS:-48} bot=${BOT_ENVS:-12}"
    echo "=== [rl] Launching Phase 2 All-Race Real Self-Play & PFSP League (${RUN_ID}) ==="
    echo "  Commit          : $(_current_commit) | Launcher ${LAUNCHER_VERSION}"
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
      --maps "${RL_MAPS:-Catalyst,Acropolis,CyberForest,KairosJunction}" \
      --max-episode-steps "${MAX_EP_STEPS:-3600}" \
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
    _track_launch "blindtest" "v3_vs_v4_vs_v5" "$*"
    echo "=== [blindtest] Running Zero-Leakage Same-Exam SL Blind Test ==="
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
