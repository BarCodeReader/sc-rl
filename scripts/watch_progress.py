"""Live Progress & ETA Monitor for sc-rl (Unzip / Manifest / SC2 Decode / NAS Backup / SL Train).

Auto-detects what stage is currently running on the 8xH100 node, parses active process
arguments (`--manifest`, `--episodes-per-shard`, `--out-dir`, `--max-steps`), and prints
a clean progress bar, throughput, and remaining ETA.

Usage:
  python3 scripts/watch_progress.py              # One-shot snapshot
  python3 scripts/watch_progress.py --watch 10   # Auto-refresh every 10s
  bash scripts/launch_8xh100.sh progress
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _bar(ratio: float, width: int = 28) -> str:
    r = max(0.0, min(1.0, float(ratio)))
    n = int(round(r * width))
    return "█" * n + "░" * (width - n)


def _fmt_dur(sec: float) -> str:
    if sec < 0 or not math.isfinite(sec):
        return "估算中..."
    s = int(round(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def _ps_lines() -> list[tuple[int, int, str]]:
    """Returns [(pid, elapsed_seconds, cmdline), ...] for sc-rl related processes."""
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,etimes=,args="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    rows: list[tuple[int, int, str]] = []
    for line in out.splitlines():
        m = re.match(r"^\s*(\d+)\s+(\d+)\s+(.*)$", line)
        if not m:
            continue
        pid, etime, cmd = int(m.group(1)), int(m.group(2)), m.group(3)
        if "watch_progress.py" in cmd:
            continue
        if any(
            k in cmd
            for k in (
                "prepare_all_data.sh",
                "prepare_dataset.py",
                "download_replays.py",
                "setup_cluster.sh",
                "SC2_x64",
                "unzip",
                "rsync",
                "sl_train.py",
                "rl_league_train.py",
            )
        ):
            rows.append((pid, etime, cmd))
    return rows


def _extract_flag(cmd: str, flag: str, default: str | None = None) -> str | None:
    m = re.search(rf"{re.escape(flag)}\s+(\S+)", cmd)
    return m.group(1) if m else default


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as f:
        return sum(1 for _ in f)


def _dir_size_bytes(path: Path, pattern: str = "*") -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    cnt = 0
    total = 0
    for p in path.glob(pattern):
        if p.is_file():
            cnt += 1
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return cnt, total


def _print_snapshot(storage_root: Path, shard_dir_override: Path | None) -> None:
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    procs = _ps_lines()

    sc2_procs = [p for p in procs if "SC2_x64" in p[2]]
    unzip_procs = [p for p in procs if "unzip" in p[2] and ("StarCraft" in p[2] or "3.16" in p[2] or "replays" in p[2] or "SC2" in p[2] or "Maps" in p[2])]
    dl_procs = [p for p in procs if "download_replays.py" in p[2]]
    prep_procs = [p for p in procs if "prepare_dataset.py" in p[2]]
    rsync_procs = [p for p in procs if "rsync" in p[2] and "shard" in p[2]]
    sl_procs = [p for p in procs if "algos/sl_train.py" in p[2]]
    rl_procs = [p for p in procs if "algos/rl_league_train.py" in p[2]]

    print("=" * 80)
    print(f"  SC-RL 实时进度与剩余时间 (ETA) 监控   [{now_str}]")
    print("=" * 80)

    # 1. Unzipping stage
    if unzip_procs:
        pid, etime, cmd = unzip_procs[0]
        raw_dir = storage_root / "raw_replays"
        n_rep = sum(1 for _ in raw_dir.rglob("*.SC2Replay")) if raw_dir.exists() else 0
        est_total = 60000 if "3.16" in cmd or "Pack_1" in cmd else 0
        print(f"  📦 当前阶段: 解压压缩包 (PID={pid} | 已耗时 {_fmt_dur(etime)})")
        print(f"     命令    : {cmd[:110]}")
        if est_total > 0 and n_rep > 0:
            pct = min(1.0, n_rep / est_total)
            rate = n_rep / max(1.0, etime)
            eta = (est_total - n_rep) / max(1e-6, rate)
            print(f"     已解压  : [{_bar(pct)}] {pct * 100:5.1f}%  ({n_rep:,} / ~{est_total:,} 盘)")
            print(f"     速率/ETA: {rate * 60:.0f} 盘/分钟  |  预计剩余: {_fmt_dur(eta)}")
        else:
            print(f"     已落盘录像: {n_rep:,} 个 .SC2Replay")

    # 2. Download / Manifest build stage
    elif dl_procs:
        pid, etime, cmd = dl_procs[0]
        mf_str = _extract_flag(cmd, "--manifest")
        max_rep = int(_extract_flag(cmd, "--max-replays", "0") or 0)
        mf_path = Path(mf_str) if mf_str else (storage_root / "manifest_blizzard-3.16.jsonl")
        raw_dir = storage_root / "raw_replays"
        n_rep = sum(1 for _ in raw_dir.rglob("*.SC2Replay")) if raw_dir.exists() else 0
        n_mf = _count_lines(mf_path)
        print(f"  📥 当前阶段: 下载 / 解压 / 构建录像清单 download_replays.py (已耗时 {_fmt_dur(etime)})")
        print(f"     已解压录像: {n_rep:,} 盘  |  已写入清单: {n_mf:,} / {max_rep or '?'} 条 ({mf_path.name})")

    # 3. SC2 Parallel Decoding stage
    elif prep_procs:
        # Pick parent prepare_dataset.py (lowest PID or longest elapsed)
        parent = max(prep_procs, key=lambda x: x[1])
        pid, etime, cmd = parent
        shard_dir = shard_dir_override or Path(_extract_flag(cmd, "--out-dir", "/dev/shm/sc_rl_shards") or "/dev/shm/sc_rl_shards")
        mf_str = _extract_flag(cmd, "--manifest")
        eps_per_shard = int(_extract_flag(cmd, "--episodes-per-shard", "16") or 16)
        n_workers = int(_extract_flag(cmd, "--num-workers", "128") or 128)
        total_games = _count_lines(Path(mf_str)) if mf_str and Path(mf_str).exists() else 0
        total_shards = math.ceil(total_games / max(1, eps_per_shard)) if total_games > 0 else 0

        shard_files = sorted(shard_dir.glob("shard_*.bin")) if shard_dir.exists() else []
        done_shards = len(shard_files)
        done_bytes = sum(p.stat().st_size for p in shard_files if p.exists())
        done_gb = done_bytes / (1024**3)
        est_total_gb = (done_gb / done_shards * total_shards) if (done_shards > 0 and total_shards > 0) else (total_games * 0.0188)

        print(f"  ⚙️  当前阶段: {n_workers} 核无头 SC2 并行解码 (已耗时 {_fmt_dur(etime)})")
        print(f"     活跃进程: SC2_x64 = {len(sc2_procs)} 个  |  Python Worker = {len(prep_procs)} 个")
        if len(prep_procs) <= 1 and len(sc2_procs) > 0:
            print("     🚨 警报  : Python Worker 子进程已全部消失（OOM/崩溃），仅剩孤儿 SC2 进程空转！请立即执行 `bash scripts/launch_8xh100.sh stop` 清理后重跑！")
        print(f"     目标目录: {shard_dir}  (每分片 {eps_per_shard} 盘 = {eps_per_shard * 2} 轨)")

        if total_shards > 0:
            pct = min(1.0, done_shards / total_shards)
            print(f"     分片进度: [{_bar(pct)}] {pct * 100:5.1f}%  ({done_shards} / {total_shards} shards)")
            print(f"     磁盘占用: {done_gb:.2f} GB / 预计 ~{est_total_gb:.1f} GB")

            if done_shards == 0:
                if len(sc2_procs) == 0:
                    print("     子状态  : ⏳ 正在执行 MPQ 预检审计 / .s2ma CDN 缓存预热（约 1~2 分钟后拉起 SC2 进程）")
                else:
                    first_wave_min = max(12, int(round(eps_per_shard * 1.0)))
                    print(
                        f"     子状态  : 🔥 第 1 波 {len(sc2_procs)} 个 SC2 正在满速跑前 {eps_per_shard} 盘/核！"
                        f"（单分片需跑满 {eps_per_shard} 盘才一起落盘，预计开始后 ~{first_wave_min}~{first_wave_min + 15} 分钟集中产出第一批分片）"
                    )
            else:
                # Estimate speed from wave completion
                # Note: workers run in parallel waves of min(n_workers, total_shards)
                rate_sh_per_sec = done_shards / max(1.0, etime)
                rem_shards = max(0, total_shards - done_shards)
                # Also check recent mtimes for instantaneous throughput when >= 10 shards done
                eta_sec = rem_shards / max(1e-6, rate_sh_per_sec)
                if done_shards >= 10:
                    mtimes = sorted(p.stat().st_mtime for p in shard_files)
                    span = mtimes[-1] - mtimes[0]
                    if span > 60:
                        inst_rate = (done_shards - 1) / span
                        # Blend overall and recent rate for stable ETA
                        blended = 0.5 * rate_sh_per_sec + 0.5 * inst_rate
                        eta_sec = rem_shards / max(1e-6, blended)
                print(
                    f"     平均速率: {rate_sh_per_sec * 60:.2f} shards/min ({rate_sh_per_sec * eps_per_shard * 60:.0f} 盘/min)  |  "
                    f"预计剩余: {_fmt_dur(eta_sec)}"
                )
        else:
            print(f"     已完成分片: {done_shards} ({done_gb:.2f} GB)")

    # 4. NAS Backup stage
    elif rsync_procs:
        pid, etime, cmd = rsync_procs[0]
        shm_cnt, shm_b = _dir_size_bytes(Path("/dev/shm/sc_rl_shards"), "shard_*.bin")
        print(f"  💾 当前阶段: 正在持久化备份分片 /dev/shm -> ByteNAS (已耗时 {_fmt_dur(etime)})")
        print(f"     源分片  : {shm_cnt} shards ({shm_b / (1024**3):.2f} GB)")
        print(f"     命令    : {cmd[:110]}")

    # 5. SL / RL Training stage
    elif sl_procs or rl_procs:
        kind = "Phase 1 SL (8×H100 DDP)" if sl_procs else "Phase 2 RL League"
        parent = max(sl_procs or rl_procs, key=lambda x: x[1])
        pid, etime, cmd = parent
        run_id = _extract_flag(cmd, "--run-id", "")
        print(f"  🚀 当前阶段: {kind} 训练中 [{run_id}] (已耗时 {_fmt_dur(etime)})")
        st_path = ROOT / "results" / run_id / "status.json" if run_id else None
        if st_path and st_path.exists():
            st = json.loads(st_path.read_text(encoding="utf-8"))
            step = int(st.get("step", 0) or 0)
            tot = int(st.get("total_steps", 0) or 0)
            pct = (step / tot) if tot > 0 else 0.0
            eta = ((tot - step) / (step / max(1.0, etime))) if step > 0 and tot > step else -1.0
            print(f"     训练进度: [{_bar(pct)}] {pct * 100:5.1f}%  ({step:,} / {tot:,} steps)")
            print(
                f"     最新指标: loss={st.get('loss')} | val={st.get('val_loss')} | "
                f"sps={st.get('steps_per_sec')} | 预计剩余: {_fmt_dur(eta)}"
            )
    else:
        print("  ✅ 当前无活跃的解压 / 解码 / 训练进程。")
        shm = Path("/dev/shm/sc_rl_shards")
        if (shm / "index.json").exists():
            idx = json.loads((shm / "index.json").read_text(encoding="utf-8"))
            print(
                f"     /dev/shm 已就绪: shards={idx.get('num_shards')} | "
                f"episodes={idx.get('total_episodes'):,} | steps={idx.get('total_steps'):,} | "
                f"size={idx.get('total_size_mb')} MB"
            )

    # Always show latest 3 lines of active tmux log if present
    log_cands = sorted((ROOT / "results").glob("tmux_*.log"), key=lambda p: p.stat().st_mtime, reverse=True) if (ROOT / "results").exists() else []
    if log_cands:
        latest_log = log_cands[0]
        lines = [ln for ln in latest_log.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()][-3:]
        if lines:
            print("-" * 80)
            print(f"  📄 最新日志 ({latest_log.name}):")
            for ln in lines:
                print(f"     {ln[:110]}")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Progress & ETA Monitor for sc-rl.")
    parser.add_argument("--watch", type=int, default=0, help="Auto-refresh interval in seconds (0 = one-shot)")
    parser.add_argument("--shard-dir", type=Path, default=None, help="Override shard output directory")
    args = parser.parse_args()

    storage_root = Path(os.environ.get("SC_RL_STORAGE", str(ROOT / "data")))
    if args.watch > 0:
        try:
            while True:
                os.system("clear")
                _print_snapshot(storage_root, args.shard_dir)
                print(f"(每 {args.watch} 秒自动刷新 · 按 Ctrl+C 退出监控，不影响后台任务)")
                time.sleep(args.watch)
        except KeyboardInterrupt:
            pass
    else:
        _print_snapshot(storage_root, args.shard_dir)


if __name__ == "__main__":
    main()
