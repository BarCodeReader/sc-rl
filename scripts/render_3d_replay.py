"""3D Real Game UI & High-Res 2D Battle MP4 Recorder for SC-RL Highlight Replays.

Why two recording paths?
  1. Linux Headless 8xH100 nodes run Blizzard's headless `SC2_x64` engine (no 3D GPU renderer).
     During Self-Play, `rl_league_train.py` automatically curates:
       - `results/replays_2d/*.json`          -> Interactive 2D God-View / Fog-of-War Web Replay
       - `results/sc2_replays/<run>/`         -> Curated native `.SC2Replay` files + `replay_catalog.json`
  2. To record REAL 3D StarCraft II Game UI MP4 videos for the website's top 3D Theater (`videos/*.mp4`):
     Copy the curated `.SC2Replay` files to any macOS/Windows machine with StarCraft II installed
     and run this script to launch SC2 3D replay playback + ffmpeg capture + manifest registration!

Usage:
  # List all curated highlight .SC2Replay files from a Self-Play run:
  python3 scripts/render_3d_replay.py --list --run-id rl_selfplay_v1_from_v4

  # Record real 3D StarCraft II client gameplay on macOS / Windows into videos/ & update manifest:
  python3 scripts/render_3d_replay.py \
      --replay results/sc2_replays/rl_selfplay_v1_from_v4/epic_comeback_u002000_g0412_ZvT_victory.SC2Replay \
      --slot-id rl_epic_comeback \
      --title "RL Self-Play 惊天大翻盘（ZvT 3D 实机）" \
      --duration 90

  # Register an already-recorded MP4 (e.g. from OBS / QuickTime) into videos/manifest.json & rebuild HTML:
  python3 scripts/render_3d_replay.py --register videos/my_3d_match.mp4 --slot-id rl_milestone_1 --title "Phase 2 里程碑实机"
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
VIDEOS_DIR = ROOT / "videos"
MANIFEST_PATH = VIDEOS_DIR / "manifest.json"


def _find_sc2_desktop_app() -> Path | None:
    sys_name = platform.system()
    if sys_name == "Darwin":
        cands = [
            Path("/Applications/StarCraft II/StarCraft II.app"),
            Path.home() / "Applications/StarCraft II/StarCraft II.app",
        ]
        for c in cands:
            if c.exists():
                return c
    elif sys_name == "Windows":
        for c in (
            Path("C:/Program Files (x86)/StarCraft II/Support64/SC2Switcher_x64.exe"),
            Path("C:/Program Files/StarCraft II/Support64/SC2Switcher_x64.exe"),
        ):
            if c.exists():
                return c
    return None


def list_curated_replays(run_id: str | None = None) -> None:
    base = RESULTS_DIR / "sc2_replays"
    if not base.exists():
        print(f"No curated .SC2Replay directory found at {base}")
        return
    dirs = [base / run_id] if run_id else sorted([d for d in base.iterdir() if d.is_dir()])
    for d in dirs:
        cat_path = d / "replay_catalog.json"
        if not cat_path.exists():
            continue
        cat = json.loads(cat_path.read_text(encoding="utf-8"))
        replays = cat.get("replays", [])
        print(f"\n=== Curated .SC2Replay Highlights: {d.name} ({len(replays)} files) ===")
        for idx, r in enumerate(replays, 1):
            cb = " [COMEBACK!]" if r.get("is_comeback") else ""
            print(
                f"  {idx:>2d}. [{r.get('tag')}] {r.get('file')} | "
                f"{r.get('matchup')} vs {r.get('opponent_id')} ({r.get('outcome')}) | "
                f"u={r.get('update')} Elo={r.get('main_elo')} clash={r.get('total_clash_value')}{cb}"
            )


def register_video_in_manifest(
    mp4_path: Path,
    slot_id: str,
    title: str,
    matchup: str = "All-Race",
    phase: str = "Phase 2 · Self-Play RL",
    summary: str = "",
) -> None:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    target = VIDEOS_DIR / mp4_path.name
    if mp4_path.resolve() != target.resolve():
        shutil.copy2(mp4_path, target)

    manifest: list[dict[str, Any]] = []
    if MANIFEST_PATH.exists():
        try:
            loaded = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                manifest = loaded
            elif isinstance(loaded, dict) and isinstance(loaded.get("videos"), list):
                manifest = loaded["videos"]
        except Exception:
            manifest = []

    entry = {
        "id": slot_id,
        "title": title,
        "phase": phase,
        "matchup": matchup,
        "file": target.name,
        "path": f"../videos/{target.name}",
        "recorded": True,
        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "summary": summary or f"真实 3D StarCraft II 引擎录制 ({target.name})",
    }
    manifest = [m for m in manifest if m.get("id") != slot_id]
    manifest.insert(0, entry)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[render_3d] Registered {target.name} in {MANIFEST_PATH}")

    # Auto-rebuild web/report_data.js so HTML immediately mounts the new 3D MP4
    build_script = ROOT / "scripts/build_report.py"
    if build_script.exists():
        subprocess.run([sys.executable, str(build_script)], check=False)


def record_desktop_3d(
    replay_path: Path,
    out_mp4: Path,
    duration_sec: int,
    fps: int = 30,
    screen_index: str = "1",
    wait_launch_sec: int = 12,
) -> None:
    if not replay_path.exists():
        raise FileNotFoundError(f"Replay not found: {replay_path}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("`ffmpeg` not found in PATH! Install via `brew install ffmpeg` (macOS) or winget/choco (Windows).")

    sys_name = platform.system()
    sc2_app = _find_sc2_desktop_app()
    if sc2_app is None:
        print(
            "[render_3d] WARNING: StarCraft II desktop client not auto-detected.\n"
            f"  Please double-click {replay_path} manually in StarCraft II, then press Enter to start {duration_sec}s ffmpeg capture."
        )
        input()
    else:
        print(f"[render_3d] Launching 3D StarCraft II client on {replay_path.name} ...")
        if sys_name == "Darwin":
            subprocess.Popen(["open", "-a", str(sc2_app), str(replay_path.resolve())])
        elif sys_name == "Windows":
            subprocess.Popen([str(sc2_app), str(replay_path.resolve())])
        print(f"[render_3d] Waiting {wait_launch_sec}s for 3D map load (switch to full-screen / press D for production tab)...")
        time.sleep(wait_launch_sec)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if sys_name == "Darwin":
        cmd = [
            ffmpeg_bin, "-y",
            "-f", "avfoundation",
            "-framerate", str(fps),
            "-capture_cursor", "0",
            "-i", f"{screen_index}:none",
            "-t", str(duration_sec),
            "-vf", "scale=1280:-2",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ]
    elif sys_name == "Windows":
        cmd = [
            ffmpeg_bin, "-y",
            "-f", "gdigrab",
            "-framerate", str(fps),
            "-i", "desktop",
            "-t", str(duration_sec),
            "-vf", "scale=1280:-2",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ]
    else:
        raise RuntimeError(
            "Headless Linux cannot render StarCraft II's 3D DirectX/Metal UI directly. "
            "Copy the curated `.SC2Replay` from `results/sc2_replays/` to your macOS/Windows machine and run this script there!"
        )

    print(f"[render_3d] Recording {duration_sec}s @ {fps}fps -> {out_mp4} ...")
    subprocess.run(cmd, check=True)
    print(f"[render_3d] Done! Saved web-ready 3D MP4: {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record & register real 3D StarCraft II MP4 videos from curated .SC2Replays.")
    parser.add_argument("--list", action="store_true", help="List curated .SC2Replay highlights")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--replay", type=Path, default=None, help="Path to a .SC2Replay file to record in 3D")
    parser.add_argument("--register", type=Path, default=None, help="Register an existing MP4 directly into videos/manifest.json")
    parser.add_argument("--slot-id", type=str, default="rl_selfplay_highlight")
    parser.add_argument("--title", type=str, default="Phase 2 Self-Play 3D 实机录像")
    parser.add_argument("--matchup", type=str, default="ZvT")
    parser.add_argument("--summary", type=str, default="")
    parser.add_argument("--duration", type=int, default=90, help="Recording duration in seconds")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--screen-index", type=str, default="1", help="macOS avfoundation screen index (run `ffmpeg -f avfoundation -list_devices true -i \"\"` to check)")
    parser.add_argument("--wait-sec", type=int, default=12)
    args = parser.parse_args()

    if args.list:
        list_curated_replays(args.run_id)
        return

    if args.register is not None:
        register_video_in_manifest(args.register, args.slot_id, args.title, args.matchup, summary=args.summary)
        return

    if args.replay is not None:
        out_mp4 = VIDEOS_DIR / f"{args.slot_id}.mp4"
        record_desktop_3d(args.replay, out_mp4, duration_sec=args.duration, fps=args.fps, screen_index=args.screen_index, wait_launch_sec=args.wait_sec)
        register_video_in_manifest(out_mp4, args.slot_id, args.title, args.matchup, summary=args.summary)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
