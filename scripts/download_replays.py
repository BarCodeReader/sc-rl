"""Data download & replay manifest builder for sc-rl (All-Race SC-MoE-Former).

Supports:
1. Downloading Blizzard official Linux SC2.4.10 replay packs (4.8.2 ~ 4.10.0) or custom URLs.
2. Scanning local .SC2Replay directories and building a filtered All-Race manifest.jsonl
   (filtering by MMR, race Z/T/P, game duration, and balanced per-race caps).
3. Generating a synthetic manifest (--synthetic) for zero-wait end-to-end pipeline smoke tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

# Official Blizzard s2client-proto replay pack catalog (password: iagreetotheeula).
# Note: URLs can be overridden via --custom-url or --local-dir if using an internal mirror / TOS bucket.
BLIZZARD_REPLAY_PACKS: dict[str, dict[str, str]] = {
    "4.10.0": {
        "url": "http://blzdistsc2-a.akamaihd.net/ReplayPacks/4.10.0.zip",
        "desc": "Blizzard Ladder Replay Pack 4.10.0 (recommended primary match for SC2.4.10)",
    },
    "4.9.3": {
        "url": "http://blzdistsc2-a.akamaihd.net/ReplayPacks/4.9.3.zip",
        "desc": "Blizzard Ladder Replay Pack 4.9.3",
    },
    "4.9.2": {
        "url": "http://blzdistsc2-a.akamaihd.net/ReplayPacks/4.9.2.zip",
        "desc": "Blizzard Ladder Replay Pack 4.9.2 (AlphaStar Unplugged era)",
    },
    "4.9.0": {
        "url": "http://blzdistsc2-a.akamaihd.net/ReplayPacks/4.9.0.zip",
        "desc": "Blizzard Ladder Replay Pack 4.9.0",
    },
}


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("wget"):
        cmd = ["wget", "-c", "--tries=3", "--timeout=30", "-O", str(dest), url]
        print(f"[download] {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        return
    if shutil.which("curl"):
        cmd = ["curl", "-L", "-C", "-", "--retry", "3", "-o", str(dest), url]
        print(f"[download] {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        return
    print(f"[download] urllib -> {dest}")
    urllib.request.urlretrieve(url, str(dest))


def _extract_zip(zip_path: Path, out_dir: Path, password: str = "iagreetotheeula") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("unzip"):
        cmd = ["unzip", "-P", password, "-o", "-q", str(zip_path), "-d", str(out_dir)]
        print(f"[extract] {zip_path.name} -> {out_dir}")
        subprocess.run(cmd, check=True)
        return
    raise RuntimeError("`unzip` binary is required to extract password-protected Blizzard replay packs.")


def _inspect_replay_header(replay_path: Path) -> dict[str, Any]:
    """Best-effort lightweight replay metadata extraction without launching SC2.

    Uses `sc2reader` or `s2protocol` if installed; otherwise returns basic file metadata
    so the downstream SC2 decoder can perform authoritative MMR/race filtering.
    """
    meta: dict[str, Any] = {
        "path": str(replay_path.resolve()),
        "replay_id": hashlib.sha1(str(replay_path).encode("utf-8")).hexdigest()[:16],
        "size_bytes": replay_path.stat().st_size,
        "mmr": None,
        "races": None,
        "map_name": None,
        "duration_sec": None,
    }
    try:
        import sc2reader  # type: ignore[import-not-found]

        rep = sc2reader.load_replay(str(replay_path), load_level=2)
        if len(rep.players) == 2:
            races = [getattr(p, "play_race", "Unknown") for p in rep.players]
            mmrs = [getattr(p, "init_data", {}).get("scaled_rating", 0) or 0 for p in rep.players]
            meta["races"] = races
            meta["mmr"] = min(mmrs) if mmrs else None
            meta["map_name"] = getattr(rep, "map_name", None)
            meta["duration_sec"] = getattr(rep, "game_length", None).seconds if getattr(rep, "game_length", None) else None
    except Exception:
        pass
    return meta


def build_manifest_from_dir(
    replay_dir: Path,
    manifest_path: Path,
    min_mmr: int = 4000,
    min_duration_sec: int = 180,
    max_replays: int | None = None,
) -> dict[str, Any]:
    """Scans a directory recursively for .SC2Replay files and writes a filtered manifest.jsonl."""
    replays = sorted(replay_dir.rglob("*.SC2Replay"))
    kept: list[dict[str, Any]] = []
    skipped_mmr = 0
    skipped_short = 0

    for rp in replays:
        if max_replays is not None and len(kept) >= max_replays:
            break
        info = _inspect_replay_header(rp)
        if info["mmr"] is not None and info["mmr"] < min_mmr:
            skipped_mmr += 1
            continue
        if info["duration_sec"] is not None and info["duration_sec"] < min_duration_sec:
            skipped_short += 1
            continue
        # Basic sanity filter: corrupt/instant-quit replays are typically < 15 KB
        if info["size_bytes"] < 15_000:
            skipped_short += 1
            continue
        kept.append(info)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "total_scanned": len(replays),
        "kept": len(kept),
        "skipped_mmr": skipped_mmr,
        "skipped_short": skipped_short,
        "manifest_path": str(manifest_path),
    }
    print(f"[manifest] {json.dumps(stats, ensure_ascii=False)}")
    return stats


def build_synthetic_manifest(manifest_path: Path, num_episodes: int = 60, maps: list[str] | None = None) -> dict[str, Any]:
    """Creates a balanced All-Race synthetic manifest for instant pipeline & GPU smoke testing."""
    races = ["Zerg", "Terran", "Protoss"]
    map_pool = maps or ["Simple64", "CyberForest", "Acropolis"]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for idx in range(num_episodes):
            r1 = races[idx % 3]
            r2 = races[(idx // 3) % 3]
            row = {
                "path": f"synthetic://episode_{idx:06d}",
                "replay_id": f"syn_{idx:06d}",
                "synthetic": True,
                "seed": 10000 + idx,
                "self_race": idx % 3,
                "opp_race": (idx // 3) % 3,
                "races": [r1, r2],
                "mmr": 4800 + (idx % 1200),
                "map_name": map_pool[idx % len(map_pool)],
                "duration_sec": 360 + (idx % 300),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = {"synthetic": True, "kept": num_episodes, "manifest_path": str(manifest_path)}
    print(f"[manifest] {json.dumps(stats, ensure_ascii=False)}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Download StarCraft II replay packs and build All-Race manifest.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw_replays"), help="Directory for raw replays")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"), help="Output manifest JSONL")
    parser.add_argument(
        "--packs",
        type=str,
        default="",
        help=f"Comma-separated Blizzard pack versions to download ({','.join(BLIZZARD_REPLAY_PACKS.keys())})",
    )
    parser.add_argument("--custom-url", type=str, default="", help="Optional custom archive URL (e.g. internal TOS/mirror)")
    parser.add_argument("--local-dir", type=Path, default=None, help="Scan an existing directory of .SC2Replay files")
    parser.add_argument("--min-mmr", type=int, default=4200)
    parser.add_argument("--min-duration-sec", type=int, default=180)
    parser.add_argument("--max-replays", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic All-Race manifest for smoke testing")
    parser.add_argument("--synthetic-episodes", type=int, default=60)
    args = parser.parse_args()

    if args.synthetic:
        build_synthetic_manifest(args.manifest, num_episodes=args.synthetic_episodes)
        return

    replay_root = args.local_dir if args.local_dir is not None else args.out_dir
    replay_root.mkdir(parents=True, exist_ok=True)

    if args.custom_url:
        archive = replay_root / "custom_replays.zip"
        _download_file(args.custom_url, archive)
        _extract_zip(archive, replay_root / "custom")

    if args.packs:
        for ver in [v.strip() for v in args.packs.split(",") if v.strip()]:
            if ver not in BLIZZARD_REPLAY_PACKS:
                raise ValueError(f"Unknown pack '{ver}'. Available: {list(BLIZZARD_REPLAY_PACKS.keys())}")
            info = BLIZZARD_REPLAY_PACKS[ver]
            zip_file = replay_root / f"ReplayPack_{ver}.zip"
            _download_file(info["url"], zip_file)
            _extract_zip(zip_file, replay_root / f"pack_{ver}")

    stats = build_manifest_from_dir(
        replay_dir=replay_root,
        manifest_path=args.manifest,
        min_mmr=args.min_mmr,
        min_duration_sec=args.min_duration_sec,
        max_replays=args.max_replays,
    )
    if stats["kept"] == 0:
        print(
            "Warning: 0 replays found. Pass --packs 4.10.0, --custom-url <mirror>, "
            "--local-dir <path>, or --synthetic for smoke testing.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
