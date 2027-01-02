"""Data download & replay manifest builder for sc-rl (All-Race SC-MoE-Former).

Verified public replay sources:
1. `sc2reset-hf` (DEFAULT): Kaszanas/SC2ReSet on Hugging Face (71 pro tournament .SC2Replay packs:
   IEM Katowice, WCS, DreamHack, GSL, HomeStory Cup — 6500+ MMR All-Race pro replays, zero password).
   Defaults to `--years 2019` to match Blizzard's official Linux headless SC2 binaries (4.8.2–4.10.0)
   and official Ladder2018/2019 map packs. Respects `HF_ENDPOINT` env var for fast mirrors.
2. `sc2reset-zenodo`: Official Zenodo archive of SC2ReSet (DOI 10.5281/zenodo.5575797, 57 packs).
3. `local`: Scan an existing directory of .SC2Replay files.
4. `synthetic`: Generate a balanced All-Race synthetic manifest for instant end-to-end smoke tests.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

ZENODO_RECORD_API = "https://zenodo.org/api/records/5575797"
HF_DATASET_ID = "Kaszanas/SC2ReSet"
BLIZZARD_OFFICIAL_PACKS = {
    "blizzard-3.16-pack1": (
        "3.16.1-Pack_1-fix.zip",
        "https://blzdistsc2-a.akamaihd.net/ReplayPacks/3.16.1-Pack_1-fix.zip",
        "iagreetotheeula",
    ),
    "blizzard-3.16-pack2": (
        "3.16.1-Pack_2.zip",
        "https://blzdistsc2-a.akamaihd.net/ReplayPacks/3.16.1-Pack_2.zip",
        "iagreetotheeula",
    ),
}


def _http_get_json(url: str, timeout: float = 20.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "sc-rl-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("wget"):
        cmd = ["wget", "-c", "--tries=3", "--timeout=30", "-O", str(dest), url]
        print(f"[download] {dest.name} <- {url}")
        subprocess.run(cmd, check=True)
        return
    if shutil.which("curl"):
        cmd = ["curl", "-fL", "-C", "-", "--retry", "3", "-o", str(dest), url]
        print(f"[download] {dest.name} <- {url}")
        subprocess.run(cmd, check=True)
        return
    print(f"[download] urllib {dest.name} <- {url}")
    urllib.request.urlretrieve(url, str(dest))


def _extract_zip(zip_path: Path, out_dir: Path, password: str | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if password and shutil.which("unzip"):
        subprocess.run(["unzip", "-P", password, "-o", "-q", str(zip_path), "-d", str(out_dir)], check=True)
        return
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
    except Exception:
        if shutil.which("unzip"):
            subprocess.run(["unzip", "-o", "-q", str(zip_path), "-d", str(out_dir)], check=True)
        else:
            raise


def _list_sc2reset_hf(year_prefixes: list[str], max_packs: int | None) -> list[tuple[str, str]]:
    hf_base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    meta = _http_get_json(f"{hf_base}/api/datasets/{HF_DATASET_ID}")
    files = [s["rfilename"] for s in meta.get("siblings", []) if s.get("rfilename", "").endswith(".zip")]
    if year_prefixes:
        files = [f for f in files if any(f.startswith(y) for y in year_prefixes)]
    files.sort(reverse=True)
    if max_packs is not None:
        files = files[:max_packs]
    return [(f, f"{hf_base}/datasets/{HF_DATASET_ID}/resolve/main/{f}") for f in files]


def _list_sc2reset_zenodo(year_prefixes: list[str], max_packs: int | None) -> list[tuple[str, str]]:
    meta = _http_get_json(ZENODO_RECORD_API)
    items = [(f["key"], f["links"]["self"]) for f in meta.get("files", []) if f.get("key", "").endswith(".zip")]
    if year_prefixes:
        items = [(k, u) for k, u in items if any(k.startswith(y) for y in year_prefixes)]
    items.sort(key=lambda x: x[0], reverse=True)
    if max_packs is not None:
        items = items[:max_packs]
    return items


def _normalize_race_label(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if s.startswith("z"):
        return "Zerg"
    if s.startswith("t"):
        return "Terran"
    if s.startswith("p"):
        return "Protoss"
    return "Unknown"


def _inspect_replay_header(replay_path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "path": str(replay_path.resolve()),
        "replay_id": hashlib.sha1(str(replay_path).encode("utf-8")).hexdigest()[:16],
        "size_bytes": replay_path.stat().st_size,
        "mmr": None,
        "races": None,
        "map_name": None,
        "duration_sec": None,
        "game_version": None,
        "base_build": None,
        "data_version": None,
    }
    # Fast path: pure-Python MPQ read of replay.gamemetadata.json via mpyq (bundled with pysc2)
    try:
        import mpyq  # type: ignore[import-not-found]

        archive = mpyq.MPQArchive(io.BytesIO(replay_path.read_bytes()))
        raw_json = archive.read_file(b"replay.gamemetadata.json")
        if raw_json:
            gm = json.loads(raw_json.decode("utf-8"))
            meta["map_name"] = gm.get("Title")
            gv = str(gm.get("GameVersion") or "")
            if gv:
                meta["game_version"] = ".".join(gv.split(".")[:3])
            bb = str(gm.get("BaseBuild") or "")
            if bb.startswith("Base") and bb[4:].isdigit():
                meta["base_build"] = int(bb[4:])
            elif gv and gv.split(".")[-1].isdigit():
                meta["base_build"] = int(gv.split(".")[-1])
            meta["data_version"] = gm.get("DataVersion")
            if gm.get("Duration") is not None:
                meta["duration_sec"] = int(gm["Duration"])
            players = gm.get("Players") or []
            if len(players) == 2:
                players_sorted = sorted(players, key=lambda p: int(p.get("PlayerID", 0)))
                meta["races"] = [
                    _normalize_race_label(p.get("AssignedRace") or p.get("SelectedRace"))
                    for p in players_sorted
                ]
                mmrs = [int(p.get("MMR") or 0) for p in players_sorted if int(p.get("MMR") or 0) > 0]
                meta["mmr"] = min(mmrs) if mmrs else None
                winners = [int(p.get("PlayerID", 0)) for p in players_sorted if str(p.get("Result", "")).lower() == "win"]
                meta["winner_player_id"] = winners[0] if len(winners) == 1 else None
            return meta
    except Exception:
        pass

    # Fallback: sc2reader if installed
    try:
        import sc2reader  # type: ignore[import-not-found]

        rep = sc2reader.load_replay(str(replay_path), load_level=2)
        if len(rep.players) == 2:
            races = [_normalize_race_label(getattr(p, "play_race", "Unknown")) for p in rep.players]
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
    shuffle_seed: int | None = None,
    allow_unknown_mmr: bool = False,
    balance_races: bool = False,
    races_filter: set[str] | None = None,
    require_base_build: int | None = None,
) -> dict[str, Any]:
    replays = sorted(replay_dir.rglob("*.SC2Replay"))
    if shuffle_seed is not None and len(replays) > 1:
        rng = random.Random(shuffle_seed)
        rng.shuffle(replays)

    # Parallel MPQ header scan when directory is large (60k replays -> ~4s on 32 cores)
    if len(replays) > 200:
        workers = min(32, os.cpu_count() or 4)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            infos = list(pool.map(_inspect_replay_header, replays, chunksize=64))
    else:
        infos = [_inspect_replay_header(rp) for rp in replays]

    eligible: list[dict[str, Any]] = []
    skipped_mmr = 0
    skipped_unknown_mmr = 0
    skipped_short = 0
    skipped_race = 0
    skipped_build = 0

    for info in infos:
        rs = info.get("races") or []
        if len(rs) != 2 or any(r not in ("Zerg", "Terran", "Protoss") for r in rs):
            skipped_race += 1
            continue
        if races_filter and not any(r in races_filter for r in rs):
            skipped_race += 1
            continue
        if require_base_build is not None and info.get("base_build") != require_base_build:
            skipped_build += 1
            continue
        if min_mmr > 0:
            if info["mmr"] is None:
                if not allow_unknown_mmr:
                    skipped_unknown_mmr += 1
                    continue
            elif info["mmr"] < min_mmr:
                skipped_mmr += 1
                continue
        if info["duration_sec"] is not None and info["duration_sec"] < min_duration_sec:
            skipped_short += 1
            continue
        if info["size_bytes"] < 15_000:
            skipped_short += 1
            continue
        eligible.append(info)

    if balance_races and max_replays is not None and len(eligible) > max_replays:
        # Greedily balance requested race perspectives (all 3 or subset from --races) toward 1:1(:1)!
        active_races = sorted(races_filter) if races_filter else ["Zerg", "Terran", "Protoss"]
        # Estimate target perspectives per active race
        est_persp_per_game = 2.0 if len(active_races) == 3 else (1.35 if len(active_races) == 2 else 1.0)
        target_per_race = max(1, int((max_replays * est_persp_per_game) / len(active_races)) + 1)
        r_counts: dict[str, int] = {r: 0 for r in active_races}
        kept: list[dict[str, Any]] = []
        overflow: list[dict[str, Any]] = []
        for info in eligible:
            if len(kept) >= max_replays:
                break
            rs = [r for r in (info.get("races") or []) if r in r_counts]
            if rs and all(r_counts[r] < target_per_race for r in rs):
                kept.append(info)
                for r in rs:
                    r_counts[r] += 1
            else:
                overflow.append(info)
        for info in overflow:
            if len(kept) >= max_replays:
                break
            kept.append(info)
    else:
        kept = eligible[:max_replays] if max_replays is not None else eligible

    version_counts: dict[str, int] = collections.Counter()
    race_perspectives: dict[str, int] = collections.Counter()
    for info in kept:
        if info.get("game_version") or info.get("base_build"):
            key = f"{info.get('game_version') or '?'}(Base{info.get('base_build') or '?'})"
            version_counts[key] += 1
        for r in info.get("races") or []:
            race_perspectives[r] += 1

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "total_scanned": len(replays),
        "eligible": len(eligible),
        "kept": len(kept),
        "skipped_mmr": skipped_mmr,
        "skipped_unknown_mmr": skipped_unknown_mmr,
        "skipped_short": skipped_short,
        "skipped_race": skipped_race,
        "skipped_build": skipped_build,
        "race_perspectives": dict(race_perspectives),
        "top_versions": dict(version_counts.most_common(10)),
        "manifest_path": str(manifest_path),
    }
    print(f"[manifest] {json.dumps(stats, ensure_ascii=False)}")
    return stats


def build_synthetic_manifest(manifest_path: Path, num_episodes: int = 60, maps: list[str] | None = None) -> dict[str, Any]:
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
    parser = argparse.ArgumentParser(description="Download verified StarCraft II .SC2Replay packs and build manifest.")
    parser.add_argument(
        "--source",
        choices=["blizzard-3.16-pack1", "blizzard-3.16-pack2", "sc2reset-hf", "sc2reset-zenodo", "local", "custom"],
        default="blizzard-3.16-pack1",
        help="Replay source: official zero-mod Blizzard 3.16.1 Pack 1 (2.6GB, ~60k games), Pack 2 (47GB), SC2ReSet, local, or custom",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw_replays"), help="Directory for raw replays")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"), help="Output manifest JSONL")
    parser.add_argument(
        "--years",
        type=str,
        default="2019",
        help="Comma-separated tournament years to fetch from SC2ReSet (2019 matches Linux SC2 4.8-4.10; empty=all)",
    )
    parser.add_argument("--max-packs", type=int, default=10, help="Max tournament zip packs to download (0=all)")
    parser.add_argument("--custom-url", type=str, default="", help="Custom zip URL when --source custom")
    parser.add_argument("--zip-password", type=str, default="", help="Optional zip password (e.g. iagreetotheeula)")
    parser.add_argument("--local-dir", type=Path, default=None, help="Existing directory of .SC2Replay files")
    parser.add_argument("--min-mmr", type=int, default=4200)
    parser.add_argument("--allow-unknown-mmr", action="store_true", help="Keep replays with missing MMR metadata (default: reject when min-mmr > 0)")
    parser.add_argument("--balance-races", action="store_true", help="Greedily balance Zerg/Terran/Protoss perspectives toward 1:1:1 when --max-replays caps eligible pool")
    parser.add_argument(
        "--races",
        type=str,
        default="",
        help="Optional comma-separated race filter (e.g. 'zerg,protoss' for Gate 1 fast micro-bench)",
    )
    parser.add_argument(
        "--require-base-build",
        type=int,
        default=None,
        help="Optional strict SC2 BaseBuild filter (e.g. 55958 for pure 3.16.1)",
    )
    parser.add_argument("--min-duration-sec", type=int, default=180)
    parser.add_argument("--max-replays", type=int, default=None, help="Cap kept replays (0 or omit = all)")
    parser.add_argument("--shuffle-seed", type=int, default=42, help="Shuffle replay scan order before --max-replays cap")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic All-Race manifest for smoke tests")
    parser.add_argument("--synthetic-episodes", type=int, default=60)
    args = parser.parse_args()

    if args.synthetic:
        build_synthetic_manifest(args.manifest, num_episodes=args.synthetic_episodes)
        return

    replay_root = args.local_dir if args.local_dir is not None else args.out_dir
    replay_root.mkdir(parents=True, exist_ok=True)
    years = [y.strip() for y in args.years.split(",") if y.strip()]
    max_packs = None if args.max_packs <= 0 else args.max_packs
    max_replays = None if (args.max_replays is None or args.max_replays <= 0) else args.max_replays

    scan_root = replay_root
    if args.source in BLIZZARD_OFFICIAL_PACKS:
        fname, url, pwd = BLIZZARD_OFFICIAL_PACKS[args.source]
        zip_file = replay_root / "zips" / fname
        extract_dir = replay_root / args.source.replace("-", "_")
        if not extract_dir.exists() or not any(extract_dir.rglob("*.SC2Replay")):
            _download_file(url, zip_file)
            print(f"[download] Extracting {fname} -> {extract_dir} (this may take 1-2 min for 60k replays)...")
            _extract_zip(zip_file, extract_dir, password=pwd)
        else:
            print(f"[download] Cached official pack: {extract_dir}")
        scan_root = extract_dir
    elif args.source == "custom":
        if not args.custom_url:
            raise ValueError("--custom-url is required when --source custom")
        archive = replay_root / "custom_replays.zip"
        _download_file(args.custom_url, archive)
        _extract_zip(archive, replay_root / "custom", password=args.zip_password or None)
    elif args.source in ("sc2reset-hf", "sc2reset-zenodo"):
        try:
            packs = (
                _list_sc2reset_hf(years, max_packs)
                if args.source == "sc2reset-hf"
                else _list_sc2reset_zenodo(years, max_packs)
            )
        except Exception as exc:
            fallback = "sc2reset-zenodo" if args.source == "sc2reset-hf" else "sc2reset-hf"
            print(f"[download] Primary source {args.source} failed ({exc}); falling back to {fallback}...")
            packs = (
                _list_sc2reset_zenodo(years, max_packs)
                if fallback == "sc2reset-zenodo"
                else _list_sc2reset_hf(years, max_packs)
            )

        print(f"[download] Selected {len(packs)} pro tournament replay pack(s) (years={years or 'all'})")
        for fname, url in packs:
            zip_file = replay_root / "zips" / fname
            extract_dir = replay_root / Path(fname).stem
            if not extract_dir.exists() or not any(extract_dir.rglob("*.SC2Replay")):
                _download_file(url, zip_file)
                _extract_zip(zip_file, extract_dir)
            else:
                print(f"[download] Cached: {extract_dir}")

    races_filter: set[str] | None = None
    if args.races.strip():
        races_filter = {_normalize_race_label(tok) for tok in args.races.split(",") if tok.strip()}
        races_filter.discard("Unknown")
        if not races_filter:
            races_filter = None

    stats = build_manifest_from_dir(
        replay_dir=scan_root,
        manifest_path=args.manifest,
        min_mmr=args.min_mmr,
        min_duration_sec=args.min_duration_sec,
        max_replays=max_replays,
        shuffle_seed=args.shuffle_seed if max_replays is not None else None,
        allow_unknown_mmr=bool(args.allow_unknown_mmr),
        balance_races=bool(args.balance_races),
        races_filter=races_filter,
        require_base_build=args.require_base_build,
    )
    if stats["kept"] == 0:
        print(
            "Warning: 0 replays found. Try --source sc2reset-zenodo, --years '' (all years), "
            "--local-dir <path>, or --synthetic.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
