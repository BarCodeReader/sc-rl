"""160-Core Parallel Replay Decoder & LZ4 Shard Preparation Script for 8xH100 + 1.6TB RAM.

Reads `manifest.jsonl` produced by `scripts/download_replays.py`, audits replays in pure Python
via MPQ (`replay.gamemetadata.json`), matches each replay's map name against local `.SC2Map`
archives under `$SC2PATH/Maps/`, and passes `map_data` directly into `RequestStartReplay` —
completely bypassing `controller.replay_info()` and headless Linux `Battle.net/Cache/*.s2ma`
lookup failures. Supports multiple installed SC2 `Versions/Base*` builds automatically.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.models import SCMoEFormerConfig
from data.shard_dataset import (
    compress_bytes,
    make_synthetic_episode,
    serialize_episode,
    write_shard,
    write_shard_streaming,
)
from envs.protocol import Race
from envs.raw_extractor import RawSC2Extractor

# Official Blizzard Linux headless SC2 builds (from Blizzard/s2client-proto + pysc2 lib.VERSIONS)
BASE_BUILD_TO_LINUX_PKG: dict[int, str] = {
    55958: "3.16.1",
    56787: "3.17",
    59587: "4.0.2",
    60321: "4.1.2.60604_2018_05_16",
    67926: "4.6.1.68195",
    69232: "4.6.2.69232",
    70154: "4.7.1",
    71663: "4.8.2",
    72282: "4.8.3",
    73286: "4.8.4",
    73620: "4.8.6",
    74071: "4.9.0",
    74456: "4.9.1",
    74741: "4.9.2",
    75025: "4.9.3",
    75689: "4.10",
}

BASE_BUILD_TO_PYSC2_VER: dict[int, str] = {
    55958: "3.16.1",
    56787: "3.17.0",
    59587: "4.0.2",
    60321: "4.1.2",
    67926: "4.6.1",
    69232: "4.6.2",
    70154: "4.7.1",
    71663: "4.8.2",
    72282: "4.8.3",
    73286: "4.8.4",
    73620: "4.8.6",
    74071: "4.9.0",
    74456: "4.9.1",
    74741: "4.9.2",
    75025: "4.9.3",
    75689: "4.10.0",
}

_MAP_SUFFIX_RE = re.compile(r"(ladderedition|ladder|edition|aie|wcs|gsl|le|te|pro|tl)+$")

# Localized (Korean / Chinese / European) Blizzard 2018-2019 Ladder map title aliases -> English stem
LOCALIZED_MAP_ALIASES: dict[str, str] = {
    "카이로스 정션": "kairosjunction",
    "사이버 포레스트": "cyberforest",
    "포트 알렉산더": "portaleksander",
    "뉴 리퍼그넌시": "newrepugnancy",
    "킹스 코브": "kingscove",
    "오토메이턴": "automaton",
    "아크로폴리스": "acropolis",
    "썬더버드": "thunderbird",
    "트라이튼": "triton",
    "윈터스 게이트": "wintersgate",
    "월드 오브 슬리퍼스": "worldofsleepers",
    "디스코 블러드배스": "discobloodbath",
    "에페메론": "ephemeron",
    "터보 크루즈 '84": "turbocruise84",
    "이어 제로": "yearzero",
    "블루시프트": "blueshift",
    "세룰리안 폴": "ceruleanfall",
    "파라사이트": "parasite",
    "스테이시스": "stasis",
    "프랙처": "fracture",
    "드림캐처": "dreamcatcher",
    "로스트 앤 파운드": "lostandfound",
    "카탈리스트": "catalyst",
    "애시드 플랜트": "acidplant",
    "다크니스 생츄어리": "darknesssanctuary",
    "凯罗斯交界处": "kairosjunction",
    "赛博森林": "cyberforest",
    "亚历山大港": "portaleksander",
    "新厌恶": "newrepugnancy",
    "国王海湾": "kingscove",
    "自动机": "automaton",
    "卫城": "acropolis",
    "雷鸟": "thunderbird",
    "海卫一": "triton",
    "冬之门": "wintersgate",
    "沉睡者世界": "worldofsleepers",
    "迪斯科血浴": "discobloodbath",
    "朝生暮死": "ephemeron",
    "涡轮巡航'84": "turbocruise84",
    "零年": "yearzero",
}


def _ensure_absl_flags_parsed() -> None:
    """pysc2 accesses absl.flags.FLAGS inside run_configs.get(); parse once per worker."""
    try:
        from absl import flags

        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["prepare_dataset"])
    except Exception:
        pass


def race_from_str(raw: Any) -> Race:
    s = str(raw or "").strip().lower()
    if s.startswith("z"):
        return Race.ZERG
    if s.startswith("t"):
        return Race.TERRAN
    if s.startswith("p"):
        return Race.PROTOSS
    return Race.ZERG


def normalize_map_name(name: str) -> tuple[str, str]:
    """Returns (full_alnum_key, suffix_stripped_key) for fuzzy SC2 map matching."""
    ascii_str = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    full_key = re.sub(r"[^a-z0-9]+", "", ascii_str.lower())
    stem_key = _MAP_SUFFIX_RE.sub("", full_key) or full_key
    return full_key, stem_key


def build_local_map_index(sc2_path: Path, extra_maps_dir: Path | None = None) -> dict[str, Path]:
    """Scans `$SC2PATH/Maps` (and optional extra dir) for all `.SC2Map` files."""
    index: dict[str, Path] = {}
    roots = [sc2_path / "Maps"]
    if extra_maps_dir is not None:
        roots.append(extra_maps_dir)

    for root in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() == ".sc2map":
                full_key, stem_key = normalize_map_name(p.stem)
                if full_key:
                    index.setdefault(full_key, p)
                if stem_key:
                    index.setdefault(stem_key, p)
    return index


def match_local_map(map_title: str | None, map_index: dict[str, Path]) -> Path | None:
    """Matches a replay's `Title` (including Korean/Chinese localized titles) to a local `.SC2Map`."""
    if not map_title or not map_index:
        return None
    for alias, en_key in LOCALIZED_MAP_ALIASES.items():
        if alias in map_title:
            if en_key in map_index:
                return map_index[en_key]
    full_key, stem_key = normalize_map_name(map_title)
    if full_key in map_index:
        return map_index[full_key]
    if stem_key in map_index:
        return map_index[stem_key]
    if len(stem_key) >= 6:
        candidates = [
            path
            for key, path in map_index.items()
            if len(key) >= 6 and (stem_key in key or key in stem_key)
        ]
        # Deduplicate paths; accept if unambiguous
        unique_paths = list(dict.fromkeys(candidates))
        if len(unique_paths) == 1:
            return unique_paths[0]
    return None


def _find_sc2_roots_under(candidate: Path) -> list[Path]:
    """Finds actual StarCraftII roots (dirs containing `Versions/`) up to 2 levels under `candidate`.

    Handles both flat layouts (`.../StarCraftII/Versions/Base*`) and Blizzard's nested 4.8-4.9
    zip layout (`.../StarCraftII_4.8.3/SC2.4.8.3/StarCraftII/Versions/Base*`).
    """
    found: list[Path] = []
    if not candidate.exists() or not candidate.is_dir():
        return found
    if (candidate / "Versions").is_dir():
        found.append(candidate)
        return found
    try:
        for child in sorted(candidate.iterdir()):
            if not child.is_dir():
                continue
            if (child / "Versions").is_dir():
                found.append(child)
            elif (child / "StarCraftII" / "Versions").is_dir():
                found.append(child / "StarCraftII")
    except PermissionError:
        pass
    return found


def discover_installed_sc2_builds(sc2_path: Path) -> dict[int, Path]:
    """Discovers all installed `BaseXXXXX` builds across `$SC2PATH`, `${SC2PATH}_*`, `SC2.*`, and `SC2_EXTRA_ROOTS`.

    Returns a mapping `base_build -> sc2_install_root` so each build launches against its own
    isolated CASC `SC2Data` directory without version conflicts.
    """
    builds: dict[int, Path] = {}
    candidates: list[Path] = [sc2_path]
    parent = sc2_path.parent
    if parent.exists():
        prefix = f"{sc2_path.name}_"
        for sib in sorted(parent.iterdir()):
            if sib.is_dir() and (sib.name.startswith(prefix) or sib.name.startswith("SC2.")):
                candidates.append(sib)
    extra_env = os.environ.get("SC2_EXTRA_ROOTS", "")
    for raw in extra_env.split(":"):
        raw = raw.strip()
        if raw:
            candidates.append(Path(raw))

    sc2_roots: list[Path] = []
    seen: set[Path] = set()
    for cand in candidates:
        for root in _find_sc2_roots_under(cand):
            resolved = root.resolve()
            if resolved not in seen:
                seen.add(resolved)
                sc2_roots.append(root)

    for root in sc2_roots:
        versions_dir = root / "Versions"
        found_with_bin = False
        for child in sorted(versions_dir.iterdir()):
            if child.is_dir() and child.name.startswith("Base") and child.name[4:].isdigit():
                bin_x64 = child / "SC2_x64"
                if bin_x64.exists():
                    if not os.access(bin_x64, os.X_OK):
                        try:
                            bin_x64.chmod(bin_x64.stat().st_mode | 0o111)
                        except OSError:
                            pass
                    builds.setdefault(int(child.name[4:]), root)
                    found_with_bin = True
                elif (child / "SC2.app").exists():
                    builds.setdefault(int(child.name[4:]), root)
                    found_with_bin = True
        if not found_with_bin:
            for child in sorted(versions_dir.iterdir()):
                if child.is_dir() and child.name.startswith("Base") and child.name[4:].isdigit():
                    builds.setdefault(int(child.name[4:]), root)
    return builds


_S2MA_HANDLE_RE = re.compile(rb"s2ma(.{4})(.{32})", re.S)
_S2MA_MPQ_FILES = (
    b"replay.details",
    b"replay.details.backup",
    b"replay.initData",
    b"replay.initData.backup",
)


def extract_s2ma_handles_from_bytes(replay_bytes: bytes) -> list[tuple[str, str]]:
    """Extracts all unique (region, sha256_hex) `.s2ma` map/mod cache handles from a replay MPQ."""
    try:
        import mpyq  # type: ignore[import-not-found]
    except ImportError:
        return []
    try:
        arc = mpyq.MPQArchive(io.BytesIO(replay_bytes))
        blob = b"".join(arc.read_file(fn) or b"" for fn in _S2MA_MPQ_FILES)
    except Exception:
        return []
    found: dict[str, str] = {}
    for m in _S2MA_HANDLE_RE.finditer(blob):
        reg = m.group(1).strip(b"\x00").decode("ascii", "ignore").lower()
        h = m.group(2).hex()
        if h not in found:
            found[h] = reg if reg in ("us", "eu", "kr") else "us"
    return [(reg, h) for h, reg in found.items()]


def _extract_s2ma_handles_from_path(path_str: str) -> list[tuple[str, str]]:
    try:
        return extract_s2ma_handles_from_bytes(Path(path_str).read_bytes())
    except Exception:
        return []


def ensure_shared_s2ma_cache_links(primary_sc2_path: Path, installed_roots: list[Path]) -> Path:
    """Creates one shared `Battle.net/Cache` and links both `Battle.net/Cache` and `Battle.net\\Cache` across all SC2 installs."""
    shared_cache = primary_sc2_path / "Battle.net" / "Cache"
    shared_cache.mkdir(parents=True, exist_ok=True)
    all_roots = list(dict.fromkeys([primary_sc2_path, *installed_roots]))
    for root in all_roots:
        if not root.exists():
            continue
        bnet_cache = root / "Battle.net" / "Cache"
        if root.resolve() != primary_sc2_path.resolve():
            bnet_cache.parent.mkdir(parents=True, exist_ok=True)
            if bnet_cache.exists() and not bnet_cache.is_symlink():
                # Merge any pre-existing cached .s2ma files into shared_cache
                for f in bnet_cache.rglob("*.s2ma"):
                    rel = f.relative_to(bnet_cache)
                    dst = shared_cache / rel
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, dst)
                shutil.rmtree(bnet_cache)
            if not bnet_cache.exists() and not bnet_cache.is_symlink():
                bnet_cache.symlink_to(shared_cache)
        # Linux SC2 binaries can look up literal `Battle.net\Cache` path
        bs_link = root / "Battle.net\\Cache"
        if not bs_link.exists() and not bs_link.is_symlink():
            try:
                bs_link.symlink_to(shared_cache)
            except OSError:
                pass
    return shared_cache


def _download_one_s2ma(args_tuple: tuple[str, str, Path]) -> str:
    reg, h, shared_cache = args_tuple
    dst = shared_cache / h[:2] / h[2:4] / f"{h}.s2ma"
    if dst.exists() and dst.stat().st_size > 0:
        return "cached"
    dst.parent.mkdir(parents=True, exist_ok=True)
    regions = list(dict.fromkeys([reg if reg in ("us", "eu", "kr") else "us", "us", "kr", "eu"]))
    for r in regions:
        url = f"https://{r}-s2-depot.classic.blizzard.com/{h}.s2ma"
        tmp = dst.with_suffix(".s2ma.tmp")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sc-rl-s2ma-seeder/1.0"})
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                data = resp.read()
            if data:
                tmp.write_bytes(data)
                tmp.replace(dst)
                return "downloaded"
        except Exception:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    return "failed"


def seed_s2ma_cache_for_entries(entries: list[dict[str, Any]], shared_cache: Path) -> dict[str, int]:
    """Scans all ready replays for `.s2ma` handles and concurrently downloads missing map/mod archives."""
    t0 = time.perf_counter()
    paths = [str(e["path"]) for e in entries]
    unique_handles: dict[str, str] = {}
    if len(paths) > 100:
        workers = min(32, os.cpu_count() or 4)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            for h_list in pool.map(_extract_s2ma_handles_from_path, paths, chunksize=64):
                for reg, h in h_list:
                    unique_handles.setdefault(h, reg)
    else:
        for p in paths:
            for reg, h in _extract_s2ma_handles_from_path(p):
                unique_handles.setdefault(h, reg)

    tasks = [(reg, h, shared_cache) for h, reg in unique_handles.items()]
    counts = {"unique": len(tasks), "downloaded": 0, "cached": 0, "failed": 0}
    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            for st in pool.map(_download_one_s2ma, tasks):
                counts[st] = counts.get(st, 0) + 1
    dt = time.perf_counter() - t0
    print(
        f"[prepare] s2ma depot cache ({dt:.1f}s): unique={counts['unique']} | "
        f"downloaded={counts['downloaded']} | cached={counts['cached']} | failed={counts['failed']}"
    )
    return counts


def parse_replay_metadata_bytes(replay_bytes: bytes) -> dict[str, Any] | None:
    """Extracts map title, base_build, game_version, and player races via pure-Python MPQ."""
    try:
        import mpyq  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        archive = mpyq.MPQArchive(io.BytesIO(replay_bytes))
        raw_json = archive.read_file(b"replay.gamemetadata.json")
        if not raw_json:
            return None
        gm = json.loads(raw_json.decode("utf-8"))
    except Exception:
        return None

    gv_raw = str(gm.get("GameVersion") or "")
    game_version = ".".join(gv_raw.split(".")[:3]) if gv_raw else ""
    bb_raw = str(gm.get("BaseBuild") or "")
    base_build: int | None = None
    if bb_raw.startswith("Base") and bb_raw[4:].isdigit():
        base_build = int(bb_raw[4:])
    elif gv_raw and gv_raw.split(".")[-1].isdigit():
        base_build = int(gv_raw.split(".")[-1])

    players_raw = gm.get("Players") or []
    players_sorted = sorted(players_raw, key=lambda p: int(p.get("PlayerID", 0)))
    player_races = [
        (int(p.get("PlayerID", idx + 1)), int(race_from_str(p.get("AssignedRace") or p.get("SelectedRace"))))
        for idx, p in enumerate(players_sorted)
    ]
    return {
        "title": gm.get("Title"),
        "game_version": game_version,
        "base_build": base_build,
        "data_version": gm.get("DataVersion"),
        "duration": gm.get("Duration"),
        "players": player_races,
    }


def _stack_step_dicts(steps: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = steps[0].keys()
    return {k: np.stack([s[k] for s in steps], axis=0) for k in keys}


def _get_run_config_for_build(base_build: int | None, sc2_root: Path | None) -> Any:
    if sc2_root is not None:
        os.environ["SC2PATH"] = str(sc2_root)
    from pysc2 import run_configs

    # If the target root has only one installed Base* (the standard isolated layout),
    # default run_configs.get() automatically picks its own binary & .build.info cleanly.
    if sc2_root is not None and (sc2_root / "Versions").exists():
        base_dirs = [
            d for d in (sc2_root / "Versions").iterdir() if d.is_dir() and d.name.startswith("Base")
        ]
        if len(base_dirs) <= 1:
            return run_configs.get()
    if base_build is not None:
        ver_str = BASE_BUILD_TO_PYSC2_VER.get(base_build)
        if ver_str:
            try:
                return run_configs.get(version=ver_str)
            except Exception:
                pass
    return run_configs.get()


def _decode_batch_pysc2(
    entries: list[dict[str, Any]],
    base_build: int | None,
    sc2_root: Path | None,
    cfg: SCMoEFormerConfig,
    step_mul: int,
    max_steps_per_ep: int,
    query_abilities: bool = False,
    only_races: set[int] | None = None,
) -> tuple[list[tuple[bytes, str, int]], dict[int, int], dict[str, int], list[str]]:
    """Decodes a batch of same-build replays with immediate per-episode LZ4 compression (~30x lower RAM)."""
    if sc2_root is not None:
        os.environ["SC2PATH"] = str(sc2_root)
    _ensure_absl_flags_parsed()
    from pysc2.lib import protocol, remote_controller
    from s2clientprotocol import sc2api_pb2 as sc_pb
    from envs.raw_extractor import SC2AbilityCatalog
    from envs.sc2_worker_pool import _query_available_abilities

    compressed_episodes: list[tuple[bytes, str, int]] = []
    race_counts = {0: 0, 1: 0, 2: 0}
    skip_reasons: dict[str, int] = collections.defaultdict(int)
    sample_errors: list[str] = []

    def _record_skip(tag: str, detail: str) -> None:
        skip_reasons[tag] += 1
        if len(sample_errors) < 5:
            sample_errors.append(f"[{tag}] {detail}")

    try:
        run_cfg = _get_run_config_for_build(base_build, sc2_root)
    except Exception as exc:
        _record_skip(f"run_cfg:{type(exc).__name__}", str(exc))
        return compressed_episodes, race_counts, dict(skip_reasons), sample_errors

    race_lookup = {1: Race.TERRAN, 2: Race.ZERG, 3: Race.PROTOSS}
    iface = sc_pb.InterfaceOptions(raw=True, score=True)
    iface.feature_layer.width = 24
    iface.feature_layer.resolution.x = cfg.spatial_size
    iface.feature_layer.resolution.y = cfg.spatial_size
    iface.feature_layer.minimap_resolution.x = cfg.spatial_size
    iface.feature_layer.minimap_resolution.y = cfg.spatial_size

    map_cache: dict[str, bytes] = {}
    idx = 0
    restarts = 0
    max_restarts = 3

    while idx < len(entries) and restarts <= max_restarts:
        try:
            with run_cfg.start(want_rgb=False) as controller:
                catalog: SC2AbilityCatalog | None = None
                while idx < len(entries):
                    entry = entries[idx]
                    idx += 1
                    replay_path = Path(entry["path"])
                    map_path_str = entry.get("_local_map_path")
                    try:
                        replay_data = replay_path.read_bytes()
                        map_data: bytes | None = None
                        if map_path_str:
                            if map_path_str not in map_cache:
                                map_cache[map_path_str] = Path(map_path_str).read_bytes()
                            map_data = map_cache[map_path_str]

                        fallback_races = entry.get("_player_races") or [int(Race.ZERG), int(Race.ZERG)]
                        for player_id in (1, 2):
                            # Perspective-level race filter (e.g. --only-races zerg,protoss skips Terran POV in ZvT/PvT!)
                            if only_races is not None and len(fallback_races) >= player_id:
                                if int(fallback_races[player_id - 1]) not in only_races:
                                    continue
                            req = sc_pb.RequestStartReplay(
                                replay_data=replay_data,
                                options=iface,
                                observed_player_id=player_id,
                            )
                            # SC2 4.0+ supports disable_fog and map_data override; 3.16.1 resolves directly via Battle.net/Cache/*.s2ma
                            if base_build is None or base_build >= 59587:
                                req.disable_fog = False
                                if map_data is not None and not entry.get("_use_s2ma_cache", False):
                                    req.map_data = map_data
                            controller.start_replay(req)
                            if query_abilities and catalog is None:
                                try:
                                    catalog = SC2AbilityCatalog.from_response_data(controller.data_raw())
                                except Exception:
                                    catalog = SC2AbilityCatalog()

                            game_info = controller.game_info()
                            map_w = float(game_info.start_raw.map_size.x or 200)
                            map_h = float(game_info.start_raw.map_size.y or 200)

                            # Prefer authoritative engine player_info races; fallback to MPQ metadata
                            p_race_map: dict[int, Race] = {}
                            for pi in game_info.player_info:
                                p_race_map[int(pi.player_id)] = race_lookup.get(int(pi.race_actual), Race.ZERG)
                            self_race = p_race_map.get(player_id, Race(fallback_races[player_id - 1]))
                            opp_race = p_race_map.get(3 - player_id, Race(fallback_races[2 - player_id]))
                            if only_races is not None and int(self_race) not in only_races:
                                continue

                            extractor = RawSC2Extractor(
                                cfg,
                                self_race=self_race,
                                opp_race=opp_race,
                                map_w=map_w,
                                map_h=map_h,
                                game_info=game_info,
                            )
                            step_dicts: list[dict[str, np.ndarray]] = []
                            obs_prev = controller.observe()
                            # Seed is_winner from MPQ manifest metadata so games truncated at max_steps_per_ep still keep exact 50% win_ratio!
                            win_pid = entry.get("winner_player_id")
                            is_winner = 1 if (win_pid is not None and int(win_pid) == player_id) else 0
                            while len(step_dicts) < max_steps_per_ep:
                                avail_prev = None
                                if query_abilities:
                                    avail_prev, _ = _query_available_abilities(
                                        controller, obs_prev, cfg.entity_max_count
                                    )
                                controller.step(step_mul)
                                obs_curr = controller.observe()
                                step_dicts.append(
                                    extractor.extract_step(
                                        obs_prev,
                                        action_resp=obs_curr,
                                        compact_spatial=bool(cfg.use_v6_spatial or getattr(cfg, "use_v8_spatial", False)),
                                        avail_abilities_resp=avail_prev,
                                        catalog=catalog,
                                        pack_action_mask=bool(query_abilities),
                                    )
                                )
                                obs_prev = obs_curr
                                if obs_curr.player_result:
                                    for pr in obs_curr.player_result:
                                        if int(pr.player_id) == player_id and int(pr.result) == 1:
                                            is_winner = 1
                                    break
                            if len(step_dicts) >= 32:
                                ep = _stack_step_dicts(step_dicts)
                                n_ep_steps = int(ep["scalar"].shape[0])
                                ep["is_winner"] = np.full(n_ep_steps, is_winner, dtype=np.int8)
                                race_counts[int(ep["self_race"][0])] += 1
                                blob, b_codec = compress_bytes(serialize_episode(ep))
                                compressed_episodes.append((blob, b_codec, n_ep_steps))
                                del step_dicts, ep
                    except remote_controller.RequestError as exc:
                        # SC2 process stays healthy on RequestError (e.g. missing custom mod); keep going
                        _record_skip("start_replay_err", f"{replay_path.name}: {exc}")
                    except (protocol.ConnectionError, protocol.ProtocolError) as exc:
                        _record_skip(f"sc2_crash:{type(exc).__name__}", f"{replay_path.name}: {exc}")
                        restarts += 1
                        break
                    except Exception as exc:
                        _record_skip(f"replay_err:{type(exc).__name__}", f"{replay_path.name}: {exc}")
        except Exception as exc:
            _record_skip(f"sc2_start:{type(exc).__name__}", str(exc))
            restarts += 1

    return compressed_episodes, race_counts, dict(skip_reasons), sample_errors


def _process_batch(
    shard_id: int,
    entries: list[dict[str, Any]],
    base_build: int | None,
    sc2_root: Path | None,
    cfg: SCMoEFormerConfig,
    out_dir: Path,
    backend: str,
    step_mul: int,
    max_steps_per_ep: int,
    synthetic_steps: int,
    query_abilities: bool = False,
    only_races: set[int] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, int], list[str]]:
    shard_path = out_dir / f"shard_{shard_id:05d}.bin"
    if backend == "synthetic" or (entries and entries[0].get("synthetic")):
        episodes = [
            make_synthetic_episode(
                cfg=cfg,
                self_race=int(e.get("self_race", 0)),
                opp_race=int(e.get("opp_race", 1)),
                num_steps=synthetic_steps,
                seed=int(e.get("seed", 42)),
            )
            for e in entries
            if (only_races is None or int(e.get("self_race", 0)) in only_races)
        ]
        if not episodes:
            return None, {}, []
        race_counts = {0: 0, 1: 0, 2: 0}
        for ep in episodes:
            race_counts[int(ep["self_race"][0])] += 1
        meta = write_shard(episodes, shard_path)
        meta["race_counts"] = race_counts
        return meta, {}, []

    compressed_episodes, race_counts, skip_reasons, sample_errors = _decode_batch_pysc2(
        entries,
        base_build,
        sc2_root,
        cfg,
        step_mul,
        max_steps_per_ep,
        query_abilities=query_abilities,
        only_races=only_races,
    )
    if not compressed_episodes:
        return None, skip_reasons, sample_errors

    meta = write_shard_streaming(compressed_episodes, shard_path)
    meta["race_counts"] = race_counts
    return meta, skip_reasons, sample_errors


def _audit_entry_for_pysc2(
    entry: dict[str, Any],
    map_index: dict[str, Path],
    installed_builds: dict[int, Path] | set[int],
    allow_version_fallback: bool,
    use_s2ma_cache: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Fast pure-Python pre-flight check using MPQ metadata (no SC2 binary launched)."""
    rp = Path(entry["path"])
    if not rp.exists():
        return "missing_file", {"detail": str(rp)}

    # Reuse manifest metadata if already parsed, otherwise read MPQ directly
    base_build = entry.get("base_build")
    game_version = entry.get("game_version")
    map_name = entry.get("map_name")
    races_raw = entry.get("races")
    player_races: list[int] | None = None

    if base_build is None or not map_name or not races_raw:
        parsed = parse_replay_metadata_bytes(rp.read_bytes())
        if parsed is None:
            return "bad_mpq_or_no_mpyq", {"detail": rp.name}
        base_build = parsed.get("base_build")
        game_version = parsed.get("game_version") or game_version
        map_name = parsed.get("title") or map_name
        players = parsed.get("players") or []
        if len(players) != 2:
            return "not_1v1", {"detail": rp.name, "base_build": base_build, "game_version": game_version}
        player_races = [r for _, r in players]
    else:
        if len(races_raw) != 2:
            return "not_1v1", {"detail": rp.name, "base_build": base_build, "game_version": game_version}
        player_races = [int(race_from_str(r)) for r in races_raw]

    ver_label = f"{game_version or '?'}(Base{base_build or '?'})"
    if base_build is not None and base_build not in installed_builds and not allow_version_fallback:
        return "version_mismatch", {
            "ver_label": ver_label,
            "base_build": base_build,
            "game_version": game_version,
            "map_name": map_name,
        }

    matched_map = match_local_map(map_name, map_index)
    if matched_map is None and not use_s2ma_cache:
        return "missing_map", {
            "ver_label": ver_label,
            "base_build": base_build,
            "map_name": map_name or "UNKNOWN",
        }

    enriched = dict(entry)
    enriched["_base_build"] = base_build
    enriched["_game_version"] = game_version
    enriched["_local_map_path"] = str(matched_map) if matched_map is not None else None
    enriched["_use_s2ma_cache"] = bool(use_s2ma_cache)
    enriched["_player_races"] = player_races
    return "ready", enriched


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Replay Decoder -> LZ4 Shards for 8xH100 SL.")
    parser.add_argument("--manifest", type=Path, required=True, help="Input manifest.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for compressed shards")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--arch", choices=["yaml", "base", "v6", "v7", "v8", "tiny"], default="yaml")
    parser.add_argument("--backend", choices=["pysc2", "synthetic"], default="pysc2")
    parser.add_argument(
        "--query-abilities",
        action="store_true",
        help="v7/v8: query Blizzard native RequestQuery(abilities) during replay decoding & store bit-packed dynamic action_type_mask (80B/step)",
    )
    parser.add_argument(
        "--only-races",
        type=str,
        default="",
        help="Perspective-level self_race filter (e.g. 'zerg,protoss' skips Terran POV inside ZvT/PvT for Gate 1!)",
    )
    parser.add_argument("--maps-dir", type=Path, default=None, help="Optional extra directory of .SC2Map files")
    parser.add_argument("--num-workers", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--episodes-per-shard", type=int, default=32)
    parser.add_argument("--step-mul", type=int, default=8)
    parser.add_argument("--max-steps-per-ep", type=int, default=1600)
    parser.add_argument("--synthetic-steps", type=int, default=96)
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Audit replay versions and local .SC2Map matches in ~2s without launching SC2",
    )
    parser.add_argument(
        "--allow-version-fallback",
        action="store_true",
        help="Attempt to decode replays even if BaseBuild does not match installed SC2 binary",
    )
    parser.add_argument(
        "--no-s2ma-cache",
        action="store_true",
        help="Disable automatic Blizzard Classic Depot .s2ma cache seeding (rely solely on local .SC2Map files)",
    )
    args = parser.parse_args()

    if args.arch == "tiny":
        cfg = SCMoEFormerConfig.tiny()
    elif args.arch == "v8":
        cfg = SCMoEFormerConfig.v8_base()
    elif args.arch == "v7":
        cfg = SCMoEFormerConfig.v7_base()
    elif args.arch == "v6":
        cfg = SCMoEFormerConfig.v6_base()
    elif args.arch == "base":
        cfg = SCMoEFormerConfig.base()
    else:
        cfg = SCMoEFormerConfig.from_yaml(args.config)

    only_races: set[int] | None = None
    if args.only_races.strip():
        only_races = {int(race_from_str(tok)) for tok in args.only_races.split(",") if tok.strip()}
        print(f"[prepare] Perspective-level race filter active: only_races={sorted(only_races)}", flush=True)

    entries = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not entries:
        raise ValueError(f"Manifest {args.manifest} is empty.")

    t0 = time.perf_counter()
    agg_skips: dict[str, int] = collections.defaultdict(int)
    agg_samples: list[str] = []
    installed_builds: dict[int, Path] = {}
    batch_specs: list[tuple[int | None, Path | None, list[dict[str, Any]]]] = []

    if args.backend == "synthetic" or (entries and entries[0].get("synthetic")):
        batch_specs = [
            (None, None, entries[i : i + args.episodes_per_shard])
            for i in range(0, len(entries), args.episodes_per_shard)
        ]
    else:
        if not args.inspect_only and importlib.util.find_spec("pysc2") is None:
            print("Error: `pysc2` is not installed. Run: pip install pysc2 s2clientprotocol mpyq", file=sys.stderr)
            sys.exit(1)
        default_storage = os.environ.get("SC_RL_STORAGE") or str(ROOT / "data")
        default_sc2 = Path(default_storage) / "sc2" / "StarCraftII"
        if "SC2PATH" in os.environ and os.environ["SC2PATH"].strip():
            sc2_path = Path(os.environ["SC2PATH"].strip())
        elif default_sc2.exists() or default_sc2.parent.exists():
            sc2_path = default_sc2
        else:
            sc2_path = Path("/opt/StarCraftII")
        installed_builds = discover_installed_sc2_builds(sc2_path)
        if not installed_builds and not args.inspect_only:
            print(
                f"Error: Headless StarCraft II binary not found under SC2PATH={sc2_path}.\n"
                "Run `bash scripts/setup_cluster.sh` first (or export SC2PATH=/path/to/StarCraftII).",
                file=sys.stderr,
            )
            sys.exit(1)

        map_index = build_local_map_index(sc2_path, args.maps_dir)
        unique_maps = len(set(map_index.values()))
        builds_fmt = {b: str(p) for b, p in sorted(installed_builds.items())}
        print(f"[prepare] SC2PATH={sc2_path} | installed_builds={builds_fmt} | local_maps={unique_maps}")

        # Fast pre-flight audit via pure-Python MPQ (zero SC2 launch)
        ready_by_build: dict[int | None, list[dict[str, Any]]] = collections.defaultdict(list)
        ver_hist: collections.Counter[str] = collections.Counter()
        missing_build_counts: collections.Counter[int] = collections.Counter()
        missing_map_counts: collections.Counter[str] = collections.Counter()

        use_s2ma = not args.no_s2ma_cache
        for entry in entries:
            status, payload = _audit_entry_for_pysc2(
                entry, map_index, installed_builds, args.allow_version_fallback, use_s2ma_cache=use_s2ma
            )
            if status == "ready":
                bb = payload.get("_base_build")
                ver_hist[f"{payload.get('_game_version') or '?'}(Base{bb or '?'}) [READY]"] += 1
                ready_by_build[bb].append(payload)
            else:
                agg_skips[status] += 1
                if status == "version_mismatch":
                    bb = payload.get("base_build")
                    ver_hist[f"{payload['ver_label']} [NOT INSTALLED]"] += 1
                    if isinstance(bb, int):
                        missing_build_counts[bb] += 1
                elif status == "missing_map":
                    ver_hist[f"{payload['ver_label']} [MISSING MAP]"] += 1
                    missing_map_counts[str(payload.get("map_name"))] += 1
                elif len(agg_samples) < 5:
                    agg_samples.append(f"[{status}] {payload.get('detail', payload)}")

        ready_total = sum(len(v) for v in ready_by_build.values())
        print(
            f"[prepare] Pre-flight audit ({time.perf_counter() - t0:.1f}s): "
            f"total={len(entries)} | ready={ready_total} | skipped={sum(agg_skips.values())}"
        )
        if ver_hist:
            print("[prepare] Replay version breakdown (top 12):")
            for k, cnt in ver_hist.most_common(12):
                print(f"  - {k}: {cnt}")
        if missing_build_counts:
            installable = [
                (BASE_BUILD_TO_LINUX_PKG[bb], cnt)
                for bb, cnt in missing_build_counts.most_common(8)
                if bb in BASE_BUILD_TO_LINUX_PKG
            ]
            if installable:
                pkgs = " ".join(p for p, _ in installable[:4])
                print(
                    f"[prepare] TIP: Install matching Blizzard Linux SC2 builds to unlock more replays:\n"
                    f"          bash scripts/setup_cluster.sh --add-sc2 \"{pkgs}\""
                )
            elif ready_total == 0:
                print(
                    "[prepare] TIP: Your replays are from SC2 4.11+/5.0 (2020+), which have no official Linux binary.\n"
                    "          Download 2019 pro replays matching Linux SC2 4.8-4.10 instead:\n"
                    "          REPLAY_YEARS=2019 bash scripts/launch_8xh100.sh download"
                )
        if missing_map_counts:
            top_maps = ", ".join(f"{m} ({c})" for m, c in missing_map_counts.most_common(8))
            print(f"[prepare] Missing local .SC2Map files: {top_maps}")
            print("[prepare] TIP: Run `bash scripts/setup_cluster.sh --maps-only` to install all 2018-2019 maps.")

        if args.inspect_only:
            return

        all_ready = [e for grp in ready_by_build.values() for e in grp]
        if use_s2ma and all_ready:
            shared_cache = ensure_shared_s2ma_cache_links(sc2_path, list(installed_builds.values()))
            seed_s2ma_cache_for_entries(all_ready, shared_cache)

        default_root = next(iter(installed_builds.values()), sc2_path)
        for bb, group in sorted(ready_by_build.items(), key=lambda kv: (kv[0] or 0), reverse=True):
            root_for_bb = installed_builds.get(bb, default_root) if bb is not None else default_root
            for i in range(0, len(group), args.episodes_per_shard):
                batch_specs.append((bb, root_for_bb, group[i : i + args.episodes_per_shard]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_metas: list[dict[str, Any]] = []

    def _merge(res: tuple[dict[str, Any] | None, dict[str, int], list[str]]) -> None:
        meta, sk_map, errs = res
        if meta is not None:
            shard_metas.append(meta)
        for k, v in sk_map.items():
            agg_skips[k] += v
        for e in errs:
            if len(agg_samples) < 8:
                agg_samples.append(e)

    if batch_specs:
        if args.num_workers <= 1 or len(batch_specs) == 1:
            for sid, (bb, root_for_bb, batch) in enumerate(batch_specs):
                _merge(
                    _process_batch(
                        sid,
                        batch,
                        bb,
                        root_for_bb,
                        cfg,
                        args.out_dir,
                        args.backend,
                        args.step_mul,
                        args.max_steps_per_ep,
                        args.synthetic_steps,
                        args.query_abilities,
                        only_races,
                    )
                )
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.num_workers, len(batch_specs))) as pool:
                futs = [
                    pool.submit(
                        _process_batch,
                        sid,
                        batch,
                        bb,
                        root_for_bb,
                        cfg,
                        args.out_dir,
                        args.backend,
                        args.step_mul,
                        args.max_steps_per_ep,
                        args.synthetic_steps,
                        args.query_abilities,
                        only_races,
                    )
                    for sid, (bb, root_for_bb, batch) in enumerate(batch_specs)
                ]
                done_b = 0
                total_b = len(batch_specs)
                t_dec = time.perf_counter()
                for fut in concurrent.futures.as_completed(futs):
                    _merge(fut.result())
                    done_b += 1
                    if done_b == 1 or done_b % 10 == 0 or done_b == total_b:
                        el = max(1e-3, time.perf_counter() - t_dec)
                        eta_min = ((total_b - done_b) / (done_b / el)) / 60.0
                        cur_eps = sum(m["num_episodes"] for m in shard_metas)
                        cur_gb = sum(m["size_bytes"] for m in shard_metas) / (1024**3)
                        print(
                            f"[prepare] Progress {done_b}/{total_b} shards ({100.0 * done_b / total_b:.1f}%) | "
                            f"episodes={cur_eps:,} | size={cur_gb:.2f} GB | elapsed={el / 60.0:.1f}m | ETA≈{eta_min:.1f}m",
                            flush=True,
                        )

    shard_metas.sort(key=lambda m: m["file"])
    total_episodes = sum(m["num_episodes"] for m in shard_metas)
    total_steps = sum(m["num_steps"] for m in shard_metas)
    total_bytes = sum(m["size_bytes"] for m in shard_metas)
    total_skipped = sum(agg_skips.values())
    race_totals = {
        "zerg": sum(m["race_counts"][0] for m in shard_metas),
        "terran": sum(m["race_counts"][1] for m in shard_metas),
        "protoss": sum(m["race_counts"][2] for m in shard_metas),
    }

    fmt_ver = (
        "v8_spatial24_dynmask"
        if getattr(cfg, "use_v8_spatial", False)
        else (
            "v7_spatial128_dynmask"
            if (getattr(cfg, "use_v7_vocab", False) or args.query_abilities)
            else ("v6_spatial128" if cfg.use_v6_spatial else "v5_spatial64")
        )
    )
    index = {
        "backend": args.backend,
        "arch": args.arch,
        "format_version": fmt_ver,
        "spatial_size": cfg.spatial_size,
        "spatial_channels": cfg.spatial_channels,
        "vit_patch_size": cfg.vit_patch_size,
        "entity_max_count": cfg.entity_max_count,
        "selected_units_max_k": cfg.selected_units_max_k,
        "num_action_types": cfg.num_action_types,
        "use_v6_vocab": cfg.use_v6_vocab,
        "use_v6_spatial": cfg.use_v6_spatial,
        "use_v7_vocab": getattr(cfg, "use_v7_vocab", False),
        "use_v8_spatial": getattr(cfg, "use_v8_spatial", False),
        "use_target_unit_null": getattr(cfg, "use_target_unit_null", False),
        "dynamic_action_mask": bool(args.query_abilities),
        "monotonic_selected_units": cfg.monotonic_selected_units,
        "only_races": sorted(only_races) if only_races is not None else None,
        "causal_aligned": True,
        "zero_is_selected": True,
        "num_shards": len(shard_metas),
        "total_episodes": total_episodes,
        "total_steps": total_steps,
        "total_skipped": total_skipped,
        "skip_reasons": dict(agg_skips),
        "total_size_mb": round(total_bytes / (1024**2), 2),
        "race_totals": race_totals,
        "shards": shard_metas,
    }
    (args.out_dir / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    dt = time.perf_counter() - t0
    print(
        f"[prepare] Done in {dt:.1f}s | shards={len(shard_metas)} | episodes={total_episodes} | "
        f"skipped={total_skipped} | steps={total_steps} | size={index['total_size_mb']} MB | races={race_totals}"
    )
    if agg_skips:
        print(f"[prepare] Skip breakdown: {dict(agg_skips)}")
        for sample in agg_samples:
            print(f"[prepare] Sample error: {sample}")


if __name__ == "__main__":
    main()
