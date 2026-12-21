"""Interactive Dataset Inspector & Profile Exporter for sc-rl.

Prints a human-friendly visual summary of your current StarCraft II dataset:
  1. Installed SC2 engine builds (`BaseXXXXX`), local `.SC2Map` packs, and `.s2ma` depot cache.
  2. Raw replay manifest breakdown: source packs, SC2 game versions / BaseBuilds, map pool, races.
  3. Decoded LZ4 shard directories (`/dev/shm/sc_rl_shards` & NAS `shards_backup*`):
     episode/step counts, disk size, uncompressed RAM expansion, compression ratio, skip breakdown.
  4. Deep empirical probe (fast sampling of N shards):
     episode length quantiles & histogram, 3x3 matchup matrix (ZvZ/ZvT/ZvP/TvT/TvP/PvP),
     real NO-OP vs Active action ratio, Shift-queue rate, avg selected units K,
     avg visible entities, spatial zero-sparsity, Top-12 action IDs, and 1 concrete frame sample.
  5. Atomically exports `results/dataset_profile.json` so `scripts/build_report.py` automatically
     syncs your live dataset inventory, versions, and composition into `web/index.html`.

Usage:
  python3 scripts/inspect_dataset.py
  python3 scripts/inspect_dataset.py --shard-dir /dev/shm/sc_rl_shards --sample-shards 8
  bash scripts/launch_8xh100.sh dataset
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.shard_dataset import read_shard
from scripts.prepare_dataset import (
    BASE_BUILD_TO_PYSC2_VER,
    discover_installed_sc2_builds,
    parse_replay_metadata_bytes,
)

RACE_NAMES = {0: "zerg", 1: "terran", 2: "protoss"}
RACE_SHORT = {0: "Z", 1: "T", 2: "P"}


def _bar(ratio: float, width: int = 24) -> str:
    r = max(0.0, min(1.0, float(ratio)))
    filled = int(round(r * width))
    return "█" * filled + "░" * (width - filled)


def _discover_storage_root() -> Path:
    env_root = os.environ.get("SC_RL_STORAGE", "").strip()
    if env_root:
        return Path(env_root)
    return ROOT / "data"


def _discover_sc2_environment(storage_root: Path) -> dict[str, Any]:
    sc2_path = Path(os.environ.get("SC2PATH", str(storage_root / "sc2" / "StarCraftII")))
    builds = discover_installed_sc2_builds(sc2_path)
    builds_info = [
        {
            "base_build": int(bb),
            "version": BASE_BUILD_TO_PYSC2_VER.get(int(bb), f"Base{bb}"),
            "root": str(root),
        }
        for bb, root in sorted(builds.items())
    ]

    map_count = 0
    maps_dir = sc2_path / "Maps"
    if maps_dir.exists():
        map_count = sum(1 for p in maps_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".sc2map")

    s2ma_count = 0
    s2ma_mb = 0.0
    cache_dir = sc2_path / "Battle.net" / "Cache"
    if cache_dir.exists():
        for p in cache_dir.rglob("*.s2ma"):
            if p.is_file():
                s2ma_count += 1
                s2ma_mb += p.stat().st_size / (1024 * 1024)

    return {
        "storage_root": str(storage_root),
        "sc2_path": str(sc2_path),
        "installed_builds": builds_info,
        "local_map_files": map_count,
        "s2ma_cached_files": s2ma_count,
        "s2ma_cache_mb": round(s2ma_mb, 2),
    }


def _inspect_manifest(manifest_path: Path, mpq_probe_limit: int = 200) -> dict[str, Any] | None:
    if not manifest_path.exists():
        return None
    rows: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    if not rows:
        return None

    sources: collections.Counter[str] = collections.Counter()
    versions: collections.Counter[str] = collections.Counter()
    maps: collections.Counter[str] = collections.Counter()
    races: collections.Counter[str] = collections.Counter()
    existing_files = 0
    probed_mpq = 0

    for idx, row in enumerate(rows):
        sources[str(row.get("source") or row.get("pack") or "unknown")] += 1
        mname = row.get("map_name") or row.get("map")
        ver = row.get("game_version") or row.get("version")
        bb = row.get("base_build")
        p_path = Path(str(row.get("path", ""))) if row.get("path") else None
        if p_path and p_path.exists():
            existing_files += 1

        # If manifest lacks version/map fields, probe MPQ header on a sample
        if (not ver or not mname) and p_path and p_path.exists() and probed_mpq < mpq_probe_limit:
            meta = parse_replay_metadata_bytes(p_path.read_bytes())
            probed_mpq += 1
            if meta:
                mname = mname or meta.get("title")
                ver = ver or meta.get("game_version")
                bb = bb or meta.get("base_build")
                for _, rid in meta.get("players", []):
                    races[RACE_NAMES.get(int(rid), "unknown")] += 1

        if mname:
            maps[str(mname)] += 1
        if ver or bb:
            ver_label = f"{ver or '?'}(Base{bb})" if bb else str(ver)
            versions[ver_label] += 1
        else:
            versions["unparsed"] += 1

        for rk in ("race_1", "race_2", "self_race", "opp_race"):
            if rk in row and row[rk] is not None:
                val = str(row[rk]).lower()
                if val in ("0", "z", "zerg"):
                    races["zerg"] += 1
                elif val in ("1", "t", "terran"):
                    races["terran"] += 1
                elif val in ("2", "p", "protoss"):
                    races["protoss"] += 1

    return {
        "path": str(manifest_path),
        "total_entries": len(rows),
        "existing_replay_files": existing_files,
        "mpq_probed": probed_mpq,
        "sources": dict(sources.most_common(10)),
        "versions": dict(versions.most_common(15)),
        "top_maps": dict(maps.most_common(15)),
        "races": dict(races),
    }


def _discover_shard_dirs(storage_root: Path, explicit_dir: Path | None) -> list[Path]:
    cands: list[Path] = []
    if explicit_dir is not None:
        cands.append(explicit_dir)
    cands.extend(
        [
            Path("/dev/shm/sc_rl_shards"),
            storage_root / "shards_backup_316_12k",
            storage_root / "shards_backup_316",
            storage_root / "shards_backup_mixed",
            storage_root / "shards_backup",
            storage_root / "shards",
        ]
    )
    if storage_root.exists():
        for p in sorted(storage_root.glob("shards_backup*")):
            if p.is_dir():
                cands.append(p)
    found: list[Path] = []
    seen: set[Path] = set()
    for d in cands:
        if (d / "index.json").exists():
            res = d.resolve()
            if res not in seen:
                seen.add(res)
                found.append(d)
    return found


def _probe_shard_dir(shard_dir: Path, sample_shards: int = 4) -> dict[str, Any]:
    idx_path = shard_dir / "index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    shards = idx.get("shards") or []
    total_episodes = int(idx.get("total_episodes", 0) or 0)
    total_steps = int(idx.get("total_steps", 0) or 0)
    total_skipped = int(idx.get("total_skipped", 0) or 0)
    total_size_mb = float(idx.get("total_size_mb", 0.0) or 0.0)
    race_totals = idx.get("race_totals") or {}
    skip_reasons = idx.get("skip_reasons") or {}

    codecs = sorted({str(s.get("codec", "lz4")) for s in shards})
    avg_steps_ep = (total_steps / total_episodes) if total_episodes > 0 else 0.0
    avg_minutes_ep = (avg_steps_ep * 8.0) / (22.4 * 60.0)  # step_mul=8 @ 22.4 fps
    kb_per_step = (total_size_mb * 1024.0 / total_steps) if total_steps > 0 else 0.0
    decode_denom = total_episodes + total_skipped
    decode_rate_pct = (100.0 * total_episodes / decode_denom) if decode_denom > 0 else 0.0

    # Empirical deep probe on evenly spaced shards
    ep_lengths: list[int] = []
    matchup_counts: collections.Counter[str] = collections.Counter()
    act_counts: collections.Counter[int] = collections.Counter()
    total_probed_steps = 0
    noop_steps = 0
    queued_steps = 0
    sel_k_sum = 0
    sel_k_denom = 0
    entity_cnt_sum = 0.0
    spatial_zero_sum = 0.0
    spatial_frames = 0
    raw_bytes_per_step = 0.0
    sample_frame: dict[str, Any] | None = None
    probed_shards = 0

    if shards and sample_shards > 0:
        step_stride = max(1, len(shards) // sample_shards)
        chosen = shards[::step_stride][:sample_shards]
        for s_meta in chosen:
            s_path = shard_dir / s_meta["file"]
            if not s_path.exists():
                continue
            try:
                eps = read_shard(s_path, str(s_meta.get("codec", "lz4")))
            except Exception:
                continue
            probed_shards += 1
            for ep in eps:
                n_s = int(ep["scalar"].shape[0])
                ep_lengths.append(n_s)
                total_probed_steps += n_s

                if raw_bytes_per_step == 0.0 and n_s > 0:
                    raw_bytes_per_step = float(sum(arr.nbytes for arr in ep.values())) / float(n_s)

                sr = int(ep["self_race"][0])
                or_ = int(ep["opp_race"][0])
                m_key = f"{RACE_SHORT.get(sr, '?')}v{RACE_SHORT.get(or_, '?')}"
                matchup_counts[m_key] += 1

                acts = ep["act_type"].astype(np.int64)
                noop_steps += int((acts == 0).sum())
                queued_steps += int((ep["act_queued"] > 0).sum())
                uniq, cnts = np.unique(acts, return_counts=True)
                for u, c in zip(uniq.tolist(), cnts.tolist()):
                    act_counts[int(u)] += int(c)

                # Selected units count on non-noop frames
                n_e = int(ep["entities"].shape[1])
                non_noop_mask = acts != 0
                if bool(non_noop_mask.any()):
                    sel_arr = ep["act_selected_units"][non_noop_mask]
                    sel_k_sum += int((sel_arr < n_e).sum())
                    sel_k_denom += int(non_noop_mask.sum())

                entity_cnt_sum += float(ep["entity_mask"].sum())

                # Measure spatial zero-sparsity on up to 8 frames per episode for speed
                sp = ep["spatial"]
                sub_sp = sp[:: max(1, n_s // 8)]
                spatial_zero_sum += float((sub_sp == 0).mean()) * sub_sp.shape[0]
                spatial_frames += int(sub_sp.shape[0])

                # Capture one concrete non-noop sample frame
                if sample_frame is None and bool(non_noop_mask.any()):
                    t_idx = int(np.where(non_noop_mask)[0][min(5, int(non_noop_mask.sum()) - 1)])
                    sel_valid = [int(x) for x in ep["act_selected_units"][t_idx].tolist() if int(x) < n_e]
                    sample_frame = {
                        "episode_steps": n_s,
                        "step_idx": t_idx,
                        "self_race": RACE_NAMES.get(sr, str(sr)),
                        "opp_race": RACE_NAMES.get(or_, str(or_)),
                        "visible_entities": int(ep["entity_mask"][t_idx].sum()),
                        "spatial_nonzero_pct": round(float((ep["spatial"][t_idx] != 0).mean()) * 100.0, 2),
                        "scalar_head6": [round(float(x), 4) for x in ep["scalar"][t_idx, :6].tolist()],
                        "labels": {
                            "act_type": int(ep["act_type"][t_idx]),
                            "act_delay": int(ep["act_delay"][t_idx]),
                            "act_queued": int(ep["act_queued"][t_idx]),
                            "act_selected_units": sel_valid,
                            "act_target_unit": int(ep["act_target_unit"][t_idx]),
                            "act_target_xy_coarse": int(ep["act_target_xy_coarse"][t_idx]),
                            "act_target_xy_fine": int(ep["act_target_xy_fine"][t_idx]),
                        },
                        "keys_and_shapes": {k: [list(v.shape[1:]), str(v.dtype)] for k, v in ep.items()},
                    }

    est_raw_gb = (raw_bytes_per_step * total_steps / (1024**3)) if raw_bytes_per_step > 0 else (total_steps * 230_000 / (1024**3))
    comp_ratio = (est_raw_gb * 1024.0 / total_size_mb) if total_size_mb > 0 else 0.0

    len_stats: dict[str, Any] = {}
    len_hist: dict[str, int] = {}
    if ep_lengths:
        arr_l = np.asarray(ep_lengths, dtype=np.float64)
        len_stats = {
            "min": int(arr_l.min()),
            "p25": int(np.percentile(arr_l, 25)),
            "median": int(np.percentile(arr_l, 50)),
            "mean": round(float(arr_l.mean()), 1),
            "p75": int(np.percentile(arr_l, 75)),
            "p95": int(np.percentile(arr_l, 95)),
            "max": int(arr_l.max()),
        }
        bins = [("<300", 0, 300), ("300-600", 300, 600), ("600-900", 600, 900), ("900-1200", 900, 1200), ("1200-1600", 1200, 100000)]
        for lbl, lo, hi in bins:
            len_hist[lbl] = int(((arr_l >= lo) & (arr_l < hi)).sum())

    probe_summary: dict[str, Any] = {
        "probed_shards": probed_shards,
        "probed_episodes": len(ep_lengths),
        "probed_steps": total_probed_steps,
        "raw_kb_per_step": round(raw_bytes_per_step / 1024.0, 1) if raw_bytes_per_step > 0 else 230.0,
        "est_uncompressed_gb": round(est_raw_gb, 1),
        "compression_ratio": round(comp_ratio, 1),
        "noop_pct": round(100.0 * noop_steps / total_probed_steps, 2) if total_probed_steps > 0 else None,
        "active_action_pct": round(100.0 * (total_probed_steps - noop_steps) / total_probed_steps, 2) if total_probed_steps > 0 else None,
        "queued_pct": round(100.0 * queued_steps / total_probed_steps, 2) if total_probed_steps > 0 else None,
        "avg_selected_units_per_cmd": round(sel_k_sum / max(1, sel_k_denom), 2) if sel_k_denom > 0 else None,
        "avg_visible_entities": round(entity_cnt_sum / max(1, total_probed_steps), 1) if total_probed_steps > 0 else None,
        "spatial_zero_sparsity_pct": round(100.0 * spatial_zero_sum / max(1, spatial_frames), 2) if spatial_frames > 0 else None,
        "episode_length_stats": len_stats,
        "episode_length_hist": len_hist,
        "matchup_counts": dict(sorted(matchup_counts.items())),
        "top_action_ids": [[int(aid), int(cnt)] for aid, cnt in act_counts.most_common(12)],
        "sample_frame": sample_frame,
    }

    return {
        "dir": str(shard_dir),
        "name": shard_dir.name,
        "backend": idx.get("backend", "pysc2"),
        "arch": idx.get("arch", "yaml"),
        "codecs": codecs,
        "num_shards": int(idx.get("num_shards", len(shards))),
        "total_episodes": total_episodes,
        "total_steps": total_steps,
        "total_skipped": total_skipped,
        "decode_rate_pct": round(decode_rate_pct, 2),
        "avg_steps_per_ep": round(avg_steps_ep, 1),
        "avg_minutes_per_ep": round(avg_minutes_ep, 1),
        "total_size_mb": round(total_size_mb, 2),
        "total_size_gb": round(total_size_mb / 1024.0, 2),
        "compressed_kb_per_step": round(kb_per_step, 2),
        "race_totals": race_totals,
        "skip_reasons": skip_reasons,
        "probe": probe_summary,
    }


def _print_report(profile: dict[str, Any]) -> None:
    env = profile["environment"]
    print("=" * 84)
    print("  SC-RL DATASET INSPECTOR — 实时数据集成分、版本号与张量分布体检报告")
    print("=" * 84)
    print(f"  Generated   : {profile['generated_at']}")
    print(f"  Storage Root: {env['storage_root']}")
    print(f"  SC2PATH     : {env['sc2_path']}")
    builds_str = ", ".join(f"{b['version']}(Base{b['base_build']})" for b in env["installed_builds"]) or "NONE"
    print(f"  SC2 Builds  : {builds_str}")
    print(f"  Local Maps  : {env['local_map_files']} .SC2Map | .s2ma Depot Cache: {env['s2ma_cached_files']} files ({env['s2ma_cache_mb']} MB)")

    manifests = profile.get("manifests") or []
    if manifests:
        print("\n" + "-" * 84)
        print("  [1] RAW REPLAY MANIFESTS (原始录像清单与版本号分布)")
        print("-" * 84)
        for mf in manifests:
            print(f"  File: {mf['path']}  (entries={mf['total_entries']:,} | on_disk={mf['existing_replay_files']:,})")
            if mf["sources"]:
                print("    Sources :", ", ".join(f"{k}: {v:,}" for k, v in mf["sources"].items()))
            if mf["versions"]:
                print("    Versions:")
                tot_v = max(1, sum(mf["versions"].values()))
                for vk, vc in list(mf["versions"].items())[:8]:
                    print(f"      {vk:<24} {_bar(vc / tot_v, 22)} {vc:>6,} ({100.0 * vc / tot_v:5.1f}%)")
            if mf["top_maps"]:
                top_m = ", ".join(f"{k}({v})" for k, v in list(mf["top_maps"].items())[:6])
                print(f"    Top Maps: {top_m}")

    datasets = profile.get("shard_datasets") or []
    print("\n" + "-" * 84)
    print(f"  [2] DECODED LZ4 SHARD DATASETS (已解码训练集 · 发现 {len(datasets)} 个目录)")
    print("-" * 84)
    if not datasets:
        print("  (No decoded shard index.json found yet. Run `bash scripts/prepare_all_data.sh` first.)")
    for ds in datasets:
        pr = ds["probe"]
        print(f"\n  >>> {ds['dir']}  [backend={ds['backend']} | codec={','.join(ds['codecs'])}]")
        print(
            f"      Shards={ds['num_shards']} | Episodes={ds['total_episodes']:,} (decode={ds['decode_rate_pct']}%) | "
            f"Steps={ds['total_steps']:,} (avg {ds['avg_steps_per_ep']} steps ≈ {ds['avg_minutes_per_ep']} min/ep)"
        )
        print(
            f"      Disk={ds['total_size_gb']:.2f} GB ({ds['compressed_kb_per_step']:.2f} KB/step) | "
            f"Est Raw={pr['est_uncompressed_gb']} GB ({pr['compression_ratio']}x compression) | "
            f"8xH100 Chunk-LZ4 ≈ {ds['total_size_gb'] / 8.0 * 1.07:.1f} GB/GPU"
        )
        rt = ds.get("race_totals") or {}
        rt_tot = max(1, sum(int(v) for v in rt.values()))
        if rt:
            print("      Race Distribution:")
            for rname in ("zerg", "terran", "protoss"):
                cnt = int(rt.get(rname, 0))
                print(f"        {rname.capitalize():<8} {_bar(cnt / rt_tot, 26)} {cnt:>6,} ({100.0 * cnt / rt_tot:5.1f}%)")

        if pr["probed_episodes"] > 0:
            print(f"      Empirical Probe ({pr['probed_shards']} shards / {pr['probed_episodes']} eps / {pr['probed_steps']:,} steps):")
            print(
                f"        Active Actions : {pr['active_action_pct']}%  |  NO-OP: {pr['noop_pct']}%  |  "
                f"Shift-Queued: {pr['queued_pct']}%  |  Avg Sel Units(K): {pr['avg_selected_units_per_cmd']}"
            )
            print(
                f"        Avg Entities   : {pr['avg_visible_entities']} / 256  |  "
                f"Spatial Zero-Sparsity: {pr['spatial_zero_sparsity_pct']}%  |  Raw Frame: {pr['raw_kb_per_step']} KB"
            )
            if pr["matchup_counts"]:
                mc = " | ".join(f"{k}:{v}" for k, v in pr["matchup_counts"].items())
                print(f"        Matchups (sample): {mc}")
            ls = pr["episode_length_stats"]
            if ls:
                print(f"        Ep Length (steps): min={ls['min']} p25={ls['p25']} med={ls['median']} mean={ls['mean']} p75={ls['p75']} p95={ls['p95']} max={ls['max']}")
            if pr["episode_length_hist"]:
                htot = max(1, sum(pr["episode_length_hist"].values()))
                print("        Length Histogram :")
                for bk, bv in pr["episode_length_hist"].items():
                    print(f"          {bk:<10} {_bar(bv / htot, 22)} {bv:>4} ({100.0 * bv / htot:4.1f}%)")
            sf = pr.get("sample_frame")
            if sf:
                lb = sf["labels"]
                print(
                    f"        Real Frame Sample: {sf['self_race']} vs {sf['opp_race']} @ step {sf['step_idx']}/{sf['episode_steps']} | "
                    f"entities={sf['visible_entities']} | spatial_nz={sf['spatial_nonzero_pct']}% | "
                    f"act_type={lb['act_type']} delay={lb['act_delay']} q={lb['act_queued']} "
                    f"sel={lb['act_selected_units'][:6]} tgt={lb['act_target_unit']} xy=({lb['act_target_xy_coarse']},{lb['act_target_xy_fine']})"
                )
        if ds.get("skip_reasons"):
            print(f"      Skip Reasons: {ds['skip_reasons']}")

    print("\n" + "=" * 84)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect sc-rl dataset versions, composition, and empirical statistics.")
    parser.add_argument("--shard-dir", type=Path, default=None, help="Explicit shard directory to inspect first")
    parser.add_argument("--manifest", type=Path, default=None, help="Explicit manifest JSONL to inspect")
    parser.add_argument("--sample-shards", type=int, default=6, help="Number of shards to deep-probe per dataset (default 6)")
    parser.add_argument("--mpq-probe-limit", type=int, default=200, help="Max raw MPQ files to probe if manifest lacks version")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "dataset_profile.json", help="Output JSON profile path")
    parser.add_argument("--rebuild-report", action="store_true", help="Also rebuild web/report_data.js after exporting profile")
    args = parser.parse_args()

    storage_root = _discover_storage_root()
    env_info = _discover_sc2_environment(storage_root)

    manifest_paths: list[Path] = []
    if args.manifest is not None:
        manifest_paths.append(args.manifest)
    if storage_root.exists():
        for p in sorted(storage_root.glob("manifest*.jsonl")):
            if p not in manifest_paths:
                manifest_paths.append(p)
    manifests = [m for mp in manifest_paths if (m := _inspect_manifest(mp, mpq_probe_limit=args.mpq_probe_limit)) is not None]

    shard_dirs = _discover_shard_dirs(storage_root, args.shard_dir)
    shard_datasets = [_probe_shard_dir(d, sample_shards=args.sample_shards) for d in shard_dirs]

    profile = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "is_live": bool(shard_datasets or manifests),
        "environment": env_info,
        "manifests": manifests,
        "shard_datasets": shard_datasets,
    }

    _print_report(profile)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(args.out)
    print(f"[inspect_dataset] Exported profile -> {args.out}")

    if args.rebuild_report:
        from scripts.build_report import build_report

        build_report()


if __name__ == "__main__":
    main()
