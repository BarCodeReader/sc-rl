"""160-Core Parallel Replay Decoder & LZ4 Shard Preparation Script for 8xH100 + 1.6TB RAM.

Reads `manifest.jsonl` produced by `scripts/download_replays.py`, decodes real `.SC2Replay`
files through headless Linux SC2.4.10 using `envs.raw_extractor.RawSC2Extractor`, gracefully
skips patch-incompatible replays, and writes compressed LZ4 trajectory shards + `index.json`
ready to be loaded straight into `/dev/shm` for zero-I/O 8xH100 DDP training.
"""

from __future__ import annotations

import argparse
import concurrent.futures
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

from common.models import SCMoEFormerConfig
from data.shard_dataset import make_synthetic_episode, write_shard
from envs.protocol import Race
from envs.raw_extractor import RawSC2Extractor


def _stack_step_dicts(steps: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = steps[0].keys()
    return {k: np.stack([s[k] for s in steps], axis=0) for k in keys}


def _decode_one_entry(
    entry: dict[str, Any],
    cfg: SCMoEFormerConfig,
    backend: str,
    step_mul: int,
    max_steps_per_ep: int,
    synthetic_steps: int,
) -> tuple[list[dict[str, np.ndarray]], str | None]:
    """Decodes one manifest entry into 1 or 2 player-POV episodes (All-Race dual-POV)."""
    if backend == "synthetic" or entry.get("synthetic"):
        ep = make_synthetic_episode(
            cfg=cfg,
            self_race=int(entry.get("self_race", 0)),
            opp_race=int(entry.get("opp_race", 1)),
            num_steps=synthetic_steps,
            seed=int(entry.get("seed", 42)),
        )
        return [ep], None

    from pysc2 import run_configs
    from s2clientprotocol import sc2api_pb2 as sc_pb

    replay_path = Path(entry["path"])
    try:
        run_cfg = run_configs.get()
        replay_data = run_cfg.replay_data(str(replay_path))
    except Exception as exc:
        return [], f"load_error:{type(exc).__name__}"

    episodes: list[dict[str, np.ndarray]] = []
    try:
        with run_cfg.start(want_rgb=False) as controller:
            info = controller.replay_info(replay_data)
            if info.HasField("error") or len(info.player_info) != 2:
                return [], "invalid_replay_info"

            # SC2 proto: 1=Terran, 2=Zerg, 3=Protoss -> our Race enum: 0=Zerg, 1=Terran, 2=Protoss
            race_lookup = {1: Race.TERRAN, 2: Race.ZERG, 3: Race.PROTOSS}
            p_races = [race_lookup.get(p.player_info.race_actual, Race.ZERG) for p in info.player_info]

            for player_id in (1, 2):
                self_race = p_races[player_id - 1]
                opp_race = p_races[2 - player_id]
                iface = sc_pb.InterfaceOptions(raw=True, score=True)
                iface.feature_layer.width = 24
                iface.feature_layer.resolution.x = cfg.spatial_size
                iface.feature_layer.resolution.y = cfg.spatial_size
                iface.feature_layer.minimap_resolution.x = cfg.spatial_size
                iface.feature_layer.minimap_resolution.y = cfg.spatial_size

                controller.start_replay(
                    sc_pb.RequestStartReplay(
                        replay_data=replay_data,
                        options=iface,
                        observed_player_id=player_id,
                        disable_fog=False,
                    )
                )
                game_info = controller.game_info()
                map_w = float(game_info.start_raw.map_size.x or 200)
                map_h = float(game_info.start_raw.map_size.y or 200)
                extractor = RawSC2Extractor(cfg, self_race=self_race, opp_race=opp_race, map_w=map_w, map_h=map_h)

                step_dicts: list[dict[str, np.ndarray]] = []
                while len(step_dicts) < max_steps_per_ep:
                    controller.step(step_mul)
                    obs_resp = controller.observe()
                    step_dicts.append(extractor.extract_step(obs_resp))
                    if obs_resp.player_result:
                        break
                if len(step_dicts) >= 32:
                    episodes.append(_stack_step_dicts(step_dicts))
    except Exception as exc:
        return [], f"sc2_skip:{type(exc).__name__}"

    return episodes, None


def _process_batch(
    shard_id: int,
    entries: list[dict[str, Any]],
    cfg: SCMoEFormerConfig,
    out_dir: Path,
    backend: str,
    step_mul: int,
    max_steps_per_ep: int,
    synthetic_steps: int,
) -> tuple[dict[str, Any] | None, int]:
    episodes = []
    race_counts = {0: 0, 1: 0, 2: 0}
    skipped = 0
    for entry in entries:
        decoded, err = _decode_one_entry(entry, cfg, backend, step_mul, max_steps_per_ep, synthetic_steps)
        if err is not None:
            skipped += 1
            continue
        for ep in decoded:
            episodes.append(ep)
            race_counts[int(ep["self_race"][0])] += 1
    if not episodes:
        return None, skipped
    shard_path = out_dir / f"shard_{shard_id:05d}.bin"
    meta = write_shard(episodes, shard_path)
    meta["race_counts"] = race_counts
    return meta, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Replay Decoder -> LZ4 Shards for 8xH100 SL.")
    parser.add_argument("--manifest", type=Path, required=True, help="Input manifest.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for compressed shards")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--arch", choices=["yaml", "base", "tiny"], default="yaml")
    parser.add_argument("--backend", choices=["pysc2", "synthetic"], default="pysc2")
    parser.add_argument("--num-workers", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--episodes-per-shard", type=int, default=32)
    parser.add_argument("--step-mul", type=int, default=8)
    parser.add_argument("--max-steps-per-ep", type=int, default=1600)
    parser.add_argument("--synthetic-steps", type=int, default=96)
    args = parser.parse_args()

    if args.backend == "pysc2":
        try:
            import pysc2  # noqa: F401
        except ImportError:
            print(
                "Error: `pysc2` is not installed in this Python environment.\n"
                "Install it with:\n"
                "  pip install pysc2 s2clientprotocol\n"
                "(If protobuf 4+ raises descriptor errors, also set: export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python)",
                file=sys.stderr,
            )
            sys.exit(1)

    if args.arch == "tiny":
        cfg = SCMoEFormerConfig.tiny()
    elif args.arch == "base":
        cfg = SCMoEFormerConfig.base()
    else:
        cfg = SCMoEFormerConfig.from_yaml(args.config)

    entries = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not entries:
        raise ValueError(f"Manifest {args.manifest} is empty.")

    batches = [
        entries[i : i + args.episodes_per_shard]
        for i in range(0, len(entries), args.episodes_per_shard)
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    shard_metas: list[dict[str, Any]] = []
    total_skipped = 0
    if args.num_workers <= 1 or len(batches) == 1:
        for sid, batch in enumerate(batches):
            meta, sk = _process_batch(
                sid, batch, cfg, args.out_dir, args.backend, args.step_mul, args.max_steps_per_ep, args.synthetic_steps
            )
            total_skipped += sk
            if meta is not None:
                shard_metas.append(meta)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.num_workers, len(batches))) as pool:
            futs = [
                pool.submit(
                    _process_batch,
                    sid,
                    batch,
                    cfg,
                    args.out_dir,
                    args.backend,
                    args.step_mul,
                    args.max_steps_per_ep,
                    args.synthetic_steps,
                )
                for sid, batch in enumerate(batches)
            ]
            for fut in concurrent.futures.as_completed(futs):
                meta, sk = fut.result()
                total_skipped += sk
                if meta is not None:
                    shard_metas.append(meta)

    shard_metas.sort(key=lambda m: m["file"])
    total_episodes = sum(m["num_episodes"] for m in shard_metas)
    total_steps = sum(m["num_steps"] for m in shard_metas)
    total_bytes = sum(m["size_bytes"] for m in shard_metas)
    race_totals = {
        "zerg": sum(m["race_counts"][0] for m in shard_metas),
        "terran": sum(m["race_counts"][1] for m in shard_metas),
        "protoss": sum(m["race_counts"][2] for m in shard_metas),
    }

    index = {
        "backend": args.backend,
        "arch": args.arch,
        "num_shards": len(shard_metas),
        "total_episodes": total_episodes,
        "total_steps": total_steps,
        "total_skipped": total_skipped,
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


if __name__ == "__main__":
    main()
