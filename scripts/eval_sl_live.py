#!/usr/bin/env python3
"""Live Headless SC2 4.10 Sanity Evaluator for SL Checkpoints (Sim2Real Verification).

Plays N real 1v1 games vs Blizzard Built-in AI (one per race: Zerg / Terran / Protoss)
to verify that an SL checkpoint genuinely mines, builds workers/buildings/army, expands,
and fights in live Raw-API SC2 BEFORE launching Phase 2 Self-Play RL!

Usage:
  python3 scripts/eval_sl_live.py --checkpoint checkpoints/sl/sl_allrace_v5_causal/best.pt --games 3 --difficulty 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algos.rl_league_train import _action_sample_to_dicts
from common.models import SCMoEFormer, SCMoEFormerConfig
from data.shard_dataset import align_episode_causal, read_shard
from envs.protocol import Race, RawObservation, collate_observations
from envs.sc2_worker_pool import WorkerConfig, _PySC2BotInstance


def _strip_orig_mod_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in state_dict.items()}


def _run_parity_check(shard_dir: Path, live_obs_list: list[RawObservation]) -> None:
    """Compares feature distributions between aligned SL replay shards (3.16.1) and live SC2 (4.10)."""
    idx_path = shard_dir / "index.json"
    if not idx_path.exists() or not live_obs_list:
        return
    idx_meta = json.loads(idx_path.read_text(encoding="utf-8"))
    sh0 = idx_meta["shards"][0]
    eps = read_shard(shard_dir / sh0["file"], sh0["codec"])[:8]
    already = bool(idx_meta.get("causal_aligned", False))
    aligned_eps = [align_episode_causal(e, shift_action=not already, zero_is_selected=True) for e in eps]

    rep_sc = np.concatenate([e["scalar"][:64].astype(np.float32) for e in aligned_eps], axis=0)
    rep_sp = np.concatenate([e["spatial"][:64].astype(np.float32) for e in aligned_eps], axis=0)
    rep_en = np.concatenate([e["entities"][:64].astype(np.float32) for e in aligned_eps], axis=0)

    liv_sc = np.stack([o.scalar.astype(np.float32) for o in live_obs_list], axis=0)
    liv_sp = np.stack([o.spatial.astype(np.float32) for o in live_obs_list], axis=0)
    liv_en = np.stack([o.entities.astype(np.float32) for o in live_obs_list], axis=0)

    print("\n=== Sim2Real Feature Parity Audit (Aligned 3.16.1 Replay vs Live 4.10 SC2) ===")
    print(f"  entities[...,12] (is_selected) : replay_max={rep_en[...,12].max():.4f} | live_max={liv_en[...,12].max():.4f}")
    print(f"  entities[...,16] (len orders)  : replay_mean={rep_en[...,16].mean():.4f} | live_mean={liv_en[...,16].mean():.4f}")
    print(f"  scalar[0:6] (econ/food)        : replay={np.round(rep_sc[:,:6].mean(0), 3).tolist()}")
    print(f"                                   live  ={np.round(liv_sc[:,:6].mean(0), 3).tolist()}")
    print(f"  spatial[0:7] (unit raster)     : replay_nz={(rep_sp[:,:7]>0).mean()*100:.2f}% | live_nz={(liv_sp[:,:7]>0).mean()*100:.2f}%")
    print(f"  spatial[8:15] (minimap layers) : replay_ch_mean={np.round(rep_sp[:,8:15].mean((0,2,3)), 3).tolist()}")
    print(f"                                   live_ch_mean  ={np.round(liv_sp[:,8:15].mean((0,2,3)), 3).tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live SC2 Sim2Real Evaluator for SL Checkpoints.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sc2-path", type=str, default=str(ROOT / "data" / "sc2" / "StarCraftII"))
    parser.add_argument("--games", type=int, default=3, help="Number of live games (cycles Z/T/P)")
    parser.add_argument("--difficulty", type=int, default=2, help="SC2 AI difficulty (1=VeryEasy..7=VeryHard)")
    parser.add_argument("--max-steps", type=int, default=900, help="Max agent steps per game (~5.4 min @ step_mul=8)")
    parser.add_argument("--deterministic", action="store_true", help="Use argmax instead of stochastic sampling")
    parser.add_argument("--parity-shard-dir", type=Path, default=None, help="Optional shard dir for Sim2Real feature parity audit")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SCMoEFormerConfig.from_yaml(args.config)
    cfg.dropout = 0.0
    model = SCMoEFormer(cfg).to(device).eval()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = _strip_orig_mod_prefix(ckpt["model"] if "model" in ckpt else ckpt)
    model.load_state_dict(sd, strict=False)
    print(
        f"[eval_sl_live] Loaded {args.checkpoint} (step={ckpt.get('step', '?')}, "
        f"causal_align={ckpt.get('causal_align', False)}, zero_is_selected={ckpt.get('zero_is_selected', False)})"
    )

    wcfg = WorkerConfig(
        backend="pysc2",
        match_mode="bot",
        sc2_path=args.sc2_path,
        bot_difficulty=args.difficulty,
        max_episode_steps=args.max_steps,
    )
    env = _PySC2BotInstance(cfg, wcfg, worker_id=77)
    races = [Race.ZERG, Race.TERRAN, Race.PROTOSS]
    wins = 0
    parity_obs: list[RawObservation] = []

    try:
        for gi in range(args.games):
            r_self = races[gi % 3]
            r_opp = races[(gi + 1) % 3]
            obs, _ = env.reset(self_race=r_self, opp_race=r_opp)
            kv = None
            t0 = time.perf_counter()
            done = False
            info = {}
            while not done:
                if args.parity_shard_dir is not None and len(parity_obs) < 64:
                    parity_obs.append(obs)
                sin = collate_observations([obs], device=device)
                with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    res = model.act(sin, kv_cache=kv, deterministic=args.deterministic)
                kv = res.kv_cache.detach_() if res.kv_cache is not None else None
                act_dict = _action_sample_to_dicts(res.policy.actions)[0]
                obs, _, reward, done, info = env.step(act_dict)
            dt = time.perf_counter() - t0
            ep = info.get("episode_stats") or {}
            won = bool(ep.get("won"))
            wins += int(won)
            print(
                f"  Game {gi + 1}/{args.games} [{r_self.name} vs {r_opp.name} d={args.difficulty}] "
                f"outcome={ep.get('outcome')} ({dt:.1f}s) | cmd_rate={ep.get('cmd_rate', 0)*100:.1f}% "
                f"epm={ep.get('epm', 0):.0f} | workers={ep.get('peak_workers')} army={ep.get('peak_army')} "
                f"bases={ep.get('expansions')} min={ep.get('avg_minerals', 0):.0f} killed={ep.get('killed_value', 0):.0f}"
            )
            print(f"    units={ep.get('unit_comp')} | top_abilities={ep.get('top_abilities')}")
    finally:
        env.close()
    if args.parity_shard_dir is not None and parity_obs:
        _run_parity_check(args.parity_shard_dir, parity_obs)
    print(f"[eval_sl_live] Summary: {wins}/{args.games} wins vs Built-in AI d={args.difficulty}")


if __name__ == "__main__":
    main()
