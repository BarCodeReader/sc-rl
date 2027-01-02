#!/usr/bin/env python3
"""Live Headless SC2 4.10 Evaluator & Automatic Milestone Recorder (Native .SC2Replay + Web 2D Replay).

Features:
  1. Plays N real 1v1 games vs Blizzard Built-in AI (cycles Zerg / Terran / Protoss).
  2. Automatically exports native `.SC2Replay` files (~40 KB each -> copy to Mac/Windows SC2 +
     `scripts/render_3d_replay.py` to record 1080p 3D real-engine MP4 videos!).
  3. Automatically exports interactive 2D tactical replay JSONs (`results/replays_2d/`) compatible
     with our Section 07A web replay theater.
  4. Optional `--watch-every-steps 5000` background sidecar mode: watches `best.pt` during an active
     SL run and automatically records a 3-race milestone showcase at step 5k / 10k / 15k / 20k / 30k!

Examples:
  # One-shot evaluation + record 3 races (.SC2Replay + 2D JSON)
  python3 scripts/eval_sl_live.py --checkpoint checkpoints/sl/sl_allrace_v5_causal/best.pt --games 3 --max-steps 1200

  # Background milestone recorder alongside active 8xH100 training (uses ~0.4GB on cuda:7)
  python3 scripts/eval_sl_live.py --checkpoint checkpoints/sl/sl_allrace_v5_causal/best.pt \
    --games 3 --difficulty 2 --max-steps 1200 --watch-every-steps 5000 --stop-at-step 30000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algos.rl_league_train import _action_sample_to_dicts
from common.models import SCMoEFormer, SCMoEFormerConfig
from common.telemetry import LarkReporter
from data.shard_dataset import align_episode_causal, read_shard
from envs.protocol import Race, RawObservation, collate_observations
from envs.raw_extractor import unpack_spatial_v8
from envs.sc2_worker_pool import WorkerConfig, _PySC2BotInstance

RACE_CAPS = {0: "Zerg", 1: "Terran", 2: "Protoss"}
AI_DIFF_NAMES = {
    1: "VeryEasy",
    2: "Easy",
    3: "Medium",
    4: "MediumHard",
    5: "Hard",
    6: "Harder",
    7: "VeryHard",
    8: "CheatVision",
}


def _strip_orig_mod_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in state_dict.items()}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _load_ckpt_safe(path: Path, retries: int = 5) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            last_exc = exc
            time.sleep(2.0 + attempt)
    assert last_exc is not None
    raise last_exc


def _append_2d_replay(
    dir_2d: Path,
    run_tag: str,
    step: int,
    game_idx: int,
    self_race: int,
    opp_race: int,
    opp_label: str,
    map_name: str,
    ep_stats: dict[str, Any],
    frames_2d: list[dict[str, Any]],
) -> str:
    if not frames_2d:
        return ""
    dir_2d.mkdir(parents=True, exist_ok=True)
    r1, r2 = RACE_CAPS.get(self_race, "Zerg"), RACE_CAPS.get(opp_race, "Terran")
    matchup = f"{r1[0]}v{r2[0]}"
    outcome = str(ep_stats.get("outcome", "done"))
    tag = f"sl_step{step:05d}"
    fname = f"{run_tag}_{tag}_g{game_idx:02d}_{matchup}_{outcome}.json"
    payload = {
        "id": f"{run_tag}_{tag}_g{game_idx:02d}",
        "run_id": run_tag,
        "tag": tag,
        "update": step,
        "game_idx": game_idx,
        "matchup": matchup,
        "p1_race": r1,
        "p2_race": r2,
        "p1_label": f"{run_tag} @ step {step:,}",
        "p2_label": opp_label,
        "map": map_name,
        "outcome": outcome,
        "won": bool(ep_stats.get("won")),
        "duration_sec": ep_stats.get("duration_sec", 0.0),
        "killed_value": ep_stats.get("killed_value", 0.0),
        "min_win_prob": ep_stats.get("min_win_prob", 0.5),
        "is_comeback": bool(ep_stats.get("is_comeback")),
        "frames": frames_2d,
    }
    (dir_2d / fname).write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")

    idx_path = dir_2d / "index.json"
    entries: list[dict[str, Any]] = []
    if idx_path.exists():
        try:
            entries = json.loads(idx_path.read_text(encoding="utf-8")).get("replays", [])
        except Exception:
            entries = []
    meta_entry = {k: v for k, v in payload.items() if k != "frames"} | {"file": fname, "num_frames": len(frames_2d)}
    entries = [e for e in entries if e.get("file") != fname] + [meta_entry]
    _write_json_atomic(idx_path, {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "replays": entries[-32:]})
    return fname


def _append_sc2_replay(
    dir_sc2: Path,
    run_tag: str,
    step: int,
    game_idx: int,
    self_race: int,
    opp_race: int,
    opp_label: str,
    map_name: str,
    ep_stats: dict[str, Any],
    replay_bytes: bytes,
) -> str:
    if not replay_bytes:
        return ""
    dir_sc2.mkdir(parents=True, exist_ok=True)
    r1, r2 = RACE_CAPS.get(self_race, "Zerg"), RACE_CAPS.get(opp_race, "Terran")
    matchup = f"{r1[0]}v{r2[0]}"
    outcome = str(ep_stats.get("outcome", "done"))
    tag = f"sl_step{step:05d}"
    rname = f"{run_tag}_{tag}_g{game_idx:02d}_{matchup}_{outcome}.SC2Replay"
    (dir_sc2 / rname).write_bytes(replay_bytes)

    cat_path = dir_sc2 / "replay_catalog.json"
    entries: list[dict[str, Any]] = []
    if cat_path.exists():
        try:
            entries = json.loads(cat_path.read_text(encoding="utf-8")).get("replays", [])
        except Exception:
            entries = []
    entry = {
        "file": rname,
        "tag": tag,
        "update": step,
        "game_idx": game_idx,
        "matchup": matchup,
        "p1_race": r1,
        "p2_race": r2,
        "opponent_id": opp_label,
        "map": map_name,
        "outcome": outcome,
        "won": bool(ep_stats.get("won")),
        "main_elo": 1500.0,
        "duration_sec": ep_stats.get("duration_sec", 0.0),
        "killed_value": ep_stats.get("killed_value", 0.0),
        "total_clash_value": ep_stats.get("total_clash_value", 0.0),
        "min_win_prob": ep_stats.get("min_win_prob", 0.5),
        "is_comeback": bool(ep_stats.get("is_comeback")),
        "cmd_rate": ep_stats.get("cmd_rate", 0.0),
        "epm": ep_stats.get("epm", 0.0),
        "peak_workers": ep_stats.get("peak_workers", 0),
        "peak_army": ep_stats.get("peak_army", 0),
        "unit_comp": ep_stats.get("unit_comp", {}),
    }
    entries = [e for e in entries if e.get("file") != rname] + [entry]
    _write_json_atomic(
        cat_path,
        {
            "run_id": run_tag,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "how_to_render_3d_mp4": f"python3 scripts/render_3d_replay.py --replay results/sc2_replays/{run_tag}/<file>.SC2Replay",
            "replays": entries,
        },
    )
    return rname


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
    rep_sp = np.concatenate(
        [
            e["spatial"][:64].astype(np.float32)
            if "spatial" in e
            else unpack_spatial_v8(e["spatial_bits"][:64], e["spatial_u8"][:64])
            for e in aligned_eps
        ],
        axis=0,
    )
    rep_en = np.concatenate([e["entities"][:64].astype(np.float32) for e in aligned_eps], axis=0)

    liv_sc = np.stack([o.scalar.astype(np.float32) for o in live_obs_list], axis=0)
    liv_sp = np.stack([o.spatial.astype(np.float32) for o in live_obs_list], axis=0)
    liv_en = np.stack([o.entities.astype(np.float32) for o in live_obs_list], axis=0)

    print("\n=== Sim2Real Feature Parity Audit (Aligned 3.16.1 Replay vs Live 4.10 SC2) ===")
    print(f"  entities[...,12] (is_selected) : replay_max={rep_en[...,12].max():.4f} | live_max={liv_en[...,12].max():.4f}")
    print(f"  entities[...,16] (len orders)  : replay_mean={rep_en[...,16].mean():.4f} | live_mean={liv_en[...,16].mean():.4f}")
    print(f"  entities[...,22] (v6 vocab id) : replay_max={rep_en[...,22].max():.1f} nz={(rep_en[...,22]>0).mean()*100:.2f}% | live_max={liv_en[...,22].max():.1f} nz={(liv_en[...,22]>0).mean()*100:.2f}%")
    print(f"  scalar[0:12]                   : replay={np.round(rep_sc[:,:12].mean(0), 3).tolist()}")
    print(f"                                   live  ={np.round(liv_sc[:,:12].mean(0), 3).tolist()}")
    print(f"  spatial[0:8]   (ch0..7 mean)   : replay={np.round(rep_sp[:,:8].mean((0,2,3)), 4).tolist()}")
    print(f"                                   live  ={np.round(liv_sp[:,:8].mean((0,2,3)), 4).tolist()}")
    print(f"  spatial[8:16]  (ch8..15 mean)  : replay={np.round(rep_sp[:,8:16].mean((0,2,3)), 4).tolist()}")
    print(f"                                   live  ={np.round(liv_sp[:,8:16].mean((0,2,3)), 4).tolist()}")
    if rep_sp.shape[1] >= 24 and liv_sp.shape[1] >= 24:
        print(f"  spatial[16:24] (ch16..23 mean) : replay={np.round(rep_sp[:,16:24].mean((0,2,3)), 4).tolist()}")
        print(f"                                   live  ={np.round(liv_sp[:,16:24].mean((0,2,3)), 4).tolist()}")


def _detect_live_anomalies(race_name: str, ep: dict[str, Any], step: int) -> list[str]:
    """Gate 2 automatic circuit-breaker detector for milestone live games (zero-rule telemetry only!)."""
    if step < 4000:
        return []
    alerts: list[str] = []
    cmd_r = float(ep.get("cmd_rate", 0.0) or 0.0)
    if cmd_r > 0.75:
        alerts.append(f"{race_name} cmd_rate={cmd_r*100:.1f}% > 75% (spam loop!)")
    elif cmd_r < 0.10:
        alerts.append(f"{race_name} cmd_rate={cmd_r*100:.1f}% < 10% (NO-OP collapse!)")
    fb_r = float(ep.get("fallback_units_rate", 0.0) or 0.0)
    if fb_r > 0.10:
        alerts.append(f"{race_name} fallback={fb_r*100:.1f}% > 10%")
    dur_s = float(ep.get("duration_sec", 0.0) or 0.0)
    wk = int(ep.get("peak_workers", 0) or 0)
    if dur_s >= 420.0 and wk < 18:
        alerts.append(f"{race_name} peak_workers={wk} < 18 at {dur_s/60:.1f}m")
    th_att = int(ep.get("townhall_build_att", 0) or 0)
    th_ok = int(ep.get("townhall_build_ok", 0) or 0)
    if th_att >= 5 and th_ok == 0:
        alerts.append(f"{race_name} 5x5_townhall=0/{th_att} (placement failure!)")
    top_ab = ep.get("top_abilities") or []
    total_ab = sum(int(x[1]) for x in top_ab)
    if total_ab >= 20:
        for nm, cnt in top_ab:
            if str(nm).lower() != "smart" and (int(cnt) / float(total_ab)) > 0.55:
                alerts.append(f"{race_name} single-ability loop '{nm}'={cnt}/{total_ab} ({int(cnt)/total_ab*100:.0f}%)")
                break
    return alerts


def _evaluate_once(
    model: SCMoEFormer,
    cfg: SCMoEFormerConfig,
    device: torch.device,
    ckpt_path: Path,
    run_tag: str,
    args: argparse.Namespace,
) -> int:
    ckpt = _load_ckpt_safe(ckpt_path)
    step = int(ckpt.get("step", 0))
    sd = _strip_orig_mod_prefix(ckpt["model"] if "model" in ckpt else ckpt)
    model.load_state_dict(sd, strict=False)
    model.eval()
    print(
        f"\n[eval_sl_live] Loaded {ckpt_path} (step={step:,}, best_val={ckpt.get('best_val_loss', '?')}, "
        f"causal_align={ckpt.get('causal_align', False)}, device={device})",
        flush=True,
    )

    wcfg = WorkerConfig(
        backend="pysc2",
        match_mode="bot",
        sc2_path=args.sc2_path,
        bot_difficulty=args.difficulty,
        max_episode_steps=args.max_steps,
        forbid_neutral_attack_hijack=bool(getattr(args, "ablate_no_neutral_attack_hijack", False)),
    )
    env = _PySC2BotInstance(cfg, wcfg, worker_id=0)
    race_filter = str(getattr(args, "race", "all") or "all").lower()
    race_lookup = {"zerg": Race.ZERG, "terran": Race.TERRAN, "protoss": Race.PROTOSS}
    races = [Race.ZERG, Race.TERRAN, Race.PROTOSS]
    opp_label = f"Built-in AI ({AI_DIFF_NAMES.get(args.difficulty, f'd{args.difficulty}')})"
    wins = 0
    parity_obs: list[RawObservation] = []
    milestone_alerts: list[str] = []

    try:
        for gi in range(args.games):
            if race_filter in race_lookup:
                r_self = race_lookup[race_filter]
                r_opp = races[(int(r_self) + gi + 1) % 3]
            else:
                r_self = races[gi % 3]
                r_opp = races[(gi + 1) % 3]
            obs, _ = env.reset(self_race=r_self, opp_race=r_opp)
            # Always capture 2D replay frames for live web playback
            env._tracker.record_2d = True
            kv = None
            t0 = time.perf_counter()
            done = False
            info: dict[str, Any] = {}
            game_parity_taken = 0
            parity_quota_per_game = max(16, 72 // max(1, int(args.games)))
            while not done:
                if args.parity_shard_dir is not None and game_parity_taken < parity_quota_per_game:
                    parity_obs.append(obs)
                    game_parity_taken += 1
                sin = collate_observations([obs], device=device)
                with torch.no_grad(), torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    res = model.act(
                        sin,
                        kv_cache=kv,
                        deterministic=args.deterministic,
                        temperature=float(getattr(args, "temperature", 1.0)),
                        arg_temperature=getattr(args, "arg_temperature", None),
                    )
                kv = res.kv_cache.detach_() if res.kv_cache is not None else None
                moe_top2: list[list[float]] = []
                if res.moe_metrics.router_probs is not None:
                    rp = res.moe_metrics.router_probs.detach().float().view(-1)
                    tv, ti = torch.topk(rp, k=min(2, rp.numel()))
                    moe_top2 = [[int(ti[k]), round(float(tv[k]), 2)] for k in range(tv.numel())]
                act_dict = _action_sample_to_dicts(res.policy.actions)[0]
                mpm = float(res.policy.masked_prob_mass[0].item()) if res.policy.masked_prob_mass is not None else None
                obs, _, _, done, info = env.step(
                    act_dict, step_meta={"win_prob": 0.5, "moe_top2": moe_top2, "masked_prob_mass": mpm}
                )

            dt = time.perf_counter() - t0
            ep = info.get("episode_stats") or {}
            won = bool(ep.get("won"))
            wins += int(won)

            # Always save native .SC2Replay directly from live SC2 controller (~40 KB, 100% authentic 3D replay!)
            saved_sc2 = ""
            if args.save_replay_dir is not None:
                sc2_bytes = info.get("sc2_replay_bytes")
                if not sc2_bytes:
                    try:
                        sc2_bytes = env._ctrl.save_replay()
                    except Exception:
                        sc2_bytes = None
                if sc2_bytes:
                    saved_sc2 = _append_sc2_replay(
                        args.save_replay_dir,
                        run_tag,
                        step,
                        gi + 1,
                        int(r_self),
                        int(r_opp),
                        opp_label,
                        str(info.get("map", "")),
                        ep,
                        sc2_bytes,
                    )

            saved_2d = ""
            if args.save_2d_dir is not None:
                frames_2d = info.get("frames_2d") or list(env._tracker.frames_2d)
                if frames_2d:
                    saved_2d = _append_2d_replay(
                        args.save_2d_dir,
                        run_tag,
                        step,
                        gi + 1,
                        int(r_self),
                        int(r_opp),
                        opp_label,
                        str(info.get("map", "")),
                        ep,
                        frames_2d,
                    )

            acc_r = ep.get("cmd_accept_rate")
            acc_str = f" accept={acc_r*100:.0f}%" if acc_r is not None else ""
            b_att = int(ep.get("build_attempts", 0) or 0)
            b_ok = int(ep.get("build_accepted", 0) or 0)
            b_str = f" build={b_ok}/{b_att}" if b_att > 0 else ""
            th_att = int(ep.get("townhall_build_att", 0) or 0)
            th_ok = int(ep.get("townhall_build_ok", 0) or 0)
            th_str = f" 5x5TH={th_ok}/{th_att}" if th_att > 0 else ""
            fb_r = ep.get("fallback_units_rate")
            fb_str = f" fb={fb_r*100:.0f}%" if fb_r is not None else ""
            ah_c = int(ep.get("neutral_attack_hijack_cnt", 0) or 0)
            mpm_v = ep.get("avg_masked_prob_mass")
            mpm_str = f" masked_p={mpm_v*100:.0f}%" if mpm_v is not None else ""
            print(
                f"  Game {gi + 1}/{args.games} [{r_self.name} vs {r_opp.name} d={args.difficulty}] "
                f"outcome={ep.get('outcome')} ({dt:.1f}s) | cmd_rate={ep.get('cmd_rate', 0)*100:.1f}%{acc_str}{b_str}{th_str}{fb_str} "
                f"atk_hijack={ah_c}{mpm_str} epm={ep.get('epm', 0):.0f} | workers={ep.get('peak_workers')} army={ep.get('peak_army')} "
                f"bases={ep.get('expansions')} min={ep.get('avg_minerals', 0):.0f} killed={ep.get('killed_value', 0):.0f}",
                flush=True,
            )
            print(
                f"    units={ep.get('unit_comp')} | top_abilities={ep.get('top_abilities')} | "
                f"top_rej={ep.get('top_reject_codes', [])[:4]}",
                flush=True,
            )
            game_alerts = _detect_live_anomalies(r_self.name, ep, step)
            if game_alerts:
                milestone_alerts.extend(game_alerts)
                print(f"    🚨 [GATE2-ALERT] {' | '.join(game_alerts)}", flush=True)
            if saved_sc2 or saved_2d:
                print(f"    💾 saved: .SC2Replay={saved_sc2 or '-'} | 2D_JSON={saved_2d or '-'}", flush=True)
    finally:
        env.close()

    if args.parity_shard_dir is not None and parity_obs:
        _run_parity_check(args.parity_shard_dir, parity_obs)
    if milestone_alerts:
        alert_text = " ; ".join(milestone_alerts)
        print(f"🚨 [eval_sl_live] GATE 2 ANOMALY CIRCUIT-BREAKER @step {step:,}: {alert_text}", flush=True)
        lark = LarkReporter()
        if lark.enabled:
            try:
                lark.send_card(
                    run_id=f"{run_tag} (watch-record)",
                    phase="sl_live_eval",
                    status="alert",
                    metrics={"step": step, "total_steps": getattr(args, "stop_at_step", step)},
                    alert=f"Gate 2 Live Anomaly @ step {step:,}: {alert_text}",
                    force=True,
                )
            except Exception as exc:
                print(f"[eval_sl_live] Warning: Lark alert send failed: {exc}", flush=True)
    print(f"[eval_sl_live] Milestone step={step:,} summary: {wins}/{args.games} wins vs {opp_label}", flush=True)
    return step


def main() -> None:
    parser = argparse.ArgumentParser(description="Live SC2 Sim2Real Evaluator & Milestone .SC2Replay / 2D Recorder.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-tag", type=str, default="", help="Tag used in replay filenames (defaults to ckpt parent dir)")
    parser.add_argument("--sc2-path", type=str, default=str(ROOT / "data" / "sc2" / "StarCraftII"))
    parser.add_argument("--device", type=str, default="", help="Torch device (default: cuda:7 on 8xGPU else cuda:0/cpu)")
    parser.add_argument("--games", type=int, default=3, help="Number of live games per milestone (cycles Z/T/P)")
    parser.add_argument("--race", choices=["all", "zerg", "terran", "protoss"], default="all", help="Play all 3 races or focus on 1 race")
    parser.add_argument("--difficulty", type=int, default=2, help="SC2 AI difficulty (1=VeryEasy..7=VeryHard)")
    parser.add_argument("--max-steps", type=int, default=1200, help="Max agent steps per game (~7.1 min @ step_mul=8)")
    parser.add_argument("--deterministic", action="store_true", help="Use argmax instead of stochastic sampling")
    parser.add_argument("--temperature", type=float, default=1.0, help="action_type sampling temperature (keep 1.0 to avoid amplifying NO-OP)")
    parser.add_argument("--arg-temperature", type=float, default=None, help="Optional separate temperature for argument heads (selected_units/target_unit/target_xy)")
    parser.add_argument(
        "--ablate-no-neutral-attack-hijack",
        action="store_true",
        help="Diagnostic A/B ablation ONLY: prevent Attack/Move/Patrol from targeting neutral alliance==3 units",
    )
    parser.add_argument("--save-replay-dir", type=Path, default=None, help="Output dir for native .SC2Replay files")
    parser.add_argument("--save-2d-dir", type=Path, default=Path("results/replays_2d"), help="Output dir for playable 2D JSONs")
    parser.add_argument("--no-save-2d", action="store_true", help="Disable 2D JSON export")
    parser.add_argument("--parity-shard-dir", type=Path, default=None, help="Optional shard dir for Sim2Real feature parity audit")
    parser.add_argument("--watch-every-steps", type=int, default=0, help="If >0, run as background sidecar recording every +N steps")
    parser.add_argument("--poll-sec", type=float, default=120.0, help="Polling interval in watch mode (seconds)")
    parser.add_argument("--stop-at-step", type=int, default=30000, help="Auto-exit watch mode once recorded step >= this")
    args = parser.parse_args()

    run_tag = args.run_tag or args.checkpoint.parent.name or "sl_eval"
    if args.save_replay_dir is None:
        args.save_replay_dir = Path("results/sc2_replays") / run_tag
    if args.no_save_2d:
        args.save_2d_dir = None

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        n_gpu = torch.cuda.device_count()
        # Use last GPU (e.g. cuda:7) so Rank 0 DDP GPU stays untouched during live sidecar recording
        device = torch.device(f"cuda:{n_gpu - 1}" if n_gpu > 1 else "cuda:0")
    else:
        device = torch.device("cpu")

    cfg = SCMoEFormerConfig.from_yaml(args.config)
    if args.checkpoint.exists():
        try:
            _probe_ckpt = _load_ckpt_safe(args.checkpoint)
            if isinstance(_probe_ckpt, dict) and isinstance(_probe_ckpt.get("config"), dict):
                cfg = SCMoEFormerConfig.from_dict(_probe_ckpt["config"])
            del _probe_ckpt
        except Exception:
            pass
    cfg.dropout = 0.0
    model = SCMoEFormer(cfg).to(device).eval()

    if args.watch_every_steps <= 0:
        _evaluate_once(model, cfg, device, args.checkpoint, run_tag, args)
        return

    print(
        f"[eval_sl_live] 🎥 Background Milestone Recorder started!\n"
        f"  Watching     : {args.checkpoint} (every +{args.watch_every_steps:,} steps up to {args.stop_at_step:,})\n"
        f"  Device       : {device} | Games/milestone: {args.games} (Z/T/P) | Max steps: {args.max_steps}\n"
        f"  .SC2Replay ->: {args.save_replay_dir}\n"
        f"  2D Replays ->: {args.save_2d_dir}",
        flush=True,
    )
    last_recorded_step = -10**9
    last_seen_mtime_ns = -1
    while True:
        if args.checkpoint.exists():
            try:
                cur_mtime_ns = args.checkpoint.stat().st_mtime_ns
            except OSError:
                cur_mtime_ns = -1
            if cur_mtime_ns != last_seen_mtime_ns:
                try:
                    ckpt_meta = _load_ckpt_safe(args.checkpoint)
                    cur_step = int(ckpt_meta.get("step", 0))
                    del ckpt_meta
                    last_seen_mtime_ns = cur_mtime_ns
                except Exception as exc:
                    print(f"[eval_sl_live] Transient checkpoint read warning: {exc}", flush=True)
                    cur_step = -1
                if cur_step >= 0 and (last_recorded_step < 0 or cur_step - last_recorded_step >= args.watch_every_steps or cur_step >= args.stop_at_step):
                    recorded = _evaluate_once(model, cfg, device, args.checkpoint, run_tag, args)
                    last_recorded_step = recorded
                    if recorded >= args.stop_at_step:
                        print(f"[eval_sl_live] Reached target step {recorded:,} >= {args.stop_at_step:,}. Exiting cleanly!", flush=True)
                        break
        time.sleep(max(10.0, float(args.poll_sec)))


if __name__ == "__main__":
    main()
