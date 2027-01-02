#!/usr/bin/env python3
"""Offline Parallel Built-in AI Ladder Arena (Easy -> Hard -> Elite) for SL & RL Checkpoints.

Evaluates one or more checkpoints (v4 / v5 / v6 / v7 / RL — auto-restores exact `SCMoEFormerConfig`
from `ckpt['config']`) in parallel full-length 1v1 matches vs Blizzard Built-in AI:
  - Difficulty 2 : Easy
  - Difficulty 3 : Medium
  - Difficulty 5 : Hard
  - Difficulty 7 : VeryHard (official SC2 "Elite" tier!)
  - Difficulty 8 : CheatVision (optional stress tier)

Features:
  1. Runs `num_workers` headless SC2 4.10 games concurrently with batched BF16 GPU inference & KV-Cache
     (e.g. 18 parallel workers = 6 Zerg + 6 Terran + 6 Protoss -> 18 full 25-min games in ~5-8 min!).
  2. Strict 1:1:1 race balance (`balanced_races=True`) across all 9 matchups.
  3. Zero-rule pure end-to-end execution + full SC2 `ActionResult` rejection diagnostics
     (`cmd_accept_rate`, `build_accept_rate`, `fallback_units_rate`, `top_build_reject_codes`).
  4. Saves/merges structured `results/ai_ladder_benchmark.json` for `scripts/build_report.py` -> HTML.
  5. Exports highlight `.SC2Replay` & 2D JSON files for victories & epic games.

Example:
  python3 scripts/eval_ai_ladder.py \
    --models v5_best=checkpoints/sl/sl_allrace_v5_causal/best.pt v6_best=checkpoints/sl/sl_allrace_v6_spatial128/best.pt \
    --difficulties 2,5,7 --games-per-diff 18 --num-workers 18 --max-steps 4200
"""

from __future__ import annotations

import argparse
import collections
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
from envs.protocol import collate_observations
from envs.sc2_worker_pool import SC2WorkerPool, WorkerConfig

DIFF_LABELS: dict[int, str] = {
    1: "VeryEasy",
    2: "Easy",
    3: "Medium",
    4: "MediumHard",
    5: "Hard",
    6: "Harder",
    7: "Elite",       # SC2 Difficulty.VeryHard == UI "Elite"
    8: "CheatVision",
    9: "CheatMoney",
    10: "CheatInsane",
}
DIFF_ELO_ANCHOR: dict[int, float] = {
    1: 900.0,
    2: 1100.0,
    3: 1300.0,
    4: 1420.0,
    5: 1550.0,
    6: 1680.0,
    7: 1850.0,  # Elite (~Gold/Platinum human baseline)
    8: 2000.0,
}
RACE_NAMES = ("zerg", "terran", "protoss")


def _strip_orig_mod_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in state_dict.items()}


def _load_model_from_ckpt(
    ckpt_path: Path,
    fallback_cfg_path: Path,
    device: torch.device,
) -> tuple[SCMoEFormer, SCMoEFormerConfig, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict):
        cfg = SCMoEFormerConfig.from_dict(ckpt["config"])
    else:
        cfg = SCMoEFormerConfig.from_yaml(fallback_cfg_path)
    cfg.dropout = 0.0
    model = SCMoEFormer(cfg).to(device).eval()
    sd = _strip_orig_mod_prefix(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    model.load_state_dict(sd, strict=False)
    meta = {
        "step": int(ckpt.get("step", 0)) if isinstance(ckpt, dict) else 0,
        "best_val_loss": ckpt.get("best_val_loss") if isinstance(ckpt, dict) else None,
        "spatial_size": cfg.spatial_size,
        "num_action_types": cfg.num_action_types,
        "use_v6_vocab": cfg.use_v6_vocab,
        "use_v6_spatial": cfg.use_v6_spatial,
        "use_v7_vocab": cfg.use_v7_vocab,
        "use_target_unit_null": cfg.use_target_unit_null,
        "use_sel_state_v7": cfg.use_sel_state_v7,
        "use_fine_conv_v7": cfg.use_fine_conv_v7,
        "use_v8_spatial": getattr(cfg, "use_v8_spatial", False),
        "use_fine_conv_v8": getattr(cfg, "use_fine_conv_v8", False),
        "use_entity_scatter_v8": getattr(cfg, "use_entity_scatter_v8", False),
        "border_only_pos_v8": getattr(cfg, "border_only_pos_v8", False),
        "use_hybrid_2d_rope": cfg.use_hybrid_2d_rope,
        "monotonic_selected_units": cfg.monotonic_selected_units,
    }
    return model, cfg, meta


def _parse_model_specs(raw_specs: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for item in raw_specs:
        if "=" in item:
            name, path_s = item.split("=", 1)
            out.append((name.strip(), Path(path_s.strip())))
        else:
            p = Path(item.strip())
            tag = p.parent.name if p.parent.name not in ("", ".", "sl", "rl") else p.stem
            out.append((tag, p))
    return out


def _estimate_ladder_elo(tier_results: dict[str, dict[str, Any]]) -> float:
    """Computes a monotonic Bradley-Terry MLE Elo from winrates across evaluated tiers.

    Unlike naive per-tier logit averaging (where losing 0/18 to Elite artificially raised
    Elo above losing 0/18 only to Easy), MLE with a weak prior ensures that losing to a
    harder opponent never inflates Elo and scoring a tie/win always increases Elo.
    """
    obs: list[tuple[float, float, float]] = []
    for d_key, stat in tier_results.items():
        diff_id = int(stat.get("difficulty", d_key.lstrip("d")))
        n_g = float(stat.get("games", 0))
        if n_g <= 0:
            continue
        anchor = DIFF_ELO_ANCHOR.get(diff_id, 1500.0)
        score = float(stat.get("wins", 0)) + 0.5 * float(stat.get("ties", 0))
        obs.append((anchor, n_g, score))
    if not obs:
        return 0.0

    # Weak Gaussian prior centered at 900 (sigma=350) keeps 0% / 100% runs bounded & monotonic
    prior_mu, prior_inv_var = 900.0, 1.0 / (350.0 ** 2)
    scale = float(np.log(10.0) / 400.0)

    def _grad(theta: float) -> float:
        g = -(theta - prior_mu) * prior_inv_var
        for anchor, n_g, score in obs:
            p = 1.0 / (1.0 + float(np.exp(-scale * (theta - anchor))))
            g += scale * (score - n_g * p)
        return g

    lo, hi = 400.0, 2600.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if _grad(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 1)


def _aggregate_games(games: list[dict[str, Any]], diff_id: int) -> dict[str, Any]:
    n = len(games)
    wins = sum(1 for g in games if g["outcome"] == "victory")
    losses = sum(1 for g in games if g["outcome"] == "defeat")
    ties = n - wins - losses

    def _mean(key: str) -> float:
        vals = [float(g[key]) for g in games if g.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else 0.0

    b_att = sum(int(g.get("build_attempts", 0) or 0) for g in games)
    b_ok = sum(int(g.get("build_accepted", 0) or 0) for g in games)
    be_att = sum(int(g.get("build_early_att", 0) or 0) for g in games)
    be_ok = sum(int(g.get("build_early_ok", 0) or 0) for g in games)
    bl_att = sum(int(g.get("build_late_att", 0) or 0) for g in games)
    bl_ok = sum(int(g.get("build_late_ok", 0) or 0) for g in games)
    th_att = sum(int(g.get("townhall_build_att", 0) or 0) for g in games)
    th_ok = sum(int(g.get("townhall_build_ok", 0) or 0) for g in games)

    rej_all: collections.Counter[str] = collections.Counter()
    rej_bld: collections.Counter[str] = collections.Counter()
    rej_th: collections.Counter[str] = collections.Counter()
    ab_ok_agg: collections.Counter[str] = collections.Counter()
    ab_att_agg: collections.Counter[str] = collections.Counter()
    per_map_counts: dict[str, list[int]] = {}
    for g in games:
        for code, cnt in g.get("top_reject_codes") or []:
            rej_all[str(code)] += int(cnt)
        for code, cnt in g.get("top_build_reject_codes") or []:
            rej_bld[str(code)] += int(cnt)
        for code, cnt in g.get("top_townhall_reject_codes") or []:
            rej_th[str(code)] += int(cnt)
        for row in g.get("per_ability_stats") or []:
            if len(row) >= 3:
                ab_ok_agg[str(row[0])] += int(row[1])
                ab_att_agg[str(row[0])] += int(row[2])
        mp = str(g.get("map") or "unknown")
        st = per_map_counts.setdefault(mp, [0, 0, 0, 0])  # [games, wins, losses, ties]
        st[0] += 1
        if g["outcome"] == "victory":
            st[1] += 1
        elif g["outcome"] == "defeat":
            st[2] += 1
        else:
            st[3] += 1
    per_ability_top12 = [
        {
            "ability": k,
            "ok": int(ab_ok_agg.get(k, 0)),
            "att": int(v),
            "rate": round(ab_ok_agg.get(k, 0) / max(1, v), 4),
        }
        for k, v in ab_att_agg.most_common(12)
    ]
    per_map = {
        mp: {"games": v[0], "wins": v[1], "losses": v[2], "ties": v[3], "win_rate": round(v[1] / max(1, v[0]), 4)}
        for mp, v in sorted(per_map_counts.items())
    }

    per_race: dict[str, dict[str, Any]] = {}
    for rname in RACE_NAMES:
        rg = [g for g in games if g.get("self_race") == rname]
        if not rg:
            continue
        rw = sum(1 for g in rg if g["outcome"] == "victory")
        rl = sum(1 for g in rg if g["outcome"] == "defeat")
        rt = len(rg) - rw - rl
        r_ba = sum(int(g.get("build_attempts", 0) or 0) for g in rg)
        r_bo = sum(int(g.get("build_accepted", 0) or 0) for g in rg)
        acc_vals = [float(g["cmd_accept_rate"]) for g in rg if g.get("cmd_accept_rate") is not None]
        per_race[rname] = {
            "games": len(rg),
            "wins": rw,
            "losses": rl,
            "ties": rt,
            "win_rate": round(rw / len(rg), 4),
            "cmd_rate": round(float(np.mean([g.get("cmd_rate", 0.0) for g in rg])), 4),
            "cmd_accept_rate": round(float(np.mean(acc_vals)), 4) if acc_vals else None,
            "build_attempts": r_ba,
            "build_accepted": r_bo,
            "build_accept_rate": round(r_bo / r_ba, 4) if r_ba > 0 else None,
            "epm": round(float(np.mean([g.get("epm", 0.0) for g in rg])), 1),
            "peak_workers": round(float(np.mean([g.get("peak_workers", 0.0) for g in rg])), 1),
            "peak_army": round(float(np.mean([g.get("peak_army", 0.0) for g in rg])), 1),
            "expansions": round(float(np.mean([g.get("expansions", 1.0) for g in rg])), 2),
            "avg_duration_min": round(float(np.mean([g.get("duration_sec", 0.0) for g in rg])) / 60.0, 1),
        }

    return {
        "difficulty": diff_id,
        "difficulty_name": DIFF_LABELS.get(diff_id, f"d{diff_id}"),
        "games": n,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": round(wins / max(1, n), 4),
        "loss_rate": round(losses / max(1, n), 4),
        "tie_rate": round(ties / max(1, n), 4),
        "cmd_rate": _mean("cmd_rate"),
        "cmd_accept_rate": _mean("cmd_accept_rate"),
        "build_attempts": b_att,
        "build_accepted": b_ok,
        "build_accept_rate": round(b_ok / b_att, 4) if b_att > 0 else None,
        "build_early_rate": round(be_ok / be_att, 4) if be_att > 0 else None,
        "build_late_rate": round(bl_ok / bl_att, 4) if bl_att > 0 else None,
        "townhall_build_attempts": th_att,
        "townhall_build_accepted": th_ok,
        "townhall_build_rate": round(th_ok / th_att, 4) if th_att > 0 else None,
        "top_townhall_reject_codes": rej_th.most_common(5),
        "per_ability_top12": per_ability_top12,
        "per_map": per_map,
        "fallback_units_rate": _mean("fallback_units_rate"),
        "neutral_hijack_cnt": sum(int(g.get("neutral_hijack_cnt", 0) or 0) for g in games),
        "neutral_attack_hijack_cnt": sum(int(g.get("neutral_attack_hijack_cnt", 0) or 0) for g in games),
        "neutral_hijack_rate": _mean("neutral_hijack_rate"),
        "avg_masked_prob_mass": _mean("avg_masked_prob_mass"),
        "epm": round(_mean("epm"), 1),
        "peak_workers": round(_mean("peak_workers"), 1),
        "peak_army": round(_mean("peak_army"), 1),
        "expansions": round(_mean("expansions"), 2),
        "killed_value": round(_mean("killed_value"), 1),
        "kill_loss_ratio": round(_mean("kill_loss_ratio"), 3),
        "avg_duration_min": round(_mean("duration_sec") / 60.0, 1),
        "top_reject_codes": rej_all.most_common(6),
        "top_build_reject_codes": rej_bld.most_common(6),
        "per_race": per_race,
    }


def evaluate_model_on_ladder(
    model_name: str,
    ckpt_path: Path,
    difficulties: list[int],
    games_per_diff: int,
    num_workers: int,
    max_steps: int,
    maps: tuple[str, ...],
    sc2_path: str,
    backend: str,
    deterministic: bool,
    fallback_cfg_path: Path,
    device: torch.device,
    save_replay_dir: Path | None,
    temperature: float = 1.0,
    arg_temperature: float | None = None,
    forbid_neutral_attack_hijack: bool = False,
) -> dict[str, Any]:
    model, cfg, meta = _load_model_from_ckpt(ckpt_path, fallback_cfg_path, device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    eff_arg_t = temperature if arg_temperature is None else arg_temperature
    print(
        f"\n[ai_ladder] === Evaluating '{model_name}' ({ckpt_path}) ===\n"
        f"  step={meta['step']:,} | best_val={meta['best_val_loss']} | spatial={cfg.spatial_size} | "
        f"actions={cfg.num_action_types} | v6_vocab={cfg.use_v6_vocab} | rope2d={cfg.use_hybrid_2d_rope} | "
        f"temp={temperature} arg_temp={eff_arg_t} | ablate_no_neut_atk={forbid_neutral_attack_hijack} | "
        f"workers={num_workers} | games/tier={games_per_diff} | max_steps={max_steps} (~{max_steps*8/22.4/60:.1f}m)",
        flush=True,
    )

    tiers: dict[str, dict[str, Any]] = {}
    saved_replays: list[dict[str, Any]] = []

    for diff_id in difficulties:
        d_name = DIFF_LABELS.get(diff_id, f"d{diff_id}")
        n_w = min(num_workers, max(1, games_per_diff))
        wcfg = WorkerConfig(
            backend=backend,
            match_mode="bot",
            map_names=maps,
            sc2_path=sc2_path,
            bot_difficulty=diff_id,
            max_episode_steps=max_steps,
            balanced_races=True,
            save_all_replays=(save_replay_dir is not None),
            forbid_neutral_attack_hijack=bool(forbid_neutral_attack_hijack),
            pin_cpu_affinity=False,
            seed=42 + diff_id * 100,
        )
        t0 = time.perf_counter()
        pool = SC2WorkerPool(num_workers=n_w, model_cfg=cfg, wcfg=wcfg, bot_worker_count=n_w)
        collected: list[dict[str, Any]] = []
        # Exact per-worker quota eliminates fast-loss survivorship bias & guarantees strict 1:1:1 Z/T/P balance!
        worker_quota = [games_per_diff // n_w + (1 if i < (games_per_diff % n_w) else 0) for i in range(n_w)]
        worker_done = [0] * n_w
        kv_cache = None
        saved_outcome_counts = {"victory": 0, "defeat": 0, "tie": 0}
        try:
            obs1_list, _ = pool.reset()
            while len(collected) < games_per_diff:
                step_in = collate_observations(obs1_list, device=device)
                with torch.no_grad(), torch.amp.autocast(
                    device_type=device.type if device.type in ("cuda", "cpu") else "cpu",
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    res = model.act(
                        step_in,
                        kv_cache=kv_cache,
                        deterministic=deterministic,
                        temperature=temperature,
                        arg_temperature=arg_temperature,
                    )
                kv_cache = res.kv_cache.detach_() if res.kv_cache is not None else None
                act_dicts = _action_sample_to_dicts(res.policy.actions)
                mpm_t = res.policy.masked_prob_mass
                step_metas = (
                    [{"masked_prob_mass": float(mpm_t[i].item())} for i in range(n_w)]
                    if mpm_t is not None
                    else None
                )
                obs1_list, _, _, dones, infos = pool.step(act_dicts, [None] * n_w, step_metas=step_metas)

                done_ids = [i for i, d in enumerate(dones) if bool(d)]
                if done_ids and kv_cache is not None:
                    kv_cache.reset_envs_(done_ids)
                for wid in done_ids:
                    if len(collected) >= games_per_diff:
                        break
                    if worker_done[wid] >= worker_quota[wid]:
                        continue
                    worker_done[wid] += 1
                    info = infos[wid] if wid < len(infos) else {}
                    ep = dict(info.get("episode_stats") or {})
                    raw_sr = info.get("self_race", info.get("race", wid % 3))
                    raw_or = info.get("opp_race_name", info.get("opp_race", "unknown"))
                    ep["self_race"] = (
                        RACE_NAMES[int(raw_sr) % 3]
                        if isinstance(raw_sr, (int, np.integer))
                        else str(raw_sr).lower()
                    )
                    ep["opp_race"] = (
                        RACE_NAMES[int(raw_or) % 3]
                        if isinstance(raw_or, (int, np.integer))
                        else str(raw_or).lower()
                    )
                    ep["map"] = str(info.get("map", ""))
                    if "outcome" not in ep:
                        ep["outcome"] = "victory" if ep.get("won") else "defeat"
                    collected.append(ep)

                    # Archive at least 1 victory + 1 defeat + 1 timeout/tie native .SC2Replay per tier (up to 2 wins + 1 loss + 1 tie)!
                    sc2_bytes = info.get("sc2_replay_bytes")
                    oc_bucket = "victory" if ep["outcome"] == "victory" else ("defeat" if ep["outcome"] == "defeat" else "tie")
                    oc_quota = 2 if oc_bucket == "victory" else 1
                    if save_replay_dir is not None and sc2_bytes and saved_outcome_counts[oc_bucket] < oc_quota:
                        save_replay_dir.mkdir(parents=True, exist_ok=True)
                        fname = f"{model_name}_d{diff_id}_{d_name}_g{len(collected):02d}_{ep['self_race'][0].upper()}v{ep['opp_race'][0].upper()}_{ep['outcome']}.SC2Replay"
                        (save_replay_dir / fname).write_bytes(sc2_bytes)
                        saved_replays.append({"file": fname, "difficulty": d_name, "outcome": ep["outcome"], "race": ep["self_race"], "map": ep["map"]})
                        saved_outcome_counts[oc_bucket] += 1

                    if len(collected) % max(1, min(6, games_per_diff)) == 0 or len(collected) == games_per_diff:
                        cur_w = sum(1 for g in collected if g["outcome"] == "victory")
                        cur_l = sum(1 for g in collected if g["outcome"] == "defeat")
                        cur_t = len(collected) - cur_w - cur_l
                        print(
                            f"  [{model_name} vs {d_name}(d={diff_id})] {len(collected)}/{games_per_diff} games "
                            f"(W={cur_w} L={cur_l} T={cur_t} | WR={cur_w/len(collected)*100:.1f}%) | elapsed={time.perf_counter()-t0:.0f}s",
                            flush=True,
                        )
        finally:
            pool.close()

        tier_stat = _aggregate_games(collected, diff_id)
        tier_stat["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        tiers[f"d{diff_id}"] = tier_stat
        b_pct = f"{tier_stat['build_accept_rate']*100:.1f}%" if tier_stat["build_accept_rate"] is not None else "n/a"
        th_pct = f"{tier_stat['townhall_build_rate']*100:.1f}%" if tier_stat["townhall_build_rate"] is not None else "n/a"
        print(
            f"  => [{model_name} vs {d_name}(d={diff_id})] "
            f"Win={tier_stat['win_rate']*100:.1f}% ({tier_stat['wins']}W/{tier_stat['losses']}L/{tier_stat['ties']}T) | "
            f"accept={tier_stat['cmd_accept_rate']*100:.1f}% build={b_pct} ({tier_stat['build_accepted']}/{tier_stat['build_attempts']}) "
            f"5x5TH={th_pct} ({tier_stat['townhall_build_accepted']}/{tier_stat['townhall_build_attempts']}) "
            f"fb={tier_stat['fallback_units_rate']*100:.1f}% atk_hijack={tier_stat['neutral_attack_hijack_cnt']} "
            f"masked_p={tier_stat['avg_masked_prob_mass']*100:.1f}% | EPM={tier_stat['epm']} army={tier_stat['peak_army']} "
            f"kill={tier_stat['killed_value']} dur={tier_stat['avg_duration_min']}m | top_build_rej={tier_stat['top_build_reject_codes'][:3]}",
            flush=True,
        )

    return {
        "model_name": model_name,
        "checkpoint": str(ckpt_path),
        "meta": meta,
        "deterministic": bool(deterministic),
        "temperature": float(temperature),
        "arg_temperature": float(temperature if arg_temperature is None else arg_temperature),
        "forbid_neutral_attack_hijack": bool(forbid_neutral_attack_hijack),
        "max_steps": max_steps,
        "games_per_diff": games_per_diff,
        "estimated_elo": _estimate_ladder_elo(tiers),
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tiers": tiers,
        "saved_replays": saved_replays,
    }


def _print_summary_table(report: dict[str, Any]) -> None:
    models = report.get("models") or {}
    if not models:
        return
    print("\n" + "=" * 124)
    print("🏆 sc-rl Offline Built-in AI Ladder Benchmark (Pure End-to-End · Zero Rules)")
    print("=" * 124)
    header = f"{'Model':20s} | {'Step':>6s} | {'Est.Elo':>7s} | {'Easy(d2)':>12s} | {'Med(d3)':>12s} | {'Hard(d5)':>12s} | {'Elite(d7)':>12s} | {'Build%':>7s} | {'SL->RL':>6s}"
    print(header)
    print("-" * 124)
    for mname, mdata in models.items():
        tiers = mdata.get("tiers") or {}

        def _fmt_wr(dk: str) -> str:
            t = tiers.get(dk)
            if not t:
                return "—"
            return f"{t['win_rate']*100:5.1f}%({t['wins']}/{t['games']})"

        # Average build% & 5x5 townhall% and check pragmatic v8 SL->RL graduation gate (Easy>=50%, Build>=75%, TH>=70%, Tie<=15%)
        ba = sum(int(t.get("build_attempts", 0) or 0) for t in tiers.values())
        bo = sum(int(t.get("build_accepted", 0) or 0) for t in tiers.values())
        b_ratio = (bo / ba) if ba > 0 else 0.0
        b_s = f"{b_ratio*100:5.1f}%" if ba > 0 else "n/a"
        tha = sum(int(t.get("townhall_build_attempts", 0) or 0) for t in tiers.values())
        tho = sum(int(t.get("townhall_build_accepted", 0) or 0) for t in tiers.values())
        th_ratio = (tho / tha) if tha > 0 else 1.0
        t2, t3 = tiers.get("d2"), tiers.get("d3")
        gate_ok = bool(
            t2
            and float(t2.get("win_rate", 0.0)) >= 0.50
            and float(t2.get("tie_rate", 0.0)) <= 0.15
            and (ba == 0 or b_ratio >= 0.75)
            and (tha == 0 or th_ratio >= 0.70)
        )
        gate_s = "PASS" if gate_ok else ("—" if not t2 else "OPEN")
        st = int((mdata.get("meta") or {}).get("step", 0))
        print(
            f"{mname:20s} | {st:6d} | {mdata.get('estimated_elo', 0):7.1f} | "
            f"{_fmt_wr('d2'):>12s} | {_fmt_wr('d3'):>12s} | {_fmt_wr('d5'):>12s} | {_fmt_wr('d7'):>12s} | {b_s:>7s} | {gate_s:>6s}"
        )
    print("=" * 124 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Offline Built-in AI Ladder Arena (Easy -> Hard -> Elite).")
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="List of `name=path/to/ckpt.pt` pairs (or bare checkpoint paths)",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"), help="Fallback config if ckpt lacks config")
    parser.add_argument("--difficulties", type=str, default="2,3,5,7", help="Comma-separated SC2 difficulties (2=Easy,3=Med,5=Hard,7=Elite)")
    parser.add_argument("--games-per-diff", type=int, default=18, help="Balanced games per difficulty (multiple of 3 -> Z/T/P)")
    parser.add_argument("--num-workers", type=int, default=18, help="Parallel SC2 processes (default 18)")
    parser.add_argument("--max-steps", type=int, default=4200, help="Max steps per game (4200 @ step_mul=8 ~= 25 min full match)")
    parser.add_argument("--maps", type=str, default="Catalyst,Acropolis,CyberForest,KairosJunction")
    parser.add_argument("--sc2-path", type=str, default=str(ROOT / "data" / "sc2" / "StarCraftII"))
    parser.add_argument("--backend", choices=["pysc2", "mock"], default="pysc2")
    parser.add_argument("--deterministic", action="store_true", help="Use argmax instead of stochastic sampling")
    parser.add_argument("--temperature", type=float, default=1.0, help="action_type temperature (keep 1.0 to avoid amplifying NO-OP)")
    parser.add_argument("--arg-temperature", type=float, default=None, help="Optional separate temperature for argument heads (selected_units/target_unit/target_xy)")
    parser.add_argument(
        "--ablate-no-neutral-attack-hijack",
        action="store_true",
        help="Diagnostic A/B ablation ONLY: prevent Attack/Move/Patrol from targeting neutral alliance==3 units",
    )
    parser.add_argument("--device", type=str, default="", help="Torch device (default: cuda:0 if available else cpu)")
    parser.add_argument("--out", type=Path, default=Path("results/ai_ladder_benchmark.json"))
    parser.add_argument("--save-replay-dir", type=Path, default=Path("results/sc2_replays/ai_ladder"))
    parser.add_argument("--no-save-replays", action="store_true")
    args = parser.parse_args()

    diffs = [int(x.strip()) for x in args.difficulties.split(",") if x.strip()]
    maps = tuple(m.strip() for m in args.maps.split(",") if m.strip())
    device = torch.device(args.device) if args.device else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    specs = _parse_model_specs(args.models)

    # Load existing report so incremental version additions (v5 -> v6 -> v7) merge cleanly
    if args.out.exists():
        try:
            report = json.loads(args.out.read_text(encoding="utf-8"))
        except Exception:
            report = {"schema_version": 1, "models": {}}
    else:
        report = {"schema_version": 1, "models": {}}
    report.setdefault("models", {})

    for name, ckpt_path in specs:
        if not ckpt_path.exists():
            print(f"[ai_ladder] WARNING: checkpoint not found, skipping '{name}': {ckpt_path}", flush=True)
            continue
        res = evaluate_model_on_ladder(
            model_name=name,
            ckpt_path=ckpt_path,
            difficulties=diffs,
            games_per_diff=args.games_per_diff,
            num_workers=args.num_workers,
            max_steps=args.max_steps,
            maps=maps,
            sc2_path=args.sc2_path,
            backend=args.backend,
            deterministic=args.deterministic,
            fallback_cfg_path=args.config,
            device=device,
            save_replay_dir=None if args.no_save_replays else args.save_replay_dir,
            temperature=args.temperature,
            arg_temperature=args.arg_temperature,
            forbid_neutral_attack_hijack=args.ablate_no_neutral_attack_hijack,
        )
        report["models"][name] = res
        report["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(args.out)

    _print_summary_table(report)
    print(f"[ai_ladder] Saved benchmark report -> {args.out}")


if __name__ == "__main__":
    main()
