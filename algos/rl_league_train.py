"""Phase 2: All-Race PFSP League RL Trainer (V-trace + UPGO + TD(lambda) + KL-to-SL + MoE).

Integrates:
- SC2WorkerPool (160 headless SC2.4.10 workers on 188-core host, or --backend mock for smoke tests)
- Frozen SL anchor policy for KL-to-SL stability
- MoE Router warmup freeze (first `router_warmup_freeze_updates` updates) + 0.1x router LR
- PFSP opponent matchmaker & 3x3 All-Race winrate tracking
- Live structured telemetry + Lark progress/alert cards
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algos.rl_losses import (
    LeagueOpponent,
    PFSPMatchmaker,
    compute_kl_to_sl,
    compute_td_lambda,
    compute_upgo_advantages,
    compute_vtrace,
)
from common.models import ActionMasks, ActionSample, SCMoEFormer, SCMoEFormerConfig, SequenceInput
from common.telemetry import TrainingTelemetry, compute_moe_health
from envs.protocol import Race, collate_observations
from envs.sc2_worker_pool import SC2WorkerPool, WorkerConfig

RACE_NAMES = {0: "zerg", 1: "terran", 2: "protoss"}


def _export_league_graph(league: PFSPMatchmaker, out_path: Path) -> None:
    """Exports live PFSPMatchmaker state into results/league_graph.json for the HTML topology viewer."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    opps = list(league.opponents.values())
    n_opps = max(1, len(opps))
    for i, opp in enumerate(opps):
        wr = float(opp.wins) / float(max(1, opp.games)) if opp.games > 0 else 0.5
        pfsp_w = round((1.0 - wr) ** 2, 3)
        x = round(12.0 + (72.0 * i) / max(1, n_opps), 1)
        y = 22.0 if opp.kind == "exploiter" else (78.0 if opp.kind == "external_bot" else 50.0)
        nodes.append(
            {
                "id": opp.opponent_id,
                "label": opp.opponent_id.replace("_", "\n"),
                "kind": "anchor" if "anchor" in opp.opponent_id else ("external" if opp.kind == "external_bot" else ("exploiter" if opp.kind == "exploiter" else "main")),
                "race": RACE_NAMES.get(opp.race, "All").capitalize(),
                "elo": round(opp.elo, 1),
                "wr": round(wr, 3),
                "pfsp": pfsp_w,
                "x": x,
                "y": y,
                "desc": f"{opp.kind} 对手 · 历史交手 {opp.games} 场，Main 胜率 {wr * 100:.1f}%。",
            }
        )
        edges.append({"from": opp.opponent_id, "to": "main_current", "type": "harden" if opp.kind != "self_snapshot" else "evolve"})
    nodes.append(
        {
            "id": "main_current",
            "label": "Main Current\n(最新主将)",
            "kind": "current",
            "race": "All",
            "elo": round(league.main_elo, 1),
            "wr": 0.5,
            "pfsp": 0.0,
            "x": 90.0,
            "y": 50.0,
            "desc": f"当前最新全三族主将 · 联盟实时 Elo {league.main_elo:.1f}。",
        }
    )
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"nodes": nodes, "edges": edges}, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_path)


def _stack_rollout_steps(
    step_inputs: list,
    actions: list[ActionSample],
    behavior_lps: list[torch.Tensor],
    rewards: list[np.ndarray],
    dones: list[np.ndarray],
    device: torch.device,
) -> tuple[SequenceInput, ActionSample, torch.Tensor, torch.Tensor, torch.Tensor]:
    t_steps = len(step_inputs)
    b = step_inputs[0].scalar.shape[0]

    masks = ActionMasks(
        action_type=torch.stack([s.masks.action_type for s in step_inputs], dim=1).to(device),
        selected_units=torch.stack([s.masks.selected_units for s in step_inputs], dim=1).to(device),
        target_unit=torch.stack([s.masks.target_unit for s in step_inputs], dim=1).to(device),
        target_xy_coarse=torch.stack([s.masks.target_xy_coarse for s in step_inputs], dim=1).to(device),
    )
    seq = SequenceInput(
        scalar=torch.stack([s.scalar for s in step_inputs], dim=1).to(device),
        spatial=torch.stack([s.spatial for s in step_inputs], dim=1).to(device),
        entities=torch.stack([s.entities for s in step_inputs], dim=1).to(device),
        entity_xy=torch.stack([s.entity_xy for s in step_inputs], dim=1).to(device),
        entity_mask=torch.stack([s.entity_mask for s in step_inputs], dim=1).to(device),
        self_race=torch.stack([s.self_race for s in step_inputs], dim=1).to(device),
        opp_race=torch.stack([s.opp_race for s in step_inputs], dim=1).to(device),
        masks=masks,
        privileged_state=(
            torch.stack([s.privileged_state for s in step_inputs], dim=1).to(device)
            if step_inputs[0].privileged_state is not None
            else None
        ),
    )
    act = ActionSample(
        action_type=torch.stack([a.action_type for a in actions], dim=1).to(device),
        delay=torch.stack([a.delay for a in actions], dim=1).to(device),
        queued=torch.stack([a.queued for a in actions], dim=1).to(device),
        selected_units=torch.stack([a.selected_units for a in actions], dim=1).to(device),
        target_unit=torch.stack([a.target_unit for a in actions], dim=1).to(device),
        target_xy_coarse=torch.stack([a.target_xy_coarse for a in actions], dim=1).to(device),
        target_xy_fine=torch.stack([a.target_xy_fine for a in actions], dim=1).to(device),
    )
    beh_lp = torch.stack(behavior_lps, dim=1).to(device).view(b, t_steps)
    rew = torch.from_numpy(np.stack(rewards, axis=1)).to(device=device, dtype=torch.float32)
    don = torch.from_numpy(np.stack(dones, axis=1)).to(device=device, dtype=torch.float32)
    return seq, act, beh_lp, rew, don


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 All-Race PFSP League RL Trainer.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--arch", choices=["yaml", "base", "tiny"], default="yaml")
    parser.add_argument("--sl-checkpoint", type=Path, default=None, help="Warmstart & KL-anchor SL checkpoint")
    parser.add_argument("--backend", choices=["pysc2", "mock"], default="pysc2")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--unroll-length", type=int, default=64)
    parser.add_argument("--max-updates", type=int, default=10_000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--router-lr-scale", type=float, default=0.1)
    parser.add_argument("--router-warmup-freeze", type=int, default=2000)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--upgo-coef", type=float, default=1.0)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.005)
    parser.add_argument("--run-id", type=str, default="rl_league_v1")
    parser.add_argument("--mode", type=str, default="all-race-pfsp-league")
    parser.add_argument("--strategy-tag", type=str, default="vtrace-upgo-kl-sl-dual-moe")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoints-dir", type=Path, default=None, help="Checkpoint dir (defaults to checkpoints/rl/<run_id>)")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--snapshot-interval", type=int, default=500)
    parser.add_argument("--lark-interval-sec", type=float, default=300.0)
    args = parser.parse_args()
    if args.checkpoints_dir is None:
        args.checkpoints_dir = Path("checkpoints/rl") / args.run_id

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    if args.arch == "tiny":
        cfg = SCMoEFormerConfig.tiny()
    elif args.arch == "base":
        cfg = SCMoEFormerConfig.base()
    else:
        cfg = SCMoEFormerConfig.from_yaml(args.config)

    model = SCMoEFormer(cfg).to(device)
    if args.sl_checkpoint is not None and args.sl_checkpoint.exists():
        ckpt = torch.load(args.sl_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"[rl_league] Loaded SL warmstart checkpoint: {args.sl_checkpoint}")

    # Frozen SL anchor policy for KL-to-SL regularization
    sl_anchor = copy.deepcopy(model).eval()
    for p in sl_anchor.parameters():
        p.requires_grad = False

    # Freeze MoE router during initial RL warmup updates to prevent early routing jitter
    if args.router_warmup_freeze > 0:
        model.freeze_moe_router(True)

    optimizer = torch.optim.AdamW(
        model.get_param_groups(base_lr=args.lr, router_lr_scale=args.router_lr_scale, weight_decay=0.01)
    )

    league = PFSPMatchmaker()
    for r in (Race.ZERG, Race.TERRAN, Race.PROTOSS):
        league.register(LeagueOpponent(opponent_id=f"sl_anchor_{r.name.lower()}", kind="self_snapshot", race=int(r)))

    telemetry = TrainingTelemetry(
        out_dir=args.results_dir,
        run_id=args.run_id,
        phase="phase2-rl-league",
        is_rank0=True,
        lark_interval_sec=args.lark_interval_sec,
        mode=args.mode,
        strategy_tag=args.strategy_tag,
    )
    telemetry.write_meta(
        hyperparams={
            "arch": args.arch,
            "backend": args.backend,
            "num_envs": args.num_envs,
            "unroll_length": args.unroll_length,
            "max_updates": args.max_updates,
            "lr": args.lr,
            "router_lr_scale": args.router_lr_scale,
            "router_warmup_freeze": args.router_warmup_freeze,
            "kl_coef": args.kl_coef,
            "upgo_coef": args.upgo_coef,
            "value_coef": args.value_coef,
            "entropy_coef": args.entropy_coef,
            "sl_checkpoint": str(args.sl_checkpoint) if args.sl_checkpoint else None,
        },
        model_params=model.count_parameters(),
    )

    pool = SC2WorkerPool(
        num_workers=args.num_envs,
        model_cfg=cfg,
        wcfg=WorkerConfig(backend=args.backend, pin_cpu_affinity=(args.backend == "pysc2")),
    )
    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    completed_cleanly = False
    try:
        obs_list = pool.reset()
        kv_cache = None
        t_window = time.perf_counter()
        steps_window = 0

        for update in range(1, args.max_updates + 1):
            if update == args.router_warmup_freeze + 1:
                model.freeze_moe_router(False)
                optimizer = torch.optim.AdamW(
                    model.get_param_groups(base_lr=args.lr, router_lr_scale=args.router_lr_scale, weight_decay=0.01)
                )
                print(f"[rl_league] Unfroze MoE router at update {update} (lr={args.lr * args.router_lr_scale:.2e})")
                telemetry.log_event("router_unfrozen", f"Unfroze MoE router at update {update}", {"update": update, "router_lr": args.lr * args.router_lr_scale})

            # 1. Collect rollout chunk of length T with KV-Cache inference
            model.eval()
            step_inputs, act_list, beh_lps, rew_list, done_list = [], [], [], [], []
            with torch.no_grad():
                for _ in range(args.unroll_length):
                    step_in = collate_observations(obs_list, device=device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        res = model.act(step_in, kv_cache=kv_cache)
                    kv_cache = res.kv_cache.detach_() if res.kv_cache is not None else None

                    action_ids = res.policy.actions.action_type.cpu().tolist()
                    next_obs, rewards, dones, _ = pool.step(action_ids)

                    step_inputs.append(collate_observations(obs_list, device="cpu"))
                    act_list.append(res.policy.actions)
                    beh_lps.append(res.policy.total_log_prob.detach())
                    rew_list.append(rewards)
                    done_list.append(dones)

                    # Record completed episodes into PFSP Elo/matrix tracker
                    for env_i, is_done in enumerate(dones):
                        if is_done:
                            opp = league.sample_opponent(rng)
                            league.record_match(int(obs_list[env_i].self_race), opp.opponent_id, main_won=(rewards[env_i] > 0))
                    obs_list = next_obs

                # Bootstrap value for last observation
                boot_in = collate_observations(obs_list, device=device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    boot_val = model.act(boot_in, kv_cache=kv_cache).values.detach()

            # 2. Parallel Learner update (V-trace + UPGO + TD-lambda + KL-to-SL + MoE aux)
            model.train()
            seq, act, beh_lp, rew, don = _stack_rollout_steps(step_inputs, act_list, beh_lps, rew_list, done_list, device)
            b, t_steps = rew.shape

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model.forward_sequence(seq, given_actions=act)
                with torch.no_grad():
                    sl_out = sl_anchor.forward_sequence(seq, given_actions=act)

            # Strictly FP32 RL loss computation
            target_lp = out.policy.total_log_prob.float().view(b, t_steps)
            sl_lp = sl_out.policy.total_log_prob.float().view(b, t_steps)
            values = out.values.float()
            entropy = out.policy.entropy.float().mean()

            _, pg_adv = compute_vtrace(beh_lp, target_lp, rew, values, boot_val, don)
            upgo_adv = compute_upgo_advantages(rew, values, boot_val, don)
            td_targets = compute_td_lambda(rew, values, boot_val, don)

            vtrace_loss = -(target_lp * pg_adv).mean()
            upgo_loss = -(target_lp * upgo_adv).mean()
            value_loss = 0.5 * (values - td_targets).pow(2).mean()
            kl_loss = compute_kl_to_sl(target_lp, sl_lp)
            total_loss = (
                vtrace_loss
                + args.upgo_coef * upgo_loss
                + args.value_coef * value_loss
                + args.kl_coef * kl_loss
                - args.entropy_coef * entropy
                + out.moe_aux_loss
            )

            if not torch.isfinite(total_loss):
                msg = f"Non-finite RL loss at update {update}"
                telemetry.log({"step": update, "total_steps": args.max_updates}, status="error", alert=msg, force_lark=True)
                raise RuntimeError(msg)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            steps_window += b * t_steps
            if update % args.log_interval == 0 or update == args.max_updates:
                dt = max(1e-6, time.perf_counter() - t_window)
                sps = steps_window / dt
                with torch.no_grad():
                    log_rhos = (target_lp - beh_lp.float()).clamp(-20.0, 20.0)
                    rhos = torch.exp(log_rhos)
                    rho_mean = float(rhos.mean().item())
                    rho_clip_frac = float((rhos > 1.0).float().mean().item())
                    var_td = float(td_targets.var().item())
                    ev = 1.0 - float((td_targets - values).var().item()) / max(1e-6, var_td) if var_td > 1e-6 else 0.0

                    races_flat = seq.self_race.view(-1)
                    rew_flat = rew.view(-1)
                    val_flat = values.view(-1)
                    ent_flat = out.policy.entropy.detach().float().view(-1)
                    kl_step = (target_lp - sl_lp).view(-1)
                    r_probs = out.moe_metrics.router_probs
                    if r_probs is not None:
                        r_probs = r_probs.float().view(races_flat.shape[0], -1)

                    per_race_rl: dict[str, Any] = {}
                    for rid, rname in RACE_NAMES.items():
                        rmask = races_flat == rid
                        cnt = int(rmask.sum().item())
                        if cnt == 0:
                            per_race_rl[rname] = {"count": 0}
                            continue
                        r_entry: dict[str, Any] = {
                            "count": cnt,
                            "reward_mean": round(float(rew_flat[rmask].mean().item()), 4),
                            "value_mean": round(float(val_flat[rmask].mean().item()), 4),
                            "kl_mean": round(float(kl_step[rmask].mean().item()), 4),
                            "entropy": round(float(ent_flat[rmask].mean().item()), 4),
                        }
                        if r_probs is not None:
                            r_entry["moe_usage"] = [round(float(v), 3) for v in r_probs[rmask].mean(dim=0).cpu().tolist()]
                        per_race_rl[rname] = r_entry

                usage_list = [round(float(v), 3) for v in out.moe_metrics.expert_usage.cpu().tolist()]
                moe_h_norm, moe_max = compute_moe_health(usage_list)
                policy_stats_rl = {
                    "entropy_mean": round(float(entropy.item()), 4),
                    "vtrace_rho_mean": round(rho_mean, 4),
                    "vtrace_rho_clip_frac": round(rho_clip_frac, 4),
                    "value_mean": round(float(values.mean().item()), 4),
                    "value_explained_var": round(max(-5.0, min(1.0, ev)), 4),
                    "moe_entropy_norm": moe_h_norm,
                    "moe_max_load": moe_max,
                    "router_frozen": bool(update <= args.router_warmup_freeze),
                }
                metrics = {
                    "step": update,
                    "total_steps": args.max_updates,
                    "loss": round(float(total_loss.item()), 4),
                    "vtrace_loss": round(float(vtrace_loss.item()), 4),
                    "upgo_loss": round(float(upgo_loss.item()), 4),
                    "value_loss": round(float(value_loss.item()), 4),
                    "kl_loss": round(float(kl_loss.item()), 4),
                    "moe_balance_loss": round(float(out.moe_metrics.balance_loss.item()), 4),
                    "steps_per_sec": round(sps, 1),
                    "league": league.summary(),
                    "moe_usage": usage_list,
                    "per_race": per_race_rl,
                    "policy_stats": policy_stats_rl,
                }
                print(
                    f"[RL {update:>5d}/{args.max_updates}] loss={metrics['loss']:.4f} "
                    f"vt={metrics['vtrace_loss']:.3f} kl={metrics['kl_loss']:.4f} "
                    f"elo={league.main_elo:.1f} sps={sps:.1f}"
                )
                telemetry.log(metrics, status="running", force_lark=(update == args.max_updates))
                t_window = time.perf_counter()
                steps_window = 0

            if update % args.snapshot_interval == 0 or update == args.max_updates:
                snap_path = args.checkpoints_dir / f"main_u{update:06d}.pt"
                torch.save({"update": update, "config": cfg.__dict__, "model": model.state_dict()}, snap_path)
                for r in (Race.ZERG, Race.TERRAN, Race.PROTOSS):
                    league.register(
                        LeagueOpponent(
                            opponent_id=f"main_u{update}_{r.name.lower()}",
                            kind="self_snapshot",
                            race=int(r),
                            checkpoint_path=str(snap_path),
                            elo=league.main_elo,
                        )
                    )
                telemetry.log_event("snapshot_registered", f"Registered main_u{update:06d}.pt (Elo={league.main_elo:.1f})", {"update": update, "elo": round(league.main_elo, 1)})
                telemetry.log_eval(step=update, eval_name="league_snapshot_eval", metrics={"league": league.summary()})
                _export_league_graph(league, args.results_dir / "league_graph.json")
        telemetry.log(
            {"step": args.max_updates, "total_steps": args.max_updates, "league": league.summary()},
            status="completed",
            force_lark=True,
        )
        print(f"[rl_league] Completed {args.max_updates} updates cleanly (Elo={league.main_elo:.1f}). Exiting...", flush=True)
        completed_cleanly = True
    except Exception as exc:
        tb = traceback.format_exc()[-900:]
        telemetry.log(
            {"step": update if "update" in locals() else 0, "total_steps": args.max_updates},
            status="error",
            alert=f"{type(exc).__name__}: {exc}\n```\n{tb}\n```",
            force_lark=True,
        )
        raise
    finally:
        pool.close()
        sys.stdout.flush()
        sys.stderr.flush()

    if completed_cleanly:
        os._exit(0)


if __name__ == "__main__":
    main()
