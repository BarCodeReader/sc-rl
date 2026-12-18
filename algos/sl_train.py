"""Phase 1: 8xH100 DDP Supervised Learning (Behavior Cloning) for All-Race SC-MoE-Former.

Launch on 8xH100 Linux cluster:
  torchrun --nproc_per_node=8 algos/sl_train.py \
    --config configs/base.yaml \
    --data-dir /dev/shm/sc_rl_shards \
    --run-id sl_allrace_v1

Local / single-device smoke test:
  python algos/sl_train.py --arch tiny --data-dir data/smoke_shards --max-steps 5 --batch-size 2 --unroll-length 16
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.models import SCMoEFormer, SCMoEFormerConfig
from common.telemetry import TrainingTelemetry, compute_moe_health
from data.shard_dataset import InRAMShardDataset, collate_sequence_batch

RACE_NAMES = {0: "zerg", 1: "terran", 2: "protoss"}


def _setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return 0, 1, 0, device


def _cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _collate_cpu(batch: list) -> object:
    return collate_sequence_batch(batch, device="cpu")


class _SLDDPWrapper(torch.nn.Module):
    """Returns a flat dict of tensors so PyTorch DDP find_unused_parameters traverses outputs cleanly."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, seq: object, given_actions: object) -> dict[str, torch.Tensor]:
        out = self.model(seq, given_actions=given_actions, compute_values=False)
        res: dict[str, torch.Tensor] = {
            "total_log_prob": out.policy.total_log_prob,
            "moe_aux_loss": out.moe_aux_loss,
            "entropy": out.policy.entropy.detach(),
            "balance_loss": out.moe_metrics.balance_loss.detach(),
            "z_loss": out.moe_metrics.z_loss.detach(),
            "expert_usage": out.moe_metrics.expert_usage.detach(),
        }
        if out.moe_metrics.router_probs is not None:
            res["router_probs"] = out.moe_metrics.router_probs.detach()
        for h_name, h_lp in out.policy.head_log_probs.items():
            res[f"lp_{h_name}"] = h_lp.detach()
        return res


def _compute_sl_breakdown(
    out: dict[str, torch.Tensor],
    self_race_flat: torch.Tensor,
    action_type_flat: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    """Computes zero-overhead per-race, per-head NLL, and policy effectiveness metrics on rank 0."""
    total_nll = (-out["total_log_prob"].detach().float()).view(-1)
    act_lp = out["lp_action_type"].float().view(-1)
    act_prob = torch.exp(act_lp)
    ent = out["entropy"].float().view(-1)
    races = self_race_flat.view(-1)
    r_probs = out.get("router_probs")
    if r_probs is not None:
        r_probs = r_probs.float().view(races.shape[0], -1)

    per_race: dict[str, Any] = {}
    for rid, rname in RACE_NAMES.items():
        mask = races == rid
        cnt = int(mask.sum().item())
        if cnt == 0:
            per_race[rname] = {"count": 0}
            continue
        entry: dict[str, Any] = {
            "count": cnt,
            "loss": round(float(total_nll[mask].mean().item()), 4),
            "action_type_nll": round(float((-act_lp[mask]).mean().item()), 4),
            "acc_action_type": round(float(act_prob[mask].mean().item()), 4),
            "entropy": round(float(ent[mask].mean().item()), 4),
        }
        if r_probs is not None:
            entry["moe_usage"] = [round(float(v), 3) for v in r_probs[mask].mean(dim=0).cpu().tolist()]
        per_race[rname] = entry

    per_head_nll: dict[str, float] = {}
    for k, v in out.items():
        if k.startswith("lp_"):
            per_head_nll[k[3:]] = round(float((-v.float()).mean().item()), 4)

    act_nll_mean = float((-act_lp).mean().item())
    ppl = float(math.exp(min(20.0, act_nll_mean)))
    non_noop = float((action_type_flat.view(-1) != 0).float().mean().item())
    usage_list = [float(v) for v in out["expert_usage"].cpu().tolist()]
    moe_h_norm, moe_max = compute_moe_health(usage_list)

    policy_stats = {
        "entropy_mean": round(float(ent.mean().item()), 4),
        "action_type_perplexity": round(ppl, 2),
        "non_noop_ratio": round(non_noop, 4),
        "moe_entropy_norm": moe_h_norm,
        "moe_max_load": moe_max,
    }
    return per_race, per_head_nll, policy_stats


def _cosine_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser(description="8xH100 DDP SL Trainer for SC-MoE-Former.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--arch", choices=["yaml", "base", "tiny"], default="yaml")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-id", type=str, default="sl_run")
    parser.add_argument("--mode", type=str, default="all-race", help="Training mode tag (e.g. all-race / single-race-zerg)")
    parser.add_argument("--strategy-tag", type=str, default="pure-transformer-dual-moe-bc", help="Strategy tag for experiment registry")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints/sl"))
    parser.add_argument("--batch-size", type=int, default=8, help="Per-GPU sequence batch size")
    parser.add_argument("--unroll-length", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=50_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--router-lr-scale", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--lark-interval-sec", type=float, default=300.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on H100")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, world_size, local_rank, device = _setup_distributed()
    is_rank0 = rank == 0
    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    if args.arch == "tiny":
        cfg = SCMoEFormerConfig.tiny()
    elif args.arch == "base":
        cfg = SCMoEFormerConfig.base()
    else:
        cfg = SCMoEFormerConfig.from_yaml(args.config)

    dataset = InRAMShardDataset(
        shard_dir=args.data_dir,
        unroll_length=args.unroll_length,
        preload_in_ram=True,
        rank=rank,
        world_size=world_size,
    )
    loader_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.num_workers,
        "pin_memory": (device.type == "cuda"),
        "drop_last": (world_size > 1 and len(dataset) >= args.batch_size),
        "collate_fn": _collate_cpu,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
    loader = DataLoader(dataset, **loader_kwargs)

    model = SCMoEFormer(cfg).to(device)
    # Critic head is unused during SL behavior cloning; freeze it so DDP excludes it from reduction buckets.
    for p in model.critic.parameters():
        p.requires_grad_(False)

    if args.compile and hasattr(torch, "compile") and device.type == "cuda":
        model = torch.compile(model)  # type: ignore[assignment]

    sl_module: torch.nn.Module = _SLDDPWrapper(model)
    if world_size > 1:
        ddp_model: torch.nn.Module = DDP(
            sl_module,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=True,  # Sparse MoE routed/race experts may skip unused slots per step
            gradient_as_bucket_view=True,
        )
    else:
        ddp_model = sl_module

    raw_model: SCMoEFormer = model._orig_mod if hasattr(model, "_orig_mod") else model  # type: ignore[assignment]
    adam_kwargs: dict[str, Any] = {}
    if device.type == "cuda":
        adam_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(
        raw_model.get_param_groups(base_lr=args.lr, router_lr_scale=args.router_lr_scale, weight_decay=0.01),
        **adam_kwargs,
    )

    start_step = 0
    best_loss = float("inf")
    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        if is_rank0:
            print(f"[sl_train] Resumed from {args.resume} at step {start_step}")

    telemetry = TrainingTelemetry(
        out_dir=args.results_dir,
        run_id=args.run_id,
        phase="phase1-sl",
        is_rank0=is_rank0,
        lark_interval_sec=args.lark_interval_sec,
        mode=args.mode,
        strategy_tag=args.strategy_tag,
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    counts = raw_model.count_parameters()
    dataset_summary: dict[str, Any] = {"chunks_rank0": len(dataset), "data_dir": str(args.data_dir)}
    idx_file = args.data_dir / "index.json"
    if idx_file.exists():
        try:
            idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
            for k in ("backend", "num_shards", "total_episodes", "total_steps", "total_size_mb", "race_totals"):
                if k in idx_data:
                    dataset_summary[k] = idx_data[k]
        except Exception:
            pass

    if is_rank0:
        telemetry.write_meta(
            hyperparams={
                "arch": args.arch,
                "batch_size_per_gpu": args.batch_size,
                "batch_size_global": args.batch_size * world_size,
                "unroll_length": args.unroll_length,
                "max_steps": args.max_steps,
                "lr": args.lr,
                "min_lr": args.min_lr,
                "warmup_steps": args.warmup_steps,
                "router_lr_scale": args.router_lr_scale,
                "grad_clip": args.grad_clip,
                "bf16": use_bf16,
                "compile": bool(args.compile),
                "world_size": world_size,
                "seed": args.seed,
            },
            model_params=counts,
            dataset_summary=dataset_summary,
        )
        print(
            f"[sl_train] Start run={args.run_id} | world_size={world_size} | device={device} | bf16={use_bf16} | "
            f"params={counts['total'] / 1e6:.2f}M (active={counts['active_per_step'] / 1e6:.2f}M) | chunks={len(dataset)}"
        )
        telemetry.log(
            {"step": start_step, "total_steps": args.max_steps, "steps_per_sec": 0.0, "loss": 0.0},
            status="running",
            force_lark=True,
        )

    step = start_step
    t_window = time.perf_counter()
    agent_steps_window = 0
    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    try:
        while step < args.max_steps:
            for chunk in loader:
                if step >= args.max_steps:
                    break

                # Move chunk tensors onto device (non_blocking only safe with pinned CUDA memory)
                nb = device.type == "cuda"
                seq = chunk.seq
                act = chunk.actions
                seq.scalar = seq.scalar.to(device, non_blocking=nb)
                seq.spatial = seq.spatial.to(device, non_blocking=nb)
                seq.entities = seq.entities.to(device, non_blocking=nb)
                seq.entity_xy = seq.entity_xy.to(device, non_blocking=nb)
                seq.entity_mask = seq.entity_mask.to(device, non_blocking=nb)
                seq.self_race = seq.self_race.to(device, non_blocking=nb)
                seq.opp_race = seq.opp_race.to(device, non_blocking=nb)
                seq.masks.action_type = seq.masks.action_type.to(device, non_blocking=nb)
                seq.masks.selected_units = seq.masks.selected_units.to(device, non_blocking=nb)
                seq.masks.target_unit = seq.masks.target_unit.to(device, non_blocking=nb)
                if seq.masks.target_xy_coarse is not None:
                    seq.masks.target_xy_coarse = seq.masks.target_xy_coarse.to(device, non_blocking=nb)
                if seq.privileged_state is not None:
                    seq.privileged_state = seq.privileged_state.to(device, non_blocking=nb)

                act.action_type = act.action_type.to(device, non_blocking=nb)
                act.delay = act.delay.to(device, non_blocking=nb)
                act.queued = act.queued.to(device, non_blocking=nb)
                act.selected_units = act.selected_units.to(device, non_blocking=nb)
                act.target_unit = act.target_unit.to(device, non_blocking=nb)
                act.target_xy_coarse = act.target_xy_coarse.to(device, non_blocking=nb)
                act.target_xy_fine = act.target_xy_fine.to(device, non_blocking=nb)

                # Mask out pointer/spatial argument losses on NO-OP frames (act_type == 0)
                has_cmd = act.action_type != 0
                if seq.masks.use_selected_units is None:
                    seq.masks.use_selected_units = has_cmd & (act.selected_units[:, :, 0] != cfg.entity_max_count)
                if seq.masks.use_target_unit is None:
                    seq.masks.use_target_unit = has_cmd
                if seq.masks.use_target_xy is None:
                    seq.masks.use_target_xy = has_cmd

                lr_now = _cosine_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
                for idx_g, g in enumerate(optimizer.param_groups):
                    g["lr"] = lr_now * (args.router_lr_scale if idx_g == 2 else 1.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type if device.type in ("cuda", "cpu") else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    out = ddp_model(seq, given_actions=act)
                    bc_loss = -out["total_log_prob"].mean()
                    loss = bc_loss + out["moe_aux_loss"]

                if not torch.isfinite(loss):
                    msg = f"Non-finite SL loss detected at step {step}: loss={loss.item()}"
                    telemetry.log({"step": step, "total_steps": args.max_steps}, status="error", alert=msg, force_lark=True)
                    raise RuntimeError(msg)

                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
                optimizer.step()

                step += 1
                agent_steps_window += int(seq.scalar.shape[0] * seq.scalar.shape[1] * world_size)

                if is_rank0 and (step % args.log_interval == 0 or step == args.max_steps):
                    dt = max(1e-6, time.perf_counter() - t_window)
                    sps = agent_steps_window / dt
                    approx_acc = float(torch.exp(out["lp_action_type"].float()).mean().item())
                    per_race, per_head_nll, policy_stats = _compute_sl_breakdown(out, seq.self_race, act.action_type)
                    metrics = {
                        "step": step,
                        "total_steps": args.max_steps,
                        "loss": round(float(loss.item()), 4),
                        "bc_loss": round(float(bc_loss.item()), 4),
                        "moe_balance_loss": round(float(out["balance_loss"].item()), 4),
                        "moe_z_loss": round(float(out["z_loss"].item()), 4),
                        "acc_action_type": round(approx_acc, 4),
                        "grad_norm": round(grad_norm, 3),
                        "lr": round(lr_now, 7),
                        "steps_per_sec": round(sps, 1),
                        "moe_usage": [round(float(v), 3) for v in out["expert_usage"].cpu().tolist()],
                        "per_race": per_race,
                        "per_head_nll": per_head_nll,
                        "policy_stats": policy_stats,
                    }
                    r_str = " ".join(
                        f"{lbl}={per_race[rk]['loss']:.2f}"
                        for rk, lbl in (("zerg", "Z"), ("terran", "T"), ("protoss", "P"))
                        if per_race.get(rk, {}).get("count", 0) > 0
                    )
                    print(
                        f"[SL {step:>6d}/{args.max_steps}] loss={metrics['loss']:.4f} ({r_str}) "
                        f"ppl={policy_stats['action_type_perplexity']:.1f} bal={metrics['moe_balance_loss']:.3f} "
                        f"moeH={policy_stats['moe_entropy_norm']:.2f} sps={sps:.1f} lr={lr_now:.2e}"
                    )
                    telemetry.log(metrics, status="running", force_lark=(step == args.max_steps))
                    t_window = time.perf_counter()
                    agent_steps_window = 0

                if is_rank0 and (step % args.save_interval == 0 or step == args.max_steps):
                    ckpt_data = {
                        "step": step,
                        "best_loss": min(best_loss, float(loss.item())),
                        "config": cfg.__dict__,
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                    }
                    torch.save(ckpt_data, args.checkpoints_dir / "latest.pt")
                    telemetry.log_event("checkpoint_saved", f"Saved latest.pt at step {step}", {"step": step, "loss": round(float(loss.item()), 4)})
                    if float(loss.item()) < best_loss:
                        best_loss = float(loss.item())
                        torch.save(ckpt_data, args.checkpoints_dir / "best.pt")
                        telemetry.log_event("best_checkpoint", f"New best.pt at step {step} (loss={best_loss:.4f})", {"step": step, "best_loss": round(best_loss, 4)})
                        telemetry.log_eval(
                            step=step,
                            eval_name="sl_checkpoint_snapshot",
                            metrics={
                                "best_loss": round(best_loss, 4),
                                "per_race": per_race if "per_race" in locals() else {},
                                "per_head_nll": per_head_nll if "per_head_nll" in locals() else {},
                                "policy_stats": policy_stats if "policy_stats" in locals() else {},
                            },
                        )

                if step >= args.max_steps:
                    break

        if is_rank0:
            telemetry.log(
                {"step": step, "total_steps": args.max_steps, "loss": round(best_loss, 4), "steps_per_sec": 0.0},
                status="completed",
                force_lark=True,
            )
        # Synchronize all ranks cleanly before NCCL teardown so torchrun exits promptly
        if device.type == "cuda":
            torch.cuda.synchronize()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    except Exception as exc:
        tb = traceback.format_exc()[-900:]
        if is_rank0:
            telemetry.log(
                {"step": step, "total_steps": args.max_steps},
                status="error",
                alert=f"{type(exc).__name__}: {exc}\n```\n{tb}\n```",
                force_lark=True,
            )
        raise
    finally:
        _cleanup_distributed()


if __name__ == "__main__":
    main()
