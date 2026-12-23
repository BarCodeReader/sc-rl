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
import dataclasses
import datetime
import json
import math
import os
import signal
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
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=30))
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
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _kill_dataloader_workers(loader: DataLoader | None) -> None:
    """Immediately kills DataLoader worker PIDs via SIGKILL without triggering blocking __del__/join()."""
    if loader is None:
        return
    try:
        it = getattr(loader, "_iterator", None)
        if it is None:
            return
        workers = getattr(it, "_workers", None) or []
        for w in workers:
            pid = getattr(w, "pid", None)
            if pid:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except Exception:
                    pass
    except Exception:
        pass


def _collate_cpu(batch: list) -> object:
    return collate_sequence_batch(batch, device="cpu")


class _SLDDPWrapper(torch.nn.Module):
    """Returns a flat dict of tensors so PyTorch DDP find_unused_parameters traverses outputs cleanly."""

    def __init__(self, model: torch.nn.Module, return_xy_logits: bool = False) -> None:
        super().__init__()
        self.model = model
        self.return_xy_logits = bool(return_xy_logits)

    def forward(self, seq: object, given_actions: object) -> dict[str, torch.Tensor]:
        out = self.model(
            seq,
            given_actions=given_actions,
            compute_values=False,
            return_xy_logits=self.return_xy_logits,
        )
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
            res[f"lp_{h_name}"] = h_lp
        if self.return_xy_logits and out.policy.xy_coarse_logits is not None and out.policy.xy_fine_logits is not None:
            res["xy_coarse_logits"] = out.policy.xy_coarse_logits
            res["xy_fine_logits"] = out.policy.xy_fine_logits
        return res


def _compute_xy_soft_nll(
    coarse_logits: torch.Tensor,
    fine_logits: torch.Tensor,
    a_coarse: torch.Tensor,
    a_fine: torch.Tensor,
    use_xy_mask: torch.Tensor,
    coarse_grid: int,
    fine_grid: int,
    fine_sigma: float,
    coarse_sigma: float,
) -> torch.Tensor:
    """Computes 2D Gaussian soft-label cross-entropy on (target_xy_coarse, target_xy_fine) in FP32."""
    n = a_coarse.shape[0]
    dev = coarse_logits.device
    lp_c = torch.log_softmax(coarse_logits.float(), dim=-1)
    lp_f = torch.log_softmax(fine_logits.float(), dim=-1)

    if coarse_sigma > 0.0:
        gy, gx = torch.meshgrid(
            torch.arange(coarse_grid, device=dev, dtype=torch.float32),
            torch.arange(coarse_grid, device=dev, dtype=torch.float32),
            indexing="ij",
        )
        cx = (a_coarse % coarse_grid).float().unsqueeze(1)
        cy = (a_coarse // coarse_grid).float().unsqueeze(1)
        d2 = (gx.reshape(1, -1) - cx).pow(2) + (gy.reshape(1, -1) - cy).pow(2)
        tgt_c = torch.softmax(-d2 / (2.0 * coarse_sigma * coarse_sigma), dim=-1)
        nll_c = -(tgt_c * lp_c).sum(dim=-1)
    else:
        nll_c = -lp_c[torch.arange(n, device=dev), a_coarse]

    if fine_sigma > 0.0:
        fy_g, fx_g = torch.meshgrid(
            torch.arange(fine_grid, device=dev, dtype=torch.float32),
            torch.arange(fine_grid, device=dev, dtype=torch.float32),
            indexing="ij",
        )
        fx = (a_fine % fine_grid).float().unsqueeze(1)
        fy = (a_fine // fine_grid).float().unsqueeze(1)
        d2_f = (fx_g.reshape(1, -1) - fx).pow(2) + (fy_g.reshape(1, -1) - fy).pow(2)
        tgt_f = torch.softmax(-d2_f / (2.0 * fine_sigma * fine_sigma), dim=-1)
        nll_f = -(tgt_f * lp_f).sum(dim=-1)
    else:
        nll_f = -lp_f[torch.arange(n, device=dev), a_fine]

    return (nll_c + nll_f) * use_xy_mask.float()


def _compute_sl_breakdown(
    out: dict[str, torch.Tensor],
    self_race_flat: torch.Tensor,
    action_type_flat: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    """Computes zero-overhead per-race, per-head NLL, and policy effectiveness metrics on rank 0."""
    total_nll = (-out["total_log_prob"].detach().float()).view(-1)
    act_lp = out["lp_action_type"].detach().float().view(-1)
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
            per_head_nll[k[3:]] = round(float((-v.detach().float()).mean().item()), 4)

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


def _move_chunk_to_device(chunk: Any, device: torch.device) -> tuple[Any, Any]:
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
    if seq.masks.use_selected_units is not None:
        seq.masks.use_selected_units = seq.masks.use_selected_units.to(device, non_blocking=nb)
    if seq.masks.use_target_unit is not None:
        seq.masks.use_target_unit = seq.masks.use_target_unit.to(device, non_blocking=nb)
    if seq.masks.use_target_xy is not None:
        seq.masks.use_target_xy = seq.masks.use_target_xy.to(device, non_blocking=nb)
    if seq.privileged_state is not None:
        seq.privileged_state = seq.privileged_state.to(device, non_blocking=nb)

    act.action_type = act.action_type.to(device, non_blocking=nb)
    act.delay = act.delay.to(device, non_blocking=nb)
    act.queued = act.queued.to(device, non_blocking=nb)
    act.selected_units = act.selected_units.to(device, non_blocking=nb)
    act.target_unit = act.target_unit.to(device, non_blocking=nb)
    act.target_xy_coarse = act.target_xy_coarse.to(device, non_blocking=nb)
    act.target_xy_fine = act.target_xy_fine.to(device, non_blocking=nb)
    return seq, act


@torch.no_grad()
def _run_validation(
    raw_model: SCMoEFormer,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    max_batches: int = 16,
) -> dict[str, Any]:
    """Evaluates held-out episode validation loss, per-race NLL, and policy entropy on rank 0."""
    was_training = raw_model.training
    raw_model.eval()
    total_nll_sum = 0.0
    total_act_prob_sum = 0.0
    total_cmd_prob_sum = 0.0
    total_cmd_frames = 0
    total_ent_sum = 0.0
    total_frames = 0
    race_nll = {r: 0.0 for r in RACE_NAMES.values()}
    race_cnt = {r: 0 for r in RACE_NAMES.values()}
    head_nll_sum: dict[str, float] = {}

    amp_dev = device.type if device.type in ("cuda", "cpu") else "cpu"
    for b_idx, chunk in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        seq, act = _move_chunk_to_device(chunk, device)
        # Apply identical NO-OP & real-target argument masking as training so best.pt locks the true Masked BC optimum!
        has_cmd = act.action_type != 0
        seq.masks.use_selected_units = has_cmd & (act.selected_units[:, :, 0] != raw_model.cfg.entity_max_count)
        seq.masks.use_target_unit = (
            has_cmd if seq.masks.use_target_unit is None else (has_cmd & seq.masks.use_target_unit)
        )
        seq.masks.use_target_xy = (
            has_cmd if seq.masks.use_target_xy is None else (has_cmd & seq.masks.use_target_xy)
        )
        with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
            out = raw_model(seq, given_actions=act, compute_values=False)

        nll = (-out.policy.total_log_prob.float()).view(-1)
        act_lp = out.policy.head_log_probs["action_type"].float().view(-1)
        act_prob = torch.exp(act_lp)
        cmd_mask = has_cmd.view(-1)
        ent = out.policy.entropy.float().view(-1)
        n = int(nll.numel())
        total_nll_sum += float(nll.sum().item())
        total_act_prob_sum += float(act_prob.sum().item())
        if bool(cmd_mask.any()):
            total_cmd_prob_sum += float(act_prob[cmd_mask].sum().item())
            total_cmd_frames += int(cmd_mask.sum().item())
        total_ent_sum += float(ent.sum().item())
        total_frames += n

        for h_name, h_lp in out.policy.head_log_probs.items():
            head_nll_sum[h_name] = head_nll_sum.get(h_name, 0.0) + float((-h_lp.float()).sum().item())

        races = seq.self_race.view(-1)
        for rid, rname in RACE_NAMES.items():
            m = races == rid
            c = int(m.sum().item())
            if c > 0:
                race_nll[rname] += float(nll[m].sum().item())
                race_cnt[rname] += c

    if was_training:
        raw_model.train()

    denom = max(1, total_frames)
    val_loss = total_nll_sum / denom
    val_acc = total_act_prob_sum / denom
    val_cmd_acc = total_cmd_prob_sum / max(1, total_cmd_frames)
    val_ent = total_ent_sum / denom
    val_per_race = {
        r: ({"count": race_cnt[r], "loss": round(race_nll[r] / race_cnt[r], 4)} if race_cnt[r] > 0 else {"count": 0})
        for r in RACE_NAMES.values()
    }
    val_per_head = {k: round(v / denom, 4) for k, v in head_nll_sum.items()}
    val_ppl = float(math.exp(min(20.0, val_per_head.get("action_type", 0.0))))
    return {
        "val_loss": round(val_loss, 4),
        "val_acc_action_type": round(val_acc, 4),
        "val_cmd_prob": round(val_cmd_acc, 4),
        "val_entropy": round(val_ent, 4),
        "val_perplexity": round(val_ppl, 2),
        "val_frames": total_frames,
        "val_per_race": val_per_race,
        "val_per_head_nll": val_per_head,
    }


def _save_torch_atomic(payload: dict[str, Any], target_path: Path) -> None:
    """Writes checkpoint to a temp sibling and atomically replaces target so sidecar readers never see half-writes."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def _cosine_lr(
    step: int,
    warmup_steps: int,
    total_steps: int,
    base_lr: float,
    min_lr: float,
    resume_step: int = 0,
    resume_warmup: int = 500,
) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    target_lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    # Smooth re-warmup when resuming past a previous cosine tail (e.g. 30k -> 60k) to prevent AdamW LR jump spikes.
    if resume_step > 0 and resume_warmup > 0 and step >= resume_step and (step - resume_step) < resume_warmup:
        alpha = float(step - resume_step + 1) / float(resume_warmup)
        return min_lr + alpha * (target_lr - min_lr)
    return target_lr


def main() -> None:
    parser = argparse.ArgumentParser(description="8xH100 DDP SL Trainer for SC-MoE-Former.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--arch", choices=["yaml", "base", "v6", "tiny"], default="yaml")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-id", type=str, default="sl_run")
    parser.add_argument("--mode", type=str, default="all-race", help="Training mode tag (e.g. all-race / single-race-zerg)")
    parser.add_argument("--strategy-tag", type=str, default="pure-transformer-dual-moe-bc", help="Strategy tag for experiment registry")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoints-dir", type=Path, default=None, help="Checkpoint dir (defaults to checkpoints/sl/<run_id>)")
    parser.add_argument("--batch-size", type=int, default=8, help="Per-GPU sequence batch size")
    parser.add_argument("--unroll-length", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=50_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--dropout", type=float, default=None, help="Override Transformer/SwiGLU dropout (e.g. 0.1 for SL regularization)")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (e.g. 0.05 for SL regularization)")
    parser.add_argument("--router-lr-scale", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Held-out episode fraction for validation (0=disable)")
    parser.add_argument("--eval-interval", type=int, default=500, help="Run held-out validation every N steps")
    parser.add_argument("--eval-batches", type=int, default=16, help="Max validation batches per eval")
    parser.add_argument("--early-stop-patience", type=int, default=0, help="Stop after N evals without Val Loss gain (0=disabled, run full max_steps and keep best Val best.pt)")
    parser.add_argument("--lark-interval-sec", type=float, default=300.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--causal-align", action="store_true", help="Shift legacy replay shards 1-frame (obs[t]->act[t+1]) to eliminate post-action Sim2Real leakage")
    parser.add_argument("--zero-is-selected", action="store_true", help="Zero out replay-only entities[...,12] (u.is_selected) so SL matches live Raw API 100%")
    parser.add_argument("--last-action-dropout", type=float, default=0.0, help="Randomly drop scalar[:,11] (last_action_type) during train to prevent causal confusion")
    parser.add_argument("--xy-soft-sigma", type=float, default=None, help="2D Gaussian soft-label sigma (fine cells) on target_xy during SL train (0=hard)")
    parser.add_argument("--xy-coarse-sigma", type=float, default=None, help="2D Gaussian soft-label sigma (coarse patches) on target_xy during SL train (0=hard)")
    parser.add_argument("--w-action-type", type=float, default=None, help="SL loss weight for action_type head")
    parser.add_argument("--w-selected-units", type=float, default=None, help="SL loss weight for selected_units head")
    parser.add_argument("--w-target-unit", type=float, default=None, help="SL loss weight for target_unit head")
    parser.add_argument("--w-target-xy", type=float, default=None, help="SL loss weight for target_xy head")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on H100")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.checkpoints_dir is None:
        args.checkpoints_dir = Path("checkpoints/sl") / args.run_id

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
    elif args.arch == "v6":
        cfg = SCMoEFormerConfig.v6_base()
    elif args.arch == "base":
        cfg = SCMoEFormerConfig.base()
    else:
        cfg = SCMoEFormerConfig.from_yaml(args.config)
    if args.dropout is not None:
        cfg.dropout = float(args.dropout)

    # Load optional Module F training loss settings from YAML config (CLI flags override YAML)
    yaml_train: dict[str, Any] = {}
    if args.config.exists():
        try:
            import yaml
            yaml_train = (yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}).get("training", {}) or {}
        except Exception:
            yaml_train = {}
    yaml_hw: dict[str, Any] = yaml_train.get("head_loss_weights") or {}
    xy_soft_sigma = float(args.xy_soft_sigma if args.xy_soft_sigma is not None else yaml_train.get("xy_soft_sigma", 0.0))
    xy_coarse_sigma = float(args.xy_coarse_sigma if args.xy_coarse_sigma is not None else yaml_train.get("xy_coarse_sigma", 0.0))
    head_weights: dict[str, float] = {
        "action_type": float(args.w_action_type if args.w_action_type is not None else yaml_hw.get("action_type", 1.0)),
        "delay": float(yaml_hw.get("delay", 1.0)),
        "queued": float(yaml_hw.get("queued", 1.0)),
        "selected_units": float(args.w_selected_units if args.w_selected_units is not None else yaml_hw.get("selected_units", 1.0)),
        "target_unit": float(args.w_target_unit if args.w_target_unit is not None else yaml_hw.get("target_unit", 1.0)),
        "target_xy": float(args.w_target_xy if args.w_target_xy is not None else yaml_hw.get("target_xy", 1.0)),
    }
    use_xy_soft = (xy_soft_sigma > 0.0) or (xy_coarse_sigma > 0.0)
    use_custom_weights = any(abs(v - 1.0) > 1e-6 for v in head_weights.values())

    use_val = args.val_ratio > 0.0
    val_loader: DataLoader | None = None
    if use_val and is_rank0:
        # Single-pass load produces BOTH train (90%) and val (10%) on Rank 0 simultaneously
        # so Rank 0 finishes at the exact same time as Ranks 1..7 (zero NCCL wait!).
        dataset, val_dataset = InRAMShardDataset.load_train_and_val(
            shard_dir=args.data_dir,
            unroll_length=args.unroll_length,
            preload_in_ram=True,
            rank=0,
            world_size=world_size,
            val_ratio=args.val_ratio,
            causal_align=args.causal_align,
            zero_is_selected=args.zero_is_selected,
            last_action_dropout=args.last_action_dropout,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
            collate_fn=_collate_cpu,
        )
    else:
        dataset = InRAMShardDataset(
            shard_dir=args.data_dir,
            unroll_length=args.unroll_length,
            preload_in_ram=True,
            rank=rank,
            world_size=world_size,
            split="train" if use_val else "all",
            val_ratio=args.val_ratio,
            causal_align=args.causal_align,
            zero_is_selected=args.zero_is_selected,
            last_action_dropout=args.last_action_dropout,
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

    sl_module: torch.nn.Module = _SLDDPWrapper(model, return_xy_logits=use_xy_soft)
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
        raw_model.get_param_groups(base_lr=args.lr, router_lr_scale=args.router_lr_scale, weight_decay=args.weight_decay),
        **adam_kwargs,
    )

    start_step = 0
    best_loss = float("inf")
    best_val_loss = float("inf")
    last_val_loss: float | None = None
    no_improve_evals = 0
    early_stopped = False
    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        sd = {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in ckpt["model"].items()}
        raw_model.load_state_dict(sd)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        if ckpt.get("best_val_loss") is not None:
            best_val_loss = float(ckpt["best_val_loss"])
        if is_rank0:
            print(
                f"[sl_train] Resumed from {args.resume} at step {start_step} "
                f"(best_val_loss={best_val_loss:.4f}, 500-step smooth LR re-warmup enabled)"
            )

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
                "dropout": cfg.dropout,
                "weight_decay": args.weight_decay,
                "router_lr_scale": args.router_lr_scale,
                "grad_clip": args.grad_clip,
                "bf16": use_bf16,
                "compile": bool(args.compile),
                "world_size": world_size,
                "seed": args.seed,
                "val_ratio": args.val_ratio,
                "eval_interval": args.eval_interval,
                "early_stop_patience": args.early_stop_patience,
                "causal_align": bool(args.causal_align),
                "zero_is_selected": bool(args.zero_is_selected),
                "last_action_dropout": float(args.last_action_dropout),
                "use_v6_vocab": cfg.use_v6_vocab,
                "use_v6_spatial": cfg.use_v6_spatial,
                "use_hybrid_2d_rope": cfg.use_hybrid_2d_rope,
                "monotonic_selected_units": cfg.monotonic_selected_units,
                "xy_soft_sigma": xy_soft_sigma,
                "xy_coarse_sigma": xy_coarse_sigma,
                "head_loss_weights": head_weights,
                "checkpoints_dir": str(args.checkpoints_dir),
            },
            model_params=counts,
            dataset_summary=dataset_summary,
        )
        print(
            f"[sl_train] Start run={args.run_id} | world_size={world_size} | device={device} | bf16={use_bf16} | "
            f"causal_align={args.causal_align} zero_sel={args.zero_is_selected} last_act_drop={args.last_action_dropout} | "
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
    completed_cleanly = False

    try:
        while step < args.max_steps and not early_stopped:
            for chunk in loader:
                if step >= args.max_steps or early_stopped:
                    break

                seq, act = _move_chunk_to_device(chunk, device)

                # Mask out pointer/spatial argument losses on NO-OP frames & non-target actions (Module B!)
                has_cmd = act.action_type != 0
                seq.masks.use_selected_units = has_cmd & (act.selected_units[:, :, 0] != cfg.entity_max_count)
                seq.masks.use_target_unit = (
                    has_cmd if seq.masks.use_target_unit is None else (has_cmd & seq.masks.use_target_unit)
                )
                seq.masks.use_target_xy = (
                    has_cmd if seq.masks.use_target_xy is None else (has_cmd & seq.masks.use_target_xy)
                )

                lr_now = _cosine_lr(
                    step,
                    args.warmup_steps,
                    args.max_steps,
                    args.lr,
                    args.min_lr,
                    resume_step=start_step,
                )
                for idx_g, g in enumerate(optimizer.param_groups):
                    g["lr"] = lr_now * (args.router_lr_scale if idx_g == 2 else 1.0)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type if device.type in ("cuda", "cpu") else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    out = ddp_model(seq, given_actions=act)
                    if use_xy_soft or use_custom_weights:
                        if use_xy_soft and "xy_coarse_logits" in out and "xy_fine_logits" in out:
                            xy_nll = _compute_xy_soft_nll(
                                out["xy_coarse_logits"],
                                out["xy_fine_logits"],
                                act.target_xy_coarse.reshape(-1),
                                act.target_xy_fine.reshape(-1),
                                seq.masks.use_target_xy.reshape(-1),
                                cfg.coarse_grid_size,
                                cfg.fine_grid_size,
                                fine_sigma=xy_soft_sigma,
                                coarse_sigma=xy_coarse_sigma,
                            )
                        else:
                            xy_nll = -out["lp_target_xy"].float()
                        bc_per_step = (
                            head_weights["action_type"] * (-out["lp_action_type"].float())
                            + head_weights["delay"] * (-out["lp_delay"].float())
                            + head_weights["queued"] * (-out["lp_queued"].float())
                            + head_weights["selected_units"] * (-out["lp_selected_units"].float())
                            + head_weights["target_unit"] * (-out["lp_target_unit"].float())
                            + head_weights["target_xy"] * xy_nll
                        )
                        bc_loss = bc_per_step.mean()
                    else:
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
                    approx_acc = float(torch.exp(out["lp_action_type"].detach().float()).mean().item())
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
                    if last_val_loss is not None:
                        metrics["val_loss"] = round(last_val_loss, 4)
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

                # Held-out episode validation & Val-Loss early stopping (synchronized across DDP ranks)
                if use_val and args.eval_interval > 0 and (step % args.eval_interval == 0 or step == args.max_steps):
                    stop_signal = torch.zeros(1, dtype=torch.int32, device=device)
                    if is_rank0 and val_loader is not None:
                        val_res = _run_validation(raw_model, val_loader, device, use_bf16, max_batches=args.eval_batches)
                        last_val_loss = float(val_res["val_loss"])
                        telemetry.log_eval(step=step, eval_name="sl_val_eval", metrics=val_res)
                        vr_str = " ".join(
                            f"{lbl}={val_res['val_per_race'][rk]['loss']:.2f}"
                            for rk, lbl in (("zerg", "Z"), ("terran", "T"), ("protoss", "P"))
                            if val_res["val_per_race"].get(rk, {}).get("count", 0) > 0
                        )
                        print(
                            f"[VAL {step:>6d}/{args.max_steps}] val_loss={last_val_loss:.4f} ({vr_str}) "
                            f"val_acc={val_res['val_acc_action_type'] * 100:.1f}% "
                            f"cmd_p={val_res['val_cmd_prob'] * 100:.1f}% "
                            f"val_ppl={val_res['val_perplexity']:.2f} val_ent={val_res['val_entropy']:.2f}"
                        )
                        if last_val_loss < best_val_loss - 1e-4:
                            best_val_loss = last_val_loss
                            no_improve_evals = 0
                            ckpt_best = {
                                "step": step,
                                "best_loss": round(best_val_loss, 4),
                                "best_val_loss": round(best_val_loss, 4),
                                "causal_align": bool(args.causal_align),
                                "zero_is_selected": bool(args.zero_is_selected),
                                "config": cfg.__dict__,
                                "model": raw_model.state_dict(),
                                "optimizer": optimizer.state_dict(),
                            }
                            _save_torch_atomic(ckpt_best, args.checkpoints_dir / "best.pt")
                            telemetry.log_event(
                                "best_val_checkpoint",
                                f"New best Val Loss at step {step}: {best_val_loss:.4f}",
                                {"step": step, "best_val_loss": round(best_val_loss, 4)},
                            )
                        else:
                            no_improve_evals += 1
                            if args.early_stop_patience > 0 and no_improve_evals >= args.early_stop_patience:
                                stop_signal.fill_(1)
                                telemetry.log_event(
                                    "early_stopped",
                                    f"Early stopping at step {step}: val_loss did not improve for {no_improve_evals} evals (best={best_val_loss:.4f})",
                                    {"step": step, "best_val_loss": round(best_val_loss, 4), "last_val_loss": round(last_val_loss, 4)},
                                )
                                print(
                                    f"[VAL] Early stopping triggered at step {step} "
                                    f"(no improvement for {no_improve_evals} evals; best_val_loss={best_val_loss:.4f})"
                                )
                    if dist.is_available() and dist.is_initialized():
                        dist.broadcast(stop_signal, src=0)
                    if int(stop_signal.item()) == 1:
                        early_stopped = True

                if is_rank0 and (step % args.save_interval == 0 or step == args.max_steps or early_stopped):
                    ckpt_data = {
                        "step": step,
                        "best_loss": min(best_loss, float(loss.item())),
                        "best_val_loss": round(best_val_loss, 4) if best_val_loss < float("inf") else None,
                        "causal_align": bool(args.causal_align),
                        "zero_is_selected": bool(args.zero_is_selected),
                        "config": cfg.__dict__,
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                    }
                    _save_torch_atomic(ckpt_data, args.checkpoints_dir / "latest.pt")
                    telemetry.log_event("checkpoint_saved", f"Saved latest.pt at step {step}", {"step": step, "loss": round(float(loss.item()), 4)})
                    if not use_val and float(loss.item()) < best_loss:
                        best_loss = float(loss.item())
                        _save_torch_atomic(ckpt_data, args.checkpoints_dir / "best.pt")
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

                if step >= args.max_steps or early_stopped:
                    break

        if is_rank0:
            done_metrics: dict[str, Any] = {
                "step": step,
                "total_steps": args.max_steps,
                "loss": round(best_val_loss if (use_val and best_val_loss < float("inf")) else best_loss, 4),
                "steps_per_sec": 0.0,
            }
            if last_val_loss is not None:
                done_metrics["val_loss"] = round(best_val_loss, 4)
            telemetry.log(done_metrics, status="completed", force_lark=True)
            print(
                f"[sl_train] Completed {step}/{args.max_steps} cleanly "
                f"(best_val_loss={best_val_loss if best_val_loss < float('inf') else 'N/A'}). Exiting...",
                flush=True,
            )

        # Wait for all ranks to finish step loop & rank0 disk/Lark flush BEFORE hard exit
        if device.type == "cuda":
            torch.cuda.synchronize()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        completed_cleanly = True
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
        _kill_dataloader_workers(loader)
        _kill_dataloader_workers(val_loader)
        sys.stdout.flush()
        sys.stderr.flush()
        if completed_cleanly:
            # Immediate OS exit bypasses PyTorch _MultiProcessingDataLoaderIter.__del__(),
            # pin_memory_thread.join(), Inductor threads, and NCCL destroy_process_group() deadlocks.
            os._exit(0)
        _cleanup_distributed()


if __name__ == "__main__":
    main()
