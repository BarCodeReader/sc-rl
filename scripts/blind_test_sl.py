#!/usr/bin/env python3
"""Zero-Leakage Same-Exam Blind Test Benchmark for Phase 1 SL Checkpoints (e.g., v3 vs v4).

Guarantees 100% fair comparison across checkpoints trained with different data sizes,
dropout rates, or weight decay:
  1. Builds a strictly unseen held-out replay set from Blizzard 3.16.1 Pack 1 by
     skipping the first `skip_replays` (default 12,000) under the exact same
     shuffle_seed=42 AND cross-checking against any existing training manifests.
  2. Decodes unseen replays into an isolated shard directory (/dev/shm/sc_rl_blind_test_shards)
     without touching the main training shards (/dev/shm/sc_rl_shards).
  3. Evaluates every checkpoint in strict `model.eval()` mode (Dropout disabled ->
     identical forward graph & parameter count for v3 and v4) on the EXACT same
     deterministic batch order, reporting:
       - Primary Masked BC Loss (NO-OP argument heads masked, pure decision quality)
       - Unmasked Val Loss (matches in-training _run_validation metric)
       - Action Top-1 / Top-5 / Non-NOOP Action Top-1 / Action Perplexity
       - Per-Race (Zerg / Terran / Protoss) Masked BC Loss & Action Top-1
       - Per-Head NLL (action_type, delay, queued, selected_units, target_unit, target_xy)
       - MoE Routing Health (H_norm, max expert load) & Policy Entropy
  4. Saves full JSON report to `results/blind_test_v3_vs_v4.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algos.sl_train import _collate_cpu, _move_chunk_to_device  # noqa: E402
from common.models.action_heads import MASK_NEG_INF, _ensure_given_legal  # noqa: E402
from common.models.config import SCMoEFormerConfig  # noqa: E402
from common.models.sc_moe_former import SCMoEFormer  # noqa: E402
from common.telemetry import compute_moe_health  # noqa: E402
from data.shard_dataset import InRAMShardDataset  # noqa: E402
from scripts.download_replays import _inspect_replay_header  # noqa: E402

RACE_NAMES = {0: "zerg", 1: "terran", 2: "protoss"}


def _load_seen_paths(manifest_paths: list[Path]) -> set[str]:
    seen: set[str] = set()
    for mp in manifest_paths:
        if not mp.exists():
            continue
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    p = row.get("path")
                    if p:
                        seen.add(str(Path(p).resolve()))
                        seen.add(Path(p).name)
                except Exception:
                    pass
    return seen


def build_unseen_manifest(
    replay_dir: Path,
    out_manifest: Path,
    skip_replays: int = 12000,
    num_replays: int = 600,
    min_mmr: int = 4200,
    min_duration_sec: int = 180,
    shuffle_seed: int = 42,
    exclude_manifests: list[Path] | None = None,
) -> dict[str, Any]:
    """Selects strictly unseen replays after skipping the first `skip_replays` kept games."""
    replays = sorted(replay_dir.rglob("*.SC2Replay"))
    if not replays:
        raise FileNotFoundError(f"No .SC2Replay files found under {replay_dir}")
    if len(replays) > 1:
        rng = random.Random(shuffle_seed)
        rng.shuffle(replays)

    seen_paths = _load_seen_paths(exclude_manifests or [])
    print(
        f"[blind-test] Scanning {len(replays):,} replays in {replay_dir} "
        f"(skip_kept={skip_replays:,}, exclude_seen={len(seen_paths):,}, target={num_replays})..."
    )

    # Scan in windows so we don't have to MPQ-parse all 64k replays when we only need ~12.6k..20k
    workers = min(32, os.cpu_count() or 4)
    kept_before = 0
    selected: list[dict[str, Any]] = []
    scanned = 0
    window_size = 4096

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(replays), window_size):
            batch = replays[start : start + window_size]
            infos = list(pool.map(_inspect_replay_header, batch, chunksize=64))
            scanned += len(batch)
            for info in infos:
                if info["mmr"] is not None and info["mmr"] < min_mmr:
                    continue
                if info["duration_sec"] is not None and info["duration_sec"] < min_duration_sec:
                    continue
                if info["size_bytes"] < 15_000:
                    continue

                rp = Path(info["path"])
                in_seen = (str(rp.resolve()) in seen_paths) or (rp.name in seen_paths)
                if kept_before < skip_replays:
                    kept_before += 1
                    continue
                if in_seen:
                    continue
                selected.append(info)
                if len(selected) >= num_replays:
                    break
            if len(selected) >= num_replays:
                break

    if not selected:
        raise RuntimeError(
            f"Could not find any unseen replays after skipping {skip_replays} kept replays in {replay_dir}."
        )

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "replay_dir": str(replay_dir),
        "total_pool": len(replays),
        "scanned": scanned,
        "skipped_kept": kept_before,
        "selected_unseen": len(selected),
        "manifest": str(out_manifest),
    }
    print(f"[blind-test] Built zero-leakage manifest: {json.dumps(summary, ensure_ascii=False)}")
    return summary


def ensure_blind_shards(
    manifest_path: Path,
    shard_dir: Path,
    config_path: Path,
    decode_workers: int,
    episodes_per_shard: int,
    force_redecode: bool = False,
) -> Path:
    idx_path = shard_dir / "index.json"
    if not force_redecode and idx_path.exists():
        try:
            d = json.loads(idx_path.read_text(encoding="utf-8"))
            if d.get("total_episodes", 0) > 0:
                print(
                    f"[blind-test] Reusing existing blind-test shards: {shard_dir} "
                    f"(shards={d.get('num_shards')}, episodes={d.get('total_episodes')}, "
                    f"steps={d.get('total_steps', 0):,}, races={d.get('race_totals')})"
                )
                return shard_dir
        except Exception:
            pass

    shard_dir.mkdir(parents=True, exist_ok=True)
    for old in shard_dir.glob("shard_*.bin"):
        old.unlink(missing_ok=True)
    idx_path.unlink(missing_ok=True)

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "prepare_dataset.py"),
        "--manifest",
        str(manifest_path),
        "--out-dir",
        str(shard_dir),
        "--config",
        str(config_path),
        "--backend",
        "pysc2",
        "--num-workers",
        str(decode_workers),
        "--episodes-per-shard",
        str(episodes_per_shard),
    ]
    print(f"[blind-test] Decoding unseen replays ({decode_workers} workers) -> {shard_dir} ...")
    subprocess.run(cmd, check=True)
    return shard_dir


def _auto_discover_checkpoints() -> list[tuple[str, Path]]:
    candidates: list[tuple[str, list[Path]]] = [
        (
            "v3_best",
            [
                ROOT / "checkpoints/sl/sl_allrace_v3_blizz316/best.pt",
                ROOT / "checkpoints/sl/best.pt",
            ],
        ),
        (
            "v4_best",
            [
                ROOT / "checkpoints/sl/sl_allrace_v4_12k_reg/best.pt",
            ],
        ),
        (
            "v4_latest",
            [
                ROOT / "checkpoints/sl/sl_allrace_v4_12k_reg/latest.pt",
            ],
        ),
    ]
    found: list[tuple[str, Path]] = []
    seen_real: set[Path] = set()
    for label, paths in candidates:
        for p in paths:
            if p.exists():
                rp = p.resolve()
                if rp not in seen_real:
                    found.append((label, p))
                    seen_real.add(rp)
                break
    return found


def _load_model_from_ckpt(ckpt_path: Path, fallback_cfg: SCMoEFormerConfig, device: torch.device) -> tuple[SCMoEFormer, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("config")
    if isinstance(cfg_dict, dict):
        valid_fields = set(SCMoEFormerConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in cfg_dict.items() if k in valid_fields}
        cfg = SCMoEFormerConfig(**filtered)
    else:
        cfg = fallback_cfg

    model = SCMoEFormer(cfg).to(device)
    state = ckpt["model"]
    # Strip _orig_mod. prefix if saved from torch.compile wrapper
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    assert not model.training, "Model MUST be in eval() mode so Dropout is 100% disabled!"

    meta = {
        "path": str(ckpt_path),
        "step": int(ckpt.get("step", -1)),
        "train_best_val_loss": ckpt.get("best_val_loss", ckpt.get("best_loss")),
        "train_dropout": float(getattr(cfg, "dropout", 0.0)),
        "total_params": int(model.count_parameters().get("total", 0)),
    }
    return model, meta


@torch.no_grad()
def evaluate_checkpoint(
    label: str,
    ckpt_path: Path,
    loader: DataLoader,
    fallback_cfg: SCMoEFormerConfig,
    device: torch.device,
    use_bf16: bool,
    max_batches: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, meta = _load_model_from_ckpt(ckpt_path, fallback_cfg, device)
    cfg = model.cfg
    amp_dev = device.type if device.type in ("cuda", "cpu") else "cpu"

    masked_nll_sum = 0.0
    unmasked_nll_sum = 0.0
    act_nll_sum = 0.0
    act_top1_exact_sum = 0.0
    act_top5_exact_sum = 0.0
    act_prob_sum = 0.0
    ent_sum = 0.0
    total_frames = 0

    non_noop_frames = 0
    non_noop_top1_exact_sum = 0.0
    non_noop_nll_sum = 0.0

    race_masked_nll = {r: 0.0 for r in RACE_NAMES.values()}
    race_unmasked_nll = {r: 0.0 for r in RACE_NAMES.values()}
    race_top1_exact = {r: 0.0 for r in RACE_NAMES.values()}
    race_non_noop_top1 = {r: 0.0 for r in RACE_NAMES.values()}
    race_non_noop_cnt = {r: 0 for r in RACE_NAMES.values()}
    race_cnt = {r: 0 for r in RACE_NAMES.values()}

    head_nll_sum: dict[str, float] = {}
    usage_accum: torch.Tensor | None = None
    batches_done = 0

    captured_logits: list[torch.Tensor] = []

    def _capture_act_logits(_mod: Any, _inp: Any, output: torch.Tensor) -> None:
        captured_logits.append(output.detach())

    hook_handle = model.action_decoder.action_type_head.register_forward_hook(_capture_act_logits)
    try:
        for b_idx, chunk in enumerate(loader):
            if max_batches > 0 and b_idx >= max_batches:
                break
            seq, act = _move_chunk_to_device(chunk, device)

            # 1) Unmasked pass (exact parity with in-training _run_validation)
            seq.masks.use_selected_units = None
            seq.masks.use_target_unit = None
            seq.masks.use_target_xy = None
            captured_logits.clear()
            with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
                out_unmasked = model(seq, given_actions=act, compute_values=False)
            unmasked_nll = (-out_unmasked.policy.total_log_prob.float()).view(-1)

            # 2) Masked pass (exact parity with training BC objective: NO-OP argument heads masked)
            has_cmd = act.action_type != 0
            seq.masks.use_selected_units = has_cmd & (act.selected_units[:, :, 0] != cfg.entity_max_count)
            seq.masks.use_target_unit = has_cmd
            seq.masks.use_target_xy = has_cmd
            captured_logits.clear()
            with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(seq, given_actions=act, compute_values=False)

            masked_nll = (-out.policy.total_log_prob.float()).view(-1)
            act_lp = out.policy.head_log_probs["action_type"].float().view(-1)
            ent = out.policy.entropy.float().view(-1)

            # Exact Top-1 and Top-5 accuracy from hooked action_type logits + legal mask
            gt_act = act.action_type.reshape(-1)
            raw_logits = captured_logits[-1].float().reshape(-1, cfg.num_action_types)
            act_mask = _ensure_given_legal(
                seq.masks.action_type.reshape(-1, cfg.num_action_types), gt_act
            )
            logits_act = raw_logits.masked_fill(~act_mask, MASK_NEG_INF) if act_mask is not None else raw_logits
            pred_top1 = logits_act.argmax(dim=-1)
            top1_hit = (pred_top1 == gt_act).float()
            top5_idx = logits_act.topk(k=min(5, cfg.num_action_types), dim=-1).indices
            top5_hit = (top5_idx == gt_act.unsqueeze(-1)).any(dim=-1).float()

            n = int(masked_nll.numel())
            masked_nll_sum += float(masked_nll.sum().item())
            unmasked_nll_sum += float(unmasked_nll.sum().item())
            act_nll_sum += float((-act_lp).sum().item())
            act_top1_exact_sum += float(top1_hit.sum().item())
            act_top5_exact_sum += float(top5_hit.sum().item())
            act_prob_sum += float(torch.exp(act_lp).sum().item())
            ent_sum += float(ent.sum().item())
            total_frames += n

            nn_mask = gt_act != 0
            nn_cnt = int(nn_mask.sum().item())
            if nn_cnt > 0:
                non_noop_frames += nn_cnt
                non_noop_top1_exact_sum += float(top1_hit[nn_mask].sum().item())
                non_noop_nll_sum += float(masked_nll[nn_mask].sum().item())

            for hk, hv in out.policy.head_log_probs.items():
                head_nll_sum[hk] = head_nll_sum.get(hk, 0.0) + float((-hv.float()).sum().item())

            races = seq.self_race.reshape(-1)
            for rid, rname in RACE_NAMES.items():
                rm = races == rid
                rc = int(rm.sum().item())
                if rc > 0:
                    race_masked_nll[rname] += float(masked_nll[rm].sum().item())
                    race_unmasked_nll[rname] += float(unmasked_nll[rm].sum().item())
                    race_top1_exact[rname] += float(top1_hit[rm].sum().item())
                    race_cnt[rname] += rc
                    rnn = rm & nn_mask
                    rnnc = int(rnn.sum().item())
                    if rnnc > 0:
                        race_non_noop_top1[rname] += float(top1_hit[rnn].sum().item())
                        race_non_noop_cnt[rname] += rnnc

            u = out.moe_metrics.expert_usage.float().detach().cpu()
            usage_accum = u if usage_accum is None else (usage_accum + u)
            batches_done += 1
    finally:
        hook_handle.remove()

    denom = max(1, total_frames)
    nn_denom = max(1, non_noop_frames)
    usage_avg = (usage_accum / max(1, batches_done)).tolist() if usage_accum is not None else []
    moe_h, moe_max = compute_moe_health([float(x) for x in usage_avg]) if usage_avg else (0.0, 0.0)

    per_race: dict[str, Any] = {}
    for rname in RACE_NAMES.values():
        c = race_cnt[rname]
        if c == 0:
            per_race[rname] = {"frames": 0}
        else:
            per_race[rname] = {
                "frames": c,
                "masked_bc_loss": round(race_masked_nll[rname] / c, 4),
                "unmasked_val_loss": round(race_unmasked_nll[rname] / c, 4),
                "action_top1": round(race_top1_exact[rname] / c, 4),
                "non_noop_top1": round(race_non_noop_top1[rname] / max(1, race_non_noop_cnt[rname]), 4),
            }

    elapsed = time.perf_counter() - t0
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "label": label,
        "meta": meta,
        "batches": batches_done,
        "frames": total_frames,
        "non_noop_ratio": round(non_noop_frames / denom, 4),
        "masked_bc_loss": round(masked_nll_sum / denom, 4),
        "unmasked_val_loss": round(unmasked_nll_sum / denom, 4),
        "non_noop_bc_loss": round(non_noop_nll_sum / nn_denom, 4),
        "action_top1": round(act_top1_exact_sum / denom, 4),
        "action_top5": round(act_top5_exact_sum / denom, 4),
        "action_prob_mean": round(act_prob_sum / denom, 4),
        "non_noop_top1": round(non_noop_top1_exact_sum / nn_denom, 4),
        "action_perplexity": round(math.exp(min(20.0, act_nll_sum / denom)), 3),
        "policy_entropy": round(ent_sum / denom, 4),
        "moe_entropy_norm": moe_h,
        "moe_max_load": moe_max,
        "moe_usage": [round(float(x), 3) for x in usage_avg],
        "per_race": per_race,
        "per_head_nll": {hk: round(hv / denom, 4) for hk, hv in head_nll_sum.items()},
        "elapsed_sec": round(elapsed, 2),
    }


def _print_scoreboard(results: list[dict[str, Any]], dataset_info: dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print("  🏆 SC-RL PHASE 1 SL 绝对公平同卷零泄露盲测成绩单 (model.eval() · Dropout=OFF)")
    print("=" * 96)
    print(
        f"  盲测考卷: {dataset_info.get('shard_dir')} | "
        f"episodes={dataset_info.get('total_episodes')} | "
        f"frames_evaluated={results[0]['frames']:,} ({results[0]['batches']} batches) | "
        f"non_noop={results[0]['non_noop_ratio']*100:.1f}%"
    )
    print("-" * 96)
    hdr = (
        f"  {'Model':<11} | {'Step':>6} | {'Masked BC↓':>10} | {'Unmask Val↓':>11} | "
        f"{'Top1↑':>7} | {'Top5↑':>7} | {'NonNOOP↑':>8} | {'PPL↓':>6} | {'MoE H':>5}"
    )
    print(hdr)
    print("-" * 96)

    best_masked = min(r["masked_bc_loss"] for r in results)
    for r in results:
        star = " ★" if r["masked_bc_loss"] == best_masked else "  "
        print(
            f"  {r['label']:<11} | {r['meta']['step']:>6d} | "
            f"{r['masked_bc_loss']:>8.4f}{star} | {r['unmasked_val_loss']:>11.4f} | "
            f"{r['action_top1']*100:>6.2f}% | {r['action_top5']*100:>6.2f}% | "
            f"{r['non_noop_top1']*100:>7.2f}% | {r['action_perplexity']:>6.2f} | "
            f"{r['moe_entropy_norm']:>5.2f}"
        )

    print("-" * 96)
    print("  按种族拆解 (Masked BC Loss↓ / Action Top-1↑ / Non-NOOP Top-1↑):")
    for r in results:
        parts = []
        for rk, lbl in (("zerg", "Z"), ("terran", "T"), ("protoss", "P")):
            pr = r["per_race"].get(rk, {})
            if pr.get("frames", 0) > 0:
                parts.append(
                    f"{lbl}: {pr['masked_bc_loss']:.3f} ({pr['action_top1']*100:.1f}% / cmd {pr['non_noop_top1']*100:.1f}%)"
                )
        print(f"    {r['label']:<11} -> " + "  |  ".join(parts))

    print("-" * 96)
    print("  按动作头 NLL 拆解 (越低越准):")
    for r in results:
        h = r["per_head_nll"]
        h_str = "  ".join(f"{k}={v:.4f}" for k, v in h.items())
        print(f"    {r['label']:<11} -> {h_str}")

    winner = min(results, key=lambda x: x["masked_bc_loss"])
    print("=" * 96)
    print(
        f"  🏆 盲测冠军: {winner['label']} ({winner['meta']['path']} @ step {winner['meta']['step']})\n"
        f"     Masked BC Loss = {winner['masked_bc_loss']:.4f} | "
        f"Unmasked Val = {winner['unmasked_val_loss']:.4f} | "
        f"Top1 = {winner['action_top1']*100:.2f}% | Non-NOOP Top1 = {winner['non_noop_top1']*100:.2f}%"
    )
    print("=" * 96 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-leakage same-exam blind test for SL checkpoints (v3 vs v4).")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=None,
        help="Raw replay directory (default: $SC_RL_STORAGE/raw_replays/blizzard_3.16_pack1)",
    )
    parser.add_argument("--skip-replays", type=int, default=12000, help="Skip first N kept replays (zero leakage)")
    parser.add_argument("--num-replays", type=int, default=600, help="Number of unseen replays for blind test")
    parser.add_argument("--min-mmr", type=int, default=4200)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--decode-workers", type=int, default=128)
    parser.add_argument("--episodes-per-shard", type=int, default=8)
    parser.add_argument("--force-redecode", action="store_true")
    parser.add_argument("--shard-dir", type=Path, default=Path("/dev/shm/sc_rl_blind_test_shards"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--checkpoints",
        nargs="*",
        default=None,
        help="Checkpoint list as label=path (e.g. v3_best=checkpoints/sl/best.pt v4_best=checkpoints/sl/sl_allrace_v4_12k_reg/best.pt)",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--unroll-length", type=int, default=64)
    parser.add_argument("--max-batches", type=int, default=64, help="Max batches to evaluate (0=all; 64=~65k frames)")
    parser.add_argument("--out-json", type=Path, default=ROOT / "results/blind_test_v3_vs_v4.json")
    parser.add_argument("--skip-build", action="store_true", help="Skip manifest/decode; evaluate existing --shard-dir")
    args = parser.parse_args()

    storage_root = Path(os.environ.get("SC_RL_STORAGE", str(ROOT / "data")))
    replay_dir = args.replay_dir or (storage_root / "raw_replays" / "blizzard_3.16_pack1")
    manifest_path = args.manifest or (storage_root / "manifest_blind_test.jsonl")

    # Resolve checkpoints
    ckpt_list: list[tuple[str, Path]] = []
    if args.checkpoints:
        for item in args.checkpoints:
            if "=" in item:
                lbl, p = item.split("=", 1)
                ckpt_list.append((lbl.strip(), Path(p.strip())))
            else:
                p = Path(item.strip())
                ckpt_list.append((p.parent.name + "_" + p.stem, p))
    else:
        ckpt_list = _auto_discover_checkpoints()

    ckpt_list = [(lbl, p) for lbl, p in ckpt_list if p.exists()]
    if not ckpt_list:
        raise FileNotFoundError(
            "No SL checkpoints found! Pass --checkpoints v3_best=/path/to/v3.pt v4_best=/path/to/v4.pt"
        )
    print("[blind-test] Checkpoints to evaluate:")
    for lbl, p in ckpt_list:
        print(f"  - {lbl:<12}: {p}")

    # Step 1: Ensure unseen zero-leakage shards
    manifest_summary: dict[str, Any] = {}
    if not args.skip_build:
        idx_exists = (args.shard_dir / "index.json").exists()
        if args.force_redecode or not idx_exists:
            exclude = [
                storage_root / "manifest_blizzard-3.16.jsonl",
                ROOT / "data/manifest_blizzard-3.16.jsonl",
            ]
            manifest_summary = build_unseen_manifest(
                replay_dir=replay_dir,
                out_manifest=manifest_path,
                skip_replays=args.skip_replays,
                num_replays=args.num_replays,
                min_mmr=args.min_mmr,
                shuffle_seed=args.shuffle_seed,
                exclude_manifests=exclude,
            )
        ensure_blind_shards(
            manifest_path=manifest_path,
            shard_dir=args.shard_dir,
            config_path=args.config,
            decode_workers=args.decode_workers,
            episodes_per_shard=args.episodes_per_shard,
            force_redecode=args.force_redecode,
        )

    # Step 2: Load deterministic blind-test dataset
    idx_data = json.loads((args.shard_dir / "index.json").read_text(encoding="utf-8"))
    dataset = InRAMShardDataset(
        shard_dir=args.shard_dir,
        unroll_length=args.unroll_length,
        preload_in_ram=True,
        rank=0,
        world_size=1,
        split="all",
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=_collate_cpu,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    fallback_cfg = SCMoEFormerConfig.from_yaml(args.config)

    results: list[dict[str, Any]] = []
    for lbl, ckpt_path in ckpt_list:
        print(f"[blind-test] Evaluating {lbl} ({ckpt_path}) on {device} (bf16={use_bf16}) ...")
        res = evaluate_checkpoint(
            label=lbl,
            ckpt_path=ckpt_path,
            loader=loader,
            fallback_cfg=fallback_cfg,
            device=device,
            use_bf16=use_bf16,
            max_batches=args.max_batches,
        )
        results.append(res)

    dataset_info = {
        "shard_dir": str(args.shard_dir),
        "total_episodes": idx_data.get("total_episodes"),
        "total_steps": idx_data.get("total_steps"),
        "race_totals": idx_data.get("race_totals"),
        "manifest_summary": manifest_summary,
    }
    _print_scoreboard(results, dataset_info)

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "use_bf16": use_bf16,
        "dataset": dataset_info,
        "results": results,
        "winner": min(results, key=lambda x: x["masked_bc_loss"])["label"],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[blind-test] Saved full blind-test report -> {args.out_json}")


if __name__ == "__main__":
    main()
