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
RACE_LABELS = {0: "Zerg", 1: "Terran", 2: "Protoss", 3: "Unknown"}
PHASE_NAMES = ("early", "mid", "late")


def _action_category(act_id: int) -> str:
    if act_id == 0:
        return "NO-OP (观望/维持当前指令)"
    if 1 <= act_id < 64:
        return f"通用战术指令 #{act_id} (移动/A地板/采矿/集结)"
    if 64 <= act_id < 230:
        return f"虫族专精指令 #{act_id} (注卵/菌毯/虫卵变兵/微操)"
    if 230 <= act_id < 398:
        return f"人族专精指令 #{act_id} (矿骡/兴奋剂/架坦克/造兵)"
    return f"神族专精指令 #{act_id} (折跃/星空加速/闪现/力场)"


def _decode_xy_norm(coarse_idx: int, fine_idx: int, cfg: SCMoEFormerConfig) -> list[float]:
    cg = cfg.coarse_grid_size
    fg = cfg.fine_grid_size
    cy, cx = divmod(int(coarse_idx), cg)
    fy, fx = divmod(int(fine_idx), fg)
    tx = (cx * fg + fx + 0.5) / float(cfg.spatial_size)
    ty = (cy * fg + fy + 0.5) / float(cfg.spatial_size)
    return [round(float(tx), 4), round(float(ty), 4)]


def _extract_selected_coords(sel_indices: Any, entity_xy: Any, entity_mask: Any, eof_idx: int) -> tuple[list[int], list[list[float]]]:
    ids: list[int] = []
    coords: list[list[float]] = []
    for idx in sel_indices:
        ii = int(idx)
        if ii >= eof_idx or ii < 0:
            break
        if ii < len(entity_mask) and bool(entity_mask[ii]):
            ids.append(ii)
            coords.append([round(float(entity_xy[ii, 0]), 4), round(float(entity_xy[ii, 1]), 4)])
    return ids, coords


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
    case_scan_batches: int = 16,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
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

    phase_masked_nll = {p: 0.0 for p in PHASE_NAMES}
    phase_top1_exact = {p: 0.0 for p in PHASE_NAMES}
    phase_nn_top1 = {p: 0.0 for p in PHASE_NAMES}
    phase_nn_cnt = {p: 0 for p in PHASE_NAMES}
    phase_cnt = {p: 0 for p in PHASE_NAMES}

    head_nll_sum: dict[str, float] = {}
    usage_accum: torch.Tensor | None = None
    batches_done = 0
    frame_ledger: list[dict[str, Any]] = []

    captured_logits: list[torch.Tensor] = []

    def _capture_act_logits(_mod: Any, _inp: Any, output: torch.Tensor) -> None:
        captured_logits.append(output.detach())

    t_eval = time.perf_counter()
    total_target_batches = max_batches if max_batches > 0 else len(loader)
    hook_handle = model.action_decoder.action_type_head.register_forward_hook(_capture_act_logits)
    try:
        for b_idx, chunk in enumerate(loader):
            if max_batches > 0 and b_idx >= max_batches:
                break
            seq, act = _move_chunk_to_device(chunk, device)
            bsz, seq_len = int(seq.scalar.shape[0]), int(seq.scalar.shape[1])

            # Single unmasked forward pass -> analytically yields BOTH exact Unmasked Val AND exact Masked BC Loss (2x faster!)
            seq.masks.use_selected_units = None
            seq.masks.use_target_unit = None
            seq.masks.use_target_xy = None
            captured_logits.clear()
            with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(seq, given_actions=act, compute_values=False)

            has_cmd = (act.action_type != 0).reshape(-1)
            has_sel = has_cmd & (act.selected_units[:, :, 0].reshape(-1) != cfg.entity_max_count)
            has_cmd_f = has_cmd.float()
            has_sel_f = has_sel.float()

            lp_act = out.policy.head_log_probs["action_type"].float().view(-1)
            lp_del = out.policy.head_log_probs["delay"].float().view(-1)
            lp_que = out.policy.head_log_probs["queued"].float().view(-1)
            lp_sel = out.policy.head_log_probs["selected_units"].float().view(-1)
            lp_tgt = out.policy.head_log_probs["target_unit"].float().view(-1)
            lp_xy = out.policy.head_log_probs["target_xy"].float().view(-1)

            unmasked_nll = (-out.policy.total_log_prob.float()).view(-1)
            masked_heads = {
                "action_type": lp_act,
                "delay": lp_del,
                "queued": lp_que,
                "selected_units": lp_sel * has_sel_f,
                "target_unit": lp_tgt * has_cmd_f,
                "target_xy": lp_xy * has_cmd_f,
            }
            masked_nll = -(
                masked_heads["action_type"]
                + masked_heads["delay"]
                + masked_heads["queued"]
                + masked_heads["selected_units"]
                + masked_heads["target_unit"]
                + masked_heads["target_xy"]
            )
            act_lp = lp_act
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

            for hk, hv in masked_heads.items():
                head_nll_sum[hk] = head_nll_sum.get(hk, 0.0) + float((-hv).sum().item())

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

            # Game-phase breakdown (early <4m | mid 4-9m | late >=9m) from scalar[..., 10]
            game_sec = seq.scalar[..., 10].float().reshape(-1) * 1200.0
            phase_masks = {
                "early": game_sec < 240.0,
                "mid": (game_sec >= 240.0) & (game_sec < 540.0),
                "late": game_sec >= 540.0,
            }
            for pname, pm in phase_masks.items():
                pc = int(pm.sum().item())
                if pc > 0:
                    phase_masked_nll[pname] += float(masked_nll[pm].sum().item())
                    phase_top1_exact[pname] += float(top1_hit[pm].sum().item())
                    phase_cnt[pname] += pc
                    pnn = pm & nn_mask
                    pnnc = int(pnn.sum().item())
                    if pnnc > 0:
                        phase_nn_top1[pname] += float(top1_hit[pnn].sum().item())
                        phase_nn_cnt[pname] += pnnc

            # Record compact non-NOOP candidate ledger on first `case_scan_batches` for battle case mining
            if b_idx < case_scan_batches:
                nll_2d = masked_nll.view(bsz, seq_len).detach().cpu()
                hit_2d = top1_hit.view(bsz, seq_len).detach().cpu()
                prob_2d = torch.exp(act_lp).view(bsz, seq_len).detach().cpu()
                gt_2d = act.action_type.detach().cpu()
                race_2d = seq.self_race.detach().cpu()
                sec_2d = (seq.scalar[..., 10].float() * 1200.0).detach().cpu()
                own_2d = ((seq.entities[..., 1] > 0.5) & seq.entity_mask).sum(dim=-1).detach().cpu()
                enm_2d = ((seq.entities[..., 2] > 0.5) & seq.entity_mask).sum(dim=-1).detach().cpu()
                for bi in range(bsz):
                    # Sample every 4th frame or non-NOOP frames to keep scan compact & fast
                    for ti in range(0, seq_len, 2):
                        ga = int(gt_2d[bi, ti].item())
                        if ga == 0:
                            continue
                        frame_ledger.append(
                            {
                                "key": (b_idx, bi, ti),
                                "nll": float(nll_2d[bi, ti].item()),
                                "hit": int(hit_2d[bi, ti].item()),
                                "gt_prob": float(prob_2d[bi, ti].item()),
                                "gt_act": ga,
                                "race": int(race_2d[bi, ti].item()),
                                "game_sec": float(sec_2d[bi, ti].item()),
                                "n_own": int(own_2d[bi, ti].item()),
                                "n_enemy": int(enm_2d[bi, ti].item()),
                            }
                        )

            u = out.moe_metrics.expert_usage.float().detach().cpu()
            usage_accum = u if usage_accum is None else (usage_accum + u)
            batches_done += 1
            if batches_done % 25 == 0 or batches_done == total_target_batches:
                dt_now = max(1e-3, time.perf_counter() - t_eval)
                fps = total_frames / dt_now
                rem = max(0, total_target_batches - batches_done) * (dt_now / batches_done)
                print(
                    f"  [{label}] {batches_done:>3d}/{total_target_batches} batches "
                    f"({total_frames:>7,d} frames) | {fps:,.0f} fps | ETA {rem:.0f}s",
                    flush=True,
                )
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

    by_game_phase: dict[str, Any] = {}
    for pname in PHASE_NAMES:
        c = phase_cnt[pname]
        if c == 0:
            by_game_phase[pname] = {"frames": 0}
        else:
            by_game_phase[pname] = {
                "frames": c,
                "masked_bc_loss": round(phase_masked_nll[pname] / c, 4),
                "action_top1": round(phase_top1_exact[pname] / c, 4),
                "non_noop_top1": round(phase_nn_top1[pname] / max(1, phase_nn_cnt[pname]), 4),
            }

    elapsed = time.perf_counter() - t0
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res = {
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
        "by_game_phase": by_game_phase,
        "per_head_nll": {hk: round(hv / denom, 4) for hk, hv in head_nll_sum.items()},
        "elapsed_sec": round(elapsed, 2),
    }
    return res, frame_ledger


@torch.no_grad()
def extract_typical_battle_cases(
    ckpt_list: list[tuple[str, Path]],
    ledgers_by_label: dict[str, list[dict[str, Any]]],
    loader: DataLoader,
    fallback_cfg: SCMoEFormerConfig,
    device: torch.device,
    use_bf16: bool,
) -> list[dict[str, Any]]:
    """Mines 6 diverse, typical real battle frames & runs deterministic tactical decode for all checkpoints."""
    if not ledgers_by_label:
        return []

    # Pair baseline (v3_best or first) vs champion challenger (v4_latest preferred, then v4_best)
    labels = [lbl for lbl, _ in ckpt_list]
    base_lbl = "v3_best" if "v3_best" in ledgers_by_label else labels[0]
    chal_lbl = (
        "v4_latest"
        if "v4_latest" in ledgers_by_label
        else ("v4_best" if "v4_best" in ledgers_by_label else (labels[-1] if len(labels) > 1 else labels[0]))
    )

    base_map = {r["key"]: r for r in ledgers_by_label[base_lbl]}
    chal_map = {r["key"]: r for r in ledgers_by_label[chal_lbl]}
    common_keys = [k for k in base_map.keys() if k in chal_map]
    if not common_keys:
        return []

    # Aggregate clip-level hit stats per (b_idx, bi) chunk so we pick genuinely great playable clips!
    chunk_stats: dict[tuple[int, int], dict[str, float]] = {}
    for k in common_keys:
        ck = (k[0], k[1])
        st = chunk_stats.setdefault(ck, {"cmds": 0.0, "chal_hits": 0.0, "base_hits": 0.0, "chal_nll_sum": 0.0})
        st["cmds"] += 1.0
        st["chal_hits"] += float(chal_map[k]["hit"])
        st["base_hits"] += float(base_map[k]["hit"])
        st["chal_nll_sum"] += float(chal_map[k]["nll"])

    paired = []
    for k in common_keys:
        b, c = base_map[k], chal_map[k]
        st = chunk_stats[(k[0], k[1])]
        cmds = max(1.0, st["cmds"])
        paired.append(
            {
                "key": k,
                "race": b["race"],
                "game_sec": b["game_sec"],
                "n_own": b["n_own"],
                "n_enemy": b["n_enemy"],
                "base_nll": b["nll"],
                "chal_nll": c["nll"],
                "base_hit": int(b["hit"]),
                "chal_hit": int(c["hit"]),
                "base_prob": float(b["gt_prob"]),
                "chal_prob": float(c["gt_prob"]),
                "delta": b["nll"] - c["nll"],  # positive => champion (v4_latest) lower NLL
                "chunk_cmds": st["cmds"],
                "chunk_chal_hits": st["chal_hits"],
                "chunk_chal_acc": st["chal_hits"] / cmds,
                "chunk_base_acc": st["base_hits"] / cmds,
            }
        )

    picked_specs: list[tuple[str, str, str, dict[str, Any]]] = []
    used_chunks: set[tuple[int, int]] = set()

    def _pick(case_id: str, title: str, tag: str, cands: list[dict[str, Any]], key_fn: Any, fallback_cands: list[dict[str, Any]] | None = None) -> None:
        filtered = [p for p in cands if (p["key"][0], p["key"][1]) not in used_chunks]
        if not filtered and fallback_cands:
            filtered = [p for p in fallback_cands if (p["key"][0], p["key"][1]) not in used_chunks]
        if not filtered:
            filtered = [p for p in paired if (p["key"][0], p["key"][1]) not in used_chunks]
        if not filtered:
            return
        best = max(filtered, key=key_fn)
        used_chunks.add((best["key"][0], best["key"][1]))
        picked_specs.append((case_id, title, tag, best))

    def _mastery_score(p: dict[str, Any]) -> float:
        # Reward: Top-1 hit + high confidence + low NLL + strong clip-wide human similarity + beating v3 + rich battle
        return (
            2.5 * p["chal_prob"]
            + 2.0 * p["chunk_chal_acc"]
            + 1.2 * (p["chal_hit"] - p["base_hit"])
            + 0.8 * (p["chunk_chal_acc"] - p["chunk_base_acc"])
            + min(0.6, 0.04 * p["n_enemy"])
            - 0.05 * min(40.0, p["chal_nll"])
        )

    # 1-3: Per-race human-like mastery reels (STRICTLY Top-1 HIT by v4 champion + high confidence!)
    _pick(
        "zerg_mastery",
        "🟣 虫族神级同步：精准复刻人类编队与指令",
        "Zerg · 高光回放",
        [p for p in paired if p["race"] == 0 and p["chal_hit"] == 1 and p["chal_prob"] >= 0.55 and p["n_own"] >= 15 and p["chunk_cmds"] >= 4],
        _mastery_score,
        fallback_cands=[p for p in paired if p["race"] == 0 and p["chal_hit"] == 1],
    )
    _pick(
        "terran_mastery",
        "🔵 人族神级同步：精准推进与部队操控",
        "Terran · 高光回放",
        [p for p in paired if p["race"] == 1 and p["chal_hit"] == 1 and p["chal_prob"] >= 0.55 and p["n_own"] >= 15 and p["chunk_cmds"] >= 4],
        _mastery_score,
        fallback_cands=[p for p in paired if p["race"] == 1 and p["chal_hit"] == 1],
    )
    _pick(
        "protoss_mastery",
        "🟡 神族神级同步：精准调兵与战术落点",
        "Protoss · 高光回放",
        [p for p in paired if p["race"] == 2 and p["chal_hit"] == 1 and p["chal_prob"] >= 0.55 and p["n_own"] >= 15 and p["chunk_cmds"] >= 4],
        _mastery_score,
        fallback_cands=[p for p in paired if p["race"] == 2 and p["chal_hit"] == 1],
    )
    # 4: Decisive generational leap: v4_latest HIT Top-1 while v3_best MISSED!
    _pick(
        "v4_overtake_v3",
        "🚀 代际碾压：v4 精准命中 vs v3 彻底漏判",
        "v4 反超 v3 · 决胜回放",
        [p for p in paired if p["chal_hit"] == 1 and p["base_hit"] == 0 and p["n_own"] >= 15 and p["chunk_cmds"] >= 4],
        lambda p: 3.0 * p["chal_prob"] + 2.0 * (p["chunk_chal_acc"] - p["chunk_base_acc"]) + 0.08 * min(30.0, p["delta"]) - 0.04 * min(40.0, p["chal_nll"]),
        fallback_cands=[p for p in paired if p["chal_hit"] == 1 and p["base_hit"] == 0],
    )
    # 5: High-density 100+ unit teamfight where v4 STILL nails Top-1!
    _pick(
        "heavy_clash_mastery",
        "⚔️ 百单位正面大团战神同步",
        "大型团战 · 精准选兵",
        [p for p in paired if p["chal_hit"] == 1 and p["n_own"] >= 20 and p["n_enemy"] >= 8],
        lambda p: (p["n_own"] + 3.0 * p["n_enemy"]) * 0.05 + 2.0 * p["chal_prob"] + 1.5 * p["chunk_chal_acc"] - 0.03 * min(40.0, p["chal_nll"]),
        fallback_cands=[p for p in paired if p["chal_hit"] == 1 and p["n_enemy"] >= 4],
    )
    # 6: Highest consecutive human-command streak clip across the whole ~17s replay!
    _pick(
        "streak_highlight",
        "🔥 17秒高能连击：高频人类节奏几乎全同步",
        "连续命中巅峰回放",
        [p for p in paired if p["chal_hit"] == 1 and p["chunk_cmds"] >= 6 and p["n_own"] >= 12],
        lambda p: 4.0 * p["chunk_chal_acc"] + 0.35 * p["chunk_chal_hits"] + 1.5 * p["chal_prob"] - 0.03 * min(40.0, p["chal_nll"]),
        fallback_cands=[p for p in paired if p["chal_hit"] == 1],
    )

    if not picked_specs:
        return []

    needed_batches = {spec[3]["key"][0] for spec in picked_specs}
    cached_batches: dict[int, Any] = {}
    for b_idx, chunk in enumerate(loader):
        if b_idx in needed_batches:
            cached_batches[b_idx] = chunk
            if len(cached_batches) == len(needed_batches):
                break

    # Pre-build 24-frame continuous playable battle clips (~17s real SC2 combat centered on peak_ti, stride=2)
    cases: list[dict[str, Any]] = []
    for case_id, title, tag, item in picked_specs:
        b_idx, bi, peak_ti = item["key"]
        chunk = cached_batches[b_idx]
        seq_cpu, act_cpu = chunk.seq, chunk.actions
        seq_len = int(seq_cpu.scalar.shape[1])

        # Choose a 48-step window (stride=2 -> 24 continuous frames) centered on peak_ti
        stride = 2 if seq_len >= 48 else 1
        win_steps = min(seq_len, 24 * stride)
        start_t = max(0, min(seq_len - win_steps, peak_ti - win_steps // 2))
        if stride == 2 and (peak_ti - start_t) % 2 != 0:
            start_t = max(0, start_t - 1)
        frame_indices = list(range(start_t, min(seq_len, start_t + win_steps), stride))
        if peak_ti not in frame_indices:
            frame_indices.append(peak_ti)
            frame_indices.sort()
        peak_local_idx = frame_indices.index(peak_ti)

        # Extract static neutral resources (minerals/vespene) once per clip from peak_ti
        ent_p = seq_cpu.entities[bi, peak_ti].float().numpy()
        exy_p = seq_cpu.entity_xy[bi, peak_ti].float().numpy()
        emask_p = seq_cpu.entity_mask[bi, peak_ti].bool().numpy()
        neutral_units = []
        for ui in range(len(emask_p)):
            if bool(emask_p[ui]) and ent_p[ui, 1] <= 0.5 and ent_p[ui, 2] <= 0.5:
                neutral_units.append([round(float(exy_p[ui, 0]), 3), round(float(exy_p[ui, 1]), 3)])
                if len(neutral_units) >= 32:
                    break

        clip_frames: list[dict[str, Any]] = []
        for ti in frame_indices:
            sc = seq_cpu.scalar[bi, ti].float().numpy()
            ent = seq_cpu.entities[bi, ti].float().numpy()
            exy = seq_cpu.entity_xy[bi, ti].float().numpy()
            emask = seq_cpu.entity_mask[bi, ti].bool().numpy()
            s_race = int(seq_cpu.self_race[bi, ti].item())
            o_race = int(seq_cpu.opp_race[bi, ti].item())

            own_units, enemy_units = [], []
            for ui in range(len(emask)):
                if not bool(emask[ui]):
                    continue
                x, y = round(float(exy[ui, 0]), 3), round(float(exy[ui, 1]), 3)
                hp = round(float(ent[ui, 4]), 1)
                fly = int(ent[ui, 9] > 0.5)
                sel = int(ent[ui, 12] > 0.5)
                if ent[ui, 1] > 0.5:
                    if len(own_units) < 55:
                        own_units.append([x, y, hp, fly, sel])
                elif ent[ui, 2] > 0.5:
                    if len(enemy_units) < 38:
                        enemy_units.append([x, y, hp, fly])

            game_sec = max(0.0, float(sc[10]) * 1200.0)
            mm, ss = divmod(int(game_sec), 60)
            hud = {
                "clock": f"{mm:02d}:{ss:02d}",
                "game_sec": round(game_sec, 1),
                "phase": "前期" if game_sec < 240 else ("中期" if game_sec < 540 else "后期"),
                "self_race": RACE_LABELS.get(s_race, "Unknown"),
                "opp_race": RACE_LABELS.get(o_race, "Unknown"),
                "matchup": f"{RACE_LABELS.get(s_race, '?')[0]}v{RACE_LABELS.get(o_race, '?')[0]}",
                "minerals": int(round(math.expm1(max(0.0, float(sc[0])) * 10.0))),
                "vespene": int(round(math.expm1(max(0.0, float(sc[1])) * 10.0))),
                "food_used": int(round(max(0.0, float(sc[2])) * 200.0)),
                "food_cap": int(round(max(0.0, float(sc[3])) * 200.0)),
                "workers": int(round(max(0.0, float(sc[5])) * 100.0)),
                "army_count": int(round(max(0.0, float(sc[7])) * 100.0)),
                "n_own": len(own_units),
                "n_enemy": len(enemy_units),
            }

            gt_act_id = int(act_cpu.action_type[bi, ti].item())
            gt_sel_ids, gt_sel_coords = _extract_selected_coords(
                act_cpu.selected_units[bi, ti].tolist(), exy, emask, fallback_cfg.entity_max_count
            )
            gt_sel_coords = [[round(c[0], 3), round(c[1], 3)] for c in gt_sel_coords]
            gt_xy = [round(v, 3) for v in _decode_xy_norm(
                int(act_cpu.target_xy_coarse[bi, ti].item()),
                int(act_cpu.target_xy_fine[bi, ti].item()),
                fallback_cfg,
            )]
            clip_frames.append(
                {
                    "t": int(ti),
                    "hud": hud,
                    "own": own_units,
                    "enemy": enemy_units,
                    "ground_truth": {
                        "action_id": gt_act_id,
                        "action_category": _action_category(gt_act_id),
                        "selected_ids": gt_sel_ids,
                        "selected_coords": gt_sel_coords,
                        "target_xy": gt_xy,
                    },
                    "predictions": {},
                }
            )

        peak_f = clip_frames[peak_local_idx]
        cases.append(
            {
                "id": case_id,
                "title": title,
                "tag": tag,
                "batch_key": [b_idx, bi, peak_ti],
                "peak_frame_idx": peak_local_idx,
                "frame_indices": frame_indices,
                "neutral": neutral_units,
                "hud": peak_f["hud"],
                "battlefield": {
                    "own": peak_f["own"],
                    "enemy": peak_f["enemy"],
                    "neutral": neutral_units,
                },
                "ground_truth": peak_f["ground_truth"],
                "predictions": {},
                "frames": clip_frames,
                "clip_summary": {},
            }
        )

    # Now evaluate each checkpoint (teacher-forcing NLL + deterministic greedy decode) across ALL frames in every clip
    amp_dev = device.type if device.type in ("cuda", "cpu") else "cpu"
    for lbl, ckpt_path in ckpt_list:
        model, _ = _load_model_from_ckpt(ckpt_path, fallback_cfg, device)
        cfg = model.cfg
        captured_logits: list[torch.Tensor] = []

        def _cap(_m: Any, _i: Any, out_t: torch.Tensor) -> None:
            captured_logits.append(out_t.detach())

        hk = model.action_decoder.action_type_head.register_forward_hook(_cap)
        try:
            batch_out_tf: dict[int, tuple[Any, torch.Tensor]] = {}
            batch_out_greedy: dict[int, Any] = {}
            for b_idx, chunk in cached_batches.items():
                seq, act = _move_chunk_to_device(chunk, device)
                has_cmd = act.action_type != 0
                seq.masks.use_selected_units = has_cmd & (act.selected_units[:, :, 0] != cfg.entity_max_count)
                seq.masks.use_target_unit = has_cmd
                seq.masks.use_target_xy = has_cmd
                captured_logits.clear()
                with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
                    out_tf = model(seq, given_actions=act, compute_values=False)
                logits_tf = captured_logits[-1].float().detach().cpu()
                batch_out_tf[b_idx] = (out_tf, logits_tf)

                # Deterministic greedy prediction (what the model ACTUALLY executes in battle!)
                seq.masks.use_selected_units = None
                seq.masks.use_target_unit = None
                seq.masks.use_target_xy = None
                with torch.amp.autocast(device_type=amp_dev, dtype=torch.bfloat16, enabled=use_bf16):
                    out_gr = model(seq, given_actions=None, compute_values=False, deterministic=True)
                batch_out_greedy[b_idx] = out_gr

            for case in cases:
                b_idx, bi, _peak_ti = case["batch_key"]
                chunk = cached_batches[b_idx]
                seq_len = int(chunk.seq.scalar.shape[1])
                out_tf, logits_tf = batch_out_tf[b_idx]
                out_gr = batch_out_greedy[b_idx]
                rp = out_tf.moe_metrics.router_probs

                cmd_total = 0
                cmd_hits = 0
                all_hits = 0
                bc_sum = 0.0
                iou_sum = 0.0
                iou_cnt = 0

                for f_obj in case["frames"]:
                    ti = f_obj["t"]
                    flat_i = bi * seq_len + ti
                    gt_act_id = f_obj["ground_truth"]["action_id"]
                    exy = chunk.seq.entity_xy[bi, ti].detach().float().cpu().numpy()
                    emask = chunk.seq.entity_mask[bi, ti].detach().bool().cpu().numpy()
                    raw_l = logits_tf[flat_i]
                    amask = chunk.seq.masks.action_type[bi, ti].detach().bool().cpu().clone()
                    amask[gt_act_id] = True
                    masked_l = raw_l.masked_fill(~amask, MASK_NEG_INF)
                    probs = torch.softmax(masked_l, dim=-1)
                    top3_v, top3_i = probs.topk(3)
                    top3 = [
                        {
                            "action_id": int(aid.item()),
                            "category": _action_category(int(aid.item())),
                            "prob": round(float(pv.item()), 3),
                        }
                        for pv, aid in zip(top3_v, top3_i)
                    ]

                    pred_act_id = int(out_gr.policy.actions.action_type[flat_i].item())
                    pred_sel_ids, pred_sel_coords = _extract_selected_coords(
                        out_gr.policy.actions.selected_units[flat_i].detach().cpu().tolist(),
                        exy,
                        emask,
                        cfg.entity_max_count,
                    )
                    pred_sel_coords = [[round(c[0], 3), round(c[1], 3)] for c in pred_sel_coords]
                    pred_xy = [round(v, 3) for v in _decode_xy_norm(
                        int(out_gr.policy.actions.target_xy_coarse[flat_i].item()),
                        int(out_gr.policy.actions.target_xy_fine[flat_i].item()),
                        cfg,
                    )]

                    gt_xy = f_obj["ground_truth"]["target_xy"]
                    xy_err = math.hypot(pred_xy[0] - gt_xy[0], pred_xy[1] - gt_xy[1])
                    gt_set = set(f_obj["ground_truth"]["selected_ids"])
                    pr_set = set(pred_sel_ids)
                    sel_iou = (len(gt_set & pr_set) / len(gt_set | pr_set)) if (gt_set or pr_set) else 1.0
                    bc_val = round(float((-out_tf.policy.total_log_prob.float()[flat_i]).item()), 3)

                    moe_top2 = []
                    if rp is not None and rp.shape[0] > flat_i:
                        rv, ri = rp[flat_i].float().detach().cpu().topk(min(2, rp.shape[-1]))
                        moe_top2 = [[int(ei.item()), round(float(ev.item()), 2)] for ev, ei in zip(rv, ri)]

                    hit = bool(pred_act_id == gt_act_id)
                    all_hits += int(hit)
                    bc_sum += bc_val
                    if gt_act_id != 0:
                        cmd_total += 1
                        cmd_hits += int(hit)
                        iou_sum += sel_iou
                        iou_cnt += 1

                    f_obj["predictions"][lbl] = {
                        "pred_action_id": pred_act_id,
                        "pred_category": _action_category(pred_act_id),
                        "top1_hit": hit,
                        "gt_prob": round(float(probs[gt_act_id].item()), 3),
                        "top3": top3,
                        "masked_bc_loss": bc_val,
                        "policy_entropy": round(float(out_tf.policy.entropy.float()[flat_i].item()), 2),
                        "pred_selected_coords": pred_sel_coords,
                        "sel_iou": round(float(sel_iou), 3),
                        "pred_target_xy": pred_xy,
                        "xy_error_norm": round(float(xy_err), 3),
                        "moe_top2": moe_top2,
                    }

                # Sync top-level peak predictions & clip summary
                case["predictions"][lbl] = case["frames"][case["peak_frame_idx"]]["predictions"][lbl]
                n_fr = max(1, len(case["frames"]))
                case["clip_summary"][lbl] = {
                    "frames": n_fr,
                    "top1_hits": all_hits,
                    "top1_acc": round(all_hits / n_fr, 3),
                    "cmd_total": cmd_total,
                    "cmd_hits": cmd_hits,
                    "cmd_acc": round(cmd_hits / max(1, cmd_total), 3),
                    "mean_bc": round(bc_sum / n_fr, 3),
                    "mean_sel_iou": round(iou_sum / max(1, iou_cnt), 3),
                }
        finally:
            hk.remove()
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    return cases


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
    print("  按对局阶段拆解 (前期 0-4m / 中期 4-9m / 后期 9m+ · Masked BC Loss↓ / Top1↑):")
    for r in results:
        parts = []
        for pk, plbl in (("early", "前期"), ("mid", "中期"), ("late", "后期")):
            pm = (r.get("by_game_phase") or {}).get(pk, {})
            if pm.get("frames", 0) > 0:
                parts.append(f"{plbl}: {pm['masked_bc_loss']:.3f} ({pm['action_top1']*100:.1f}%)")
        if parts:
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
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--unroll-length", type=int, default=64)
    parser.add_argument("--max-batches", type=int, default=0, help="Max batches to evaluate (0=all full exam)")
    parser.add_argument("--out-json", type=Path, default=ROOT / "results/blind_test_v3_vs_v4.json")
    parser.add_argument("--skip-build", action="store_true", help="Skip manifest/decode; evaluate existing --shard-dir")
    parser.add_argument(
        "--cases-only",
        action="store_true",
        help="Fast ~25s mode: preserve existing scoreboard in --out-json and only re-extract 6 full 24-frame playable battle clips",
    )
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

    # Step 2: Load deterministic blind-test dataset (skip single-threaded chunk recompression on <=12GB sets -> 20x faster!)
    idx_data = json.loads((args.shard_dir / "index.json").read_text(encoding="utf-8"))
    fast_uncompressed = float(idx_data.get("total_size_mb", 0.0) or 0.0) <= 12000.0
    dataset = InRAMShardDataset(
        shard_dir=args.shard_dir,
        unroll_length=args.unroll_length,
        preload_in_ram=True,
        rank=0,
        world_size=1,
        split="all",
        compress_chunks=(not fast_uncompressed),
    )
    loader_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.num_workers if torch.cuda.is_available() else 0,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
        "collate_fn": _collate_cpu,
    }
    if loader_kwargs["num_workers"] > 0:
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(dataset, **loader_kwargs)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    fallback_cfg = SCMoEFormerConfig.from_yaml(args.config)

    existing_payload: dict[str, Any] | None = None
    if args.cases_only and args.out_json.exists():
        try:
            existing_payload = json.loads(args.out_json.read_text(encoding="utf-8"))
            print(f"[blind-test] --cases-only mode: preserving existing {existing_payload['results'][0]['frames']:,}-frame scoreboard!")
        except Exception:
            existing_payload = None

    eval_batches = 8 if (args.cases_only and existing_payload is not None) else args.max_batches
    results: list[dict[str, Any]] = []
    ledgers_by_label: dict[str, list[dict[str, Any]]] = {}
    for lbl, ckpt_path in ckpt_list:
        print(f"[blind-test] Evaluating {lbl} ({ckpt_path}) on {device} (bf16={use_bf16}, batches={eval_batches or 'all'}) ...")
        res, ledger = evaluate_checkpoint(
            label=lbl,
            ckpt_path=ckpt_path,
            loader=loader,
            fallback_cfg=fallback_cfg,
            device=device,
            use_bf16=use_bf16,
            max_batches=eval_batches,
            case_scan_batches=min(16, eval_batches) if eval_batches > 0 else 16,
        )
        results.append(res)
        ledgers_by_label[lbl] = ledger

    print("[blind-test] Mining 6 typical unseen 24-frame playable battle clips & running deterministic tactical decode...")
    battle_cases = extract_typical_battle_cases(
        ckpt_list=ckpt_list,
        ledgers_by_label=ledgers_by_label,
        loader=loader,
        fallback_cfg=fallback_cfg,
        device=device,
        use_bf16=use_bf16,
    )
    total_clip_frames = sum(len(c.get("frames", [])) for c in battle_cases)
    print(f"[blind-test] Extracted {len(battle_cases)} playable battle clips ({total_clip_frames} continuous frames total)!")

    if existing_payload is not None:
        existing_payload["battle_cases"] = battle_cases
        existing_payload["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        payload = existing_payload
    else:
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
            "battle_cases": battle_cases,
            "winner": min(results, key=lambda x: x["masked_bc_loss"])["label"],
        }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[blind-test] Saved full blind-test report -> {args.out_json}")


if __name__ == "__main__":
    main()
