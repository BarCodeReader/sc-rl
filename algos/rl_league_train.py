"""Phase 2: All-Race Real Self-Play & PFSP League RL Trainer (V-trace + UPGO + TD(lambda) + KL-to-SL + MoE).

AlphaStar-aligned Dual-Checkpoint & Multi-GPU Self-Play Architecture:
  - Actor Warmstart (`--sl-checkpoint`): Best SL champion (e.g. v4_latest @ 30k, 71.26% Non-NOOP Top-1)
  - Frozen KL-to-SL Anchor (`--sl-anchor-checkpoint`): Best-calibrated SL checkpoint (e.g. v4_best @ 9.75k)
  - GPU 0: Live Main Policy (Actor + Asymmetric Privileged Critic) + Frozen SL Anchor + Learner
  - GPU 1 (auto-used when >=2 GPUs): Dedicated PFSP Opponent Policy Bank (batched BF16 inference)
  - 188-Core CPU Pool: Mixed TRUE 1v1 Headless SC2 Self-Play workers + Objective SC2 Built-in AI anchors
  - Full 6-head autoregressive action execution, per-env KV-Cache reset, live 2D replay + .SC2Replay export,
    PFSP League topology export (`results/league_graph.json`), and Lark real-time telemetry!
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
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
from common.models.blocks import TemporalKVCache
from common.telemetry import TrainingTelemetry, compute_moe_health
from envs.protocol import Race, RawObservation, collate_observations
from envs.sc2_worker_pool import SC2WorkerPool, WorkerConfig

RACE_NAMES = {0: "zerg", 1: "terran", 2: "protoss"}
RACE_CAPS = {0: "Zerg", 1: "Terran", 2: "Protoss"}
AI_TIER_NAMES = {
    1: "VeryEasy",
    2: "Easy",
    3: "Medium",
    4: "MediumHard",
    5: "Hard",
    6: "Harder",
    7: "VeryHard",
    8: "CheatVision",
}


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class AILadderTracker:
    """Tracks objective SC2 Built-in AI clearance ladder and auto-promotes difficulty at >=75% WR."""

    def __init__(self, start_tier: int, out_path: Path, promote_window: int = 20, promote_wr: float = 0.75) -> None:
        self.current_tier = max(1, min(8, int(start_tier)))
        self.out_path = out_path
        self.promote_window = promote_window
        self.promote_wr = promote_wr
        self.tiers: dict[str, dict[str, Any]] = {
            str(t): {
                "tier": t,
                "name": AI_TIER_NAMES[t],
                "games": 0,
                "wins": 0,
                "cleared": t < self.current_tier,
                "cleared_at_update": 0 if t < self.current_tier else None,
            }
            for t in range(1, 9)
        }
        self.recent_results: collections.deque[int] = collections.deque(maxlen=promote_window)
        self.save()

    def record_bot_game(self, won: bool, update: int) -> int | None:
        """Records one Built-in AI match. Returns new_tier if promoted, else None."""
        tk = str(self.current_tier)
        self.tiers[tk]["games"] += 1
        if won:
            self.tiers[tk]["wins"] += 1
        self.recent_results.append(1 if won else 0)

        promoted_to: int | None = None
        if len(self.recent_results) >= self.promote_window:
            wr = sum(self.recent_results) / float(len(self.recent_results))
            if wr >= self.promote_wr and not self.tiers[tk]["cleared"]:
                self.tiers[tk]["cleared"] = True
                self.tiers[tk]["cleared_at_update"] = int(update)
                if self.current_tier < 8:
                    self.current_tier += 1
                    self.recent_results.clear()
                    promoted_to = self.current_tier
        self.save()
        return promoted_to

    def to_dict(self) -> dict[str, Any]:
        rolling_wr = (sum(self.recent_results) / float(len(self.recent_results))) if self.recent_results else None
        return {
            "current_tier": self.current_tier,
            "current_tier_name": AI_TIER_NAMES.get(self.current_tier, f"Tier{self.current_tier}"),
            "rolling_window": len(self.recent_results),
            "rolling_wr": round(rolling_wr, 3) if rolling_wr is not None else None,
            "promote_threshold": self.promote_wr,
            "tiers": [self.tiers[str(t)] for t in range(1, 9)],
        }

    def save(self) -> None:
        _write_json_atomic(self.out_path, self.to_dict())


class HighlightCurator:
    """Auto-curates playable 2D replays (`results/replays_2d/`) & native `.SC2Replay`s (`results/sc2_replays/`)."""

    def __init__(self, run_id: str, results_dir: Path, max_2d: int = 24, max_sc2: int = 32) -> None:
        self.run_id = run_id
        self.dir_2d = results_dir / "replays_2d"
        self.dir_sc2 = results_dir / "sc2_replays" / run_id
        self.max_2d = max_2d
        self.max_sc2 = max_sc2
        self.seen_first_sl_win = False
        self.last_milestone_bucket = -1
        self.best_clash_value = 3500.0
        self.entries_2d: list[dict[str, Any]] = []
        self.entries_sc2: list[dict[str, Any]] = []
        self._load_existing()

    def _load_existing(self) -> None:
        idx_2d = self.dir_2d / "index.json"
        if idx_2d.exists():
            try:
                self.entries_2d = json.loads(idx_2d.read_text(encoding="utf-8")).get("replays", [])
            except Exception:
                pass
        cat_sc2 = self.dir_sc2 / "replay_catalog.json"
        if cat_sc2.exists():
            try:
                self.entries_sc2 = json.loads(cat_sc2.read_text(encoding="utf-8")).get("replays", [])
            except Exception:
                pass

    def classify_highlight(
        self,
        update: int,
        ep_stats: dict[str, Any],
        opp_id: str,
        promoted_tier: int | None,
    ) -> str:
        if promoted_tier is not None:
            return f"ai_tier_clear_d{promoted_tier - 1}"
        if ep_stats.get("won") and opp_id in ("sl_champion", "sl_anchor") and not self.seen_first_sl_win:
            self.seen_first_sl_win = True
            return "first_win_vs_sl"
        if ep_stats.get("is_comeback"):
            return "epic_comeback"
        clash = float(ep_stats.get("total_clash_value", 0.0))
        if clash >= self.best_clash_value * 1.15 and clash >= 4000.0:
            self.best_clash_value = clash
            return "heavy_clash"
        bucket = update // 500
        if bucket > self.last_milestone_bucket:
            self.last_milestone_bucket = bucket
            return f"milestone_u{update:05d}"
        return ""

    def maybe_save(
        self,
        tag: str,
        update: int,
        game_idx: int,
        self_race: int,
        opp_race: int,
        opp_id: str,
        map_name: str,
        main_elo: float,
        ep_stats: dict[str, Any],
        frames_2d: list[dict[str, Any]] | None,
        sc2_replay_bytes: bytes | None,
    ) -> tuple[str, str]:
        if not tag:
            return "", ""
        r1 = RACE_CAPS.get(self_race, "Zerg")
        r2 = RACE_CAPS.get(opp_race, "Terran")
        matchup = f"{r1[0]}v{r2[0]}"
        outcome = str(ep_stats.get("outcome", "done"))
        saved_2d, saved_sc2 = "", ""

        if frames_2d and len(self.entries_2d) < self.max_2d:
            self.dir_2d.mkdir(parents=True, exist_ok=True)
            fname = f"{self.run_id}_{tag}_g{game_idx:04d}_{matchup}_{outcome}.json"
            payload = {
                "id": f"{tag}_g{game_idx:04d}",
                "run_id": self.run_id,
                "tag": tag,
                "update": update,
                "game_idx": game_idx,
                "matchup": matchup,
                "p1_race": r1,
                "p2_race": r2,
                "p1_label": f"Main @ u{update} (Elo {main_elo:.0f})",
                "p2_label": opp_id,
                "map": map_name,
                "outcome": outcome,
                "won": bool(ep_stats.get("won")),
                "duration_sec": ep_stats.get("duration_sec", 0.0),
                "killed_value": ep_stats.get("killed_value", 0.0),
                "min_win_prob": ep_stats.get("min_win_prob", 0.5),
                "is_comeback": bool(ep_stats.get("is_comeback")),
                "frames": frames_2d,
            }
            dst = self.dir_2d / fname
            dst.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
            saved_2d = fname
            self.entries_2d.append({k: v for k, v in payload.items() if k != "frames"} | {"file": fname, "num_frames": len(frames_2d)})
            _write_json_atomic(self.dir_2d / "index.json", {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "replays": self.entries_2d})

        if sc2_replay_bytes and len(self.entries_sc2) < self.max_sc2:
            self.dir_sc2.mkdir(parents=True, exist_ok=True)
            rname = f"{tag}_u{update:06d}_g{game_idx:04d}_{matchup}_{outcome}.SC2Replay"
            (self.dir_sc2 / rname).write_bytes(sc2_replay_bytes)
            saved_sc2 = rname
            self.entries_sc2.append(
                {
                    "file": rname,
                    "tag": tag,
                    "update": update,
                    "game_idx": game_idx,
                    "matchup": matchup,
                    "p1_race": r1,
                    "p2_race": r2,
                    "opponent_id": opp_id,
                    "map": map_name,
                    "outcome": outcome,
                    "won": bool(ep_stats.get("won")),
                    "main_elo": round(main_elo, 1),
                    "duration_sec": ep_stats.get("duration_sec", 0.0),
                    "killed_value": ep_stats.get("killed_value", 0.0),
                    "total_clash_value": ep_stats.get("total_clash_value", 0.0),
                    "min_win_prob": ep_stats.get("min_win_prob", 0.5),
                    "is_comeback": bool(ep_stats.get("is_comeback")),
                }
            )
            _write_json_atomic(
                self.dir_sc2 / "replay_catalog.json",
                {"run_id": self.run_id, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "replays": self.entries_sc2},
            )
        return saved_2d, saved_sc2


def _clean_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    """Strips torch.compile `_orig_mod.` prefix if present."""
    if any(k.startswith("_orig_mod.") for k in state.keys()):
        return {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    return state


def _load_sl_checkpoint(ckpt_path: Path, fallback_cfg: SCMoEFormerConfig, device: torch.device) -> tuple[SCMoEFormer, SCMoEFormerConfig, dict[str, Any]]:
    """Loads an SL or RL checkpoint with dropout=0.0 forced for low-variance RL importance ratios."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("config")
    if isinstance(cfg_dict, dict):
        valid_fields = set(SCMoEFormerConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in cfg_dict.items() if k in valid_fields}
        filtered["dropout"] = 0.0  # Critical for RL: avoid dropout variance in rho = pi / mu
        cfg = SCMoEFormerConfig(**filtered)
    else:
        cfg = copy.deepcopy(fallback_cfg)
        cfg.dropout = 0.0

    model = SCMoEFormer(cfg).to(device)
    model.load_state_dict(_clean_state_dict(ckpt["model"]), strict=True)
    return model, cfg, ckpt


def _action_sample_to_dicts(actions: ActionSample) -> list[dict[str, Any]]:
    """Converts a batched ActionSample (B, ...) into a list of B full 6-head action dicts for SC2 workers."""
    a_type = actions.action_type.detach().cpu().tolist()
    a_queued = actions.queued.detach().cpu().tolist()
    a_sel = actions.selected_units.detach().cpu().tolist()
    a_tgt_u = actions.target_unit.detach().cpu().tolist()
    a_xy_c = actions.target_xy_coarse.detach().cpu().tolist()
    a_xy_f = actions.target_xy_fine.detach().cpu().tolist()
    out: list[dict[str, Any]] = []
    for i in range(len(a_type)):
        out.append(
            {
                "action_type": int(a_type[i]),
                "queued": int(a_queued[i]),
                "selected_units": [int(x) for x in a_sel[i]],
                "target_unit": int(a_tgt_u[i]),
                "target_xy_coarse": int(a_xy_c[i]),
                "target_xy_fine": int(a_xy_f[i]),
            }
        )
    return out


class OpponentPolicyBank:
    """Manages frozen PFSP opponent policies on a dedicated inference GPU (GPU 1 when available)."""

    def __init__(
        self,
        cfg: SCMoEFormerConfig,
        device: torch.device,
        use_bf16: bool,
        max_cached_models: int = 8,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.use_bf16 = use_bf16
        self.max_cached_models = max(2, int(max_cached_models))
        self.models: collections.OrderedDict[str, SCMoEFormer] = collections.OrderedDict()
        self.ckpt_paths: dict[str, Path] = {}
        self.pinned_keys: set[str] = set()

    def register_model(self, key: str, model: SCMoEFormer, pinned: bool = False) -> None:
        m = copy.deepcopy(model).to(self.device).eval()
        for p in m.parameters():
            p.requires_grad = False
        self.models[key] = m
        self.models.move_to_end(key)
        if pinned:
            self.pinned_keys.add(key)
        self._evict_if_needed()

    def register_checkpoint(self, key: str, ckpt_path: Path, pinned: bool = False) -> None:
        self.ckpt_paths[key] = ckpt_path
        if pinned:
            self.pinned_keys.add(key)
        if len(self.models) < self.max_cached_models or pinned:
            self.get_model(key)

    def sync_self_latest(self, main_model: SCMoEFormer) -> None:
        """Refreshes the `self_latest` opponent mirror with current Main weights."""
        if "self_latest" not in self.models:
            self.register_model("self_latest", main_model, pinned=True)
        else:
            with torch.no_grad():
                dst_sd = self.models["self_latest"].state_dict()
                src_sd = main_model.state_dict()
                for k in dst_sd.keys():
                    dst_sd[k].copy_(src_sd[k].to(self.device))
            self.models["self_latest"].eval()

    def get_model(self, key: str) -> SCMoEFormer:
        if key in self.models:
            self.models.move_to_end(key)
            return self.models[key]
        if key in self.ckpt_paths and self.ckpt_paths[key].exists():
            m, _, _ = _load_sl_checkpoint(self.ckpt_paths[key], self.cfg, self.device)
            m.eval()
            for p in m.parameters():
                p.requires_grad = False
            self.models[key] = m
            self.models.move_to_end(key)
            self._evict_if_needed()
            return m
        # Fallback to self_latest
        return self.models["self_latest"]

    def _evict_if_needed(self) -> None:
        while len(self.models) > self.max_cached_models:
            evicted = False
            for k in list(self.models.keys()):
                if k not in self.pinned_keys:
                    del self.models[k]
                    evicted = True
                    break
            if not evicted:
                break

    @torch.no_grad()
    def act_for_selfplay_envs(
        self,
        obs2_list: list[RawObservation | None],
        env_opp_keys: list[str],
        opp_caches: list[TemporalKVCache | None],
    ) -> tuple[list[dict[str, Any] | None], list[TemporalKVCache | None]]:
        """Runs batched BF16 opponent inference grouped by opponent policy key."""
        n = len(obs2_list)
        actions_out: list[dict[str, Any] | None] = [None] * n
        next_caches: list[TemporalKVCache | None] = list(opp_caches)

        # Group active self-play envs by opponent model key
        groups: dict[str, list[int]] = collections.defaultdict(list)
        for i in range(n):
            if obs2_list[i] is not None:
                groups[env_opp_keys[i]].append(i)

        for key, env_indices in groups.items():
            opp_model = self.get_model(key)
            sub_obs = [obs2_list[i] for i in env_indices]
            step_in = collate_observations(sub_obs, device=self.device)  # type: ignore[arg-type]

            # Assemble per-env KV caches if all in group share same cached length; else run clean single-step/per-env
            sub_caches = [opp_caches[i] for i in env_indices]
            can_batch_cache = (
                all(c is not None for c in sub_caches)
                and len({c.keys[0].shape[2] for c in sub_caches if c is not None}) == 1
            )
            if can_batch_cache:
                n_layers = len(sub_caches[0].keys)  # type: ignore[union-attr]
                merged_cache: TemporalKVCache | None = TemporalKVCache(
                    keys=[torch.cat([c.keys[l] for c in sub_caches], dim=0) for l in range(n_layers)],  # type: ignore[union-attr]
                    values=[torch.cat([c.values[l] for c in sub_caches], dim=0) for l in range(n_layers)],  # type: ignore[union-attr]
                    step_count=sub_caches[0].step_count,  # type: ignore[union-attr]
                )
            elif all(c is None for c in sub_caches):
                merged_cache = None
            else:
                # Pad shorter caches on the left with zeros so batching stays 100% vectorized!
                max_len = max((c.keys[0].shape[2] for c in sub_caches if c is not None), default=0)
                if max_len == 0:
                    merged_cache = None
                else:
                    ref_c = next(c for c in sub_caches if c is not None)
                    n_layers = len(ref_c.keys)
                    n_heads = ref_c.keys[0].shape[1]
                    hdim = ref_c.keys[0].shape[3]
                    dt = ref_c.keys[0].dtype
                    ks_all, vs_all = [], []
                    for l in range(n_layers):
                        kl_list, vl_list = [], []
                        for c in sub_caches:
                            if c is None:
                                kl_list.append(torch.zeros((1, n_heads, max_len, hdim), device=self.device, dtype=dt))
                                vl_list.append(torch.zeros((1, n_heads, max_len, hdim), device=self.device, dtype=dt))
                            else:
                                clen = c.keys[l].shape[2]
                                if clen < max_len:
                                    pad = torch.zeros((1, n_heads, max_len - clen, hdim), device=self.device, dtype=dt)
                                    kl_list.append(torch.cat([pad, c.keys[l]], dim=2))
                                    vl_list.append(torch.cat([pad, c.values[l]], dim=2))
                                else:
                                    kl_list.append(c.keys[l])
                                    vl_list.append(c.values[l])
                        ks_all.append(torch.cat(kl_list, dim=0))
                        vs_all.append(torch.cat(vl_list, dim=0))
                    merged_cache = TemporalKVCache(keys=ks_all, values=vs_all, step_count=ref_c.step_count)

            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                res = opp_model.act(step_in, kv_cache=merged_cache)
            act_dicts = _action_sample_to_dicts(res.policy.actions)
            nc = res.kv_cache.detach_() if res.kv_cache is not None else None
            for local_i, global_i in enumerate(env_indices):
                actions_out[global_i] = act_dicts[local_i]
                if nc is not None:
                    next_caches[global_i] = TemporalKVCache(
                        keys=[k[local_i : local_i + 1].contiguous() for k in nc.keys],
                        values=[v[local_i : local_i + 1].contiguous() for v in nc.values],
                        step_count=nc.step_count,
                    )

        return actions_out, next_caches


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
                "kind": "anchor"
                if ("anchor" in opp.opponent_id or opp.opponent_id.startswith("sl_"))
                else ("external" if opp.kind == "external_bot" else ("exploiter" if opp.kind == "exploiter" else "main")),
                "race": RACE_NAMES.get(opp.race, "All").capitalize() if opp.race in RACE_NAMES else "All",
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


def _step_input_to_device(step_cpu: Any, device: torch.device) -> Any:
    """Fast non-blocking host->GPU transfer casting fp16 IPC buffers to fp32 (autocast handles bf16)."""
    nb = device.type == "cuda"
    return type(step_cpu)(
        scalar=step_cpu.scalar.to(device=device, dtype=torch.float32, non_blocking=nb),
        spatial=step_cpu.spatial.to(device=device, dtype=torch.float32, non_blocking=nb),
        entities=step_cpu.entities.to(device=device, dtype=torch.float32, non_blocking=nb),
        entity_xy=step_cpu.entity_xy.to(device=device, dtype=torch.float32, non_blocking=nb),
        entity_mask=step_cpu.entity_mask.to(device=device, non_blocking=nb),
        self_race=step_cpu.self_race.to(device=device, non_blocking=nb),
        opp_race=step_cpu.opp_race.to(device=device, non_blocking=nb),
        masks=ActionMasks(
            action_type=step_cpu.masks.action_type.to(device=device, non_blocking=nb),
            selected_units=step_cpu.masks.selected_units.to(device=device, non_blocking=nb),
            target_unit=step_cpu.masks.target_unit.to(device=device, non_blocking=nb),
            target_xy_coarse=step_cpu.masks.target_xy_coarse.to(device=device, non_blocking=nb),
            use_selected_units=(
                step_cpu.masks.use_selected_units.to(device=device, non_blocking=nb)
                if step_cpu.masks.use_selected_units is not None
                else None
            ),
            use_target_unit=(
                step_cpu.masks.use_target_unit.to(device=device, non_blocking=nb)
                if step_cpu.masks.use_target_unit is not None
                else None
            ),
            use_target_xy=(
                step_cpu.masks.use_target_xy.to(device=device, non_blocking=nb)
                if step_cpu.masks.use_target_xy is not None
                else None
            ),
        ),
        privileged_state=(
            step_cpu.privileged_state.to(device=device, dtype=torch.float32, non_blocking=nb)
            if step_cpu.privileged_state is not None
            else None
        ),
    )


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
    nb = device.type == "cuda"

    masks = ActionMasks(
        action_type=torch.stack([s.masks.action_type for s in step_inputs], dim=1).to(device, non_blocking=nb),
        selected_units=torch.stack([s.masks.selected_units for s in step_inputs], dim=1).to(device, non_blocking=nb),
        target_unit=torch.stack([s.masks.target_unit for s in step_inputs], dim=1).to(device, non_blocking=nb),
        target_xy_coarse=torch.stack([s.masks.target_xy_coarse for s in step_inputs], dim=1).to(device, non_blocking=nb),
        use_selected_units=(
            torch.stack([s.masks.use_selected_units for s in step_inputs], dim=1).to(device, non_blocking=nb)
            if step_inputs[0].masks.use_selected_units is not None
            else None
        ),
        use_target_unit=(
            torch.stack([s.masks.use_target_unit for s in step_inputs], dim=1).to(device, non_blocking=nb)
            if step_inputs[0].masks.use_target_unit is not None
            else None
        ),
        use_target_xy=(
            torch.stack([s.masks.use_target_xy for s in step_inputs], dim=1).to(device, non_blocking=nb)
            if step_inputs[0].masks.use_target_xy is not None
            else None
        ),
    )
    seq = SequenceInput(
        scalar=torch.stack([s.scalar for s in step_inputs], dim=1).to(device=device, dtype=torch.float32, non_blocking=nb),
        spatial=torch.stack([s.spatial for s in step_inputs], dim=1).to(device=device, dtype=torch.float32, non_blocking=nb),
        entities=torch.stack([s.entities for s in step_inputs], dim=1).to(device=device, dtype=torch.float32, non_blocking=nb),
        entity_xy=torch.stack([s.entity_xy for s in step_inputs], dim=1).to(device=device, dtype=torch.float32, non_blocking=nb),
        entity_mask=torch.stack([s.entity_mask for s in step_inputs], dim=1).to(device, non_blocking=nb),
        self_race=torch.stack([s.self_race for s in step_inputs], dim=1).to(device, non_blocking=nb),
        opp_race=torch.stack([s.opp_race for s in step_inputs], dim=1).to(device, non_blocking=nb),
        masks=masks,
        privileged_state=(
            torch.stack([s.privileged_state for s in step_inputs], dim=1).to(device=device, dtype=torch.float32, non_blocking=nb)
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
    parser = argparse.ArgumentParser(description="Phase 2 All-Race Real Self-Play & PFSP League RL Trainer.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--arch", choices=["yaml", "base", "tiny"], default="yaml")
    parser.add_argument(
        "--sl-checkpoint",
        type=Path,
        default=None,
        help="Main Actor warmstart checkpoint (recommended: checkpoints/sl/sl_allrace_v4_12k_reg/latest.pt)",
    )
    parser.add_argument(
        "--sl-anchor-checkpoint",
        type=Path,
        default=None,
        help="Frozen KL-to-SL anchor checkpoint (recommended: checkpoints/sl/sl_allrace_v4_12k_reg/best.pt; defaults to --sl-checkpoint)",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Optional RL checkpoint to resume training from")
    parser.add_argument("--backend", choices=["pysc2", "mock"], default="pysc2")
    parser.add_argument("--match-mode", choices=["selfplay", "bot"], default="selfplay")
    parser.add_argument("--num-envs", type=int, default=48, help="Total parallel SC2 matches (48 SP + 16 Bot = 64 matches / 112 SC2 procs)")
    parser.add_argument("--bot-envs", type=int, default=12, help="Number of workers running vs SC2 Built-in AI as objective Elo anchors")
    parser.add_argument("--bot-difficulty", type=int, default=4, help="SC2 Built-in AI difficulty (1=VeryEasy..4=MediumHard..7=VeryHard)")
    parser.add_argument("--maps", type=str, default="Simple64,Catalyst,Acropolis,CyberForest", help="Comma-separated preferred 1v1 maps")
    parser.add_argument("--max-episode-steps", type=int, default=3600, help="Max agent steps per game (@ step_mul=8; 3600 ~= 21.4 min full match)")
    parser.add_argument("--shaping-coef", type=float, default=0.001, help="Tiny bounded damage shaping (capped +-0.15/game; 0=pure win/loss)")
    parser.add_argument("--unroll-length", type=int, default=64)
    parser.add_argument("--max-updates", type=int, default=20_000)
    parser.add_argument("--lr", type=float, default=2e-5, help="Actor/Backbone RL LR (AlphaStar fine-tuning scale)")
    parser.add_argument("--critic-lr", type=float, default=3e-4, help="Asymmetric Privileged Critic LR during warmup")
    parser.add_argument("--critic-warmup-updates", type=int, default=80, help="Train ONLY Critic for first N updates to protect pretrained SL backbone")
    parser.add_argument("--actor-lr-warmup", type=int, default=200, help="Linear LR warmup steps for Actor after Critic warmup")
    parser.add_argument("--router-lr-scale", type=float, default=0.1)
    parser.add_argument("--router-warmup-freeze", type=int, default=300, help="Freeze MoE router while Asymmetric Critic & Actor stabilize")
    parser.add_argument("--kl-coef", type=float, default=0.08)
    parser.add_argument("--upgo-coef", type=float, default=1.0)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.005)
    parser.add_argument("--selfplay-sync-interval", type=int, default=25, help="Refresh `self_latest` opponent mirror every N updates")
    parser.add_argument("--selfplay-latest-prob", type=float, default=0.35, help="Probability a self-play match plays latest Main vs PFSP history")
    parser.add_argument("--run-id", type=str, default="rl_selfplay_v1_from_v4")
    parser.add_argument("--mode", type=str, default="all-race-pfsp-selfplay")
    parser.add_argument("--strategy-tag", type=str, default="dual-ckpt-vtrace-upgo-kl-selfplay")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoints-dir", type=Path, default=None, help="Checkpoint dir (defaults to checkpoints/rl/<run_id>)")
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--snapshot-interval", type=int, default=250)
    parser.add_argument("--lark-interval-sec", type=float, default=300.0)
    args = parser.parse_args()
    if args.checkpoints_dir is None:
        args.checkpoints_dir = Path("checkpoints/rl") / args.run_id

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    opp_device = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else str(device))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    if args.arch == "tiny":
        fallback_cfg = SCMoEFormerConfig.tiny()
    elif args.arch == "base":
        fallback_cfg = SCMoEFormerConfig.base()
    else:
        fallback_cfg = SCMoEFormerConfig.from_yaml(args.config)
    fallback_cfg.dropout = 0.0

    # 1. Load Main Actor (+ optional resume)
    start_update = 0
    if args.resume is not None and args.resume.exists():
        model, cfg, r_ckpt = _load_sl_checkpoint(args.resume, fallback_cfg, device)
        start_update = int(r_ckpt.get("update", 0))
        print(f"[rl_selfplay] Resumed RL model from {args.resume} @ update {start_update}")
    elif args.sl_checkpoint is not None and args.sl_checkpoint.exists():
        model, cfg, sl_ckpt = _load_sl_checkpoint(args.sl_checkpoint, fallback_cfg, device)
        print(f"[rl_selfplay] Warmstarted Main Actor from SL champion: {args.sl_checkpoint} (step={sl_ckpt.get('step')})")
    else:
        cfg = fallback_cfg
        model = SCMoEFormer(cfg).to(device)
        print("[rl_selfplay] WARNING: No SL checkpoint provided; starting Main Actor from random init!")

    # 2. Load Frozen KL-to-SL Anchor (AlphaStar Dual-Checkpoint: best-calibrated v4_best when provided)
    anchor_path = args.sl_anchor_checkpoint or args.sl_checkpoint
    if anchor_path is not None and anchor_path.exists():
        sl_anchor, _, anc_ckpt = _load_sl_checkpoint(anchor_path, cfg, device)
        sl_anchor.eval()
        for p in sl_anchor.parameters():
            p.requires_grad = False
        print(f"[rl_selfplay] Frozen KL-to-SL Anchor loaded: {anchor_path} (step={anc_ckpt.get('step')})")
    else:
        sl_anchor = copy.deepcopy(model).eval()
        for p in sl_anchor.parameters():
            p.requires_grad = False

    def _configure_trainable_phase(cur_upd: int) -> torch.optim.Optimizer:
        """Sets requires_grad cleanly for Critic-only warmup vs Full Actor+Critic RL."""
        critic_only = cur_upd <= args.critic_warmup_updates
        for name, p in model.named_parameters():
            if critic_only:
                p.requires_grad = name.startswith("critic.")
            else:
                p.requires_grad = True
        if not critic_only and cur_upd <= args.router_warmup_freeze:
            model.freeze_moe_router(True)
        if critic_only:
            return torch.optim.AdamW([p for p in model.critic.parameters() if p.requires_grad], lr=args.critic_lr, weight_decay=0.01)
        return torch.optim.AdamW(
            model.get_param_groups(base_lr=args.lr, router_lr_scale=args.router_lr_scale, weight_decay=0.01)
        )

    # 3. Initial phase setup (Critic-only warmup protects pretrained v4_latest backbone from random Critic grads!)
    optimizer = _configure_trainable_phase(start_update + 1)
    if start_update < args.critic_warmup_updates:
        print(
            f"[rl_selfplay] Phase A: Critic-only warmup for updates {start_update + 1}..{args.critic_warmup_updates} "
            f"(critic_lr={args.critic_lr:.1e}, Actor+Backbone frozen to protect v4_latest!)",
            flush=True,
        )

    # 4. Initialize PFSP Matchmaker & Dedicated Opponent Policy Bank (GPU 1 when available)
    league = PFSPMatchmaker()
    opp_bank = OpponentPolicyBank(cfg=cfg, device=opp_device, use_bf16=use_bf16, max_cached_models=8)
    opp_bank.sync_self_latest(model)
    league.register(LeagueOpponent(opponent_id="self_latest", kind="self_snapshot", race=-1, elo=1500.0))

    if args.sl_checkpoint is not None and args.sl_checkpoint.exists():
        opp_bank.register_checkpoint("sl_champion", args.sl_checkpoint, pinned=True)
        league.register(LeagueOpponent(opponent_id="sl_champion", kind="self_snapshot", race=-1, checkpoint_path=str(args.sl_checkpoint), elo=1500.0))
    if args.sl_anchor_checkpoint is not None and args.sl_anchor_checkpoint.exists() and args.sl_anchor_checkpoint != args.sl_checkpoint:
        opp_bank.register_checkpoint("sl_anchor", args.sl_anchor_checkpoint, pinned=True)
        league.register(LeagueOpponent(opponent_id="sl_anchor", kind="self_snapshot", race=-1, checkpoint_path=str(args.sl_anchor_checkpoint), elo=1480.0))

    # Auto-register v3_best as historical benchmark opponent if present on disk
    v3_cand = ROOT / "checkpoints/sl/sl_allrace_v3_blizz316/best.pt"
    if v3_cand.exists() and v3_cand != args.sl_checkpoint and v3_cand != args.sl_anchor_checkpoint:
        opp_bank.register_checkpoint("sl_v3_best", v3_cand, pinned=False)
        league.register(LeagueOpponent(opponent_id="sl_v3_best", kind="self_snapshot", race=-1, checkpoint_path=str(v3_cand), elo=1420.0))

    if args.bot_envs > 0 or args.match_mode == "bot":
        league.register(LeagueOpponent(opponent_id=f"sc2_ai_d{args.bot_difficulty}", kind="external_bot", race=-1, elo=1350.0))

    telemetry = TrainingTelemetry(
        out_dir=args.results_dir,
        run_id=args.run_id,
        phase="phase2-rl-selfplay",
        is_rank0=True,
        lark_interval_sec=args.lark_interval_sec,
        mode=args.mode,
        strategy_tag=args.strategy_tag,
    )
    telemetry.write_meta(
        hyperparams={
            "arch": args.arch,
            "backend": args.backend,
            "match_mode": args.match_mode,
            "num_envs": args.num_envs,
            "bot_envs": args.bot_envs if args.match_mode == "selfplay" else args.num_envs,
            "bot_difficulty": args.bot_difficulty,
            "unroll_length": args.unroll_length,
            "max_updates": args.max_updates,
            "lr": args.lr,
            "router_lr_scale": args.router_lr_scale,
            "router_warmup_freeze": args.router_warmup_freeze,
            "kl_coef": args.kl_coef,
            "upgo_coef": args.upgo_coef,
            "value_coef": args.value_coef,
            "entropy_coef": args.entropy_coef,
            "shaping_coef": args.shaping_coef,
            "sl_checkpoint": str(args.sl_checkpoint) if args.sl_checkpoint else None,
            "sl_anchor_checkpoint": str(anchor_path) if anchor_path else None,
            "learner_device": str(device),
            "opponent_device": str(opp_device),
        },
        model_params=model.count_parameters(),
    )

    map_tuple = tuple(m.strip() for m in args.maps.split(",") if m.strip())
    bot_count = min(args.num_envs, max(0, args.bot_envs)) if args.match_mode == "selfplay" else args.num_envs
    wcfg = WorkerConfig(
        backend=args.backend,
        match_mode=args.match_mode,
        map_names=map_tuple,
        bot_difficulty=args.bot_difficulty,
        max_episode_steps=args.max_episode_steps,
        shaping_coef=args.shaping_coef,
        save_replay_dir=str(args.results_dir / "sc2_replays" / args.run_id),
        save_2d_replay_dir=str(args.results_dir / "replays_2d"),
        record_2d_every=10,
        pin_cpu_affinity=(args.backend == "pysc2"),
    )
    print(
        f"[rl_selfplay] Spawning SC2WorkerPool: backend={args.backend} total_envs={args.num_envs} "
        f"(selfplay={args.num_envs - bot_count}, bot_ai={bot_count}, diff={args.bot_difficulty}) | "
        f"learner={device} opp_bank={opp_device}",
        flush=True,
    )
    pool = SC2WorkerPool(num_workers=args.num_envs, model_cfg=cfg, wcfg=wcfg, bot_worker_count=bot_count)
    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    def _pick_selfplay_opponent() -> str:
        if rng.random() < args.selfplay_latest_prob:
            return "self_latest"
        neural_opps = [o for o in league.opponents.values() if o.kind != "external_bot"]
        if not neural_opps:
            return "self_latest"
        weights = np.array(
            [(1.0 - (o.wins / max(1, o.games) if o.games > 0 else 0.5)) ** 2 + 0.05 for o in neural_opps],
            dtype=np.float64,
        )
        weights /= weights.sum()
        return neural_opps[int(rng.choice(len(neural_opps), p=weights))].opponent_id

    run_dir = args.results_dir / args.run_id
    episodes_jsonl = run_dir / "episodes.jsonl"
    league_hist_jsonl = run_dir / "league_history.jsonl"
    moe_phase_jsonl = run_dir / "moe_phase_stats.jsonl"
    ai_ladder = AILadderTracker(start_tier=args.bot_difficulty, out_path=run_dir / "ai_ladder.json")
    curator = HighlightCurator(run_id=args.run_id, results_dir=args.results_dir)

    def _export_league_snapshot(upd: int, games_done: int) -> None:
        _export_league_graph(league, args.results_dir / "league_graph.json")
        opp_rows = []
        for o in league.opponents.values():
            wr = float(o.wins) / float(max(1, o.games)) if o.games > 0 else 0.5
            opp_rows.append(
                {
                    "id": o.opponent_id,
                    "kind": o.kind,
                    "elo": round(o.elo, 1),
                    "games": o.games,
                    "wins": o.wins,
                    "wr": round(wr, 3),
                    "pfsp_w": round((1.0 - wr) ** 2, 3),
                }
            )
        _append_jsonl(
            league_hist_jsonl,
            {
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "update": upd,
                "main_elo": round(league.main_elo, 1),
                "games_done": games_done,
                "ai_tier": ai_ladder.current_tier,
                "ai_tier_name": AI_TIER_NAMES.get(ai_ladder.current_tier, ""),
                "race_winrate_matrix": league.summary()["race_winrate_matrix"],
                "opponents": opp_rows,
            },
        )

    # Restore saved PFSP League & AI ladder state when resuming
    league_state_path = args.checkpoints_dir / "league_state.json"
    restored_games_done = 0
    if args.resume is not None and league_state_path.exists():
        try:
            ls = json.loads(league_state_path.read_text(encoding="utf-8"))
            league.main_elo = float(ls.get("main_elo", league.main_elo))
            restored_games_done = int(ls.get("total_games_done", 0))
            if isinstance(ls.get("race_matrix_wins"), list):
                league.race_matrix_wins = np.asarray(ls["race_matrix_wins"], dtype=np.int64)
            if isinstance(ls.get("race_matrix_games"), list):
                league.race_matrix_games = np.asarray(ls["race_matrix_games"], dtype=np.int64)
            if isinstance(ls.get("ai_tier"), int):
                ai_ladder.current_tier = max(1, min(8, ls["ai_tier"]))
                pool.set_bot_difficulty(ai_ladder.current_tier)
            print(f"[rl_selfplay] Restored League state: Elo={league.main_elo:.1f}, games={restored_games_done}, AI_tier={ai_ladder.current_tier}")
        except Exception:
            pass

    completed_cleanly = False
    try:
        obs1_list, obs2_list = pool.reset()
        env_opp_keys = [
            (_pick_selfplay_opponent() if pool.worker_modes[i] == "selfplay" else f"sc2_ai_d{ai_ladder.current_tier}")
            for i in range(args.num_envs)
        ]
        kv_cache: TemporalKVCache | None = None
        opp_caches: list[TemporalKVCache | None] = [None] * args.num_envs

        t_window = time.perf_counter()
        steps_window = 0
        cmd_issued_win = 0
        cmd_total_win = 0
        sp_games_win, sp_wins_win = 0, 0
        bot_games_win, bot_wins_win = 0, 0
        total_games_done = restored_games_done
        crash_resets_win = 0
        army_sum_win, killed_sum_win = 0.0, 0.0
        _export_league_snapshot(start_update, total_games_done)
        opp_exec = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1)
            if opp_device != device
            else None
        )

        for update in range(start_update + 1, args.max_updates + 1):
            in_critic_warmup = update <= args.critic_warmup_updates
            if args.critic_warmup_updates > 0 and update == args.critic_warmup_updates + 1:
                optimizer = _configure_trainable_phase(update)
                print(
                    f"[rl_selfplay] Phase B: Critic warmup done! Unfroze Actor+Backbone at update {update} "
                    f"(lr ramping 0 -> {args.lr:.1e} over {args.actor_lr_warmup} steps; MoE router stays frozen until u{args.router_warmup_freeze})",
                    flush=True,
                )
                telemetry.log_event("actor_unfrozen", f"Critic warmup complete; unfroze Actor at update {update}", {"update": update})

            if update == args.router_warmup_freeze + 1 and not in_critic_warmup:
                optimizer = _configure_trainable_phase(update)
                print(f"[rl_selfplay] Phase C: Unfroze MoE router at update {update} (lr={args.lr * args.router_lr_scale:.2e})", flush=True)
                telemetry.log_event("router_unfrozen", f"Unfroze MoE router at update {update}", {"update": update})

            # Smooth linear LR warmup for Actor+Backbone right after Critic warmup
            if not in_critic_warmup and args.actor_lr_warmup > 0:
                warm_frac = min(1.0, max(0.05, (update - args.critic_warmup_updates) / float(args.actor_lr_warmup)))
                for gi, pg in enumerate(optimizer.param_groups):
                    # Last group is router when router is trainable (3 groups)
                    is_router = (len(optimizer.param_groups) == 3 and gi == 2)
                    pg["lr"] = args.lr * (args.router_lr_scale if is_router else 1.0) * warm_frac

            if update % max(1, args.selfplay_sync_interval) == 0:
                opp_bank.sync_self_latest(model)

            # 1. Collect rollout chunk of length T with real 1v1 Self-Play + Bot stepping & dual-GPU concurrent inference
            model.eval()
            step_inputs, act_list, beh_lps, rew_list, done_list = [], [], [], [], []
            with torch.no_grad():
                for _ in range(args.unroll_length):
                    # Overlap P2 Opponent Bank inference (GPU 1) concurrently with P1 Main Actor (GPU 0)!
                    opp_fut = (
                        opp_exec.submit(opp_bank.act_for_selfplay_envs, obs2_list, env_opp_keys, opp_caches)
                        if opp_exec is not None
                        else None
                    )
                    # Single fp16 CPU collate reused for both GPU transfer & rollout buffer (saves 2x CPU stack + 2x RAM)
                    step_cpu = collate_observations(obs1_list, device="cpu", dtype=torch.float16)
                    step_in = _step_input_to_device(step_cpu, device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        res = model.act(step_in, kv_cache=kv_cache)
                    kv_cache = res.kv_cache.detach_() if res.kv_cache is not None else None

                    # Extract live Critic win-prob ((V+1)/2) & L2 MoE top-2 experts for 2D Esports replay bar!
                    vals_np = res.values.detach().float().view(-1).cpu().numpy()
                    win_probs = np.clip((vals_np + 1.0) * 0.5, 0.0, 1.0)
                    moe_top2_batch: list[list[list[float]]] = [[] for _ in range(args.num_envs)]
                    if res.moe_metrics.router_probs is not None:
                        rp_t = res.moe_metrics.router_probs.detach().float().view(args.num_envs, -1)
                        topv, topi = torch.topk(rp_t, k=min(2, rp_t.shape[-1]), dim=-1)
                        topv_l, topi_l = topv.cpu().tolist(), topi.cpu().tolist()
                        for ei in range(args.num_envs):
                            moe_top2_batch[ei] = [[int(topi_l[ei][k]), round(float(topv_l[ei][k]), 2)] for k in range(len(topi_l[ei]))]
                    step_metas = [
                        {"win_prob": float(win_probs[ei]), "moe_top2": moe_top2_batch[ei]}
                        for ei in range(args.num_envs)
                    ]

                    acts_p1 = _action_sample_to_dicts(res.policy.actions)
                    if opp_fut is not None:
                        acts_p2, opp_caches = opp_fut.result()
                    else:
                        acts_p2, opp_caches = opp_bank.act_for_selfplay_envs(obs2_list, env_opp_keys, opp_caches)

                    next_obs1, next_obs2, rewards, dones, infos = pool.step(acts_p1, acts_p2, step_metas=step_metas)

                    step_inputs.append(step_cpu)
                    act_list.append(res.policy.actions)
                    beh_lps.append(res.policy.total_log_prob.detach())
                    rew_list.append(rewards)
                    done_list.append(dones)

                    done_indices: list[int] = []
                    for env_i, is_done in enumerate(dones):
                        inf = infos[env_i]
                        cmd_total_win += 1
                        if inf.get("cmd_issued"):
                            cmd_issued_win += 1
                        army_sum_win += float(inf.get("army", 0.0))
                        killed_sum_win += float(inf.get("killed", 0.0))

                        if is_done:
                            done_indices.append(env_i)
                            opp_caches[env_i] = None
                            if inf.get("crashed"):
                                crash_resets_win += 1
                            else:
                                total_games_done += 1
                                won = bool(rewards[env_i] > 0.25)
                                opp_id = env_opp_keys[env_i]
                                sr_i = int(obs1_list[env_i].self_race)
                                or_i = int(obs1_list[env_i].opp_race)
                                if opp_id in league.opponents:
                                    league.record_match(sr_i, opp_id, main_won=won, opp_race=or_i)

                                promoted_tier: int | None = None
                                if inf.get("match_mode") == "bot":
                                    bot_games_win += 1
                                    bot_wins_win += int(won)
                                    promoted_tier = ai_ladder.record_bot_game(won=won, update=update)
                                    if promoted_tier is not None:
                                        new_bot_id = f"sc2_ai_d{promoted_tier}"
                                        pool.set_bot_difficulty(promoted_tier)
                                        if new_bot_id not in league.opponents:
                                            league.register(
                                                LeagueOpponent(
                                                    opponent_id=new_bot_id,
                                                    kind="external_bot",
                                                    race=-1,
                                                    elo=1250.0 + 75.0 * promoted_tier,
                                                )
                                            )
                                        for bi in range(args.num_envs):
                                            if pool.worker_modes[bi] == "bot":
                                                env_opp_keys[bi] = new_bot_id
                                        msg = f"AI Ladder Promoted! Cleared {AI_TIER_NAMES[promoted_tier - 1]} (>=75% WR) -> Now facing {AI_TIER_NAMES[promoted_tier]} (Tier {promoted_tier})"
                                        print(f"[rl_selfplay] 🏆 {msg}", flush=True)
                                        telemetry.log_event("ai_ladder_promoted", msg, {"update": update, "new_tier": promoted_tier})
                                else:
                                    sp_games_win += 1
                                    sp_wins_win += int(won)

                                ep_stats = inf.get("episode_stats")
                                if isinstance(ep_stats, dict):
                                    hl_tag = curator.classify_highlight(update, ep_stats, opp_id, promoted_tier)
                                    f_2d, f_sc2 = curator.maybe_save(
                                        tag=hl_tag,
                                        update=update,
                                        game_idx=total_games_done,
                                        self_race=sr_i,
                                        opp_race=or_i,
                                        opp_id=opp_id,
                                        map_name=str(inf.get("map", "")),
                                        main_elo=league.main_elo,
                                        ep_stats=ep_stats,
                                        frames_2d=inf.get("frames_2d"),
                                        sc2_replay_bytes=inf.get("sc2_replay_bytes"),
                                    )
                                    if hl_tag == "epic_comeback":
                                        telemetry.log_event(
                                            "epic_comeback",
                                            f"Epic Comeback Victory! Min WinProb={ep_stats.get('min_win_prob', 0)*100:.0f}% vs {opp_id}",
                                            {"update": update, "game_idx": total_games_done, "replay_2d": f_2d, "sc2_replay": f_sc2},
                                        )
                                    _append_jsonl(
                                        episodes_jsonl,
                                        {
                                            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                                            "update": update,
                                            "game_idx": total_games_done,
                                            "match_mode": inf.get("match_mode", "selfplay"),
                                            "opponent_id": opp_id,
                                            "bot_difficulty": inf.get("bot_difficulty"),
                                            "self_race": RACE_NAMES.get(sr_i, "zerg"),
                                            "opp_race": RACE_NAMES.get(or_i, "terran"),
                                            "matchup": f"{RACE_CAPS.get(sr_i, 'Z')[0]}v{RACE_CAPS.get(or_i, 'T')[0]}",
                                            "map": inf.get("map", ""),
                                            "main_elo": round(league.main_elo, 1),
                                            "highlight_tag": hl_tag,
                                            "replay_2d_file": f_2d,
                                            "sc2_replay_file": f_sc2,
                                            **ep_stats,
                                        },
                                    )

                            # Sample next opponent BEFORE the next match begins!
                            if pool.worker_modes[env_i] == "selfplay":
                                env_opp_keys[env_i] = _pick_selfplay_opponent()
                            else:
                                env_opp_keys[env_i] = f"sc2_ai_d{ai_ladder.current_tier}"

                    if done_indices and kv_cache is not None:
                        kv_cache.reset_envs_(done_indices)

                    obs1_list, obs2_list = next_obs1, next_obs2

                # Bootstrap value for last observation
                boot_in = collate_observations(obs1_list, device=device)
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
            if in_critic_warmup:
                # Only update Asymmetric Privileged Critic during warmup; keep SL policy completely intact
                total_loss = value_loss
            else:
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
            if update % args.log_interval == 0 or update == args.max_updates or update == start_update + 1:
                dt = max(1e-6, time.perf_counter() - t_window)
                sps = steps_window / dt
                cmd_rate = cmd_issued_win / max(1, cmd_total_win)
                avg_army = army_sum_win / max(1, cmd_total_win)
                avg_killed = killed_sum_win / max(1, cmd_total_win)
                sp_wr = sp_wins_win / max(1, sp_games_win) if sp_games_win > 0 else None
                bot_wr = bot_wins_win / max(1, bot_games_win) if bot_games_win > 0 else None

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
                # Track L2 MoE 8-expert specialization by battlefield context (early/mid/late/ahead/behind)
                if r_probs is not None and (update % max(1, args.log_interval * 5) == 0 or update == start_update + 1 or update == args.max_updates):
                    gsec_flat = (seq.scalar[:, :, 10].reshape(-1).float() * 1200.0)
                    ctx_masks = {
                        "early": gsec_flat < 240.0,
                        "mid": (gsec_flat >= 240.0) & (gsec_flat < 540.0),
                        "late": gsec_flat >= 540.0,
                        "ahead": val_flat > 0.25,
                        "behind": val_flat < -0.25,
                    }
                    phase_moe: dict[str, Any] = {}
                    for pk, pm in ctx_masks.items():
                        pcnt = int(pm.sum().item())
                        if pcnt > 0:
                            phase_moe[pk] = {
                                "count": pcnt,
                                "usage": [round(float(v), 4) for v in r_probs[pm].mean(dim=0).cpu().tolist()],
                            }
                    _append_jsonl(
                        moe_phase_jsonl,
                        {
                            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "update": update,
                            "router_frozen": bool(update <= args.router_warmup_freeze),
                            "global_usage": usage_list,
                            "moe_entropy_norm": moe_h_norm,
                            "by_context": phase_moe,
                        },
                    )

                policy_stats_rl = {
                    "entropy_mean": round(float(entropy.item()), 4),
                    "vtrace_rho_mean": round(rho_mean, 4),
                    "vtrace_rho_clip_frac": round(rho_clip_frac, 4),
                    "value_mean": round(float(values.mean().item()), 4),
                    "value_explained_var": round(max(-5.0, min(1.0, ev)), 4),
                    "moe_entropy_norm": moe_h_norm,
                    "moe_max_load": moe_max,
                    "router_frozen": bool(update <= args.router_warmup_freeze),
                    "cmd_exec_rate": round(cmd_rate, 4),
                    "avg_army": round(avg_army, 2),
                    "avg_killed": round(avg_killed, 1),
                    "games_done": total_games_done,
                    "selfplay_wr": round(sp_wr, 3) if sp_wr is not None else None,
                    "bot_wr": round(bot_wr, 3) if bot_wr is not None else None,
                    "ai_tier": ai_ladder.current_tier,
                    "ai_tier_name": AI_TIER_NAMES.get(ai_ladder.current_tier, ""),
                    "crash_resets": crash_resets_win,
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
                sp_str = f"{sp_wr*100:.0f}%({sp_wins_win}/{sp_games_win})" if sp_wr is not None else "n/a"
                bot_str = f"{bot_wr*100:.0f}%({bot_wins_win}/{bot_games_win})" if bot_wr is not None else "n/a"
                print(
                    f"[RL {update:>5d}/{args.max_updates}] loss={metrics['loss']:.3f} vt={metrics['vtrace_loss']:.3f} "
                    f"val={metrics['value_loss']:.3f}(ev={ev:.2f}) kl={metrics['kl_loss']:.4f} "
                    f"cmd={cmd_rate*100:.1f}% army={avg_army:.1f} kill={avg_killed:.0f} "
                    f"SP={sp_str} Bot={bot_str} Elo={league.main_elo:.1f} sps={sps:.0f}",
                    flush=True,
                )
                telemetry.log(metrics, status="running", force_lark=(update == args.max_updates or update == start_update + 1))
                t_window = time.perf_counter()
                steps_window = 0
                cmd_issued_win, cmd_total_win = 0, 0
                sp_games_win, sp_wins_win = 0, 0
                bot_games_win, bot_wins_win = 0, 0
                crash_resets_win = 0
                army_sum_win, killed_sum_win = 0.0, 0.0

            if update % args.snapshot_interval == 0 or update == args.max_updates:
                snap_path = args.checkpoints_dir / f"main_u{update:06d}.pt"
                ckpt_payload = {
                    "update": update,
                    "config": cfg.__dict__,
                    "model": model.state_dict(),
                    "main_elo": league.main_elo,
                }
                torch.save(ckpt_payload, snap_path)
                torch.save(ckpt_payload, args.checkpoints_dir / "latest.pt")

                opp_key = f"main_u{update:06d}"
                opp_bank.register_checkpoint(opp_key, snap_path, pinned=False)
                league.register(
                    LeagueOpponent(
                        opponent_id=opp_key,
                        kind="self_snapshot",
                        race=-1,
                        checkpoint_path=str(snap_path),
                        elo=league.main_elo,
                    )
                )
                telemetry.log_event(
                    "snapshot_registered",
                    f"Registered {snap_path.name} (Elo={league.main_elo:.1f}, games={total_games_done})",
                    {"update": update, "elo": round(league.main_elo, 1), "games": total_games_done},
                )
                telemetry.log_eval(step=update, eval_name="league_snapshot_eval", metrics={"league": league.summary(), "ai_ladder": ai_ladder.to_dict()})
                _export_league_snapshot(update, total_games_done)
                _write_json_atomic(
                    league_state_path,
                    {
                        "update": update,
                        "main_elo": league.main_elo,
                        "total_games_done": total_games_done,
                        "ai_tier": ai_ladder.current_tier,
                        "race_matrix_wins": league.race_matrix_wins.tolist(),
                        "race_matrix_games": league.race_matrix_games.tolist(),
                    },
                )

        telemetry.log(
            {"step": args.max_updates, "total_steps": args.max_updates, "league": league.summary()},
            status="completed",
            force_lark=True,
        )
        print(f"[rl_selfplay] Completed {args.max_updates} updates cleanly (Elo={league.main_elo:.1f}). Exiting...", flush=True)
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
        if "opp_exec" in locals() and opp_exec is not None:
            opp_exec.shutdown(wait=False)
        pool.close()
        sys.stdout.flush()
        sys.stderr.flush()

    if completed_cleanly:
        os._exit(0)


if __name__ == "__main__":
    main()
