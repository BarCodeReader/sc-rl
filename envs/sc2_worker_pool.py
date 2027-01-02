"""High-concurrency Headless StarCraft II Self-Play & Bot Worker Pool (8xH100 + 188 CPU).

Supports three execution backends with a single unified IPC contract:
  1. `pysc2` + `match_mode="selfplay"`:
     TRUE 1v1 Headless SC2 LAN Self-Play (Player 1 = Live Main Policy vs Player 2 = PFSP Opponent Policy).
     Uses two local SC2_x64 processes per worker connected over isolated localhost ports,
     extracting 100% SL-identical `RawSC2Extractor` tensors + real dynamic legal action masks,
     and translating full 6-head autoregressive model actions into real `ActionRawUnitCommand`s!
  2. `pysc2` + `match_mode="bot"`:
     1v1 Headless SC2 vs Built-in Blizzard AI (VeryEasy..CheatVision) for curriculum & objective Elo ruler.
  3. `mock`:
     Fast All-Race synthetic self-play / bot environment for local unit tests and CI validation.
"""

from __future__ import annotations

import concurrent.futures
import json
import multiprocessing as mp
import os
import re
import time
import traceback
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

from common.models.config import SCMoEFormerConfig
from envs.protocol import Race, RawObservation, make_synthetic_observation, sample_matchup
from envs.raw_extractor import (
    LiveFrameContext,
    RawSC2Extractor,
    SC2AbilityCatalog,
    translate_action_to_sc2_command,
)

# Standard full-size 1v1 competitive melee maps (checked in priority order against installed SC2 Maps/)
# NOTE: Simple64 (64x64 practice mini-map) is kept ONLY as last-resort fallback so 176x176-200x200
# ladder models (especially 2D-RoPE v6) are never distorted by a 3x map-scale mismatch!
PREFERRED_1V1_MAPS: tuple[str, ...] = (
    "Catalyst",
    "Acropolis",
    "CyberForest",
    "KairosJunction",
    "AbyssalReef",
    "ProximaStation",
    "Odyssey",
    "Automaton",
    "PortAleksander",
    "YearZero",
    "Triton",
    "Thunderbird",
    "Ephemeron",
    "WintersGate",
    "WorldofSleepers",
    "DiscoBloodbath",
    "KingsCove",
    "NewRepugnancy",
    "Blueshift",
    "CeruleanFall",
    "ParaSite",
    "Stasis",
    "AscensiontoAiur",
    "Acolyte",
    "MechDepot",
    "Interloper",
    "AcidPlant",
    "Dreamcatcher",
    "Fracture",
    "LostandFound",
    "Redshift",
    "Simple64",
)

RACE_NAME_MAP = {0: "Zerg", 1: "Terran", 2: "Protoss"}


@dataclass
class WorkerConfig:
    backend: str = "mock"  # "mock" | "pysc2"
    match_mode: str = "selfplay"  # "selfplay" (P1 vs P2 neural) | "bot" (P1 vs SC2 built-in AI)
    map_names: tuple[str, ...] = ("Catalyst", "Acropolis", "CyberForest", "KairosJunction")
    sc2_path: str = ""
    bot_difficulty: int = 4  # SC2 Difficulty enum: 1=VeryEasy, 2=Easy, 3=Medium, 4=MediumHard, 5=Hard, 6=Harder, 7=VeryHard
    step_mul: int = 8
    base_port: int = 16000
    restart_episodes: int = 50
    max_episode_steps: int = 1400  # ~8.3 min @ step_mul=8 (fast decisive RL games; can raise to 2500+)
    max_rss_gb: float = 3.5
    shaping_coef: float = 0.001  # Tiny bounded shaping (max +-0.15/game); win/loss (+1/-1) always dominates!
    save_replay_dir: str = ""
    save_2d_replay_dir: str = ""
    record_2d_every: int = 20  # Export 1 playable 2D replay JSON every N completed games on worker 0
    balanced_races: bool = False  # Deterministic 1:1:1 Z/T/P round-robin across workers for unbiased eval
    save_all_replays: bool = False  # Always return native .SC2Replay bytes on episode end (enables win/loss/tie curation)
    forbid_neutral_attack_hijack: bool = False  # Diagnostic A/B flag ONLY (default False = 100% pure end-to-end)
    pin_cpu_affinity: bool = False  # Let Linux scheduler spread 84+ multi-threaded SC2 binaries freely across 188 cores
    seed: int = 42


def _ensure_absl_flags_parsed() -> None:
    """pysc2 accesses absl.flags.FLAGS inside run_configs.get(); parse once per spawned worker."""
    try:
        from absl import flags

        if not flags.FLAGS.is_parsed():
            flags.FLAGS(["sc2_worker"])
    except Exception:
        pass


def _pick_lan_ports(base_port: int, worker_id: int, attempt: int = 0) -> tuple[int, int, int, int, int, int, int]:
    """Allocates 7 strictly disjoint non-ephemeral localhost ports per worker_id for 2-player SC2 LAN Self-Play.

    Avoids Linux ephemeral range (32768-60999) where 84+ SC2_x64 websocket listeners live,
    eliminating cross-worker LAN port collisions ('Client unable to join a hosted game.').
    """
    import socket

    # Strictly disjoint 10-port stride per worker in [18000, 31000)
    stride = 10
    start = max(16000, int(base_port)) + worker_id * stride + (attempt % 5) * 1600
    for shift in range(0, 120, stride):
        p0 = 16000 + ((start + shift - 16000) % 15000)
        cand = [p0 + k for k in range(7)]
        socks: list[socket.socket] = []
        ok = True
        for port in cand:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", port))
                socks.append(s)
            except OSError:
                ok = False
                s.close()
                break
        for s in socks:
            try:
                s.close()
            except Exception:
                pass
        if ok:
            return tuple(cand)  # type: ignore[return-value]
    p = 18000 + (worker_id * 10 + attempt * 1000) % 12000
    return (p, p + 1, p + 2, p + 3, p + 4, p + 5, p + 6)


def _norm_map_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def discover_sc2_root_and_maps(
    sc2_path_hint: str = "",
    preferred_maps: tuple[str, ...] = (),
) -> tuple[Path | None, list[Path]]:
    """Finds an installed Linux SC2 root (preferring 4.10 / latest, falling back to 3.16.1) and valid 1v1 .SC2Map files."""
    candidates: list[Path] = []
    env_p = sc2_path_hint or os.environ.get("SC2PATH", "")
    if env_p:
        p = Path(env_p)
        candidates.append(p)
        if p.parent.exists():
            for sib in sorted(p.parent.glob("StarCraftII*"), reverse=True):
                if sib not in candidates:
                    candidates.append(sib)

    chosen_root: Path | None = None
    best_build = -1
    for root in candidates:
        ver_dir = root / "Versions"
        if not ver_dir.is_dir():
            continue
        for bdir in ver_dir.glob("Base*"):
            exe = bdir / "SC2_x64"
            if exe.is_file():
                try:
                    bnum = int(bdir.name.replace("Base", ""))
                except ValueError:
                    bnum = 0
                if bnum > best_build:
                    best_build = bnum
                    chosen_root = root

    if chosen_root is None:
        return None, []

    # Search Maps directory across chosen_root and primary SC2PATH
    map_files: list[Path] = []
    seen_real: set[str] = set()
    search_roots = [chosen_root] + [c for c in candidates if c != chosen_root]
    for sr in search_roots:
        mdir = sr / "Maps"
        if not mdir.exists():
            continue
        for mf in mdir.rglob("*.SC2Map"):
            rp = str(mf.resolve())
            if rp not in seen_real:
                seen_real.add(rp)
                map_files.append(mf)

    # Filter & order by user-requested maps first, then known 1v1 ladder maps
    by_norm: dict[str, Path] = {}
    for mf in map_files:
        k = _norm_map_key(mf.stem)
        # Prefer LE / standard ladder variants over non-ladder if duplicate stem
        if k not in by_norm or "le" in mf.stem.lower():
            by_norm[k] = mf

    selected: list[Path] = []
    seen_sel: set[Path] = set()
    for want in (*preferred_maps, *PREFERRED_1V1_MAPS):
        wk = _norm_map_key(want)
        for mk, mp_path in by_norm.items():
            if (mk == wk or mk.startswith(wk)) and mp_path not in seen_sel:
                # Skip obvious 2v2/4v4/coop/mini maps unless explicitly requested
                low = str(mp_path).lower()
                if any(bad in low for bad in ("2v2", "3v3", "4v4", "mini_games", "minigames", "campaign")):
                    if want not in preferred_maps:
                        continue
                selected.append(mp_path)
                seen_sel.add(mp_path)
                break

    if not selected and map_files:
        # Fallback to any melee/ladder map found
        for mf in sorted(map_files):
            low = str(mf).lower()
            if "melee" in low or "ladder" in low:
                selected.append(mf)
                if len(selected) >= 8:
                    break
        if not selected:
            selected = sorted(map_files)[:4]

    return chosen_root, selected


_ACTION_RESULT_NAME_CACHE: dict[int, str] | None = None


def _action_result_name(code: int) -> str:
    """Maps SC2 `error_pb2.ActionResult` integer code to its human-readable enum name."""
    global _ACTION_RESULT_NAME_CACHE
    if _ACTION_RESULT_NAME_CACHE is None:
        mapping: dict[int, str] = {1: "Success"}
        try:
            from s2clientprotocol import error_pb2 as err_pb

            for name, val in err_pb.ActionResult.items():
                mapping[int(val)] = str(name)
        except Exception:
            pass
        _ACTION_RESULT_NAME_CACHE = mapping
    return _ACTION_RESULT_NAME_CACHE.get(int(code), f"Code{int(code)}")


def _record_action_response(exec_info: dict[str, Any], act_resp: Any) -> dict[str, Any]:
    """Reads SC2 ResponseAction.result (ActionResult.Success == 1) at zero extra RPC cost."""
    if act_resp is None:
        return exec_info
    res_list = getattr(act_resp, "result", None)
    if not res_list:
        return exec_info
    code = int(res_list[0])
    out = dict(exec_info)
    out["sc2_result"] = code
    out["sc2_result_name"] = _action_result_name(code)
    out["sc2_accepted"] = code == 1
    return out


def _pack_command_to_proto(cmd_spec: dict[str, Any] | None) -> Any:
    """Packs a protobuf-agnostic command spec dict into `s2clientprotocol.sc2api_pb2.Action`."""
    if cmd_spec is None:
        return None
    from s2clientprotocol import raw_pb2 as raw_pb
    from s2clientprotocol import sc2api_pb2 as sc_pb

    uc = raw_pb.ActionRawUnitCommand(
        ability_id=int(cmd_spec["ability_id"]),
        unit_tags=[int(t) for t in cmd_spec["unit_tags"]],
        queue_command=bool(cmd_spec.get("queue_command", False)),
    )
    tk = cmd_spec.get("target_kind", "none")
    if tk == "point":
        uc.target_world_space_pos.x = float(cmd_spec["target_x"])
        uc.target_world_space_pos.y = float(cmd_spec["target_y"])
    elif tk == "unit":
        uc.target_unit_tag = int(cmd_spec["target_unit_tag"])
    return sc_pb.Action(action_raw=raw_pb.ActionRaw(unit_command=uc))


def _query_available_abilities(
    controller: Any, obs_resp: Any, max_own_units: int = 256
) -> tuple[Any, dict[int, list[int]]]:
    """Exact & fast SC2 available-abilities query:
      - Collects and queries EVERY own structure individually FIRST (including flying Terran buildings,
        lowered Supply Depots, uprooted Crawlers, and add-on hosts) so late-game unit counts >256
        never truncate production buildings, and full-queue/naked buildings never mask out sibling
        Train/Research abilities!
      - Groups only large homogeneous mobile combat/worker squads by (unit_type, completed).
    """
    from s2clientprotocol import query_pb2 as q_pb
    from envs.sc2_vocab import get_building_half_width_tiles

    # Extra structure unit_type IDs outside footprint map: flying Terran structures (36,43,44,46,134),
    # lowered SupplyDepot (47), uprooted Spine/Spore Crawlers (139,140).
    extra_struct_ids = {36, 43, 44, 46, 47, 134, 139, 140}

    rep_tags: list[int] = []
    rep_tag_to_group: dict[int, list[int]] = {}
    mobile_units: list[Any] = []
    for u in obs_resp.observation.raw_data.units:
        if int(u.alliance) != 1:
            continue
        ut = int(u.unit_type)
        is_struct = (
            get_building_half_width_tiles(ut) > 0.0
            or ut in extra_struct_ids
            or int(getattr(u, "add_on_tag", 0)) > 0
        )
        if is_struct:
            utag = int(u.tag)
            rep_tags.append(utag)
            rep_tag_to_group[utag] = [utag]
        else:
            mobile_units.append(u)

    mobile_groups: dict[tuple[int, int], list[Any]] = {}
    rem_budget = max(0, max_own_units - len(rep_tags))
    for u in mobile_units[:rem_budget]:
        key = (int(u.unit_type), 1 if float(u.build_progress) >= 0.999 else 0)
        mobile_groups.setdefault(key, []).append(u)

    for ulist in mobile_groups.values():
        # Pick highest-energy unit as representative so energy-gated spells (Inject, Storm, EMP) are detected
        rep = max(ulist, key=lambda x: (float(x.energy), int(x.tag)))
        rtag = int(rep.tag)
        rep_tags.append(rtag)
        rep_tag_to_group[rtag] = [int(x.tag) for x in ulist]

    if not rep_tags:
        return None, {}

    req = q_pb.RequestQuery(
        abilities=[q_pb.RequestQueryAvailableAbilities(unit_tag=t) for t in rep_tags],
        ignore_resource_requirements=False,
    )
    try:
        return controller.query(req), rep_tag_to_group
    except Exception:
        return None, rep_tag_to_group


def _build_interface_options(cfg: SCMoEFormerConfig) -> Any:
    from s2clientprotocol import sc2api_pb2 as sc_pb

    iface = sc_pb.InterfaceOptions(raw=True, score=True)
    iface.feature_layer.width = 24
    iface.feature_layer.resolution.x = cfg.spatial_size
    iface.feature_layer.resolution.y = cfg.spatial_size
    iface.feature_layer.minimap_resolution.x = cfg.spatial_size
    iface.feature_layer.minimap_resolution.y = cfg.spatial_size
    return iface


def _race_to_sc2_proto(race: Race) -> int:
    from s2clientprotocol import common_pb2 as common_pb

    return {
        Race.TERRAN: common_pb.Terran,
        Race.ZERG: common_pb.Zerg,
        Race.PROTOSS: common_pb.Protoss,
    }.get(race, common_pb.Zerg)


def _compute_terminal_reward(obs_resp: Any, player_id: int, ctx_p1: LiveFrameContext | None = None, ctx_p2: LiveFrameContext | None = None) -> tuple[float, str]:
    """Returns (+1.0 win / -1.0 loss / 0.0 tie) from SC2 player_result (or army+killed tiebreak on timeout)."""
    from s2clientprotocol import sc2api_pb2 as sc_pb

    for pr in getattr(obs_resp, "player_result", []):
        if int(pr.player_id) == int(player_id):
            if pr.result == sc_pb.Victory:
                return 1.0, "victory"
            if pr.result == sc_pb.Defeat:
                return -1.0, "defeat"
            return 0.0, "tie"
    # Timeout tiebreak (small signal if game hits max_episode_steps without surrender)
    if ctx_p1 is not None and ctx_p2 is not None:
        s1 = ctx_p1.killed_value + 50.0 * ctx_p1.army_count + 25.0 * ctx_p1.workers
        s2 = ctx_p2.killed_value + 50.0 * ctx_p2.army_count + 25.0 * ctx_p2.workers
        if s1 > s2 * 1.15:
            return 0.5, "timeout_adv"
        if s2 > s1 * 1.15:
            return -0.5, "timeout_disadv"
    return 0.0, "timeout_tie"


def _snapshot_2d_frame(
    obs_p1: RawObservation,
    ctx_p1: LiveFrameContext,
    act_p1: dict[str, Any] | None,
    p1_ability_name: str = "",
    obs_p2: RawObservation | None = None,
    ctx_p2: LiveFrameContext | None = None,
    act_p2: dict[str, Any] | None = None,
    p2_ability_name: str = "",
    win_prob: float | None = None,
    moe_top2: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Captures a rich Dual-POV 2D tactical replay frame (God-View + P1/P2 fog + Critic Win-Prob + MoE)."""
    p1_own, p1_vis_enemy = [], []
    n_valid = len(ctx_p1.idx_to_tag)
    for i in range(n_valid):
        x = round(float(obs_p1.entity_xy[i, 0]), 3)
        y = round(float(obs_p1.entity_xy[i, 1]), 3)
        hp = round(float(obs_p1.entities[i, 4]), 2)
        fly = int(obs_p1.entities[i, 9] > 0.5)
        if ctx_p1.idx_alliance[i] == 1 and len(p1_own) < 60:
            p1_own.append([x, y, hp, fly])
        elif ctx_p1.idx_alliance[i] == 4 and len(p1_vis_enemy) < 60:
            p1_vis_enemy.append([x, y, hp, fly])

    # God-View P2 full army (when Self-Play P2 obs is available; fallback to P1 visible enemies)
    p2_full: list[list[float]] = []
    if obs_p2 is not None and ctx_p2 is not None:
        for i in range(len(ctx_p2.idx_to_tag)):
            if ctx_p2.idx_alliance[i] == 1 and len(p2_full) < 60:
                p2_full.append(
                    [
                        round(float(obs_p2.entity_xy[i, 0]), 3),
                        round(float(obs_p2.entity_xy[i, 1]), 3),
                        round(float(obs_p2.entities[i, 4]), 2),
                        int(obs_p2.entities[i, 9] > 0.5),
                    ]
                )
    else:
        p2_full = p1_vis_enemy

    sec = round(ctx_p1.game_loop / 22.4, 1)
    mm, ss = divmod(int(sec), 60)
    return {
        "t": ctx_p1.game_loop,
        "sec": sec,
        "clock": f"{mm:02d}:{ss:02d}",
        "win_prob": round(float(win_prob), 3) if win_prob is not None else 0.5,
        "moe_top2": moe_top2 or [],
        "p1": {
            "minerals": ctx_p1.minerals,
            "vespene": ctx_p1.vespene,
            "food_used": ctx_p1.food_used,
            "food_cap": ctx_p1.food_cap,
            "workers": ctx_p1.workers,
            "army": ctx_p1.army_count,
            "killed": round(ctx_p1.killed_value, 0),
            "action_id": int((act_p1 or {}).get("action_type", 0)),
            "ability": p1_ability_name,
        },
        "p2": (
            {
                "minerals": ctx_p2.minerals,
                "vespene": ctx_p2.vespene,
                "food_used": ctx_p2.food_used,
                "food_cap": ctx_p2.food_cap,
                "workers": ctx_p2.workers,
                "army": ctx_p2.army_count,
                "killed": round(ctx_p2.killed_value, 0),
                "action_id": int((act_p2 or {}).get("action_type", 0)),
                "ability": p2_ability_name,
            }
            if ctx_p2 is not None
            else None
        ),
        "own": p1_own,
        "enemy": p2_full,
        "enemy_vis_p1": p1_vis_enemy,
    }


class _EpisodeTracker:
    """Lightweight per-episode emergent strategy & highlight tracker."""

    def __init__(self, record_2d: bool = False) -> None:
        self.record_2d = record_2d
        self.reset(record_2d)

    def reset(self, record_2d: bool = False) -> None:
        self.record_2d = record_2d
        self.steps = 0
        self.cmd_issued = 0
        self.cmd_accepted = 0
        self.cmd_rejected = 0
        self.build_attempts = 0
        self.build_accepted = 0
        self.build_rejected = 0
        self.build_early_att = 0
        self.build_early_ok = 0
        self.build_late_att = 0
        self.build_late_ok = 0
        self.townhall_build_att = 0
        self.townhall_build_ok = 0
        self.townhall_reject_codes: dict[str, int] = {}
        self.ability_ok_counts: dict[str, int] = {}
        self.ability_att_counts: dict[str, int] = {}
        self.fallback_units_cnt = 0
        self.neutral_hijack_cnt = 0
        self.neutral_attack_hijack_cnt = 0
        self.masked_prob_mass_sum = 0.0
        self.masked_prob_mass_steps = 0
        self.reject_codes: dict[str, int] = {}
        self.build_reject_codes: dict[str, int] = {}
        self.peak_workers = 0
        self.peak_army = 0
        self.minerals_sum = 0.0
        self.max_townhalls = 1
        self.first_expand_sec: float | None = None
        self.peak_units: dict[str, int] = {}
        self.ability_counts: dict[str, int] = {}
        self.min_win_prob = 1.0
        self.max_win_prob = 0.0
        self.frames_2d: list[dict[str, Any]] = []

    def update(
        self,
        ctx1: LiveFrameContext,
        exec_info1: dict[str, Any],
        obs1: RawObservation | None = None,
        act1: dict[str, Any] | None = None,
        obs2: RawObservation | None = None,
        ctx2: LiveFrameContext | None = None,
        act2: dict[str, Any] | None = None,
        exec_info2: dict[str, Any] | None = None,
        step_meta: dict[str, Any] | None = None,
    ) -> None:
        self.steps += 1
        self.minerals_sum += float(ctx1.minerals)
        if ctx1.workers > self.peak_workers:
            self.peak_workers = ctx1.workers
        if ctx1.army_count > self.peak_army:
            self.peak_army = ctx1.army_count
        if ctx1.townhall_count > self.max_townhalls:
            self.max_townhalls = ctx1.townhall_count
            if self.first_expand_sec is None and ctx1.townhall_count >= 2:
                self.first_expand_sec = round(ctx1.game_loop / 22.4, 1)
        for uname, cnt in ctx1.own_unit_counts.items():
            if cnt > self.peak_units.get(uname, 0):
                self.peak_units[uname] = cnt

        if exec_info1.get("issued"):
            self.cmd_issued += 1
            if exec_info1.get("fallback_units"):
                self.fallback_units_cnt += 1
            if exec_info1.get("neutral_hijack"):
                self.neutral_hijack_cnt += 1
            if exec_info1.get("neutral_attack_hijack"):
                self.neutral_attack_hijack_cnt += 1
            aname = str(exec_info1.get("ability_name") or f"ab_{exec_info1.get('ability_id', 0)}")
            ab_id = int(exec_info1.get("ability_id", 0) or 0)
            self.ability_counts[aname] = self.ability_counts.get(aname, 0) + 1
            self.ability_att_counts[aname] = self.ability_att_counts.get(aname, 0) + 1
            rej_name = str(
                exec_info1.get("sc2_result_name")
                or _action_result_name(int(exec_info1.get("sc2_result", 0)))
            )
            sc2_ok: bool | None = None
            if "sc2_accepted" in exec_info1:
                sc2_ok = bool(exec_info1["sc2_accepted"])
                if sc2_ok:
                    self.cmd_accepted += 1
                    self.ability_ok_counts[aname] = self.ability_ok_counts.get(aname, 0) + 1
                else:
                    self.cmd_rejected += 1
                    self.reject_codes[rej_name] = self.reject_codes.get(rej_name, 0) + 1
            if exec_info1.get("is_building"):
                self.build_attempts += 1
                is_early = int(ctx1.game_loop) <= 13440  # <= 10.0 min @ 22.4 loops/s
                if is_early:
                    self.build_early_att += 1
                else:
                    self.build_late_att += 1
                if sc2_ok is not None:
                    if sc2_ok:
                        self.build_accepted += 1
                        if is_early:
                            self.build_early_ok += 1
                        else:
                            self.build_late_ok += 1
                    else:
                        self.build_rejected += 1
                        self.build_reject_codes[rej_name] = self.build_reject_codes.get(rej_name, 0) + 1
            from envs.sc2_vocab import TOWNHALL_BUILD_OR_LAND_ABILITY_IDS
            if ab_id in TOWNHALL_BUILD_OR_LAND_ABILITY_IDS:
                self.townhall_build_att += 1
                if sc2_ok is not None:
                    if sc2_ok:
                        self.townhall_build_ok += 1
                    else:
                        self.townhall_reject_codes[rej_name] = self.townhall_reject_codes.get(rej_name, 0) + 1

        wp = step_meta.get("win_prob") if isinstance(step_meta, dict) else None
        mpm = step_meta.get("masked_prob_mass") if isinstance(step_meta, dict) else None
        if mpm is not None:
            self.masked_prob_mass_sum += float(mpm)
            self.masked_prob_mass_steps += 1
        if wp is not None:
            wpf = float(np.clip(wp, 0.0, 1.0))
            if self.steps >= 15:  # Ignore first few frames before Critic warms up
                self.min_win_prob = min(self.min_win_prob, wpf)
                self.max_win_prob = max(self.max_win_prob, wpf)

        if self.record_2d and obs1 is not None and (self.steps % 4 == 0 or len(self.frames_2d) < 2) and len(self.frames_2d) < 260:
            self.frames_2d.append(
                _snapshot_2d_frame(
                    obs_p1=obs1,
                    ctx_p1=ctx1,
                    act_p1=act1,
                    p1_ability_name=str(exec_info1.get("ability_name", "")),
                    obs_p2=obs2,
                    ctx_p2=ctx2,
                    act_p2=act2,
                    p2_ability_name=str((exec_info2 or {}).get("ability_name", "")),
                    win_prob=wp,
                    moe_top2=(step_meta or {}).get("moe_top2"),
                )
            )

    def summarize(self, ctx1: LiveFrameContext, outcome: str, won: bool, opp_killed: float = 0.0) -> dict[str, Any]:
        dur_sec = round(ctx1.game_loop / 22.4, 1)
        dur_min = max(1.0 / 60.0, dur_sec / 60.0)
        top_ab = sorted(self.ability_counts.items(), key=lambda kv: -kv[1])[:8]
        per_ability_stats = [
            [k, self.ability_ok_counts.get(k, 0), v]
            for k, v in sorted(self.ability_att_counts.items(), key=lambda kv: -kv[1])[:12]
        ]
        # Keep top 12 unit types for compact emergent composition tracking
        top_units = dict(sorted(self.peak_units.items(), key=lambda kv: -kv[1])[:12])
        min_wp = round(self.min_win_prob, 3) if self.min_win_prob <= 1.0 else 0.5
        max_wp = round(self.max_win_prob, 3) if self.max_win_prob >= 0.0 else 0.5
        is_comeback = bool(won and min_wp <= 0.32 and self.steps >= 80)
        return {
            "steps": self.steps,
            "duration_sec": dur_sec,
            "outcome": outcome,
            "won": bool(won),
            "cmd_rate": round(self.cmd_issued / max(1, self.steps), 4),
            "cmd_accept_rate": round(
                self.cmd_accepted / max(1, self.cmd_accepted + self.cmd_rejected), 4
            ) if (self.cmd_accepted + self.cmd_rejected) > 0 else None,
            "build_attempts": self.build_attempts,
            "build_accepted": self.build_accepted,
            "build_rejected": self.build_rejected,
            "build_early_att": self.build_early_att,
            "build_early_ok": self.build_early_ok,
            "build_late_att": self.build_late_att,
            "build_late_ok": self.build_late_ok,
            "townhall_build_att": self.townhall_build_att,
            "townhall_build_ok": self.townhall_build_ok,
            "top_townhall_reject_codes": sorted(self.townhall_reject_codes.items(), key=lambda kv: -kv[1])[:5],
            "per_ability_stats": per_ability_stats,
            "fallback_units_rate": round(self.fallback_units_cnt / max(1, self.cmd_issued), 4),
            "neutral_hijack_cnt": self.neutral_hijack_cnt,
            "neutral_attack_hijack_cnt": self.neutral_attack_hijack_cnt,
            "neutral_hijack_rate": round(self.neutral_hijack_cnt / max(1, self.cmd_issued), 4),
            "avg_masked_prob_mass": round(
                self.masked_prob_mass_sum / max(1, self.masked_prob_mass_steps), 4
            ) if self.masked_prob_mass_steps > 0 else None,
            "top_reject_codes": sorted(self.reject_codes.items(), key=lambda kv: -kv[1])[:6],
            "top_build_reject_codes": sorted(self.build_reject_codes.items(), key=lambda kv: -kv[1])[:6],
            "epm": round(self.cmd_issued / dur_min, 1),
            "peak_workers": self.peak_workers,
            "peak_army": self.peak_army,
            "avg_minerals": round(self.minerals_sum / max(1, self.steps), 1),
            "expansions": self.max_townhalls,
            "first_expand_sec": self.first_expand_sec,
            "killed_value": round(ctx1.killed_value, 1),
            "lost_value": round(ctx1.lost_value, 1),
            "opp_killed_value": round(opp_killed, 1),
            "kill_loss_ratio": round(ctx1.killed_value / max(100.0, ctx1.lost_value), 3),
            "total_clash_value": round(ctx1.killed_value + max(ctx1.lost_value, opp_killed), 1),
            "unit_comp": top_units,
            "top_abilities": [[k, v] for k, v in top_ab],
            "min_win_prob": min_wp,
            "max_win_prob": max_wp,
            "is_comeback": is_comeback,
        }


class _MockSC2Instance:
    """Fast All-Race synthetic environment matching both 1v1 Self-Play and Bot worker contracts."""

    def __init__(self, cfg: SCMoEFormerConfig, wcfg: WorkerConfig, worker_id: int) -> None:
        self.cfg = cfg
        self.wcfg = wcfg
        self.worker_id = worker_id
        self.is_selfplay = wcfg.match_mode == "selfplay"
        self.rng = np.random.default_rng(wcfg.seed + worker_id * 9973)
        self.step_idx = 0
        self.self_race = Race.ZERG
        self.opp_race = Race.TERRAN
        self.ep_len = 64
        self.ep_count = 0

    def reset(self, self_race: Race | None = None, opp_race: Race | None = None) -> tuple[RawObservation, RawObservation | None]:
        if self.wcfg.balanced_races:
            r1 = Race(self.worker_id % 3)
            r2 = Race((self.worker_id + self.ep_count) % 3)
        else:
            r1, r2 = sample_matchup(self.rng)
        self.self_race = self_race if self_race is not None else r1
        self.opp_race = opp_race if opp_race is not None else r2
        self.step_idx = 0
        self.ep_len = int(self.rng.integers(32, 80))
        obs1 = make_synthetic_observation(self.cfg, self.self_race, self.opp_race, self.rng)
        obs2 = make_synthetic_observation(self.cfg, self.opp_race, self.self_race, self.rng) if self.is_selfplay else None
        return obs1, obs2

    def set_bot_difficulty(self, diff: int) -> None:
        self.wcfg.bot_difficulty = int(diff)

    def step(
        self,
        act_p1: dict[str, Any] | int,
        act_p2: dict[str, Any] | int | None = None,
        step_meta: dict[str, Any] | None = None,
    ) -> tuple[RawObservation, RawObservation | None, float, bool, dict[str, Any]]:
        _ = act_p2
        a1 = int(act_p1.get("action_type", 0)) if isinstance(act_p1, dict) else int(act_p1)
        self.step_idx += 1
        done = self.step_idx >= self.ep_len
        reward = float(self.rng.choice([-1.0, 1.0])) if done else 0.0
        if done:
            self.ep_count += 1
        obs1 = make_synthetic_observation(self.cfg, self.self_race, self.opp_race, self.rng)
        obs2 = make_synthetic_observation(self.cfg, self.opp_race, self.self_race, self.rng) if self.is_selfplay else None
        ep_stats = None
        if done:
            r_units = {0: {"Zergling": 18, "Roach": 8, "Drone": 42}, 1: {"Marine": 22, "SiegeTank": 4, "SCV": 40}, 2: {"Stalker": 14, "Zealot": 8, "Probe": 40}}
            ep_stats = {
                "steps": self.step_idx,
                "duration_sec": round(self.step_idx * 8 / 22.4, 1),
                "outcome": "victory" if reward > 0 else "defeat",
                "won": reward > 0,
                "cmd_rate": 0.68,
                "cmd_accept_rate": 0.94,
                "build_attempts": 10,
                "build_accepted": 8,
                "build_rejected": 2,
                "fallback_units_rate": 0.12,
                "neutral_hijack_cnt": 5,
                "neutral_attack_hijack_cnt": 2,
                "neutral_hijack_rate": 0.11,
                "avg_masked_prob_mass": round(float((step_meta or {}).get("masked_prob_mass", 0.25)), 4),
                "top_reject_codes": [["CantBuildLocationInvalid", 2]],
                "top_build_reject_codes": [["CantBuildLocationInvalid", 2]],
                "epm": 115.0,
                "peak_workers": 42,
                "peak_army": 24,
                "avg_minerals": 320.0,
                "expansions": 2,
                "first_expand_sec": 125.0,
                "killed_value": 2400.0 if reward > 0 else 1100.0,
                "lost_value": 1200.0 if reward > 0 else 2500.0,
                "opp_killed_value": 1200.0 if reward > 0 else 2500.0,
                "kill_loss_ratio": 2.0 if reward > 0 else 0.44,
                "total_clash_value": 3600.0,
                "unit_comp": r_units.get(int(self.self_race), {}),
                "top_abilities": [["Attack", 22], ["Move", 18], ["Train", 12]],
                "min_win_prob": round(float((step_meta or {}).get("win_prob", 0.5)), 3),
                "max_win_prob": 0.72,
                "is_comeback": False,
            }
        info = {
            "step": self.step_idx,
            "race": int(self.self_race),
            "opp_race": int(self.opp_race),
            "self_race": RACE_NAME_MAP.get(int(self.self_race), "Zerg").lower(),
            "opp_race_name": RACE_NAME_MAP.get(int(self.opp_race), "Terran").lower(),
            "map": "MockMap64",
            "cmd_issued": a1 > 0,
            "outcome": ("victory" if reward > 0 else "defeat") if done else "",
            "match_mode": self.wcfg.match_mode,
            "bot_difficulty": self.wcfg.bot_difficulty,
            "episode_stats": ep_stats,
        }
        return obs1, obs2, reward, done, info

    def close(self) -> None:
        return None


class _PySC2BotInstance:
    """Real Headless SC2 1v1 vs Built-in Blizzard AI using RawSC2Extractor + SC2ActionTranslator."""

    def __init__(self, cfg: SCMoEFormerConfig, wcfg: WorkerConfig, worker_id: int) -> None:
        from pysc2 import run_configs

        self.cfg = cfg
        self.wcfg = wcfg
        self.worker_id = worker_id
        self.rng = np.random.default_rng(wcfg.seed + worker_id * 9973)
        self.sc2_root, self.map_paths = discover_sc2_root_and_maps(wcfg.sc2_path, wcfg.map_names)
        if self.sc2_root is None or not self.map_paths:
            raise RuntimeError(
                f"Cannot launch SC2 worker: sc2_root={self.sc2_root}, maps={len(self.map_paths)}. "
                f"Ensure SC2PATH is set and Maps/*.SC2Map exist."
            )
        os.environ["SC2PATH"] = str(self.sc2_root)
        _ensure_absl_flags_parsed()
        self._run_cfg = run_configs.get()
        self._proc = self._run_cfg.start(want_rgb=False)
        self._ctrl = self._proc.controller
        self._iface = _build_interface_options(cfg)
        self._catalog = SC2AbilityCatalog()
        self._catalog_loaded = False
        self._map_bytes_cache: dict[str, bytes] = {}
        self.self_race = Race.ZERG
        self.opp_race = Race.TERRAN
        self.extractor: RawSC2Extractor | None = None
        self.last_ctx: LiveFrameContext | None = None
        self.step_idx = 0
        self.ep_count = 0
        self._shaping_accum = 0.0
        self._prev_killed = 0.0
        self._prev_collected = 0.0
        self._last_map_name = ""
        self._tracker = _EpisodeTracker(record_2d=(worker_id == 0))

    def set_bot_difficulty(self, diff: int) -> None:
        self.wcfg.bot_difficulty = int(diff)

    def reset(self, self_race: Race | None = None, opp_race: Race | None = None) -> tuple[RawObservation, RawObservation | None]:
        from s2clientprotocol import sc2api_pb2 as sc_pb

        if self.wcfg.balanced_races:
            r1 = Race(self.worker_id % 3)
            r2 = Race((self.worker_id + self.ep_count) % 3)
        else:
            r1, r2 = sample_matchup(self.rng)
        self.self_race = self_race if self_race is not None else r1
        self.opp_race = opp_race if opp_race is not None else r2
        map_path = self.map_paths[int(self.rng.integers(0, len(self.map_paths)))]
        self._last_map_name = map_path.stem
        mp_key = str(map_path)
        if mp_key not in self._map_bytes_cache:
            self._map_bytes_cache[mp_key] = map_path.read_bytes()

        create = sc_pb.RequestCreateGame(
            local_map=sc_pb.LocalMap(map_path=map_path.name, map_data=self._map_bytes_cache[mp_key]),
            realtime=False,
        )
        create.player_setup.add(type=sc_pb.Participant)
        create.player_setup.add(
            type=sc_pb.Computer,
            race=_race_to_sc2_proto(self.opp_race),
            difficulty=int(self.wcfg.bot_difficulty),
        )
        self._ctrl.create_game(create)
        join = sc_pb.RequestJoinGame(race=_race_to_sc2_proto(self.self_race), options=self._iface)
        self._ctrl.join_game(join)

        if not self._catalog_loaded:
            try:
                self._catalog = SC2AbilityCatalog.from_response_data(self._ctrl.data_raw())
            except Exception:
                self._catalog = SC2AbilityCatalog()
            self._catalog_loaded = True

        gi = self._ctrl.game_info()
        map_w = float(gi.start_raw.map_size.x or 200.0)
        map_h = float(gi.start_raw.map_size.y or 200.0)
        self.extractor = RawSC2Extractor(
            self.cfg, self.self_race, self.opp_race, map_w=map_w, map_h=map_h, game_info=gi
        )
        self.step_idx = 0
        self._shaping_accum = 0.0
        self._prev_killed = 0.0
        self._prev_collected = 0.0
        self._tracker.reset(record_2d=(self.worker_id <= 1))

        obs_resp = self._ctrl.observe()
        avail, rep_map = _query_available_abilities(self._ctrl, obs_resp, self.cfg.entity_max_count)
        obs1, ctx1 = self.extractor.extract_live(
            obs_resp, avail, self._catalog, executed_last_action=0, rep_tag_to_group=rep_map
        )
        self.last_ctx = ctx1
        return obs1, None

    def step(
        self,
        act_p1: dict[str, Any] | int,
        act_p2: dict[str, Any] | int | None = None,
        step_meta: dict[str, Any] | None = None,
    ) -> tuple[RawObservation, RawObservation | None, float, bool, dict[str, Any]]:
        _ = act_p2
        assert self.extractor is not None and self.last_ctx is not None
        act_dict = act_p1 if isinstance(act_p1, dict) else {"action_type": int(act_p1)}
        cmd_spec, exec_info = translate_action_to_sc2_command(
            act_dict,
            self.last_ctx,
            self._catalog,
            self.cfg,
            forbid_neutral_attack_hijack=bool(self.wcfg.forbid_neutral_attack_hijack),
        )
        proto_act = _pack_command_to_proto(cmd_spec)
        if proto_act is not None:
            act_resp = self._ctrl.act(proto_act)
            exec_info = _record_action_response(exec_info, act_resp)

        self._ctrl.step(self.wcfg.step_mul)
        obs_resp = self._ctrl.observe()
        self.step_idx += 1

        avail, rep_map = _query_available_abilities(self._ctrl, obs_resp, self.cfg.entity_max_count)
        executed_aid = int(act_dict.get("action_type", 0)) if exec_info.get("issued") else 0
        obs1, ctx1 = self.extractor.extract_live(
            obs_resp, avail, self._catalog, executed_last_action=executed_aid, rep_tag_to_group=rep_map
        )
        self.last_ctx = ctx1
        self._tracker.update(ctx1, exec_info, obs1=obs1, act1=act_dict, step_meta=step_meta)

        engine_done = bool(obs_resp.player_result)
        timeout_done = self.step_idx >= self.wcfg.max_episode_steps
        done = engine_done or timeout_done

        reward = 0.0
        outcome = ""
        if self.wcfg.shaping_coef > 0.0 and not done:
            d_kill = max(0.0, ctx1.killed_value - self._prev_killed)
            d_col = max(0.0, ctx1.collected_value - self._prev_collected)
            step_shape = self.wcfg.shaping_coef * (d_kill / 500.0 + 0.1 * d_col / 1000.0)
            remain = max(0.0, 0.15 - self._shaping_accum)
            step_shape = min(step_shape, remain)
            self._shaping_accum += step_shape
            reward += step_shape
        self._prev_killed = ctx1.killed_value
        self._prev_collected = ctx1.collected_value

        ep_stats = None
        frames_2d = None
        sc2_replay_bytes = None
        if done:
            self.ep_count += 1
            term_r, outcome = _compute_terminal_reward(obs_resp, player_id=1)
            reward += term_r
            ep_stats = self._tracker.summarize(ctx1, outcome=outcome, won=(term_r > 0.25))
            if self._tracker.record_2d and self._tracker.frames_2d:
                frames_2d = list(self._tracker.frames_2d)
            if self.wcfg.save_all_replays or term_r > 0.25 or ep_stats.get("is_comeback") or (self.worker_id <= 1 and self.ep_count % 5 == 0):
                try:
                    sc2_replay_bytes = self._ctrl.save_replay()
                except Exception:
                    sc2_replay_bytes = None

        info = {
            "step": self.step_idx,
            "race": int(self.self_race),
            "opp_race": int(self.opp_race),
            "self_race": RACE_NAME_MAP.get(int(self.self_race), "Zerg").lower(),
            "opp_race_name": RACE_NAME_MAP.get(int(self.opp_race), "Terran").lower(),
            "map": self._last_map_name,
            "cmd_issued": bool(exec_info.get("issued")),
            "ability_id": int(exec_info.get("ability_id", 0)),
            "outcome": outcome,
            "match_mode": "bot",
            "bot_difficulty": self.wcfg.bot_difficulty,
            "minerals": ctx1.minerals,
            "army": ctx1.army_count,
            "workers": ctx1.workers,
            "killed": ctx1.killed_value,
            "episode_stats": ep_stats,
            "frames_2d": frames_2d,
            "sc2_replay_bytes": sc2_replay_bytes,
        }
        return obs1, None, float(reward), done, info

    def close(self) -> None:
        try:
            self._proc.close()
        except Exception:
            pass


class _PySC2SelfPlayInstance:
    """TRUE 2-Player Headless SC2 LAN Self-Play (Player 1 Main Policy vs Player 2 PFSP Opponent Policy)."""

    def __init__(self, cfg: SCMoEFormerConfig, wcfg: WorkerConfig, worker_id: int, port_attempt: int = 0) -> None:
        from pysc2 import run_configs

        self.cfg = cfg
        self.wcfg = wcfg
        self.worker_id = worker_id
        self.rng = np.random.default_rng(wcfg.seed + worker_id * 9973 + port_attempt * 131)
        self.sc2_root, self.map_paths = discover_sc2_root_and_maps(wcfg.sc2_path, wcfg.map_names)
        if self.sc2_root is None or not self.map_paths:
            raise RuntimeError(
                f"Cannot launch SC2 Self-Play worker: sc2_root={self.sc2_root}, maps={len(self.map_paths)}."
            )
        os.environ["SC2PATH"] = str(self.sc2_root)
        _ensure_absl_flags_parsed()
        self._run_cfg = run_configs.get()
        (
            self._shared_port,
            self._server_game_port,
            self._server_base_port,
            self._c1_game_port,
            self._c1_base_port,
            self._c2_game_port,
            self._c2_base_port,
        ) = _pick_lan_ports(wcfg.base_port, worker_id, attempt=port_attempt)

        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        f1 = self._pool.submit(self._run_cfg.start, want_rgb=False)
        f2 = self._pool.submit(self._run_cfg.start, want_rgb=False)
        self._proc1 = f1.result()
        self._proc2 = f2.result()
        self._ctrl1 = self._proc1.controller
        self._ctrl2 = self._proc2.controller
        self._iface = _build_interface_options(cfg)

        self._catalog = SC2AbilityCatalog()
        self._catalog_loaded = False
        self._map_bytes_cache: dict[str, bytes] = {}
        self.self_race = Race.ZERG
        self.opp_race = Race.TERRAN
        self.ext1: RawSC2Extractor | None = None
        self.ext2: RawSC2Extractor | None = None
        self.ctx1: LiveFrameContext | None = None
        self.ctx2: LiveFrameContext | None = None
        self.step_idx = 0
        self.ep_count = 0
        self._shaping_accum = 0.0
        self._prev_k1 = 0.0
        self._prev_k2 = 0.0
        self._last_map_name = ""
        self._tracker = _EpisodeTracker(record_2d=(worker_id <= 2))

    def set_bot_difficulty(self, diff: int) -> None:
        self.wcfg.bot_difficulty = int(diff)

    def reset(self, self_race: Race | None = None, opp_race: Race | None = None) -> tuple[RawObservation, RawObservation]:
        from s2clientprotocol import sc2api_pb2 as sc_pb

        r1, r2 = sample_matchup(self.rng)
        self.self_race = self_race if self_race is not None else r1
        self.opp_race = opp_race if opp_race is not None else r2
        map_path = self.map_paths[int(self.rng.integers(0, len(self.map_paths)))]
        self._last_map_name = map_path.stem
        mp_key = str(map_path)
        if mp_key not in self._map_bytes_cache:
            self._map_bytes_cache[mp_key] = map_path.read_bytes()

        create = sc_pb.RequestCreateGame(
            local_map=sc_pb.LocalMap(map_path=map_path.name, map_data=self._map_bytes_cache[mp_key]),
            realtime=False,
        )
        create.player_setup.add(type=sc_pb.Participant)
        create.player_setup.add(type=sc_pb.Participant)
        self._ctrl1.create_game(create)

        def _make_join(race: Race) -> Any:
            j = sc_pb.RequestJoinGame(
                race=_race_to_sc2_proto(race),
                options=self._iface,
                shared_port=self._shared_port,
                server_ports=sc_pb.PortSet(game_port=self._server_game_port, base_port=self._server_base_port),
            )
            j.client_ports.add(game_port=self._c1_game_port, base_port=self._c1_base_port)
            j.client_ports.add(game_port=self._c2_game_port, base_port=self._c2_base_port)
            return j

        j1 = self._pool.submit(self._ctrl1.join_game, _make_join(self.self_race))
        time.sleep(0.05)
        j2 = self._pool.submit(self._ctrl2.join_game, _make_join(self.opp_race))
        j1.result(timeout=60.0)
        j2.result(timeout=60.0)

        if not self._catalog_loaded:
            try:
                self._catalog = SC2AbilityCatalog.from_response_data(self._ctrl1.data_raw())
            except Exception:
                self._catalog = SC2AbilityCatalog()
            self._catalog_loaded = True

        gi = self._ctrl1.game_info()
        map_w = float(gi.start_raw.map_size.x or 200.0)
        map_h = float(gi.start_raw.map_size.y or 200.0)
        self.ext1 = RawSC2Extractor(self.cfg, self.self_race, self.opp_race, map_w=map_w, map_h=map_h, game_info=gi)
        self.ext2 = RawSC2Extractor(self.cfg, self.opp_race, self.self_race, map_w=map_w, map_h=map_h, game_info=gi)
        self.step_idx = 0
        self._shaping_accum = 0.0
        self._prev_k1 = 0.0
        self._prev_k2 = 0.0
        # Always buffer 2D frames on workers 0..2 so epic comebacks / heavy clashes / milestones are never missed!
        self._tracker.reset(record_2d=(self.worker_id <= 2))

        def _obs_pair(ctrl: Any, ext: RawSC2Extractor) -> tuple[RawObservation, LiveFrameContext]:
            resp = ctrl.observe()
            av, rmap = _query_available_abilities(ctrl, resp, self.cfg.entity_max_count)
            return ext.extract_live(resp, av, self._catalog, executed_last_action=0, rep_tag_to_group=rmap)

        f1 = self._pool.submit(_obs_pair, self._ctrl1, self.ext1)
        f2 = self._pool.submit(_obs_pair, self._ctrl2, self.ext2)
        obs1, self.ctx1 = f1.result()
        obs2, self.ctx2 = f2.result()
        return obs1, obs2

    def step(
        self,
        act_p1: dict[str, Any] | int,
        act_p2: dict[str, Any] | int | None = None,
        step_meta: dict[str, Any] | None = None,
    ) -> tuple[RawObservation, RawObservation, float, bool, dict[str, Any]]:
        assert self.ext1 is not None and self.ext2 is not None and self.ctx1 is not None and self.ctx2 is not None
        d1 = act_p1 if isinstance(act_p1, dict) else {"action_type": int(act_p1)}
        d2 = act_p2 if isinstance(act_p2, dict) else ({"action_type": int(act_p2)} if act_p2 is not None else {"action_type": 0})

        cmd1, ex1 = translate_action_to_sc2_command(d1, self.ctx1, self._catalog, self.cfg)
        cmd2, ex2 = translate_action_to_sc2_command(d2, self.ctx2, self._catalog, self.cfg)

        def _step_one(
            ctrl: Any,
            ext: RawSC2Extractor,
            cmd_spec: dict[str, Any] | None,
            ex_info: dict[str, Any],
            raw_act_type: int,
        ) -> tuple[Any, RawObservation, LiveFrameContext, dict[str, Any]]:
            p_act = _pack_command_to_proto(cmd_spec)
            if p_act is not None:
                act_resp = ctrl.act(p_act)
                ex_info = _record_action_response(ex_info, act_resp)
            ctrl.step(self.wcfg.step_mul)
            resp = ctrl.observe()
            av, rmap = _query_available_abilities(ctrl, resp, self.cfg.entity_max_count)
            ex_aid = raw_act_type if ex_info.get("issued") else 0
            ob, ctx = ext.extract_live(resp, av, self._catalog, executed_last_action=ex_aid, rep_tag_to_group=rmap)
            return resp, ob, ctx, ex_info

        f1 = self._pool.submit(_step_one, self._ctrl1, self.ext1, cmd1, ex1, int(d1.get("action_type", 0)))
        f2 = self._pool.submit(_step_one, self._ctrl2, self.ext2, cmd2, ex2, int(d2.get("action_type", 0)))
        resp1, obs1, ctx1, ex1 = f1.result()
        resp2, obs2, ctx2, ex2 = f2.result()
        self.ctx1, self.ctx2 = ctx1, ctx2
        self.step_idx += 1

        self._tracker.update(
            ctx1,
            ex1,
            obs1=obs1,
            act1=d1,
            obs2=obs2,
            ctx2=ctx2,
            act2=d2,
            exec_info2=ex2,
            step_meta=step_meta,
        )

        engine_done = bool(resp1.player_result) or bool(resp2.player_result)
        timeout_done = self.step_idx >= self.wcfg.max_episode_steps
        done = engine_done or timeout_done

        reward = 0.0
        outcome = ""
        if self.wcfg.shaping_coef > 0.0 and not done:
            dk1 = max(0.0, ctx1.killed_value - self._prev_k1)
            dk2 = max(0.0, ctx2.killed_value - self._prev_k2)
            # Zero-sum damage advantage shaping, strictly bounded inside [-0.15, +0.15] per game
            delta_s = self.wcfg.shaping_coef * ((dk1 - dk2) / 500.0)
            new_acc = float(np.clip(self._shaping_accum + delta_s, -0.15, 0.15))
            reward += new_acc - self._shaping_accum
            self._shaping_accum = new_acc
        self._prev_k1 = ctx1.killed_value
        self._prev_k2 = ctx2.killed_value

        ep_stats = None
        frames_2d = None
        sc2_replay_bytes = None
        if done:
            self.ep_count += 1
            term_r, outcome = _compute_terminal_reward(resp1, player_id=1, ctx_p1=ctx1, ctx_p2=ctx2)
            reward += term_r
            ep_stats = self._tracker.summarize(ctx1, outcome=outcome, won=(term_r > 0.25), opp_killed=ctx2.killed_value)
            if self._tracker.record_2d and self._tracker.frames_2d:
                frames_2d = list(self._tracker.frames_2d)
            # Capture native .SC2Replay bytes for highlight curation in parent trainer (small ~60KB)
            if self._tracker.record_2d or ep_stats.get("is_comeback") or ep_stats.get("total_clash_value", 0.0) >= 6000.0:
                try:
                    sc2_replay_bytes = self._ctrl1.save_replay()
                except Exception:
                    sc2_replay_bytes = None

        info = {
            "step": self.step_idx,
            "race": int(self.self_race),
            "opp_race": int(self.opp_race),
            "self_race": RACE_NAME_MAP.get(int(self.self_race), "Zerg").lower(),
            "opp_race_name": RACE_NAME_MAP.get(int(self.opp_race), "Terran").lower(),
            "map": self._last_map_name,
            "cmd_issued": bool(ex1.get("issued")),
            "p2_cmd_issued": bool(ex2.get("issued")),
            "ability_id": int(ex1.get("ability_id", 0)),
            "outcome": outcome,
            "match_mode": "selfplay",
            "minerals": ctx1.minerals,
            "army": ctx1.army_count,
            "workers": ctx1.workers,
            "killed": ctx1.killed_value,
            "opp_killed": ctx2.killed_value,
            "episode_stats": ep_stats,
            "frames_2d": frames_2d,
            "sc2_replay_bytes": sc2_replay_bytes,
        }
        return obs1, obs2, float(reward), done, info

    def close(self) -> None:
        for proc in (self._proc1, self._proc2):
            try:
                proc.close()
            except Exception:
                pass
        try:
            self._pool.shutdown(wait=False)
        except Exception:
            pass


def _get_rss_gb() -> float:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024**3)
    except Exception:
        return 0.0


def _worker_loop(
    worker_id: int,
    conn: Connection,
    model_cfg: SCMoEFormerConfig,
    wcfg: WorkerConfig,
) -> None:
    if wcfg.pin_cpu_affinity and hasattr(os, "sched_setaffinity"):
        cpu_count = os.cpu_count() or 1
        try:
            # Give self-play workers 2 cores so both SC2 binaries avoid fighting on 1 core
            if wcfg.match_mode == "selfplay" and cpu_count >= 4:
                c0 = (worker_id * 2) % cpu_count
                c1 = (worker_id * 2 + 1) % cpu_count
                os.sched_setaffinity(0, {c0, c1})
            else:
                os.sched_setaffinity(0, {worker_id % cpu_count})
        except OSError:
            pass

    def _spawn(attempt: int = 0) -> _MockSC2Instance | _PySC2BotInstance | _PySC2SelfPlayInstance:
        if wcfg.backend == "pysc2":
            if wcfg.match_mode == "selfplay":
                return _PySC2SelfPlayInstance(model_cfg, wcfg, worker_id, port_attempt=attempt)
            return _PySC2BotInstance(model_cfg, wcfg, worker_id)
        return _MockSC2Instance(model_cfg, wcfg, worker_id)

    env = None
    episodes_since_restart = 0
    restarts = 0

    def _safe_reset(
        self_race: Race | None = None,
        opp_race: Race | None = None,
    ) -> tuple[RawObservation, RawObservation | None]:
        nonlocal env, restarts, episodes_since_restart
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                if env is None:
                    env = _spawn(attempt=restarts + attempt)
                return env.reset(self_race=self_race, opp_race=opp_race)
            except Exception as exc:
                last_exc = exc
                restarts += 1
                episodes_since_restart = 0
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass
                    env = None
                time.sleep(0.5 + 0.5 * attempt)
        assert last_exc is not None
        raise last_exc

    try:
        # Mild stagger across 48 concurrent SC2 launches so 84 binaries don't stampede LAN join simultaneously
        if wcfg.backend == "pysc2" and worker_id > 0:
            time.sleep(min(4.0, (worker_id % 16) * 0.15))
        env = _spawn(attempt=0)
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                r1, r2 = (None, None)
                if isinstance(payload, tuple) and len(payload) == 2:
                    r1, r2 = payload
                obs1, obs2 = _safe_reset(self_race=r1, opp_race=r2)
                conn.send(("ok", (obs1, obs2)))
            elif cmd == "set_bot_difficulty":
                wcfg.bot_difficulty = int(payload)
                env.set_bot_difficulty(int(payload))
                conn.send(("ok", int(payload)))
            elif cmd == "step":
                if isinstance(payload, tuple) and len(payload) == 3:
                    a1, a2, smeta = payload
                elif isinstance(payload, tuple) and len(payload) == 2:
                    a1, a2, smeta = payload[0], payload[1], None
                else:
                    a1, a2, smeta = payload, None, None
                try:
                    obs1, obs2, reward, done, info = env.step(a1, a2, step_meta=smeta)
                except Exception as step_exc:
                    # Auto-recover from transient SC2 process crash without killing the whole training run!
                    restarts += 1
                    episodes_since_restart = 0
                    try:
                        env.close()
                    except Exception:
                        pass
                    env = None
                    obs1, obs2 = _safe_reset()
                    info = {
                        "crashed": True,
                        "crash_err": f"{type(step_exc).__name__}: {step_exc}",
                        "restarts": restarts,
                        "race": int(obs1.self_race),
                        "opp_race": int(obs1.opp_race),
                        "match_mode": wcfg.match_mode,
                        "outcome": "crash_reset",
                    }
                    conn.send(("ok", (obs1, obs2, 0.0, True, info)))
                    continue

                if done:
                    episodes_since_restart += 1
                    rss_gb = _get_rss_gb()
                    if episodes_since_restart >= wcfg.restart_episodes or rss_gb > wcfg.max_rss_gb:
                        env.close()
                        env = None
                        episodes_since_restart = 0
                        restarts += 1
                    obs1, obs2 = _safe_reset()
                info["restarts"] = restarts
                conn.send(("ok", (obs1, obs2, reward, done, info)))
            elif cmd == "close":
                env.close()
                conn.send(("ok", restarts))
                break
    except Exception as exc:
        conn.send(("err", f"{repr(exc)}\n{traceback.format_exc()[-400:]}"))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        conn.close()


class SC2WorkerPool:
    """Manages N parallel headless SC2 workers (supporting mixed Self-Play + Built-in Bot slots)."""

    def __init__(
        self,
        num_workers: int,
        model_cfg: SCMoEFormerConfig,
        wcfg: WorkerConfig,
        bot_worker_count: int = 0,
    ) -> None:
        self.num_workers = num_workers
        self.model_cfg = model_cfg
        self.wcfg = wcfg
        self.bot_worker_count = max(0, min(num_workers, int(bot_worker_count)))
        self.worker_modes: list[str] = []
        self._ctx = mp.get_context("spawn")
        self._parent_conns: list[Connection] = []
        self._procs: list[mp.Process] = []

        for wid in range(num_workers):
            # Last `bot_worker_count` workers run vs SC2 Built-in AI as objective Elo anchors
            mode = "bot" if wid >= (num_workers - self.bot_worker_count) else wcfg.match_mode
            self.worker_modes.append(mode)
            sub_wcfg = WorkerConfig(
                backend=wcfg.backend,
                match_mode=mode,
                map_names=wcfg.map_names,
                sc2_path=wcfg.sc2_path,
                bot_difficulty=wcfg.bot_difficulty,
                step_mul=wcfg.step_mul,
                base_port=wcfg.base_port,
                restart_episodes=wcfg.restart_episodes,
                max_episode_steps=wcfg.max_episode_steps,
                max_rss_gb=wcfg.max_rss_gb,
                shaping_coef=wcfg.shaping_coef,
                save_replay_dir=wcfg.save_replay_dir,
                save_2d_replay_dir=wcfg.save_2d_replay_dir,
                record_2d_every=wcfg.record_2d_every,
                balanced_races=wcfg.balanced_races,
                forbid_neutral_attack_hijack=wcfg.forbid_neutral_attack_hijack,
                pin_cpu_affinity=wcfg.pin_cpu_affinity,
                seed=wcfg.seed,
            )
            p_conn, c_conn = self._ctx.Pipe()
            proc = self._ctx.Process(
                target=_worker_loop,
                args=(wid, c_conn, model_cfg, sub_wcfg),
                daemon=True,
                name=f"sc2-{mode}-{wid}",
            )
            proc.start()
            c_conn.close()
            self._parent_conns.append(p_conn)
            self._procs.append(proc)

    def reset(self) -> tuple[list[RawObservation], list[RawObservation | None]]:
        for conn in self._parent_conns:
            conn.send(("reset", None))
        obs1_list: list[RawObservation] = []
        obs2_list: list[RawObservation | None] = []
        for conn in self._parent_conns:
            status, data = conn.recv()
            if status != "ok":
                raise RuntimeError(f"Worker reset failed: {data}")
            o1, o2 = data
            obs1_list.append(o1)
            obs2_list.append(o2)
        return obs1_list, obs2_list

    def set_bot_difficulty(self, new_difficulty: int) -> None:
        """Dynamically promotes all Built-in AI anchor workers to a higher SC2 difficulty tier."""
        for i, conn in enumerate(self._parent_conns):
            if self.worker_modes[i] == "bot":
                conn.send(("set_bot_difficulty", int(new_difficulty)))
                status, data = conn.recv()
                if status != "ok":
                    raise RuntimeError(f"Worker set_bot_difficulty failed: {data}")

    def step(
        self,
        actions_p1: list[dict[str, Any] | int],
        actions_p2: list[dict[str, Any] | int | None] | None = None,
        step_metas: list[dict[str, Any] | None] | None = None,
    ) -> tuple[list[RawObservation], list[RawObservation | None], np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if actions_p2 is None:
            actions_p2 = [None] * len(actions_p1)
        if step_metas is None:
            step_metas = [None] * len(actions_p1)
        for conn, a1, a2, sm in zip(self._parent_conns, actions_p1, actions_p2, step_metas):
            conn.send(("step", (a1, a2, sm)))
        obs1_list: list[RawObservation] = []
        obs2_list: list[RawObservation | None] = []
        rewards, dones, infos = [], [], []
        for conn in self._parent_conns:
            status, data = conn.recv()
            if status != "ok":
                raise RuntimeError(f"Worker step failed: {data}")
            o1, o2, r, d, info = data
            obs1_list.append(o1)
            obs2_list.append(o2)
            rewards.append(r)
            dones.append(d)
            infos.append(info)
        return obs1_list, obs2_list, np.asarray(rewards, dtype=np.float32), np.asarray(dones, dtype=bool), infos

    def close(self) -> int:
        total_restarts = 0
        for conn in self._parent_conns:
            try:
                conn.send(("close", None))
                status, data = conn.recv()
                if status == "ok":
                    total_restarts += int(data)
            except Exception:
                pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        for proc in self._procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
        self._parent_conns.clear()
        self._procs.clear()
        return total_restarts
