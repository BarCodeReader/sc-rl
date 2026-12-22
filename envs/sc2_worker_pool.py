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

# Standard 1v1 competitive melee maps (checked in priority order against installed SC2 Maps/)
PREFERRED_1V1_MAPS: tuple[str, ...] = (
    "Simple64",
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
)

RACE_NAME_MAP = {0: "Zerg", 1: "Terran", 2: "Protoss"}


@dataclass
class WorkerConfig:
    backend: str = "mock"  # "mock" | "pysc2"
    match_mode: str = "selfplay"  # "selfplay" (P1 vs P2 neural) | "bot" (P1 vs SC2 built-in AI)
    map_names: tuple[str, ...] = ("Simple64", "Catalyst", "Acropolis", "CyberForest")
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
    pin_cpu_affinity: bool = True
    seed: int = 42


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


def _query_available_abilities(controller: Any, obs_resp: Any, max_own_units: int = 256) -> Any:
    """Queries SC2 for exact currently available raw abilities of all own units in a single fast IPC."""
    from s2clientprotocol import query_pb2 as q_pb

    own_tags = [int(u.tag) for u in obs_resp.observation.raw_data.units if int(u.alliance) == 1][:max_own_units]
    if not own_tags:
        return None
    req = q_pb.RequestQuery(
        abilities=[q_pb.RequestQueryAvailableAbilities(unit_tag=t) for t in own_tags],
        ignore_resource_requirements=False,
    )
    try:
        return controller.query(req)
    except Exception:
        return None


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
    ctx_p2: LiveFrameContext | None = None,
    act_p2: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Captures a lightweight 2D tactical replay frame compatible with web/index.html Section 07."""
    own_pts, enemy_pts = [], []
    n_valid = len(ctx_p1.idx_to_tag)
    for i in range(n_valid):
        x = round(float(obs_p1.entity_xy[i, 0]), 3)
        y = round(float(obs_p1.entity_xy[i, 1]), 3)
        hp = round(float(obs_p1.entities[i, 4]), 2)
        fly = int(obs_p1.entities[i, 9] > 0.5)
        if ctx_p1.idx_alliance[i] == 1 and len(own_pts) < 60:
            own_pts.append([x, y, hp, fly])
        elif ctx_p1.idx_alliance[i] == 4 and len(enemy_pts) < 60:
            enemy_pts.append([x, y, hp, fly])
    sec = round(ctx_p1.game_loop / 22.4, 1)
    mm, ss = divmod(int(sec), 60)
    return {
        "t": ctx_p1.game_loop,
        "clock": f"{mm:02d}:{ss:02d}",
        "p1": {
            "minerals": ctx_p1.minerals,
            "vespene": ctx_p1.vespene,
            "food_used": ctx_p1.food_used,
            "food_cap": ctx_p1.food_cap,
            "workers": ctx_p1.workers,
            "army": ctx_p1.army_count,
            "killed": round(ctx_p1.killed_value, 0),
            "action_id": int((act_p1 or {}).get("action_type", 0)),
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
            }
            if ctx_p2 is not None
            else None
        ),
        "own": own_pts,
        "enemy": enemy_pts,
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
        r1, r2 = sample_matchup(self.rng)
        self.self_race = self_race if self_race is not None else r1
        self.opp_race = opp_race if opp_race is not None else r2
        self.step_idx = 0
        self.ep_len = int(self.rng.integers(32, 80))
        obs1 = make_synthetic_observation(self.cfg, self.self_race, self.opp_race, self.rng)
        obs2 = make_synthetic_observation(self.cfg, self.opp_race, self.self_race, self.rng) if self.is_selfplay else None
        return obs1, obs2

    def step(
        self,
        act_p1: dict[str, Any] | int,
        act_p2: dict[str, Any] | int | None = None,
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
        info = {
            "step": self.step_idx,
            "race": int(self.self_race),
            "opp_race": int(self.opp_race),
            "cmd_issued": a1 > 0,
            "outcome": ("victory" if reward > 0 else "defeat") if done else "",
            "match_mode": self.wcfg.match_mode,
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
        self._run_cfg = run_configs.get()
        self._proc = self._run_cfg.start(want_rgb=False, port=wcfg.base_port + worker_id * 4)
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

    def reset(self, self_race: Race | None = None, opp_race: Race | None = None) -> tuple[RawObservation, RawObservation | None]:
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
            local_map=sc_pb.LocalMap(map_path=str(map_path), map_data=self._map_bytes_cache[mp_key]),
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
        self.extractor = RawSC2Extractor(self.cfg, self.self_race, self.opp_race, map_w=map_w, map_h=map_h)
        self.step_idx = 0
        self._shaping_accum = 0.0
        self._prev_killed = 0.0
        self._prev_collected = 0.0

        obs_resp = self._ctrl.observe()
        avail = _query_available_abilities(self._ctrl, obs_resp, self.cfg.entity_max_count)
        obs1, ctx1 = self.extractor.extract_live(obs_resp, avail, self._catalog, executed_last_action=0)
        self.last_ctx = ctx1
        return obs1, None

    def step(
        self,
        act_p1: dict[str, Any] | int,
        act_p2: dict[str, Any] | int | None = None,
    ) -> tuple[RawObservation, RawObservation | None, float, bool, dict[str, Any]]:
        _ = act_p2
        assert self.extractor is not None and self.last_ctx is not None
        act_dict = act_p1 if isinstance(act_p1, dict) else {"action_type": int(act_p1)}
        cmd_spec, exec_info = translate_action_to_sc2_command(act_dict, self.last_ctx, self._catalog, self.cfg)
        proto_act = _pack_command_to_proto(cmd_spec)
        if proto_act is not None:
            self._ctrl.act(proto_act)

        self._ctrl.step(self.wcfg.step_mul)
        obs_resp = self._ctrl.observe()
        self.step_idx += 1

        avail = _query_available_abilities(self._ctrl, obs_resp, self.cfg.entity_max_count)
        executed_aid = int(act_dict.get("action_type", 0)) if exec_info.get("issued") else 0
        obs1, ctx1 = self.extractor.extract_live(obs_resp, avail, self._catalog, executed_last_action=executed_aid)
        self.last_ctx = ctx1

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

        if done:
            self.ep_count += 1
            term_r, outcome = _compute_terminal_reward(obs_resp, player_id=1)
            reward += term_r

        info = {
            "step": self.step_idx,
            "race": int(self.self_race),
            "opp_race": int(self.opp_race),
            "map": self._last_map_name,
            "cmd_issued": bool(exec_info.get("issued")),
            "ability_id": int(exec_info.get("ability_id", 0)),
            "outcome": outcome,
            "match_mode": "bot",
            "minerals": ctx1.minerals,
            "army": ctx1.army_count,
            "workers": ctx1.workers,
            "killed": ctx1.killed_value,
        }
        return obs1, None, float(reward), done, info

    def close(self) -> None:
        try:
            self._proc.close()
        except Exception:
            pass


class _PySC2SelfPlayInstance:
    """TRUE 2-Player Headless SC2 LAN Self-Play (Player 1 Main Policy vs Player 2 PFSP Opponent Policy)."""

    def __init__(self, cfg: SCMoEFormerConfig, wcfg: WorkerConfig, worker_id: int) -> None:
        from pysc2 import run_configs

        self.cfg = cfg
        self.wcfg = wcfg
        self.worker_id = worker_id
        self.rng = np.random.default_rng(wcfg.seed + worker_id * 9973)
        self.sc2_root, self.map_paths = discover_sc2_root_and_maps(wcfg.sc2_path, wcfg.map_names)
        if self.sc2_root is None or not self.map_paths:
            raise RuntimeError(
                f"Cannot launch SC2 Self-Play worker: sc2_root={self.sc2_root}, maps={len(self.map_paths)}."
            )
        os.environ["SC2PATH"] = str(self.sc2_root)
        self._run_cfg = run_configs.get()
        # Reserve 10 isolated localhost ports per self-play worker (2 SC2 procs + 6 LAN game ports)
        pbase = wcfg.base_port + worker_id * 10
        self._port_p1 = pbase
        self._port_p2 = pbase + 1
        self._server_game_port = pbase + 2
        self._server_base_port = pbase + 3
        self._c1_game_port = pbase + 4
        self._c1_base_port = pbase + 5
        self._c2_game_port = pbase + 6
        self._c2_base_port = pbase + 7

        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        f1 = self._pool.submit(self._run_cfg.start, want_rgb=False, port=self._port_p1)
        f2 = self._pool.submit(self._run_cfg.start, want_rgb=False, port=self._port_p2)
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
        self._recording_2d = False
        self._frames_2d: list[dict[str, Any]] = []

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
            local_map=sc_pb.LocalMap(map_path=str(map_path), map_data=self._map_bytes_cache[mp_key]),
            realtime=False,
        )
        create.player_setup.add(type=sc_pb.Participant)
        create.player_setup.add(type=sc_pb.Participant)
        self._ctrl1.create_game(create)

        def _make_join(race: Race) -> Any:
            j = sc_pb.RequestJoinGame(
                race=_race_to_sc2_proto(race),
                options=self._iface,
                shared_port=self._server_game_port + 20000,
                server_ports=sc_pb.PortSet(game_port=self._server_game_port, base_port=self._server_base_port),
            )
            j.client_ports.add(game_port=self._c1_game_port, base_port=self._c1_base_port)
            j.client_ports.add(game_port=self._c2_game_port, base_port=self._c2_base_port)
            return j

        j1 = self._pool.submit(self._ctrl1.join_game, _make_join(self.self_race))
        j2 = self._pool.submit(self._ctrl2.join_game, _make_join(self.opp_race))
        j1.result()
        j2.result()

        if not self._catalog_loaded:
            try:
                self._catalog = SC2AbilityCatalog.from_response_data(self._ctrl1.data_raw())
            except Exception:
                self._catalog = SC2AbilityCatalog()
            self._catalog_loaded = True

        gi = self._ctrl1.game_info()
        map_w = float(gi.start_raw.map_size.x or 200.0)
        map_h = float(gi.start_raw.map_size.y or 200.0)
        self.ext1 = RawSC2Extractor(self.cfg, self.self_race, self.opp_race, map_w=map_w, map_h=map_h)
        self.ext2 = RawSC2Extractor(self.cfg, self.opp_race, self.self_race, map_w=map_w, map_h=map_h)
        self.step_idx = 0
        self._shaping_accum = 0.0
        self._prev_k1 = 0.0
        self._prev_k2 = 0.0
        self._recording_2d = (
            self.worker_id == 0
            and bool(self.wcfg.save_2d_replay_dir)
            and (self.ep_count % max(1, self.wcfg.record_2d_every) == 0)
        )
        self._frames_2d = []

        def _obs_pair(ctrl: Any, ext: RawSC2Extractor) -> tuple[RawObservation, LiveFrameContext]:
            resp = ctrl.observe()
            av = _query_available_abilities(ctrl, resp, self.cfg.entity_max_count)
            return ext.extract_live(resp, av, self._catalog, executed_last_action=0)

        f1 = self._pool.submit(_obs_pair, self._ctrl1, self.ext1)
        f2 = self._pool.submit(_obs_pair, self._ctrl2, self.ext2)
        obs1, self.ctx1 = f1.result()
        obs2, self.ctx2 = f2.result()
        return obs1, obs2

    def step(
        self,
        act_p1: dict[str, Any] | int,
        act_p2: dict[str, Any] | int | None = None,
    ) -> tuple[RawObservation, RawObservation, float, bool, dict[str, Any]]:
        assert self.ext1 is not None and self.ext2 is not None and self.ctx1 is not None and self.ctx2 is not None
        d1 = act_p1 if isinstance(act_p1, dict) else {"action_type": int(act_p1)}
        d2 = act_p2 if isinstance(act_p2, dict) else ({"action_type": int(act_p2)} if act_p2 is not None else {"action_type": 0})

        cmd1, ex1 = translate_action_to_sc2_command(d1, self.ctx1, self._catalog, self.cfg)
        cmd2, ex2 = translate_action_to_sc2_command(d2, self.ctx2, self._catalog, self.cfg)
        p1_act = _pack_command_to_proto(cmd1)
        p2_act = _pack_command_to_proto(cmd2)

        def _step_one(ctrl: Any, ext: RawSC2Extractor, p_act: Any, ex_aid: int) -> tuple[Any, RawObservation, LiveFrameContext]:
            if p_act is not None:
                ctrl.act(p_act)
            ctrl.step(self.wcfg.step_mul)
            resp = ctrl.observe()
            av = _query_available_abilities(ctrl, resp, self.cfg.entity_max_count)
            ob, ctx = ext.extract_live(resp, av, self._catalog, executed_last_action=ex_aid)
            return resp, ob, ctx

        aid1 = int(d1.get("action_type", 0)) if ex1.get("issued") else 0
        aid2 = int(d2.get("action_type", 0)) if ex2.get("issued") else 0
        f1 = self._pool.submit(_step_one, self._ctrl1, self.ext1, p1_act, aid1)
        f2 = self._pool.submit(_step_one, self._ctrl2, self.ext2, p2_act, aid2)
        resp1, obs1, ctx1 = f1.result()
        resp2, obs2, ctx2 = f2.result()
        self.ctx1, self.ctx2 = ctx1, ctx2
        self.step_idx += 1

        if self._recording_2d and (self.step_idx % 4 == 0 or len(self._frames_2d) < 2) and len(self._frames_2d) < 300:
            self._frames_2d.append(_snapshot_2d_frame(obs1, ctx1, d1, ctx2, d2))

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

        replay_2d_path = ""
        if done:
            self.ep_count += 1
            term_r, outcome = _compute_terminal_reward(resp1, player_id=1, ctx_p1=ctx1, ctx_p2=ctx2)
            reward += term_r
            if self._recording_2d and self._frames_2d and self.wcfg.save_2d_replay_dir:
                try:
                    out_dir = Path(self.wcfg.save_2d_replay_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    r1_n = RACE_NAME_MAP.get(int(self.self_race), "Zerg")
                    r2_n = RACE_NAME_MAP.get(int(self.opp_race), "Terran")
                    fname = f"selfplay_ep{self.ep_count:04d}_{r1_n[0]}v{r2_n[0]}_{outcome}.json"
                    payload = {
                        "matchup": f"{r1_n[0]}v{r2_n[0]}",
                        "p1_race": r1_n,
                        "p2_race": r2_n,
                        "map": self._last_map_name,
                        "outcome": outcome,
                        "reward": round(float(term_r), 3),
                        "steps": self.step_idx,
                        "frames": self._frames_2d,
                    }
                    dst = out_dir / fname
                    dst.write_text(json.dumps(payload, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
                    replay_2d_path = str(dst)
                except Exception:
                    pass
            if self.wcfg.save_replay_dir and self.worker_id == 0 and (self.ep_count % max(1, self.wcfg.record_2d_every) == 0):
                try:
                    rp_dir = Path(self.wcfg.save_replay_dir)
                    rp_dir.mkdir(parents=True, exist_ok=True)
                    rp_bytes = self._ctrl1.save_replay()
                    if rp_bytes:
                        (rp_dir / f"selfplay_ep{self.ep_count:04d}_{outcome}.SC2Replay").write_bytes(rp_bytes)
                except Exception:
                    pass

        info = {
            "step": self.step_idx,
            "race": int(self.self_race),
            "opp_race": int(self.opp_race),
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
            "replay_2d_path": replay_2d_path,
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

    def _spawn() -> _MockSC2Instance | _PySC2BotInstance | _PySC2SelfPlayInstance:
        if wcfg.backend == "pysc2":
            if wcfg.match_mode == "selfplay":
                return _PySC2SelfPlayInstance(model_cfg, wcfg, worker_id)
            return _PySC2BotInstance(model_cfg, wcfg, worker_id)
        return _MockSC2Instance(model_cfg, wcfg, worker_id)

    env = _spawn()
    episodes_since_restart = 0
    restarts = 0

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                r1, r2 = (None, None)
                if isinstance(payload, tuple) and len(payload) == 2:
                    r1, r2 = payload
                obs1, obs2 = env.reset(self_race=r1, opp_race=r2)
                conn.send(("ok", (obs1, obs2)))
            elif cmd == "step":
                if isinstance(payload, tuple) and len(payload) == 2:
                    a1, a2 = payload
                else:
                    a1, a2 = payload, None
                try:
                    obs1, obs2, reward, done, info = env.step(a1, a2)
                except Exception as step_exc:
                    # Auto-recover from transient SC2 process crash without killing the whole training run!
                    restarts += 1
                    episodes_since_restart = 0
                    try:
                        env.close()
                    except Exception:
                        pass
                    env = _spawn()
                    obs1, obs2 = env.reset()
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
                        env = _spawn()
                        episodes_since_restart = 0
                        restarts += 1
                    obs1, obs2 = env.reset()
                info["restarts"] = restarts
                conn.send(("ok", (obs1, obs2, reward, done, info)))
            elif cmd == "close":
                env.close()
                conn.send(("ok", restarts))
                break
    except Exception as exc:
        conn.send(("err", f"{repr(exc)}\n{traceback.format_exc()[-400:]}"))
    finally:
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

    def step(
        self,
        actions_p1: list[dict[str, Any] | int],
        actions_p2: list[dict[str, Any] | int | None] | None = None,
    ) -> tuple[list[RawObservation], list[RawObservation | None], np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if actions_p2 is None:
            actions_p2 = [None] * len(actions_p1)
        for conn, a1, a2 in zip(self._parent_conns, actions_p1, actions_p2):
            conn.send(("step", (a1, a2)))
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
