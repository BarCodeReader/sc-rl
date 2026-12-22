"""Real StarCraft II Raw Observation & Action Extractor for SC-MoE-Former.

Converts `s2clientprotocol.sc2api_pb2.ResponseObservation` (from live SC2.4.10 or .SC2Replay)
directly into the exact tensors expected by `SC-MoE-Former`:
  - scalar (128,) float16: economy, supply, larva/warp, tech counts, cumulative scouted enemy types
  - spatial (24, 64, 64) float16: minimap layers + rasterized unit-density channels
  - entities (N_e, 64) float16 + entity_xy (N_e, 2) float16 + entity_mask (N_e,) bool
  - privileged_state (128,) float16: full fog-free stats for Asymmetric Critic
  - 6-step factorized player action + legal action masks (aligned with 564-action race partitions)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from common.models.config import SCMoEFormerConfig
from envs.protocol import RACE_ACTION_SLICES, Race, RawObservation, build_race_static_action_mask


# SC2 AbilityData.Target enum values (s2clientprotocol/data_pb2.py)
TARGET_NONE = 1
TARGET_POINT = 2
TARGET_UNIT = 3
TARGET_POINT_OR_UNIT = 4
TARGET_POINT_OR_NONE = 5


@dataclass
class SC2AbilityMeta:
    ability_id: int
    target_type: int = TARGET_NONE
    remaps_to: int = 0
    name: str = ""
    is_building: bool = False


TOWNHALL_UNIT_NAMES = {
    "Hatchery", "Lair", "Hive",
    "CommandCenter", "OrbitalCommand", "PlanetaryFortress", "CommandCenterFlying", "OrbitalCommandFlying",
    "Nexus",
}


class SC2AbilityCatalog:
    """Static ability & unit-type metadata loaded once from SC2 `controller.data_raw()`."""

    def __init__(self) -> None:
        self.by_id: dict[int, SC2AbilityMeta] = {}
        self.unit_names: dict[int, str] = {}

    @classmethod
    def from_response_data(cls, data_resp: Any) -> "SC2AbilityCatalog":
        cat = cls()
        if data_resp is None:
            return cat
        for ab in getattr(data_resp, "abilities", []):
            aid = int(getattr(ab, "ability_id", 0))
            if aid <= 0:
                continue
            target_type = int(getattr(ab, "target", TARGET_NONE) or TARGET_NONE)
            remaps_to = int(getattr(ab, "remaps_to_ability_id", 0) or 0)
            name = str(getattr(ab, "link_name", "") or getattr(ab, "button_name", "") or f"ab_{aid}")
            is_building = bool(getattr(ab, "is_building", False))
            cat.by_id[aid] = SC2AbilityMeta(
                ability_id=aid,
                target_type=target_type,
                remaps_to=remaps_to,
                name=name,
                is_building=is_building,
            )
        for u in getattr(data_resp, "units", []):
            uid = int(getattr(u, "unit_id", 0))
            uname = str(getattr(u, "name", "") or "")
            if uid > 0 and uname:
                cat.unit_names[uid] = uname
        return cat

    def get(self, ability_id: int) -> SC2AbilityMeta:
        meta = self.by_id.get(int(ability_id))
        if meta is not None:
            return meta
        return SC2AbilityMeta(ability_id=int(ability_id), target_type=TARGET_POINT_OR_UNIT)

    def unit_name(self, unit_type_id: int) -> str:
        return self.unit_names.get(int(unit_type_id), f"Unit_{int(unit_type_id)}")


@dataclass
class LiveFrameContext:
    """Per-step live SC2 lookup tables enabling exact reverse translation of 6-head model actions."""

    map_w: float
    map_h: float
    idx_to_tag: list[int]
    idx_is_own: list[bool]
    idx_xy_world: list[tuple[float, float]]
    idx_alliance: list[int]
    idx_is_geyser: list[bool] = field(default_factory=list)
    action_id_to_candidates: dict[int, list[tuple[int, set[int]]]] = field(default_factory=dict)
    game_loop: int = 0
    minerals: int = 0
    vespene: int = 0
    food_used: int = 0
    food_cap: int = 0
    army_count: int = 0
    workers: int = 0
    killed_value: float = 0.0
    lost_value: float = 0.0
    collected_value: float = 0.0
    townhall_count: int = 0
    own_unit_counts: dict[str, int] = field(default_factory=dict)


class RawSC2Extractor:
    """Stateful per-episode extractor (tracks cumulative scouted enemy tech across the match)."""

    def __init__(self, cfg: SCMoEFormerConfig, self_race: Race, opp_race: Race, map_w: float = 200.0, map_h: float = 200.0) -> None:
        self.cfg = cfg
        self.self_race = self_race
        self.opp_race = opp_race
        self.map_w = max(1.0, float(map_w))
        self.map_h = max(1.0, float(map_h))
        self.static_action_mask = build_race_static_action_mask(self_race, cfg.num_action_types)
        self.seen_enemy_types = np.zeros(32, dtype=np.float32)
        self.last_action_type = 0
        self.last_step_loop = 0

    def _map_ability_to_action_id(self, ability_id: int) -> int:
        """Deterministically maps SC2 raw ability_id into legal [0..63] shared or race slice."""
        if ability_id <= 0:
            return 0
        # Universal movement/attack/harvest abilities map into shared slice [1..63]
        if ability_id in (1, 4, 16, 17, 18, 23, 295, 298, 299, 3665, 3674):
            return 1 + (ability_id % 63)
        r_slice = RACE_ACTION_SLICES.get(self.self_race, slice(64, 230))
        span = r_slice.stop - r_slice.start
        return r_slice.start + (int(ability_id) % span)

    def extract_step(self, obs_resp: Any, action_resp: Any | None = None) -> dict[str, np.ndarray]:
        """Extracts one frame's observation, masks, and executed player action from ResponseObservation.

        For strictly causal replay decoding, pass `obs_resp=obs_prev` (state BEFORE action) and
        `action_resp=obs_curr` (containing `actions` executed during the step from obs_prev -> obs_curr).
        """
        cfg = self.cfg
        obs = obs_resp.observation
        pc = obs.player_common
        game_loop = int(obs.game_loop)
        raw_units = list(obs.raw_data.units)

        # Sort units by priority: own units first, then enemy, then neutral/minerals
        raw_units.sort(key=lambda u: (0 if u.alliance == 1 else (1 if u.alliance == 4 else 2), u.tag))
        raw_units = raw_units[: cfg.entity_max_count]

        n_e = cfg.entity_max_count
        entities = np.zeros((n_e, cfg.entity_dim), dtype=np.float32)
        entity_xy = np.zeros((n_e, 2), dtype=np.float32)
        entity_mask = np.zeros(n_e, dtype=bool)
        selected_units_mask = np.zeros(n_e, dtype=bool)
        target_unit_mask = np.zeros(n_e, dtype=bool)

        spatial = np.zeros((cfg.spatial_channels, cfg.spatial_size, cfg.spatial_size), dtype=np.float32)
        own_type_hist = np.zeros(32, dtype=np.float32)
        enemy_visible_hist = np.zeros(32, dtype=np.float32)
        tag_to_idx: dict[int, int] = {}

        s_size = cfg.spatial_size
        for idx, u in enumerate(raw_units):
            tag_to_idx[int(u.tag)] = idx
            entity_mask[idx] = True
            target_unit_mask[idx] = True
            if u.alliance == 1:
                selected_units_mask[idx] = True

            nx = float(np.clip(u.pos.x / self.map_w, 0.0, 0.9999))
            ny = float(np.clip(u.pos.y / self.map_h, 0.0, 0.9999))
            entity_xy[idx, 0] = nx
            entity_xy[idx, 1] = ny

            # Structured 64-dim entity features
            utype = int(u.unit_type)
            bucket = utype % 32
            hp_max = max(1.0, float(u.health_max))
            sh_max = max(1.0, float(u.shield_max))
            en_max = max(1.0, float(u.energy_max))
            entities[idx, 0] = math.log1p(utype) / 8.0
            entities[idx, 1] = float(u.alliance == 1)
            entities[idx, 2] = float(u.alliance == 4)
            entities[idx, 3] = float(u.alliance == 3)
            entities[idx, 4] = float(u.health) / hp_max
            entities[idx, 5] = math.log1p(float(u.health)) / 8.0
            entities[idx, 6] = float(u.shield) / sh_max
            entities[idx, 7] = float(u.energy) / en_max
            entities[idx, 8] = float(u.build_progress)
            entities[idx, 9] = float(u.is_flying)
            entities[idx, 10] = float(u.is_burrowed)
            entities[idx, 11] = float(u.cloak > 0)
            # Zero out human-UI mouse selection (`u.is_selected`): live Raw API never selects units
            # (always 0), so keeping it in replays leaks upcoming commands and breaks Sim2Real transfer!
            entities[idx, 12] = 0.0
            entities[idx, 13] = float(u.weapon_cooldown) / 50.0
            entities[idx, 14] = float(u.assigned_harvesters) / 24.0
            entities[idx, 15] = float(u.ideal_harvesters) / 24.0
            entities[idx, 16] = float(len(u.orders)) / 5.0
            entities[idx, 17] = math.cos(float(u.facing))
            entities[idx, 18] = math.sin(float(u.facing))
            entities[idx, 19] = float(u.mineral_contents) / 1800.0
            entities[idx, 20] = float(u.vespene_contents) / 2500.0
            entities[idx, 21] = float(u.cargo_space_taken) / 8.0
            entities[idx, 32 + bucket] = 1.0  # hashed unit-type one-hot

            if u.alliance == 1:
                own_type_hist[bucket] += 1.0
            elif u.alliance == 4:
                enemy_visible_hist[bucket] += 1.0
                self.seen_enemy_types[bucket] = 1.0

            # Rasterize unit density onto 64x64 spatial channels
            gx = min(s_size - 1, int(nx * s_size))
            gy = min(s_size - 1, int(ny * s_size))
            if u.alliance == 1:
                ch = 1 if u.is_flying else 0
                spatial[ch, gy, gx] = min(1.0, spatial[ch, gy, gx] + 0.2)
                spatial[2, gy, gx] = max(spatial[2, gy, gx], float(u.health) / hp_max)
            elif u.alliance == 4:
                ch = 4 if u.is_flying else 3
                spatial[ch, gy, gx] = min(1.0, spatial[ch, gy, gx] + 0.2)
                spatial[5, gy, gx] = max(spatial[5, gy, gx], float(u.health) / hp_max)
            else:
                spatial[6, gy, gx] = min(1.0, spatial[6, gy, gx] + 0.25)  # minerals/vespene/neutral

        # Unpack feature_minimap layers when present into channels [8..15]
        fm = getattr(obs, "feature_layer_data", None)
        if fm is not None and fm.HasField("minimap_renders"):
            mr = fm.minimap_renders
            for ch_i, attr in enumerate(("height_map", "visibility_map", "creep", "player_relative", "alerts", "pathable", "buildable")):
                if mr.HasField(attr):
                    layer = getattr(mr, attr)
                    if layer.bits_per_pixel == 8 and len(layer.data) == s_size * s_size:
                        arr = np.frombuffer(layer.data, dtype=np.uint8).reshape(s_size, s_size).astype(np.float32) / 255.0
                        spatial[8 + ch_i] = arr

        # Scalar vector (128,)
        scalar = np.zeros(cfg.scalar_dim, dtype=np.float32)
        scalar[0] = math.log1p(max(0, pc.minerals)) / 10.0
        scalar[1] = math.log1p(max(0, pc.vespene)) / 10.0
        scalar[2] = float(pc.food_used) / 200.0
        scalar[3] = float(pc.food_cap) / 200.0
        scalar[4] = float(pc.food_army) / 200.0
        scalar[5] = float(pc.food_workers) / 100.0
        scalar[6] = float(pc.idle_worker_count) / 20.0
        scalar[7] = float(pc.army_count) / 100.0
        scalar[8] = float(pc.warp_gate_count) / 20.0
        scalar[9] = float(pc.larva_count) / 30.0
        scalar[10] = float(game_loop) / (22.4 * 1200.0)  # normalized by 20 min
        scalar[11] = float(self.last_action_type) / float(cfg.num_action_types)
        scalar[16:48] = np.log1p(own_type_hist) / 4.0
        scalar[48:80] = np.log1p(enemy_visible_hist) / 4.0
        scalar[80:112] = self.seen_enemy_types  # cumulative scouting memory!

        # Privileged state (128,)
        privileged = scalar.copy()
        if obs.HasField("score"):
            sd = obs.score.score_details
            privileged[112] = math.log1p(max(0.0, float(sd.collected_minerals))) / 12.0
            privileged[113] = math.log1p(max(0.0, float(sd.collected_vespene))) / 12.0
            privileged[114] = float(sd.collection_rate_minerals) / 3000.0
            privileged[115] = float(sd.collection_rate_vespene) / 1500.0
            privileged[116] = math.log1p(max(0.0, float(sd.killed_value_units))) / 12.0
            privileged[117] = math.log1p(max(0.0, float(sd.killed_value_structures))) / 12.0

        # Extract executed human raw action (defaults to no-op if none issued this step)
        act_type = 0
        act_delay = min(cfg.num_delays - 1, max(0, game_loop - self.last_step_loop))
        act_queued = 0
        act_selected = np.full(cfg.selected_units_max_k, n_e, dtype=np.int32)
        act_target_unit = 0
        act_xy_coarse = 0
        act_xy_fine = 0

        act_src = action_resp if action_resp is not None else obs_resp
        for action in act_src.actions:
            if not action.HasField("action_raw"):
                continue
            ar = action.action_raw
            if not ar.HasField("unit_command"):
                continue
            uc = ar.unit_command
            act_type = self._map_ability_to_action_id(int(uc.ability_id))
            act_queued = 1 if uc.queue_command else 0

            picked = []
            for tag in uc.unit_tags:
                if int(tag) in tag_to_idx:
                    picked.append(tag_to_idx[int(tag)])
                    if len(picked) >= cfg.selected_units_max_k:
                        break
            for k_i, u_idx in enumerate(picked):
                act_selected[k_i] = u_idx

            if uc.HasField("target_unit_tag") and int(uc.target_unit_tag) in tag_to_idx:
                act_target_unit = tag_to_idx[int(uc.target_unit_tag)]
            if uc.HasField("target_world_space_pos"):
                tx = int(np.clip(uc.target_world_space_pos.x / self.map_w, 0.0, 0.9999) * s_size)
                ty = int(np.clip(uc.target_world_space_pos.y / self.map_h, 0.0, 0.9999) * s_size)
                cx, cy = tx // cfg.vit_patch_size, ty // cfg.vit_patch_size
                fx, fy = tx % cfg.vit_patch_size, ty % cfg.vit_patch_size
                act_xy_coarse = cy * cfg.coarse_grid_size + cx
                act_xy_fine = fy * cfg.fine_grid_size + fx
            break  # Take primary raw command per agent step

        self.last_action_type = act_type
        self.last_step_loop = game_loop

        action_mask = self.static_action_mask.copy()
        action_mask[act_type] = True  # Guarantee observed human action is legal

        return {
            "scalar": scalar.astype(np.float16),
            "spatial": spatial.astype(np.float16),
            "entities": entities.astype(np.float16),
            "entity_xy": entity_xy.astype(np.float16),
            "entity_mask": entity_mask,
            "privileged_state": privileged.astype(np.float16),
            "self_race": np.int8(int(self.self_race)),
            "opp_race": np.int8(int(self.opp_race)),
            "action_type_mask": action_mask,
            "selected_units_mask": selected_units_mask,
            "target_unit_mask": target_unit_mask,
            "target_xy_coarse_mask": np.ones(cfg.num_spatial_tokens, dtype=bool),
            "act_type": np.int32(act_type),
            "act_delay": np.int32(act_delay),
            "act_queued": np.int32(act_queued),
            "act_selected_units": act_selected,
            "act_target_unit": np.int32(act_target_unit),
            "act_target_xy_coarse": np.int32(act_xy_coarse),
            "act_target_xy_fine": np.int32(act_xy_fine),
        }

    def extract_live(
        self,
        obs_resp: Any,
        avail_abilities_resp: Any | None = None,
        catalog: SC2AbilityCatalog | None = None,
        executed_last_action: int | None = None,
        rep_tag_to_group: dict[int, list[int]] | None = None,
    ) -> tuple[RawObservation, LiveFrameContext]:
        """Extracts a live SC2 RawObservation + exact dynamic legal action mask & reverse-mapping context."""
        if executed_last_action is not None:
            self.last_action_type = int(executed_last_action)
        prev_act = self.last_action_type
        step_dict = self.extract_step(obs_resp)
        # Preserve the agent's own last action rather than empty obs_resp.actions
        self.last_action_type = prev_act
        step_dict["scalar"][11] = np.float16(float(prev_act) / float(self.cfg.num_action_types))

        obs = obs_resp.observation
        pc = obs.player_common
        raw_units = list(obs.raw_data.units)
        raw_units.sort(key=lambda u: (0 if u.alliance == 1 else (1 if u.alliance == 4 else 2), u.tag))
        raw_units = raw_units[: self.cfg.entity_max_count]

        idx_to_tag: list[int] = []
        idx_is_own: list[bool] = []
        idx_xy_world: list[tuple[float, float]] = []
        idx_alliance: list[int] = []
        idx_is_geyser: list[bool] = []
        own_unit_counts: dict[str, int] = {}
        townhall_count = 0
        for u in raw_units:
            idx_to_tag.append(int(u.tag))
            is_own = int(u.alliance) == 1
            idx_is_own.append(is_own)
            idx_xy_world.append((float(u.pos.x), float(u.pos.y)))
            idx_alliance.append(int(u.alliance))
            uname = catalog.unit_name(int(u.unit_type)) if catalog is not None else ""
            is_geyser = int(u.alliance) == 3 and (
                float(getattr(u, "vespene_contents", 0.0)) > 0.0 or ("geyser" in uname.lower())
            )
            idx_is_geyser.append(is_geyser)
            if is_own and catalog is not None:
                own_unit_counts[uname] = own_unit_counts.get(uname, 0) + 1
                if uname in TOWNHALL_UNIT_NAMES:
                    townhall_count += 1

        # Build exact dynamic legal action mask & reverse lookup from SC2 available abilities query
        action_mask = np.zeros(self.cfg.num_action_types, dtype=bool)
        action_mask[0] = True  # NO-OP always legal
        bucket_to_ab_tags: dict[int, dict[int, set[int]]] = {}

        if avail_abilities_resp is not None:
            for unit_ab in getattr(avail_abilities_resp, "abilities", []):
                utag = int(getattr(unit_ab, "unit_tag", 0))
                if utag <= 0:
                    continue
                target_tags = rep_tag_to_group.get(utag, [utag]) if rep_tag_to_group else [utag]
                for ab in getattr(unit_ab, "abilities", []):
                    raw_aid = int(getattr(ab, "ability_id", 0))
                    if raw_aid <= 0:
                        continue
                    # Register both raw ability_id and canonical remapped id (matches replay encoding)
                    mapped_keys = {self._map_ability_to_action_id(raw_aid)}
                    if catalog is not None:
                        meta = catalog.by_id.get(raw_aid)
                        if meta is not None and meta.remaps_to > 0:
                            mapped_keys.add(self._map_ability_to_action_id(meta.remaps_to))
                    for act_id in mapped_keys:
                        if 0 < act_id < self.cfg.num_action_types and self.static_action_mask[act_id]:
                            action_mask[act_id] = True
                            bucket_to_ab_tags.setdefault(act_id, {}).setdefault(raw_aid, set()).update(target_tags)

        action_id_to_candidates: dict[int, list[tuple[int, set[int]]]] = {
            act_id: [(ab_id, tags) for ab_id, tags in ab_map.items()]
            for act_id, ab_map in bucket_to_ab_tags.items()
        }

        killed_val = 0.0
        lost_val = 0.0
        collected_val = 0.0
        if obs.HasField("score"):
            sd = obs.score.score_details
            killed_val = float(sd.killed_value_units) + float(sd.killed_value_structures)
            lost_val = float(getattr(sd, "lost_value_units", 0.0)) + float(getattr(sd, "lost_value_structures", 0.0))
            collected_val = float(sd.collected_minerals) + float(sd.collected_vespene)

        ctx = LiveFrameContext(
            map_w=self.map_w,
            map_h=self.map_h,
            idx_to_tag=idx_to_tag,
            idx_is_own=idx_is_own,
            idx_xy_world=idx_xy_world,
            idx_alliance=idx_alliance,
            idx_is_geyser=idx_is_geyser,
            action_id_to_candidates=action_id_to_candidates,
            game_loop=int(obs.game_loop),
            minerals=int(pc.minerals),
            vespene=int(pc.vespene),
            food_used=int(pc.food_used),
            food_cap=int(pc.food_cap),
            army_count=int(pc.army_count),
            workers=int(pc.food_workers),
            killed_value=killed_val,
            lost_value=lost_val,
            collected_value=collected_val,
            townhall_count=townhall_count,
            own_unit_counts=own_unit_counts,
        )

        # Keep float16 native precision (100% identical to SL shards) to halve mp.Pipe IPC overhead
        raw_obs = RawObservation(
            scalar=step_dict["scalar"],
            spatial=step_dict["spatial"],
            entities=step_dict["entities"],
            entity_xy=step_dict["entity_xy"],
            entity_mask=step_dict["entity_mask"],
            self_race=int(self.self_race),
            opp_race=int(self.opp_race),
            action_type_mask=action_mask,
            selected_units_mask=step_dict["selected_units_mask"],
            target_unit_mask=step_dict["target_unit_mask"],
            target_xy_coarse_mask=step_dict["target_xy_coarse_mask"],
            privileged_state=step_dict["privileged_state"],
        )
        return raw_obs, ctx


def decode_target_xy_world(
    coarse_idx: int,
    fine_idx: int,
    cfg: SCMoEFormerConfig,
    map_w: float,
    map_h: float,
) -> tuple[float, float]:
    """Decodes (target_xy_coarse, target_xy_fine) back into SC2 world coordinates (x, y)."""
    cg = max(1, cfg.coarse_grid_size)
    fg = max(1, cfg.fine_grid_size)
    cx = int(coarse_idx) % cg
    cy = int(coarse_idx) // cg
    fx = int(fine_idx) % fg
    fy = int(fine_idx) // fg
    gx = min(cfg.spatial_size - 1, cx * cfg.vit_patch_size + fx)
    gy = min(cfg.spatial_size - 1, cy * cfg.vit_patch_size + fy)
    wx = ((gx + 0.5) / float(cfg.spatial_size)) * float(map_w)
    wy = ((gy + 0.5) / float(cfg.spatial_size)) * float(map_h)
    return float(np.clip(wx, 0.5, max(1.0, map_w - 0.5))), float(np.clip(wy, 0.5, max(1.0, map_h - 0.5)))


def translate_action_to_sc2_command(
    action_dict: dict[str, Any],
    frame_ctx: LiveFrameContext,
    catalog: SC2AbilityCatalog,
    cfg: SCMoEFormerConfig,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Translates a 6-head SC-MoE-Former action dict into a concrete SC2 Raw UnitCommand spec.

    Returns (cmd_spec_or_None, exec_info). Kept protobuf-agnostic so it can be unit-tested
    without pysc2/s2clientprotocol installed, and trivially packed into sc_pb.Action on Linux.
    """
    act_type = int(action_dict.get("action_type", 0))
    if act_type <= 0:
        return None, {"issued": False, "reason": "noop", "ability_id": 0}

    candidates = frame_ctx.action_id_to_candidates.get(act_type)
    if not candidates:
        return None, {"issued": False, "reason": "no_available_ability", "ability_id": 0}

    n_valid = len(frame_ctx.idx_to_tag)
    raw_sel = action_dict.get("selected_units") or []
    selected_tags: list[int] = []
    seen_tags: set[int] = set()
    for idx in raw_sel:
        ii = int(idx)
        if 0 <= ii < n_valid and frame_ctx.idx_is_own[ii]:
            t = frame_ctx.idx_to_tag[ii]
            if t not in seen_tags:
                selected_tags.append(t)
                seen_tags.add(t)

    # Pick the candidate SC2 ability_id with maximum unit-tag overlap with model's Pointer selection.
    # On exact overlap ties, gently deprioritize self-destructive abilities (Cancel/LiftOff/Halt/Salvage).
    def _is_destructive_ability(ab_id: int) -> bool:
        nm = catalog.get(ab_id).name.lower()
        return any(tok in nm for tok in ("cancel", "halt", "liftoff", "salvage", "selfdestruct"))

    best_ab = 0
    best_exec_tags: list[int] = []
    best_rank: tuple[int, int, int] = (-1, -1, 0)
    for ab_id, capable_tags in candidates:
        overlap_tags = [t for t in selected_tags if t in capable_tags]
        rank = (len(overlap_tags), 0 if _is_destructive_ability(ab_id) else 1, -int(ab_id))
        if rank > best_rank:
            best_rank = rank
            best_ab = ab_id
            best_exec_tags = overlap_tags

    fallback_used = False
    if not best_exec_tags:
        # Graceful fallback: use capable own units for the chosen ability (caps at 16)
        best_ab, capable_tags = max(
            candidates,
            key=lambda kv: (0 if _is_destructive_ability(kv[0]) else 1, len(kv[1]), -int(kv[0])),
        )
        best_exec_tags = sorted(capable_tags)[: cfg.selected_units_max_k]
        fallback_used = True

    if not best_exec_tags:
        return None, {"issued": False, "reason": "no_capable_units", "ability_id": best_ab}

    wx, wy = decode_target_xy_world(
        int(action_dict.get("target_xy_coarse", 0)),
        int(action_dict.get("target_xy_fine", 0)),
        cfg,
        frame_ctx.map_w,
        frame_ctx.map_h,
    )
    tgt_idx = int(action_dict.get("target_unit", 0))
    tgt_tag = frame_ctx.idx_to_tag[tgt_idx] if (0 <= tgt_idx < n_valid) else 0
    tgt_alliance = frame_ctx.idx_alliance[tgt_idx] if (0 <= tgt_idx < n_valid) else 0
    tag_to_xy: dict[int, tuple[float, float]] = {
        frame_ctx.idx_to_tag[i]: frame_ctx.idx_xy_world[i] for i in range(n_valid)
    }

    meta = catalog.get(best_ab)
    geyser_snapped = False

    # For gas buildings (Refinery / Assimilator / Extractor), target MUST be a neutral Vespene Geyser;
    # snapping avoids MustTargetVespeneGeyser rejections when pointer defaults to idx 0 (own unit).
    if meta.is_building and meta.target_type == TARGET_UNIT and frame_ctx.idx_is_geyser:
        tgt_is_geyser = 0 <= tgt_idx < len(frame_ctx.idx_is_geyser) and frame_ctx.idx_is_geyser[tgt_idx]
        if not tgt_is_geyser:
            geyser_indices = [i for i, is_g in enumerate(frame_ctx.idx_is_geyser) if is_g]
            if geyser_indices:
                ref_x, ref_y = wx, wy
                if ref_x <= 2.0 and ref_y <= 2.0 and best_exec_tags[0] in tag_to_xy:
                    ref_x, ref_y = tag_to_xy[best_exec_tags[0]]
                best_gi = min(
                    geyser_indices,
                    key=lambda i: (frame_ctx.idx_xy_world[i][0] - ref_x) ** 2 + (frame_ctx.idx_xy_world[i][1] - ref_y) ** 2,
                )
                tgt_idx = best_gi
                tgt_tag = frame_ctx.idx_to_tag[best_gi]
                tgt_alliance = frame_ctx.idx_alliance[best_gi]
                wx, wy = frame_ctx.idx_xy_world[best_gi]
                geyser_snapped = True

    # Point/Geyser building commands only need ONE worker (closest to target); sending 16 workers pulls
    # the whole mineral line off mining and can trigger placement/order conflicts in SC2.
    if meta.is_building and meta.target_type in (TARGET_POINT, TARGET_UNIT) and len(best_exec_tags) > 1:
        ref_x, ref_y = wx, wy
        if meta.target_type == TARGET_UNIT and tgt_tag in tag_to_xy:
            ref_x, ref_y = tag_to_xy[tgt_tag]
        best_worker = min(
            best_exec_tags,
            key=lambda t: (
                (tag_to_xy[t][0] - ref_x) ** 2 + (tag_to_xy[t][1] - ref_y) ** 2
                if t in tag_to_xy
                else 1e12
            ),
        )
        best_exec_tags = [best_worker]

    cmd: dict[str, Any] = {
        "ability_id": int(best_ab),
        "unit_tags": best_exec_tags,
        "queue_command": bool(action_dict.get("queued", 0)),
        "target_kind": "none",
    }

    if meta.target_type == TARGET_NONE:
        cmd["target_kind"] = "none"
    elif meta.target_type in (TARGET_POINT, TARGET_POINT_OR_NONE):
        cmd["target_kind"] = "point"
        cmd["target_x"] = wx
        cmd["target_y"] = wy
    elif meta.target_type == TARGET_UNIT:
        if tgt_tag <= 0 and n_valid > 0:
            # Nearest unit to decoded (wx, wy)
            best_i = min(
                range(n_valid),
                key=lambda i: (frame_ctx.idx_xy_world[i][0] - wx) ** 2 + (frame_ctx.idx_xy_world[i][1] - wy) ** 2,
            )
            tgt_tag = frame_ctx.idx_to_tag[best_i]
        if tgt_tag > 0:
            cmd["target_kind"] = "unit"
            cmd["target_unit_tag"] = tgt_tag
    else:
        # TARGET_POINT_OR_UNIT: prefer unit target if pointer picked an enemy/mineral/neutral unit
        if tgt_tag > 0 and tgt_alliance in (3, 4):
            cmd["target_kind"] = "unit"
            cmd["target_unit_tag"] = tgt_tag
        else:
            cmd["target_kind"] = "point"
            cmd["target_x"] = wx
            cmd["target_y"] = wy

    return cmd, {
        "issued": True,
        "ability_id": int(best_ab),
        "ability_name": meta.name,
        "is_building": bool(meta.is_building),
        "geyser_snapped": geyser_snapped,
        "n_units": len(best_exec_tags),
        "fallback_units": fallback_used,
        "target_kind": cmd["target_kind"],
    }
