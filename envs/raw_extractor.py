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
from envs.sc2_vocab import (
    FLYING_BUILDING_UNIT_IDS,
    GAS_BUILDING_UNIT_IDS,
    GEYSER_UNIT_IDS,
    MINERAL_UNIT_IDS,
    NON_COMBAT_OWN_UNIT_IDS,
    PYLON_POWER_RADIUS_TILES,
    PYLON_POWER_UNIT_IDS,
    TOWNHALL_UNIT_IDS,
    UPGRADE_ID_TO_FLAG_IDX,
    WORKER_UNIT_IDS,
    get_ability_priority,
    get_building_half_width_tiles,
    is_overflow_action_id_v6,
    map_ability_to_action_id_v6,
    map_ability_to_action_id_v7,
    map_unit_type_to_semantic_class,
    map_unit_type_to_vocab_id,
)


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
    link_name: str = ""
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
            link_name = str(getattr(ab, "link_name", "") or "")
            # Prefer exact friendly_name (e.g. "Build Nexus", "Build Hatchery", "TrainWarp Stalker") over coarse link_name!
            name = str(getattr(ab, "friendly_name", "") or link_name or getattr(ab, "button_name", "") or f"ab_{aid}")
            is_building = bool(getattr(ab, "is_building", False))
            cat.by_id[aid] = SC2AbilityMeta(
                ability_id=aid,
                target_type=target_type,
                remaps_to=remaps_to,
                name=name,
                link_name=link_name,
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


def _unpack_sc2_image(
    layer: Any,
    target_size: int,
    flip_y: bool = True,
    map_w: float | None = None,
    map_h: float | None = None,
) -> np.ndarray | None:
    """Unpacks SC2 protobuf ImageData (both 1-bpp bitmaps and 8-bpp arrays) to (target_size, target_size) uint8.

    Notes on SC2 coordinate convention (verified empirically on 3.16.1 Acolyte 168x200 & 4.10 Catalyst/Acropolis):
      - `feature_layer_data.minimap_renders.*` renders the map isotropically by `max(map_w, map_h)` into a
        TOP-LEFT origin square, leaving black letterboxing on the right (when W < H) or bottom (when W > H)!
        Passing `(map_w, map_h)` crops `arr[:h_px, :w_px]` BEFORE `flip_y=True` and resizing to `target_size`,
        restoring exact pixel-for-pixel alignment with `raw_data.units` (`x / map_w`, `y / map_h`).
      - `start_raw.placement_grid` / `pathing_grid` / `terrain_height` already have exact `(map_h, map_w)`
        shape and BOTTOM-LEFT origin -> call with `flip_y=False, map_w=None, map_h=None`.
    """
    if layer is None:
        return None
    data = getattr(layer, "data", b"")
    if not data:
        return None
    bpp = int(getattr(layer, "bits_per_pixel", 0) or 0)
    size_obj = getattr(layer, "size", None)
    src_w = int(getattr(size_obj, "x", 0) or target_size)
    src_h = int(getattr(size_obj, "y", 0) or target_size)
    if src_w <= 0 or src_h <= 0:
        return None
    n_pix = src_w * src_h

    if bpp == 1:
        raw = np.frombuffer(data, dtype=np.uint8)
        if raw.size * 8 < n_pix:
            return None
        bits = np.unpackbits(raw, bitorder="big")[:n_pix]
        arr = bits.reshape(src_h, src_w)
    elif bpp == 8:
        raw = np.frombuffer(data, dtype=np.uint8)
        if raw.size < n_pix:
            return None
        arr = raw[:n_pix].reshape(src_h, src_w)
    else:
        return None

    # Crop SC2 minimap_renders aspect-ratio letterboxing BEFORE vertical flip!
    if map_w is not None and map_h is not None and map_w > 0.0 and map_h > 0.0 and abs(map_w - map_h) > 1e-3:
        max_dim = max(float(map_w), float(map_h))
        w_px = max(1, min(src_w, int(round(src_w * float(map_w) / max_dim))))
        h_px = max(1, min(src_h, int(round(src_h * float(map_h) / max_dim))))
        arr = arr[:h_px, :w_px]

    if flip_y:
        arr = arr[::-1, :]

    cur_h, cur_w = arr.shape
    if cur_h != target_size or cur_w != target_size:
        yi = np.clip((np.arange(target_size, dtype=np.float32) + 0.5) * (cur_h / float(target_size)), 0, cur_h - 1).astype(np.int32)
        xi = np.clip((np.arange(target_size, dtype=np.float32) + 0.5) * (cur_w / float(target_size)), 0, cur_w - 1).astype(np.int32)
        arr = arr[np.ix_(yi, xi)]
    return arr


def pack_action_mask_v7(action_mask: np.ndarray) -> np.ndarray:
    """Packs bool (..., num_action_types) action mask into compact uint8 bit-array (80 bytes for 640 actions)."""
    return np.packbits(action_mask.astype(np.uint8), axis=-1, bitorder="little")


def unpack_action_mask_v7(packed_bits: np.ndarray, num_action_types: int) -> np.ndarray:
    """Unpacks uint8 bit-array back into bool (..., num_action_types) action mask."""
    return np.unpackbits(packed_bits, axis=-1, bitorder="little")[..., :num_action_types].astype(bool)


def pack_spatial_v6(spatial_16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Packs v6/v7 (16, H, W) float32 spatial tensor into compact (spatial_bits (H,W) uint8, spatial_u8 (8,H,W) uint8).

    Reduces 128x128 storage from 512 KB (float16) -> 144 KB (25% smaller than v5's 64x64 float16!).
    """
    bits_bool = (spatial_16[:8] > 0.5).astype(np.uint8)
    spatial_bits = np.packbits(bits_bool, axis=0, bitorder="little")[0]
    spatial_u8 = np.clip(np.rint(spatial_16[8:16] * 255.0), 0.0, 255.0).astype(np.uint8)
    return spatial_bits, spatial_u8


def pack_spatial_v8(spatial_24: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Packs v8 (24, H, W) float32 spatial tensor into compact (spatial_bits (2,H,W) uint8, spatial_u8 (8,H,W) uint8).

    16 binary channels (ch0..15) pack losslessly into 2 bytes/px + 8 continuous channels (ch16..23) in 8 bytes/px
    = 160 KB/frame raw (+11% vs v6/v7 144 KB/frame, zero wasted bits!).
    """
    bits_bool = (spatial_24[:16] > 0.5).astype(np.uint8)
    spatial_bits = np.packbits(bits_bool, axis=0, bitorder="little")  # (2, H, W)
    spatial_u8 = np.clip(np.rint(spatial_24[16:24] * 255.0), 0.0, 255.0).astype(np.uint8)
    return spatial_bits, spatial_u8


def unpack_spatial_v8(spatial_bits: np.ndarray, spatial_u8: np.ndarray) -> np.ndarray:
    """Unpacks BOTH v6/v7 (16ch) AND v8 (24ch) compact spatial tensors cleanly.

    Disambiguates single-frame vs sequence unambiguously using `spatial_u8.ndim`:
      - Single frame (`spatial_u8.ndim == 3`, shape `(8, H, W)`):
          * `spatial_bits` `(H, W)`   -> `(16, H, W)` float32 (v6/v7)
          * `spatial_bits` `(2, H, W)` -> `(24, H, W)` float32 (v8)
      - Sequence (`spatial_u8.ndim == 4`, shape `(T, 8, H, W)`):
          * `spatial_bits` `(T, H, W)`    -> `(T, 16, H, W)` float32 (v6/v7)
          * `spatial_bits` `(T, 2, H, W)` -> `(T, 24, H, W)` float32 (v8)
    """
    cont = spatial_u8.astype(np.float32) * (1.0 / 255.0)
    if spatial_u8.ndim == 3:
        sb = spatial_bits[None, :, :] if spatial_bits.ndim == 2 else spatial_bits
        bits = np.unpackbits(sb, axis=0, bitorder="little").astype(np.float32)
        return np.concatenate([bits, cont], axis=0)
    # Sequence shape: spatial_u8 is (T, 8, H, W)
    sb = spatial_bits[:, None, :, :] if spatial_bits.ndim == 3 else spatial_bits
    bits = np.unpackbits(sb, axis=1, bitorder="little").astype(np.float32)
    return np.concatenate([bits, cont], axis=1)


def unpack_spatial_v6(spatial_bits: np.ndarray, spatial_u8: np.ndarray) -> np.ndarray:
    """Backward-compatible alias that cleanly unpacks both v6/v7 (16ch) and v8 (24ch) compact tensors."""
    return unpack_spatial_v8(spatial_bits, spatial_u8)


class RawSC2Extractor:
    """Stateful per-episode extractor (tracks cumulative scouted enemy tech across the match)."""

    def __init__(
        self,
        cfg: SCMoEFormerConfig,
        self_race: Race,
        opp_race: Race,
        map_w: float = 200.0,
        map_h: float = 200.0,
        game_info: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.self_race = self_race
        self.opp_race = opp_race
        self.map_w = max(1.0, float(map_w))
        self.map_h = max(1.0, float(map_h))
        self.static_action_mask = build_race_static_action_mask(self_race, cfg.num_action_types)
        self.seen_enemy_types = np.zeros(32, dtype=np.float32)
        self.last_action_type = 0
        self.last_step_loop = 0

        # Pre-extract static map grids & official start_locations from game_info.start_raw
        self._static_buildable: np.ndarray | None = None
        self._static_pathable: np.ndarray | None = None
        self._static_height: np.ndarray | None = None
        self._start_locations: list[tuple[float, float]] = []
        self._enemy_start_map: np.ndarray | None = None
        if game_info is not None and getattr(game_info, "HasField", lambda _: False)("start_raw"):
            sr = game_info.start_raw
            s_size = cfg.spatial_size
            for sl in getattr(sr, "start_locations", []):
                sx, sy = float(getattr(sl, "x", 0.0)), float(getattr(sl, "y", 0.0))
                if sx > 0.0 or sy > 0.0:
                    self._start_locations.append((sx, sy))
            if sr.HasField("placement_grid"):
                g = _unpack_sc2_image(sr.placement_grid, s_size, flip_y=False)
                if g is not None:
                    self._static_buildable = (g > 0).astype(np.float32)
            if sr.HasField("pathing_grid"):
                g = _unpack_sc2_image(sr.pathing_grid, s_size, flip_y=False)
                if g is not None:
                    pathable = (g > 0).astype(np.float32)
                    # Auto-detect & normalize 0/1 polarity across SC2 versions (3.16.1: 0=pathable; 4.8+: 1=pathable):
                    # Every buildable tile must be pathable -> if buildable overlap < 0.5, invert bit polarity!
                    if self._static_buildable is not None:
                        bld_mask = self._static_buildable > 0.5
                        if bool(bld_mask.any()) and float(pathable[bld_mask].mean()) < 0.5:
                            pathable = 1.0 - pathable
                    self._static_pathable = pathable
            if sr.HasField("terrain_height"):
                g = _unpack_sc2_image(sr.terrain_height, s_size, flip_y=False)
                if g is not None:
                    self._static_height = g.astype(np.float32) * (1.0 / 255.0)

    def _map_ability_to_action_id(self, ability_id: int) -> int:
        """Deterministically maps SC2 raw ability_id into legal shared or race slice."""
        if getattr(self.cfg, "use_v7_vocab", False):
            return map_ability_to_action_id_v7(int(ability_id), self.self_race)
        if self.cfg.use_v6_vocab or self.cfg.num_action_types == 640:
            return map_ability_to_action_id_v6(int(ability_id), self.self_race)
        if ability_id <= 0:
            return 0
        # Legacy v1-v5 mapping (564 actions)
        if ability_id in (1, 4, 16, 17, 18, 23, 295, 298, 299, 3665, 3674):
            return 1 + (ability_id % 63)
        r_slice = RACE_ACTION_SLICES.get(self.self_race, slice(64, 230))
        span = r_slice.stop - r_slice.start
        return r_slice.start + (int(ability_id) % span)

    def _resolve_mapped_action_ids(
        self,
        raw_aid: int,
        catalog: SC2AbilityCatalog | None,
    ) -> set[int]:
        """Resolves legal action_type slots for a queried SC2 ability without leaking into overflow buckets.

        In v6/v7 640-action vocab:
          - If `raw_aid` maps to an explicit (non-overflow) slot, keep it and ONLY add `remaps_to` if
            `remaps_to` ALSO maps to an explicit slot (prevents e.g. Move(16)->3794, Patrol(17)->3795,
            Harvest(295)->3666 from lighting up hash-overflow buckets like Protoss idx=627!).
          - If `raw_aid` lands in overflow while `remaps_to` maps to an explicit slot (e.g. raw=5..9->3665,
            SprayProtoss(30)->3684, NexusMassRecall(3757)->3686), emit ONLY the explicit `remaps_to` slot.
          - If neither maps to an explicit slot, emit ONLY `{a_raw}` (never double-pollute overflow).
        """
        a_raw = self._map_ability_to_action_id(raw_aid)
        a_rem = 0
        if catalog is not None:
            meta = catalog.by_id.get(raw_aid)
            if meta is not None and meta.remaps_to > 0:
                a_rem = self._map_ability_to_action_id(meta.remaps_to)

        if not (self.cfg.use_v6_vocab or self.cfg.num_action_types == 640):
            keys = {a_raw}
            if a_rem > 0:
                keys.add(a_rem)
            return keys

        raw_is_ov = is_overflow_action_id_v6(a_raw, self.self_race)
        rem_is_ov = (a_rem <= 0) or is_overflow_action_id_v6(a_rem, self.self_race)
        if not raw_is_ov:
            keys = {a_raw}
            if not rem_is_ov:
                keys.add(a_rem)
            return keys
        if not rem_is_ov:
            return {a_rem}
        return {a_raw}

    def _sort_raw_units(self, raw_units: list[Any]) -> list[Any]:
        """Sorts units deterministically: v6 uses semantic+spatial canonical order; v5 uses legacy tag order."""
        if self.cfg.use_v6_vocab or self.cfg.monotonic_selected_units:
            inv_w = 32.0 / self.map_w
            inv_h = 32.0 / self.map_h
            raw_units.sort(
                key=lambda u: (
                    0 if u.alliance == 1 else (1 if u.alliance == 4 else 2),
                    map_unit_type_to_vocab_id(int(u.unit_type)),
                    int(max(0.0, min(31.0, float(u.pos.y) * inv_h))),
                    int(max(0.0, min(31.0, float(u.pos.x) * inv_w))),
                    int(u.tag),
                )
            )
        else:
            raw_units.sort(key=lambda u: (0 if u.alliance == 1 else (1 if u.alliance == 4 else 2), u.tag))
        return raw_units[: self.cfg.entity_max_count]

    def extract_step(
        self,
        obs_resp: Any,
        action_resp: Any | None = None,
        compact_spatial: bool = False,
        avail_abilities_resp: Any | None = None,
        catalog: SC2AbilityCatalog | None = None,
        pack_action_mask: bool = False,
    ) -> dict[str, np.ndarray]:
        """Extracts one frame's observation, masks, and executed player action from ResponseObservation.

        For strictly causal replay decoding, pass `obs_resp=obs_prev` (state BEFORE action) and
        `action_resp=obs_curr` (containing `actions` executed during the step from obs_prev -> obs_curr).
        """
        cfg = self.cfg
        obs = obs_resp.observation
        pc = obs.player_common
        game_loop = int(obs.game_loop)
        all_raw_units = list(obs.raw_data.units)
        raw_units = self._sort_raw_units(list(all_raw_units))

        n_e = cfg.entity_max_count
        entities = np.zeros((n_e, cfg.entity_dim), dtype=np.float32)
        entity_xy = np.zeros((n_e, 2), dtype=np.float32)
        entity_mask = np.zeros(n_e, dtype=bool)
        selected_units_mask = np.zeros(n_e, dtype=bool)
        target_unit_mask = np.zeros(n_e, dtype=bool)

        s_size = cfg.spatial_size
        spatial = np.zeros((cfg.spatial_channels, s_size, s_size), dtype=np.float32)
        own_type_hist = np.zeros(32, dtype=np.float32)
        enemy_visible_hist = np.zeros(32, dtype=np.float32)
        tag_to_idx: dict[int, int] = {}

        # Precompute gas-building positions, friendly completed Pylons, and raw Larva count
        use_v8_sp = bool(getattr(cfg, "use_v8_spatial", False))
        use_v6_sp = bool(cfg.use_v6_spatial) or use_v8_sp
        use_v6_vb = bool(cfg.use_v6_vocab)
        gas_bldg_xy: list[tuple[float, float]] = []
        pylon_xy: list[tuple[float, float]] = []
        own_th_xy: list[tuple[float, float]] = []
        own_any_xy: list[tuple[float, float]] = []
        raw_larva_cnt = 0
        for u in all_raw_units:
            ut = int(u.unit_type)
            if u.alliance == 1:
                if ut == 151:
                    raw_larva_cnt += 1
                if use_v8_sp and self._enemy_start_map is None:
                    ux_s, uy_s = float(u.pos.x), float(u.pos.y)
                    if ut in TOWNHALL_UNIT_IDS:
                        own_th_xy.append((ux_s, uy_s))
                    own_any_xy.append((ux_s, uy_s))
            if use_v6_sp or use_v6_vb:
                if ut in GAS_BUILDING_UNIT_IDS:
                    gas_bldg_xy.append((float(u.pos.x), float(u.pos.y)))
                elif u.alliance == 1 and ut in PYLON_POWER_UNIT_IDS and float(u.build_progress) >= 0.999:
                    pylon_xy.append((float(u.pos.x), float(u.pos.y)))

        scale_x = s_size / self.map_w
        scale_y = s_size / self.map_h
        pylon_r2 = PYLON_POWER_RADIUS_TILES * PYLON_POWER_RADIUS_TILES

        # v8 ch10: official Blizzard start_locations filtered to exclude own start base (100% 3.16.1 <-> 4.10 parity!)
        if use_v8_sp and self._enemy_start_map is None and self._start_locations:
            ref_pts = own_th_xy if own_th_xy else own_any_xy
            if ref_pts:
                own_sx = float(np.mean([p[0] for p in ref_pts]))
                own_sy = float(np.mean([p[1] for p in ref_pts]))
                ene_map = np.zeros((s_size, s_size), dtype=np.float32)
                for sx, sy in self._start_locations:
                    if math.hypot(sx - own_sx, sy - own_sy) >= 15.0:
                        x0 = max(0, int(math.floor((sx - 3.5) * scale_x)))
                        x1 = min(s_size, int(math.ceil((sx + 3.5) * scale_x)))
                        y0 = max(0, int(math.floor((sy - 3.5) * scale_y)))
                        y1 = min(s_size, int(math.ceil((sy + 3.5) * scale_y)))
                        if x1 > x0 and y1 > y0:
                            ene_map[y0:y1, x0:x1] = 1.0
                self._enemy_start_map = ene_map
        if use_v8_sp and self._enemy_start_map is not None:
            spatial[10] = self._enemy_start_map

        # Rasterize pure v6/v8 geometry channels over ALL raw units (even if > entity_max_count)
        if use_v6_sp:
            for u in all_raw_units:
                ut = int(u.unit_type)
                ux, uy = float(u.pos.x), float(u.pos.y)
                gx_u = min(s_size - 1, max(0, int(ux * scale_x)))
                gy_u = min(s_size - 1, max(0, int(uy * scale_y)))
                hw = get_building_half_width_tiles(ut)
                if not bool(u.is_flying) and hw > 0.0:
                    x0 = max(0, int(math.floor((ux - hw) * scale_x)))
                    x1 = min(s_size, int(math.ceil((ux + hw) * scale_x)))
                    y0 = max(0, int(math.floor((uy - hw) * scale_y)))
                    y1 = min(s_size, int(math.ceil((uy + hw) * scale_y)))
                    if x1 > x0 and y1 > y0:
                        spatial[4, y0:y1, x0:x1] = 1.0  # ch4: building_footprint
                        if use_v8_sp:
                            if u.alliance == 1 and ut in TOWNHALL_UNIT_IDS:
                                spatial[11, y0:y1, x0:x1] = 1.0  # ch11: own_townhall_footprint
                            elif u.alliance == 4:
                                # ch12: stateless engine-native enemy buildings (visible + display_type==2 fog snapshots)
                                spatial[12, y0:y1, x0:x1] = 1.0
                elif use_v8_sp and u.alliance == 4 and ut in FLYING_BUILDING_UNIT_IDS:
                    x0 = max(0, int(math.floor((ux - 1.5) * scale_x)))
                    x1 = min(s_size, int(math.ceil((ux + 1.5) * scale_x)))
                    y0 = max(0, int(math.floor((uy - 1.5) * scale_y)))
                    y1 = min(s_size, int(math.ceil((uy + 1.5) * scale_y)))
                    if x1 > x0 and y1 > y0:
                        spatial[12, y0:y1, x0:x1] = 1.0

                if ut in GEYSER_UNIT_IDS:
                    x0 = max(0, int(math.floor((ux - 1.5) * scale_x)))
                    x1 = min(s_size, int(math.ceil((ux + 1.5) * scale_x)))
                    y0 = max(0, int(math.floor((uy - 1.5) * scale_y)))
                    y1 = min(s_size, int(math.ceil((uy + 1.5) * scale_y)))
                    if x1 > x0 and y1 > y0:
                        if use_v8_sp:
                            spatial[15, y0:y1, x0:x1] = 1.0  # ch15: all_geyser_footprint (open + built!)
                        occupied = any((ux - gx) ** 2 + (uy - gy) ** 2 < 4.0 for gx, gy in gas_bldg_xy)
                        if not occupied:
                            spatial[6, y0:y1, x0:x1] = 1.0  # ch6: open_geyser
                elif use_v8_sp and ut in GAS_BUILDING_UNIT_IDS:
                    x0 = max(0, int(math.floor((ux - 1.5) * scale_x)))
                    x1 = min(s_size, int(math.ceil((ux + 1.5) * scale_x)))
                    y0 = max(0, int(math.floor((uy - 1.5) * scale_y)))
                    y1 = min(s_size, int(math.ceil((uy + 1.5) * scale_y)))
                    if x1 > x0 and y1 > y0:
                        spatial[15, y0:y1, x0:x1] = 1.0  # ch15: built geyser also enforces 3-tile townhall buffer!

                if use_v8_sp:
                    if ut in MINERAL_UNIT_IDS:
                        # ch9: exact engine-radius mineral footprint (decoupled from rocks/towers!)
                        m_rad = max(0.75, min(1.25, float(getattr(u, "radius", 0.0) or 1.0)))
                        x0 = max(0, int(math.floor((ux - m_rad) * scale_x)))
                        x1 = min(s_size, int(math.ceil((ux + m_rad) * scale_x)))
                        y0 = max(0, int(math.floor((uy - m_rad) * scale_y)))
                        y1 = min(s_size, int(math.ceil((uy + m_rad) * scale_y)))
                        if x1 > x0 and y1 > y0:
                            spatial[9, y0:y1, x0:x1] = 1.0
                    elif u.alliance == 1:
                        if ut in WORKER_UNIT_IDS:
                            spatial[14, gy_u, gx_u] = 1.0  # ch14: own_worker_presence
                        elif hw <= 0.0 and ut not in NON_COMBAT_OWN_UNIT_IDS:
                            spatial[13, gy_u, gx_u] = 1.0  # ch13: own_army_presence

            if pylon_xy:
                rx = max(1, int(math.ceil(PYLON_POWER_RADIUS_TILES * scale_x)))
                ry = max(1, int(math.ceil(PYLON_POWER_RADIUS_TILES * scale_y)))
                for px, py in pylon_xy:
                    cx_p = int(px * scale_x)
                    cy_p = int(py * scale_y)
                    x0, x1 = max(0, cx_p - rx), min(s_size, cx_p + rx + 1)
                    y0, y1 = max(0, cy_p - ry), min(s_size, cy_p + ry + 1)
                    if x1 > x0 and y1 > y0:
                        xs = (np.arange(x0, x1, dtype=np.float32) + 0.5) / scale_x - px
                        ys = (np.arange(y0, y1, dtype=np.float32) + 0.5) / scale_y - py
                        mask = (ys[:, None] ** 2 + xs[None, :] ** 2) <= pylon_r2
                        spatial[5, y0:y1, x0:x1] = np.maximum(spatial[5, y0:y1, x0:x1], mask.astype(np.float32))

        for idx, u in enumerate(raw_units):
            tag_to_idx[int(u.tag)] = idx
            entity_mask[idx] = True
            target_unit_mask[idx] = True
            if u.alliance == 1:
                selected_units_mask[idx] = True

            ux, uy = float(u.pos.x), float(u.pos.y)
            nx = float(np.clip(ux / self.map_w, 0.0, 0.9999))
            ny = float(np.clip(uy / self.map_h, 0.0, 0.9999))
            entity_xy[idx, 0] = nx
            entity_xy[idx, 1] = ny

            # Structured 64-dim entity features
            utype = int(u.unit_type)
            bucket = map_unit_type_to_semantic_class(utype) if use_v6_vb else (utype % 32)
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
            if use_v6_vb:
                # Exact collision-free unit vocab ID (float16 stores integers 0..2048 with 100% precision!)
                entities[idx, 22] = float(map_unit_type_to_vocab_id(utype))
                entities[idx, 23] = float(get_building_half_width_tiles(utype) > 0.0)
                if utype in GEYSER_UNIT_IDS:
                    entities[idx, 24] = float(not any((ux - gx) ** 2 + (uy - gy) ** 2 < 4.0 for gx, gy in gas_bldg_xy))
                if pylon_xy and u.alliance == 1:
                    entities[idx, 25] = float(any((ux - px) ** 2 + (uy - py) ** 2 <= pylon_r2 for px, py in pylon_xy))
            if use_v8_sp:
                entities[idx, 26] = float(int(getattr(u, "display_type", 1)) == 2)  # engine fog snapshot flag
            entities[idx, 32 + bucket] = 1.0  # v6: 32 semantic unit classes | v5: legacy hashed one-hot

            if u.alliance == 1:
                own_type_hist[bucket] += 1.0
            elif u.alliance == 4:
                enemy_visible_hist[bucket] += 1.0
                self.seen_enemy_types[bucket] = 1.0

            # Rasterize unit density onto spatial channels
            gx = min(s_size - 1, int(nx * s_size))
            gy = min(s_size - 1, int(ny * s_size))
            u_base = 16 if use_v8_sp else (8 if use_v6_sp else 0)
            if u.alliance == 1:
                ch = u_base + (1 if u.is_flying else 0)
                spatial[ch, gy, gx] = min(1.0, spatial[ch, gy, gx] + 0.2)
                spatial[u_base + 2, gy, gx] = max(spatial[u_base + 2, gy, gx], float(u.health) / hp_max)
            elif u.alliance == 4:
                ch = u_base + (4 if u.is_flying else 3)
                spatial[ch, gy, gx] = min(1.0, spatial[ch, gy, gx] + 0.2)
                spatial[u_base + 5, gy, gx] = max(spatial[u_base + 5, gy, gx], float(u.health) / hp_max)
            else:
                spatial[u_base + 6, gy, gx] = min(1.0, spatial[u_base + 6, gy, gx] + 0.25)

        # Unpack feature_minimap layers (BOTH 1-bpp and 8-bpp!)
        fm = getattr(obs, "feature_layer_data", None)
        mr = fm.minimap_renders if (fm is not None and fm.HasField("minimap_renders")) else None
        if use_v6_sp:
            # v6 channels: [0]=buildable, [1]=pathable, [2]=creep, [3]=alerts, [7]=visible_now, [15]=height_map
            got_buildable = False
            got_pathable = False
            got_height = False
            if mr is not None:
                if mr.HasField("buildable"):
                    arr = _unpack_sc2_image(mr.buildable, s_size, flip_y=True, map_w=self.map_w, map_h=self.map_h)
                    if arr is not None:
                        spatial[0] = (arr > 0).astype(np.float32)
                        got_buildable = True
                if mr.HasField("pathable"):
                    arr = _unpack_sc2_image(mr.pathable, s_size, flip_y=True, map_w=self.map_w, map_h=self.map_h)
                    if arr is not None:
                        spatial[1] = (arr > 0).astype(np.float32)
                        got_pathable = True
                if mr.HasField("creep"):
                    arr = _unpack_sc2_image(mr.creep, s_size, flip_y=True, map_w=self.map_w, map_h=self.map_h)
                    if arr is not None:
                        spatial[2] = (arr > 0).astype(np.float32)
                if mr.HasField("alerts"):
                    arr = _unpack_sc2_image(mr.alerts, s_size, flip_y=True, map_w=self.map_w, map_h=self.map_h)
                    if arr is not None:
                        spatial[3] = (arr > 0).astype(np.float32)
                if mr.HasField("visibility_map"):
                    arr = _unpack_sc2_image(mr.visibility_map, s_size, flip_y=True, map_w=self.map_w, map_h=self.map_h)
                    if arr is not None:
                        spatial[7] = (arr >= 2).astype(np.float32)
                        if use_v8_sp:
                            spatial[8] = (arr >= 1).astype(np.float32)  # ch8: explored (full 3-state fog!)
                if mr.HasField("height_map"):
                    arr = _unpack_sc2_image(mr.height_map, s_size, flip_y=True, map_w=self.map_w, map_h=self.map_h)
                    if arr is not None:
                        height_ch = 23 if use_v8_sp else 15
                        spatial[height_ch] = arr.astype(np.float32) * (1.0 / 255.0)
                        got_height = True
            if not got_buildable and self._static_buildable is not None:
                spatial[0] = self._static_buildable
            if not got_pathable and self._static_pathable is not None:
                spatial[1] = self._static_pathable
            if not got_height and self._static_height is not None:
                height_ch = 23 if use_v8_sp else 15
                spatial[height_ch] = self._static_height
        elif mr is not None:
            # Legacy v1-v5 channels [8..14]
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
        # SC2 3.16.1 & 4.10 both report pc.larva_count=0 in early game despite 3 Larva units present -> use max()!
        scalar[9] = float(max(int(pc.larva_count), raw_larva_cnt)) / 30.0
        scalar[10] = float(game_loop) / (22.4 * 1200.0)  # normalized by 20 min
        scalar[11] = float(self.last_action_type) / float(cfg.num_action_types)
        if use_v6_vb:
            raw_player = getattr(obs.raw_data, "player", None)
            upg_ids = list(getattr(raw_player, "upgrade_ids", [])) if raw_player is not None else []
            scalar[12] = min(1.0, float(len(upg_ids)) / 20.0)
            for uid in upg_ids:
                f_idx = UPGRADE_ID_TO_FLAG_IDX.get(int(uid))
                if f_idx is not None and 112 + f_idx < cfg.scalar_dim:
                    scalar[112 + f_idx] = 1.0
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
        # v7: prioritize high-value macro/combat commands (Build/Train/Morph/Research/Spell/Attack)
        # over high-frequency Smart/Move spam inside the 8-loop window instead of breaking on index 0!
        act_type = 0
        act_delay = min(cfg.num_delays - 1, max(0, game_loop - self.last_step_loop))
        act_queued = 0
        act_selected = np.full(cfg.selected_units_max_k, n_e, dtype=np.int32)
        act_target_unit = n_e if getattr(cfg, "use_target_unit_null", False) else 0
        act_xy_coarse = 0
        act_xy_fine = 0
        act_has_target_unit = False
        act_has_target_xy = False

        act_src = action_resp if action_resp is not None else obs_resp
        best_uc = None
        best_uc_rank: tuple[int, int] = (-1, -1)
        for action in act_src.actions:
            if not action.HasField("action_raw"):
                continue
            ar = action.action_raw
            if not ar.HasField("unit_command"):
                continue
            uc = ar.unit_command
            prio = get_ability_priority(int(uc.ability_id))
            rank = (prio, min(16, len(uc.unit_tags)))
            if rank > best_uc_rank:
                best_uc_rank = rank
                best_uc = uc
                if prio >= 4:
                    break  # Macro/Build/Train/Spell found: keep earliest macro command in window

        if best_uc is not None:
            uc = best_uc
            act_type = self._map_ability_to_action_id(int(uc.ability_id))
            act_queued = 1 if uc.queue_command else 0

            picked: list[int] = []
            seen_u: set[int] = set()
            for tag in uc.unit_tags:
                u_idx = tag_to_idx.get(int(tag))
                if u_idx is not None and u_idx not in seen_u:
                    picked.append(u_idx)
                    seen_u.add(u_idx)
            if cfg.monotonic_selected_units:
                # Module D1: Canonical strictly-ascending order eliminates K! permutation entropy!
                picked.sort()
            picked = picked[: cfg.selected_units_max_k]
            for k_i, u_idx in enumerate(picked):
                act_selected[k_i] = u_idx

            if uc.HasField("target_unit_tag") and int(uc.target_unit_tag) in tag_to_idx:
                act_target_unit = tag_to_idx[int(uc.target_unit_tag)]
                act_has_target_unit = True
            if uc.HasField("target_world_space_pos"):
                tx = int(np.clip(uc.target_world_space_pos.x / self.map_w, 0.0, 0.9999) * s_size)
                ty = int(np.clip(uc.target_world_space_pos.y / self.map_h, 0.0, 0.9999) * s_size)
                cx, cy = tx // cfg.vit_patch_size, ty // cfg.vit_patch_size
                fx, fy = tx % cfg.vit_patch_size, ty % cfg.vit_patch_size
                act_xy_coarse = cy * cfg.coarse_grid_size + cx
                act_xy_fine = fy * cfg.fine_grid_size + fx
                act_has_target_xy = True

        self.last_action_type = act_type
        self.last_step_loop = game_loop

        if avail_abilities_resp is not None:
            # v7 Blizzard-native dynamic action_type_mask queried directly from SC2 engine (zero hand-written rules!)
            action_mask = np.zeros(cfg.num_action_types, dtype=bool)
            action_mask[0] = True
            for unit_ab in getattr(avail_abilities_resp, "abilities", []):
                for ab in getattr(unit_ab, "abilities", []):
                    raw_aid = int(getattr(ab, "ability_id", 0))
                    if raw_aid <= 0:
                        continue
                    mapped_keys = self._resolve_mapped_action_ids(raw_aid, catalog)
                    for aid_m in mapped_keys:
                        if 0 < aid_m < cfg.num_action_types and self.static_action_mask[aid_m]:
                            action_mask[aid_m] = True
            action_mask[act_type] = True  # Guarantee observed human action is always legal
        else:
            action_mask = self.static_action_mask.copy()
            action_mask[act_type] = True  # Guarantee observed human action is legal

        out_step: dict[str, np.ndarray] = {
            "scalar": scalar.astype(np.float16),
            "entities": entities.astype(np.float16),
            "entity_xy": entity_xy.astype(np.float16),
            "entity_mask": entity_mask,
            "privileged_state": privileged.astype(np.float16),
            "self_race": np.int8(int(self.self_race)),
            "opp_race": np.int8(int(self.opp_race)),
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
            "act_has_target_unit": np.bool_(act_has_target_unit),
            "act_has_target_xy": np.bool_(act_has_target_xy),
        }
        if pack_action_mask:
            out_step["action_type_mask_bits"] = pack_action_mask_v7(action_mask)
        else:
            out_step["action_type_mask"] = action_mask
        if compact_spatial and use_v6_sp:
            sp_bits, sp_u8 = pack_spatial_v8(spatial) if use_v8_sp else pack_spatial_v6(spatial)
            out_step["spatial_bits"] = sp_bits
            out_step["spatial_u8"] = sp_u8
        else:
            out_step["spatial"] = spatial.astype(np.float16)
        return out_step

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
        raw_units = self._sort_raw_units(list(obs.raw_data.units))

        idx_to_tag: list[int] = []
        idx_is_own: list[bool] = []
        idx_xy_world: list[tuple[float, float]] = []
        idx_alliance: list[int] = []
        own_unit_counts: dict[str, int] = {}
        townhall_count = 0
        for u in raw_units:
            idx_to_tag.append(int(u.tag))
            is_own = int(u.alliance) == 1
            idx_is_own.append(is_own)
            idx_xy_world.append((float(u.pos.x), float(u.pos.y)))
            idx_alliance.append(int(u.alliance))
            if is_own and catalog is not None:
                uname = catalog.unit_name(int(u.unit_type))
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
                    # Register canonical non-overflow slot(s) cleanly without leaking into hash overflow buckets
                    mapped_keys = self._resolve_mapped_action_ids(raw_aid, catalog)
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
    forbid_neutral_attack_hijack: bool = False,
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
        m = catalog.get(ab_id)
        nm = f"{m.name} {m.link_name}".lower()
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

    meta = catalog.get(best_ab)
    cmd: dict[str, Any] = {
        "ability_id": int(best_ab),
        "unit_tags": best_exec_tags,
        "queue_command": bool(action_dict.get("queued", 0)),
        "target_kind": "none",
    }

    neutral_hijack = False
    neutral_attack_hijack = False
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
        # TARGET_POINT_OR_UNIT:
        # v7 pure end-to-end (<NO_UNIT / USE_POINT> token at index entity_max_count):
        #   - If model explicitly chose <NO_UNIT> (tgt_idx == cfg.entity_max_count), honor point (wx, wy) directly!
        #   - If model explicitly pointed at a real entity (0 <= tgt_idx < n_valid), send unit target (any alliance).
        # Legacy v1-v6 (no <NO_UNIT> token): fallback to heuristic alliance in (3, 4).
        aname_low = f"{meta.name} {meta.link_name}".lower()
        is_atk_or_move = any(tok in aname_low for tok in ("attack", "move", "patrol"))
        use_null_tok = bool(getattr(cfg, "use_target_unit_null", False))
        if use_null_tok:
            is_explicit_unit = 0 <= tgt_idx < n_valid and tgt_tag > 0
            if is_explicit_unit and tgt_alliance == 3:
                neutral_hijack = True
                if is_atk_or_move:
                    neutral_attack_hijack = True
            if is_explicit_unit and not (forbid_neutral_attack_hijack and neutral_attack_hijack):
                cmd["target_kind"] = "unit"
                cmd["target_unit_tag"] = tgt_tag
            else:
                cmd["target_kind"] = "point"
                cmd["target_x"] = wx
                cmd["target_y"] = wy
        else:
            if tgt_tag > 0 and tgt_alliance == 3:
                neutral_hijack = True
                if is_atk_or_move:
                    neutral_attack_hijack = True
            if tgt_tag > 0 and tgt_alliance in (3, 4) and not (forbid_neutral_attack_hijack and neutral_attack_hijack):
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
        "n_units": len(best_exec_tags),
        "fallback_units": fallback_used,
        "neutral_hijack": neutral_hijack,
        "neutral_attack_hijack": neutral_attack_hijack,
        "target_kind": cmd["target_kind"],
    }
