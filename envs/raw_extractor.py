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
from typing import Any

import numpy as np

from common.models.config import SCMoEFormerConfig
from envs.protocol import RACE_ACTION_SLICES, Race, build_race_static_action_mask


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

    def extract_step(self, obs_resp: Any) -> dict[str, np.ndarray]:
        """Extracts one frame's observation, masks, and executed player action from ResponseObservation."""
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
            entities[idx, 12] = float(u.is_selected)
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

        for action in obs_resp.actions:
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
