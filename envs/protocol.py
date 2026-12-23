"""Unified All-Race StarCraft II Raw Protocol & Legal Action Masking Contract.

Aligned with AlphaStar / DI-star 564-action Raw interface across Zerg, Terran, and Protoss.
Provides strict race-partitioned action legality masks and batch collation utilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

import numpy as np
import torch

from common.models.action_heads import ActionMasks
from common.models.config import SCMoEFormerConfig
from common.models.sc_moe_former import StepInput


class Race(IntEnum):
    ZERG = 0
    TERRAN = 1
    PROTOSS = 2
    UNKNOWN = 3


ALL_PLAYABLE_RACES: tuple[Race, ...] = (Race.ZERG, Race.TERRAN, Race.PROTOSS)

# Standardized action index partitions:
#   Legacy v1-v5 (564 actions):
#     [0, 64) Shared | [64, 230) Zerg | [230, 398) Terran | [398, 564) Protoss
#   Collision-free v6 (640 actions):
#     [0, 64) Shared | [64, 256) Zerg | [256, 448) Terran | [448, 640) Protoss
SHARED_ACTION_SLICE = slice(0, 64)
RACE_ACTION_SLICES: dict[Race, slice] = {
    Race.ZERG: slice(64, 230),
    Race.TERRAN: slice(230, 398),
    Race.PROTOSS: slice(398, 564),
}
RACE_ACTION_SLICES_V6: dict[Race, slice] = {
    Race.ZERG: slice(64, 256),
    Race.TERRAN: slice(256, 448),
    Race.PROTOSS: slice(448, 640),
}


def get_race_action_slices(num_action_types: int = 564) -> dict[Race, slice]:
    """Returns the race-partitioned action slices matching `num_action_types` (564 legacy or 640 v6)."""
    if int(num_action_types) == 640:
        return RACE_ACTION_SLICES_V6
    return RACE_ACTION_SLICES


def build_race_static_action_mask(race: Race, num_action_types: int = 564) -> np.ndarray:
    """Returns a bool mask (num_action_types,) of actions structurally belonging to `race` + shared."""
    mask = np.zeros(num_action_types, dtype=bool)
    mask[SHARED_ACTION_SLICE] = True
    slices = get_race_action_slices(num_action_types)
    if race in slices:
        mask[slices[race]] = True
    return mask


def validate_all_race_action_masks(mask: np.ndarray, race: Race) -> None:
    """Strict assertion verifying no cross-race illegal actions leak into `mask`."""
    allowed = build_race_static_action_mask(race, num_action_types=mask.shape[-1])
    leaked = mask & (~allowed)
    if np.any(leaked):
        bad_ids = np.where(leaked)[0][:10].tolist()
        raise AssertionError(f"Illegal cross-race actions enabled for {race.name}: {bad_ids}")
    if not np.any(mask):
        raise AssertionError(f"Action mask for {race.name} has zero legal actions (no-op must be enabled)")


def sample_matchup(
    rng: np.random.Generator,
    race_weights: Sequence[float] = (1.0, 1.0, 1.0),
) -> tuple[Race, Race]:
    """Samples (player1_race, player2_race) across all 6 matchups (or tilted toward a lead race)."""
    probs = np.asarray(race_weights, dtype=np.float64)
    probs = probs / probs.sum()
    r1 = Race(int(rng.choice(3, p=probs)))
    r2 = Race(int(rng.choice(3, p=probs)))
    return r1, r2


@dataclass
class RawObservation:
    """Single-agent numpy observation returned by an SC2 worker process."""

    scalar: np.ndarray  # (scalar_dim,) float32
    spatial: np.ndarray  # (C, 64, 64) float32
    entities: np.ndarray  # (N_e, entity_dim) float32
    entity_xy: np.ndarray  # (N_e, 2) float32 in [0, 1]
    entity_mask: np.ndarray  # (N_e,) bool
    self_race: int  # 0=Z, 1=T, 2=P
    opp_race: int  # 0=Z, 1=T, 2=P, 3=Unknown
    action_type_mask: np.ndarray  # (564,) bool
    selected_units_mask: np.ndarray  # (N_e,) bool
    target_unit_mask: np.ndarray  # (N_e,) bool
    target_xy_coarse_mask: np.ndarray  # (coarse*coarse,) bool
    privileged_state: np.ndarray | None = None  # (privileged_dim,) float32


def collate_observations(
    obs_list: Sequence[RawObservation],
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> StepInput:
    """Batches N worker RawObservations into a single StepInput tensor bundle."""
    scalar = torch.from_numpy(np.stack([o.scalar for o in obs_list])).to(device=device, dtype=dtype)
    spatial = torch.from_numpy(np.stack([o.spatial for o in obs_list])).to(device=device, dtype=dtype)
    entities = torch.from_numpy(np.stack([o.entities for o in obs_list])).to(device=device, dtype=dtype)
    entity_xy = torch.from_numpy(np.stack([o.entity_xy for o in obs_list])).to(device=device, dtype=dtype)
    entity_mask = torch.from_numpy(np.stack([o.entity_mask for o in obs_list])).to(device=device, dtype=torch.bool)
    self_race = torch.tensor([o.self_race for o in obs_list], dtype=torch.long, device=device)
    opp_race = torch.tensor([o.opp_race for o in obs_list], dtype=torch.long, device=device)

    masks = ActionMasks(
        action_type=torch.from_numpy(np.stack([o.action_type_mask for o in obs_list])).to(device=device, dtype=torch.bool),
        selected_units=torch.from_numpy(np.stack([o.selected_units_mask for o in obs_list])).to(
            device=device, dtype=torch.bool
        ),
        target_unit=torch.from_numpy(np.stack([o.target_unit_mask for o in obs_list])).to(
            device=device, dtype=torch.bool
        ),
        target_xy_coarse=torch.from_numpy(np.stack([o.target_xy_coarse_mask for o in obs_list])).to(
            device=device, dtype=torch.bool
        ),
    )

    priv = None
    if obs_list[0].privileged_state is not None:
        priv = torch.from_numpy(np.stack([o.privileged_state for o in obs_list])).to(device=device, dtype=dtype)

    return StepInput(
        scalar=scalar,
        spatial=spatial,
        entities=entities,
        entity_xy=entity_xy,
        entity_mask=entity_mask,
        self_race=self_race,
        opp_race=opp_race,
        masks=masks,
        privileged_state=priv,
    )


def make_synthetic_observation(cfg: SCMoEFormerConfig, race: Race, opp_race: Race, rng: np.random.Generator) -> RawObservation:
    """Generates a structurally valid All-Race RawObservation for unit tests and mock benchmarking."""
    n_e = cfg.entity_max_count
    valid_count = int(rng.integers(low=16, high=min(96, n_e)))

    entity_mask = np.zeros(n_e, dtype=bool)
    entity_mask[:valid_count] = True

    own_count = max(4, valid_count // 2)
    selected_units_mask = np.zeros(n_e, dtype=bool)
    selected_units_mask[:own_count] = True

    target_unit_mask = entity_mask.copy()

    action_mask = build_race_static_action_mask(race, cfg.num_action_types)
    # Randomly turn off half of non-noop actions to mimic dynamic tech-tree gating
    dynamic_gate = rng.random(cfg.num_action_types) > 0.4
    dynamic_gate[0] = True  # No-op always legal
    action_mask = action_mask & dynamic_gate
    validate_all_race_action_masks(action_mask, race)

    return RawObservation(
        scalar=rng.standard_normal(cfg.scalar_dim).astype(np.float32),
        spatial=rng.standard_normal((cfg.spatial_channels, cfg.spatial_size, cfg.spatial_size)).astype(np.float32),
        entities=rng.standard_normal((n_e, cfg.entity_dim)).astype(np.float32),
        entity_xy=rng.random((n_e, 2)).astype(np.float32),
        entity_mask=entity_mask,
        self_race=int(race),
        opp_race=int(opp_race),
        action_type_mask=action_mask,
        selected_units_mask=selected_units_mask,
        target_unit_mask=target_unit_mask,
        target_xy_coarse_mask=np.ones(cfg.num_spatial_tokens, dtype=bool),
        privileged_state=rng.standard_normal(cfg.privileged_dim).astype(np.float32),
    )
