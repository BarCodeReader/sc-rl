"""Unified All-Race StarCraft II environment adapters and 160-worker pool."""

from .protocol import (
    ALL_PLAYABLE_RACES,
    RACE_ACTION_SLICES,
    SHARED_ACTION_SLICE,
    Race,
    RawObservation,
    build_race_static_action_mask,
    collate_observations,
    make_synthetic_observation,
    sample_matchup,
    validate_all_race_action_masks,
)
from .sc2_worker_pool import SC2WorkerPool, WorkerConfig

__all__ = [
    "ALL_PLAYABLE_RACES",
    "RACE_ACTION_SLICES",
    "SHARED_ACTION_SLICE",
    "Race",
    "RawObservation",
    "SC2WorkerPool",
    "WorkerConfig",
    "build_race_static_action_mask",
    "collate_observations",
    "make_synthetic_observation",
    "sample_matchup",
    "validate_all_race_action_masks",
]
