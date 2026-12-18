"""Data utilities and LZ4 in-RAM shard datasets for sc-rl."""

from .shard_dataset import (
    InRAMShardDataset,
    TrajectoryChunk,
    collate_sequence_batch,
    make_synthetic_episode,
    read_shard,
    write_shard,
)

__all__ = [
    "InRAMShardDataset",
    "TrajectoryChunk",
    "collate_sequence_batch",
    "make_synthetic_episode",
    "read_shard",
    "write_shard",
]
