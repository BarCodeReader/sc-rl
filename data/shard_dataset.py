"""Compressed LZ4 trajectory shard writer and In-RAM DDP Dataset for 1.6 TB RAM H100 nodes."""

from __future__ import annotations

import io
import json
import math
import pickle
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from common.models import ActionMasks, ActionSample, SCMoEFormerConfig, SequenceInput

try:
    import lz4.frame as _lz4_frame  # type: ignore[import-not-found]
except ImportError:
    _lz4_frame = None


def compress_bytes(raw: bytes) -> tuple[bytes, str]:
    """Compresses bytes with LZ4 when available, falling back to fast zlib."""
    if _lz4_frame is not None:
        return _lz4_frame.compress(raw, compression_level=1), "lz4"
    return zlib.compress(raw, level=1), "zlib"


def decompress_bytes(blob: bytes, codec: str) -> bytes:
    if codec == "lz4":
        if _lz4_frame is None:
            raise RuntimeError("Shard was compressed with lz4, please `pip install lz4`.")
        return _lz4_frame.decompress(blob)
    if codec == "zlib":
        return zlib.decompress(blob)
    raise ValueError(f"Unsupported shard codec: {codec}")


def serialize_episode(ep: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **ep)
    return buf.getvalue()


def deserialize_episode(raw: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(raw), allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def write_shard(episodes: list[dict[str, np.ndarray]], out_path: Path) -> dict[str, Any]:
    """Packs multiple episode dicts into one compressed shard file."""
    packed_items = [serialize_episode(ep) for ep in episodes]
    # Simple framed binary format: uint32 count + [uint32 len + payload]...
    buf = io.BytesIO()
    buf.write(len(packed_items).to_bytes(4, "little"))
    for item in packed_items:
        buf.write(len(item).to_bytes(4, "little"))
        buf.write(item)
    compressed, codec = compress_bytes(buf.getvalue())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(compressed)
    return {
        "file": out_path.name,
        "codec": codec,
        "num_episodes": len(episodes),
        "num_steps": int(sum(int(ep["scalar"].shape[0]) for ep in episodes)),
        "size_bytes": len(compressed),
    }


def read_shard(path: Path, codec: str) -> list[dict[str, np.ndarray]]:
    raw = decompress_bytes(path.read_bytes(), codec)
    mv = memoryview(raw)
    offset = 0
    count = int.from_bytes(mv[offset : offset + 4], "little")
    offset += 4
    episodes: list[dict[str, np.ndarray]] = []
    for _ in range(count):
        length = int.from_bytes(mv[offset : offset + 4], "little")
        offset += 4
        episodes.append(deserialize_episode(bytes(mv[offset : offset + length])))
        offset += length
    return episodes


@dataclass
class TrajectoryChunk:
    seq: SequenceInput
    actions: ActionSample


class InRAMShardDataset(Dataset):
    """High-throughput trajectory chunk dataset designed for 1.6 TB RAM H100 nodes.

    Preloads compressed shards (or decoded chunks) into RAM / `/dev/shm` and serves
    fixed-length `unroll_length` slices cleanly across DDP ranks.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        unroll_length: int = 64,
        preload_in_ram: bool = True,
        rank: int = 0,
        world_size: int = 1,
        split: str = "all",
        val_ratio: float = 0.0,
        compress_chunks: bool | str = "auto",
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.unroll_length = unroll_length
        self.preload_in_ram = preload_in_ram
        self.split = split
        self.val_ratio = float(val_ratio)

        index_path = self.shard_dir / "index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"Shard index not found: {index_path}")
        self.index: dict[str, Any] = json.loads(index_path.read_text(encoding="utf-8"))
        all_shards: list[dict[str, Any]] = self.index["shards"]
        if not all_shards:
            raise ValueError(f"Shard index {index_path} contains 0 shards.")

        # Partition shards across DDP ranks (if fewer shards than ranks, wrap cleanly)
        if len(all_shards) >= world_size:
            self.shards = [s for i, s in enumerate(all_shards) if i % world_size == rank]
        else:
            self.shards = all_shards

        # Auto-enable per-chunk LZ4 in-RAM storage for large datasets (> 4 GB compressed / ~40+ GB raw)
        # so 50+ GB datasets use ~7 GB/rank instead of 1.2+ TB decompressed RAM.
        total_mb = float(self.index.get("total_size_mb", 0.0) or 0.0)
        if compress_chunks == "auto":
            self.compress_chunks = total_mb > 4096.0
        else:
            self.compress_chunks = bool(compress_chunks)
        self._chunk_codec = "lz4" if _lz4_frame is not None else "zlib"

        self._episodes: list[dict[str, np.ndarray]] = []
        self._chunk_refs: list[tuple[int, int]] = []  # (ep_idx, start_step)
        self._compressed_chunks: list[bytes] = []

        t0 = time.perf_counter()
        val_mod = max(2, round(1.0 / self.val_ratio)) if (self.val_ratio > 0.0 and split in ("train", "val")) else 0
        global_ep_counter = 0
        kept_episodes = 0
        compressed_bytes = 0

        def _append_episode(ep: dict[str, np.ndarray]) -> None:
            nonlocal kept_episodes, compressed_bytes
            kept_episodes += 1
            n_steps = int(ep["scalar"].shape[0])
            n_chunks = max(1, math.ceil(n_steps / self.unroll_length))
            if self.compress_chunks:
                t_len = self.unroll_length
                for c in range(n_chunks):
                    start = min(c * t_len, max(0, n_steps - t_len))
                    chunk = {k: np.ascontiguousarray(self._slice_pad(v, start, t_len)) for k, v in ep.items()}
                    raw = pickle.dumps(chunk, protocol=5)
                    if _lz4_frame is not None:
                        blob = _lz4_frame.compress(raw, compression_level=0)
                    else:
                        blob = zlib.compress(raw, level=1)
                    self._compressed_chunks.append(blob)
                    compressed_bytes += len(blob)
            else:
                ep_idx = len(self._episodes)
                self._episodes.append(ep)
                for c in range(n_chunks):
                    start = min(c * self.unroll_length, max(0, n_steps - self.unroll_length))
                    self._chunk_refs.append((ep_idx, start))

        for meta in self.shards:
            ep_list = read_shard(self.shard_dir / meta["file"], meta["codec"])
            for ep in ep_list:
                is_val_ep = (val_mod > 0) and (global_ep_counter % val_mod == 0)
                global_ep_counter += 1
                if split == "train" and is_val_ep:
                    continue
                if split == "val" and not is_val_ep:
                    continue
                _append_episode(ep)
            del ep_list

        # Safety fallback if a tiny smoke shard had too few episodes for val split
        if kept_episodes == 0 and split == "val" and self.shards:
            ep_list = read_shard(self.shard_dir / self.shards[0]["file"], self.shards[0]["codec"])
            if ep_list:
                _append_episode(ep_list[0])
            del ep_list

        if rank == 0 and (self.compress_chunks or total_mb > 1024.0):
            dt = time.perf_counter() - t0
            mem_info = (
                f"lz4_ram={compressed_bytes / (1024**3):.2f}GB"
                if self.compress_chunks
                else f"raw_episodes={len(self._episodes)}"
            )
            print(
                f"[InRAMShardDataset] rank={rank} split={split} shards={len(self.shards)} "
                f"episodes={kept_episodes} chunks={len(self)} ({mem_info}) loaded in {dt:.1f}s",
                flush=True,
            )

    def __len__(self) -> int:
        return len(self._compressed_chunks) if self.compress_chunks else len(self._chunk_refs)

    def _slice_pad(self, arr: np.ndarray, start: int, length: int) -> np.ndarray:
        end = start + length
        n = arr.shape[0]
        if end <= n:
            return arr[start:end]
        pad_n = end - n
        pad_shape = (pad_n, *arr.shape[1:])
        pad = np.repeat(arr[-1:], pad_n, axis=0) if n > 0 else np.zeros(pad_shape, dtype=arr.dtype)
        return np.concatenate([arr[start:n], pad], axis=0)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        if self.compress_chunks:
            raw = decompress_bytes(self._compressed_chunks[idx], self._chunk_codec)
            return pickle.loads(raw)
        ep_idx, start = self._chunk_refs[idx]
        ep = self._episodes[ep_idx]
        t = self.unroll_length
        return {k: self._slice_pad(v, start, t) for k, v in ep.items()}


def collate_sequence_batch(
    samples: list[dict[str, np.ndarray]],
    device: torch.device | str = "cpu",
) -> TrajectoryChunk:
    """Collates B trajectory chunk dicts into (SequenceInput, ActionSample)."""
    dev = torch.device(device)
    nb = dev.type == "cuda"

    def _stack(key: str, dtype: torch.dtype) -> torch.Tensor:
        arr = np.stack([s[key] for s in samples], axis=0)
        return torch.from_numpy(arr).to(device=dev, dtype=dtype, non_blocking=nb)

    masks = ActionMasks(
        action_type=_stack("action_type_mask", torch.bool),
        selected_units=_stack("selected_units_mask", torch.bool),
        target_unit=_stack("target_unit_mask", torch.bool),
        target_xy_coarse=_stack("target_xy_coarse_mask", torch.bool),
    )
    seq = SequenceInput(
        scalar=_stack("scalar", torch.float32),
        spatial=_stack("spatial", torch.float32),
        entities=_stack("entities", torch.float32),
        entity_xy=_stack("entity_xy", torch.float32),
        entity_mask=_stack("entity_mask", torch.bool),
        self_race=_stack("self_race", torch.long),
        opp_race=_stack("opp_race", torch.long),
        masks=masks,
        privileged_state=_stack("privileged_state", torch.float32) if "privileged_state" in samples[0] else None,
    )
    actions = ActionSample(
        action_type=_stack("act_type", torch.long),
        delay=_stack("act_delay", torch.long),
        queued=_stack("act_queued", torch.long),
        selected_units=_stack("act_selected_units", torch.long),
        target_unit=_stack("act_target_unit", torch.long),
        target_xy_coarse=_stack("act_target_xy_coarse", torch.long),
        target_xy_fine=_stack("act_target_xy_fine", torch.long),
    )
    return TrajectoryChunk(seq=seq, actions=actions)


def make_synthetic_episode(
    cfg: SCMoEFormerConfig,
    self_race: int,
    opp_race: int,
    num_steps: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Generates one realistic All-Race episode with strictly legal actions for SL/pipeline tests."""
    from envs.protocol import Race, build_race_static_action_mask

    rng = np.random.default_rng(seed)
    n_e = cfg.entity_max_count
    race_enum = Race(self_race)
    static_mask = build_race_static_action_mask(race_enum, cfg.num_action_types)
    legal_action_ids = np.where(static_mask)[0]

    scalar = rng.standard_normal((num_steps, cfg.scalar_dim)).astype(np.float16)
    spatial = rng.standard_normal((num_steps, cfg.spatial_channels, cfg.spatial_size, cfg.spatial_size)).astype(np.float16)
    entities = rng.standard_normal((num_steps, n_e, cfg.entity_dim)).astype(np.float16)
    entity_xy = rng.random((num_steps, n_e, 2)).astype(np.float16)
    privileged_state = rng.standard_normal((num_steps, cfg.privileged_dim)).astype(np.float16)

    entity_mask = np.zeros((num_steps, n_e), dtype=bool)
    selected_units_mask = np.zeros((num_steps, n_e), dtype=bool)
    target_unit_mask = np.zeros((num_steps, n_e), dtype=bool)
    action_type_mask = np.zeros((num_steps, cfg.num_action_types), dtype=bool)
    target_xy_coarse_mask = np.ones((num_steps, cfg.num_spatial_tokens), dtype=bool)

    act_type = np.zeros(num_steps, dtype=np.int32)
    act_delay = rng.integers(0, cfg.num_delays, size=num_steps, dtype=np.int32)
    act_queued = rng.integers(0, cfg.num_queued, size=num_steps, dtype=np.int32)
    act_selected_units = np.full((num_steps, cfg.selected_units_max_k), n_e, dtype=np.int32)  # EOF = n_e
    act_target_unit = np.zeros(num_steps, dtype=np.int32)
    act_target_xy_coarse = rng.integers(0, cfg.num_spatial_tokens, size=num_steps, dtype=np.int32)
    act_target_xy_fine = rng.integers(0, cfg.num_fine_cells, size=num_steps, dtype=np.int32)

    for t in range(num_steps):
        valid_n = int(rng.integers(16, min(64, n_e)))
        own_n = max(4, valid_n // 2)
        entity_mask[t, :valid_n] = True
        selected_units_mask[t, :own_n] = True
        target_unit_mask[t, :valid_n] = True

        action_type_mask[t] = static_mask
        act_type[t] = int(rng.choice(legal_action_ids))
        k_pick = int(rng.integers(1, min(4, cfg.selected_units_max_k)))
        picked = rng.choice(own_n, size=k_pick, replace=False)
        act_selected_units[t, :k_pick] = picked
        act_target_unit[t] = int(rng.integers(0, valid_n))

    return {
        "scalar": scalar,
        "spatial": spatial,
        "entities": entities,
        "entity_xy": entity_xy,
        "entity_mask": entity_mask,
        "privileged_state": privileged_state,
        "self_race": np.full(num_steps, self_race, dtype=np.int8),
        "opp_race": np.full(num_steps, opp_race, dtype=np.int8),
        "action_type_mask": action_type_mask,
        "selected_units_mask": selected_units_mask,
        "target_unit_mask": target_unit_mask,
        "target_xy_coarse_mask": target_xy_coarse_mask,
        "act_type": act_type,
        "act_delay": act_delay,
        "act_queued": act_queued,
        "act_selected_units": act_selected_units,
        "act_target_unit": act_target_unit,
        "act_target_xy_coarse": act_target_xy_coarse,
        "act_target_xy_fine": act_target_xy_fine,
    }
