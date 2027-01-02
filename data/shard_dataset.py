"""Compressed LZ4 trajectory shard writer and In-RAM DDP Dataset for 1.6 TB RAM H100 nodes."""

from __future__ import annotations

import concurrent.futures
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
from torch.utils.data import Dataset, IterableDataset

from common.models import ActionMasks, ActionSample, SCMoEFormerConfig, SequenceInput
from envs.raw_extractor import pack_spatial_v6, pack_spatial_v8, unpack_action_mask_v7, unpack_spatial_v8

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


def write_shard_streaming(
    compressed_episodes: list[tuple[bytes, str, int]],
    out_path: Path,
) -> dict[str, Any]:
    """Streams per-episode compressed blobs into a standard framed shard file (< 0.8 GB peak RAM/worker).

    Produces the exact same on-disk binary format as `write_shard()`, fully compatible with `read_shard()`.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".bin.tmp")
    total_steps = sum(int(n_s) for _, _, n_s in compressed_episodes)
    count_hdr = len(compressed_episodes).to_bytes(4, "little")

    if _lz4_frame is not None:
        codec = "lz4"
        with _lz4_frame.open(tmp_path, mode="wb", compression_level=1) as fh:
            fh.write(count_hdr)
            for blob, b_codec, _ in compressed_episodes:
                raw = decompress_bytes(blob, b_codec)
                fh.write(len(raw).to_bytes(4, "little"))
                fh.write(raw)
                del raw
    else:
        codec = "zlib"
        comp = zlib.compressobj(level=1)
        with tmp_path.open("wb") as fh:
            fh.write(comp.compress(count_hdr))
            for blob, b_codec, _ in compressed_episodes:
                raw = decompress_bytes(blob, b_codec)
                fh.write(comp.compress(len(raw).to_bytes(4, "little")))
                fh.write(comp.compress(raw))
                del raw
            fh.write(comp.flush())

    tmp_path.replace(out_path)
    return {
        "file": out_path.name,
        "codec": codec,
        "num_episodes": len(compressed_episodes),
        "num_steps": int(total_steps),
        "size_bytes": int(out_path.stat().st_size),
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
    is_winner: torch.Tensor | None = None


_OBS_KEYS: tuple[str, ...] = (
    "scalar",
    "spatial",
    "spatial_bits",
    "spatial_u8",
    "entities",
    "entity_xy",
    "entity_mask",
    "privileged_state",
    "self_race",
    "opp_race",
    "action_type_mask",
    "action_type_mask_bits",
    "selected_units_mask",
    "target_unit_mask",
    "target_xy_coarse_mask",
    "is_winner",
)
_ACT_KEYS: tuple[str, ...] = (
    "act_type",
    "act_delay",
    "act_queued",
    "act_selected_units",
    "act_target_unit",
    "act_target_xy_coarse",
    "act_target_xy_fine",
    "act_has_target_unit",
    "act_has_target_xy",
)


def align_episode_causal(
    ep: dict[str, np.ndarray],
    shift_action: bool = True,
    zero_is_selected: bool = True,
) -> dict[str, np.ndarray]:
    """Fixes 1-frame post-action replay alignment (`obs[t] -> act[t+1]`) and strips replay-only `is_selected`.

    Legacy SC2 replay shards stored `(obs_{t+1}, act_t)` in the same frame because `step(8); observe()`
    returns the post-action state alongside the actions executed during those 8 loops. Pairing `obs[t]`
    with `act[t+1]` restores strict causal pre-action -> next-action supervision with ZERO re-decoding!
    """
    n_steps = int(ep["scalar"].shape[0])
    out: dict[str, np.ndarray] = {}

    if shift_action and n_steps >= 2:
        t_new = n_steps - 1
        for k, v in ep.items():
            if k in _ACT_KEYS:
                out[k] = v[1 : t_new + 1].copy()
            elif k in _OBS_KEYS:
                out[k] = v[:t_new].copy()
            else:
                out[k] = v[:t_new].copy()

        # Exact causal last_action_type: action executed immediately BEFORE obs[t] is original act_type[t]
        if "action_type_mask" in out:
            num_act = int(out["action_type_mask"].shape[-1])
        elif "action_type_mask_bits" in out:
            num_act = int(out["action_type_mask_bits"].shape[-1]) * 8
        else:
            num_act = 564
        prev_act = ep["act_type"][:t_new].astype(np.float32) / float(max(1, num_act))
        out["scalar"][:, 11] = prev_act.astype(out["scalar"].dtype)

        # Guarantee shifted ground-truth action is marked legal in action_type_mask
        if "action_type_mask" in out and "act_type" in out:
            rows = np.arange(t_new)
            a_ids = np.clip(out["act_type"].astype(np.int64), 0, num_act - 1)
            out["action_type_mask"][rows, a_ids] = True
        elif "action_type_mask_bits" in out and "act_type" in out:
            rows = np.arange(t_new)
            a_ids = np.clip(out["act_type"].astype(np.int64), 0, num_act - 1)
            out["action_type_mask_bits"][rows, a_ids >> 3] |= (1 << (a_ids & 7)).astype(np.uint8)

        # Clean rare 1-frame unit-birth index shifts in selected_units: map non-selectable slots to <EOF>
        if "act_selected_units" in out and "selected_units_mask" in out:
            sel = out["act_selected_units"]
            sel_mask = out["selected_units_mask"]
            n_ent = int(sel_mask.shape[-1])
            in_bounds = (sel >= 0) & (sel < n_ent)
            clamped = np.clip(sel, 0, n_ent - 1)
            valid = in_bounds & np.take_along_axis(sel_mask, clamped, axis=1)
            bad = in_bounds & ~valid
            if bool(bad.any()):
                sel[bad] = n_ent
    else:
        for k, v in ep.items():
            out[k] = v.copy() if (zero_is_selected and k == "entities") else v

    if zero_is_selected and "entities" in out and out["entities"].shape[-1] > 12:
        if not out["entities"].flags.writeable:
            out["entities"] = out["entities"].copy()
        out["entities"][:, :, 12] = 0.0

    return out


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
        causal_align: bool = False,
        zero_is_selected: bool = False,
        last_action_dropout: float = 0.0,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.unroll_length = unroll_length
        self.preload_in_ram = preload_in_ram
        self.split = split
        self.val_ratio = float(val_ratio)
        self.causal_align = bool(causal_align)
        self.zero_is_selected = bool(zero_is_selected)
        self.last_action_dropout = float(max(0.0, min(1.0, last_action_dropout)))

        index_path = self.shard_dir / "index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"Shard index not found: {index_path}")
        self.index: dict[str, Any] = json.loads(index_path.read_text(encoding="utf-8"))
        self._need_causal_shift = self.causal_align and not bool(self.index.get("causal_aligned", False))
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

        if split == "_empty":
            return

        t0 = time.perf_counter()
        val_mod = max(2, round(1.0 / self.val_ratio)) if (self.val_ratio > 0.0 and split in ("train", "val")) else 0
        kept_episodes, compressed_bytes = self._load_shards_parallel(
            self.shards, split=split, val_mod=val_mod, rank=rank, total_mb=total_mb
        )

        # Safety fallback if a tiny smoke shard had too few episodes for val split
        if kept_episodes == 0 and split == "val" and self.shards:
            ep_list = read_shard(self.shard_dir / self.shards[0]["file"], self.shards[0]["codec"])
            if ep_list:
                kept_episodes, compressed_bytes = self._ingest_episode_list([ep_list[0]])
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

    def _compress_episode_chunks(self, ep: dict[str, np.ndarray]) -> list[bytes]:
        t_len = self.unroll_length
        n_steps = int(ep["scalar"].shape[0])
        n_chunks = max(1, math.ceil(n_steps / t_len))
        out: list[bytes] = []
        for c in range(n_chunks):
            start = min(c * t_len, max(0, n_steps - t_len))
            chunk = {k: np.ascontiguousarray(self._slice_pad(v, start, t_len)) for k, v in ep.items()}
            raw = pickle.dumps(chunk, protocol=5)
            if _lz4_frame is not None:
                out.append(_lz4_frame.compress(raw, compression_level=0))
            else:
                out.append(zlib.compress(raw, level=1))
        return out

    def _prepare_ep(self, ep: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self._need_causal_shift or self.zero_is_selected:
            return align_episode_causal(
                ep,
                shift_action=self._need_causal_shift,
                zero_is_selected=self.zero_is_selected,
            )
        return ep

    def _ingest_episode_list(self, episodes: list[dict[str, np.ndarray]], already_prepared: bool = False) -> tuple[int, int]:
        kept = 0
        comp_bytes = 0
        for ep in episodes:
            if not already_prepared:
                ep = self._prepare_ep(ep)
            kept += 1
            if self.compress_chunks:
                blobs = self._compress_episode_chunks(ep)
                self._compressed_chunks.extend(blobs)
                comp_bytes += sum(len(b) for b in blobs)
            else:
                ep_idx = len(self._episodes)
                self._episodes.append(ep)
                n_steps = int(ep["scalar"].shape[0])
                n_chunks = max(1, math.ceil(n_steps / self.unroll_length))
                for c in range(n_chunks):
                    start = min(c * self.unroll_length, max(0, n_steps - self.unroll_length))
                    self._chunk_refs.append((ep_idx, start))
        return kept, comp_bytes

    def _process_one_shard(
        self,
        shard_idx: int,
        meta: dict[str, Any],
        split: str,
        val_mod: int,
    ) -> tuple[list[bytes], list[dict[str, np.ndarray]], int, int]:
        ep_list = read_shard(self.shard_dir / meta["file"], meta["codec"])
        blobs: list[bytes] = []
        raw_eps: list[dict[str, np.ndarray]] = []
        kept = 0
        comp_bytes = 0
        for local_i, ep in enumerate(ep_list):
            # Deterministic per-episode split independent of shard load order
            ep_key = shard_idx * 1000 + local_i
            is_val_ep = (val_mod > 0) and (ep_key % val_mod == 0)
            if split == "train" and is_val_ep:
                continue
            if split == "val" and not is_val_ep:
                continue
            ep = self._prepare_ep(ep)
            kept += 1
            if self.compress_chunks:
                ep_blobs = self._compress_episode_chunks(ep)
                blobs.extend(ep_blobs)
                comp_bytes += sum(len(b) for b in ep_blobs)
            else:
                raw_eps.append(ep)
        del ep_list
        return blobs, raw_eps, kept, comp_bytes

    def _load_shards_parallel(
        self,
        shards: list[dict[str, Any]],
        split: str,
        val_mod: int,
        rank: int,
        total_mb: float,
    ) -> tuple[int, int]:
        n_workers = min(8, len(shards)) if (self.compress_chunks and len(shards) > 1) else 1
        kept_total = 0
        comp_total = 0
        done_cnt = 0
        t0 = time.perf_counter()

        def _consume(res: tuple[list[bytes], list[dict[str, np.ndarray]], int, int]) -> None:
            nonlocal kept_total, comp_total, done_cnt
            blobs, raw_eps, kept, cbytes = res
            done_cnt += 1
            kept_total += kept
            comp_total += cbytes
            if self.compress_chunks:
                self._compressed_chunks.extend(blobs)
            else:
                for ep in raw_eps:
                    ep_idx = len(self._episodes)
                    self._episodes.append(ep)
                    n_steps = int(ep["scalar"].shape[0])
                    n_chunks = max(1, math.ceil(n_steps / self.unroll_length))
                    for c in range(n_chunks):
                        start = min(c * self.unroll_length, max(0, n_steps - self.unroll_length))
                        self._chunk_refs.append((ep_idx, start))
            if rank == 0 and (self.compress_chunks or total_mb > 1024.0) and (done_cnt % 6 == 0 or done_cnt == len(shards)):
                print(
                    f"[InRAMShardDataset] rank=0 split={split} progress {done_cnt}/{len(shards)} shards "
                    f"({comp_total / (1024**3):.2f}GB, {time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        if n_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(self._process_one_shard, i, meta, split, val_mod) for i, meta in enumerate(shards)]
                for fut in concurrent.futures.as_completed(futs):
                    _consume(fut.result())
        else:
            for i, meta in enumerate(shards):
                _consume(self._process_one_shard(i, meta, split, val_mod))
        return kept_total, comp_total

    @classmethod
    def load_train_and_val(
        cls,
        shard_dir: str | Path,
        unroll_length: int = 64,
        preload_in_ram: bool = True,
        rank: int = 0,
        world_size: int = 1,
        val_ratio: float = 0.1,
        compress_chunks: bool | str = "auto",
        causal_align: bool = False,
        zero_is_selected: bool = False,
        last_action_dropout: float = 0.0,
    ) -> tuple["InRAMShardDataset", "InRAMShardDataset"]:
        """Loads BOTH train (1 - val_ratio) and val (val_ratio) in ONE single pass over this rank's shards.

        Eliminates double shard reading on Rank 0 so all DDP ranks finish loading at the exact same time.
        """
        train_ds = cls(
            shard_dir=shard_dir,
            unroll_length=unroll_length,
            preload_in_ram=preload_in_ram,
            rank=rank,
            world_size=world_size,
            split="_empty",
            val_ratio=val_ratio,
            compress_chunks=compress_chunks,
            causal_align=causal_align,
            zero_is_selected=zero_is_selected,
            last_action_dropout=last_action_dropout,
        )
        val_ds = cls(
            shard_dir=shard_dir,
            unroll_length=unroll_length,
            preload_in_ram=preload_in_ram,
            rank=rank,
            world_size=world_size,
            split="_empty",
            val_ratio=val_ratio,
            compress_chunks=compress_chunks,
            causal_align=causal_align,
            zero_is_selected=zero_is_selected,
            last_action_dropout=0.0,
        )
        train_ds.split = "train"
        val_ds.split = "val"

        val_mod = max(2, round(1.0 / val_ratio)) if val_ratio > 0.0 else 0
        shards = train_ds.shards
        total_mb = float(train_ds.index.get("total_size_mb", 0.0) or 0.0)
        n_workers = min(8, len(shards)) if (train_ds.compress_chunks and len(shards) > 1) else 1
        t0 = time.perf_counter()

        def _split_one_shard(shard_idx: int, meta: dict[str, Any]):
            ep_list = read_shard(train_ds.shard_dir / meta["file"], meta["codec"])
            tr_blobs: list[bytes] = []
            va_blobs: list[bytes] = []
            tr_raw: list[dict[str, np.ndarray]] = []
            va_raw: list[dict[str, np.ndarray]] = []
            tr_ep = va_ep = tr_b = va_b = 0
            for local_i, ep in enumerate(ep_list):
                is_val_ep = (val_mod > 0) and ((shard_idx * 1000 + local_i) % val_mod == 0)
                if is_val_ep:
                    ep_p = val_ds._prepare_ep(ep)
                    va_ep += 1
                    if val_ds.compress_chunks:
                        b = val_ds._compress_episode_chunks(ep_p)
                        va_blobs.extend(b)
                        va_b += sum(len(x) for x in b)
                    else:
                        va_raw.append(ep_p)
                else:
                    ep_p = train_ds._prepare_ep(ep)
                    tr_ep += 1
                    if train_ds.compress_chunks:
                        b = train_ds._compress_episode_chunks(ep_p)
                        tr_blobs.extend(b)
                        tr_b += sum(len(x) for x in b)
                    else:
                        tr_raw.append(ep_p)
            del ep_list
            return tr_blobs, va_blobs, tr_raw, va_raw, tr_ep, va_ep, tr_b, va_b

        tr_eps = va_eps = tr_bytes = va_bytes = done_cnt = 0

        def _consume_pair(res) -> None:
            nonlocal tr_eps, va_eps, tr_bytes, va_bytes, done_cnt
            tb, vb, tr, vr, te, ve, tby, vby = res
            done_cnt += 1
            tr_eps += te
            va_eps += ve
            tr_bytes += tby
            va_bytes += vby
            if train_ds.compress_chunks:
                train_ds._compressed_chunks.extend(tb)
                val_ds._compressed_chunks.extend(vb)
            else:
                train_ds._ingest_episode_list(tr, already_prepared=True)
                val_ds._ingest_episode_list(vr, already_prepared=True)
            if rank == 0 and (train_ds.compress_chunks or total_mb > 1024.0) and (done_cnt % 6 == 0 or done_cnt == len(shards)):
                print(
                    f"[InRAMShardDataset] rank=0 train+val progress {done_cnt}/{len(shards)} shards "
                    f"(train={tr_bytes / (1024**3):.2f}GB, val={va_bytes / (1024**3):.2f}GB, {time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        if n_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_split_one_shard, i, meta) for i, meta in enumerate(shards)]
                for fut in concurrent.futures.as_completed(futs):
                    _consume_pair(fut.result())
        else:
            for i, meta in enumerate(shards):
                _consume_pair(_split_one_shard(i, meta))

        if len(val_ds) == 0 and shards:
            ep_list = read_shard(val_ds.shard_dir / shards[0]["file"], shards[0]["codec"])
            if ep_list:
                val_ds._ingest_episode_list([ep_list[0]])
            del ep_list

        if rank == 0 and (train_ds.compress_chunks or total_mb > 1024.0):
            dt = time.perf_counter() - t0
            print(
                f"[InRAMShardDataset] rank=0 DONE in {dt:.1f}s | train={tr_eps} eps/{len(train_ds)} chunks "
                f"({tr_bytes / (1024**3):.2f}GB) | val={va_eps} eps/{len(val_ds)} chunks ({va_bytes / (1024**3):.2f}GB)",
                flush=True,
            )
        return train_ds, val_ds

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
            chunk = pickle.loads(raw)
        else:
            ep_idx, start = self._chunk_refs[idx]
            ep = self._episodes[ep_idx]
            t = self.unroll_length
            chunk = {k: self._slice_pad(v, start, t) for k, v in ep.items()}

        # Randomly zero out scalar[:, 11] (last_action_type) during training to prevent causal confusion
        if self.split == "train" and self.last_action_dropout > 0.0 and "scalar" in chunk:
            sc = chunk["scalar"].copy()
            drop = np.random.random(sc.shape[0]) < self.last_action_dropout
            sc[drop, 11] = 0.0
            chunk["scalar"] = sc
        return chunk


class StreamingShardDataset(IterableDataset):
    """Low-RAM streaming shard-rotating dataset for 20k–60k replay corpora on 900 GB RAM nodes.

    Instead of caching all 300+ GB of compressed chunks in RAM, each DataLoader worker streams
    its assigned shards in shuffled epochs and keeps only `buffer_shards` (~1–3 GB) live at once.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        unroll_length: int = 64,
        rank: int = 0,
        world_size: int = 1,
        split: str = "train",
        val_ratio: float = 0.1,
        causal_align: bool = False,
        zero_is_selected: bool = False,
        last_action_dropout: float = 0.0,
        buffer_shards: int = 2,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.shard_dir = Path(shard_dir)
        self.unroll_length = int(unroll_length)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.split = split
        self.val_ratio = float(val_ratio)
        self.causal_align = bool(causal_align)
        self.zero_is_selected = bool(zero_is_selected)
        self.last_action_dropout = float(max(0.0, min(1.0, last_action_dropout)))
        self.buffer_shards = max(1, int(buffer_shards))
        self.seed = int(seed)

        index_path = self.shard_dir / "index.json"
        self.index: dict[str, Any] = json.loads(index_path.read_text(encoding="utf-8"))
        self._need_causal_shift = self.causal_align and not bool(self.index.get("causal_aligned", False))
        all_shards: list[dict[str, Any]] = self.index["shards"]
        if len(all_shards) >= self.world_size:
            self.shards = [s for i, s in enumerate(all_shards) if i % self.world_size == self.rank]
        else:
            self.shards = list(all_shards)
        self._val_mod = max(2, round(1.0 / self.val_ratio)) if (self.val_ratio > 0.0 and split in ("train", "val")) else 0
        # Estimate total chunk count for logging/telemetry
        total_steps = sum(int(s.get("num_steps", 0)) for s in self.shards)
        frac = (1.0 / self._val_mod) if (self._val_mod > 0 and split == "val") else ((1.0 - 1.0 / self._val_mod) if self._val_mod > 0 else 1.0)
        self._approx_len = max(1, int(total_steps * frac / max(1, self.unroll_length)))

    def __len__(self) -> int:
        return self._approx_len

    def _slice_pad(self, arr: np.ndarray, start: int, length: int) -> np.ndarray:
        end = start + length
        n = arr.shape[0]
        if end <= n:
            return arr[start:end]
        pad_n = end - n
        pad = np.repeat(arr[-1:], pad_n, axis=0) if n > 0 else np.zeros((pad_n, *arr.shape[1:]), dtype=arr.dtype)
        return np.concatenate([arr[start:n], pad], axis=0)

    def __iter__(self):
        winfo = torch.utils.data.get_worker_info()
        wid = winfo.id if winfo is not None else 0
        nw = winfo.num_workers if winfo is not None else 1
        my_shards = [s for i, s in enumerate(self.shards) if i % nw == wid]
        if not my_shards:
            my_shards = list(self.shards)
        rng = np.random.default_rng(self.seed + self.rank * 997 + wid * 31 + int(time.time() * 10) % 10007)
        t_len = self.unroll_length
        # Infinite reshuffling epoch loop for train prevents DDP rank desync when ranks hold uneven frame counts!
        while True:
            order = list(range(len(my_shards)))
            if self.split == "train":
                rng.shuffle(order)

            for b_start in range(0, len(order), self.buffer_shards):
                batch_ids = order[b_start : b_start + self.buffer_shards]
                chunks: list[dict[str, np.ndarray]] = []
                for s_idx in batch_ids:
                    meta = my_shards[s_idx]
                    eps = read_shard(self.shard_dir / meta["file"], meta["codec"])
                    for ep_i, ep in enumerate(eps):
                        if self._val_mod > 0:
                            is_val = ((s_idx * 31 + ep_i) % self._val_mod) == 0
                            if (self.split == "val") != is_val:
                                continue
                        if self._need_causal_shift or self.zero_is_selected:
                            ep = align_episode_causal(
                                ep, shift_action=self._need_causal_shift, zero_is_selected=self.zero_is_selected
                            )
                        n_steps = int(ep["scalar"].shape[0])
                        n_chunks = max(1, math.ceil(n_steps / t_len))
                        for c in range(n_chunks):
                            st = min(c * t_len, max(0, n_steps - t_len))
                            chunks.append({k: np.ascontiguousarray(self._slice_pad(v, st, t_len)) for k, v in ep.items()})
                    del eps
                if self.split == "train" and len(chunks) > 1:
                    perm = rng.permutation(len(chunks))
                    chunks = [chunks[int(i)] for i in perm]
                for ch in chunks:
                    if self.split == "train" and self.last_action_dropout > 0.0 and "scalar" in ch:
                        sc = ch["scalar"].copy()
                        drop = rng.random(sc.shape[0]) < self.last_action_dropout
                        sc[drop, 11] = 0.0
                        ch["scalar"] = sc
                    yield ch
            if self.split != "train":
                break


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

    if "spatial" in samples[0]:
        spatial_t = _stack("spatial", torch.float32)
    else:
        # Unpack compact v6/v7 (16ch) or v8 (24ch) bitplane + uint8 spatial tensors on the fly
        sp_arr = np.stack(
            [unpack_spatial_v8(s["spatial_bits"], s["spatial_u8"]) for s in samples],
            axis=0,
        )
        spatial_t = torch.from_numpy(sp_arr).to(device=dev, dtype=torch.float32, non_blocking=nb)

    if "action_type_mask" in samples[0]:
        act_mask_t = _stack("action_type_mask", torch.bool)
    else:
        # Unpack compact v7 bit-packed Blizzard native dynamic action_type_mask (80 bytes -> 640 bools)
        n_bytes = int(samples[0]["action_type_mask_bits"].shape[-1])
        n_acts = n_bytes * 8
        am_arr = np.stack(
            [unpack_action_mask_v7(s["action_type_mask_bits"], n_acts) for s in samples],
            axis=0,
        )
        act_mask_t = torch.from_numpy(am_arr).to(device=dev, dtype=torch.bool, non_blocking=nb)

    masks = ActionMasks(
        action_type=act_mask_t,
        selected_units=_stack("selected_units_mask", torch.bool),
        target_unit=_stack("target_unit_mask", torch.bool),
        target_xy_coarse=_stack("target_xy_coarse_mask", torch.bool),
        use_target_unit=_stack("act_has_target_unit", torch.bool) if "act_has_target_unit" in samples[0] else None,
        use_target_xy=_stack("act_has_target_xy", torch.bool) if "act_has_target_xy" in samples[0] else None,
    )
    seq = SequenceInput(
        scalar=_stack("scalar", torch.float32),
        spatial=spatial_t,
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
    is_win_t = _stack("is_winner", torch.float32) if "is_winner" in samples[0] else None
    return TrajectoryChunk(seq=seq, actions=actions, is_winner=is_win_t)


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
    act_has_target_unit = np.zeros(num_steps, dtype=bool)
    act_has_target_xy = np.zeros(num_steps, dtype=bool)

    for t in range(num_steps):
        hi_n = max(4, min(64, n_e))
        lo_n = min(16, max(2, hi_n // 2))
        valid_n = int(rng.integers(lo_n, hi_n))
        own_n = max(4, valid_n // 2)
        entity_mask[t, :valid_n] = True
        selected_units_mask[t, :own_n] = True
        target_unit_mask[t, :valid_n] = True
        if cfg.use_v6_vocab:
            entities[t, :valid_n, 22] = rng.integers(1, min(200, cfg.unit_vocab_size), size=valid_n).astype(np.float16)

        action_type_mask[t] = static_mask
        act_type[t] = int(rng.choice(legal_action_ids))
        k_pick = int(rng.integers(1, min(4, cfg.selected_units_max_k)))
        picked = rng.choice(own_n, size=k_pick, replace=False)
        if cfg.monotonic_selected_units:
            picked = np.sort(picked)
        act_selected_units[t, :k_pick] = picked
        act_target_unit[t] = int(rng.integers(0, valid_n))
        if act_type[t] != 0:
            act_has_target_unit[t] = bool(rng.random() < 0.35)
            act_has_target_xy[t] = bool(rng.random() < 0.55)
        if getattr(cfg, "use_target_unit_null", False) and not act_has_target_unit[t]:
            act_target_unit[t] = n_e

    ep_out: dict[str, np.ndarray] = {
        "scalar": scalar,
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
        "act_has_target_unit": act_has_target_unit,
        "act_has_target_xy": act_has_target_xy,
    }
    if cfg.use_v6_spatial or getattr(cfg, "use_v8_spatial", False):
        sp_f32 = np.clip(rng.random((num_steps, cfg.spatial_channels, cfg.spatial_size, cfg.spatial_size)), 0.0, 1.0).astype(np.float32)
        packer = pack_spatial_v8 if getattr(cfg, "use_v8_spatial", False) else pack_spatial_v6
        bits_list, u8_list = [], []
        for t in range(num_steps):
            sb, su = packer(sp_f32[t])
            bits_list.append(sb)
            u8_list.append(su)
        ep_out["spatial_bits"] = np.stack(bits_list, axis=0)
        ep_out["spatial_u8"] = np.stack(u8_list, axis=0)
    else:
        ep_out["spatial"] = spatial
    return ep_out
