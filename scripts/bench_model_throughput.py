"""Benchmark SC-MoE-Former (Base & Tiny) parameter counts, training throughput, and KV-Cache latency."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.models import SCMoEFormer, SCMoEFormerConfig, SequenceInput
from envs.protocol import Race, collate_observations, make_synthetic_observation


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _make_seq_batch(cfg: SCMoEFormerConfig, batch_size: int, seq_len: int, device: torch.device) -> SequenceInput:
    rng = np.random.default_rng(0)
    obs_list = [
        make_synthetic_observation(cfg, Race(i % 3), Race((i + 1) % 3), rng)
        for i in range(batch_size * seq_len)
    ]
    step = collate_observations(obs_list, device=device, dtype=torch.float32)
    return SequenceInput(
        scalar=step.scalar.view(batch_size, seq_len, -1),
        spatial=step.spatial.view(batch_size, seq_len, *step.spatial.shape[1:]),
        entities=step.entities.view(batch_size, seq_len, *step.entities.shape[1:]),
        entity_xy=step.entity_xy.view(batch_size, seq_len, *step.entity_xy.shape[1:]),
        entity_mask=step.entity_mask.view(batch_size, seq_len, -1),
        self_race=step.self_race.view(batch_size, seq_len),
        opp_race=step.opp_race.view(batch_size, seq_len),
        masks=step.masks,
        privileged_state=step.privileged_state.view(batch_size, seq_len, -1) if step.privileged_state is not None else None,
    )


def benchmark_variant(name: str, cfg: SCMoEFormerConfig, device: torch.device, batch_size: int, seq_len: int) -> None:
    model = SCMoEFormer(cfg).to(device)
    counts = model.count_parameters()
    print(f"\n--- {name} on {device} ---")
    print(
        f"Params: total={counts['total'] / 1e6:.2f}M | "
        f"active/step={counts['active_per_step'] / 1e6:.2f}M"
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16)

    # 1. Parallel sequence forward+backward (SL / RL learner)
    seq = _make_seq_batch(cfg, batch_size=batch_size, seq_len=seq_len, device=device)
    model.train()
    for _ in range(2):
        with autocast_ctx:
            out = model.forward_sequence(seq)
            loss = -out.policy.total_log_prob.mean() + out.values.pow(2).mean() + out.moe_aux_loss
        loss.backward()
        model.zero_grad(set_to_none=True)
    _sync(device)

    iters = 5
    t0 = time.perf_counter()
    for _ in range(iters):
        with autocast_ctx:
            out = model.forward_sequence(seq)
            loss = -out.policy.total_log_prob.mean() + out.values.pow(2).mean() + out.moe_aux_loss
        loss.backward()
        model.zero_grad(set_to_none=True)
    _sync(device)
    dt = (time.perf_counter() - t0) / iters
    steps_per_sec = (batch_size * seq_len) / dt
    print(f"Train (B={batch_size}, T={seq_len}, bf16={use_bf16}): {dt * 1e3:.1f} ms/iter ({steps_per_sec:.1f} agent-steps/s)")

    # 2. Online KV-Cache batched inference
    model.eval()
    rng = np.random.default_rng(1)
    inf_b = min(64, max(4, batch_size * 4))
    step_obs = collate_observations(
        [make_synthetic_observation(cfg, Race(i % 3), Race((i + 1) % 3), rng) for i in range(inf_b)],
        device=device,
    )
    kv = None
    with torch.no_grad():
        for _ in range(3):
            with autocast_ctx:
                res = model.act(step_obs, kv_cache=kv)
            kv = res.kv_cache
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(10):
            with autocast_ctx:
                res = model.act(step_obs, kv_cache=kv)
            kv = res.kv_cache
        _sync(device)
        inf_ms = (time.perf_counter() - t0) * 1e3 / 10.0
    print(f"KV-Cache Inference (B={inf_b}): {inf_ms:.2f} ms/batch ({inf_b / (inf_ms / 1e3):.0f} steps/s)")

    # 3. Single-race pruned CPU inference (AI Arena match server simulation)
    if name == "SC-MoE-Former-Tiny":
        cpu_model = SCMoEFormer(cfg).to("cpu").eval()
        cpu_model.prune_to_race(int(Race.ZERG))
        pruned_counts = cpu_model.count_parameters()
        single_obs = collate_observations(
            [make_synthetic_observation(cfg, Race.ZERG, Race.TERRAN, rng)],
            device="cpu",
        )
        kv_cpu = None
        with torch.no_grad():
            for _ in range(3):
                kv_cpu = cpu_model.act(single_obs, kv_cache=kv_cpu).kv_cache
            t0 = time.perf_counter()
            for _ in range(20):
                kv_cpu = cpu_model.act(single_obs, kv_cache=kv_cpu).kv_cache
            cpu_ms = (time.perf_counter() - t0) * 1e3 / 20.0
        print(
            f"AI Arena Single-Race Pruned CPU (B=1): total={pruned_counts['total'] / 1e6:.2f}M, "
            f"active={pruned_counts['active_per_step'] / 1e6:.2f}M | latency={cpu_ms:.2f} ms/step"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=16)
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(args.device)

    benchmark_variant("SC-MoE-Former-Base", SCMoEFormerConfig.base(), dev, args.batch_size, args.seq_len)
    benchmark_variant("SC-MoE-Former-Tiny", SCMoEFormerConfig.tiny(), dev, args.batch_size, args.seq_len)


if __name__ == "__main__":
    main()
