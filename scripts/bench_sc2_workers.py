"""Concurrency scaling benchmark for SC2WorkerPool (target: 160 CPU workers on 188-core host)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.models import SCMoEFormerConfig
from envs.sc2_worker_pool import SC2WorkerPool, WorkerConfig

# 1 game-year = 365 * 24 * 3600 game-sec * (22.4 / step_mul) agent steps
GAME_YEAR_STEPS_MUL8 = 365 * 24 * 3600 * (22.4 / 8.0)  # ~88.3M agent steps


def run_benchmark(num_workers: int, steps: int, backend: str, map_name: str, restart_episodes: int) -> None:
    cfg = SCMoEFormerConfig.tiny()
    wcfg = WorkerConfig(
        backend=backend,
        match_mode="bot",
        map_names=(map_name,),
        restart_episodes=restart_episodes,
    )
    pool = SC2WorkerPool(num_workers=num_workers, model_cfg=cfg, wcfg=wcfg)
    try:
        pool.reset()
        noop_actions = [{"action_type": 0}] * num_workers
        # Warmup
        for _ in range(3):
            pool.step(noop_actions)

        t0 = time.perf_counter()
        episodes_done = 0
        for _ in range(steps):
            _, _, _, dones, _ = pool.step(noop_actions)
            episodes_done += int(dones.sum())
        dt = time.perf_counter() - t0
        total_agent_steps = num_workers * steps
        sps = total_agent_steps / dt
        gy_single = (sps * 86400.0) / GAME_YEAR_STEPS_MUL8
        gy_dual = gy_single * 2.0
    finally:
        restarts = pool.close()

    print(
        f"workers={num_workers:>3d} | backend={backend:<5s} | "
        f"{sps:>8.1f} agent-steps/s | "
        f"est. {gy_single:>4.1f} (1-POV) / {gy_dual:>4.1f} (2-POV) game-yrs/day | "
        f"episodes={episodes_done} | watchdog_restarts={restarts}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="mock", choices=["mock", "pysc2"])
    parser.add_argument("--workers", default="2,4,8", help="Comma-separated worker counts, e.g. 16,32,64,128,160")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--map", default="Simple64")
    parser.add_argument("--restart-episodes", type=int, default=200)
    args = parser.parse_args()

    worker_counts = [int(x.strip()) for x in args.workers.split(",") if x.strip()]
    print(f"=== SC2WorkerPool Scaling Benchmark (backend={args.backend}, steps/worker={args.steps}) ===")
    for n in worker_counts:
        run_benchmark(n, args.steps, args.backend, args.map, args.restart_episodes)


if __name__ == "__main__":
    main()
