"""End-to-end Phase 1 & Phase 2 pipeline tests (download -> shards -> SL -> RL League -> Lark telemetry)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from algos.rl_losses import (
    LeagueOpponent,
    PFSPMatchmaker,
    compute_kl_to_sl,
    compute_td_lambda,
    compute_upgo_advantages,
    compute_vtrace,
)
from common.telemetry import build_lark_card
from data.shard_dataset import InRAMShardDataset, collate_sequence_batch

ROOT = Path(__file__).resolve().parents[1]


class TestPhase1And2Pipeline(unittest.TestCase):
    def test_rl_losses_and_pfsp_matchmaker(self) -> None:
        torch.manual_seed(0)
        b, t = 4, 16
        beh_lp = -torch.rand(b, t) * 2.0
        tgt_lp = beh_lp + torch.randn(b, t) * 0.1
        sl_lp = beh_lp + torch.randn(b, t) * 0.2
        rewards = torch.zeros(b, t)
        rewards[:, -1] = torch.tensor([1.0, -1.0, 1.0, -1.0])
        values = torch.randn(b, t) * 0.2
        boot = torch.zeros(b)
        dones = torch.zeros(b, t)
        dones[:, -1] = 1.0

        vs, pg_adv = compute_vtrace(beh_lp, tgt_lp, rewards, values, boot, dones)
        upgo = compute_upgo_advantages(rewards, values, boot, dones)
        td = compute_td_lambda(rewards, values, boot, dones)
        kl = compute_kl_to_sl(tgt_lp, sl_lp)

        self.assertEqual(vs.shape, (b, t))
        self.assertEqual(pg_adv.shape, (b, t))
        self.assertEqual(upgo.shape, (b, t))
        self.assertEqual(td.shape, (b, t))
        self.assertTrue(torch.isfinite(vs).all())
        self.assertTrue(torch.isfinite(upgo).all())
        self.assertGreaterEqual(float(kl.item()), -1e-6)

        league = PFSPMatchmaker()
        league.register(LeagueOpponent("hard_z", "external_bot", race=0, wins=0, games=10))
        league.register(LeagueOpponent("easy_t", "external_bot", race=1, wins=10, games=10))
        rng = np.random.default_rng(42)
        picks = [league.sample_opponent(rng, mode="hard").opponent_id for _ in range(200)]
        self.assertGreater(picks.count("hard_z"), picks.count("easy_t") * 3)

        league.record_match(self_race=0, opponent_id="hard_z", main_won=True)
        summary = league.summary()
        self.assertEqual(summary["race_winrate_matrix"]["ZvZ"], 1.0)

    def test_lark_card_contains_machine_parseable_telemetry(self) -> None:
        card = build_lark_card(
            run_id="smoke_test",
            phase="phase1-sl",
            status="running",
            metrics={
                "step": 50,
                "total_steps": 100,
                "loss": 2.345,
                "acc_action_type": 0.42,
                "moe_balance_loss": 1.01,
                "steps_per_sec": 3200.0,
                "gpu_count": 8,
                "gpu_mem_peak_gb": 19.2,
                "moe_usage": [0.125] * 8,
            },
        )
        self.assertEqual(card["msg_type"], "interactive")
        content = card["card"]["elements"][0]["content"]
        self.assertIn("[SC-RL-TELEMETRY]", content)
        payload_str = content.split("[SC-RL-TELEMETRY] ")[1].split("`")[0]
        parsed = json.loads(payload_str)
        self.assertEqual(parsed["step"], 50)
        self.assertAlmostEqual(parsed["loss"], 2.345)

    def test_end_to_end_download_prepare_sl_and_rl_smoke(self) -> None:
        """Runs the actual CLI scripts end-to-end in a temp dir: download -> prepare -> SL -> RL."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            manifest = tmp_dir / "manifest.jsonl"
            shards = tmp_dir / "shards"
            results_dir = tmp_dir / "results"
            sl_ckpt_dir = tmp_dir / "ckpt_sl"
            rl_ckpt_dir = tmp_dir / "ckpt_rl"

            # 1. Synthetic replay manifest
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/download_replays.py"),
                    "--synthetic",
                    "--synthetic-episodes",
                    "6",
                    "--manifest",
                    str(manifest),
                ],
                cwd=str(ROOT),
                check=True,
            )
            self.assertTrue(manifest.exists())

            # 2. Parallel shard preparation
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/prepare_dataset.py"),
                    "--manifest",
                    str(manifest),
                    "--out-dir",
                    str(shards),
                    "--arch",
                    "tiny",
                    "--backend",
                    "synthetic",
                    "--num-workers",
                    "2",
                    "--episodes-per-shard",
                    "3",
                    "--synthetic-steps",
                    "16",
                ],
                cwd=str(ROOT),
                check=True,
            )
            ds = InRAMShardDataset(shards, unroll_length=8, rank=0, world_size=1)
            self.assertGreaterEqual(len(ds), 6)
            chunk = collate_sequence_batch([ds[0], ds[1]])
            self.assertEqual(chunk.seq.scalar.shape[:2], (2, 8))

            # 3. Phase 1 SL training smoke run (verifies loss, checkpoint, status.json, Lark card preview)
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "algos/sl_train.py"),
                    "--arch",
                    "tiny",
                    "--data-dir",
                    str(shards),
                    "--run-id",
                    "smoke_sl",
                    "--results-dir",
                    str(results_dir),
                    "--checkpoints-dir",
                    str(sl_ckpt_dir),
                    "--batch-size",
                    "2",
                    "--unroll-length",
                    "8",
                    "--max-steps",
                    "3",
                    "--log-interval",
                    "1",
                    "--save-interval",
                    "3",
                    "--num-workers",
                    "0",
                ],
                cwd=str(ROOT),
                check=True,
            )
            self.assertTrue((sl_ckpt_dir / "best.pt").exists())
            sl_status = json.loads((results_dir / "smoke_sl/status.json").read_text(encoding="utf-8"))
            self.assertEqual(sl_status["status"], "completed")
            self.assertTrue((results_dir / "smoke_sl/last_lark_card.json").exists())

            # 4. Phase 2 RL League smoke run warmstarted from SL checkpoint
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "algos/rl_league_train.py"),
                    "--arch",
                    "tiny",
                    "--sl-checkpoint",
                    str(sl_ckpt_dir / "best.pt"),
                    "--backend",
                    "mock",
                    "--num-envs",
                    "2",
                    "--unroll-length",
                    "8",
                    "--max-updates",
                    "2",
                    "--router-warmup-freeze",
                    "1",
                    "--run-id",
                    "smoke_rl",
                    "--results-dir",
                    str(results_dir),
                    "--checkpoints-dir",
                    str(rl_ckpt_dir),
                    "--log-interval",
                    "1",
                    "--snapshot-interval",
                    "2",
                ],
                cwd=str(ROOT),
                check=True,
            )
            rl_status = json.loads((results_dir / "smoke_rl/status.json").read_text(encoding="utf-8"))
            self.assertEqual(rl_status["status"], "completed")
            self.assertTrue((rl_ckpt_dir / "main_u000002.pt").exists())


if __name__ == "__main__":
    unittest.main()
