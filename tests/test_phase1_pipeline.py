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
from envs.protocol import Race
from scripts.prepare_dataset import (
    _audit_entry_for_pysc2,
    build_local_map_index,
    discover_installed_sc2_builds,
    ensure_shared_s2ma_cache_links,
    match_local_map,
    race_from_str,
)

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

    def test_map_matching_and_replay_preflight_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sc2_root = Path(tmp) / "StarCraftII"
            sc2_493 = Path(tmp) / "StarCraftII_4.9.3"
            sc2_483_nested = Path(tmp) / "StarCraftII_4.8.3" / "SC2.4.8.3" / "StarCraftII"
            maps_dir = sc2_root / "Maps" / "Ladder2019Season3"
            maps_dir.mkdir(parents=True)
            (sc2_root / "Versions" / "Base75689").mkdir(parents=True)
            (sc2_root / "Versions" / "Base75689" / "SC2_x64").write_bytes(b"")
            (sc2_493 / "Versions" / "Base75025").mkdir(parents=True)
            (sc2_493 / "Versions" / "Base75025" / "SC2_x64").write_bytes(b"")
            (sc2_483_nested / "Versions" / "Base72282").mkdir(parents=True)
            (sc2_483_nested / "Versions" / "Base72282" / "SC2_x64").write_bytes(b"")

            sample_files = [
                "AcropolisLE.SC2Map",
                "KingsCoveLE.SC2Map",
                "TurboCruise84LE.SC2Map",
                "WintersGateLE.SC2Map",
                "WorldofSleepersLE.SC2Map",
                "DiscoBloodbathLE.SC2Map",
                "CyberForestLE.SC2Map",
                "TritonLE.SC2Map",
                "ThunderbirdLE.SC2Map",
            ]
            for fn in sample_files:
                (maps_dir / fn).write_bytes(b"dummy_map")

            builds = discover_installed_sc2_builds(sc2_root)
            self.assertEqual(builds, {75689: sc2_root, 75025: sc2_493, 72282: sc2_483_nested})

            idx = build_local_map_index(sc2_root)
            self.assertEqual(match_local_map("Acropolis LE", idx).name, "AcropolisLE.SC2Map")
            self.assertEqual(match_local_map("King's Cove LE", idx).name, "KingsCoveLE.SC2Map")
            self.assertEqual(match_local_map("Turbo Cruise '84 LE", idx).name, "TurboCruise84LE.SC2Map")
            self.assertEqual(match_local_map("Winter's Gate LE", idx).name, "WintersGateLE.SC2Map")
            self.assertEqual(match_local_map("World of Sleepers LE", idx).name, "WorldofSleepersLE.SC2Map")
            self.assertEqual(match_local_map("Disco Bloodbath LE", idx).name, "DiscoBloodbathLE.SC2Map")
            self.assertEqual(match_local_map("아크로폴리스 - 래더", idx).name, "AcropolisLE.SC2Map")
            self.assertEqual(match_local_map("킹스 코브 - 래더", idx).name, "KingsCoveLE.SC2Map")
            self.assertIsNone(match_local_map("Eternal Empire LE", idx))

            self.assertEqual(race_from_str("Terr"), Race.TERRAN)
            self.assertEqual(race_from_str("Prot"), Race.PROTOSS)
            self.assertEqual(race_from_str("Zerg"), Race.ZERG)

            fake_rep = Path(tmp) / "match.SC2Replay"
            fake_rep.write_bytes(b"dummy")
            st_ok, pay_ok = _audit_entry_for_pysc2(
                {
                    "path": str(fake_rep),
                    "base_build": 75689,
                    "game_version": "4.10.0",
                    "map_name": "Acropolis LE",
                    "races": ["Zerg", "Terr"],
                },
                idx,
                builds,
                allow_version_fallback=False,
            )
            self.assertEqual(st_ok, "ready")
            self.assertTrue(pay_ok["_local_map_path"].endswith("AcropolisLE.SC2Map"))
            self.assertEqual(pay_ok["_player_races"], [int(Race.ZERG), int(Race.TERRAN)])

            st_ver, _ = _audit_entry_for_pysc2(
                {
                    "path": str(fake_rep),
                    "base_build": 80949,
                    "game_version": "5.0.0",
                    "map_name": "Acropolis LE",
                    "races": ["Zerg", "Prot"],
                },
                idx,
                builds,
                allow_version_fallback=False,
            )
            self.assertEqual(st_ver, "version_mismatch")

            st_map, _ = _audit_entry_for_pysc2(
                {
                    "path": str(fake_rep),
                    "base_build": 75689,
                    "game_version": "4.10.0",
                    "map_name": "Nonexistent Map LE",
                    "races": ["Zerg", "Prot"],
                },
                idx,
                builds,
                allow_version_fallback=False,
                use_s2ma_cache=False,
            )
            self.assertEqual(st_map, "missing_map")

            st_s2ma, _ = _audit_entry_for_pysc2(
                {
                    "path": str(fake_rep),
                    "base_build": 75689,
                    "game_version": "4.10.0",
                    "map_name": "奥德赛 - 天梯版",
                    "races": ["Zerg", "Prot"],
                },
                idx,
                builds,
                allow_version_fallback=False,
                use_s2ma_cache=True,
            )
            self.assertEqual(st_s2ma, "ready")

            shared_cache = ensure_shared_s2ma_cache_links(sc2_root, [sc2_493])
            self.assertTrue(shared_cache.is_dir())
            self.assertTrue((sc2_493 / "Battle.net" / "Cache").is_symlink())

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
                    "--val-ratio",
                    "0.2",
                    "--eval-interval",
                    "2",
                    "--eval-batches",
                    "2",
                    "--early-stop-patience",
                    "0",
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
            self.assertTrue((results_dir / "smoke_sl/run_meta.json").exists())
            self.assertTrue((results_dir / "smoke_sl/events.jsonl").exists())
            self.assertTrue((results_dir / "smoke_sl/evals.jsonl").exists())
            self.assertTrue((results_dir / "runs_index.json").exists())
            sl_rows = [json.loads(l) for l in (results_dir / "smoke_sl/metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            step_rows = [r for r in sl_rows if r.get("per_race")]
            self.assertTrue(len(step_rows) >= 1)
            self.assertIn("per_head_nll", step_rows[0])
            self.assertIn("policy_stats", step_rows[0])
            self.assertIn("action_type_perplexity", step_rows[0]["policy_stats"])
            val_eval_rows = [
                json.loads(l)
                for l in (results_dir / "smoke_sl/evals.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertTrue(any(r.get("eval_name") == "sl_val_eval" and "val_loss" in r for r in val_eval_rows))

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
            self.assertTrue((results_dir / "smoke_rl/run_meta.json").exists())
            self.assertTrue((results_dir / "smoke_rl/evals.jsonl").exists())
            self.assertTrue((results_dir / "league_graph.json").exists())
            rl_rows = [json.loads(l) for l in (results_dir / "smoke_rl/metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            rl_step_rows = [r for r in rl_rows if r.get("policy_stats")]
            self.assertTrue(len(rl_step_rows) >= 1)
            self.assertIn("vtrace_rho_mean", rl_step_rows[0]["policy_stats"])
            self.assertIn("per_race", rl_step_rows[0])


if __name__ == "__main__":
    unittest.main()
