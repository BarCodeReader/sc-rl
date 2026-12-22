"""Comprehensive unit tests for SC-MoE-Former, All-Race protocol, MoE stability, and KV-Cache parity.

Compatible with both `pytest tests/` and `python -m unittest discover -s tests`.
"""

from __future__ import annotations

import unittest

import numpy as np
import torch

from common.models import SCMoEFormer, SCMoEFormerConfig, SequenceInput
from envs.protocol import (
    ALL_PLAYABLE_RACES,
    Race,
    build_race_static_action_mask,
    collate_observations,
    make_synthetic_observation,
    validate_all_race_action_masks,
)
from envs.raw_extractor import (
    TARGET_POINT,
    TARGET_UNIT,
    LiveFrameContext,
    SC2AbilityCatalog,
    SC2AbilityMeta,
    translate_action_to_sc2_command,
)
from envs.sc2_worker_pool import SC2WorkerPool, WorkerConfig, _snap_building_placement
from algos.sl_train import _cosine_lr


def _small_test_cfg() -> SCMoEFormerConfig:
    return SCMoEFormerConfig(
        scalar_dim=32,
        privileged_dim=32,
        spatial_channels=8,
        spatial_size=32,
        vit_patch_size=8,  # 4x4 = 16 coarse patches, 8x8 = 64 fine cells
        entity_dim=16,
        entity_max_count=24,
        d_model=64,
        n_heads=4,
        spatial_entity_layers=2,
        temporal_layers=2,
        temporal_window=8,
        action_decoder_layers=1,
        moe_num_shared=1,
        moe_num_routed=4,
        moe_top_k=2,
        num_action_types=564,
        selected_units_max_k=4,
    )


class TestSCMoEFormer(unittest.TestCase):
    def test_all_race_static_masks_prevent_cross_race_leakage(self) -> None:
        for race in ALL_PLAYABLE_RACES:
            mask = build_race_static_action_mask(race)
            validate_all_race_action_masks(mask, race)
            bad = mask.copy()
            other_race = Race((int(race) + 1) % 3)
            other_mask = build_race_static_action_mask(other_race)
            only_other = np.where(other_mask & (~mask))[0][0]
            bad[only_other] = True
            with self.assertRaises(AssertionError):
                validate_all_race_action_masks(bad, race)

    def test_kv_cache_step_parity_with_parallel_sequence(self) -> None:
        """Incremental KV-Cache online stepping must match parallel causal sequence output exactly."""
        torch.manual_seed(0)
        cfg = _small_test_cfg()
        model = SCMoEFormer(cfg).eval()

        b, t_steps = 2, 6
        rng = np.random.default_rng(123)
        steps = []
        for _ in range(t_steps):
            obs_b = [make_synthetic_observation(cfg, Race(i % 3), Race((i + 1) % 3), rng) for i in range(b)]
            steps.append(collate_observations(obs_b))

        dummy_masks = collate_observations(
            [
                make_synthetic_observation(cfg, Race(0), Race(1), np.random.default_rng(0))
                for _ in range(b * t_steps)
            ]
        ).masks
        dummy_masks.action_type = torch.stack([s.masks.action_type for s in steps], dim=1)
        dummy_masks.selected_units = torch.stack([s.masks.selected_units for s in steps], dim=1)
        dummy_masks.target_unit = torch.stack([s.masks.target_unit for s in steps], dim=1)
        dummy_masks.target_xy_coarse = torch.stack([s.masks.target_xy_coarse for s in steps], dim=1)  # type: ignore[arg-type]

        seq = SequenceInput(
            scalar=torch.stack([s.scalar for s in steps], dim=1),
            spatial=torch.stack([s.spatial for s in steps], dim=1),
            entities=torch.stack([s.entities for s in steps], dim=1),
            entity_xy=torch.stack([s.entity_xy for s in steps], dim=1),
            entity_mask=torch.stack([s.entity_mask for s in steps], dim=1),
            self_race=torch.stack([s.self_race for s in steps], dim=1),
            opp_race=torch.stack([s.opp_race for s in steps], dim=1),
            masks=dummy_masks,
            privileged_state=torch.stack([s.privileged_state for s in steps], dim=1),  # type: ignore[arg-type]
        )

        with torch.no_grad():
            seq_res = model.forward_sequence(seq, deterministic=True)

            kv = None
            step_values = []
            step_log_probs = []
            for t in range(t_steps):
                res_t = model.act(steps[t], kv_cache=kv, deterministic=True)
                kv = res_t.kv_cache
                step_values.append(res_t.values)
                step_log_probs.append(res_t.policy.total_log_prob)

        stacked_vals = torch.stack(step_values, dim=1)
        stacked_lps = torch.stack(step_log_probs, dim=1).reshape(b * t_steps)
        self.assertTrue(torch.allclose(seq_res.values, stacked_vals, atol=1e-4))
        self.assertTrue(torch.allclose(seq_res.policy.total_log_prob, stacked_lps, atol=1e-4))

    def test_illegal_action_masking_and_teacher_forcing_parity(self) -> None:
        """Sampled actions must always be legal, and teacher-forcing must reproduce identical log_prob."""
        torch.manual_seed(7)
        cfg = _small_test_cfg()
        model = SCMoEFormer(cfg).eval()
        rng = np.random.default_rng(7)
        obs_list = [make_synthetic_observation(cfg, r, Race.ZERG, rng) for r in ALL_PLAYABLE_RACES]
        step = collate_observations(obs_list)

        with torch.no_grad():
            sampled = model.act(step, deterministic=False)
            for idx, race in enumerate(ALL_PLAYABLE_RACES):
                a_id = int(sampled.policy.actions.action_type[idx].item())
                self.assertTrue(
                    bool(step.masks.action_type[idx, a_id].item()),
                    f"Illegal action {a_id} sampled for {race.name}",
                )
                sel = sampled.policy.actions.selected_units[idx].tolist()
                non_eof = [u for u in sel if u < cfg.entity_max_count]
                self.assertEqual(len(non_eof), len(set(non_eof)), f"Duplicate unit selected: {non_eof}")
                x, y = sampled.policy.actions.to_xy(cfg.coarse_grid_size, cfg.fine_grid_size)
                self.assertGreaterEqual(int(x[idx]), 0)
                self.assertLess(int(x[idx]), cfg.spatial_size)
                self.assertGreaterEqual(int(y[idx]), 0)
                self.assertLess(int(y[idx]), cfg.spatial_size)

            re_eval = model.act(step, given_actions=sampled.policy.actions)
            self.assertTrue(torch.allclose(sampled.policy.total_log_prob, re_eval.policy.total_log_prob, atol=1e-5))

    def test_moe_router_freeze_param_groups_and_static_race_pruning(self) -> None:
        """Verifies RL router warmup freeze, 0.1x router LR group, and lossless single-race pruning."""
        torch.manual_seed(11)
        cfg = _small_test_cfg()
        model = SCMoEFormer(cfg)

        model.freeze_moe_router(True)
        self.assertTrue(all(not p.requires_grad for p in model.strategy_moe.router.parameters()))
        model.freeze_moe_router(False)
        groups = model.get_param_groups(base_lr=3e-4, router_lr_scale=0.1)
        self.assertEqual(len(groups), 3)
        self.assertAlmostEqual(groups[2]["lr"], 3e-5, places=10)

        model.eval()
        rng = np.random.default_rng(11)
        zerg_step = collate_observations([make_synthetic_observation(cfg, Race.ZERG, Race.PROTOSS, rng)])
        before_params = model.count_parameters()["total"]
        with torch.no_grad():
            out_before = model.act(zerg_step, deterministic=True)

        model.prune_to_race(int(Race.ZERG))
        after_params = model.count_parameters()["total"]
        self.assertLess(after_params, before_params)

        with torch.no_grad():
            out_after = model.act(zerg_step, deterministic=True)
        self.assertTrue(torch.allclose(out_before.values, out_after.values, atol=1e-6))
        self.assertTrue(torch.equal(out_before.policy.actions.action_type, out_after.policy.actions.action_type))

        terran_step = collate_observations([make_synthetic_observation(cfg, Race.TERRAN, Race.ZERG, rng)])
        with self.assertRaises(ValueError):
            model.act(terran_step)

    def test_base_and_tiny_yaml_config_loading(self) -> None:
        cfg = SCMoEFormerConfig.from_yaml("configs/base.yaml")
        self.assertEqual(cfg.d_model, 384)
        self.assertEqual(cfg.moe_num_routed, 8)
        self.assertEqual(cfg.moe_top_k, 2)
        self.assertEqual(cfg.vit_patch_size, 4)

    def test_worker_pool_mock_and_watchdog_restart(self) -> None:
        cfg = _small_test_cfg()
        wcfg = WorkerConfig(backend="mock", match_mode="selfplay", restart_episodes=1, pin_cpu_affinity=False)
        pool = SC2WorkerPool(num_workers=2, model_cfg=cfg, wcfg=wcfg, bot_worker_count=1)
        try:
            obs1_list, obs2_list = pool.reset()
            self.assertEqual(len(obs1_list), 2)
            self.assertIsNotNone(obs2_list[0])
            self.assertIsNone(obs2_list[1])
            for _ in range(120):
                obs1_list, obs2_list, rewards, dones, _ = pool.step([{"action_type": 0}, {"action_type": 0}], [{"action_type": 0}, None])
                self.assertEqual(rewards.shape, (2,))
                self.assertEqual(dones.shape, (2,))
        finally:
            restarts = pool.close()
        self.assertGreaterEqual(restarts, 1)

    def test_v51_live_exec_geyser_snap_single_worker_and_placement_spiral(self) -> None:
        """Verifies model-free v5.1 fixes: gas geyser snap, 1-worker build dispatch, and +-4 tile placement snap."""
        cfg = _small_test_cfg()
        cat = SC2AbilityCatalog()
        cat.by_id[882] = SC2AbilityMeta(ability_id=882, target_type=TARGET_UNIT, name="Build_Assimilator", is_building=True)
        cat.by_id[883] = SC2AbilityMeta(ability_id=883, target_type=TARGET_POINT, name="Build_Gateway", is_building=True)

        # Units: idx 0=Probe(10,10), idx 1=Probe(50,50), idx 2=Probe(100,100), idx 3=VespeneGeyser(52,52)
        ctx = LiveFrameContext(
            map_w=200.0,
            map_h=200.0,
            idx_to_tag=[101, 102, 103, 901],
            idx_is_own=[True, True, True, False],
            idx_xy_world=[(10.0, 10.0), (50.0, 50.0), (100.0, 100.0), (52.0, 52.0)],
            idx_alliance=[1, 1, 1, 3],
            idx_is_geyser=[False, False, False, True],
            action_id_to_candidates={
                410: [(882, {101, 102, 103})],
                411: [(883, {101, 102, 103})],
            },
        )

        # 1) Gas building: pointer mistakenly defaults to idx 0 (own Probe) -> must snap to geyser 901 & pick closest Probe 102!
        cmd_gas, ex_gas = translate_action_to_sc2_command(
            {"action_type": 410, "selected_units": [0, 1, 2], "target_unit": 0, "target_xy_coarse": 0, "target_xy_fine": 0},
            ctx,
            cat,
            cfg,
        )
        self.assertIsNotNone(cmd_gas)
        assert cmd_gas is not None
        self.assertEqual(cmd_gas["target_kind"], "unit")
        self.assertEqual(cmd_gas["target_unit_tag"], 901)
        self.assertEqual(cmd_gas["unit_tags"], [102])
        self.assertTrue(ex_gas["geyser_snapped"])
        self.assertTrue(ex_gas["is_building"])

        # 2) Point building: fallback selects all 3 probes -> must dispatch ONLY 1 closest probe to target!
        cmd_bg, ex_bg = translate_action_to_sc2_command(
            {"action_type": 411, "selected_units": [], "target_xy_coarse": 5, "target_xy_fine": 0},
            ctx,
            cat,
            cfg,
        )
        self.assertIsNotNone(cmd_bg)
        assert cmd_bg is not None
        self.assertEqual(len(cmd_bg["unit_tags"]), 1)
        self.assertTrue(ex_bg["is_building"])

        # 3) Batched +-4 tile building placement snap: original (tx, ty) invalid, (round(tx)+2, round(ty)) valid!
        class _FakePoint2D:
            def __init__(self, x: float, y: float) -> None:
                self.x, self.y = x, y

        class _FakePlacement:
            def __init__(self, ability_id: int, target_pos: _FakePoint2D) -> None:
                self.ability_id, self.target_pos = ability_id, target_pos

        class _FakeReq:
            def __init__(self, placements: list[_FakePlacement]) -> None:
                self.placements = placements

        class _FakeMod:
            Point2D = _FakePoint2D
            RequestQuery = _FakeReq
            RequestQueryBuildingPlacement = _FakePlacement

        target_valid_x = float(round(cmd_bg["target_x"] + 2.0))
        target_valid_y = float(round(cmd_bg["target_y"]))

        class _FakeCtrl:
            def query(self, req: _FakeReq) -> object:
                class _Res:
                    def __init__(self, code: int) -> None:
                        self.result = code

                class _Resp:
                    placements = [
                        _Res(1 if (abs(p.target_pos.x - target_valid_x) < 0.1 and abs(p.target_pos.y - target_valid_y) < 0.1) else 2)
                        for p in req.placements
                    ]

                return _Resp()

        snapped_cmd, snapped_ex = _snap_building_placement(
            _FakeCtrl(), cmd_bg, ex_bg, 200.0, 200.0, query_proto_mod=_FakeMod, common_proto_mod=_FakeMod
        )
        assert snapped_cmd is not None
        self.assertTrue(snapped_ex["placement_snapped"])
        self.assertAlmostEqual(snapped_cmd["target_x"], target_valid_x, places=2)
        self.assertAlmostEqual(snapped_cmd["target_y"], target_valid_y, places=2)

    def test_cosine_lr_resume_rewarmup_smooth(self) -> None:
        """Resuming 30k -> 60k must ramp smoothly from min_lr over 500 steps without an instantaneous LR spike."""
        lr_at_30k = _cosine_lr(30000, warmup_steps=1000, total_steps=60000, base_lr=3e-4, min_lr=3e-5, resume_step=30000)
        lr_at_30250 = _cosine_lr(30250, warmup_steps=1000, total_steps=60000, base_lr=3e-4, min_lr=3e-5, resume_step=30000)
        lr_at_30500 = _cosine_lr(30500, warmup_steps=1000, total_steps=60000, base_lr=3e-4, min_lr=3e-5, resume_step=30000)
        lr_target = _cosine_lr(30500, warmup_steps=1000, total_steps=60000, base_lr=3e-4, min_lr=3e-5, resume_step=0)
        self.assertLess(lr_at_30k, 3.1e-5)
        self.assertGreater(lr_at_30250, lr_at_30k)
        self.assertAlmostEqual(lr_at_30500, lr_target, places=10)


if __name__ == "__main__":
    unittest.main()
