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
    _unpack_sc2_image,
    pack_spatial_v6,
    translate_action_to_sc2_command,
    unpack_spatial_v6,
)
from envs.sc2_vocab import (
    RACE_ABILITY_TO_ACTION_ID,
    SHARED_ABILITY_TO_ACTION_ID,
    UNIT_TYPE_TO_VOCAB_ID,
    map_ability_to_action_id_v6,
    map_unit_type_to_vocab_id,
)
from envs.sc2_worker_pool import SC2WorkerPool, WorkerConfig, _record_action_response
from algos.sl_train import _cosine_lr
from data.shard_dataset import collate_sequence_batch, make_synthetic_episode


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

    def test_v51_pure_end2end_action_passthrough_and_telemetry(self) -> None:
        """Verifies pure end-to-end command passthrough (zero heuristic snapping) and SC2 ActionResult tracking."""
        cfg = _small_test_cfg()
        cat = SC2AbilityCatalog()
        cat.by_id[883] = SC2AbilityMeta(ability_id=883, target_type=TARGET_POINT, name="Build_Gateway", is_building=True)

        ctx = LiveFrameContext(
            map_w=200.0,
            map_h=200.0,
            idx_to_tag=[101, 102],
            idx_is_own=[True, True],
            idx_xy_world=[(10.0, 10.0), (50.0, 50.0)],
            idx_alliance=[1, 1],
            action_id_to_candidates={411: [(883, {101, 102})]},
        )

        # Raw model-selected unit & decoded coordinate must pass through untouched (no heuristic snapping!)
        cmd_bg, ex_bg = translate_action_to_sc2_command(
            {"action_type": 411, "selected_units": [0], "target_xy_coarse": 5, "target_xy_fine": 0},
            ctx,
            cat,
            cfg,
        )
        self.assertIsNotNone(cmd_bg)
        assert cmd_bg is not None
        self.assertEqual(cmd_bg["unit_tags"], [101])
        self.assertEqual(cmd_bg["target_kind"], "point")
        self.assertTrue(ex_bg["is_building"])

        class _RespOk:
            result = [1]

        class _RespRej:
            result = [42]

        ex_ok = _record_action_response(ex_bg, _RespOk())
        ex_rej = _record_action_response(ex_bg, _RespRej())
        self.assertTrue(ex_ok["sc2_accepted"])
        self.assertFalse(ex_rej["sc2_accepted"])
        self.assertEqual(ex_rej["sc2_result"], 42)

    def test_cosine_lr_resume_rewarmup_smooth(self) -> None:
        """Resuming 30k -> 60k must ramp smoothly from min_lr over 500 steps without an instantaneous LR spike."""
        lr_at_30k = _cosine_lr(30000, warmup_steps=1000, total_steps=60000, base_lr=3e-4, min_lr=3e-5, resume_step=30000)
        lr_at_30250 = _cosine_lr(30250, warmup_steps=1000, total_steps=60000, base_lr=3e-4, min_lr=3e-5, resume_step=30000)
        lr_at_30500 = _cosine_lr(30500, warmup_steps=1000, total_steps=60000, base_lr=3e-4, min_lr=3e-5, resume_step=30000)
        lr_target = _cosine_lr(30500, warmup_steps=1000, total_steps=60000, base_lr=3e-4, min_lr=3e-5, resume_step=0)
        self.assertLess(lr_at_30k, 3.1e-5)
        self.assertGreater(lr_at_30250, lr_at_30k)
        self.assertAlmostEqual(lr_at_30500, lr_target, places=10)

    def test_v6_yaml_collision_free_vocab_and_640_masks(self) -> None:
        """Verifies v6.yaml config, zero collisions in unit/ability vocab, and strict 640-action race masks."""
        cfg_v6 = SCMoEFormerConfig.from_yaml("configs/v6.yaml")
        self.assertEqual(cfg_v6.spatial_size, 128)
        self.assertEqual(cfg_v6.vit_patch_size, 8)
        self.assertEqual(cfg_v6.num_spatial_tokens, 256)  # Same 16x16=256 encoder tokens as v5!
        self.assertEqual(cfg_v6.num_fine_cells, 64)       # 4x sharper 8x8 fine grid!
        self.assertEqual(cfg_v6.num_action_types, 640)
        self.assertTrue(cfg_v6.use_v6_vocab)
        self.assertTrue(cfg_v6.use_v6_spatial)
        self.assertTrue(cfg_v6.use_fine_skip)
        self.assertTrue(cfg_v6.use_hybrid_2d_rope)
        self.assertEqual(cfg_v6.rope_2d_heads, 4)
        self.assertTrue(cfg_v6.monotonic_selected_units)

        # Zero collisions across all canonical unit types
        unit_ids = [map_unit_type_to_vocab_id(ut) for ut in UNIT_TYPE_TO_VOCAB_ID]
        self.assertEqual(len(unit_ids), len(set(unit_ids)))

        # Zero collisions across Shared + each race's explicit abilities, and strict race isolation
        for race in ALL_PLAYABLE_RACES:
            mask = build_race_static_action_mask(race, num_action_types=640)
            validate_all_race_action_masks(mask, race)
            seen = set()
            for ab in list(SHARED_ABILITY_TO_ACTION_ID) + list(RACE_ABILITY_TO_ACTION_ID[race]):
                aid = map_ability_to_action_id_v6(ab, race)
                self.assertTrue(bool(mask[aid]), f"Ability {ab} -> {aid} illegal for {race.name}")
                seen.add(aid)
            # Every unique ability in Shared + Race maps to a unique slot
            expected_unique = len(set(SHARED_ABILITY_TO_ACTION_ID) | set(RACE_ABILITY_TO_ACTION_ID[race]))
            self.assertEqual(len(seen), expected_unique)

    def test_v6_1bpp_unpack_and_compact_128_spatial_roundtrip(self) -> None:
        """Verifies 1-bpp MSB unpack + Y-flip + resize AND lossless compact bitplane+u8 128x128 roundtrip."""
        # Build synthetic 1-bpp 8x8 bitmap with top row = 1s, bottom row = 0s
        grid = np.zeros((8, 8), dtype=np.uint8)
        grid[0, :] = 1
        packed = np.packbits(grid.reshape(-1), bitorder="big").tobytes()

        class _Size:
            x = 8
            y = 8

        class _Img:
            bits_per_pixel = 1
            size = _Size()
            data = packed

        unpacked_flip = _unpack_sc2_image(_Img(), target_size=16, flip_y=True)
        assert unpacked_flip is not None
        self.assertEqual(unpacked_flip.shape, (16, 16))
        # Top row in minimap (row 0) must flip to bottom rows (rows 14..15) in world-aligned bottom-up tensor!
        self.assertEqual(int(unpacked_flip[0].sum()), 0)
        self.assertEqual(int(unpacked_flip[-1].sum()), 16)

        # Compact 128x128 spatial roundtrip: 144 KB/frame vs 192 KB/frame in v5
        rng = np.random.default_rng(42)
        sp = np.zeros((16, 128, 128), dtype=np.float32)
        sp[:8] = (rng.random((8, 128, 128)) > 0.7).astype(np.float32)
        sp[8:] = np.round(rng.random((8, 128, 128)) * 255.0) / 255.0
        sb, su = pack_spatial_v6(sp)
        self.assertEqual(sb.nbytes + su.nbytes, 128 * 128 * 9)  # 144 KB!
        restored = unpack_spatial_v6(sb, su)
        self.assertTrue(np.allclose(sp, restored, atol=1e-5))

    def test_v6_full_stack_rope2d_fineskip_monotonic_and_gating(self) -> None:
        """End-to-end test of v6 model: Hybrid 2D RoPE + Fine Skip + Monotonic Pointer + KV parity + exact target gating."""
        torch.manual_seed(2026)
        cfg = SCMoEFormerConfig(
            scalar_dim=128,
            privileged_dim=128,
            spatial_channels=16,
            spatial_size=32,
            vit_patch_size=4,  # 8x8=64 coarse patches, 4x4=16 fine cells
            entity_dim=64,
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
            num_action_types=640,
            selected_units_max_k=6,
            unit_vocab_size=320,
            use_v6_vocab=True,
            use_v6_spatial=True,
            use_fine_skip=True,
            use_hybrid_2d_rope=True,
            rope_2d_heads=2,
            abs_pos_dropout=0.15,
            monotonic_selected_units=True,
        )
        model = SCMoEFormer(cfg).eval()

        # 1. Compact synthetic episode -> collate_sequence_batch -> forward_sequence
        ep0 = make_synthetic_episode(cfg, self_race=0, opp_race=1, num_steps=6, seed=1)
        ep1 = make_synthetic_episode(cfg, self_race=2, opp_race=0, num_steps=6, seed=2)
        self.assertIn("spatial_bits", ep0)
        self.assertIn("act_has_target_xy", ep0)
        batch = collate_sequence_batch([ep0, ep1])
        self.assertEqual(tuple(batch.seq.spatial.shape), (2, 6, 16, 32, 32))
        self.assertIsNotNone(batch.seq.masks.use_target_unit)
        self.assertIsNotNone(batch.seq.masks.use_target_xy)

        # 2. Training-mode forward + pure exact NLL + exact Module B target gating & gradient flow
        model.train()
        out_tr = model.forward_sequence(batch.seq, given_actions=batch.actions)
        has_cmd = (batch.actions.action_type != 0).reshape(-1)
        use_xy = has_cmd & batch.seq.masks.use_target_xy.reshape(-1)  # type: ignore[union-attr]
        use_tu = has_cmd & batch.seq.masks.use_target_unit.reshape(-1)  # type: ignore[union-attr]
        # Frames without real target_xy / target_unit must have EXACT 0.0 head log_prob!
        if (~use_xy).any():
            self.assertEqual(float(out_tr.policy.head_log_probs["target_xy"][~use_xy].abs().max().item()), 0.0)
        if (~use_tu).any():
            self.assertEqual(float(out_tr.policy.head_log_probs["target_unit"][~use_tu].abs().max().item()), 0.0)
        loss = -out_tr.policy.total_log_prob.mean() + out_tr.moe_aux_loss
        loss.backward()
        self.assertIsNotNone(model.tokenizer.unit_vocab_emb.weight.grad)  # type: ignore[union-attr]
        self.assertIsNotNone(model.action_decoder.xy_fine_pix_proj.weight.grad)

        # 3. Eval-mode Monotonic Pointer strict ascending order + teacher-forcing parity + KV-Cache parity
        model.eval()
        rng = np.random.default_rng(99)
        obs_list = [make_synthetic_observation(cfg, r, Race.ZERG, rng) for r in ALL_PLAYABLE_RACES]
        for o in obs_list:
            o.entities[:, 22] = rng.integers(1, 100, size=cfg.entity_max_count).astype(np.float32)
        step = collate_observations(obs_list)
        with torch.no_grad():
            sampled = model.act(step, deterministic=False)
            for idx in range(len(obs_list)):
                sel = sampled.policy.actions.selected_units[idx].tolist()
                non_eof = [u for u in sel if u < cfg.entity_max_count]
                self.assertEqual(non_eof, sorted(set(non_eof)), f"Non-monotonic selected_units: {non_eof}")
            re_eval = model.act(step, given_actions=sampled.policy.actions)
            self.assertTrue(torch.allclose(sampled.policy.total_log_prob, re_eval.policy.total_log_prob, atol=1e-5))

            # Parallel sequence vs incremental KV-Cache parity under v6 Hybrid 2D RoPE + Fine Skip
            seq_det = model.forward_sequence(batch.seq, deterministic=True)
            kv = None
            lps = []
            for t in range(6):
                st_t = collate_observations(
                    [
                        make_synthetic_observation(cfg, Race(0), Race(1), np.random.default_rng(0))
                        for _ in range(2)
                    ]
                )
                st_t.scalar = batch.seq.scalar[:, t]
                st_t.spatial = batch.seq.spatial[:, t]
                st_t.entities = batch.seq.entities[:, t]
                st_t.entity_xy = batch.seq.entity_xy[:, t]
                st_t.entity_mask = batch.seq.entity_mask[:, t]
                st_t.self_race = batch.seq.self_race[:, t]
                st_t.opp_race = batch.seq.opp_race[:, t]
                st_t.masks.action_type = batch.seq.masks.action_type[:, t]
                st_t.masks.selected_units = batch.seq.masks.selected_units[:, t]
                st_t.masks.target_unit = batch.seq.masks.target_unit[:, t]
                st_t.masks.target_xy_coarse = batch.seq.masks.target_xy_coarse[:, t]  # type: ignore[index]
                st_t.masks.use_target_unit = batch.seq.masks.use_target_unit[:, t]  # type: ignore[index]
                st_t.masks.use_target_xy = batch.seq.masks.use_target_xy[:, t]  # type: ignore[index]
                res_t = model.act(st_t, kv_cache=kv, deterministic=True)
                kv = res_t.kv_cache
                lps.append(res_t.policy.total_log_prob)
            stacked_lps = torch.stack(lps, dim=1).reshape(12)
            self.assertTrue(torch.allclose(seq_det.policy.total_log_prob, stacked_lps, atol=1e-4))

    def test_ai_ladder_offline_eval_mock_and_rejection_diagnostics(self) -> None:
        from dataclasses import asdict
        import tempfile
        from pathlib import Path

        from envs.raw_extractor import LiveFrameContext
        from envs.sc2_worker_pool import _EpisodeTracker
        from scripts.eval_ai_ladder import evaluate_model_on_ladder

        # 1. Verify _EpisodeTracker rejection-code & fallback_units_rate diagnostics
        tracker = _EpisodeTracker(record_2d=False)
        ctx = LiveFrameContext(
            game_loop=224,
            map_w=200.0,
            map_h=200.0,
            idx_to_tag=[],
            idx_is_own=[],
            idx_alliance=[],
            idx_xy_world=[],
            action_id_to_candidates={},
            workers=18,
            army_count=6,
            minerals=200,
            vespene=50,
            food_used=24,
            food_cap=30,
            killed_value=100.0,
            lost_value=50.0,
            collected_value=500.0,
            townhall_count=2,
            own_unit_counts={"Marine": 6, "SCV": 18},
        )
        tracker.update(
            ctx,
            {
                "issued": True,
                "ability_id": 318,
                "ability_name": "Build_SupplyDepot",
                "is_building": True,
                "fallback_units": False,
                "sc2_result": 64,
                "sc2_result_name": "CantBuildLocationInvalid",
                "sc2_accepted": False,
            },
        )
        tracker.update(
            ctx,
            {
                "issued": True,
                "ability_id": 23,
                "ability_name": "Attack",
                "is_building": False,
                "fallback_units": True,
                "neutral_hijack": True,
                "neutral_attack_hijack": True,
                "sc2_result": 1,
                "sc2_result_name": "Success",
                "sc2_accepted": True,
            },
            step_meta={"masked_prob_mass": 0.42},
        )
        summary = tracker.summarize(ctx, outcome="victory", won=True)
        self.assertAlmostEqual(summary["fallback_units_rate"], 0.5, places=4)
        self.assertEqual(summary["neutral_hijack_cnt"], 1)
        self.assertEqual(summary["neutral_attack_hijack_cnt"], 1)
        self.assertAlmostEqual(summary["avg_masked_prob_mass"], 0.42, places=4)
        self.assertEqual(summary["build_attempts"], 1)
        self.assertEqual(summary["build_rejected"], 1)
        self.assertEqual(summary["top_build_reject_codes"][0][0], "CantBuildLocationInvalid")

        # 1b. Verify pure end-to-end neutral hijack telemetry AND opt-in diagnostic ablation flag
        from envs.raw_extractor import (
            TARGET_POINT_OR_UNIT,
            SC2AbilityCatalog,
            SC2AbilityMeta,
            translate_action_to_sc2_command,
        )

        cat = SC2AbilityCatalog()
        cat.by_id[23] = SC2AbilityMeta(ability_id=23, name="Attack", target_type=TARGET_POINT_OR_UNIT, is_building=False)
        ctx_atk = LiveFrameContext(
            game_loop=500,
            map_w=200.0,
            map_h=200.0,
            idx_to_tag=[101, 202],
            idx_is_own=[True, False],
            idx_alliance=[1, 3],  # idx 1 is neutral mineral patch!
            idx_xy_world=[(20.0, 20.0), (22.0, 22.0)],
            action_id_to_candidates={5: [(23, {101})]},
            workers=18,
            army_count=10,
            minerals=200,
            vespene=50,
            food_used=30,
            food_cap=40,
            killed_value=0.0,
            lost_value=0.0,
            collected_value=500.0,
            townhall_count=1,
            own_unit_counts={"Marine": 10},
        )
        cfg_t = SCMoEFormerConfig.v6_base()
        act_atk = {"action_type": 5, "selected_units": [0], "target_unit": 1, "target_xy_coarse": 120, "target_xy_fine": 20, "queued": 0}
        cmd_raw, info_raw = translate_action_to_sc2_command(act_atk, ctx_atk, cat, cfg_t, forbid_neutral_attack_hijack=False)
        self.assertEqual(cmd_raw["target_kind"], "unit")  # default 100% pure passthrough untouched!
        self.assertTrue(info_raw["neutral_hijack"])
        self.assertTrue(info_raw["neutral_attack_hijack"])
        cmd_abl, info_abl = translate_action_to_sc2_command(act_atk, ctx_atk, cat, cfg_t, forbid_neutral_attack_hijack=True)
        self.assertEqual(cmd_abl["target_kind"], "point")  # opt-in ablation routes Attack to (wx, wy)!
        self.assertTrue(info_abl["neutral_attack_hijack"])

        # 2. Verify end-to-end offline AI Ladder evaluator on a saved v6 checkpoint (mock backend)
        cfg = SCMoEFormerConfig(
            d_model=64,
            n_heads=4,
            spatial_size=32,
            vit_patch_size=8,
            entity_max_count=32,
            temporal_window=8,
            num_action_types=640,
            use_v6_vocab=True,
            use_v6_spatial=True,
            use_fine_skip=True,
            use_hybrid_2d_rope=True,
            rope_2d_heads=2,
            monotonic_selected_units=True,
        )
        model = SCMoEFormer(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = Path(tmp) / "v6_mock.pt"
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "step": 48000, "best_val_loss": 3.9669}, ckpt_p)
            res = evaluate_model_on_ladder(
                model_name="v6_mock",
                ckpt_path=ckpt_p,
                difficulties=[2, 7],
                games_per_diff=6,
                num_workers=3,
                max_steps=96,
                maps=("Simple64",),
                sc2_path="",
                backend="mock",
                deterministic=True,
                fallback_cfg_path=Path("configs/v6.yaml"),
                device=torch.device("cpu"),
                save_replay_dir=None,
            )
            self.assertIn("d2", res["tiers"])
            self.assertIn("d7", res["tiers"])
            self.assertEqual(res["tiers"]["d7"]["difficulty_name"], "Elite")
            self.assertEqual(res["tiers"]["d7"]["games"], 6)
            # Strict 1:1:1 race balance across 3 workers -> Zerg:2, Terran:2, Protoss:2 (zero fast-game bias!)
            self.assertEqual(set(res["tiers"]["d7"]["per_race"].keys()), {"zerg", "terran", "protoss"})
            for rname in ("zerg", "terran", "protoss"):
                self.assertEqual(res["tiers"]["d7"]["per_race"][rname]["games"], 2)
            self.assertGreater(res["estimated_elo"], 600.0)

    def test_kv_cache_reset_envs_exact_attention_isolation(self) -> None:
        """Resetting env 0 in a batched TemporalKVCache must match a fresh kv_cache=None bit-for-bit."""
        from common.models.blocks import BottleneckTemporalTransformer

        torch.manual_seed(7)
        temp = BottleneckTemporalTransformer(
            d_model=32, n_heads=4, n_layers=2, num_registers=4, window_steps=6
        ).eval()
        r_hist = [torch.randn(2, 4, 32) for _ in range(3)]
        r_next = torch.randn(2, 4, 32)
        with torch.no_grad():
            kv = None
            for rt in r_hist:
                _, kv = temp.forward_step(rt, kv_cache=kv)
            assert kv is not None
            kv.reset_envs_([0])
            out_batched, _ = temp.forward_step(r_next, kv_cache=kv)
            # Env 0 must match a completely fresh episode (no zero-slot softmax dilution!)
            out_fresh0, _ = temp.forward_step(r_next[0:1], kv_cache=None)
            self.assertTrue(torch.allclose(out_batched[0:1], out_fresh0, atol=1e-5))
            # Env 1 must match an unreset single-env trajectory
            kv1 = None
            for rt in r_hist:
                _, kv1 = temp.forward_step(rt[1:2], kv_cache=kv1)
            out_cont1, _ = temp.forward_step(r_next[1:2], kv_cache=kv1)
            self.assertTrue(torch.allclose(out_batched[1:2], out_cont1, atol=1e-5))

    def test_ladder_elo_monotonic_mle(self) -> None:
        """Losing to harder tiers must never inflate Elo; scoring a tie/win must increase Elo."""
        from scripts.eval_ai_ladder import _estimate_ladder_elo

        elo_d2_loss = _estimate_ladder_elo({"d2": {"difficulty": 2, "games": 18, "wins": 0, "ties": 0}})
        elo_d2_d5_d7_loss = _estimate_ladder_elo({
            "d2": {"difficulty": 2, "games": 18, "wins": 0, "ties": 0},
            "d5": {"difficulty": 5, "games": 18, "wins": 0, "ties": 0},
            "d7": {"difficulty": 7, "games": 18, "wins": 0, "ties": 0},
        })
        elo_d2_tie = _estimate_ladder_elo({"d2": {"difficulty": 2, "games": 18, "wins": 0, "ties": 1}})
        elo_d2_win = _estimate_ladder_elo({"d2": {"difficulty": 2, "games": 18, "wins": 9, "ties": 0}})
        self.assertLessEqual(elo_d2_d5_d7_loss, elo_d2_loss)
        self.assertGreater(elo_d2_tie, elo_d2_loss)
        self.assertGreater(elo_d2_win, elo_d2_tie)
        self.assertGreater(elo_d2_win, 1000.0)

    def test_v7_nonsquare_minimap_crop_and_auto_polarity_pathable(self) -> None:
        """Verifies exact non-square (W<H and W>H) minimap letterbox cropping & 3.16.1/4.10 pathing polarity normalization."""
        from envs.raw_extractor import RawSC2Extractor, _unpack_sc2_image

        class _Sz:
            def __init__(self, x: int, y: int) -> None:
                self.x, self.y = x, y

        class _Img:
            def __init__(self, arr_u8: np.ndarray, bpp: int = 8) -> None:
                self.bits_per_pixel = bpp
                self.size = _Sz(arr_u8.shape[1], arr_u8.shape[0])
                self.data = arr_u8.tobytes() if bpp == 8 else np.packbits(arr_u8.reshape(-1), bitorder="big").tobytes()

        # Case 1: W < H (Acolyte LE 168x200), world point (140, 160) -> norm*128 = (106.7, 102.4)
        # In SC2 top-left minimap_renders (128x128): scale = 128/200 = 0.64 -> x_tl=89.6, y_tl=(200-160)*0.64=25.6
        raw_wh = np.zeros((128, 128), dtype=np.uint8)
        raw_wh[24:28, 88:92] = 255
        out_wh = _unpack_sc2_image(_Img(raw_wh, 8), target_size=128, flip_y=True, map_w=168.0, map_h=200.0)
        assert out_wh is not None
        ys, xs = np.where(out_wh > 128)
        self.assertAlmostEqual(float(xs.mean()), 140.0 / 168.0 * 128.0, delta=2.0)
        self.assertAlmostEqual(float(ys.mean()), 160.0 / 200.0 * 128.0, delta=2.0)

        # Case 2: W > H (Acropolis 176x168), world point (132, 126) -> norm*128 = (96.0, 96.0)
        # In SC2 top-left minimap_renders (128x128): scale = 128/176 = 0.7273 -> x_tl=96.0, y_tl=(168-126)*0.7273=30.5
        raw_hw = np.zeros((128, 128), dtype=np.uint8)
        raw_hw[29:33, 94:98] = 255
        out_hw = _unpack_sc2_image(_Img(raw_hw, 8), target_size=128, flip_y=True, map_w=176.0, map_h=168.0)
        assert out_hw is not None
        ys2, xs2 = np.where(out_hw > 128)
        self.assertAlmostEqual(float(xs2.mean()), 132.0 / 176.0 * 128.0, delta=2.0)
        self.assertAlmostEqual(float(ys2.mean()), 126.0 / 168.0 * 128.0, delta=2.0)

        # Case 3: Auto-detect 3.16.1 inverted pathing_grid (0=pathable, 1=blocked) vs 4.10 normal (1=pathable)
        bld = np.zeros((32, 32), dtype=np.uint8)
        bld[8:24, 8:24] = 255
        path_316 = np.where(bld > 0, 0, 255).astype(np.uint8)  # 3.16.1 inverted!
        path_410 = np.where(bld > 0, 255, 0).astype(np.uint8)  # 4.10 normal!

        class _SR:
            def __init__(self, pg: np.ndarray) -> None:
                self.placement_grid = _Img(bld, 8)
                self.pathing_grid = _Img(pg, 8)

            def HasField(self, name: str) -> bool:
                return name in ("placement_grid", "pathing_grid")

        class _GI:
            def __init__(self, pg: np.ndarray) -> None:
                self.start_raw = _SR(pg)

            def HasField(self, name: str) -> bool:
                return name == "start_raw"

        cfg_v7 = SCMoEFormerConfig.v7_base()
        cfg_v7.spatial_size = 32
        cfg_v7.vit_patch_size = 4
        ext_316 = RawSC2Extractor(cfg_v7, Race.ZERG, Race.TERRAN, 168.0, 200.0, game_info=_GI(path_316))
        ext_410 = RawSC2Extractor(cfg_v7, Race.ZERG, Race.TERRAN, 168.0, 200.0, game_info=_GI(path_410))
        assert ext_316._static_pathable is not None and ext_410._static_pathable is not None
        self.assertGreater(float(ext_316._static_pathable[ext_316._static_buildable > 0.5].mean()), 0.99)
        self.assertTrue(np.allclose(ext_316._static_pathable, ext_410._static_pathable))

    def test_v7_full_stack_nounit_selstate_fineconv_vocab_and_streaming(self) -> None:
        """End-to-end test of v7: configs/v7.yaml, <NO_UNIT> zero-hijack, 10x10 Fine Conv, KV parity, dynmask & streaming."""
        import json
        import tempfile
        from pathlib import Path
        from common.models.action_heads import ActionMasks
        from common.models.sc_moe_former import StepInput
        from data.shard_dataset import StreamingShardDataset, collate_sequence_batch, make_synthetic_episode, write_shard
        from envs.raw_extractor import TARGET_POINT_OR_UNIT, pack_action_mask_v7, unpack_action_mask_v7
        from envs.sc2_vocab import get_ability_priority, map_ability_to_action_id_v7

        cfg_yaml = SCMoEFormerConfig.from_yaml("configs/v7.yaml")
        self.assertTrue(cfg_yaml.use_v7_vocab)
        self.assertTrue(cfg_yaml.use_target_unit_null)
        self.assertTrue(cfg_yaml.use_sel_state_v7)
        self.assertTrue(cfg_yaml.use_fine_conv_v7)

        # Cross-version unification (verified directly against SC2 4.10 data_raw!):
        # ChronoBoost 3.16.1 (261) == 4.10 (3755), AutoTurret 349 == 1764, Stop 4 == 3665, Attack 23 == 3674
        self.assertEqual(map_ability_to_action_id_v7(261, Race.PROTOSS), map_ability_to_action_id_v7(3755, Race.PROTOSS))
        self.assertEqual(map_ability_to_action_id_v7(349, Race.TERRAN), map_ability_to_action_id_v7(1764, Race.TERRAN))
        self.assertEqual(map_ability_to_action_id_v7(4, Race.ZERG), map_ability_to_action_id_v7(3665, Race.ZERG))
        self.assertEqual(map_ability_to_action_id_v7(23, Race.TERRAN), map_ability_to_action_id_v7(3674, Race.TERRAN))
        # Ensure real SC2 4.10 abilities NEVER collide with unrelated slots:
        # 136=TrainMothership != 3751=RepairDrone, 3667=HarvestReturn != Hold(18), 3669=UnloadAt != Stop(4),
        # 3671=CancelLast != Attack(23), 3675=Stimpack != Patrol(17), 3690=RallyWorkers != Cancel(3659)
        self.assertNotEqual(map_ability_to_action_id_v7(136, Race.PROTOSS), map_ability_to_action_id_v7(3751, Race.PROTOSS))
        self.assertNotEqual(map_ability_to_action_id_v7(3667, Race.TERRAN), map_ability_to_action_id_v7(18, Race.TERRAN))
        self.assertNotEqual(map_ability_to_action_id_v7(3669, Race.TERRAN), map_ability_to_action_id_v7(4, Race.TERRAN))
        self.assertNotEqual(map_ability_to_action_id_v7(3671, Race.TERRAN), map_ability_to_action_id_v7(23, Race.TERRAN))
        self.assertNotEqual(map_ability_to_action_id_v7(3675, Race.TERRAN), map_ability_to_action_id_v7(17, Race.TERRAN))
        self.assertNotEqual(map_ability_to_action_id_v7(3690, Race.TERRAN), map_ability_to_action_id_v7(3659, Race.TERRAN))
        # Priority ordering: Build/Stimpack(3675)/Unload(3669) > Attack(23/3674) > HarvestReturn(3667)/Move(16) > Smart(1)/Stop(4/3665)
        self.assertGreater(get_ability_priority(883), get_ability_priority(23))
        self.assertGreater(get_ability_priority(3675), get_ability_priority(23))
        self.assertGreater(get_ability_priority(3669), get_ability_priority(23))
        self.assertEqual(get_ability_priority(3674), get_ability_priority(23))
        self.assertGreater(get_ability_priority(23), get_ability_priority(3667))
        self.assertGreater(get_ability_priority(3667), get_ability_priority(1))
        self.assertEqual(get_ability_priority(3665), get_ability_priority(4))

        # Compact v7 bit-packed dynamic action mask roundtrip (80 bytes -> 640 bools)
        m_orig = np.zeros(640, dtype=bool)
        m_orig[[0, 1, 23, 448, 639]] = True
        packed = pack_action_mask_v7(m_orig)
        self.assertEqual(packed.shape, (80,))
        self.assertTrue(np.array_equal(m_orig, unpack_action_mask_v7(packed, 640)))

        # Build small v7 model & verify parallel forward + KV-Cache step parity + <NO_UNIT> token
        cfg = SCMoEFormerConfig(
            spatial_channels=16,
            spatial_size=32,
            vit_patch_size=8,
            entity_max_count=32,
            d_model=64,
            n_heads=4,
            spatial_entity_layers=2,
            temporal_layers=2,
            temporal_window=8,
            action_decoder_layers=1,
            num_action_types=640,
            unit_vocab_size=320,
            use_v6_vocab=True,
            use_v6_spatial=True,
            use_fine_skip=True,
            use_hybrid_2d_rope=True,
            rope_2d_heads=2,
            monotonic_selected_units=True,
            use_v7_vocab=True,
            use_target_unit_null=True,
            use_sel_state_v7=True,
            use_fine_conv_v7=True,
            moe_num_routed=4,
            moe_top_k=2,
        )
        torch.manual_seed(11)
        model = SCMoEFormer(cfg).eval()
        ep = make_synthetic_episode(cfg, self_race=2, opp_race=0, num_steps=8, seed=11)
        ep["action_type_mask_bits"] = np.stack([pack_action_mask_v7(row) for row in ep.pop("action_type_mask")], axis=0)
        ep["is_winner"] = np.ones(8, dtype=np.int8)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            meta = write_shard([ep], tdir / "shard_00000.bin")
            (tdir / "index.json").write_text(
                json.dumps({"causal_aligned": True, "shards": [meta]}), encoding="utf-8"
            )
            ds = StreamingShardDataset(tdir, unroll_length=4, split="all", val_ratio=0.0, buffer_shards=1)
            samples = list(ds)
            self.assertGreaterEqual(len(samples), 2)
            chunk = collate_sequence_batch(samples[:2])
            self.assertIsNotNone(chunk.is_winner)
            with torch.no_grad():
                out = model(chunk.seq, given_actions=chunk.actions, compute_values=True)
                self.assertEqual(out.policy.actions.target_unit.shape, (2 * 4,))
                self.assertTrue(torch.isfinite(out.policy.total_log_prob).all())
                # Online act() with <NO_UNIT> produces index in [0, entity_max_count]
                step0 = StepInput(
                    scalar=chunk.seq.scalar[:, 0],
                    spatial=chunk.seq.spatial[:, 0],
                    entities=chunk.seq.entities[:, 0],
                    entity_xy=chunk.seq.entity_xy[:, 0],
                    entity_mask=chunk.seq.entity_mask[:, 0],
                    self_race=chunk.seq.self_race[:, 0],
                    opp_race=chunk.seq.opp_race[:, 0],
                    masks=ActionMasks(
                        action_type=chunk.seq.masks.action_type[:, 0],
                        selected_units=chunk.seq.masks.selected_units[:, 0],
                        target_unit=chunk.seq.masks.target_unit[:, 0],
                    ),
                )
                act_out = model.act(step0, deterministic=True)
                self.assertTrue((act_out.policy.actions.target_unit <= cfg.entity_max_count).all())
                # Verify P0-3 fix: sel_hidden freezes after <EOF> so teacher-forcing (runs all K_max steps)
                # matches online acting (early-breaks on <EOF>) bit-for-bit on target_unit & target_xy!
                tf_out = model.act(step0, given_actions=act_out.policy.actions, deterministic=True)
                for hkey in ("action_type", "selected_units", "target_unit", "target_xy"):
                    self.assertTrue(
                        torch.allclose(act_out.policy.head_log_probs[hkey], tf_out.policy.head_log_probs[hkey], atol=1e-5),
                        f"v7 train/inference parity mismatch on head {hkey}",
                    )
                # Also verify single-sample B=1 online act matches B=2 batched act bit-for-bit (no cross-batch EOF drift!)
                step0_b0 = StepInput(
                    scalar=step0.scalar[0:1],
                    spatial=step0.spatial[0:1],
                    entities=step0.entities[0:1],
                    entity_xy=step0.entity_xy[0:1],
                    entity_mask=step0.entity_mask[0:1],
                    self_race=step0.self_race[0:1],
                    opp_race=step0.opp_race[0:1],
                    masks=ActionMasks(
                        action_type=step0.masks.action_type[0:1],
                        selected_units=step0.masks.selected_units[0:1],
                        target_unit=step0.masks.target_unit[0:1],
                    ),
                )
                act_b0 = model.act(step0_b0, deterministic=True)
                for hkey in ("target_unit", "target_xy"):
                    self.assertTrue(
                        torch.allclose(act_b0.policy.head_log_probs[hkey], act_out.policy.head_log_probs[hkey][0:1], atol=1e-5),
                        f"v7 B=1 vs B=2 EOF sel_hidden drift on head {hkey}",
                    )

        # <NO_UNIT> (entity_max_count) cleanly issues POINT target on TARGET_POINT_OR_UNIT with ZERO neutral hijack!
        cat = SC2AbilityCatalog()
        cat.by_id[23] = SC2AbilityMeta(ability_id=23, target_type=TARGET_POINT_OR_UNIT, name="Attack", is_building=False)
        ctx = LiveFrameContext(
            map_w=200.0, map_h=200.0,
            idx_to_tag=[101, 202], idx_is_own=[True, False],
            idx_xy_world=[(10.0, 10.0), (50.0, 50.0)], idx_alliance=[1, 3],
            action_id_to_candidates={5: [(23, {101})]},
        )
        cmd_pt, ex_pt = translate_action_to_sc2_command(
            {"action_type": 5, "selected_units": [0], "target_unit": cfg.entity_max_count, "target_xy_coarse": 2, "target_xy_fine": 3},
            ctx, cat, cfg,
        )
        assert cmd_pt is not None
        self.assertEqual(cmd_pt["target_kind"], "point")
        self.assertFalse(ex_pt["neutral_hijack"])
        self.assertFalse(ex_pt["neutral_attack_hijack"])

    def test_v7_overflow_leak_elimination_all_races(self) -> None:
        """Verifies bidirectional overflow leak fix across Z/T/P without harming explicit abilities or legacy v5."""
        from envs.raw_extractor import RawSC2Extractor, SC2AbilityCatalog, SC2AbilityMeta
        from envs.sc2_vocab import is_overflow_action_id_v6, map_ability_to_action_id_v7

        # 4.10 Move remaps unify with canonical 16/17/18
        for r in (Race.ZERG, Race.TERRAN, Race.PROTOSS):
            self.assertEqual(map_ability_to_action_id_v7(3794, r), map_ability_to_action_id_v7(16, r))
            self.assertEqual(map_ability_to_action_id_v7(3795, r), map_ability_to_action_id_v7(17, r))
            self.assertEqual(map_ability_to_action_id_v7(3793, r), map_ability_to_action_id_v7(18, r))

        cfg_v7 = SCMoEFormerConfig.from_yaml("configs/v7.yaml")
        cat = SC2AbilityCatalog()
        # Case A: explicit raw_aid whose remaps_to is NOT in explicit vocab (Harvest 295 -> 3666; unaliased 9999)
        cat.by_id[295] = SC2AbilityMeta(ability_id=295, remaps_to=3666, name="SCVHarvest")
        cat.by_id[17] = SC2AbilityMeta(ability_id=17, remaps_to=3795, name="move")
        cat.by_id[16] = SC2AbilityMeta(ability_id=16, remaps_to=9999, name="move_unaliased_remap")
        # Case B: overflow raw_aid whose remaps_to IS in explicit vocab (5->3665 Stop, 30->3684 Spray, 3757->3686)
        cat.by_id[5] = SC2AbilityMeta(ability_id=5, remaps_to=3665, name="stop")
        cat.by_id[30] = SC2AbilityMeta(ability_id=30, remaps_to=3684, name="SprayProtoss")
        cat.by_id[3757] = SC2AbilityMeta(ability_id=3757, remaps_to=3686, name="NexusMassRecall")
        # Case C: both raw_aid and remaps_to land in overflow -> emit ONLY raw_aid's single overflow bucket
        cat.by_id[4001] = SC2AbilityMeta(ability_id=4001, remaps_to=4002, name="ExoticNewSkill")

        for race in (Race.ZERG, Race.TERRAN, Race.PROTOSS):
            ext = RawSC2Extractor(cfg_v7, race, Race.TERRAN, 176.0, 184.0)
            # Explicit Harvest (295 -> explicit 3666) keeps both explicit slots and NEVER touches overflow!
            k_harv = ext._resolve_mapped_action_ids(295, cat)
            self.assertEqual(k_harv, {map_ability_to_action_id_v7(295, race), map_ability_to_action_id_v7(3666, race)})
            self.assertTrue(all(not is_overflow_action_id_v6(k, race) for k in k_harv))

            # Explicit Move/Patrol (16 -> unaliased 9999 overflow, 17 -> 3795) must NEVER light up overflow!
            for ab in (16, 17):
                ks = ext._resolve_mapped_action_ids(ab, cat)
                self.assertEqual(ks, {map_ability_to_action_id_v7(ab, race)})
                self.assertTrue(all(not is_overflow_action_id_v6(k, race) for k in ks))

            # Overflow raw_aid with explicit remaps_to must route ONLY to explicit remaps_to!
            for raw_ab, rem_ab in ((5, 3665), (30, 3684), (3757, 3686)):
                ks = ext._resolve_mapped_action_ids(raw_ab, cat)
                self.assertEqual(ks, {map_ability_to_action_id_v7(rem_ab, race)})
                self.assertTrue(all(not is_overflow_action_id_v6(k, race) for k in ks))

            # Both overflow -> single overflow bucket (no double pollution)
            k_exotic = ext._resolve_mapped_action_ids(4001, cat)
            self.assertEqual(k_exotic, {map_ability_to_action_id_v7(4001, race)})

        # Legacy v5 (564 actions) must NOT misclassify indices in [240..255] / [432..447] as overflow
        cfg_v5 = SCMoEFormerConfig.base()
        ext_v5 = RawSC2Extractor(cfg_v5, Race.PROTOSS, Race.ZERG, 176.0, 184.0)
        k_v5 = ext_v5._resolve_mapped_action_ids(17, cat)
        self.assertIn(ext_v5._map_ability_to_action_id(17), k_v5)
        self.assertIn(ext_v5._map_ability_to_action_id(3795), k_v5)

    def test_v8_24ch_bitpack_and_spatial_channels(self) -> None:
        """Verifies v8 24ch compact bit-packing (16 bin + 8 u8) and all 8 new native spatial channels."""
        from envs.raw_extractor import RawSC2Extractor, pack_spatial_v6, pack_spatial_v8, unpack_spatial_v8

        # 1. Exact roundtrip for both v8 (24ch) and legacy v6/v7 (16ch), single-frame and sequence
        rng = np.random.default_rng(123)
        sp24 = np.zeros((24, 32, 32), dtype=np.float32)
        sp24[:16] = (rng.random((16, 32, 32)) > 0.5).astype(np.float32)
        sp24[16:24] = rng.random((8, 32, 32)).astype(np.float32)
        sb24, su24 = pack_spatial_v8(sp24)
        self.assertEqual(sb24.shape, (2, 32, 32))
        self.assertEqual(su24.shape, (8, 32, 32))
        rec24 = unpack_spatial_v8(sb24, su24)
        self.assertEqual(rec24.shape, (24, 32, 32))
        self.assertTrue(np.array_equal(rec24[:16], sp24[:16]))
        self.assertLessEqual(float(np.abs(rec24[16:] - sp24[16:]).max()), 1.0 / 255.0 + 1e-6)
        rec24_seq = unpack_spatial_v8(np.stack([sb24, sb24], axis=0), np.stack([su24, su24], axis=0))
        self.assertEqual(rec24_seq.shape, (2, 24, 32, 32))

        sb16, su16 = pack_spatial_v6(sp24[:16])
        self.assertEqual(unpack_spatial_v8(sb16, su16).shape, (16, 32, 32))
        self.assertEqual(
            unpack_spatial_v8(np.stack([sb16, sb16], axis=0), np.stack([su16, su16], axis=0)).shape,
            (2, 16, 32, 32),
        )

        # 2. Mock SC2 observation verifying ch8..ch15 + entities[...,26] snapshot flag
        class _Pos:
            def __init__(self, x: float, y: float) -> None:
                self.x, self.y = x, y

        class _Unit:
            def __init__(
                self, tag: int, ut: int, alliance: int, x: float, y: float,
                display_type: int = 1, radius: float = 1.0,
            ) -> None:
                self.tag, self.unit_type, self.alliance = tag, ut, alliance
                self.pos = _Pos(x, y)
                self.display_type = display_type
                self.radius = radius
                self.health = 100.0
                self.health_max = 100.0
                self.shield = 0.0
                self.shield_max = 0.0
                self.energy = 0.0
                self.energy_max = 0.0
                self.build_progress = 1.0
                self.is_flying = False
                self.is_burrowed = False
                self.cloak = 0
                self.is_selected = False
                self.weapon_cooldown = 0.0
                self.assigned_harvesters = 0
                self.ideal_harvesters = 0
                self.orders = []
                self.facing = 0.0
                self.mineral_contents = 1500 if ut == 341 else 0
                self.vespene_contents = 2250 if ut == 342 else 0
                self.cargo_space_taken = 0

        class _Img:
            def __init__(self, arr: np.ndarray) -> None:
                self.bits_per_pixel = 8
                self.size = _Pos(arr.shape[1], arr.shape[0])
                self.data = arr.astype(np.uint8).tobytes()

        class _Obj:
            def __init__(self, **kw: object) -> None:
                self.__dict__.update(kw)

            def HasField(self, name: str) -> bool:
                return getattr(self, name, None) is not None

        vis = np.zeros((32, 32), dtype=np.uint8)
        vis[0:10, 0:10] = 1   # explored fog
        vis[0:5, 0:5] = 2     # visible now
        gi = _Obj(start_raw=_Obj(
            start_locations=[_Pos(20.0, 20.0), _Pos(140.0, 140.0)],
            placement_grid=None, pathing_grid=None, terrain_height=None,
        ))
        units = [
            _Unit(1, 59, 1, 20.0, 20.0),                 # Own Nexus (5x5 townhall)
            _Unit(2, 84, 1, 24.0, 20.0),                 # Own Probe (worker)
            _Unit(3, 73, 1, 35.0, 35.0),                 # Own Zealot (army)
            _Unit(4, 341, 3, 12.0, 20.0, radius=1.0),    # MineralField
            _Unit(5, 342, 3, 16.0, 12.0),                # Open VespeneGeyser
            _Unit(6, 61, 1, 28.0, 12.0),                 # Built Assimilator
            _Unit(7, 59, 4, 140.0, 140.0, display_type=2),  # Enemy Nexus snapshot in fog!
        ]
        obs_resp = _Obj(
            actions=[],
            observation=_Obj(
                game_loop=100,
                player_common=_Obj(
                    minerals=400, vespene=100, food_used=16, food_cap=23, food_army=2,
                    food_workers=12, idle_worker_count=0, army_count=1, warp_gate_count=0, larva_count=0,
                ),
                raw_data=_Obj(units=units, player=_Obj(upgrade_ids=[])),
                feature_layer_data=_Obj(minimap_renders=_Obj(
                    visibility_map=_Img(vis), buildable=None, pathable=None, creep=None, alerts=None, height_map=None,
                )),
                score=None,
            ),
        )
        cfg = SCMoEFormerConfig.v8_base()
        cfg.spatial_size = 32
        cfg.entity_max_count = 32
        ext = RawSC2Extractor(cfg, Race.PROTOSS, Race.PROTOSS, 160.0, 160.0, game_info=gi)
        sd = ext.extract_step(obs_resp, compact_spatial=False)
        sp = sd["spatial"].astype(np.float32)
        self.assertEqual(sp.shape, (24, 32, 32))
        self.assertGreater(sp[8].sum(), sp[7].sum())        # ch8 explored > ch7 visible_now
        self.assertGreater(sp[9].sum(), 0.0)                # ch9 mineral_footprint
        self.assertEqual(float(sp[10, 4, 4]), 0.0)          # ch10 excludes own start (20,20)
        self.assertEqual(float(sp[10, 28, 28]), 1.0)        # ch10 marks enemy start (140,140)
        self.assertGreater(sp[11].sum(), 0.0)               # ch11 own_townhall_footprint
        self.assertGreater(sp[12].sum(), 0.0)               # ch12 enemy_structures_snapshot
        self.assertGreater(sp[13].sum(), 0.0)               # ch13 own_army_presence
        self.assertGreater(sp[14].sum(), 0.0)               # ch14 own_worker_presence
        self.assertGreater(sp[15].sum(), sp[6].sum())       # ch15 all_geyser > ch6 open_geyser (includes built Assimilator!)
        # Snapshot flag in entities[..., 26]
        self.assertEqual(int((sd["entities"][:, 26] > 0.5).sum()), 1)

    def test_v8_fine_conv_13x13_rf_local_scatter_and_border_pos(self) -> None:
        """Verifies exact 13x13 zero-hole receptive field, localized Entity Scatter gradients, and border-only symmetry."""
        from common.models.action_heads import AutoregressiveActionDecoder
        from common.models.embeddings import LowFreqGlobalBorderEncoder

        # 1. Border-only encoder must be strictly invariant across all 4 symmetric corners
        enc = LowFreqGlobalBorderEncoder(d_model=32, border_only=True).eval()
        corners = torch.tensor([[0.12, 0.23], [0.88, 0.23], [0.12, 0.77], [0.88, 0.77]])
        with torch.no_grad():
            embs = enc(corners)
        for i in range(1, 4):
            self.assertTrue(torch.allclose(embs[0], embs[i], atol=1e-6))

        # 2. Exact 13x13 dense zero-hole receptive field of v8 3-stage dilated conv (d=1,2,3)
        cfg = SCMoEFormerConfig.v8_base()
        cfg.spatial_size = 32
        cfg.d_model = 32
        cfg.n_heads = 4
        cfg.rope_2d_heads = 2
        cfg.entity_max_count = 16
        cfg.selected_units_max_k = 8
        cfg.action_decoder_layers = 1
        dec = AutoregressiveActionDecoder(cfg).eval()
        # Fill conv weights with +1 (ReLU/SiLU linear regime via positive inputs) to measure exact support mask
        with torch.no_grad():
            for m in dec.xy_fine_conv.modules():
                if isinstance(m, torch.nn.Conv2d):
                    m.weight.fill_(0.05)
                    if m.bias is not None:
                        m.bias.zero_()
        x = torch.ones((1, 24 + 16, 20, 20), requires_grad=True)
        out = dec.xy_fine_conv(x)
        self.assertEqual(out.shape, (1, 128, 8, 8))
        # Output pixel (0, 0) corresponds to padded input center (6, 6); must depend on ALL pixels in [0..12, 0..12] and NONE in 13..19!
        out[0, :, 0, 0].sum().backward()
        assert x.grad is not None
        gmask = x.grad[0].abs().sum(dim=0) > 0
        self.assertTrue(bool(gmask[:13, :13].all()), "Dilated conv has gridding holes inside 13x13 RF!")
        self.assertFalse(bool(gmask[13:, :].any()) or bool(gmask[:, 13:].any()), "RF leaked beyond 13x13!")

        # 3. Localized Entity-to-Spatial Scatter gradient flow & exact coordinate placement
        raw_sp = torch.zeros((2, 24, 32, 32))
        a_coarse = torch.tensor([0, 5], dtype=torch.long)  # patch (0,0) and patch (1,1) on 4x4 coarse grid
        ent_emb = torch.randn((2, 16, 32), requires_grad=True)
        ent_xy = torch.full((2, 16, 2), 0.99)
        ent_xy[0, 0] = torch.tensor([0.0 / 32.0 + 0.001, 0.0 / 32.0 + 0.001])  # pixel (0, 0) -> local (6, 6)
        ent_mask = torch.zeros((2, 16), dtype=torch.bool)
        ent_mask[0, 0] = True
        win = dec._extract_v8_fine_window(raw_sp, a_coarse, ent_emb, ent_xy, ent_mask)
        self.assertEqual(win.shape, (2, 40, 20, 20))
        self.assertGreater(float(win[0, 24:, 6, 6].abs().sum().item()), 0.0)
        self.assertEqual(float(win[0, 24:, 7, 7].abs().sum().item()), 0.0)
        win.sum().backward()
        assert ent_emb.grad is not None
        self.assertGreater(float(ent_emb.grad[0, 0].abs().sum().item()), 0.0)

    def test_v8_prior_bias_legal_zloss_k64_parity_and_grad_accum(self) -> None:
        """Verifies RetinaNet -6.0 prior init, zero-gradient masked z-loss on unseen slots, K=64 parity, and YAML preset."""
        from common.models import ActionMasks, StepInput
        from data.shard_dataset import collate_sequence_batch, make_synthetic_episode
        from envs.sc2_vocab import map_ability_to_action_id_v7

        cfg_yaml = SCMoEFormerConfig.from_yaml("configs/v8.yaml")
        self.assertTrue(cfg_yaml.use_v8_spatial)
        self.assertTrue(cfg_yaml.use_fine_conv_v8)
        self.assertTrue(cfg_yaml.use_entity_scatter_v8)
        self.assertTrue(cfg_yaml.border_only_pos_v8)
        self.assertEqual(cfg_yaml.spatial_channels, 24)
        self.assertEqual(cfg_yaml.entity_max_count, 384)
        self.assertEqual(cfg_yaml.selected_units_max_k, 64)
        self.assertAlmostEqual(cfg_yaml.action_prior_bias_init, -6.0)
        self.assertAlmostEqual(cfg_yaml.action_logit_z_loss_coef, 1e-4)

        cfg = SCMoEFormerConfig.from_dict(cfg_yaml.__dict__)
        cfg.spatial_size = 32
        cfg.d_model = 64
        cfg.n_heads = 4
        cfg.rope_2d_heads = 2
        cfg.spatial_entity_layers = 2
        cfg.temporal_layers = 2
        cfg.temporal_window = 8
        cfg.action_decoder_layers = 1
        cfg.entity_max_count = 32
        cfg.moe_num_routed = 4
        cfg.dropout = 0.0

        torch.manual_seed(17)
        model = SCMoEFormer(cfg)
        b_init = model.action_decoder.action_type_head.bias.detach()
        self.assertAlmostEqual(float(b_init[0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(b_init[1:].mean().item()), -6.0, places=5)

        # Verify masked-legal z-loss gives EXACT zero gradient to an unseen 4.10-exclusive slot!
        unseen_slot = map_ability_to_action_id_v7(895, Race.PROTOSS)  # Build_ShieldBattery
        ep = make_synthetic_episode(cfg, self_race=2, opp_race=0, num_steps=4, seed=17)
        ep["action_type_mask"][:, unseen_slot] = False
        ep["act_type"][ep["act_type"] == unseen_slot] = 0
        chunk = collate_sequence_batch([ep])
        model.zero_grad(set_to_none=True)
        out = model.forward_sequence(chunk.seq, given_actions=chunk.actions, compute_values=False)
        assert out.policy.action_logit_z_loss is not None
        (out.policy.action_logit_z_loss * cfg.action_logit_z_loss_coef).backward()
        b_grad = model.action_decoder.action_type_head.bias.grad
        assert b_grad is not None
        self.assertEqual(float(b_grad[unseen_slot].item()), 0.0, "Masked-illegal unseen slot received non-zero z-loss grad!")
        self.assertGreater(float(b_grad[0].abs().item()), 0.0)

        # Verify K=64 Teacher-Forcing early-break matches online acting bit-for-bit
        model.eval()
        step0 = StepInput(
            scalar=chunk.seq.scalar[:, 0],
            spatial=chunk.seq.spatial[:, 0],
            entities=chunk.seq.entities[:, 0],
            entity_xy=chunk.seq.entity_xy[:, 0],
            entity_mask=chunk.seq.entity_mask[:, 0],
            self_race=chunk.seq.self_race[:, 0],
            opp_race=chunk.seq.opp_race[:, 0],
            masks=ActionMasks(
                action_type=chunk.seq.masks.action_type[:, 0],
                selected_units=chunk.seq.masks.selected_units[:, 0],
                target_unit=chunk.seq.masks.target_unit[:, 0],
            ),
        )
        with torch.no_grad():
            act_out = model.act(step0, deterministic=True)
            tf_out = model.act(step0, given_actions=act_out.policy.actions, deterministic=True)
            for hkey in ("action_type", "selected_units", "target_unit", "target_xy"):
                self.assertTrue(
                    torch.allclose(act_out.policy.head_log_probs[hkey], tf_out.policy.head_log_probs[hkey], atol=1e-5),
                    f"v8 K=64 early-break mismatch on head {hkey}",
                )

    def test_v8_forensic_tracker_and_gate2_anomalies(self) -> None:
        """Verifies 5x5 Townhall build tracking, early/late split, and Gate 2 anomaly circuit-breaker alerts."""
        from envs.raw_extractor import LiveFrameContext
        from envs.sc2_worker_pool import _EpisodeTracker
        from scripts.eval_sl_live import _detect_live_anomalies

        tr = _EpisodeTracker(record_2d=False)
        ctx_early = LiveFrameContext(
            map_w=176.0, map_h=184.0, idx_to_tag=[], idx_is_own=[], idx_xy_world=[], idx_alliance=[],
            game_loop=5000, workers=14, army_count=0, townhall_count=1,
        )
        for _ in range(5):
            tr.update(
                ctx_early,
                {"issued": True, "ability_id": 880, "ability_name": "Build Nexus", "is_building": True, "sc2_accepted": False, "sc2_result_name": "CantBuildTooCloseToResources"},
            )
        ctx_late = LiveFrameContext(
            map_w=176.0, map_h=184.0, idx_to_tag=[], idx_is_own=[], idx_xy_world=[], idx_alliance=[],
            game_loop=16000, workers=14, army_count=0, townhall_count=1,
        )
        tr.update(
            ctx_late,
            {"issued": True, "ability_id": 881, "ability_name": "Build Pylon", "is_building": True, "sc2_accepted": True, "sc2_result_name": "Success"},
        )
        summ = tr.summarize(ctx_late, outcome="defeat", won=False)
        self.assertEqual(summ["build_early_att"], 5)
        self.assertEqual(summ["build_early_ok"], 0)
        self.assertEqual(summ["build_late_att"], 1)
        self.assertEqual(summ["build_late_ok"], 1)
        self.assertEqual(summ["townhall_build_att"], 5)
        self.assertEqual(summ["townhall_build_ok"], 0)
        alerts = _detect_live_anomalies("PROTOSS", summ, step=8000)
        self.assertTrue(any("5x5_townhall=0/5" in a for a in alerts), f"Expected 5x5 alert, got {alerts}")
        self.assertTrue(any("peak_workers=14" in a for a in alerts), f"Expected worker alert, got {alerts}")


if __name__ == "__main__":
    unittest.main()
