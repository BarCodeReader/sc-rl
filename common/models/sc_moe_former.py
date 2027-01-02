"""Top-level SC-MoE-Former: All-Race Pure Transformer + Dual-Level Lightweight MoE."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .action_heads import (
    ActionMasks,
    ActionSample,
    AsymmetricPrivilegedCritic,
    AutoregressiveActionDecoder,
    PolicyOutput,
)
from .blocks import BottleneckTemporalTransformer, RMSNorm, TemporalKVCache, TransformerEncoderBlock
from .config import SCMoEFormerConfig
from .embeddings import MultimodalTokenizer
from .moe import MoEMetrics, RaceConditionedExperts, StrategyMoELayer


@dataclass
class StepInput:
    """Single-step batched observation (B, ...) for online acting / KV-Cache inference."""

    scalar: torch.Tensor  # (B, scalar_dim)
    spatial: torch.Tensor  # (B, C, H, W)
    entities: torch.Tensor  # (B, N_e, entity_dim)
    entity_xy: torch.Tensor  # (B, N_e, 2) normalized [0, 1]
    entity_mask: torch.Tensor  # (B, N_e) bool
    self_race: torch.Tensor  # (B,) long in [0, 2]
    opp_race: torch.Tensor  # (B,) long in [0, 3]
    masks: ActionMasks
    privileged_state: torch.Tensor | None = None  # (B, privileged_dim)


@dataclass
class SequenceInput:
    """Sequence batched observations (B, T, ...) for parallel SL and RL Learner training."""

    scalar: torch.Tensor  # (B, T, scalar_dim)
    spatial: torch.Tensor  # (B, T, C, H, W)
    entities: torch.Tensor  # (B, T, N_e, entity_dim)
    entity_xy: torch.Tensor  # (B, T, N_e, 2)
    entity_mask: torch.Tensor  # (B, T, N_e) bool
    self_race: torch.Tensor  # (B, T) long
    opp_race: torch.Tensor  # (B, T) long
    masks: ActionMasks  # each field flattened as (B*T, ...) or shaped (B, T, ...)
    privileged_state: torch.Tensor | None = None  # (B, T, privileged_dim)


@dataclass
class ModelForwardResult:
    policy: PolicyOutput
    values: torch.Tensor  # (B,) or (B, T) FP32
    moe_metrics: MoEMetrics
    moe_aux_loss: torch.Tensor  # scalar FP32
    kv_cache: TemporalKVCache | None = None


def _flatten_masks(masks: ActionMasks, n_flat: int) -> ActionMasks:
    def _flat(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        if t.shape[0] == n_flat:
            return t
        return t.reshape(n_flat, *t.shape[2:])

    return ActionMasks(
        action_type=_flat(masks.action_type),  # type: ignore[arg-type]
        selected_units=_flat(masks.selected_units),  # type: ignore[arg-type]
        target_unit=_flat(masks.target_unit),  # type: ignore[arg-type]
        target_xy_coarse=_flat(masks.target_xy_coarse),
        use_selected_units=_flat(masks.use_selected_units),
        use_target_unit=_flat(masks.use_target_unit),
        use_target_xy=_flat(masks.use_target_xy),
    )


def _flatten_actions(actions: ActionSample | None, n_flat: int) -> ActionSample | None:
    if actions is None:
        return None
    if actions.action_type.shape[0] == n_flat:
        return actions
    return ActionSample(
        action_type=actions.action_type.reshape(n_flat),
        delay=actions.delay.reshape(n_flat),
        queued=actions.queued.reshape(n_flat),
        selected_units=actions.selected_units.reshape(n_flat, -1),
        target_unit=actions.target_unit.reshape(n_flat),
        target_xy_coarse=actions.target_xy_coarse.reshape(n_flat),
        target_xy_fine=actions.target_xy_fine.reshape(n_flat),
    )


class SCMoEFormer(nn.Module):
    """All-Race Pure-Transformer + Dual-Level Lightweight MoE for StarCraft II."""

    def __init__(self, cfg: SCMoEFormerConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # Multimodal tokenizer (ViT Spatial + Entity + Shared 2D Pos + Registers)
        self.tokenizer = MultimodalTokenizer(cfg)

        # Stage A: Shared dense Spatial-Entity Transformer Encoder (v6 uses Hybrid 4-Head 2D RoPE + 2-Head NoPE)
        rope_h = cfg.rope_2d_heads if cfg.use_hybrid_2d_rope else 0
        self.encoder_blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    cfg.d_model,
                    cfg.n_heads,
                    mlp_ratio=cfg.mlp_ratio,
                    dropout=cfg.dropout,
                    rope_2d_heads=rope_h,
                )
                for _ in range(cfg.spatial_entity_layers)
            ]
        )
        self.encoder_norm = RMSNorm(cfg.d_model)

        # Stage B: Shared Bottleneck Causal Temporal Transformer (on 4 Register tokens)
        self.temporal = BottleneckTemporalTransformer(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.temporal_layers,
            num_registers=cfg.register_tokens,
            window_steps=cfg.temporal_window,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
        )

        # Stage C: Dual-Level Lightweight MoE (L2 Strategy MoE -> L1 Deterministic Race Experts)
        self.strategy_moe = StrategyMoELayer(
            d_model=cfg.d_model,
            num_shared=cfg.moe_num_shared,
            num_routed=cfg.moe_num_routed,
            top_k=cfg.moe_top_k,
            hidden_mult=cfg.moe_expert_hidden_mult,
            dropout=cfg.dropout,
        )
        self.race_experts = RaceConditionedExperts(
            d_model=cfg.d_model,
            num_races=cfg.num_races,
            hidden_mult=cfg.race_expert_hidden_mult,
            dropout=cfg.dropout,
        )

        # Stage D: Autoregressive Action Decoder & Asymmetric Privileged Critic
        self.action_decoder = AutoregressiveActionDecoder(cfg)
        self.critic = AsymmetricPrivilegedCritic(cfg)

    def _encode_frames_with_skip(
        self,
        scalar: torch.Tensor,
        spatial: torch.Tensor,
        entities: torch.Tensor,
        entity_xy: torch.Tensor,
        entity_mask: torch.Tensor,
        self_race: torch.Tensor,
        opp_race: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Runs shared Spatial-Entity Encoder (with optional v6 2D RoPE & raw spatial patch skip)."""
        tf = self.tokenizer.tokenize_with_aux(
            scalar=scalar,
            spatial=spatial,
            entities=entities,
            entity_xy=entity_xy,
            entity_mask=entity_mask,
            self_race=self_race,
            opp_race=opp_race,
        )
        x = tf.tokens
        for blk in self.encoder_blocks:
            x = blk(x, key_padding_mask=tf.token_mask, pos_xy=tf.token_xy, pos_mask=tf.token_has_xy)
        x = self.encoder_norm(x)

        n_s = self.cfg.scalar_tokens
        n_sp = self.cfg.num_spatial_tokens
        n_e = entities.shape[1]

        spatial_emb = x[:, n_s : n_s + n_sp, :]
        entity_emb = x[:, n_s + n_sp : n_s + n_sp + n_e, :]
        register_emb = x[:, n_s + n_sp + n_e :, :]
        return spatial_emb, entity_emb, register_emb, tf.matchup_emb, tf.raw_spatial_patches

    def _encode_frames(
        self,
        scalar: torch.Tensor,
        spatial: torch.Tensor,
        entities: torch.Tensor,
        entity_xy: torch.Tensor,
        entity_mask: torch.Tensor,
        self_race: torch.Tensor,
        opp_race: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs shared Spatial-Entity Encoder on N flattened frames (legacy 4-tuple return)."""
        sp, en, reg, me, _ = self._encode_frames_with_skip(
            scalar, spatial, entities, entity_xy, entity_mask, self_race, opp_race
        )
        return sp, en, reg, me

    def _moe_aux_loss(self, metrics: MoEMetrics) -> torch.Tensor:
        return (
            self.cfg.moe_balance_loss_coef * metrics.balance_loss
            + self.cfg.moe_z_loss_coef * metrics.z_loss
        )

    def forward(
        self,
        seq: SequenceInput,
        given_actions: ActionSample | None = None,
        deterministic: bool = False,
        compute_values: bool = True,
    ) -> ModelForwardResult:
        """Standard nn.Module.forward entry point so PyTorch DDP hooks trigger properly."""
        return self.forward_sequence(
            seq,
            given_actions=given_actions,
            deterministic=deterministic,
            compute_values=compute_values,
        )

    def forward_sequence(
        self,
        seq: SequenceInput,
        given_actions: ActionSample | None = None,
        deterministic: bool = False,
        compute_values: bool = True,
    ) -> ModelForwardResult:
        """100% parallel forward over (B, T, ...) trajectories for SL and RL Learner."""
        b, t_steps = seq.scalar.shape[:2]
        n_flat = b * t_steps

        spatial_flat = seq.spatial.reshape(n_flat, *seq.spatial.shape[2:])
        entity_xy_flat = seq.entity_xy.reshape(n_flat, *seq.entity_xy.shape[2:])
        entity_mask_flat = seq.entity_mask.reshape(n_flat, -1)

        spatial_emb, entity_emb, reg_flat, matchup_flat, raw_sp_patches = self._encode_frames_with_skip(
            scalar=seq.scalar.reshape(n_flat, -1),
            spatial=spatial_flat,
            entities=seq.entities.reshape(n_flat, *seq.entities.shape[2:]),
            entity_xy=entity_xy_flat,
            entity_mask=entity_mask_flat,
            self_race=seq.self_race.reshape(n_flat),
            opp_race=seq.opp_race.reshape(n_flat),
        )

        # Bottleneck Causal Temporal Transformer over (B, T, R, D)
        reg_seq = reg_flat.view(b, t_steps, self.cfg.register_tokens, self.cfg.d_model)
        temp_seq = self.temporal.forward_sequence(reg_seq)
        temp_flat = temp_seq.reshape(n_flat, self.cfg.register_tokens, self.cfg.d_model)

        # Dual-level Lightweight MoE
        moe_ctx, moe_metrics = self.strategy_moe(temp_flat, matchup_flat)
        race_flat = seq.self_race.reshape(n_flat)
        policy_ctx = self.race_experts(moe_ctx, race_flat)

        masks_flat = _flatten_masks(seq.masks, n_flat)
        actions_flat = _flatten_actions(given_actions, n_flat)

        policy_out = self.action_decoder(
            policy_ctx=policy_ctx,
            entity_emb=entity_emb,
            spatial_emb=spatial_emb,
            masks=masks_flat,
            given_actions=actions_flat,
            deterministic=deterministic,
            raw_spatial_patches=raw_sp_patches,
            raw_spatial=spatial_flat if self.cfg.use_fine_conv_v8 else None,
            entity_xy=entity_xy_flat if self.cfg.use_entity_scatter_v8 else None,
            entity_mask=entity_mask_flat if self.cfg.use_entity_scatter_v8 else None,
        )

        if compute_values:
            priv_flat = seq.privileged_state.reshape(n_flat, -1) if seq.privileged_state is not None else None
            values = self.critic(moe_ctx, matchup_flat, privileged_state=priv_flat).view(b, t_steps)
        else:
            values = torch.zeros((b, t_steps), device=seq.scalar.device, dtype=torch.float32)

        return ModelForwardResult(
            policy=policy_out,
            values=values,
            moe_metrics=moe_metrics,
            moe_aux_loss=self._moe_aux_loss(moe_metrics),
            kv_cache=None,
        )

    def act(
        self,
        step: StepInput,
        kv_cache: TemporalKVCache | None = None,
        given_actions: ActionSample | None = None,
        deterministic: bool = False,
        temperature: float = 1.0,
        arg_temperature: float | None = None,
    ) -> ModelForwardResult:
        """Single-step online inference with sliding-window KV-Cache."""
        spatial_emb, entity_emb, reg_t, matchup_emb, raw_sp_patches = self._encode_frames_with_skip(
            scalar=step.scalar,
            spatial=step.spatial,
            entities=step.entities,
            entity_xy=step.entity_xy,
            entity_mask=step.entity_mask,
            self_race=step.self_race,
            opp_race=step.opp_race,
        )

        temp_t, next_cache = self.temporal.forward_step(reg_t, kv_cache=kv_cache)
        moe_ctx, moe_metrics = self.strategy_moe(temp_t, matchup_emb)
        policy_ctx = self.race_experts(moe_ctx, step.self_race)

        policy_out = self.action_decoder(
            policy_ctx=policy_ctx,
            entity_emb=entity_emb,
            spatial_emb=spatial_emb,
            masks=step.masks,
            given_actions=given_actions,
            deterministic=deterministic,
            raw_spatial_patches=raw_sp_patches,
            raw_spatial=step.spatial if self.cfg.use_fine_conv_v8 else None,
            entity_xy=step.entity_xy if self.cfg.use_entity_scatter_v8 else None,
            entity_mask=step.entity_mask if self.cfg.use_entity_scatter_v8 else None,
            temperature=temperature,
            arg_temperature=arg_temperature,
        )
        values = self.critic(moe_ctx, matchup_emb, privileged_state=step.privileged_state)

        return ModelForwardResult(
            policy=policy_out,
            values=values,
            moe_metrics=moe_metrics,
            moe_aux_loss=self._moe_aux_loss(moe_metrics),
            kv_cache=next_cache,
        )

    def freeze_moe_router(self, freeze: bool = True) -> None:
        self.strategy_moe.freeze_router(freeze=freeze)

    def prune_to_race(self, race_id: int) -> None:
        """Statically prune unused Race Experts for lightweight single-race AI Arena deployment."""
        self.race_experts.prune_to_race(race_id)

    def get_param_groups(
        self,
        base_lr: float,
        router_lr_scale: float = 0.1,
        weight_decay: float = 0.01,
    ) -> list[dict]:
        """AdamW param groups: separate low-LR router group + no weight decay on norms/biases/embeddings."""
        router_params, decay_params, no_decay_params = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "strategy_moe.router" in name:
                router_params.append(p)
            elif p.ndim < 2 or "norm" in name or "emb" in name or "bias" in name:
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        groups = [
            {"params": decay_params, "lr": base_lr, "weight_decay": weight_decay},
            {"params": no_decay_params, "lr": base_lr, "weight_decay": 0.0},
        ]
        if router_params:
            groups.append({"params": router_params, "lr": base_lr * router_lr_scale, "weight_decay": 0.0})
        return groups

    def count_parameters(self) -> dict[str, int]:
        """Returns total parameters and per-step active parameters (excluding inactive MoE experts)."""
        total = sum(p.numel() for p in self.parameters())
        inactive_race = 0
        if self.race_experts.pruned_race is None and len(self.race_experts.experts) > 1:
            per_race = sum(p.numel() for p in self.race_experts.experts[0].parameters())
            inactive_race = per_race * (len(self.race_experts.experts) - 1)
        per_routed = sum(p.numel() for p in self.strategy_moe.routed_experts[0].parameters())
        inactive_routed = per_routed * (self.cfg.moe_num_routed - self.cfg.moe_top_k)
        active = total - inactive_race - inactive_routed
        return {
            "total": total,
            "active_per_step": active,
            "inactive_race_experts": inactive_race,
            "inactive_routed_experts": inactive_routed,
        }
