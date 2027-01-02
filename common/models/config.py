"""Configuration dataclasses for SC-MoE-Former (Base and Tiny presets)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class SCMoEFormerConfig:
    # Input observation dimensions
    scalar_dim: int = 128
    privileged_dim: int = 128
    spatial_channels: int = 24
    spatial_size: int = 64
    vit_patch_size: int = 4  # 64/4 = 16 -> 16x16 = 256 spatial tokens
    entity_dim: int = 64
    entity_max_count: int = 256

    # Races (0=Zerg, 1=Terran, 2=Protoss; opponent can also be 3=Unknown)
    num_races: int = 3
    num_opp_races: int = 4

    # Transformer backbone
    d_model: int = 384
    n_heads: int = 6
    mlp_ratio: float = 2.67
    dropout: float = 0.0
    scalar_tokens: int = 4
    register_tokens: int = 4
    spatial_entity_layers: int = 6
    temporal_layers: int = 4
    temporal_window: int = 64
    action_decoder_layers: int = 2

    # Dual-level lightweight MoE
    race_expert_hidden_mult: float = 2.0
    moe_num_shared: int = 1
    moe_num_routed: int = 8
    moe_top_k: int = 2
    moe_expert_hidden_mult: float = 1.5
    moe_balance_loss_coef: float = 0.01
    moe_z_loss_coef: float = 0.001

    # AlphaStar / DI-star compatible Raw action space (564 legacy | 640 v6 collision-free)
    num_action_types: int = 564
    num_delays: int = 128
    num_queued: int = 2
    selected_units_max_k: int = 16

    # v6 Spatial Vision 2.0 + Collision-Free Vocab + Hybrid 2D RoPE + Monotonic Pointer flags
    # All default to False so v1-v5 configs & checkpoints remain 100% backward compatible!
    unit_vocab_size: int = 320
    use_v6_vocab: bool = False
    use_v6_spatial: bool = False
    use_fine_skip: bool = False
    use_hybrid_2d_rope: bool = False
    rope_2d_heads: int = 4
    abs_pos_dropout: float = 0.0
    monotonic_selected_units: bool = False

    # v7 Pure End-to-End Sim2Real & Action-Decoder Upgrades (all default False for v1-v6 compat)
    use_v7_vocab: bool = False           # Cross-version ability unification (3.16.1 <-> 4.10, e.g. ChronoBoost 261<->3755)
    use_target_unit_null: bool = False   # Explicit learnable <NO_UNIT / USE_POINT> token (index N_e) kills mineral hijack!
    use_sel_state_v7: bool = False       # sel_summary / n_picked.clamp(min=1) + fuse GRU sel_hidden into ar_state
    use_fine_conv_v7: bool = False       # 10x10 padded neighborhood + 3x3 depthwise-separable conv on Fine Head

    # v8 Pure End-to-End Spatial Vision 3.0 + 13x13 Fine RF + Localized Entity Scatter + Border-Only Pos + Logit Z-Loss
    use_v8_spatial: bool = False         # 24ch compact bit-packed spatial (16 binary + 8 uint8 = 160 KB/frame)
    use_fine_conv_v8: bool = False       # On-demand 20x20 single-patch 3-stage dilated conv (d=1,2,3 -> 13x13 dense RF, r=6px)
    use_entity_scatter_v8: bool = False  # Localized 20x20 Entity-to-Spatial Scatter (D -> 16ch, ~13 MB VRAM)
    border_only_pos_v8: bool = False     # Symmetric border distance [min(x,1-x), min(y,1-y)] only (zero absolute xy memorization)
    action_prior_bias_init: float = 0.0  # RetinaNet rare-class prior on action_type_head.bias[1:] (e.g. -6.0; bias[0]=0.0)
    action_logit_z_loss_coef: float = 0.0  # Masked-legal logsumexp^2 z-loss anchoring legal logits ~0 (e.g. 1e-4)

    # Critic
    asymmetric_critic: bool = True

    def __post_init__(self) -> None:
        if self.spatial_size % self.vit_patch_size != 0:
            raise ValueError(
                f"spatial_size ({self.spatial_size}) must be divisible by vit_patch_size ({self.vit_patch_size})"
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.moe_top_k > self.moe_num_routed:
            raise ValueError(f"moe_top_k ({self.moe_top_k}) cannot exceed moe_num_routed ({self.moe_num_routed})")
        if self.use_hybrid_2d_rope:
            head_dim = self.d_model // self.n_heads
            if head_dim % 4 != 0:
                raise ValueError(f"2D RoPE requires head_dim ({head_dim}) divisible by 4")
            if not (0 <= self.rope_2d_heads <= self.n_heads):
                raise ValueError(f"rope_2d_heads ({self.rope_2d_heads}) must be in [0, {self.n_heads}]")

    @property
    def coarse_grid_size(self) -> int:
        return self.spatial_size // self.vit_patch_size

    @property
    def num_spatial_tokens(self) -> int:
        g = self.coarse_grid_size
        return g * g

    @property
    def fine_grid_size(self) -> int:
        return self.vit_patch_size

    @property
    def num_fine_cells(self) -> int:
        return self.fine_grid_size * self.fine_grid_size

    @classmethod
    def base(cls) -> "SCMoEFormerConfig":
        """H100 training model (~35.5M total / ~23.7M active per step)."""
        return cls()

    @classmethod
    def v6_base(cls) -> "SCMoEFormerConfig":
        """v6 Spatial-128 + Collision-Free Vocab + Hybrid 2D RoPE + Monotonic Pointer + Fine Skip."""
        return cls(
            spatial_channels=16,
            spatial_size=128,
            vit_patch_size=8,        # 128/8 = 16 -> 16x16 = 256 coarse tokens, 8x8 = 64 fine cells!
            num_action_types=640,    # Collision-free 640-action partition
            unit_vocab_size=320,
            use_v6_vocab=True,
            use_v6_spatial=True,
            use_fine_skip=True,
            use_hybrid_2d_rope=True,
            rope_2d_heads=4,         # 4 heads 2D RoPE + 2 heads NoPE
            abs_pos_dropout=0.15,
            monotonic_selected_units=True,
        )

    @classmethod
    def v7_base(cls) -> "SCMoEFormerConfig":
        """v7 Full Pure End-to-End Upgrade: v6 + <NO_UNIT> Target Token + SelState + 10x10 Fine Conv + v7 Vocab."""
        cfg = cls.v6_base()
        cfg.use_v7_vocab = True
        cfg.use_target_unit_null = True
        cfg.use_sel_state_v7 = True
        cfg.use_fine_conv_v7 = True
        return cfg

    @classmethod
    def v8_base(cls) -> "SCMoEFormerConfig":
        """v8 Pure End-to-End Spatial Vision 3.0 + 20x20 Dilated Fine Conv (13x13 RF) + Localized Scatter + K=64/E=384."""
        cfg = cls.v7_base()
        cfg.spatial_channels = 24
        cfg.entity_max_count = 384
        cfg.selected_units_max_k = 64
        cfg.use_v8_spatial = True
        cfg.use_fine_conv_v7 = False
        cfg.use_fine_conv_v8 = True
        cfg.use_entity_scatter_v8 = True
        cfg.border_only_pos_v8 = True
        cfg.abs_pos_dropout = 0.25
        cfg.action_prior_bias_init = -6.0
        cfg.action_logit_z_loss_coef = 1e-4
        return cfg

    @classmethod
    def tiny(cls) -> "SCMoEFormerConfig":
        """Distilled AI Arena CPU model (~15M total / ~8M single-race pruned / ~5.5M active)."""
        return cls(
            vit_patch_size=8,  # 8x8 = 64 spatial tokens
            entity_max_count=192,
            d_model=192,
            n_heads=4,
            spatial_entity_layers=4,
            temporal_layers=2,
            temporal_window=32,
            action_decoder_layers=1,
            moe_num_shared=1,
            moe_num_routed=4,
            moe_top_k=2,
            selected_units_max_k=16,
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SCMoEFormerConfig":
        """Reconstructs SCMoEFormerConfig safely from checkpoint `ckpt['config']` dict (forward/backward compat)."""
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in d.items() if k in valid}
        cfg = cls(**filtered)
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SCMoEFormerConfig":
        import yaml

        data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        m = data.get("model", {})
        moe = m.get("moe", {})
        arch = m.get("arch", "sc_moe_former_base")
        if "v8" in arch:
            cfg = cls.v8_base()
        elif "v7" in arch:
            cfg = cls.v7_base()
        elif "v6" in arch:
            cfg = cls.v6_base()
        elif "tiny" in arch:
            cfg = cls.tiny()
        else:
            cfg = cls.base()
        mapping = {
            "d_model": m.get("d_model"),
            "n_heads": m.get("n_heads"),
            "dropout": m.get("dropout"),
            "scalar_tokens": m.get("scalar_tokens"),
            "register_tokens": m.get("register_tokens"),
            "spatial_channels": m.get("spatial_channels"),
            "spatial_size": m.get("spatial_size"),
            "vit_patch_size": m.get("vit_patch_size"),
            "entity_max_count": m.get("entity_max_count"),
            "spatial_entity_layers": m.get("spatial_entity_layers"),
            "temporal_layers": m.get("temporal_layers"),
            "temporal_window": m.get("temporal_window"),
            "action_decoder_layers": m.get("action_decoder_layers"),
            "num_action_types": m.get("num_action_types"),
            "selected_units_max_k": m.get("selected_units_max_k"),
            "unit_vocab_size": m.get("unit_vocab_size"),
            "use_v6_vocab": m.get("use_v6_vocab"),
            "use_v6_spatial": m.get("use_v6_spatial"),
            "use_fine_skip": m.get("use_fine_skip"),
            "use_hybrid_2d_rope": m.get("use_hybrid_2d_rope"),
            "rope_2d_heads": m.get("rope_2d_heads"),
            "abs_pos_dropout": m.get("abs_pos_dropout"),
            "monotonic_selected_units": m.get("monotonic_selected_units"),
            "use_v7_vocab": m.get("use_v7_vocab"),
            "use_target_unit_null": m.get("use_target_unit_null"),
            "use_sel_state_v7": m.get("use_sel_state_v7"),
            "use_fine_conv_v7": m.get("use_fine_conv_v7"),
            "use_v8_spatial": m.get("use_v8_spatial"),
            "use_fine_conv_v8": m.get("use_fine_conv_v8"),
            "use_entity_scatter_v8": m.get("use_entity_scatter_v8"),
            "border_only_pos_v8": m.get("border_only_pos_v8"),
            "action_prior_bias_init": m.get("action_prior_bias_init"),
            "action_logit_z_loss_coef": m.get("action_logit_z_loss_coef"),
            "asymmetric_critic": m.get("asymmetric_critic"),
            "moe_num_shared": moe.get("shared_experts"),
            "moe_num_routed": moe.get("routed_experts"),
            "moe_top_k": moe.get("top_k"),
            "moe_balance_loss_coef": moe.get("balance_loss_coef"),
            "moe_z_loss_coef": moe.get("z_loss_coef"),
        }
        for key, val in mapping.items():
            if val is not None:
                setattr(cfg, key, val)
        cfg.__post_init__()
        return cfg
