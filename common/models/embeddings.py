"""Unified multimodal tokenization with shared 2D continuous coordinate embeddings."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SCMoEFormerConfig


@dataclass
class TokenizedFrame:
    tokens: torch.Tensor
    token_mask: torch.Tensor
    matchup_emb: torch.Tensor
    token_xy: torch.Tensor | None = None
    token_has_xy: torch.Tensor | None = None
    raw_spatial_patches: torch.Tensor | None = None  # (N, g*g, C, p, p) for v6 Fine Skip


class LowFreqGlobalBorderEncoder(nn.Module):
    """Low-frequency global/border coordinate encoder for v6/v7/v8 Hybrid 2D RoPE.

    - Legacy v6/v7 (`border_only=False`): 4-dim [x, y, min(x,1-x), min(y,1-y)].
    - v8 (`border_only=True`): 2-dim symmetric border distance [min(x,1-x), min(y,1-y)] ONLY,
      preventing absolute 3.16.1 coordinate memorization and forcing 2D RoPE + ch10 generalization!
    """

    def __init__(self, d_model: int, border_only: bool = False) -> None:
        super().__init__()
        self.border_only = bool(border_only)
        in_dim = 2 if self.border_only else 4
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
        )

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        orig_dtype = xy.dtype
        xy_f = xy.float()
        bx = torch.minimum(xy_f[..., 0:1], 1.0 - xy_f[..., 0:1])
        by = torch.minimum(xy_f[..., 1:2], 1.0 - xy_f[..., 1:2])
        if self.border_only:
            feat = torch.cat([bx, by], dim=-1).to(orig_dtype)
        else:
            feat = torch.cat([xy_f, bx, by], dim=-1).to(orig_dtype)
        return self.proj(feat)


class Fourier2DPosEncoder(nn.Module):
    """Maps normalized continuous 2D coordinates in [0, 1]^2 to d_model.

    Shared identically by ViT spatial patch centers and raw Entity (x, y) coordinates
    so units and terrain/creep/fog align natively in Self-Attention without Scatter ops.
    """

    def __init__(self, d_model: int, num_bands: int = 16) -> None:
        super().__init__()
        freqs = 2.0 ** torch.linspace(0.0, 6.0, num_bands) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        in_dim = 2 + 4 * num_bands  # raw (x, y) + sin/cos for x and y
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        """xy: (..., 2) normalized in [0, 1]. Returns (..., d_model)."""
        # Compute trig features in fp32 for precision, then cast back.
        orig_dtype = xy.dtype
        xy_f = xy.float()
        angles = xy_f.unsqueeze(-1) * self.freqs  # (..., 2, num_bands)
        sin_feat = torch.sin(angles).flatten(-2)
        cos_feat = torch.cos(angles).flatten(-2)
        feat = torch.cat([xy_f, sin_feat, cos_feat], dim=-1).to(orig_dtype)
        return self.proj(feat)


class MultimodalTokenizer(nn.Module):
    """Tokenizes scalar/matchup state, 64x64 spatial map (ViT), entities, and registers."""

    def __init__(self, cfg: SCMoEFormerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        p = cfg.vit_patch_size
        g = cfg.coarse_grid_size

        # Race & matchup embeddings
        self.self_race_emb = nn.Embedding(cfg.num_races, d // 2)
        self.opp_race_emb = nn.Embedding(cfg.num_opp_races, d // 2)
        self.matchup_proj = nn.Linear(d, d)

        # Scalar stream -> cfg.scalar_tokens tokens
        self.scalar_proj = nn.Sequential(
            nn.Linear(cfg.scalar_dim + d, d * 2),
            nn.SiLU(),
            nn.Linear(d * 2, cfg.scalar_tokens * d),
        )

        # Pure-Transformer ViT spatial patchifier (linear patch projection, no Conv2d)
        patch_dim = cfg.spatial_channels * p * p
        self.spatial_patch_proj = nn.Linear(patch_dim, d)

        # Entity token projection (v6 adds collision-free unit_vocab_emb!)
        self.use_v6_vocab = bool(cfg.use_v6_vocab)
        if self.use_v6_vocab:
            self.unit_vocab_emb = nn.Embedding(cfg.unit_vocab_size, 64)
            ent_in_dim = cfg.entity_dim + 64
        else:
            self.unit_vocab_emb = None
            ent_in_dim = cfg.entity_dim

        self.entity_proj = nn.Sequential(
            nn.Linear(ent_in_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Shared 2D coordinate encoder: v6 uses low-freq global/border coords + 2D RoPE; v5 uses 16-band Fourier
        self.use_hybrid_2d_rope = bool(cfg.use_hybrid_2d_rope)
        self.abs_pos_dropout = float(cfg.abs_pos_dropout)
        if self.use_hybrid_2d_rope:
            self.pos_2d = LowFreqGlobalBorderEncoder(
                d_model=d,
                border_only=bool(getattr(cfg, "border_only_pos_v8", False)),
            )
        else:
            self.pos_2d = Fourier2DPosEncoder(d_model=d, num_bands=16)

        # Precompute normalized centers of coarse (g x g) patches in [0, 1]^2
        coords = (torch.arange(g, dtype=torch.float32) + 0.5) / float(g)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        patch_xy = torch.stack([xx, yy], dim=-1).reshape(g * g, 2)
        self.register_buffer("patch_xy", patch_xy, persistent=False)

        # Modality type embeddings (0=scalar, 1=spatial, 2=entity, 3=register)
        self.modality_emb = nn.Embedding(4, d)

        # Learnable per-frame Register / Summary tokens
        self.register_tokens = nn.Parameter(torch.randn(1, cfg.register_tokens, d) * 0.02)

    def get_matchup_embedding(self, self_race: torch.Tensor, opp_race: torch.Tensor) -> torch.Tensor:
        r_self = self.self_race_emb(self_race.long())
        r_opp = self.opp_race_emb(opp_race.long())
        return self.matchup_proj(torch.cat([r_self, r_opp], dim=-1))

    def tokenize_with_aux(
        self,
        scalar: torch.Tensor,
        spatial: torch.Tensor,
        entities: torch.Tensor,
        entity_xy: torch.Tensor,
        entity_mask: torch.Tensor,
        self_race: torch.Tensor,
        opp_race: torch.Tensor,
    ) -> TokenizedFrame:
        """Tokenizes frames and also returns 2D RoPE coords and raw spatial patches for v6 Fine Skip."""
        n_batch = scalar.shape[0]
        d = self.cfg.d_model
        p = self.cfg.vit_patch_size
        g = self.cfg.coarse_grid_size
        n_e = entities.shape[1]

        matchup_emb = self.get_matchup_embedding(self_race, opp_race)  # (N, D)

        # 1. Scalar tokens
        s_in = torch.cat([scalar, matchup_emb], dim=-1)
        s_tok = self.scalar_proj(s_in).view(n_batch, self.cfg.scalar_tokens, d)
        s_tok = s_tok + self.modality_emb.weight[0]

        # 2. ViT Spatial patch tokens: (N, C, g*p, g*p) -> (N, g*g, C, p, p) -> (N, g*g, D)
        c = spatial.shape[1]
        raw_patches_5d = spatial.view(n_batch, c, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(n_batch, g * g, c, p, p)
        patches = raw_patches_5d.reshape(n_batch, g * g, c * p * p)
        if getattr(self.cfg, "use_fine_conv_v8", False):
            # v8 crops ONLY the single chosen a_coarse 20x20 window on-demand in ActionDecoder (saves 7.5 GB VRAM!)
            fine_raw_patches = None
        elif self.cfg.use_fine_skip and self.cfg.use_fine_conv_v7:
            # v7 Border-Aware 10x10 neighborhood (p+2 x p+2) around each p x p coarse patch for 3x3 Fine Conv
            sp_pad = F.pad(spatial, (1, 1, 1, 1), mode="constant", value=0.0)
            fine_raw_patches = (
                sp_pad.unfold(2, p + 2, p)
                .unfold(3, p + 2, p)
                .permute(0, 2, 3, 1, 4, 5)
                .reshape(n_batch, g * g, c, p + 2, p + 2)
            )
        else:
            fine_raw_patches = raw_patches_5d if self.cfg.use_fine_skip else None
        sp_tok = self.spatial_patch_proj(patches)
        sp_pos = self.pos_2d(self.patch_xy.to(sp_tok.dtype)).unsqueeze(0)

        # 3. Entity tokens (v6 concatenates collision-free unit_type embedding & zeroes raw ID scalar)
        if self.use_v6_vocab and self.unit_vocab_emb is not None:
            uid = entities[..., 22].long().clamp(0, self.cfg.unit_vocab_size - 1)
            ent_clean = entities.clone()
            ent_clean[..., 22] = 0.0
            u_emb = self.unit_vocab_emb(uid).to(ent_clean.dtype)
            ent_in = torch.cat([ent_clean, u_emb], dim=-1)
        else:
            ent_in = entities

        e_pos = self.pos_2d(entity_xy.to(sp_tok.dtype))
        if self.use_hybrid_2d_rope and self.training and self.abs_pos_dropout > 0.0:
            # Drop low-freq global coords on a fraction of batches so 2D RoPE carries relative geometry
            keep = (torch.rand((n_batch, 1, 1), device=sp_tok.device) >= self.abs_pos_dropout).to(sp_tok.dtype)
            sp_pos = sp_pos * keep
            e_pos = e_pos * keep

        sp_tok = sp_tok + sp_pos + self.modality_emb.weight[1]
        e_tok = self.entity_proj(ent_in) + e_pos + self.modality_emb.weight[2]
        e_tok = e_tok * entity_mask.unsqueeze(-1).to(e_tok.dtype)

        # 4. Register tokens
        r_tok = self.register_tokens.expand(n_batch, -1, -1) + self.modality_emb.weight[3]

        tokens = torch.cat([s_tok, sp_tok, e_tok, r_tok], dim=1)

        ones_s = torch.ones((n_batch, self.cfg.scalar_tokens), dtype=torch.bool, device=tokens.device)
        ones_sp = torch.ones((n_batch, g * g), dtype=torch.bool, device=tokens.device)
        ones_r = torch.ones((n_batch, self.cfg.register_tokens), dtype=torch.bool, device=tokens.device)
        token_mask = torch.cat([ones_s, ones_sp, entity_mask.bool(), ones_r], dim=1)

        token_xy = None
        token_has_xy = None
        if self.use_hybrid_2d_rope:
            z_s = torch.zeros((n_batch, self.cfg.scalar_tokens, 2), dtype=entity_xy.dtype, device=tokens.device)
            z_r = torch.zeros((n_batch, self.cfg.register_tokens, 2), dtype=entity_xy.dtype, device=tokens.device)
            p_xy = self.patch_xy.to(entity_xy.dtype).unsqueeze(0).expand(n_batch, -1, -1)
            token_xy = torch.cat([z_s, p_xy, entity_xy, z_r], dim=1)
            f_s = torch.zeros((n_batch, self.cfg.scalar_tokens), dtype=torch.bool, device=tokens.device)
            f_r = torch.zeros((n_batch, self.cfg.register_tokens), dtype=torch.bool, device=tokens.device)
            token_has_xy = torch.cat([f_s, ones_sp, entity_mask.bool(), f_r], dim=1)

        return TokenizedFrame(
            tokens=tokens,
            token_mask=token_mask,
            matchup_emb=matchup_emb,
            token_xy=token_xy,
            token_has_xy=token_has_xy,
            raw_spatial_patches=fine_raw_patches,
        )

    def forward(
        self,
        scalar: torch.Tensor,
        spatial: torch.Tensor,
        entities: torch.Tensor,
        entity_xy: torch.Tensor,
        entity_mask: torch.Tensor,
        self_race: torch.Tensor,
        opp_race: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Legacy 3-tuple forward signature preserved for backward compatibility."""
        tf = self.tokenize_with_aux(scalar, spatial, entities, entity_xy, entity_mask, self_race, opp_race)
        return tf.tokens, tf.token_mask, tf.matchup_emb
