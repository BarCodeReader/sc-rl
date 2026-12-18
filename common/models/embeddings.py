"""Unified multimodal tokenization with shared 2D continuous coordinate embeddings."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .config import SCMoEFormerConfig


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

        # Entity token projection
        self.entity_proj = nn.Sequential(
            nn.Linear(cfg.entity_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Shared 2D continuous coordinate encoder for ViT patches & entities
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
        """Tokenize a batch of single frames (N = B or B*T).

        Args:
            scalar: (N, scalar_dim)
            spatial: (N, C, H, W)
            entities: (N, N_e, entity_dim)
            entity_xy: (N, N_e, 2) normalized in [0, 1]
            entity_mask: (N, N_e) bool, True = valid entity, False = padding
            self_race: (N,) long in [0, 2]
            opp_race: (N,) long in [0, 3]

        Returns:
            tokens: (N, L_total, D) where L_total = N_s + N_p + N_e + N_r
            token_mask: (N, L_total) bool, True = valid token
            matchup_emb: (N, D)
        """
        n_batch = scalar.shape[0]
        d = self.cfg.d_model
        p = self.cfg.vit_patch_size
        g = self.cfg.coarse_grid_size

        matchup_emb = self.get_matchup_embedding(self_race, opp_race)  # (N, D)

        # 1. Scalar tokens
        s_in = torch.cat([scalar, matchup_emb], dim=-1)
        s_tok = self.scalar_proj(s_in).view(n_batch, self.cfg.scalar_tokens, d)
        s_tok = s_tok + self.modality_emb.weight[0]

        # 2. ViT Spatial patch tokens: (N, C, g*p, g*p) -> (N, g*g, C*p*p) -> (N, g*g, D)
        c = spatial.shape[1]
        patches = spatial.view(n_batch, c, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(n_batch, g * g, c * p * p)
        sp_tok = self.spatial_patch_proj(patches)
        sp_pos = self.pos_2d(self.patch_xy.to(sp_tok.dtype)).unsqueeze(0)
        sp_tok = sp_tok + sp_pos + self.modality_emb.weight[1]

        # 3. Entity tokens with identical 2D coordinate embedding
        e_tok = self.entity_proj(entities) + self.pos_2d(entity_xy.to(sp_tok.dtype)) + self.modality_emb.weight[2]
        e_tok = e_tok * entity_mask.unsqueeze(-1).to(e_tok.dtype)

        # 4. Register tokens
        r_tok = self.register_tokens.expand(n_batch, -1, -1) + self.modality_emb.weight[3]

        tokens = torch.cat([s_tok, sp_tok, e_tok, r_tok], dim=1)

        ones_s = torch.ones((n_batch, self.cfg.scalar_tokens), dtype=torch.bool, device=tokens.device)
        ones_sp = torch.ones((n_batch, g * g), dtype=torch.bool, device=tokens.device)
        ones_r = torch.ones((n_batch, self.cfg.register_tokens), dtype=torch.bool, device=tokens.device)
        token_mask = torch.cat([ones_s, ones_sp, entity_mask.bool(), ones_r], dim=1)

        return tokens, token_mask, matchup_emb
