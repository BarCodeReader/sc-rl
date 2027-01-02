"""Autoregressive Transformer Action Decoder (FP32 heads) and Asymmetric Privileged Critic."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import RMSNorm, SwiGLU, _round_up_multiple
from .config import SCMoEFormerConfig

MASK_NEG_INF = -1e9


@dataclass
class ActionMasks:
    """Legal action masks for All-Race Raw StarCraft II actions (bool, True = legal)."""

    action_type: torch.Tensor  # (N, num_action_types)
    selected_units: torch.Tensor  # (N, N_e) valid selectable own units
    target_unit: torch.Tensor  # (N, N_e) valid targetable units
    target_xy_coarse: torch.Tensor | None = None  # (N, coarse*coarse) optional
    # Flags indicating whether chosen action_type uses each argument (bool (N,))
    use_selected_units: torch.Tensor | None = None
    use_target_unit: torch.Tensor | None = None
    use_target_xy: torch.Tensor | None = None


@dataclass
class ActionSample:
    """Structured 6-step factorized StarCraft II Raw action."""

    action_type: torch.Tensor  # (N,) long
    delay: torch.Tensor  # (N,) long
    queued: torch.Tensor  # (N,) long
    selected_units: torch.Tensor  # (N, K_max) long, values in [0, N_e] where N_e == EOF
    target_unit: torch.Tensor  # (N,) long in [0, N_e-1]
    target_xy_coarse: torch.Tensor  # (N,) long in [0, coarse^2 - 1]
    target_xy_fine: torch.Tensor  # (N,) long in [0, fine^2 - 1]

    def to_xy(self, coarse_grid: int, fine_grid: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode (coarse, fine) indices into exact (x, y) in [0, spatial_size-1]^2."""
        cy = self.target_xy_coarse // coarse_grid
        cx = self.target_xy_coarse % coarse_grid
        fy = self.target_xy_fine // fine_grid
        fx = self.target_xy_fine % fine_grid
        return cx * fine_grid + fx, cy * fine_grid + fy


@dataclass
class PolicyOutput:
    actions: ActionSample
    total_log_prob: torch.Tensor  # (N,) FP32
    head_log_probs: dict[str, torch.Tensor]  # each (N,) FP32
    entropy: torch.Tensor  # (N,) FP32
    masked_prob_mass: torch.Tensor | None = None  # (N,) FP32 pre-mask illegal action probability mass
    action_logit_z_loss: torch.Tensor | None = None  # scalar FP32 masked-legal logsumexp^2 z-loss (v8)


def _ensure_given_legal(mask: torch.Tensor | None, given: torch.Tensor | None) -> torch.Tensor | None:
    """During teacher-forcing (SL), guarantees observed replay indices are unmasked to avoid -1e9 loss."""
    if mask is None or given is None:
        return mask
    idx = given.long().clamp(0, mask.shape[-1] - 1).unsqueeze(-1)
    return mask.scatter(-1, idx, True)


def _masked_categorical(
    logits: torch.Tensor,
    mask: torch.Tensor | None,
    temperature: float = 1.0,
) -> torch.distributions.Categorical:
    """Builds a numerically safe FP32 Categorical distribution with legal-action masking."""
    logits_f = logits.float()
    if temperature != 1.0:
        logits_f = logits_f / max(1e-4, float(temperature))
    if mask is not None:
        # Guard against all-False edge masks by enabling index 0 as safe no-op fallback
        any_valid = mask.any(dim=-1, keepdim=True)
        safe_mask = torch.where(any_valid, mask, torch.zeros_like(mask))
        if not bool(any_valid.all()):
            safe_mask = safe_mask.clone()
            safe_mask[~any_valid.squeeze(-1), 0] = True
        logits_f = logits_f.masked_fill(~safe_mask, MASK_NEG_INF)
    return torch.distributions.Categorical(logits=logits_f)


class CrossAttnDecoderBlock(nn.Module):
    """Lightweight Transformer Decoder block: query cross-attends to context + SwiGLU."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        hidden_dim = _round_up_multiple(int(d_model * mlp_ratio), 64)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden_dim)

    def forward(self, q_in: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """q_in: (N, Q, D), context: (N, C, D) -> (N, Q, D)."""
        n, q_len, d = q_in.shape
        c_len = context.shape[1]
        q = self.q_proj(self.norm_q(q_in)).view(n, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(self.norm_kv(context)).chunk(2, dim=-1)
        k = k.view(n, c_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(n, c_len, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(n, q_len, d)
        q_in = q_in + self.out_proj(out)
        q_in = q_in + self.ffn(self.norm2(q_in))
        return q_in


class AutoregressiveActionDecoder(nn.Module):
    """Pure-Transformer 6-step autoregressive action head (FP32 logits & masking).

    Factorized joint policy:
      action_type -> delay -> queued -> selected_units (Pointer Loop + EOF)
      -> target_unit (Pointer) -> target_xy (16x16 Coarse + 4x4 Fine pure-linear head)
    """

    def __init__(self, cfg: SCMoEFormerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.scale = d**-0.5

        self.decoder_blocks = nn.ModuleList(
            [CrossAttnDecoderBlock(d, cfg.n_heads) for _ in range(cfg.action_decoder_layers)]
        )
        self.step_norm = RMSNorm(d)

        # Autoregressive conditioning embeddings
        self.action_type_emb = nn.Embedding(cfg.num_action_types, d)
        self.delay_emb = nn.Embedding(cfg.num_delays, d)
        self.queued_emb = nn.Embedding(cfg.num_queued, d)

        # Scalar heads (evaluated in FP32)
        self.action_type_head = nn.Linear(d, cfg.num_action_types)
        if float(getattr(cfg, "action_prior_bias_init", 0.0)) != 0.0:
            # RetinaNet rare-class prior: NO-OP stays at 0.0; unseen 4.10-only slots stay pinned at bias (e.g. -6.0)
            with torch.no_grad():
                self.action_type_head.bias.fill_(float(cfg.action_prior_bias_init))
                self.action_type_head.bias[0] = 0.0
        self.delay_head = nn.Linear(d, cfg.num_delays)
        self.queued_head = nn.Linear(d, cfg.num_queued)

        # Pointer projections for SelectedUnits (with learnable EOF token) & TargetUnit
        self.sel_query_proj = nn.Linear(d, d, bias=False)
        self.sel_key_proj = nn.Linear(d, d, bias=False)
        self.sel_eof_key = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.sel_step_update = nn.GRUCell(d, d)  # Lightweight state accumulator over K_max<=16 pointer steps
        self.use_sel_state_v7 = bool(cfg.use_sel_state_v7)
        if self.use_sel_state_v7:
            self.sel_hidden_proj = nn.Linear(d, d, bias=False)
        else:
            self.sel_hidden_proj = None

        self.tgt_query_proj = nn.Linear(d, d, bias=False)
        self.tgt_key_proj = nn.Linear(d, d, bias=False)
        self.use_target_unit_null = bool(cfg.use_target_unit_null)
        if self.use_target_unit_null:
            # Explicit learnable <NO_UNIT / USE_POINT> key at index N_e (eliminates TARGET_POINT_OR_UNIT hijack!)
            self.tgt_null_key = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        else:
            self.tgt_null_key = None

        # Two-level spatial head: Coarse (g x g) + Fine (p x p) with optional v6 Skip / v7 10x10 / v8 20x20 Dilated Conv
        self.xy_coarse_query = nn.Linear(d, d, bias=False)
        self.xy_coarse_key = nn.Linear(d, d, bias=False)
        self.use_fine_skip = bool(cfg.use_fine_skip)
        self.use_fine_conv_v7 = bool(cfg.use_fine_conv_v7)
        self.use_fine_conv_v8 = bool(getattr(cfg, "use_fine_conv_v8", False))
        self.use_entity_scatter_v8 = bool(getattr(cfg, "use_entity_scatter_v8", False)) and self.use_fine_conv_v8
        self.scatter_dim = 16 if self.use_entity_scatter_v8 else 0
        self.entity_scatter_proj = (
            nn.Linear(d, self.scatter_dim, bias=False) if self.use_entity_scatter_v8 else None
        )
        if self.use_fine_skip:
            fine_h = 128
            self.xy_fine_ctx_proj = nn.Linear(d * 2, fine_h)
            if self.use_fine_conv_v8:
                # v8 On-Demand Single-Patch (p+12 x p+12 = 20x20) 3-Stage Zero-Hole Dilated Conv -> p x p (8x8):
                #   Conv3x3(d=1, pad=0): 20->18 | DW3x3(d=2, pad=0)+PW1x1: 18->14 | DW3x3(d=3, pad=0)+PW1x1: 14->8
                #   Exact dense receptive field = 13x13 px (radius 6px ~= 7.1-9.4 tiles, covers 6-tile 5x5 townhall buffer!)
                fine_in_ch = cfg.spatial_channels + self.scatter_dim
                self.xy_fine_conv = nn.Sequential(
                    nn.Conv2d(fine_in_ch, fine_h, kernel_size=3, dilation=1, padding=0, bias=False),
                    nn.SiLU(),
                    nn.Conv2d(fine_h, fine_h, kernel_size=3, dilation=2, padding=0, groups=fine_h, bias=False),
                    nn.Conv2d(fine_h, fine_h, kernel_size=1, bias=False),
                    nn.SiLU(),
                    nn.Conv2d(fine_h, fine_h, kernel_size=3, dilation=3, padding=0, groups=fine_h, bias=False),
                    nn.Conv2d(fine_h, fine_h, kernel_size=1, bias=True),
                )
                self.register_buffer(
                    "_fine_win_offsets",
                    torch.arange(cfg.vit_patch_size + 12, dtype=torch.long),
                    persistent=False,
                )
                self.xy_fine_pix_proj = None
            elif self.use_fine_conv_v7:
                # 10x10 padded patch -> 3x3 valid conv (8x8) -> 3x3 depthwise + 1x1 pointwise (5x5 pixel = ~6x6 tile RF!)
                self.xy_fine_conv = nn.Sequential(
                    nn.Conv2d(cfg.spatial_channels, fine_h, kernel_size=3, padding=0, bias=False),
                    nn.SiLU(),
                    nn.Conv2d(fine_h, fine_h, kernel_size=3, padding=1, groups=fine_h, bias=False),
                    nn.Conv2d(fine_h, fine_h, kernel_size=1, bias=True),
                )
                self.xy_fine_pix_proj = None
            else:
                self.xy_fine_conv = None
                self.xy_fine_pix_proj = nn.Linear(cfg.spatial_channels, fine_h)
            self.xy_fine_cell_pos = nn.Parameter(torch.randn(1, cfg.num_fine_cells, fine_h) * 0.02)
            self.xy_fine_scorer = nn.Sequential(
                RMSNorm(fine_h),
                nn.SiLU(),
                nn.Linear(fine_h, fine_h),
                nn.SiLU(),
                nn.Linear(fine_h, 1),
            )
            self.xy_fine_head = None
        else:
            self.xy_fine_conv = None
            self.xy_fine_head = nn.Sequential(
                nn.Linear(d * 2, d),
                nn.SiLU(),
                nn.Linear(d, cfg.num_fine_cells),
            )

    def _extract_v8_fine_window(
        self,
        raw_spatial: torch.Tensor,
        a_coarse: torch.Tensor,
        entity_emb: torch.Tensor,
        entity_xy: torch.Tensor | None,
        entity_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Crops ONLY the single chosen (p+12)x(p+12) spatial window + localized Entity-to-Spatial Scatter (~29 MB VRAM)."""
        n_batch, _, h_sp, w_sp = raw_spatial.shape
        p = self.cfg.vit_patch_size
        g = self.cfg.coarse_grid_size
        pad = 6
        win = p + 2 * pad
        device = raw_spatial.device

        sp_pad = F.pad(raw_spatial, (pad, pad, pad, pad), mode="constant", value=0.0)
        # In padded coords, original pixel (cy_g*p, cx_g*p) sits at (cy_g*p + pad, cx_g*p + pad);
        # subtracting `pad` for the left/top halo gives top-left index (cy_g*p, cx_g*p) directly!
        cy = (a_coarse // g) * p  # (N,)
        cx = (a_coarse % g) * p   # (N,)
        offsets = self._fine_win_offsets.to(device)  # (win,)
        ry = cy[:, None] + offsets[None, :]  # (N, win)
        rx = cx[:, None] + offsets[None, :]  # (N, win)
        b_idx = torch.arange(n_batch, device=device)[:, None, None]
        sp_crop = sp_pad.permute(0, 2, 3, 1)[b_idx, ry[:, :, None], rx[:, None, :]].permute(0, 3, 1, 2).contiguous()

        if self.use_entity_scatter_v8 and self.entity_scatter_proj is not None:
            if entity_xy is not None and entity_mask is not None:
                ex = (entity_xy[..., 0].float().clamp(0.0, 0.9999) * float(w_sp)).long()
                ey = (entity_xy[..., 1].float().clamp(0.0, 0.9999) * float(h_sp)).long()
                ly = ey + pad - cy[:, None]
                lx = ex + pad - cx[:, None]
                in_win = entity_mask.bool() & (ly >= 0) & (ly < win) & (lx >= 0) & (lx < win)
                e_feat = self.entity_scatter_proj(entity_emb) * in_win.unsqueeze(-1).to(entity_emb.dtype)
                flat_idx = (
                    (ly.clamp(0, win - 1) * win + lx.clamp(0, win - 1))
                    .unsqueeze(-1)
                    .expand(-1, -1, self.scatter_dim)
                )
                canvas = torch.zeros((n_batch, win * win, self.scatter_dim), dtype=e_feat.dtype, device=device)
                canvas.scatter_add_(1, flat_idx, e_feat)
                ent_crop = canvas.view(n_batch, win, win, self.scatter_dim).permute(0, 3, 1, 2)
            else:
                ent_crop = torch.zeros((n_batch, self.scatter_dim, win, win), dtype=entity_emb.dtype, device=device)
            return torch.cat([sp_crop.to(ent_crop.dtype), ent_crop], dim=1)
        return sp_crop

    def _decode_state(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = query.unsqueeze(1)
        for blk in self.decoder_blocks:
            q = blk(q, context)
        return self.step_norm(q.squeeze(1))

    def forward(
        self,
        policy_ctx: torch.Tensor,
        entity_emb: torch.Tensor,
        spatial_emb: torch.Tensor,
        masks: ActionMasks,
        given_actions: ActionSample | None = None,
        deterministic: bool = False,
        raw_spatial_patches: torch.Tensor | None = None,
        raw_spatial: torch.Tensor | None = None,
        entity_xy: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
        temperature: float = 1.0,
        arg_temperature: float | None = None,
    ) -> PolicyOutput:
        """Sample actions or evaluate log_prob/entropy for given_actions (Teacher-Forcing)."""
        n_batch = policy_ctx.shape[0]
        n_ent = entity_emb.shape[1]
        device = policy_ctx.device
        temp_act = 1.0 if given_actions is not None else float(temperature)
        temp_arg = 1.0 if given_actions is not None else float(temperature if arg_temperature is None else arg_temperature)

        # Seed autoregressive state from mean pooled policy_ctx
        ar_state = policy_ctx.mean(dim=1)  # (N, D)

        # 1. Action Type
        h_type = self._decode_state(ar_state, policy_ctx)
        type_logits = self.action_type_head(h_type)
        type_mask = _ensure_given_legal(
            masks.action_type, given_actions.action_type if given_actions is not None else None
        )
        action_logit_z_loss: torch.Tensor | None = None
        if float(getattr(self.cfg, "action_logit_z_loss_coef", 0.0)) > 0.0:
            logits_z = type_logits.float()
            if type_mask is not None:
                any_v = type_mask.any(dim=-1, keepdim=True)
                safe_z = torch.where(any_v, type_mask, torch.zeros_like(type_mask))
                if not bool(any_v.all()):
                    safe_z = safe_z.clone()
                    safe_z[~any_v.squeeze(-1), 0] = True
                logits_z = logits_z.masked_fill(~safe_z, MASK_NEG_INF)
            action_logit_z_loss = torch.logsumexp(logits_z, dim=-1).pow(2).mean()
        masked_prob_mass: torch.Tensor | None = None
        if type_mask is not None and given_actions is None:
            with torch.no_grad():
                raw_probs = F.softmax(type_logits.float(), dim=-1)
                masked_prob_mass = (raw_probs * (~type_mask.bool()).float()).sum(dim=-1)
        dist_type = _masked_categorical(type_logits, type_mask, temperature=temp_act)
        if given_actions is not None:
            a_type = given_actions.action_type
        elif deterministic:
            a_type = dist_type.probs.argmax(dim=-1)
        else:
            a_type = dist_type.sample()
        lp_type = dist_type.log_prob(a_type)
        ent_type = dist_type.entropy()

        # 2. Delay
        ar_state = ar_state + self.action_type_emb(a_type)
        h_delay = self._decode_state(ar_state, policy_ctx)
        dist_delay = _masked_categorical(self.delay_head(h_delay), None)
        if given_actions is not None:
            a_delay = given_actions.delay
        elif deterministic:
            a_delay = dist_delay.probs.argmax(dim=-1)
        else:
            a_delay = dist_delay.sample()
        lp_delay = dist_delay.log_prob(a_delay)
        ent_delay = dist_delay.entropy()

        # 3. Queued
        ar_state = ar_state + self.delay_emb(a_delay)
        h_queued = self._decode_state(ar_state, policy_ctx)
        dist_queued = _masked_categorical(self.queued_head(h_queued), None)
        if given_actions is not None:
            a_queued = given_actions.queued
        elif deterministic:
            a_queued = dist_queued.probs.argmax(dim=-1)
        else:
            a_queued = dist_queued.sample()
        lp_queued = dist_queued.log_prob(a_queued)
        ent_queued = dist_queued.entropy()

        ar_state = ar_state + self.queued_emb(a_queued)

        # 4. Selected Units (Autoregressive Pointer Loop up to K_max with EOF index == n_ent)
        eof_idx = n_ent
        sel_keys = torch.cat(
            [self.sel_key_proj(entity_emb), self.sel_eof_key.expand(n_batch, -1, -1)],
            dim=1,
        ).float()  # (N, N_e + 1, D)
        eof_emb = self.sel_eof_key.expand(n_batch, 1, -1).squeeze(1)

        # Active mask tracks which batch items haven't emitted EOF yet
        # Automatically gate argument heads off on NO-OP frames (a_type == 0) so SL, RL sampling,
        # V-trace importance ratios, and KL-to-SL never include untrained dummy NO-OP arguments!
        is_cmd = a_type != 0
        active = is_cmd.clone()
        if masks.use_selected_units is not None:
            active = active & masks.use_selected_units.bool()

        avail_units = masks.selected_units.bool().clone()  # (N, N_e)
        sel_hidden = self._decode_state(ar_state, policy_ctx).float()
        selected_list: list[torch.Tensor] = []
        lp_sel = torch.zeros(n_batch, dtype=torch.float32, device=device)
        ent_sel = torch.zeros(n_batch, dtype=torch.float32, device=device)
        sel_summary = torch.zeros_like(ar_state)
        n_picked = torch.zeros((n_batch, 1), dtype=torch.float32, device=device)

        for k in range(self.cfg.selected_units_max_k):
            q_k = self.sel_query_proj(sel_hidden.to(ar_state.dtype)).float()  # (N, D)
            logits_k = torch.einsum("nd,nmd->nm", q_k, sel_keys) * self.scale  # (N, N_e + 1)

            # EOF is always legal after k >= 1, or at k == 0 if no selectable units exist
            eof_ok = torch.ones((n_batch, 1), dtype=torch.bool, device=device)
            if k == 0:
                eof_ok = ~avail_units.any(dim=-1, keepdim=True)
                if given_actions is not None:
                    eof_ok = eof_ok | (given_actions.selected_units[:, 0:1] == eof_idx)
            step_mask = torch.cat([avail_units, eof_ok], dim=1)
            if given_actions is not None:
                step_mask = _ensure_given_legal(step_mask, given_actions.selected_units[:, k])
            dist_k = _masked_categorical(logits_k, step_mask, temperature=temp_arg)

            if given_actions is not None:
                pick = given_actions.selected_units[:, k]
            elif deterministic:
                pick = dist_k.probs.argmax(dim=-1)
            else:
                pick = dist_k.sample()
            pick = torch.where(active, pick, torch.full_like(pick, eof_idx))
            selected_list.append(pick)

            active_f = active.float()
            lp_sel = lp_sel + dist_k.log_prob(pick) * active_f
            ent_sel = ent_sel + dist_k.entropy() * active_f

            is_eof = pick == eof_idx
            picked_clamped = pick.clamp(max=n_ent - 1)
            picked_emb = entity_emb[torch.arange(n_batch, device=device), picked_clamped]
            picked_emb = torch.where(is_eof.unsqueeze(-1), eof_emb.to(picked_emb.dtype), picked_emb)

            valid_pick = active & ~is_eof
            sel_summary = sel_summary + picked_emb * valid_pick.unsqueeze(-1).to(picked_emb.dtype)
            n_picked = n_picked + valid_pick.float().unsqueeze(-1)
            next_sel_hidden = self.sel_step_update(picked_emb.float(), sel_hidden)
            # Freeze sel_hidden once an item has emitted <EOF> so teacher-forcing (runs all K_max steps)
            # and online acting (early-breaks when all batch items finish) match bit-for-bit!
            sel_hidden = torch.where(active.unsqueeze(-1), next_sel_hidden, sel_hidden)

            # Prevent selecting the same unit twice; in v6 monotonic mode also enforce strictly ascending order
            # (idx > picked) to eliminate K! permutation entropy over unordered unit sets!
            if valid_pick.any():
                if self.cfg.monotonic_selected_units:
                    ent_arange = torch.arange(n_ent, device=device).unsqueeze(0)
                    avail_units = avail_units & (~valid_pick.unsqueeze(1) | (ent_arange > picked_clamped.unsqueeze(1)))
                else:
                    b_ids = valid_pick.nonzero(as_tuple=False).squeeze(-1)
                    avail_units[b_ids, picked_clamped[b_ids]] = False

            active = active & ~is_eof
            if not active.any():
                # Safe for BOTH teacher-forcing & online acting: k=0 already touched all pointer weights,
                # and remaining steps have active_f==0 so breaking early is bit-for-bit exact (5x faster at K=64!)
                for _ in range(k + 1, self.cfg.selected_units_max_k):
                    selected_list.append(torch.full((n_batch,), eof_idx, dtype=torch.long, device=device))
                break

        a_selected = torch.stack(selected_list, dim=1)  # (N, K_max)
        if self.use_sel_state_v7 and self.sel_hidden_proj is not None:
            # v7: exact mean over actual picked count (fixes 16x single-worker dilution!) + fuse GRU final state
            sel_mean = sel_summary / n_picked.clamp(min=1.0).to(sel_summary.dtype)
            ar_state = ar_state + sel_mean + self.sel_hidden_proj(sel_hidden.to(ar_state.dtype))
        else:
            ar_state = ar_state + sel_summary / float(max(1, self.cfg.selected_units_max_k))

        # 5. Target Unit (Pointer Attention over Entity Embeddings + optional v7 <NO_UNIT / USE_POINT> token at N_e)
        h_tgt = self._decode_state(ar_state, policy_ctx)
        q_tgt = self.tgt_query_proj(h_tgt).float()
        if self.use_target_unit_null and self.tgt_null_key is not None:
            k_tgt = torch.cat(
                [self.tgt_key_proj(entity_emb), self.tgt_null_key.expand(n_batch, -1, -1)],
                dim=1,
            ).float()  # (N, N_e + 1, D)
            tgt_given: torch.Tensor | None = None
            if given_actions is not None:
                if masks.use_target_unit is not None:
                    # On non-unit commands (e.g. AttackMove / Build), explicitly supervise <NO_UNIT> (index n_ent)!
                    tgt_given = torch.where(
                        masks.use_target_unit.bool(),
                        given_actions.target_unit,
                        torch.full_like(given_actions.target_unit, n_ent),
                    )
                else:
                    tgt_given = given_actions.target_unit
            null_col = torch.ones((n_batch, 1), dtype=torch.bool, device=device)
            base_tgt_mask = (
                torch.cat([masks.target_unit.bool(), null_col], dim=1)
                if masks.target_unit is not None
                else None
            )
            tgt_mask = _ensure_given_legal(base_tgt_mask, tgt_given)
            dist_tgt = _masked_categorical(
                torch.einsum("nd,nmd->nm", q_tgt, k_tgt) * self.scale, tgt_mask, temperature=temp_arg
            )
            if tgt_given is not None:
                a_tgt = tgt_given
            elif deterministic:
                a_tgt = dist_tgt.probs.argmax(dim=-1)
            else:
                a_tgt = dist_tgt.sample()
            # Supervise target_unit (entity vs <NO_UNIT>) across ALL non-NO-OP commands!
            use_tgt_m = is_cmd
        else:
            k_tgt = self.tgt_key_proj(entity_emb).float()
            logits_tgt = torch.einsum("nd,nmd->nm", q_tgt, k_tgt) * self.scale
            tgt_mask = _ensure_given_legal(
                masks.target_unit, given_actions.target_unit if given_actions is not None else None
            )
            dist_tgt = _masked_categorical(logits_tgt, tgt_mask, temperature=temp_arg)
            if given_actions is not None:
                a_tgt = given_actions.target_unit
            elif deterministic:
                a_tgt = dist_tgt.probs.argmax(dim=-1)
            else:
                a_tgt = dist_tgt.sample()
            use_tgt_m = is_cmd & masks.use_target_unit.bool() if masks.use_target_unit is not None else is_cmd
        use_tgt_f = use_tgt_m.float()
        lp_tgt = dist_tgt.log_prob(a_tgt) * use_tgt_f
        ent_tgt = dist_tgt.entropy() * use_tgt_f

        # 6. Target XY (Two-Level Coarse 16x16 + Fine 8x8 with v6 Skip or v7 10x10 Local Conv)
        h_xy = self._decode_state(ar_state, policy_ctx)
        q_xy = self.xy_coarse_query(h_xy).float()
        k_xy = self.xy_coarse_key(spatial_emb).float()
        logits_coarse = torch.einsum("nd,nmd->nm", q_xy, k_xy) * self.scale  # (N, g*g)
        xy_mask = _ensure_given_legal(
            masks.target_xy_coarse, given_actions.target_xy_coarse if given_actions is not None else None
        )
        dist_coarse = _masked_categorical(logits_coarse, xy_mask, temperature=temp_arg)
        if given_actions is not None:
            a_coarse = given_actions.target_xy_coarse
        elif deterministic:
            a_coarse = dist_coarse.probs.argmax(dim=-1)
        else:
            a_coarse = dist_coarse.sample()

        chosen_patch = spatial_emb[torch.arange(n_batch, device=device), a_coarse]  # (N, D)
        if self.use_fine_skip and self.use_fine_conv_v8 and self.xy_fine_conv is not None and raw_spatial is not None:
            # v8 On-Demand 20x20 local window + Localized Entity-to-Spatial Scatter -> 3-stage dilated conv -> 8x8
            raw_patch = self._extract_v8_fine_window(raw_spatial, a_coarse, entity_emb, entity_xy, entity_mask)
            g_ctx = self.xy_fine_ctx_proj(torch.cat([h_xy, chosen_patch], dim=-1)).unsqueeze(1)  # (N, 1, F)
            conv_out = self.xy_fine_conv(raw_patch.to(g_ctx.dtype))
            l_ctx = conv_out.flatten(2).transpose(1, 2) + self.xy_fine_cell_pos.to(g_ctx.dtype)
            logits_fine = self.xy_fine_scorer(g_ctx + l_ctx).squeeze(-1)  # (N, p*p)
        elif self.use_fine_skip and raw_spatial_patches is not None:
            # Local High-Freq Skip Connection: fuse each exact pixel (buildable/footprint/power/geyser/height)
            # inside the chosen patch with the Transformer's global tactical intent!
            raw_patch = raw_spatial_patches[torch.arange(n_batch, device=device), a_coarse]  # (N, C, p+2, p+2) or (N, C, p, p)
            g_ctx = self.xy_fine_ctx_proj(torch.cat([h_xy, chosen_patch], dim=-1)).unsqueeze(1)  # (N, 1, F)
            if self.use_fine_conv_v7 and self.xy_fine_conv is not None:
                # 10x10 border-aware local conv -> (N, F, p, p) -> (N, p*p, F)
                conv_out = self.xy_fine_conv(raw_patch.to(g_ctx.dtype))
                l_ctx = conv_out.flatten(2).transpose(1, 2) + self.xy_fine_cell_pos.to(g_ctx.dtype)
            else:
                assert self.xy_fine_pix_proj is not None
                pix_feat = raw_patch.flatten(2).transpose(1, 2)  # (N, p*p, C)
                l_ctx = self.xy_fine_pix_proj(pix_feat.to(g_ctx.dtype)) + self.xy_fine_cell_pos.to(g_ctx.dtype)
            logits_fine = self.xy_fine_scorer(g_ctx + l_ctx).squeeze(-1)  # (N, p*p)
        else:
            logits_fine = self.xy_fine_head(torch.cat([h_xy, chosen_patch], dim=-1))  # (N, p*p)
        dist_fine = _masked_categorical(logits_fine, None, temperature=temp_arg)
        if given_actions is not None:
            a_fine = given_actions.target_xy_fine
        elif deterministic:
            a_fine = dist_fine.probs.argmax(dim=-1)
        else:
            a_fine = dist_fine.sample()

        use_xy_m = is_cmd & masks.use_target_xy.bool() if masks.use_target_xy is not None else is_cmd
        use_xy_f = use_xy_m.float()
        lp_xy = (dist_coarse.log_prob(a_coarse) + dist_fine.log_prob(a_fine)) * use_xy_f
        ent_xy = (dist_coarse.entropy() + dist_fine.entropy()) * use_xy_f

        head_log_probs = {
            "action_type": lp_type,
            "delay": lp_delay,
            "queued": lp_queued,
            "selected_units": lp_sel,
            "target_unit": lp_tgt,
            "target_xy": lp_xy,
        }
        total_log_prob = lp_type + lp_delay + lp_queued + lp_sel + lp_tgt + lp_xy
        total_entropy = ent_type + ent_delay + ent_queued + ent_sel + ent_tgt + ent_xy

        return PolicyOutput(
            actions=ActionSample(
                action_type=a_type,
                delay=a_delay,
                queued=a_queued,
                selected_units=a_selected,
                target_unit=a_tgt,
                target_xy_coarse=a_coarse,
                target_xy_fine=a_fine,
            ),
            total_log_prob=total_log_prob,
            head_log_probs=head_log_probs,
            entropy=total_entropy,
            masked_prob_mass=masked_prob_mass,
            action_logit_z_loss=action_logit_z_loss,
        )


class AsymmetricPrivilegedCritic(nn.Module):
    """Value head supporting optional fog-free privileged global state during RL training."""

    def __init__(self, cfg: SCMoEFormerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.priv_proj = nn.Sequential(
            nn.Linear(cfg.privileged_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        in_dim = d * 3  # temporal_summary + matchup_emb + privileged_emb (zeros when absent)
        self.head = nn.Sequential(
            RMSNorm(in_dim),
            nn.Linear(in_dim, d),
            nn.SiLU(),
            nn.Linear(d, 1),
        )

    def forward(
        self,
        policy_ctx: torch.Tensor,
        matchup_emb: torch.Tensor,
        privileged_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns FP32 value estimates of shape (N,)."""
        summary = policy_ctx.mean(dim=1)
        if privileged_state is not None and self.cfg.asymmetric_critic:
            priv_emb = self.priv_proj(privileged_state.to(summary.dtype))
        else:
            priv_emb = torch.zeros_like(summary)
        feat = torch.cat([summary, matchup_emb, priv_emb], dim=-1)
        # Value head evaluated strictly in FP32 even inside H100 BF16 autocast
        dev_type = feat.device.type if feat.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x = feat.float()
            for layer in self.head:
                if isinstance(layer, nn.Linear):
                    x = F.linear(x, layer.weight.float(), layer.bias.float() if layer.bias is not None else None)
                else:
                    x = layer(x)
            return x.squeeze(-1)
