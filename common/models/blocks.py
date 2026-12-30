"""Modern Pre-LN Transformer blocks (RMSNorm + SwiGLU + SDPA) and KV-Cache temporal core."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square LayerNorm computed in FP32 for BF16 training stability."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        norm = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * norm).to(orig_dtype) * self.weight


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


def _round_up_multiple(val: int, mult: int = 64) -> int:
    return ((val + mult - 1) // mult) * mult


def _apply_2d_rope(
    x: torch.Tensor,
    pos_xy: torch.Tensor,
    pos_mask: torch.Tensor | None,
    freqs: torch.Tensor,
) -> torch.Tensor:
    """Applies continuous 2D Rotary Positional Embedding to (N, H_rope, L, D_h).

    Splits D_h into X-half (D_h/2) and Y-half (D_h/2). Tokens with `pos_mask == False`
    (scalar/register tokens) receive angle=0 (exact identity) so they act as unrotated global anchors.
    """
    orig_dtype = x.dtype
    xf = x.float()
    xy = pos_xy.float()  # (N, L, 2)
    if pos_mask is not None:
        xy = xy * pos_mask.unsqueeze(-1).float()

    ax = xy[..., 0:1] * freqs  # (N, L, D_h/4)
    ay = xy[..., 1:2] * freqs  # (N, L, D_h/4)
    angles = torch.cat([ax, ay], dim=-1).unsqueeze(1)  # (N, 1, L, D_h/2)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    x_even = xf[..., 0::2]
    x_odd = xf[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    out = torch.stack([out_even, out_odd], dim=-1).flatten(-2)
    return out.to(orig_dtype)


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer block with PyTorch SDPA (FlashAttention on H100) and optional Hybrid 2D RoPE + NoPE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 2.67,
        dropout: float = 0.0,
        rope_2d_heads: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.rope_2d_heads = int(rope_2d_heads)

        if self.rope_2d_heads > 0:
            n_pairs = self.head_dim // 4
            # Log-spaced frequencies spanning whole-map (1x) to sub-patch (64x) relative offsets
            freqs = (2.0 ** torch.linspace(0.0, 6.0, n_pairs)) * math.pi
            self.register_buffer("rope_freqs", freqs, persistent=False)

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        hidden_dim = _round_up_multiple(int(d_model * mlp_ratio), 64)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        pos_xy: torch.Tensor | None = None,
        pos_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: (N, L, D); key_padding_mask: (N, L) bool where True = valid token."""
        n, seq_len, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(n, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(n, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(n, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if self.rope_2d_heads > 0 and pos_xy is not None:
            rh = self.rope_2d_heads
            q_rope = _apply_2d_rope(q[:, :rh], pos_xy, pos_mask, self.rope_freqs)
            k_rope = _apply_2d_rope(k[:, :rh], pos_xy, pos_mask, self.rope_freqs)
            if rh < self.n_heads:
                q = torch.cat([q_rope, q[:, rh:]], dim=1)
                k = torch.cat([k_rope, k[:, rh:]], dim=1)
            else:
                q, k = q_rope, k_rope

        attn_bias = None
        if key_padding_mask is not None:
            # Additive float bias (0.0 allowed, -1e9 masked) is safe across CUDA H100, MPS, and CPU.
            mask_val = -1e4 if q.dtype == torch.float16 else -1e9
            attn_bias = torch.zeros(
                (n, 1, 1, seq_len), dtype=q.dtype, device=q.device
            ).masked_fill(~key_padding_mask[:, None, None, :], mask_val)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(n, seq_len, d)
        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


@dataclass
class TemporalKVCache:
    """Sliding-window KV cache for BottleneckCausalTemporalTransformer."""

    keys: list[torch.Tensor]  # each: (B, H, L_cached, head_dim)
    values: list[torch.Tensor]  # each: (B, H, L_cached, head_dim)
    step_count: int = 0
    valid_mask: torch.Tensor | None = None  # optional (B, L_cached) bool; False = cleared after episode reset

    def detach_(self) -> "TemporalKVCache":
        self.keys = [k.detach() for k in self.keys]
        self.values = [v.detach() for v in self.values]
        if self.valid_mask is not None:
            self.valid_mask = self.valid_mask.detach()
        return self

    def reset_envs_(self, done_indices: list[int]) -> "TemporalKVCache":
        """Clears cached K/V slots AND masks them out of attention for environments that finished an episode."""
        if not done_indices or not self.keys:
            return self
        dev = self.keys[0].device
        b, _, l_cached, _ = self.keys[0].shape
        idx = torch.tensor(done_indices, dtype=torch.long, device=dev)
        for i in range(len(self.keys)):
            k = self.keys[i].clone()
            v = self.values[i].clone()
            k.index_fill_(0, idx, 0.0)
            v.index_fill_(0, idx, 0.0)
            self.keys[i] = k
            self.values[i] = v
        if self.valid_mask is None:
            vm = torch.ones((b, l_cached), dtype=torch.bool, device=dev)
        else:
            vm = self.valid_mask.clone()
        vm.index_fill_(0, idx, False)
        self.valid_mask = vm
        return self


class CausalTemporalBlock(nn.Module):
    """Step-causal Transformer block supporting both parallel sequence and KV-Cache stepping."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 2.67, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        hidden_dim = _round_up_multiple(int(d_model * mlp_ratio), 64)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden_dim, dropout=dropout)

    def forward_sequence(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """x: (B, T*R, D), attn_mask: (1, 1, T*R, T*R) bool where True = allowed."""
        b, seq_len, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        mask_val = -1e4 if q.dtype == torch.float16 else -1e9
        attn_bias = torch.zeros(attn_mask.shape, dtype=q.dtype, device=q.device).masked_fill(~attn_mask, mask_val)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, seq_len, d)
        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x

    def forward_step(
        self,
        x_step: torch.Tensor,
        past_k: torch.Tensor | None,
        past_v: torch.Tensor | None,
        max_kv_tokens: int,
        kv_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x_step: (B, R, D). Appends to sliding KV-Cache and attends to all valid cached tokens."""
        b, r, d = x_step.shape
        h = self.norm1(x_step)
        q, k_new, v_new = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, r, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = k_new.view(b, r, self.n_heads, self.head_dim).transpose(1, 2)
        v_new = v_new.view(b, r, self.n_heads, self.head_dim).transpose(1, 2)

        if past_k is not None and past_v is not None:
            k_all = torch.cat([past_k, k_new], dim=2)
            v_all = torch.cat([past_v, v_new], dim=2)
        else:
            k_all, v_all = k_new, v_new

        if k_all.shape[2] > max_kv_tokens:
            k_all = k_all[:, :, -max_kv_tokens:, :]
            v_all = v_all[:, :, -max_kv_tokens:, :]

        # All R registers in the current step attend to each other and all valid past steps in window.
        if kv_valid_mask is not None:
            mask_val = -1e4 if q.dtype == torch.float16 else -1e9
            attn_bias = torch.zeros(
                (b, 1, 1, k_all.shape[2]), dtype=q.dtype, device=q.device
            ).masked_fill(~kv_valid_mask[:, None, None, :], mask_val)
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_bias, is_causal=False)
        else:
            attn_out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, r, d)
        x_step = x_step + self.out_proj(attn_out)
        x_step = x_step + self.ffn(self.norm2(x_step))
        return x_step, k_all, v_all


class BottleneckTemporalTransformer(nn.Module):
    """4L Causal Transformer operating ONLY on the R=4 per-frame Register tokens.

    Provides exact parity between parallel sequence training (B, T, R, D) and
    incremental sliding-window KV-Cache online stepping (B, R, D).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        num_registers: int,
        window_steps: int,
        mlp_ratio: float = 2.67,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_registers = num_registers
        self.window_steps = window_steps
        self.blocks = nn.ModuleList(
            [CausalTemporalBlock(d_model, n_heads, mlp_ratio=mlp_ratio, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)

    def _build_step_causal_window_mask(self, t_steps: int, device: torch.device) -> torch.Tensor:
        """Step-level causal + sliding window mask of shape (1, 1, T*R, T*R)."""
        r = self.num_registers
        step_ids = torch.arange(t_steps, device=device).repeat_interleave(r)  # (T*R,)
        q_step = step_ids.unsqueeze(1)
        k_step = step_ids.unsqueeze(0)
        allowed = (k_step <= q_step) & ((q_step - k_step) < self.window_steps)
        return allowed.unsqueeze(0).unsqueeze(0)

    def forward_sequence(self, registers: torch.Tensor) -> torch.Tensor:
        """registers: (B, T, R, D) -> returns (B, T, R, D)."""
        b, t_steps, r, d = registers.shape
        x = registers.reshape(b, t_steps * r, d)
        mask = self._build_step_causal_window_mask(t_steps, registers.device)
        for blk in self.blocks:
            x = blk.forward_sequence(x, mask)
        x = self.final_norm(x)
        return x.view(b, t_steps, r, d)

    def forward_step(
        self,
        register_t: torch.Tensor,
        kv_cache: TemporalKVCache | None = None,
    ) -> tuple[torch.Tensor, TemporalKVCache]:
        """register_t: (B, R, D) -> returns (ctx_t: (B, R, D), next_kv_cache)."""
        max_kv = self.window_steps * self.num_registers
        b, r = register_t.shape[0], register_t.shape[1]
        kv_valid: torch.Tensor | None = None
        if kv_cache is not None and kv_cache.valid_mask is not None:
            cur_valid = torch.ones((b, r), dtype=torch.bool, device=register_t.device)
            kv_valid = torch.cat([kv_cache.valid_mask, cur_valid], dim=1)
            if kv_valid.shape[1] > max_kv:
                kv_valid = kv_valid[:, -max_kv:]
            if bool(kv_valid.all()):
                kv_valid = None

        x = register_t
        new_keys: list[torch.Tensor] = []
        new_vals: list[torch.Tensor] = []

        for idx, blk in enumerate(self.blocks):
            pk = kv_cache.keys[idx] if kv_cache is not None else None
            pv = kv_cache.values[idx] if kv_cache is not None else None
            x, k_all, v_all = blk.forward_step(x, pk, pv, max_kv_tokens=max_kv, kv_valid_mask=kv_valid)
            new_keys.append(k_all)
            new_vals.append(v_all)

        x = self.final_norm(x)
        next_step = (kv_cache.step_count + 1) if kv_cache is not None else 1
        return x, TemporalKVCache(keys=new_keys, values=new_vals, step_count=next_step, valid_mask=kv_valid)
