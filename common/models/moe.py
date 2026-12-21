"""Dual-level lightweight MoE for All-Race StarCraft II RL stability.

Level 1 (RaceConditionedExperts):
  Deterministic routing by self_race in {0: Zerg, 1: Terran, 2: Protoss}.
  Zero routing jitter in RL; supports static pruning to a single race for AI Arena CPU deployment.

Level 2 (StrategyMoELayer):
  DeepSeek-MoE style step-level routing: 1 always-on Shared Expert + N Routed Experts (Top-K=2).
  Router runs strictly in FP32 with load-balancing aux loss + z-loss + warmup freeze support.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import RMSNorm, SwiGLU, _round_up_multiple


@dataclass
class MoEMetrics:
    balance_loss: torch.Tensor
    z_loss: torch.Tensor
    expert_usage: torch.Tensor  # (num_routed,) fraction of steps routed to each expert
    router_probs: torch.Tensor | None = None  # (N, num_routed) detached FP32 per-step routing probs


class RaceConditionedExperts(nn.Module):
    """L1: Deterministic Race-Conditioned FFN Experts (Zerg / Terran / Protoss)."""

    def __init__(self, d_model: int, num_races: int = 3, hidden_mult: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_races = num_races
        self.pruned_race: int | None = None
        hidden_dim = _round_up_multiple(int(d_model * hidden_mult), 64)
        self.norm = RMSNorm(d_model)
        self.experts = nn.ModuleList([SwiGLU(d_model, hidden_dim, dropout=dropout) for _ in range(num_races)])

    def prune_to_race(self, race_id: int) -> None:
        """Statically drop unused race experts for zero-overhead single-race AI Arena deployment."""
        if not (0 <= race_id < self.num_races):
            raise ValueError(f"Invalid race_id={race_id}; expected 0..{self.num_races - 1}")
        kept = self.experts[race_id]
        self.experts = nn.ModuleList([kept])
        self.pruned_race = race_id

    def forward(self, x: torch.Tensor, self_race: torch.Tensor) -> torch.Tensor:
        """x: (N, S, D), self_race: (N,) long in [0, num_races-1]."""
        h = self.norm(x)
        if self.pruned_race is not None:
            if not torch.all(self_race == self.pruned_race):
                raise ValueError(f"Model pruned to race {self.pruned_race}, received races {self_race.unique().tolist()}")
            return x + self.experts[0](h)

        # Branchless compile-friendly dispatch over the 3 race experts (no .item() graph break)
        race_oh = F.one_hot(self_race.long(), num_classes=self.num_races).to(h.dtype)
        delta = torch.zeros_like(h)
        for race_id, expert in enumerate(self.experts):
            w = race_oh[:, race_id].view(-1, 1, 1)
            delta = delta + expert(h).to(delta.dtype) * w
        return x + delta


class StrategyMoELayer(nn.Module):
    """L2: Step-level DeepSeek-MoE (Shared Expert + Top-K Routed Strategy Experts)."""

    def __init__(
        self,
        d_model: int,
        num_shared: int = 1,
        num_routed: int = 8,
        top_k: int = 2,
        hidden_mult: float = 1.5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_shared = num_shared
        self.num_routed = num_routed
        self.top_k = top_k

        hidden_dim = _round_up_multiple(int(d_model * hidden_mult), 64)
        self.norm = RMSNorm(d_model)

        # Step-level gate input: [mean(x), matchup_emb] -> num_routed logits (FP32)
        self.router = nn.Linear(d_model * 2, num_routed, bias=False)

        self.shared_experts = nn.ModuleList([SwiGLU(d_model, hidden_dim, dropout=dropout) for _ in range(num_shared)])
        self.routed_experts = nn.ModuleList([SwiGLU(d_model, hidden_dim, dropout=dropout) for _ in range(num_routed)])

    def freeze_router(self, freeze: bool = True) -> None:
        """Freeze/unfreeze router weights (used during RL warmup to prevent early routing jitter)."""
        for p in self.router.parameters():
            p.requires_grad = not freeze

    def forward(self, x: torch.Tensor, matchup_emb: torch.Tensor) -> tuple[torch.Tensor, MoEMetrics]:
        """x: (N, S, D), matchup_emb: (N, D) -> returns (out: (N, S, D), MoEMetrics)."""
        h = self.norm(x)
        n_batch = h.shape[0]

        # Step-level routing computed strictly in FP32 even inside H100 BF16 autocast
        dev_type = h.device.type if h.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            step_repr = torch.cat([h.mean(dim=1), matchup_emb], dim=-1).float()
            router_logits = F.linear(step_repr, self.router.weight.float())  # (N, E) in FP32
            router_probs = F.softmax(router_logits, dim=-1)  # (N, E)

        topk_probs, topk_idx = torch.topk(router_probs, k=self.top_k, dim=-1)  # (N, K)
        # Renormalize top-k weights so sum(w) == 1 per step
        topk_weights = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-8)

        # Load-balancing loss (Switch Transformer / DeepSeek formulation) in FP32
        one_hot = F.one_hot(topk_idx, num_classes=self.num_routed).float()  # (N, K, E)
        expert_usage = one_hot.sum(dim=1).mean(dim=0) / float(self.top_k)  # (E,) sums to 1
        mean_prob = router_probs.mean(dim=0)  # (E,) sums to 1
        balance_loss = self.num_routed * torch.sum(expert_usage * mean_prob)

        # Router Z-loss prevents logit drift under RL updates
        z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean()

        # 1. Always-on Shared Expert(s)
        shared_out = torch.zeros_like(h)
        for expert in self.shared_experts:
            shared_out = shared_out + expert(h)
        if self.num_shared > 1:
            shared_out = shared_out / float(self.num_shared)

        # 2. Sparse Top-K Routed Experts (dispatched per expert so only active steps run)
        routed_out = torch.zeros_like(h)
        for e_id in range(self.num_routed):
            # Find (batch_idx, slot_k) routed to expert e_id
            match = topk_idx == e_id  # (N, K)
            if not match.any():
                continue
            b_idx, k_idx = match.nonzero(as_tuple=True)
            weights = topk_weights[b_idx, k_idx].to(h.dtype).view(-1, 1, 1)
            expert_y = self.routed_experts[e_id](h[b_idx]).to(routed_out.dtype)
            routed_out.index_add_(0, b_idx, expert_y * weights)

        out = x + shared_out + routed_out
        metrics = MoEMetrics(
            balance_loss=balance_loss,
            z_loss=z_loss,
            expert_usage=expert_usage.detach(),
            router_probs=router_probs.detach(),
        )
        return out, metrics
