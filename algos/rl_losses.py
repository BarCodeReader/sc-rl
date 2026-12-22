"""FP32 RL losses (V-trace, UPGO, TD-lambda, KL-to-SL) and All-Race PFSP League matchmaker."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch


def compute_vtrace(
    behavior_log_probs: torch.Tensor,
    target_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_value: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.997,
    clip_rho_threshold: float = 1.0,
    clip_pg_rho_threshold: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact IMPALA V-trace targets and advantages in FP32.

    All inputs have shape (B, T) except bootstrap_value (B,).
    """
    b_lp = behavior_log_probs.float()
    t_lp = target_log_probs.float()
    rew = rewards.float()
    vals = values.float()
    boot = bootstrap_value.float()
    discounts = (1.0 - dones.float()) * gamma

    with torch.no_grad():
        log_rhos = (t_lp - b_lp).clamp(min=-20.0, max=20.0)
        rhos = torch.exp(log_rhos)
        clipped_rhos = rhos.clamp(max=clip_rho_threshold)
        cs = rhos.clamp(max=1.0)

        t_steps = rew.shape[1]
        values_t_plus_1 = torch.cat([vals[:, 1:], boot.unsqueeze(1)], dim=1)
        deltas = clipped_rhos * (rew + discounts * values_t_plus_1 - vals)

        vs_minus_v = torch.zeros_like(vals)
        acc = torch.zeros_like(boot)
        for t in reversed(range(t_steps)):
            acc = deltas[:, t] + discounts[:, t] * cs[:, t] * acc
            vs_minus_v[:, t] = acc
        vs = vs_minus_v + vals

        vs_t_plus_1 = torch.cat([vs[:, 1:], boot.unsqueeze(1)], dim=1)
        clipped_pg_rhos = rhos.clamp(max=clip_pg_rho_threshold)
        pg_advantages = clipped_pg_rhos * (rew + discounts * vs_t_plus_1 - vals)

    return vs.detach(), pg_advantages.detach()


def compute_upgo_advantages(
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_value: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.997,
) -> torch.Tensor:
    """AlphaStar UPGO (Upgoing Policy Update) advantages in FP32.

    Bootstraps only from better-than-expected trajectories:
      G_t = r_t + gamma * G_{t+1}   if Q_{t+1} >= V_{t+1}
          = r_t + gamma * V_{t+1}   otherwise
    """
    rew = rewards.float()
    vals = values.float()
    boot = bootstrap_value.float()
    discounts = (1.0 - dones.float()) * gamma
    t_steps = rew.shape[1]

    with torch.no_grad():
        returns = torch.zeros_like(vals)
        next_ret = boot
        next_val = boot
        for t in reversed(range(t_steps)):
            # Follow trajectory return whenever it beats critic expectation; else bootstrap V_{t+1}
            target_next = torch.where(next_ret >= next_val, next_ret, next_val)
            ret_t = rew[:, t] + discounts[:, t] * target_next
            returns[:, t] = ret_t
            next_ret = ret_t
            next_val = vals[:, t]
        advantages = returns - vals
    return advantages.detach()


def compute_td_lambda(
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_value: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.997,
    lam: float = 0.95,
) -> torch.Tensor:
    """TD(lambda) value targets in FP32 for Asymmetric Privileged Critic."""
    rew = rewards.float()
    vals = values.float()
    boot = bootstrap_value.float()
    discounts = (1.0 - dones.float()) * gamma
    t_steps = rew.shape[1]

    with torch.no_grad():
        targets = torch.zeros_like(vals)
        next_target = boot
        next_val = boot
        for t in reversed(range(t_steps)):
            td_t = rew[:, t] + discounts[:, t] * ((1.0 - lam) * next_val + lam * next_target)
            targets[:, t] = td_t
            next_target = td_t
            next_val = vals[:, t]
    return targets.detach()


def compute_kl_to_sl(policy_log_probs: torch.Tensor, sl_log_probs: torch.Tensor) -> torch.Tensor:
    """Approximate KL(pi_theta || pi_SL) using sampled action log-prob ratio in FP32."""
    # Exact k3 unbiased non-negative KL estimator: (r - 1) - log(r) where r = pi_SL / pi_theta
    # Clamp multi-head log_ratio to [-4, 4] so rare 6-head outlier frames cannot trigger exp() gradient spikes.
    log_ratio = (sl_log_probs.float() - policy_log_probs.float()).clamp(min=-4.0, max=4.0)
    kl = (torch.exp(log_ratio) - 1.0) - log_ratio
    return kl.mean()


@dataclass
class LeagueOpponent:
    opponent_id: str
    kind: str  # "self_snapshot" | "exploiter" | "external_bot"
    race: int  # 0=Z, 1=T, 2=P
    checkpoint_path: str = ""
    elo: float = 1500.0
    wins: int = 0
    games: int = 0

    @property
    def winrate_against_main(self) -> float:
        # Bayesian prior 0.5 prevents freshly added opponents from having 0 or 1 extremes
        return (self.wins + 1.0) / (self.games + 2.0)


@dataclass
class PFSPMatchmaker:
    """All-Race Prioritized Fictitious Self-Play matchmaker with 3x3 race matrix."""

    opponents: dict[str, LeagueOpponent] = field(default_factory=dict)
    # 3x3 matrix: [self_race, opp_race] -> [wins, games]
    race_matrix_wins: np.ndarray = field(default_factory=lambda: np.zeros((3, 3), dtype=np.int64))
    race_matrix_games: np.ndarray = field(default_factory=lambda: np.zeros((3, 3), dtype=np.int64))
    main_elo: float = 1500.0

    def register(self, opp: LeagueOpponent) -> None:
        self.opponents[opp.opponent_id] = opp

    def record_match(
        self,
        self_race: int,
        opponent_id: str,
        main_won: bool,
        k_factor: float = 16.0,
        opp_race: int | None = None,
    ) -> None:
        opp = self.opponents[opponent_id]
        opp.games += 1
        if main_won:
            opp.wins += 1
        eff_opp_race = opp_race if (opp_race is not None and 0 <= opp_race < 3) else (opp.race if 0 <= opp.race < 3 else 0)
        if 0 <= self_race < 3:
            self.race_matrix_games[self_race, eff_opp_race] += 1
            if main_won:
                self.race_matrix_wins[self_race, eff_opp_race] += 1

        # Elo update
        expected = 1.0 / (1.0 + 10.0 ** ((opp.elo - self.main_elo) / 400.0))
        score = 1.0 if main_won else 0.0
        delta = k_factor * (score - expected)
        self.main_elo += delta
        opp.elo -= delta

    def sample_opponent(
        self,
        rng: np.random.Generator,
        mode: str = "hard",
        race_weights: Sequence[float] = (1.0, 1.0, 1.0),
    ) -> LeagueOpponent:
        """Samples an opponent via PFSP: `hard` uses (1-p)^2, `variance` uses p*(1-p)."""
        pool = list(self.opponents.values())
        if not pool:
            raise ValueError("PFSP opponent pool is empty.")
        weights = np.zeros(len(pool), dtype=np.float64)
        for i, opp in enumerate(pool):
            p = opp.winrate_against_main
            base_w = (1.0 - p) ** 2 if mode == "hard" else p * (1.0 - p)
            rw = float(race_weights[opp.race]) if 0 <= opp.race < len(race_weights) else 1.0
            weights[i] = max(base_w, 1e-3) * rw
        probs = weights / weights.sum()
        idx = int(rng.choice(len(pool), p=probs))
        return pool[idx]

    def summary(self) -> dict[str, object]:
        names = ["Z", "T", "P"]
        matrix = {}
        for i, r1 in enumerate(names):
            for j, r2 in enumerate(names):
                g = int(self.race_matrix_games[i, j])
                w = int(self.race_matrix_wins[i, j])
                matrix[f"{r1}v{r2}"] = round(w / g, 3) if g > 0 else None
        return {
            "main_elo": round(self.main_elo, 1),
            "num_opponents": len(self.opponents),
            "race_winrate_matrix": matrix,
        }
