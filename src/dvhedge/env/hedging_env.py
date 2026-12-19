"""Two-instrument (Delta-Vega-like) hedging environment, batched over episodes.

Implements Sec. 4.3-4.4 of Colombi, Di Francesco & Rossi (2026):

* P&L_i = C_{i-1} - C_i + H^S_i (S_i - S_{i-1}) + H^C_i (C~_i - C~_{i-1})
          - c S_{i-1} |H^S_i - H^S_{i-1}| - c~ C~_{i-1} |H^C_i - H^C_{i-1}|        (eq. 28)
* state  s_i = (S_i, C_i, C~_i, H^S_i, H^C_i, tau_i, tau~_i)                      (eq. 31)
* action a_i = (H^S_{i+1}, H^C_{i+1}) in [h_l, h_u]^2                             (eq. 33-34)
* reward R   = P&L_{i+1} - lambda P&L_{i+1}^2                                     (eq. 35)
  (or the equal-in-expectation martingale control variate -costs - lambda P&L^2)

Everything is a torch tensor of shape (batch, ...) so thousands of episodes step
in lock-step; no Python loop over episodes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from ..config import ContractConfig, CostConfig, EnvConfig, HestonParams
from ..market.dataset import EpisodeData

BASE_OBS_DIM: int = 7
BS_OBS_DIM: int = 6
ACT_DIM: int = 2


def delta_vega_holdings(data: EpisodeData) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Heston Delta-Vega hedge (eqs. 17-18) at every date: shapes (B, n+1)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        h_c = np.where(data.h_vega > 1e-10, data.c_vega / data.h_vega, 0.0)
    h_s = data.c_delta - h_c * data.h_delta
    return h_s.astype(np.float32), h_c.astype(np.float32)


@dataclass(frozen=True)
class PnLBreakdown:
    """Per-episode accounting, all arrays (B, n)."""

    pnl: NDArray[np.float64]
    cost_s: NDArray[np.float64]
    cost_h: NDArray[np.float64]
    turnover_s: NDArray[np.float64]
    turnover_h: NDArray[np.float64]

    @property
    def total(self) -> NDArray[np.float64]:
        return self.pnl.sum(axis=1)


def compute_pnl(
    data: EpisodeData,
    hold_s: NDArray[np.floating],
    hold_h: NDArray[np.floating],
    init_s: NDArray[np.floating],
    init_h: NDArray[np.floating],
    costs: CostConfig,
) -> PnLBreakdown:
    """Evaluate eq. (28) for a full holdings schedule.

    ``hold_*[:, i-1]`` is H_i, the position carried over (t_{i-1}, t_i], i = 1..n.
    ``init_*`` is H_0, the inherited position at t_0.
    """
    s = data.spot.astype(np.float64)
    c = data.c.astype(np.float64)
    h = data.h.astype(np.float64)
    hs = np.asarray(hold_s, dtype=np.float64)
    hc = np.asarray(hold_h, dtype=np.float64)
    prev_s = np.concatenate([np.asarray(init_s, np.float64)[:, None], hs[:, :-1]], axis=1)
    prev_h = np.concatenate([np.asarray(init_h, np.float64)[:, None], hc[:, :-1]], axis=1)
    trade_s = np.abs(hs - prev_s)
    trade_h = np.abs(hc - prev_h)
    cost_s = costs.stock * s[:, :-1] * trade_s
    cost_h = costs.option * h[:, :-1] * trade_h
    pnl = (c[:, :-1] - c[:, 1:]) + hs * np.diff(s, axis=1) + hc * np.diff(h, axis=1) - cost_s - cost_h
    return PnLBreakdown(pnl, cost_s, cost_h, trade_s, trade_h)


class HedgingEnv:
    """Batched torch environment over a pool of pre-priced episodes."""

    def __init__(self, data: EpisodeData, contract: ContractConfig, costs: CostConfig, env_cfg: EnvConfig, heston: HestonParams, device: str = "cpu") -> None:
        self.cfg = env_cfg
        self.costs = costs
        self.device = torch.device(device)
        self.n_steps = data.n_steps
        self.s0 = heston.s0
        self.T = float(data.tau[0])
        self.T_h = float(data.tau_h[0])
        dv_s, dv_h = delta_vega_holdings(data)

        def t(x: NDArray[np.floating]) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)

        self._spot, self._c, self._h = t(data.spot), t(data.c), t(data.h)
        self._tau, self._tau_h = t(data.tau), t(data.tau_h)
        self._init_s = t(np.clip(dv_s[:, 0], env_cfg.h_low, env_cfg.h_high))
        self._init_h = t(np.clip(dv_h[:, 0], env_cfg.h_low, env_cfg.h_high))
        if env_cfg.init_holdings == "zero":
            self._init_s.zero_()
            self._init_h.zero_()
        self._bs: dict[str, torch.Tensor] = {}
        if env_cfg.features == "paper+bs" or env_cfg.action_mode == "residual_bs":
            from ..market.dataset import practitioner_features

            self._bs = {k: t(v) for k, v in practitioner_features(data, contract.strike, contract.hedge_strike).items()}
        self.obs_dim = BASE_OBS_DIM + (BS_OBS_DIM if env_cfg.features == "paper+bs" else 0)
        self.action_center = 0.0 if env_cfg.action_mode == "residual_bs" else 0.5 * (env_cfg.h_low + env_cfg.h_high)
        self.n_pool = data.n_episodes
        self.idx = torch.arange(0, device=self.device)
        self.i = 0

    # ------------------------------------------------------------------ api
    def reset(self, idx: torch.Tensor) -> torch.Tensor:
        self.idx = idx.to(self.device)
        self.i = 0
        self.hold_s = self._init_s[self.idx].clone()
        self.hold_h = self._init_h[self.idx].clone()
        return self._obs()

    def to_holdings(self, action: torch.Tensor) -> torch.Tensor:
        """Map a raw policy action to admissible holdings in [h_l, h_u]^2."""
        if self.cfg.action_mode == "residual_bs":
            base = torch.stack([self._bs["dv_s"][self.idx, self.i], self._bs["dv_h"][self.idx, self.i]], dim=1)
            action = base + self.cfg.residual_width * action
        return action.clamp(self.cfg.h_low, self.cfg.h_high)

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Apply a policy action (B, 2); returns (obs, reward, done, info)."""
        a = self.to_holdings(action)
        new_s, new_h = a[:, 0], a[:, 1]
        i, idx = self.i, self.idx
        s0, s1 = self._spot[idx, i], self._spot[idx, i + 1]
        c0, c1 = self._c[idx, i], self._c[idx, i + 1]
        h0, h1 = self._h[idx, i], self._h[idx, i + 1]
        cost_s = self.costs.stock * s0 * (new_s - self.hold_s).abs()
        cost_h = self.costs.option * h0 * (new_h - self.hold_h).abs()
        pnl = (c0 - c1) + new_s * (s1 - s0) + new_h * (h1 - h0) - cost_s - cost_h
        linear = pnl if self.cfg.reward_mode == "pnl" else -(cost_s + cost_h)
        reward = (linear - self.cfg.risk_aversion * pnl**2) * self.cfg.reward_scale
        info = {"pnl": pnl, "hold": a, "cost_s": cost_s, "cost_h": cost_h,
                "turn_s": (new_s - self.hold_s).abs(), "turn_h": (new_h - self.hold_h).abs()}
        self.hold_s, self.hold_h = new_s, new_h
        self.i += 1
        done = torch.full_like(pnl, float(self.i >= self.n_steps))
        return self._obs(), reward, done, info

    # ------------------------------------------------------------ internals
    def _obs(self) -> torch.Tensor:
        """Observable-only state (eq. 31), affinely rescaled to O(1) for the networks."""
        i, idx = self.i, self.idx
        s = self._spot[idx, i] / self.s0
        c = self._c[idx, i] / self.s0
        h = self._h[idx, i] / self.s0
        tau = self._tau[i].expand_as(s) / self.T
        tau_h = self._tau_h[i].expand_as(s) / self.T_h
        feats = [(s - 1.0) * 10.0, c * 20.0, h * 20.0, self.hold_s, self.hold_h, tau, tau_h]
        if self.cfg.features == "paper+bs":
            bs = self._bs
            feats += [bs["c_iv"][idx, i] * 3.0, bs["h_iv"][idx, i] * 3.0, bs["c_delta"][idx, i], bs["h_delta"][idx, i],
                      bs["dv_s"][idx, i], bs["dv_h"][idx, i]]
        return torch.stack(feats, dim=1)
