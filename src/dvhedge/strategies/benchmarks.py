"""Classical benchmarks: no hedge, Heston Delta / Delta-Vega (eqs. 17-18),
and practitioner Black-Scholes Delta / Delta-Vega (eqs. 20-21)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from ..env.hedging_env import delta_vega_holdings
from ..market.dataset import EpisodeData
from .base import HedgeSchedule


def _sched(hs: NDArray[np.floating], hc: NDArray[np.floating]) -> HedgeSchedule:
    """Rebalance to the model hedge at t_{i-1}; inherit H_0 = hedge at t_0 (no entry trade)."""
    hs64, hc64 = hs.astype(np.float64), hc.astype(np.float64)
    return HedgeSchedule(hs64[:, :-1], hc64[:, :-1], hs64[:, 0], hc64[:, 0])


@dataclass
class NoHedge:
    name: str = "No hedge"

    def schedule(self, data: EpisodeData) -> HedgeSchedule:
        z = np.zeros((data.n_episodes, data.n_steps + 1))
        return _sched(z, z)


@dataclass
class DeltaHedge:
    """Delta-only: H^S = Heston Delta of the target option."""

    name: str = "Delta"

    def schedule(self, data: EpisodeData) -> HedgeSchedule:
        return _sched(data.c_delta, np.zeros_like(data.c_delta))


@dataclass
class DeltaVegaHedge:
    """Semi-analytical Heston Delta-Vega hedge (uses the latent variance)."""

    name: str = "Delta-Vega"

    def schedule(self, data: EpisodeData) -> HedgeSchedule:
        return _sched(*delta_vega_holdings(data))


# ----------------------------------------------------------- practitioner BS


def bs_call(s: NDArray[np.floating[Any]], k: float, tau: NDArray[np.floating[Any]], vol: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    sq = vol * np.sqrt(tau)
    d1 = (np.log(s / k) + 0.5 * sq**2) / sq
    return s * norm.cdf(d1) - k * norm.cdf(d1 - sq)


def implied_vol(price: NDArray[np.floating], s: NDArray[np.floating], k: float, tau: NDArray[np.floating], iters: int = 40) -> NDArray[np.float64]:
    """Vectorised bisection for the Black-Scholes implied volatility (r = 0)."""
    price, s = np.asarray(price, np.float64), np.asarray(s, np.float64)
    tau = np.broadcast_to(np.maximum(np.asarray(tau, np.float64), 1e-10), price.shape)
    lo = np.full(price.shape, 1e-4)
    hi = np.full(price.shape, 5.0)
    target = np.clip(price, np.maximum(s - k, 0.0) + 1e-10, s)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = bs_call(s, k, tau, mid) > target
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return 0.5 * (lo + hi)


def practitioner_greeks(data: EpisodeData, k: float, k_h: float) -> dict[str, NDArray[np.float64]]:
    s = data.spot.astype(np.float64)
    out: dict[str, NDArray[np.float64]] = {}
    for tag, price, strike, tau in (("c", data.c, k, data.tau), ("h", data.h, k_h, data.tau_h)):
        t = np.broadcast_to(np.maximum(tau.astype(np.float64), 1e-10)[None, :], s.shape)
        iv = implied_vol(price, s, strike, t)
        sq = iv * np.sqrt(t)
        d1 = (np.log(s / strike) + 0.5 * sq**2) / sq
        out[f"{tag}_delta"] = norm.cdf(d1)
        out[f"{tag}_vega"] = s * np.sqrt(t) * norm.pdf(d1)
        out[f"{tag}_iv"] = iv
    expired = data.tau <= 1e-10
    out["c_delta"][:, expired] = (s[:, expired] > k).astype(float)
    out["c_vega"][:, expired] = 0.0
    return out


@dataclass
class PractitionerDelta:
    strike: float = 100.0
    hedge_strike: float = 100.0
    name: str = "BS Delta"

    def schedule(self, data: EpisodeData) -> HedgeSchedule:
        g = practitioner_greeks(data, self.strike, self.hedge_strike)
        return _sched(g["c_delta"], np.zeros_like(g["c_delta"]))


@dataclass
class PractitionerDeltaVega:
    strike: float = 100.0
    hedge_strike: float = 100.0
    name: str = "BS Delta-Vega"
    max_ratio: float = 2.0   # cap V/V~: it explodes when the hedging option's BS vega collapses

    def schedule(self, data: EpisodeData) -> HedgeSchedule:
        g = practitioner_greeks(data, self.strike, self.hedge_strike)
        with np.errstate(divide="ignore", invalid="ignore"):
            hc = np.clip(np.where(g["h_vega"] > 1e-10, g["c_vega"] / g["h_vega"], 0.0), 0.0, self.max_ratio)
        hs = g["c_delta"] - hc * g["h_delta"]
        return _sched(hs, hc)
