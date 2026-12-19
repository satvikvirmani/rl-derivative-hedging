"""Episode datasets: simulated Heston paths with option prices and Greeks.

Prices do not depend on the agent's actions, so every episode is simulated and
priced once up front (in parallel) and cached on disk. Training then samples
episodes from this pool, which is the paper's ``N_train``-episodes dataset.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..config import TRADING_DAYS, ContractConfig, HestonParams
from .heston import HestonPricer, simulate_heston

F32 = NDArray[np.float32]


@dataclass(frozen=True)
class EpisodeData:
    """All arrays have shape (n_episodes, n_steps + 1) unless noted."""

    spot: F32
    var: F32          # latent; used only by model benchmarks, never by the agent
    c: F32            # target option price
    c_delta: F32
    c_vega: F32
    h: F32            # hedging option price (C~)
    h_delta: F32
    h_vega: F32
    tau: F32          # (n_steps + 1,) time to maturity of target option, years
    tau_h: F32        # (n_steps + 1,) time to maturity of hedging option, years

    @property
    def n_episodes(self) -> int:
        return int(self.spot.shape[0])

    @property
    def n_steps(self) -> int:
        return int(self.spot.shape[1] - 1)

    _cache_path: str = ""

    def subset(self, idx: NDArray[np.int64]) -> "EpisodeData":
        arrays = {k: getattr(self, k)[idx] for k in ("spot", "var", "c", "c_delta", "c_vega", "h", "h_delta", "h_vega")}
        return EpisodeData(**arrays, tau=self.tau, tau_h=self.tau_h)


def practitioner_features(data: EpisodeData, strike: float, hedge_strike: float) -> dict[str, F32]:
    """Black-Scholes implied vols, Deltas and practitioner Delta-Vega ratios (eqs. 20-21),
    computed from observed prices only. Cached next to the episode file when available."""
    cache = Path(data._cache_path.replace(".npz", f"_bs_{strike:g}_{hedge_strike:g}.npz")) if data._cache_path else None
    if cache is not None and cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    from ..strategies.benchmarks import practitioner_greeks

    g = practitioner_greeks(data, strike, hedge_strike)
    with np.errstate(divide="ignore", invalid="ignore"):
        dv_h = np.where(g["h_vega"] > 1e-10, g["c_vega"] / g["h_vega"], 0.0)
    out = {"c_iv": g["c_iv"], "h_iv": g["h_iv"], "c_delta": g["c_delta"], "h_delta": g["h_delta"],
           "dv_s": g["c_delta"] - dv_h * g["h_delta"], "dv_h": dv_h}
    out32 = {k: np.nan_to_num(v).astype(np.float32) for k, v in out.items()}
    if cache is not None:
        np.savez(cache, **out32)
    return out32


def _price_chunk(args: tuple[HestonParams, int, NDArray[np.float64], NDArray[np.float64], float, NDArray[np.floating[Any]]]) -> tuple[NDArray[np.float64], ...]:
    params, nodes, spot, var, strike, tau = args
    pricer = HestonPricer(params, n_nodes=nodes)
    tau_grid = np.broadcast_to(tau[None, :], spot.shape)
    g = pricer.call(spot, var, strike, tau_grid)
    return g.price, g.delta, g.vega


def _parallel_price(params: HestonParams, nodes: int, spot: NDArray[np.float64], var: NDArray[np.float64], strike: float, tau: NDArray[np.floating[Any]], workers: int) -> tuple[NDArray[np.float32], ...]:
    chunks = np.array_split(np.arange(spot.shape[0]), max(1, workers * 4))
    jobs = [(params, nodes, spot[c], var[c], strike, tau) for c in chunks if c.size]
    if workers <= 1:
        parts = [_price_chunk(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_price_chunk, jobs))
    return tuple(np.concatenate([p[i] for p in parts]).astype(np.float32) for i in range(3))


def build_episodes(
    heston: HestonParams,
    contract: ContractConfig,
    n_episodes: int,
    seed: int,
    *,
    substeps: int = 4,
    quad_nodes: int = 160,
    workers: int | None = None,
    cache_dir: str | Path | None = None,
) -> EpisodeData:
    """Simulate and price ``n_episodes`` hedging episodes (cached by content hash)."""
    key = json.dumps({"h": asdict(heston), "c": asdict(contract), "n": n_episodes, "seed": seed, "sub": substeps, "q": quad_nodes}, sort_keys=True)
    digest = hashlib.sha1(key.encode()).hexdigest()[:16]
    cache_path = Path(cache_dir) / f"episodes_{digest}.npz" if cache_dir else None
    if cache_path is not None and cache_path.exists():
        with np.load(cache_path) as z:
            return EpisodeData(**{k: z[k] for k in z.files if not k.startswith("_")}, _cache_path=str(cache_path))

    import os

    workers = workers or max(1, (os.cpu_count() or 1))
    n_steps = contract.maturity_days * contract.steps_per_day
    dt = 1.0 / (TRADING_DAYS * contract.steps_per_day)
    paths = simulate_heston(heston, n_episodes, n_steps, dt, substeps=substeps, seed=seed)
    t = np.arange(n_steps + 1) * dt
    tau = contract.maturity_days / TRADING_DAYS - t
    tau[-1] = 0.0
    tau_h = contract.hedge_maturity_days / TRADING_DAYS - t

    c = _parallel_price(heston, quad_nodes, paths.spot, paths.var, contract.strike, tau, workers)
    h = _parallel_price(heston, quad_nodes, paths.spot, paths.var, contract.hedge_strike, tau_h, workers)
    data = EpisodeData(
        spot=paths.spot.astype(np.float32), var=paths.var.astype(np.float32),
        c=c[0], c_delta=c[1], c_vega=c[2], h=h[0], h_delta=h[1], h_vega=h[2],
        tau=tau.astype(np.float32), tau_h=tau_h.astype(np.float32),
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **{k: getattr(data, k) for k in data.__dataclass_fields__ if not k.startswith("_")})
        data = EpisodeData(**{k: getattr(data, k) for k in data.__dataclass_fields__ if not k.startswith("_")}, _cache_path=str(cache_path))
    return data
