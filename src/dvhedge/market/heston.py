"""Heston model: path simulation and semi-analytic pricing with Greeks.

Pricing uses Lewis' (2001) single-integral representation with the
"little Heston trap" characteristic function (Albrecher et al., 2007):

    C = S - sqrt(S K) e^{-r tau / 2} / pi * Int_0^inf Re[e^{i u x} phi(u - i/2)] / (u^2 + 1/4) du
    x = ln(S / K) + r tau,

where phi is the characteristic function of ln(S_T / F_T). Delta and the
variance-vega dC/dv follow by differentiating under the integral, so one
characteristic-function evaluation yields price, delta and vega together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..config import HestonParams

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class MarketPaths:
    """Daily-sampled Heston paths. Shapes are (n_paths, n_steps + 1)."""

    spot: FloatArray
    var: FloatArray
    dt: float

    @property
    def n_paths(self) -> int:
        return int(self.spot.shape[0])

    @property
    def n_steps(self) -> int:
        return int(self.spot.shape[1] - 1)


def simulate_heston(
    params: HestonParams,
    n_paths: int,
    n_steps: int,
    dt: float,
    *,
    substeps: int = 4,
    seed: int | None = None,
    antithetic: bool = True,
) -> MarketPaths:
    """Simulate Heston paths with full-truncation Euler on log-spot.

    ``substeps`` Euler steps are taken per observation interval ``dt`` and only
    the observation dates are kept. Antithetic variates reduce Monte Carlo noise.
    """
    rng = np.random.default_rng(seed)
    dt_day = dt
    h = dt_day / substeps
    sqrt_h = np.sqrt(h)
    half = (n_paths + 1) // 2 if antithetic else n_paths

    log_s = np.full(n_paths, np.log(params.s0))
    v = np.full(n_paths, params.v0)
    spot = np.empty((n_paths, n_steps + 1))
    var = np.empty((n_paths, n_steps + 1))
    spot[:, 0], var[:, 0] = params.s0, params.v0
    rho_c = np.sqrt(1.0 - params.rho**2)

    for day in range(1, n_steps + 1):
        for _ in range(substeps):
            z = rng.standard_normal((2, half))
            if antithetic:
                z = np.concatenate([z, -z], axis=1)[:, :n_paths]
            z1, z2 = z[0], params.rho * z[0] + rho_c * z[1]
            v_pos = np.maximum(v, 0.0)
            sv = np.sqrt(v_pos)
            log_s += (params.r - 0.5 * v_pos) * h + sv * sqrt_h * z1
            v += params.kappa * (params.theta - v_pos) * h + params.xi * sv * sqrt_h * z2
        spot[:, day] = np.exp(log_s)
        var[:, day] = np.maximum(v, 0.0)
    return MarketPaths(spot=spot, var=var, dt=dt_day)


# ----------------------------------------------------------------------- pricing


@dataclass(frozen=True)
class PriceGreeks:
    price: FloatArray
    delta: FloatArray
    vega: FloatArray   # dPrice / dv  (sensitivity to instantaneous variance)


class HestonPricer:
    """Vectorised Heston European option pricer (price, delta, variance-vega)."""

    def __init__(self, params: HestonParams, n_nodes: int = 160) -> None:
        self.p = params
        nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
        # map [-1, 1] -> [0, 1]; scaled per point by an adaptive upper limit
        self._x01 = 0.5 * (nodes + 1.0)
        self._w01 = 0.5 * weights

    def _cf_terms(self, u: NDArray[np.complexfloating[Any, Any]], tau: FloatArray) -> tuple[NDArray[np.complexfloating[Any, Any]], NDArray[np.complexfloating[Any, Any]]]:
        """Return (A, D) with phi(u) = exp(A + D * v)."""
        p = self.p
        iu = 1j * u
        beta = p.kappa - p.rho * p.xi * iu
        d = np.sqrt(beta**2 + p.xi**2 * (iu + u**2))
        g = (beta - d) / (beta + d)
        e = np.exp(-d * tau)
        a = (p.kappa * p.theta / p.xi**2) * ((beta - d) * tau - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
        dd = ((beta - d) / p.xi**2) * (1.0 - e) / (1.0 - g * e)
        return a, dd

    def call(self, spot: FloatArray, var: FloatArray, strike: float, tau: FloatArray | float) -> PriceGreeks:
        spot = np.asarray(spot, dtype=float)
        var = np.maximum(np.asarray(var, dtype=float), 0.0)
        tau_arr = np.broadcast_to(np.asarray(tau, dtype=float), spot.shape).astype(float)
        flat = spot.reshape(-1), var.reshape(-1), tau_arr.reshape(-1)
        out_p = np.empty_like(flat[0])
        out_d = np.empty_like(flat[0])
        out_v = np.empty_like(flat[0])

        expired = flat[2] <= 1e-10
        s_e = flat[0][expired]
        out_p[expired] = np.maximum(s_e - strike, 0.0)
        out_d[expired] = (s_e > strike).astype(float)
        out_v[expired] = 0.0

        idx = np.flatnonzero(~expired)
        chunk = 8192
        for start in range(0, idx.size, chunk):
            sel = idx[start : start + chunk]
            pr, de, ve = self._call_live(flat[0][sel], flat[1][sel], strike, flat[2][sel])
            out_p[sel], out_d[sel], out_v[sel] = pr, de, ve

        shape = spot.shape
        return PriceGreeks(out_p.reshape(shape), out_d.reshape(shape), out_v.reshape(shape))

    def _call_live(self, s: FloatArray, v: FloatArray, k: float, tau: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Price live options. Points whose characteristic function decays too slowly for the
        quadrature (tiny remaining variance, typical near expiry when Feller fails) fall back
        to Black-Scholes with the expected integrated Heston variance."""
        p = self.p
        out_p = np.empty_like(s)
        out_d = np.empty_like(s)
        out_v = np.empty_like(s)
        sig2, dsig2_dv = self.expected_avg_variance(v, tau)
        # Heston CF tail decays ~exp(-a u) with a ~ (sig2 tau) sqrt(1-rho^2)/xi; Gaussian ~exp(-sig2 tau u^2/2)
        w = sig2 * tau
        u_gauss = np.sqrt(2.0 * 36.0 / np.maximum(w, 1e-12))
        a_lin = w * np.sqrt(1.0 - p.rho**2) / max(p.xi, 1e-8)
        u_lin = 30.0 / np.maximum(a_lin, 1e-12)
        u_need = np.minimum(u_gauss, u_lin)
        ok = u_need <= self.u_cap
        if np.any(ok):
            pr, de, ve = self._lewis(s[ok], v[ok], k, tau[ok], np.maximum(u_need[ok], 40.0))
            out_p[ok], out_d[ok], out_v[ok] = pr, de, ve
        if np.any(~ok):
            bad = ~ok
            bs = black_scholes_call(s[bad], k, tau[bad], np.sqrt(sig2[bad]), p.r)
            out_p[bad], out_d[bad] = bs.price, bs.delta
            out_v[bad] = bs.vega * dsig2_dv[bad]
        return out_p, out_d, out_v

    u_cap: float = 4000.0

    def expected_avg_variance(self, v: FloatArray, tau: FloatArray) -> tuple[FloatArray, FloatArray]:
        """E[(1/tau) int_0^tau v_s ds] and its derivative w.r.t. the current variance."""
        kt = np.maximum(self.p.kappa * tau, 1e-12)
        frac = (1.0 - np.exp(-kt)) / kt
        sig2 = self.p.theta + (v - self.p.theta) * frac
        return np.maximum(sig2, 1e-8), frac

    def _lewis(self, s: FloatArray, v: FloatArray, k: float, tau: FloatArray, u_max: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        p = self.p
        x = np.log(s / k) + p.r * tau
        u = u_max[:, None] * self._x01[None, :]
        w = u_max[:, None] * self._w01[None, :]
        a, dd = self._cf_terms(u - 0.5j, tau[:, None])
        phi = np.exp(a + dd * v[:, None])
        kern = np.exp(1j * u * x[:, None]) * phi / (u**2 + 0.25)
        i0 = np.sum(w * kern.real, axis=1)
        i1 = np.sum(w * (1j * u * kern).real, axis=1)       # d/dx
        iv = np.sum(w * (dd * kern).real, axis=1)           # d/dv
        pref = np.sqrt(s * k) * np.exp(-0.5 * p.r * tau) / np.pi
        price = s - pref * i0
        delta = 1.0 - (0.5 * pref * i0 + pref * i1) / s
        vega = -pref * iv
        lower = np.maximum(s - k * np.exp(-p.r * tau), 0.0)
        return np.maximum(price, lower), np.clip(delta, 0.0, 1.0), vega

    def price(self, spot: FloatArray, var: FloatArray, strike: float, tau: FloatArray | float, option_type: str = "call") -> PriceGreeks:
        c = self.call(spot, var, strike, tau)
        if option_type == "call":
            return c
        tau_arr = np.broadcast_to(np.asarray(tau, dtype=float), np.shape(spot))
        disc_k = strike * np.exp(-self.p.r * tau_arr)
        return PriceGreeks(c.price - spot + disc_k, c.delta - 1.0, c.vega)  # put-call parity


def black_scholes_call(spot: FloatArray, strike: float, tau: FloatArray | float, vol: FloatArray | float, r: float = 0.0) -> PriceGreeks:
    """Black-Scholes call price, delta and *variance* vega (dC/d(sigma^2))."""
    from scipy.stats import norm

    spot = np.asarray(spot, dtype=float)
    tau_a = np.maximum(np.asarray(tau, dtype=float), 1e-12)
    vol_a = np.maximum(np.asarray(vol, dtype=float), 1e-8)
    sq = vol_a * np.sqrt(tau_a)
    d1 = (np.log(spot / strike) + (r + 0.5 * vol_a**2) * tau_a) / sq
    d2 = d1 - sq
    price = spot * norm.cdf(d1) - strike * np.exp(-r * tau_a) * norm.cdf(d2)
    delta = norm.cdf(d1)
    vega_sigma = spot * norm.pdf(d1) * np.sqrt(tau_a)
    return PriceGreeks(price, delta, vega_sigma / (2.0 * vol_a))
