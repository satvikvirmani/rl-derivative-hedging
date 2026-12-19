import numpy as np
import pytest

from dvhedge.config import HestonParams
from dvhedge.market.heston import HestonPricer, black_scholes_call, simulate_heston


def test_small_volvol_matches_black_scholes() -> None:
    p = HestonParams(xi=1e-3, v0=0.04, theta=0.04)
    s = np.array([90.0, 100.0, 110.0])
    h = HestonPricer(p).call(s, np.full(3, 0.04), 100.0, 0.25)
    bs = black_scholes_call(s, 100.0, 0.25, 0.2)
    np.testing.assert_allclose(h.price, bs.price, atol=5e-3)
    np.testing.assert_allclose(h.delta, bs.delta, atol=2e-3)


def test_greeks_match_finite_differences() -> None:
    pr = HestonPricer(HestonParams())
    s, v, tau = np.array([95.0, 100.0, 105.0]), np.array([0.03, 0.04, 0.06]), np.array([0.2, 0.1, 0.05])
    g = pr.call(s, v, 100.0, tau)
    fd_d = (pr.call(s + 1e-3, v, 100.0, tau).price - pr.call(s - 1e-3, v, 100.0, tau).price) / 2e-3
    fd_v = (pr.call(s, v + 1e-5, 100.0, tau).price - pr.call(s, v - 1e-5, 100.0, tau).price) / 2e-5
    np.testing.assert_allclose(g.delta, fd_d, atol=1e-4)
    np.testing.assert_allclose(g.vega, fd_v, rtol=1e-2)


def test_monte_carlo_agrees_with_semi_analytic() -> None:
    p = HestonParams()
    paths = simulate_heston(p, 100_000, 300, 1 / 1260, substeps=2, seed=0)
    mc = np.maximum(paths.spot[:, -1] - 100.0, 0.0)
    price = HestonPricer(p).call(np.array([100.0]), np.array([p.v0]), 100.0, 60 / 252).price[0]
    assert abs(mc.mean() - price) < 4 * mc.std() / np.sqrt(mc.size) + 0.02


def test_expiry_is_intrinsic() -> None:
    g = HestonPricer(HestonParams()).call(np.array([95.0, 105.0]), np.array([0.04, 0.04]), 100.0, 0.0)
    np.testing.assert_allclose(g.price, [0.0, 5.0])
    np.testing.assert_allclose(g.delta, [0.0, 1.0])


@pytest.mark.parametrize("v", [1e-6, 1e-3])
def test_tiny_variance_near_expiry_is_finite(v: float) -> None:
    g = HestonPricer(HestonParams()).call(np.array([99.0, 100.0, 101.0]), np.full(3, v), 100.0, 1 / 1260)
    assert np.all(np.isfinite(g.price)) and np.all(g.price >= np.maximum(np.array([99.0, 100.0, 101.0]) - 100, 0) - 1e-9)
