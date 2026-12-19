import numpy as np
import torch

from dvhedge.config import ContractConfig, CostConfig, EnvConfig, ExperimentConfig, HestonParams
from dvhedge.env.hedging_env import HedgingEnv, compute_pnl, delta_vega_holdings
from dvhedge.evaluation.metrics import evaluate_all
from dvhedge.market.dataset import build_episodes
from dvhedge.strategies import DeltaHedge, DeltaVegaHedge, NoHedge, PPOAgent, PPOStrategy, PractitionerDeltaVega
from dvhedge.strategies.benchmarks import bs_call, implied_vol

SMALL = ContractConfig(maturity_days=10, hedge_maturity_days=30, steps_per_day=2)


def _data(n: int = 256):
    return build_episodes(HestonParams(), SMALL, n, seed=3, workers=1)


def test_env_matches_vectorised_pnl() -> None:
    data = _data(64)
    costs = CostConfig(stock=5e-4, option=0.02)
    env = HedgingEnv(data, SMALL, costs, EnvConfig(reward_scale=1.0, risk_aversion=0.0, reward_mode="pnl"), HestonParams())
    obs = env.reset(torch.arange(64))
    assert obs.shape == (64, 7)
    rng = np.random.default_rng(0)
    acts = rng.uniform(0, 1, size=(data.n_steps, 64, 2)).astype(np.float32)
    total = torch.zeros(64)
    for i in range(data.n_steps):
        _, r, done, info = env.step(torch.as_tensor(acts[i]))
        total += r
    assert bool(done.all())
    dv_s, dv_h = delta_vega_holdings(data)
    br = compute_pnl(data, acts[:, :, 0].T, acts[:, :, 1].T, np.clip(dv_s[:, 0], 0, 1), np.clip(dv_h[:, 0], 0, 1), costs)
    np.testing.assert_allclose(total.numpy(), br.total, rtol=1e-4, atol=1e-4)


def test_benchmark_ordering_frictionless() -> None:
    data = _data(512)
    res = evaluate_all([NoHedge(), DeltaHedge(), DeltaVegaHedge()], data, CostConfig(0.0, 0.0), 1.0)
    assert res["Delta-Vega"].report.std < res["Delta"].report.std < res["No hedge"].report.std


def test_implied_vol_roundtrip() -> None:
    s = np.array([95.0, 100.0, 105.0])
    tau = np.full(3, 0.2)
    vol = np.array([0.15, 0.25, 0.4])
    np.testing.assert_allclose(implied_vol(bs_call(s, 100.0, tau, vol), s, 100.0, tau), vol, atol=1e-6)


def test_practitioner_runs() -> None:
    res = evaluate_all([PractitionerDeltaVega()], _data(64), CostConfig(), 1.0)
    assert np.isfinite(res["BS Delta-Vega"].report.std)


def test_ppo_smoke_and_schedule_bounds(tmp_path) -> None:
    cfg = ExperimentConfig(contract=SMALL).with_overrides(ppo={"iterations": 2, "batch_episodes": 32, "epochs": 2, "minibatch_size": 256, "eval_every": 1})
    data = _data(128)
    agent = PPOAgent(cfg)
    env = HedgingEnv(data, cfg.contract, cfg.costs, cfg.env, cfg.heston)
    log = agent.train(env, env)
    assert len(log.rows) == 2 and "val_objective" in log.rows[-1]
    sch = PPOStrategy(agent).schedule(data)
    assert sch.hold_s.shape == (128, data.n_steps)
    assert sch.hold_s.min() >= 0.0 and sch.hold_h.max() <= 1.0
    agent.save(tmp_path / "a.pt")
    other = PPOAgent(cfg)
    other.load(tmp_path / "a.pt")


def test_config_roundtrip(tmp_path) -> None:
    cfg = ExperimentConfig().with_overrides(env={"risk_aversion": 3.0}, ppo={"actor_hidden": (32, 16)})
    cfg.save(tmp_path / "c.yaml")
    assert ExperimentConfig.load(tmp_path / "c.yaml") == cfg


def test_bs_features_and_residual_mode() -> None:
    cfg = ExperimentConfig(contract=SMALL).with_overrides(
        env={"features": "paper+bs", "action_mode": "residual_bs"},
        ppo={"iterations": 1, "batch_episodes": 16, "epochs": 1, "minibatch_size": 128, "eval_every": 1})
    data = _data(32)
    env = HedgingEnv(data, cfg.contract, cfg.costs, cfg.env, cfg.heston)
    obs = env.reset(torch.arange(32))
    assert obs.shape == (32, 13) and torch.isfinite(obs).all()
    # a zero residual reproduces the (clipped) practitioner Delta-Vega hedge
    _, _, _, info = env.step(torch.zeros(32, 2))
    np.testing.assert_allclose(info["hold"][:, 1].numpy(), np.clip(env._bs["dv_h"][:, 0].numpy(), 0, 1), atol=1e-6)
    agent = PPOAgent(cfg)
    agent.train(env, env)
    sch = PPOStrategy(agent).schedule(data)
    assert np.all((sch.hold_h >= 0) & (sch.hold_h <= 1))
