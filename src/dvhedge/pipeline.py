"""End-to-end experiment orchestration: data -> training -> evaluation -> report."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import CostConfig, ExperimentConfig, HestonParams
from .env.hedging_env import HedgingEnv
from .evaluation.metrics import HedgeReport, StrategyResult, evaluate_all, format_table
from .market.dataset import EpisodeData, build_episodes
from .strategies import DeltaHedge, DeltaVegaHedge, PPOAgent, PPOStrategy, PractitionerDelta, PractitionerDeltaVega, Strategy
from .viz import plots

# Paper Sec. 5.1-5.2 cost scenarios: (asset c, option c~)
SCENARIOS: dict[str, CostConfig] = {
    "frictionless": CostConfig(stock=0.0, option=0.0),
    "1bp/1%": CostConfig(stock=1e-4, option=0.01),
    "1bp/5%": CostConfig(stock=1e-4, option=0.05),
    "5bp/5%": CostConfig(stock=5e-4, option=0.05),
}


@dataclass(frozen=True)
class Datasets:
    train: EpisodeData
    val: EpisodeData
    test: EpisodeData


def load_datasets(cfg: ExperimentConfig, heston: HestonParams | None = None, workers: int | None = None) -> Datasets:
    h = heston or cfg.heston
    s = cfg.sim

    def build(n: int, seed: int) -> EpisodeData:
        return build_episodes(h, cfg.contract, n, seed, substeps=s.substeps, quad_nodes=s.quad_nodes, workers=workers, cache_dir=s.cache_dir)

    return Datasets(train=build(s.n_train_paths, s.seed_train), val=build(s.n_val_paths, s.seed_val), test=build(s.n_test_paths, s.seed_test))


def make_env(cfg: ExperimentConfig, data: EpisodeData) -> HedgingEnv:
    return HedgingEnv(data, cfg.contract, cfg.costs, cfg.env, cfg.heston, device=cfg.ppo.device)


def benchmarks(cfg: ExperimentConfig, practitioner: bool = False) -> list[Strategy]:
    out: list[Strategy] = [DeltaHedge(), DeltaVegaHedge()]
    if practitioner:
        out += [PractitionerDelta(cfg.contract.strike, cfg.contract.hedge_strike), PractitionerDeltaVega(cfg.contract.strike, cfg.contract.hedge_strike)]
    return out


def benchmark_reward(cfg: ExperimentConfig, result: StrategyResult) -> float:
    """Mean episode reward sum_i (P&L_i - lambda P&L_i^2) of a fixed strategy."""
    p = result.breakdown.pnl
    return float((p - cfg.env.risk_aversion * p**2).sum(1).mean())


def train_agent(cfg: ExperimentConfig, data: Datasets, out_dir: Path, verbose: bool = True) -> PPOAgent:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    agent = PPOAgent(cfg)
    train_env, val_env = make_env(cfg, data.train), make_env(cfg, data.val)

    def cb(it: int, row: dict[str, float]) -> None:
        if row.get("best"):  # checkpoint the best-so-far policy so an interrupted run stays usable
            agent.save(out_dir / "agent.pt")
            agent.log.to_csv(out_dir / "training_log.csv")
        if verbose and "val_reward" in row:
            print(f"[{cfg.name}] it {it:4d}/{cfg.ppo.iterations}  val_reward {row['val_reward']:+.4f}  "
                  f"val_std {row['val_std']:.3f}  val_obj {row['val_objective']:+.4f}  "
                  f"pi_std {row['policy_std']:.3f}  kl {row['kl']:.4f}  ({row['time_s']:.0f}s)", flush=True)

    agent.train(train_env, val_env, callback=cb)
    agent.save(out_dir / "agent.pt")
    agent.log.to_csv(out_dir / "training_log.csv")
    return agent


def run_experiment(cfg: ExperimentConfig, out_dir: str | Path | None = None, *, data: Datasets | None = None,
                   train: bool = True, practitioner: bool = True, verbose: bool = True) -> dict[str, StrategyResult]:
    """Train PPO (or load ``agent.pt``), evaluate against benchmarks on the test set, write report + figures."""
    out = Path(out_dir or Path(cfg.output_dir) / cfg.name)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.yaml")
    data = data or load_datasets(cfg)
    if train:
        agent = train_agent(cfg, data, out, verbose)
    else:
        agent = PPOAgent(cfg)
        agent.load(out / "agent.pt")
        log_path = out / "training_log.csv"
        if log_path.exists():
            import csv

            with open(log_path) as fh:
                agent.log.rows = [{k: float(v) for k, v in row.items() if v not in ("", "nan")} for row in csv.DictReader(fh)]

    strategies: list[Strategy] = [PPOStrategy(agent), *benchmarks(cfg, practitioner)]
    lam = cfg.env.risk_aversion
    results = evaluate_all(strategies, data.test, cfg.costs, lam)
    reports = [r.report for r in results.values()]
    (out / "metrics.json").write_text(json.dumps([r.as_dict() for r in reports], indent=2))
    table = format_table(reports, f"{cfg.name}: c = {cfg.costs.stock * 1e4:g} bp, c~ = {cfg.costs.option * 100:g}%, lambda = {lam:g}")
    (out / "report.md").write_text(table + "\n")
    if verbose:
        print(table)

    # figures
    val_res = evaluate_all(benchmarks(cfg), data.val, cfg.costs, lam)
    ref = {n: (benchmark_reward(cfg, r), r.report.std) for n, r in val_res.items()}
    if any("val_reward" in r for r in agent.log.rows):
        plots.plot_training_curves(agent.log.rows, out / "training_curves.png", ref, title=f"PPO training — {cfg.name}")
    plots.plot_pnl_distribution(results, out / "pnl_distribution.png", title=f"Total P&L distribution — {cfg.name}")
    ep = int(np.argsort(np.abs(data.test.spot[:, -1] - 100.0))[len(data.test.spot) // 3])
    plots.plot_episode(data.test, results, ep, out / "episode.png", title=f"Out-of-sample episode #{ep} — {cfg.name}")
    plots.plot_policy_vs_model(results, out / "policy_vs_model.png")
    plots.plot_hedge_gap_heatmap(data.test, results, out / "hedge_gap_heatmap.png")
    return results


def reports_from(results: dict[str, StrategyResult], names: Sequence[str] = ("Delta", "Delta-Vega", "PPO (RL)")) -> list[HedgeReport]:
    return [results[n].report for n in names if n in results]
