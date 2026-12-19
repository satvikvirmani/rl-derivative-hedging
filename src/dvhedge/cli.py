"""Command-line entry point.

    dvhedge simulate   --n 2000                   # multi-colour market simulation figure
    dvhedge benchmarks                            # Delta / Delta-Vega tables for every cost scenario
    dvhedge train      --scenario 1bp/1%          # train + evaluate one PPO agent
    dvhedge scenarios  --jobs 4                   # Table 1: all cost scenarios in parallel
    dvhedge lambda-sweep --lambdas 0.3 1 3 --jobs 4   # Fig. 5: risk-aversion sensitivity
    dvhedge robustness --run results/1bp-1pct     # out-of-model test of a trained agent
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .config import ExperimentConfig, HestonParams
from .evaluation.metrics import evaluate_all, format_table
from .market.dataset import build_episodes
from .pipeline import SCENARIOS, benchmarks, load_datasets, reports_from, run_experiment
from .strategies import NoHedge, PPOAgent, PPOStrategy
from .viz import plots


def slug(s: str) -> str:
    return s.replace("/", "-").replace("%", "pct").replace(".", "p")


def _base(args: argparse.Namespace) -> ExperimentConfig:
    cfg = ExperimentConfig.load(args.config) if getattr(args, "config", None) else ExperimentConfig()
    overrides: dict[str, dict[str, object]] = {}
    if getattr(args, "iterations", None):
        overrides["ppo"] = {"iterations": args.iterations}
    if getattr(args, "n_train", None):
        overrides["sim"] = {"n_train_paths": args.n_train}
    cfg = cfg.with_overrides(**overrides) if overrides else cfg
    return replace(cfg, output_dir=args.out)


def _run_one(cfg: ExperimentConfig, train: bool = True) -> dict[str, list[dict[str, Any]]]:
    import torch

    torch.set_num_threads(1)
    res = run_experiment(cfg, verbose=True, train=train)
    return {cfg.name: [r.as_dict() for r in reports_from(res)]}


# ---------------------------------------------------------------- commands
def cmd_simulate(args: argparse.Namespace) -> None:
    cfg = _base(args)
    data = build_episodes(cfg.heston, cfg.contract, args.n, args.seed, cache_dir=cfg.sim.cache_dir)
    p = plots.plot_simulated_paths(data, Path(args.out) / "simulated_paths.png", steps_per_day=cfg.contract.steps_per_day)
    print(f"wrote {p}")


def cmd_benchmarks(args: argparse.Namespace) -> None:
    cfg = _base(args)
    data = load_datasets(cfg).test
    lines = []
    for name, costs in SCENARIOS.items():
        res = evaluate_all([NoHedge(), *benchmarks(cfg, practitioner=True)], data, costs, cfg.env.risk_aversion)
        lines.append(format_table([r.report for r in res.values()], name))
    out = Path(args.out) / "benchmarks.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(lines) + "\n")
    print("\n\n".join(lines))


def cmd_train(args: argparse.Namespace) -> None:
    cfg = _base(args)
    cfg = replace(cfg, name=args.name or slug(args.scenario), costs=SCENARIOS[args.scenario], seed=args.seed)
    if args.risk_aversion is not None:
        cfg = cfg.with_overrides(env={"risk_aversion": args.risk_aversion})
    if args.variant == "efficient":
        cfg = cfg.with_overrides(env={"features": "paper+bs", "action_mode": "residual_bs"})
    run_experiment(cfg)


def cmd_scenarios(args: argparse.Namespace) -> None:
    base = _base(args)
    load_datasets(base)  # build + cache once before forking
    cfgs = [replace(base, name=f"{args.prefix}{slug(s)}", costs=SCENARIOS[s], seed=args.seed) for s in args.scenarios]
    if args.variant == "efficient":
        cfgs = [c.with_overrides(env={"features": "paper+bs", "action_mode": "residual_bs"}) for c in cfgs]
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        merged: dict[str, list[dict[str, object]]] = {}
        for r in ex.map(_run_one, cfgs, [not args.no_train] * len(cfgs)):
            merged |= r
    (Path(args.out) / f"{args.prefix}scenarios.json").write_text(json.dumps(merged, indent=2))
    _scenario_summary(Path(args.out), merged, args.prefix)


def _scenario_summary(out: Path, merged: dict[str, list[dict[str, object]]], prefix: str = "") -> None:
    from .evaluation.metrics import HedgeReport

    table = {k: [HedgeReport(**r) for r in v] for k, v in merged.items()}  # type: ignore[arg-type]
    plots.plot_scenario_bars(table, out / f"{prefix}scenario_comparison.png")
    md = "\n\n".join(format_table(v, k) for k, v in table.items())
    (out / f"{prefix}scenarios.md").write_text(md + "\n")
    print(md)


def cmd_lambda_sweep(args: argparse.Namespace) -> None:
    base = _base(args)
    load_datasets(base)
    cfgs = []
    for s in args.scenarios:
        for lam in args.lambdas:
            c = replace(base, name=f"{args.prefix}lambda/{slug(s)}_lam{slug(str(lam))}", costs=SCENARIOS[s], seed=args.seed)
            env = {"risk_aversion": lam}
            if args.variant == "efficient":
                env |= {"features": "paper+bs", "action_mode": "residual_bs"}
            cfgs.append(c.with_overrides(env=env))
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for cfg, res in zip(cfgs, ex.map(_run_one, cfgs)):
            reps = {r["strategy"]: r for r in next(iter(res.values()))}
            row: dict[str, object] = {"scenario": next(k for k, v in SCENARIOS.items() if v == cfg.costs), "lambda": cfg.env.risk_aversion}
            for key in ("mean", "std", "cost_s", "turnover_s", "cost_h", "turnover_h", "objective"):
                row[f"rl_{key}"] = reps["PPO (RL)"][key]
                row[f"dv_{key}"] = reps["Delta-Vega"][key]
            rows.append(row)
    out = Path(args.out)
    # reuse lambda = 1 runs from `dvhedge scenarios` (same variant/prefix) when present
    for s in args.scenarios:
        m = out / f"{args.prefix}{slug(s)}" / "metrics.json"
        if m.exists() and not any(r["scenario"] == s and r["lambda"] == 1.0 for r in rows):
            reps = {r["strategy"]: r for r in json.loads(m.read_text())}
            row = {"scenario": s, "lambda": 1.0}
            for key in ("mean", "std", "cost_s", "turnover_s", "cost_h", "turnover_h", "objective"):
                row[f"rl_{key}"] = reps["PPO (RL)"][key]
                row[f"dv_{key}"] = reps["Delta-Vega"][key]
            rows.append(row)
    (out / f"{args.prefix}lambda_sweep.json").write_text(json.dumps(rows, indent=2))
    plots.plot_risk_aversion(rows, out / f"{args.prefix}risk_aversion.png")  # type: ignore[arg-type]
    print(json.dumps(rows, indent=2))


def cmd_robustness(args: argparse.Namespace) -> None:
    """Out-of-model ('sim-to-sim') transfer: test a trained agent on other Heston regimes.

    Regimes span the 2018 SPX calibrations of the paper's Table 3; the agent never saw them.
    """
    run = Path(args.run)
    cfg = ExperimentConfig.load(run / "config.yaml")
    agent = PPOAgent(cfg)
    agent.load(run / "agent.pt")
    regimes = {
        "in-model (training)": cfg.heston,
        "SPX mean (Tab. 3)": HestonParams(kappa=4.10, theta=0.047, xi=1.235, v0=0.023, rho=-0.806),
        "calm (low v0, xi)": HestonParams(kappa=4.10, theta=0.0376, xi=0.371, v0=0.0012, rho=-0.70),
        "stressed (high v0, xi)": HestonParams(kappa=1.0, theta=0.0746, xi=2.0, v0=0.10, rho=-0.9),
        "high vol-of-vol": replace(cfg.heston, xi=1.6),
    }
    rows = []
    datasets = {}
    for regime, hp in regimes.items():
        data = build_episodes(hp, cfg.contract, args.n, cfg.sim.seed_test + 1, cache_dir=cfg.sim.cache_dir)
        datasets[regime] = data
        strategies = [PPOStrategy(agent), *benchmarks(cfg, practitioner=True)]
        res = evaluate_all(strategies, data, cfg.costs, cfg.env.risk_aversion)
        print(format_table([r.report for r in res.values()], regime))
        rows += [{"regime": regime, **r.report.as_dict()} for r in res.values()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "robustness.json").write_text(json.dumps(rows, indent=2))
    plots.plot_robustness(rows, out / "robustness.png")
    plots.plot_regime_paths(datasets, out / "regime_paths.png", steps_per_day=cfg.contract.steps_per_day)


# ------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="dvhedge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML ExperimentConfig (defaults = paper setup)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--iterations", type=int, help="override PPO iterations")
    ap.add_argument("--n-train", type=int, help="override training-set size")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("simulate")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=123)
    p.set_defaults(fn=cmd_simulate)

    sub.add_parser("benchmarks").set_defaults(fn=cmd_benchmarks)

    p = sub.add_parser("train")
    p.add_argument("--scenario", choices=list(SCENARIOS), default="1bp/1%")
    p.add_argument("--risk-aversion", type=float)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name")
    p.add_argument("--variant", choices=["paper", "efficient"], default="paper")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("scenarios")
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", choices=["paper", "efficient"], default="paper",
                   help="paper: raw state/absolute actions; efficient: + BS features, residual actions")
    p.add_argument("--prefix", default="", help="run-name prefix, e.g. 'efficient/'")
    p.add_argument("--no-train", action="store_true", help="evaluate existing agent.pt files only")
    p.set_defaults(fn=cmd_scenarios)

    p = sub.add_parser("lambda-sweep")
    p.add_argument("--scenarios", nargs="+", default=["1bp/1%", "1bp/5%", "5bp/5%"], choices=list(SCENARIOS))
    p.add_argument("--lambdas", nargs="+", type=float, default=[0.3, 1.0, 3.0])
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--variant", choices=["paper", "efficient"], default="paper")
    p.add_argument("--prefix", default="")
    p.set_defaults(fn=cmd_lambda_sweep)

    p = sub.add_parser("robustness")
    p.add_argument("--run", required=True, help="directory of a trained run (config.yaml + agent.pt)")
    p.add_argument("--n", type=int, default=5000)
    p.set_defaults(fn=cmd_robustness)

    args = ap.parse_args(argv)
    np.set_printoptions(precision=4, suppress=True)
    args.fn(args)


if __name__ == "__main__":
    main()
