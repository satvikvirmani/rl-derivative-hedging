"""Dump one out-of-sample episode (PPO vs Delta-Vega) as JSON for the explainer figure on the project page."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from dvhedge.config import ExperimentConfig
from dvhedge.env.hedging_env import compute_pnl, delta_vega_holdings
from dvhedge.pipeline import load_datasets
from dvhedge.strategies.ppo import PPOAgent, PPOStrategy


def main(run_dir: str = "results/efficient/1bp-5pct", out: str = "docs/figure/episode.json") -> None:
    run = Path(run_dir)
    cfg = ExperimentConfig.load(run / "config.yaml")
    data = load_datasets(cfg).test
    ep = int(np.argsort(np.abs(data.spot[:, -1] - 100.0))[len(data.spot) // 3])
    agent = PPOAgent(cfg)
    agent.load(run / "agent.pt")
    sched = PPOStrategy(agent).schedule(data)
    dv_s, dv_h = delta_vega_holdings(data)
    rl = compute_pnl(data, sched.hold_s, sched.hold_h, sched.init_s, sched.init_h, cfg.costs)
    dv = compute_pnl(data, dv_s[:, 1:], dv_h[:, 1:], dv_s[:, 0], dv_h[:, 0], cfg.costs)
    spd = cfg.contract.steps_per_day
    idx = np.arange(0, data.spot.shape[1], spd)

    def cum(x: np.ndarray) -> list[float]:
        c = np.concatenate([[0.0], np.cumsum(x[ep])])
        return [round(float(v), 4) for v in c[idx]]

    hs = np.concatenate([[sched.init_s[ep]], sched.hold_s[ep]])
    hc = np.concatenate([[sched.init_h[ep]], sched.hold_h[ep]])
    payload = {
        "run": run.name, "episode": ep, "steps_per_day": int(spd),
        "cost_stock": cfg.costs.stock, "cost_option": cfg.costs.option,
        "spot": [round(float(v), 3) for v in data.spot[ep, idx]],
        "short_call": [round(float(v), 4) for v in data.c[ep, idx]],
        "hedge_call": [round(float(v), 4) for v in data.h[ep, idx]],
        "rl_s": [round(float(v), 4) for v in hs[idx]], "rl_h": [round(float(v), 4) for v in hc[idx]],
        "dv_s": [round(float(v), 4) for v in dv_s[ep, idx]], "dv_h": [round(float(v), 4) for v in dv_h[ep, idx]],
        "rl_cost": cum(rl.cost_s + rl.cost_h), "dv_cost": cum(dv.cost_s + dv.cost_h),
        "rl_pnl": cum(rl.pnl), "dv_pnl": cum(dv.pnl),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(payload))
    print("episode", ep, "days", len(idx), "rl cost", payload["rl_cost"][-1], "dv cost", payload["dv_cost"][-1],
          "rl pnl", payload["rl_pnl"][-1], "dv pnl", payload["dv_pnl"][-1])


if __name__ == "__main__":
    main(*sys.argv[1:])
