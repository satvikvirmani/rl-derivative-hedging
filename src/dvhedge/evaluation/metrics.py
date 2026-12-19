"""Out-of-sample hedging statistics (Table 1 of the paper, plus tail risk)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from ..config import CostConfig
from ..env.hedging_env import PnLBreakdown, compute_pnl
from ..market.dataset import EpisodeData
from ..strategies.base import HedgeSchedule, Strategy


@dataclass(frozen=True)
class HedgeReport:
    """All money quantities are in percent of S0 (S0 = 100, so price units == %)."""

    strategy: str
    mean: float
    std: float
    cost_s: float
    turnover_s: float
    cost_h: float
    turnover_h: float
    objective: float        # E[w] - lambda V[w]   (eq. 30)
    var95: float            # 95% Value-at-Risk of the loss
    cvar95: float           # 95% Conditional VaR (expected shortfall) of the loss
    skew: float

    def as_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass(frozen=True)
class StrategyResult:
    report: HedgeReport
    schedule: HedgeSchedule
    breakdown: PnLBreakdown

    @property
    def total_pnl(self) -> NDArray[np.float64]:
        return self.breakdown.total


def summarize(name: str, br: PnLBreakdown, risk_aversion: float) -> HedgeReport:
    w = br.total
    loss = -w
    var95 = float(np.quantile(loss, 0.95))
    cvar95 = float(loss[loss >= var95].mean())
    sd = float(w.std(ddof=1))
    skew = float(((w - w.mean()) ** 3).mean() / max(sd, 1e-12) ** 3)
    return HedgeReport(
        strategy=name, mean=float(w.mean()), std=sd,
        cost_s=float(br.cost_s.sum(1).mean()), turnover_s=float(br.turnover_s.sum(1).mean()),
        cost_h=float(br.cost_h.sum(1).mean()), turnover_h=float(br.turnover_h.sum(1).mean()),
        objective=float(w.mean() - risk_aversion * w.var(ddof=1)), var95=var95, cvar95=cvar95, skew=skew,
    )


def evaluate_strategy(strategy: Strategy, data: EpisodeData, costs: CostConfig, risk_aversion: float) -> StrategyResult:
    sch = strategy.schedule(data)
    br = compute_pnl(data, sch.hold_s, sch.hold_h, sch.init_s, sch.init_h, costs)
    return StrategyResult(summarize(strategy.name, br, risk_aversion), sch, br)


def evaluate_all(strategies: Iterable[Strategy], data: EpisodeData, costs: CostConfig, risk_aversion: float) -> dict[str, StrategyResult]:
    return {s.name: evaluate_strategy(s, data, costs, risk_aversion) for s in strategies}


COLUMNS: Sequence[tuple[str, str, str]] = (
    ("mean", "Mean", "{:+.3f}"), ("std", "Std", "{:.3f}"),
    ("cost_s", "Asset cost", "{:.3f}"), ("turnover_s", "Asset turn.", "{:.2f}"),
    ("cost_h", "Opt. cost", "{:.3f}"), ("turnover_h", "Opt. turn.", "{:.2f}"),
    ("cvar95", "CVaR95", "{:.3f}"), ("objective", "Objective", "{:+.3f}"),
)


def format_table(reports: Sequence[HedgeReport], title: str = "") -> str:
    """Markdown table in the layout of the paper's Table 1 (best objective in bold)."""
    best = max(r.objective for r in reports)
    head = "| Strategy | " + " | ".join(c[1] for c in COLUMNS) + " |"
    sep = "|---" * (len(COLUMNS) + 1) + "|"
    lines = [f"**{title}**", "", head, sep] if title else [head, sep]
    for r in reports:
        cells = []
        for key, _, fmt in COLUMNS:
            txt = fmt.format(getattr(r, key))
            cells.append(f"**{txt}**" if key == "objective" and r.objective == best else txt)
        lines.append(f"| {r.strategy} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
