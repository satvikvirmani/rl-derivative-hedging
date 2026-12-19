"""Publication-style figures (matplotlib, static PNG).

Colour follows the *entity*, never its rank: every strategy keeps the same hue in
every figure. The categorical slots are a CVD-validated palette (blue, orange,
aqua, violet, magenta); magnitudes use a single-hue blue ramp; signed deviations
use a blue<->red diverging ramp with a grey midpoint.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from numpy.typing import NDArray
from scipy.stats import gaussian_kde

from ..evaluation.metrics import HedgeReport, StrategyResult
from ..market.dataset import EpisodeData

# ------------------------------------------------------------------ palette
SERIES: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#f2a600", "#008a17", "#ec4647")
STRATEGY_COLORS: dict[str, str] = {
    "PPO (RL)": SERIES[0], "Delta-Vega": SERIES[1], "Delta": SERIES[2],
    "BS Delta-Vega": SERIES[3], "BS Delta": SERIES[4], "No hedge": "#8a8a8a",
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_RAMP = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#1b64be", "#84b9f3", "#efefef", "#f29a9a", "#c42f30"])


def color_of(name: str) -> str:
    return STRATEGY_COLORS.get(name, SERIES[5])


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "axes.linewidth": 0.8,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
    })


def _save(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


# ----------------------------------------------------------- simulations
def plot_simulated_paths(data: EpisodeData, path: str | Path, n_show: int = 60, steps_per_day: int = 5) -> Path:
    """Multi-colour fan of simulated market paths; each path is coloured by its terminal spot."""
    apply_style()
    days = np.arange(data.n_steps + 1) / steps_per_day
    idx = np.arange(min(n_show, data.n_episodes))
    order = np.argsort(data.spot[idx, -1])
    colors = BLUE_RAMP(np.linspace(0.15, 1.0, idx.size))
    panels: list[tuple[str, NDArray[np.float32], str]] = [
        ("Underlying $S_t$", data.spot, "price"),
        (r"Instantaneous volatility $\sqrt{\nu_t}$ (latent)", np.sqrt(data.var), "vol"),
        ("Target call $C_t$ (T = 60d)", data.c, "price"),
        ("Hedging call $\\tilde C_t$ ($\\tilde T$ = 120d)", data.h, "price"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(hspace=0.42, wspace=0.18)
    for ax, (title, arr, _) in zip(axes.flat, panels):
        q = np.quantile(arr, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
        ax.fill_between(days, q[0], q[4], color="#cce3fd", alpha=0.55, lw=0, label="5–95% band")
        ax.fill_between(days, q[1], q[3], color="#9dc8f7", alpha=0.6, lw=0, label="25–75% band")
        for c, j in zip(colors, idx[order]):
            ax.plot(days, arr[j], color=c, lw=0.7, alpha=0.75)
        ax.plot(days, q[2], color=TEXT, lw=1.6, ls="--", label="median")
        ax.set_title(title, loc="left")
        ax.set_xlabel("trading days")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    sm = plt.cm.ScalarMappable(cmap=BLUE_RAMP, norm=plt.Normalize(float(data.spot[idx, -1].min()), float(data.spot[idx, -1].max())))
    cb = fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("terminal spot $S_T$ (path colour)")
    fig.suptitle(f"Heston market simulation — {data.n_episodes:,} episodes ({idx.size} shown)", x=0.02, ha="left", fontweight="bold")
    return _save(fig, path)


def plot_regime_paths(regimes: Mapping[str, EpisodeData], path: str | Path, n_show: int = 40, steps_per_day: int = 5) -> Path:
    """Small multiples, one categorical hue per market regime: spot (top row) and latent vol (bottom)."""
    apply_style()
    names = list(regimes)
    fig, axes = plt.subplots(2, len(names), figsize=(3.6 * len(names), 6.6), sharex=True, sharey="row")
    axes = np.atleast_2d(axes).reshape(2, len(names))
    for j, name in enumerate(names):
        d = regimes[name]
        col = SERIES[j % len(SERIES)]
        days = np.arange(d.n_steps + 1) / steps_per_day
        for row, arr in enumerate((d.spot, np.sqrt(d.var))):
            ax = axes[row, j]
            q = np.quantile(arr, [0.05, 0.5, 0.95], axis=0)
            ax.fill_between(days, q[0], q[2], color=col, alpha=0.12, lw=0)
            for k in range(min(n_show, d.n_episodes)):
                ax.plot(days, arr[k], color=col, lw=0.6, alpha=0.45)
            ax.plot(days, q[1], color=TEXT, lw=1.4, ls="--")
            if row == 0:
                ax.set_title(name, loc="left", color=TEXT)
            ax.set_xlabel("trading days" if row == 1 else "")
        axes[0, j].set_ylim(60, 140)
    axes[0, 0].set_ylabel("spot $S_t$")
    axes[1, 0].set_ylabel(r"latent vol $\sqrt{\nu_t}$")
    fig.suptitle("Market regimes used for the out-of-model test (band = 5–95%, dashed = median)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


# ------------------------------------------------------- single episode
def plot_episode(data: EpisodeData, results: Mapping[str, StrategyResult], episode: int, path: str | Path,
                 names: Sequence[str] = ("PPO (RL)", "Delta-Vega", "Delta"), title: str = "") -> Path:
    """Replicates Fig. 1 / Fig. 3: prices, both hedge legs and step P&L for one episode."""
    apply_style()
    steps = np.arange(data.n_steps + 1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    ax = axes[0, 0]
    ax.plot(steps, data.spot[episode], color=TEXT, lw=1.6, label="$S_i$ (left)")
    ax.set_ylabel("underlying")
    ax2 = ax.twinx()
    ax2.plot(steps, data.c[episode], color=SERIES[5], lw=1.4, label="$C_i$ (right)")
    ax2.plot(steps, data.h[episode], color=SERIES[6], lw=1.4, label=r"$\tilde C_i$ (right)")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax2.set_ylabel("option prices")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8, ncol=3)
    ax.set_title("Market observables", loc="left")
    for name in names:
        if name not in results:
            continue
        r = results[name]
        col = color_of(name)
        hs = np.concatenate([[r.schedule.init_s[episode]], r.schedule.hold_s[episode]])
        hc = np.concatenate([[r.schedule.init_h[episode]], r.schedule.hold_h[episode]])
        axes[0, 1].plot(steps, hs, color=col, lw=1.6, label=name)
        if np.any(hc != 0):
            axes[1, 0].plot(steps, hc, color=col, lw=1.6, label=name)
        axes[1, 1].plot(steps[1:], r.breakdown.pnl[episode], color=col, lw=1.1, alpha=0.9, label=name)
    axes[0, 1].set_title("Underlying holdings $H^S_i$", loc="left")
    axes[1, 0].set_title(r"Hedging-option holdings $H^{\tilde C}_i$", loc="left")
    axes[1, 1].set_title(r"Step profit-and-loss P&L$_i$ (% of $S_0$)", loc="left")
    for a in (axes[0, 1], axes[1, 0], axes[1, 1]):
        a.legend(fontsize=8)
        a.set_xlabel("timestep $i$")
    axes[1, 1].axhline(0, color=TEXT2, lw=0.8)
    fig.suptitle(title or f"Out-of-sample episode #{episode}", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


# ------------------------------------------------------- distributions
def plot_pnl_distribution(results: Mapping[str, StrategyResult], path: str | Path, title: str = "",
                          names: Sequence[str] = ("Delta", "Delta-Vega", "PPO (RL)"), clip: float = 4.0) -> Path:
    """Replicates Fig. 2 / Fig. 4: KDE of total P&L across the test set."""
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 5))
    grid = np.linspace(-clip, clip, 600)
    for name in names:
        if name not in results:
            continue
        w = results[name].total_pnl
        dens = gaussian_kde(w)(grid)
        col = color_of(name)
        rep = results[name].report
        ax.fill_between(grid, dens, color=col, alpha=0.12, lw=0)
        ax.plot(grid, dens, color=col, lw=2.0, label=f"{name}   mean {rep.mean:+.3f} · std {rep.std:.3f}")
    ax.set_xlabel("total P&L (% of $S_0$)")
    ax.set_ylabel("density")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(title or "Total profit-and-loss distribution (test set)", loc="left")
    return _save(fig, path)


def plot_training_curves(log_rows: Sequence[Mapping[str, float]], path: str | Path,
                         ref: Mapping[str, tuple[float, float]] | None = None, title: str = "") -> Path:
    """Replicates Fig. 8/9: validation mean episode reward and P&L std over training.

    ``ref`` maps a benchmark name to (mean episode reward, P&L std) on the same validation set.
    """
    apply_style()
    rows = [r for r in log_rows if "val_reward" in r]
    ep = np.array([r["episodes"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(ep, [r["val_reward"] for r in rows], color=color_of("PPO (RL)"), marker="o", ms=3, label="PPO (RL)")
    axes[1].plot(ep, [r["val_std"] for r in rows], color=color_of("PPO (RL)"), marker="o", ms=3, label="PPO (RL)")
    for name, (rew, sd) in (ref or {}).items():
        axes[0].axhline(rew, color=color_of(name), ls="--", lw=1.5, label=name)
        axes[1].axhline(sd, color=color_of(name), ls="--", lw=1.5, label=name)
    axes[0].set_title("Validation mean episode reward", loc="left")
    axes[1].set_title("Validation total-P&L std (% of $S_0$)", loc="left")
    for a in axes:
        a.set_xlabel("training episodes")
        a.legend(fontsize=8)
    lo = min(r["val_reward"] for r in rows)
    if ref:
        lo = min(lo, *[v[0] for v in ref.values()])
    axes[0].set_ylim(bottom=max(lo, -5 * abs(rows[-1]["val_reward"]) - 1e-3) * 1.05)
    fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def plot_policy_vs_model(results: Mapping[str, StrategyResult], path: str | Path, rl: str = "PPO (RL)", model: str = "Delta-Vega") -> Path:
    """Density of the learned hedge against the model hedge across all test states."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, leg, label in ((axes[0], "hold_s", "underlying $H^S$"), (axes[1], "hold_h", r"hedging option $H^{\tilde C}$")):
        x = getattr(results[model].schedule, leg).ravel()
        y = getattr(results[rl].schedule, leg).ravel()
        hb = ax.hexbin(x, y, gridsize=60, cmap=BLUE_RAMP, bins="log", mincnt=1, extent=(-0.05, 1.05, -0.05, 1.05))
        ax.plot([0, 1], [0, 1], color=SERIES[1], lw=1.5, ls="--", label="45° (PPO = model)")
        ax.set_xlabel(f"Heston Delta-Vega {label}")
        ax.set_ylabel(f"PPO {label}")
        corr = np.corrcoef(x, y)[0, 1]
        ax.set_title(f"{label}: corr {corr:.3f}", loc="left")
        ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(hb, ax=axes, shrink=0.8, label="log10 state count")
    return _save(fig, path)


def plot_hedge_gap_heatmap(data: EpisodeData, results: Mapping[str, StrategyResult], path: str | Path,
                           rl: str = "PPO (RL)", model: str = "Delta-Vega", bins: int = 24) -> Path:
    """Mean (PPO - Delta-Vega) option holding by moneyness and time: where does the agent deviate?"""
    apply_style()
    mny = np.log(data.spot[:, :-1] / 100.0).ravel()
    t = np.broadcast_to(np.arange(data.n_steps)[None, :], data.spot[:, :-1].shape).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, leg, label in ((axes[0], "hold_s", "$H^S$"), (axes[1], "hold_h", r"$H^{\tilde C}$")):
        gap = (getattr(results[rl].schedule, leg) - getattr(results[model].schedule, leg)).ravel()
        xe = np.linspace(0, data.n_steps, bins + 1)
        ye = np.linspace(np.quantile(mny, 0.01), np.quantile(mny, 0.99), bins + 1)
        s, _, _ = np.histogram2d(t, mny, bins=(xe, ye), weights=gap)
        n, _, _ = np.histogram2d(t, mny, bins=(xe, ye))
        m = np.where(n > 20, s / np.maximum(n, 1), np.nan)
        lim = np.nanmax(np.abs(m)) or 1.0
        im = ax.pcolormesh(xe, ye, m.T, cmap=DIVERGING, vmin=-lim, vmax=lim, shading="flat")
        ax.set_xlabel("timestep $i$")
        ax.set_ylabel("log-moneyness $\\ln(S_i/K)$")
        ax.set_title(f"mean PPO − Delta-Vega, {label}", loc="left")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    return _save(fig, path)


# ------------------------------------------------------- sweeps
def plot_scenario_bars(table: Mapping[str, Sequence[HedgeReport]], path: str | Path,
                       metrics: Sequence[tuple[str, str]] = (("objective", "Mean-variance objective"), ("std", "Total P&L std"),
                                                             ("mean", "Mean total P&L"), ("cost_h", "Option-leg cost"))) -> Path:
    """Grouped bars per cost scenario for each strategy (Table 1 at a glance)."""
    apply_style()
    scen = list(table)
    names = [r.strategy for r in table[scen[0]]]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.3 * len(metrics), 4.4))
    width = 0.8 / len(names)
    x = np.arange(len(scen))
    for ax, (key, label) in zip(np.atleast_1d(axes), metrics):
        for k, name in enumerate(names):
            vals = [next(r for r in table[s] if r.strategy == name).__getattribute__(key) for s in scen]
            ax.bar(x + (k - (len(names) - 1) / 2) * width, vals, width * 0.92, color=color_of(name), label=name)
        ax.set_xticks(x, [s.rsplit("/", 1)[-1] for s in scen], fontsize=8)
        ax.set_title(label, loc="left")
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return _save(fig, path)


def plot_risk_aversion(rows: Sequence[Mapping[str, float | str]], path: str | Path) -> Path:
    """Replicates Fig. 5: PPO metrics relative to Delta-Vega across lambda, one line per cost scenario."""
    apply_style()
    keys = (("mean", "Mean P&L (RL/DV)"), ("std", "P&L std (RL/DV)"), ("cost_s", "Asset cost (RL/DV)"),
            ("turnover_s", "Asset turnover (RL/DV)"), ("cost_h", "Option cost (RL/DV)"), ("turnover_h", "Option turnover (RL/DV)"))
    scen = sorted({str(r["scenario"]) for r in rows}, key=lambda s: [str(r["scenario"]) for r in rows].index(s))
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    for ax, (k, label) in zip(axes.flat, keys):
        for j, s in enumerate(scen):
            pts = sorted((float(r["lambda"]), float(r[f"rl_{k}"]) / float(r[f"dv_{k}"])) for r in rows if r["scenario"] == s)
            ax.plot(*zip(*pts), color=SERIES[j], marker="o", ms=5, label=s)
        ax.axhline(1.0, color=TEXT2, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("risk aversion $\\lambda$")
        ax.set_title(label, loc="left")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_robustness(rows: Sequence[Mapping[str, float | str]], path: str | Path) -> Path:
    """Objective / std of each strategy across out-of-model test regimes."""
    apply_style()
    regimes = list(dict.fromkeys(str(r["regime"]) for r in rows))
    names = list(dict.fromkeys(str(r["strategy"]) for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    width = 0.8 / len(names)
    x = np.arange(len(regimes))
    for ax, key, label in ((axes[0], "std", "Total P&L std (% of $S_0$)"), (axes[1], "objective", "Mean-variance objective")):
        for k, n in enumerate(names):
            vals = [next(float(r[key]) for r in rows if r["regime"] == g and r["strategy"] == n) for g in regimes]
            ax.bar(x + (k - (len(names) - 1) / 2) * width, vals, width * 0.92, color=color_of(n), label=n)
        ax.set_xticks(x, regimes, fontsize=8, rotation=15)
        ax.set_title(label, loc="left")
        ax.grid(axis="x", visible=False)
        ax.axhline(0, color=TEXT2, lw=0.8)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)
