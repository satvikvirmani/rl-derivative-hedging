"""Typed configuration objects for the whole pipeline.

Every experiment is fully described by one :class:`ExperimentConfig`, which can
be loaded from / saved to YAML so runs are reproducible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml

TRADING_DAYS: int = 252

T = TypeVar("T")


@dataclass(frozen=True)
class HestonParams:
    """Heston (1993) risk-neutral dynamics (paper eqs. 15-16).

    dX = -v/2 dt + sqrt(v) dW^S,   dv = kappa (theta - v) dt + xi sqrt(v) dW^v,  d<W^S,W^v> = rho dt

    Defaults: the Euro Stoxx 50 calibration used in the paper's synthetic tests (Sec. 5.1).
    """

    s0: float = 100.0
    v0: float = 0.04
    kappa: float = 1.03
    theta: float = 0.08
    xi: float = 1.0
    rho: float = -0.65
    r: float = 0.0

    @property
    def feller_satisfied(self) -> bool:
        return 2.0 * self.kappa * self.theta >= self.xi**2


@dataclass(frozen=True)
class ContractConfig:
    """Short ATM target call and the longer-dated ATM hedging call (Sec. 5.1)."""

    strike: float = 100.0
    maturity_days: int = 60          # target option T, trading days
    hedge_strike: float = 100.0
    hedge_maturity_days: int = 120   # hedging option T~ > T
    steps_per_day: int = 5           # 5 rebalancing dates per day -> n = 300 steps


@dataclass(frozen=True)
class CostConfig:
    """Proportional costs of eq. (28): c on the asset, c~ on the hedging option."""

    stock: float = 1e-4              # c  = 1 BPS
    option: float = 0.01             # c~ = 1 %


@dataclass(frozen=True)
class EnvConfig:
    risk_aversion: float = 1.0       # lambda in reward P&L - lambda P&L^2 (eq. 35)
    h_low: float = 0.0               # action / holding bounds [h_l, h_u]^2 (eq. 34)
    h_high: float = 1.0
    reward_scale: float = 10.0       # positive rescaling for critic conditioning (policy-invariant)
    init_holdings: Literal["delta_vega", "zero"] = "delta_vega"
    # "pnl": paper reward P&L - lambda P&L^2 (eq. 35).
    # "martingale_cv": -costs - lambda P&L^2. Under the risk-neutral simulator S, C and C~ are
    # martingales, so E[P&L | s, a] = -costs and both rewards have the same conditional mean
    # (same Q-function, same optimal policy) - the CV version drops the zero-mean noise term.
    reward_mode: Literal["pnl", "martingale_cv"] = "martingale_cv"
    # "paper": state of eq. (31). "paper+bs": also the practitioner Black-Scholes implied vols and
    # Delta-Vega ratios, computed from the *observed* prices only (still model-free / transferable).
    features: Literal["paper", "paper+bs"] = "paper"
    # "absolute": action = target holdings (paper). "residual_bs": action = bounded adjustment
    # around the practitioner BS Delta-Vega hedge, H = clip(H_bs + width * u).
    action_mode: Literal["absolute", "residual_bs"] = "absolute"
    residual_width: float = 0.5


@dataclass(frozen=True)
class PPOConfig:
    """Appendix A, Table 6 ("Synthetic" column) unless marked otherwise."""

    actor_hidden: tuple[int, ...] = (128, 128)
    critic_hidden: tuple[int, ...] = (128, 128, 128, 128)
    lr: float = 3e-4
    clip_eps: float = 0.1
    vf_coef: float = 0.5
    gamma: float | None = None       # None -> 0.99, or 0 when frictionless (paper rule)
    gae_lambda: float = 0.99
    epochs: int = 25
    batch_episodes: int = 128
    iterations: int = 300
    # --- not specified in the paper (our choices) ---
    minibatch_size: int = 3840
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    init_log_std: float = -0.5
    target_kl: float | None = 0.02
    eval_every: int = 10             # validation for early stopping / best checkpoint
    device: str = "cpu"

    def resolved_gamma(self, frictionless: bool) -> float:
        if self.gamma is not None:
            return self.gamma
        return 0.0 if frictionless else 0.99


@dataclass(frozen=True)
class SimConfig:
    n_train_paths: int = 40_000
    n_test_paths: int = 10_000
    n_val_paths: int = 1_000
    seed_train: int = 7
    seed_val: int = 11
    seed_test: int = 2026
    substeps: int = 4                # Euler sub-steps per rebalancing interval
    quad_nodes: int = 160            # Gauss-Legendre nodes for Heston pricing
    cache_dir: str = "data_cache"


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "baseline"
    heston: HestonParams = field(default_factory=HestonParams)
    contract: ContractConfig = field(default_factory=ContractConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    seed: int = 0
    output_dir: str = "results"

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            yaml.safe_dump(_tuples_to_lists(self.to_dict()), fh, sort_keys=False)

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        with open(path) as fh:
            raw = yaml.safe_load(fh) or {}
        return _from_dict(cls, raw)

    def with_overrides(self, **sections: dict[str, Any]) -> "ExperimentConfig":
        """Return a copy with nested overrides, e.g. ``costs={"multiplier": 2}``."""
        updates: dict[str, Any] = {}
        for key, value in sections.items():
            current = getattr(self, key)
            updates[key] = replace(current, **value) if is_dataclass(current) and not isinstance(current, type) else value
        return replace(self, **updates)


def _tuples_to_lists(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _tuples_to_lists(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_tuples_to_lists(v) for v in obj]
    return obj


def _from_dict(cls: type[T], raw: dict[str, Any]) -> T:
    kwargs: dict[str, Any] = {}
    hints = {f.name: f for f in fields(cls)}  # type: ignore[arg-type,unused-ignore]
    for key, value in raw.items():
        if key not in hints:
            raise KeyError(f"Unknown config key '{key}' for {cls.__name__}")
        default = getattr(cls(), key)
        if is_dataclass(default) and isinstance(value, dict):
            kwargs[key] = _from_dict(type(default), value)
        elif isinstance(default, tuple) and isinstance(value, list):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    return cls(**kwargs)
