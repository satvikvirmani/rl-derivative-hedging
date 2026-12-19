"""Common interface: a strategy maps an episode dataset to a holdings schedule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..market.dataset import EpisodeData


@dataclass(frozen=True)
class HedgeSchedule:
    """``hold_*[:, i-1]`` = H_i held over (t_{i-1}, t_i]; ``init_*`` = H_0. Shapes (B, n) / (B,)."""

    hold_s: NDArray[np.float64]
    hold_h: NDArray[np.float64]
    init_s: NDArray[np.float64]
    init_h: NDArray[np.float64]


@runtime_checkable
class Strategy(Protocol):
    name: str

    def schedule(self, data: EpisodeData) -> HedgeSchedule: ...
