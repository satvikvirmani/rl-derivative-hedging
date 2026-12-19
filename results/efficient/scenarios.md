**efficient/frictionless**

| Strategy | Mean | Std | Asset cost | Asset turn. | Opt. cost | Opt. turn. | CVaR95 | Objective |
|---|---|---|---|---|---|---|---|---|
| Delta | -0.011 | 2.213 | 0.000 | 4.84 | 0.000 | 0.00 | 5.386 | -4.906 |
| Delta-Vega | +0.003 | 0.153 | 0.000 | 3.05 | 0.000 | 3.43 | 0.372 | **-0.021** |
| PPO (RL) | +0.004 | 0.234 | 0.000 | 4.10 | 0.000 | 4.28 | 0.511 | -0.051 |

**efficient/1bp-1pct**

| Strategy | Mean | Std | Asset cost | Asset turn. | Opt. cost | Opt. turn. | CVaR95 | Objective |
|---|---|---|---|---|---|---|---|---|
| Delta | -0.059 | 2.224 | 0.048 | 4.84 | 0.000 | 0.00 | 5.446 | -5.003 |
| Delta-Vega | -0.172 | 0.191 | 0.031 | 3.05 | 0.144 | 3.43 | 0.710 | **-0.208** |
| PPO (RL) | -0.123 | 0.568 | 0.025 | 2.41 | 0.112 | 2.58 | 1.379 | -0.446 |

**efficient/1bp-5pct**

| Strategy | Mean | Std | Asset cost | Asset turn. | Opt. cost | Opt. turn. | CVaR95 | Objective |
|---|---|---|---|---|---|---|---|---|
| Delta | -0.059 | 2.224 | 0.048 | 4.84 | 0.000 | 0.00 | 5.446 | -5.003 |
| Delta-Vega | -0.746 | 0.525 | 0.031 | 3.05 | 0.718 | 3.43 | 2.237 | -1.022 |
| PPO (RL) | -0.367 | 0.695 | 0.026 | 2.55 | 0.354 | 1.63 | 2.039 | **-0.851** |

**efficient/5bp-5pct**

| Strategy | Mean | Std | Asset cost | Asset turn. | Opt. cost | Opt. turn. | CVaR95 | Objective |
|---|---|---|---|---|---|---|---|---|
| Delta | -0.251 | 2.270 | 0.240 | 4.84 | 0.000 | 0.00 | 5.688 | -5.403 |
| Delta-Vega | -0.870 | 0.572 | 0.155 | 3.05 | 0.718 | 3.43 | 2.476 | -1.198 |
| PPO (RL) | -0.418 | 0.765 | 0.077 | 1.49 | 0.360 | 1.66 | 2.317 | **-1.004** |
