# dvhedge: Delta-Vega hedging with deep reinforcement learning

A replication, in typed and tested Python, of

> M. Colombi, M. Di Francesco, P. Rossi (2026). *Delta-Vega Hedging with Deep Reinforcement Learning: From Simulation to Reality*. arXiv:2611.32790 [q-fin.CP], 24 Nov 2026.

A desk is short a 60-day at-the-money call. It can hedge with the stock and with a 120-day call on the same stock, and it pays to trade both. A PPO agent learns how much of each to hold at every rebalancing date, using only what a trader can see: prices, current holdings and times to expiry. The paper finds that PPO matches the Heston Delta-Vega hedge when trading is cheap and pulls ahead as costs rise. This repo rebuilds the synthetic half of the paper (sections 4, 5.1, 5.2 and appendix A), adds a variant that learns faster, and tests the trained agent on market regimes it never saw. The paper's real-data test uses licensed SPX quotes, so it is not repeated here.

The project page walks through one test episode on an interactive figure: [docs/index.html](docs/index.html) (served by GitHub Pages from `docs/`).

![Simulated Heston paths](results/simulated_paths.png)

## The setup

| Item | Value |
|---|---|
| Market | Heston with κ=1.03, ν̄=0.08, η=1.0, ν₀=0.04, ρ=−0.65, r=0, S₀=100 (the paper's Euro Stoxx 50 calibration, which violates the Feller condition) |
| Liability | short 1 ATM call, K=100, T=60 trading days |
| Hedging instruments | the stock S and an ATM call C̃ with T̃=120 days |
| Rebalancing | 5 dates a day, so n = 300 steps per episode; holdings start at the Delta-Vega hedge |
| Step P&L (eq. 28) | C_{i−1}−C_i + Hˢ_i ΔS_i + Hᶜ̃_i ΔC̃_i − c S_{i−1}\|ΔHˢ\| − c̃ C̃_{i−1}\|ΔHᶜ̃\| |
| Objective (eq. 30) | max E[w_n] − λ V[w_n] |
| State (eq. 31) | (S, C, C̃, Hˢ, Hᶜ̃, τ, τ̃); the latent variance is not observed |
| Action (eq. 33) | target holdings (Hˢ, Hᶜ̃) in [0,1]² |
| Reward (eq. 35) | P&L − λ P&L² (Kolm and Ritter, 2019) |
| PPO (table 6) | actor 128×128, critic 128×4, lr 3e-4, clip 0.1, c_V 0.5, γ=0.99 (0 without costs), λ_GAE 0.99, 25 epochs, 128 episodes per batch, 300 iterations, 40k training and 10k test episodes, best checkpoint kept |
| Benchmarks | Heston Delta and Delta-Vega (eqs. 17-18); practitioner Black-Scholes Delta and Delta-Vega (eqs. 20-21) |

Cost scenarios are written stock/option: 1bp/5% means 1 basis point on stock trades and 5% of the option price on option trades.

## Layout

```
├── pyproject.toml              # installable package with a `dvhedge` command
├── src/dvhedge/
│   ├── config.py               # frozen dataclass configs, saved and loaded as YAML
│   ├── market/heston.py        # full-truncation Euler simulator; Lewis pricer with the
│   │                           #   "little trap" CF, giving price, Delta and dC/dν in one pass
│   ├── market/dataset.py       # parallel simulation and pricing, .npz cache keyed by content,
│   │                           #   Black-Scholes features computed from observed prices
│   ├── env/hedging_env.py      # batched torch environment (eqs. 28, 31, 33-35) and vectorised P&L
│   ├── strategies/             # Strategy protocol, benchmark hedges, PPO agent
│   ├── evaluation/metrics.py   # table 1 metrics, CVaR, markdown tables
│   ├── viz/plots.py            # figures, one fixed colour per strategy
│   ├── pipeline.py             # data, training, evaluation, reports
│   └── cli.py                  # simulate | benchmarks | train | scenarios | lambda-sweep | robustness
├── tests/                      # pricer against BS, Monte Carlo and finite differences; env against the P&L formula
├── scripts/export_episode.py   # dumps one test episode for the project page
├── docs/                       # project page and the isometric figure that explains the hedge
└── results/                    # reports, metrics.json, figures and trained agents for every run
```

## Running it

```bash
pip install -e ".[dev]"
```

```bash
pytest -q
```

```bash
dvhedge simulate
```

```bash
dvhedge benchmarks
```

```bash
dvhedge scenarios --jobs 4 --prefix paper/
```

```bash
dvhedge scenarios --jobs 4 --variant efficient --prefix efficient/
```

```bash
dvhedge lambda-sweep --variant efficient --prefix efficient/ --lambdas 0.3 3 --jobs 4
```

```bash
dvhedge robustness --run results/efficient/1bp-1pct --out results/robustness
```

`simulate` draws the path fan above. `benchmarks` prints the Delta and Delta-Vega tables for every cost scenario. Each `scenarios` call trains one agent per scenario, which took about 30 minutes on 4 CPUs. The first command that needs data simulates and prices 40k + 1k + 10k episodes (about 5 minutes on 4 cores) and caches them in `data_cache/`. Every run writes `config.yaml`, `agent.pt`, `training_log.csv`, `metrics.json`, `report.md` and its figures to its own folder.

To rebuild the project page after retraining:

```bash
PYTHONPATH=src python scripts/export_episode.py
```

```bash
node docs/figure/build.mjs && node docs/build-site.mjs
```

## Checking the market layer

| Check | Result |
|---|---|
| Heston price as η → 0 against Black-Scholes | agrees to 1e-3 |
| Heston ATM 60-day call against a 200k-path Monte Carlo | 3.414 vs 3.427 ± 0.010 |
| Delta and variance-vega against finite differences | agree to 1e-4 and 0.3% |
| Hedging option price C̃₀ | 4.71 (paper: "≈ 4.7") |
| Heston Delta-Vega at 1bp/1%: mean / std / objective | −0.172 / 0.191 / −0.208 (paper: −0.170 / 0.249 / −0.23) |
| Delta-Vega option-leg cost at 1bp/1% | 0.144 (paper: 0.132) |

With the Feller condition violated, the variance often sits near zero. Close to expiry, with very little variance left, the characteristic function can decay too slowly for the quadrature. At those points the pricer falls back to Black-Scholes with the expected integrated Heston variance. Our Delta-only hedge has a wider P&L spread than the paper's (std 2.22 against 1.72). The paper does not say how it discretises the SDE, and that is the most likely reason.

## Results

All numbers are in % of S₀, on the same 10,000 test episodes, with λ = 1. Each cell is one training seed; the paper averages four.

### Paper-faithful agent

State from eq. 31, actions are absolute holdings, 300 iterations.

| Scenario | Strategy | Mean | Std | Asset cost | Asset turn. | Opt. cost | Opt. turn. | CVaR95 | Objective |
|---|---|---|---|---|---|---|---|---|---|
| 0 / 0 | Delta | -0.011 | 2.213 | 0.000 | 4.84 | 0.000 | 0.00 | 5.386 | -4.906 |
| 0 / 0 | Delta-Vega | +0.003 | 0.153 | 0.000 | 3.05 | 0.000 | 3.43 | 0.372 | -0.021 |
| 0 / 0 | PPO (RL) | +0.005 | 0.439 | 0.000 | 2.09 | 0.000 | 3.42 | 0.686 | -0.188 |
| 1bp / 1% | Delta | -0.059 | 2.224 | 0.048 | 4.84 | 0.000 | 0.00 | 5.446 | -5.003 |
| 1bp / 1% | Delta-Vega | -0.172 | 0.191 | 0.031 | 3.05 | 0.144 | 3.43 | 0.710 | -0.208 |
| 1bp / 1% | PPO (RL) | -0.078 | 0.917 | 0.010 | 0.93 | 0.074 | 1.72 | 1.668 | -0.920 |
| 1bp / 5% | Delta | -0.059 | 2.224 | 0.048 | 4.84 | 0.000 | 0.00 | 5.446 | -5.003 |
| 1bp / 5% | Delta-Vega | -0.746 | 0.525 | 0.031 | 3.05 | 0.718 | 3.43 | 2.237 | -1.022 |
| 1bp / 5% | PPO (RL) | -0.113 | 1.096 | 0.005 | 0.50 | 0.114 | 0.57 | 1.990 | -1.314 |
| 5bp / 5% | Delta | -0.251 | 2.270 | 0.240 | 4.84 | 0.000 | 0.00 | 5.688 | -5.403 |
| 5bp / 5% | Delta-Vega | -0.870 | 0.572 | 0.155 | 3.05 | 0.718 | 3.43 | 2.476 | -1.198 |
| 5bp / 5% | PPO (RL) | -0.157 | 1.225 | 0.011 | 0.20 | 0.139 | 0.60 | 2.458 | -1.657 |

The paper's table 1 (mean of four seeds) has these RL objectives: −0.26 at 1bp/1% (Delta-Vega −0.23), −0.51 at 1bp/5% (Delta-Vega −0.87) and −0.56 at 5bp/5% (Delta-Vega −1.07).

### Efficient agent

Same objective, same data, still only observable inputs. The changes are listed under "Choices the paper leaves open" below.

| Scenario | Strategy | Mean | Std | Asset cost | Asset turn. | Opt. cost | Opt. turn. | CVaR95 | Objective |
|---|---|---|---|---|---|---|---|---|---|
| 0 / 0 | Delta | -0.011 | 2.213 | 0.000 | 4.84 | 0.000 | 0.00 | 5.386 | -4.906 |
| 0 / 0 | Delta-Vega | +0.003 | 0.153 | 0.000 | 3.05 | 0.000 | 3.43 | 0.372 | -0.021 |
| 0 / 0 | PPO (RL) | +0.004 | 0.234 | 0.000 | 4.10 | 0.000 | 4.28 | 0.511 | -0.051 |
| 1bp / 1% | Delta | -0.059 | 2.224 | 0.048 | 4.84 | 0.000 | 0.00 | 5.446 | -5.003 |
| 1bp / 1% | Delta-Vega | -0.172 | 0.191 | 0.031 | 3.05 | 0.144 | 3.43 | 0.710 | -0.208 |
| 1bp / 1% | PPO (RL) | -0.123 | 0.568 | 0.025 | 2.41 | 0.112 | 2.58 | 1.379 | -0.446 |
| 1bp / 5% | Delta | -0.059 | 2.224 | 0.048 | 4.84 | 0.000 | 0.00 | 5.446 | -5.003 |
| 1bp / 5% | Delta-Vega | -0.746 | 0.525 | 0.031 | 3.05 | 0.718 | 3.43 | 2.237 | -1.022 |
| 1bp / 5% | PPO (RL) | -0.367 | 0.695 | 0.026 | 2.55 | 0.354 | 1.63 | 2.039 | -0.851 |
| 5bp / 5% | Delta | -0.251 | 2.270 | 0.240 | 4.84 | 0.000 | 0.00 | 5.688 | -5.403 |
| 5bp / 5% | Delta-Vega | -0.870 | 0.572 | 0.155 | 3.05 | 0.718 | 3.43 | 2.476 | -1.198 |
| 5bp / 5% | PPO (RL) | -0.418 | 0.765 | 0.077 | 1.49 | 0.360 | 1.66 | 2.317 | -1.004 |

![Objective by cost scenario](results/efficient/scenario_comparison.png)

![P&L distribution at 1bp/5%](results/efficient/1bp-5pct/pnl_distribution.png)

Each run folder under `results/efficient/` also has `episode.png` (the paper's figs. 1 and 3), `training_curves.png` (figs. 8 and 9), `policy_vs_model.png` and `hedge_gap_heatmap.png`.

![One test episode at 1bp/5%](results/efficient/1bp-5pct/episode.png)

### Regimes the agent never saw

The agent trained at 1bp/1% on one Heston calibration was run, without retraining, on four other regimes (5,000 episodes each). It is compared with the practitioner Black-Scholes Delta-Vega hedge, which is what a desk would actually run, and with the Heston Delta-Vega hedge, which knows the true parameters and the hidden variance and so serves as an upper bound.

| Regime | PPO (RL) | BS Delta-Vega | BS Delta | Heston Delta-Vega (knows the model) |
|---|---|---|---|---|
| in-model (training) | -0.445 | -0.410 | -3.355 | -0.206 |
| SPX mean (tab. 3) | -0.291 | -0.505 | -1.810 | -0.198 |
| calm (low v0, xi) | -0.195 | -0.201 | -0.291 | -0.233 |
| stressed (high v0, xi) | -0.388 | -0.614 | -6.301 | -0.135 |
| high vol-of-vol | -0.436 | -0.527 | -5.295 | -0.149 |

![Robustness across regimes](results/robustness/robustness.png)

### Risk aversion

Efficient agent, λ in {0.3, 1, 3}:

| Scenario | λ | PPO objective | Delta-Vega objective | PPO std | PPO / DV option cost | PPO / DV asset cost |
|---|---|---|---|---|---|---|
| 1bp/1% | 0.3 | -0.242 | -0.183 | 0.637 | 0.73 | 0.91 |
| 1bp/1% | 1 | -0.446 | -0.208 | 0.568 | 0.78 | 0.80 |
| 1bp/1% | 3 | -0.935 | -0.281 | 0.499 | 1.15 | 1.10 |
| 5bp/5% | 0.3 | -0.562 | -0.968 | 0.891 | 0.39 | 0.35 |
| 5bp/5% | 1 | -1.004 | -1.198 | 0.765 | 0.50 | 0.50 |
| 5bp/5% | 3 | -2.001 | -1.852 | 0.689 | 0.66 | 0.75 |

![Risk aversion sweep](results/efficient/risk_aversion.png)

### What we found

The market model and the benchmark hedges match the paper closely. The Delta-Vega hedge's mean, cost and objective come within about 10% of the paper's table 1 in every scenario, and Delta-Vega beats Delta by a wide margin even though each unit of the option leg costs about five times as much to trade.

The efficient agent reproduces the paper's main result. Once option trades cost 5%, PPO beats the Heston Delta-Vega hedge (1bp/5%: −0.851 against −1.022; 5bp/5%: −1.004 against −1.198), and the gap widens as costs rise. It wins the same way the paper's agent does: it trades about half as much of the option, spends 50 to 60% less on costs, and accepts a somewhat wider P&L spread. At 1bp/1% Delta-Vega is still better (−0.208 against −0.446). The paper reports near parity there (−0.23 against −0.26), so our agent leaves some variance reduction unclaimed.

The paper-faithful agent fell short of the paper in 300 iterations. It cuts the Delta hedge's P&L std by about 2.5 times and costs far less to run, but it ends at −0.92 at 1bp/1% where the paper reports −0.26. The training logs point to the clipped Gaussian action. The policy drifts into the corners of [0,1]² (Hˢ = 0, Hᶜ̃ = 1; see `results/paper/1bp-1pct/episode.png`), and once its mean leaves the box, clipping removes the gradient that would pull it back. The paper does not give its action parameterisation, minibatch size or exploration settings, so those are the likely gap. The efficient variant's residual actions avoid the problem.

Trained on one regime, the agent beats the practitioner BS Delta-Vega hedge in every regime it never saw: SPX-calibrated (−0.291 against −0.505), stressed (−0.388 against −0.614), high vol-of-vol (−0.436 against −0.527) and, narrowly, calm (−0.195 against −0.201). In the training regime the two are close (−0.445 against −0.410). The paper's section 5.3 also finds PPO's edge over the practitioner hedge concentrated in high-volatility episodes.

The practitioner Delta-Vega ratio V/Ṽ can blow up. In rare paths the hedging option's implied vol, and with it its vega, collapses, and one regime produced a turnover above 10⁵. The benchmark caps the ratio at 2.

Raising λ lowers PPO's P&L std every time (0.64, 0.57, 0.50 at 1bp/1%; 0.89, 0.77, 0.69 at 5bp/5%), and its costs and turnover climb toward the benchmark's: the agent pays for lower variance by trading more. At 5bp/5%, PPO beats Delta-Vega for λ up to 1 while spending 35 to 50% of its costs, then falls behind at λ = 3, where the paper still had PPO ahead. At 1bp/1% PPO trails Delta-Vega at every λ.

## Choices the paper leaves open

| Choice | Value | Reason |
|---|---|---|
| Training reward | `martingale_cv`: −costs − λP&L² | In the risk-neutral simulator S, C and C̃ are martingales, so E[P&L \| s,a] = −costs. This reward has the same conditional mean as eq. 35, so the same Q-function and optimal policy, with much less noise. `reward_mode: pnl` gives the literal eq. 35. Validation and test always score the true P&L. |
| Initial policy std | exp(−0.5) ≈ 0.61 | With σ = 0.22 learning was 5 times slower; σ = 1 (the SB3 default) was unstable. |
| Minibatch | 3,840 transitions (10 per epoch) | The paper does not give one. Smaller minibatches did not help per iteration. |
| Gradient clipping | 0.5, separately for actor and critic | |
| Observation scaling | fixed affine maps to O(1) | No running statistics, so the scaling carries over to new data unchanged. |
| Efficient variant | `features: paper+bs`, `action_mode: residual_bs` | Adds BS implied vols, Deltas and the practitioner Delta-Vega ratio, all computed from observed prices. The policy outputs an adjustment of at most ±0.5 around the practitioner hedge, clipped to [0,1]². The agent still never sees model parameters, so it could run on market data. |

## Limitations

- The paper's real-data test (section 5.3) is not repeated, because the SPX option quotes (DeltaNeutral) are licensed. `dvhedge robustness` runs a trained agent on unseen Heston regimes instead, including the mean 2018 SPX calibration from the paper's table 3, against practitioner BS hedges.
- One seed per configuration, and λ in {0.3, 1, 3} on two cost scenarios only. The paper uses four seeds and a finer grid. The limit was CPU time.
- In 300 iterations the paper-faithful agent stays well short of the paper's numbers (see above).

## Credits

The isometric figure on the project page is drawn with the [anatomy](https://github.com/wheresryan22/anatomy) kit (MIT), vendored in `docs/figure/kit/`.
