// Assembles docs/index.html: the hedging-bench figure (built by figure/build.mjs) plus the write-up and result figures.
//   node docs/figure/build.mjs && node docs/build-site.mjs
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { ISO_CSS } from "./figure/kit/iso-kit.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..");
const REPO = "https://github.com/satvikvirmani/rl-derivative-hedging";

const IMAGES = {
  "paths.png": "results/simulated_paths.png",
  "scenarios.png": "results/efficient/scenario_comparison.png",
  "episode.png": "results/efficient/1bp-5pct/episode.png",
  "pnl.png": "results/efficient/1bp-5pct/pnl_distribution.png",
  "policy.png": "results/efficient/1bp-5pct/policy_vs_model.png",
  "gap.png": "results/efficient/1bp-5pct/hedge_gap_heatmap.png",
  "training.png": "results/efficient/1bp-5pct/training_curves.png",
  "robustness.png": "results/robustness/robustness.png",
  "regimes.png": "results/robustness/regime_paths.png",
  "lambda.png": "results/efficient/risk_aversion.png",
  "paper-episode.png": "results/paper/1bp-1pct/episode.png",
};
mkdirSync(join(HERE, "img"), { recursive: true });
for (const [name, src] of Object.entries(IMAGES)) copyFileSync(join(ROOT, src), join(HERE, "img", name));

const card = readFileSync(join(HERE, "figure", "figure.html"), "utf8");
const script = readFileSync(join(HERE, "figure", "figure.js"), "utf8");

const fig = (src, alt, caption) =>
  `<figure class="shot"><img src="img/${src}" alt="${alt}" loading="lazy" width="1600"><figcaption>${caption}</figcaption></figure>`;

const SITE_CSS = `
*{box-sizing:border-box}
html{color-scheme:light}
body{margin:0;background:var(--anatomy-page);color:var(--anatomy-text);font:16px/1.65 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}
main{width:min(760px,100% - 32px);margin:56px auto 96px}
h1,h2,h3{color:var(--anatomy-strong);line-height:1.25;font-weight:600}
h1{font-size:30px;margin:0 0 12px;letter-spacing:-.01em}
h2{font-size:21px;margin:64px 0 12px}
h3{font-size:16px;margin:32px 0 8px}
p,li{max-width:68ch}
a{color:var(--anatomy-strong)}
.lede{font-size:18px;color:var(--anatomy-strong);opacity:.85}
.links{display:flex;gap:18px;flex-wrap:wrap;font:13px/1.4 var(--anatomy-mono);margin:18px 0 40px}
.links a{color:var(--anatomy-text)}
.cite{font-size:14px;border-left:2px solid var(--anatomy-faint);padding-left:14px;margin:20px 0}
table{border-collapse:collapse;width:100%;font:13px/1.45 var(--anatomy-mono);margin:16px 0 8px}
th,td{text-align:right;padding:6px 10px;border-bottom:1px solid var(--anatomy-faint)}
th:first-child,td:first-child{text-align:left}
th{color:var(--anatomy-strong);font-weight:600}
td.win{color:var(--anatomy-strong);font-weight:600}
.note{font-size:13px;color:var(--anatomy-muted)}
.shot{margin:24px 0}
.shot img{width:100%;height:auto;display:block;border-radius:10px;background:#fff;box-shadow:var(--anatomy-lift)}
.shot figcaption{font-size:13px;color:var(--anatomy-muted);margin-top:8px}
.wide{width:min(980px,100vw - 32px);margin-left:50%;transform:translateX(-50%)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}
@media (max-width:720px){.pair{grid-template-columns:1fr}}
pre{background:var(--anatomy-card);box-shadow:var(--anatomy-lift);border-radius:8px;padding:12px 14px;overflow-x:auto;font:13px/1.5 var(--anatomy-mono);color:var(--anatomy-strong)}
code{font-family:var(--anatomy-mono);font-size:.9em}
.iso-figure{margin:28px 0}
footer{margin-top:80px;font-size:13px;color:var(--anatomy-muted)}
`;

const body = `
<header>
  <h1>Delta-Vega hedging with deep reinforcement learning</h1>
  <p class="lede">A PPO agent learns to hedge a short option with stock and a longer-dated option, and to trade less when trading is expensive. This is a replication of a November 2026 paper, with code, trained agents and every result.</p>
  <p class="cite">M. Colombi, M. Di Francesco, P. Rossi. <em>Delta-Vega Hedging with Deep Reinforcement Learning: From Simulation to Reality</em>. arXiv:2611.32790, 24 Nov 2026.</p>
  <nav class="links"><a href="${REPO}">Code on GitHub</a><a href="https://arxiv.org/abs/2611.32790">Paper</a><a href="hedging-bench.html">Figure alone</a><a href="hedging-bench-dark.html">Figure, dark</a></nav>
</header>

<h2>The problem</h2>
<p>A desk has sold a call that expires in 60 trading days. If the stock moves, or if the market's view of volatility moves, the call's value changes and the desk loses or gains. The textbook answer holds two hedges. Stock offsets the first-order price risk (delta), and a 120-day call on the same stock offsets the volatility risk (vega). Under the Heston model you can compute exactly how much of each to hold. Rebalance to that every few hours and the P&L barely moves.</p>
<p>Trading costs change the picture. Each time the stock moves, the model hedge changes and the desk has to trade, paying a fee every time. Options are dear to trade: at 1bp on stock and 1% on the option, one unit of the 120-day call costs about five times as much to trade as one share. The model hedge ignores this and trades whenever the numbers say so.</p>
<p>The paper trains an agent with PPO to pick both holdings at each of 300 rebalancing dates (five a day). It maximises mean P&L minus λ times its variance, so it has to weigh a fee paid now against risk it would otherwise carry. It sees only prices, its own holdings and the times to expiry. It never sees the Heston parameters or the hidden variance, so the same policy could, in principle, run on market data.</p>

<h2>How the agent hedges, on one path</h2>
<p>The figure replays one test path the agent never saw in training, at 1bp on stock and 5% on the option. The two carriages are the agent's holdings, the posts on the rulers are the Delta-Vega model hedge, and the dial counts what each of them has paid in fees so far. Hover over the figure to move through the days, or focus it and use the arrow keys.</p>
${card}
<p>Watch the gap between each carriage and its post. When the stock drifts, the model hedge moves a little every day. The agent often waits and moves in larger steps, and in places it never trades all the way to the model's number. Over this path that saved 0.17 of fees (0.28 against 0.45). Here the saving did not pay off: the agent ended 0.19 behind on P&L. One path proves little either way, so the comparison that counts is over 10,000 paths, below.</p>

<h2>Results</h2>
<p>All numbers are in % of the initial stock price, on the same 10,000 test paths, with λ = 1. The objective is mean P&L minus variance; higher is better. "Efficient PPO" is our variant described further down. The paper's figures are the mean of four seeds; ours are one seed each.</p>
<table>
<thead><tr><th>Costs (stock / option)</th><th>Delta</th><th>Delta-Vega</th><th>Efficient PPO</th><th>Paper PPO</th><th>Paper Delta-Vega</th></tr></thead>
<tbody>
<tr><td>none</td><td>−4.906</td><td class="win">−0.021</td><td>−0.051</td><td>n/a</td><td>n/a</td></tr>
<tr><td>1bp / 1%</td><td>−5.003</td><td class="win">−0.208</td><td>−0.446</td><td>−0.26</td><td>−0.23</td></tr>
<tr><td>1bp / 5%</td><td>−5.003</td><td>−1.022</td><td class="win">−0.851</td><td>−0.51</td><td>−0.87</td></tr>
<tr><td>5bp / 5%</td><td>−5.403</td><td>−1.198</td><td class="win">−1.004</td><td>−0.56</td><td>−1.07</td></tr>
</tbody>
</table>
<p class="note">Bold marks the best of our three strategies in each row. Full tables, with turnover, costs and CVaR, are in the README.</p>
<p>The benchmarks reproduce closely. Our Delta-Vega hedge lands within about 10% of the paper's in every scenario (at 1bp/1%, mean −0.172 and std 0.191 against the paper's −0.170 and 0.249). The main claim also holds. Once option trades cost 5%, PPO beats the model hedge, and the gap grows with costs. It gets there the same way the paper's agent does: it trades about half as much of the option, spends 50 to 60% less on fees, and accepts a wider P&L spread. When trading is cheap the model hedge still wins, by more than in the paper.</p>
<div class="wide">${fig("scenarios.png", "Objective by cost scenario for each strategy", "Mean-variance objective by cost scenario (efficient agent). Higher is better.")}</div>
<div class="pair">
${fig("pnl.png", "Distribution of total P&L at 1bp/5%", "Total P&L over 10,000 test paths at 1bp/5%. PPO's spread is wider, but it sits to the right because it pays less in fees.")}
${fig("policy.png", "PPO holdings plotted against the model hedge", "PPO holdings against the Delta-Vega hedge at the same moment. Points off the diagonal are where the agent declines to trade all the way.")}
</div>
${fig("episode.png", "Spot, holdings and P&L on one test path", "The path from the figure above, as charts: spot and option prices, both holdings for every strategy, and cumulative P&L.")}
${fig("gap.png", "Heatmap of the PPO minus Delta-Vega holding by moneyness and time", "Where the agent departs from the model, by moneyness and time to expiry, averaged over the test set.")}

<h3>Markets it never saw</h3>
<p>We took the agent trained at 1bp/1% on one calibration and ran it, unchanged, on four other Heston regimes. The fair comparison is the hedge a desk would actually run, Black-Scholes Delta-Vega computed from implied vols. The agent beat it in all four: on the paper's SPX calibration (−0.291 against −0.505), in a stressed regime (−0.388 against −0.614), with high vol-of-vol (−0.436 against −0.527) and, narrowly, in a calm one (−0.195 against −0.201). In its own training regime the two are close (−0.445 against −0.410).</p>
<div class="wide">${fig("robustness.png", "Objective by regime", "Objective by regime, no retraining. The Heston Delta-Vega hedge knows the true model, so it is an upper bound, not a competitor.")}</div>
<div class="wide">${fig("regimes.png", "Simulated paths in five regimes", "Spot and variance paths in the five regimes.")}</div>

<h3>Risk aversion</h3>
<p>Raising λ makes the agent care more about variance. Its P&L spread falls every time (0.64, 0.57, 0.50 at 1bp/1%) and its trading climbs toward the model hedge's. At 5bp/5% it beats Delta-Vega for λ of 0.3 and 1, using 35 to 50% of the fees, and falls behind at λ = 3.</p>
${fig("lambda.png", "Ratios of PPO to Delta-Vega as risk aversion changes", "PPO divided by Delta-Vega for mean P&L, P&L std, costs and turnover, at λ of 0.3, 1 and 3. Below the dashed line PPO has less of it.")}

<h2>What we changed, and what did not work</h2>
<p>First we trained the agent exactly as the paper describes it. That agent fell short. It improves a lot on delta hedging, but at 1bp/1% it ends at −0.92 where the paper reports −0.26. Its holdings drift to the corners of the action box (no stock, a full unit of the option) and stay there. The policy is a Gaussian whose samples are clipped to [0, 1]. Once its mean leaves the box, a small change to the mean no longer changes the clipped action, so nothing pulls it back. The paper does not give the action parameterisation, minibatch size or exploration noise, and those are the likely gap.</p>
${fig("paper-episode.png", "Holdings of the paper-faithful agent stuck at the action bounds", "The paper-faithful agent at 1bp/1%: holdings pinned at the edges of the action box.")}
<p>The efficient variant keeps the paper's objective, data and observable-only inputs, and changes three things:</p>
<ul>
<li>It adds Black-Scholes implied vols, deltas and the practitioner Delta-Vega ratio to the state. All of them come from observed prices.</li>
<li>Its action is an adjustment of at most ±0.5 around the practitioner hedge, clipped to [0, 1]. A policy that outputs zero hedges like a desk would.</li>
<li>Training uses a lower-noise reward. In the risk-neutral simulator the expected P&L of a step is minus its costs, so the reward −costs − λ·P&L² has the same optimal policy as the paper's P&L − λ·P&L², with much less noise. Validation and test still score true P&L.</li>
</ul>
${fig("training.png", "Training curves of the efficient agent", "Validation reward and P&L std over training (efficient agent, 1bp/5%), with the benchmarks as horizontal lines.")}

<h2>Run it</h2>
<pre><code>pip install -e ".[dev]"
pytest -q
dvhedge scenarios --jobs 4 --variant efficient --prefix efficient/
dvhedge robustness --run results/efficient/1bp-1pct --out results/robustness</code></pre>
<p>The first run simulates and prices 51,000 Heston paths (about five minutes on four cores) and caches them. Training all four cost scenarios side by side took about 30 minutes on four CPU cores. The <a href="${REPO}#readme">README</a> lists every command, the full tables and the choices the paper leaves open.</p>
<p>The real-data part of the paper uses licensed SPX option quotes and is not repeated here.</p>

<footer>
<p>Figure drawn with the <a href="https://github.com/wheresryan22/anatomy">anatomy</a> kit (MIT). Charts and code in this repository.</p>
</footer>
`;

const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Delta-Vega hedging with deep reinforcement learning</title>
<meta name="description" content="A PPO agent that hedges a short option with stock and a longer-dated option under trading costs: a replication of Colombi, Di Francesco and Rossi (2026).">
<style>${ISO_CSS}${SITE_CSS}</style></head>
<body class="iso" data-theme="light"><main>${body}</main>
<script type="module">${script.replace(/<\/(script)/gi, "<\\/$1")}</script></body></html>`;
writeFileSync(join(HERE, "index.html"), html);
console.log("wrote", join(HERE, "index.html"));
