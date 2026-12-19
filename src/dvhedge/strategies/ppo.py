"""Proximal Policy Optimization (Schulman et al., 2017) for the hedging MDP.

Actor-critic with separate MLPs (Table 6), clipped surrogate objective (eq. 9),
critic loss weight c_V (eq. 10), GAE advantages (eq. 7), no entropy bonus,
and early stopping with best-checkpoint restoration on a validation set.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from ..config import ExperimentConfig, PPOConfig
from ..env.hedging_env import ACT_DIM, BASE_OBS_DIM, BS_OBS_DIM, HedgingEnv
from ..market.dataset import EpisodeData
from .base import HedgeSchedule


def mlp(in_dim: int, hidden: Sequence[int], out_dim: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, gain=np.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
        d = h
    head = nn.Linear(d, out_dim)
    nn.init.orthogonal_(head.weight, gain=out_gain)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Gaussian policy over target holdings; actions are clipped to [h_l, h_u] by the env."""

    def __init__(self, cfg: PPOConfig, obs_dim: int, action_center: float = 0.5) -> None:
        super().__init__()
        self.actor = mlp(obs_dim, cfg.actor_hidden, ACT_DIM, out_gain=0.01)
        self.critic = mlp(obs_dim, cfg.critic_hidden, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), cfg.init_log_std))
        self.register_buffer("center", torch.full((ACT_DIM,), action_center))

    def dist(self, obs: torch.Tensor) -> Normal:
        return Normal(self.actor(obs) + self.center, self.log_std.exp().expand(obs.shape[0], ACT_DIM))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        d = self.dist(obs)
        return d.mean if deterministic else d.sample()


@dataclass
class TrainLog:
    rows: list[dict[str, float]] = field(default_factory=list)

    def add(self, **kw: float) -> None:
        self.rows.append(kw)

    def to_csv(self, path: str | Path) -> None:
        if not self.rows:
            return
        keys = sorted({k for r in self.rows for k in r})
        with open(path, "w") as fh:
            fh.write(",".join(keys) + "\n")
            for r in self.rows:
                fh.write(",".join(f"{r.get(k, float('nan')):.8g}" for k in keys) + "\n")


class PPOAgent:
    def __init__(self, cfg: ExperimentConfig, seed: int | None = None) -> None:
        self.cfg = cfg
        self.pcfg = cfg.ppo
        self.device = torch.device(cfg.ppo.device)
        self.seed = cfg.seed if seed is None else seed
        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)
        e = cfg.env
        self.obs_dim = BASE_OBS_DIM + (BS_OBS_DIM if e.features == "paper+bs" else 0)
        center = 0.0 if e.action_mode == "residual_bs" else 0.5 * (e.h_low + e.h_high)
        self.net = ActorCritic(cfg.ppo, self.obs_dim, action_center=center).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.ppo.lr, eps=1e-5)
        frictionless = cfg.costs.stock == 0.0 and cfg.costs.option == 0.0
        self.gamma = cfg.ppo.resolved_gamma(frictionless)
        self.log = TrainLog()

    # ------------------------------------------------------------- rollout
    def _rollout(self, env: HedgingEnv, idx: torch.Tensor) -> dict[str, torch.Tensor]:
        obs = env.reset(idx)
        n, b = env.n_steps, idx.numel()
        shapes: dict[str, tuple[int, ...]] = {"obs": (n, b, self.obs_dim), "act": (n, b, ACT_DIM), "logp": (n, b), "val": (n, b), "rew": (n, b)}
        buf = {k: torch.empty(s, device=self.device) for k, s in shapes.items()}
        pnl_tot = torch.zeros(b, device=self.device)
        with torch.no_grad():
            for i in range(n):
                d = self.net.dist(obs)
                a = d.sample()
                buf["obs"][i], buf["act"][i] = obs, a
                buf["logp"][i] = d.log_prob(a).sum(-1)
                buf["val"][i] = self.net.value(obs)
                obs, r, _, info = env.step(a)
                buf["rew"][i] = r
                pnl_tot += info["pnl"]
        buf["pnl_tot"] = pnl_tot
        return buf

    def _gae(self, rew: torch.Tensor, val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = rew.shape[0]
        adv = torch.zeros_like(rew)
        last = torch.zeros_like(rew[0])
        for i in reversed(range(n)):
            nxt = val[i + 1] if i + 1 < n else torch.zeros_like(val[0])   # V(s_n) := 0
            delta = rew[i] + self.gamma * nxt - val[i]
            last = delta + self.gamma * self.pcfg.gae_lambda * last
            adv[i] = last
        return adv, adv + val

    # -------------------------------------------------------------- update
    def _update(self, buf: dict[str, torch.Tensor]) -> dict[str, float]:
        adv, ret = self._gae(buf["rew"], buf["val"])
        flat = {"obs": buf["obs"].reshape(-1, self.obs_dim), "act": buf["act"].reshape(-1, ACT_DIM),
                "logp": buf["logp"].reshape(-1), "adv": adv.reshape(-1), "ret": ret.reshape(-1)}
        total = flat["obs"].shape[0]
        mb = min(self.pcfg.minibatch_size, total)
        stats: dict[str, float] = {"pi_loss": 0.0, "v_loss": 0.0, "kl": 0.0, "clipfrac": 0.0}
        n_upd = 0
        for _ in range(self.pcfg.epochs):
            perm = torch.randperm(total, device=self.device)
            kl_epoch = 0.0
            for start in range(0, total, mb):
                j = perm[start : start + mb]
                d = self.net.dist(flat["obs"][j])
                logp = d.log_prob(flat["act"][j]).sum(-1)
                ratio = (logp - flat["logp"][j]).exp()
                a = flat["adv"][j]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pi_loss = -torch.min(ratio * a, ratio.clamp(1 - self.pcfg.clip_eps, 1 + self.pcfg.clip_eps) * a).mean()
                v_loss = (self.net.value(flat["obs"][j]) - flat["ret"][j]).pow(2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pi_loss + self.pcfg.vf_coef * v_loss - self.pcfg.ent_coef * ent
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                # clip actor and critic separately: a joint norm lets the (large) critic gradient
                # shrink the actor's step towards Adam's epsilon and stall policy learning
                nn.utils.clip_grad_norm_([*self.net.actor.parameters(), self.net.log_std], self.pcfg.max_grad_norm)
                nn.utils.clip_grad_norm_(self.net.critic.parameters(), self.pcfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (logp - flat["logp"][j])).mean().item()
                    stats["clipfrac"] += ((ratio - 1).abs() > self.pcfg.clip_eps).float().mean().item()
                stats["pi_loss"] += pi_loss.item()
                stats["v_loss"] += v_loss.item()
                stats["kl"] += kl
                kl_epoch = kl
                n_upd += 1
            if self.pcfg.target_kl is not None and kl_epoch > 1.5 * self.pcfg.target_kl:
                break
        return {k: v / max(n_upd, 1) for k, v in stats.items()} | {"n_updates": float(n_upd)}

    # ------------------------------------------------------------ evaluate
    @torch.no_grad()
    def evaluate_env(self, env: HedgingEnv, idx: torch.Tensor | None = None) -> dict[str, float]:
        idx = torch.arange(env.n_pool, device=self.device) if idx is None else idx
        obs = env.reset(idx)
        pnl = torch.zeros(idx.numel(), device=self.device)
        rew = torch.zeros_like(pnl)
        lam = self.cfg.env.risk_aversion
        for _ in range(env.n_steps):
            obs, _, _, info = env.step(self.net.act(obs, deterministic=True))
            pnl += info["pnl"]
            rew += info["pnl"] - lam * info["pnl"] ** 2     # paper reward (eq. 35), whatever the training reward
        return {"val_reward": rew.mean().item(),
                "val_mean": pnl.mean().item(), "val_std": pnl.std().item(),
                "val_objective": (pnl.mean() - lam * pnl.var()).item()}

    def train(self, train_env: HedgingEnv, val_env: HedgingEnv | None = None,
              callback: Callable[[int, dict[str, float]], None] | None = None) -> TrainLog:
        p = self.pcfg
        best_score, best_state = -np.inf, None
        order = self.rng.permutation(train_env.n_pool)
        cursor = 0
        t0 = time.time()
        for it in range(1, p.iterations + 1):
            if cursor + p.batch_episodes > order.size:
                order, cursor = self.rng.permutation(train_env.n_pool), 0
            idx = torch.as_tensor(order[cursor : cursor + p.batch_episodes], device=self.device)
            cursor += p.batch_episodes
            frac = 1.0 - (it - 1) / p.iterations
            for g in self.opt.param_groups:
                g["lr"] = p.lr * frac
            buf = self._rollout(train_env, idx)
            stats = self._update(buf)
            row = {"iteration": float(it), "episodes": float(it * p.batch_episodes), "time_s": time.time() - t0,
                   "train_reward": (buf["rew"].sum(0) / self.cfg.env.reward_scale).mean().item(),
                   "train_pnl_std": buf["pnl_tot"].std().item(), "policy_std": self.net.log_std.exp().mean().item(), **stats}
            if val_env is not None and (it % p.eval_every == 0 or it == p.iterations):
                ev = self.evaluate_env(val_env)
                row |= ev
                if ev["val_objective"] > best_score:
                    best_score, best_state = ev["val_objective"], copy.deepcopy(self.net.state_dict())
                    row["best"] = 1.0
            self.log.add(**row)
            if callback is not None:
                callback(it, row)
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self.log

    # ---------------------------------------------------------------- io
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.net.state_dict(), "config": self.cfg.to_dict()}, path)

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ckpt["state_dict"])


@dataclass
class PPOStrategy:
    """Adapter exposing a trained agent through the common :class:`Strategy` interface."""

    agent: PPOAgent
    name: str = "PPO (RL)"

    @torch.no_grad()
    def schedule(self, data: EpisodeData) -> HedgeSchedule:
        cfg = self.agent.cfg
        env = HedgingEnv(data, cfg.contract, cfg.costs, cfg.env, cfg.heston, device=cfg.ppo.device)
        idx = torch.arange(data.n_episodes, device=env.device)
        obs = env.reset(idx)
        init_s, init_h = env.hold_s.cpu().numpy().astype(np.float64), env.hold_h.cpu().numpy().astype(np.float64)
        hs, hc = [], []
        for _ in range(env.n_steps):
            obs, _, _, info = env.step(self.agent.net.act(obs, deterministic=True))
            hs.append(info["hold"][:, 0].cpu().numpy())
            hc.append(info["hold"][:, 1].cpu().numpy())
        return HedgeSchedule(np.stack(hs, 1).astype(np.float64), np.stack(hc, 1).astype(np.float64), init_s, init_h)
