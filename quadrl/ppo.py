"""Proximal Policy Optimization, written from scratch for the batched quadrotor."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from .controllers import History
from .env import PlanarQuadrotor, Randomization


@dataclass
class PPOConfig:
    n_envs: int = 512
    rollout: int = 64
    iterations: int = 300
    epochs: int = 5
    minibatches: int = 8
    lr: float = 7e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    hidden: int = 64
    history: int = 1
    randomize: bool = False
    seed: int = 0


def mlp(sizes, out_scale):
    layers = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        last = i == len(sizes) - 2
        nn.init.orthogonal_(lin.weight, out_scale if last else 2**0.5)
        nn.init.zeros_(lin.bias)
        layers += [lin] if last else [lin, nn.Tanh()]
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.actor = mlp([obs_dim, hidden, hidden, act_dim], 0.01)
        self.critic = mlp([obs_dim, hidden, hidden, 1], 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.7))

    def dist(self, x):
        return torch.distributions.Normal(self.actor(x), self.log_std.clamp(-3.0, 0.5).exp())

    def value(self, x):
        return self.critic(x).squeeze(-1)


def compute_gae(rewards, values, next_values, crashed, ended, gamma, lam):
    """Generalised advantage estimation on [T, N] tensors.

    `next_values` is the value of the true successor state (before any reset).
    A crash is terminal: no bootstrapping. A timeout is only a truncation: the
    successor value is kept, but the advantage does not leak across the reset.
    """
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (1 - crashed[t]) - values[t]
        last = delta + gamma * lam * (1 - ended[t]) * last
        adv[t] = last
    return adv


def train(cfg: PPOConfig, log=None):
    torch.manual_seed(cfg.seed)
    env = PlanarQuadrotor(cfg.n_envs, randomization=Randomization() if cfg.randomize else None, seed=cfg.seed + 1000)
    env.t = torch.randint(0, env.horizon, (cfg.n_envs,), generator=env.gen)  # decorrelate episode ends
    dim = env.obs_dim * cfg.history
    model = ActorCritic(dim, env.act_dim, cfg.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    hist = History(cfg.n_envs, env.obs_dim, cfg.history)
    hist.reset(env.obs())

    curve = []
    for it in range(cfg.iterations):
        for g in opt.param_groups:
            g["lr"] = cfg.lr * (1 - it / cfg.iterations)
        buf = {k: [] for k in ("x", "a", "logp", "v", "nv", "r", "crash", "end")}
        with torch.no_grad():
            for _ in range(cfg.rollout):
                x = hist.flat()
                d = model.dist(x)
                a = d.sample()
                obs, r, crashed, timeout = env.step(a)
                hist.push(obs)
                ended = crashed | timeout
                for k, v in zip(
                    buf,
                    (
                        x,
                        a,
                        d.log_prob(a).sum(-1),
                        model.value(x),
                        model.value(hist.flat()),
                        r,
                        crashed.float(),
                        ended.float(),
                    ),
                ):
                    buf[k].append(v)
                if ended.any():
                    hist.reset(env.reset(ended), ended)
        b = {k: torch.stack(v) for k, v in buf.items()}
        adv = compute_gae(b["r"], b["v"], b["nv"], b["crash"], b["end"], cfg.gamma, cfg.lam)
        ret = (adv + b["v"]).flatten()
        x, a, logp, adv = b["x"].flatten(0, 1), b["a"].flatten(0, 1), b["logp"].flatten(), adv.flatten()

        for _ in range(cfg.epochs):
            for mb in torch.randperm(len(x)).chunk(cfg.minibatches):
                d = model.dist(x[mb])
                ratio = (d.log_prob(a[mb]).sum(-1) - logp[mb]).exp()
                ad = (adv[mb] - adv[mb].mean()) / (adv[mb].std() + 1e-8)
                policy_loss = -torch.min(ratio * ad, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * ad).mean()
                value_loss = (model.value(x[mb]) - ret[mb]).pow(2).mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * d.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()

        steps = (it + 1) * cfg.n_envs * cfg.rollout
        curve.append(dict(steps=steps, reward=b["r"].mean().item(), crash_rate=b["crash"].mean().item()))
        if log and (it % 50 == 0 or it == cfg.iterations - 1):
            log(f"seed {cfg.seed} it {it:4d} steps {steps:>9,} reward/step {curve[-1]['reward']:.3f}")
    return model, curve


def save(path, model, cfg: PPOConfig, curve):
    torch.save(dict(state=model.state_dict(), cfg=asdict(cfg), curve=curve), path)


def load(path):
    ck = torch.load(path, weights_only=True)
    cfg = PPOConfig(**ck["cfg"])
    model = ActorCritic(PlanarQuadrotor.obs_dim * cfg.history, PlanarQuadrotor.act_dim, cfg.hidden)
    model.load_state_dict(ck["state"])
    return model.eval(), cfg, ck["curve"]
