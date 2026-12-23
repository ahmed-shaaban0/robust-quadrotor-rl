"""Closed-loop evaluation under dynamics mismatch."""

from __future__ import annotations

import numpy as np
import torch

from .env import DT, PlanarQuadrotor

SUCCESS_RADIUS = 0.25  # m, mean distance to the target over the last second
SETTLE_STEPS = int(1.0 / DT)


@torch.no_grad()
def rollout(controller, params: dict, n: int = 256, horizon: int = 300, seed: int = 12345, record: bool = False):
    """Fly n episodes from the same random starts for every controller. A crashed vehicle stays crashed."""
    env = PlanarQuadrotor(n, horizon=horizon, params=params, seed=seed)
    controller.reset(n)
    alive = torch.ones(n, dtype=torch.bool)
    tail, traj = [], []
    for t in range(horizon):
        _, _, crashed, _ = env.step(controller.act(env))
        alive &= ~crashed
        if t >= horizon - SETTLE_STEPS:
            tail.append(env.s[:, :2].norm(dim=1))
        if record:
            traj.append(env.s.clone())
    err = torch.stack(tail).mean(0)
    err = torch.where(alive & err.isfinite(), err, torch.full_like(err, float("nan")))
    out = dict(
        success=float((alive & (err < SUCCESS_RADIUS)).float().mean()),
        crash=float((~alive).float().mean()),
        error=float(np.nanmedian(err.numpy())) if alive.any() else float("nan"),
    )
    if record:
        out["traj"] = torch.stack(traj)
    return out


SWEEPS = {
    "mass": [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.7, 1.85],
    "wind_x": [0.0, 1.5, 3.0, 5.0, 7.0, 9.0],
    "motor_lag": [0.02, 0.05, 0.08, 0.12, 0.16, 0.20],
    "gain_right": [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3],
}


def random_conditions(n: int, scale: float = 1.0, seed: int = 7) -> dict:
    """Joint parameter draws. scale=1 is the training distribution, scale>1 stretches it about nominal."""
    from .env import NOMINAL, PARAM_NAMES, Randomization

    gen = torch.Generator().manual_seed(seed)
    out = {}
    for name in PARAM_NAMES:
        lo, hi = getattr(Randomization(), name)
        c = NOMINAL[name]
        u = torch.rand(n, generator=gen)
        out[name] = c + scale * (lo + (hi - lo) * u - c)
    out["motor_lag"] = out["motor_lag"].clamp(min=0.01)
    out["mass"] = out["mass"].clamp(min=0.3)
    out["inertia"] = out["inertia"].clamp(min=0.3)
    return out


def bootstrap_ci(values, n_boot: int = 5000, level: float = 0.95, seed: int = 0):
    """Percentile bootstrap over training seeds."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(v, (n_boot, len(v))).mean(1)
    return float(v.mean()), *(float(q) for q in np.quantile(means, [(1 - level) / 2, (1 + level) / 2]))
