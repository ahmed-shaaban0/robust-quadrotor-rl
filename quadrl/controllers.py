"""Classical baselines (LQR, LQR with integral action) and the neural policy wrapper."""

from __future__ import annotations

import numpy as np
import torch
from scipy.linalg import solve_discrete_are

from .env import ARM, DT, F_HOVER, INERTIA, MASS, WIND_DRAG, G


def linear_model(dt: float = DT):
    """Nominal dynamics linearised at hover, discretised with forward Euler. Input: u = a in [-1, 1]^2."""
    a = np.zeros((6, 6))
    a[0, 3] = a[1, 4] = a[2, 5] = 1.0
    a[3, 2] = -G
    a[3, 3] = a[4, 4] = -WIND_DRAG / MASS
    b = np.zeros((6, 2))
    b[4] = F_HOVER / MASS
    b[5] = np.array([-1.0, 1.0]) * F_HOVER * ARM / INERTIA
    return np.eye(6) + dt * a, dt * b


def dlqr(a, b, q, r):
    p = solve_discrete_are(a, b, q, r)
    return np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)


def cap_position(s, reach):
    return torch.cat([s[:, :2].clamp(-reach, reach), s[:, 2:]], 1)


class LQR:
    """State feedback u = -K s, designed on the nominal model without motor lag.

    `reach` caps the position error the controller reacts to. Without the cap a distant
    target asks for an extreme tilt, which the linear model does not describe.
    """

    name = "LQR"

    def __init__(self, r: float = 2.0, reach: float = float("inf")):
        self.reach = reach
        a, b = linear_model()
        k = dlqr(a, b, np.diag([4.0, 4.0, 1.0, 0.5, 0.5, 0.05]), r * np.eye(2))
        self.k = torch.tensor(k, dtype=torch.float32)

    def reset(self, n):
        pass

    def act(self, env):
        return (-cap_position(env.s, self.reach) @ self.k.T).clamp(-1, 1)


class LQI:
    """LQR on the state augmented with the integral of the position error, with clamped anti-windup."""

    name = "LQR + integral"

    def __init__(self, r: float = 2.0, q_int: float = 2.0, reach: float = float("inf"), limit: float = 3.0):
        self.reach = reach
        a, b = linear_model()
        aug_a = np.eye(8)
        aug_a[:6, :6] = a
        aug_a[6, 0] = aug_a[7, 1] = DT
        aug_b = np.vstack([b, np.zeros((2, 2))])
        k = dlqr(aug_a, aug_b, np.diag([4.0, 4.0, 1.0, 0.5, 0.5, 0.05, q_int, q_int]), r * np.eye(2))
        self.k = torch.tensor(k, dtype=torch.float32)
        self.limit = limit
        self.integral = None

    def reset(self, n):
        self.integral = torch.zeros(n, 2)

    def act(self, env):
        s = cap_position(env.s, self.reach)
        self.integral = (self.integral + DT * s[:, :2]).clamp(-self.limit, self.limit)
        return (-torch.cat([s, self.integral], 1) @ self.k.T).clamp(-1, 1)


def tuning_score(controller, n: int = 1024):
    """Success rate on the RL agents' training distribution, used to pick the classical gains.

    The learned policies see that distribution during training, so the classical
    controllers get to use it too. Test conditions use other random seeds.
    """
    from .evaluate import random_conditions, rollout

    return rollout(controller, random_conditions(n, scale=1.0, seed=99), n=n, seed=99)["success"]


# episodes start within 1.5 m of the target, so a reach of 10 m means "no cap"
LQR_GRID = [dict(r=r, reach=d) for r in (0.02, 0.05, 0.1, 0.2, 0.5, 2, 10) for d in (0.25, 0.35, 0.5, 1.0, 10.0)]
LQI_GRID = [
    dict(r=r, q_int=q, reach=d) for r in (10, 20, 30, 40, 50, 100) for q in (0.5, 1, 2, 4, 8) for d in (0.5, 1.0, 10.0)
]


class History:
    """Rolling window of the last `length` observations, flattened. length=1 is a memoryless policy."""

    def __init__(self, n: int, obs_dim: int, length: int):
        self.buf = torch.zeros(n, length, obs_dim)

    def reset(self, obs, mask=None):
        if mask is None:
            self.buf[:] = obs.unsqueeze(1)
        else:
            self.buf[mask] = obs[mask].unsqueeze(1)

    def push(self, obs):
        self.buf = torch.cat([self.buf[:, 1:], obs.unsqueeze(1)], dim=1)

    def flat(self):
        return self.buf.flatten(1)


class NeuralController:
    """Deterministic (mean action) rollout of a trained policy."""

    def __init__(self, model, history: int, name: str):
        self.model, self.length, self.name = model.eval(), history, name
        self.hist = None

    def reset(self, n):
        self.hist = None

    @torch.no_grad()
    def act(self, env):
        obs = env.obs()
        if self.hist is None:
            self.hist = History(env.n, env.obs_dim, self.length)
            self.hist.reset(obs)
        else:
            self.hist.push(obs)
        return self.model.actor(self.hist.flat()).clamp(-1, 1)
