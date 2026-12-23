"""Batched planar quadrotor with uncertain dynamics.

State   s = [x, z, theta, vx, vz, omega], target is always the origin.
Action  a in [-1, 1]^2, mapped to rotor thrust f_i = f_hover * (1 + a_i).

Each environment in the batch carries its own physical parameters, so a whole
robustness sweep runs as one tensor program.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

G = 9.81
DT = 0.02
MASS, INERTIA, ARM = 1.0, 0.01, 0.2
F_HOVER = MASS * G / 2  # thrust per rotor that hovers the nominal vehicle
WIND_DRAG = 0.30  # N per (m/s) of relative air speed

PARAM_NAMES = ("mass", "inertia", "gain_left", "gain_right", "motor_lag", "wind_x", "wind_z", "gust")
NOMINAL = dict(mass=1.0, inertia=1.0, gain_left=1.0, gain_right=1.0, motor_lag=0.05, wind_x=0.0, wind_z=0.0, gust=0.0)


@dataclass(frozen=True)
class Randomization:
    """Uniform ranges the training parameters are drawn from."""

    mass: tuple = (0.7, 1.5)
    inertia: tuple = (0.7, 1.5)
    gain_left: tuple = (0.85, 1.15)
    gain_right: tuple = (0.85, 1.15)
    motor_lag: tuple = (0.02, 0.12)
    wind_x: tuple = (-5.0, 5.0)
    wind_z: tuple = (-2.0, 2.0)
    gust: tuple = (0.0, 2.0)


class PlanarQuadrotor:
    obs_dim = 9
    act_dim = 2

    def __init__(
        self,
        n: int,
        horizon: int = 300,
        randomization: Randomization | None = None,
        seed: int = 0,
        params: dict | None = None,
    ):
        self.n, self.horizon, self.rand = n, horizon, randomization
        self.gen = torch.Generator().manual_seed(seed)
        self.p = {k: torch.full((n,), float(v)) for k, v in NOMINAL.items()}
        for k, v in (params or {}).items():
            if k not in self.p:
                raise KeyError(f"unknown parameter {k!r}, expected one of {PARAM_NAMES}")
            self.p[k] = torch.as_tensor(v, dtype=torch.float32).expand(n).clone()
        self.s = torch.zeros(n, 6)
        self.thrust = torch.zeros(n, 2)
        self.gust_v = torch.zeros(n, 2)
        self.prev_a = torch.zeros(n, 2)
        self.t = torch.zeros(n, dtype=torch.long)
        self.reset()

    # ------------------------------------------------------------------ reset
    def _uniform(self, lo, hi, shape):
        return lo + (hi - lo) * torch.rand(shape, generator=self.gen)

    def reset(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        idx = torch.arange(self.n) if mask is None else mask.nonzero().squeeze(1)
        k = len(idx)
        if k:
            if self.rand is not None:
                for name in PARAM_NAMES:
                    lo, hi = getattr(self.rand, name)
                    self.p[name][idx] = self._uniform(lo, hi, (k,))
            scale = torch.tensor([1.5, 1.5, 0.5, 1.0, 1.0, 1.0])
            self.s[idx] = self._uniform(-1.0, 1.0, (k, 6)) * scale
            self.thrust[idx] = F_HOVER
            self.gust_v[idx] = 0.0
            self.prev_a[idx] = 0.0
            self.t[idx] = 0
        return self.obs()

    def obs(self) -> torch.Tensor:
        x, z, th, vx, vz, om = self.s.unbind(1)
        return torch.stack(
            [x, z, torch.sin(th), torch.cos(th), vx / 3, vz / 3, om / 5, self.prev_a[:, 0], self.prev_a[:, 1]], dim=1
        )

    # ---------------------------------------------------------------- dynamics
    def _derivative(self, s, thrust, wind):
        _, _, th, vx, vz, om = s.unbind(1)
        m, inertia = MASS * self.p["mass"], INERTIA * self.p["inertia"]
        total = thrust.sum(1)
        ax = (-total * torch.sin(th) + WIND_DRAG * (wind[:, 0] - vx)) / m
        az = (total * torch.cos(th) + WIND_DRAG * (wind[:, 1] - vz)) / m - G
        dom = ARM * (thrust[:, 1] - thrust[:, 0]) / inertia
        return torch.stack([vx, vz, om, ax, az, dom], dim=1)

    def step(self, action: torch.Tensor):
        """Advance one control period. Returns obs, reward, crashed, timeout (no auto-reset)."""
        a = action.clamp(-1.0, 1.0)
        gain = torch.stack([self.p["gain_left"], self.p["gain_right"]], 1)
        command = F_HOVER * (1 + a) * gain
        alpha = 1 - torch.exp(-DT / self.p["motor_lag"]).unsqueeze(1)
        self.thrust = self.thrust + alpha * (command - self.thrust)

        # gusts: Ornstein-Uhlenbeck process, 0.5 s correlation time, stationary std = gust
        rho = float(torch.exp(torch.tensor(-DT / 0.5)))
        noise = torch.randn(self.n, 2, generator=self.gen) * self.p["gust"].unsqueeze(1)
        self.gust_v = rho * self.gust_v + (1 - rho**2) ** 0.5 * noise
        wind = torch.stack([self.p["wind_x"], self.p["wind_z"]], 1) + self.gust_v

        # RK4 with thrust and wind held over the period
        s, h = self.s, DT
        k1 = self._derivative(s, self.thrust, wind)
        k2 = self._derivative(s + h / 2 * k1, self.thrust, wind)
        k3 = self._derivative(s + h / 2 * k2, self.thrust, wind)
        k4 = self._derivative(s + h * k3, self.thrust, wind)
        self.s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.t += 1

        pos = self.s[:, :2].norm(dim=1)
        crashed = (pos > 6.0) | (self.s[:, 2].abs() > 1.6)
        cost = (
            0.45 * pos
            + 0.05 * self.s[:, 3:5].norm(dim=1)
            + 0.10 * self.s[:, 2].abs()
            + 0.02 * self.s[:, 5].abs()
            + 0.05 * (a - self.prev_a).pow(2).sum(1)
        )
        reward = 1.0 - cost.clamp(max=1.0) - 10.0 * crashed.float()
        self.prev_a = a
        return self.obs(), reward, crashed, self.t >= self.horizon
