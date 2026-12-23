import numpy as np
import pytest
import torch

from quadrl.controllers import LQI, LQR, History, NeuralController, linear_model
from quadrl.env import DT, F_HOVER, G, PlanarQuadrotor, Randomization
from quadrl.evaluate import bootstrap_ci, rollout
from quadrl.ppo import PPOConfig, compute_gae, train


def at_rest(n=1, **params):
    env = PlanarQuadrotor(n, params=params)
    env.s[:] = 0
    return env


def test_nominal_hover_is_an_equilibrium():
    env = at_rest()
    for _ in range(100):
        env.step(torch.zeros(1, 2))
    assert env.s.abs().max() < 1e-4


def test_heavier_vehicle_falls_at_the_expected_rate():
    env = at_rest(mass=2.0)
    env.step(torch.zeros(1, 2))
    # hover thrust carries half the weight, so the net acceleration is -g/2
    assert env.s[0, 4].item() == pytest.approx(-G / 2 * DT, rel=1e-2)


def test_differential_thrust_rotates_and_wind_pushes():
    env = at_rest()
    env.step(torch.tensor([[-0.1, 0.1]]))
    assert env.s[0, 5] > 0
    env = at_rest(wind_x=5.0)
    env.step(torch.zeros(1, 2))
    assert env.s[0, 3] > 0


def test_linear_model_matches_simulator():
    """The matrices the LQR is designed on must agree with the nonlinear simulator near hover."""
    a, b = linear_model()
    env = at_rest(motor_lag=1e-6)
    s = torch.tensor([[0.0, 0.0, 0.01, 0.02, -0.01, 0.03]])
    u = torch.tensor([[0.01, -0.005]])
    env.s = s.clone()
    env.step(u)
    np.testing.assert_allclose(env.s.numpy()[0], a @ s.numpy()[0] + b @ u.numpy()[0], atol=2e-3)


def test_randomization_stays_in_range_and_differs_between_envs():
    r = Randomization()
    env = PlanarQuadrotor(500, randomization=r)
    assert env.p["mass"].min() >= r.mass[0] and env.p["mass"].max() <= r.mass[1]
    assert env.p["mass"].std() > 0


def test_unknown_parameter_is_rejected():
    with pytest.raises(KeyError):
        PlanarQuadrotor(1, params={"mas": 1.0})


def test_integral_action_removes_steady_state_error():
    heavy = dict(mass=1.15, motor_lag=0.02)
    lqr, lqi = rollout(LQR(r=20), heavy, n=64), rollout(LQI(r=50, q_int=2), heavy, n=64)
    assert lqi["error"] < 0.2 * lqr["error"]


def test_gae_matches_hand_computation():
    r = torch.tensor([[1.0], [1.0]])
    v, nv = torch.tensor([[0.5], [0.4]]), torch.tensor([[0.4], [0.3]])
    zero, end = torch.zeros(2, 1), torch.tensor([[0.0], [1.0]])
    adv = compute_gae(r, v, nv, zero, end, 0.9, 0.8)  # timeout: bootstrap from 0.3
    d1, d0 = 1 + 0.9 * 0.3 - 0.4, 1 + 0.9 * 0.4 - 0.5
    torch.testing.assert_close(adv.flatten(), torch.tensor([d0 + 0.72 * d1, d1]))
    adv = compute_gae(r, v, nv, end, end, 0.9, 0.8)  # crash: no bootstrap
    assert adv[1].item() == pytest.approx(1 - 0.4)


def test_history_window():
    h = History(2, 3, 4)
    h.reset(torch.ones(2, 3))
    h.push(torch.full((2, 3), 2.0))
    assert h.flat().shape == (2, 12)
    assert h.buf[0, -1, 0] == 2 and h.buf[0, 0, 0] == 1
    h.reset(torch.zeros(2, 3), torch.tensor([True, False]))
    assert h.buf[0].sum() == 0 and h.buf[1].sum() > 0


def test_training_is_reproducible():
    cfg = PPOConfig(n_envs=16, rollout=16, iterations=2, seed=3)
    (m1, c1), (m2, c2) = train(cfg), train(cfg)
    assert c1 == c2
    assert all(torch.equal(p, q) for p, q in zip(m1.parameters(), m2.parameters()))


def test_ppo_learns_to_approach_the_target():
    """Compare the trained policy with its own initialisation on the same start states."""
    cfg = PPOConfig(n_envs=256, rollout=64, iterations=25, seed=3)
    model, _ = train(cfg)
    fresh, _ = train(PPOConfig(n_envs=2, rollout=2, iterations=0, seed=3))

    def final_return(m):
        env, ctrl = PlanarQuadrotor(256, seed=11), NeuralController(m, 1, "")
        alive, total = torch.ones(256), torch.zeros(256)
        ctrl.reset(256)
        for _ in range(150):
            _, r, crashed, _ = env.step(ctrl.act(env))
            total += alive * r
            alive *= (~crashed).float()
        return total.mean().item()

    assert final_return(model) > final_return(fresh) + 20


def test_bootstrap_interval_contains_mean():
    m, lo, hi = bootstrap_ci([0.7, 0.8, 0.9])
    assert lo <= m <= hi
    assert F_HOVER * 2 == pytest.approx(G)
