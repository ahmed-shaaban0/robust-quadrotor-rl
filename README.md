# Robust Quadrotor Control: PPO vs Tuned LQR

[![tests](https://github.com/ahmed-shaaban0/robust-quadrotor-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmed-shaaban0/robust-quadrotor-rl/actions/workflows/tests.yml)

*Self-study project, December 2026. The code was written with an AI coding assistant.*

Does a learned controller survive a wrong mass, wind, slow motors and a weak rotor better than a classical one that was tuned for the same conditions?

Everything is written from scratch in PyTorch: a batched planar quadrotor, PPO, and LQR baselines with and without integral action.

![Four controllers flying in the same hard conditions](assets/flight.gif)

*One example flight. The numbers below come from thousands.*

## Main result

![Success rate against disturbance size](assets/robustness.png)

Success means staying in the air and hovering within 25 cm of the target during the last second.

| Controller | Training range (×1) | ×1.5 | ×2 | Median error at ×1* |
|---|---|---|---|---|
| **PPO + DR + history** | **100 %** | **87 %** [85, 88] | **62 %** [61, 64] | **1.8 cm** |
| PPO + DR | 100 % | 85 % [83, 86] | 54 % [53, 56] | 4.4 cm |
| LQR + integral, tuned | 91 % | 57 % | 37 % | 7.4 cm |
| PPO trained on nominal physics only | 86 % [83, 88] | 49 % [47, 52] | 26 % [25, 28] | 14.9 cm |
| LQR, tuned | 71 % | 38 % | 21 % | 12.0 cm |

\* Over flights that did not crash.

2,048 random conditions per cell. Brackets: 95 % bootstrap interval over 5 training seeds. The LQR designs are deterministic, so they have none.

**What I learned**

1. **Randomisation matters more than learning.** PPO trained on perfect physics is *worse* than a tuned LQR with integral action. The advantage appears only when training includes the disturbances.
2. **Memory turns robustness into precision.** Seeing the last ten observations lets the policy infer the wind and the mass it is fighting, and cut the hover error from 4.4 to 1.8 cm.
3. **Randomisation can hide a weakness.** With motors slower than any seen in training (0.16 s lag), PPO + DR succeeds in 7 % of flights, below the 69 % of the nominal policy. Adding history brings it to 97 %.
4. **Everyone has a limit.** At 0.20 s lag every controller fails.

![One disturbance at a time](assets/sweeps.png)

## Is the comparison fair?

- **Same information.** LQR gains were chosen by grid search on the same disturbance distribution that PPO trains on (35 settings for LQR, 90 for LQR + integral).
- **Same limits.** The position error seen by LQR is capped, because an uncapped linear controller flips over when the target is far. The cap raised its tuning score from 62 to 70 %, and from 89 to 91 % with integral action.
- **Same flights.** All controllers face the same starts and physical parameters.

A stronger classical design, such as one that models the motor lag or model predictive control, could close part of the gap. I did not test it.

## The task

| Item | Value |
|---|---|
| State | Position, pitch, velocities (6 numbers), target at the origin |
| Action | Thrust of two rotors, 50 Hz |
| Simulation | RK4, first-order motor lag, aerodynamic drag, wind with random gusts |
| Randomised | Mass and inertia 0.7 to 1.5×, rotor strength ±15 %, motor lag 20 to 120 ms, wind up to 5 m/s, gusts |
| PPO | 512 parallel vehicles, 9.8 M steps per run, 8 to 13 minutes on one CPU core |

![Training curves](assets/learning_curves.png)

## Run it

```bash
pip install -r requirements.txt
pytest                                   # physics, LQR, GAE and learning tests
python scripts/evaluate.py               # uses the trained policies in results/checkpoints
python scripts/plot.py
python scripts/train.py --seeds 5        # train everything again, about 35 minutes on 5 cores
```

| File | Content |
|---|---|
| [`quadrl/env.py`](quadrl/env.py) | Batched simulator with a different physics in every environment |
| [`quadrl/ppo.py`](quadrl/ppo.py) | PPO with correct handling of crashes and time limits |
| [`quadrl/controllers.py`](quadrl/controllers.py) | LQR, LQR + integral, tuning, policy wrapper |
| [`quadrl/evaluate.py`](quadrl/evaluate.py) | Closed-loop tests and bootstrap intervals |

## Limitations

This is a planar model in simulation with perfect state estimates. A real vehicle adds a third dimension, sensor noise and delays.

## References

Schulman et al., *Proximal Policy Optimization Algorithms*, 2017 · Tobin et al., *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*, IROS 2017 · Peng et al., *Sim-to-Real Transfer of Robotic Control with Dynamics Randomization*, ICRA 2018
