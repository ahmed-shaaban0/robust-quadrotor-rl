"""Evaluate every trained policy and the tuned classical controllers. Writes results/evaluation.json."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quadrl.controllers import LQI, LQI_GRID, LQR, LQR_GRID, NeuralController, tuning_score  # noqa: E402
from quadrl.evaluate import SWEEPS, bootstrap_ci, random_conditions, rollout  # noqa: E402
from quadrl.ppo import load  # noqa: E402

SCALES = [0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0]
LABELS = {"ppo_nominal": "PPO nominal", "ppo_dr": "PPO + DR", "ppo_dr_history": "PPO + DR + history"}


def score(controller):
    """All sweeps and joint disturbances for one controller."""
    torch.set_num_threads(1)
    sweeps = {p: [rollout(controller, {p: v})["success"] for v in values] for p, values in SWEEPS.items()}
    joint = [rollout(controller, random_conditions(2048, scale), n=2048) for scale in SCALES]
    return sweeps, joint


def try_gains(job):
    torch.set_num_threads(1)
    cls, gains = job
    return tuning_score(cls(**gains))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        controllers, gains, tuning = {}, {}, {}
        for cls, grid in ((LQR, LQR_GRID), (LQI, LQI_GRID)):
            s = list(pool.map(try_gains, [(cls, g) for g in grid]))
            best = max(range(len(grid)), key=s.__getitem__)
            controllers[cls.name], gains[cls.name] = [cls(**grid[best])], grid[best]
            tuning[cls.name] = [dict(gains=g, success=v) for g, v in zip(grid, s)]
            print(cls.name, grid[best], f"training-distribution success {s[best]:.3f}", flush=True)
        curves = {}
        for name, label in LABELS.items():
            for path in sorted((ROOT / "results" / "checkpoints").glob(f"{name}_s*.pt")):
                model, cfg, curve = load(path)
                controllers.setdefault(label, []).append(NeuralController(model, cfg.history, label))
                curves.setdefault(label, []).append([c["reward"] for c in curve])
        flat = [(label, c) for label, members in controllers.items() for c in members]
        scores = list(pool.map(score, [c for _, c in flat]))

    out = dict(gains=gains, tuning=tuning, scales=SCALES, sweep_values=SWEEPS, sweeps={}, joint={}, curves=curves)
    for label in controllers:
        mine = [s for (lab, _), s in zip(flat, scores) if lab == label]
        # lists are indexed [condition][training seed]
        out["sweeps"][label] = {p: [[m[0][p][i] for m in mine] for i in range(len(v))] for p, v in SWEEPS.items()}
        out["joint"][label] = {
            k: [[m[1][i][k] for m in mine] for i in range(len(SCALES))] for k in ("success", "crash", "error")
        }
        cells = [bootstrap_ci(v) for v in out["joint"][label]["success"]]
        print(
            f"{label:<20}" + "  ".join(f"x{s:g} {m:.2f} [{lo:.2f},{hi:.2f}]" for s, (m, lo, hi) in zip(SCALES, cells))
        )
    (ROOT / "results" / "evaluation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
