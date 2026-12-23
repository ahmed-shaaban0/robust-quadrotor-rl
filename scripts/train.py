"""Train every PPO variant over several seeds, one process per run.

python scripts/train.py --seeds 5 --workers 5
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VARIANTS = {
    "ppo_nominal": dict(randomize=False, history=1),
    "ppo_dr": dict(randomize=True, history=1),
    "ppo_dr_history": dict(randomize=True, history=10),
}


def run(job):
    import torch

    from quadrl.ppo import PPOConfig, save, train

    torch.set_num_threads(1)
    name, seed, iterations = job
    t0 = time.time()
    cfg = PPOConfig(seed=seed, iterations=iterations, **VARIANTS[name])
    model, curve = train(cfg)
    path = ROOT / "results" / "checkpoints" / f"{name}_s{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, model, cfg, curve)
    return f"{name} seed {seed}: reward/step {curve[-1]['reward']:.3f} in {time.time() - t0:.0f}s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    jobs = [(v, s, args.iterations) for s in range(args.seeds) for v in VARIANTS]
    with ProcessPoolExecutor(args.workers) as pool:
        for line in pool.map(run, jobs):
            print(line, flush=True)
