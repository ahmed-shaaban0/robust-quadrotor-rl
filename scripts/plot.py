"""Draw every figure of the README from results/evaluation.json and the saved policies."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quadrl.evaluate import bootstrap_ci  # noqa: E402
from quadrl.style import AQUA, BLUE, INK, MAGENTA, MUTED, ORANGE, YELLOW, use  # noqa: E402

plt = use()
OUT = ROOT / "assets"
COLOR = {"PPO + DR + history": BLUE, "PPO nominal": ORANGE, "PPO + DR": AQUA, "LQR": YELLOW, "LQR + integral": MAGENTA}
MARK = {"PPO + DR + history": "o", "PPO nominal": "s", "PPO + DR": "^", "LQR": "D", "LQR + integral": "v"}
AXIS = {
    "mass": ("Mass (× nominal)", (0.7, 1.5)),
    "wind_x": ("Side wind (m/s)", (0, 5)),
    "motor_lag": ("Motor lag (s)", (0.02, 0.12)),
    "gain_right": ("Right rotor (× nominal)", (0.85, 1.15)),
}


def band(ax, x, runs, label):
    stats = np.array([bootstrap_ci(r) for r in runs])
    ax.plot(
        x,
        stats[:, 0],
        color=COLOR[label],
        marker=MARK[label],
        ms=6,
        mec="white",
        mew=1,
        label=label,
        clip_on=False,
        zorder=3,
    )
    if len(runs[0]) > 1:
        ax.fill_between(x, stats[:, 1], stats[:, 2], color=COLOR[label], alpha=0.13, lw=0)


def robustness(ev):
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.axvspan(0, 1, color="#f4f4f4", lw=0, zorder=0)
    ax.text(0.02, 0.03, "seen in training", color=MUTED, fontsize=9)
    ax.text(1.02, 0.03, "never seen", color=MUTED, fontsize=9)
    for label in COLOR:
        band(ax, ev["scales"], ev["joint"][label]["success"], label)
    ax.set(
        xlabel="Size of the combined disturbance (1 = edge of the training range)",
        ylabel="Success rate",
        ylim=(0, 1.02),
        xlim=(0, 2),
        title="All eight physical parameters disturbed at once",
    )
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(OUT / "robustness.png")


def sweeps(ev):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, (name, (title, span)) in zip(axes, AXIS.items()):
        ax.axvspan(*span, color="#f4f4f4", lw=0, zorder=0)
        for label in COLOR:
            band(ax, ev["sweep_values"][name], ev["sweeps"][label][name], label)
        ax.set(title=title, ylim=(0, 1.02))
    axes[0].set_ylabel("Success rate")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1))
    fig.savefig(OUT / "sweeps.png")


def learning(ev):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for label in ("PPO + DR + history", "PPO nominal", "PPO + DR"):
        c = np.array(ev["curves"][label])
        x = np.arange(1, c.shape[1] + 1)
        ax.plot(x, c.mean(0), color=COLOR[label], label=label)
        ax.fill_between(x, c.min(0), c.max(0), color=COLOR[label], alpha=0.13, lw=0)
    ax.set(xlabel="PPO iteration", ylabel="Reward per step", title="Training curves (mean and range over seeds)")
    ax.legend(loc="lower right")
    fig.savefig(OUT / "learning_curves.png")


def flight():
    """Side-by-side flight of two policies and both classical controllers from the same start in the same conditions."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    from quadrl.controllers import LQI, LQR, NeuralController
    from quadrl.evaluate import rollout
    from quadrl.ppo import load

    ev = json.loads((ROOT / "results" / "evaluation.json").read_text())
    ck = ROOT / "results" / "checkpoints"
    ctrl = {"LQR": LQR(**ev["gains"]["LQR"]), "LQR + integral": LQI(**ev["gains"]["LQR + integral"])}
    for name, label in (("ppo_nominal", "PPO nominal"), ("ppo_dr_history", "PPO + DR + history")):
        m, cfg, _ = load(ck / f"{name}_s0.pt")
        ctrl[label] = NeuralController(m, cfg.history, label)
    params = dict(mass=1.4, wind_x=4.0, gain_right=0.88, motor_lag=0.09, gust=1.0)
    runs = {k: rollout(c, params, n=1, seed=3, record=True)["traj"][:, 0].numpy() for k, c in ctrl.items()}

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.02, wspace=0.05)
    art = []
    for ax, (label, tr) in zip(axes, runs.items()):
        ax.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal", xticks=[], yticks=[])
        ax.set_title(label, fontsize=10)
        ax.plot(0, 0, marker="+", ms=14, mew=1.5, color=MUTED)
        (trail,) = ax.plot([], [], color=COLOR[label], lw=1.6, alpha=0.8)
        (body,) = ax.plot([], [], color=INK, lw=4)
        (rotors,) = ax.plot([], [], color=COLOR[label], lw=0, marker="o", ms=8)
        note = ax.text(0.5, 0.04, "", transform=ax.transAxes, ha="center", color=MUTED, fontsize=9)
        art.append((tr, trail, body, rotors, note, ax))
    fig.suptitle(
        "40 % heavier, 4 m/s side wind with gusts, one rotor 12 % weak, slow motors", fontsize=10, color=MUTED, y=0.99
    )

    def draw(k):
        for tr, trail, body, rotors, note, _ in art:
            bad = np.flatnonzero((np.abs(tr[:, 2]) > 1.6) | (np.hypot(tr[:, 0], tr[:, 1]) > 6))
            i = min(k, bad[0]) if len(bad) else k
            x, z, th = tr[i, :3]
            trail.set_data(tr[max(0, i - 80) : i + 1, 0], tr[max(0, i - 80) : i + 1, 1])
            c, s = 0.38 * np.cos(th), 0.38 * np.sin(th)
            body.set_data([x - c, x + c], [z - s, z + s])
            rotors.set_data(
                [x - c - 0.1 * np.sin(th), x + c - 0.1 * np.sin(th)],
                [z - s + 0.1 * np.cos(th), z + s + 0.1 * np.cos(th)],
            )
            note.set_text("crashed" if len(bad) and k >= bad[0] else f"{np.hypot(x, z):.2f} m from target")
        return []

    anim = FuncAnimation(fig, draw, frames=range(0, 300, 5), blit=False)
    anim.save(OUT / "flight.gif", writer=PillowWriter(fps=10), dpi=80)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ev = json.loads((ROOT / "results" / "evaluation.json").read_text())
    robustness(ev)
    sweeps(ev)
    learning(ev)
    flight()
