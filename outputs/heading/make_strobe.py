"""Strobe figure for the poster: side view of each Target Heading policy at the same target speed,
one pose every STEP s over WINDOW s, at the real distance covered: outputs/heading/heading_strobe.png.
Reads outputs/rl/<run>/strobe_v4.npz (validation/strobe_policy.py output).
    .venv/bin/python outputs/heading/make_strobe.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"amp_walk_6": ("AMP Walk", "tab:orange"), "amp_run_6": ("AMP Run", "tab:green"),
        "amp_locomotion_6": ("AMP Locomotion", "tab:blue"), "ppo_heading": ("PPO only (no data)", "tab:gray")}
V = 4                     # target speed of the recordings (m/s)
T0, WINDOW, STEP = 5.0, 2.0, 0.2      # s: start after the transient, length, time between poses


def draw_strobe(axes, runs=RUNS):
    """One row per run in `axes` (same length as runs)."""
    for ax, (r, (lab, c)) in zip(axes, runs.items()):
        f = np.load(ROOT / f"outputs/rl/{r}/strobe_v{V}.npz")
        pos, d, parents, dt = f["pos"], f["tar_dir"], f["parents"], float(f["dt"])
        i0, i1, di = round(T0 / dt), round((T0 + WINDOW) / dt), round(STEP / dt)
        x = (pos[..., :2] - pos[i0, 0, :2]) @ d          # distance along the target direction
        z = pos[..., 2]
        idx = list(range(i0, i1 + 1, di))
        for k, i in enumerate(idx):
            a = 0.25 + 0.75 * k / (len(idx) - 1)
            for j in range(1, len(parents)):
                ax.plot([x[i, parents[j]], x[i, j]], [z[i, parents[j]], z[i, j]], color=c, lw=1.6, alpha=a,
                        solid_capstyle="round")
        speed = (x[i1, 0] - x[i0, 0]) / (i1 - i0) / dt
        ax.text(0.005, 0.92, f"{lab}: {speed:.1f} m/s", transform=ax.transAxes, va="top", fontsize=10,
                color=c, fontweight="bold")
        ax.set_aspect("equal"); ax.set_ylim(0, 1.9); ax.set_xlim(-0.6, V * WINDOW + 0.8)
        ax.set_yticks([]); ax.spines[["left", "right", "top"]].set_visible(False)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel(f"Distance along the target direction (m), one pose every {STEP:g} s, "
                        f"target speed $v^*$ = {V} m/s")


if __name__ == "__main__":
    fig, axes = plt.subplots(len(RUNS), 1, figsize=(12, 2.45 * len(RUNS)), sharex=True)
    draw_strobe(axes)
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / "heading_strobe.png", dpi=200)
