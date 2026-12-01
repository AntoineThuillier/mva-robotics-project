"""Strobe figure in a "rendered" style (as the article's figures): each pose drawn as a mannequin
(capsules and spheres with the radii of data/assets/humanoid/humanoid.xml), side view, light
background, grey floor. Same recordings and window as make_strobe.py: outputs/heading/heading_strobe_render.png.
Reads outputs/rl/<run>/strobe_v4.npz (validation/strobe_policy.py output). Body positions only (no
rotations): the feet are drawn horizontal, the head and torso along the pelvis -> head direction.
    .venv/bin/python outputs/heading/make_strobe_render.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"amp_walk_6": ("AMP Walk", "tab:orange"), "amp_run_6": ("AMP Run", "tab:green"),
        "amp_locomotion_6": ("AMP Locomotion", "tab:blue"), "ppo_heading": ("PPO only (no data)", "tab:gray")}
V = 4
T0, WINDOW, STEP = 5.0, 2.0, 0.2
XMIN, XMAX, ZMIN, ZMAX = -0.6, V * WINDOW + 0.8, -0.12, 1.85

# body indices (MimicKit humanoid): 0 pelvis 1 torso 2 head | 3-5 right arm | 6-8 left arm | 9-11 right leg | 12-14 left leg
NEAR, FAR = "#8ea3bd", "#6c7f97"          # mannequin colors: near side (left), far side (right)
EDGE, LIGHT = "#3f4b5b", "#c9d6e6"
RIGHT = [(3, 4, .045), (4, 5, .04), (9, 10, .055), (10, 11, .05)]
LEFT = [(6, 7, .045), (7, 8, .04), (12, 13, .055), (13, 14, .05)]


def capsule(ax, p, q, r, color, k):
    """Thick round line of radius r (m), with outline and highlight; k = points per meter."""
    ax.plot(*zip(p, q), color=EDGE, lw=2 * r * k + 1.6, solid_capstyle="round", zorder=3)
    ax.plot(*zip(p, q), color=color, lw=2 * r * k, solid_capstyle="round", zorder=3)
    o = np.array([-0.25 * r, 0.3 * r])
    ax.plot(*zip(p + o, q + o), color=LIGHT, lw=0.6 * r * k, solid_capstyle="round", alpha=0.55, zorder=3)


def sphere(ax, c, r, color, k):
    capsule(ax, c, c + 1e-4, r, color, k)


def mannequin(ax, P, fwd, k):
    """P: (15, 2) side-view positions (x along the target direction, z up)."""
    up = P[2] - P[0]
    up = up / np.linalg.norm(up)
    for j in (11,):                                                       # far foot
        capsule(ax, P[j], P[j] + np.array([0.11 * fwd, -0.02]), .03, FAR, k)
    for a, b, r in RIGHT:
        capsule(ax, P[a], P[b], r, FAR, k)
    sphere(ax, P[5], .04, FAR, k)
    capsule(ax, P[0] + 0.07 * up, P[1] + 0.2 * up, .085, NEAR, k)          # pelvis -> chest
    sphere(ax, P[1] + 0.12 * up, .11, NEAR, k)
    capsule(ax, P[1] + 0.22 * up, P[6], .045, NEAR, k)                     # clavicle
    sphere(ax, P[2] + 0.175 * up, .095, NEAR, k)                           # head
    for a, b, r in LEFT:
        capsule(ax, P[a], P[b], r, NEAR, k)
    sphere(ax, P[8], .04, NEAR, k)
    capsule(ax, P[14], P[14] + np.array([0.11 * fwd, -0.02]), .03, NEAR, k)  # near foot


def floor(ax):
    ax.add_patch(Rectangle((XMIN, ZMIN), XMAX - XMIN, -ZMIN, color="#d9dde2", zorder=0))
    for x in np.arange(np.ceil(XMIN), XMAX, 0.5):
        ax.plot([x, x], [ZMIN, 0], color="#c4c9cf", lw=0.8, zorder=0)
    ax.plot([XMIN, XMAX], [0, 0], color="#b5bbc2", lw=1, zorder=0)
    ax.imshow(np.linspace(1, 0, 64)[:, None], extent=(XMIN, XMAX, 0, ZMAX), aspect="auto", zorder=-1,
              cmap=matplotlib.colors.LinearSegmentedColormap.from_list("bg", ["#ffffff", "#e8edf3"]))


def main():
    fig, axes = plt.subplots(len(RUNS), 1, figsize=(13, 2.55 * len(RUNS)), facecolor="white")
    for ax in axes:
        ax.set_xlim(XMIN, XMAX); ax.set_ylim(ZMIN, ZMAX); ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.07, hspace=0.12)
    fig.canvas.draw()
    for ax, (r, (lab, c)) in zip(axes, RUNS.items()):
        k = ax.get_window_extent().width / (XMAX - XMIN) * 72 / fig.dpi      # points per meter
        f = np.load(ROOT / f"outputs/rl/{r}/strobe_v{V}.npz")
        pos, d, dt = f["pos"], f["tar_dir"], float(f["dt"])
        i0, i1, di = round(T0 / dt), round((T0 + WINDOW) / dt), round(STEP / dt)
        x = (pos[..., :2] - pos[i0, 0, :2]) @ d
        z = pos[..., 2] - pos[i0:i1 + 1, [11, 14], 2].min() + 0.02             # feet on the floor
        floor(ax)
        for i in range(i0, i1 + 1, di):
            ax.add_patch(Ellipse((x[i, 0], 0.0), 0.45, 0.05, color="black", alpha=0.08, zorder=1))
            mannequin(ax, np.stack([x[i], z[i]], -1), 1.0, k)
        speed = (x[i1, 0] - x[i0, 0]) / (i1 - i0) / dt
        ax.text(XMIN + 0.08, ZMAX - 0.08, f"{lab}: {speed:.1f} m/s", va="top", fontsize=12, color=c,
                fontweight="bold", zorder=5)
    fig.text(0.5, 0.02, f"Same target speed $v^*$ = {V} m/s, one pose every {STEP:g} s, "
                        f"distance along the target direction (grid: 0.5 m)", ha="center", fontsize=11)
    fig.savefig(Path(__file__).parent / "heading_strobe_render.png", dpi=200, facecolor="white",
                bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    main()
