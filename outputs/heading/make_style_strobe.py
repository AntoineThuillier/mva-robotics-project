"""Poster figure: style reward vs samples (left) and strobe of the policies at v* = 4 m/s (right),
same height, white background, no empty margins, in outputs/heading/:
  heading_style_strobe.png         strobe of the 4 policies (Walk, Run, Locomotion, PPO only)
  heading_style_strobe_noppo.png   strobe without PPO only (3 rows): less tall
  heading_style_strobe_3d.png      the same 3 rows rendered in 3D (MuJoCo), from the filmstrips of
                                   validation/poster_filmstrip.py --task heading (made when they exist)
  heading_style_strobe_3d_s<N>.png with --series N: the 3D figure for the runs of series N (series 6
                                   for the tasks without a run in series N), see outputs/heading/make_heading_3d.sh
Same data and drawing as make_figure.py (plot_style) and make_strobe.py (draw_strobe).
    .venv/bin/python outputs/heading/make_style_strobe.py"""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from make_figure import plot_style
from make_strobe import draw_strobe, RUNS as STROBE_RUNS

ROW_HEIGHT = 1.8                        # inches of figure height per strobe row


def make(strobe_runs, name):
    fig = plt.figure(figsize=(15, ROW_HEIGHT * len(strobe_runs)), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.4], wspace=0.06)
    plot_style(fig.add_subplot(gs[0]))
    right = gs[1].subgridspec(len(strobe_runs), 1, hspace=0.12)
    axes = [fig.add_subplot(right[i]) for i in range(len(strobe_runs))]
    draw_strobe(axes, strobe_runs)
    for ax in axes:
        ax.set_anchor("W")              # equal-aspect rows: stick them to the style plot, no gap
    fig.savefig(Path(__file__).parent / name, dpi=200, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


POSTER = Path(__file__).resolve().parents[1] / "poster"
T0, WINDOW = 5.0, 2.0                   # drawn window of the 3D filmstrips (same as make_strobe.py)


def make_3d(strobe_runs, name, v=4):
    """Same layout, right side = 3D filmstrips rendered by validation/poster_filmstrip.py (--task
    heading): outputs/poster/filmstrip_heading_<run>_v4.png, speed from the matching .npz."""
    import numpy as np
    from matplotlib.image import imread
    imgs = [imread(POSTER / f"filmstrip_heading_{r}_v{v}.png") for r in strobe_runs]
    fig = plt.figure(figsize=(15, ROW_HEIGHT * len(strobe_runs)), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.4], wspace=0.04)
    plot_style(fig.add_subplot(gs[0]), {r: (lab, c, None) for r, (lab, c) in strobe_runs.items()})
    right = gs[1].subgridspec(len(strobe_runs), 1, hspace=0.04)
    for i, (r, (lab, c)) in enumerate(strobe_runs.items()):
        ax = fig.add_subplot(right[i])
        ax.imshow(imgs[i]); ax.axis("off"); ax.set_anchor("W")
        rec = np.load(POSTER / f"filmstrip_heading_{r}_v{v}.npz")
        pos, d, dt = rec["body_pos"], rec["tar_dir"], float(rec["dt"])
        i0, i1 = round(T0 / dt), round((T0 + WINDOW) / dt)
        speed = (pos[i1, 0, :2] - pos[i0, 0, :2]) @ d / ((i1 - i0) * dt)
        ax.text(0.01, 0.95, f"{lab}: {speed:.1f} m/s", transform=ax.transAxes, va="top", fontsize=11,
                color=c, fontweight="bold")
    ax.text(0.5, -0.06, f"Same target speed $v^*$ = {v} m/s, one pose every 0.2 s, same scale for every row",
            transform=ax.transAxes, ha="center", va="top", fontsize=11)
    fig.savefig(Path(__file__).parent / name, dpi=200, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


TASKS = [("walk", "AMP Walk", "tab:orange"), ("run", "AMP Run", "tab:green"),
         ("locomotion", "AMP Locomotion", "tab:blue")]


def series_runs(series):
    """amp_<task>_<series> for each task, or amp_<task>_6 when that run does not exist (e.g. series 7
    and 8 only have Run); the label names the series when it is not 6."""
    runs = {}
    for task, lab, c in TASKS:
        r = f"amp_{task}_{series}"
        if not (ROOT_RL / r / "eval_policy.txt").exists():         # written after training only
            r = f"amp_{task}_6"
        s = r.rsplit("_", 1)[1]
        runs[r] = (lab if s == "6" else f"{lab} (series {s})", c)
    return runs


ROOT_RL = Path(__file__).resolve().parents[1] / "rl"

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--series", type=int, default=None,
                   help="only the 3D figure, with the runs of this series: heading_style_strobe_3d_s<N>.png")
    args = p.parse_args()
    if args.series is not None:
        make_3d(series_runs(args.series), f"heading_style_strobe_3d_s{args.series}.png")
    else:
        make(STROBE_RUNS, "heading_style_strobe.png")
        noppo = {r: v for r, v in STROBE_RUNS.items() if r != "ppo_heading"}
        make(noppo, "heading_style_strobe_noppo.png")
        if all((POSTER / f"filmstrip_heading_{r}_v4.png").exists() for r in noppo):
            make_3d(noppo, "heading_style_strobe_3d.png")
