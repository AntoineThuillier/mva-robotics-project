"""Poster figure: style reward vs samples (left) and strobe of the policies at v* = 4 m/s (right),
same height, white background, no empty margins, in outputs/heading/:
  heading_style_strobe.png         strobe of the 4 policies (Walk, Run, Locomotion, PPO only)
  heading_style_strobe_noppo.png   strobe without PPO only (3 rows): less tall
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


if __name__ == "__main__":
    make(STROBE_RUNS, "heading_style_strobe.png")
    make({r: v for r, v in STROBE_RUNS.items() if r != "ppo_heading"}, "heading_style_strobe_noppo.png")
