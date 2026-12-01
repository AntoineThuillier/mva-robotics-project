"""Target Heading figures, as Fig. 4 of the article, in outputs/heading/:
  heading_fig4.png       both panels side by side, series 6 + PPO only
  heading_fig4_run7.png  the same with AMP Run from series 7 (disc_steps 32) instead of series 6
  heading_return.png     left panel alone: learning curves (normalized task return vs samples),
                         from outputs/rl/<run>/log.txt
  heading_speed.png      right panel alone: average speed vs target speed, one point per episode,
                         from outputs/rl/<run>/speed_vs_target.txt (validation/speed_vs_target.py output)
  heading_style.png      mean style reward r_S vs samples (AMP runs only), from outputs/rl/<run>/log.txt
    .venv/bin/python outputs/heading/make_figure.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
RUNS = {"amp_locomotion_6": ("AMP Locomotion", "tab:blue", "o"), "amp_walk_6": ("AMP Walk", "tab:orange", "*"),
        "amp_run_6": ("AMP Run", "tab:green", "^"), "ppo_heading": ("PPO only (no data)", "tab:gray", "s")}
RUNS_7 = {("amp_run_7" if r == "amp_run_6" else r): v for r, v in RUNS.items()}     # same order and styles


def read_log(r):
    tok = [t for l in open(ROOT / f"outputs/rl/{r}/log.txt") for t in l.split()]
    ncol = next(i for i, t in enumerate(tok) if t[0].isdigit())
    rows = np.array(tok[ncol:len(tok) // ncol * ncol], dtype=float).reshape(-1, ncol)
    return rows, {k: i for i, k in enumerate(tok[:ncol])}


def plot_return(a, runs=RUNS):
    for r, (lab, c, _) in runs.items():
        rows, ix = read_log(r)
        ls = "--" if r == "ppo_heading" else "-"
        a.plot(rows[:, ix["Samples"]], rows[:, ix["Test_Return"]] / 600, label=lab, color=c, ls=ls)
    a.set_xlabel("Samples"); a.set_ylabel("Task return (normalized)"); a.set_ylim(0, 1)
    a.set_title("Humanoid: Target Heading"); a.grid(alpha=0.3); a.legend(fontsize=8, loc="lower right")


def plot_speed(b, runs=RUNS):
    for r, (lab, c, mk) in runs.items():
        f = ROOT / f"outputs/rl/{r}/speed_vs_target.txt"
        if f.exists():
            v, s = np.loadtxt(f, unpack=True)
            b.scatter(v, s, marker=mk, s=22, label=lab, facecolors="none" if mk == "o" else c, edgecolors=c,
                      alpha=0.8, lw=0.9)
    b.plot([0, 5.5], [0, 5.5], color="gray", ls="--", lw=0.8)
    b.set_xlim(0, 5.5); b.set_ylim(0, 5.5); b.set_aspect("equal")
    b.set_xlabel("Target speed (m/s)"); b.set_ylabel("Average speed (m/s)")
    b.set_title("Humanoid: Target Heading"); b.grid(alpha=0.3); b.legend(fontsize=8, loc="upper left")


def plot_style(a, runs=RUNS):
    for r, (lab, c, _) in runs.items():
        if r == "ppo_heading":
            continue                                    # no discriminator, no style reward
        rows, ix = read_log(r)
        a.plot(rows[:, ix["Samples"]], rows[:, ix["Style_Reward_Mean"]], label=lab, color=c)
    a.set_xlabel("Samples"); a.set_ylabel("Style reward $r_S$ (mean)"); a.set_ylim(0, 1)
    a.set_title("Humanoid: Target Heading"); a.grid(alpha=0.3); a.legend(fontsize=8, loc="upper right")


def fig4(runs, name):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    plot_return(a, runs); plot_speed(b, runs)
    fig.tight_layout(); fig.savefig(OUT / name, dpi=150); plt.close(fig)


def single(plot, size, name):
    fig, a = plt.subplots(figsize=size)
    plot(a)
    fig.tight_layout(); fig.savefig(OUT / name, dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig4(RUNS, "heading_fig4.png")
    fig4(RUNS_7, "heading_fig4_run7.png")
    single(plot_return, (6.8, 4.2), "heading_return.png")
    single(plot_speed, (4.6, 4.6), "heading_speed.png")
    single(plot_style, (6.8, 4.2), "heading_style.png")
