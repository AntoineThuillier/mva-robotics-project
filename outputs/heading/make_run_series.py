"""AMP Run, series 6 vs series 7 (disc_steps 8 vs 32): average speed vs target speed, one point per
episode, from outputs/rl/<run>/speed_vs_target.txt (validation/speed_vs_target.py output).
Writes outputs/heading/run_series_speed.png and run_series_return.png (task return and r_S vs samples, from log.txt).
    .venv/bin/python outputs/heading/make_run_series.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"amp_run_6": ("AMP Run, series 6 ($D$: 8 updates / iter.)", "tab:green", "^", "none"),
        "amp_run_7": ("AMP Run, series 7 ($D$: 32 updates / iter.)", "darkgreen", "^", "full")}

fig, ax = plt.subplots(figsize=(4.8, 4.8))
for r, (lab, c, mk, fill) in RUNS.items():
    v, s = np.loadtxt(ROOT / f"outputs/rl/{r}/speed_vs_target.txt", unpack=True)
    ax.scatter(v, s, marker=mk, s=24, label=lab, facecolors=c if fill == "full" else "none", edgecolors=c,
               alpha=0.85, lw=0.9)
ax.plot([0, 5.5], [0, 5.5], color="gray", ls="--", lw=0.8)
ax.set_xlim(0, 5.5); ax.set_ylim(0, 5.5); ax.set_aspect("equal")
ax.set_xlabel("Target speed (m/s)"); ax.set_ylabel("Average speed (m/s)")
ax.set_title("Humanoid: Target Heading, Run dataset"); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(Path(__file__).parent / "run_series_speed.png", dpi=150)


def log(r):
    tok = [t for l in open(ROOT / f"outputs/rl/{r}/log.txt") for t in l.split()]
    n = next(i for i, t in enumerate(tok) if t[0].isdigit())
    ix = {k: i for i, k in enumerate(tok[:n])}
    return np.array(tok[n:len(tok) // n * n], dtype=float).reshape(-1, n), ix


# normalized task return and style reward vs samples: outputs/heading/run_series_return.png
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.0))
for r, (lab, c, _, fill) in RUNS.items():
    rows, ix = log(r)
    ls = "-" if fill == "full" else "--"
    a.plot(rows[:, ix["Samples"]], rows[:, ix["Test_Return"]] / 600, color=c, ls=ls, label=lab)
    b.plot(rows[:, ix["Samples"]], rows[:, ix["Style_Reward_Mean"]], color=c, ls=ls, label=lab)
a.axhline(0.63, color="gray", ls=":", lw=1, label="article, AMP Run (Table 1)")
a.set_ylabel("Task return (normalized)"); b.set_ylabel("Style reward $r_S$ (mean)")
for x in (a, b):
    x.set_xlabel("Samples"); x.set_ylim(0, 1); x.grid(alpha=0.3); x.legend(fontsize=8, loc="lower right")
a.set_title("Humanoid: Target Heading, Run dataset"); b.set_title("Style reward")
fig.tight_layout()
fig.savefig(Path(__file__).parent / "run_series_return.png", dpi=150)
