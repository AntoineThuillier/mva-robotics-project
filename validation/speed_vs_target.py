"""Target Heading: average speed reached vs target speed, one point per episode (article, Fig. 4,
right). Like test 3 of validation/eval_policy.py, but with v* spread uniformly over [1, 5] m/s,
one v* per env, instead of 12 episodes at each of 1, 2, 3, 4, 5 m/s.

The goal schedule is frozen (no drift, turn or speed change). Average speed = mean COM velocity
projected on the target direction, from 2 s to 20 s, while the episode lasts (episodes that fall
before 2 s are dropped). Output: <run_dir>/speed_vs_target.txt (columns v*, speed), read by
outputs/heading/make_figure.py.

    python validation/speed_vs_target.py --run_dir outputs/rl/amp_locomotion_6

Run from the project root, with the project venv (.venv).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import load_envs                                      # first: paths, cwd and environment cache
from load_envs import DEVICE, PROJECT

import torch

import check_heading_env
import eval_policy

V_MIN, V_MAX = 1.0, 5.0


def speed_vs_target(env, policy, seed=20):
    n = env.get_num_envs()
    dt = env._engine.get_timestep()
    saved = (env._heading_drift_std, env._sharp_turn_prob, env._speed_change_prob)
    env._heading_drift_std, env._sharp_turn_prob, env._speed_change_prob = 0.0, 0.0, 0.0
    try:
        torch.manual_seed(seed)
        env.reset()
        vs = torch.linspace(V_MIN, V_MAX, n, device=DEVICE)
        env._tar_speed[:] = vs
        env._sync_tar_dir(env._env_ids)
        env._update_observations()                           # g in the first observation
        d = env._tar_dir.clone()
        com = env.calc_com()
        alive = torch.ones(n, dtype=torch.bool, device=DEVICE)
        v_sum = torch.zeros(n, device=DEVICE)
        cnt = torch.zeros(n, device=DEVICE)
        fell = torch.zeros(n, dtype=torch.bool, device=DEVICE)
        for k in range(1, eval_policy.EP_STEPS + 1):
            _, _, done, _ = env.step(policy(env))
            new_com = env.calc_com()
            if k > 60:
                m = alive.float()
                v_sum += ((new_com - com)[:, :2] / dt * d).sum(-1) * m
                cnt += m
            com = new_com
            fell |= alive & (done == check_heading_env.FAIL)
            alive &= done == 0
    finally:
        env._heading_drift_std, env._sharp_turn_prob, env._speed_change_prob = saved
    keep = cnt > 0
    return vs[keep].cpu().numpy(), (v_sum[keep] / cnt[keep]).cpu().numpy(), int(fell.sum())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True, help="relative to the project root")
    p.add_argument("--num_envs", type=int, default=64, help="one episode (one v*) per env")
    args = p.parse_args()
    run_dir = Path(args.run_dir) if Path(args.run_dir).is_absolute() else PROJECT / args.run_dir

    env = eval_policy.run_env(run_dir, args.num_envs)
    policy = eval_policy.load_policy(env, run_dir)
    vs, speeds, falls = speed_vs_target(env, policy)
    out = run_dir / "speed_vs_target.txt"
    with open(out, "w") as f:
        f.write("# target_speed avg_speed (m/s), Target Heading, goal frozen, 20 s episodes\n")
        for v, s in zip(vs, speeds):
            f.write(f"{v:.4f} {s:.4f}\n")
    print(f"{run_dir.name}: {len(vs)} episodes, {falls} falls, written to {out}")
    for lo in range(int(V_MIN), int(V_MAX)):
        m = (vs >= lo) & (vs < lo + 1)
        if m.any():
            print(f"  v* in [{lo}, {lo + 1}): mean speed {speeds[m].mean():.2f} m/s")


if __name__ == "__main__":
    main()
