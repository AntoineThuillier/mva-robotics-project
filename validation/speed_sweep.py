"""Speed reached vs target speed, fine sweep (article, Fig. 4 right): the protocol of test 3 of
validation/eval_policy.py (goal frozen, mean COM speed along the target direction from 2 s to
20 s, while the episode lasts), with v* = 1, 1.25, ..., 5 m/s and `--per_speed` episodes per v*.
One point per episode. Saves <out_dir>/speed_sweep_<run>.npz (v_target, v_reached, alive_steps).

    python validation/speed_sweep.py --run_dirs outputs/rl/amp_walk_6 outputs/rl/amp_run_6 \
        outputs/rl/amp_locomotion_6 outputs/rl/ppo_heading
    python validation/speed_sweep.py --device cpu ...      # when the GPU is busy

Run from the project root, with the project venv (.venv).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import load_envs                                      # first: paths, cwd and environment cache
from load_envs import PROJECT

import eval_policy

SPEEDS = np.arange(1.0, 5.0 + 1e-6, 0.25)


def sweep(env, policy, per_speed, device):
    n = env.get_num_envs()
    dt = env._engine.get_timestep()
    env._heading_drift_std, env._sharp_turn_prob, env._speed_change_prob = 0.0, 0.0, 0.0
    torch.manual_seed(20)
    env.reset()
    vs = torch.tensor(np.repeat(SPEEDS, per_speed), dtype=torch.float32, device=device)
    assert vs.numel() == n
    env._tar_speed[:] = vs
    env._sync_tar_dir(env._env_ids)
    env._update_observations()
    d = env._tar_dir.clone()
    com = env.calc_com()
    alive = torch.ones(n, dtype=torch.bool, device=device)
    v_sum = torch.zeros(n, device=device)
    cnt = torch.zeros(n, device=device)
    for k in range(1, eval_policy.EP_STEPS + 1):
        _, _, done, _ = env.step(policy(env))
        new_com = env.calc_com()
        if k > 60:
            m = alive.float()
            v_sum += ((new_com - com)[:, :2] / dt * d).sum(-1) * m
            cnt += m
        com = new_com
        alive &= done == 0
    reached = (v_sum / cnt.clamp(min=1)).cpu().numpy()
    reached[cnt.cpu().numpy() == 0] = np.nan
    return vs.cpu().numpy(), reached, cnt.cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dirs", nargs="+", required=True, help="relative to the project root")
    p.add_argument("--per_speed", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out_dir", default="outputs/poster")
    args = p.parse_args()
    load_envs.DEVICE = eval_policy.DEVICE = args.device
    out_dir = PROJECT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for rd in args.run_dirs:
        run_dir = PROJECT / rd
        env = eval_policy.run_env(run_dir, len(SPEEDS) * args.per_speed)
        policy = eval_policy.load_policy(env, run_dir)
        vt, vr, alive = sweep(env, policy, args.per_speed, args.device)
        out = out_dir / f"speed_sweep_{run_dir.name}.npz"
        np.savez(out, v_target=vt, v_reached=vr, alive_steps=alive)
        print(f"== {run_dir.name} -> {out}")
        for v in SPEEDS:
            m = vt == v
            print(f"  v* = {v:.2f}: reached {np.nanmean(vr[m]):.2f} m/s (std {np.nanstd(vr[m]):.2f})")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
