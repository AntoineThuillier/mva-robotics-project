"""Body positions of one Target Heading policy with a fixed goal, for the strobe figure of the poster
(outputs/heading/make_strobe.py). Goal: straight ahead (the way the character faces at reset), v* fixed
for the whole episode, no drift, turn or speed change. Saves <run_dir>/strobe_v<v*>.npz:

    pos      (T, n_bodies, 3) body positions, one row per policy step (30 Hz)
    tar_dir  (2,) target direction        parents  (n_bodies,) parent of each body (-1: root)
    fall     time of the fall in s, or -1

    python validation/strobe_policy.py --run_dir outputs/rl/amp_walk_6
    python validation/strobe_policy.py --run_dir outputs/rl/amp_run_6 --speed 4 --seconds 10

One run per process (the env is built once per process, with the run's env_config.yaml).
Run from the project root, with the project venv (.venv).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import load_envs                           # first: paths, cwd and environment cache
from load_envs import PROJECT
from util import torch_util as tu

import check_heading_env
import eval_policy
import video_policy


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True, help="relative to the project root")
    p.add_argument("--speed", type=float, default=4.0, help="v* in m/s")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    run_dir = Path(args.run_dir) if Path(args.run_dir).is_absolute() else PROJECT / args.run_dir

    env = eval_policy.run_env(run_dir, 1)
    policy = eval_policy.load_policy(env, run_dir)
    kin = env._kin_char_model
    parents = np.array([kin.get_parent_id(j) for j in range(kin.get_num_joints())])

    torch.manual_seed(args.seed)
    env.reset()
    env._tar_heading[:] = tu.calc_heading(env._ref_root_rot)            # straight ahead
    pol = video_policy.scripted(env, policy, [(0.0, 0.0, args.speed)])

    cid = env._get_char_id()
    dt = env._engine.get_timestep()
    pos, fall = [], -1.0
    for k in range(int(round(args.seconds / dt))):
        _, _, done, _ = env.step(pol(env))
        if done[0].item() != 0:
            if done[0].item() == check_heading_env.FAIL:
                fall = (k + 1) * dt
            break
        pos.append(env._engine.get_body_pos(cid)[0].cpu().numpy())
    out = run_dir / f"strobe_v{args.speed:g}.npz"
    np.savez(out, pos=np.array(pos), tar_dir=env._tar_dir[0].cpu().numpy(), parents=parents,
             fall=fall, dt=dt)
    print(f"{run_dir.name}: {len(pos)} steps, fall at {fall:.2f} s -> {out}" if fall >= 0
          else f"{run_dir.name}: {len(pos)} steps, no fall -> {out}")


if __name__ == "__main__":
    main()
