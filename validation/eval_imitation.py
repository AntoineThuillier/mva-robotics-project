"""Evaluation of a single-clip imitation policy (amp/imitation_env.py; article, section 8.4).

Pose error (article, Table 3): from a random point of the clip (RSI), the policy runs for up to
20 s (--ep_seconds, the article's episode length for Table 3; training episodes last 10 s). At each step, the position of every body relative to the root, in the root's heading frame
(so the error does not depend on where the character is or which way it faces), is compared
with the clip. As AMP is not synchronized with the clip, the two sequences are first aligned in
time by dynamic time warping (DTW), as in the article; the error is the mean distance per body
along the DTW path, in m. The error without alignment (same time in both) is printed too.
Steps after a fall are not used; falls are counted. With several --run_dirs (one per seed), the
result is the mean over the models of each model's mean error, +- the std between models (Table 3:
3 seeds, 32 episodes per model).

Video (--video): the policy (blue) and the clip played back from the same starting point
(grey, 1.5 m to the side), rendered in 3D with MuJoCo: <run_dir>/videos/imitation.mp4.

    python validation/eval_imitation.py --run_dir outputs/rl/amp_imitation_dance_b
    python validation/eval_imitation.py --run_dirs outputs/rl/amp_imitation_backflip_g095_s{0,1,2}
    MUJOCO_GL=egl python validation/eval_imitation.py --run_dir outputs/rl/amp_imitation_dance_b --video
    CUDA_VISIBLE_DEVICES= python validation/eval_imitation.py --device cpu ...   # GPU busy

Run from the project root, with the project venv (.venv).
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import load_envs                                      # first: paths, cwd and environment cache
from load_envs import PROJECT
from util import torch_util as tu

import eval_policy

EP_SECONDS = 20.0                                     # s, evaluation episodes (article, Table 3)
REF_OFFSET = np.array([0.0, 1.5, 0.0])               # m, where the clip is drawn in the video


def build_env(run_dir, num_envs, device):
    """Our imitation env (env_name "imitation"), or MimicKit's AMP env for its reference runs
    (env_name "amp", configs/imitation/mimickit_*_env.yaml)."""
    import yaml
    from amp.heading_env import DEFAULT_ENGINE_FILE
    env_file = str(Path(run_dir) / "env_config.yaml")
    if yaml.safe_load(open(env_file))["env_name"] == "amp":
        import envs.env_builder as env_builder
        return env_builder.build_env(env_file, DEFAULT_ENGINE_FILE, num_envs, device, visualize=False)
    from amp.imitation_env import build_imitation_env
    return build_imitation_env(num_envs, device, env_file=env_file)


def mocap_bodies(env):
    """Body positions and rotations (xyzw) of each env's clip at the current env time."""
    t = env._motion_time_offsets + env._time_buf
    rp, rr, _, _, jr = env._motion_lib.calc_motion_frame(env._motion_ids, t)[:5]
    return env._kin_char_model.forward_kinematics(rp, rr, jr)


def local_pose(body_pos, body_rot):
    """Body positions relative to the root, in the root's heading frame. (..., B, 3)."""
    root_pos, root_rot = body_pos[..., 0:1, :], body_rot[..., 0:1, :]
    q = tu.calc_heading_quat_inv(root_rot).expand(body_rot.shape)
    return tu.quat_rotate(q, body_pos - root_pos)


def rollout(env, policy, steps, seed):
    """Runs one episode per env, without reset. Returns per step: simulated and clip body poses
    (positions, rotations), and the step at which each episode ended (steps + 1 if never)."""
    n = env.get_num_envs()
    torch.manual_seed(seed)
    env.reset()
    cid = env._get_char_id()
    sim_p, sim_r, ref_p, ref_r = [], [], [], []
    end = torch.full((n,), steps + 1, device=env._device)
    end_flag = torch.zeros(n, dtype=torch.int, device=env._device)
    for k in range(1, steps + 1):
        _, _, done, _ = env.step(policy(env))
        new = (done != 0) & (end > steps)
        end[new] = k
        end_flag[new] = done[new]
        rp, rr = mocap_bodies(env)
        sim_p.append(env._engine.get_body_pos(cid).clone()); sim_r.append(env._engine.get_body_rot(cid).clone())
        ref_p.append(rp.clone()); ref_r.append(rr.clone())
    st = lambda xs: torch.stack(xs, 1).cpu().numpy()       # (n, steps, B, ...)
    return st(sim_p), st(sim_r), st(ref_p), st(ref_r), end.cpu().numpy(), end_flag.cpu().numpy()


def dtw(cost):
    """Dynamic time warping on a cost matrix (L1, L2). Returns (total cost, path length).
    Vectorized over anti-diagonals (cell (i, j) only needs cells of the two previous diagonals);
    ties are broken as (i-1, j-1), (i-1, j), (i, j-1)."""
    L1, L2 = cost.shape
    acc = np.full((L1 + 1, L2 + 1), np.inf)
    length = np.zeros((L1 + 1, L2 + 1), dtype=int)
    acc[0, 0] = 0.0
    for d in range(2, L1 + L2 + 1):                     # d = i + j
        i = np.arange(max(1, d - L2), min(L1, d - 1) + 1)
        j = d - i
        prev = np.stack([acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]])
        m = np.argmin(prev, axis=0)
        pi = np.where(m == 2, i, i - 1)
        pj = np.where(m == 1, j, j - 1)
        acc[i, j] = cost[i - 1, j - 1] + prev[m, np.arange(len(i))]
        length[i, j] = length[pi, pj] + 1
    return acc[L1, L2], length[L1, L2]


def pose_error(env, policy, num_eps, seconds=EP_SECONDS, seed=30):
    """Mean DTW pose error of one model over num_eps episodes of up to `seconds`. Returns
    (DTW error, error without alignment, falls, mean episode length in s)."""
    import eval_location
    EP_STEPS = int(round(seconds * 30))
    env._episode_length = seconds                      # read by the env's done check
    sim_p, sim_r, ref_p, ref_r, end, flag = rollout(env, policy, EP_STEPS, seed)
    ls = local_pose(torch.tensor(sim_p), torch.tensor(sim_r)).numpy()
    lr = local_pose(torch.tensor(ref_p), torch.tensor(ref_r)).numpy()
    errs, sync = [], []
    for e in range(min(num_eps, ls.shape[0])):
        L = int(min(end[e] - 1, EP_STEPS))
        if L < 10:
            continue
        a, b = ls[e, :L], lr[e, :L]
        sync.append(np.linalg.norm(a - b, axis=-1).mean())
        # cost[i, j] = mean distance per body between sim step i and clip step j
        cost = np.linalg.norm(a[:, None] - b[None, :], axis=-1).mean(-1)
        tot, n = dtw(cost)
        errs.append(tot / n)
    falls = int((flag[:num_eps] == eval_location.FAIL).sum())
    mean_len = float(np.minimum(end[:num_eps] - 1, EP_STEPS).mean() / 30)
    print(f"\n=== Pose error, {len(errs)} episodes of up to {seconds:.0f} s ===")
    print(f"  DTW-aligned (article, Table 3): {np.mean(errs):.3f} m  (std {np.std(errs):.3f})")
    print(f"  without alignment             : {np.mean(sync):.3f} m")
    print(f"  falls {falls}/{num_eps}, mean episode length {mean_len:.1f} s", flush=True)
    return float(np.mean(errs)), float(np.mean(sync)), falls, mean_len


def video(env, policy, run_dir, seconds, width=1280, height=720):
    import mujoco
    import imageio.v2 as iio
    import poster_filmstrip as pf

    sim_p, sim_r, ref_p, ref_r, end, _ = rollout(env, policy, int(round(seconds * 30)), seed=0)
    names = env._kin_char_model.get_body_names()
    model = pf.build_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
    blue, grey = np.array([0.45, 0.52, 0.66, 1], np.float32), np.array([0.72, 0.72, 0.72, 1], np.float32)
    char_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] > 0]
    for g in char_geoms:
        model.geom_matid[g] = -1

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = 0.0, -12.0, 5.5
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    scn = mujoco.MjvScene(model, maxgeom=2000)
    ctx = mujoco.GLContext(width, height); ctx.make_current()
    con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, con)
    viewport = mujoco.MjrRect(0, 0, width, height)

    out_dir = Path(run_dir) / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "imitation.mp4"
    writer = iio.get_writer(out, fps=30, quality=8, macro_block_size=1)
    look = None
    for k in range(sim_p.shape[1]):
        sim = dict(body_pos=sim_p[0], body_rot_xyzw=sim_r[0])
        ref = dict(body_pos=ref_p[0] + REF_OFFSET, body_rot_xyzw=ref_r[0])
        centre = (sim_p[0, k, 0] + ref_p[0, k, 0] + REF_OFFSET) / 2
        look = centre if look is None else 0.9 * look + 0.1 * centre     # smooth camera
        cam.lookat[:] = [look[0], look[1], 0.9]
        pf.set_pose(model, data, sim, k, body_ids)
        model.geom_rgba[char_geoms] = blue
        mujoco.mjv_updateScene(model, data, opt, pert, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
        pf.set_pose(model, data, ref, k, body_ids)
        model.geom_rgba[char_geoms] = grey
        mujoco.mjv_addGeoms(model, data, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
        mujoco.mjr_render(viewport, scn, con)
        status = f"t = {(k + 1) / 30:5.2f} s" + ("   (episode ended)" if k + 1 >= end[0] else "")
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, viewport,
                           "blue: policy (AMP)   grey: mocap clip", status, con)
        img = np.empty((height, width, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(img, None, viewport, con)
        writer.append_data(np.flipud(img))
    writer.close()
    con.free(); ctx.free()
    print(f"video: {sim_p.shape[1] / 30:.1f} s -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run_dir", help="relative to the project root")
    g.add_argument("--run_dirs", nargs="+", help="one run per seed: mean +- std between models")
    p.add_argument("--ep_seconds", type=float, default=EP_SECONDS, help="evaluation episode length")
    p.add_argument("--model_file", default=None, help="default: <run_dir>/model.pt")
    p.add_argument("--num_eps", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--video", action="store_true", help="the video only")
    p.add_argument("--seconds", type=float, default=10.0, help="video length")
    args = p.parse_args()
    load_envs.DEVICE = eval_policy.DEVICE = args.device
    if args.run_dirs:
        res = []
        for rd in args.run_dirs:
            run_dir = PROJECT / rd
            print(f"\n## {rd}")
            env = build_env(run_dir, args.num_eps, args.device)
            res.append(pose_error(env, eval_policy.load_policy(env, run_dir, args.model_file),
                                  args.num_eps, args.ep_seconds))
        dtw_e, sync_e, falls, lens = map(np.array, zip(*res))
        print(f"\n=== {len(res)} models x {args.num_eps} episodes of up to {args.ep_seconds:.0f} s ===")
        print(f"  DTW-aligned (article, Table 3): {dtw_e.mean():.3f} +- {dtw_e.std():.3f} m  "
              f"(per model: {', '.join(f'{e:.3f}' for e in dtw_e)})")
        print(f"  without alignment             : {sync_e.mean():.3f} m")
        print(f"  falls {falls.sum()}/{len(res) * args.num_eps}, mean episode length {lens.mean():.1f} s")
        return

    run_dir = PROJECT / args.run_dir
    env = build_env(run_dir, 1 if args.video else args.num_eps, args.device)
    policy = eval_policy.load_policy(env, run_dir, args.model_file)
    if args.video:
        video(env, policy, run_dir, args.seconds)
    else:
        pose_error(env, policy, args.num_eps, args.ep_seconds)


if __name__ == "__main__":
    main()
