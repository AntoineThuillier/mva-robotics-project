"""Poster figure: a Target Location policy running to a flag, drawn as a chronophotography
(several poses of the character in one image, as in the AMP article teaser).

Two steps:
  record   rolls out the policy (1 env) with a target placed straight ahead of the character,
           saves the poses of every body: <out_dir>/filmstrip_<run>.npz
  render   draws the poses in 3D with MuJoCo (offscreen, EGL), the humanoid's own geometry
           (data/assets/humanoid/humanoid.xml), a checkered floor and a flag on the target:
           <out_dir>/filmstrip_<run>.png

    python validation/poster_filmstrip.py record --run_dir outputs/rl/amp_location_locomotion_vdist
    MUJOCO_GL=egl python validation/poster_filmstrip.py render --run_dir outputs/rl/amp_location_locomotion_vdist

Target Heading (--task heading): the goal is a direction straight ahead of the character (the way it
faces at reset) and a fixed target speed --speed, no drift, turn or speed change; no flag is drawn.
For rows drawn at the same scale (outputs/heading/make_style_strobe.py), render a time window with
--t_start/--t_end and a fixed width --span (m), the frame starting --x0 m from the first drawn pose:

    python validation/poster_filmstrip.py record --task heading --run_dir outputs/rl/amp_run_6 --seconds 8
    python validation/poster_filmstrip.py render --task heading --run_dir outputs/rl/amp_run_6 --t_start 5 --t_end 7.05 --span 9.4 --x0 -0.6 --width 3600 --height 800

(--t_end is exclusive: 7.05 keeps the pose at 7 s.) Files: <out_dir>/filmstrip_heading_<run>_v<speed>.npz/.png.

(on Windows, render without MUJOCO_GL=egl: EGL is Linux only, the default OpenGL backend is used.)

record runs from the project root with the project venv (.venv); add --device cpu (and
CUDA_VISIBLE_DEVICES=) when the GPU is busy.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
HUMANOID_XML = PROJECT / "reference" / "MimicKit" / "data" / "assets" / "humanoid" / "humanoid.xml"


# ======== record ========
def record(run_dir, dist, seconds, seed, device):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import load_envs
    load_envs.DEVICE = device
    import eval_policy
    import eval_location
    import video_location
    import torch
    eval_policy.DEVICE = eval_location.DEVICE = device

    env = eval_location.run_env(run_dir, 1)
    policy = eval_policy.load_policy(env, run_dir)
    names = env._kin_char_model.get_body_names()
    cid = env._get_char_id()
    torch.manual_seed(seed)
    env.reset()
    pol = video_location.scripted(env, policy, [(0.0, dist, 0.0)])
    pos, rot, tar, done_at = [], [], None, None
    dt = env._engine.get_timestep()
    for k in range(int(round(seconds / dt))):
        _, _, done, _ = env.step(pol(env))
        if tar is None:
            tar = env._tar_pos[0].cpu().numpy().copy()
        pos.append(env._engine.get_body_pos(cid)[0].cpu().numpy().copy())
        rot.append(env._engine.get_body_rot(cid)[0].cpu().numpy().copy())      # xyzw
        if done_at is None and done[0].item() != 0:
            done_at = k
    pos, rot = np.array(pos), np.array(rot)
    d = np.linalg.norm(pos[:, 0, :2] - tar[:2], axis=1)
    print(f"{run_dir.name}: target at {dist} m, final distance {d[-1]:.2f} m, min {d.min():.2f} m "
          f"at {d.argmin() * dt:.2f} s, end of episode at step {done_at}")
    return dict(body_pos=pos, body_rot_xyzw=rot, tar=tar, names=np.array(names), dt=dt)


def record_heading(run_dir, speed, seconds, seed, device):
    """Target Heading: goal straight ahead (the way the character faces at reset), v* = speed fixed.
    Same keys as record(); tar is a point 100 m ahead along the target direction (it only sets the
    camera direction, no flag is drawn), tar_dir the target direction."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import load_envs
    load_envs.DEVICE = device
    import eval_policy
    import video_policy
    import torch
    from util import torch_util as tu
    eval_policy.DEVICE = device

    env = eval_policy.run_env(run_dir, 1)
    policy = eval_policy.load_policy(env, run_dir)
    names = env._kin_char_model.get_body_names()
    cid = env._get_char_id()
    torch.manual_seed(seed)
    env.reset()
    env._tar_heading[:] = tu.calc_heading(env._ref_root_rot)            # straight ahead
    pol = video_policy.scripted(env, policy, [(0.0, 0.0, speed)])
    pos, rot, done_at = [], [], None
    dt = env._engine.get_timestep()
    for k in range(int(round(seconds / dt))):
        _, _, done, _ = env.step(pol(env))
        pos.append(env._engine.get_body_pos(cid)[0].cpu().numpy().copy())
        rot.append(env._engine.get_body_rot(cid)[0].cpu().numpy().copy())      # xyzw
        if done_at is None and done[0].item() != 0:
            done_at = k
    pos, rot = np.array(pos), np.array(rot)
    d = env._tar_dir[0].cpu().numpy()
    tar = np.array([pos[0, 0, 0] + 100 * d[0], pos[0, 0, 1] + 100 * d[1], 0.0])
    v = (pos[-1, 0, :2] - pos[len(pos) // 2, 0, :2]) @ d / ((len(pos) - 1 - len(pos) // 2) * dt)
    print(f"{run_dir.name}: v* = {speed} m/s, speed over the second half {v:.2f} m/s, "
          f"end of episode at step {done_at}")
    return dict(body_pos=pos, body_rot_xyzw=rot, tar=tar, tar_dir=d, names=np.array(names), dt=dt)


# ======== render ========
FLOOR = """
  <asset>
    <texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="32" height="32"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".93 .93 .93" rgb2=".86 .86 .86" width="512" height="512" mark="edge" markrgb=".7 .7 .7"/>
    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance="0"/>
  </asset>
"""


def build_model():
    import mujoco
    xml = HUMANOID_XML.read_text()
    xml = xml.replace("<worldbody>", FLOOR + '<worldbody>\n<geom name="floor" type="plane" size="60 60 .1" material="grid" contype="0" conaffinity="0"/>', 1)
    xml = xml.replace("<worldbody>", '<visual><global offwidth="4000" offheight="1600"/><quality shadowsize="8192"/>'
                      '<headlight ambient=".45 .45 .45" diffuse=".5 .5 .5" specular="0 0 0"/></visual>\n<worldbody>', 1)
    xml = xml.replace('<geom name="floor"', '<light pos="0 0 30" dir="0 0 -1" directional="true" castshadow="true" diffuse=".35 .35 .35"/>\n<geom name="floor"', 1)
    # MimicKit's file is read from its folder (relative includes, if any)
    import os
    cwd = os.getcwd()
    os.chdir(HUMANOID_XML.parent)
    try:
        model = mujoco.MjModel.from_xml_string(xml)
    finally:
        os.chdir(cwd)
    return model


def quat_xyzw_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def set_pose(model, data, rec, k, body_ids):
    """Writes the geom poses of frame k into data (no kinematics: poses come from the simulator)."""
    import mujoco
    for i, b in enumerate(body_ids):
        data.xpos[b] = rec["body_pos"][k, i]
        data.xmat[b] = quat_xyzw_to_mat(rec["body_rot_xyzw"][k, i]).reshape(-1)
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        if b == 0:
            continue
        R = data.xmat[b].reshape(3, 3)
        gm = np.zeros(9)
        mujoco.mju_quat2Mat(gm, model.geom_quat[g])
        data.geom_xpos[g] = data.xpos[b] + R @ model.geom_pos[g]
        data.geom_xmat[g] = (R @ gm.reshape(3, 3)).reshape(-1)


def add_flag(scn, tar, height=2.0):
    import mujoco

    def add(type_, size, pos, mat, rgba):
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, type_, np.array(size, float), np.array(pos, float),
                            np.array(mat, float).reshape(-1), np.array(rgba, np.float32))
        scn.ngeom += 1
    I = np.eye(3)
    x, y = tar[0], tar[1]
    add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.025, height / 2, 0], [x, y, height / 2], I, [.25, .25, .28, 1])
    add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.045, 0, 0], [x, y, height + 0.03], I, [.25, .25, .28, 1])
    return add


def render(rec, out, stride, t_end, width, height, rgba, elevation, flag_side, fovy_deg,
           t_start=0.0, span=None, x0=-0.6, flag=True):
    """t_start/t_end: drawn time window (s). span: fixed frame width (m), the frame starting x0 m
    from the first drawn pose along the start -> target direction (default: fit all the poses).
    flag: draw the flag and the success circle on the target (Target Location)."""
    import mujoco
    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    names = [str(n) for n in rec["names"]]
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
    assert min(body_ids) > 0, names
    for g in range(model.ngeom):
        if model.geom_bodyid[g] > 0:
            model.geom_rgba[g] = rgba
            model.geom_matid[g] = -1

    pos = rec["body_pos"]
    dt = float(rec["dt"])
    tar = rec["tar"]
    n = pos.shape[0] if t_end is None else min(pos.shape[0], int(round(t_end / dt)))
    k0 = int(round(t_start / dt))
    frames = list(range(k0, n, stride))
    if span is None and frames[-1] != n - 1:
        frames.append(n - 1)

    # camera: perpendicular to the start -> target direction, which goes left to right
    start = pos[0, 0]
    m = tar[:2] - start[:2]
    az = math.degrees(math.atan2(m[1], m[0])) + 90.0
    roots = pos[frames, 0]
    if span is None:                        # fit the poses and the target
        lo = np.minimum(roots[:, :2].min(0), tar[:2]); hi = np.maximum(roots[:, :2].max(0), tar[:2])
        centre = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.85])
        span = float(np.linalg.norm(hi - lo)) + 1.6
    else:                                   # fixed width, from x0 m before the first drawn pose
        u = m / np.linalg.norm(m)
        c = roots[0, :2] + u * (x0 + span / 2)
        centre = np.array([c[0], c[1], 0.85])

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = centre
    cam.azimuth = az
    cam.elevation = elevation
    model.vis.global_.fovy = fovy_deg       # narrow field of view: little perspective distortion
    fovy = fovy_deg
    aspect = width / height
    half_w = span / 2
    cam.distance = half_w / (math.tan(math.radians(fovy) / 2) * aspect)

    opt = mujoco.MjvOption()
    pert = mujoco.MjvPerturb()
    scn = mujoco.MjvScene(model, maxgeom=20000)
    ctx = mujoco.GLContext(width, height)
    ctx.make_current()
    con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, con)

    set_pose(model, data, rec, frames[0], body_ids)
    mujoco.mjv_updateScene(model, data, opt, pert, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
    for k in frames[1:]:
        set_pose(model, data, rec, k, body_ids)
        mujoco.mjv_addGeoms(model, data, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
    if flag:
        draw_flag(scn, tar, az, flag_side)
    viewport = mujoco.MjrRect(0, 0, width, height)
    mujoco.mjr_render(viewport, scn, con)
    img = np.empty((height, width, 3), dtype=np.uint8)
    mujoco.mjr_readPixels(img, None, viewport, con)
    img = np.flipud(img)
    import imageio.v3 as iio
    iio.imwrite(out, img)
    con.free(); ctx.free()
    print(f"{len(frames)} poses, {frames[0] * dt:.2f} to {frames[-1] * dt:.2f} s -> {out}")


def draw_flag(scn, tar, az, flag_side):
    """Flag on the target and 0.5 m success circle on the ground (Target Location)."""
    import mujoco
    add = add_flag(scn, tar)
    # red flag cloth, pointing away from the camera side so it is seen flat
    fwd = np.array([math.cos(math.radians(az - 90)), math.sin(math.radians(az - 90)), 0.0])
    side = fwd * flag_side
    add(mujoco.mjtGeom.mjGEOM_BOX, [0.004, 0.22, 0.14],
        [tar[0] + side[0] * 0.22, tar[1] + side[1] * 0.22, 1.86],
        np.column_stack([np.cross([0, 0, 1], side), side, [0, 0, 1]]), [.86, .27, .27, 1])
    # 0.5 m success circle on the ground
    for a in np.linspace(0, 2 * math.pi, 48, endpoint=False):
        add(mujoco.mjtGeom.mjGEOM_CAPSULE, [0.012, 0.033, 0],
            [tar[0] + 0.5 * math.cos(a), tar[1] + 0.5 * math.sin(a), 0.005],
            np.column_stack([[-math.sin(a), math.cos(a), 0], [0, 0, 1], [math.cos(a), math.sin(a), 0]]),
            [.86, .27, .27, .8])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["record", "render"])
    p.add_argument("--run_dir", required=True, help="relative to the project root")
    p.add_argument("--out_dir", default="outputs/poster")
    p.add_argument("--dist", type=float, default=9.0, help="target distance, straight ahead (m)")
    p.add_argument("--seconds", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stride", type=int, default=6, help="steps between drawn poses (30 Hz)")
    p.add_argument("--t_end", type=float, default=None, help="last drawn time (s)")
    p.add_argument("--width", type=int, default=3600)
    p.add_argument("--height", type=int, default=900)
    p.add_argument("--elevation", type=float, default=-8.0)
    p.add_argument("--fovy", type=float, default=10.0, help="vertical field of view (deg)")
    p.add_argument("--flag_side", type=float, default=1.0)
    p.add_argument("--rgba", type=float, nargs=4, default=[0.45, 0.52, 0.66, 1.0])
    p.add_argument("--task", choices=["location", "heading"], default="location")
    p.add_argument("--speed", type=float, default=4.0, help="heading: target speed v* (m/s)")
    p.add_argument("--t_start", type=float, default=0.0, help="first drawn time (s)")
    p.add_argument("--span", type=float, default=None,
                   help="fixed frame width (m), default: fit the poses (and the target)")
    p.add_argument("--x0", type=float, default=-0.6, help="with --span: frame start, from the first drawn pose (m)")
    args = p.parse_args()
    run_dir = PROJECT / args.run_dir
    out_dir = PROJECT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"filmstrip_{run_dir.name}" if args.task == "location" else f"filmstrip_heading_{run_dir.name}_v{args.speed:g}"
    npz = out_dir / f"{name}.npz"
    if args.step == "record":
        if args.task == "location":
            rec = record(run_dir, args.dist, args.seconds, args.seed, args.device)
        else:
            rec = record_heading(run_dir, args.speed, args.seconds, args.seed, args.device)
        np.savez(npz, **rec)
        print(f"-> {npz}")
    else:
        rec = dict(np.load(npz))
        render(rec, out_dir / f"{name}.png", args.stride, args.t_end,
               args.width, args.height, np.array(args.rgba, np.float32), args.elevation, args.flag_side, args.fovy,
               t_start=args.t_start, span=args.span, x0=args.x0, flag=args.task == "location")


if __name__ == "__main__":
    main()
