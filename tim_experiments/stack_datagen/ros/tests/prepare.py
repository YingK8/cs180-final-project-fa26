"""Host side of `ros/run.sh test`: export the test worlds and compute the MuJoCo references (project venv).

Run from tim_experiments/stack_datagen:  MUJOCO_GL=egl ../../.venv/bin/python -W ignore ros/tests/prepare.py [a b c d e f]

Writes data/stackgen/ros/worlds/<name>/{world.sdf, world.json, models/, mujoco_ref.json}.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))          # tim_experiments/stack_datagen

from stackgen.assets import load_asset                                   # noqa: E402
from stackgen.export_sdf import ROS_OUT, export_build, export_world, instance_name, load_build  # noqa: E402

WORLDS = ROS_OUT / 'worlds'
TABLE = dict(height=0.75, size=[1.2, 0.8], center=[0.0, 0.0])
# clear, well-known scans: cereal box, cracker box, soup can, mug, sugar box (upright, yaw in degrees)
TABLE_OBJECTS = [
    ('scan_gso_vans_cereal_honey_nut', (-0.36, 0.12), 0),
    ('scan_cracker_box', (-0.12, -0.10), 20),
    ('scan_tomato_soup_can', (0.08, 0.10), 0),
    ('scan_mug', (0.22, -0.12), 140),
    ('scan_sugar_box', (0.38, 0.12), -30),
]
DROP_GAP = 0.002            # m between each object's lowest point and the table at release
SETTLE_S = 3.0              # simulated seconds, both simulators
BUILD = 'scan_r3_app8_f5_rest_mix'   # 33 scanned objects, masonry wall 0.67 m high
BUILD_S = 5.0
CAMERA = dict(eye=[0.0, -1.05, 1.25], target=[0.0, 0.0, 0.80], width=960, height=720, hfov=1.0,
              topic='stackgen/camera/image')
# AR4 world: the arm base on the table top at (0, 0), 0.2 m from the table's -x edge, objects at +x.
# The arm is spawned without yaw, so its frame `world` is parallel to Gazebo's. At joint zero it points along -y;
# joint_1 = -90 deg turns it to +x.
ARM_TABLE = dict(height=0.75, size=[1.0, 0.8], center=[0.30, 0.0])
ARM_OBJECTS = [
    ('scan_cracker_box', (0.55, 0.25), 0),
    ('scan_tomato_soup_can', (0.50, -0.25), 0),
    ('scan_mug', (0.62, -0.05), 90),
]
ARM_CAMERA = dict(eye=[1.25, -0.95, 1.45], target=[0.25, 0.0, 0.85], width=960, height=720, hfov=1.0,
                  topic='stackgen/camera/image')


def yaw_quat(deg):
    a = np.radians(deg) / 2
    return np.array([np.cos(a), 0, 0, np.sin(a)])


def table_placements(objs):
    out = []
    for aid, (x, y), yaw in objs:
        a = load_asset(aid)
        q = yaw_quat(yaw)
        out.append(dict(asset_id=aid, pose=np.r_[x, y, -float(a.bbox_min[2]) + DROP_GAP, q].tolist(), scale_mult=1.0))
    return out


def mujoco_run(placements, seconds):
    """Simulate exactly `seconds` in stackgen.sim from the given (floor = z 0) poses."""
    from stackgen.sim import Placement, Scene
    pl = [Placement(p['asset_id'], np.asarray(p['pose'][:3]), np.asarray(p['pose'][3:]), p.get('scale_mult', 1.0))
          for p in placements]
    sc = Scene(pl, friction=0.6)
    p0 = sc.poses()
    t0 = time.perf_counter()
    sc.step(int(round(seconds / sc.timestep)))
    wall = time.perf_counter() - t0
    p1 = sc.poses()
    return dict(seconds=seconds, timestep=sc.timestep, wall_s=wall, start=p0.tolist(), final=p1.tolist(),
                disp=np.linalg.norm(p1[:, :3] - p0[:, :3], axis=1).tolist())


def prep_table(name, camera=None, rtf=0.0):
    pl = table_placements(TABLE_OBJECTS)
    d = WORLDS / name
    export_world(pl, d, table=TABLE, camera=camera, rtf=rtf, meta=dict(purpose=name))
    ref = mujoco_run(pl, SETTLE_S)
    ref['names'] = [instance_name(i, p['asset_id']) for i, p in enumerate(pl)]
    ref['table_height'] = TABLE['height']
    (d / 'mujoco_ref.json').write_text(json.dumps(ref, indent=1))
    print(f'{d}: {len(pl)} objects; MuJoCo {SETTLE_S} s: max move {max(ref["disp"]) * 1000:.1f} mm')


def prep_build():
    d = WORLDS / f'check_c_{BUILD}'
    export_build(BUILD, d, rtf=0.0)
    b, _ = load_build(BUILD)
    pl = [dict(asset_id=q['asset_id'], pose=q['pose'], scale_mult=q['scale_mult']) for q in b['placements']]
    ref = mujoco_run(pl, BUILD_S)
    ref['names'] = [instance_name(i, p['asset_id']) for i, p in enumerate(pl)]
    ref['build'] = BUILD
    (d / 'mujoco_ref.json').write_text(json.dumps(ref, indent=1))
    n_ok = int(np.sum(np.array(ref['disp']) <= 0.02))
    print(f'{d}: {len(pl)} objects; MuJoCo {BUILD_S} s from the saved poses: {n_ok}/{len(pl)} within 2 cm, '
          f'max move {max(ref["disp"]) * 1000:.1f} mm')


def prep_arm():
    d = WORLDS / 'check_e_ar4'
    export_world(table_placements(ARM_OBJECTS), d, table=ARM_TABLE, camera=ARM_CAMERA, rtf=1.0,
                 meta=dict(purpose='AR4 arm next to a table', arm_base=[0.0, 0.0, ARM_TABLE['height']]))
    print(f'{d}: AR4 world')


DEMO_BUILD = 'scan_app_20261203_133154'     # 10 small scans (apple, can, film camera), 0.32 x 0.27 x 0.34 m
DEMO_SCALE = 0.7                            # shrunk to fit the AR4's reach comfortably
DEMO_CENTER = (0.33, 0.0)                   # build footprint centre, metres from the arm base (+x, away from the table edge)
DEMO_STAGING = (0.28, -0.22)                # staging spot beside the build, inside the arm's reach
FINGER = 0.064                              # ee_link to the AR4 fingertips along the approach axis (from the URDF)
HOVER = 0.03                                # fingertips this far above the object's top


def prep_demo():
    """Place plan for a small build shrunk into the AR4 workspace, and a world showing one step: the objects of
    the earlier steps at their place poses, this step's object at the staging spot."""
    from stackgen.place_plan import make_plan, _qmat
    from stackgen.sim import get_asset
    plan = make_plan(DEMO_BUILD, arm_base=[0.0, 0.0], check_time=2.0, staging=DEMO_STAGING,
                     workspace_scale=DEMO_SCALE, workspace_center=DEMO_CENTER, verbose=False)
    out = ROS_OUT / 'place_plans' / f'demo_{DEMO_BUILD}_k{DEMO_SCALE:g}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=1))
    # the last step whose object rests on another object
    k = max(s['step'] for s in plan['steps'] if s['supported_by'] != ['floor'])
    st = plan['steps'][k]
    a = get_asset(st['asset_id'])

    def top_above_origin(pose):
        v = np.asarray(a.hull_verts, float) * st['scale_mult'] @ _qmat(pose[3:]).T
        return float(v[:, 2].max())
    down = [0.0, 1.0, 0.0, 0.0]                  # ee_link +z (approach axis) pointing down
    pick, frm = st['pick_pose'], st['approach']['from_pose']
    goals = dict(
        above_pick=[pick[0], pick[1], pick[2] + top_above_origin(pick) + HOVER + FINGER] + down,
        above_place=[frm[0], frm[1], frm[2] + top_above_origin(frm) + HOVER + FINGER] + down)
    pl = [dict(asset_id=s['asset_id'], pose=s['place_pose'], scale_mult=s['scale_mult']) for s in plan['steps'][:k]]
    pl.append(dict(asset_id=st['asset_id'], pose=st['pick_pose'], scale_mult=st['scale_mult']))
    d = WORLDS / 'demo_place'
    export_world(pl, d, table=ARM_TABLE, camera=ARM_CAMERA, rtf=1.0,
                 meta=dict(purpose='place-plan demo', arm_base=[0.0, 0.0, ARM_TABLE['height']], plan=str(out),
                           step=k, goals_robot_frame=goals))
    print(f'{out}: {plan["check"]["n_pass"]}/{plan["check"]["n_steps"]} steps pass; demo step {k} '
          f'({st["asset_id"]} x{st["scale_mult"]:.2f}, build object {st["index"]}, resting on build object(s) '
          f'{st["supported_by"]}); world {d}')


def main(checks):
    WORLDS.mkdir(parents=True, exist_ok=True)
    if {'a', 'b'} & set(checks):
        prep_table('check_b_table', rtf=0.0)
    if 'd' in checks:
        prep_table('check_d_camera', camera=CAMERA, rtf=1.0)
    if 'c' in checks:
        prep_build()
    if {'e', 'f'} & set(checks):
        prep_arm()
    if 'g' in checks:
        prep_demo()


if __name__ == '__main__':
    main(sys.argv[1:] or list('abcdef'))
