"""Demo g (not part of the default checks): the AR4 moves, with MoveIt, to above the pick pose and then to above
the place pose of one step of a place plan (stackgen.place_plan) for a small build shrunk into its workspace.
Motion only: nothing is grasped. Camera frames at both poses go to data/stackgen/ros/camera/demo_*.png.
PASS = both MoveIt goals reached (1 cm, 3 deg). Also reported, not judged: how far each object of the partial
build is from its planned pose in Gazebo before and after the motions.

World and goals: data/stackgen/ros/worlds/demo_place/ (prepare.py g)."""
import json
import time

import numpy as np

from arm import ArmClient, ArmSession, quat_angle_deg
from check_e_arm import save_frame
from check_f_moveit import CODES
from gzutil import OUT, GzWorld, Proc, finish, log, report

CHECK = 'check_g_place_demo'
POS_TOL, ROT_TOL_DEG = 0.01, 3.0


def main():
    wdir = OUT / 'worlds' / 'demo_place'
    info = json.loads((wdir / 'world.json').read_text())
    goals = info['meta']['goals_robot_frame']
    base = np.array(info['meta']['arm_base'])
    sess = ArmSession(CHECK + '_launch', moveit=True, world=wdir / 'world.sdf', base=base)
    bridge = Proc(['ros2', 'run', 'ros_gz_image', 'image_bridge', '/stackgen/camera/image'], CHECK + '_image')
    cli = ArmClient('stackgen_place_demo')
    res = {}
    try:
        want = ('joint_state_broadcaster', 'joint_trajectory_controller', 'gripper_controller')
        states = {}

        def ready():
            states.update(cli.controllers())
            return cli.js_count > 5 and all(states.get(c) == 'active' for c in want)
        if not cli.wait_for(ready, 600, 'arm + controllers'):
            return report(CHECK, False, f'arm not ready: {states}', dict(log=sess.tail(80)))
        cli.spin(2.0)
        gw = GzWorld(info['world'])
        names = [o['name'] for o in info['objects']]
        planned = {o['name']: np.array(o['pose']) for o in info['objects']}

        def moved():
            P = gw.model_poses(names, timeout=20.0)
            return {n: float(np.linalg.norm(P[n][:3] - planned[n][:3])) for n in names if n in P}
        res['objects_moved_before_m'] = moved()
        log('planning scene boxes:', cli.add_world_to_scene(wdir, base))
        cli.gripper(0.014)
        for name in ('above_pick', 'above_place'):
            g = np.array(goals[name])
            code, pt = cli.move_to_pose(g, planning_time=15.0, attempts=10)
            cli.spin(1.5)
            ee = cli.lookup('ee_link')
            r = dict(goal=g.tolist(), error_code=code, error=CODES.get(code, str(code)), planning_time_s=pt,
                     ee=ee.tolist() if ee is not None else None)
            if ee is not None:
                r.update(pos_err_m=float(np.linalg.norm(ee[:3] - g[:3])), rot_err_deg=quat_angle_deg(ee[3:], g[3:]))
            f = save_frame(cli, f'demo_{name}.png')
            r['frame'] = str(f) if f else None
            res[name] = r
            log(name, r['error'], r.get('pos_err_m'), r.get('rot_err_deg'))
        res['objects_moved_after_m'] = moved()
    finally:
        cli.close()
        bridge.stop()
        sess.stop(timeout=20)
    mv0 = res.pop('objects_moved_before_m', {})
    mv1 = res.pop('objects_moved_after_m', {})
    ok = all(r['error_code'] == 1 and r.get('pos_err_m', 1) <= POS_TOL and r.get('rot_err_deg', 99) <= ROT_TOL_DEG
             for r in res.values()) and len(res) == 2
    scene = (f'; objects within 2 cm of the plan in Gazebo: {sum(v <= 0.02 for v in mv0.values())}/{len(mv0)} '
             f'before the motions, {sum(v <= 0.02 for v in mv1.values())}/{len(mv1)} after '
             f'(largest move {1000 * max(mv1.values(), default=float("nan")):.0f} mm)')
    step = info['meta']['step']
    return report(CHECK, ok, f'plan {info["meta"]["plan"].split("/")[-1]} step {step}: ' + '; '.join(
        f'{k} {r["error"]} ({1000 * r.get("pos_err_m", float("nan")):.1f} mm, {r.get("rot_err_deg", float("nan")):.2f} deg)'
        for k, r in res.items()) + scene, dict(results=res, step=step, objects_moved_before_m=mv0,
                                               objects_moved_after_m=mv1))


if __name__ == '__main__':
    finish(CHECK, main)
