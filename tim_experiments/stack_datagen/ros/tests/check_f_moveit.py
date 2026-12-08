"""Check f: MoveIt 2 (move_group, OMPL) plans and executes a motion of the AR4 to a pose goal above the table:
end effector (ee_link) 30 cm in front of the arm base and 20 cm above the table top, gripper pointing straight
down. The table and the objects are in MoveIt's planning scene as boxes. PASS = MoveIt reports SUCCESS and the measured end-effector pose (TF from the joint states Gazebo reports)
is within 1 cm and 3 degrees of the goal."""
import time

import numpy as np

from arm import WORLD_DIR, ArmClient, ArmSession, arm_base, quat_angle_deg
from gzutil import finish, log, report

CHECK = 'check_f_moveit'
# goal in the robot's root frame `world` (= the arm base on the table top), gripper pointing down
# (ee_link +z is the gripper's approach axis; quaternion wxyz (0, 1, 0, 0) is a half turn about x)
GOAL = np.array([0.30, 0.0, 0.20, 0.0, 1.0, 0.0, 0.0])
POS_TOL, ROT_TOL_DEG = 0.01, 3.0
CODES = {1: 'SUCCESS', 99999: 'FAILURE', -1: 'PLANNING_FAILED', -2: 'INVALID_MOTION_PLAN',
         -3: 'MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE', -4: 'CONTROL_FAILED', -6: 'TIMED_OUT',
         -7: 'PREEMPTED', -10: 'START_STATE_IN_COLLISION', -12: 'GOAL_IN_COLLISION', -31: 'NO_IK_SOLUTION'}


def main():
    t0 = time.time()
    sess = ArmSession(CHECK + '_launch', moveit=True)
    cli = ArmClient('stackgen_check_moveit')
    data = {}
    try:
        want = ('joint_state_broadcaster', 'joint_trajectory_controller', 'gripper_controller')
        states = {}

        def ready():
            states.update(cli.controllers())
            return cli.js_count > 5 and all(states.get(c) == 'active' for c in want)
        if not cli.wait_for(ready, 600, 'arm + controllers'):
            return report(CHECK, False, f'arm not ready: {states}', dict(log=sess.tail(80)))
        data['startup_s'] = time.time() - t0
        cli.spin(2.0)
        n = cli.add_world_to_scene(WORLD_DIR, arm_base())
        data['scene_boxes'] = n
        log('planning scene: table and objects as boxes:', n)
        start = cli.lookup('ee_link')
        data['ee_start'] = start.tolist() if start is not None else None
        log('ee start', np.round(start, 4) if start is not None else None)
        tm = time.time()
        code, ptime = cli.move_to_pose(GOAL, planning_time=10.0)
        tm = time.time() - tm
        data.update(error_code=code, error=CODES.get(code, str(code)), planning_time_s=ptime, plan_execute_wall_s=tm)
        log('move_group result', code, CODES.get(code), 'planning', ptime, 'plan + execute wall', round(tm, 2))
        cli.spin(1.5)
        ee = cli.lookup('ee_link')
        data['ee_final'] = ee.tolist() if ee is not None else None
        data['joints_final'] = cli.joint_positions().tolist()
    finally:
        cli.close()
        sess.stop(timeout=20)
    if ee is None:
        return report(CHECK, False, f'MoveIt {data["error"]}; no TF for ee_link', data)
    perr = float(np.linalg.norm(ee[:3] - GOAL[:3]))
    rerr = quat_angle_deg(ee[3:], GOAL[3:])
    data.update(pos_err_m=perr, rot_err_deg=rerr, goal=GOAL.tolist())
    ok = code == 1 and perr <= POS_TOL and rerr <= ROT_TOL_DEG
    return report(CHECK, ok, f'MoveIt {data["error"]} (plan + execute {tm:.1f} s wall); measured ee_link {np.round(ee[:3], 3).tolist()} '
                  f'vs goal {GOAL[:3].tolist()}: {perr * 1000:.1f} mm, {rerr:.2f} deg', data)


if __name__ == '__main__':
    finish(CHECK, main)
