"""Check e: the AR4 spawned next to the table under gz_ros2_control. Controllers active, /joint_states
publishing, one joint-trajectory goal executed and measured within tolerance, the gripper opens and closes.
A camera frame of the scene after the motion is saved to data/stackgen/ros/camera/check_e_arm.png."""
import time

import numpy as np

from arm import GRIPPER_JOINTS, JOINTS, ArmClient, ArmSession
from gzutil import OUT, Proc, finish, log, report

CHECK = 'check_e_arm'
GOAL = [0.5, 0.35, -0.45, 0.4, 0.6, -0.5]       # rad, inside every joint's limits
TOL = 0.02                                       # rad, the controller's own goal tolerance
GRIP_OPEN, GRIP_CLOSED, GRIP_TOL = 0.014, 0.0, 0.0015


def save_frame(cli, name):
    from sensor_msgs.msg import Image
    from PIL import Image as PILImage
    frames = []
    sub = cli.node.create_subscription(Image, '/stackgen/camera/image', frames.append, 5)
    cli.wait_for(lambda: len(frames) >= 3, 60, 'camera frames')
    cli.node.destroy_subscription(sub)
    if not frames:
        return None
    m = frames[-1]
    a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
    p = OUT / 'camera' / name
    p.parent.mkdir(parents=True, exist_ok=True)
    PILImage.fromarray(a).save(p)
    return p


def main():
    t0 = time.time()
    sess = ArmSession(CHECK + '_launch')
    bridge = Proc(['ros2', 'run', 'ros_gz_image', 'image_bridge', '/stackgen/camera/image'], CHECK + '_image')
    cli = ArmClient()
    data = {}
    try:
        if not cli.wait_for(lambda: cli.js_count > 5, 600, '/joint_states'):
            return report(CHECK, False, 'no /joint_states', dict(log=sess.tail(60)))
        want = ('joint_state_broadcaster', 'joint_trajectory_controller', 'gripper_controller')
        states = {}

        def all_active():
            states.update(cli.controllers())
            return all(states.get(c) == 'active' for c in want)
        if not cli.wait_for(all_active, 300, 'controllers active'):
            return report(CHECK, False, f'controllers not active: {states}', dict(log=sess.tail(60)))
        data['controllers'] = dict(states)
        data['startup_s'] = time.time() - t0
        cli.spin(1.0)
        n0, t1 = cli.js_count, time.time()
        cli.spin(2.0)
        data['joint_states_hz_wall'] = (cli.js_count - n0) / (time.time() - t1)
        q0 = cli.joint_positions()
        log('start joints', np.round(q0, 4))
        err_code = cli.move_joints(GOAL, seconds=4.0)
        cli.spin(1.0)
        q1 = cli.joint_positions()
        err = np.abs(q1 - np.array(GOAL))
        log('goal', GOAL, 'measured', np.round(q1, 4), 'max err', err.max())
        data.update(start=q0.tolist(), goal=GOAL, measured=q1.tolist(), max_err_rad=float(err.max()),
                    traj_error_code=int(err_code) if err_code is not None else None)
        grip = {}
        for label, pos in (('open', GRIP_OPEN), ('closed', GRIP_CLOSED), ('open_again', GRIP_OPEN)):
            res = cli.gripper(pos)
            cli.spin(1.0)
            jaw = cli.joint_positions(GRIPPER_JOINTS)
            grip[label] = dict(target=pos, jaw1=float(jaw[0]), jaw2=float(jaw[1]),
                               reached=bool(res.reached_goal) if res else None)
            log('gripper', label, grip[label])
        data['gripper'] = grip
        frame = save_frame(cli, 'check_e_arm.png')
        data['frame'] = str(frame) if frame else None
    finally:
        cli.close()
        bridge.stop()
        sess.stop(timeout=20)
    arm_ok = data['max_err_rad'] <= TOL
    grip_ok = all(abs(g['jaw1'] - g['target']) <= GRIP_TOL and abs(g['jaw2'] - g['target']) <= GRIP_TOL
                  for g in data['gripper'].values())
    ok = arm_ok and grip_ok
    g = data['gripper']
    return report(CHECK, ok, (
        f'controllers {data["controllers"]}; /joint_states at {data["joint_states_hz_wall"]:.0f} Hz; trajectory goal '
        f'max error {data["max_err_rad"]:.4f} rad (tol {TOL}); gripper open {g["open"]["jaw1"] * 1000:.1f}/'
        f'{g["open"]["jaw2"] * 1000:.1f} mm, closed {g["closed"]["jaw1"] * 1000:.1f}/{g["closed"]["jaw2"] * 1000:.1f} mm '
        f'(jaw1/jaw2, target 14/0); up in {data["startup_s"]:.0f} s'), data)


if __name__ == '__main__':
    finish(CHECK, main)
