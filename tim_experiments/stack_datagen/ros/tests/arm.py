"""AR4 helpers for checks e and f and the place-plan demo (inside the container).

ArmSession starts ros/launch/ar4_world.launch.py (Gazebo server + AR4 under gz_ros2_control, optionally
MoveIt's move_group), and ArmClient wraps the ROS 2 side: controller states, /joint_states, the
joint_trajectory_controller and gripper_controller actions, MoveIt pose goals and TF lookups.
"""
import json
import math
import time

import numpy as np

from gzutil import OUT, ROS_DIR, Proc, log

JOINTS = [f'joint_{i}' for i in range(1, 7)]
GRIPPER_JOINTS = ['gripper_jaw1_joint', 'gripper_jaw2_joint']
WORLD_DIR = OUT / 'worlds' / 'check_e_ar4'


def arm_base():
    info = json.loads((WORLD_DIR / 'world.json').read_text())
    return np.array(info['meta'].get('arm_base', [0.0, 0.0, 0.75]), float)


class ArmSession(Proc):
    def __init__(self, name, moveit=False, world=WORLD_DIR / 'world.sdf', base=None):
        base = arm_base() if base is None else base
        cmd = ['ros2', 'launch', str(ROS_DIR / 'launch' / 'ar4_world.launch.py'), f'world:={world}',
               f'x:={base[0]}', f'y:={base[1]}', f'z:={base[2]}', f'moveit:={"true" if moveit else "false"}']
        super().__init__(cmd, name)


class ArmClient:
    def __init__(self, name='stackgen_arm_check'):
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.parameter import Parameter
        from sensor_msgs.msg import JointState
        from control_msgs.action import FollowJointTrajectory, GripperCommand
        import tf2_ros
        self.rclpy = rclpy
        rclpy.init()
        self.node = rclpy.create_node(name, parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.js = None
        self.js_count = 0
        self.node.create_subscription(JointState, '/joint_states', self._on_js, 20)
        self.traj = ActionClient(self.node, FollowJointTrajectory,
                                 '/joint_trajectory_controller/follow_joint_trajectory')
        self.grip = ActionClient(self.node, GripperCommand, '/gripper_controller/gripper_cmd')
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self.node)

    def _on_js(self, m):
        self.js = m
        self.js_count += 1

    def spin(self, seconds):
        t0 = time.time()
        while time.time() - t0 < seconds:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def wait_for(self, pred, timeout, what=''):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if pred():
                return True
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
        log(f'timeout waiting for {what}')
        return False

    def wait_future(self, fut, timeout):
        t0 = time.time()
        while not fut.done() and time.time() - t0 < timeout:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
        return fut.result() if fut.done() else None

    def controllers(self):
        """{name: state} from the controller manager. One client for the whole session: Fast DDS sometimes drops
        replies to a client it has only just discovered ("failed to send response ... (timeout)" in the log)."""
        from controller_manager_msgs.srv import ListControllers
        if not hasattr(self, '_list_cli'):
            self._list_cli = self.node.create_client(ListControllers, '/controller_manager/list_controllers')
        if not self._list_cli.wait_for_service(timeout_sec=5.0):
            return {}
        res = self.wait_future(self._list_cli.call_async(ListControllers.Request()), 10)
        return {c.name: c.state for c in res.controller} if res else {}

    def joint_positions(self, names=JOINTS):
        m = self.js
        if m is None:
            return None
        d = dict(zip(m.name, m.position))
        return np.array([d.get(n, np.nan) for n in names])

    def move_joints(self, q, seconds=4.0, timeout=60.0):
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        from builtin_interfaces.msg import Duration
        if not self.traj.wait_for_server(timeout_sec=30.0):
            raise RuntimeError('joint_trajectory_controller action server not available')
        g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = list(JOINTS)
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q]
        pt.velocities = [0.0] * len(JOINTS)
        pt.time_from_start = Duration(sec=int(seconds), nanosec=int((seconds % 1) * 1e9))
        g.trajectory.points = [pt]
        gh = self.wait_future(self.traj.send_goal_async(g), 30)
        if gh is None or not gh.accepted:
            raise RuntimeError('trajectory goal rejected')
        res = self.wait_future(gh.get_result_async(), timeout)
        return res.result.error_code if res else None

    def gripper(self, position, effort=10.0, timeout=30.0):
        from control_msgs.action import GripperCommand
        if not self.grip.wait_for_server(timeout_sec=30.0):
            raise RuntimeError('gripper_controller action server not available')
        g = GripperCommand.Goal()
        g.command.position = float(position)
        g.command.max_effort = float(effort)
        gh = self.wait_future(self.grip.send_goal_async(g), 30)
        if gh is None or not gh.accepted:
            raise RuntimeError('gripper goal rejected')
        res = self.wait_future(gh.get_result_async(), timeout)
        return res.result if res else None

    def lookup(self, target='ee_link', source='world', timeout=5.0):
        """(7,) x y z qw qx qy qz of `target` in `source` from TF (robot_state_publisher, measured joints)."""
        from rclpy.time import Time
        from rclpy.duration import Duration
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                tr = self.tf_buffer.lookup_transform(source, target, Time(), timeout=Duration(seconds=0.1))
                t, r = tr.transform.translation, tr.transform.rotation
                return np.array([t.x, t.y, t.z, r.w, r.x, r.y, r.z])
            except Exception:
                self.rclpy.spin_once(self.node, timeout_sec=0.1)
        return None

    def move_to_pose(self, pose7, link='ee_link', frame='world', pos_tol=0.003, rot_tol=0.03, planning_time=10.0,
                     attempts=5, velocity_scale=0.5, timeout=120.0, plan_only=False):
        """MoveIt pose goal through the move_group action. Returns (MoveItErrorCodes value, planning time)."""
        from moveit_msgs.action import MoveGroup
        from moveit_msgs.msg import Constraints, OrientationConstraint, PositionConstraint, BoundingVolume
        from shape_msgs.msg import SolidPrimitive
        from geometry_msgs.msg import Pose
        from rclpy.action import ActionClient
        if not hasattr(self, 'mg'):
            self.mg = ActionClient(self.node, MoveGroup, '/move_action')
        if not self.mg.wait_for_server(timeout_sec=60.0):
            raise RuntimeError('move_group action server not available')
        g = MoveGroup.Goal()
        r = g.request
        r.group_name = 'ar_manipulator'
        r.num_planning_attempts = attempts
        r.allowed_planning_time = planning_time
        r.max_velocity_scaling_factor = velocity_scale
        r.max_acceleration_scaling_factor = velocity_scale
        r.pipeline_id = 'ompl'
        r.workspace_parameters.header.frame_id = frame
        r.workspace_parameters.min_corner.x = r.workspace_parameters.min_corner.y = -1.0
        r.workspace_parameters.min_corner.z = -1.0
        r.workspace_parameters.max_corner.x = r.workspace_parameters.max_corner.y = 1.0
        r.workspace_parameters.max_corner.z = 1.5
        c = Constraints()
        pc = PositionConstraint()
        pc.header.frame_id = frame
        pc.link_name = link
        bv = BoundingVolume()
        sp = SolidPrimitive()
        sp.type = SolidPrimitive.SPHERE
        sp.dimensions = [pos_tol]
        bv.primitives = [sp]
        p = Pose()
        p.position.x, p.position.y, p.position.z = map(float, pose7[:3])
        p.orientation.w = 1.0
        bv.primitive_poses = [p]
        pc.constraint_region = bv
        pc.weight = 1.0
        oc = OrientationConstraint()
        oc.header.frame_id = frame
        oc.link_name = link
        oc.orientation.w, oc.orientation.x, oc.orientation.y, oc.orientation.z = map(float, pose7[3:7])
        oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = oc.absolute_z_axis_tolerance = rot_tol
        oc.weight = 1.0
        c.position_constraints = [pc]
        c.orientation_constraints = [oc]
        r.goal_constraints = [c]
        g.planning_options.plan_only = plan_only
        g.planning_options.replan = False
        gh = self.wait_future(self.mg.send_goal_async(g), 30)
        if gh is None or not gh.accepted:
            raise RuntimeError('MoveGroup goal rejected')
        res = self.wait_future(gh.get_result_async(), timeout)
        if res is None:
            return None, None
        return int(res.result.error_code.val), float(res.result.planning_time)

    def add_world_to_scene(self, world_dir, base, frame='world', pad=0.01, skip=()):
        """Give MoveIt the table top and every object of world.json (export_sdf) as boxes, so plans avoid them.
        Boxes are the objects' axis-aligned bounds plus `pad`, moved from Gazebo's frame to the robot frame (arm
        base at `base`, no yaw). Returns the number of boxes, or None if /apply_planning_scene is missing."""
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import CollisionObject, PlanningScene
        from moveit_msgs.srv import ApplyPlanningScene
        from shape_msgs.msg import SolidPrimitive
        info = json.loads((world_dir / 'world.json').read_text())
        boxes = []
        t = info.get('table')
        if t:
            top = 0.04
            cx, cy = t.get('center', [0, 0])
            sx, sy = t.get('size', [1.2, 0.8])
            h = float(t.get('height', 0.75))
            boxes.append(('table_top', [cx, cy, h - top / 2], [sx, sy, top]))
        for o in info['objects']:
            if o['name'] in skip:
                continue
            lo, hi = np.array(o['aabb'][0]), np.array(o['aabb'][1])
            boxes.append((o['name'], ((lo + hi) / 2).tolist(), (hi - lo + 2 * pad).tolist()))
        scene = PlanningScene()
        scene.is_diff = True
        for name, c, size in boxes:
            co = CollisionObject()
            co.header.frame_id = frame
            co.id = name
            sp = SolidPrimitive()
            sp.type = SolidPrimitive.BOX
            sp.dimensions = [float(v) for v in size]
            p = Pose()
            p.position.x, p.position.y, p.position.z = (float(c[i] - base[i]) for i in range(3))
            p.orientation.w = 1.0
            co.primitives = [sp]
            co.primitive_poses = [p]
            co.operation = CollisionObject.ADD
            scene.world.collision_objects.append(co)
        cli = self.node.create_client(ApplyPlanningScene, '/apply_planning_scene')
        if not cli.wait_for_service(timeout_sec=30.0):
            return None
        res = self.wait_future(cli.call_async(ApplyPlanningScene.Request(scene=scene)), 30)
        self.node.destroy_client(cli)
        return len(boxes) if res is not None and res.success else None

    def close(self):
        try:
            self.node.destroy_node()
        finally:
            if self.rclpy.ok():
                self.rclpy.shutdown()


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_angle_deg(q1, q2):
    q1 = np.asarray(q1, float) / np.linalg.norm(q1)
    q2 = np.asarray(q2, float) / np.linalg.norm(q2)
    return math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(q1, q2))))))
