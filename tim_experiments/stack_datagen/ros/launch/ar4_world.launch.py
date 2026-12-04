"""AR4 arm (annin_ar4_*) in a stackgen world: Gazebo Harmonic server + gz_ros2_control + controllers (+ MoveIt).

    ros2 launch /ws/repo/tim_experiments/stack_datagen/ros/launch/ar4_world.launch.py \
        world:=/ws/out/worlds/check_e_ar4/world.sdf x:=0 y:=0 z:=0.75 moveit:=true gui:=false rviz:=false

Differences from annin_ar4_gazebo/gazebo.launch.py: our world (table, scanned objects, camera) instead of the
empty zero-gravity world, the arm spawned at (x, y, z, yaw), finite joint effort limits so that the arm holds itself
up under gravity (see _gazebo_urdf), headless by default, and MoveIt's move_group started here with the same
parameters as annin_ar4_moveit_config/moveit.launch.py (which always starts RViz; here RViz is optional).
"""
import os
import re
import subprocess
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue
from launch_ros.substitutions import FindPackageShare


_WAIT_FOR_CLOCK = """
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
rclpy.init()
n = rclpy.create_node('wait_for_clock')
t = [0.0]
n.create_subscription(Clock, '/clock', lambda m: t.__setitem__(0, m.clock.sec + 1e-9 * m.clock.nanosec), qos_profile_sensor_data)
while rclpy.ok() and t[0] < 0.5:
    rclpy.spin_once(n, timeout_sec=0.5)
"""


def _load_yaml(pkg, rel):
    with open(os.path.join(get_package_share_directory(pkg), rel)) as f:
        return yaml.safe_load(f)


def _controllers_file(tf_prefix=''):
    src = os.path.join(get_package_share_directory('annin_ar4_driver'), 'config', 'controllers.yaml')
    txt = open(src).read().replace('$(var tf_prefix)', tf_prefix)
    f = tempfile.NamedTemporaryFile('w', delete=False, suffix='.yaml', prefix='ar4_controllers_')
    f.write(txt)
    f.close()
    return f.name


def _gazebo_urdf(ar_model, ctrl, effort):
    """The AR4's Gazebo URDF, with two changes for a world with gravity and a table (the AR4's own world has
    neither):

    - Its joints have effort="-1" (no limit). Gazebo's bullet-featherstone engine uses that value directly as the
      velocity motor's force limit, so the motors get a negative limit and cannot hold the arm up. With effort > 0
      every effort="-1" becomes that value (N m for the arm joints, N for the gripper jaw).
    - link_1 (the turntable) has no collision shape here. Its mesh ends 3.5 mm above the base plate, and Bullet puts
      a 1 cm margin around mesh shapes, so it rubbed on the table top and friction held joint 1 still.
      MoveIt keeps link_1's collision shape (it uses its own copy of the description)."""
    xacro_file = os.path.join(get_package_share_directory('annin_ar4_description'), 'urdf', 'ar_gazebo.urdf.xacro')
    urdf = subprocess.run(['xacro', xacro_file, f'ar_model:={ar_model}', 'tf_prefix:=',
                           f'simulation_controllers:={ctrl}'], check=True, capture_output=True, text=True).stdout
    if effort > 0:
        urdf = re.sub(r'effort="\s*-1(\.0*)?\s*"', f'effort="{effort:g}"', urdf)
    urdf, n = re.subn(r'(<link\s+name="link_1"\s*>.*?)<collision>.*?</collision>', r'\1', urdf, count=1, flags=re.S)
    if n != 1:
        raise RuntimeError('link_1 collision not found in the AR4 URDF')
    return urdf


def _setup(context):
    world = LaunchConfiguration('world').perform(context)
    headless = LaunchConfiguration('gui').perform(context).lower() not in ('true', '1')
    ar_model = LaunchConfiguration('ar_model').perform(context)
    use_moveit = LaunchConfiguration('moveit').perform(context).lower() in ('true', '1')
    x, y, z, yaw = (LaunchConfiguration(k).perform(context) for k in ('x', 'y', 'z', 'yaw'))
    ctrl = _controllers_file('')
    sim_time = {'use_sim_time': True}

    effort = float(LaunchConfiguration('effort').perform(context))
    robot_description = {'robot_description': ParameterValue(_gazebo_urdf(ar_model, ctrl, effort), value_type=str)}

    gz_args = f'-r -v2 {"-s --headless-rendering " if headless else ""}{world}'
    actions = [
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(os.path.dirname(world), 'models')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([FindPackageShare('ros_gz_sim'), '/launch/gz_sim.launch.py']),
            launch_arguments={'gz_args': gz_args, 'on_exit_shutdown': 'True'}.items()),
        Node(package='ros_gz_bridge', executable='parameter_bridge', name='clock_bridge', output='screen',
             arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'], parameters=[sim_time]),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='both',
             parameters=[robot_description, sim_time]),
        Node(package='ros_gz_sim', executable='create', output='screen',
             arguments=['-name', 'ar4', '-topic', 'robot_description', '-x', x, '-y', y, '-z', z, '-Y', yaw]),
    ]
    # Controllers can only switch once the simulation steps, and Gazebo needs 30-50 s with these worlds before
    # its first step. So the spawner starts once /clock shows 0.5 s of simulated time. One spawner for all three
    # controllers: separate spawners share a file lock and give up after 5 x 20 s while another one holds it.
    # With MoveIt running, the spawner's first request to the controller manager sometimes gets no reply; it
    # retries after --service-call-timeout (3 attempts), and the retry has always worked.
    wait_clock = ExecuteProcess(cmd=['python3', '-c', _WAIT_FOR_CLOCK], name='wait_for_clock', output='log')
    spawner = Node(package='controller_manager', executable='spawner', output='screen', parameters=[sim_time],
                   arguments=['joint_state_broadcaster', 'joint_trajectory_controller', 'gripper_controller',
                              '-c', '/controller_manager', '--controller-manager-timeout', '300',
                              '--switch-timeout', '60', '--service-call-timeout', '30'])
    spawn = [wait_clock, RegisterEventHandler(OnProcessExit(target_action=wait_clock, on_exit=[spawner]))]
    actions += spawn

    if use_moveit:
        srdf = {'robot_description_semantic': ParameterValue(Command([
            FindExecutable(name='xacro'), ' ',
            PathJoinSubstitution([FindPackageShare('annin_ar4_moveit_config'), 'srdf', 'ar.srdf.xacro']),
            ' name:=', ar_model, ' tf_prefix:= include_gripper:=True']), value_type=str)}
        moveit_description = {'robot_description': ParameterValue(Command([
            FindExecutable(name='xacro'), ' ',
            PathJoinSubstitution([FindPackageShare('annin_ar4_description'), 'urdf', 'ar.urdf.xacro']),
            ' ar_model:=', ar_model, ' tf_prefix:= include_gripper:=True']), value_type=str)}
        kin = {'robot_description_kinematics': _load_yaml('annin_ar4_moveit_config', 'config/kinematics.yaml')}
        joint_limits = ParameterFile(PathJoinSubstitution([FindPackageShare('annin_ar4_moveit_config'),
                                                           'config/joint_limits.yaml']), allow_substs=True)
        pipelines = {'default_planning_pipeline': 'ompl', 'planning_pipelines': ['ompl', 'pilz'],
                     'ompl': _load_yaml('annin_ar4_moveit_config', 'config/ompl_planning.yaml'),
                     'pilz': _load_yaml('annin_ar4_moveit_config', 'config/pilz_planning.yaml')}
        controllers = ParameterFile(PathJoinSubstitution([FindPackageShare('annin_ar4_moveit_config'),
                                                          'config/controllers.yaml']), allow_substs=True)
        actions.append(Node(
            package='moveit_ros_move_group', executable='move_group', output='screen',
            parameters=[moveit_description, srdf, kin, joint_limits, pipelines,
                        {'moveit_controller_manager':
                         'moveit_simple_controller_manager/MoveItSimpleControllerManager'},
                        controllers,
                        {'moveit_manage_controllers': False,
                         'trajectory_execution.allowed_execution_duration_scaling': 1.2,
                         'trajectory_execution.allowed_goal_duration_margin': 0.5,
                         'trajectory_execution.allowed_start_tolerance': 0.01},
                        {'publish_planning_scene': True, 'publish_geometry_updates': True,
                         'publish_state_updates': True, 'publish_transforms_updates': True,
                         'publish_robot_description_semantic': True},
                        sim_time]))
        if LaunchConfiguration('rviz').perform(context).lower() in ('true', '1'):
            actions.append(Node(
                package='rviz2', executable='rviz2', output='log',
                arguments=['-d', os.path.join(get_package_share_directory('annin_ar4_moveit_config'), 'rviz',
                                              'moveit.rviz')],
                parameters=[moveit_description, srdf, kin, pipelines, sim_time]))
    return actions


def generate_launch_description():
    args = [
        DeclareLaunchArgument('world', description='world.sdf written by stackgen.export_sdf'),
        DeclareLaunchArgument('ar_model', default_value='mk3', choices=['mk1', 'mk2', 'mk3']),
        # used as $(var tf_prefix) inside the AR4's MoveIt config files; only the empty prefix is supported here
        DeclareLaunchArgument('tf_prefix', default_value=''),
        DeclareLaunchArgument('x', default_value='0.0'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('z', default_value='0.75'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('effort', default_value='100',
                              description='joint effort limit in Gazebo for the joints the URDF leaves unlimited'),
        DeclareLaunchArgument('moveit', default_value='false'),
        DeclareLaunchArgument('gui', default_value='false', description='Gazebo GUI (needs a display)'),
        DeclareLaunchArgument('rviz', default_value='false', description='RViz with the MoveIt panel (moveit:=true)'),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=_setup)])
