"""Check a: a headless Gazebo server starts and /clock advances on the ROS 2 side through ros_gz_bridge."""
import time

from gzutil import OUT, GzServer, Proc, finish, log, report

CHECK = 'check_a_clock'


def main():
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock

    world = OUT / 'worlds' / 'check_b_table' / 'world.sdf'
    t_start = time.time()
    srv = GzServer(world, name=CHECK + '_gz', run=True)
    bridge = Proc(['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge', '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
                  CHECK + '_bridge')
    rclpy.init()
    node = rclpy.create_node('stackgen_check_clock')
    stamps = []
    node.create_subscription(Clock, '/clock', lambda m: stamps.append((time.time(), m.clock.sec + 1e-9 * m.clock.nanosec)),
                             QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT))
    try:
        t0 = time.time()
        while time.time() - t0 < 300 and len(stamps) < 1:
            rclpy.spin_once(node, timeout_sec=0.2)
            if not srv.alive():
                return report(CHECK, False, 'gz sim exited', dict(log=srv.tail()))
        if not stamps:
            return report(CHECK, False, 'no /clock message within 300 s', dict(gz_log=srv.tail(), bridge_log=bridge.tail()))
        first_wall = time.time() - t_start
        t1 = time.time()
        while time.time() - t1 < 5.0:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        bridge.stop()
        srv.stop()
    sims = [s for _, s in stamps]
    mono = all(b >= a for a, b in zip(sims, sims[1:]))
    adv = sims[-1] - sims[0]
    wall = stamps[-1][0] - stamps[0][0]
    ok = mono and adv > 1.0 and len(stamps) > 10
    return report(CHECK, ok, f'{len(stamps)} /clock messages on ROS 2, sim time {sims[0]:.2f} -> {sims[-1]:.2f} s '
                  f'(+{adv:.2f} s in {wall:.2f} s wall, monotonic {mono}); first message {first_wall:.1f} s after start',
                  dict(n=len(stamps), sim_first=sims[0], sim_last=sims[-1], wall=wall, monotonic=mono,
                       startup_s=first_wall))


if __name__ == '__main__':
    finish(CHECK, main)
