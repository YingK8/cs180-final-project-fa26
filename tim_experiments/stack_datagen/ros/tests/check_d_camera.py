"""Check d: an RGB camera in the table world; one frame comes to ROS 2 through ros_gz_image and is saved to
data/stackgen/ros/camera/check_d_rgb.png. Rendering is headless (EGL); the renderer in use is reported."""
import re
import time

import numpy as np

from gzutil import OUT, GzServer, Proc, finish, log, report

CHECK = 'check_d_camera'
TOPIC = '/stackgen/camera/image'


def renderer_info():
    """GL renderer string from Ogre's log (written by gz-rendering ogre2)."""
    import glob
    import os
    for f in glob.glob(os.path.expanduser('~/.gz/rendering/ogre2.log')):
        txt = open(f, errors='replace').read()
        m = re.findall(r'GL_RENDERER\s*=\s*(.+)', txt)
        if m:
            return m[-1].strip()
    return 'unknown'


def main():
    import rclpy
    from sensor_msgs.msg import Image
    from PIL import Image as PILImage

    world = OUT / 'worlds' / 'check_d_camera' / 'world.sdf'
    srv = GzServer(world, name=CHECK + '_gz', run=True, headless_rendering=True)
    bridge = Proc(['ros2', 'run', 'ros_gz_image', 'image_bridge', TOPIC], CHECK + '_bridge')
    rclpy.init()
    node = rclpy.create_node('stackgen_check_camera')
    frames = []
    node.create_subscription(Image, TOPIC, lambda m: frames.append(m), 5)
    t0 = time.time()
    try:
        # wait for the objects to settle (~2 s sim) and keep a frame taken after that
        while time.time() - t0 < 300 and len(frames) < 12:
            rclpy.spin_once(node, timeout_sec=0.2)
            if not srv.alive():
                return report(CHECK, False, 'gz sim exited', dict(log=srv.tail()))
    finally:
        node.destroy_node()
        rclpy.shutdown()
        bridge.stop()
        srv.stop()
    if not frames:
        return report(CHECK, False, 'no image on ROS within 300 s', dict(gz_log=srv.tail(), bridge_log=bridge.tail()))
    m = frames[-1]
    ch = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4}.get(m.encoding)
    if ch is None:
        return report(CHECK, False, f'unexpected encoding {m.encoding}')
    a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * ch].reshape(m.height, m.width, ch)
    if m.encoding.startswith('bgr'):
        a = a[..., [2, 1, 0]]
    a = a[..., :3]
    out = OUT / 'camera'
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'check_d_rgb.png'
    PILImage.fromarray(a).save(path)
    stamp = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
    std = float(a.reshape(-1, 3).std(0).mean())
    gl = renderer_info()
    ok = m.width > 0 and std > 5.0
    return report(CHECK, ok, f'{len(frames)} frames received, saved {m.width}x{m.height} {m.encoding} frame '
                  f'(sim t={stamp:.2f} s, pixel std {std:.1f}) to data/stackgen/ros/camera/{path.name}; '
                  f'renderer: {gl}',
                  dict(path=str(path), width=m.width, height=m.height, encoding=m.encoding, n_frames=len(frames),
                       stamp=stamp, pixel_std=std, renderer=gl))


if __name__ == '__main__':
    finish(CHECK, main)
