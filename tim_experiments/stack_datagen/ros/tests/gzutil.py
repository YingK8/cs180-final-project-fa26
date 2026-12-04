"""Helpers for the checks that run inside the stackgen-ros container (system python3 with rclpy + gz bindings).

- GzServer: start / stop a headless `gz sim -s` for a world exported by stackgen.export_sdf.
- GzWorld: talk to it over gz-transport: world statistics, step N iterations, current model poses (pose/info;
  scene/info only has the poses the models were loaded with).
- report(): print PASS / FAIL and write the result JSON to /ws/out/checks/.
"""
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get('STACKGEN_ROS_OUT', '/ws/out'))
CHECKS = OUT / 'checks'
LOGS = OUT / 'logs'
HERE = Path(__file__).resolve().parent
ROS_DIR = HERE.parent


def log(*a):
    print('[%s]' % time.strftime('%H:%M:%S'), *a, flush=True)


# ----------------------------------------------------------------------------------------------
# processes

class Proc:
    """A child process in its own process group, output to a log file; killed as a group."""

    def __init__(self, cmd, name, env=None, cwd=None):
        LOGS.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.log_path = LOGS / f'{name}.log'
        self._f = open(self.log_path, 'w')
        e = dict(os.environ)
        e.update(env or {})
        log(f'start {name}: {" ".join(map(str, cmd))}  (log {self.log_path})')
        self.p = subprocess.Popen([str(c) for c in cmd], stdout=self._f, stderr=subprocess.STDOUT, env=e, cwd=cwd,
                                  start_new_session=True)

    def alive(self):
        return self.p.poll() is None

    def tail(self, n=30):
        try:
            return '\n'.join(self.log_path.read_text(errors='replace').splitlines()[-n:])
        except OSError:
            return ''

    def _group_alive(self):
        self.p.poll()                                   # reap the leader if it has exited
        try:
            os.killpg(self.p.pid, 0)
            return True
        except ProcessLookupError:
            return False

    def stop(self, timeout=10):
        """Stop the whole process group, also when the leader already exited (a crashed `ros2 launch` can leave
        its gz server running): SIGINT, then SIGTERM, then SIGKILL, `timeout` s apart."""
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            if not self._group_alive():
                break
            try:
                os.killpg(self.p.pid, sig)
            except ProcessLookupError:
                break
            t0 = time.time()
            while time.time() - t0 < timeout and self._group_alive():
                time.sleep(0.2)
        self._f.close()


def resource_env(world_dir, extra=()):
    paths = [str(Path(world_dir) / 'models')] + [str(p) for p in extra]
    old = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    return {'GZ_SIM_RESOURCE_PATH': ':'.join(paths + ([old] if old else []))}


class GzServer(Proc):
    def __init__(self, world_sdf, name='gz_server', run=False, headless_rendering=False, verbose=2, extra_env=None):
        world_sdf = Path(world_sdf)
        cmd = ['gz', 'sim', '-s', f'-v{verbose}']
        if run:
            cmd.append('-r')
        if headless_rendering:
            cmd.append('--headless-rendering')
        cmd.append(str(world_sdf))
        env = resource_env(world_sdf.parent)
        env.update(extra_env or {})
        super().__init__(cmd, name, env=env)


# ----------------------------------------------------------------------------------------------
# gz-transport

class GzWorld:
    def __init__(self, world='stackgen'):
        from gz.transport13 import Node
        from gz.msgs10.world_stats_pb2 import WorldStatistics
        from gz.msgs10.pose_v_pb2 import Pose_V
        self.world = world
        self.node = Node()
        self.stats = None
        self.pose_msg = None
        self._lock = threading.Lock()
        self.node.subscribe(WorldStatistics, f'/world/{world}/stats', self._on_stats)
        self.node.subscribe(Pose_V, f'/world/{world}/pose/info', self._on_pose)

    def _on_stats(self, msg):
        with self._lock:
            self.stats = msg

    def _on_pose(self, msg):
        with self._lock:
            self.pose_msg = msg

    def sim_time(self):
        s = self.stats
        return None if s is None else s.sim_time.sec + 1e-9 * s.sim_time.nsec

    def iterations(self):
        s = self.stats
        return None if s is None else int(s.iterations)

    def wait_ready(self, timeout=120.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.stats is not None and self.scene(timeout_ms=2000) is not None:
                return True
            time.sleep(0.5)
        return False

    def control(self, pause=None, multi_step=0, timeout_ms=5000):
        from gz.msgs10.world_control_pb2 import WorldControl
        from gz.msgs10.boolean_pb2 import Boolean
        req = WorldControl()
        if pause is not None:
            req.pause = bool(pause)
        if multi_step:
            req.multi_step = int(multi_step)
            req.pause = True
        ok, rep = self.node.request(f'/world/{self.world}/control', req, WorldControl, Boolean, timeout_ms)
        return bool(ok and rep.data)

    def step(self, n, timeout=600.0):
        """Run exactly n iterations from a paused state. Returns (wall seconds, sim seconds advanced)."""
        it0 = None
        t0 = time.time()
        while it0 is None and time.time() - t0 < 30:
            it0 = self.iterations()
            time.sleep(0.05)
        t0s = self.sim_time()
        t0 = time.time()
        if not self.control(multi_step=n):
            raise RuntimeError('world control request failed')
        target = it0 + n
        while time.time() - t0 < timeout:
            it = self.iterations()
            if it is not None and it >= target:
                break
            time.sleep(0.01)
        else:
            raise TimeoutError(f'{n} iterations did not finish in {timeout} s (at {self.iterations()})')
        wall = time.time() - t0
        return wall, self.sim_time() - t0s

    def scene(self, timeout_ms=10000):
        from gz.msgs10.empty_pb2 import Empty
        from gz.msgs10.scene_pb2 import Scene
        ok, rep = self.node.request(f'/world/{self.world}/scene/info', Empty(), Empty, Scene, timeout_ms)
        return rep if ok else None

    def model_names(self):
        sc = self.scene()
        return [m.name for m in sc.model] if sc is not None else []

    def model_poses(self, names=None, min_time=None, timeout=10.0):
        """{model name: (7,) x y z qw qx qy qz} in the world frame, from the latest /world/<w>/pose/info message
        (scene/info only holds the initial poses). Waits for a message stamped at or after min_time (s); if the
        world is paused and none comes, one more iteration is stepped to make the broadcaster publish."""
        t0 = time.time()
        nudged = False
        while True:
            m = self.pose_msg
            if m is not None:
                st = m.header.stamp.sec + 1e-9 * m.header.stamp.nsec
                if min_time is None or st >= min_time - 1e-6:
                    break
            if time.time() - t0 > timeout / 2 and not nudged:
                self.control(multi_step=1)
                nudged = True
            if time.time() - t0 > timeout:
                raise TimeoutError('no pose/info message for the requested time')
            time.sleep(0.02)
        out = {}
        for p in m.pose:
            if names is not None and p.name not in names:
                continue
            if p.name in out:              # link / collision entries reuse names; the model comes first
                continue
            a, q = p.position, p.orientation
            out[p.name] = np.array([a.x, a.y, a.z, q.w, q.x, q.y, q.z])
        return out


# ----------------------------------------------------------------------------------------------
# geometry helpers

def quat_angle_deg(q1, q2):
    q1 = np.asarray(q1, float) / np.linalg.norm(q1)
    q2 = np.asarray(q2, float) / np.linalg.norm(q2)
    return math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(q1, q2))))))


# ----------------------------------------------------------------------------------------------
# reporting

def report(check, ok, summary, data=None):
    CHECKS.mkdir(parents=True, exist_ok=True)
    res = dict(check=check, status='PASS' if ok else 'FAIL', summary=summary, time=time.strftime('%Y-%m-%d %H:%M:%S'))
    res.update(data or {})
    (CHECKS / f'{check}.json').write_text(json.dumps(res, indent=1, default=float))
    print(f'\n{res["status"]}  {check}: {summary}\n', flush=True)
    return 0 if ok else 1


def finish(check, fn):
    """Run fn() -> exit code; an exception is a FAIL with the traceback in the result."""
    try:
        code = fn()
    except Exception as e:
        import traceback
        traceback.print_exc()
        code = report(check, False, f'error: {type(e).__name__}: {e}')
    sys.exit(code)
