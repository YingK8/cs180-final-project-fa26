"""Check c: a planner build (33 scanned objects) opened in Gazebo at its final poses; after 5 simulated seconds,
how many objects are still within 2 cm of where the planner left them, and the real-time factor.

PASS = every object within 2 cm. A FAIL here is a physics finding about Gazebo vs MuJoCo, not a broken setup;
the numbers are in data/stackgen/ros/checks/check_c_build.json.
"""
import json
import time

import numpy as np

from gzutil import OUT, GzServer, GzWorld, finish, log, quat_angle_deg, report

CHECK = 'check_c_build'
TOL = 0.02


def main():
    wdir = next(iter(sorted((OUT / 'worlds').glob('check_c_*'))))
    info = json.loads((wdir / 'world.json').read_text())
    ref = json.loads((wdir / 'mujoco_ref.json').read_text())
    names = ref['names']
    t0 = time.time()
    srv = GzServer(wdir / 'world.sdf', name=CHECK)
    try:
        g = GzWorld(info['world'])
        if not g.wait_ready(900):
            return report(CHECK, False, 'Gazebo did not come up', dict(log=srv.tail()))
        load_s = time.time() - t0
        start = g.model_poses(names)
        n = int(round(ref['seconds'] / info['step']))
        wall, sim = g.step(n)
        final = g.model_poses(names, min_time=sim)
        # a second, real-time-paced second: the RTF Gazebo reaches with the world's own pacing switched off
    finally:
        srv.stop()
    rows = []
    for i, nm in enumerate(names):
        p0 = np.array(info['objects'][i]['pose'])         # the build's final pose
        gz, gz0 = final[nm], start[nm]
        mj = np.array(ref['final'][i])
        rows.append(dict(name=nm, scale=info['objects'][i]['scale_mult'],
                         move_mm=1000 * float(np.linalg.norm(gz[:3] - p0[:3])),
                         rot_deg=quat_angle_deg(gz[3:], p0[3:]),
                         start_err_mm=1000 * float(np.linalg.norm(gz0[:3] - p0[:3])),
                         mj_move_mm=1000 * float(np.linalg.norm(mj[:3] - p0[:3]))))
    rows_sorted = sorted(rows, key=lambda r: -r['move_mm'])
    print(f'{"object":44s} {"scale":>5s} {"gz move mm":>10s} {"rot deg":>8s} {"mujoco move mm":>14s}')
    for r in rows_sorted:
        print(f'{r["name"]:44s} {r["scale"]:5.2f} {r["move_mm"]:10.1f} {r["rot_deg"]:8.2f} {r["mj_move_mm"]:14.2f}')
    n_ok = sum(r['move_mm'] <= TOL * 1000 for r in rows)
    mj_ok = sum(r['mj_move_mm'] <= TOL * 1000 for r in rows)
    rtf = sim / wall
    ok = n_ok == len(rows)
    summary = (f'build {ref["build"]}: {n_ok}/{len(rows)} objects within 2 cm after {ref["seconds"]:g} s in Gazebo '
               f'(MuJoCo, same start: {mj_ok}/{len(rows)}); max move {rows_sorted[0]["move_mm"]:.0f} mm; '
               f'RTF {rtf:.2f} (unthrottled, {sim:.1f} s sim in {wall:.1f} s wall); world load {load_s:.0f} s')
    return report(CHECK, ok, summary, dict(objects=rows, n_within=n_ok, n=len(rows), mujoco_n_within=mj_ok,
                                           rtf=rtf, sim_s=sim, wall_s=wall, load_s=load_s, engine=info['engine'],
                                           step=info['step']))


if __name__ == '__main__':
    finish(CHECK, main)
