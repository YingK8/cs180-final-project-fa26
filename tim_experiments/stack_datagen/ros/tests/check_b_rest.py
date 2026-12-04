"""Check b: five scanned objects released 2 mm above a table; after 3 simulated seconds each one must be within
2 cm of where MuJoCo (stackgen.sim, same start poses, same 3 s) puts it.

World and MuJoCo reference: data/stackgen/ros/worlds/check_b_table/ (written by prepare.py on the host).
"""
import json

import numpy as np

from gzutil import CHECKS, OUT, GzServer, GzWorld, finish, log, quat_angle_deg, report

CHECK = 'check_b_rest'
TOL = 0.02


def main():
    wdir = OUT / 'worlds' / 'check_b_table'
    info = json.loads((wdir / 'world.json').read_text())
    ref = json.loads((wdir / 'mujoco_ref.json').read_text())
    names = ref['names']
    h = float(info['table_height'])
    srv = GzServer(wdir / 'world.sdf', name=CHECK)
    try:
        g = GzWorld(info['world'])
        if not g.wait_ready(300):
            return report(CHECK, False, 'Gazebo did not come up', dict(log=srv.tail()))
        start = g.model_poses(names)
        n = int(round(ref['seconds'] / info['step']))
        wall, sim = g.step(n)
        final = g.model_poses(names, min_time=sim)
    finally:
        srv.stop()
    rows = []
    for i, nm in enumerate(names):
        gz = final[nm].copy()
        gz[2] -= h                                   # table top = MuJoCo floor
        gz0 = start[nm].copy()
        gz0[2] -= h
        mj = np.array(ref['final'][i])
        mj0 = np.array(ref['start'][i])
        rows.append(dict(name=nm, diff_mm=1000 * float(np.linalg.norm(gz[:3] - mj[:3])),
                         diff_xy_mm=1000 * float(np.linalg.norm(gz[:2] - mj[:2])),
                         diff_z_mm=1000 * float(gz[2] - mj[2]),
                         rot_diff_deg=quat_angle_deg(gz[3:], mj[3:]),
                         gz_move_mm=1000 * float(np.linalg.norm(gz[:3] - gz0[:3])),
                         mj_move_mm=1000 * float(np.linalg.norm(mj[:3] - mj0[:3])),
                         start_diff_mm=1000 * float(np.linalg.norm(gz0[:3] - mj0[:3]))))
    print(f'{"object":42s} {"|gz-mj| mm":>10s} {"xy":>6s} {"z":>6s} {"rot deg":>8s} {"gz move":>8s} {"mj move":>8s}')
    for r in rows:
        print(f'{r["name"]:42s} {r["diff_mm"]:10.2f} {r["diff_xy_mm"]:6.2f} {r["diff_z_mm"]:6.2f} '
              f'{r["rot_diff_deg"]:8.2f} {r["gz_move_mm"]:8.2f} {r["mj_move_mm"]:8.2f}')
    worst = max(r['diff_mm'] for r in rows)
    ok = worst <= TOL * 1000
    return report(CHECK, ok, f'{sum(r["diff_mm"] <= TOL * 1000 for r in rows)}/{len(rows)} objects within 2 cm of '
                  f'MuJoCo after {ref["seconds"]:g} s (worst {worst:.1f} mm); Gazebo ran {sim:.2f} s in {wall:.2f} s '
                  f'wall (RTF {sim / wall:.2f})',
                  dict(objects=rows, sim_s=sim, wall_s=wall, rtf=sim / wall, engine=info['engine'], step=info['step']))


if __name__ == '__main__':
    finish(CHECK, main)
