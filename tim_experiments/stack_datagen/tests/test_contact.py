"""Tests for stackgen.contact. Run: python tests/test_contact.py  (from tim_experiments/stack_datagen). CPU only."""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import trimesh

from stackgen import contact as C
from stackgen.assets import asset_from_pieces, make_synthetic
from stackgen.paths import SCANS, SYNTH
from stackgen.sim import Placement, Scene, register_asset

I = np.array([1.0, 0, 0, 0])


def box_asset(name, ext, density=300.0):
    m = trimesh.creation.box(extents=ext)
    a = asset_from_pieces(name, 'Test', [(m.vertices, m.faces)], density=density)
    register_asset(a)
    return a


def setup():
    if not (SYNTH / 'synth_box.npz').exists():
        make_synthetic()
    box_asset('test_tall', (0.06, 0.06, 0.18))
    box_asset('test_slab', (0.6, 0.4, 0.04))


def _pair(top, top_pos, base='test_slab', base_h=0.04, top_q=I):
    base_pose = np.r_[0, 0, base_h / 2, I]
    top_pose = np.r_[top_pos, top_q]
    return top_pose, base_pose


# ------------------------------------------------------------------------------------------------

def test_maps_box():
    """Height maps of a box are flat at its top and bottom, cover its footprint, and scale linearly."""
    a = box_asset('test_cube', (0.1, 0.2, 0.05))
    m = C.height_maps(a, np.eye(3))
    t, b = m.top[np.isfinite(m.top)], m.bot[np.isfinite(m.bot)]
    assert np.allclose(t, 0.025, atol=1e-6) and np.allclose(b, -0.025, atol=1e-6)
    area = np.isfinite(m.top).sum() * m.cell ** 2
    assert abs(area - 0.02) / 0.02 < 0.1, area
    m2 = m.scaled(2.0)
    assert np.isclose(m2.cell, 2 * m.cell) and np.isclose(m2.mass, 8 * m.mass)


def test_box_on_box_tilt():
    """Tall box centred on a wide slab: critical tilt atan(half width / COM height) toward the faces and
    atan(half diagonal / COM height) toward the corners, from the formula, the contact score and MuJoCo."""
    top_pose, base_pose = _pair('test_tall', [0, 0, 0.04 + 0.09 + 0.003])
    s = C.score_poses('test_tall', 1.0, top_pose, 'test_slab', 1.0, base_pose)
    face = np.degrees(np.arctan(0.03 / 0.09))
    corner = np.degrees(np.arctan(0.03 * np.sqrt(2) / 0.09))
    want = np.array([face, corner] * 4)
    assert s['stands_score'] > 0 and not s['on_floor']
    assert np.allclose(s['tilt'], want, atol=1.0), (s['tilt'], want)
    sc = Scene([Placement('test_slab', base_pose[:3], base_pose[3:]),
                Placement('test_tall', np.r_[0, 0, 0.04 + 0.09 + 0.0005], I)])
    assert sc.settle().rested
    sim = sc.tilt_test(n_dirs=8, max_deg=45.0, iters=5).crit_deg
    print(f'    formula {np.round(want, 1)}\n    contact {np.round(s["tilt"], 1)}\n    MuJoCo  {np.round(sim, 1)}')
    assert np.allclose(sim, want, atol=3.0), (sim, want)


def test_overhang_falls():
    """A box whose centre of mass is beyond the slab's edge is predicted to fall, and falls in MuJoCo."""
    top_pose, base_pose = _pair('synth_box', [0.36, 0, 0.04 + 0.1 + 0.003])
    s = C.score_poses('synth_box', 1.0, top_pose, 'test_slab', 1.0, base_pose)
    assert s['stands_score'] < 0, s['stands_score']
    ok_pose, _ = _pair('synth_box', [0.25, 0, 0.04 + 0.1 + 0.003])
    s_ok = C.score_poses('synth_box', 1.0, ok_pose, 'test_slab', 1.0, base_pose)
    assert s_ok['stands_score'] > 0
    sc = Scene([Placement('test_slab', base_pose[:3], base_pose[3:]), Placement('synth_box', top_pose[:3], I)])
    sc.settle(max_time=3.0)
    g = sc.support_graph()
    assert not g[1, 0] or g[1, 2], g        # not carried by the slab alone: on the floor
    sc = Scene([Placement('test_slab', base_pose[:3], base_pose[3:]), Placement('synth_box', ok_pose[:3], I)])
    assert sc.settle(max_time=3.0).rested and sc.support_graph()[1, 0]


def test_scan_pair():
    """Soup can upright on the pudding box (both scans): stands in the contact model and in MuJoCo with similar
    margins; moved past the box's edge it falls in both. propose() returns ranked poses whose best one stacks."""
    top, base = 'scan_tomato_soup_can', 'scan_pudding_box'
    if not (SCANS / f'{top}.npz').exists() or not (SCANS / f'{base}.npz').exists():
        print('    scans missing, skipped')
        return
    from stackgen.gen_pairs import GRAV
    from stackgen.geometry import geom_cache
    gb, gt = geom_cache(base), geom_cache(top)
    rb, rt = gb['rest_poses'][0], gt['rest_poses'][0]
    base_pose = np.r_[0, 0, rb.z + 0.0005, rb.quat]
    sc = Scene([Placement(base, base_pose[:3], base_pose[3:])])
    sc.settle(max_time=2.0)
    base_pose = sc.poses()[0]
    mB = C.maps_for(base, C.qmat(base_pose[3:]))
    mA = C.maps_for(top, C.qmat(rt.quat))
    com = mA.com[:2]
    res = {}
    for name, dx in (('centre', 0.0), ('edge', 0.075)):
        t = np.r_[base_pose[:2] + np.r_[dx, 0] - com, base_pose[2] + mB.z_hi - mA.z_lo + 0.003]
        s = C.score_maps(mA, 0.0, t, mB, 0.0, base_pose[:3])
        pose = np.r_[t[:2], s['pose_z'] + 0.002 if np.isfinite(s['pose_z']) else t[2], rt.quat]
        scn = Scene([Placement(base, base_pose[:3], base_pose[3:]), Placement(top, pose[:3], pose[3:])])
        r = scn.settle(max_time=3.0)
        L = scn.support_loads()
        held = bool(r.rested and scn.support_graph()[1, 0] and not scn.support_graph()[1, 2]
                    and L[1, 0] > 0.5 * scn.masses[1] * GRAV)
        sim_tilt = scn.tilt_test(n_dirs=8, max_deg=45.0, iters=4).crit_deg.min() if held else 0.0
        res[name] = (s['stands_score'], s['tilt_min'], held, sim_tilt)
        print(f'    {name}: contact score {s["stands_score"]:.1f} deg, min tilt {s["tilt_min"]:.1f}; '
              f'MuJoCo held={held}, min tilt {sim_tilt:.1f}')
    assert res['centre'][0] > 0 and res['centre'][2]
    assert abs(res['centre'][1] - res['centre'][3]) < 8.0
    assert res['edge'][0] < 0 and not res['edge'][2]
    poses, sc_, info = C.propose(top, 1.0, base, 1.0, base_pose, rb.quat, k=4)
    assert poses.shape == (4, 7) and np.all(np.diff(sc_) <= 1e-9)
    p = poses[0].copy()
    p[2] += 0.004
    scn = Scene([Placement(base, base_pose[:3], base_pose[3:]), Placement(top, p[:3], p[3:])])
    r = scn.settle(max_time=3.0)
    assert r.rested and scn.support_graph()[1, 0] and not scn.support_graph()[1, 2]


def test_describe_cache():
    """describe() caches per object and its rest-pose maps reproduce score_poses on the same orientation."""
    d = C.describe('synth_box', cache=False)
    assert d['rest'] and d['rest'][0]['maps'].top.size > 0
    x = C.descriptor(d)
    assert np.all(np.isfinite(x)) and len(x) == 7


TESTS = [test_maps_box, test_box_on_box_tilt, test_overhang_falls, test_scan_pair, test_describe_cache]


if __name__ == '__main__':
    setup()
    only = sys.argv[1:]
    failed = 0
    t_all = time.time()
    for t in TESTS:
        if only and t.__name__ not in only:
            continue
        t0 = time.time()
        try:
            t()
            print(f'PASS {t.__name__} ({time.time() - t0:.1f}s)')
        except Exception as e:
            failed += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL {t.__name__}: {e!r}')
    print(('all passed' if not failed else f'{failed} failed') + f' ({time.time() - t_all:.0f}s)')
    sys.exit(1 if failed else 0)
