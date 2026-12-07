"""Tests for stackgen.sim. Run: python tests/test_sim.py  (from tim_experiments/stack_datagen)."""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import trimesh

from stackgen.assets import asset_from_pieces, make_synthetic
from stackgen.paths import ASSETS, QA, SYNTH
from stackgen.sim import Placement, Scene, _qmat, quat_from_axis_angle, register_asset

I = np.array([1.0, 0, 0, 0])
OUT = QA / 'sim'


def box_asset(name, ext, density=300.0):
    m = trimesh.creation.box(extents=ext)
    a = asset_from_pieces(name, 'Test', [(m.vertices, m.faces)], density=density)
    register_asset(a)
    return a


def box_crit(ext, mu, n_dirs=8, max_deg=45.0):
    """Analytic critical tilt of a box on the floor per azimuth: min(tip, slide, cap).

    Tipping: the gravity line through the COM leaves the support rectangle, i.e. tan(theta) = r(az) / (h/2)
    with r the distance from the centre to the rectangle boundary along the azimuth. Sliding: tan(theta) = mu.
    """
    w, d, h = ext
    out = []
    for k in range(n_dirs):
        a = 2 * np.pi * k / n_dirs
        c, s = abs(np.cos(a)), abs(np.sin(a))
        r = min(w / 2 / c if c > 1e-9 else np.inf, d / 2 / s if s > 1e-9 else np.inf)
        out.append(min(np.degrees(np.arctan(r / (h / 2))), np.degrees(np.arctan(mu)), max_deg))
    return np.array(out)


def setup():
    if not (SYNTH / 'synth_box.npz').exists():
        make_synthetic()


# ------------------------------------------------------------------------------------------------

def test_build_and_poses():
    q = quat_from_axis_angle([0, 0, 1], 0.3)
    s = Scene([Placement('synth_slab', [0.1, 0.2, 0.0205], q), Placement('synth_box', [0, 0, 0.5], I, scale_mult=0.5)])
    p = s.poses()
    assert p.shape == (2, 7)
    assert np.allclose(p[0, :3], [0.1, 0.2, 0.0205]) and np.allclose(abs(p[0, 3:] @ q), 1)
    # scaled mass / inertia
    a = s._geoms[1].asset
    b = s._body[1]
    assert np.isclose(s.model.body_mass[b], a.mass * 0.125)
    assert np.isclose(np.sort(s.model.body_inertia[b]).sum(), np.trace(a.inertia) * 0.5 ** 5, rtol=1e-6)
    p[1, :3] = [0.3, 0, 0.3]
    s.set_poses(p)
    assert np.allclose(s.poses()[1, :3], [0.3, 0, 0.3])
    # build time with warm cache
    t = time.perf_counter()
    for _ in range(10):
        Scene([Placement('synth_table', [0, 0, 0.38], I), Placement('synth_bowl', [0, 0, 1], I)])
    dt = (time.perf_counter() - t) / 10
    print(f'  build (table+bowl, 18 meshes, warm cache): {dt * 1e3:.2f} ms')
    assert dt < 0.05


def test_rest_drift():
    """Box on slab on floor: 10 s of sim after settling, sub-millimetre drift."""
    s = Scene([Placement('synth_slab', [0, 0, 0.0205], I), Placement('synth_box', [0.1, 0.05, 0.142], I)])
    r = s.settle()
    assert r.rested and not r.blew_up, r
    r = s.settle(max_time=10.0, window=1e9)
    print(f'  rest drift over 10 s: slab {r.corner_disp[0] * 1e3:.4f} mm, box {r.corner_disp[1] * 1e3:.4f} mm')
    assert r.corner_disp.max() < 1e-3
    assert r.max_speed < 1e-4


def _incline(deg, mu=0.6):
    q = quat_from_axis_angle([0, 1, 0], np.radians(deg))
    R = _qmat(q)
    slab_c = np.array([0, 0, 0.5])
    box_c = slab_c + R @ np.array([0, 0, 0.02 + 0.1 + 0.0005])
    s = Scene([Placement('synth_slab', slab_c, q, fixed=True), Placement('synth_box', box_c, q)], friction=mu)
    s.settle(max_time=0.5, window=1e9)
    return s.settle(max_time=10.0, window=1e9)


def test_incline():
    r20 = _incline(20)
    r40 = _incline(40)
    print(f'  20 deg incline, mu 0.6: box moved {r20.corner_disp[1] * 1e3:.4f} mm in 10 s')
    print(f'  40 deg incline, mu 0.6: box moved {r40.corner_disp[1] * 1e3:.1f} mm in 10 s')
    assert r20.corner_disp[1] < 1e-3
    assert r40.corner_disp[1] > 0.1


def test_small_and_large_objects():
    box_asset('t_earphone', (0.05, 0.015, 0.01), density=1000)       # 7.5 g
    cases = {
        'earphone drop': [Placement('t_earphone', [0, 0, 0.03], quat_from_axis_angle([1, 1, 0], 0.4))],
        'mug (bowl x0.4) drop': [Placement('synth_bowl', [0, 0, 0.05], quat_from_axis_angle([1, 0, 0], 0.2), scale_mult=0.4)],
        'earphone in mug': [Placement('synth_bowl', [0, 0, 0.0205], I, scale_mult=0.4),
                            Placement('t_earphone', [0, 0, 0.04], quat_from_axis_angle([0, 1, 1], 0.7))],
        '1.5 m table': [Placement('synth_table', [0, 0, 0.47], I, scale_mult=1.25)],
        'earphone on table': [Placement('synth_table', [0, 0, 0.375], I),
                              Placement('t_earphone', [0.2, 0.1, 0.76], I)],
    }
    for name, pl in cases.items():
        s = Scene(pl)
        r = s.settle(max_time=4.0)
        r2 = s.settle(max_time=5.0, window=1e9)
        c = s.contacts()
        print(f'  {name:22s} rested {r.rested} in {r.sim_time:.2f}s, post-rest drift {r2.corner_disp.max() * 1e3:.4f} mm, '
              f'max penetration {-c.dist.min() * 1e3:.3f} mm')
        assert r.rested and not r.blew_up
        assert r2.corner_disp.max() < 1e-3
        assert -c.dist.min() < 1e-3


def test_tilt_analytic():
    """Topple at atan(w/h) with high friction, slide at atan(mu) otherwise; all 8 azimuths."""
    cases = [((0.1, 0.1, 0.3), 1.5, 'topple'), ((0.1, 0.1, 0.2), 1.5, 'topple'), ((0.015, 0.02, 0.05), 1.5, 'topple'),
             ((0.03, 0.03, 0.6), 1.5, 'topple'), ((0.5, 0.5, 1.5), 1.5, 'topple'),
             ((0.2, 0.2, 0.2), 0.6, 'slide'), ((0.3, 0.3, 0.1), 0.3, 'slide'), ((0.05, 0.02, 0.015), 0.6, 'slide')]
    errs = []
    for k, (ext, mu, mode) in enumerate(cases):
        box_asset(f't_tilt{k}', ext)
        s = Scene([Placement(f't_tilt{k}', [0, 0, ext[2] / 2 + 0.001], I)], friction=mu)
        assert s.settle().rested
        p0 = s.poses()
        t = s.tilt_test(n_dirs=8, max_deg=45.0)
        an = box_crit(ext, mu)
        e = t.crit_deg - an
        errs.append(e)
        print(f'  {str(ext):22s} mu {mu}: sim {t.crit_deg.round(1)} analytic {an.round(1)} '
              f'err [{e.min():+.2f}, {e.max():+.2f}] modes {set(t.mode)} trials {t.n_trials} sim {t.sim_time:.1f}s wall {t.wall_time:.3f}s')
        assert np.abs(e).max() < 1.5, (ext, mu, t.crit_deg, an)
        assert set(t.mode) == {mode}, t.mode
        assert (t.first_obj == 0).all()
        assert np.allclose(s.poses(), p0), 'state not restored'
        assert np.allclose(s.model.opt.gravity, [0, 0, -9.81])
    errs = np.concatenate(errs)
    print(f'  tilt error over {len(errs)} (case, azimuth): mean {errs.mean():+.2f} rms {np.sqrt((errs ** 2).mean()):.2f} '
          f'max |err| {np.abs(errs).max():.2f} deg')


def test_tilt_capped_and_stack():
    s = Scene([Placement('synth_slab', [0, 0, 0.0205], I)], friction=1.5)
    s.settle()
    t = s.tilt_test(max_deg=30.0)
    assert t.capped.all() and np.allclose(t.crit_deg, 30.0) and (t.first_obj == -1).all()
    # box on slab: the box (top) slides first at atan(0.6), same as everything else here
    s = Scene([Placement('synth_slab', [0, 0, 0.0205], I), Placement('synth_box', [0.1, 0.05, 0.142], I)])
    s.settle()
    t = s.tilt_test()
    assert np.abs(t.crit_deg - np.degrees(np.arctan(0.6))).max() < 1.5, t.crit_deg


def test_contacts_and_support():
    s = Scene([Placement('synth_table', [0, 0, 0.3805], I), Placement('synth_box', [0.2, 0.1, 0.3805 + 0.37 + 0.101], I)])
    s.settle()
    c = s.contacts()
    table, box = s._geoms[0].asset, s._geoms[1].asset
    floor = c.a == -1
    assert floor.sum() >= 4 and (c.b[floor] == 0).all()
    legs = set(table.part_names[table.piece_part[c.geom_piece_b[floor]]])
    assert legs == {'table/leg'}, legs
    tb = (c.a == 0) & (c.b == 1)
    assert tb.sum() >= 3
    assert set(table.part_names[table.piece_part[c.geom_piece_a[tb]]]) == {'table/tabletop'}
    # positions in canonical (unscaled) frames: box bottom face z = -0.1, tabletop top z = 0.37
    assert np.allclose(c.pos_b[tb][:, 2], -0.1, atol=1e-3)
    assert np.allclose(c.pos_a[tb][:, 2], 0.37, atol=1e-3)
    assert np.allclose(c.normal_world[tb], [0, 0, 1], atol=1e-3)
    # forces balance weights
    g = 9.81
    assert np.isclose(c.force[tb].sum(), s.masses[1] * g, rtol=0.02)
    assert np.isclose(c.force[floor].sum(), s.masses.sum() * g, rtol=0.02)
    S = s.support_graph()
    assert S.tolist() == [[False, False, True], [True, False, False]], S
    # scale_mult: contact positions are divided by the scale (canonical asset coordinates)
    s = Scene([Placement('synth_box', [0, 0, 0.2005], I, scale_mult=2.0)])
    s.settle()
    c = s.contacts()
    assert np.allclose(c.pos_b[:, 2], -0.1, atol=1e-3) and np.allclose(np.abs(c.pos_b[:, :2]).max(), 0.1, atol=1e-3)


def test_tower_support_graph():
    rng = np.random.default_rng(0)
    pl, z = [], 0.0
    for k in range(10):
        pl.append(Placement('synth_slab', [rng.normal(0, 0.01), rng.normal(0, 0.01), z + 0.0205],
                            quat_from_axis_angle([0, 0, 1], rng.normal(0, 0.2))))
        z += 0.041
    s = Scene(pl)
    r = s.settle()
    assert r.rested and not r.blew_up
    S = s.support_graph()
    expect = np.zeros((10, 11), bool)
    expect[0, 10] = True
    for i in range(1, 10):
        expect[i, i - 1] = True
    assert (S == expect).all(), S.astype(int)


def test_add_keeps_state():
    s = Scene([Placement('synth_slab', [0, 0, 0.0205], I)])
    s.settle()
    p = s.poses()
    s2 = s.add(Placement('synth_box', [0, 0, 0.2], I))
    assert s2.n == 2 and np.allclose(s2.poses()[0], p[0])
    r = s2.settle()
    assert r.rested and s2.support_graph()[1, 0]


def test_blowup_detection():
    s = Scene([Placement('synth_box', [0, 0, -0.5], I)])          # starts below the floor
    r = s.settle(max_time=0.5)
    assert r.blew_up and 'floor' in r.reason, r.reason
    s = Scene([Placement('synth_box', [0, 0, 0.1005], I)])
    s.data.qvel[0] = np.nan
    r = s.settle(max_time=0.5)
    assert r.blew_up and r.reason in ('nan', 'badqacc'), r.reason
    s = Scene([Placement('synth_box', [0, 0, 0.1005], I)])
    s.data.qvel[:3] = [100, 0, 0]
    r = s.settle(max_time=0.5)
    assert r.blew_up and 'fast' in r.reason, r.reason


def _worker(seed):
    rng = np.random.default_rng(seed)
    s = Scene([Placement('synth_table', [0, 0, 0.3805], I),
               Placement('synth_bowl', [rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2), 0.85], I)])
    r = s.settle()
    t = s.tilt_test(n_dirs=4)
    return r.rested, float(t.crit_deg.min())


def test_multiprocess():
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(_worker, range(8)))
    assert all(r for r, _ in out), out


def test_render_and_record():
    OUT.mkdir(parents=True, exist_ok=True)
    s = Scene([Placement('synth_table', [0, 0, 0.3805], I), Placement('synth_bowl', [0.2, 0.1, 0.9], I),
               Placement('synth_box', [-0.3, 0, 0.95], quat_from_axis_angle([1, 1, 0], 0.5), scale_mult=0.6)])
    img = s.render(OUT / 'test_render.png', 640, 480)
    assert img.shape == (480, 640, 3) and img.dtype == np.uint8 and img.std() > 10
    fr = s.record(1.0, fps=15, path=OUT / 'test_record.gif', width=320, height=240)
    assert fr.shape[1:] == (240, 320, 3) and len(fr) >= 15


def test_performance():
    """steps/s for a 2-object scene with ~40 pieces each and for a 10-object tower (report only)."""
    import mujoco
    import pandas as pd
    rows = []
    if (ASSETS / 'index.csv').exists():
        d = pd.read_csv(ASSETS / 'index.csv')
        d = d[(d.status == 'ok') & (d.n_pieces >= 35) & (d.n_pieces <= 45)]
        d = d[[(ASSETS / f'{a}.npz').exists() for a in d.anno_id]]
        if len(d) >= 2:
            from stackgen.sim import get_asset
            a, b = str(d.anno_id.iloc[0]), str(d.anno_id.iloc[1])
            A, B = get_asset(a), get_asset(b)
            zb = -A.bbox_min[2] + 0.002
            pl = [Placement(a, [0, 0, zb], I), Placement(b, [0, 0, zb + A.bbox_max[2] - B.bbox_min[2] + 0.005], I)]
            rows.append((f'2 real objects ({A.n_pieces}+{B.n_pieces} pieces)', pl))
    pl, z = [], 0.0
    for k in range(10):
        pl.append(Placement('synth_box' if k % 2 else 'synth_slab', [0, 0, z + (0.1005 if k % 2 else 0.0205)], I))
        z += 0.201 if k % 2 else 0.041
    rows.append(('10-object tower (synth)', pl))
    for name, pl in rows:
        s = Scene(pl)
        s.settle(max_time=1.0)
        m, d = s.model, s.data
        keys = ('mjTIMER_POS_COLLISION', 'mjTIMER_CONSTRAINT', 'mjTIMER_STEP')
        tm0 = {k: float(d.timer[int(getattr(mujoco.mjtTimer, k))].duration) for k in keys}
        t = time.perf_counter()
        n = 2000
        mujoco.mj_step(m, d, nstep=n)
        dt = time.perf_counter() - t
        tm = {k: float(d.timer[int(getattr(mujoco.mjtTimer, k))].duration) - tm0[k] for k in keys}
        print(f'  {name}: {n / dt:,.0f} steps/s, build {s.build_time * 1e3:.1f} ms, ncon {d.ncon}, '
              f'collision {tm["mjTIMER_POS_COLLISION"] / max(tm["mjTIMER_STEP"], 1e-12):.0%} / '
              f'constraint solve {tm["mjTIMER_CONSTRAINT"] / max(tm["mjTIMER_STEP"], 1e-12):.0%} of step time')


TESTS = [test_build_and_poses, test_rest_drift, test_incline, test_small_and_large_objects, test_tilt_analytic,
         test_tilt_capped_and_stack, test_contacts_and_support, test_tower_support_graph, test_add_keeps_state,
         test_blowup_detection, test_multiprocess, test_render_and_record, test_performance]


if __name__ == '__main__':
    setup()
    only = sys.argv[1:]
    failed = 0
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
    print('all passed' if not failed else f'{failed} failed')
    sys.exit(1 if failed else 0)
