"""Tests for stackgen.geometry. Run: python tests/test_geometry.py (from tim_experiments/stack_datagen)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import trimesh  # noqa: E402

from stackgen import geometry as G  # noqa: E402
from stackgen.assets import asset_from_pieces, load_asset, make_synthetic  # noqa: E402
from stackgen.paths import SYNTH  # noqa: E402


def box(ext, at=(0, 0, 0)):
    m = trimesh.creation.box(extents=ext)
    m.apply_translation(at)
    return m.vertices, m.faces


def close(a, b, tol, what=''):
    assert abs(a - b) <= tol, f'{what}: {a} != {b} (tol {tol})'


def test_box_poses():
    a = load_asset('synth_box')
    rp = G.stable_poses(a)
    assert len(rp) == 6, len(rp)
    assert rp[0].is_upright and np.allclose(rp[0].quat, [1, 0, 0, 0])
    for r in rp:
        close(r.prob, 1 / 6, 1e-3, 'box prob')
        close(r.z, 0.1, 1e-6, 'box z')
        close(r.com_height, 0.1, 1e-6, 'box com h')
        close(r.footprint_area, 0.04, 1e-6, 'box footprint')
        ax = r.tilt_margin_deg[0::2]
        dg = r.tilt_margin_deg[1::2]
        assert np.allclose(ax, 45.0, atol=1e-3), ax                               # atan(0.1/0.1)
        assert np.allclose(dg, np.degrees(np.arctan(np.sqrt(2))), atol=1e-3), dg  # 54.74 along diagonals
    close(sum(r.prob for r in rp), 1.0, 1e-6, 'sum prob')


def test_slab_and_stick():
    s = G.stable_poses(load_asset('synth_slab'))
    up = s[0]
    assert up.is_upright
    exp = np.degrees(np.arctan([0.3 / 0.02, 0.2 / 0.02]))
    close(up.tilt_margin_deg[0], exp[0], 1e-3, 'slab x')
    close(up.tilt_margin_deg[2], exp[1], 1e-3, 'slab y')
    edge = [r for r in s if abs(r.z - 0.2) < 1e-6][0]                             # standing on its long edge
    close(edge.min_margin_deg, np.degrees(np.arctan(0.02 / 0.2)), 1e-3, 'slab on edge')
    st = G.stable_poses(load_asset('synth_stick'))
    assert st[0].is_upright and st[0].prob < 0.01, 'stick upright kept although improbable'
    close(st[0].tilt_margin_deg[0], np.degrees(np.arctan(0.015 / 0.3)), 1e-3, 'stick upright')
    assert st[0].min_margin_deg < 3.0
    lying = st[1:]
    assert len(lying) == 4 and all(abs(r.prob - 0.25) < 0.01 for r in lying)


def test_ball_has_no_rest():
    # defined behaviour: a tessellated ball has ~320 facets each with prob ~0.003 < min_prob -> []
    assert G.stable_poses(load_asset('synth_ball')) == []
    assert len(G.stable_poses(load_asset('synth_ball'), min_prob=0.0)) > 0


def test_table_patch():
    a = load_asset('synth_table')
    rp = G.stable_poses(a)
    up = rp[0]
    assert up.is_upright
    close(up.footprint_area, 1.05 * 0.65, 1e-6, 'table footprint')               # outer leg rectangle
    ps = G.support_surfaces(a, up.quat)
    assert len(ps) == 1, [(p.height, p.area) for p in ps]
    p = ps[0]
    close(p.height + up.z, 0.74, 1e-6, 'table top height above floor')
    close(p.area, 0.96, 0.02, 'table top area')
    assert p.reachable and np.isinf(p.clearance) and not p.is_cavity
    assert p.part_name == 'table/tabletop'
    assert len(p.points) > 100 and np.allclose(p.points[:, 2], p.height, atol=0.01)


def make_shelf_table():
    legs = [box((0.05, 0.05, 0.7), (sx * 0.5, sy * 0.3, -0.02)) for sx in (-1, 1) for sy in (-1, 1)]
    shelf = box((1.0, 0.6, 0.02), (0, 0, -0.2))
    return asset_from_pieces('synth_shelftable', 'Synth', [box((1.2, 0.8, 0.04), (0, 0, 0.35))] + legs + [shelf],
                             ['table/tabletop'] + ['table/leg'] * 4 + ['table/shelf'])


def test_shelf_not_reachable():
    a = make_shelf_table()
    ps = G.support_surfaces(a)
    top = [p for p in ps if abs(p.height - 0.37) < 1e-3]
    sh = [p for p in ps if abs(p.height + 0.19) < 1e-3]
    assert len(top) == 1 and len(sh) == 1, [(p.height, p.area) for p in ps]
    sh = sh[0]
    assert not sh.reachable and sh.open_frac == 0.0
    close(sh.clearance, 0.33 - (-0.19), 1e-6, 'shelf clearance')
    assert sh.part_name == 'table/shelf'
    # legs pass through the shelf corners: the shelf patch excludes the leg columns
    close(sh.area, 1.0 * 0.6 - 4 * 0.025 * 0.025, 0.03, 'shelf area')


def test_bowl_cavity_and_ring():
    a = load_asset('synth_bowl')
    ps = G.support_surfaces(a)
    floor = ps[0]
    assert floor.is_cavity and floor.reachable, floor
    close(floor.cavity_depth, 0.09, 0.01, 'bowl depth')
    rim = [p for p in ps if abs(p.height - 0.05) < 1e-3][0]
    assert not rim.is_cavity and rim.area < 0.3 * rim.hull_area                  # a ring, not a disc
    # a lamp-like object (base box with a central pole): the base top is a ring, NOT a cavity
    lamp = asset_from_pieces('synth_lamp', 'Synth', [box((0.2, 0.2, 0.05), (0, 0, 0.025)),
                                                       box((0.02, 0.02, 0.5), (0, 0, 0.3))])
    lp = G.support_surfaces(lamp)
    base = [p for p in lp if abs(p.height - 0.05) < 1e-3][0]
    assert not base.is_cavity and base.reachable
    assert not base.contains(np.array([[0.0, 0.0]]))[0] and base.contains(np.array([[0.07, 0.07]]))[0]


def test_propose_and_fit():
    rng = np.random.default_rng(0)
    table, bx = load_asset('synth_table'), load_asset('synth_box')
    tr, br = G.stable_poses(table)[0], G.stable_poses(bx)[0]
    p = G.support_surfaces(table, tr.quat)[0]
    base = np.r_[1.0, 2.0, tr.z, G.quat_mul(G.yaw_quat(0.7), tr.quat)]          # yawed and translated base
    for _ in range(50):
        pose, info = G.propose_on_patch(br, base, p, rng, min_support=1.0, gap=0.005, return_info=True)
        assert pose is not None
        close(pose[2], 0.74 + 0.005 + 0.1, 1e-6, 'drop height')
        # all 4 bottom corners over the tabletop (in the table's frame)
        corners = G.pose_transform(bx.hull_verts[bx.hull_verts[:, 2] < -0.099], pose)
        local = (corners[:, :2] - base[:2]) @ G.rot2(0.7)
        assert (np.abs(local[:, 0]) <= 0.6 + 1e-6).all() and (np.abs(local[:, 1]) <= 0.4 + 1e-6).all()
    f = G.fit_score(br, p)
    assert f['fits'] and f['margin'] > 0.2 and abs(f['support_frac'] - 1) < 1e-9
    # a table does not fit on a box top
    f2 = G.fit_score(tr, G.support_surfaces(bx)[0])
    assert not f2['fits'] and f2['margin'] < 0 and f2['support_frac'] < 0.2
    # partial support: min_support=0.5 lets centroids land near edges, never below 0.5
    for _ in range(30):
        pose, info = G.propose_on_patch(br, base, p, rng, min_support=0.5, return_info=True)
        assert info['support_frac'] >= 0.5
    # clearance: a 0.6 m stick standing upright does not fit under the shelf table top
    sh = [q for q in G.support_surfaces(make_shelf_table()) if q.height < 0][0]
    stick_up = G.stable_poses(load_asset('synth_stick'))[0]
    assert G.propose_on_patch(stick_up, np.r_[0, 0, 0.37, 1, 0, 0, 0], sh, rng) is None
    assert G.propose_on_patch(br, np.r_[0, 0, 0.37, 1, 0, 0, 0], sh, rng) is not None


def test_stack_stability():
    bx = load_asset('synth_box')
    q = [1, 0, 0, 0]
    stack = [(bx, np.r_[0, 0, 0.1, q], 1.0), (bx, np.r_[0, 0, 0.3, q], 1.0)]
    c = G.analytic_stack_stability(stack, mu=None)
    # whole stack about the floor: COM 0.2 high, half-width 0.1 -> atan(0.5); top box alone: 45 deg
    close(c[0], np.degrees(np.arctan(0.5)), 1e-3, 'two-box axis')
    close(c[1], np.degrees(np.arctan(np.sqrt(2) * 0.1 / 0.2)), 1e-3, 'two-box diag')
    cm = G.analytic_stack_stability(stack, mu=0.3)
    assert np.allclose(cm, np.minimum(c, np.degrees(np.arctan(0.3))))
    # offset top box by +5 cm in x: interface support x in [-0.05, 0.1] for the top box;
    # +x: top box COM at 0.05, edge at 0.1, h=0.1 -> atan(0.5); floor: combined COM x=0.025, h=0.2 ->
    # atan(0.075/0.2)
    st2 = [(bx, np.r_[0, 0, 0.1, q]), (bx, np.r_[0.05, 0, 0.3, q])]
    c2, det = G.analytic_stack_stability(st2, mu=None, return_details=True)
    close(c2[0], min(np.degrees(np.arctan(0.05 / 0.1)), np.degrees(np.arctan(0.075 / 0.2))), 1e-3, 'offset +x')
    close(c2[4], np.degrees(np.arctan(0.125 / 0.2)), 1e-3, 'offset -x')
    close(G.poly_area(det[1]['support_poly']), 0.15 * 0.2, 1e-6, 'interface polygon')
    # supplied contacts reproduce the geometric estimate; a 3-point contact shrinks the polygon
    ct = [np.array([[x, y, 0] for x in (-.1, .1) for y in (-.1, .1)]),
          np.array([[x, y, 0.2] for x in (-.05, .1) for y in (-.1, .1)])]
    c3 = G.analytic_stack_stability(st2, mu=None, contacts=ct)
    assert np.allclose(c3, c2, atol=1e-6), (c3, c2)
    # scale_mult: a doubled single box keeps the same angles
    c4 = G.analytic_stack_stability([(bx, np.r_[0, 0, 0.2, q], 2.0)], mu=None)
    close(c4[0], 45.0, 1e-3, 'scaled box')
    # non-coplanar contacts (bisection path) on a symmetric setup give the coplanar answer
    pts = np.array([[0.1, 0, 0.0], [-0.1, 0, 0.0], [0, 0.1, 0.0], [0, -0.1, 0.0]]) + [0, 0, 0]
    pts2 = pts.copy()
    pts2[:, 2] += np.array([0.0005, -0.0005, 0.003, -0.003])
    a1 = G._tip_angles(pts, np.array([0, 0, 0.1]), 8)
    a2 = G._tip_angles(pts2, np.array([0, 0, 0.1]), 8)
    assert np.allclose(a1, a2, atol=1.5), (a1, a2)


def test_support_graph():
    bx = load_asset('synth_box')
    q = [1, 0, 0, 0]
    # two boxes side by side on the floor, a slab bridging them
    sl = load_asset('synth_slab')
    objs = [(bx, np.r_[-0.2, 0, 0.1, q]), (bx, np.r_[0.2, 0, 0.1, q]), (sl, np.r_[0, 0, 0.22, q])]
    sup = np.zeros((3, 4), bool)
    sup[0, 3] = sup[1, 3] = True
    sup[2, 0] = sup[2, 1] = True
    c, det = G.analytic_stack_stability(objs, mu=None, support=sup, return_details=True)
    assert det[0]['group'] == [0, 2] and det[2]['group'] == [2]
    # the bridge itself rests on the hull of both box tops: x in [-0.3, 0.3], y in [-0.1, 0.1]
    close(G.poly_area(det[2]['support_poly']), 0.6 * 0.2, 1e-6, 'bridge support')
    close(det[2]['crit_deg'][0], np.degrees(np.arctan(0.3 / 0.02)), 1e-3, 'bridge +x')
    # documented pessimism: the whole slab is charged to EACH supporter, so box 0 + slab tips at 0 deg
    # (combined COM x = -0.09 lies outside box 0's footprint [-0.3, -0.1])
    assert det[0]['crit_deg'].min() == 0.0


def test_axes_and_silhouettes():
    st = G.principal_axes(load_asset('synth_stick'))
    assert st.shape_class == 'stick' and abs(abs(st.axes[0, 2]) - 1) < 1e-6 and st.up_angle_deg < 1e-3
    close(st.extents[0], 0.6, 1e-6, 'stick length')
    assert np.allclose(np.cross(st.axes[0], st.axes[1]), st.axes[2])
    sl = G.principal_axes(load_asset('synth_slab'))
    assert sl.shape_class == 'plate' and abs(sl.axes[0, 0]) > 0.999 and abs(sl.axes[2, 2]) > 0.999
    seg = G.world_segments(st, np.r_[1, 0, 0.3, G.mat_to_quat(G.rot_between([0, 0, 1], [1, 0, 0]))])
    assert np.allclose(sorted(seg[0][:, 0]), [0.7, 1.3], atol=5e-3) and np.allclose(seg[0][:, 2], 0.3, atol=5e-3)
    bxa = G.principal_axes(load_asset('synth_box'))
    assert bxa.shape_class == 'blob'
    sils = G.object_silhouettes(load_asset('synth_slab'), sl)
    close(sils[0].area, 0.24, 0.01, 'slab face area')
    close(sils[0].bbox_fill, 1.0, 0.03, 'slab face fill')
    close(sils[1].area, 0.6 * 0.04, 0.006, 'slab side area (5 mm pixels)')
    s0 = sils[0]
    assert np.allclose(s0.u, sl.axes[0]) and np.allclose(s0.v, sl.axes[1])
    assert len(s0.outline) == 1 and not s0.holes
    o = s0.outline[0]
    close(np.ptp(o[:, 0]), 0.6, 0.02, 'outline width')
    # ring: the bowl seen from above has an outline; seen from the top through a ring-only object -> hole
    ring = asset_from_pieces('synth_ring', 'Synth', load_asset('synth_bowl').pieces()[1:])
    rs = G.silhouette(ring.pieces(), [0, 0, -1])
    assert len(rs.holes) == 1 and len(rs.outline) == 1
    # scene silhouette with labels: two boxes side by side seen from the front (looking +y)
    bx = load_asset('synth_box')
    q = [1, 0, 0, 0]
    sc = G.scene_silhouette([(bx, np.r_[-0.15, 0, 0.1, q]), (bx, np.r_[0.15, 0, 0.1, q])], [0, 1, 0])
    assert set(np.unique(sc.labels)) == {-1, 0, 1}
    close(sc.area, 0.08, 0.004, 'scene area')
    # nearer wins: box 1 in front (smaller y) of a larger box 0
    sc2 = G.scene_silhouette([(bx, np.r_[0, 0.5, 0.2, q], 2.0), (bx, np.r_[0, 0, 0.1, q])], [0, 1, 0])
    mid = sc2.labels[sc2.labels.shape[0] // 4, sc2.labels.shape[1] // 2]
    assert mid == 1, mid


def test_cache_roundtrip(tmp=None):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        t0 = time.time()
        c1 = G.geom_cache('synth_table', root=d)
        c2 = G.geom_cache('synth_table', root=d)
        assert len(c1['rest_poses']) == len(c2['rest_poses'])
        assert np.allclose(c1['silhouettes'][0].mask, c2['silhouettes'][0].mask)
        p = c2['patches'][0][0]
        assert p.contains(np.array([[0.0, 0.0]]))[0]
        s = c2['summary']
        assert s['upright_stable'] and abs(s['largest_patch_height'] - 0.74) < 1e-6 and s['standable_ref']
        assert s['can_stand'] and s['shape_class'] in ('blob', 'plate', 'stick')
        print(f'  cache roundtrip {time.time() - t0:.2f}s')


def test_sim_crosscheck():
    """Analytic tipping margin vs sim.Scene.tilt_test, if the sim module is importable."""
    try:
        from stackgen.sim import Placement, Scene
    except Exception as e:  # pragma: no cover
        print('  sim not available, skipped:', e)
        return
    for aid, idx in (('synth_stick', 0), ('synth_slab', None)):
        a = load_asset(aid)
        rp = G.stable_poses(a)
        r = rp[idx] if idx is not None else [x for x in rp if abs(x.z - 0.2) < 1e-6][0]
        sc = Scene([Placement(aid, r.pose7[:3], r.pose7[3:])], friction=1.0)
        sc.settle(max_time=1.0)
        t = sc.tilt_test(n_dirs=8, max_deg=45.0)
        exp = np.minimum(r.tilt_margin_deg, np.degrees(np.arctan(1.0)))
        print(f'  {aid}: analytic {np.round(exp, 1)}\n  {" " * len(aid)}  sim      {np.round(t.crit_deg, 1)} '
              f'(res {t.resolution_deg:.2f}, modes {list(t.mode)})')
        assert np.all(np.abs(t.crit_deg - exp) < max(2.0, 2 * t.resolution_deg)), (t.crit_deg, exp)


if __name__ == '__main__':
    if not (SYNTH / 'synth_box.npz').exists():
        make_synthetic()
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f'PASS {name} ({time.time() - t0:.2f}s)')
            except Exception:
                import traceback
                traceback.print_exc()
                print(f'FAIL {name}')
                fails += 1
    print('ALL PASS' if not fails else f'{fails} FAILED')
    sys.exit(1 if fails else 0)
