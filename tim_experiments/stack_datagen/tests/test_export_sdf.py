"""Tests for stackgen.export_sdf and stackgen.place_plan (host side, no Docker, no Gazebo).
Run: python tests/test_export_sdf.py  (from tim_experiments/stack_datagen). Writes only to a temp dir."""
import json
import os
import shutil
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from stackgen import export_sdf as ex
from stackgen.assets import load_asset

TMP = Path(tempfile.mkdtemp(prefix='stackgen_export_sdf_test_'))
RNG = np.random.default_rng(0)


def rand_quat():
    q = RNG.normal(size=4)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def same_rotation(q1, q2, tol=1e-7):
    return abs(abs(float(np.dot(q1, q2))) - 1.0) < tol


def test_rotation_round_trip():
    for _ in range(2000):
        q = rand_quat()
        rpy = ex.quat_to_rpy(q)
        assert same_rotation(ex.rpy_to_quat(rpy), q), (q, rpy)
        assert np.allclose(ex.rpy_to_mat(rpy), ex.quat_to_mat(q), atol=1e-9)
    # gimbal lock and the named axes
    for q in ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [np.sqrt(.5), 0, np.sqrt(.5), 0],
              [np.sqrt(.5), 0, -np.sqrt(.5), 0]):
        q = np.array(q, float)
        assert same_rotation(ex.rpy_to_quat(ex.quat_to_rpy(q)), q), q
    # SDF convention: yaw about z, then the documented order R = Rz Ry Rx
    assert np.allclose(ex.rpy_to_mat([0, 0, np.pi / 2]) @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(ex.rpy_to_mat([np.pi / 2, 0, 0]) @ [0, 1, 0], [0, 0, 1])
    # a wxyz quaternion of 90 deg about z, written as SDF text
    txt = ex.pose7_to_sdf([1, 2, 3, np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    assert np.allclose([float(t) for t in txt.split()], [1, 2, 3, 0, 0, np.pi / 2])


def test_shrink_hull():
    v = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.02, 0.02) for z in (-0.01, 0.01)])
    v2, f2, d = ex.shrink_hull(v, 0.001)
    assert abs(d - 0.001) < 1e-12
    assert np.allclose(np.abs(v2).max(0), [0.049, 0.019, 0.009], atol=1e-9)
    v3, _, d3 = ex.shrink_hull(v, 0.02)                       # capped: half the distance to the nearest face
    assert abs(d3 - 0.005) < 1e-12 and np.allclose(np.abs(v3).max(0), [0.045, 0.015, 0.005], atol=1e-9)


def test_asset_export():
    out = TMP / 'models'
    for aid, s in (('scan_mug', 1.0), ('scan_cracker_box', 1.5), ('synth_table', 1.0)):
        a = load_asset(aid)
        d = ex.export_asset(aid, out, scale=s)
        info = ex.read_model(d)
        assert d.name == ex.model_name(aid, s)
        assert abs(info['mass'] - a.mass * s ** 3) < 1e-9 * max(1, a.mass), (info['mass'], a.mass)
        assert np.allclose(info['com'], np.asarray(a.com) * s, atol=1e-9)
        assert np.allclose(info['inertia'], np.asarray(a.inertia) * s ** 5, rtol=1e-8, atol=1e-14)
        assert info['n_collisions'] == a.n_pieces
        pieces = sorted((d / 'meshes').glob('*_piece_*.obj'))
        assert len(pieces) == a.n_pieces
        # collision meshes are in metres at this scale, shrunk by the 1 mm margin: inside the scaled bbox
        V = np.concatenate([np.array([[float(t) for t in ln.split()[1:4]] for ln in p.read_text().splitlines()
                                      if ln.startswith('v ')]) for p in pieces])
        lo, hi = np.asarray(a.bbox_min) * s, np.asarray(a.bbox_max) * s
        assert (V >= lo - 1e-6).all() and (V <= hi + 1e-6).all()
        assert np.abs((V.max(0) - V.min(0)) - (hi - lo) + 0.002).max() < 0.0015, (V.max(0) - V.min(0), hi - lo)
        root = ET.parse(d / 'model.sdf').getroot()
        cols = root.findall('model/link/collision/geometry/mesh')
        assert all(c.get('optimization') == 'convex_hull' for c in cols)
        fr = root.find('model/link/collision/surface/friction')
        assert abs(float(fr.find('ode/mu').text) - 0.6) < 1e-9
        assert abs(float(fr.find('bullet/friction').text) ** 2 - 0.6) < 1e-5
        if aid.startswith('scan_'):
            assert info['visual_scale'] == s
            assert (out / aid / 'meshes' / f'{aid}.obj').exists() and (out / aid / 'meshes' / f'{aid}.png').exists()
            mtl = (out / aid / 'meshes' / f'{aid}.mtl').read_text()
            assert f'map_Kd {aid}.png' in mtl and f'newmtl {aid}' in mtl
    cfg = ET.parse(out / 'scan_mug' / 'model.config').getroot()
    assert cfg.find('sdf').text == 'model.sdf'


def tiny_build():
    """Three scans, the last one on top of the first; written like a planner build.json."""
    box, can, sug = (load_asset(a) for a in ('scan_cracker_box', 'scan_tomato_soup_can', 'scan_sugar_box'))
    q_flat = ex.rpy_to_quat([np.pi / 2, 0, 0.3])               # cracker box lying on its broad face
    R = ex.quat_to_mat(q_flat)
    zb = -(np.asarray(box.hull_verts, float) @ R.T)[:, 2].min()
    top_b = (np.asarray(box.hull_verts, float) @ R.T)[:, 2].max() + zb
    pl = [dict(index=0, asset_id='scan_cracker_box', pose=[0.0, 0.0, zb, *q_flat], scale_mult=1.0, parents=['floor']),
          dict(index=1, asset_id='scan_tomato_soup_can', pose=[0.25, 0.0, -float(can.bbox_min[2]) * 1.2, 1, 0, 0, 0],
               scale_mult=1.2, parents=['floor']),
          dict(index=2, asset_id='scan_sugar_box', pose=[0.0, 0.0, top_b - float(sug.bbox_min[2]), *ex.rpy_to_quat([0, 0, 1.0])],
               scale_mult=1.0, parents=[0])]
    d = TMP / 'builds' / 'tiny'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'build.json').write_text(json.dumps(dict(name='tiny', config=dict(friction=0.6), placements=pl)))
    return d / 'build.json', pl


def test_build_export():
    path, pl = tiny_build()
    out = TMP / 'world_tiny'
    w = ex.export_build(str(path), out, table=dict(height=0.7, size=[1, 1], center=[0, 0]))
    objs = ex.read_world(w)
    assert len(objs) == len(pl)
    info = json.loads((out / 'world.json').read_text())
    for o, p, row in zip(objs, pl, info['objects']):
        exp = np.array(p['pose'], float)
        exp[2] += 0.7
        assert np.allclose(o['pose'][:3], exp[:3], atol=1e-9), (o['pose'], exp)
        assert same_rotation(o['pose'][3:], exp[3:] / np.linalg.norm(exp[3:]), tol=1e-9)
        m = ex.read_model(out / 'models' / o['uri'].replace('model://', ''))
        assert abs(m['mass'] - load_asset(p['asset_id']).mass * p['scale_mult'] ** 3) < 1e-9
        assert abs(row['mass'] - m['mass']) < 1e-9
        lo, hi = np.array(row['aabb'][0]), np.array(row['aabb'][1])
        assert np.all(lo < exp[:3]) and np.all(exp[:3] < hi)         # the bbox centre (origin) lies inside
        assert lo[2] >= 0.7 - 0.005, lo                               # nothing below the table top
    root = ET.parse(w).getroot()
    world = root.find('world')
    assert world.find("plugin[@name='gz::sim::systems::Physics']/engine/filename").text == \
        'gz-physics-bullet-featherstone-plugin'
    assert world.find('gravity').text.split() == ['0', '0', '-9.81']
    assert world.find("model[@name='table']") is not None


def test_place_plan():
    from stackgen import place_plan as pp
    path, _ = tiny_build()
    plan = pp.make_plan(str(path), arm_base=[0.0, -0.6], check_time=1.0, verbose=False)
    order = plan['order']
    assert sorted(order) == [0, 1, 2]
    assert order.index(0) < order.index(2)                     # the support comes first
    assert plan['steps'][order.index(2)]['supported_by'] == [0]
    for s in plan['steps']:
        assert s['approach']['direction'] == [0.0, 0.0, -1.0]
        assert s['approach']['from_pose'][2] > s['place_pose'][2]
        assert s['check'] is not None and 'max_move' in s['check']
    assert plan['check']['n_steps'] == 3
    # workspace scaling: positions and scales x k about the footprint centre
    k = 0.5
    plan2 = pp.make_plan(str(path), check_time=0, workspace_scale=k, workspace_center=(0.3, 0.1), verbose=False)
    s0 = {s['index']: s for s in plan2['steps']}
    assert abs(s0[1]['scale_mult'] - 1.2 * k) < 1e-12


if __name__ == '__main__':
    only = set(sys.argv[1:])
    failed = 0
    try:
        for t in (test_rotation_round_trip, test_shrink_hull, test_asset_export, test_build_export, test_place_plan):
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
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print('all passed' if not failed else f'{failed} failed')
    sys.exit(1 if failed else 0)
