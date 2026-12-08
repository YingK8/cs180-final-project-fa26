"""Tests for stackgen.build_assets. Run: python tests/test_build_assets.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stackgen.assets import load_asset, save_asset  # noqa: E402
from stackgen.build_assets import (MAX_HULL_VERTS, MAX_PIECES, N_POINTS, PARTNET, R_ZUP, build_asset,  # noqa: E402
                                   drop_test, make_hull, mass_properties, read_anno)

# a table with drawers, a mug, a chair, a bowl (only those present are used)
ANNOS = ['31310', '8584', '36469', '8367']


def test_make_hull_thickens_sheet():
    rng = np.random.default_rng(0)
    sheet = np.c_[rng.random((50, 2)), np.zeros(50)]
    v, f, thick = make_hull(sheet, tmin=0.01)
    assert thick and np.ptp(v[:, 2]) >= 0.0099
    m, com, I = mass_properties([(v, f)], 1000.0)
    assert m > 0 and np.all(np.linalg.eigvalsh(I) > 0)
    # stick: two thin axes
    v, f, thick = make_hull(np.c_[np.linspace(0, 1, 10), np.zeros(10), np.zeros(10)], tmin=0.01)
    assert thick and np.ptp(v[:, 1]) >= 0.0099 and np.ptp(v[:, 2]) >= 0.0099
    # vertex cap
    sph = rng.normal(size=(2000, 3))
    sph /= np.linalg.norm(sph, axis=1, keepdims=True)
    v, f, _ = make_hull(sph, tmin=0.01)
    assert len(v) <= MAX_HULL_VERTS


def test_mass_properties_box():
    import trimesh
    b = trimesh.creation.box(extents=(1, 2, 3))
    m, com, I = mass_properties([(b.vertices, b.faces)], 2.0)
    assert abs(m - 12.0) < 1e-9 and np.allclose(com, 0, atol=1e-12)
    assert np.allclose(I, np.diag([m / 12 * (4 + 9), m / 12 * (1 + 9), m / 12 * (1 + 4)]), atol=1e-9)


def test_real_assets():
    annos = [a for a in ANNOS if (PARTNET / a / 'result.json').exists()]
    assert annos, 'no PartNet annos available'
    with tempfile.TemporaryDirectory() as tmp:
        for a in annos:
            asset, st = build_asset(a)
            save_asset(asset, tmp)
            b = load_asset(a, root=tmp)
            assert b.category == asset.category and b.n_pieces == asset.n_pieces
            assert 1 <= b.n_pieces <= MAX_PIECES
            for i in range(b.n_pieces):
                v, f = b.piece(i)
                assert len(v) <= MAX_HULL_VERTS and f.min() >= 0 and f.max() < len(v)
            assert b.points.shape == (N_POINTS, 3) and b.normals.shape == (N_POINTS, 3)
            assert np.allclose(np.linalg.norm(b.normals, axis=1), 1, atol=1e-3)
            assert b.point_part.max() < len(b.part_ids) and b.piece_part.max() < len(b.part_ids)
            assert len(b.part_names) == len(b.part_ids)
            assert np.allclose(b.bbox_min, -b.bbox_max, atol=1e-5), 'origin must be the AABB centre'
            assert b.mass > 0 and np.all(np.linalg.eigvalsh(b.inertia) > 0)
            ev = np.linalg.eigvalsh(b.inertia)
            assert ev[0] + ev[1] >= ev[2] * (1 - 1e-6), 'triangle inequality'
            # src_center/scale map the raw PartNet vertices into the canonical frame, inside the hull AABB
            _, _, _, V0, objs = read_anno(PARTNET / a)
            used = np.unique(np.concatenate([f.ravel() for _, _, f in objs]))
            canon = (V0[used] - b.src_center) @ R_ZUP.T * b.scale
            slack = 0.02 * (b.bbox_max - b.bbox_min).max()
            assert np.all(canon.min(0) >= b.bbox_min - slack) and np.all(canon.max(0) <= b.bbox_max + slack)
            assert np.abs(canon.max(0) - b.bbox_max).max() < slack
            # MuJoCo: compiles as convex mesh geoms and comes to rest when dropped
            r = drop_test(b)
            assert r['ok'], (a, r)
            assert r['max_speed'] < 0.05, (a, r)
            print(f'  {a} {b.category}: {b.n_pieces} pieces, {b.mass:.2f} kg, ext {np.round(b.bbox_max * 2, 3)}, '
                  f'drop: {r["max_speed"]:.4f} m/s, coacd pieces {st["n_coacd_pieces"]}')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            print(name)
            fn()
    print('all passed')
