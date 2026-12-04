"""Tests for stackgen.compose (composition library) on synthetic fixtures with known answers.
Run: python tests/test_compose.py   (from tim_experiments/stack_datagen), or with pytest.
The library-level tests share one small library built once (~45 s, 2 worker processes) in a temp dir."""
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['PYTHONPATH'] = os.pathsep.join([str(ROOT)] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
                                                          if p])
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from stackgen import compose as C  # noqa: E402
from stackgen import sim as S  # noqa: E402
from stackgen.assets import make_synthetic  # noqa: E402
from stackgen.gen_pairs import qyaw  # noqa: E402
from stackgen.paths import SYNTH  # noqa: E402

Q0 = [1.0, 0.0, 0.0, 0.0]


def setup():
    if not (SYNTH / 'synth_box.npz').exists():
        make_synthetic()


_LIB = {}


def small_library():
    """box + slab, guided/aligned/random proposals only (no GPU), pairs then bridges. Built once per session."""
    if 'lib' not in _LIB:
        setup()
        d = Path(tempfile.mkdtemp(prefix='compose_test_'))
        t0 = time.time()
        lib = C.build_library(['synth_box', 'synth_slab'], budget_s=45, workers=2, max_objects=3, out=d,
                              log=lambda *a, **k: None, resume=False, render=False,
                              sources=('guided', 'aligned', 'random'), kinds=('single', 'pair', 'bridge'),
                              pair_frac=0.3, n_trials=8, seed=1)
        _LIB.update(lib=lib, dir=d, wall=time.time() - t0)
    return _LIB['lib']


def _bridges(lib):
    return [c for c in lib.by_kind('bridge')
            if sorted(o['asset_id'] for o in c['objects']) == ['synth_box', 'synth_box', 'synth_slab']]


# ------------------------------------------------------------------------------------------------
# the perturbation protocol on hand-made placements

def test_box_on_slab_is_robust():
    setup()
    r = C.test_placement([('synth_slab', [0, 0, 0.02] + Q0, 1.0), ('synth_box', [0.02, -0.03, 0.143] + Q0, 1.0)],
                         n_trials=12)
    assert r['accepted'] and r['outcome'] == 'stacked', r['outcome']
    rob = r['robustness']
    assert rob['robust'] and rob['survive_frac'] >= 0.9, rob
    assert rob['n_trials'] == 12 and len(rob['tilt_dirs_deg']) == 8
    assert rob['tilt_min_deg'] >= 15, rob['tilt_min_deg']          # a 20 cm cube on a slab: ~45 deg geometric
    assert rob['tolerance_m'] >= 0.05, rob['tolerance_m']          # it can be off-centre by > 5 cm and still stand
    assert rob['pose_spread_m'] < 0.02, rob['pose_spread_m']


def test_ball_on_box_edge_is_not_robust():
    setup()
    # centre of a 10 cm ball 1 cm inside the edge of a 20 cm cube: it rolls off
    r = C.test_placement([('synth_box', [0, 0, 0.1] + Q0, 1.0), ('synth_ball', [0.09, 0.0, 0.303] + Q0, 1.0)],
                         n_trials=8)
    assert not (r['accepted'] and r['robustness']['robust']), (r['outcome'], r.get('robustness'))
    # even balanced on the centre of the top face it is not robust: jitter rolls it away
    r = C.test_placement([('synth_box', [0, 0, 0.1] + Q0, 1.0), ('synth_ball', [0.0, 0.0, 0.303] + Q0, 1.0)],
                         n_trials=8)
    assert not (r['accepted'] and r['robustness']['robust']), (r['outcome'], r.get('robustness'))


def test_robust_needs_most_trials():
    cfg = C.Config(n_trials=8)
    p = C.protocol(cfg)
    assert p['trials'] == 8 and abs(p['robust_frac'] - 0.75) < 1e-9 and p['jitter']['yaw_sigma_deg'] == 10


# ------------------------------------------------------------------------------------------------
# the library: search, bridges, save/load, instantiate + verify

def test_library_finds_slab_bridge():
    lib = small_library()
    kinds = {c['kind'] for c in lib.compositions}
    assert {'single', 'pair', 'bridge'} <= kinds, kinds
    br = _bridges(lib)
    assert br, [c['kind'] for c in lib.compositions]
    b = max(br, key=lambda c: c['opening']['width'] if c.get('opening') else 0)
    o = b['opening']
    assert o and o['width'] > 0.03 and abs(o['height'] - 0.2) < 0.02, o           # under the slab, between the boxes
    assert abs(b['height'] - 0.24) < 0.02, b['height']
    slab = [i for i, x in enumerate(b['objects']) if x['asset_id'] == 'synth_slab'][0]
    assert sorted(b['objects'][slab]['parents']) == [0, 1], b['objects'][slab]['parents']
    assert b['robustness']['survive_frac'] >= 0.75
    # every composition is in its frame: lowest point on z = 0, AABB centred on the origin in xy
    for c in lib.compositions:
        lo, hi = np.asarray(c['aabb'][0]), np.asarray(c['aabb'][1])
        assert abs(lo[2]) < 0.01, (c['id'], lo)
        assert np.abs((lo[:2] + hi[:2]) / 2).max() < 0.01, (c['id'], lo, hi)
        assert c['n'] == len(c['objects']) and c['objects'][0]['parents'] == [-1]


def test_pair_matrix():
    lib = small_library()
    pm = lib.pair_matrix
    ids = pm['ids']
    assert len(ids) == 2 and pm['survive'].shape == (2, 2)
    i_box, i_slab = ids.index('synth_box@1'), ids.index('synth_slab@1')
    assert pm['survive'][i_box, i_slab] >= 0.75                      # box on slab
    assert pm['survive'][i_box, i_box] >= 0.75                       # box on box
    assert pm['tilt_min_deg'][i_box, i_slab] > 5


def test_library_round_trip():
    lib = small_library()
    d = Path(tempfile.mkdtemp(prefix='compose_rt_'))
    lib.save(d)
    lib2 = C.Library.load(d)
    assert len(lib2) == len(lib) and [c['id'] for c in lib2.compositions] == [c['id'] for c in lib.compositions]
    for a, b in zip(lib.compositions, lib2.compositions):
        assert a['kind'] == b['kind'] and a['n'] == b['n']
        assert np.allclose([o['pose'] for o in a['objects']], [o['pose'] for o in b['objects']], atol=1e-6)  # 7 dp
        assert a['robustness']['survive_frac'] == b['robustness']['survive_frac']
        for side in ('front', 'side'):
            ma, mb = a['silhouettes'][side]['mask'], b['silhouettes'][side]['mask']
            assert ma.shape == mb.shape and (ma == mb).all() and ma.any()
    for k in ('survive', 'tilt_min_deg'):
        assert np.array_equal(np.isnan(lib.pair_matrix[k]), np.isnan(lib2.pair_matrix[k]))
        assert np.allclose(np.nan_to_num(lib.pair_matrix[k]), np.nan_to_num(lib2.pair_matrix[k]), atol=1e-6)
    lib3 = C.Library.load(_LIB['dir'])                              # the directory build_library wrote
    assert len(lib3) == len(lib)


def test_instantiate_and_verify():
    lib = small_library()
    b = max(_bridges(lib), key=lambda c: c['robustness']['tilt_min_deg'])
    pair = max((c for c in lib.by_kind('pair') if [o['asset_id'] for o in c['objects']] == ['synth_slab', 'synth_box']),
               key=lambda c: c['robustness']['survive_frac'])
    W = np.r_[1.5, -0.7, 0.0, qyaw(np.deg2rad(37.0))]
    for comp in (b, pair):
        pl = C.instantiate(comp, W)
        assert len(pl) == comp['n'] and all(len(p) == 7 for _, p, _ in pl)
        # the instantiated objects sit on the floor where asked
        sc = S.Scene([S.Placement(a, p[:3], p[3:], s) for a, p, s in pl])
        try:
            sil = np.concatenate([C.world_verts(S.get_asset(a), p, s) for a, p, s in pl])
        finally:
            sc.close()
        assert abs(sil[:, 2].min()) < 0.01, sil[:, 2].min()
        assert np.linalg.norm((sil[:, :2].min(0) + sil[:, :2].max(0)) / 2 - W[:2]) < 0.05
        for wp in (C.IDENT7, W):
            v = C.verify(comp, wp)
            assert v['ok'], (comp['id'], v)
            stored = comp['robustness']['tilt_min_deg']
            assert abs(v['tilt_min_deg'] - stored) <= max(3.0, 0.3 * stored), (comp['id'], v['tilt_min_deg'], stored)
    # uniform scaling keeps static stability
    v = C.verify(pair, W, scale=1.5)
    assert v['ok'], v
    assert all(abs(s - 1.5) < 1e-9 for _, _, s in C.instantiate(pair, W, scale=1.5))


def test_nest_in_bowl():
    """A box dropped into the bowl's cavity is a 'nest'; bowls stack inside each other (stacks of identical objects).
    A box simply on a box is a 'pair', never a 'nest' (no cavity)."""
    setup()
    d = Path(tempfile.mkdtemp(prefix='compose_nest_'))
    lib = C.build_library(['synth_bowl', 'synth_box'], budget_s=30, workers=2, max_objects=3, out=d,
                          log=lambda *a, **k: None, resume=False, render=False,
                          sources=('guided', 'aligned', 'random', 'nest'), kinds=('single', 'pair', 'nest', 'column'),
                          pair_frac=0.5, n_trials=8, seed=2)
    nests = lib.by_kind('nest')
    assert nests, sorted({c['kind'] for c in lib.compositions})
    assert any([o['asset_id'] for o in c['objects']][:2] == ['synth_bowl', 'synth_box'] for c in nests)
    for c in nests:
        assert any(o['asset_id'] == 'synth_bowl' for o in c['objects'][:-1]), [o['asset_id'] for o in c['objects']]
    for c in lib.by_kind('pair'):
        if [o['asset_id'] for o in c['objects']] == ['synth_bowl', 'synth_box']:
            assert c['height'] > 0.2, c['height']           # a box "on" the bowl, not in it


if __name__ == '__main__':
    setup()
    tests = [v for k, v in list(globals().items()) if k.startswith('test_')]
    fails = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print(f'PASS {t.__name__} ({time.time() - t0:.1f}s)')
        except Exception:
            import traceback
            fails += 1
            print(f'FAIL {t.__name__}')
            traceback.print_exc()
    print(f'{len(tests) - fails}/{len(tests)} passed')
    sys.exit(1 if fails else 0)
