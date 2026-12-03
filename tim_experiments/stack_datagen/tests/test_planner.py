"""Tests for targets.py and planner.py. Run: python tests/test_planner.py (about a minute, synthetic fixtures)."""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from stackgen import planner as P
from stackgen import targets as T
from stackgen.assets import make_synthetic
from stackgen.paths import SYNTH


def _fixtures():
    if not (SYNTH / 'synth_box.npz').exists():
        make_synthetic()


def test_targets_basic():
    for name, fn in T.BUILTIN.items():
        t = fn()
        assert t.mask.any(), name
        assert t.mask[0].any(), f'{name}: material must start on the floor'
        if t.keep_out is not None:
            assert not (t.mask & t.keep_out).any(), f'{name}: keep_out overlaps material'
        b = t.bbox()
        assert b[2] < 2 * t.pixel_size, name
        with tempfile.TemporaryDirectory() as d:
            t.save(Path(d) / name)
            t2 = T.Target.load(Path(d) / name)
            assert (t2.mask == t.mask).all() and t2.pixel_size == t.pixel_size
            T.save_preview(t, Path(d) / f'{name}.png')
            assert (Path(d) / f'{name}.png').stat().st_size > 1000
    a = T.arch(width=1.8, height=1.4, pillar_width=0.45, lintel=0.35)
    assert a.keep_out.sum() * a.pixel_size ** 2 > 0.8          # 0.9 x 1.05 opening
    h = T.hiding_spot()
    assert h.keep_out.any() and h.mask.any()
    bug = T.stick_bug()
    assert len(bug.segments) == 1 + 6 + 2                    # body, six legs, two antennae


def test_from_image_roundtrip():
    from PIL import Image
    t = T.arch(width=1.0, height=1.0, pillar_width=0.25, lintel=0.25, pixel_size=0.01)
    img = np.where(t.mask[::-1], 0, 255).astype(np.uint8)    # black = material, top row = top
    with tempfile.TemporaryDirectory() as d:
        Image.fromarray(img).save(Path(d) / 'a.png')
        t2 = T.from_image(Path(d) / 'a.png', height_m=1.0)
        t3 = T.from_image(Path(d) / 'a.png', height_m=1.0, keep_out_under=True)
    assert abs(t2.height - 1.0) < 0.03, t2.height
    assert abs(t2.width - 1.0) < 0.05, t2.width
    assert abs(t2.area - t.area) / t.area < 0.08, (t2.area, t.area)
    assert t2.keep_out is None
    # the arch opening (0.5 x 0.75) becomes keep-out, minus a margin next to the material
    ko = t3.keep_out.sum() * t3.pixel_size ** 2
    assert 0.2 < ko < 0.5 * 0.75, ko
    assert not (t3.keep_out & t3.mask).any()


def test_spans_and_frontier():
    t = T.arch(width=1.8, height=1.4, pillar_width=0.45, lintel=0.35)
    g = P.Grid(t)
    spans = P.find_spans(g)
    assert len(spans) == 1 and spans[0].two_sided
    assert abs(spans[0].zb - 1.05) < 0.03 and abs(spans[0].x0 + 0.45) < 0.03
    S = np.zeros(g.shape, bool)
    runs = P.frontier(g, S)
    assert any(r.supported > 0.9 and r.z < 0.05 for r in runs)
    act, band = P.span_band(g, spans, S)
    assert act and band.any()
    # a lintel lying on the pillar tops counts as a bridge; a pillar, or a slab floating higher up, does not
    X, Z = np.meshgrid(g.xs, g.zs)
    lintel = (np.abs(X) < 0.8) & (Z > 1.05) & (Z < 1.4)
    high = (np.abs(X) < 0.8) & (Z > 1.25) & (Z < 1.4)
    pillar = (X > -0.9) & (X < -0.5) & (Z < 1.05)
    assert P.spans_covered_mask(act, g, lintel)
    assert not P.spans_covered_mask(act, g, high)
    assert not P.spans_covered_mask(act, g, pillar)
    # material over the gap above the bridge level is in the forbidden band until the bridge exists
    assert (band & high).any()


def test_heightmap_drop():
    _fixtures()
    hm = P.HeightMap(-1, 1, -1, 1, 0.01)
    q = np.array([1.0, 0, 0, 0])
    d0 = hm.exact_drop('synth_box', q, 1.0, 0.0)
    assert abs(d0 - 0.1) < 1e-3                               # 0.2 m box rests with its centre at 0.1
    hm.add_object('synth_box', np.r_[0, 0, 0.1, q], 1.0)
    d1 = hm.exact_drop('synth_box', q, 1.0, 0.05)              # overlapping in x: lands on top
    assert abs(d1 - 0.3) < 0.01, d1
    d2 = hm.exact_drop('synth_box', q, 1.0, 0.5)               # beside it: floor
    assert abs(d2 - 0.1) < 1e-3, d2
    views = P.compute_views('synth_slab')
    assert views and all(v.sil.shape[0] > 10 and v.bot.shape[0] > 10 for v in views)


def _run_synth(target, name, ids, **kw):
    cfg = P.Config(workers=4, k=12, max_objects=8, scale_min=0.8, scale_max=1.25, n_scales=3, gif=False,
                   render_size=(320, 240), **kw)
    return P.run(f'_test_{name}', cfg, target, ids, log=lambda s: None)


def test_tower_synth():
    _fixtures()
    t0 = time.time()
    res = _run_synth(T.tower(height=0.8, width=0.2), 'tower', ['synth_box', 'synth_slab', 'synth_stick'])
    f = res['final']
    assert res['verified'] and res['verify']['sim_time'] >= 5.0
    assert f['iou'] > 0.85, f
    assert f['n_objects'] >= 3
    assert f['min_tilt_deg'] >= 2.0
    out = P.BUILDS / '_test_tower'
    for fn in ('build.json', 'final.png', 'silhouette.png', 'tilt.png', 'front.png'):
        assert (out / fn).exists(), fn
    print(f'  tower: iou={f["iou"]:.3f} n={f["n_objects"]} {time.time() - t0:.0f}s')


def test_arch_synth_bridges():
    _fixtures()
    t = T.arch(width=0.6, height=0.44, pillar_width=0.2, lintel=0.04)
    res = _run_synth(t, 'arch', ['synth_box', 'synth_slab', 'synth_stick'])
    f = res['final']
    assert res['verified']
    assert f['iou'] > 0.8, f
    assert f['keep_out_violation'] < 0.1, f
    # some object rests on two different objects (the bridge)
    assert any(len([q for q in p['parents'] if q != 'floor']) >= 2 for p in res['placements']), res['placements']
    print(f'  arch: iou={f["iou"]:.3f} keep={f["keep_out_violation"]:.3f} n={f["n_objects"]}')


def test_height_synth():
    _fixtures()
    cfg = P.Config(objective='height', workers=4, k=12, max_objects=5, scale_min=0.8, scale_max=1.25, n_scales=3,
                   gif=False, render_size=(320, 240))
    res = P.run('_test_height', cfg, None, ['synth_box', 'synth_slab'], log=lambda s: None)
    f = res['final']
    assert res['verified'] and f['min_tilt_deg'] >= 5.0
    assert f['n_objects'] >= 2 and f['height_m'] > 0.3
    print(f'  height: {f["height_m"]:.2f} m n={f["n_objects"]} tilt={f["min_tilt_deg"]:.1f}')


def test_parts_split():
    """parts.parts_of splits the stick bug into 3 leg pairs, a body and the antennae; the masks cover the target."""
    from stackgen import parts as PT
    t = T.stick_bug(leg_angle_deg=40, body_z=0.56, length=3.6)
    g = P.Grid(t)
    pr = PT.parts_of(t, g)
    assert len(pr['legs']) == 3 and 'body' in pr and 'antennae' in pr
    xs = sorted(0.5 * (p['bbox'][0] + p['bbox'][1]) for p in pr['legs'])
    assert xs[0] < -0.5 < xs[1] < 0.5 < xs[2]
    union = pr['body']['mask'] | pr['antennae']['mask']
    for p in pr['legs']:
        union |= p['mask']
        assert p['bbox'][2] == 0.0 and abs(p['bbox'][3] - (0.56 - 0.07 + 0.05)) < 1e-6
    assert (union == g.T).mean() > 0.995


if __name__ == '__main__':
    fails = 0
    for k, fn in list(globals().items()):
        if k.startswith('test_') and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f'PASS {k} ({time.time() - t0:.1f}s)')
            except Exception:
                import traceback
                traceback.print_exc()
                print(f'FAIL {k}')
                fails += 1
    sys.exit(1 if fails else 0)
