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


def test_masonry_synth():
    """Masonry strategy: a 0.6 x 0.3 m wall from 0.1 m cubes, built in courses of batches; verified like greedy."""
    _fixtures()
    t = T.tower(height=0.3, width=0.6)
    assert P.choose_strategy(P.Config(), t, ['synth_box']) == 'greedy'           # default is unchanged
    assert P.choose_strategy(P.Config(strategy='auto'), t, ['scan_mug', 'scan_bowl']) == 'masonry'
    assert P.choose_strategy(P.Config(strategy='auto', objective='height'), None, ['scan_mug']) == 'greedy'
    t0 = time.time()
    cfg = P.Config(strategy='masonry', workers=4, scale_min=0.5, scale_max=0.5, n_scales=1, time_budget=60,
                   patience=3, masonry_restarts=8, gif=False, render_size=(320, 240))
    res = P.run('_test_masonry', cfg, t, ['synth_box'], log=lambda s: None)
    f = res['final']
    assert res['strategy'] == 'masonry' and res['verified'], res.get('verify')
    assert f['iou'] > 0.7, f
    assert f['n_objects'] >= 8, f
    assert f['min_tilt_deg'] >= 2.0, f
    # several objects were settled together in one batch
    batches = [p.get('batch') for p in res['placements']]
    assert max(batches.count(b) for b in set(batches)) >= 2, batches
    # live progress file: final state, same objects as build.json
    import json
    pr = json.loads((P.BUILDS / '_test_masonry' / 'progress.json').read_text())
    assert pr['status'] == 'done' and pr['verified'] is True and pr['n_objects'] == f['n_objects']
    assert [o['asset_id'] for o in pr['objects']] == [p['asset_id'] for p in res['placements']]
    assert np.allclose(pr['objects'][0]['pose'], res['placements'][0]['pose'])
    for k in ('name', 'elapsed_s', 'time_budget', 'iou', 'coverage', 'keep_out_violation', 'min_tilt_deg', 'message'):
        assert k in pr, k
    print(f'  masonry: iou={f["iou"]:.3f} n={f["n_objects"]} tilt={f["min_tilt_deg"]:.1f} {time.time() - t0:.0f}s')


def test_masonry_options():
    """Variety cap, acceptance presets, target scaling."""
    t = T.hiding_spot(width=1.0, depth=0.55, shaft_x=(-0.28, -0.14), chamber_x1=-0.03, chamber_h=0.16, lid_t=0.05,
                      lid_over=0.04)
    mp = P.MasonryPlanner(P.Config(), t, [f'a{i}' for i in range(20)], log=lambda s: None)
    assert mp.cap(0) == 2 and mp.cap(40) == 6 and mp.cap(100) == 15           # 15 % of the objects placed
    mp6 = P.MasonryPlanner(P.Config(), t, [f'a{i}' for i in range(6)], log=lambda s: None)
    assert mp6.cap(40) == 10                                                   # small pool: 1.5 / 6 = 25 %
    assert P.MasonryPlanner(P.Config(masonry_max_share=0), t, ['a'], log=lambda s: None).cap(5) > 1000
    # the cap counts only usable assets and is relaxed (filler phase first) when it would stop a stalled run
    from types import SimpleNamespace as NS
    mp5 = P.MasonryPlanner(P.Config(workers=1), t, [f'a{i}' for i in range(8)], log=lambda s: None)
    mp5.usable = [f'a{i}' for i in range(5)]
    assert mp5.cap(10) == 3                                                    # 1.5 / 5 usable = 30 %
    st = NS(objs=[(f'a{i}', None, 1.0) for i in range(4) for _ in range(3)])   # 4 of 5 usable at the cap of 3
    assert mp5.relax(st) and mp5.filler and mp5.cap_add == 0
    assert mp5.relax(st) and mp5.cap_add == 1 and mp5.cap(12) == 4
    # size limit: a fraction of the larger target dimension, raised so that the 3 smallest assets fit
    old_mv = P._MV
    try:
        P._MV = [NS(hi=np.array([e, 0.0, 0.0]), lo=np.zeros(3), tall=0.05) for e in (0.10, 0.12, 0.20, 0.30)]
        mpt = P.MasonryPlanner(P.Config(workers=1, scale_min=1.0, scale_max=1.0), T.tower(height=0.8, width=0.3),
                               ['s0', 's1', 's2', 's3'], log=lambda s: None)
        mpt.views = {f's{i}': [i] for i in range(4)}
        mpt.size_limit()                                                       # 0.2 x 0.8 m = 0.16 m -> 0.20 m
        assert mpt.usable == ['s0', 's1', 's2'] and 0.2 <= mpt.max_size < 0.21
    finally:
        P._MV = old_mv
    c = P.apply_accept(P.Config(accept='low'))
    assert c.masonry_bar == 1.0 and c.min_tilt == 1.0
    c = P.apply_accept(P.Config(accept='rest'))
    assert c.masonry_bar == 0.0 and c.min_tilt == 0.0
    assert P.apply_accept(P.Config()).masonry_bar == 3.0
    t2 = t.scaled(1.5)
    assert abs(t2.width - 1.5 * t.width) < 1e-6 and abs(t2.height - 1.5 * t.height) < 1e-6
    assert (t2.mask == t.mask).all() and (t2.keep_out == t.keep_out).all() and abs(t2.bbox()[2]) < 1e-9


def test_volume_targets():
    """Volumetric targets: the front mask is the projection of the volume, scaling / fit / save-load keep it, the
    voxel metrics are exact on the target itself, and a masonry build of a synthetic 3D target (an L-shaped block
    from 0.1 m cubes) is verified with iou_3d, 8 azimuth views, the top view and the 3D outputs; 2D targets keep
    the 2D path."""
    _fixtures()
    import json
    t = T.boxes_3d()
    assert t.is_volume and t.volume.ndim == 3
    assert (t.mask == t.volume.any(1).T).all()                                  # front mask = projection
    b = t.bbox3()
    assert abs(b[4]) < 1e-9 and abs(t.longest_horizontal - max(b[1] - b[0], b[3] - b[2])) < 1e-9
    t2 = t.scaled(2.0)
    assert (t2.volume == t.volume).all() and abs(t2.voxel - 2 * t.voxel) < 1e-12
    assert abs(t2.volume_m3 - 8 * t.volume_m3) < 1e-9 and abs(t2.longest_horizontal - 2 * t.longest_horizontal) < 1e-9
    with tempfile.TemporaryDirectory() as d:
        t.save(Path(d) / 'v')
        t3 = T.Target.load(Path(d) / 'v')
        assert t3.is_volume and (t3.volume == t.volume).all() and np.allclose(t3.vorigin, t.vorigin)
    for spec in ('stick_bug_3d', 'lying_figure'):
        tv = T.make_target(spec)
        assert tv.is_volume and tv.volume.any() and tv.bbox3()[4] == 0.0, spec
    assert not T.tower(height=0.3, width=0.6).is_volume
    assert P.MasonryPlanner(P.Config(workers=1), T.tower(height=0.3, width=0.6), ['synth_box'],
                            log=lambda s: None).vg is None                      # 2D targets: no voxel grid
    vg = P.VoxelGrid(t)
    m, _ = vg.metrics(vg.V)
    assert m['iou_3d'] == 1.0 and m['iou_top'] == 1.0 and m['iou_mean_views'] == 1.0
    assert [v['azimuth_deg'] for v in m['iou_views']] == [0, 45, 90, 135, 180, 225, 270, 315]

    import shutil
    shutil.rmtree(P.BUILDS / '_test_volume', ignore_errors=True)                # outputs below must be fresh
    t0 = time.time()
    cfg = P.Config(strategy='masonry', workers=4, scale_min=0.5, scale_max=0.5, n_scales=1, time_budget=40,
                   patience=3, masonry_restarts=4, gif=False, render_size=(320, 240), accept='rest')
    res = P.run('_test_volume', cfg, t, ['synth_box'], log=lambda s: None)
    f = res['final']
    assert res['strategy'] == 'masonry' and res['verified'], res.get('verify')
    assert f['iou_3d'] > 0.45, f
    assert len(f['iou_views']) == 8 and 'iou_top' in f and f['iou_mean_views'] > 0.6, f
    assert 'iou' in f and 'coverage' in f                                       # front fields kept (azimuth 0)
    pr = json.loads((P.BUILDS / '_test_volume' / 'progress.json').read_text())
    assert pr['status'] == 'done' and abs(pr['iou_3d'] - f['iou_3d']) < 1e-9 and 'iou_mean_views' in pr
    for fn in ('top.png', 'views.png', 'turntable.gif', 'target.png', 'front.png'):
        assert (P.BUILDS / '_test_volume' / fn).exists(), fn
    print(f'  volume: iou_3d={f["iou_3d"]:.3f} views={f["iou_mean_views"]:.3f} n={f["n_objects"]} '
          f'{time.time() - t0:.0f}s')


def _t_shape(post_w=0.1, post_h=0.3, bar_w=0.7, bar_t=0.1, p=0.005):
    """A T: a thin post and a wide bar on top. With 0.1 m cubes the bar's ends cannot stand."""
    origin, shape = T._grid(-bar_w / 2, bar_w / 2, post_h + bar_t, p)
    post = T.rect_mask(origin, shape, p, -post_w / 2, post_w / 2, 0, post_h)
    bar = T.rect_mask(origin, shape, p, -bar_w / 2, bar_w / 2, post_h, post_h + bar_t)
    return T.Target('t_shape', post | bar, origin, p, None, None, {})


def test_gravity_off():
    """Gravity off (strategy arrange): a small arranged build is checked (no overlap above the tolerance, nothing
    below the floor, nothing moves in 1 s without gravity), has no tilt numbers and says gravity off in build.json
    and progress.json; an overhang target that cannot stand with gravity on is matched better with gravity off.
    Also: Scene's gravity keyword, and the checks fail when objects overlap."""
    _fixtures()
    import json
    from stackgen import sim
    t = _t_shape()
    assert P.choose_strategy(P.Config(gravity='off'), t, ['synth_box']) == 'arrange'
    assert P.choose_strategy(P.Config(strategy='arrange'), t, ['synth_box']) == 'arrange'
    assert P.choose_strategy(P.Config(), t, ['synth_box']) == 'greedy'          # gravity on: unchanged
    try:
        P.choose_strategy(P.Config(gravity='off', objective='height'), None, ['synth_box'])
        assert False, 'height objective with gravity off must be refused'
    except ValueError:
        pass
    sc = sim.Scene([sim.Placement('synth_box', [0, 0, 0.5], [1, 0, 0, 0], 1.0)])
    assert np.allclose(sc.model.opt.gravity, [0, 0, -9.81])                       # default unchanged
    sc.close()
    sc = sim.Scene([sim.Placement('synth_box', [0, 0, 0.5], [1, 0, 0, 0], 1.0)], gravity=(0, 0, 0))
    sc.step(500)
    assert np.allclose(sc.model.opt.gravity, 0) and abs(sc.poses()[0, 2] - 0.5) < 1e-9
    sc.close()
    # the final check: two cubes 1 mm apart pass; 5 mm of overlap or a cube through the floor fail
    q = np.array([1.0, 0, 0, 0])
    cfg0 = P.Config()
    ok = P.verify_arranged([('synth_box', np.r_[0, 0, 0.3, q], 1.0), ('synth_box', np.r_[0.201, 0, 0.3, q], 1.0)], cfg0)
    assert ok['ok'] and ok['max_penetration_m'] <= cfg0.arrange_pen_tol and ok['max_move_m'] <= 1e-3, ok
    bad = P.verify_arranged([('synth_box', np.r_[0, 0, 0.3, q], 1.0), ('synth_box', np.r_[0.195, 0, 0.3, q], 1.0)], cfg0)
    assert not bad['ok'] and bad['bad'] == [1] and bad['max_penetration_m'] > 0.004, bad
    low = P.verify_arranged([('synth_box', np.r_[0, 0, 0.09, q], 1.0)], cfg0)
    assert not low['ok'] and low['min_z_m'] < -0.005, low
    # an overlapping pair is repaired by removing the later object
    objs, v, n_rm, keep = P.verify_arranged_with_removal(
        [('synth_box', np.r_[0, 0, 0.3, q], 1.0), ('synth_box', np.r_[0.195, 0, 0.3, q], 1.0),
         ('synth_box', np.r_[0, 0.25, 0.3, q], 1.0)], cfg0, log=lambda s: None)
    assert v['ok'] and n_rm == 1 and keep == [0, 2], (v, keep)

    t0 = time.time()
    res = {}
    for grav in ('on', 'off'):
        cfg = P.Config(strategy='masonry', gravity=grav, workers=4, scale_min=0.5, scale_max=0.5, n_scales=1,
                       time_budget=12, patience=3, masonry_restarts=4, gif=True, render_size=(320, 240),
                       accept='rest')
        res[grav] = P.run(f'_test_gravity_{grav}', cfg, t, ['synth_box'], log=lambda s: None)
    r = res['off']
    f = r['final']
    assert r['strategy'] == 'arrange' and r['gravity'] == 'off' and r['verified'], r.get('verify')
    v = r['verify']
    assert v['max_penetration_m'] <= 0.002 and v['min_z_m'] >= -0.002 and v['max_move_m'] <= 0.001, v
    assert f['min_tilt_deg'] is None and f['tilt_deg'] is None
    assert all(p['parents'] == [] for p in r['placements'])
    out = P.BUILDS / '_test_gravity_off'
    b = json.loads((out / 'build.json').read_text())
    assert b['gravity'] == 'off' and b['config']['gravity'] == 'off' and b['final']['min_tilt_deg'] is None
    pr = json.loads((out / 'progress.json').read_text())
    assert pr['status'] == 'done' and pr['gravity'] == 'off' and pr['min_tilt_deg'] is None and pr['verified']
    for fn in ('final.png', 'front.png', 'silhouette.png', 'build.gif', 'target.png'):
        assert (out / fn).exists(), fn
    assert not (out / 'tilt.png').exists()
    from stackgen import place_plan as PP                                       # no arm plan for floating items
    try:
        PP.make_plan('_test_gravity_off', check_time=0, verbose=False)
        assert False, 'place_plan must refuse a gravity-off build'
    except PP.GravityOffBuild as e:
        assert 'gravity off' in str(e)
    # independent re-check of the saved poses: no contact deeper than the tolerance
    objs = [(p['asset_id'], np.asarray(p['pose']), p['scale_mult']) for p in r['placements']]
    sc = sim.Scene(P._placements(objs), gravity=(0, 0, 0))
    c = sc.contacts(include_inactive=True)
    assert len(c) == 0 or float(-np.min(c.dist)) <= 0.002
    sc.close()
    on = res['on']
    assert on['gravity'] == 'on' and on['strategy'] == 'masonry'
    assert on['final']['min_tilt_deg'] is not None
    assert json.loads((P.BUILDS / '_test_gravity_on' / 'progress.json').read_text())['gravity'] == 'on'
    assert f['iou'] > on['final']['iou'] + 0.15, (f['iou'], on['final']['iou'])
    print(f'  gravity off: iou={f["iou"]:.3f} n={f["n_objects"]} vs on iou={on["final"]["iou"]:.3f} '
          f'n={on["final"]["n_objects"]} {time.time() - t0:.0f}s')


def test_rollback_deep():
    """Final verification of a build whose last 5 prefixes all fail (an object floating in mid-air early in the
    build order): the rollback bisects the prefix length and keeps the largest prefix that stands."""
    _fixtures()
    q = [1.0, 0, 0, 0]
    objs = [('synth_box', np.r_[0.0, 0, 0.1, q], 1.0),
            ('synth_box', np.r_[0.0, 0.6, 0.6, q], 1.0)]                         # floats: falls
    objs += [('synth_box', np.r_[0.3 * (k + 1), 0, 0.1, q], 1.0) for k in range(8)]
    logs = []
    cfg = P.apply_accept(P.Config(accept='rest'))
    vobjs, v, popped = P.verify_with_rollback(objs, cfg, logs.append)
    assert v['ok'] and len(vobjs) == 1 and popped == 9, (len(vobjs), popped, logs)
    assert v['rollback']['method'] == 'bisect' and v['rollback']['kept'] == 1 and v['rollback']['removed'] == 9
    assert any('rollback: kept 1 of 10' in s for s in logs), logs
    # candidates keep the short rollback (as before)
    vobjs2, v2, popped2 = P.verify_with_rollback(objs, cfg, lambda s: None, deep=False)
    assert not v2['ok'] and vobjs2 == [] and popped2 == 5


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
