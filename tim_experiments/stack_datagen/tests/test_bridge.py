"""Tests for bridge.py. Run: python tests/test_bridge.py (about a minute; synthetic fixtures and a few PartNet
chairs, no weights of Kevin's model needed)."""
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from stackgen import bridge as B
from stackgen import geometry as G
from stackgen import sim
from stackgen.assets import make_synthetic
from stackgen.paths import ASSETS, SYNTH

POOL = ['synth_box', 'synth_slab', 'synth_bowl', 'synth_stick']


def _fixtures():
    if not all((SYNTH / f'{a}.npz').exists() for a in POOL):
        make_synthetic()
    return B.build_index(POOL, workers=1, cache=False, log=None)


def _scene(objects, outline_xy=(0.8, 0.6)):
    """Hand-written scene in the kevin_gen.py format: objects = (class, x, y, sx, sy, sz, yaw, support)."""
    sx, sy = outline_xy
    t = np.linspace(0, 1, 64, endpoint=False)
    # rectangle outline as 64 points along the perimeter, like his table outlines
    per = 2 * (sx + sy)
    pts = []
    for u in t * per:
        if u < sx:
            pts.append((-sx / 2 + u, -sy / 2))
        elif u < sx + sy:
            pts.append((sx / 2, -sy / 2 + u - sx))
        elif u < 2 * sx + sy:
            pts.append((sx / 2 - (u - sx - sy), sy / 2))
        else:
            pts.append((-sx / 2, sy / 2 - (u - 2 * sx - sy)))
    boxes, sup, lev, names = [], [], [], []
    for cls, x, y, bx, by, bz, yaw, s in objects:
        base = 0.0 if s < 0 else boxes[s][2] + boxes[s][5] / 2
        boxes.append([x, y, base + bz / 2, bx, by, bz, 0.0, yaw])
        sup.append(s)
        lev.append(0 if s < 0 else lev[s] + 1)
        names.append(cls)
    return dict(table_outline=pts, boxes=boxes, classes=names, supports=sup, levels=lev,
                kevin_stayed_put=[True] * len(boxes))


def test_words_and_class_map():
    assert B.asset_word('scan_gso_room_essentials_mug_white') == 'mug'
    assert B.asset_word('scan_new_cereal_box') == 'box'                 # keyword rule for scans not in the table
    assert B.asset_word('12001', 'Bag') == 'bag' and B.asset_word('x', 'Mug') == 'mug'
    for c in ('book', 'notebook', 'box', 'plate', 'dishes', 'bowl', 'mug', 'cup', 'bottle', 'can'):
        assert c in B.CLASS_WORDS, c
    assert 'box' in B.CLASS_WORDS['book'] and 'mug' in B.CLASS_WORDS['cup'] and 'plate' in B.CLASS_WORDS['dishes']
    # every word a class can map to is the word of at least one kind of asset we know
    known = set(B.SCAN_WORDS.values()) | set(B.PARTNET_WORDS.values()) | set(B.SYNTH_WORDS.values())
    missing = {w for ws in B.CLASS_WORDS.values() for w in ws} - known
    assert not missing, missing


def test_index_descriptor():
    ix = _fixtures()
    assert set(ix.ids) == set(POOL)
    slab = [e for e in range(len(ix)) if ix.ids[e] == 'synth_slab' and ix.upright[e]][0]
    assert np.allclose(ix.ext[slab], [0.6, 0.4, 0.04], atol=2e-3), ix.ext[slab]
    assert abs(ix.top_area[slab] - 0.24) < 0.02 and abs(ix.top_h[slab] - 0.04) < 3e-3
    # the descriptor rotation maps the canonical points into a box of the stored extents, centred on ctr
    a = sim.get_asset('synth_slab')
    P = np.asarray(a.points) @ G.quat_to_mat(ix.quat[slab]).T
    assert np.allclose(P.max(0) - P.min(0), ix.ext[slab], atol=3e-3)
    assert np.abs(ix.points[slab]).max() <= 0.5 + 1e-3
    bowl = [e for e in range(len(ix)) if ix.ids[e] == 'synth_bowl' and ix.upright[e]][0]
    assert ix.top_inr[bowl] < 0.015                     # upright: only the rim (the inside is a cavity)
    flipped = [e for e in range(len(ix)) if ix.ids[e] == 'synth_bowl' and not ix.upright[e]][0]
    assert ix.top_inr[flipped] > 0.1                    # upside down: the flat bottom is a good top


def test_match_size_yaw_flat():
    ix = _fixtures()
    c = B.match((0.3, 0.2, 0.02), 'book', True, ix, k=3)[0]
    assert c.asset_id == 'synth_slab' and abs(c.scale - 0.5) < 0.01 and c.yaw_offset == 0.0, c
    c = B.match((0.2, 0.3, 0.02), 'book', True, ix, k=3)[0]
    assert c.asset_id == 'synth_slab' and abs(c.yaw_offset - math.pi / 2) < 1e-9, c
    c = B.match((0.1, 0.1, 0.1), 'box', False, ix, k=3)[0]
    assert c.asset_id == 'synth_box' and abs(c.scale - 0.5) < 0.01
    # scale limits: a 1 m cube cannot come from a 0.2 m box scaled at most 2x
    c = B.match((1.0, 1.0, 1.0), None, False, ix, k=1, scale_range=(0.5, 2.0))[0]
    assert c.scale <= 2.0 + 1e-9
    # something that carries an object needs a flat top: an upright bowl (rim only) is penalised, an upside-down
    # bowl (flat bottom up) is not
    sizes = (0.3, 0.3, 0.1)
    free = B.match(sizes, None, False, ix, k=1)[0]
    assert free.asset_id == 'synth_bowl' and ix.upright[free.entry] and free.flat_pen == 0.0, free
    carry = B.match(sizes, None, 0.01, ix, k=20)
    up = [c for c in carry if c.asset_id == 'synth_bowl' and ix.upright[c.entry]][0]
    down = [c for c in carry if c.asset_id == 'synth_bowl' and not ix.upright[c.entry]][0]
    assert up.flat_pen > 0.5 and down.flat_pen == 0.0, (up, down)
    assert not (carry[0].asset_id == 'synth_bowl' and ix.upright[carry[0].entry])
    # inside mode never makes the object bigger than its box
    for c in B.match((0.25, 0.12, 0.05), None, False, ix, k=10, scale_mode='inside'):
        e = ix.ext[c.entry][[1, 0, 2]] if c.yaw_offset else ix.ext[c.entry]
        assert (e * c.scale <= np.array([0.25, 0.12, 0.05]) + 1e-9).all() or c.scale == 0.5


def test_match_points_chair():
    """A PartNet chair's own surface samples (new samples, noise, random yaw, size and position) come back as
    that chair among other chairs and other objects."""
    import csv
    rows = list(csv.DictReader(open(ASSETS / 'index.csv')))
    chairs = sorted(r['anno_id'] for r in rows if r['category'] == 'Chair' and r['status'] == 'ok')[:10]
    others = [sorted(r['anno_id'] for r in rows if r['category'] == c and r['status'] == 'ok')[0]
              for c in ('Table', 'Lamp', 'Mug', 'Bottle', 'StorageFurniture', 'Laptop')]
    ix = B.build_index(chairs + others, workers=4, cache=False, log=None)
    rng = np.random.default_rng(3)
    hits = 0
    for target in chairs[:4]:
        a = sim.get_asset(target)
        P = np.asarray(a.points, float)[rng.choice(len(a.points), 2000, replace=False)]
        size = float(np.ptp(P, 0).max())
        P = P + rng.normal(0, 0.01 * size, P.shape)
        P = 1.3 * P @ G.quat_to_mat(G.yaw_quat(rng.uniform(0, 2 * np.pi))).T + rng.normal(0, 1, 3)
        top = B.match_points(P, ix, k=3)
        hits += top[0].asset_id == target
        assert target in [c.asset_id for c in top], (target, top)
        assert abs(top[0].scale - 1.3) < 0.15 or top[0].asset_id != target
    assert hits >= 3, hits


def test_transfer_uses_real_heights():
    """A 4 cm 'book' box matched to the slab scaled to 2.5 cm: the box on it sits on the slab's real top."""
    ix = _fixtures()
    d = _scene([('book', 0.0, 0.0, 0.3, 0.2, 0.04, 0.3, -1), ('box', 0.0, 0.0, 0.1, 0.1, 0.1, 0.3, 0)])
    sc = B.transfer(d, ix, seed=0, variety=0.0)
    lay = sc.layout
    assert sc.n == 3 and [c.asset_id for c in lay.choices] == ['synth_slab', 'synth_box']
    slab_top = B.TABLE_T + 0.04 * lay.choices[0].scale
    box_bottom = lay.poses[1, 2] - 0.05                     # synth_box is 0.2 high, scaled 0.5
    assert abs(box_bottom - slab_top - B.DROP_GAP) < 3e-3, (box_bottom, slab_top)
    assert abs(lay.choices[0].scale - math.exp(np.log([0.5, 0.5, 1.0]).mean())) < 1e-6
    assert slab_top < B.TABLE_T + 0.04 - 0.01                # 1.5 cm lower than the generated box top
    m, per = B.verdict(sc, lay, tilt=False, stack_tilt=False)
    assert m['stayed_put'] == 1.0 and m['on_support'] == 1.0, m
    bs = B.box_scene(d)
    assert abs(bs.layout.poses[1, 2] - (B.TABLE_T + 0.04 + 0.05 + B.DROP_GAP)) < 3e-3
    mb, _ = B.verdict(bs, bs.layout, tilt=True, stack_tilt=True)
    assert mb['stayed_put'] == 1.0 and mb['min_tilt'] > 5.0, mb


def test_neighbours_and_squeeze():
    """Neighbours 3 mm apart in overlap (allowed by his generator) start squeezed, not stacked on each other; a
    neighbour that overlaps a lot makes the object rest on it."""
    _fixtures()
    d = _scene([('box', -0.0485, 0.0, 0.1, 0.1, 0.1, 0.0, -1), ('box', 0.0485, 0.0, 0.1, 0.1, 0.1, 0.0, -1)])
    bs = B.box_scene(d)
    lay = bs.layout
    assert not lay.conflict.any() and abs(lay.poses[1, 2] - lay.poses[0, 2]) < 1e-6
    assert lay.nudge[1] > 0 or lay.squeezed[1]
    m, _ = B.verdict(bs, lay, tilt=False, stack_tilt=False)
    assert m['stayed_put'] == 1.0, m
    d = _scene([('box', 0.0, 0.0, 0.1, 0.1, 0.1, 0.0, -1), ('box', 0.04, 0.0, 0.1, 0.1, 0.1, 0.0, -1)])
    lay = B.box_scene(d).layout
    assert lay.conflict[1] and lay.poses[1, 2] > lay.poses[0, 2] + 0.09


def test_repair_pulls_back():
    """With objects scaled to fit inside their boxes, the real support (a 20 cm cube) is shorter than its box
    (30 cm): a box near its end falls off. The repair search moves it back toward the middle of the support."""
    ix = _fixtures()
    d = _scene([('box', 0.0, 0.0, 0.3, 0.2, 0.2, 0.0, -1), ('box', 0.13, 0.0, 0.1, 0.1, 0.1, 0.0, 0)])
    sc = B.transfer(d, ix, seed=1, variety=0.0, scale_mode='inside')
    lay = sc.layout
    assert [c.asset_id for c in lay.choices] == ['synth_box', 'synth_box'], lay.choices
    assert abs(lay.choices[0].scale - 1.0) < 1e-6 and abs(lay.choices[1].scale - 0.5) < 1e-6
    m, per = B.verdict(sc, lay, tilt=False, stack_tilt=False)
    assert not per['ok'][1], per
    fixed, rows = B.repair(lay, per, ix)
    assert rows and rows[0]['fixed'], rows
    m2, per2 = B.verdict(B.build_scene(fixed), fixed, tilt=False, stack_tilt=False)
    assert all(per2['ok']), per2
    # the generated boxes stand
    bs = B.box_scene(d)
    mb, _ = B.verdict(bs, bs.layout, tilt=False, stack_tilt=False)
    assert mb['stayed_put'] == 1.0


def test_run_transfer_outputs_and_eval():
    ix = _fixtures()
    d = _scene([('book', -0.15, 0.0, 0.3, 0.2, 0.04, 0.1, -1), ('box', -0.15, 0.0, 0.1, 0.1, 0.1, 0.5, 0),
                ('pencil', 0.2, 0.1, 0.25, 0.02, 0.02, 1.0, -1), ('bowl', 0.2, -0.15, 0.15, 0.15, 0.05, 0.0, -1)])
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / 'fixture.json'
        f.write_text(json.dumps(d))
        r = B.run_transfer(f, ix, name='fx', out_root=tmp, log=None)
        out = Path(tmp) / 'fx'
        for name in ('scene.json', 'result.json', 'boxes.png', 'real.png', 'side_by_side.png', 'turntable.gif'):
            assert (out / name).exists() and (out / name).stat().st_size > 100, name
        res = json.loads((out / 'result.json').read_text())
        assert res['boxes']['objects'] == 4 and len(res['objects']) == 4 and res['kevin']['stayed_put'] == 1.0
        assert {'stayed_put', 'stacked_stayed_put', 'on_support', 'min_tilt', 'stack_min_tilt'} <= set(res['real'])
        md, summ = B.eval_results([str(Path(tmp) / '*')], log=None)
        assert 'real shapes' in md and summ['boxes']['objects'] == 4
    assert r['real']['objects'] == 4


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
