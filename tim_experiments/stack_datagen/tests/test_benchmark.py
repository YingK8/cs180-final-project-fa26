"""Tests for benchmark.py. Run: python tests/test_benchmark.py (about 20 s; boxes only, no weights, no downloads)."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from stackgen import benchmark as M
from stackgen import bridge as B
from test_bridge import _scene


def _score(objects):
    sc = B.load_scene(_scene(objects))
    scene = M.raw_box_scene(sc)
    row = M.score(scene, np.arange(1, len(sc['boxes']) + 1), sc['supports'] >= 0, table=0)
    scene.close()
    return row


def test_clean_table_scores_perfectly():
    r = _score([('book', -0.2, 0.0, 0.20, 0.15, 0.03, 0.0, -1), ('mug', 0.2, 0.0, 0.08, 0.08, 0.10, 0.3, -1),
                ('box', -0.2, 0.0, 0.10, 0.08, 0.05, 0.0, 0)])
    assert r['objects'] == 3 and r['pairs'] == 3 and r['stacked'] == 1
    assert r['colliding_pairs'] == 0 and r['table_sunk'] == 0, r
    assert r['settled'] == 3 and r['stacked_settled'] == 1 and not r['blew_up'], r
    assert abs(r['sim_time'] - M.SETTLE_S) < 1e-6


def test_overlap_depth_decides_a_collision():
    # two 10 cm cubes: 3 mm of overlap is under PEN_M, 30 mm is over it
    shallow = _score([('box', -0.0485, 0.0, 0.10, 0.10, 0.10, 0.0, -1), ('box', 0.0485, 0.0, 0.10, 0.10, 0.10, 0.0, -1)])
    deep = _score([('box', -0.035, 0.0, 0.10, 0.10, 0.10, 0.0, -1), ('box', 0.035, 0.0, 0.10, 0.10, 0.10, 0.0, -1)])
    assert shallow['colliding_pairs'] == 0 and 0.002 < shallow['max_overlap_m'] < 0.004, shallow['max_overlap_m']
    assert shallow['colliding_pairs_at']['1mm'] == 1 and shallow['colliding_pairs_at']['5mm'] == 0
    assert deep['colliding_pairs'] == 1 and 0.025 < deep['max_overlap_m'] < 0.035, deep['max_overlap_m']


def test_unsupported_object_fails_dss():
    # 0.8 m table. Object 1 has 1 cm of its 10 cm on the table; object 2's centre is 3.5 cm past its support's edge.
    r = _score([('box', 0.0, 0.0, 0.10, 0.10, 0.12, 0.0, -1), ('box', 0.44, 0.0, 0.10, 0.10, 0.10, 0.0, -1),
                ('box', 0.085, 0.0, 0.10, 0.10, 0.10, 0.0, 0)])
    ok, moved = r['per_object']['settled'], r['per_object']['moved_m']
    assert ok == [True, False, False], (ok, moved)
    assert moved[1] > 0.5, moved                             # it fell off a table of real height, to the floor
    assert r['settled'] == 1 and r['stacked'] == 1 and r['stacked_settled'] == 0


def test_table_has_real_height():
    sc = B.load_scene(_scene([('box', 0.0, 0.0, 0.10, 0.10, 0.10, 0.0, -1)]))
    scene = M.raw_box_scene(sc)
    P = scene.poses()
    assert abs(P[0, 2] + B.TABLE_T / 2 - M.TABLE_H) < 1e-9                       # table top
    assert abs(P[1, 2] - 0.05 - M.TABLE_H - M.RAW_GAP) < 1e-4                    # box bottom just above it
    scene.close()


def test_support_probe_matches_labels():
    sc = B.load_scene(_scene([('book', -0.2, 0.0, 0.20, 0.15, 0.03, 0.0, -1), ('mug', 0.2, 0.0, 0.08, 0.08, 0.10, 0.0, -1),
                              ('box', -0.2, 0.0, 0.10, 0.08, 0.05, 0.0, 0)]))
    scene = M.raw_box_scene(sc)
    before = scene.poses().copy()
    found = M._rests_on_object(scene, np.arange(1, 4), 0)
    assert found.tolist() == [False, False, True], found
    assert np.allclose(scene.poses(), before)               # the probe puts the scene back
    scene.close()


def test_summarise_pools_pairs_and_objects():
    rows = [_score([('box', -0.035, 0.0, 0.10, 0.10, 0.10, 0.0, -1), ('box', 0.035, 0.0, 0.10, 0.10, 0.10, 0.0, -1)]),
            _score([('book', -0.2, 0.0, 0.20, 0.15, 0.03, 0.0, -1), ('mug', 0.2, 0.0, 0.08, 0.08, 0.10, 0.0, -1),
                    ('box', -0.2, 0.0, 0.10, 0.08, 0.05, 0.0, 0)])]
    s = M.summarise(rows)
    assert s['scenes'] == 2 and abs(s['col_o'] - 25.0) < 1e-9 and abs(s['col_s'] - 50.0) < 1e-9, s   # 1 of 4 pairs
    assert s['scenes_with_a_stack'] == 1 and s['dss_stacked'] == 100.0
    assert M.summarise([]) is None


def test_convert_kevin_rows_and_table():
    src = M.REPO / 'kevin_experiments/stack_up/render_3d/scenes.json'
    with tempfile.TemporaryDirectory() as tmp:
        paths = M.convert_kevin(src, Path(tmp) / 'scenes', log=None)
        assert [p.stem for p in paths] == ['before', 'after']
        sc = B.load_scene(paths[1])
        assert len(sc['boxes']) == 13 and (sc['supports'] >= 0).sum() == 4 and sc['outline'].shape == (64, 2)
        assert M.convert_kevin(src, Path(tmp) / 'none', source='TO-Scene', log=None) == []
        old = M.BENCH
        M.BENCH = Path(tmp)
        try:
            row = _score([('box', -0.2, 0.0, 0.10, 0.10, 0.10, 0.0, -1), ('box', 0.2, 0.0, 0.10, 0.10, 0.10, 0.0, -1)])
            (Path(tmp) / 'x.json').write_text(json.dumps(dict(rows=[dict(scene='a', boxes=row)], boxes=M.summarise([row]))))
            rows = M.write_table([('X', 'x', 'boxes', ''), ('Y', 'missing', 'real', '')], out=Path(tmp) / 'out', log=None)
        finally:
            M.BENCH = old
        md = (Path(tmp) / 'out' / 'benchmark.md').read_text()
        assert len(rows) == 1 and '| X | 1 | 2.0 |' in md and 'TabletopGen' in md and '92.13' in md
        assert json.loads((Path(tmp) / 'out' / 'benchmark.json').read_text())['settings']['settle_s'] == 5.0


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
