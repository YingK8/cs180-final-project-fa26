"""Tests for stackgen.report: readers, vectorised pose math, invariants (and that they catch corruption), contacts
check, and the re-simulation audit on a synthetic box-on-slab trial written through the generator's own ShardWriter.
Run: python tests/test_report.py   (from tim_experiments/stack_datagen)."""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402

from stackgen import gen_pairs as GP  # noqa: E402
from stackgen import report as R  # noqa: E402
from stackgen import sim as S  # noqa: E402
from stackgen.assets import make_synthetic  # noqa: E402
from stackgen.paths import SYNTH  # noqa: E402


def test_list_to_2d():
    col = pa.chunked_array([pa.array([[1.0, 2.0, 3.0], None, [4.0, 5.0], [6.0, 7.0, 8.0]])])
    out = R.list_to_2d(col, 3)
    assert out.shape == (4, 3)
    assert np.allclose(out[0], [1, 2, 3]) and np.allclose(out[3], [6, 7, 8])
    assert np.isnan(out[1]).all() and np.isnan(out[2]).all()           # null and wrong length -> NaN
    s = R.list_to_2d(pa.chunked_array([pa.array([['a', 'b'], ['c', 'd']])]), 2, fill='', dtype=object)
    assert s[1, 0] == 'c'


def test_pose_math():
    rng = np.random.default_rng(0)
    A = np.c_[rng.normal(size=(50, 3)), np.array([GP.qrandom(rng) for _ in range(50)])]
    B = np.c_[rng.normal(size=(50, 3)), np.array([GP.qrandom(rng) for _ in range(50)])]
    rel = R.pose_rel_v(A, B)
    ref = np.array([GP.pose_rel(a, b) for a, b in zip(A, B)])
    assert np.abs(rel - ref).max() < 1e-12
    assert np.abs(R.qangle_deg_v(A[:, 3:], -A[:, 3:])).max() < 1e-5      # q and -q are the same rotation


def test_split_and_weights():
    ids = [str(i) for i in range(2000)] + ['synth_box', 'abc']
    assert all(R.split_of(a) == GP.split_of(a) for a in ids)
    df = pd.DataFrame(dict(base_p_uniform=[0.01, 0.01], base_p_asset=[0.01, 0.02], top_p_asset=[0.01, 0.005],
                           top_compat_wnorm=[1.0, 2.0]))
    w = R.importance_weights(df)
    assert np.allclose(w, [1.0, 0.5 * 2.0 / 2.0])
    r = R.weighted_rate(np.array([1, 0, 1, 1]), np.ones(4))
    assert abs(r['rate'] - 0.75) < 1e-12 and abs(r['ess'] - 4) < 1e-9


def test_coarse_part():
    assert R.coarse_part('table/regular_table/tabletop/tabletop_surface/board') == 'tabletop'
    assert R.coarse_part('chair/chair_seat/seat_surface/seat_soft_surface') == 'chair_seat'
    assert R.coarse_part('refrigerator/body/frame') == 'body'
    assert R.coarse_part('storage_furniture/cabinet/cabinet_frame/top_panel') == 'top_panel'
    assert R.coarse_part('bowl/container') == 'container'
    assert R.coarse_part('') == ''


def _synthetic_shard(d):
    """One stacked box-on-slab trial and one dropped-beside trial, simulated with PairGen.simulate, written by
    gen_pairs.ShardWriter (the production writer) into d."""
    if not (SYNTH / 'synth_box.npz').exists():
        make_synthetic()
    args = argparse.Namespace(max_time=4.0, n_dirs=8, tilt_iters=4, no_lp=False)
    rp = R._Replayer(args)
    ab, at = S.get_asset('synth_slab'), S.get_asset('synth_box')
    zb = -float(ab.bbox_min[2])
    base0 = np.r_[0, 0, zb, 1, 0, 0, 0]
    sc = S.Scene([S.Placement('synth_slab', base0[:3], base0[3:])])
    base0 = sc.settle(2.0).poses[0]
    top_on = np.r_[0.05, 0.0, 0.04 + 0.1 + 0.005, 1, 0, 0, 0]
    top_off = np.r_[0.6, 0.0, 0.1 + 0.005, 1, 0, 0, 0]          # beside the slab: lands on the floor
    w = GP.ShardWriter(d, 'pairs', 7, 0)
    for k, (top0, mode) in enumerate(((top_on, 'guided'), (top_off, 'random'))):
        st = dict(top_z=0.04, tilt_min=10.0)
        row, con, P = rp.simulate(dict(mode=mode), 'synth_slab', 'synth_box', ab, at, 1.0, 1.0, base0, top0, st)
        sp = GP.split_of('synth_slab')
        row.update(trial_id=f'p7-0-0-{k}', seed=7, worker=0, shard_idx=0, trial_idx=k, gen_version=1, split=sp,
                   split_base=sp, split_top=sp, scheme='uniform', mode=mode, mode_req=mode, fallback=False,
                   base_id='synth_slab', top_id='synth_box', base_cat='Synth', top_cat='Synth', base_scale=1.0,
                   top_scale=1.0, base_mass=ab.mass, top_mass=at.mass, base_p_asset=0.5, top_p_asset=0.5,
                   base_p_uniform=0.5, top_compat_wnorm=1.0, base_height=0.04, base_alone_tilt_min=10.0)
        w.add(row, con)
    w.flush()
    return base0


def test_end_to_end_synthetic():
    with tempfile.TemporaryDirectory() as d:
        _synthetic_shard(d)
        Path(d, '.pairs_s7_w000_00099.tmp.parquet').write_text('partial')      # in-flight temp file: ignored
        files = R.complete_shards(d, 'pairs')
        assert [f.name for f in files] == ['pairs_s7_w000_00000.parquet']
        df, A = R.read_pairs(d)
        assert len(df) == 2 and df.stacked.tolist() == [True, False], df[['outcome', 'stacked']]
        assert np.isfinite(A['tilt_crit_deg'][0]).all() and np.isnan(A['tilt_crit_deg'][1]).all()
        inv = R.pair_invariants(df, A)
        split_rows = inv.check.str.startswith('split matches')
        bad = inv[(inv.n_fail > 0) & ~split_rows]
        assert bad.empty, bad
        # corruption is caught
        A2 = {k: v.copy() for k, v in A.items()}
        A2['rel_pose'][0, 0] += 1e-3
        df2 = df.copy()
        df2.loc[1, 'stacked'] = True
        inv2 = R.pair_invariants(df2, A2).set_index('check').n_fail
        assert inv2['rel_pose == base_pose^-1 o top_pose (1e-6 m, 1e-3 deg)'] == 1
        assert inv2['stacked == rested & top_on_base & base_stayed & pen <= 5 mm & load <= 1.5'] == 1
        # contacts npz consistent with the parquet; part statistics found the box-slab contact
        c = R.shard_contacts_task((str(files[0]), 'pairs', True))
        assert c['ok'], c['problems']
        assert sum(c['base_parts'].values()) == 1
        # audit: the stored stacked state holds and its tilt reproduces; both trials replay to the same outcome
        args = R.gen_run_args(d, 'pairs')
        h = R.audit_pair_hold(R.pair_task(df, A, 0, args, 3.0, 3.0))
        assert 'error' not in h, h.get('trace')
        assert h['t0_ok'] and h['at_rest'] and h['still_stacked'] and h['tilt_ok'], h
        for i in (0, 1):
            r = R.audit_pair_replay(R.pair_task(df, A, i, args, 3.0, 3.0))
            assert 'error' not in r, r.get('trace')
            assert r['same_outcome'] and r['pose_diff_m'] < 1e-9, r


def test_tower_audit_synthetic():
    if not (SYNTH / 'synth_box.npz').exists():
        make_synthetic()
    ab = S.get_asset('synth_slab')
    sc = S.Scene([S.Placement('synth_slab', [0, 0, -float(ab.bbox_min[2])], [1, 0, 0, 0]),
                  S.Placement('synth_box', [0, 0, 0.04 + 0.1 + 0.003], [1, 0, 0, 0])])
    sc.settle(3.0)
    P = sc.poses()
    Sg = sc.support_graph()
    edges = [x for i in range(2) for j in np.flatnonzero(Sg[i]) for x in (i, int(j) if j < 2 else -1)]
    tilt = float(sc.tilt_test(n_dirs=8, max_deg=45.0, iters=4).crit_deg.min())
    task = dict(trial_id='t-test', tower_id='t', ids=['synth_slab', 'synth_box'], scales=[1.0, 1.0],
                poses=list(P.ravel()), support_edges=edges, n_bases=1, tilt_min_deg=tilt, tilt_iters=4, hold_s=2.0,
                tilt_tol=3.0)
    r = R.audit_tower(task)
    assert 'error' not in r, r.get('trace')
    assert r['state_ok'] and r['edges_equal'] and r['at_rest'] and r['tilt_ok'], r
    # a stacked object moved onto the floor is reported
    P2 = P.copy()
    P2[1, :3] = [0.8, 0.0, 0.1]
    r2 = R.audit_tower(dict(task, poses=list(P2.ravel()), tilt_min_deg=None))
    assert r2['floor_touch'] == [1] and not r2['state_ok'], r2


if __name__ == '__main__':
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            t = time.time()
            fn()
            print(f'ok  {name} ({time.time() - t:.1f}s)')
    print(f'all report tests passed in {time.time() - t0:.1f}s')
