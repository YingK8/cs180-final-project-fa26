"""Tests for stackgen.gen_pairs / gen_towers on synthetic fixtures with known answers.
Run: python tests/test_gen.py   (from tim_experiments/stack_datagen)."""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import trimesh  # noqa: E402

from stackgen import gen_pairs as GP  # noqa: E402
from stackgen import gen_towers as GT  # noqa: E402
from stackgen import geometry as G  # noqa: E402
from stackgen import sim as S  # noqa: E402
from stackgen.assets import asset_from_pieces, load_asset, make_synthetic  # noqa: E402
from stackgen.paths import SYNTH  # noqa: E402

I4 = 4                                   # index of scale_mult 1.0 in GP.SCALE_GRID
assert abs(GP.SCALE_GRID[I4] - 1.0) < 1e-12


def box(ext, at=(0, 0, 0)):
    m = trimesh.creation.box(extents=ext)
    m.apply_translation(at)
    return m.vertices, m.faces


def setup():
    if not (SYNTH / 'synth_box.npz').exists():
        make_synthetic()
    plank = asset_from_pieces('synth_plank', 'Synth', [box((0.6, 0.08, 0.03))], ['plank/board'])
    S.register_asset(plank)
    G.geom_cache('synth_plank', recompute=True, asset=plank)
    for a in ('synth_box', 'synth_table', 'synth_stick', 'synth_ball', 'synth_slab'):
        G.geom_cache(a)


def table_of(ids):
    rows = []
    for a in ids:
        ast = S.get_asset(a)
        e = np.asarray(ast.bbox_max) - ast.bbox_min
        rows.append(dict(anno_id=a, category=ast.category if a != 'synth_table' else 'SynthTable', mass=ast.mass,
                         ex=e[0], ey=e[1], ez=e[2], n_pieces=ast.n_pieces, split='train'))
    return pd.DataFrame(rows)


def pair_gen(ids, extra=()):
    args = GP.pair_args(['--n-trials', '1', *extra])
    return GP.PairGen(args, 0, table=table_of(ids))


def settled_base(gen, anno):
    st = gen.base_state(anno, 0, I4)
    assert st['rested'], anno
    return st


# ------------------------------------------------------------------------------------------------

def test_scale_helpers():
    """scale_rest / scale_patch on the table == geometry computed on a physically scaled table."""
    s = 1.25
    a = load_asset('synth_table')
    big = asset_from_pieces('tbl_big', 'Synth', [(np.asarray(v) * s, f) for v, f in a.pieces()])
    r0, r1 = G.stable_poses(a)[0], G.stable_poses(big)[0]
    rs = GP.scale_rest(r0, s)
    assert abs(rs.z - r1.z) < 1e-6 and abs(rs.height - r1.height) < 1e-6 and abs(rs.footprint_area - r1.footprint_area) < 1e-6
    p0 = [p for p in G.support_surfaces(a, r0.quat) if p.reachable][0]
    p1 = [p for p in G.support_surfaces(big, r1.quat) if p.reachable][0]
    ps = GP.scale_patch(p0, s)
    assert abs(ps.height - p1.height) < 2e-3, (ps.height, p1.height)
    assert abs(ps.area - p1.area) / p1.area < 0.05, (ps.area, p1.area)
    assert np.allclose(ps.polygon.min(0), p1.polygon.min(0), atol=0.02) and np.allclose(ps.polygon.max(0), p1.polygon.max(0), atol=0.02)
    # a box proposed on the scaled patch starts exactly `gap` above the scaled tabletop
    rng = np.random.default_rng(0)
    rb = GP.scale_rest(G.stable_poses(load_asset('synth_box'))[0], 0.9)
    pose = G.propose_on_patch(rb, rs.pose7, ps, rng, gap=0.004)
    assert pose is not None
    bot = GP.world_verts(load_asset('synth_box'), pose, 0.9)[:, 2].min()
    top = GP.world_verts(a, rs.pose7, s)[:, 2].max()
    assert abs(bot - top - 0.004) < 1.5e-3, (bot, top)


def test_box_on_table_stacks():
    gen = pair_gen(['synth_table', 'synth_box'])
    st = settled_base(gen, 'synth_table')
    g = gen.geom.get('synth_table')
    pat = GP.scale_patch(g['patches'][0][0], 1.0)
    rb = G.stable_poses(load_asset('synth_box'))[0]
    top0 = G.propose_on_patch(rb, st['nominal'], pat, np.random.default_rng(1), gap=0.005)
    top0 = GP.pose_compose(GP.pose_compose(st['pose'], GP.pose_inv(st['nominal'])), top0)
    row, con, P = gen.simulate(dict(mode='guided', trial_id='t'), 'synth_table', 'synth_box', S.get_asset('synth_table'),
                               S.get_asset('synth_box'), 1.0, 1.0, st['pose'], top0, st)
    assert row['stacked'] and row['top_on_base'] and row['base_stayed'] and row['rested'], row
    assert row['outcome'] == 'stacked'
    assert abs(row['height_gain'] - 0.2) < 0.01, row['height_gain']          # a 20 cm box adds 20 cm
    assert 0.9 < row['top_load_frac'] < 1.1
    tb = (con['a'] == 0) & (con['b'] == 1)
    assert tb.sum() >= 3 and set(con['part_name_a'][tb]) == {'table/tabletop'}, set(con['part_name_a'][tb])
    # contact points in canonical coordinates: on the tabletop surface (z = 0.37) and the box bottom (z = -0.1)
    assert np.allclose(con['pos_a'][tb][:, 2], 0.37, atol=2e-3) and np.allclose(con['pos_b'][tb][:, 2], -0.1, atol=2e-3)
    # the box sits flat on a wide table: stable in every direction (it slides at atan(0.6) = 31 deg before tipping)
    crit = np.array(row['tilt_crit_deg'])
    assert len(crit) == 8 and crit.min() > 15, crit
    assert row['analytic_min_deg'] > 15 and row['lp_min_deg'] > 15, (row['analytic_min_deg'], row['lp_min_deg'])
    assert row['tilt_static0']
    rel = np.array(row['rel_pose'])
    assert abs(rel[2] - (0.37 + 0.1)) < 3e-3, rel                            # box centre 10 cm above the tabletop


def test_ball_on_stick_fails():
    gen = pair_gen(['synth_stick', 'synth_ball'])
    g = gen.geom.get('synth_stick')
    up = [i for i, r in enumerate(g['rest_poses']) if r.is_upright]
    assert up, 'upright stick should be a (marginal) rest pose'
    st = gen.base_state('synth_stick', up[0], I4)
    assert st['rested']
    top0 = np.r_[st['pose'][:2] + [0.004, 0.0], st['top_z'] + 0.1 + 0.005, 1, 0, 0, 0]
    row, con, P = gen.simulate(dict(mode='random', trial_id='t'), 'synth_stick', 'synth_ball', S.get_asset('synth_stick'),
                               S.get_asset('synth_ball'), 1.0, 1.0, st['pose'], top0, st)
    assert not row['stacked'] and not row['top_on_base'], row
    assert row['outcome'] in ('top_fell', 'unrested', 'base_moved'), row['outcome']


def test_trial_end_to_end_and_shards():
    gen = pair_gen(['synth_table', 'synth_box', 'synth_slab'], ['--perturb-frac', '1.0'])
    out = []
    for k in range(6):
        res = gen.trial(np.random.default_rng(k), dict(trial_id=f'x{k}', seed=0, worker=0, shard_idx=0, trial_idx=k,
                                                       trial_seed=k, gen_version=GP.GEN_VERSION))
        assert res is not None
        out += res
    modes = {r['mode'] for r, _ in out}
    assert 'perturb' in modes or not any(r['stacked'] for r, _ in out)
    for r, _ in out:
        for k in ('split', 'split_base', 'split_top', 'scheme', 'mode', 'stacked', 'rested', 'top_on_base',
                  'base_stayed', 'base_pose0', 'top_pose0', 'mass_ratio', 'outcome'):
            assert k in r, k
        if r['stacked']:
            assert len(r['tilt_crit_deg']) == 8 and 'analytic_min_deg' in r
    for r, _ in out:
        if r['mode'] == 'perturb':
            assert r['parent_trial_id'] + 'p' == r['trial_id'] and 0.02 <= r['perturb_dxy'] <= 0.15
    with tempfile.TemporaryDirectory() as d:
        w = GP.ShardWriter(d, 'pairs', 7, 3)
        for r, c in out:
            w.add(dict(r), c)
        name = w.flush()
        df = pd.read_parquet(Path(d) / f'{name}.parquet')
        z = np.load(Path(d) / f'{name}.npz')
        assert len(df) == len(out) and list(z['trial_id']) == list(df.trial_id)
        off = z['offsets']
        assert off[-1] == len(z['a']) == df.n_contacts_stored.sum()
        assert (np.diff(off) == df.n_contacts_stored.values).all() and (off[:-1] == df.contact_offset.values).all()
        assert GP.next_shard_index(d, 'pairs', 7, 3) == 1                       # a re-run never overwrites


def _two_box_tower(gap=0.15):
    args = GT.tower_args(['--n-trials', '1', '--mix', 'bridge=1'])
    tg = GT.TowerGen(args, 0, table=table_of(['synth_box', 'synth_plank']))
    objs, poses = [], []
    for x in (-(0.1 + gap / 2), 0.1 + gap / 2):
        o = tg._obj_info('synth_box', 1.0)
        o['ri'] = 0
        objs.append(o)
        poses.append(np.r_[x, 0.0, 0.1005, 1, 0, 0, 0])
    sc = S.Scene([S.Placement('synth_box', p[:3], p[3:], 1.0) for p in poses])
    assert sc.settle(2.0).rested
    return tg, objs, sc


def test_bridge():
    tg, objs, sc = _two_box_tower(0.15)
    poses = sc.poses()
    pats = tg.exposed_patches(objs, poses)
    assert len(pats) == 2 and all(abs(p[4] - 0.2) < 2e-3 for p in pats), [p[4] for p in pats]
    br = tg.bridge_pairs(pats)
    assert len(br) == 1 and abs(br[0][2] - 0.35) < 0.01, br
    tw = dict(objs=objs, scene=sc, twin=True, n_base=2)
    rng = np.random.default_rng(0)
    row = dict(trial_id='b', tower_id='b', step=1, attempt=0)
    res = tg.attempt(rng, 'bridge', 'train', tw, objs, sc, poses, pats, br, row)
    assert res is not None
    row, con, new, o = res
    assert row['bridge'] and row['mode'] == 'bridge' and row['obj_id'] == 'synth_plank', row
    assert row['accepted'], row['outcome']
    assert row['bridge_both'] and sorted(row['parents']) == [0, 1], row['parents']
    r = G.stable_poses(S.get_asset('synth_plank'))[row['top_rest_idx']]
    assert abs(row['tower_height'] - (0.2 + r.height * row['obj_scale'])) < 0.005, row['tower_height']
    # the plank rests on both boxes: the hollow between them stays empty
    assert sorted({(e0, e1) for e0, e1 in zip(row['support_edges'][::2], row['support_edges'][1::2])}) == \
        [(0, -1), (1, -1), (2, 0), (2, 1)], row['support_edges']


def test_tower_trial_runs():
    args = GT.tower_args(['--n-trials', '1', '--max-objects', '4', '--k-cands', '3', '--no-lp'])
    tg = GT.TowerGen(args, 0, table=table_of(['synth_box', 'synth_slab', 'synth_plank', 'synth_table']))
    rows = tg.trial(np.random.default_rng(3), dict(trial_id='T', seed=0, worker=0, shard_idx=0, trial_idx=0,
                                                   trial_seed=3, gen_version=GP.GEN_VERSION))
    assert rows and rows[0][0]['mode'] == 'base' and rows[0][0]['accepted']
    acc = [r for r, _ in rows if r['accepted']]
    for r in acc:
        P = np.asarray(r['tower_poses']).reshape(-1, 7)
        assert len(P) == r['n_after'] == len(r['tower_ids']) and len(r['tilt_crit_deg']) == 8
    assert all(r['tower_n_objects'] == acc[-1]['n_after'] for r, _ in rows)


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
