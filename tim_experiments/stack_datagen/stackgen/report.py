"""Dataset report for the pair / tower shards: integrity audit by re-simulation, statistics, figures, galleries.

    python -m stackgen.report                                  # everything on every complete shard
    python -m stackgen.report --max-rows 40000 --audit 60      # quick look

Outputs go to data/stackgen/report/ (report.md, report.json, audit_*.csv, fig_*.png, gallery_*.png, tower_*.gif);
a small curated copy goes to tim_experiments/stack_datagen/results/. See DATASET.md for the dataset card.

Cost model: reading is column-selective (list columns go straight to 2-D numpy), so loading ~10^6 pair rows takes
~20-40 s; the contact npz files are read once each in worker processes (only the arrays needed); the audit is a
fixed-size sample (--audit), so its cost does not grow with the data. Uses at most --workers + 1 processes.
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('MUJOCO_GL', 'egl')

import argparse
import hashlib
import json
import shutil
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .paths import ASSETS, DATA, PAIRS, TOWERS

REPORT = DATA / 'report'
RESULTS = Path(__file__).resolve().parents[1] / 'results'

# label thresholds, restated from SPEC.md "Trial shards" (kept independent of gen_pairs on purpose)
MAX_PEN = 0.005
FLOOR_GAP = 0.001
MIN_LOAD, MAX_LOAD = 0.5, 1.5
ROT_MAX = 5.0
GRAV = 9.81


def move_thr(diag):
    """clip(3% of the bbox diagonal, 5 mm, 3 cm): the 'did not move' threshold used for bases and tower objects."""
    return np.clip(0.03 * np.asarray(diag, float), 0.005, 0.03)


# ================================================================================================
# reading shards

PAIR_SCALARS = [
    'trial_id', 'seed', 'worker', 'shard_idx', 'trial_idx', 'gen_version', 'shard', 'split', 'split_base',
    'split_top', 'scheme', 'mode', 'mode_req', 'fallback', 'base_id', 'top_id', 'base_cat', 'top_cat',
    'base_scale', 'top_scale', 'base_mass', 'top_mass', 'mass_ratio', 'base_p_asset', 'top_p_asset',
    'base_p_uniform', 'top_compat_w', 'top_compat_wnorm', 'base_rest_p', 'base_rest_prob', 'base_is_upright',
    'top_rest_p', 'top_rest_prob', 'base_shape', 'top_shape', 'base_height', 'patch_part', 'patch_is_cavity',
    'drop_gap', 'init_pen', 'rested', 'blew_up', 'settle_extended', 'base_corner_disp', 'base_rot_deg',
    'top_corner_disp', 'top_rot_deg', 'top_min_z', 'base_min_z', 'pair_height', 'height_gain', 'top_below_rim',
    'n_contacts_tb', 'n_contacts_top_floor', 'n_contacts_base_floor', 'max_pen', 'top_load_frac',
    'top_floor_load_frac', 'base_on_top', 'force_tb', 'blowup_reason', 'top_on_base', 'base_stayed', 'base_move_thr', 'stacked',
    'outcome', 'tilt_static0', 'tilt_min_deg', 'tilt_mean_deg', 'tilt_argmin_az', 'tilt_min_mode',
    'tilt_min_first_obj', 'tilt_resolution', 'analytic_min_deg', 'analytic_error', 'lp_min_deg', 'lp_disagree',
    'lp_error', 'base_alone_tilt_min', 'parent_trial_id', 'parent_mode', 'parent_tilt_min_deg', 'perturb_dxy',
    'perturb_dir', 'perturb_dyaw_deg', 'perturb_lift', 'contact_offset', 'n_contacts_stored', 'wall_time']
PAIR_LISTS = {'base_pose': 7, 'top_pose': 7, 'base_pose0': 7, 'top_pose0': 7, 'rel_pose': 7, 'base_ext': 3,
              'top_ext': 3, 'tilt_crit_deg': 8, 'analytic_crit_deg': 8, 'lp_crit_deg': 8}
PAIR_STRLISTS = {'tilt_mode': 8}
BOOL_COLS = ('fallback', 'base_is_upright', 'patch_is_cavity', 'rested', 'blew_up', 'settle_extended', 'base_on_top',
             'top_on_base', 'base_stayed', 'stacked')


def complete_shards(d, kind):
    """Shards whose parquet exists (the generator renames the parquet last, so these are complete)."""
    d = Path(d)
    if not d.exists():
        return []
    return sorted(p for p in d.glob(f'{kind}_*.parquet') if not p.name.startswith('.'))


def list_to_2d(col, k, fill=np.nan, dtype=float):
    """pyarrow list column -> (n, k) numpy array; rows that are null or not of length k get `fill`."""
    a = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    n = len(a)
    out = np.full((n, k), fill, dtype=dtype)
    if n == 0:
        return out
    lens = pc.list_value_length(a).fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
    flat = pc.list_flatten(a).to_numpy(zero_copy_only=False)
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    ok = lens == k
    if ok.any():
        out[ok] = flat[starts[ok, None] + np.arange(k)].astype(dtype)
    return out


def read_pairs(d=PAIRS, max_rows=None, files=None):
    """-> (df of scalar columns, dict of 2-D arrays aligned with df). Reads only the columns the report uses."""
    files = complete_shards(d, 'pairs') if files is None else files
    frames, arrs, n = [], defaultdict(list), 0
    for f in files:
        try:
            have = set(pq.read_schema(f).names)
            t = pq.read_table(f, columns=[c for c in PAIR_SCALARS + list(PAIR_LISTS) + list(PAIR_STRLISTS)
                                          if c in have])
        except Exception as e:                     # unreadable shard: report, skip
            print(f'skip {f.name}: {e}')
            continue
        m = t.num_rows
        df = t.select([c for c in PAIR_SCALARS if c in have]).to_pandas()
        df['_file'] = f.name
        frames.append(df)
        for c, k in PAIR_LISTS.items():
            arrs[c].append(list_to_2d(t.column(c), k) if c in have else np.full((m, k), np.nan))
        for c, k in PAIR_STRLISTS.items():
            arrs[c].append(list_to_2d(t.column(c), k, fill='', dtype=object) if c in have
                           else np.full((m, k), '', object))
        n += m
        if max_rows and n >= max_rows:
            break
    if not frames:
        return pd.DataFrame(columns=PAIR_SCALARS), {c: np.zeros((0, k)) for c, k in PAIR_LISTS.items()}
    df = pd.concat(frames, ignore_index=True)
    for c in PAIR_SCALARS:
        if c not in df:
            df[c] = np.nan
    for c in BOOL_COLS:
        df[c] = df[c].fillna(False).astype(bool)
    A = {c: np.concatenate(v) for c, v in arrs.items()}
    if max_rows and len(df) > max_rows:
        df = df.iloc[:max_rows].copy()
        A = {c: v[:max_rows] for c, v in A.items()}
    return df, A


def read_towers(d=TOWERS, max_rows=None):
    files = complete_shards(d, 'towers')
    frames, n = [], 0
    for f in files:
        try:
            df = pd.read_parquet(f)
        except Exception as e:
            print(f'skip {f.name}: {e}')
            continue
        df['_file'] = f.name
        frames.append(df)
        n += len(df)
        if max_rows and n >= max_rows:
            break
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    for c in ('accepted', 'bridge', 'bridge_both', 'rested', 'blew_up', 'new_floor_touch', 'twin_bases', 'tilt_static0'):
        if c in df:
            df[c] = df[c].fillna(False).astype(bool)
    return df


# ================================================================================================
# small math (wxyz), vectorised; independent of gen_pairs / sim on purpose

def qmul_v(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def qmat_v(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)


def pose_rel_v(A, B):
    """B expressed in A's frame for (n,7) pose arrays."""
    R = qmat_v(A[:, 3:])
    p = np.einsum('nji,nj->ni', R, B[:, :3] - A[:, :3])
    qa = A[:, 3:] * np.array([1, -1, -1, -1])
    return np.c_[p, qmul_v(qa, B[:, 3:])]


def qangle_deg_v(a, b):
    d = np.abs(np.sum(a * b, 1)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(2 * np.arccos(np.clip(d, 0, 1)))


def split_of(anno_id):
    """SPEC: deterministic 90/5/5 split from md5(anno_id) (re-implemented here to check gen_pairs.split_of)."""
    h = int(hashlib.md5(str(anno_id).encode()).hexdigest()[:8], 16) % 100
    return 'test' if h < 5 else ('val' if h < 10 else 'train')


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


# ================================================================================================
# invariants over all rows

class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, mask_bad, ids, n_checked=None, note=''):
        mask_bad = np.asarray(mask_bad, bool)
        bad = np.flatnonzero(mask_bad)
        self.items.append(dict(check=name, n_checked=int(len(mask_bad) if n_checked is None else n_checked),
                               n_fail=int(len(bad)), examples=[str(ids[i]) for i in bad[:8]], note=note))

    def table(self):
        return pd.DataFrame(self.items)


def pair_invariants(df, A, asset_index=None):
    C = Checks()
    ids = df.trial_id.values
    n = len(df)
    C.add('trial_id unique', df.trial_id.duplicated(keep=False).values, ids)
    p0 = np.c_[A['base_pose0'], A['top_pose0']]
    key = pd.util.hash_pandas_object(pd.DataFrame(np.round(p0, 9)), index=False).values
    dup = pd.DataFrame(dict(b=df.base_id.values, t=df.top_id.values, k=key)).duplicated(keep=False).values
    C.add('no duplicate trials (same ids and start poses)', dup, ids)
    # splits
    uid = pd.unique(np.r_[df.base_id.values, df.top_id.values])
    sp = {a: split_of(a) for a in uid}
    sb = df.base_id.map(sp).values
    st = df.top_id.map(sp).values
    C.add('split == split_base == split_top', ~((df.split == df.split_base) & (df.split == df.split_top)).values, ids)
    C.add('split matches md5(anno_id) for base and top', ~((sb == df.split.values) & (st == df.split.values)), ids)
    # finiteness
    nb = ~df.blew_up.values
    C.add('start poses finite (all rows)', ~np.isfinite(p0).all(1), ids)
    fin = np.isfinite(np.c_[A['base_pose'], A['top_pose'], A['rel_pose']]).all(1)
    C.add('final poses finite (rows that did not blow up)', nb & ~fin, ids, n_checked=int(nb.sum()))
    C.add('final poses missing <=> blew_up', (~fin) != (~nb), ids)
    sc = ['base_mass', 'top_mass', 'base_scale', 'top_scale', 'init_pen']
    C.add('mass / scale / init_pen finite and > 0 (masses)', ~(np.isfinite(df[sc].values.astype(float)).all(1)
                                                              & (df.base_mass > 0).values & (df.top_mass > 0).values), ids)
    lab = ['max_pen', 'top_load_frac', 'top_min_z', 'base_corner_disp', 'base_rot_deg', 'height_gain']
    C.add('label inputs finite (rows that did not blow up)', nb & ~np.isfinite(df[lab].values.astype(float)).all(1), ids,
          n_checked=int(nb.sum()))
    s = df.stacked.values
    C.add('tilt_crit_deg (8) finite for stacked rows', s & ~np.isfinite(A['tilt_crit_deg']).all(1), ids,
          n_checked=int(s.sum()))
    C.add('tilt labels only on stacked rows', ~s & np.isfinite(df.tilt_min_deg.values.astype(float)), ids)
    # quaternions
    for c in ('base_pose0', 'top_pose0', 'base_pose', 'top_pose', 'rel_pose'):
        q = A[c][:, 3:]
        ok = np.isfinite(q).all(1)
        C.add(f'{c} quaternion unit (|1-|q|| < 1e-6)', ok & (np.abs(np.linalg.norm(q, axis=1) - 1) > 1e-6), ids,
              n_checked=int(ok.sum()))
    # relative pose
    ok = fin
    rel = np.full((n, 7), np.nan)
    if ok.any():
        rel[ok] = pose_rel_v(A['base_pose'][ok], A['top_pose'][ok])
    perr = np.linalg.norm(rel[:, :3] - A['rel_pose'][:, :3], axis=1)
    qerr = np.full(n, np.nan)
    qerr[ok] = qangle_deg_v(rel[ok, 3:], A['rel_pose'][ok, 3:])
    C.add('rel_pose == base_pose^-1 o top_pose (1e-6 m, 1e-3 deg)', ok & ((perr > 1e-6) | (qerr > 1e-3)), ids,
          n_checked=int(ok.sum()))
    # label logic re-derived from the stored components
    f = lambda c: df[c].values.astype(float)
    top_on = (df.top_on_base.values)
    C.add('top_on_base => no top-floor contact, top above floor, load >= 0.5',
          top_on & ~((f('n_contacts_top_floor') == 0) & (f('top_min_z') > FLOOR_GAP) & (f('top_load_frac') >= MIN_LOAD)),
          ids, n_checked=int(top_on.sum()))
    bs = df.base_stayed.values
    C.add('base_stayed => base corner disp <= thr and rot <= 5 deg',
          bs & ~((f('base_corner_disp') <= f('base_move_thr') + 1e-12) & (f('base_rot_deg') <= ROT_MAX)), ids,
          n_checked=int(bs.sum()))
    want = (df.rested.values & top_on & bs & (f('max_pen') <= MAX_PEN) & (f('top_load_frac') <= MAX_LOAD))
    C.add('stacked == rested & top_on_base & base_stayed & pen <= 5 mm & load <= 1.5', want != s, ids)
    C.add('outcome == "stacked" <=> stacked', (df.outcome.values == 'stacked') != s, ids)
    C.add('stacked => base-top contacts with force', s & ~((f('n_contacts_tb') > 0) & (f('force_tb') > 0)), ids,
          n_checked=int(s.sum()))
    tm = np.nanmin(np.where(np.isfinite(A['tilt_crit_deg']), A['tilt_crit_deg'], np.inf), 1)
    C.add('tilt_min_deg == min(tilt_crit_deg)', s & (np.abs(tm - f('tilt_min_deg')) > 1e-3), ids, n_checked=int(s.sum()))
    C.add('0 < tilt crit <= 45', s & ~((A['tilt_crit_deg'] > 0) & (A['tilt_crit_deg'] <= 45.0 + 1e-6)).all(1), ids,
          n_checked=int(s.sum()))
    nc = f('n_contacts_tb') + f('n_contacts_top_floor') + f('n_contacts_base_floor')
    C.add('n_contacts_stored == tb + top_floor + base_floor', nb & (nc != f('n_contacts_stored')), ids,
          n_checked=int(nb.sum()))
    C.add('warning: stacked top within 1-2 mm of the floor (borderline FLOOR_GAP)', s & (f('top_min_z') <= 0.002), ids,
          n_checked=int(s.sum()), note='not a violation; such tops can settle onto the floor if disturbed')
    bu = df.outcome.values == 'blew_up'
    C.add('info: blow-ups that went "through floor" (see audit: arena memory)', bu & df.get(
        'blowup_reason', pd.Series('', index=df.index)).fillna('').str.startswith('through floor').values, ids,
          n_checked=int(bu.sum()), note='count of blow-ups by this reason, not a violation')
    # perturb children
    pm = (df['mode'] == 'perturb').values
    if pm.any():
        row_of = {t: i for i, t in enumerate(df.trial_id.values)}
        pid = df.parent_trial_id.values
        pos_all = np.array([row_of.get(p, -1) for p in pid[pm]])
        has = pos_all >= 0
        bad = np.zeros(n, bool)
        bad[np.flatnonzero(pm)[~has]] = True
        C.add('perturb child: parent row present', bad, ids, n_checked=int(pm.sum()),
              note='a parent may sit in a shard not read when --max-rows is set')
        idx = np.flatnonzero(pm)[has]
        if len(idx):
            pos = pos_all[has]
            pst = df.stacked.values[pos]
            same = (df.base_id.values[pos] == df.base_id.values[idx]) & (df.top_id.values[pos] == df.top_id.values[idx])
            bp0 = np.abs(A['base_pose'][pos] - A['base_pose0'][idx]).max(1) < 1e-9
            bad = np.zeros(n, bool)
            bad[idx[~(pst & same & bp0)]] = True
            C.add('perturb child: parent stacked, same assets, base starts at parent final pose', bad, ids,
                  n_checked=len(idx))
    # masses vs the asset index (detects assets rebuilt / re-massed after the trial)
    if asset_index is not None:
        m = asset_index.set_index('anno_id').mass
        for side in ('base', 'top'):
            mi = df[f'{side}_id'].map(m).values.astype(float) * df[f'{side}_scale'].values ** 3
            C.add(f'{side}_mass == index.csv mass x scale^3 (rel 1%; index.csv rounds to 4 digits)',
                  ~(np.abs(mi - f(f'{side}_mass')) <= 1e-2 * np.abs(mi) + 1e-6), ids)
    return C.table()


def tower_invariants(tw, asset_index=None):
    C = Checks()
    if tw.empty:
        return C.table()
    ids = tw.trial_id.values
    C.add('trial_id unique', tw.trial_id.duplicated(keep=False).values, ids)
    acc = tw.accepted.values
    # state columns on accepted rows
    st = tw[acc]
    sids = st.trial_id.values
    n_after = st.n_after.values.astype(int)
    lens = np.array([len(x) if x is not None else -1 for x in st.tower_poses])
    C.add('accepted: len(tower_poses) == 7 n_after, len(ids) == n_after', ~((lens == 7 * n_after) & (
        np.array([len(x) for x in st.tower_ids]) == n_after)), sids)
    qn, fin, last = [], [], []
    for x, pose, s in zip(st.tower_poses, st['pose'] if 'pose' in st else [None] * len(st), st.step.values):
        P = np.asarray(x, float).reshape(-1, 7)
        fin.append(np.isfinite(P).all())
        qn.append(np.abs(np.linalg.norm(P[:, 3:], axis=1) - 1).max())
        last.append(True if s == 0 or pose is None else np.abs(np.asarray(pose, float) - P[-1]).max() < 1e-9)
    C.add('accepted: tower poses finite', ~np.array(fin), sids)
    C.add('accepted: quaternions unit (1e-6)', np.array(qn) > 1e-6, sids)
    C.add('accepted: row pose == last tower pose', ~np.array(last), sids)
    # splits
    sp = st.split.values
    bad = np.array([any(split_of(a) != s for a in x) for x, s in zip(st.tower_ids, sp)])
    C.add('accepted: every object in the tower split (md5)', bad, sids)
    att = tw[(tw.step > 0) & tw.obj_id.notna()] if 'obj_id' in tw else tw.iloc[:0]
    C.add('attempt: obj_split == split', (att.obj_split.values != att.split.values), att.trial_id.values)
    # acceptance rule
    ok = acc & (tw.step.values > 0)
    a = tw[ok]
    rule = (a.rested.values & (a.n_prev_moved.values == 0) & (~a.new_floor_touch.values)
            & (a.new_load_frac.values >= MIN_LOAD) & (a.new_load_frac.values <= MAX_LOAD)
            & (a.max_pen.values <= MAX_PEN) & np.array([len(p) > 0 for p in a.parents]))
    C.add('accepted => rested, nothing moved, new object on the tower not the floor, load in [0.5,1.5], pen <= 5 mm',
          ~rule, a.trial_id.values)
    # objects above the floor objects should not rest on the floor (support_edges)
    fl = []
    for e, nb in zip(st.support_edges, st.n_bases.values):
        e = np.asarray(e, int).reshape(-1, 2) if e is not None and len(e) else np.zeros((0, 2), int)
        fl.append(bool(((e[:, 0] >= nb) & (e[:, 1] == -1)).any()))
    C.add('accepted: no stacked object (index >= n_bases) has a floor support edge', np.array(fl), sids)
    a1 = tw[acc & (tw.step.values > 0)]
    C.add('warning: accepted object within 1-2 mm of the floor (borderline)', a1.obj_min_z.values <= 0.002,
          a1.trial_id.values, note='not a violation at acceptance; it can sink onto the floor in later steps')
    # tower summary consistency
    g = st.groupby('tower_id')
    hmax = g.tower_height.max()
    nmax = g.n_after.max()
    t1 = tw.groupby('tower_id').first()
    C.add('tower_final_height == max accepted tower_height', ~np.isclose(t1.tower_final_height, hmax.reindex(t1.index)),
          t1.index.values)
    C.add('tower_n_objects == max accepted n_after', t1.tower_n_objects.values != nmax.reindex(t1.index).values,
          t1.index.values)
    return C.table()


# ================================================================================================
# contacts npz: offsets consistency + part statistics (worker task, one shard per call)

_GENERIC = {'board', 'surface', 'frame', 'bar', 'glass', 'other', 'other_leaf', 'surface_board', 'surface_base',
            'base_frame', 'door_frame', 'body_frame'}


def coarse_part(name):
    """Readable part label from a PartNet path: the deepest component that is not a generic leaf
    ('table/regular_table/tabletop/tabletop_surface/board' -> 'tabletop', 'refrigerator/body/frame' -> 'body')."""
    if not isinstance(name, str) or not name:
        return ''
    parts = name.split('/')
    for p in reversed(parts[1:]):
        if p in _GENERIC or p.endswith(('_surface', '_bar')):
            continue
        return p
    return parts[-1]


def shard_contacts_task(args):
    """Check npz offsets against the parquet and aggregate base-top contact parts for stacked rows."""
    path, kind, want_parts = args
    out = dict(file=Path(path).name, ok=True, problems=[], base_parts=Counter(), top_parts=Counter(),
               pair_parts=Counter(), tower_parts=Counter(), n_stacked=0)
    try:
        pq_path = Path(path)
        npz = pq_path.with_suffix('.npz')
        cols = ['trial_id', 'contact_offset', 'n_contacts_stored'] + (['stacked', 'base_cat', 'top_cat']
                                                                     if kind == 'pairs' else ['accepted', 'step', 'n_bases'])
        have = set(pq.read_schema(pq_path).names)
        d = pq.read_table(pq_path, columns=[c for c in cols if c in have]).to_pandas()
        if not npz.exists():
            out['ok'] = False
            out['problems'].append('npz missing')
            return out
        z = np.load(npz)
        off = z['offsets']
        tid = z['trial_id']
        ncon = len(z['a'])
        if len(off) != len(d) + 1:
            out['problems'].append(f'offsets length {len(off)} != rows + 1 = {len(d) + 1}')
        else:
            if not (off[:-1] == d.contact_offset.values).all():
                out['problems'].append('contact_offset != npz offsets')
            if not (np.diff(off) == d.n_contacts_stored.values).all():
                out['problems'].append('n_contacts_stored != diff(offsets)')
            if off[-1] != ncon or off[0] != 0 or (np.diff(off) < 0).any():
                out['problems'].append('offsets do not span the contact arrays')
        if len(tid) != len(d) or not (tid.astype(str) == d.trial_id.values.astype(str)).all():
            out['problems'].append('npz trial_id order != parquet order')
        for k in ('b', 'pos_a', 'pos_b', 'pos_world', 'normal_world', 'force', 'dist', 'piece_a', 'part_a'):
            if k in z and len(z[k]) != ncon:
                out['problems'].append(f'{k} length {len(z[k])} != {ncon}')
        a, b, force = z['a'], z['b'], z['force']
        if ncon:
            if not (a < b).all():
                out['problems'].append('contacts not in a < b order')
            nn = np.linalg.norm(z['normal_world'], axis=1)
            if np.abs(nn - 1).max() > 1e-3:
                out['problems'].append('non-unit contact normals')
            if (force < -1e-6).any():
                out['problems'].append('negative normal force')
        out['ok'] = not out['problems']
        if want_parts and ncon and len(off) == len(d) + 1:
            pa_, pb_ = z['part_name_a'], z['part_name_b']
            row_of = np.repeat(np.arange(len(d)), np.diff(off))
            if kind == 'pairs':
                sel = d.stacked.values.astype(bool)
                m = sel[row_of] & (a == 0) & (b == 1)
                out['n_stacked'] = int(sel.sum())
                for r in np.flatnonzero(sel):
                    s, e = off[r], off[r + 1]
                    mm = (a[s:e] == 0) & (b[s:e] == 1)
                    if not mm.any():
                        continue
                    fb = defaultdict(float)
                    ft = defaultdict(float)
                    for na, nb_, fo in zip(pa_[s:e][mm], pb_[s:e][mm], force[s:e][mm]):
                        fb[str(na)] += float(fo)
                        ft[str(nb_)] += float(fo)
                    kb = max(fb, key=fb.get)
                    kt = max(ft, key=ft.get)
                    out['base_parts'][(d.base_cat.values[r], kb)] += 1
                    out['top_parts'][(d.top_cat.values[r], kt)] += 1
                    out['pair_parts'][(coarse_part(kb), coarse_part(kt))] += 1
            else:
                acc_rows = np.flatnonzero(d.accepted.values.astype(bool))
                out['tower_states_checked'] = int(len(acc_rows))
                out['tower_floor_contact'] = []
                for r in acc_rows:
                    s_, e_ = off[r], off[r + 1]
                    if ((a[s_:e_] == -1) & (b[s_:e_] >= int(d.n_bases.values[r]))).any():
                        out['tower_floor_contact'].append(str(d.trial_id.values[r]))
                sel = (d.accepted.values.astype(bool) & (d.step.values > 0))
                for r in np.flatnonzero(sel):
                    s, e = off[r], off[r + 1]
                    nobj = b[s:e].max() if e > s else -1
                    mm = (b[s:e] == nobj) & (a[s:e] >= 0)
                    if not mm.any():
                        continue
                    fb = defaultdict(float)
                    for na, fo in zip(pa_[s:e][mm], force[s:e][mm]):
                        fb[str(na)] += float(fo)
                    out['tower_parts'][max(fb, key=fb.get)] += 1
    except Exception as e:
        out['ok'] = False
        out['problems'].append(f'{type(e).__name__}: {e}')
    return out


# ================================================================================================
# re-simulation audit (worker tasks)

_ARENA = [None]          # bytes of MuJoCo arena for scenes built by this worker (None = MuJoCo default)
BIG_ARENA = 64 << 20     # what gen_towers uses; gen_pairs runs with MuJoCo's default


def _install_arena_control():
    """Per-task control of the MuJoCo arena size. Installed before gen_towers can be imported in this process; it
    carries gen_towers' `_arena_patched` flag so gen_towers does not add its own (permanent) 64 MB patch."""
    from . import sim as S
    if getattr(S.Scene._make_spec, '_report_arena', False):
        return
    orig = S.Scene._make_spec

    def mk(self, *a, **k):
        spec = orig(self, *a, **k)
        if _ARENA[0] and spec.memory < _ARENA[0]:
            spec.memory = _ARENA[0]
        return spec
    mk._arena_patched = True
    mk._report_arena = True
    S.Scene._make_spec = mk


def _scene(ids, poses, scales):
    from .sim import Placement, Scene
    P = np.asarray(poses, float).reshape(-1, 7)
    return Scene([Placement(str(a), p[:3], p[3:], float(s)) for a, p, s in zip(ids, P, scales)])


def _corner_disp(scene, P0, P1):
    c0 = scene._world_corners(P0)
    c1 = scene._world_corners(P1)
    return np.array([np.linalg.norm(x - y, axis=1).max() for x, y in zip(c1, c0)])


def _rot_deg(P0, P1):
    return qangle_deg_v(P0[:, 3:], P1[:, 3:])


def _hull_minz(scene, i, P):
    from .gen_pairs import world_verts
    return float(world_verts(scene._geoms[i].asset, P[i], scene.scales[i])[:, 2].min())


def pair_state_labels(scene, base_pose0):
    """Independent re-derivation of the stacked definition on the scene's current state."""
    P = scene.poses()
    c = scene.contacts()
    L = scene.support_loads(c)
    w = scene.masses * GRAV
    Sg = L > 0.05 * w[:, None]
    tf = bool(((c.a == -1) & (c.b == 1)).any())
    top_min_z = _hull_minz(scene, 1, P)
    load = float(L[1, 0] / w[1])
    pen = float(max(0.0, -c.dist.min())) if len(c) else 0.0
    P0b = np.asarray(base_pose0, float)[None]
    bdisp = float(_corner_disp(scene, np.r_[P0b, P[1:2]], P)[0])
    brot = float(_rot_deg(P0b, P[:1])[0])
    thr = float(move_thr(scene.sizes[0]))
    top_on = bool(Sg[1, 0] and not tf and top_min_z > FLOOR_GAP and load >= MIN_LOAD)
    base_ok = bool(bdisp <= thr and brot <= ROT_MAX and not Sg[0, 1] and Sg[0, 2])
    return dict(top_floor_contact=tf, top_min_z=top_min_z, load=load, pen=pen, top_on_base=top_on, base_ok=base_ok,
                base_disp_from_start=bdisp, ok=bool(top_on and base_ok and pen <= MAX_PEN and load <= MAX_LOAD),
                n_tb=int(((c.a == 0) & (c.b == 1)).sum()))


def audit_pair_hold(task):
    """Rebuild a stacked pair from its stored FINAL poses: labels at t=0, tilt test, then hold `hold_s` seconds."""
    t0 = time.perf_counter()
    out = dict(trial_id=task['trial_id'], mode=task['mode'], kind='hold')
    try:
        P = np.stack([task['base_pose'], task['top_pose']])
        sc = _scene([task['base_id'], task['top_id']], P, [task['base_scale'], task['top_scale']])
        l0 = pair_state_labels(sc, task['base_pose0'])
        out.update({f't0_{k}': v for k, v in l0.items()})
        st0 = sc.tilt_test(n_dirs=1, max_deg=0.01, iters=0)
        tl = sc.tilt_test(n_dirs=8, max_deg=45.0, iters=task['tilt_iters'])
        out.update(static0_new=bool(st0.capped[0]), tilt_min_new=float(tl.crit_deg.min()),
                   tilt_crit_new=tl.crit_deg.round(3).tolist(), tilt_min_stored=task['tilt_min_deg'],
                   static0_stored=task['tilt_static0'])
        res = sc.settle(max_time=task['hold_s'], min_time=task['hold_s'])
        P1 = res.poses
        cd = res.corner_disp
        thr_top = float(move_thr(sc.sizes[1]))
        thr_base = float(move_thr(sc.sizes[0]))
        l1 = pair_state_labels(sc, task['base_pose0']) if not res.blew_up else dict(ok=False)
        out.update(hold_blew_up=bool(res.blew_up), hold_rested=bool(res.rested), hold_final_speed=float(res.max_speed),
                   hold_top_disp=float(cd[1]), hold_base_disp=float(cd[0]), hold_top_rot=float(res.rot_deg[1]),
                   hold_base_rot=float(res.rot_deg[0]), thr_top=thr_top, thr_base=thr_base,
                   **{f't1_{k}': v for k, v in l1.items()})
        # at rest = nothing moved beyond the generator's own 'did not move' thresholds over the hold. Ending the hold
        # above the (strict, 2-10 mm/s) rest speed without moving is reported separately as residual jitter.
        out['at_rest'] = bool(not res.blew_up and cd[1] <= thr_top and cd[0] <= thr_base and res.rot_deg.max() <= ROT_MAX)
        out['jitter_only'] = bool(out['at_rest'] and not res.rested)
        out['still_stacked'] = bool(l1.get('ok', False))
        d = out['tilt_min_new'] - task['tilt_min_deg']
        out['tilt_diff'] = float(d)
        out['tilt_ok'] = bool(abs(d) <= max(task['tilt_tol'], 0.15 * task['tilt_min_deg']))
        sc.close()
    except Exception as e:
        out['error'] = f'{type(e).__name__}: {e}'
        out['trace'] = traceback.format_exc()[-800:]
    out['wall'] = time.perf_counter() - t0
    return out


class _Replayer:
    """Runs gen_pairs.PairGen.simulate (the generator's own labelling code) outside a PairGen."""

    def __init__(self, args):
        from collections import Counter as _C
        self.args = args
        self.stats = dict(by_mode=defaultdict(lambda: [0, 0]), by_outcome=_C(), t_sim=0.0, t_tilt=0.0, t_lp=0.0,
                          t_total=0.0)

    def simulate(self, *a, **k):
        from .gen_pairs import PairGen
        return PairGen.simulate(self, *a, **k)

    def stability_labels(self, *a, **k):
        from .gen_pairs import PairGen
        return PairGen.stability_labels(self, *a, **k)


def audit_pair_replay(task):
    """Re-run a trial from its stored START poses with the generator's code; compare outcome and final state."""
    t0 = time.perf_counter()
    out = dict(trial_id=task['trial_id'], mode=task['mode'], kind=task.get('kind', 'replay'), outcome_stored=task['outcome'],
               stacked_stored=bool(task['stacked']))
    try:
        from . import sim as S
        rp = _Replayer(argparse.Namespace(**task['gen_args']))
        ab, at = S.get_asset(task['base_id']), S.get_asset(task['top_id'])
        st = dict(top_z=float(task['base_height']), tilt_min=float(task.get('base_alone_tilt_min') or 0.0))
        S.WARNINGS.clear()
        row, con, P = rp.simulate(dict(mode=task['mode']), task['base_id'], task['top_id'], ab, at,
                                  float(task['base_scale']), float(task['top_scale']),
                                  np.asarray(task['base_pose0'], float), np.asarray(task['top_pose0'], float), dict(st))
        # MuJoCo reports "Insufficient arena memory ..." once per scene; the scene then drops constraints that step
        out['arena_warning_default'] = any('arena' in w.lower() for w in S.WARNINGS)
        out.update(outcome_new=row['outcome'], stacked_new=bool(row['stacked']), same_outcome=row['outcome'] == task['outcome'])
        if P is not None and np.isfinite(task['top_pose']).all():
            Ps = np.stack([task['base_pose'], task['top_pose']])
            out['pose_diff_m'] = float(np.abs(P[:, :3] - Ps[:, :3]).max())
            out['quat_diff_deg'] = float(qangle_deg_v(P[:, 3:], Ps[:, 3:]).max())
        if row['stacked'] and task['stacked']:
            out['tilt_min_new'] = float(row['tilt_min_deg'])
            out['tilt_diff'] = float(row['tilt_min_deg'] - task['tilt_min_deg'])
        if task['outcome'] == 'blew_up' or out['arena_warning_default']:
            # is it physics, or MuJoCo's arena running out of constraint memory? re-run with gen_towers' 64 MB arena
            keep = _ARENA[0]
            _ARENA[0] = BIG_ARENA
            try:
                r2, _, _ = rp.simulate(dict(mode=task['mode']), task['base_id'], task['top_id'], ab, at,
                                       float(task['base_scale']), float(task['top_scale']),
                                       np.asarray(task['base_pose0'], float), np.asarray(task['top_pose0'], float), dict(st))
                out['outcome_big_arena'] = r2['outcome']
            finally:
                _ARENA[0] = keep
    except Exception as e:
        out['error'] = f'{type(e).__name__}: {e}'
        out['trace'] = traceback.format_exc()[-800:]
    out['wall'] = time.perf_counter() - t0
    return out


def audit_tower(task):
    """Rebuild an accepted tower state from stored poses: support graph, floor contacts, tilt test, hold."""
    t0 = time.perf_counter()
    out = dict(trial_id=task['trial_id'], tower_id=task['tower_id'], n=len(task['ids']), kind='tower')
    try:
        from . import gen_towers  # noqa: F401  (larger MuJoCo arena for big towers, as in the generator)
        ids, scales = task['ids'], task['scales']
        P = np.asarray(task['poses'], float).reshape(-1, 7)
        sc = _scene(ids, P, scales)
        n = sc.n
        c = sc.contacts()
        L = sc.support_loads(c)
        w = sc.masses * GRAV
        Sg = L > 0.05 * w[:, None]
        edges = {(i, (int(j) if j < n else -1)) for i in range(n) for j in np.flatnonzero(Sg[i])}
        e = np.asarray(task['support_edges'], int).reshape(-1, 2)
        stored = {(int(a), int(b)) for a, b in e}
        nb = int(task['n_bases'])
        floor_touch = [i for i in range(nb, n) if ((c.a == -1) & (c.b == i)).any() or _hull_minz(sc, i, P) < FLOOR_GAP]
        unsupported = [i for i in range(nb, n) if not Sg[i, :n].any()]
        load_new = float(L[n - 1, :n].sum() / w[n - 1])
        out.update(edges_equal=edges == stored, edges_missing=sorted(stored - edges), edges_extra=sorted(edges - stored),
                   floor_touch=floor_touch, unsupported=unsupported, load_new=load_new,
                   pen=float(max(0.0, -c.dist.min())) if len(c) else 0.0)
        if task.get('tilt_min_deg') is not None and np.isfinite(task['tilt_min_deg']):
            tl = sc.tilt_test(n_dirs=8, max_deg=45.0, iters=task['tilt_iters'])
            out['tilt_min_new'] = float(tl.crit_deg.min())
            out['tilt_min_stored'] = float(task['tilt_min_deg'])
            d = out['tilt_min_new'] - task['tilt_min_deg']
            out['tilt_diff'] = float(d)
            out['tilt_ok'] = bool(abs(d) <= max(task['tilt_tol'], 0.15 * task['tilt_min_deg']))
        res = sc.settle(max_time=task['hold_s'], min_time=task['hold_s'])
        thr = move_thr(sc.sizes)
        moved = [int(i) for i in np.flatnonzero((res.corner_disp > thr) | (res.rot_deg > ROT_MAX))]
        out.update(hold_blew_up=bool(res.blew_up), hold_rested=bool(res.rested), hold_moved=moved,
                   hold_max_disp=float(res.corner_disp.max()))
        out['at_rest'] = bool(not moved and not res.blew_up)
        out['jitter_only'] = bool(out['at_rest'] and not res.rested)
        out['state_ok'] = bool(not floor_touch and not unsupported and out['pen'] <= MAX_PEN
                               and MIN_LOAD <= load_new <= MAX_LOAD)
        sc.close()
    except Exception as e:
        out['error'] = f'{type(e).__name__}: {e}'
        out['trace'] = traceback.format_exc()[-800:]
    out['wall'] = time.perf_counter() - t0
    return out


# ================================================================================================
# rendering (worker tasks)

def _font(size):
    from PIL import ImageFont
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/TTF/DejaVuSans.ttf'):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


HILITE = (0.96, 0.50, 0.12, 1.0)      # the object a tile is about (new / bridging object)
SUPPORT = (0.20, 0.47, 0.82, 1.0)     # its supports
GREY = (0.80, 0.80, 0.82, 1.0)        # everything else


def _recolor(sc, colors):
    for i, rgba in (colors or {}).items():
        sc.model.geom_rgba[sc._geom_obj == int(i)] = rgba


def _focus_camera(sc, objs, azimuth=135.0, elevation=-30.0, margin=1.4):
    P = sc.poses()
    corners = sc._world_corners(P)
    cs = np.concatenate([corners[i] for i in objs])
    lo, hi = cs.min(0), cs.max(0)
    r = max(float(np.linalg.norm(hi - lo)) / 2, 0.03)
    cam = dict(lookat=((lo + hi) / 2).tolist(), distance=margin * r / np.sin(np.radians(22.5)), azimuth=azimuth,
               elevation=elevation)
    allc = np.concatenate(corners)
    return cam, 2 * r, float(np.linalg.norm(allc.max(0) - allc.min(0)))


def gallery_task(task):
    """task: name, path, title, items, cols, size -> contact sheet PNG.

    item: ids, poses, scales, caption, camera (dict), colors {obj: rgba}, focus [obj indices] (a close-up inset is
    added when they are small in the frame), check ('hold' | 'tower', task dict): re-verified before rendering and the
    verdict printed on the tile."""
    from PIL import Image, ImageDraw
    W, H = task.get('size', (420, 360))
    cols = task.get('cols', 4)
    f_cap, f_title = _font(13), _font(20)
    tiles, errs, checks = [], [], []
    caps = []
    for it in task['items']:
        cap = it['caption']
        verdict = None
        if it.get('check'):
            kind, ct = it['check']
            _ARENA[0] = None if kind == 'hold' else BIG_ARENA
            r = audit_pair_hold(ct) if kind == 'hold' else audit_tower(ct)
            _ARENA[0] = BIG_ARENA
            ok = (r.get('t0_ok') and r.get('still_stacked')) if kind == 'hold' else (r.get('state_ok') and r.get('at_rest'))
            r['gallery'] = task['name']
            r['gallery_ok'] = bool(ok)
            checks.append(r)
            verdict = bool(ok)
            cap += '\nre-check: ' + ('stacked + at rest after 4 s' if ok else 'FAILED ' + str(
                {k: r.get(k) for k in ('t0_ok', 'at_rest', 'still_stacked', 'state_ok', 'error') if k in r}))
        caps.append((cap, verdict))
    nl = max(c.count('\n') + 1 for c, _ in caps) if caps else 1
    ch = 16 * nl + 6
    for it, (cap, verdict) in zip(task['items'], caps):
        try:
            sc = _scene(it['ids'], it['poses'], it['scales'])
            _recolor(sc, it.get('colors'))
            cam = dict(it.get('camera') or dict(elevation=-20.0, azimuth=135.0))
            img = sc.render(width=W, height=H, camera=cam)
            focus = it.get('focus')
            if focus:
                fc, fd, sd = _focus_camera(sc, focus, azimuth=cam.get('azimuth', 135.0), elevation=-32.0)
                if fd < 0.35 * sd:
                    wi, hi_ = int(W * 0.42), int(H * 0.42)
                    ins = sc.render(width=wi, height=hi_, camera=fc)
                    img = img.copy()
                    img[H - hi_ - 4:H - 4, W - wi - 4:W - 4] = ins
                    img[H - hi_ - 6:H - 2, [W - wi - 6, W - 3]] = 60
                    img[[H - hi_ - 6, H - 3], W - wi - 6:W - 2] = 60
            sc.close()
        except Exception as e:
            errs.append(f'{cap[:40]}: {type(e).__name__}: {e}')
            img = np.full((H, W, 3), 235, np.uint8)
        im = Image.new('RGB', (W, H + ch), (255, 255, 255))
        im.paste(Image.fromarray(img), (0, ch))
        dr = ImageDraw.Draw(im)
        for k, ln in enumerate(cap.split('\n')):
            color = (25, 25, 25)
            if ln.startswith('re-check'):
                color = (0, 120, 40) if verdict else (200, 30, 30)
            dr.text((4, 3 + 16 * k), ln, fill=color, font=f_cap)
        dr.line([(W - 1, 0), (W - 1, H + ch)], fill=(220, 220, 220))
        tiles.append(im)
    if not tiles:
        return dict(name=task['name'], path=None, errors=errs, checks=checks)
    rows = int(np.ceil(len(tiles) / cols))
    top = 34
    th = H + ch
    sheet = Image.new('RGB', (cols * W, rows * th + top), (255, 255, 255))
    ImageDraw.Draw(sheet).text((8, 6), task['title'], fill=(25, 25, 25), font=f_title)
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % cols) * W, top + (i // cols) * th))
    Path(task['path']).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(task['path'])
    return dict(name=task['name'], path=str(task['path']), errors=errs, n=len(tiles), checks=checks)


def save_gif(frames, path, fps, colors=96):
    from PIL import Image
    ims = [Image.fromarray(f).quantize(colors=colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
           for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(round(1000 / fps)), loop=0, optimize=True)


def tower_gif_task(task):
    """One frame sequence per accepted step: the previous state plus the new object at its proposed pose, simulated
    until it rests (the drop is re-simulated from zero velocity, so it is an illustration, not a replay)."""
    from PIL import Image, ImageDraw
    try:
        from . import gen_towers  # noqa: F401
        W, H, fps = task.get('size', (360, 360)) + (task.get('fps', 12),)
        fin = task['steps'][-1]
        scf = _scene(fin['ids'], fin['poses'], fin['scales'])
        cam = scf.auto_camera(azimuth=135.0, elevation=-18.0, margin=1.25)
        camd = dict(lookat=np.array(cam.lookat).tolist(), distance=float(cam.distance), azimuth=135.0, elevation=-18.0)
        scf.close()
        frames = []
        font = _font(14)

        def stamp(fr, txt):
            im = Image.fromarray(fr)
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, W, 20], fill=(255, 255, 255))
            dr.text((4, 2), txt, fill=(25, 25, 25), font=font)
            return np.asarray(im)

        first = task['steps'][0]
        sc0 = _scene(first['prev_ids'], first['prev_poses'], first['prev_scales'])
        img = sc0.render(width=W, height=H, camera=camd)
        sc0.close()
        frames += [stamp(img, f'{task["tower_id"]}: floor objects')] * 6
        for k, s in enumerate(task['steps']):
            sc = _scene(s['prev_ids'] + [s['new_id']], list(np.asarray(s['prev_poses'], float).ravel()) + list(s['pose0']),
                        s['prev_scales'] + [s['new_scale']])
            fr = sc.record(task.get('seconds', 1.6), fps=fps, path=None, width=W, height=H, camera=camd,
                           stop_when_rested=True)
            sc.close()
            txt = f'step {k + 1}: {s["new_cat"]} ({s["mode"]})  h={s["height"]:.2f} m'
            frames += [stamp(f, txt) for f in fr[::max(1, len(fr) // 14)]]
            frames += [frames[-1]] * 3
        frames += [frames[-1]] * 12
        save_gif(np.stack(frames), task['path'], fps)
        return dict(path=str(task['path']), n_frames=len(frames))
    except Exception as e:
        return dict(path=None, error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-800:])


def run_task(t):
    _install_arena_control()
    fn = dict(hold=audit_pair_hold, replay=audit_pair_replay, blowup=audit_pair_replay, arena=audit_pair_replay,
              tower=audit_tower, gallery=gallery_task,
              gif=tower_gif_task, contacts=shard_contacts_task)[t[0]]
    # same arena as the generator that wrote the row: pairs run with MuJoCo's default, towers with 64 MB
    _ARENA[0] = BIG_ARENA if t[0] in ('tower', 'gif', 'gallery') else None
    return t[0], fn(t[1])


# ================================================================================================
# selection of audit samples

def _f(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else x


def pair_task(df, A, i, gen_args, hold_s, tilt_tol):
    r = df.iloc[i]
    return dict(trial_id=r.trial_id, mode=r['mode'], outcome=r.outcome, stacked=bool(r.stacked), base_id=r.base_id,
                top_id=r.top_id, base_scale=float(r.base_scale), top_scale=float(r.top_scale),
                base_pose=A['base_pose'][i], top_pose=A['top_pose'][i], base_pose0=A['base_pose0'][i],
                top_pose0=A['top_pose0'][i], tilt_min_deg=float(r.tilt_min_deg) if r.stacked else np.nan,
                tilt_static0=bool(r.tilt_static0) if r.stacked else None, base_height=float(r.base_height),
                base_alone_tilt_min=_f(float(r.base_alone_tilt_min)) if r.stacked else None,
                gen_args=gen_args, tilt_iters=gen_args['tilt_iters'], hold_s=hold_s, tilt_tol=tilt_tol)


def stratified(rng, groups, k):
    """Pick k row indices spread evenly over groups (dict name -> index array), topping up from the rest."""
    names = [g for g in groups if len(groups[g])]
    if not names:
        return np.zeros(0, int)
    per = int(np.ceil(k / len(names)))
    pick = []
    for g in names:
        idx = groups[g]
        pick += list(rng.choice(idx, size=min(per, len(idx)), replace=False))
    rest = np.setdiff1d(np.concatenate([groups[g] for g in names]), pick)
    if len(pick) < k and len(rest):
        pick += list(rng.choice(rest, size=min(k - len(pick), len(rest)), replace=False))
    return np.array(pick[:max(k, 0)] if len(pick) > k else pick, int)


def gen_run_args(d, kind):
    fs = sorted(Path(d).glob(f'run_{kind}_*.json'))
    a = dict(max_time=4.0, n_dirs=8, tilt_iters=4, no_lp=False)
    if fs:
        try:
            j = json.loads(fs[-1].read_text())
            a.update({k: j[k] for k in a if k in j})
        except Exception:
            pass
    return a


# ================================================================================================
# statistics

def rate_table(df, by, min_n=0):
    g = df.groupby(by, observed=True).stacked.agg(['size', 'sum'])
    g.columns = ['n', 'stacked']
    g['rate'] = g.stacked / g.n
    ci = [wilson(k, n) for k, n in zip(g.stacked, g.n)]
    g['ci_lo'] = [c[0] for c in ci]
    g['ci_hi'] = [c[1] for c in ci]
    return g[g.n >= min_n]


def importance_weights(df):
    """SPEC: w = (p_u / base_p_asset) (p_u / top_p_asset) / top_compat_wnorm  (reweights to asset-uniform pairs)."""
    pu = df.base_p_uniform.values.astype(float)
    w = (pu / df.base_p_asset.values.astype(float)) * (pu / df.top_p_asset.values.astype(float))
    w = w / df.top_compat_wnorm.fillna(1.0).values.astype(float)
    return w


def weighted_rate(y, w):
    ok = np.isfinite(w) & (w > 0)
    y, w = np.asarray(y, float)[ok], w[ok]
    if not len(w):
        return dict(rate=np.nan, ess=0, n=0)
    r = float((w * y).sum() / w.sum())
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    se = float(np.sqrt(r * (1 - r) / max(ess, 1)))
    return dict(rate=r, ess=ess, n=int(len(w)), se=se)


def compute_stats(df, A, tw, contact_parts):
    S = {}
    n = len(df)
    s = df.stacked.values
    S['totals'] = dict(
        pair_rows=n, pair_stacked=int(s.sum()), pair_shards=int(df._file.nunique()) if n else 0,
        unique_assets=int(pd.unique(np.r_[df.base_id.values, df.top_id.values]).size),
        unique_base_assets=int(df.base_id.nunique()), unique_top_assets=int(df.top_id.nunique()),
        categories=int(pd.unique(np.r_[df.base_cat.values, df.top_cat.values]).size),
        unique_category_pairs_stacked=int(df[s].groupby(['base_cat', 'top_cat']).ngroups) if s.any() else 0,
        by_split={k: int(v) for k, v in df.split.value_counts().items()},
        by_outcome={k: int(v) for k, v in df.outcome.value_counts().items()},
        blowup_reasons={k: int(v) for k, v in df.blowup_reason.fillna('').str.split(' [(]').str[0][
            df.outcome == 'blew_up'].value_counts().items()} if 'blowup_reason' in df else {},
        tower_rows=int(len(tw)), towers=int(tw.tower_id.nunique()) if len(tw) else 0,
        tower_placements_accepted=int((tw.accepted & (tw.step > 0)).sum()) if len(tw) else 0)
    S['by_mode'] = rate_table(df, 'mode')
    S['by_mode_req'] = rate_table(df[df['mode'] != 'perturb'], ['mode_req', 'mode'])
    S['by_scheme'] = rate_table(df[df['mode'] != 'perturb'], 'scheme')
    S['by_scheme_mode'] = rate_table(df, ['scheme', 'mode'])
    # bias-corrected
    np_ = df[df['mode'] != 'perturb']
    w = importance_weights(np_)
    bc = {}
    for m in ('guided', 'random', 'nest'):
        mm = (np_['mode'] == m).values
        u = mm & (np_.scheme == 'uniform').values
        bc[m] = dict(raw=float(np_.stacked.values[mm].mean()) if mm.any() else np.nan,
                     reweighted=weighted_rate(np_.stacked.values[mm], w[mm]),
                     uniform_scheme=dict(rate=float(np_.stacked.values[u].mean()) if u.any() else np.nan, n=int(u.sum())))
    u = (np_.scheme == 'uniform').values
    bc['all_modes_as_sampled'] = dict(raw=float(np_.stacked.mean()) if len(np_) else np.nan,
                                      reweighted=weighted_rate(np_.stacked.values, w),
                                      uniform_scheme=dict(rate=float(np_.stacked.values[u].mean()) if u.any() else np.nan,
                                                          n=int(u.sum())))
    S['bias_corrected'] = bc
    # category matrices
    g = df[df['mode'] == 'guided']
    gu = g[g.scheme == 'uniform']
    S['cat_matrix_guided'] = g.groupby(['base_cat', 'top_cat']).stacked.agg(['size', 'mean'])
    S['cat_matrix_uniform'] = gu.groupby(['base_cat', 'top_cat']).stacked.agg(['size', 'mean'])
    S['base_cats_guided'] = rate_table(g, 'base_cat').sort_values('rate', ascending=False)
    S['top_cats_guided'] = rate_table(g, 'top_cat').sort_values('rate', ascending=False)
    S['base_cats_uniform'] = rate_table(gu, 'base_cat')
    S['top_cats_uniform'] = rate_table(gu, 'top_cat')
    # tilt
    st = df[s & (df['mode'] != 'perturb')]
    t = st.tilt_min_deg.values.astype(float)
    S['tilt'] = dict(n=int(len(t)), quantiles={q: float(np.nanquantile(t, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
                     if len(t) else {}, frac_gt={x: float(np.mean(t > x)) for x in (1, 2, 3, 5, 10, 20)} if len(t) else {},
                     frac_static0_false=float(np.mean(~st.tilt_static0.astype(bool))) if len(t) else np.nan,
                     frac_lt_1=float(np.mean(t < 1)) if len(t) else np.nan)
    S['tilt_by_mode'] = df[s].groupby('mode').tilt_min_deg.describe(percentiles=[.25, .5, .75])
    z = st.top_min_z.values.astype(float)
    g_ = st.height_gain.values.astype(float)
    S['clearance'] = dict(n=int(len(z)), top_min_z_median=float(np.median(z)) if len(z) else np.nan,
                          lt_5mm=float(np.mean(z < 0.005)) if len(z) else np.nan,
                          lt_1cm=float(np.mean(z < 0.01)) if len(z) else np.nan,
                          lt_2cm=float(np.mean(z < 0.02)) if len(z) else np.nan,
                          gain_le_0=float(np.mean(g_ <= 0)) if len(z) else np.nan,
                          gain_median=float(np.median(g_)) if len(z) else np.nan,
                          below_rim_gt_2cm=float(np.mean(st.top_below_rim.values > 0.02)) if len(z) else np.nan)
    tb = st.groupby('base_cat').tilt_min_deg
    S['tilt_by_base'] = pd.DataFrame(dict(n=tb.size(), median=tb.median(), p25=tb.quantile(.25), p75=tb.quantile(.75),
                                          gt5=tb.apply(lambda v: float((v > 5).mean())),
                                          gt10=tb.apply(lambda v: float((v > 10).mean())))).sort_values('median')
    # slide vs topple
    S['tilt_min_mode'] = {k: int(v) for k, v in st.tilt_min_mode.value_counts().items()}
    S['tilt_min_first_obj'] = {('base' if k == 0 else 'top' if k == 1 else str(k)): int(v)
                               for k, v in st.tilt_min_first_obj.value_counts().items()}
    md = A['tilt_mode'][s & (df['mode'] != 'perturb').values].ravel()
    S['tilt_dir_mode'] = {k: int(v) for k, v in Counter(md.tolist()).items()}
    tm = st.groupby('base_cat').tilt_min_mode.value_counts().unstack(fill_value=0)
    S['tilt_mode_by_base'] = tm
    # analytic agreement
    ag = {}
    for name, col in (('analytic', 'analytic_min_deg'), ('lp', 'lp_min_deg')):
        x = st.tilt_min_deg.values.astype(float)
        y = st[col].values.astype(float)
        ok = np.isfinite(x) & np.isfinite(y)
        okc = ok & st.tilt_static0.values.astype(bool)
        d = {}
        for tag, m in (('all', ok), ('static0', okc)):
            if m.sum() > 2:
                d[tag] = dict(n=int(m.sum()), pearson=float(np.corrcoef(x[m], y[m])[0, 1]),
                              spearman=float(pd.Series(x[m]).corr(pd.Series(y[m]), method='spearman')),
                              bias=float(np.mean(y[m] - x[m])), mae=float(np.mean(np.abs(y[m] - x[m]))),
                              frac_within_5=float(np.mean(np.abs(y[m] - x[m]) <= 5)),
                              frac_analytic_gt_sim_by_10=float(np.mean(y[m] - x[m] > 10)))
        d['n_missing'] = int((~np.isfinite(y)).sum())
        X = A['tilt_crit_deg'][s & (df['mode'] != 'perturb').values].ravel()
        Y = A[f'{name}_crit_deg'][s & (df['mode'] != 'perturb').values].ravel()
        m = np.isfinite(X) & np.isfinite(Y)
        if m.sum() > 2:
            d['per_direction'] = dict(n=int(m.sum()), pearson=float(np.corrcoef(X[m], Y[m])[0, 1]),
                                      bias=float(np.mean(Y[m] - X[m])))
        ag[name] = d
    S['analytic'] = ag
    # perturb
    p = df[df['mode'] == 'perturb'].copy()
    if len(p):
        bins = np.arange(0.02, 0.1501, 0.01)
        p['dbin'] = pd.cut(p.perturb_dxy, bins, include_lowest=True)
        p['yawed'] = p.perturb_dyaw_deg.abs() > 1e-9
        S['perturb_by_d'] = rate_table(p, 'dbin')
        S['perturb_by_d_yaw'] = rate_table(p, ['yawed', 'dbin'])
        p['parent_margin'] = pd.cut(p.parent_tilt_min_deg, [0, 3, 10, 46], include_lowest=True)
        S['perturb_by_margin'] = rate_table(p, 'parent_margin')
        S['perturb_outcomes'] = {k: int(v) for k, v in p.outcome.value_counts().items()}
    # contact parts
    S['contact_parts'] = contact_parts
    # towers
    if len(tw):
        S['towers'] = tower_stats(tw)
    return S


def tower_stats(tw):
    T = {}
    t1 = tw.groupby('tower_id').first()
    T['n_towers'] = int(len(t1))
    T['objects_per_tower'] = {int(k): int(v) for k, v in t1.tower_n_objects.value_counts().sort_index().items()}
    gain = t1.tower_final_height - t1.tower_base_height
    T['height'] = {q: float(t1.tower_final_height.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0)}
    T['gain'] = {q: float(gain.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0)}
    T['n_bases'] = {int(k): int(v) for k, v in t1.n_bases.value_counts().sort_index().items()}
    att = tw[tw.step > 0]
    am = att.groupby('mode').accepted.agg(['size', 'sum'])
    am['rate'] = am['sum'] / am['size']
    T['acceptance_by_mode'] = am
    T['outcomes'] = {k: int(v) for k, v in att.outcome.value_counts().items()}
    ab = att[att['mode'] == 'bridge']
    acc_b = ab[ab.accepted]
    T['bridges'] = dict(attempts=int(len(ab)), accepted=int(len(acc_b)),
                        accepted_supported_by_both=int(acc_b.bridge_both.sum()) if len(acc_b) else 0,
                        towers_with_bridge=int((t1.tower_n_bridges > 0).sum()))
    st = tw[tw.accepted]
    T['tilt_vs_n'] = st.groupby('n_after').tilt_min_deg.agg(['size', 'median', lambda v: float((v >= 3).mean())])
    T['tilt_vs_n'].columns = ['n', 'median_tilt_min', 'frac_ge_3']
    ok = np.isfinite(st.tilt_min_deg.values.astype(float))
    T['corr_height_tilt'] = float(np.corrcoef(st.tower_height[ok], st.tilt_min_deg[ok])[0, 1]) if ok.sum() > 2 else np.nan
    good = st[(st.tilt_min_deg >= 3) & (st.step > 0)].copy()
    good['gain'] = good.tower_height - good.tower_base_height
    cols = ['tower_id', 'trial_id', 'step', 'n_after', 'tower_height', 'gain', 'tilt_min_deg', 'tower_cats']
    best = good.sort_values('tower_height', ascending=False).groupby('tower_id').head(1).head(12)
    T['tallest_margin3'] = best[cols].copy()
    best = good.sort_values('gain', ascending=False).groupby('tower_id').head(1).head(12)
    T['highest_gain_margin3'] = best[cols].copy()
    T['n_states_margin3'] = int(len(good))
    T['tilt_static0_false_frac'] = float((~st.tilt_static0).mean()) if 'tilt_static0' in st else np.nan
    return T


# ================================================================================================
# figures

COL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#e3e3e3'
SEQ = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']


def _mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#999999', 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                         'axes.titlesize': 11, 'axes.titleweight': 'bold', 'figure.dpi': 110, 'savefig.dpi': 110,
                         'savefig.bbox': 'tight', 'legend.frameon': False, 'axes.prop_cycle':
                         matplotlib.cycler(color=COL)})
    return plt


def fig_cat_matrix(S, path, min_n=20):
    plt = _mpl()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('seq', SEQ)
    cmap.set_bad('#f2f2f2')
    mats = [('guided proposals, all sampling schemes', S['cat_matrix_guided']),
            ('guided proposals, uniform scheme only (unbiased over assets)', S['cat_matrix_uniform'])]
    cats = sorted(set(S['cat_matrix_guided'].index.get_level_values(0)) | set(S['cat_matrix_guided'].index.get_level_values(1)))
    k = len(cats)
    fig, axes = plt.subplots(1, 2, figsize=(2 * (0.42 * k + 2.2), 0.42 * k + 2.6), layout='constrained')
    for ax, (title, M) in zip(axes, mats):
        R = np.full((k, k), np.nan)
        N = np.zeros((k, k), int)
        for (b, t), r in M.iterrows():
            if b in cats and t in cats:
                i, j = cats.index(b), cats.index(t)
                N[i, j] = int(r['size'])
                R[i, j] = r['mean'] if r['size'] >= min_n else np.nan
        im = ax.imshow(np.ma.masked_invalid(R), cmap=cmap, vmin=0, vmax=1, aspect='equal')
        for i in range(k):
            for j in range(k):
                if N[i, j] == 0:
                    continue
                txt = f'{100 * R[i, j]:.0f}' if np.isfinite(R[i, j]) else ''
                c = 'white' if np.isfinite(R[i, j]) and R[i, j] > 0.55 else INK
                ax.text(j, i - 0.12, txt, ha='center', va='center', fontsize=6.5, color=c)
                ax.text(j, i + 0.27, f'{N[i, j]}', ha='center', va='center', fontsize=4.6,
                        color=c if np.isfinite(R[i, j]) else INK2)
        ax.set_xticks(range(k))
        ax.set_xticklabels(cats, rotation=70, ha='right', fontsize=7.5)
        ax.set_yticks(range(k))
        ax.set_yticklabels(cats, fontsize=7.5)
        ax.set_xlabel('top object category')
        ax.set_ylabel('base object category')
        ax.set_title(title, fontsize=10)
        ax.grid(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label('stacked rate')
    fig.suptitle(f'Stacked rate by base x top category (large number = %, small = trials; grey = fewer than {min_n} trials)',
                 fontsize=11, fontweight='bold')
    fig.savefig(path)
    plt.close(fig)


def fig_tilt(df, S, path):
    plt = _mpl()
    st = df[df.stacked & (df['mode'] != 'perturb')]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw=dict(width_ratios=[1, 1.3], wspace=0.45))
    ax = axes[0]
    bins = np.arange(0, 32, 1.0)
    for m, c in zip(('guided', 'random', 'nest'), COL):
        v = st[st['mode'] == m].tilt_min_deg
        if len(v):
            ax.hist(v, bins=bins, histtype='step', lw=2, color=c, density=True, label=f'{m} (n={len(v)})')
    for x in (5, 10, 20):
        ax.axvline(x, color=INK2, lw=0.8, ls=':')
    fr = S['tilt']['frac_gt']
    ax.set_title('Minimum critical tilt over 8 directions (stacked pairs)')
    ax.set_xlabel('min tilt angle (deg); friction 0.6 -> sliding by ~31 deg')
    ax.set_ylabel('density')
    ax.legend(loc='upper right')
    if fr:
        ax.text(0.98, 0.62, f'> 5 deg: {100 * fr[5]:.0f}%\n> 10 deg: {100 * fr[10]:.0f}%\n> 20 deg: {100 * fr[20]:.0f}%',
                transform=ax.transAxes, ha='right', va='top', color=INK)
    ax = axes[1]
    tb = S['tilt_by_base']
    tb = tb[tb.n >= 30]
    cats = list(tb.index)
    data = [st[st.base_cat == c].tilt_min_deg.values for c in cats]
    if data:
        bp = ax.boxplot(data, orientation='horizontal', tick_labels=[f'{c} ({len(d)})' for c, d in zip(cats, data)], showfliers=False,
                        widths=0.6, patch_artist=True, medianprops=dict(color=INK, lw=1.5))
        for b in bp['boxes']:
            b.set(facecolor='#b6d5f8', edgecolor='#2370cd', lw=1)
    ax.set_title('Min tilt by base category (stacked, non-perturb; boxes = quartiles)')
    ax.set_xlabel('min tilt angle (deg)')
    ax.tick_params(axis='y', labelsize=8)
    fig.savefig(path)
    plt.close(fig)


def local_azimuth(A, df):
    """World tilt azimuths (k*45 deg) expressed in the base's canonical frame (upright bases only)."""
    q = A['base_pose'][:, 3:]
    R = qmat_v(np.nan_to_num(q, nan=0.0) + np.array([1e-12, 0, 0, 0]))
    yaw = np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    return (np.arange(8)[None] * 45.0 - yaw[:, None]) % 360


def fig_polar(df, A, path, cats=None):
    plt = _mpl()
    m = (df.stacked & (df['mode'] != 'perturb') & df.base_is_upright).values
    if not m.any():
        return None
    az = local_azimuth(A, df)[m]
    cr = A['tilt_crit_deg'][m]
    bc = df.base_cat.values[m]
    cnt = Counter(bc)
    cats = cats or [c for c, _ in cnt.most_common(6)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.2), subplot_kw=dict(projection='polar'))
    out = {}
    for ax, c in zip(axes.ravel(), cats):
        sel = bc == c
        sec = (np.round(az[sel] / 45.0).astype(int) % 8).ravel()
        v = cr[sel].ravel()
        mean = np.array([np.nanmean(v[sec == k]) if (sec == k).any() else np.nan for k in range(8)])
        th = np.radians(np.arange(9) * 45.0)
        ax.plot(th, np.r_[mean, mean[:1]], color=COL[0], lw=2)
        ax.fill(th, np.r_[mean, mean[:1]], color=COL[0], alpha=0.15)
        ax.set_title(f'{c} (n={int(sel.sum())})', pad=12)
        ax.set_rlim(0, 30)
        ax.set_rticks([10, 20, 30])
        ax.set_xticks(np.radians(np.arange(8) * 45))
        ax.set_xticklabels(['+x', '', '+y', '', '-x', '', '-y', ''])
        ax.tick_params(labelsize=8)
        out[c] = mean.round(2).tolist()
    for ax in axes.ravel()[len(cats):]:
        ax.set_visible(False)
    fig.suptitle('Mean critical tilt (deg) by push direction in the base object\'s own frame (upright bases, '
                 'stacked pairs)', fontsize=11, fontweight='bold')
    fig.savefig(path)
    plt.close(fig)
    return out


def fig_analytic(df, S, path):
    plt = _mpl()
    st = df[df.stacked & (df['mode'] != 'perturb')]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, (name, col) in zip(axes, (('geometry estimate', 'analytic_min_deg'), ('rigid-block LP', 'lp_min_deg'))):
        x = st.tilt_min_deg.values.astype(float)
        y = st[col].values.astype(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3:
            continue
        hb = ax.hexbin(x[ok], y[ok], gridsize=45, extent=(0, 46, 0, 46), bins='log', cmap='Blues', mincnt=1, lw=0)
        ax.plot([0, 45], [0, 45], color=COL[1], lw=1.2, ls='--', label='y = x')
        a = S['analytic']['lp' if col == 'lp_min_deg' else 'analytic'].get('all', {})
        ax.set_title(f'{name} vs simulation (n={a.get("n", 0)})')
        ax.text(0.03, 0.97, f'Pearson r = {a.get("pearson", np.nan):.2f}\nbias (est - sim) = {a.get("bias", np.nan):+.1f} deg'
                f'\nMAE = {a.get("mae", np.nan):.1f} deg', transform=ax.transAxes, va='top', fontsize=9,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.8))
        ax.set_xlabel('simulated min tilt (deg)')
        ax.set_ylabel(f'{name} min tilt (deg)')
        ax.set_xlim(0, 46)
        ax.set_ylim(0, 46)
        ax.legend(loc='lower right')
        fig.colorbar(hb, ax=ax, label='pairs (log)')
    fig.savefig(path)
    plt.close(fig)


def fig_perturb(S, path):
    plt = _mpl()
    if 'perturb_by_d_yaw' not in S:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    T = S['perturb_by_d_yaw']
    for (yawed, c, lab) in ((False, COL[0], 'shift only'), (True, COL[1], 'shift + yaw up to 45 deg')):
        if yawed not in T.index.get_level_values(0):
            continue
        t = T.loc[yawed]
        x = np.array([iv.mid for iv in t.index]) * 100
        ax.plot(x, t.rate, '-o', color=c, lw=2, ms=5, label=lab)
        ax.fill_between(x, t.ci_lo, t.ci_hi, color=c, alpha=0.15, lw=0)
    ax.set_xlabel('horizontal shift of the top from a stacked rest pose (cm)')
    ax.set_ylabel('still stacked after re-settling')
    ax.set_ylim(0, 1)
    ax.set_title('Perturbation children: success falls off with shift distance (bands = 95% CI)')
    ax.legend()
    fig.savefig(path)
    plt.close(fig)


def fig_towers(tw, S, path_hist, path_scatter):
    plt = _mpl()
    t1 = tw.groupby('tower_id').first()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    ax.hist(t1.tower_final_height, bins=30, color=COL[0], edgecolor='white', lw=0.5)
    ax.set_xlabel('final tower height (m)')
    ax.set_ylabel('towers')
    ax.set_title(f'Tower height (n={len(t1)})')
    ax = axes[1]
    ax.hist(t1.tower_final_height - t1.tower_base_height, bins=30, color=COL[2], edgecolor='white', lw=0.5)
    ax.set_xlabel('height gain above the floor objects (m)')
    ax.set_title('Height gained by stacking')
    ax = axes[2]
    vc = t1.tower_n_objects.value_counts().sort_index()
    ax.bar(vc.index, vc.values, color=COL[0], width=0.7)
    ax.set_xlabel('objects in the final tower (incl. floor objects)')
    ax.set_title('Objects per tower (cap 12)')
    fig.savefig(path_hist)
    plt.close(fig)
    st = tw[tw.accepted & (tw.step > 0)]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    sc = ax.scatter(st.tower_height, st.tilt_min_deg, c=st.n_after, cmap='viridis', s=9, alpha=0.6, lw=0)
    ax.axhline(3, color=COL[1], lw=1, ls='--')
    ax.text(ax.get_xlim()[1] if False else st.tower_height.max(), 3.4, '3 deg margin', ha='right', color=COL[1], fontsize=9)
    ax.set_xlabel('tower height after the step (m)')
    ax.set_ylabel('min critical tilt of the whole tower (deg)')
    ax.set_title('Tower states: height vs stability')
    fig.colorbar(sc, ax=ax, label='objects in tower')
    fig.savefig(path_scatter)
    plt.close(fig)


# ================================================================================================
# galleries: selection

CONTAINERS = ('Bowl', 'Mug', 'TrashCan', 'Vase', 'StorageFurniture', 'Dishwasher', 'Microwave', 'Refrigerator', 'Bag',
              'Bottle')


def _pair_item(df, A, i, cap, camera=None, check=None, colors=None, focus=(1,)):
    r = df.iloc[i]
    return dict(ids=[r.base_id, r.top_id], poses=np.r_[A['base_pose'][i], A['top_pose'][i]].tolist(),
                scales=[float(r.base_scale), float(r.top_scale)], caption=cap, camera=camera,
                focus=list(focus) if focus else None, colors=colors, check=('hold', check) if check else None)


def tower_task(r, gt_args, hold_s, tilt_tol):
    return dict(trial_id=r.trial_id, tower_id=r.tower_id, ids=list(r.tower_ids), scales=list(r.tower_scales),
                poses=list(np.asarray(r.tower_poses, float)), support_edges=list(r.support_edges), n_bases=int(r.n_bases),
                tilt_min_deg=float(r.tilt_min_deg) if pd.notna(r.tilt_min_deg) else None,
                tilt_iters=gt_args['tilt_iters'], hold_s=hold_s, tilt_tol=tilt_tol)


def _tower_item(r, cap, camera=None, colors=None, focus=None, check=None):
    return dict(ids=list(r.tower_ids), poses=list(np.asarray(r.tower_poses, float)), scales=list(r.tower_scales),
                caption=cap, camera=camera, colors=colors, focus=focus, check=('tower', check) if check else None)


def select_galleries(df, A, tw, S, out, rng, gp_args=None, gt_args=None, hold_s=4.0, tilt_tol=3.0):
    tasks = []
    gp_args = gp_args or dict(max_time=4.0, n_dirs=8, tilt_iters=4, no_lp=False)
    gt_args = gt_args or dict(tilt_iters=4)
    s = df.stacked.values & (df['mode'] != 'perturb').values & df.tilt_static0.values.astype(bool)

    def item(i, cap, camera=None, **kw):
        j = df.index.get_loc(i)
        if 'colors' not in kw and df.top_below_rim.iloc[j] > 0.02:      # top sits inside the base: see through it
            kw['colors'] = {0: (0.90, 0.38, 0.28, 0.35)}
        return _pair_item(df, A, j, cap, camera, check=pair_task(df, A, j, gp_args, hold_s, tilt_tol), **kw)

    def cap_pair(r, extra=''):
        return (f'{r.top_cat} on {r.base_cat}  [{r["mode"]}]  {r.trial_id}\n'
                f'min tilt {r.tilt_min_deg:.1f} deg ({r.tilt_min_mode}), top {100 * r.top_min_z:.1f} cm above floor{extra}')
    # robust cross-category: best per category pair
    cand = df[s & (df.base_cat != df.top_cat).values].sort_values('tilt_min_deg', ascending=False)
    cand = cand.groupby(['base_cat', 'top_cat']).head(1).groupby('base_cat').head(2).head(16)
    tasks.append(dict(name='robust', title='Most robust cross-category pairs (highest min tilt, one per category pair; '
                      'inset = close-up; translucent base = top below its rim)',
                      items=[item(i, cap_pair(r)) for i, r in cand.iterrows()]))
    # nested: a top that ends inside a container-like base (cavity patch, below the rim)
    nest = df[df.stacked.values & (df['mode'] == 'nest').values & (df.top_below_rim > 0.02).values
              & df.base_cat.isin(CONTAINERS).values & df.patch_is_cavity.values]
    if len(nest):
        nest = nest.sample(frac=1, random_state=1).groupby(['base_cat', 'top_cat']).head(1)
        nest = nest.groupby('base_cat').head(3).head(16)
    tasks.append(dict(name='nested', title='Nested pairs: top rests inside a container (mode nest, cavity patch, top below '
                      'the base rim; container drawn translucent)',
                      items=[item(i, cap_pair(r, f'\n{100 * r.top_below_rim:.0f} cm below the rim'),
                                  camera=dict(elevation=-50.0, azimuth=135.0), colors={0: (0.90, 0.38, 0.28, 0.35)},
                                  focus=None) for i, r in nest.iterrows()]))
    # weird but stable: rarest stacked category pairs with min tilt >= 5
    st = df[s]
    cnt = st.groupby(['base_cat', 'top_cat']).size()
    tot = df.groupby(['base_cat', 'top_cat']).size()
    good = st[st.tilt_min_deg >= 5].copy()
    good['pair_count'] = [cnt.get((b, t), 0) for b, t in zip(good.base_cat, good.top_cat)]
    good['pair_trials'] = [tot.get((b, t), 0) for b, t in zip(good.base_cat, good.top_cat)]
    weird = good.sort_values(['pair_count', 'tilt_min_deg'], ascending=[True, False]).groupby(['base_cat', 'top_cat']).head(1).head(16)
    tasks.append(dict(name='weird', title='Weird but stable: rarest stacked category combinations, min tilt >= 5 deg (translucent base = top below its rim)',
                      items=[item(i, cap_pair(r, f'\n{r.pair_count} stacked of {r.pair_trials} trials of this combination'))
                             for i, r in weird.iterrows()]))
    # precarious
    pre = df[df.stacked.values & (df['mode'] != 'perturb').values & (df.tilt_min_deg < 1).values]
    if len(pre):
        pre = pre.sample(n=min(16, len(pre)), random_state=2)
    tasks.append(dict(name='precarious', title='Precarious: labelled stacked with minimum tilt < 1 deg (translucent base = top below its rim)',
                      items=[item(i, cap_pair(r, f'\ntilt_static0={bool(r.tilt_static0)}')) for i, r in pre.iterrows()]))
    # towers
    if len(tw):
        T = S['towers']['highest_gain_margin3']
        rows = tw.set_index('trial_id').loc[T.trial_id].reset_index()
        items = []
        for _, r in rows.iterrows():
            items.append(_tower_item(r, f'{r.tower_id} step {r.step}: {int(r.n_after)} objects ({int(r.n_bases)} on the floor)\n'
                                        f'height {r.tower_height:.2f} m, gain {r.tower_height - r.tower_base_height:.2f} m, '
                                        f'min tilt {r.tilt_min_deg:.1f} deg', camera=dict(elevation=-12.0, azimuth=135.0),
                                     check=tower_task(r, gt_args, hold_s, tilt_tol)))
        tasks.append(dict(name='towers_tallest', title='Tallest towers (by height gained above the floor objects) that keep '
                          'a min tilt margin >= 3 deg', items=items, cols=4, size=(420, 460)))
        br = tw[tw.accepted & tw.bridge & (tw['mode'] == 'bridge') & tw.bridge_both]
        br = br.sample(n=min(12, len(br)), random_state=3) if len(br) else br
        items = []
        for _, r in br.iterrows():
            n = int(r.n_after)
            a, b = int(r.bridge_a), int(r.bridge_b)
            colors = {i: GREY for i in range(n)}
            colors.update({a: SUPPORT, b: SUPPORT, n - 1: HILITE})
            pa_, pb_ = (str(r.patch_part) + '|').split('|')[:2]
            items.append(_tower_item(r, f'{r.obj_cat} (orange) across {r.tower_cats[a]} + {r.tower_cats[b]} (blue)\n'
                                        f'{r.trial_id}  span {100 * r.bridge_span:.0f} cm, min tilt {r.tilt_min_deg:.1f} deg\n'
                                        f'on {pa_.split("/")[-1][:22]} | {pb_.split("/")[-1][:22]}',
                                     camera=dict(elevation=-22.0, azimuth=135.0), colors=colors, focus=[a, b, n - 1],
                                     check=tower_task(r, gt_args, hold_s, tilt_tol)))
        tasks.append(dict(name='bridges', title='Accepted bridging placements supported by both targets (orange = bridging '
                          'object, blue = its two supports)', items=items, cols=4, size=(420, 380)))
    for t in tasks:
        t['path'] = str(out / f'gallery_{t["name"]}.png')
        t.setdefault('cols', 4)
        t.setdefault('size', (420, 360))
    return tasks


def select_gifs(tw, out, k=3):
    if tw.empty:
        return []
    t1 = tw.groupby('tower_id').first()
    acc = tw[tw.accepted].sort_values(['tower_id', 'n_after'])
    # towers that grew the most above their floor objects, built in >= 4 accepted steps; prefer one with a bridge
    cand = t1[(t1.tower_n_objects - t1.n_bases >= 4)].copy()
    cand['gain'] = cand.tower_final_height - cand.tower_base_height
    cand = cand.sort_values('gain', ascending=False)
    picks = list(cand.index[:k])
    withb = cand[cand.tower_n_bridges > 0]
    if len(withb) and not (cand.loc[picks].tower_n_bridges > 0).any():
        picks = picks[:k - 1] + [withb.index[0]]
    tasks = []
    for tid in picks:
        a = acc[acc.tower_id == tid]
        steps = []
        prev = a.iloc[0]
        for _, r in a.iloc[1:].iterrows():
            n0 = int(prev.n_after)
            steps.append(dict(prev_ids=list(prev.tower_ids), prev_poses=list(np.asarray(prev.tower_poses, float)),
                              prev_scales=list(prev.tower_scales), new_id=r.obj_id, new_scale=float(r.obj_scale),
                              new_cat=r.obj_cat, pose0=list(np.asarray(r.pose0, float)), mode=r['mode'],
                              height=float(r.tower_height), ids=list(r.tower_ids),
                              poses=list(np.asarray(r.tower_poses, float)), scales=list(r.tower_scales)))
            assert n0 + 1 == int(r.n_after)
            prev = r
        if steps:
            tasks.append(dict(tower_id=tid, steps=steps, path=str(out / f'tower_build_{tid}.gif')))
    return tasks


# ================================================================================================
# markdown

def md_table(df, floatfmt='{:.3f}', index=True):
    if df is None or len(df) == 0:
        return '_(no data)_\n'
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in d.itertuples(index=False, name=None):        # itertuples keeps each column's dtype (iterrows upcasts)
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append('' if not np.isfinite(v) else floatfmt.format(v))
            elif isinstance(v, (list, np.ndarray)):
                cells.append(', '.join(map(str, v)))
            else:
                cells.append(str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def pct(x):
    return 'n/a' if x is None or not np.isfinite(x) else f'{100 * x:.1f}%'


def to_jsonable(o):
    if isinstance(o, pd.DataFrame):
        d = o.reset_index()
        d.columns = [str(c) for c in d.columns]
        return [{k: to_jsonable(v) for k, v in r.items()} for r in d.to_dict('records')]
    if isinstance(o, pd.Series):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, dict):
        return {(str(k) if not isinstance(k, tuple) else ' | '.join(map(str, k))): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Interval):
        return f'{o.left:.3f}-{o.right:.3f}'
    return o


# ================================================================================================
# main

def summarize_audit(res):
    A = {}
    hold = pd.DataFrame([r for r in res if r.get('kind') == 'hold'])
    rep = pd.DataFrame([r for r in res if r.get('kind') == 'replay'])
    tow = pd.DataFrame([r for r in res if r.get('kind') == 'tower'])
    if len(hold):
        h = hold[hold.get('error', pd.Series(index=hold.index, dtype=object)).isna()] if 'error' in hold else hold
        A['hold'] = dict(n=int(len(hold)), errors=int(len(hold) - len(h)),
                         t0_still_stacked_def=int(h.t0_ok.sum()), at_rest_after_hold=int(h.at_rest.sum()),
                         still_stacked_after_hold=int(h.still_stacked.sum()), tilt_reproduced=int(h.tilt_ok.sum()),
                         tilt_abs_diff_median=float(h.tilt_diff.abs().median()),
                         tilt_abs_diff_p90=float(h.tilt_diff.abs().quantile(0.9)),
                         tilt_within_1deg=int((h.tilt_diff.abs() <= 1).sum()),
                         static0_agree=int((h.static0_new == h.static0_stored).sum()),
                         jitter_only=int(h.jitter_only.sum()),
                         moved_ids=h.trial_id[~h.at_rest].tolist(), jitter_ids=h.trial_id[h.jitter_only].tolist())
        b = lambda c: h[c].fillna(False).astype(bool)  # noqa: E731
        lo = ~b('still_stacked') & b('at_rest') & b('t1_top_on_base') & b('t1_base_ok') & (h.t1_pen <= MAX_PEN) \
            & (h.t1_load > MAX_LOAD)
        A['hold'].update(not_stacked_load_only=int(lo.sum()), not_stacked_ids=h.trial_id[~b('still_stacked')].tolist())
        A['hold_by_mode'] = h.groupby('mode').agg(n=('trial_id', 'size'), t0_ok=('t0_ok', 'sum'), at_rest=('at_rest', 'sum'),
                                                  still_stacked=('still_stacked', 'sum'), tilt_ok=('tilt_ok', 'sum'))
    if len(rep):
        r = rep[rep['error'].isna()] if 'error' in rep else rep
        st = r[r.stacked_stored]
        ns = r[~r.stacked_stored]
        A['replay'] = dict(n=int(len(rep)), errors=int(len(rep) - len(r)),
                           stacked_n=int(len(st)), stacked_same_outcome=int(st.same_outcome.sum()),
                           nonstacked_n=int(len(ns)), nonstacked_same_outcome=int(ns.same_outcome.sum()),
                           exact_final_pose=int((r.get('pose_diff_m', pd.Series(dtype=float)) < 1e-9).sum()),
                           n_with_pose=int(r.get('pose_diff_m', pd.Series(dtype=float)).notna().sum()),
                           pose_diff_median_m=float(r.pose_diff_m.median()) if 'pose_diff_m' in r else np.nan,
                           tilt_identical=int((st.get('tilt_diff', pd.Series(dtype=float)).abs() < 1e-9).sum()))
        A['replay_by_outcome'] = r.groupby('outcome_stored').agg(n=('trial_id', 'size'), same=('same_outcome', 'sum'))
        A['replay_confusion'] = pd.crosstab(r.outcome_stored, r.outcome_new)
    blw = pd.DataFrame([r for r in res if r.get('kind') == 'blowup'])
    for key, b in (('blowups', rep[rep.outcome_stored == 'blew_up'] if len(rep) else rep), ('through_floor', blw)):
        if len(b) and 'outcome_big_arena' in b:
            oc = {k: int(v) for k, v in b.outcome_big_arena.value_counts().items()}
            A[key] = dict(n=int(len(b)), arena_warning=int(b.arena_warning_default.fillna(False).astype(bool).sum()),
                          same_outcome=int(b.same_outcome.sum()), big_arena_outcomes=oc,
                          artifacts=int(len(b) - oc.get('blew_up', 0)))
    A['_through_floor_df'] = blw
    # silent arena overflow: random replays (all objects) and many-piece pairs that did not blow up
    are = pd.DataFrame([r for r in res if r.get('kind') == 'arena'])
    for key, b in (('arena_random', rep[rep.outcome_stored != 'blew_up'] if len(rep) else rep), ('arena_heavy', are)):
        if len(b) and 'arena_warning_default' in b:
            b = b[b['error'].isna()] if 'error' in b else b
            w = b.arena_warning_default.fillna(False).astype(bool)
            big = b.get('outcome_big_arena', pd.Series(np.nan, index=b.index))
            changed = w & big.notna() & (big != b.outcome_stored)
            A[key] = dict(n=int(len(b)), same_outcome=int(b.same_outcome.sum()), arena_warning=int(w.sum()),
                          outcome_changes_with_big_arena=int(changed.sum()),
                          changes={f'{a} -> {c}': int(v) for (a, c), v in
                                   b[changed].groupby(['outcome_stored', big[changed]]).size().items()} if changed.any() else {},
                          changed_ids=b.trial_id[changed].tolist())
    A['_arena_df'] = are
    if len(tow):
        t = tow[tow['error'].isna()] if 'error' in tow else tow
        A['towers'] = dict(n=int(len(tow)), errors=int(len(tow) - len(t)), state_ok=int(t.state_ok.sum()),
                           edges_equal=int(t.edges_equal.sum()), at_rest_after_hold=int(t.at_rest.sum()),
                           tilt_reproduced=int(t.tilt_ok.sum()) if 'tilt_ok' in t else 0,
                           tilt_n=int(t.tilt_ok.notna().sum()) if 'tilt_ok' in t else 0,
                           tilt_abs_diff_median=float(t.tilt_diff.abs().median()) if 'tilt_diff' in t else np.nan,
                           jitter_only=int(t.jitter_only.sum()),
                           with_floor_touch=int((t.floor_touch.map(len) > 0).sum()),
                           with_unsupported=int((t.unsupported.map(len) > 0).sum()))
    return A, hold, rep, tow


def disagreements(hold, rep, tow):
    rows = []
    if len(hold):
        for _, r in hold.iterrows():
            why = []
            if isinstance(r.get('error'), str):
                why.append('error: ' + r['error'])
            else:
                if not r.t0_ok:
                    why.append(f'rebuilt state fails the stacked definition (top_on_base={r.t0_top_on_base}, base_ok={r.t0_base_ok}, '
                               f'pen={1e3 * r.t0_pen:.1f}mm, load={r.t0_load:.2f}, floor_contact={r.t0_top_floor_contact})')
                if not r.at_rest:
                    why.append(f'moves during the hold (top {1e3 * r.hold_top_disp:.1f} mm / {r.hold_top_rot:.1f} deg, '
                               f'base {1e3 * r.hold_base_disp:.1f} mm)')
                elif r.jitter_only:
                    why.append(f'minor: still above the rest speed at the end of the hold, but moved only '
                               f'{1e3 * max(r.hold_top_disp, r.hold_base_disp):.1f} mm')
                if not r.still_stacked:
                    load_only = (r.at_rest and r.t1_top_on_base and r.t1_base_ok and r.t1_pen <= MAX_PEN
                                 and r.t1_load > MAX_LOAD)
                    if load_only:
                        why.append(f'minor: nothing moved, but the support-load ratio drifted {r.t0_load:.2f} -> '
                                   f'{r.t1_load:.2f} (> {MAX_LOAD}) as contact forces redistributed, so the strict '
                                   f'definition fails after the hold')
                    else:
                        why.append('not stacked after the hold')
                if not r.tilt_ok:
                    why.append(f'tilt min {r.tilt_min_stored:.2f} stored vs {r.tilt_min_new:.2f} re-run')
            if why:
                rows.append(dict(kind='pair hold', trial_id=r.trial_id, mode=r['mode'], problem='; '.join(why)))
    if len(rep):
        for _, r in rep.iterrows():
            if isinstance(r.get('error'), str):
                rows.append(dict(kind='pair replay', trial_id=r.trial_id, mode=r['mode'], problem='error: ' + r['error']))
            elif not r.same_outcome:
                rows.append(dict(kind='pair replay', trial_id=r.trial_id, mode=r['mode'],
                                 problem=f'outcome {r.outcome_stored} stored vs {r.outcome_new} re-run '
                                         f'(final pose diff {r.get("pose_diff_m", np.nan):.2g} m)'))
            elif r.outcome_stored == 'blew_up' and isinstance(r.get('outcome_big_arena'), str) \
                    and r.outcome_big_arena != 'blew_up':
                rows.append(dict(kind='pair replay', trial_id=r.trial_id, mode=r['mode'],
                                 problem=f'blow-up reproduces, but it is MuJoCo running out of arena memory '
                                         f'(warning: {bool(r.get("arena_warning_default"))}); with a 64 MB arena the '
                                         f'trial ends {r.outcome_big_arena}'))
            elif r.stacked_stored and abs(r.get('tilt_diff', 0) or 0) > 1e-6:
                rows.append(dict(kind='pair replay', trial_id=r.trial_id, mode=r['mode'],
                                 problem=f'same outcome but tilt min differs by {r.tilt_diff:+.2f} deg'))
    if len(tow):
        for _, r in tow.iterrows():
            why = []
            if isinstance(r.get('error'), str):
                why.append('error: ' + r['error'])
            else:
                if r.floor_touch:
                    why.append(f'objects {r.floor_touch} touch the floor')
                if r.unsupported:
                    why.append(f'objects {r.unsupported} have no tower support')
                if not r.edges_equal:
                    why.append(f'support edges differ (missing {r.edges_missing}, extra {r.edges_extra})')
                if not r.at_rest:
                    why.append(f'moves during hold (objects {r.hold_moved}, max {1e3 * r.hold_max_disp:.0f} mm)')
                elif r.jitter_only:
                    why.append(f'minor: above the rest speed at the end of the hold, moved at most {1e3 * r.hold_max_disp:.1f} mm')
                if r.get('tilt_ok') is False:
                    why.append(f'tilt min {r.tilt_min_stored:.2f} stored vs {r.tilt_min_new:.2f} re-run')
            if why:
                rows.append(dict(kind='tower', trial_id=r.trial_id, mode='', problem='; '.join(why)))
    return pd.DataFrame(rows, columns=['kind', 'trial_id', 'mode', 'problem'])


def main(argv=None):
    ap = argparse.ArgumentParser(description='Dataset report: audit, statistics, figures, galleries.')
    ap.add_argument('--pairs', default=str(PAIRS))
    ap.add_argument('--towers', default=str(TOWERS))
    ap.add_argument('--out', default=str(REPORT))
    ap.add_argument('--results', default=str(RESULTS), help='curated copy of figures (set "" to skip)')
    ap.add_argument('--max-rows', type=int, default=None, help='read at most this many pair rows (and tower rows)')
    ap.add_argument('--audit', type=int, default=400,
                    help='stacked pairs to re-simulate (same number of non-stacked; towers: max(20, K/6))')
    ap.add_argument('--hold', type=float, default=4.0, help='seconds of extra simulation for stacked states')
    ap.add_argument('--tilt-tol', type=float, default=3.0, help='deg: tilt reproduced if |diff| <= max(tol, 15%%)')
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--contact-shards', type=int, default=0, help='max shards for contact part stats (0 = all)')
    ap.add_argument('--no-render', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    T0 = time.time()
    timing = {}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    t = time.time()
    df, A = read_pairs(args.pairs, args.max_rows)
    tw = read_towers(args.towers, args.max_rows)
    timing['read'] = time.time() - t
    print(f'read {len(df)} pair rows, {len(tw)} tower rows in {timing["read"]:.1f}s', flush=True)
    try:
        aidx = pd.read_csv(ASSETS / 'index.csv', usecols=['anno_id', 'mass', 'status', 'n_pieces'], dtype={'anno_id': str})
        aidx = aidx[aidx.status == 'ok'].drop_duplicates('anno_id')
    except Exception:
        aidx = None

    # ---------------- statistics that do not need the workers ----------------
    t = time.time()
    inv_p = pair_invariants(df, A, aidx) if len(df) else pd.DataFrame()
    inv_t = tower_invariants(tw, aidx) if len(tw) else pd.DataFrame()
    timing['invariants'] = time.time() - t
    t = time.time()
    S = compute_stats(df, A, tw, {})
    timing['stats'] = time.time() - t

    # ---------------- tasks for the pool ----------------
    gp_args = gen_run_args(args.pairs, 'pairs')
    gt_args = gen_run_args(args.towers, 'towers')
    tasks = []
    K = args.audit
    if K > 0 and len(df):
        mode = df['mode'].values
        sidx = {m: np.flatnonzero(df.stacked.values & (mode == m) & np.isfinite(A['top_pose']).all(1))
                for m in ('guided', 'random', 'nest', 'perturb')}
        pick_s = stratified(rng, sidx, K)
        oc = df.outcome.values
        nidx = {o: np.flatnonzero(~df.stacked.values & (oc == o)) for o in ('top_fell', 'unrested', 'base_moved',
                                                                             'penetration', 'blew_up')}
        pick_n = stratified(rng, nidx, K)
        for i in pick_s:
            tk = pair_task(df, A, int(i), gp_args, args.hold, args.tilt_tol)
            tasks.append(('hold', tk))
            tasks.append(('replay', tk))
        for i in pick_n:
            tasks.append(('replay', pair_task(df, A, int(i), gp_args, args.hold, args.tilt_tol)))
        # every 'through floor' blow-up (cap 150): physics, or the pair generator's MuJoCo arena running out?
        tf = np.flatnonzero((oc == 'blew_up') & df.blowup_reason.fillna('').str.startswith('through floor').values)
        for i in (rng.choice(tf, size=150, replace=False) if len(tf) > 150 else tf):
            tasks.append(('blowup', dict(pair_task(df, A, int(i), gp_args, args.hold, args.tilt_tol), kind='blowup')))
        # silent arena overflow in trials that did NOT blow up: replay pairs of many-piece objects (both >= 50 convex
        # pieces, where the through-floor artifacts happen), record MuJoCo's arena warning, re-run warned ones big
        if aidx is not None:
            npc = aidx.set_index('anno_id').n_pieces
            nb, nt = df.base_id.map(npc).fillna(0).values, df.top_id.map(npc).fillna(0).values
            heavy = (nb >= 50) & (nt >= 50) & (oc != 'blew_up')
            hidx = {k: np.flatnonzero(heavy & (df.stacked.values == s)) for k, s in (('stacked', True), ('not', False))}
            for i in stratified(rng, hidx, max(20, K // 4)):
                tasks.append(('arena', dict(pair_task(df, A, int(i), gp_args, args.hold, args.tilt_tol), kind='arena')))
            S['totals']['frac_rows_both_ge50_pieces'] = float(np.mean(heavy)) if len(df) else np.nan
    if K > 0 and len(tw):
        acc = tw[tw.accepted & (tw.step > 0)]
        kt = max(20, K // 6)
        groups = {k: np.flatnonzero((acc.n_after.values >= lo) & (acc.n_after.values < hi))
                  for k, (lo, hi) in dict(small=(0, 5), mid=(5, 9), big=(9, 99)).items()}
        groups['bridge'] = np.flatnonzero(acc.bridge.values)
        for j in np.unique(stratified(rng, groups, kt)):
            tasks.append(('tower', tower_task(acc.iloc[int(j)], gt_args, args.hold, args.tilt_tol)))
    n_audit = len(tasks)
    # contacts: every shard (pairs + towers); part statistics on all or a random subset of pair shards
    pfiles = sorted(set(df._file)) if len(df) else []
    tfiles = sorted(set(tw._file)) if len(tw) else []
    lim = args.contact_shards or len(pfiles)
    want = set(rng.choice(pfiles, size=min(lim, len(pfiles)), replace=False)) if pfiles else set()
    ctasks = [('contacts', (str(Path(args.pairs) / f), 'pairs', f in want)) for f in pfiles]
    ctasks += [('contacts', (str(Path(args.towers) / f), 'towers', True)) for f in tfiles]
    rtasks = []
    if not args.no_render:
        rtasks = [('gallery', g) for g in select_galleries(df, A, tw, S, out, rng, gp_args, gt_args, args.hold,
                                                           args.tilt_tol)]
        rtasks += [('gif', g) for g in select_gifs(tw, out)]
    # longest first so the pool drains evenly
    order = {'gallery': 0, 'gif': 1, 'tower': 2, 'arena': 3, 'hold': 3, 'replay': 4, 'blowup': 4, 'contacts': 5}
    tasks = sorted(tasks + rtasks, key=lambda x: order[x[0]]) + ctasks
    print(f'{n_audit} audit tasks, {len(rtasks)} render tasks, {len(ctasks)} contact shards on {args.workers} workers',
          flush=True)

    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    pool = ctx.Pool(args.workers, maxtasksperchild=400)
    t = time.time()
    async_res = pool.imap_unordered(run_task, tasks, chunksize=1)

    # ---------------- figures in the main process while the workers simulate ----------------
    t_fig = time.time()
    try:
        if len(df):
            fig_cat_matrix(S, out / 'fig_category_matrix.png')
            fig_tilt(df, S, out / 'fig_tilt.png')
            S['polar'] = fig_polar(df, A, out / 'fig_tilt_polar.png')
            fig_analytic(df, S, out / 'fig_sim_vs_analytic.png')
            fig_perturb(S, out / 'fig_perturb.png')
        if len(tw):
            fig_towers(tw, S, out / 'fig_tower_hist.png', out / 'fig_tower_height_vs_tilt.png')
    except Exception:
        traceback.print_exc()
    timing['figures'] = time.time() - t_fig

    results = []
    for k, r in async_res:
        results.append((k, r))
        if len(results) % 200 == 0:
            print(f'  {len(results)}/{len(tasks)} worker tasks ({time.time() - t:.0f}s)', flush=True)
    pool.close()
    pool.join()
    timing['workers'] = time.time() - t
    audit_res = [r for k, r in results if k in ('hold', 'replay', 'tower', 'blowup', 'arena')]
    gal = [r for k, r in results if k in ('gallery', 'gif')]
    gal.sort(key=lambda g: str(g.get('path')))
    cres = [r for k, r in results if k == 'contacts']
    parts = dict(base=Counter(), top=Counter(), pair=Counter(), tower=Counter())
    shard_problems = []
    for r in cres:
        parts['base'].update(r['base_parts'])
        parts['top'].update(r['top_parts'])
        parts['pair'].update(r['pair_parts'])
        parts['tower'].update(r['tower_parts'])
        if r['problems']:
            shard_problems.append(dict(file=r['file'], problems='; '.join(r['problems'])))
    cp = dict(n_shards_checked=len(cres), n_shards_parts=len(want), shard_problems=shard_problems,
              n_stacked_with_parts=int(sum(parts['base'].values())),
              base_parts_top30=[(b, p, n) for (b, p), n in parts['base'].most_common(30)],
              top_parts_top30=[(b, p, n) for (b, p), n in parts['top'].most_common(30)],
              coarse_pairs_top25=[(a, b, n) for (a, b), n in parts['pair'].most_common(25)],
              tower_parts_top20=parts['tower'].most_common(20),
              base_coarse_top25=_coarse_counter(parts['base']).most_common(25),
              top_coarse_top25=_coarse_counter(parts['top']).most_common(25),
              base_coarse_overall=Counter({k[1]: 0 for k in []}))
    oc = Counter()
    for (cat, p), n in parts['base'].items():
        oc[coarse_part(p)] += n
    cp['base_coarse_overall'] = oc.most_common(15)
    S['contact_parts'] = cp
    tfc = [x for r in cres for x in r.get('tower_floor_contact', [])]
    n_tst = sum(r.get('tower_states_checked', 0) for r in cres)
    if n_tst:
        inv_t = pd.concat([inv_t, pd.DataFrame([dict(
            check='accepted states (contacts npz): no object above the floor objects touches the floor',
            n_checked=n_tst, n_fail=len(tfc), examples=tfc[:8],
            note='any active floor contact, even one carrying < 5% of the weight')])], ignore_index=True)

    t = time.time()
    AS, hold, rep, tow = summarize_audit(audit_res)
    gchecks = pd.DataFrame([c for g in gal for c in g.get('checks', [])])
    AS['gallery_checks'] = dict(n=int(len(gchecks)), ok=int(gchecks.gallery_ok.sum()) if len(gchecks) else 0)
    dis = disagreements(hold, rep, tow)
    blw = AS.pop('_through_floor_df', pd.DataFrame())
    are = AS.pop('_arena_df', pd.DataFrame())
    if len(are):
        are.drop(columns=[c for c in ('trace',) if c in are]).to_csv(out / 'audit_arena.csv', index=False)
    for d in (are, rep):
        if len(d) and 'outcome_big_arena' in d:
            ch = d[d.arena_warning_default.fillna(False).astype(bool) & d.outcome_big_arena.notna()
                   & (d.outcome_big_arena != d.outcome_stored) & (d.outcome_stored != 'blew_up')]
            if len(ch):
                dis = pd.concat([dis, pd.DataFrame(dict(
                    kind='silent arena overflow', trial_id=ch.trial_id, mode=ch['mode'],
                    problem=[f'stored {a}; MuJoCo arena ran out during the trial (no blow-up); with a 64 MB arena it '
                             f'ends {b}' for a, b in zip(ch.outcome_stored, ch.outcome_big_arena)]))], ignore_index=True)
    if len(blw):
        blw.drop(columns=[c for c in ('trace',) if c in blw]).to_csv(out / 'audit_blowups.csv', index=False)
        art = blw[blw.get('outcome_big_arena', pd.Series('', index=blw.index)) != 'blew_up']
        if len(art):
            dis = pd.concat([dis, pd.DataFrame(dict(
                kind='blow-up artifact', trial_id=art.trial_id, mode=art['mode'],
                problem=['stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends '
                         + str(o) for o in art.outcome_big_arena]))], ignore_index=True)
    if len(gchecks):
        bad = gchecks[~gchecks.gallery_ok]
        dis = pd.concat([dis, pd.DataFrame(dict(kind='gallery re-check', trial_id=bad.trial_id, mode=bad.gallery,
                                                problem='gallery item failed its re-check (see audit_gallery.csv)'))],
                        ignore_index=True)
        gchecks.drop(columns=[c for c in ('trace',) if c in gchecks]).to_csv(out / 'audit_gallery.csv', index=False)
    for name, d in (('hold', hold), ('replay', rep), ('towers', tow)):
        if len(d):
            d.drop(columns=[c for c in ('trace',) if c in d]).to_csv(out / f'audit_{name}.csv', index=False)
    dis.to_csv(out / 'audit_disagreements.csv', index=False)
    inv_p.to_csv(out / 'invariants_pairs.csv', index=False)
    inv_t.to_csv(out / 'invariants_towers.csv', index=False)
    timing['summaries'] = time.time() - t
    timing['total'] = time.time() - T0

    # ---------------- write report ----------------
    write_report(out, args, df, tw, S, AS, inv_p, inv_t, dis, cp, timing, gal, n_audit)
    if args.results:
        curate(out, Path(args.results))
    print(f'done in {timing["total"]:.0f}s -> {out / "report.md"}', flush=True)
    return S


def _coarse_counter(c):
    out = Counter()
    for (cat, p), n in c.items():
        out[(cat, coarse_part(p))] += n
    return out


def write_report(out, args, df, tw, S, AS, inv_p, inv_t, dis, cp, timing, gal, n_audit):
    L = []
    T = S['totals']
    now = time.strftime('%Y-%m-%d %H:%M')
    L.append(f'# stackgen dataset report\n\nGenerated {now} by `python -m stackgen.report` '
             f'(total {timing["total"]:.0f} s: read {timing["read"]:.0f}, invariants+stats {timing["invariants"] + timing["stats"]:.0f}, '
             f'workers (audit, contacts, renders; {args.workers} processes) {timing["workers"]:.0f}, figures {timing["figures"]:.0f} '
             f'in parallel). Data: `{args.pairs}`, `{args.towers}` '
             f'({T["pair_shards"]} pair shards{", max-rows " + str(args.max_rows) if args.max_rows else ""}). '
             f'Machine-readable numbers: `report.json`. Dataset card: `tim_experiments/stack_datagen/DATASET.md`.\n')
    # audit
    L.append('## 1. Integrity audit\n')
    L.append(f'Re-simulated {n_audit} stored trials in fresh MuJoCo scenes (same `Scene` code and settings).\n')
    h = AS.get('hold')
    if h:
        n = h['n'] - h['errors']
        L.append(f'**Stacked pairs rebuilt from their stored final poses** (n={h["n"]}, errors {h["errors"]}):\n')
        L.append(f'- satisfy the stacked definition at t=0 (top on base, no floor contact, pen <= 5 mm, load in [0.5, 1.5], '
                 f'base still where it started): **{h["t0_still_stacked_def"]}/{n}** ({pct(h["t0_still_stacked_def"] / max(n, 1))})')
        L.append(f'- at rest over {args.hold:.0f} s more simulation (no object moves beyond clip(3% diag, 5 mm, 3 cm) or 5 deg): '
                 f'**{h["at_rest_after_hold"]}/{n}** ({pct(h["at_rest_after_hold"] / max(n, 1))}); of these, '
                 f'{h["jitter_only"]} end the hold slightly above the strict rest speed (residual jitter, sub-mm motion)')
        L.append(f'- still stacked after the hold: **{h["still_stacked_after_hold"]}/{n}** ({pct(h["still_stacked_after_hold"] / max(n, 1))})'
                 + (f'; of the {n - h["still_stacked_after_hold"]} that fail, {h.get("not_stacked_load_only", 0)} did not move and '
                    f'fail only because the support-load ratio drifted above {MAX_LOAD} as contact forces redistributed '
                    f'({", ".join(h.get("not_stacked_ids", []))})' if h["still_stacked_after_hold"] < n else ''))
        L.append(f'- tilt test re-run from the rebuilt state reproduces the stored min tilt within max({args.tilt_tol:g} deg, 15%): '
                 f'**{h["tilt_reproduced"]}/{n}** ({pct(h["tilt_reproduced"] / max(n, 1))}); |diff| median '
                 f'{h["tilt_abs_diff_median"]:.2f} deg, 90th pct {h["tilt_abs_diff_p90"]:.2f} deg, within 1 deg: {h["tilt_within_1deg"]}/{n}; '
                 f'`tilt_static0` agrees {h["static0_agree"]}/{n}\n')
        L.append(md_table(AS['hold_by_mode'], '{:.0f}'))
    r = AS.get('replay')
    if r:
        L.append(f'\n**Replays from the stored start poses with the generator\'s own `PairGen.simulate`** (n={r["n"]}, errors {r["errors"]}):\n')
        L.append(f'- stacked trials: same outcome **{r["stacked_same_outcome"]}/{r["stacked_n"]}**; identical tilt min '
                 f'{r["tilt_identical"]}/{r["stacked_n"]}')
        L.append(f'- non-stacked trials: same outcome **{r["nonstacked_same_outcome"]}/{r["nonstacked_n"]}**')
        L.append(f'- bit-identical final poses: {r["exact_final_pose"]} of the {r["n_with_pose"]} replays that have a final '
                 f'pose (blow-ups store none); median final pose diff {r["pose_diff_median_m"]:.2g} m\n')
        for key, what in (('blowups', 'sampled blow-ups (all reasons)'), ('through_floor', 'all "through floor" blow-ups')):
            bl = AS.get(key)
            if bl:
                L.append(f'- {what} (n={bl["n"]}): reproduce as blow-ups {bl["same_outcome"]}/{bl["n"]}; MuJoCo warned '
                         f'"Insufficient arena memory for the number of constraints" in {bl["arena_warning"]}; re-run with '
                         f'a 64 MB arena (as gen_towers uses) **{bl["artifacts"]} of {bl["n"]} do not blow up** '
                         f'(outcomes {bl["big_arena_outcomes"]}): those are a memory limit of the pair generator, not physics.')
        for key, what in (('arena_random', 'the random replays above that did not blow up'),
                          ('arena_heavy', 'pairs where both objects have >= 50 convex pieces (no blow-up stored; '
                                          f'{100 * S["totals"].get("frac_rows_both_ge50_pieces", np.nan):.1f}% of all rows)')):
            ar = AS.get(key)
            if ar:
                L.append(f'- silent arena overflow, {what} (n={ar["n"]}): same outcome on replay {ar["same_outcome"]}/{ar["n"]}; '
                         f'MuJoCo arena warning in **{ar["arena_warning"]}**; outcome different with a 64 MB arena in '
                         f'**{ar["outcome_changes_with_big_arena"]}** {ar["changes"] or ""} '
                         f'{", ".join(ar["changed_ids"][:12])}')
        L.append('')
        L.append('Outcome confusion (rows stored, columns re-run):\n')
        L.append(md_table(AS['replay_confusion'], '{:.0f}'))
    tt = AS.get('towers')
    if tt:
        n = tt['n'] - tt['errors']
        L.append(f'\n**Accepted tower states rebuilt from stored poses** (n={tt["n"]}, errors {tt["errors"]}):\n')
        L.append(f'- state satisfies the acceptance rule (every stacked object supported by the tower, none touching the floor, '
                 f'pen <= 5 mm, new object load in [0.5, 1.5]): **{tt["state_ok"]}/{n}**; floor-touching stacked objects in '
                 f'{tt["with_floor_touch"]}, unsupported objects in {tt["with_unsupported"]}')
        L.append(f'- support graph identical to stored `support_edges`: {tt["edges_equal"]}/{n}')
        L.append(f'- at rest over {args.hold:.0f} s more (no object moves beyond its threshold): **{tt["at_rest_after_hold"]}/{n}** '
                 f'({tt["jitter_only"]} with residual sub-threshold jitter at the end)')
        L.append(f'- tilt min reproduced: **{tt["tilt_reproduced"]}/{tt["tilt_n"]}** (|diff| median {tt["tilt_abs_diff_median"]:.2f} deg)\n')
    gc = AS.get('gallery_checks', {})
    if gc.get('n'):
        L.append(f'\n**Every pair and tower shown in the galleries was re-checked the same way** (rebuilt, stacked/accepted '
                 f'definition at t=0, {args.hold:.0f} s hold): **{gc["ok"]}/{gc["n"]}** pass (verdict printed on each tile).\n')
    L.append(f'\nAll disagreements ({len(dis)}) are listed in `audit_disagreements.csv`; first 40:\n')
    L.append(md_table(dis.head(40), index=False))
    L.append('\n### Invariants over all rows\n')
    L.append('Pairs:\n')
    L.append(md_table(inv_p, index=False))
    L.append('\nTowers:\n')
    L.append(md_table(inv_t, index=False))
    L.append(f'\nContacts npz: {cp["n_shards_checked"]} shards checked (offsets, trial order, array lengths, a<b, unit normals, '
             f'non-negative forces); problems in {len(cp["shard_problems"])}.\n')
    if cp['shard_problems']:
        L.append(md_table(pd.DataFrame(cp['shard_problems']), index=False))
    # numbers
    L.append('\n## 2. Numbers\n')
    L.append(f'Pairs: **{T["pair_rows"]:,} trials**, {T["pair_stacked"]:,} stacked, {T["unique_assets"]:,} distinct assets '
             f'({T["categories"]} categories), {T["unique_category_pairs_stacked"]} distinct (base, top) category pairs with '
             f'at least one stack. Splits: {T["by_split"]}. Outcomes: {T["by_outcome"]}; blow-up reasons: {T.get("blowup_reasons")}.\n')
    L.append(f'Towers: **{T["towers"]:,} towers**, {T["tower_rows"]:,} attempt rows, {T["tower_placements_accepted"]:,} accepted placements.\n')
    L.append('### Stacked rate by proposal mode\n')
    L.append(md_table(S['by_mode']))
    L.append('\nBy requested mode -> mode used (fallbacks; perturb excluded):\n')
    L.append(md_table(S['by_mode_req']))
    L.append('\nBy sampling scheme (perturb excluded) and scheme x mode:\n')
    L.append(md_table(S['by_scheme']))
    L.append(md_table(S['by_scheme_mode']))
    L.append('\n### Bias-corrected rates (asset-uniform pairs)\n')
    L.append('Importance weights from SPEC: `w = (p_u/base_p_asset)(p_u/top_p_asset)/top_compat_wnorm`, perturb rows excluded. '
             'The `uniform`-scheme raw rate is an independent unbiased estimate (should agree within noise).\n')
    rows = []
    for k, v in S['bias_corrected'].items():
        rows.append(dict(mode=k + (' (ESS < 100: unreliable)' if v['reweighted']['ess'] < 100 else ''), raw=v['raw'],
                         reweighted=v['reweighted']['rate'], se=v['reweighted'].get('se', np.nan),
                         ESS=v['reweighted']['ess'], n=v['reweighted']['n'], uniform_scheme=v['uniform_scheme']['rate'],
                         n_uniform=v['uniform_scheme']['n']))
    L.append(md_table(pd.DataFrame(rows), index=False))
    L.append('\n### Category matrix\n')
    L.append('![category matrix](fig_category_matrix.png)\n')
    L.append('Best and worst base categories (guided, all schemes; with the unbiased uniform-scheme rate):\n')
    bu = S['base_cats_uniform'][['n', 'rate']].rename(columns={'n': 'n_uniform', 'rate': 'rate_uniform'})
    tbl = S['base_cats_guided'][['n', 'stacked', 'rate', 'ci_lo', 'ci_hi']].join(bu)
    L.append(md_table(tbl))
    L.append('\nTop categories (guided):\n')
    tu = S['top_cats_uniform'][['n', 'rate']].rename(columns={'n': 'n_uniform', 'rate': 'rate_uniform'})
    L.append(md_table(S['top_cats_guided'][['n', 'stacked', 'rate', 'ci_lo', 'ci_hi']].join(tu)))
    # tilt
    tl = S['tilt']
    L.append('\n### Stability (multi-direction tilt test)\n')
    if tl['n']:
        q = tl['quantiles']
        f = tl['frac_gt']
        L.append(f'Stacked, non-perturb pairs (n={tl["n"]:,}): min tilt median **{q[0.5]:.1f} deg** (25-75%: {q[0.25]:.1f}-{q[0.75]:.1f}; '
                 f'10-90%: {q[0.1]:.1f}-{q[0.9]:.1f}). Fraction stable beyond 5 / 10 / 20 deg in every direction: '
                 f'**{pct(f[5])} / {pct(f[10])} / {pct(f[20])}**; below 1 deg: {pct(tl["frac_lt_1"])}; '
                 f'`tilt_static0 == False` (still rocking when "rested"): {pct(tl["frac_static0_false"])}.\n')
    c = S.get('clearance', {})
    if c.get('n'):
        L.append(f'Where the top ends up (stacked, non-perturb): lowest point of the top above the floor median '
                 f'{100 * c["top_min_z_median"]:.1f} cm; **{pct(c["lt_5mm"])} under 5 mm, {pct(c["lt_1cm"])} under 1 cm, '
                 f'{pct(c["lt_2cm"])} under 2 cm** (stacked by definition, but a flat top lying over a thin base is barely '
                 f'off the floor); stack adds no height (gain <= 0, e.g. nested): {pct(c["gain_le_0"])}; median height gain '
                 f'{100 * c["gain_median"]:.0f} cm; top more than 2 cm below the base top (inside / nested): '
                 f'{pct(c["below_rim_gt_2cm"])}.\n')
    L.append('![tilt](fig_tilt.png)\n')
    L.append(md_table(S['tilt_by_mode']))
    L.append('\nBy base category (sorted by median):\n')
    L.append(md_table(S['tilt_by_base']))
    L.append('\n![polar](fig_tilt_polar.png)\n')
    L.append(f'\nSlide vs topple at the weakest direction: {S["tilt_min_mode"]}; object that moved first: '
             f'{S["tilt_min_first_obj"]}; over all 8 directions: {S["tilt_dir_mode"]} (\'\' = capped at 45 deg).\n')
    L.append(md_table(S['tilt_mode_by_base'], '{:.0f}'))
    L.append('\n### Simulated tilt vs analytic labels\n')
    rows = []
    for k, v in S['analytic'].items():
        for tag in ('all', 'static0'):
            if tag in v:
                rows.append(dict(label=k, subset=tag, **v[tag]))
        if 'per_direction' in v:
            rows.append(dict(label=k, subset='per direction (8 values/pair)', **v['per_direction']))
    L.append(md_table(pd.DataFrame(rows), '{:.3f}', index=False))
    L.append('\n`bias` = estimate - simulation (deg). `static0` = only pairs whose untilted hold moves nothing.\n')
    L.append('![sim vs analytic](fig_sim_vs_analytic.png)\n')
    # contacts
    L.append('\n### Contacts: what gets stood on\n')
    L.append(f'Per stacked pair, the base part and the top part carrying the most base-top normal force '
             f'({cp.get("n_stacked_with_parts", 0):,} stacked pairs from {cp.get("n_shards_parts", 0)} contact shards). '
             f'Part labels are the deepest non-generic component of the PartNet path (`coarse_part`).\n')
    L.append('Most stood-on base parts over all categories: ' +
             ', '.join(f'{k} ({v:,})' for k, v in cp.get('base_coarse_overall', [])) + '\n')
    L.append('Base parts (category, part):\n')
    L.append(md_table(pd.DataFrame([(a[0], a[1], n) for a, n in cp.get('base_coarse_top25', [])],
                                   columns=['base_cat', 'part', 'pairs']), index=False))
    L.append('\nParts of the top that touch the base (category, part):\n')
    L.append(md_table(pd.DataFrame([(a[0], a[1], n) for a, n in cp.get('top_coarse_top25', [])],
                                   columns=['top_cat', 'part', 'pairs']), index=False))
    L.append('\nMost common (base part, top part) combinations:\n')
    L.append(md_table(pd.DataFrame(cp.get('coarse_pairs_top25', []), columns=['base part', 'top part', 'pairs']), index=False))
    L.append('\nFull PartNet paths of the most stood-on base parts:\n')
    L.append(md_table(pd.DataFrame(cp.get('base_parts_top30', []), columns=['base_cat', 'part path', 'pairs']).head(15),
                      index=False))
    if cp.get('tower_parts_top20'):
        L.append('\nTowers: part of the supporting object carrying the newest object (accepted steps):\n')
        L.append(md_table(pd.DataFrame(cp['tower_parts_top20'], columns=['part path', 'steps']).head(12), index=False))
    # perturb
    if 'perturb_by_d' in S:
        L.append('\n### Perturbation children\n')
        L.append(f'Outcomes: {S["perturb_outcomes"]}\n')
        L.append(md_table(S['perturb_by_d']))
        L.append('\nBy the parent\'s min tilt margin:\n')
        L.append(md_table(S['perturb_by_margin']))
        L.append('\n![perturb](fig_perturb.png)\n')
    # towers
    if 'towers' in S:
        W = S['towers']
        L.append('\n### Towers\n')
        L.append(f'{W["n_towers"]} towers. Objects per tower (incl. floor objects): {W["objects_per_tower"]}. Floor objects: {W["n_bases"]}.\n')
        L.append(f'Final height quantiles (m): ' + ', '.join(f'{k}: {v:.2f}' for k, v in W['height'].items()) + '\n')
        L.append(f'Height gain above the floor objects (m): ' + ', '.join(f'{k}: {v:.2f}' for k, v in W['gain'].items()) + '\n')
        L.append('Acceptance by mode (attempts at step >= 1):\n')
        L.append(md_table(W['acceptance_by_mode']))
        L.append(f'\nAttempt outcomes: {W["outcomes"]}. Bridges: {W["bridges"]}.\n')
        L.append(f'\nMin tilt vs number of objects (accepted states; corr(height, min tilt) = {W["corr_height_tilt"]:.2f}):\n')
        tv = W['tilt_vs_n'].copy()
        tv.index = tv.index.astype(int)
        tv['n'] = tv.n.astype(int)
        L.append(md_table(tv, '{:.2f}'))
        L.append(f'\nTowers keeping min tilt >= 3 deg ({W["n_states_margin3"]} accepted states qualify), best state per tower. '
                 f'By absolute height (often a tall floor object such as a fridge or door with something small on top):\n')
        for key in ('tallest_margin3', 'highest_gain_margin3'):
            tm = W[key].copy()
            tm['tower_cats'] = tm.tower_cats.map(lambda v: ', '.join(v))
            tm[['step', 'n_after']] = tm[['step', 'n_after']].astype(int)
            L.append(md_table(tm, '{:.2f}', index=False))
            if key == 'tallest_margin3':
                L.append('\nBy height gained above the floor objects (used for the gallery):\n')
        L.append('\n![towers](fig_tower_hist.png)\n![towers](fig_tower_height_vs_tilt.png)\n')
    # galleries
    L.append('\n## 3. Galleries\n')
    for g in gal:
        if g.get('path'):
            p = Path(g['path']).name
            L.append(f'![{p}]({p})\n' if p.endswith('.png') else f'![{p}]({p})\n')
        if g.get('errors'):
            L.append(f'Render errors: {g["errors"]}\n')
        if g.get('error'):
            L.append(f'GIF error: {g["error"]}\n')
    L.append('\n## Runtime\n')
    L.append(', '.join(f'{k}: {v:.1f} s' for k, v in timing.items()) + '\n')
    (out / 'report.md').write_text('\n'.join(L))
    J = dict(generated=now, args=vars(args), timing=timing, audit=AS, invariants_pairs=inv_p, invariants_towers=inv_t,
             disagreements=dis, stats={k: v for k, v in S.items() if k not in ('cat_matrix_guided', 'cat_matrix_uniform')},
             cat_matrix_guided=S['cat_matrix_guided'], cat_matrix_uniform=S['cat_matrix_uniform'], galleries=gal)
    (out / 'report.json').write_text(json.dumps(to_jsonable(J), indent=1, default=str))


CURATED = ['fig_category_matrix.png', 'fig_tilt.png', 'fig_tilt_polar.png', 'fig_sim_vs_analytic.png', 'fig_perturb.png',
           'fig_tower_hist.png', 'fig_tower_height_vs_tilt.png', 'gallery_towers_tallest.png', 'gallery_bridges.png',
           'gallery_robust.png', 'gallery_nested.png', 'gallery_weird.png', 'gallery_precarious.png']


def curate(out, dst, budget_mb=12.0):
    """Copy the figures (palette-quantised PNGs, galleries downscaled) and up to 2 GIFs into results/."""
    from PIL import Image
    dst = dst / 'stackgen_report'
    dst.mkdir(parents=True, exist_ok=True)
    total = 0
    for name in CURATED:
        p = out / name
        if not p.exists():
            continue
        im = Image.open(p).convert('RGB')
        if name.startswith('gallery') and im.width > 1400:
            im = im.resize((1400, int(im.height * 1400 / im.width)), Image.LANCZOS)
        im.quantize(colors=192, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(dst / name, optimize=True)
        total += (dst / name).stat().st_size
    gifs = sorted(out.glob('tower_build_*.gif'), key=lambda p: p.stat().st_size)
    for g in dst.glob('tower_build_*.gif'):
        g.unlink()
    for g in gifs[:2]:
        if total + g.stat().st_size < budget_mb * 2 ** 20:
            shutil.copy(g, dst / g.name)
            total += g.stat().st_size
    shutil.copy(out / 'report.md', dst / 'report.md')
    print(f'curated {total / 2 ** 20:.1f} MB -> {dst}')


if __name__ == '__main__':
    main()
