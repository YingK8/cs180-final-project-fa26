"""Measurements for GENERALIZE.md: the analytic contact score on stored trials, transfer to scanned objects,
proposals from the contact score and from retrieval, and cost.

    python -m stackgen.contact_eval features --n 60000 --workers 10     # analytic score + patches on stored trials
    python -m stackgen.contact_eval pairs                               # unseen-object pair groups (scans)
    python -m stackgen.contact_eval sims --workers 10 --k 8             # propose + simulate every method
    python -m stackgen.contact_eval report                              # tables + figures
Outputs under data/stackgen/contact/ (tables, arrays) and results/generalize/ (figures).
"""
import os

os.environ.setdefault('MUJOCO_GL', 'egl')
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import contact as C
from .paths import DATA, PAIRS

OUT = C.CONTACT
FIG = Path(__file__).resolve().parents[1] / 'results' / 'generalize'
HOLDOUT_CATS = ('Bowl', 'Mug', 'Bottle', 'Hat', 'Faucet', 'Chair')
PATCH_N = 32
LOCAL_CELL = 0.01                    # m per cell of the local patch (32 cm window)
FEAT_COLS = ['stands_score', 'tilt_min', 'top_min', 'floor_min', 'contact_frac', 'log_area', 'h_rel', 'sd_rel',
             'n_tips', 'tip_deg', 'on_floor', 'log_mA', 'log_mB', 'log_ratio', 'log_eA0', 'log_eA1', 'log_eA2',
             'log_eB0', 'log_eB1', 'log_eB2', 'dz_rel']


# ================================================================================================
# per-row features: analytic score, local / coarse height patches, retrieval descriptors

def posed_box(asset, quat, s):
    """Sorted xy extents, height, long-axis yaw and COM height share of the asset in orientation quat (scaled)."""
    V = (np.asarray(asset.hull_verts, float) * s) @ C.qmat(quat).T
    xy = V[:, :2] - V[:, :2].mean(0)
    ev, evec = np.linalg.eigh(np.cov(xy.T) + 1e-12 * np.eye(2))
    ax = evec[:, -1]
    yaw = float(np.arctan2(ax[1], ax[0]))
    u = xy @ ax
    v = xy @ np.r_[-ax[1], ax[0]]
    e = np.r_[u.max() - u.min(), v.max() - v.min(), V[:, 2].max() - V[:, 2].min()]
    com = C.qmat(quat) @ (np.asarray(asset.com) * s)
    return e, yaw, float((com[2] - V[:, 2].min()) / max(e[2], 1e-6)), V


def patches(mA, tA, dz, mB, tB, zc, comxy, extA):
    """(4, N, N) float16: local B top, local A bottom (1 cm cells, centred on A's COM), coarse B top, coarse A
    bottom (window 1.25 x A's largest xy extent). Heights relative to the contact plane: local / 5 cm, coarse /
    window; empty B -> -2 (resp. -1), empty A -> +2 (resp. +1)."""
    out = np.zeros((4, PATCH_N, PATCH_N), np.float32)
    g = (np.arange(PATCH_N) + 0.5) / PATCH_N - 0.5
    for j, (w, norm, lim) in enumerate(((LOCAL_CELL * PATCH_N, 0.05, 2.0), (max(1.25 * extA, 0.04), None, 1.0))):
        X, Y = np.meshgrid(comxy[0] + g * w, comxy[1] + g * w, indexing='ij')
        xy = np.c_[X.ravel(), Y.ravel()]
        zb = mB.lookup('top', C._to_local(xy, 0.0, tB)) + tB[2]
        za = mA.lookup('bot', C._to_local(xy, 0.0, tA)) + tA[2] - dz
        n = norm if norm is not None else w
        b = np.where(np.isfinite(zb), np.clip((zb - zc) / n, -lim, lim), -lim)
        a = np.where(np.isfinite(za), np.clip((za - zc) / n, -lim, lim), lim)
        out[2 * j] = b.reshape(PATCH_N, PATCH_N)
        out[2 * j + 1] = a.reshape(PATCH_N, PATCH_N)
    return out.astype(np.float16)


def row_features(top_id, s_t, top_pose0, base_id, s_b, base_pose0, want_patch=True):
    """Analytic score of the proposal plus learned-model inputs. -> (dict of scalars, patch or None, tilt8)."""
    from .sim import get_asset
    RA, tA = C.pose_to_maps_frame(top_pose0)
    RB, tB = C.pose_to_maps_frame(base_pose0)
    mA = C.maps_for(top_id, RA, s_t, cache=False)
    mB = C.maps_for(base_id, RB, s_b, cache=False)
    s = C.score_maps(mA, 0.0, tA, mB, 0.0, tB)
    aA, aB = get_asset(top_id), get_asset(base_id)
    eA = np.sort((np.asarray(aA.bbox_max) - aA.bbox_min) * s_t)[::-1]
    eB = np.sort((np.asarray(aB.bbox_max) - aB.bbox_min) * s_b)[::-1]
    sizeA = float(eA[0])
    f = dict(stands_score=s['stands_score'], tilt_min=s['tilt_min'],
             top_min=float(np.min(s['top_tilt'])), floor_min=float(np.min(s['floor_tilt'])),
             contact_frac=s['contact_frac'], log_area=float(np.log(s['contact_area'] + 1e-6)),
             h_rel=float(s['h_com'] / sizeA) if np.isfinite(s['h_com']) else 0.0,
             sd_rel=float(np.clip(s['sd_top'] / sizeA, -2, 2)) if np.isfinite(s['sd_top']) else -2.0,
             n_tips=float(s.get('n_tips', 0)), tip_deg=float(s.get('tip_deg', 0.0)), on_floor=float(s['on_floor']),
             log_mA=float(np.log(mA.mass)), log_mB=float(np.log(mB.mass)), log_ratio=float(np.log(mA.mass / mB.mass)),
             log_eA0=np.log(eA[0]), log_eA1=np.log(eA[1]), log_eA2=np.log(eA[2]),
             log_eB0=np.log(eB[0]), log_eB1=np.log(eB[1]), log_eB2=np.log(eB[2]),
             dz_rel=float(np.clip(s['dz'] / sizeA, -1, 1)) if np.isfinite(s['dz']) else 1.0)
    P = None
    if want_patch:
        comxy = np.r_[C._to_world(mA.com[None, :2], 0.0, tA)[0]]
        zc = s.get('contact_z', np.nan)
        dz = s['dz'] if np.isfinite(s['dz']) else 0.0
        if not np.isfinite(zc):
            zc = mA.z_lo + tA[2] - dz
        xyA = mA.cells('bot')[:, :2]
        extA = float((xyA.max(0) - xyA.min(0)).max() + mA.cell)
        P = patches(mA, tA, dz, mB, tB, zc, comxy, extA)
    return f, P, np.asarray(s['tilt'], np.float32)


def _feat_job(chunk):
    rows, want_patch = chunk
    out, pats = [], []
    for r in rows:
        t0 = time.perf_counter()
        try:
            f, P, tilt = row_features(r['top_id'], r['top_scale'], np.asarray(r['top_pose0']), r['base_id'],
                                      r['base_scale'], np.asarray(r['base_pose0']), want_patch)
            f['ok'] = True
            f['pred_tilt8'] = tilt.tolist()
            if r.get('stacked') and r.get('top_pose') is not None:      # analytic tilt from the settled poses
                s2 = C.score_poses(r['top_id'], r['top_scale'], np.asarray(r['top_pose']), r['base_id'],
                                   r['base_scale'], np.asarray(r['base_pose']))
                f['settled_tilt_min'] = s2['tilt_min']
                f['settled_tilt8'] = np.asarray(s2['tilt'], np.float32).tolist()
                f['settled_stands'] = s2['stands_score']
        except Exception as e:
            f, P = dict(ok=False, error=f'{type(e).__name__}: {e}'[:200]), None
        f['feat_s'] = time.perf_counter() - t0
        f['trial_id'] = r['trial_id']
        out.append(f)
        pats.append(P if P is not None else np.zeros((4, PATCH_N, PATCH_N), np.float16))
    C._MAP_CACHE.clear()
    from . import sim as S
    S.clear_cache()
    return out, np.stack(pats) if want_patch else None


def load_pairs_sample(n, seed=0):
    cols = ['trial_id', 'split', 'mode', 'scheme', 'base_id', 'top_id', 'base_cat', 'top_cat', 'base_scale',
            'top_scale', 'base_pose0', 'top_pose0', 'base_pose', 'top_pose', 'stacked', 'outcome', 'tilt_min_deg',
            'tilt_crit_deg', 'tilt_static0', 'top_below_rim', 'patch_is_cavity', 'analytic_min_deg', 'top_min_z',
            'base_rest_idx', 'base_yaw', 'top_rest_idx', 'rel_pose', 'base_is_upright']
    files = sorted(glob.glob(str(PAIRS / 'pairs_*.parquet')))
    rng = np.random.default_rng(seed)
    files = list(rng.permutation(files))
    per = max(1, int(np.ceil(n / len(files) * 1.05)))
    dfs, tot = [], 0
    for f in files:
        d = pd.read_parquet(f, columns=cols)
        d = d[d.base_pose0.notna() & d.top_pose0.notna()]
        dfs.append(d.sample(min(per, len(d)), random_state=int(rng.integers(1 << 30))))
        tot += len(dfs[-1])
        if tot >= n:
            break
    return pd.concat(dfs, ignore_index=True).head(n)


def cmd_features(a):
    import multiprocessing as mp
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = load_pairs_sample(a.n, a.seed)
    print(f'{len(df)} rows sampled in {time.time() - t0:.0f}s; modes {df["mode"].value_counts().to_dict()}', flush=True)
    recs = df.to_dict('records')
    chunks = [(recs[i:i + 200], True) for i in range(0, len(recs), 200)]
    feats, pats = [], []
    ctx = mp.get_context('spawn')
    with ctx.Pool(a.workers, maxtasksperchild=20) as pool:
        for i, (f, P) in enumerate(pool.imap(_feat_job, chunks)):
            feats += f
            pats.append(P)
            if (i + 1) % 10 == 0:
                print(f'{len(feats)}/{len(recs)} rows {time.time() - t0:.0f}s', flush=True)
    F = pd.DataFrame(feats)
    meta = df.drop(columns=['base_pose', 'top_pose', 'rel_pose'])
    meta['tilt_crit_deg'] = [None if v is None else list(v) for v in meta.tilt_crit_deg]
    D = pd.concat([meta.reset_index(drop=True), F.drop(columns=['trial_id'])], axis=1)
    D.to_parquet(OUT / 'features.parquet', index=False)
    np.save(OUT / 'patches.npy', np.concatenate(pats))
    print(f'features: {len(D)} rows, ok {D.ok.sum()}, {time.time() - t0:.0f}s -> {OUT}', flush=True)


# ================================================================================================
# unseen-object pair groups

def scan_ids():
    idx = pd.read_csv(DATA / 'scans' / 'index.csv')
    return [a for a in idx.anno_id if not a.startswith('scan_u_')]


def _rest_and_surface(gen, anno, rng):
    from .gen_pairs import choose_rest
    g = gen._geom(anno)
    if g is None or not g['rest_poses']:
        return None
    ri, _ = choose_rest(rng, g['rest_poses'])
    pats = [p for p in g['patches'][ri] if p.reachable]
    area = max([p.area for p in pats], default=0.0)
    return ri, float(np.sqrt(area)) if area > 0 else 0.0


def build_groups(n=150, seed=0):
    """Pair groups of unseen objects: ss (scan on scan), sp (scan on PartNet), ps (PartNet on scan), plus pp
    (the first n frozen held-out PartNet pairs of MODEL.md). Base at scale 1, rest pose drawn as the generator does
    (upright w.p. 0.5), random yaw; top = one of 24 candidates drawn with the generator's size-compatibility weight.
    PartNet objects come from the val / test split (never seen by fm2)."""
    from .eval_placement import _gen
    from .gen_pairs import compat_weight, load_asset_table
    gen = _gen()
    rng = np.random.default_rng(seed)
    scans = scan_ids()
    tab = load_asset_table()
    held = tab[tab.split.isin(['val', 'test'])]
    cats = sorted(held.category.unique())
    by_cat = {c: held.anno_id.values[held.category.values == c] for c in cats}
    from .sim import get_asset

    def ext(a):
        x = get_asset(a)
        return (np.asarray(x.bbox_max) - x.bbox_min)

    def draw_partnet():
        c = cats[rng.integers(len(cats))]
        return str(by_cat[c][rng.integers(len(by_cat[c]))])

    rows = []
    for grp, base_src, top_src in (('ss', 'scan', 'scan'), ('sp', 'partnet', 'scan'), ('ps', 'scan', 'partnet')):
        got, tries = 0, 0
        while got < n and tries < 20 * n:
            tries += 1
            b = scans[rng.integers(len(scans))] if base_src == 'scan' else draw_partnet()
            rs = _rest_and_surface(gen, b, rng)
            if rs is None:
                continue
            ri, bsurf = rs
            st = gen.base_state(b, ri, 4)
            if not st['rested']:
                continue
            if bsurf <= 0:
                V = ext(b)
                bsurf = 0.3 * float(np.sqrt(V[0] * V[1]))
            cands = [scans[rng.integers(len(scans))] if top_src == 'scan' else draw_partnet() for _ in range(24)]
            w = np.array([compat_weight(ext(c), bsurf, 1.0) for c in cands])
            t = cands[int(rng.choice(len(w), p=w / w.sum()))]
            if gen._geom(t) is None:
                continue
            rows.append(dict(group=grp, base_id=b, top_id=t, base_rest_idx=int(ri), base_si=4, base_scale=1.0,
                             top_scale=1.0, base_yaw=float(rng.uniform(0, 2 * np.pi)),
                             base_cat=get_asset(b).category, top_cat=get_asset(t).category))
            got += 1
    pp = pd.read_parquet(DATA / 'runs' / 'eval_pairs_n300_s0' / 'pairs.parquet').head(n)
    pp = pp.assign(group='pp', orig_pair_idx=pp.pair_idx)
    df = pd.concat([pd.DataFrame(rows), pp[['group', 'base_id', 'top_id', 'base_rest_idx', 'base_si', 'base_scale',
                                            'top_scale', 'base_yaw', 'base_cat', 'top_cat', 'orig_pair_idx']]],
                   ignore_index=True)
    df['pair_idx'] = np.arange(len(df))
    return df


def cmd_pairs(a):
    OUT.mkdir(parents=True, exist_ok=True)
    df = build_groups(a.n, a.seed)
    df.to_parquet(OUT / 'groups.parquet', index=False)
    print(df.group.value_counts().to_dict())
    print(df.groupby('group')[['base_cat', 'top_cat']].agg(lambda s: s.value_counts().head(4).to_dict()))


# ================================================================================================
# proposals: contact score, retrieval

def _base_pose(gen, p):
    from .gen_pairs import yaw_about_z
    st = gen.base_state(str(p['base_id']), int(p['base_rest_idx']), int(p['base_si']))
    return yaw_about_z(st['pose'], float(p['base_yaw']))


def _contact_job(args):
    p, k, seed = args[:3]
    learned = len(args) > 3 and args[3]
    import torch
    torch.set_num_threads(1)
    from .eval_placement import _gen
    gen = _gen()
    t0 = time.perf_counter()
    try:
        bp = _base_pose(gen, p)
        g = gen._geom(str(p['base_id']))
        rq = g['rest_poses'][int(p['base_rest_idx'])].quat
        scorer = C.learned_scorer(str(p['top_id']), float(p['top_scale']), str(p['base_id']), float(p['base_scale']),
                                  bp) if learned else None
        poses, sc, info = C.propose(str(p['top_id']), float(p['top_scale']), str(p['base_id']),
                                    float(p['base_scale']), bp, rq, k=k, rng=np.random.default_rng([seed, p['pair_idx']]),
                                    scorer=scorer)
        return p['pair_idx'], poses, sc, time.perf_counter() - t0, info['n_cands']
    except Exception as e:
        import traceback
        traceback.print_exc()
        return p['pair_idx'], None, None, time.perf_counter() - t0, str(e)


def retrieval_index(feats):
    """Stacked, non-perturb, train-split rows of the feature table with their transferable placement."""
    d = feats[feats.stacked & (feats['mode'] != 'perturb') & (feats.split == 'train') & feats.ok].copy()
    return d


def _desc_from_pose(asset, quat, s):
    e, yaw, ch, V = posed_box(asset, quat, s)
    return np.r_[np.log(np.maximum(e, 1e-3)), ch], yaw, e, V


def build_retrieval_table(n=20000, seed=1):
    """Descriptors of base and top (in their poses of a stacked training trial) and the placement in base-normalised
    coordinates: top COM offset from the centre of the base's xy box along / across the base's long axis divided by
    the base's extents, top long-axis yaw relative to the base's long axis."""
    from .sim import get_asset
    df = load_pairs_sample(int(n * 4), seed)
    df = df[df.stacked & (df['mode'] != 'perturb') & (df.split == 'train') & (df.top_min_z > 0.005)].head(n)
    rows = []
    for r in df.itertuples(index=False):
        try:
            aB, aA = get_asset(r.base_id), get_asset(r.top_id)
            bp, tp = np.asarray(r.base_pose), np.asarray(r.top_pose)
            dB, yB, eB, VB = _desc_from_pose(aB, bp[3:], r.base_scale)
            dA, yA, eA, VA = _desc_from_pose(aA, tp[3:], r.top_scale)
            cB = (VB[:, :2].max(0) + VB[:, :2].min(0)) / 2 + bp[:2]
            comA = tp[:3] + C.qmat(tp[3:]) @ (np.asarray(aA.com) * r.top_scale)
            off = C.rot2(-yB) @ (comA[:2] - cB)
            rows.append(dict(trial_id=r.trial_id, base_id=r.base_id, top_id=r.top_id, base_cat=r.base_cat,
                             top_cat=r.top_cat, dB=dB, dA=dA, off_u=off[0] / max(eB[0], 1e-3),
                             off_v=off[1] / max(eB[1], 1e-3), ryaw=float(np.angle(np.exp(1j * (yA - yB)))),
                             tilt_min=r.tilt_min_deg))
        except Exception:
            continue
    T = pd.DataFrame(rows)
    T.to_pickle(OUT / 'retrieval_table.pkl')
    return T


def retrieval_propose(T, top_id, s_t, base_id, s_b, base_pose7, base_rest_quat, k=8, exclude_cats=()):
    """Nearest stacked training trials by [base descriptor, top descriptor in one of its rest poses]; re-use
    their normalised placements on the new pair, dropped to contact. -> (k, 7) world resting guesses."""
    from .sim import get_asset
    aB, aA = get_asset(base_id), get_asset(top_id)
    bp = np.asarray(base_pose7, float)
    dB, yB, eB, VB = _desc_from_pose(aB, bp[3:], s_b)
    cB = (VB[:, :2].max(0) + VB[:, :2].min(0)) / 2 + bp[:2]
    dA_desc = C.describe(top_id)
    TB = np.stack(T.dB.values)
    TA = np.stack(T.dA.values)
    best = []
    for r in dA_desc['rest'][:6]:
        dA, yA, eA, VA = _desc_from_pose(aA, r['quat'], s_t)
        dist = np.linalg.norm(TB[:, :3] - dB[:3], axis=1) + np.linalg.norm(TA[:, :3] - dA[:3], axis=1) \
            + 0.5 * np.abs(TB[:, 3] - dB[3]) + 0.5 * np.abs(TA[:, 3] - dA[3])
        best += [(float(dist[i]), int(i), r, yA) for i in np.argsort(dist)[:k]]
    best.sort(key=lambda x: x[0])
    RB, tB = C.pose_to_maps_frame(bp)
    mB = C.maps_for(base_id, RB, s_b)
    poses, used = [], set()
    for dist, i, r, yA in best:
        if i in used:
            continue
        used.add(i)
        t = T.iloc[i]
        yaw = yB + t.ryaw - yA                     # rotate the rest pose so its long axis keeps the stored relation
        mA = r['maps'].scaled(s_t)
        xy = cB + C.rot2(yB) @ np.r_[t.off_u * eB[0], t.off_v * eB[1]]
        cxy = C._to_world(mA.com[None, :2], yaw, np.zeros(3))[0]
        tA = np.r_[xy - cxy, mB.z_hi + tB[2] - mA.z_lo + 0.05]
        s = C.score_maps(mA, yaw, tA, mB, 0.0, tB, max_tips=0)
        z = s['pose_z'] if np.isfinite(s['pose_z']) else tA[2]
        poses.append(np.r_[tA[:2], z, C.qmul(C.qyaw(yaw), r['quat'])])
        if len(poses) == k:
            break
    return np.array(poses)


def _retr_job(args):
    p, k = args
    from .eval_placement import _gen
    gen = _gen()
    T = _retr_job.T
    try:
        bp = _base_pose(gen, p)
        rq = gen._geom(str(p['base_id']))['rest_poses'][int(p['base_rest_idx'])].quat
        return p['pair_idx'], retrieval_propose(T, str(p['top_id']), float(p['top_scale']), str(p['base_id']),
                                                float(p['base_scale']), bp, rq, k=k)
    except Exception as e:
        print('retrieval error', p['pair_idx'], e, flush=True)
        return p['pair_idx'], None


def _retr_init():
    _retr_job.T = pd.read_pickle(OUT / 'retrieval_table.pkl')


def cmd_sims(a):
    import multiprocessing as mp
    from .eval_placement import base_poses, run_jobs, sample_model
    groups = pd.read_parquet(OUT / 'groups.parquet')
    recs = groups.to_dict('records')
    k = a.k
    sims_file = OUT / f'sims_k{k}.parquet'
    done = pd.read_parquet(sims_file) if sims_file.exists() else pd.DataFrame()
    have = set(done.method) if len(done) else set()
    methods = a.methods.split(',')
    ctx = mp.get_context('spawn')
    jobs = []
    t0 = time.time()
    if 'contact' in methods and 'contact' not in have:
        props, timing = {}, []
        with ctx.Pool(a.workers) as pool:
            for pi, poses, sc, dt, nc in pool.imap_unordered(_contact_job, [(p, k, a.seed) for p in recs]):
                timing.append(dict(pair_idx=pi, propose_s=dt, n_cands=nc))
                if poses is not None and len(poses):
                    props[pi] = poses
        pd.DataFrame(timing).to_parquet(OUT / 'contact_propose_timing.parquet', index=False)
        print(f'contact proposals for {len(props)}/{len(recs)} pairs in {time.time() - t0:.0f}s', flush=True)
        jobs += [dict(pair=p, method='contact', seed=a.seed, k=len(props[p['pair_idx']]), proposals=props[p['pair_idx']],
                      gap=0.004) for p in recs if p['pair_idx'] in props]
    if 'contact_learned' in methods and 'contact_learned' not in have:
        props, timing = {}, []
        with ctx.Pool(a.workers) as pool:
            for pi, poses, sc, dt, nc in pool.imap_unordered(_contact_job, [(p, k, a.seed, True) for p in recs]):
                timing.append(dict(pair_idx=pi, propose_s=dt, n_cands=nc))
                if poses is not None and len(poses):
                    props[pi] = poses
        pd.DataFrame(timing).to_parquet(OUT / 'contact_learned_propose_timing.parquet', index=False)
        print(f'learned contact proposals for {len(props)}/{len(recs)} pairs in {time.time() - t0:.0f}s', flush=True)
        jobs += [dict(pair=p, method='contact_learned', seed=a.seed, k=len(props[p['pair_idx']]),
                      proposals=props[p['pair_idx']], gap=0.004) for p in recs if p['pair_idx'] in props]
    if 'retrieval' in methods and 'retrieval' not in have:
        if not (OUT / 'retrieval_table.pkl').exists():
            T = build_retrieval_table(a.n_retr)
            print(f'retrieval table {len(T)} rows', flush=True)
        props = {}
        with ctx.Pool(a.workers, initializer=_retr_init) as pool:
            for pi, poses in pool.imap_unordered(_retr_job, [(p, k) for p in recs]):
                if poses is not None and len(poses):
                    props[pi] = poses
        print(f'retrieval proposals for {len(props)} pairs, {time.time() - t0:.0f}s', flush=True)
        jobs += [dict(pair=p, method='retrieval', seed=a.seed, k=len(props[p['pair_idx']]),
                      proposals=props[p['pair_idx']], gap=0.004) for p in recs if p['pair_idx'] in props]
    for m in ('guided', 'random'):
        if m in methods and m not in have:
            jobs += [dict(pair=p, method=m, seed=a.seed, k=k) for p in recs if p['group'] != 'pp']
    fm_todo = [m for m in methods if m.startswith('fm') and m not in have]
    if fm_todo:
        import torch
        from .dataset import CloudBank
        from .model import load_net
        flow, ck = load_net(DATA / 'runs' / 'fm2' / 'flow.pt')
        bank = CloudBank(device='cuda', dtype=torch.float32)
        bposes = base_poses(groups)
        cfg = dict(fm=(None, 1.0), fm_hi=(25.0, 2.0))
        for i, m in enumerate(fm_todo):
            cond, w = cfg[m]
            sel = groups[groups.group != 'pp'].reset_index(drop=True)
            selb = bposes[groups.group.values != 'pp']
            pr = sample_model(flow, bank, sel, selb, k, cond, w, 50, seed=a.seed + 1000 * (i + 1))
            jobs += [dict(pair=p, method=m, seed=a.seed, k=k, proposals=pr[j], gap=0.004)
                     for j, p in enumerate(sel.to_dict('records'))]
        del flow, bank
        torch.cuda.empty_cache()
        print(f'fm samples {fm_todo}, {time.time() - t0:.0f}s', flush=True)
    if jobs:
        new = run_jobs(jobs, a.workers, 'sims')
        new = new.drop(columns=[c for c in ('traceback',) if c in new.columns])
        done = pd.concat([done, new], ignore_index=True) if len(done) else new
        done.to_parquet(sims_file, index=False)
    print(f'sims: {len(done)} rows, {time.time() - t0:.0f}s -> {sims_file}', flush=True)


def cmd_simfeatures(a):
    """Analytic score (+ patches for the learned model) of every simulated proposal in sims_k<k>.parquet."""
    import multiprocessing as mp
    sims = pd.read_parquet(OUT / f'sims_k{a.k}.parquet')
    sims = sims[sims.top_pose0.notna() & sims.base_pose0.notna()].reset_index(drop=True)
    sims['trial_id'] = [f'{m}-{p}-{k}' for m, p, k in zip(sims.method, sims.pair_idx, sims.k)]
    recs = sims.to_dict('records')
    ctx = mp.get_context('spawn')
    feats, pats = [], []
    t0 = time.time()
    with ctx.Pool(a.workers) as pool:
        for f, P in pool.imap(_feat_job, [(recs[i:i + 100], True) for i in range(0, len(recs), 100)]):
            feats += f
            pats.append(P)
    F = pd.DataFrame(feats)
    D = pd.concat([sims[['trial_id', 'pair_idx', 'method', 'k', 'stacked', 'outcome', 'tilt_min_deg', 'tilt_crit_deg',
                         'base_id', 'top_id', 'top_min_z']].reset_index(drop=True), F.drop(columns=['trial_id'])], axis=1)
    D.to_parquet(OUT / f'sim_features_k{a.k}.parquet', index=False)
    np.save(OUT / f'sim_patches_k{a.k}.npy', np.concatenate(pats))
    print(f'sim features {len(D)} rows in {time.time() - t0:.0f}s', flush=True)


# ================================================================================================
# fm2's outcome predictor on the same rows (for comparison)

def cmd_predscore(a):
    import torch
    from .dataset import CloudBank
    from .eval_placement import score_rows
    from .model import load_net
    pred, _ = load_net(DATA / 'runs' / 'fm2' / 'pred.pt')
    bank = CloudBank(device='cuda', dtype=torch.float32)
    F = pd.read_parquet(OUT / 'features.parquet', columns=['trial_id', 'base_id', 'top_id', 'base_scale', 'top_scale',
                                                            'base_pose0', 'top_pose0'])
    F = score_rows(pred, bank, F)
    F[['trial_id', 'p_pred', 'tilt_pred']].to_parquet(OUT / 'features_fm2pred.parquet', index=False)
    S = pd.read_parquet(OUT / f'sims_k{a.k}.parquet')
    S = score_rows(pred, bank, S)
    S.to_parquet(OUT / f'sims_k{a.k}_fm2pred.parquet', index=False)
    print('fm2 predictor scored', len(F), len(S))


# ================================================================================================
# report

def _ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def _frac(k, n):
    return f'{k}/{n} ({100 * k / max(n, 1):.1f}%)'


def method_table(sims, groups, methods, k):
    from .eval_placement import CLEAR_Z
    rows = []
    for grp in ('pp', 'ss', 'sp', 'ps'):
        for m in methods:
            d = sims[(sims.group == grp) & (sims.method == m) & (sims.k < k)].copy()
            if not len(d):
                continue
            d['stacked'] = d.stacked.fillna(False).astype(bool)
            per = d.groupby('pair_idx').stacked.mean()
            lo, hi = _ci(per.values)
            succ = d[d.stacked]
            clear = d.stacked & (d.top_min_z.fillna(-1) >= CLEAR_Z)
            rows.append(dict(group=grp, method=m, n_pairs=d.pair_idx.nunique(), n=len(d), stacked=int(d.stacked.sum()),
                             rate=d.stacked.mean(), ci_lo=lo, ci_hi=hi,
                             any_k=int(d.groupby('pair_idx').stacked.any().sum()),
                             clear=int(clear.sum()), tilt_med=float(succ.tilt_min_deg.median()) if len(succ) else np.nan,
                             gain_med=float(succ.height_gain.median()) if len(succ) else np.nan))
    return pd.DataFrame(rows)


def paired_diff(sims, grp, m1, m2, k, n_boot=2000):
    d = sims[(sims.group == grp) & (sims.k < k)]
    a = d[d.method == m1].groupby('pair_idx').stacked.mean()
    b = d[d.method == m2].groupby('pair_idx').stacked.mean()
    j = a.index.intersection(b.index)
    x = (a[j] - b[j]).values.astype(float)
    lo, hi = _ci(x, n_boot)
    return float(x.mean()), lo, hi, len(j)


def cmd_report(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .contact_train import auroc
    FIG.mkdir(parents=True, exist_ok=True)
    R = {}
    lines = []
    P = lines.append
    # ---------------- step 2a: stored trials
    F = pd.read_parquet(OUT / 'features.parquet')
    F = F[F.ok.fillna(False).astype(bool)].copy()
    if (OUT / 'features_fm2pred.parquet').exists():
        F = F.merge(pd.read_parquet(OUT / 'features_fm2pred.parquet'), on='trial_id', how='left')
    if (OUT / 'features_scored.parquet').exists():
        F = F.merge(pd.read_parquet(OUT / 'features_scored.parquet'), on='trial_id', how='left')
    F['y'] = F.stacked.astype(bool)
    F['tilt_true'] = np.where(F.tilt_static0.fillna(True).astype(bool), F.tilt_min_deg, 0.0)
    tr = F.split == 'train'
    grid = np.linspace(-20, 20, 81)
    thr = float(grid[np.argmax([((F.stands_score[tr] > t) == F.y[tr]).mean() for t in grid])])
    R['threshold_deg'] = thr
    F['pred'] = F.stands_score > thr
    F['flat'] = F.contact_frac >= 0.3
    F['nestlike'] = F['mode'] == 'nest'

    def row(name, d):
        st = d.y.values
        out = dict(group=name, n=len(d), stacked=int(d.y.sum()), auroc=auroc(d.y, d.stands_score),
                   correct=int((d.pred == d.y).sum()), acc=float((d.pred == d.y).mean()))
        if 'p_pred' in d and d.p_pred.notna().any():
            out['auroc_fm2pred'] = auroc(d.y[d.p_pred.notna()], d.p_pred.dropna())
        if st.sum() > 5:
            t, p = d.tilt_true.values[st], d.tilt_min.values[st]
            out.update(n_tilt=int(st.sum()), tilt_r=float(np.corrcoef(t, p)[0, 1]), tilt_mae=float(np.median(np.abs(t - p))))
            if 'settled_tilt_min' in d:
                q = d.settled_tilt_min.values[st]
                ok = np.isfinite(q)
                out.update(settled_r=float(np.corrcoef(t[ok], q[ok])[0, 1]), settled_mae=float(np.median(np.abs(t[ok] - q[ok]))))
            if 'analytic_min_deg' in d:
                q = d.analytic_min_deg.values[st]
                ok = np.isfinite(q)
                out.update(simcontact_r=float(np.corrcoef(t[ok], q[ok])[0, 1]),
                           simcontact_mae=float(np.median(np.abs(t[ok] - q[ok]))))
        return out

    held = F.split.isin(['val', 'test'])
    T = [row('all rows', F), row('train split', F[tr]), row('val + test (held-out objects)', F[held])]
    for m in ('guided', 'random', 'nest', 'perturb'):
        T.append(row(f'held-out, mode {m}', F[held & (F['mode'] == m)]))
    T.append(row('all, flat contact (>=30% of bottom touches)', F[F.flat]))
    T.append(row('all, non-flat contact', F[~F.flat]))
    T.append(row('all, nest mode (dropped into a cavity)', F[F.nestlike]))
    T.append(row('all, curved bottom (<5% of bottom cells touch)', F[F.contact_frac < 0.05]))
    T.append(row('all, top tipped in the model before resting', F[F.n_tips > 0]))
    T.append(row('all, cavity support patch', F[F.patch_is_cavity.fillna(False).astype(bool)]))
    T2a = pd.DataFrame(T)
    T2a.to_csv(OUT / 'table_step2a.csv', index=False)
    cats = [row(c, F[F.top_cat == c]) for c in sorted(F.top_cat.unique())]
    Tcat_top = pd.DataFrame(cats).sort_values('n', ascending=False)
    Tcat_top.to_csv(OUT / 'table_step2a_topcat.csv', index=False)
    Tcat_base = pd.DataFrame([row(c, F[F.base_cat == c]) for c in sorted(F.base_cat.unique())]).sort_values('n', ascending=False)
    Tcat_base.to_csv(OUT / 'table_step2a_basecat.csv', index=False)
    # failure analysis: confident errors
    fp = F[F.pred & ~F.y]
    fn = F[~F.pred & F.y]
    R['fp_outcomes'] = fp.outcome.value_counts().to_dict()
    R['fp_n'] = len(fp)
    R['fn_n'] = len(fn)
    R['fp_flat_share'] = float(fp.flat.mean())
    R['fn_tipped_share'] = float((fn.n_tips > 0).mean())
    R['fn_mode'] = fn['mode'].value_counts().to_dict()
    R['fp_mode'] = fp['mode'].value_counts().to_dict()
    R['fn_nestlike'] = float(fn.nestlike.mean())
    R['fp_curved'] = float((fp.contact_frac < 0.05).mean())
    # ---------------- step 1 / 4 / 5: simulated groups
    groups = pd.read_parquet(OUT / 'groups.parquet')
    sims = pd.read_parquet(OUT / f'sims_k{a.k}.parquet')
    sims = sims.merge(groups[['pair_idx', 'group', 'orig_pair_idx']], on='pair_idx', how='left')
    sims['stacked'] = sims.stacked.fillna(False).astype(bool)
    # PartNet held-out reference from MODEL.md's eval (same first 150 pairs, first K proposals)
    ref = pd.read_parquet(DATA / 'runs' / 'fm2' / 'eval' / 'sims_scored.parquet')
    ref = ref[(ref.pair_idx < len(groups[groups.group == 'pp'])) & ref.method.isin(['guided', 'random', 'fm', 'fm_hi'])]
    ref = ref.merge(groups[groups.group == 'pp'][['pair_idx', 'orig_pair_idx']].rename(
        columns={'pair_idx': 'new_idx'}), left_on='pair_idx', right_on='orig_pair_idx', how='inner')
    ref = ref.assign(pair_idx=ref.new_idx, group='pp').drop(columns=['new_idx'])
    ref['stacked'] = ref.stacked.fillna(False).astype(bool)
    allsims = pd.concat([sims, ref[[c for c in ref.columns if c in sims.columns]]], ignore_index=True)
    methods = [m for m in ['contact', 'contact_learned', 'retrieval', 'guided', 'random', 'fm', 'fm_hi']
               if m in set(allsims.method)]
    MT = method_table(allsims, groups, methods, a.k)
    MT.to_csv(OUT / 'table_methods.csv', index=False)
    diffs = []
    for grp in ('pp', 'ss', 'sp', 'ps'):
        for m2 in ('guided', 'fm', 'fm_hi', 'random', 'retrieval', 'contact_learned'):
            if m2 not in methods:
                continue
            d = paired_diff(allsims, grp, 'contact', m2, a.k)
            diffs.append(dict(group=grp, comparison=f'contact - {m2}', diff=d[0], lo=d[1], hi=d[2], n_pairs=d[3]))
    D = pd.DataFrame(diffs)
    D.to_csv(OUT / 'table_diffs.csv', index=False)
    # ---------------- step 2b: analytic score on the simulated proposals
    S2 = None
    if (OUT / f'sim_features_k{a.k}.parquet').exists():
        S2 = pd.read_parquet(OUT / f'sim_features_k{a.k}.parquet')
        S2 = S2[S2.ok.fillna(False).astype(bool)].merge(groups[['pair_idx', 'group']], on='pair_idx', how='left')
        if (OUT / f'sims_k{a.k}_fm2pred.parquet').exists():
            fp2 = pd.read_parquet(OUT / f'sims_k{a.k}_fm2pred.parquet', columns=['pair_idx', 'method', 'k', 'p_pred'])
            S2 = S2.merge(fp2, on=['pair_idx', 'method', 'k'], how='left')
        S2['y'] = S2.stacked.fillna(False).astype(bool)
        S2['tilt_true'] = S2.tilt_min_deg.fillna(0)
        S2['pred'] = S2.stands_score > thr
        S2['flat'] = S2.contact_frac >= 0.3
        S2['top_below_rim'] = 0.0
        S2['mode'] = S2.method
        rows2 = [row(f'group {g}', S2[S2.group == g]) for g in ('pp', 'ss', 'sp', 'ps')]
        rows2.append(row('scan groups (ss+sp+ps)', S2[S2.group != 'pp']))
        rows2.append(row('scan groups, flat contact', S2[(S2.group != 'pp') & S2.flat]))
        rows2.append(row('scan groups, non-flat contact', S2[(S2.group != 'pp') & ~S2.flat]))
        for m in methods:
            rows2.append(row(f'scan groups, proposals from {m}', S2[(S2.group != 'pp') & (S2.method == m)]))
        T2b = pd.DataFrame(rows2)
        T2b.to_csv(OUT / 'table_step2b.csv', index=False)
        # ranking: the proposal each scorer puts first among a method's 8 simulated proposals
        if (OUT / 'sim_scored_contact.parquet').exists():
            L = pd.read_parquet(OUT / 'sim_scored_contact.parquet', columns=['trial_id', 'p_patch'])
            S2 = S2.merge(L, on='trial_id', how='left')
        S2['an_rank'] = S2.stands_score + 0.01 * S2.tilt_min
        rk = []
        for (g, m), d in S2.groupby(['group', 'method']):
            r_ = dict(group=g, method=m, n_pairs=d.pair_idx.nunique(), first=int(d[d.k == 0].y.sum()),
                      any=int(d.groupby('pair_idx').y.any().sum()))
            for col, nm in (('an_rank', 'analytic'), ('p_pred', 'fm2_predictor'), ('p_patch', 'learned')):
                if col in d and d[col].notna().any():
                    top = d.loc[d.groupby('pair_idx')[col].idxmax().dropna()]
                    r_[f'top1_{nm}'] = int(top.y.sum())
            rk.append(r_)
        RK = pd.DataFrame(rk)
        RK.to_csv(OUT / 'table_rank_top1.csv', index=False)
        print(RK.to_string())
    (OUT / 'report.json').write_text(json.dumps(R, indent=1, default=float))
    # ---------------- figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    h = F[held & F.y]
    ax[0].hexbin(h.tilt_true, h.tilt_min, gridsize=30, cmap='Blues', mincnt=1, bins='log')
    ax[0].plot([0, 31], [0, 31], 'k--', lw=1)
    ax[0].set(xlabel='simulated min tilt (deg)', ylabel='contact model min tilt (deg)',
              title=f'PartNet held-out, proposal pose (n={len(h)})')
    ax[1].hexbin(h.tilt_true, h.settled_tilt_min, gridsize=30, cmap='Greens', mincnt=1, bins='log')
    ax[1].plot([0, 31], [0, 31], 'k--', lw=1)
    ax[1].set(xlabel='simulated min tilt (deg)', ylabel='contact model min tilt (deg)',
              title='same rows, from the settled pose')
    if S2 is not None:
        s = S2[(S2.group != 'pp') & S2.y]
        ax[2].hexbin(s.tilt_true, s.tilt_min, gridsize=30, cmap='Reds', mincnt=1, bins='log')
        ax[2].plot([0, 31], [0, 31], 'k--', lw=1)
        ax[2].set(xlabel='simulated min tilt (deg)', ylabel='contact model min tilt (deg)',
                  title=f'scan groups, simulated proposals (n={len(s)})')
    for x in ax:
        x.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / 'tilt_pred_vs_sim.png', dpi=100)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    gl = dict(pp='PartNet held-out\n(seen categories)', ss='scan on scan', sp='scan on PartNet', ps='PartNet on scan')
    cols = dict(contact='C0', contact_learned='C9', retrieval='C4', guided='C2', random='C7', fm='C1', fm_hi='C3')
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        d = MT[MT.method == m].set_index('group').reindex(list(gl))
        x = np.arange(len(gl)) + (i - (len(methods) - 1) / 2) * w
        ax.bar(x, d.rate * 100, w, color=cols[m], label=m,
               yerr=[(d.rate - d.ci_lo) * 100, (d.ci_hi - d.rate) * 100], capsize=2)
    ax.set_xticks(np.arange(len(gl)), list(gl.values()))
    ax.set_ylabel(f'stacked, single proposal (%), K={a.k}')
    ax.legend(ncol=len(methods), fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 1.12))
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / 'stacked_rate_by_method.png', dpi=100)
    plt.close(fig)
    # AUROC of the three scorers on each test set
    from .contact_train import auroc as _au
    hc = F.base_cat.isin(HOLDOUT_CATS) | F.top_cat.isin(HOLDOUT_CATS)
    sets = [('PartNet test split\n(held-out objects)', F[(F.split == 'test') & ~hc]),
            ('PartNet held-out\ncategories (val+test)', F[F.split.isin(['val', 'test']) & hc])]
    if S2 is not None:
        for g_, nm in (('ss', 'scan on scan'), ('sp', 'scan on PartNet'), ('ps', 'PartNet on scan')):
            sets.append((nm + '\n(simulated proposals)', S2[S2.group == g_]))
    AU = []
    for nm, d in sets:
        r_ = dict(set=nm.replace('\n', ' '), n=len(d), analytic=_au(d.y, d.stands_score))
        if 'p_patch' in d and d.p_patch.notna().all():
            r_['learned'] = _au(d.y, d.p_patch)
        if 'p_pred' in d and d.p_pred.notna().any():
            r_['fm2_predictor'] = _au(d.y[d.p_pred.notna()], d.p_pred.dropna())
        AU.append(r_)
    AU = pd.DataFrame(AU)
    AU.to_csv(OUT / 'table_auroc.csv', index=False)
    print(AU.to_string())
    fig, ax = plt.subplots(figsize=(11, 4))
    for i, (c, col) in enumerate((('analytic', 'C0'), ('learned', 'C9'), ('fm2_predictor', 'C1'))):
        if c in AU:
            ax.bar(np.arange(len(AU)) + (i - 1) * 0.25, AU[c], 0.25, color=col,
                   label=dict(analytic='analytic contact score (no training)', learned='learned contact model',
                              fm2_predictor="fm2's outcome predictor")[c])
    ax.set_xticks(np.arange(len(AU)), [nm for nm, _ in sets], fontsize=8)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel('AUROC, "stacked"')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / 'auroc_by_testset.png', dpi=100)
    plt.close(fig)
    lines.append('done')
    print(T2a.to_string())
    print(MT.to_string())
    print(D.to_string())
    if S2 is not None:
        print(T2b.to_string())
    print(json.dumps(R, indent=1, default=float))


def cmd_render(a):
    """A few contact-model placements on scans (settled poses from the simulation), rendered with Scene.render."""
    from PIL import Image
    from .sim import Placement, Scene
    groups = pd.read_parquet(OUT / 'groups.parquet')
    sims = pd.read_parquet(OUT / f'sims_k{a.k}.parquet').merge(groups[['pair_idx', 'group']], on='pair_idx')
    d = sims[(sims.method == 'contact') & (sims.group == 'ss') & sims.base_pose.notna()]
    rng = np.random.default_rng(3)
    ok = d[d.stacked.fillna(False).astype(bool) & (d.top_min_z > 0.02)].drop_duplicates('pair_idx')
    bad = d[~d.stacked.fillna(False).astype(bool)].drop_duplicates('pair_idx')
    pick = list(ok.iloc[rng.permutation(len(ok))[:6]].itertuples()) + list(bad.iloc[rng.permutation(len(bad))[:2]].itertuples())
    tiles = []
    for r in pick:
        sc = Scene([Placement(r.base_id, np.asarray(r.base_pose)[:3], np.asarray(r.base_pose)[3:], r.base_scale),
                    Placement(r.top_id, np.asarray(r.top_pose)[:3], np.asarray(r.top_pose)[3:], r.top_scale)])
        img = sc.render(width=420, height=360, camera=sc.auto_camera(azimuth=135, elevation=-20))
        sc.close()
        im = Image.fromarray(img)
        from PIL import ImageDraw
        dr = ImageDraw.Draw(im)
        lab = ('STACKED' if r.stacked else f'NOT ({r.outcome})') + (f', tilt {r.tilt_min_deg:.0f} deg' if r.stacked else '')
        dr.text((6, 6), f'{r.top_id[5:][:28]}\non {r.base_id[5:][:28]}\n{lab}', fill=(0, 0, 0))
        tiles.append(im)
    W, H = 420, 360
    sheet = Image.new('RGB', (4 * W, 2 * H), 'white')
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 4) * W, (i // 4) * H))
    sheet.save(FIG / 'scan_placements.png')
    print('rendered', len(tiles))


def cmd_cost(a):
    """Seconds per new object (describe), per 1,000 placements scored, per proposal call, per simulated drop."""
    from .sim import Placement, Scene
    ids = scan_ids()
    out = {}
    t = []
    for i in ids[:20]:
        t0 = time.perf_counter()
        C.describe(i, cache=False)
        t.append(time.perf_counter() - t0)
    out['describe_s_median'] = float(np.median(t))
    out['describe_s_max'] = float(np.max(t))
    dA, dB = C.describe('scan_tomato_soup_can'), C.describe('scan_pudding_box')
    mA, mB = dA['rest'][0]['maps'], dB['rest'][0]['maps']
    rng = np.random.default_rng(0)
    tB = np.r_[0, 0, dB['rest'][0]['z']]
    t0 = time.perf_counter()
    for _ in range(1000):
        xy = rng.uniform(-0.08, 0.08, 2)
        C.score_maps(mA, rng.uniform(0, 6.28), np.r_[xy, 0.3], mB, 0.0, tB)
    out['score_1000_s_with_tipping'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(1000):
        xy = rng.uniform(-0.08, 0.08, 2)
        C.score_maps(mA, rng.uniform(0, 6.28), np.r_[xy, 0.3], mB, 0.0, tB, max_tips=0, tol_tilt=None)
    out['score_1000_s_ranking_mode'] = time.perf_counter() - t0      # as propose() uses it: no tipping, no tight tilt
    # simulate 20 of those placements for comparison
    t0 = time.perf_counter()
    for _ in range(20):
        xy = rng.uniform(-0.05, 0.05, 2)
        s = C.score_maps(mA, 0.0, np.r_[xy, 0.3], mB, 0.0, tB, max_tips=0)
        z = s['pose_z'] + 0.004 if np.isfinite(s['pose_z']) else 0.3
        sc = Scene([Placement('scan_pudding_box', tB, dB['rest'][0]['quat']),
                    Placement('scan_tomato_soup_can', np.r_[xy, z], dA['rest'][0]['quat'])])
        sc.settle(max_time=4.0)
        sc.close()
    out['sim_settle_1000_s_est'] = (time.perf_counter() - t0) / 20 * 1000
    tim = pd.read_parquet(OUT / 'contact_propose_timing.parquet') if (OUT / 'contact_propose_timing.parquet').exists() else None
    if tim is not None:
        out['propose_s_median'] = float(tim.propose_s.median())
        out['propose_cands_median'] = float(pd.to_numeric(tim.n_cands, errors='coerce').median())
    sims = pd.read_parquet(OUT / f'sims_k{a.k}.parquet', columns=['method', 'wall_time', 'stacked'])
    out['sim_wall_s_mean_by_method'] = sims.groupby('method').wall_time.mean().to_dict()
    (OUT / 'cost.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--n', type=int, default=60000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--n-retr', type=int, default=20000)
    ap.add_argument('--methods', default='contact,retrieval,guided,random,fm,fm_hi')
    a = ap.parse_args(argv)
    dict(features=cmd_features, pairs=cmd_pairs, sims=cmd_sims, simfeatures=cmd_simfeatures,
         predscore=cmd_predscore, report=cmd_report, render=cmd_render, cost=cmd_cost)[a.cmd](a)


if __name__ == '__main__':
    main()
