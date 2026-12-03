"""Part-retrieval builder for skeleton targets (the stick bug).

The greedy planner fills a silhouette with whatever covers most per step (for the bug: a row of tables).
Here the target's skeleton is split into parts instead -- three inverted-V leg pairs, one body beam, a V of
antennae -- and for each part every view (asset x stable rest pose x yaw) of a pre-filtered pool is scored by
how well its side silhouette, uniformly scaled (0.3-3x) and aligned to the part, matches the part's mask
(IoU; material that falls on other parts of the target is neutral, keep-out is penalised). The structure is
then assembled in order, legs -> body -> antennae, every object at y ~ 0 (a thin slab around the view plane),
each placement settled in MuJoCo over the top candidates in parallel and accepted only if everything rests
and nothing placed before moved. Final settle >= 5 s from the saved poses, 8-direction tilt test, and the
usual outputs (build.json, final/front/silhouette/tilt png, build.gif) via planner.render_outputs.

Run (from tim_experiments/stack_datagen):
    python -m stackgen.parts --name stick_bug_parts_v1 [--target-args '{"leg_angle_deg": 25}'] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shlex
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import geometry as G
from . import planner as P
from . import sim
from . import targets as TG
from .paths import ASSETS, GEOM

VIEW_CACHE = P.BUILDS / '_cache' / 'views_allposes'
LEG_CATS = ['Laptop', 'Lamp', 'Chair', 'Table', 'Scissors', 'Faucet', 'Earphone', 'Knife']
BODY_CATS = ['Door', 'Keyboard', 'Bed', 'Table', 'Knife', 'Lamp', 'StorageFurniture', 'Display', 'Laptop']
ANT_CATS = ['Lamp', 'Faucet', 'Scissors', 'Earphone', 'Knife', 'Chair']


# ------------------------------------------------------------------------------------------------
# views with every stable pose (tent poses of laptops are often low-probability)

def views_all(asset_id):
    path = VIEW_CACHE / f'{asset_id}.pkl'
    mt = P._asset_mtime(asset_id)
    if path.exists():
        try:
            with open(path, 'rb') as f:
                d = pickle.load(f)
            if d.get('version') == P.VIEW_VERSION and d.get('mtime') == mt:
                return d['views']
        except Exception:
            pass
    views = P.compute_views(asset_id, max_poses=8, min_prob=0.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    with open(tmp, 'wb') as f:
        pickle.dump(dict(version=P.VIEW_VERSION, mtime=mt, views=views), f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)
    return views


def _views_all_task(a):
    try:
        return a, views_all(a)
    except Exception:
        return a, []


def _views_std_task(a):
    try:
        return a, P.views_cached(a)
    except Exception:
        return a, []


def pools(n_leg=700, n_body=700, n_ant=500, seed=0):
    import pandas as pd
    sm = pd.read_parquet(GEOM / 'summary.parquet')
    sm['anno_id'] = sm.anno_id.astype(str)
    sm = sm[[(ASSETS / f'{a}.npz').exists() for a in sm.anno_id]]
    rng = np.random.default_rng(seed)

    def strat(df, k):
        cats = sorted(df.category.unique())
        per = max(1, int(math.ceil(k / max(len(cats), 1))))
        out = []
        for c in cats:
            ids = df[df.category == c].anno_id.tolist()
            rng.shuffle(ids)
            out += ids[:per]
        return out[:k]

    legs = strat(sm[sm.category.isin(LEG_CATS) & ((sm.face_fill < 0.6) | (sm.category == 'Laptop'))], n_leg)
    body = strat(sm[sm.category.isin(BODY_CATS) & ((sm.shape_class != 'blob') | (sm.elongation >= 2.5))], n_body)
    ant = strat(sm[sm.category.isin(ANT_CATS) & (sm.face_fill < 0.5)], n_ant)
    return dict(legs=legs, body=body, antennae=ant)


# ------------------------------------------------------------------------------------------------
# parts of the skeleton

def parts_of(target, grid):
    """{'legs': [part, part, part], 'body': part, 'antennae': part}; part = dict(mask, bbox, anchor)."""
    segs = target.segments or []
    groups = {}
    for s in segs:
        nm = s['name']
        key = 'body' if nm == 'body' else ('antennae' if nm.startswith('antenna') else nm.split('_')[0])
        groups.setdefault(key, []).append(s)
    out = dict(legs=[])
    for key, ss in sorted(groups.items()):
        m = np.zeros(grid.shape, bool)
        for s in ss:
            m |= TG.segment_mask(grid.origin, grid.shape, grid.px, s['p0'], s['p1'], s['thickness'])
        pts = np.array([s['p0'] for s in ss] + [s['p1'] for s in ss], float)
        th = max(s['thickness'] for s in ss) / 2
        bbox = (pts[:, 0].min() - th, pts[:, 0].max() + th, max(pts[:, 1].min() - th, 0.0), pts[:, 1].max() + th)
        part = dict(name=key, mask=m, bbox=bbox, segs=ss)
        if key == 'body':
            out['body'] = part
        elif key == 'antennae':
            out['antennae'] = part
        else:
            out['legs'].append(part)
    return out


def _view_image(v):
    px = math.sqrt(v.sil_a)
    x, z = v.sil[:, 0].astype(float), v.sil[:, 1].astype(float)
    ix = np.rint((x - x.min()) / px).astype(int)
    iz = np.rint((z - z.min()) / px).astype(int)
    I = np.zeros((iz.max() + 1, ix.max() + 1), bool)
    I[iz, ix] = True
    return I, x.min() - px / 2, z.min() - px / 2, px


def place_xz(v, s, kind, part, body_top=None):
    """World (X origin, z bottom) for view v at scale s, aligned to the part."""
    x0, x1, z0, z1 = part['bbox']
    cx = 0.5 * (v.lo[0] + v.hi[0])
    if kind == 'leg':
        return 0.5 * (x0 + x1) - s * cx, 0.0
    if kind == 'body':
        return 0.5 * (x0 + x1) - s * cx, z0
    if kind == 'antennae_floor':                           # standing on the floor in front of the head
        return x1 - s * v.hi[0], 0.0
    # antennae: right edge at the part's right end, standing on the body top
    return x1 - s * v.hi[0], body_top if body_top is not None else z0


def score_view(v, I, ox, oz, px, s, X, zb, part, grid, other, margin=0.35):
    """IoU of the scaled view silhouette (origin x = X, bottom at zb) with the part mask; material on other
    target parts is neutral, keep-out counts against."""
    x0, x1, z0, z1 = part['bbox']
    j0 = max(int((x0 - margin - grid.origin[0]) / grid.px), 0)
    j1 = min(int((x1 + margin - grid.origin[0]) / grid.px) + 1, grid.shape[1])
    i0 = max(int((z0 - margin - grid.origin[1]) / grid.px), 0)
    i1 = min(int((z1 + margin - grid.origin[1]) / grid.px) + 1, grid.shape[0])
    Xc = grid.xs[j0:j1][None, :]
    Zc = grid.zs[i0:i1][:, None]
    tz = zb - s * v.lo[2]
    u = ((Xc - X) / s - ox) / px
    w = ((Zc - tz) / s - oz) / px
    iu = np.floor(u).astype(int)
    iw = np.floor(w).astype(int)
    inside = (iu >= 0) & (iu < I.shape[1]) & (iw >= 0) & (iw < I.shape[0])
    cov = np.zeros(inside.shape, bool)
    cov[inside] = I[np.broadcast_to(iw, inside.shape)[inside], np.broadcast_to(iu, inside.shape)[inside]]
    M = part['mask'][i0:i1, j0:j1]
    inter = float((cov & M).sum())
    neutral = float((cov & other[i0:i1, j0:j1]).sum())
    keep = float((cov & grid.K[i0:i1, j0:j1]).sum())
    obj = float(I.sum()) * (px * s / grid.px) ** 2
    union = float(part['mask'].sum()) + max(obj - neutral, inter) - inter
    return inter / max(union, 1.0) - keep / max(float(part['mask'].sum()), 1.0)


def rank_part(views_by_asset, ids, kind, part, grid, smin=0.3, smax=3.0, body_top=None, top=60, max_depth=None,
              max_thick=None):
    other = grid.T & ~part['mask']
    x0, x1, z0, z1 = part['bbox']
    res = []
    for a in ids:
        for v in views_by_asset.get(a, []):
            if v.width < 1e-3 or v.tall < 1e-3 or len(v.sil) < 8:
                continue
            I, ox, oz, px = _view_image(v)
            if kind.startswith('antennae') and I.sum() * px * px > 0.3 * v.width * v.tall:   # thin, line-like only
                continue
            if kind == 'leg':
                ss = [z1 / v.tall, (x1 - x0) / v.width]
            elif kind == 'body':
                ss = [(x1 - x0) / v.width, 0.9 * (x1 - x0) / v.width]
            elif kind == 'antennae_floor':
                ss = [z1 / v.tall, 0.95 * z1 / v.tall]
            else:
                ss = [(x1 - x0) / v.width, (z1 - z0) / v.tall, 1.3 * (x1 - x0) / v.width]
            if kind != 'antennae_floor':
                ss = ss + [math.sqrt(ss[0] * ss[1])]
            best = None
            for s in ss:
                if not (smin <= s <= smax):
                    continue
                if kind == 'leg' and s * v.tall > 1.12 * z1:       # a leg must not stick up past the body
                    continue
                if kind == 'leg' and s * (v.hi[1] - v.lo[1]) < 0.3:  # deep enough to carry the body
                    continue
                if max_depth is not None and s * (v.hi[1] - v.lo[1]) > max_depth:   # thin slab
                    continue
                if max_thick is not None and s * v.tall > max_thick:                # a thin body beam
                    continue
                X, zb = place_xz(v, s, kind, part, body_top)
                sc = score_view(v, I, ox, oz, px, s, X, zb, part, grid, other)
                if best is None or sc > best[0]:
                    best = (sc, s)
            if best is not None:
                res.append((best[0], v, best[1]))
    res.sort(key=lambda r: -r[0])
    out, seen = [], {}
    for sc, v, s in res:                                   # at most 2 views per asset
        if seen.get(v.asset_id, 0) >= 2:
            continue
        seen[v.asset_id] = seen.get(v.asset_id, 0) + 1
        out.append((sc, v, s))
        if len(out) >= top:
            break
    return out


# ------------------------------------------------------------------------------------------------
# assembly

def _cand_pose(v, s, X, hm, gap):
    Y = -s * 0.5 * (v.lo[1] + v.hi[1])                     # centre the object's depth on the view plane
    d = hm.exact_drop(v.asset_id, v.quat, s, X, Y)
    return np.r_[X, Y, d + gap, v.quat]


class Assembler:
    def __init__(self, target, cfg, workers=8, log=print):
        self.t, self.cfg, self.log = target, cfg, log
        self.grid = P.Grid(target)
        self.cd = P.asdict_cfg(cfg)
        self.pool = Pool(workers, initializer=P._pool_init, maxtasksperchild=100)
        self.objs, self.info = [], []
        self.hm = self._hm()
        self.stats = dict(n_physics=0, n_settle_ok=0, n_tilt=0, n_tilt_ok=0, n_prescored=0)

    def _hm(self):
        x0, x1, _, _ = self.t.bbox('all')
        return P.HeightMap(x0 - 1.5, x1 + 1.5, -2.5, 2.5, float(np.clip(self.t.pixel_size / 2, 0.005, 0.02)))

    def close(self):
        self.pool.terminate()
        self.pool.join()

    def J(self, objs):
        m = self.grid.metrics(self.grid.silhouette(objs))
        return P.geo_score(m, self.cfg), m

    def part_fit(self, obj, part):
        """Realised fit of one placed object to its part: IoU with the part mask, material on other target parts
        neutral, keep-out penalised (same as the retrieval score, but from the settled pose)."""
        S = self.grid.silhouette([obj])
        M = part['mask']
        inter = float((S & M).sum())
        neutral = float((S & self.grid.T & ~M).sum())
        keep = float((S & self.grid.K).sum())
        union = float(M.sum()) + float(S.sum()) - neutral - inter
        return inter / max(union, 1.0) - keep / max(float(M.sum()), 1.0)

    def try_add(self, cands, label, need_parents=0, k=16, must_improve=False, part=None, prefer=None, min_fit=None):
        """cands: [(score, view, s, X)] in preference order. Settle the first k in parallel; keep the ok ones,
        tilt-test the best few by J and commit the best that meets the tilt bar."""
        cands = cands[:k]
        poses = [_cand_pose(v, s, X, self.hm, self.cfg.gap + 0.002 * s) for _, v, s, X in cands]
        tasks = [dict(base=[(a, np.asarray(p, float), s_) for a, p, s_ in self.objs], cand=(v.asset_id, pz, s),
                      cfg=self.cd) for (_, v, s, _), pz in zip(cands, poses)]
        rs = self.pool.map(P._settle_task, tasks, chunksize=1)
        self.stats['n_physics'] += len(rs)
        J0 = self.J(self.objs)[0] if self.objs else -1e9
        good = []
        reasons = {}
        for (sc, v, s, X), pz, r in zip(cands, poses, rs):
            if not r.get('ok'):
                reasons[r.get('reason', '?')[:24]] = reasons.get(r.get('reason', '?')[:24], 0) + 1
                continue
            self.stats['n_settle_ok'] += 1
            objs = [(a, np.asarray(r['poses'][i], float), s_) for i, (a, _, s_) in enumerate(self.objs)] + \
                   [(v.asset_id, np.asarray(r['poses'][-1], float), s)]
            sup = r.get('support')
            if need_parents and sup is not None:
                row = np.asarray(sup, bool).ravel()
                npar = int(row[:-1].sum())
                if npar < need_parents:
                    reasons['too few supports'] = reasons.get('too few supports', 0) + 1
                    continue
            Jn, m = self.J(objs)
            if must_improve and Jn <= J0 + 1e-4:
                reasons['no gain'] = reasons.get('no gain', 0) + 1
                continue
            fit = self.part_fit(objs[-1], part) if part is not None else sc
            if min_fit is not None and fit < min_fit:
                reasons['low fit'] = reasons.get('low fit', 0) + 1
                continue
            bonus = 0.15 if prefer is not None and (v.asset_id, v.pose_idx) == prefer[:2] and abs(s - prefer[2]) < 1e-6 else 0.0
            good.append((fit + bonus + 0.5 * (Jn - J0 if self.objs else Jn), Jn, m, fit, v, s, pz, objs))
        good.sort(key=lambda g: -g[0])
        good = good[:6]
        if not good:
            self.log(f'[parts] {label}: no candidate passed ({reasons})')
            return False
        trs = self.pool.map(P._tilt_task, [dict(objs=g[7], cfg=self.cd) for g in good], chunksize=1)
        self.stats['n_tilt'] += len(trs)
        for g, tr in zip(good, trs):
            mt = float(min(tr['crit']))
            if mt < self.cfg.min_tilt:
                reasons['tilt'] = reasons.get('tilt', 0) + 1
                continue
            self.stats['n_tilt_ok'] += 1
            _, Jn, m, sc, v, s, pz, objs = g
            self.objs = objs
            self.hm = self._hm()
            for a, p, s_ in objs:
                self.hm.add_object(a, p, s_)
            self.info.append(dict(asset_id=v.asset_id, category=v.category, scale_mult=s, pose_idx=v.pose_idx,
                                  yaw=v.yaw, intended=pz.tolist(), kind=label, part_score=sc, min_tilt=mt))
            self.log(f'[parts] {label}: {v.category} {v.asset_id} pose {v.pose_idx} yaw {v.yaw_idx} s={s:.2f} '
                     f'part={sc:.3f} iou={m["iou"]:.3f} J={Jn:.3f} tilt={mt:.1f} ({reasons})')
            return True
        self.log(f'[parts] {label}: all ok candidates failed the tilt bar ({reasons})')
        return False


def build(name, target, cfg, workers=8, seed=0, n_pool=(700, 700, 500), log=print, top=40, dry=False, body_depth=None,
          body_thick=None, floor_antennae=False):
    t_start = time.time()
    out_dir = P.BUILDS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    P.save_preview(target, out_dir / 'target.png')
    target.save(out_dir / 'target')
    ids = pools(*n_pool, seed=seed)
    all_ids = sorted(set(sum(ids.values(), [])))
    asm = Assembler(target, cfg, workers, log)
    try:
        t0 = time.time()
        vb = dict(asm.pool.map(_views_all_task, ids['legs'], chunksize=4))
        rest = sorted(set(ids['body'] + ids['antennae']) - set(vb))
        vb.update(dict(asm.pool.map(_views_std_task, rest, chunksize=4)))
        log(f'[parts] views: {len(all_ids)} assets, {sum(len(v) for v in vb.values())} views in {time.time() - t0:.0f}s')
        parts = parts_of(target, asm.grid)
        legs = sorted(parts['legs'], key=lambda p: p['bbox'][0])
        t0 = time.time()
        r_leg = rank_part(vb, ids['legs'], 'leg', legs[0], asm.grid, top=top)
        r_body = rank_part(vb, ids['body'], 'body', parts['body'], asm.grid, top=top, max_depth=body_depth,
                           max_thick=body_thick)
        r_ant = rank_part(vb, ids['antennae'], 'antennae', parts['antennae'], asm.grid,
                          body_top=parts['body']['bbox'][3], top=top) if 'antennae' in parts else []
        log(f'[parts] retrieval in {time.time() - t0:.0f}s')
        for nm, rr in (('leg', r_leg), ('body', r_body), ('antennae', r_ant)):
            log(f'[parts] top {nm}: ' + ', '.join(f'{v.category}:{v.asset_id}/p{v.pose_idx}y{v.yaw_idx} s={s:.2f} '
                                                f'{sc:.3f}' for sc, v, s in rr[:6]))
        if dry:
            return dict(r_leg=r_leg, r_body=r_body, r_ant=r_ant)
        retrieval = {nm: [dict(score=float(sc), asset_id=v.asset_id, category=v.category, pose_idx=v.pose_idx,
                               yaw_idx=v.yaw_idx, scale_mult=float(s)) for sc, v, s in rr[:15]]
                     for nm, rr in (('leg', r_leg), ('body', r_body), ('antennae', r_ant))}
        # legs: the same leg object for all three if possible (uniform look), else the next best
        chosen = None
        for li, lp in enumerate(legs):
            cands = []
            for sc, v, s in r_leg:
                X, _ = place_xz(v, s, 'leg', lp)
                cands.append((sc, v, s, X))
            if chosen is not None:
                sc, v, s = chosen
                X, _ = place_xz(v, s, 'leg', lp)
                cands = [(sc + 1.0, v, s, X)] + [c for c in cands if c[1].key != v.key]
            ok = asm.try_add(cands, f'leg{li}', part=lp,
                             prefer=None if chosen is None else (chosen[1].asset_id, chosen[1].pose_idx, chosen[2]))
            if ok and chosen is None:
                inf = asm.info[-1]
                chosen = next((sc, v, s) for sc, v, s in r_leg
                              if v.asset_id == inf['asset_id'] and v.pose_idx == inf['pose_idx'] and abs(v.yaw - inf['yaw']) < 1e-9
                              and abs(s - inf['scale_mult']) < 1e-6)
        # body across the leg tops: must rest on >= 2 objects. Candidates fitted to the body alone and to
        # body + antennae (one object whose front end rises like the antennae); judged on body + antennae.
        part_ba = parts['body']
        r_ba = []
        if 'antennae' in parts:
            pb, pa = parts['body'], parts['antennae']
            part_ba = dict(name='body+antennae', mask=pb['mask'] | pa['mask'], segs=pb['segs'] + pa['segs'],
                           bbox=(min(pb['bbox'][0], pa['bbox'][0]), max(pb['bbox'][1], pa['bbox'][1]),
                                 pb['bbox'][2], max(pb['bbox'][3], pa['bbox'][3])))
            r_ba = rank_part(vb, sorted(set(ids['body'] + ids['antennae'])), 'body', part_ba, asm.grid, top=top,
                             max_depth=body_depth)
            log('[parts] top body+antennae: ' + ', '.join(f'{v.category}:{v.asset_id}/p{v.pose_idx}y{v.yaw_idx} '
                                                        f's={s:.2f} {sc:.3f}' for sc, v, s in r_ba[:6]))
            retrieval['body+antennae'] = [dict(score=float(sc), asset_id=v.asset_id, category=v.category,
                                               pose_idx=v.pose_idx, yaw_idx=v.yaw_idx, scale_mult=float(s))
                                          for sc, v, s in r_ba[:15]]
        cands = []
        for rr, pt in ((r_body, parts['body']), (r_ba, part_ba)):
            for sc, v, s in rr[:12]:
                X, _ = place_xz(v, s, 'body', pt)
                cands.append((sc, v, s, X))
                for dx in (-0.1, 0.1):
                    cands.append((sc - 0.01, v, s, X + dx))
        cands.sort(key=lambda c: -c[0])
        asm.try_add(cands, 'body', need_parents=2 if len(asm.objs) >= 2 else 0, k=40, part=part_ba)
        ant_fit = asm.part_fit(asm.objs[-1], parts['antennae']) if 'antennae' in parts and asm.info and \
            asm.info[-1]['kind'] == 'body' else 0.0
        log(f'[parts] body covers antennae with fit {ant_fit:.3f}')
        if 'antennae' in parts and r_ant and ant_fit < 0.25:
            body_top = max((V[:, 2].max() for a, p, s_ in asm.objs for _, _, V in P.world_planes(a, p, s_)), default=0.0)
            cands = []
            x_head = parts['antennae']['bbox'][0] + 0.5 * max(sg['thickness'] for sg in parts['antennae']['segs'])
            for sc, v, s in r_ant:
                X, _ = place_xz(v, s, 'antennae', parts['antennae'], body_top)
                for dx in (-0.2, -0.4):
                    cands.append((sc - 0.02 * abs(dx) / 0.2, v, s, X + dx))
                # centre of mass over the body just behind the head, so the object can balance there
                for xc in (x_head - 0.15, x_head - 0.35, x_head - 0.6):
                    cands.append((sc - 0.01, v, s, xc - s * float(v.com[0])))
            if floor_antennae:
                r_af = rank_part(vb, ids['antennae'], 'antennae_floor', parts['antennae'], asm.grid, top=top)
                log('[parts] top antennae (standing in front of the head): ' + ', '.join(
                    f'{v.category}:{v.asset_id}/p{v.pose_idx}y{v.yaw_idx} s={s:.2f} {sc:.3f}' for sc, v, s in r_af[:6]))
                retrieval['antennae_floor'] = [dict(score=float(sc), asset_id=v.asset_id, category=v.category,
                                                    pose_idx=v.pose_idx, yaw_idx=v.yaw_idx, scale_mult=float(s))
                                               for sc, v, s in r_af[:15]]
                cf = []
                for sc, v, s in r_af:
                    X, _ = place_xz(v, s, 'antennae_floor', parts['antennae'])
                    for dx in (0.0, 0.1):
                        cf.append((sc, v, s, X + dx))
                cands.sort(key=lambda c: -c[0])
                cands = [c for pair in zip(cands[:24], cf[:24]) for c in pair]
            cands.sort(key=lambda c: -c[0]) if not floor_antennae else None
            asm.try_add(cands, 'antennae', k=48, min_fit=0.08, part=parts['antennae'])
    finally:
        asm.close()
    return finish(name, target, cfg, asm, retrieval, t_start, log)


def finish(name, target, cfg, asm, retrieval, t_start, log=print):
    out_dir = P.BUILDS / name
    objs, info = asm.objs, asm.info
    result = dict(name=name, objective='target', method='part retrieval (stackgen.parts)',
                  command='python -m stackgen.parts ' + shlex.join(sys.argv[1:]), config=P.asdict_cfg(cfg),
                  target=target.to_json(), retrieval=retrieval, stats=asm.stats,
                  search=dict(seconds=time.time() - t_start, n_objects=len(objs)))
    if not objs:
        result['verified'] = False
        (out_dir / 'build.json').write_text(json.dumps(result, indent=1, default=P._json_default))
        log('[parts] nothing placed')
        return result
    vobjs, v, popped = P.verify_with_rollback(objs, cfg, log)
    result['verified'] = bool(v.get('ok'))
    result['verify'] = {k: v[k] for k in ('ok', 'rested', 'quasi', 'reason', 'sim_time', 'max_disp', 'tilt_ok',
                                          'objects_removed_for_tilt', 'tilt_first') if k in v}
    result['verify']['objects_removed_by_rollback'] = popped
    if not v.get('ok'):
        (out_dir / 'build.json').write_text(json.dumps(result, indent=1, default=P._json_default))
        log('[parts] final verification failed')
        return result
    poses = v['poses']
    fobjs = [(a, poses[i], s) for i, (a, _, s) in enumerate(vobjs)]
    finfo = info[:len(vobjs)]
    grid = asm.grid
    metrics = grid.metrics(grid.silhouette(fobjs))
    tilt = v['tilt']
    metrics.update(height_m=P.structure_height(fobjs), n_objects=len(fobjs), min_tilt_deg=float(min(tilt)),
                   tilt_deg=tilt, tilt_mode=v['tilt_mode'], tilt_azimuth_deg=[k * 45.0 for k in range(8)],
                   y_extent_m=float(max(np.abs(V[:, 1]).max() for a, p, s in fobjs for _, _, V in P.world_planes(a, p, s))))
    metrics['J'] = P.geo_score(metrics, cfg) + P.tilt_term(metrics['min_tilt_deg'], cfg)
    support = v['support']
    placements = []
    for i, ((a, p, s), inf) in enumerate(zip(fobjs, finfo)):
        par = [j for j in range(len(fobjs)) if support[i][j]] + (['floor'] if support[i][len(fobjs)] else [])
        placements.append(dict(index=i, asset_id=a, category=sim.get_asset(a).category, pose=list(map(float, p)),
                               scale_mult=float(s), parents=par,
                               **{k: v_ for k, v_ in inf.items() if k not in ('asset_id', 'category', 'scale_mult')}))
    st = asm.stats
    result.update(placements=placements, final=metrics,
                  cost=dict(seconds_per_step=result['search']['seconds'] / max(len(fobjs), 1), steps=len(info),
                            prescored_per_step=0, physics_per_step=st['n_physics'] / max(len(info), 1),
                            settle_accept_rate=st['n_settle_ok'] / max(st['n_physics'], 1),
                            tilt_pass_rate=st['n_tilt_ok'] / max(st['n_tilt'], 1)))
    (out_dir / 'build.json').write_text(json.dumps(result, indent=1, default=P._json_default))
    np.savez(out_dir / 'poses.npz', poses=np.array([p for _, p, _ in fobjs]),
             scales=np.array([s for _, _, s in fobjs]), ids=np.array([a for a, _, _ in fobjs]))
    P.render_outputs(out_dir, fobjs, finfo, target, grid, metrics, tilt, cfg, log)
    result['wall_s'] = time.time() - t_start
    (out_dir / 'build.json').write_text(json.dumps(result, indent=1, default=P._json_default))
    log(f'[parts] {name}: ' + ', '.join(f'{k}={metrics[k]:.3f}' for k in
                                        ('iou', 'coverage', 'outside_frac', 'keep_out_violation', 'height_m',
                                         'min_tilt_deg', 'y_extent_m')) + f', n={len(fobjs)} -> {out_dir}')
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--name', default='stick_bug_parts')
    ap.add_argument('--target-args', default='{}', help='JSON kwargs for targets.stick_bug')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pool', type=int, nargs=3, default=[700, 700, 500], help='leg / body / antenna pool sizes')
    ap.add_argument('--min-tilt', type=float, default=2.0)
    ap.add_argument('--top', type=int, default=40)
    ap.add_argument('--dry', action='store_true', help='retrieval only')
    ap.add_argument('--body-depth', type=float, default=None, help='max depth (y) of the body object, m')
    ap.add_argument('--body-thick', type=float, default=None, help='max height of the body object, m')
    ap.add_argument('--floor-antennae', action='store_true',
                    help='also try antenna objects standing on the floor in front of the head')
    args = ap.parse_args(argv)
    target = TG.stick_bug(**json.loads(args.target_args))
    cfg = P.Config(min_tilt=args.min_tilt, workers=args.workers, seed=args.seed)
    print(f'[parts] {args.name}: pool {args.pool} workers={args.workers}', flush=True)
    build(args.name, target, cfg, args.workers, args.seed, tuple(args.pool), log=lambda s: print(s, flush=True),
          top=args.top, dry=args.dry, body_depth=args.body_depth, body_thick=args.body_thick,
          floor_antennae=args.floor_antennae)


if __name__ == '__main__':
    main()
