"""Tower sequences: start from 1-3 objects resting near each other on the floor, keep adding objects (guided onto
exposed support patches, biased upward; bridges across gaps between two objects; some random drops) until it fails
N times in a row. Every attempt is recorded, accepted or not. See SPEC.md, section "Trial shards".

    python -m stackgen.gen_towers --workers 8 --hours 4 --out data/stackgen/towers --seed 1
    python -m stackgen.gen_towers --qa data/stackgen/pilot/towers        # renders the tallest towers
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('MUJOCO_GL', 'egl')

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import gen_pairs as GP
from . import sim as S
from .gen_pairs import (G, GRAV, MU, SCALE_GRID, SPLITS, SPLIT_P, AssetSampler, GeomLRU, choose_rest,
                        compat_weight, contact_record, load_asset_table, pick, parse_mix, pose_compose, pose_inv,
                        qmat, qmul, qrandom, qyaw, qangle_deg, scale_patch, scale_rest, split_of, world_verts,
                        yaw_about_z)
from .paths import QA, TOWERS
from .sim import Placement, Scene

MOVE_FRAC, MOVE_MIN, MOVE_MAX, ROT_MAX = 0.03, 0.005, 0.03, 5.0    # "previously placed object did not move"
COLLIDE_PEN = 0.002                                                 # m: a proposal starting deeper than this is rejected
# MuJoCo's default arena (~17 MB) overflows (FatalError) for towers with hundreds of contacts: give tower scenes 64 MB
# (malloc'd lazily, so untouched pages cost no RSS). Wraps sim.Scene._make_spec for this process only.
_ARENA = 64 << 20
if not getattr(S.Scene._make_spec, '_arena_patched', False):
    _orig_make_spec = S.Scene._make_spec

    def _make_spec_arena(self, *a, **k):
        spec = _orig_make_spec(self, *a, **k)
        if spec.memory < _ARENA:
            spec.memory = _ARENA
        return spec
    _make_spec_arena._arena_patched = True
    S.Scene._make_spec = _make_spec_arena

MATCH_DEG = 8.0                                                     # object counts as in rest pose ri within this tilt


def _yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


class TowerGen:
    def __init__(self, args, wid=0, table=None):
        self.args = args
        self.table = table if table is not None else load_asset_table()
        self.samp = AssetSampler(self.table)
        self.geom = GeomLRU(maxn=args.geom_cache)
        self.mode_mix = parse_mix(args.mix, ('guided', 'bridge', 'random'))
        ext = self.table[['ex', 'ey', 'ez']].values
        e = np.sort(ext, 1)[:, ::-1]
        self.table['long'] = e[:, 0]
        self.table['elong'] = e[:, 0] / np.maximum(e[:, 1], 1e-6)
        self.elongated = {sp: self.table[(self.table.split == sp) & (self.table.elong >= 1.8)].reset_index(drop=True)
                          for sp in SPLITS}
        self.stats = dict(by_mode=defaultdict(lambda: [0, 0]), by_outcome=Counter(), skips=Counter(), n_towers=0,
                          objects_placed=0, max_height=0.0, n_assets=len(self.table), t_tilt=0.0, t_sim=0.0,
                          t_total=0.0, geom_loads=self.geom.counts)

    def clear_caches(self):
        self.geom.clear()

    # -- helpers ----------------------------------------------------------------------------------
    def _obj_info(self, anno, s):
        ast = S.get_asset(anno)
        return dict(anno=anno, asset=ast, s=s, cat=ast.category, mass=float(ast.mass * s ** 3),
                    diag=float(np.linalg.norm(np.asarray(ast.bbox_max) - ast.bbox_min) * s))

    def _match_rest(self, obj, pose):
        """Index of the rest pose the object is currently in (up to yaw), or -1."""
        g = self.geom.get(obj['anno'])
        if g is None:
            return -1, None
        Rc = qmat(pose[3:])
        up_c = Rc.T @ np.array([0, 0, 1.0])
        best, bi = 180.0, -1
        for i, r in enumerate(g['rest_poses']):
            up_r = qmat(r.quat).T @ np.array([0, 0, 1.0])
            ang = float(np.degrees(np.arccos(np.clip(up_c @ up_r, -1, 1))))
            if ang < best:
                best, bi = ang, i
        return (bi, g) if best <= MATCH_DEG else (-1, g)

    def exposed_patches(self, objs, poses):
        """[(obj index, Patch scaled, nominal base pose7, actual pose7, world height, world polygon)] of reachable
        patches of every object in a recognised rest pose, minus patches mostly covered by another object."""
        out = []
        boxes = []
        for o, p in zip(objs, poses):
            V = world_verts(o['asset'], p, o['s'])
            boxes.append((V.min(0), V.max(0)))
        for i, (o, p) in enumerate(zip(objs, poses)):
            ri, g = self._match_rest(o, p)
            if ri < 0 or not g['patches'][ri]:
                continue
            r = g['rest_poses'][ri]
            yaw = _yaw_of(qmat(p[3:]) @ qmat(r.quat).T)
            nominal = np.r_[p[:3], qmul(qyaw(yaw), r.quat)]
            for pat in g['patches'][ri]:
                ps = scale_patch(pat, o['s'])
                try:
                    hw, polyw = ps.to_world(nominal)
                except Exception:
                    continue
                lo, hi = polyw.min(0), polyw.max(0)
                covered = False
                for j, (blo, bhi) in enumerate(boxes):
                    if j == i or blo[2] < hw - 0.01 or blo[2] > hw + max(ps.clearance, 0.05):
                        continue
                    ov = np.clip(np.minimum(hi, bhi[:2]) - np.maximum(lo, blo[:2]), 0, None).prod()
                    if ov >= 0.7 * max((hi - lo).prod(), 1e-9):
                        covered = True
                        break
                if not covered:
                    out.append((i, ps, nominal, p, float(hw), polyw))
        return out

    def draw_top(self, rng, split, surface, need_long=None):
        """(anno, scale, p_asset, compat_w) for a new object; compat-weighted to a support surface size (m)."""
        if need_long is not None:
            el = self.elongated[split]
            if len(el) == 0:
                return None
            cand = el[(el.long * SCALE_GRID[-1] >= need_long) & (el.long * SCALE_GRID[0] <= 2.5 * need_long)]
            if len(cand) == 0:
                return None
            r = cand.iloc[int(rng.integers(len(cand)))]
            lo = max(need_long / r.long, SCALE_GRID[0])
            ok = SCALE_GRID[SCALE_GRID >= lo - 1e-9]
            s = float(ok[int(rng.integers(len(ok)))]) if len(ok) else float(SCALE_GRID[-1])
            return str(r.anno_id), s, 1.0 / len(cand), float('nan')
        cands = [self.samp.draw(rng, split, 'balanced') for _ in range(self.args.compat_m)]
        si = rng.integers(len(SCALE_GRID), size=len(cands))
        w = np.array([compat_weight((self.samp.info[a].ex, self.samp.info[a].ey, self.samp.info[a].ez), surface,
                                    SCALE_GRID[k]) for (a, _), k in zip(cands, si)])
        j = int(rng.choice(len(w), p=w / w.sum()))
        return cands[j][0], float(SCALE_GRID[si[j]]), cands[j][1], float(w[j])

    # -- tower start ------------------------------------------------------------------------------
    def start(self, rng, split):
        a = self.args
        k = int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))
        twin = k >= 2 and rng.random() < 0.6           # identical pillars: same height, good for bridges
        objs, poses = [], []
        x_edge = 0.0
        first = None
        for j in range(k):
            for _ in range(8):
                if twin and first is not None:
                    anno, ri, s = first
                else:
                    anno, _ = self.samp.draw(rng, split, 'balanced')
                    g = self.geom.get(anno)
                    if g is None or not g['rest_poses']:
                        continue
                    ri, _ = choose_rest(rng, g['rest_poses'])
                    s = float(SCALE_GRID[int(rng.integers(len(SCALE_GRID)))])
                g = self.geom.get(anno)
                r = scale_rest(g['rest_poses'][ri], s)
                o = self._obj_info(anno, s)
                if o['diag'] > a.max_base_diag:
                    continue
                yaw = float(rng.choice([0.0, np.pi / 2, np.pi, 1.5 * np.pi])) if twin else float(rng.uniform(0, 2 * np.pi))
                pose = np.r_[0.0, 0.0, r.z + 0.001, qmul(qyaw(yaw), r.quat)]
                V = world_verts(o['asset'], pose, s)
                if j > 0:
                    gap = float(rng.uniform(0.02, 0.6) * min(1.0, max(0.2, o['diag'])))
                    pose[0] += x_edge + gap - V[:, 0].min()
                    V = world_verts(o['asset'], pose, s)
                x_edge = float(V[:, 0].max())
                o['ri'] = ri
                objs.append(o)
                poses.append(pose)
                if first is None:
                    first = (anno, ri, s)
                break
        if not objs:
            return None
        rot = float(rng.uniform(0, 2 * np.pi))
        cx = np.mean([p[0] for p in poses])
        poses = [yaw_about_z(p - np.r_[cx, 0, 0, 0, 0, 0, 0], rot) for p in poses]
        sc = Scene([Placement(o['anno'], p[:3], p[3:], o['s']) for o, p in zip(objs, poses)])
        res = sc.settle(max_time=3.0)
        if not res.rested:
            return None
        return dict(objs=objs, scene=sc, twin=twin, n_base=len(objs))

    # -- candidates -------------------------------------------------------------------------------
    def bridge_pairs(self, pats):
        """Pairs of exposed patches on different objects at similar height with a horizontal gap between them."""
        out = []
        for x in range(len(pats)):
            for y in range(x + 1, len(pats)):
                i, pi_, _, _, hi_, Pi = pats[x]
                j, pj, _, _, hj, Pj = pats[y]
                if i == j or abs(hi_ - hj) > max(0.02, 0.05 * max(hi_, hj)):
                    continue
                ci, cj = Pi.mean(0), Pj.mean(0)
                d = float(np.linalg.norm(cj - ci))
                if d < 0.03 or d > 1.5:
                    continue
                out.append((x, y, d))
        return out

    def propose(self, rng, mode, split, tw, objs, poses, pats, bridges):
        """-> (Placement-ready dict or None, info)."""
        info = dict(mode=mode, target_obj=-1, patch_part='', patch_area=np.nan, patch_height=np.nan, bridge=False,
                    bridge_a=-1, bridge_b=-1, bridge_span=np.nan, fit_score=np.nan, top_rest_idx=-1)
        if mode == 'bridge' and bridges and G is not None:
            x, y, d = bridges[int(rng.integers(len(bridges)))]
            i, pi_, _, _, hi_, Pi = pats[x]
            j, pj, _, _, hj, Pj = pats[y]
            ci, cj = Pi.mean(0), Pj.mean(0)
            dr = self.draw_top(rng, split, None, need_long=d)
            if dr is not None:
                anno, s, p_asset, cw = dr
                g = self.geom.get(anno)
                if g is not None and g['rest_poses']:
                    # a rest pose whose footprint is long enough to span the gap, drawn by rest probability
                    ok_k, ok_p = [], []
                    for k, r in enumerate(g['rest_poses']):
                        fp = np.asarray(r.footprint) * s
                        if len(fp) < 3:
                            continue
                        c = fp - fp.mean(0)
                        L = float(np.ptp(c @ np.linalg.svd(c, full_matrices=False)[2][0]))
                        if L >= 0.9 * d:
                            ok_k.append(k)
                            ok_p.append(max(r.prob, 1e-3))
                    bk = int(rng.choice(ok_k, p=np.array(ok_p) / sum(ok_p))) if ok_k else -1
                    if bk >= 0:
                        r = scale_rest(g['rest_poses'][bk], s)
                        fp = np.asarray(r.footprint)
                        fc = fp.mean(0)
                        ax2 = np.linalg.svd(fp - fc, full_matrices=False)[2][0]
                        want = (cj - ci) / d
                        yaw = np.arctan2(want[1], want[0]) - np.arctan2(ax2[1], ax2[0])
                        Rz = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
                        mid = (ci + cj) / 2
                        gap = float(rng.uniform(0.003, 0.01))
                        xy = mid - Rz @ fc
                        pose = np.r_[xy, max(hi_, hj) + gap + r.z, qmul(qyaw(yaw), r.quat)]
                        info.update(mode='bridge', bridge=True, bridge_a=i, bridge_b=j, bridge_span=d, target_obj=i,
                                    patch_part=pi_.part_name + '|' + pj.part_name, patch_area=pi_.area + pj.area,
                                    patch_height=max(hi_, hj), top_rest_idx=bk)
                        return dict(anno=anno, s=s, pose=pose, p_asset=p_asset, compat_w=cw), info
            mode = 'guided'
        if mode in ('guided', 'bridge') and pats and G is not None:
            hs = np.array([p[4] for p in pats])
            w = np.array([np.sqrt(p[1].area) for p in pats]) * (0.05 + np.exp(-(hs.max() - hs) / 0.1))
            for _ in range(6):
                x = int(rng.choice(len(pats), p=w / w.sum()))
                i, pat, nominal, actual, hw, polyw = pats[x]
                anno, s, p_asset, cw = self.draw_top(rng, split, np.sqrt(pat.area))
                g = self.geom.get(anno)
                if g is None or not g['rest_poses']:
                    continue
                ti, _ = choose_rest(rng, g['rest_poses'])
                tr = scale_rest(g['rest_poses'][ti], s)
                pose = G.propose_on_patch(tr, nominal, pat, rng, gap=float(rng.uniform(0.002, 0.01)))
                if pose is None:
                    continue
                pose = pose_compose(pose_compose(actual, pose_inv(nominal)), pose)
                info.update(mode='guided', target_obj=i, patch_part=pat.part_name, patch_area=pat.area,
                            patch_height=hw, fit_score=G.fit_score(tr, pat)['score'], top_rest_idx=ti)
                return dict(anno=anno, s=s, pose=pose, p_asset=p_asset, compat_w=cw), info
        # random drop above the tower
        info['mode'] = 'random'
        allV = np.concatenate([world_verts(o['asset'], p, o['s']) for o, p in zip(objs, poses)])
        lo, hi = allV[:, :2].min(0), allV[:, :2].max(0)
        anno, s, p_asset, cw = self.draw_top(rng, split, float(np.sqrt(np.prod(hi - lo))) * 0.5)
        ast = S.get_asset(anno)
        q = qrandom(rng)
        R = qmat(q)
        V = (np.asarray(ast.hull_verts, float) * s) @ R.T
        com = R @ (np.asarray(ast.com) * s)
        xy = (lo + hi) / 2 + rng.uniform(-0.5, 0.5, 2) * (hi - lo) - com[:2]
        pose = np.r_[xy, allV[:, 2].max() + float(rng.uniform(0.002, 0.02)) - V[:, 2].min(), q]
        return dict(anno=anno, s=s, pose=pose, p_asset=p_asset, compat_w=cw), info

    def attempt(self, rng, mode, split, tw, objs, scene, poses, pats, bridges, row):
        """Propose one new object (redrawn while it starts inside the tower), simulate it from the tower's state and
        label it. -> (row, contacts or None, candidate scene or None, object info) or None if nothing was proposable."""
        a = self.args
        t0 = time.perf_counter()
        cand, new, init_pen, ptry = None, None, np.inf, 0
        for ptry in range(a.propose_tries):
            try:
                c_, info = self.propose(rng, mode, split, tw, objs, poses, pats, bridges)
            except Exception as e:
                self.stats['skips'][f'propose_{type(e).__name__}'] += 1
                continue
            cand = c_
            o = self._obj_info(cand['anno'], cand['s'])
            try:
                new = scene.add(Placement(o['anno'], cand['pose'][:3], cand['pose'][3:], o['s']))
                n = new.n
                c0 = new.contacts()
                m0 = (c0.a == n - 1) | (c0.b == n - 1)
                init_pen = float(max(0.0, -c0.dist[m0].min())) if m0.any() else 0.0
            except Exception:                  # e.g. MuJoCo arena overflow on a deeply interpenetrating start
                new, init_pen = None, np.inf
            if init_pen <= COLLIDE_PEN:
                break
            self.stats['skips']['proposal_collides'] += 1
        if cand is None:
            return None
        row.update(info)
        row.update(obj_id=o['anno'], obj_cat=o['cat'], obj_scale=o['s'], obj_mass=o['mass'],
                   obj_split=split_of(o['anno']), obj_p_asset=cand['p_asset'], obj_compat_w=cand['compat_w'],
                   pose0=np.asarray(cand['pose'], np.float64).tolist(), init_pen=float(min(init_pen, 1.0)),
                   propose_tries=ptry + 1)
        ok, con = False, None
        if new is None or init_pen > COLLIDE_PEN:
            outcome = 'proposal_collides'
        else:
            n = new.n
            ts = time.perf_counter()
            try:
                res = new.settle(max_time=a.max_time)
            except Exception as e:             # MuJoCo FatalError (arena) etc.: a failed attempt, not a dead tower
                res = None
                row['sim_error'] = f'{type(e).__name__}: {e}'[:200]
            self.stats['t_sim'] += time.perf_counter() - ts
            if res is None:
                outcome = 'sim_error'
            elif res.blew_up or not np.isfinite(res.poses).all():
                row.update(rested=res.rested, blew_up=res.blew_up, sim_time=res.sim_time)
                outcome = 'blew_up'
            else:
                row.update(rested=res.rested, blew_up=res.blew_up, sim_time=res.sim_time)
                P = res.poses
                row['pose'] = P[-1].astype(np.float64).tolist()
                thr = np.clip(MOVE_FRAC * np.array([x['diag'] for x in objs]), MOVE_MIN, MOVE_MAX)
                moved = (res.corner_disp[:-1] > thr) | (res.rot_deg[:-1] > ROT_MAX)
                c = new.contacts()
                L = new.support_loads(c)
                Sg = L > 0.05 * (new.masses * GRAV)[:, None]
                Vn = world_verts(o['asset'], P[-1], o['s'])
                floor_touch = bool(((c.a == -1) & (c.b == n - 1)).any()) or Vn[:, 2].min() < 0.001
                parents = [int(j) for j in np.flatnonzero(Sg[n - 1, :n - 1])]
                load = float(L[n - 1, :n - 1].sum() / (o['mass'] * GRAV))
                pen = float(max(0.0, -c.dist.min())) if len(c) else 0.0
                row.update(prev_max_disp=float(res.corner_disp[:-1].max()), n_prev_moved=int(moved.sum()),
                           parents=parents, new_floor_touch=floor_touch, new_load_frac=load, max_pen=pen,
                           obj_min_z=float(Vn[:, 2].min()))
                supported = bool(parents) and not floor_touch and 0.5 <= load <= 1.5
                if not res.rested:
                    outcome = 'unrested'
                elif moved.any():
                    outcome = 'tower_moved'
                elif not supported:
                    outcome = 'new_fell'
                elif pen > GP.MAX_PEN:
                    outcome = 'penetration'
                else:
                    outcome = 'accepted'
                ok = outcome == 'accepted'
                if row.get('bridge'):
                    row['bridge_both'] = bool(row['bridge_a'] in parents and row['bridge_b'] in parents)
        row.update(outcome=outcome, accepted=ok, wall_time=time.perf_counter() - t0)
        bm = self.stats['by_mode'][row['mode']]
        bm[0] += 1
        bm[1] += int(ok)
        self.stats['by_outcome'][outcome] += 1
        if ok:
            o['ri'] = row.get('top_rest_idx', -1)
            cons = []
            self._accepted_fields(row, new, objs + [o], cons)
            con = cons[0]
            self.stats['objects_placed'] += 1
        return row, con, new, o

    # -- one tower ----------------------------------------------------------------------------------
    def trial(self, rng, ids):
        a = self.args
        t_tower = time.perf_counter()
        split = self.samp.draw_split(rng)
        tw = self.start(rng, split)
        if tw is None:
            self.stats['skips']['start_failed'] += 1
            return None
        tid = ids['trial_id']
        objs = tw['objs']
        scene = tw['scene']
        rows = []
        n_base = len(objs)
        base_row = dict(ids, tower_id=tid, split=split, step=0, attempt=0, mode='base', accepted=True,
                        outcome='base', n_before=0, n_after=n_base, twin_bases=tw['twin'], n_bases=n_base)
        self._accepted_fields(base_row, scene, objs, rows_con := [])
        rows.append((base_row, rows_con[0]))
        fails, step = 0, 0
        prev_height = base_row['tower_height']
        while fails < a.max_fails and len(objs) < a.max_objects and time.perf_counter() - t_tower < a.tower_time:
            step += 1
            poses = scene.poses()
            pats = self.exposed_patches(objs, poses)
            bridges = self.bridge_pairs(pats)
            accepted = False
            for att in range(a.k_cands):
                mode = pick(rng, self.mode_mix)
                if mode == 'bridge' and not bridges:
                    mode = 'guided'
                row = dict(ids, trial_id=f'{tid}-{step}-{att}', tower_id=tid, split=split, step=step, attempt=att,
                           n_before=len(objs), mode_req=mode, twin_bases=tw['twin'], n_bases=n_base,
                           n_exposed_patches=len(pats), n_bridge_pairs=len(bridges), height_before=prev_height)
                res = self.attempt(rng, mode, split, tw, objs, scene, poses, pats, bridges, row)
                if res is None:
                    continue
                row, con, new, o = res
                if row['accepted']:
                    objs.append(o)
                    scene = new
                    prev_height = row['tower_height']
                    rows.append((row, con))
                    accepted = True
                    break
                rows.append((row, con))
                del new
            fails = 0 if accepted else fails + 1
        # tower summary, copied onto every row of the tower
        final_n = len(objs)
        final_h = max(r['tower_height'] for r, _ in rows if r.get('accepted'))
        n_bridges = sum(1 for r, _ in rows if r.get('accepted') and r.get('bridge'))
        for r, _ in rows:
            r.update(tower_n_objects=final_n, tower_final_height=final_h, tower_n_bridges=n_bridges,
                     tower_base_height=base_row['tower_height'],
                     tower_steps=step, tower_wall=time.perf_counter() - t_tower)
        self.stats['n_towers'] += 1
        self.stats['max_height'] = max(self.stats['max_height'], final_h)
        self.stats['t_total'] += time.perf_counter() - t_tower
        return rows

    def _accepted_fields(self, row, scene, objs, cons):
        """Full tower state after an accepted step: poses, ids, support edges, height, tilt test, contacts."""
        a = self.args
        P = scene.poses()
        allV = [world_verts(o['asset'], p, o['s']) for o, p in zip(objs, P)]
        row.update(tower_height=float(max(V[:, 2].max() for V in allV)), n_after=len(objs),
                   tower_ids=[o['anno'] for o in objs], tower_cats=[o['cat'] for o in objs],
                   tower_scales=[float(o['s']) for o in objs], tower_poses=P.astype(np.float64).ravel().tolist())
        c = scene.contacts()
        Sg = scene.support_graph(contacts=c)
        edges = []
        for i in range(scene.n):
            for j in np.flatnonzero(Sg[i]):
                edges += [i, int(j) if j < scene.n else -1]
        row['support_edges'] = edges
        if a.tilt and scene.n > 0:
            t = time.perf_counter()
            row['tilt_static0'] = bool(scene.tilt_test(n_dirs=1, max_deg=0.01, iters=0).capped[0])
            tilt = scene.tilt_test(n_dirs=a.n_dirs, max_deg=45.0, iters=a.tilt_iters)
            self.stats['t_tilt'] += time.perf_counter() - t
            k = int(np.argmin(tilt.crit_deg))
            row.update(tilt_crit_deg=tilt.crit_deg.astype(np.float32).tolist(), tilt_min_deg=float(tilt.crit_deg.min()),
                       tilt_mean_deg=float(tilt.crit_deg.mean()), tilt_mode=[str(x) for x in tilt.mode],
                       tilt_first_obj=tilt.first_obj.astype(int).tolist(), tilt_min_first_obj=int(tilt.first_obj[k]),
                       tilt_min_mode=str(tilt.mode[k]), tilt_wall=tilt.wall_time)
            if not a.no_lp:
                try:
                    lp = GP.lp_tilt(scene, c, n_dirs=a.n_dirs)
                    row['lp_crit_deg'] = lp.astype(np.float32).tolist()
                    row['lp_min_deg'] = float(np.nanmin(lp)) if np.isfinite(lp).any() else np.nan
                except Exception as e:
                    row['lp_error'] = str(e)[:200]
        cons.append(contact_record(c, {i: o['asset'] for i, o in enumerate(objs)}))


def make_tower_gen(args, wid):
    return TowerGen(args, wid)


def tower_args(argv=None):
    ap = argparse.ArgumentParser(description='Generate tower sequences (see SPEC.md "Trial shards").')
    GP.common_args(ap, TOWERS)
    ap.add_argument('--mix', default='guided=0.6,bridge=0.25,random=0.15',
                    help='candidate mix (bridge falls back to guided when no bridgeable gap exists)')
    ap.add_argument('--k-cands', type=int, default=4, help='candidates per step (first acceptable one is kept)')
    ap.add_argument('--propose-tries', type=int, default=4, help='redraws of a candidate that starts inside the tower')
    ap.add_argument('--max-fails', type=int, default=3, help='stop after this many consecutive failed steps')
    ap.add_argument('--max-objects', type=int, default=12)
    ap.add_argument('--tower-time', type=float, default=300.0, help='wall seconds per tower before stopping')
    ap.add_argument('--max-time', type=float, default=4.0)
    ap.add_argument('--compat-m', type=int, default=16)
    ap.add_argument('--max-base-diag', type=float, default=2.5, help='m: skip huge start objects')
    ap.add_argument('--geom-cache', type=int, default=150)
    ap.add_argument('--no-tilt', dest='tilt', action='store_false', help='skip the tower tilt test per accepted step')
    ap.add_argument('--qa', default=None)
    args = ap.parse_args(argv)
    if args.shard_size == 2000:
        args.shard_size = 400          # rows (attempts); towers are written whole
    return args


def qa_towers(d, out=QA / 'gen', n=8):
    df = GP.load_shards(d)
    acc = df[df.accepted.astype(bool)]
    last = acc.sort_values('n_after').groupby('tower_id').tail(1)
    tall = last.sort_values('tower_height', ascending=False).head(n)

    def placements(r):
        P = np.asarray(r.tower_poses, float).reshape(-1, 7)
        return [Placement(a, p[:3], p[3:], s) for a, p, s in zip(r.tower_ids, P, r.tower_scales)]

    def cap(r):
        return (f'{r.tower_id} n={r.n_after} h={r.tower_height:.2f}m bridges={r.tower_n_bridges}\n'
                f'tilt min {r.get("tilt_min_deg", np.nan):.1f} ' + ','.join(c[:6] for c in r.tower_cats))
    return GP.render_rows(tall, Path(out) / 'towers_tallest.png', placements, cap, cols=4, size=(400, 400))


def main(argv=None):
    args = tower_args(argv)
    if args.qa:
        print(qa_towers(args.qa))
        return
    if not args.hours and not args.n_trials:
        raise SystemExit('give --hours and/or --n-trials (n-trials counts towers)')
    GP.run_main('towers', make_tower_gen, args)


if __name__ == '__main__':
    main()
