"""Composition library: learn how a pool of objects stacks, keep only arrangements that survive perturbation, and
grow them into multi-object units (columns, bridges, rows, nests) that a planner can place as ready-made units.
See COMPOSE.md for the protocol, the file format and results.

    python -m stackgen.compose --ids scan_wood_block scan_cracker_box ... --name app8 --budget 120 --workers 12
    python -m stackgen.compose --ids ... --name app8 --budget 600 --resume       # extends the same library to 600 s
    python -m stackgen.compose --report data/stackgen/compose/app8               # tables + pictures only

    lib = build_library(ids, budget_s=120, workers=8, max_objects=6, scales=(1.0,), out=None, log=print)
    lib = Library.load('data/stackgen/compose/app8')          # or Library.load(ids)
    lib.compositions, lib.pair_matrix, lib.by_kind('bridge')
    instantiate(comp, world_pose7, scale=1.0)                 # -> [(asset_id, pose7, scale_mult), ...]
    verify(comp)                                              # re-simulate one composition from its stored poses
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('MUJOCO_GL', 'egl')

import argparse
import gzip
import hashlib
import heapq
import json
import math
import multiprocessing as mp
import pickle
import signal
import sys
import time
import traceback
from collections import Counter, OrderedDict, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import mujoco
import numpy as np

from . import gen_pairs as GP
from . import sim as S
from .gen_pairs import (G, GRAV, pose_compose, pose_inv, pose_rel, qangle_deg, qmat, qmul, qyaw, scale_patch,
                        scale_rest, world_verts, yaw_about_z)
from .paths import DATA, asset_root, geom_root
from .sim import Placement, Scene

COMPOSE = DATA / 'compose'
GEOM_LOCAL = COMPOSE / '_geom'           # geometry caches this module computes (never written to data/stackgen/geom)
LIB_VERSION = 1
KINDS = ('single', 'pair', 'column', 'bridge', 'row', 'nest')
SOURCES = ('guided', 'aligned', 'placer', 'random', 'nest')
OUTCOMES = ('stacked', 'blew_up', 'unrested', 'top_fell', 'base_moved', 'penetration', 'collides', 'no_proposal',
            'error')
Z = np.array([0.0, 0.0, 1.0])
IDENT7 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

# MuJoCo's default arena (~17 MB) overflows for scenes with many contacts: give every scene 64 MB (malloc'd lazily),
# exactly as gen_towers does (the same guard attribute, so the two wrappers never stack).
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


# ================================================================================================
# configuration (everything that defines the search and the perturbation protocol; stored in library.json)

@dataclass
class Config:
    budget_s: float = 120.0          # total search seconds of the library (cumulative over --resume runs)
    workers: int = 8
    max_objects: int = 6
    scales: tuple = (1.0,)
    seed: int = 0
    pair_frac: float = 0.45          # share of the budget for the pairwise stage (the rest: compositions)
    # rest views
    max_views: int = 6               # stable rest poses per item (as the placed object)
    max_base_views: int = 3          # ... of which the most probable are also used as a base
    min_view_prob: float = 0.02
    # pairwise screening
    sources: tuple = SOURCES
    n_screen: int = 2                # samples per source per (top, base view) cell per round
    screen_rounds: int = 3           # rounds every cell gets (source comparison uses these)
    max_rounds: int = 10             # more rounds while the pairwise budget lasts
    max_tests_per_cell: int = 4      # perturbation-tested distinct placements per (top, base view)
    cluster_pos: float = 0.01        # m: stacked results closer than this (and cluster_rot) are one placement
    cluster_rot: float = 12.0        # deg
    placer_run: str = 'runs/fm2'
    placer_stability: float = 25.0
    placer_guidance: float = 2.0
    placer_batch: int = 192
    nest_below: float = 0.2          # 'nest': the top's COM or lowest point lies over a cavity patch of the base and
                                     # its lowest point is > max(1 cm, this x its height) below the base's top
    # perturbation protocol
    n_trials: int = 12               # perturbed re-runs per placement
    nudge_frac: float = 1 / 3        # ... of which base nudges (kick / gravity tilt, alternating); the rest jitter
    robust_frac: float = 0.75        # robust: survives >= this fraction (sequential test stops once impossible)
    jitter_xy_frac: float = 0.03     # translation sigma = max(jitter_xy_min, frac x object bbox diagonal)
    jitter_xy_min: float = 0.005
    jitter_yaw_deg: float = 10.0
    jitter_tilt_deg: float = 3.0
    lift_min: float = 0.003          # drop height above the settled pose: lift_min + U(0, lift_extra), cumulative
    lift_extra: float = 0.007
    kick_speed: float = 0.05         # m/s horizontal velocity given to every floor object
    nudge_deg: float = 4.0           # gravity tilted this far toward a random azimuth ...
    nudge_s: float = 0.25            # ... for this long, then restored
    tol_pos_min: float = 0.02        # survive: pose relative to the primary parent within max(min, frac x diag)
    tol_pos_frac: float = 0.15
    tol_up_deg: float = 10.0         # ... same rest orientation (up vector) within this
    tol_yaw_deg: float = 30.0
    major_share: float = 0.2         # a parent carrying >= this share of an object's weight is a support relation
    multi_parent_share: float = 0.15  # bridges / caps: each intended parent must carry at least this share
    tilt_max_deg: float = 30.0
    tilt_iters: int = 5
    basin_dirs: int = 6
    basin_ladder: tuple = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16)
    settle_s: float = 4.0
    # compositions
    kinds: tuple = KINDS
    beam: int = 24                   # chains (column / nest) expanded per level (best first)
    branch: int = 4                  # expansions per chain (distinct new objects)
    kind_weights: tuple = (('chain', 0.5), ('bridge', 0.25), ('row', 0.25))
    bridge_fracs: tuple = (0.2, 0.35, 0.5, 0.65)
    row_patterns: tuple = ((2,), (3,), (2, 1), (3, 2), (3, 2, 1))
    min_support_tilt: float = 5.0    # bridge / row units: alone tilt margin of supports and caps (deg)
    sil_res: int = 64
    task_timeout: int = 240

    def d(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}


def _cfg_from(d):
    c = Config()
    for k, v in (d or {}).items():
        if hasattr(c, k):
            setattr(c, k, tuple(map(tuple, v)) if k in ('kind_weights', 'row_patterns') else
                    (tuple(v) if isinstance(v, list) else v))
    return c


# ================================================================================================
# names, items

def item_key(asset_id, scale=1.0):
    return f'{asset_id}@{float(scale):g}'


def parse_key(k):
    a, s = k.rsplit('@', 1)
    return a, float(s)


def default_name(ids, scales=(1.0,)):
    h = hashlib.md5(json.dumps([sorted(set(map(str, ids))), [float(s) for s in scales]]).encode()).hexdigest()[:12]
    return f'lib_{h}'


def short_name(asset_id):
    for p in ('scan_ps_', 'scan_gso_', 'scan_u_', 'scan_', 'synth_'):
        if str(asset_id).startswith(p):
            return str(asset_id)[len(p):]
    return str(asset_id)


def _mtime(p):
    try:
        return os.stat(p).st_mtime
    except OSError:
        return 0.0


def asset_mtime(asset_id):
    return _mtime(asset_root(asset_id) / f'{asset_id}.npz')


def _atomic_write(path, data, mode='w'):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with open(tmp, mode) as f:
        f.write(data)
    os.replace(tmp, path)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not np.isfinite(v) else round(v, 7)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (set, frozenset)):
        return sorted(_jsonable(v) for v in x)
    return x


# ================================================================================================
# geometry (per-process LRU; read-only use of data/stackgen/geom, computed caches go to compose/_geom)

_GEOM = OrderedDict()
_VG = OrderedDict()


def get_geom(asset_id):
    """dict(rest_poses, patches (reachable, per rest pose)). Uses an up-to-date data/stackgen/geom cache when there
    is one (read only), else computes geometry once into data/stackgen/compose/_geom/."""
    asset_id = str(asset_id)
    g = _GEOM.get(asset_id)
    if g is not None:
        _GEOM.move_to_end(asset_id)
        return g
    a_mt = asset_mtime(asset_id)
    d = None
    for root in (geom_root(asset_id), GEOM_LOCAL):
        p = root / f'{asset_id}.pkl.gz'
        if p.exists() and _mtime(p) >= a_mt:
            try:
                with gzip.open(p, 'rb') as f:
                    d = G._GeomUnpickler(f).load()
                if d.get('version') != G.GEOM_VERSION:
                    d = None
            except Exception:
                d = None
            if d is not None:
                break
    if d is None:
        d = G.geom_cache(asset_id, recompute=True, root=GEOM_LOCAL)
    pats = []
    for ps in d['patches']:
        keep = []
        for p in ps:
            if p.reachable:
                p.points = None
                p.point_idx = None
                p._mask = None
                keep.append(p)
        pats.append(keep)
    g = dict(rest_poses=list(d['rest_poses']), patches=pats)
    _GEOM[asset_id] = g
    if len(_GEOM) > 300:
        _GEOM.popitem(last=False)
    return g


def view_geo(asset_id, scale, ri):
    """(RestPose scaled, reachable patches scaled) of rest pose ri."""
    key = (str(asset_id), float(scale), int(ri))
    v = _VG.get(key)
    if v is None:
        g = get_geom(asset_id)
        v = (scale_rest(g['rest_poses'][ri], scale), [scale_patch(p, scale) for p in g['patches'][ri]])
        _VG[key] = v
        if len(_VG) > 3000:
            _VG.popitem(last=False)
    return v


def min_rect_yaw(xy):
    """Yaw that makes the minimum-area bounding rectangle of 2D points axis-aligned, long side on x."""
    h = G.hull2d(np.asarray(xy, float))
    best_area, best = np.inf, 0.0
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]
        if math.hypot(e[0], e[1]) < 1e-9:
            continue
        a = -math.atan2(e[1], e[0])
        c, s = math.cos(a), math.sin(a)
        q = h @ np.array([[c, -s], [s, c]]).T
        ex, ey = float(np.ptp(q[:, 0])), float(np.ptp(q[:, 1]))
        if ex * ey < best_area - 1e-12:
            best_area, best = ex * ey, (a if ex >= ey else a + math.pi / 2)
    return best


# ================================================================================================
# small math

def _rotvec(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(v, float) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _angle(u, v):
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-18), -1, 1))))


def _up_body(q):
    """World up expressed in the body frame (identifies the rest orientation up to yaw)."""
    return qmat(q).T @ Z


def _match_view(views, q, tol=8.0):
    u = _up_body(q)
    best, bi = 180.0, -1
    for v in views:
        a = _angle(u, _up_body(v['quat']))
        if a < best:
            best, bi = a, v['vi']
    return bi if best <= tol else -1


def _wilson(k, n, z=1.96):
    if n <= 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ================================================================================================
# simulation primitives (worker side)

def _reset(sc, P):
    mujoco.mj_resetData(sc.model, sc.data)
    sc.model.opt.gravity[:] = (0.0, 0.0, -GRAV)
    sc.set_poses(P)


def _disp(sc, P0, P1):
    c0, c1 = sc._world_corners(P0), sc._world_corners(P1)
    cd = np.array([np.linalg.norm(a - b, axis=1).max() for a, b in zip(c1, c0)])
    rot = np.array([qangle_deg(a, b) for a, b in zip(P0[:, 3:], P1[:, 3:])])
    return cd, rot


def _settle(sc, max_time, counts=None):
    """Scene.settle plus gen_pairs' creep rule (an unrested state creeping below 5 cm/s gets 2 s more)."""
    res = sc.settle(max_time=max_time)
    if not res.rested and not res.blew_up and res.max_speed < 0.05:
        r2 = sc.settle(max_time=2.0)
        r2.sim_time += res.sim_time
        res = r2
    if counts is not None:
        counts['settles'] += 1
        counts['sim_s'] += res.sim_time
    return res


def _move_thr(sc):
    return np.clip(GP.BASE_MOVE_FRAC * sc.sizes, GP.BASE_MOVE_MIN, GP.BASE_MOVE_MAX)


def _loads(sc, c=None):
    c = sc.contacts() if c is None else c
    L = sc.support_loads(c)
    return c, L / (sc.masses * GRAV)[:, None]


def _min_z(sc, P):
    return np.array([world_verts(g.asset, p, s)[:, 2].min() for g, p, s in zip(sc._geoms, P, sc.scales)])


def _evaluate(sc, P0, res, parents, pre, cfg):
    """gen_pairs' definition of "stacked", generalised to n objects (gen_towers' acceptance):
    floor objects (parents == [-1]) stay on the floor, carried by nothing else, and (pre) do not move beyond
    clip(3% bbox diag, 5 mm, 3 cm) / 5 deg; every other object is carried by its intended parents (> 5% of its weight
    each; >= multi_parent_share each when there are several), 0.5-1.5 of its weight from objects, no floor contact,
    lowest point > 1 mm; pre-settled objects do not move; everything rested; penetration <= 5 mm.
    For a pair (base pre-settled, top new) this is exactly PairGen.simulate's `stacked`."""
    n = sc.n
    out = dict(accepted=False, outcome='blew_up', rested=bool(res.rested), sim_time=float(res.sim_time))
    if res.blew_up or not np.isfinite(res.poses).all():
        return out
    P = res.poses
    cd, rot = _disp(sc, P0, P)
    thr = _move_thr(sc)
    c, share = _loads(sc)
    Sg = share > 0.05
    floor_touch = np.zeros(n, bool)
    floor_touch[c.b[c.a == -1]] = True
    minz = _min_z(sc, P)
    max_pen = float(max(0.0, -c.dist.min())) if len(c) else 0.0
    fell = moved = over = False
    for i in range(n):
        if list(parents[i]) == [-1]:
            if not Sg[i, n] or Sg[i, :n].any():
                moved = True
            if pre[i] and (cd[i] > thr[i] or rot[i] > GP.BASE_ROT_MAX):
                moved = True
        else:
            # net support: what objects push up on i minus what objects above push down on it, / weight
            # (gen_pairs' top_load_frac for an object that carries nothing)
            w_i = sc.masses[i] * GRAV
            load = float(share[i, :n].sum() - (share[:, i] * sc.masses * GRAV).sum() / w_i)
            ok = (not floor_touch[i]) and minz[i] > GP.FLOOR_GAP and load >= GP.MIN_LOAD_FRAC \
                and all(Sg[i, j] for j in parents[i])
            if len(parents[i]) > 1:
                ok = ok and all(share[i, j] >= cfg['multi_parent_share'] for j in parents[i])
            fell |= not ok
            over |= load > GP.MAX_LOAD_FRAC
            if pre[i] and (cd[i] > thr[i] or rot[i] > GP.BASE_ROT_MAX):
                moved = True
    outcome = ('unrested' if not res.rested else 'top_fell' if fell else 'base_moved' if moved else
               'penetration' if (max_pen > GP.MAX_PEN or over) else 'stacked')
    out.update(accepted=outcome == 'stacked', outcome=outcome, P=P, share=share, minz=minz, max_pen=max_pen,
               corner_disp=cd, rot_deg=rot)
    return out


def _relation(share, major):
    """Per object: frozenset of major parents (>= major share of its weight; -1 = floor) and the primary parent."""
    n = share.shape[0]
    rel, prim = [], []
    for i in range(n):
        js = np.flatnonzero(share[i] >= major)
        rel.append(frozenset(int(j) if j < n else -1 for j in js))
        k = int(np.argmax(share[i]))
        prim.append(k if k < n else -1)
    return rel, prim


def _pose_dev(Pt, Pr, i, j):
    """Object i relative to j (-1: world) in trial Pt vs reference Pr: (position m, up-vector deg, yaw deg)."""
    if j >= 0:
        a, b = pose_rel(Pt[j], Pt[i]), pose_rel(Pr[j], Pr[i])
    else:
        a, b = Pt[i], Pr[i]
    dpos = float(np.linalg.norm(a[:3] - b[:3]))
    up = _angle(_up_body(Pt[i, 3:]), _up_body(Pr[i, 3:]))
    D = qmat(a[3:]) @ qmat(b[3:]).T
    yaw = abs(float(np.degrees(np.arctan2(D[1, 0], D[0, 0]))))
    return dpos, up, yaw


def _levels(rel):
    n = len(rel)
    lev = np.zeros(n, int)
    for _ in range(n + 1):
        ch = False
        for i in range(n):
            ps = [j for j in rel[i] if j >= 0]
            v = 1 + max(lev[j] for j in ps) if ps else 0
            if v != lev[i] and v <= n:
                lev[i] = v
                ch = True
        if not ch:
            break
    return lev


def _descendants(rel):
    n = len(rel)
    kids = [[j for j in range(n) if i in rel[j]] for i in range(n)]
    out = []
    for i in range(n):
        seen, st = set(), list(kids[i])
        while st:
            k = st.pop()
            if k not in seen and k != i:
                seen.add(k)
                st.extend(kids[k])
        out.append(sorted(seen))
    return out


def _depenetrate(sc, P, movable, level, desc, tol=0.001, max_iter=8):
    """Lift movable objects (and everything they carry) out of any penetration deeper than tol."""
    P = P.copy()
    mv = set(movable)
    for _ in range(max_iter):
        sc.set_poses(P)
        c = sc.contacts()
        bad = c.dist < -tol
        if not bad.any():
            break
        lift = np.zeros(sc.n)
        for a, b, d in zip(c.a[bad], c.b[bad], c.dist[bad]):
            cand = [int(x) for x in (a, b) if x >= 0 and int(x) in mv]
            if not cand:
                continue
            k = max(cand, key=lambda x: level[x])
            lift[k] = max(lift[k], -float(d) + 0.002)
        if not lift.any():
            break
        tot = lift.copy()
        for k in np.flatnonzero(lift):
            for ch in desc[k]:
                tot[ch] = max(tot[ch], lift[k])
        P[:, 2] += tot
    return P


def _jitter_pose(p, com_local, sig_xy, rng, cfg):
    R = qmat(p[3:])
    com = p[:3] + R @ com_local
    yaw = np.radians(rng.normal(0.0, cfg['jitter_yaw_deg']))
    ax = rng.normal(size=2)
    ax = np.r_[ax / (np.linalg.norm(ax) + 1e-12), 0.0]
    tilt = np.radians(rng.normal(0.0, cfg['jitter_tilt_deg']))
    Rj = _rotvec(ax * tilt) @ _rotvec(Z * yaw)
    pos = com + Rj @ (p[:3] - com)
    pos[:2] += rng.normal(0.0, sig_xy, 2)
    return np.r_[pos, G.mat_to_quat(Rj @ R)]


# ================================================================================================
# robustness: verify, tilt test, perturbation trials, basin (worker side)

def _same(sc, res, P_ref, rel_ref, prim_ref, tol_pos, cfg):
    """Did a perturbed trial end in the reference configuration? -> (ok, max position deviation, reason)."""
    if res.blew_up or not np.isfinite(res.poses).all():
        return False, float('nan'), 'blew_up'
    if not res.rested:
        return False, float('nan'), 'unrested'
    P = res.poses
    c, share = _loads(sc)
    rel, _ = _relation(share, cfg['major_share'])
    if rel != rel_ref:
        return False, float('nan'), 'relation'
    if len(c) and -c.dist.min() > GP.MAX_PEN:
        return False, float('nan'), 'penetration'
    devs = [0.0]
    for i in range(sc.n):
        j = prim_ref[i]
        if j == -1 and i == 0:
            _, up, _ = _pose_dev(P, P_ref, i, -1)
            if up > cfg['tol_up_deg']:
                return False, float('nan'), 'pose'
            continue
        if j == -1:
            j = 0
        dpos, up, yaw = _pose_dev(P, P_ref, i, j)
        if dpos > tol_pos[i] or up > cfg['tol_up_deg'] or yaw > cfg['tol_yaw_deg']:
            return False, dpos, 'pose'
        devs.append(dpos)
    return True, max(devs), ''


def _trial(sc, P_ref, ttype, rng, ctx, cfg, counts):
    n = sc.n
    P = P_ref.copy()
    _reset(sc, P)
    if ttype == 'jitter':
        lift = np.zeros(n)
        for i in ctx['order']:
            if i not in ctx['jit_set']:
                continue
            base = max([lift[j] for j in ctx['rel'][i] if j >= 0], default=0.0)
            lift[i] = base + cfg['lift_min'] + rng.uniform(0.0, cfg['lift_extra'])
            P[i] = _jitter_pose(P[i], sc._com_local[i], ctx['sig_xy'][i], rng, cfg)
            P[i, 2] += lift[i]
        P = _depenetrate(sc, P, ctx['jit'], ctx['level'], ctx['desc'])
        _reset(sc, P)
    elif ttype == 'kick':
        th = rng.uniform(0, 2 * np.pi)
        v = cfg['kick_speed'] * np.array([np.cos(th), np.sin(th), 0.0])
        for i in ctx['floor']:
            a = sc._dadr[i]
            if a >= 0:
                sc.data.qvel[a:a + 3] = v
    elif ttype == 'tilt':
        az = rng.uniform(0, 2 * np.pi)
        t = np.radians(cfg['nudge_deg'])
        sc.model.opt.gravity[:] = GRAV * np.array([np.sin(t) * np.cos(az), np.sin(t) * np.sin(az), -np.cos(t)])
        nst = int(round(cfg['nudge_s'] / sc.model.opt.timestep))
        sc.step(nst)
        counts['sim_s'] += nst * sc.model.opt.timestep
        sc.model.opt.gravity[:] = (0.0, 0.0, -GRAV)
    res = _settle(sc, cfg['settle_s'], counts)
    return _same(sc, res, P_ref, ctx['rel'], ctx['prim'], ctx['tol_pos'], cfg)


def _basin(sc, P_ref, k, ctx, cfg, rng, counts):
    """Approximate tolerance radius of object k: per direction, the largest horizontal offset of its start (from
    the reference, +lift_min) that still ends supported by the same parents with nothing else moving."""
    j = ctx['prim'][k]
    dmax = 0.5 * (sc.sizes[k] + (sc.sizes[j] if j >= 0 else sc.sizes[k]))
    ladder = [d for d in cfg['basin_ladder'] if d <= dmax] or [cfg['basin_ladder'][0]]
    thr = _move_thr(sc)
    others = [i for i in range(sc.n) if i != k and i not in ctx['desc'][k]]
    phase = rng.uniform(0, 2 * np.pi)

    def ok_at(d, phi):
        P = P_ref.copy()
        sh = d * np.array([np.cos(phi), np.sin(phi)])
        for i in [k] + list(ctx['desc'][k]):
            P[i, :2] += sh
            P[i, 2] += cfg['lift_min']
        _reset(sc, P)
        P = _depenetrate(sc, P, [k] + list(ctx['desc'][k]), ctx['level'], ctx['desc'])
        _reset(sc, P)
        res = _settle(sc, cfg['settle_s'], counts)
        if res.blew_up or not res.rested or not np.isfinite(res.poses).all():
            return False
        _, share = _loads(sc)
        rel, _ = _relation(share, cfg['major_share'])
        if rel[k] != ctx['rel'][k]:
            return False
        cd, rot = _disp(sc, P, res.poses)
        return bool(all(cd[i] <= thr[i] and rot[i] <= GP.BASE_ROT_MAX for i in others))

    tols = []
    for m in range(cfg['basin_dirs']):
        phi = phase + 2 * np.pi * m / cfg['basin_dirs']
        best, fail = 0.0, None
        for d in ladder:
            if ok_at(d, phi):
                best = d
            else:
                fail = d
                break
        if fail is not None:
            lo, hi = best, fail
            for _ in range(2):
                mid = 0.5 * (lo + hi)
                if ok_at(mid, phi):
                    lo = mid
                else:
                    hi = mid
            best = lo
        tols.append(float(best))
    return tols


def _robust(sc, P_ref, cfg, rng, basin_idx=None, counts=None):
    """Verify (re-settle the stored state), 8-direction tilt test, N perturbed re-runs, basin of object basin_idx.
    -> (robustness dict, verified reference poses)."""
    counts = counts if counts is not None else Counter()
    n = sc.n
    t0 = time.perf_counter()
    rob = dict(survive_frac=0.0, n_trials=0, n_survive=0, robust=False, stable_ref=False, early_stop=False,
               pose_spread_m=None, tilt_min_deg=None, tilt_dirs_deg=None, static0=None, tolerance_m=None,
               tolerance_dirs_m=None, verify_disp_m=None, fail_reasons={})
    _reset(sc, P_ref)
    res = _settle(sc, 2.0, counts)
    if res.blew_up or not np.isfinite(res.poses).all():
        rob['fail_reasons'] = {'verify_blew_up': 1}
        return rob, P_ref
    P_v = res.poses.copy()
    cd, rot = _disp(sc, P_ref, P_v)
    thr = _move_thr(sc)
    stable = bool(res.rested and (cd <= thr).all() and (rot <= GP.BASE_ROT_MAX).all())
    rob.update(verify_disp_m=float(cd.max()), stable_ref=stable)
    if not stable:
        rob['fail_reasons'] = {'verify_moved': 1}
        return rob, P_v
    c, share = _loads(sc)
    rel, prim = _relation(share, cfg['major_share'])
    rob['parents'] = [sorted(r) for r in rel]
    z0 = sc.tilt_test(n_dirs=1, max_deg=0.01, iters=0)
    tl = sc.tilt_test(n_dirs=8, max_deg=cfg['tilt_max_deg'], iters=cfg['tilt_iters'])
    counts['tilt_sims'] += int(z0.n_trials + tl.n_trials)
    counts['sim_s'] += float(z0.sim_time + tl.sim_time)
    rob.update(static0=bool(z0.capped[0]), tilt_min_deg=float(tl.crit_deg.min()),
               tilt_dirs_deg=[float(x) for x in tl.crit_deg], tilt_mode=[str(x) for x in tl.mode],
               tilt_first_obj=[int(x) for x in tl.first_obj], tilt_resolution_deg=float(tl.resolution_deg))
    if not rob['static0']:
        rob['tilt_min_deg'] = 0.0
    level = _levels(rel)
    desc = _descendants(rel)
    jit = [i for i in range(n) if -1 not in rel[i]] or list(range(n))
    ctx = dict(rel=rel, prim=prim, level=level, desc=desc, jit=jit, jit_set=set(jit),
               order=sorted(range(n), key=lambda i: level[i]), floor=[i for i in range(n) if -1 in rel[i]],
               tol_pos=np.maximum(cfg['tol_pos_min'], cfg['tol_pos_frac'] * sc.sizes),
               sig_xy=np.maximum(cfg['jitter_xy_min'], cfg['jitter_xy_frac'] * sc.sizes))
    nt = int(cfg['n_trials'])
    nn = int(round(nt * cfg['nudge_frac']))
    nj = nt - nn
    types = []                       # spread the nudges evenly among the jitter trials
    for m in range(nt):
        types.append('nudge' if nn and (m + 1) * nn // nt > m * nn // nt else 'jitter')
    k_n = 0
    for m, t in enumerate(types):
        if t == 'nudge':
            types[m] = ('kick', 'tilt')[k_n % 2]
            k_n += 1
    allowed = nt - int(math.ceil(cfg['robust_frac'] * nt - 1e-9))
    n_ok, fails, devs = 0, 0, []
    by = Counter()
    reasons = Counter()
    for t in types:
        ok, dev, why = _trial(sc, P_v, t, rng, ctx, cfg, counts)
        by[(t, ok)] += 1
        if ok:
            n_ok += 1
            devs.append(dev)
        else:
            fails += 1
            reasons[f'{t}:{why}'] += 1
            if fails > allowed:
                rob['early_stop'] = True
                break
    run = n_ok + fails
    rob.update(n_trials=run, n_survive=n_ok, survive_frac=n_ok / max(run, 1),
               n_jitter=sum(v for (t, _), v in by.items() if t == 'jitter'),
               n_jitter_ok=by[('jitter', True)], n_kick=by[('kick', True)] + by[('kick', False)],
               n_kick_ok=by[('kick', True)], n_tilt=by[('tilt', True)] + by[('tilt', False)],
               n_tilt_ok=by[('tilt', True)], fail_reasons=dict(reasons),
               pose_spread_m=float(np.sqrt(np.mean(np.square(devs)))) if devs else None)
    rob['robust'] = bool(not rob['early_stop'] and run >= nt and n_ok / run >= cfg['robust_frac'] - 1e-9)
    if rob['robust'] and basin_idx is not None and 0 <= basin_idx < n and -1 not in rel[basin_idx]:
        tols = _basin(sc, P_v, basin_idx, ctx, cfg, rng, counts)
        rob.update(tolerance_m=float(min(tols)), tolerance_dirs_m=tols, tolerance_obj=int(basin_idx))
    rob['wall_s'] = time.perf_counter() - t0
    _reset(sc, P_v)
    return rob, P_v


# ================================================================================================
# worker tasks (top-level functions: picklable; each catches its own errors)

class _TaskTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _TaskTimeout('task timed out')


def _guard(fn, spec):
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(int(spec.get('cfg', {}).get('task_timeout', 240)))
    t0 = time.perf_counter()
    try:
        out = fn(spec)
    except Exception as e:
        out = dict(error=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-2000:])
    finally:
        signal.alarm(0)
    out['key'] = spec.get('key')
    out['wall'] = time.perf_counter() - t0
    out['pid'] = os.getpid()
    return out


def _worker_init():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def task_prep(spec):
    return _guard(_prep, spec)


def task_screen(spec):
    return _guard(_screen, spec)


def task_build(spec):
    return _guard(_build, spec)


def _prep(spec):
    """Rest views of one item: stable rest poses (geometry module), yawed so the min-area rectangle of the
    object's xy shadow is axis-aligned (long side on x), settled alone; kept if they stay put (rot <= 8 deg)."""
    aid, s, cfg = spec['asset'], float(spec['scale']), spec['cfg']
    ast = S.get_asset(aid)
    g = get_geom(aid)
    rests = g['rest_poses']
    ext = (np.asarray(ast.bbox_max) - ast.bbox_min) * s
    out = dict(asset=aid, scale=s, mass=float(ast.mass * s ** 3), ext=ext.tolist(), diag=float(np.linalg.norm(ext)),
               n_pieces=int(ast.n_pieces), category=str(ast.category), n_rest=len(rests), views=[], rejected=[])
    order = [i for i in range(len(rests)) if rests[i].prob >= cfg['min_view_prob'] or rests[i].is_upright]
    order = sorted(order, key=lambda i: -rests[i].prob)
    counts = Counter()
    for ri in order:
        if len(out['views']) >= cfg['max_views']:
            break
        r, pats = view_geo(aid, s, ri)
        psi = min_rect_yaw(r.shadow) if r.shadow is not None and len(r.shadow) >= 3 else 0.0
        q = qmul(qyaw(psi), r.quat)
        nominal = np.r_[0.0, 0.0, r.z, q]
        sc = Scene([Placement(aid, np.r_[0.0, 0.0, r.z + 0.001], q, s)])
        P0 = sc.poses()
        res = _settle(sc, 3.0, counts)
        cd, rot = _disp(sc, P0, res.poses)
        if res.blew_up or not res.rested or rot[0] > 8.0 or cd[0] > max(0.01, 0.05 * out['diag']):
            out['rejected'].append(dict(ri=ri, rested=bool(res.rested), rot=float(rot[0]), disp=float(cd[0])))
            continue
        P = res.poses[0].copy()
        P[:2] -= P[:2]                       # re-centre the settled drift (translation is free)
        if any(_angle(_up_body(P[3:]), _up_body(v['settled'][3:])) < 5.0 for v in out['views']):
            continue                         # settles into a view we already have
        V = world_verts(ast, P, s)
        lo, hi = V.min(0), V.max(0)
        com_h = float((P[:3] + qmat(P[3:]) @ (np.asarray(ast.com) * s))[2])
        if any(np.abs(np.r_[hi - lo, com_h] - np.r_[np.asarray(v['hi']) - v['lo'], v['com_h']]).max() < 0.002
               for v in out['views']):
            out['rejected'].append(dict(ri=ri, duplicate=True))
            continue                         # same shape as a kept view (opposite faces of a box)
        sc.set_poses(P[None])
        tl = sc.tilt_test(n_dirs=8, max_deg=cfg['tilt_max_deg'], iters=cfg['tilt_iters'])
        top = None
        cands = [p for p in pats if not p.is_cavity and p.area >= 4e-4]
        if cands:
            p = max(cands, key=lambda p: (p.height, p.area))
            h, poly = p.to_world(nominal)
            T = pose_compose(P, pose_inv(nominal))
            polyw = (np.c_[poly, np.full(len(poly), h)] @ qmat(T[3:]).T + T[:3])
            top = dict(height=float(polyw[:, 2].mean()), area=float(p.area), inradius=float(p.inradius),
                       polygon=polyw[:, :2].tolist(), lo=polyw[:, :2].min(0).tolist(), hi=polyw[:, :2].max(0).tolist())
        fp = np.asarray(r.footprint) @ G.rot2(psi).T if len(r.footprint) else np.zeros((0, 2))
        out['views'].append(dict(
            vi=len(out['views']), ri=int(ri), yaw=float(psi), quat=q.tolist(), nominal=nominal.tolist(),
            settled=P.tolist(), prob=float(r.prob), is_upright=bool(r.is_upright), lo=lo.tolist(), hi=hi.tolist(),
            com_h=com_h,
            top_z=float(hi[2]), footprint=fp.tolist(), footprint_area=float(r.footprint_area),
            n_patches=len(pats), n_cavities=sum(1 for p in pats if p.is_cavity), top_patch=top,
            alone_tilt=[float(x) for x in tl.crit_deg], alone_tilt_min=float(tl.crit_deg.min()),
            geom_margin_min=float(r.min_margin_deg)))
    out['counts'] = dict(counts)
    return out


# -- proposals --------------------------------------------------------------------------------------

def _pick_view(rng, tviews):
    w = np.array([v['prob'] + 0.1 for v in tviews])
    return int(rng.choice(len(tviews), p=w / w.sum()))


def _propose(src, rng, bv, tviews, top_asset, s_t, cfg):
    """-> (pose0 world, requested top view index) or (None, -1). The base is at bv['settled'] (canonical yaw,
    centred at the origin); `nominal` is its geometric rest pose, T the small nominal -> settled correction."""
    nominal, settled = np.asarray(bv['nominal']), np.asarray(bv['settled'])
    T = pose_compose(settled, pose_inv(nominal))
    _, pats = view_geo(bv['asset'], bv['scale'], bv['ri'])
    top = S.get_asset(top_asset)
    if src in ('guided', 'aligned'):
        if not pats or not tviews:
            return None, -1
        j = _pick_view(rng, tviews)
        tv = tviews[j]
        r_t, _ = view_geo(top_asset, s_t, tv['ri'])
        if src == 'guided':                  # gen_pairs' guided mode: patch by sqrt(area) x (0.25 + fit), anywhere
            fits = [G.fit_score(r_t, p) for p in pats]
            w = np.array([np.sqrt(p.area) * (0.25 + f['score']) for p, f in zip(pats, fits)])
            order = rng.choice(len(pats), size=min(3, len(pats)), replace=False, p=w / w.sum())
            for k in order:
                pose = G.propose_on_patch(r_t, nominal, pats[int(k)], rng, gap=float(rng.uniform(0.002, 0.01)))
                if pose is not None:
                    return pose_compose(T, pose), j
        else:                                # centred on the patch, edges aligned (0/90/180/270 deg)
            w = np.array([p.area for p in pats])
            k = int(rng.choice(len(pats), p=w / w.sum()))
            yaws = [tv['yaw'] - bv['yaw'] + m * np.pi / 2 for m in range(4)]
            pose = G.propose_on_patch(r_t, nominal, pats[k], rng, gap=float(rng.uniform(0.002, 0.006)), yaws=yaws,
                                      center=True, xy_jitter=0.004, min_support=0.5, max_tries=16)
            if pose is not None:
                return pose_compose(T, pose), j
        return None, j
    if src == 'random':                      # baseline: a rest view, random yaw, random offset over the base
        j = _pick_view(rng, tviews) if tviews else -1
        if j < 0:
            return None, -1
        r_t, _ = view_geo(top_asset, s_t, tviews[j]['ri'])
        q = qmul(qyaw(rng.uniform(0, 2 * np.pi)), r_t.quat)
        R = qmat(q)
        V = (np.asarray(top.hull_verts, float) * s_t) @ R.T
        com_off = R @ (np.asarray(top.com) * s_t)
        lo, hi = np.asarray(bv['lo'])[:2], np.asarray(bv['hi'])[:2]
        c, h = (lo + hi) / 2, (hi - lo) / 2 * 1.15
        xy = c + rng.uniform(-1, 1, 2) * h - com_off[:2]
        z = bv['top_z'] + float(rng.uniform(0.002, 0.02)) - V[:, 2].min()
        return np.r_[xy, z, q], j
    if src == 'nest':                        # gen_pairs' nest mode: into a cavity patch of the base
        cav = [p for p in pats if p.is_cavity]
        if not cav or not tviews:
            return None, -1
        j = _pick_view(rng, tviews)
        r_t, _ = view_geo(top_asset, s_t, tviews[j]['ri'])
        pat = cav[int(rng.integers(len(cav)))]
        psi = G._patch_yaw(pat, nominal)
        c = G.rot2(psi) @ pat.incenter + nominal[:2]
        jit = rng.normal(size=2) * 0.15 * pat.inradius
        q = qmul(qyaw(rng.uniform(0, 2 * np.pi)), r_t.quat)
        R = qmat(q)
        com_off = R @ (np.asarray(top.com) * s_t)
        V = (np.asarray(top.hull_verts, float) * s_t) @ R.T
        z = bv['top_z'] + float(rng.uniform(0.003, 0.015)) - V[:, 2].min()
        return pose_compose(T, np.r_[c + jit - com_off[:2], z, q]), j
    raise ValueError(src)


def _drop(sc, base_P, top_pose, gap=0.004, max_iter=8):
    """eval_placement.drop_pose on an existing 2-object scene: lift by gap, then out of any penetration."""
    top = np.array(top_pose, float)
    top[2] += gap
    for _ in range(max_iter):
        sc.set_poses(np.stack([base_P, top]))
        c = sc.contacts()
        m = (c.a == 1) | (c.b == 1)
        pen = float(max(0.0, -c.dist[m].min())) if m.any() else 0.0
        if pen < 0.001:
            break
        top[2] += pen + 0.003
    return top


def _in_cavity(pats, nominal, Pb, Pt, Vt, top, s_t):
    """True if the top's COM or its lowest point lies over a cavity patch of the base (its final pose Pb)."""
    cav = [p for p in pats if p.is_cavity]
    if not cav:
        return False
    D_inv = pose_inv(pose_compose(np.asarray(Pb, float), pose_inv(nominal)))   # final base -> nominal frame
    com = np.asarray(Pt[:3]) + qmat(Pt[3:]) @ (np.asarray(top.com, float) * s_t)
    pts = np.stack([com, Vt[int(np.argmin(Vt[:, 2]))]])
    w = pts @ qmat(D_inv[3:]).T + D_inv[:3]
    for p in cav:
        try:
            psi = G._patch_yaw(p, nominal)
        except ValueError:
            continue
        xy = (w[:, :2] - nominal[:2]) @ G.rot2(psi)
        if p.contains(xy).any():
            return True
    return False


def _screen(spec):
    """One (top item, base view) cell, one round: every source proposes n samples; each is simulated and labelled
    with gen_pairs' definition of stacked. Returns compact arrays (+ final poses of the stacked ones)."""
    cfg = spec['cfg']
    bv, tviews = spec['base_view'], spec['top_views']
    top_asset, s_t = spec['top_asset'], float(spec['top_scale'])
    base_P = np.asarray(bv['settled'], float)
    rng = np.random.default_rng(spec['seed'])
    counts = Counter()
    rec = defaultdict(list)
    base_top = float(bv['top_z'])
    nominal = np.asarray(bv['nominal'], float)
    _, pats = view_geo(bv['asset'], bv['scale'], bv['ri'])
    top = S.get_asset(top_asset)
    jobs = []
    for src, n in spec['sources']:
        for m in range(n):
            jobs.append((src, m))
    pl = spec.get('placer_poses')
    for src, m in jobs:
        sc = None
        try:
            if src == 'placer':
                if pl is None or m >= len(pl):
                    continue
                pose0, vreq = np.asarray(pl[m], float), -1
            else:
                pose0, vreq = _propose(src, rng, bv, tviews, top_asset, s_t, cfg)
            if pose0 is None:
                rec['src'].append(src); rec['vreq'].append(vreq); rec['outcome'].append('no_proposal')
                rec['top_view'].append(-1); rec['rel'].append(np.full(7, np.nan)); rec['height'].append(np.nan)
                rec['below_rim'].append(np.nan)
                rec['in_cav'].append(False)
                continue
            sc = Scene([Placement(bv['asset'], base_P[:3], base_P[3:], bv['scale']),
                        Placement(top_asset, pose0[:3], pose0[3:], s_t)])
            if src == 'placer':
                pose0 = _drop(sc, base_P, pose0)
            P0 = np.stack([base_P, pose0])
            _reset(sc, P0)
            res = _settle(sc, cfg['settle_s'], counts)
            ev = _evaluate(sc, P0, res, [[-1], [0]], [True, False], cfg)
            rec['src'].append(src); rec['vreq'].append(vreq); rec['outcome'].append(ev['outcome'])
            if 'P' in ev:
                P = ev['P']
                Vt = world_verts(S.get_asset(top_asset), P[1], s_t)
                rec['top_view'].append(_match_view(tviews, P[1, 3:]))
                rec['rel'].append(pose_rel(P[0], P[1]))
                rec['height'].append(float(max(Vt[:, 2].max(), base_top)))
                rec['below_rim'].append(float(base_top - Vt[:, 2].min()))
                rec['in_cav'].append(_in_cavity(pats, nominal, P[0], P[1], Vt, top, s_t))
                if ev['accepted']:
                    rec['stacked_idx'].append(len(rec['src']) - 1)
                    rec['poses'].append(P.copy())
                    rec['top_h'].append(float(np.ptp(Vt[:, 2])))
            else:
                rec['top_view'].append(-1); rec['rel'].append(np.full(7, np.nan)); rec['height'].append(np.nan)
                rec['below_rim'].append(np.nan)
                rec['in_cav'].append(False)
        except _TaskTimeout:
            raise
        except Exception as e:
            counts['errors'] += 1
            rec['src'].append(src); rec['vreq'].append(-1); rec['outcome'].append('error')
            rec['top_view'].append(-1); rec['rel'].append(np.full(7, np.nan)); rec['height'].append(np.nan)
            rec['below_rim'].append(np.nan)
            rec['in_cav'].append(False)
            counts['last_error'] = f'{type(e).__name__}: {e}'[:200]
        finally:
            if sc is not None:
                sc.close()
    out = dict(cell=spec['cell'], round=spec['round'], counts=dict(counts))
    for k in ('src', 'vreq', 'outcome', 'top_view', 'height', 'below_rim', 'in_cav', 'stacked_idx', 'top_h'):
        out[k] = list(rec.get(k, []))
    out['rel'] = np.array(rec['rel'], np.float32).reshape(-1, 7)
    out['poses'] = np.array(rec.get('poses', []), np.float64).reshape(-1, 2, 7)
    return out


def _build(spec):
    """Build a composition from start poses (or take an already settled state), check acceptance, then run the
    robustness protocol. spec: objs [dict(asset, scale, pose, parents, pre)], settled (bool), basin_idx, seed."""
    cfg = spec['cfg']
    objs = spec['objs']
    counts = Counter()
    rng = np.random.default_rng(spec['seed'])
    P0 = np.array([o['pose'] for o in objs], float)
    sc = Scene([Placement(o['asset'], p[:3], p[3:], o['scale']) for o, p in zip(objs, P0)])
    try:
        out = dict(accepted=False, outcome='', counts=counts)
        if not spec.get('settled'):
            _reset(sc, P0)
            c0 = sc.contacts()
            pen0 = float(max(0.0, -c0.dist.min())) if len(c0) else 0.0
            if pen0 > 0.003:
                out['outcome'] = 'collides'
                out['init_pen'] = pen0
                return out
            res = _settle(sc, cfg['settle_s'], counts)
            ev = _evaluate(sc, P0, res, [o['parents'] for o in objs], [bool(o.get('pre')) for o in objs], cfg)
            out['outcome'] = ev['outcome']
            if not ev['accepted']:
                return out
            P_ref = ev['P']
        else:
            P_ref = P0
        rob, P_v = _robust(sc, P_ref, cfg, rng, spec.get('basin_idx'), counts)
        out.update(accepted=bool(rob['stable_ref']), outcome='stacked' if rob['stable_ref'] else 'verify_moved',
                   robustness=rob, poses=P_v)
        return out
    finally:
        out['counts'] = dict(counts)
        sc.close()


# ================================================================================================
# the learned placer as a batched proposal source (main process, GPU)

class PlacerSource:
    """Placer('data/stackgen/runs/fm2') sampling many (base, top) scenes per call. Uses a private, empty cloud bank
    (clouds of the pool are computed on demand) so GPU memory stays small."""

    def __init__(self, run_dir, device='cuda'):
        import torch
        from .dataset import CloudBank
        from .model import Placer
        self.torch = torch
        self.device = device
        bank = CloudBank(device=device, cache=Path('/nonexistent_compose_bank'), dtype=torch.float32)
        self.pl = Placer(run_dir, device=device, bank=bank)

    def sample(self, scenes, k, stability=25.0, guidance=2.0, seed=0, steps=50):
        """scenes: [(base_id, base_scale, base_pose7, top_id, top_scale)] -> (B, k, 7) world resting guesses."""
        torch = self.torch
        from .model import build_scene, frame_to_world, mat_to_quat_np, pose_points, sample_flow, scene_scalars
        pl, dev = self.pl, self.device
        B = len(scenes)
        rows_b = pl.bank.rows([s[0] for s in scenes])
        rows_t = pl.bank.rows([s[3] for s in scenes])
        clouds = pl.bank.clouds
        sub = pl.flow.point_subset(clouds.shape[1], False, dev)
        cb = clouds[torch.as_tensor(rows_b, device=dev)][:, sub].float()
        ct = clouds[torch.as_tensor(rows_t, device=dev)][:, sub].float()
        sb = torch.tensor([float(s[1]) for s in scenes], device=dev)
        st = torch.tensor([float(s[4]) for s in scenes], device=dev)
        poses = torch.tensor(np.array([np.asarray(s[2], np.float32) for s in scenes]), device=dev)
        ctx = pose_points(cb, sb, poses)[:, None]
        sc = build_scene(ctx, torch.ones(B, 1, dtype=torch.bool, device=dev), ct, st)
        m_ctx = pl.bank.mass[torch.as_tensor(rows_b, device=dev)] * sb ** 3
        m_top = pl.bank.mass[torch.as_tensor(rows_t, device=dev)] * st ** 3
        scal = scene_scalars(sc, st, m_top, m_ctx)
        g = torch.Generator(device=dev).manual_seed(int(seed))
        cond = None if stability is None else torch.full((B,), float(stability), device=dev)
        with torch.no_grad():
            x = sample_flow(pl.flow, sc, scal, n=k, cond=cond, guidance=guidance, steps=steps, generator=g)
            scr = {kk: (v.repeat_interleave(k, 0) if torch.is_tensor(v) else v) for kk, v in sc.items()}
            pos, R = frame_to_world(x, scr)
        out = np.c_[pos.cpu().numpy(), mat_to_quat_np(R.cpu().numpy())]
        return out.reshape(B, k, 7)


# ================================================================================================
# the search (main process)

def _view_min(v):
    """The fields of a view the workers need."""
    return {k: v[k] for k in ('vi', 'ri', 'yaw', 'quat', 'nominal', 'settled', 'prob', 'lo', 'hi', 'top_z',
                              'asset', 'scale')}


class Builder:
    def __init__(self, ids, cfg, out=None, name=None, resume=False, log=print):
        self.cfg = cfg
        self.ids = sorted(set(map(str, ids)))
        self.name = name or default_name(self.ids, cfg.scales)
        self.dir = Path(out) if out else COMPOSE / self.name
        self.log = log
        self.resume = resume
        self.items = [item_key(a, s) for a in self.ids for s in cfg.scales]
        self.st = None
        self.placer = None
        self.phase = 'init'
        self.msg = ''

    # -- state ----------------------------------------------------------------------------------------
    def _mtimes(self):
        return {a: asset_mtime(a) for a in self.ids}

    def _new_state(self):
        return dict(version=LIB_VERSION, name=self.name, ids=self.ids, scales=list(self.cfg.scales),
                    items=self.items, mtimes=self._mtimes(), cfg=self.cfg.d(), elapsed_s=0.0, runs=[],
                    views={}, singles_done=set(), cells=[], cell_index={}, cell_rounds=[],
                    trials=[], clusters=[], cell_clusters=defaultdict(list), cell_tests=Counter(),
                    comps={}, done=set(), chain_level_count=Counter(), counts=Counter(), screen_round=0,
                    test_results={}, phase_time=Counter(), sources_meta={})

    def _load_state(self):
        p = self.dir / 'state.pkl'
        if not (self.resume and p.exists()):
            return self._new_state()
        with open(p, 'rb') as f:
            st = pickle.load(f)
        if st.get('version') != LIB_VERSION or sorted(st['ids']) != self.ids or \
                [float(s) for s in st['scales']] != [float(s) for s in self.cfg.scales]:
            self.log(f'[compose] state in {p} is for other ids/scales: starting fresh')
            return self._new_state()
        mt = self._mtimes()
        changed = {a for a in self.ids if abs(mt[a] - st['mtimes'].get(a, -1)) > 1e-6}
        if changed:
            self.log(f'[compose] assets changed since the cache: {sorted(changed)}; dropping their results')
            self._drop_assets(st, changed)
            st['mtimes'] = mt
        self.log(f'[compose] resuming {self.name}: {st["elapsed_s"]:.0f} s done, {len(st["trials"])} screen tasks, '
                 f'{len(st["clusters"])} clusters, {len(st["comps"])} compositions')
        return st

    def _drop_assets(self, st, changed):
        bad = {k for k in st['items'] if parse_key(k)[0] in changed}
        for k in bad:
            st['views'].pop(k, None)
        st['singles_done'] = {x for x in st['singles_done'] if x[0] not in bad}
        badcells = {i for i, c in enumerate(st['cells']) if c[0] in bad or c[1] in bad}
        st['trials'] = [t for t in st['trials'] if t['cell'] not in badcells]
        for cl in st['clusters']:
            if cl['cell'] in badcells:
                cl['dropped'] = True
        st['comps'] = {k: c for k, c in st['comps'].items()
                       if not any(item_key(o['asset_id'], o['scale']) in bad for o in c['objects'])}
        st['done'] = {k for k in st['done'] if not any(b in k for b in bad)}
        for i in badcells:
            st['cell_rounds'][i] = 0
            st['cell_clusters'][i] = []
            st['cell_tests'][i] = 0

    def save_state(self):
        self.st['elapsed_s'] = self.elapsed()
        _atomic_write(self.dir / 'state.pkl', pickle.dumps(self.st, protocol=pickle.HIGHEST_PROTOCOL), 'wb')

    def elapsed(self):
        if getattr(self, 'el_final', None) is not None:
            return self.el_final            # search over: finalizing does not count
        return self.el0 + (time.time() - self.t_run0)

    # -- progress -----------------------------------------------------------------------------------
    def progress(self, status=None, final=False):
        st = self.st
        by_kind = Counter(c['kind'] for c in st['comps'].values())
        tested_pairs = {tuple(st['cells'][cl['cell']][:2]) for cl in st['clusters'] if cl.get('tested')}
        robust_pairs = {tuple(st['cells'][cl['cell']][:2]) for cl in st['clusters'] if cl.get('robust')}
        n_tr = st['counts']['screen_trials']
        el = self.elapsed()
        screened = {st['cells'][i][:2] for i, r in enumerate(st['cell_rounds']) if r > 0}
        d = dict(name=self.name, status=status or self.phase, elapsed_s=round(el, 1), budget_s=self.cfg.budget_s,
                 run_elapsed_s=round(time.time() - self.t_run0, 1), n_items=len(self.items),
                 n_pairs_total=len(self.items) ** 2, n_pairs_screened=len(screened),
                 n_pairs_tested=len(tested_pairs), n_robust_pairs=len(robust_pairs),
                 n_pair_trials=n_tr, n_stacked=st['counts']['screen_stacked'],
                 n_placements_tested=sum(1 for cl in st['clusters'] if cl.get('tested')),
                 n_robust_placements=sum(1 for cl in st['clusters'] if cl.get('robust')),
                 n_compositions=dict(by_kind), n_compositions_total=sum(by_kind.values()),
                 tallest_column_m=max([c['height'] for c in st['comps'].values() if c['kind'] in ('column', 'pair')],
                                      default=None),
                 widest_opening_m=max([c['opening']['width'] for c in st['comps'].values()
                                       if c['kind'] == 'bridge' and c.get('opening')], default=None),
                 sims=st['counts']['settles'], tilt_sims=st['counts']['tilt_sims'],
                 sims_per_s=round(st['counts']['settles'] / max(el, 1e-9), 1), message=self.msg,
                 time=time.strftime('%Y-%m-%d %H:%M:%S'))
        _atomic_write(self.dir / 'progress.json', json.dumps(_jsonable(d), indent=1))
        return d

    # -- run ------------------------------------------------------------------------------------------
    def run(self, finalize=True, render=True):
        cfg = self.cfg
        self.dir.mkdir(parents=True, exist_ok=True)
        self.st = self._load_state()
        self.st['cfg'] = cfg.d()
        self.el0 = float(self.st['elapsed_s'])
        self.t_run0 = time.time()
        self.phase = 'prep'
        self.progress('starting')
        run = dict(start=time.strftime('%Y-%m-%d %H:%M:%S'), budget_s=cfg.budget_s, elapsed_before=self.el0,
                   workers=cfg.workers)
        ctx = mp.get_context('forkserver')
        try:
            ctx.set_forkserver_preload(['stackgen.compose'])
        except Exception:
            pass
        status = 'done'
        try:
            with ProcessPoolExecutor(max_workers=cfg.workers, mp_context=ctx, initializer=_worker_init) as ex:
                self.ex = ex
                self._prep()
                if 'placer' in cfg.sources and self.elapsed() < cfg.budget_s:
                    self._load_placer()
                self._loop()
        except KeyboardInterrupt:
            status = 'cancelled'
            self.msg = 'cancelled'
        except Exception as e:
            status = 'failed'
            self.msg = f'{type(e).__name__}: {e}'
            self.log(traceback.format_exc())
        run.update(end=time.strftime('%Y-%m-%d %H:%M:%S'), elapsed_after=self.elapsed(),
                   search_wall_s=time.time() - self.t_run0, status=status)
        self.st['runs'].append(run)
        self.save_state()
        self.el_final = self.st['elapsed_s']
        lib = None
        if finalize:
            self.phase = 'finalizing'
            self.msg = 'writing the library, tables and pictures'
            self.progress('finalizing')
            t0 = time.time()
            lib = finalize_library(self.st, self.dir, render=render, log=self.log)
            run['finalize_wall_s'] = time.time() - t0
            self.save_state_raw()
        self.phase = status
        if status == 'done':
            self.msg = 'done'
        self.progress(status, final=True)
        return lib

    def save_state_raw(self):
        _atomic_write(self.dir / 'state.pkl', pickle.dumps(self.st, protocol=pickle.HIGHEST_PROTOCOL), 'wb')

    def _load_placer(self):
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('no CUDA')
            self.placer = PlacerSource(DATA / self.cfg.placer_run)
            self.log('[compose] learned placer loaded')
        except Exception as e:
            self.log(f'[compose] placer unavailable ({type(e).__name__}: {e}); continuing without it')
            self.placer = None

    def _prep(self):
        st, cfg = self.st, self.cfg
        todo = [k for k in self.items if k not in st['views']]
        if not todo:
            return
        self.msg = f'rest views of {len(todo)} items'
        futs = {self.ex.submit(task_prep, dict(asset=parse_key(k)[0], scale=parse_key(k)[1], cfg=cfg.d(), key=k)): k
                for k in todo}
        for f in futs:
            r = f.result()
            k = futs[f]
            if r.get('error'):
                self.log(f'[compose] prep {k} failed: {r["error"]}')
                r = dict(asset=parse_key(k)[0], scale=parse_key(k)[1], views=[], error=r['error'])
            for v in r['views']:
                v['asset'], v['scale'] = r['asset'], r['scale']
            st['views'][k] = r
            for kk in ('settles', 'sim_s', 'tilt_sims'):
                st['counts'][kk] += r.get('counts', {}).get(kk, 0)
        nv = sum(len(st['views'][k]['views']) for k in self.items)
        self.log(f'[compose] prep: {len(self.items)} items, {nv} rest views '
                 f'({sum(1 for k in self.items if not st["views"][k]["views"])} items without a usable view)')
        # cells: (top item, base item, base view index)
        if not st['cells']:
            rng = np.random.default_rng(cfg.seed)
            cells = []
            for b in self.items:
                for v in st['views'][b]['views'][:cfg.max_base_views]:
                    for t in self.items:
                        if st['views'][t]['views']:
                            cells.append((t, b, v['vi']))
            order = rng.permutation(len(cells))
            st['cells'] = [cells[i] for i in order]
            st['cell_index'] = {c: i for i, c in enumerate(st['cells'])}
            st['cell_rounds'] = [0] * len(st['cells'])
        self.log(f'[compose] {len(st["cells"])} (top, base view) cells over {len(self.items) ** 2} ordered pairs')

    # -- task generation: pairs -----------------------------------------------------------------------
    def _screen_specs(self, idxs, rnd):
        st, cfg = self.st, self.cfg
        specs = []
        placer_poses = {}
        if self.placer is not None and 'placer' in cfg.sources:
            scenes = []
            for i in idxs:
                t, b, vb = st['cells'][i]
                bv = st['views'][b]['views'][vb]
                ta, ts = parse_key(t)
                scenes.append((bv['asset'], bv['scale'], bv['settled'], ta, ts))
            try:
                t0 = time.time()
                for j0 in range(0, len(scenes), cfg.placer_batch):
                    out = self.placer.sample(scenes[j0:j0 + cfg.placer_batch], k=cfg.n_screen,
                                             stability=cfg.placer_stability, guidance=cfg.placer_guidance,
                                             seed=cfg.seed * 1000003 + rnd * 7919 + j0 + idxs[0])
                    for jj, i in enumerate(idxs[j0:j0 + cfg.placer_batch]):
                        placer_poses[i] = out[jj]
                st['counts']['placer_s'] += time.time() - t0
                st['counts']['placer_calls'] += 1
            except Exception as e:
                self.log(f'[compose] placer sampling failed ({type(e).__name__}: {e}); disabling it')
                self.placer = None
        for i in idxs:
            t, b, vb = st['cells'][i]
            bv = st['views'][b]['views'][vb]
            ta, ts = parse_key(t)
            srcs = []
            for s in cfg.sources:
                if s == 'placer' and i not in placer_poses:
                    continue
                if s == 'nest' and not bv.get('n_cavities'):
                    continue
                srcs.append((s, cfg.n_screen))
            specs.append(dict(cfg=self.cfgd, cell=i, round=rnd, base_view=_view_min(bv),
                              top_views=[_view_min(v) for v in st['views'][t]['views']], top_asset=ta, top_scale=ts,
                              sources=srcs, placer_poses=placer_poses.get(i),
                              seed=[cfg.seed, i, rnd], key=f'screen:{i}:{rnd}'))
        return specs

    def _next_screen(self):
        """Next screening spec (cells cycle round by round); None when every cell reached the round cap."""
        st = self.st
        if not self.screen_buf:
            rnd = st['screen_round']
            cap = self.round_cap
            while rnd < cap:
                pend = [i for i in self.cell_order if st['cell_rounds'][i] <= rnd and i not in self.screen_inflight]
                if pend:
                    break
                if any(st['cell_rounds'][i] <= rnd for i in self.screen_inflight):
                    return None          # wait for this round to come back
                rnd += 1
                st['screen_round'] = rnd
            if rnd >= cap:
                return None
            take = pend[:max(self.cfg.placer_batch, 2 * self.cfg.workers)]
            for i in take:
                self.screen_inflight.add(i)
            self.screen_buf.extend(self._screen_specs(take, rnd))
        return self.screen_buf.popleft() if self.screen_buf else None

    def _refresh_test_queue(self):
        st, cfg = self.st, self.cfg
        cands = []
        for i, cl_ids in st['cell_clusters'].items():
            if not cl_ids or st['cell_tests'][i] >= self.test_cap:
                continue
            best = None
            for cid in cl_ids:
                cl = st['clusters'][cid]
                if cl.get('tested') or cl.get('inflight') or cl.get('dropped'):
                    continue
                if best is None or cl['n'] > best['n']:
                    best = cl
            if best is not None:
                cands.append((st['cell_tests'][i], -best['n'], best['cid']))
        cands.sort()
        self.test_queue = deque(c[2] for c in cands)
        self.test_queue_t = time.time()

    def _next_test(self):
        st = self.st
        if not self.test_queue or time.time() - self.test_queue_t > 5.0:
            self._refresh_test_queue()
        while self.test_queue:
            cid = self.test_queue.popleft()
            cl = st['clusters'][cid]
            if cl.get('tested') or cl.get('inflight') or st['cell_tests'][cl['cell']] >= self.test_cap:
                continue
            cl['inflight'] = True
            st['cell_tests'][cl['cell']] += 1
            t, b, vb = st['cells'][cl['cell']]
            (ba, bs), (ta, ts) = parse_key(b), parse_key(t)
            P = cl['poses']
            objs = [dict(asset=ba, scale=bs, pose=P[0], parents=[-1], pre=True),
                    dict(asset=ta, scale=ts, pose=P[1], parents=[0], pre=False)]
            return dict(cfg=self.cfgd, objs=objs, settled=True, basin_idx=1, seed=[self.cfg.seed, 7, cid],
                        key=f'cl:{cid}')
        return None

    def _next_single(self):
        st = self.st
        for k in self.items:
            for v in st['views'][k]['views']:
                key = (k, v['vi'])
                if key in st['singles_done'] or key in self.single_inflight:
                    continue
                self.single_inflight.add(key)
                a, s = parse_key(k)
                return dict(cfg=self.cfgd, objs=[dict(asset=a, scale=s, pose=v['settled'], parents=[-1], pre=True)],
                            settled=True, seed=[self.cfg.seed, 11, len(st['singles_done'])], key=f'single:{k}:{v["vi"]}')
        return None

    # -- main loop --------------------------------------------------------------------------------------
    def _raise_round_cap(self):
        """Allow one more screening round once every cell has finished the current cap."""
        if self.round_cap >= self.cfg.max_rounds or self.screen_inflight or self.screen_buf:
            return False
        if min(self.st['cell_rounds'], default=0) < self.round_cap:
            return False
        self.round_cap += 1
        return True

    def _raise_test_cap(self):
        """Screening is complete (max_rounds) and every cell is at its test cap: test more distinct placements per
        cell (+ max_tests_per_cell / 2) while untested ones remain."""
        st = self.st
        if self.round_cap < self.cfg.max_rounds or self.screen_inflight or self.screen_buf or \
                min(st['cell_rounds'], default=0) < self.round_cap:
            return False
        more = any(not st['clusters'][cid].get('tested') and not st['clusters'][cid].get('inflight') and
                   not st['clusters'][cid].get('dropped')
                   for i, ids in st['cell_clusters'].items() if st['cell_tests'][i] >= self.test_cap for cid in ids)
        if not more:
            return False
        self.test_cap += max(1, self.cfg.max_tests_per_cell // 2)
        self.test_queue_t = 0.0
        self.test_queue = deque()
        return True

    def _dispatch_one(self, n_tests):
        """-> (type, spec) of the next task to run, or None if nothing can be started now."""
        st, cfg = self.st, self.cfg
        spec = self._next_single()
        if spec is not None:
            return 'single', spec
        if self.phase == 'pairs':
            guaranteed = st['screen_round'] < cfg.screen_rounds
            if (not guaranteed or n_tests < cfg.workers) and (spec := self._next_test()) is not None:
                return 'test', spec
            if (spec := self._next_screen()) is not None:
                return 'screen', spec
            if (spec := self._next_test()) is not None:
                return 'test', spec
            if not guaranteed and self._raise_round_cap() and (spec := self._next_screen()) is not None:
                return 'screen', spec
            if not guaranteed and self._raise_test_cap() and (spec := self._next_test()) is not None:
                return 'test', spec
            return None
        if self.comp_gens is None:
            self.comp_gens = CompGens(self)
        if (spec := self.comp_gens.next()) is not None:
            return 'comp', spec
        if (spec := self._next_test()) is not None:
            return 'test', spec
        if (spec := self._next_screen()) is not None:
            return 'screen', spec
        if self._raise_round_cap() and (spec := self._next_screen()) is not None:
            return 'screen', spec
        if self._raise_test_cap() and (spec := self._next_test()) is not None:
            return 'test', spec
        return None

    def _loop(self):
        st, cfg = self.st, self.cfg
        W = cfg.workers
        self.cfgd = cfg.d()
        self.screen_buf = deque()
        self.screen_inflight = set()
        self.single_inflight = set()
        self.test_queue = deque()
        self.test_queue_t = 0.0
        self.round_cap = max(cfg.screen_rounds, st['screen_round'])
        self.test_cap = cfg.max_tests_per_cell
        # cells in a fixed random order, so that a round cut short by the budget is a uniform sample of the pairs
        self.cell_order = [int(i) for i in np.random.default_rng([cfg.seed, 3]).permutation(len(st['cells']))]
        self.comp_gens = None
        inflight = {}
        last_prog = last_save = 0.0
        self.phase = 'pairs'
        self.msg = 'pairwise screening and perturbation tests'
        t_phase = time.time()
        while True:
            el = self.elapsed()
            in_budget = el < cfg.budget_s
            if self.phase == 'pairs' and el >= cfg.pair_frac * cfg.budget_s:
                self._to_compositions(el, t_phase)
                t_phase = time.time()
            n_tests = sum(1 for v in inflight.values() if v[0] == 'test')
            while in_budget and len(inflight) < 3 * W:
                nxt = self._dispatch_one(n_tests)
                if nxt is None:
                    break
                typ, spec = nxt
                fn = task_screen if typ == 'screen' else task_build
                inflight[self.ex.submit(fn, spec)] = (typ, spec, time.time())
                n_tests += typ == 'test'
            if not inflight:
                if not in_budget:
                    break
                if self.phase == 'pairs':          # pairwise work exhausted early
                    self._to_compositions(el, t_phase)
                    t_phase = time.time()
                    continue
                self.log(f'[compose] {el:.0f} s: search exhausted before the budget')
                self.msg = 'search exhausted before the budget'
                break
            done, _ = wait(list(inflight), timeout=1.0, return_when=FIRST_COMPLETED)
            for f in done:
                typ, spec, t_sub = inflight.pop(f)
                try:
                    res = f.result()
                except Exception as e:
                    res = dict(error=f'{type(e).__name__}: {e}', key=spec.get('key'))
                self._handle(typ, spec, res)
            now = time.time()
            if now - last_prog > 3.0:
                self.progress()
                last_prog = now
            if now - last_save > 60.0:
                self.save_state()
                last_save = now
        self.st['phase_time']['compositions' if self.phase == 'compositions' else 'pairs'] += time.time() - t_phase
        self.progress()

    def _to_compositions(self, el, t_phase):
        self.st['phase_time']['pairs'] += time.time() - t_phase
        self.phase = 'compositions'
        self.msg = 'growing compositions (columns, bridges, rows, nests)'
        self.log(f'[compose] {el:.0f} s: compositions phase ({len(self.st["comps"])} units so far, '
                 f'{sum(1 for c in self.st["clusters"] if c.get("robust"))} robust pair placements)')

    # -- results ----------------------------------------------------------------------------------------
    def _count(self, res):
        c = res.get('counts') or {}
        for k in ('settles', 'sim_s', 'tilt_sims', 'errors'):
            if k in c:
                self.st['counts'][k] += c[k]
        self.st['counts']['task_wall_s'] += res.get('wall', 0.0)

    def _handle(self, typ, spec, res):
        st = self.st
        self._count(res)
        if res.get('error'):
            st['counts']['task_errors'] += 1
            if st['counts']['task_errors'] <= 20:
                self.log(f'[compose] task {spec.get("key")} failed: {res["error"]}\n{res.get("tb", "")[-600:]}')
        if typ == 'screen':
            self._handle_screen(spec, res)
        elif typ == 'test':
            self._handle_test(spec, res)
        elif typ == 'single':
            self._handle_single(spec, res)
        elif typ == 'comp':
            self.comp_gens.handle(spec, res)

    def _handle_screen(self, spec, res):
        st, cfg = self.st, self.cfg
        i = spec['cell']
        self.screen_inflight.discard(i)
        st['cell_rounds'][i] = max(st['cell_rounds'][i], spec['round'] + 1)
        if res.get('error'):
            return
        t, b, vb = st['cells'][i]
        n = len(res['src'])
        rec = dict(cell=i, round=spec['round'], src=np.array(res['src']), vreq=np.array(res['vreq'], np.int16),
                   outcome=np.array(res['outcome']), top_view=np.array(res['top_view'], np.int16),
                   rel=res['rel'], height=np.array(res['height'], np.float32),
                   below_rim=np.array(res['below_rim'], np.float32),
                   in_cav=np.array(res.get('in_cav') or [False] * n, bool), cluster=np.full(n, -1, np.int32))
        st['counts']['screen_trials'] += n
        tviews = st['views'][t]['views']
        for jj, (k, P) in enumerate(zip(res['stacked_idx'], res['poses'])):
            st['counts']['screen_stacked'] += 1
            rel = pose_rel(P[0], P[1])
            cid = None
            for c2 in st['cell_clusters'][i]:
                cl = st['clusters'][c2]
                if np.linalg.norm(cl['rel'][:3] - rel[:3]) <= cfg.cluster_pos and \
                        qangle_deg(cl['rel'][3:], rel[3:]) <= cfg.cluster_rot:
                    cid = c2
                    break
            if cid is None:
                cid = len(st['clusters'])
                top_h = res['top_h'][jj] if jj < len(res['top_h']) else np.nan
                below = float(rec['below_rim'][k])
                st['clusters'].append(dict(
                    cid=cid, cell=i, rel=rel, poses=P, n=0, by_src=Counter(), src0=str(rec['src'][k]),
                    top_view=int(rec['top_view'][k]) if rec['top_view'][k] >= 0 else _match_view(tviews, P[1, 3:]),
                    height=float(rec['height'][k]), below_rim=below,
                    nest=bool(rec['in_cav'][k] and below > max(0.01, cfg.nest_below * top_h))))
                st['cell_clusters'][i].append(cid)
            cl = st['clusters'][cid]
            cl['n'] += 1
            cl['by_src'][str(rec['src'][k])] += 1
            rec['cluster'][k] = cid
        st['trials'].append(rec)

    def _handle_test(self, spec, res):
        st = self.st
        cid = int(spec['key'].split(':')[1])
        cl = st['clusters'][cid]
        cl['inflight'] = False
        cl['tested'] = True
        if res.get('error'):
            cl['error'] = res['error']
            return
        rob = res.get('robustness') or dict(robust=False, survive_frac=0.0)
        cl['rob'] = rob
        cl['robust'] = bool(rob.get('robust'))
        if cl['robust']:
            t, b, vb = st['cells'][cl['cell']]
            (ba, bs), (ta, ts) = parse_key(b), parse_key(t)
            P = res['poses']
            cl['rel_v'] = pose_rel(P[0], P[1])
            bview = vb
            tview = cl['top_view'] if cl['top_view'] >= 0 else _match_view(st['views'][t]['views'], P[1, 3:])
            src = max(cl['by_src'].items(), key=lambda kv: kv[1])[0]
            objs = [dict(asset_id=ba, scale=bs, view=bview, source='floor'),
                    dict(asset_id=ta, scale=ts, view=tview, source=src)]
            comp = make_comp('nest' if cl['nest'] else 'pair', objs, P, rob, st,
                             meta=dict(cluster=cid, sources=dict(cl['by_src']), relations=[None, cid],
                                       nest_steps=[False, bool(cl['nest'])]))
            if comp is not None:
                cl['comp_id'] = comp['id']
                self._add_comp(comp)

    def _handle_single(self, spec, res):
        st = self.st
        k, vi = spec['key'][len('single:'):].rsplit(':', 1)
        vi = int(vi)
        self.single_inflight.discard((k, vi))
        st['singles_done'].add((k, vi))
        if res.get('error') or not res.get('robustness'):
            return
        rob = res['robustness']
        st['views'][k]['views'][vi]['single_rob'] = rob
        if rob.get('robust'):
            a, s = parse_key(k)
            comp = make_comp('single', [dict(asset_id=a, scale=s, view=vi, source='floor')], res['poses'], rob, st,
                             meta=dict(view=vi))
            if comp is not None:
                self._add_comp(comp)

    def _add_comp(self, comp):
        st = self.st
        old = st['comps'].get(comp['id'])
        if old is None or _score(comp) > _score(old):
            st['comps'][comp['id']] = comp
            if self.comp_gens is not None:
                self.comp_gens.on_new_comp(comp)


def _score(c):
    r = c['robustness']
    return float(r.get('survive_frac') or 0.0) * (1.0 + min(float(r.get('tilt_min_deg') or 0.0), 15.0) / 15.0)


# ================================================================================================
# composition generators (main process): chains (columns / nests / identical stacks), bridges, rows

class CompGens:
    def __init__(self, b):
        self.b = b
        self.st = b.st
        self.cfg = b.cfg
        self.cost = Counter()                  # worker seconds spent per generator
        self.frontier = []                     # chain candidates: (-prio, seq, cand)
        self.seq = 0
        self.lists = dict(bridge=deque(), row=deque())
        self.inflight = Counter()
        self.made_lists = 0.0
        self.n_comps_at_lists = -1
        self.level_count = Counter()           # chains seeded per level in this run (beam)
        self.beam_cap = self.cfg.beam          # widened by `beam` whenever the chain frontier runs dry
        self.seeded = set()
        self.weights = dict(self.cfg.kind_weights)
        kinds = set(self.cfg.kinds)
        if not ({'column', 'nest'} & kinds):
            self.weights.pop('chain', None)
        if 'bridge' not in kinds:
            self.weights.pop('bridge', None)
        if 'row' not in kinds:
            self.weights.pop('row', None)
        self._index_relations()
        for c in sorted(self.st['comps'].values(), key=lambda c: -_score(c)):
            self._seed_chain(c)
        self._make_lists()

    # relations: robust pair clusters indexed by (base item, base view)
    def _index_relations(self):
        st = self.st
        self.rel_by_base = defaultdict(list)
        for cl in st['clusters']:
            if cl.get('robust') and not cl.get('dropped'):
                t, b, vb = st['cells'][cl['cell']]
                self.rel_by_base[(b, vb)].append(cl)
        for k in self.rel_by_base:
            self.rel_by_base[k].sort(key=lambda cl: -_rob_score(cl['rob']))

    def on_new_comp(self, comp):
        if comp['kind'] in ('pair', 'nest') and comp['meta'].get('cluster') is not None:
            cl = self.st['clusters'][comp['meta']['cluster']]
            t, b, vb = self.st['cells'][cl['cell']]
            lst = self.rel_by_base[(b, vb)]
            if cl not in lst:
                lst.append(cl)
                lst.sort(key=lambda c: -_rob_score(c['rob']))
        self._seed_chain(comp)

    # -- chains ---------------------------------------------------------------------------------------
    def _seed_chain(self, comp):
        cfg, st = self.cfg, self.st
        if comp['kind'] not in ('pair', 'column', 'nest') or comp['n'] >= cfg.max_objects:
            return
        if 'chain' not in self.weights:
            return
        lvl = comp['n']
        if comp['id'] in self.seeded or self.level_count[lvl] >= self.beam_cap:
            return
        self.seeded.add(comp['id'])
        top = comp['objects'][-1]
        k = item_key(top['asset_id'], top['scale'])
        if top.get('view', -1) is None or top.get('view', -1) < 0:
            return
        rels = self.rel_by_base.get((k, top['view']), [])
        if not rels:
            return                          # nothing stacks on its top: does not use a beam slot
        self.level_count[lvl] += 1
        last_rel = (comp['meta'].get('relations') or [None])[-1]
        same_item = len({(o['asset_id'], o['scale']) for o in comp['objects']}) == 1
        chosen, seen_items = [], set()
        if same_item and last_rel is not None:
            for cl in rels:
                if cl['cid'] == last_rel:
                    chosen.append(cl)
                    seen_items.add(st['cells'][cl['cell']][0])
        for cl in rels:
            if len(chosen) >= cfg.branch + (1 if same_item else 0):
                break
            ti = st['cells'][cl['cell']][0]
            if ti in seen_items or cl in chosen:
                continue
            chosen.append(cl)
            seen_items.add(ti)
        r0 = comp['robustness']
        for cl in chosen:
            key = f'chain:{comp["id"]}+{cl["cid"]}'
            if key in st['done']:
                continue
            prio = min(_rob_score(r0), _rob_score(cl['rob'])) + 0.3 * comp['n'] + \
                (0.5 if same_item and cl['cid'] == last_rel else 0.0)
            self.seq += 1
            heapq.heappush(self.frontier, (-prio, self.seq, dict(key=key, comp_id=comp['id'], cid=cl['cid'])))

    def _widen(self):
        """The chain frontier ran dry: admit the next `beam` best unexpanded units of every level (best first).
        -> False when every unit has been expanded already."""
        cand = [c for c in self.st['comps'].values() if c['kind'] in ('pair', 'column', 'nest') and
                c['id'] not in self.seeded and c['n'] < self.cfg.max_objects]
        if not cand or 'chain' not in self.weights:
            return False
        self.beam_cap += self.cfg.beam
        self.st['counts']['chain_widen'] += 1
        for c in sorted(cand, key=lambda c: -_score(c)):
            self._seed_chain(c)
        return True

    def _chain_spec(self, cand):
        st, cfg = self.st, self.cfg
        comp = st['comps'].get(cand['comp_id'])
        if comp is None:
            return None
        cl = st['clusters'][cand['cid']]
        t, b, vb = st['cells'][cl['cell']]
        ta, ts = parse_key(t)
        P = np.array([o['pose'] for o in comp['objects']], float)
        Pt = P[-1]
        Pn = pose_compose(Pt, cl.get('rel_v', cl['rel']))
        Pn[2] += cfg.lift_min
        objs = [dict(asset=o['asset_id'], scale=o['scale'], pose=p, parents=o['parents'], pre=True)
                for o, p in zip(comp['objects'], P)]
        n = len(objs)
        objs.append(dict(asset=ta, scale=ts, pose=Pn, parents=[n - 1], pre=False))
        return dict(cfg=self.b.cfgd, objs=objs, settled=False, basin_idx=n, seed=[cfg.seed, 13, self.seq],
                    key=cand['key'], gen='chain', meta=dict(parent=comp['id'], cid=cl['cid']))

    # -- bridge and row unit lists --------------------------------------------------------------------
    def _singles(self):
        """Usable single views: robust alone, alone tilt >= min_support_tilt."""
        out = []
        for k in self.b.items:
            for v in self.st['views'][k]['views']:
                r = v.get('single_rob')
                if not r or not r.get('robust') or v['alone_tilt_min'] < self.cfg.min_support_tilt:
                    continue
                out.append((k, v))
        return out

    def _make_lists(self):
        cfg, st = self.cfg, self.st
        self.made_lists = time.time()
        self.n_comps_at_lists = len(st['comps'])
        singles = self._singles()
        rng = np.random.default_rng([cfg.seed, 17, len(st['runs'])])
        supports = []                          # (prio, recipe)
        for k, v in singles:
            if v.get('top_patch') and v['top_patch']['area'] >= 9e-4:
                supports.append((min(v['alone_tilt_min'], 20) / 20, _recipe_single(k, v)))
        for c in st['comps'].values():
            if c['kind'] in ('pair', 'column', 'nest') and c.get('top') and c['top']['area'] >= 9e-4 and \
                    2 * c['n'] + 1 <= cfg.max_objects:
                supports.append((0.5 * _score(c) / 2, _recipe_comp(c)))
        spans = [(k, v) for k, v in singles if (v['hi'][0] - v['lo'][0]) >= 0.06 and
                 v['top_z'] <= 0.6 * (v['hi'][0] - v['lo'][0])]
        bl = []
        if 'bridge' in self.weights:
            for sp_prio, sup in supports:
                for k, v in spans:
                    L = v['hi'][0] - v['lo'][0]
                    for f in cfg.bridge_fracs:
                        gap = f * L
                        if gap < 0.01:
                            continue
                        key = f'bridge:{sup["key"]}|{k}:{v["vi"]}|{f:g}'
                        if key in st['done']:
                            continue
                        prio = 1 + f + sp_prio + 0.02 * min(v['alone_tilt_min'], 20) + rng.uniform(0, 0.2)
                        bl.append((prio, dict(key=key, sup=sup, sup2=None, span=(k, v['vi']), gap=gap)))
            # two different singles with equal top height
            flat = [(k, v) for k, v in singles if v.get('top_patch') and v['top_patch']['area'] >= 9e-4]
            for i1 in range(len(flat)):
                for i2 in range(i1 + 1, len(flat)):
                    (k1, v1), (k2, v2) = flat[i1], flat[i2]
                    if k1 == k2 or abs(v1['top_patch']['height'] - v2['top_patch']['height']) > 0.004:
                        continue
                    for k, v in spans:
                        L = v['hi'][0] - v['lo'][0]
                        f = 0.35
                        key = f'bridge:{k1}:{v1["vi"]}&{k2}:{v2["vi"]}|{k}:{v["vi"]}|{f:g}'
                        if key in st['done']:
                            continue
                        bl.append((0.8 + rng.uniform(0, 0.2), dict(key=key, sup=_recipe_single(k1, v1),
                                                                     sup2=_recipe_single(k2, v2), span=(k, v['vi']),
                                                                     gap=f * L)))
        bl.sort(key=lambda x: -x[0])
        self.lists['bridge'] = deque(c for _, c in bl)
        rl = []
        if 'row' in self.weights:
            floor_units = [(k, v) for k, v in singles if v.get('top_patch')]
            for k, v in floor_units:
                for pat in cfg.row_patterns:
                    if sum(pat) > cfg.max_objects:
                        continue
                    if len(pat) == 1:
                        key = f'row:{k}:{v["vi"]}|{pat}'
                        if key not in st['done']:
                            rl.append((0.5 + 0.1 * pat[0] + rng.uniform(0, 0.2),
                                       dict(key=key, floor=[(k, v['vi'])] * pat[0], caps=None, pattern=pat)))
                        continue
                    w = v['hi'][0] - v['lo'][0]
                    for kc, vc in spans:
                        Lc = vc['hi'][0] - vc['lo'][0]
                        if Lc < 0.6 * w or (pat[1] >= 2 and Lc > w + 0.001) or Lc > 2.2 * w:
                            continue
                        key = f'row:{k}:{v["vi"]}|{pat}|{kc}:{vc["vi"]}'
                        if key in st['done']:
                            continue
                        rl.append((1.0 + 0.2 * len(pat) + 0.02 * min(vc['alone_tilt_min'], 20) + rng.uniform(0, 0.3),
                                   dict(key=key, floor=[(k, v['vi'])] * pat[0], caps=(kc, vc['vi']), pattern=pat)))
            # mixed floor pairs of equal height
            for i1 in range(len(floor_units)):
                for i2 in range(i1 + 1, len(floor_units)):
                    (k1, v1), (k2, v2) = floor_units[i1], floor_units[i2]
                    if k1 == k2 or abs(v1['top_patch']['height'] - v2['top_patch']['height']) > 0.004:
                        continue
                    key = f'row:{k1}:{v1["vi"]}&{k2}:{v2["vi"]}|(2,)'
                    if key not in st['done']:
                        rl.append((0.6 + rng.uniform(0, 0.2), dict(key=key, floor=[(k1, v1['vi']), (k2, v2['vi'])],
                                                                  caps=None, pattern=(2,))))
                    for kc, vc in spans:
                        key = f'row:{k1}:{v1["vi"]}&{k2}:{v2["vi"]}|(2, 1)|{kc}:{vc["vi"]}'
                        if key in st['done']:
                            continue
                        rl.append((1.0 + rng.uniform(0, 0.3), dict(key=key, floor=[(k1, v1['vi']), (k2, v2['vi'])],
                                                                  caps=(kc, vc['vi']), pattern=(2, 1))))
        rl.sort(key=lambda x: -x[0])
        self.lists['row'] = deque(c for _, c in rl)

    def _bridge_spec(self, cand):
        st, cfg = self.st, self.cfg
        k, vi = cand['span']
        v = st['views'][k]['views'][vi]
        sA = cand['sup']
        sB = _mirror_recipe(sA) if cand['sup2'] is None else cand['sup2']
        gap = cand['gap']
        L = v['hi'][0] - v['lo'][0]
        objs, meta = [], dict(gap=gap)
        idxA = _place_recipe(objs, sA, dx=-gap / 2 - sA['hi'][0], dy=-sA['plat_cy'])
        idxB = _place_recipe(objs, sB, dx=gap / 2 - sB['lo'][0], dy=-sB['plat_cy'])
        # bearing on each plateau
        ax0, ax1 = -gap / 2 - sA['hi'][0] + sA['plat_lo'][0], -gap / 2 - sA['hi'][0] + sA['plat_hi'][0]
        bx0, bx1 = gap / 2 - sB['lo'][0] + sB['plat_lo'][0], gap / 2 - sB['lo'][0] + sB['plat_hi'][0]
        bmin = max(0.015, 0.12 * L)
        ov_a = min(ax1, L / 2) - max(ax0, -L / 2)
        ov_b = min(bx1, L / 2) - max(bx0, -L / 2)
        if ov_a < bmin or ov_b < bmin:
            return None
        ztop = max(sA['plat_h'], sB['plat_h'])
        a, s = parse_key(k)
        P = np.asarray(v['settled'], float).copy()
        c = (np.asarray(v['lo'][:2]) + np.asarray(v['hi'][:2])) / 2
        P[0] -= c[0]
        P[1] -= c[1]
        P[2] += ztop + 0.003
        objs.append(dict(asset=a, scale=s, pose=P, parents=[idxA, idxB], pre=False, view=vi, src='bridge'))
        if len(objs) > cfg.max_objects:
            return None
        meta.update(span=k, supports=[sA['key'], sB['key']])
        return dict(cfg=self.b.cfgd, objs=objs, settled=False, basin_idx=len(objs) - 1,
                    seed=[cfg.seed, 19, self.seq], key=cand['key'], gen='bridge', meta=meta)

    def _row_spec(self, cand):
        st, cfg = self.st, self.cfg
        objs = []
        units = [st['views'][k]['views'][vi] | dict(item=k) for k, vi in cand['floor']]
        x = 0.0
        xs = []
        for u in units:
            w = u['hi'][0] - u['lo'][0]
            xs.append((x, x + w))
            x += w + 0.0015
        off = -x / 2
        floor_idx = []
        for u, (x0, x1) in zip(units, xs):
            a, s = parse_key(u['item'])
            P = np.asarray(u['settled'], float).copy()
            P[0] += x0 + off - u['lo'][0]
            P[1] -= (u['top_patch']['lo'][1] + u['top_patch']['hi'][1]) / 2 if u.get('top_patch') else \
                (u['lo'][1] + u['hi'][1]) / 2
            floor_idx.append(len(objs))
            objs.append(dict(asset=a, scale=s, pose=P, parents=[-1], pre=True, view=u['vi'], src='row'))
        meta = dict(pattern=list(cand['pattern']))
        if cand['caps'] is not None and len(cand['pattern']) > 1:
            kc, vc_i = cand['caps']
            vc = st['views'][kc]['views'][vc_i]
            a, s = parse_key(kc)
            Lc = vc['hi'][0] - vc['lo'][0]
            cc = (np.asarray(vc['lo'][:2]) + np.asarray(vc['hi'][:2])) / 2
            ztop = max(u['top_patch']['height'] for u in units)
            course2 = []
            joints = [(xs[j][1] + xs[j + 1][0]) / 2 + off for j in range(len(units) - 1)]
            for j, xj in enumerate(joints[:cand['pattern'][1]]):
                P = np.asarray(vc['settled'], float).copy()
                P[0] += xj - cc[0]
                P[1] -= cc[1]
                P[2] += ztop + 0.003
                course2.append(len(objs))
                objs.append(dict(asset=a, scale=s, pose=P, parents=[floor_idx[j], floor_idx[j + 1]], pre=False,
                                 view=vc_i, src='row'))
            if len(cand['pattern']) > 2 and len(course2) >= 2 and vc.get('top_patch'):
                z2 = ztop + 0.003 + vc['top_patch']['height'] + 0.003
                xj = 0.5 * (joints[0] + joints[1])
                P = np.asarray(vc['settled'], float).copy()
                P[0] += xj - cc[0]
                P[1] -= cc[1]
                P[2] += z2
                objs.append(dict(asset=a, scale=s, pose=P, parents=[course2[0], course2[1]], pre=False,
                                 view=vc_i, src='row'))
            meta['cap'] = kc
        elif len(cand['pattern']) > 1:
            return None
        if len(objs) > cfg.max_objects or len(objs) != sum(cand['pattern']):
            return None
        basin = len(objs) - 1 if objs[-1]['parents'] != [-1] else None
        return dict(cfg=self.b.cfgd, objs=objs, settled=False, basin_idx=basin, seed=[cfg.seed, 23, self.seq],
                    key=cand['key'], gen='row', meta=meta)

    # -- dispatch -------------------------------------------------------------------------------------
    def next(self):
        if not any(self.lists.values()) and len(self.st['comps']) != self.n_comps_at_lists and \
                time.time() - self.made_lists > 10.0:
            self._make_lists()             # new support units (chains) since the last lists
        order = sorted(self.weights, key=lambda g: self.cost[g] / self.weights[g])
        for g in order:
            spec = self._next_of(g)
            if spec is not None:
                self.inflight[g] += 1
                self.idle_rounds = 0
                return spec
        return None

    def _next_of(self, g):
        st = self.st
        while True:
            if g == 'chain':
                if not self.frontier and not self._widen():
                    return None
                if not self.frontier:
                    continue
                _, _, cand = heapq.heappop(self.frontier)
                if cand['key'] in st['done']:
                    continue
                spec = self._chain_spec(cand)
            else:
                if not self.lists[g]:
                    return None
                cand = self.lists[g].popleft()
                if cand['key'] in st['done']:
                    continue
                self.seq += 1
                spec = self._bridge_spec(cand) if g == 'bridge' else self._row_spec(cand)
            if spec is None:
                st['done'].add(cand['key'])
                continue
            self.seq += 1
            return spec

    def handle(self, spec, res):
        st = self.st
        g = spec['gen']
        self.inflight[g] -= 1
        self.cost[g] += res.get('wall', 0.0)
        st['done'].add(spec['key'])
        st['counts'][f'comp_tasks_{g}'] += 1
        st['counts'][f'comp_outcome_{g}_{res.get("outcome") or "error"}'] += 1
        if res.get('error') or not res.get('accepted'):
            return
        rob = res['robustness']
        st['counts'][f'comp_accepted_{g}'] += 1
        if not rob.get('robust'):
            return
        st['counts'][f'comp_robust_{g}'] += 1
        objs = spec['objs']
        if g == 'chain':
            parent = st['comps'][spec['meta']['parent']]
            cl = st['clusters'][spec['meta']['cid']]
            t, b, vb = st['cells'][cl['cell']]
            ta, ts = parse_key(t)
            src = max(cl['by_src'].items(), key=lambda kv: kv[1])[0]
            pobjs = [dict(o) for o in parent['objects']]
            pobjs.append(dict(asset_id=ta, scale=ts, view=cl['top_view'], source=src))
            nest_steps = list(parent['meta'].get('nest_steps', [False] * parent['n'])) + [bool(cl['nest'])]
            kind = 'nest' if any(nest_steps) else 'column'
            comp = make_comp(kind, pobjs, res['poses'], rob, st,
                             meta=dict(parent=parent['id'], relations=list(parent['meta'].get('relations', [])) +
                                       [cl['cid']], nest_steps=nest_steps, chain=True))
        else:
            pobjs = [dict(asset_id=o['asset'], scale=o['scale'], view=o.get('view', -1),
                          source=o.get('src', g)) for o in objs]
            kind = g
            meta = dict(spec['meta'])
            if g == 'bridge':
                meta['opening'] = True
            comp = make_comp(kind, pobjs, res['poses'], rob, st, meta=meta)
        if comp is not None:
            self.b._add_comp(comp)


def _rob_score(r):
    if not r:
        return 0.0
    return float(r.get('survive_frac') or 0.0) * (1.0 + min(float(r.get('tilt_min_deg') or 0.0), 15.0) / 15.0)


def _recipe_single(k, v):
    a, s = parse_key(k)
    tp = v['top_patch']
    return dict(key=f'{k}:{v["vi"]}', objs=[dict(asset=a, scale=s, pose=np.asarray(v['settled'], float),
                                                 parents=[-1], view=v['vi'], src='floor')],
                top_idx=0, lo=list(v['lo'][:2]), hi=list(v['hi'][:2]), plat_h=tp['height'], plat_lo=tp['lo'],
                plat_hi=tp['hi'], plat_cy=0.5 * (tp['lo'][1] + tp['hi'][1]))


def _recipe_comp(c):
    objs = []
    for o in c['objects']:
        objs.append(dict(asset=o['asset_id'], scale=o['scale'], pose=np.asarray(o['pose'], float),
                         parents=list(o['parents']), view=o.get('view', -1), src=o.get('source', 'comp')))
    top = c['top']
    ti = int(top.get('obj', len(objs) - 1))
    return dict(key=f'comp:{c["id"]}', objs=objs, top_idx=ti, lo=list(c['aabb'][0][:2]), hi=list(c['aabb'][1][:2]),
                plat_h=top['height'], plat_lo=top['lo'], plat_hi=top['hi'], plat_cy=0.5 * (top['lo'][1] + top['hi'][1]))


def _mirror_recipe(r):
    """The same support rotated 180 deg about z (a symmetric twin for the other side of a bridge)."""
    m = dict(r)
    m['objs'] = [dict(o, pose=yaw_about_z(o['pose'], np.pi)) for o in r['objs']]
    m['lo'], m['hi'] = [-r['hi'][0], -r['hi'][1]], [-r['lo'][0], -r['lo'][1]]
    m['plat_lo'], m['plat_hi'] = [-r['plat_hi'][0], -r['plat_hi'][1]], [-r['plat_lo'][0], -r['plat_lo'][1]]
    m['plat_cy'] = -r['plat_cy']
    return m


def _place_recipe(objs, r, dx, dy):
    """Append a support recipe's objects shifted by (dx, dy); returns the index of its plateau object."""
    base = len(objs)
    for o in r['objs']:
        P = np.asarray(o['pose'], float).copy()
        P[0] += dx
        P[1] += dy
        objs.append(dict(asset=o['asset'], scale=o['scale'], pose=P,
                         parents=[p + base if p >= 0 else -1 for p in o['parents']], pre=True, view=o.get('view', -1),
                         src=o.get('src', 'floor')))
    return base + r['top_idx']


# ================================================================================================
# composition records (main process)

_ASSET = {}


def _asset(aid):
    a = _ASSET.get(aid)
    if a is None:
        a = _ASSET[aid] = S.get_asset(aid)
    return a


def make_comp(kind, objs, P, rob, st, meta=None):
    """Record for a robust composition: poses moved to the composition frame (canonical yaw: min-area rectangle of
    the footprint axis-aligned, long side on x, except bridges / rows whose axis is x already; origin at the
    footprint's AABB centre; floor z = 0)."""
    meta = dict(meta or {})
    P = np.asarray(P, float).copy()
    n = len(objs)
    Vs = [world_verts(_asset(o['asset_id']), p, o['scale']) for o, p in zip(objs, P)]
    allV = np.concatenate(Vs)
    if kind in ('bridge', 'row'):
        psi = 0.0
    else:
        psi = min_rect_yaw(allV[:, :2])
    P = np.array([yaw_about_z(p, psi) for p in P])
    Vs = [world_verts(_asset(o['asset_id']), p, o['scale']) for o, p in zip(objs, P)]
    allV = np.concatenate(Vs)
    lo, hi = allV.min(0), allV.max(0)
    shift = np.r_[-(lo[:2] + hi[:2]) / 2, 0.0]
    P[:, :3] += shift
    Vs = [V + shift for V in Vs]
    allV = np.concatenate(Vs)
    lo, hi = allV.min(0), allV.max(0)
    parents = rob.get('parents') or [[-1]] * n
    out_objs = []
    for o, p, ps in zip(objs, P, parents):
        out_objs.append(dict(asset_id=o['asset_id'], scale=float(o['scale']), pose=p.tolist(),
                             parents=[int(x) for x in ps], view=int(o.get('view', -1) if o.get('view') is not None else -1),
                             source=o.get('source', '')))
    fp = G.hull2d(allV[:, :2])
    low = allV[allV[:, 2] < 0.002]
    sp = G.hull2d(low[:, :2]) if len(low) >= 3 else fp
    mass = float(sum(_asset(o['asset_id']).mass * o['scale'] ** 3 for o in objs))
    comp = dict(kind=kind, n=n, objects=out_objs, size=(hi - lo).tolist(), aabb=[lo.tolist(), hi.tolist()],
                height=float(hi[2]), footprint=fp.tolist(), support_polygon=sp.tolist(), mass=mass,
                robustness=rob, source=[o['source'] for o in out_objs], meta=meta,
                identical=len({(o['asset_id'], o['scale']) for o in objs}) == 1 and n > 1)
    comp['top'] = _top_plateau(out_objs, Vs, st)
    if kind == 'bridge':
        comp['opening'] = _opening(out_objs, Vs)
        if comp['opening'] is None:
            return None
    key = json.dumps([kind, [(o['asset_id'], o['scale']) for o in out_objs],
                      np.round(P[:, :3], 2).tolist(), np.round(np.abs(P[:, 3:]), 1).tolist()])
    comp['id'] = f'{kind[:3]}-{hashlib.md5(key.encode()).hexdigest()[:10]}'
    return comp


def _top_plateau(objs, Vs, st):
    """Highest flat reachable patch of any object that is in a known rest view, in the composition frame:
    {height, area, inradius, polygon, lo, hi, obj}; None if the top is not flat (the highest point of the
    composition is more than max(1 cm, 10% of the height) above the best patch)."""
    H = max(V[:, 2].max() for V in Vs)
    best = None
    for i, o in enumerate(objs):
        k = item_key(o['asset_id'], o['scale'])
        vi = o.get('view', -1)
        vw = st['views'].get(k, {}).get('views', [])
        if vi is None or vi < 0 or vi >= len(vw):
            vi = _match_view(vw, np.asarray(o['pose'])[3:]) if vw else -1
            if vi < 0:
                continue
        v = vw[vi]
        tp = v.get('top_patch')
        if not tp:
            continue
        T = pose_compose(np.asarray(o['pose'], float), pose_inv(np.asarray(v['settled'], float)))
        poly = np.asarray(tp['polygon'], float)
        pw = np.c_[poly, np.full(len(poly), tp['height'])] @ qmat(T[3:]).T + T[:3]
        h = float(pw[:, 2].mean())
        if best is None or h > best['height']:
            best = dict(height=h, area=tp['area'], inradius=tp['inradius'], polygon=pw[:, :2].tolist(),
                        lo=pw[:, :2].min(0).tolist(), hi=pw[:, :2].max(0).tolist(), obj=i)
    if best is None or H - best['height'] > max(0.01, 0.1 * H):
        return None
    return best


def _opening(objs, Vs):
    """Bridge opening along x: clear width between the supports under the spanner and the underside height."""
    n = len(objs)
    sp = n - 1
    sup = [i for i in range(n - 1)]
    Vsp = Vs[sp]
    zu = float(Vsp[:, 2].min())
    xs = [(float(Vs[i][:, 0].min()), float(Vs[i][:, 0].max())) for i in sup]
    left = [x for x in xs if (x[0] + x[1]) / 2 < 0]
    right = [x for x in xs if (x[0] + x[1]) / 2 >= 0]
    if not left or not right:
        return None
    x0 = max(x[1] for x in left)
    x1 = min(x[0] for x in right)
    if x1 - x0 < 0.005:
        return None
    under = Vsp[(Vsp[:, 0] > x0) & (Vsp[:, 0] < x1)]
    h = float(under[:, 2].min()) if len(under) else zu
    return dict(width=float(x1 - x0), height=h, x0=float(x0), x1=float(x1), axis='x')


# ================================================================================================
# library (files, loading) and the planner-facing API

class Composition(dict):
    """A composition record (dict with attribute access). See COMPOSE.md for the fields."""
    __getattr__ = dict.get

    def placements(self, world_pose7=IDENT7, scale=1.0):
        return instantiate(self, world_pose7, scale)


class Library:
    def __init__(self, meta, compositions, pair_matrix, path=None):
        self.meta = meta
        self.compositions = compositions
        self.pair_matrix = pair_matrix
        self.path = Path(path) if path else None
        self._by_id = {c['id']: c for c in compositions}

    @property
    def ids(self):
        return self.meta.get('ids', [])

    def get(self, cid):
        return self._by_id.get(cid)

    def by_kind(self, kind):
        return [c for c in self.compositions if c['kind'] == kind]

    def best(self, kind=None, n=10, key=None):
        cs = self.compositions if kind is None else self.by_kind(kind)
        return sorted(cs, key=key or (lambda c: -_score(c)))[:n]

    def __len__(self):
        return len(self.compositions)

    @classmethod
    def load(cls, path_or_ids, scales=(1.0,)):
        if isinstance(path_or_ids, (list, tuple)) and path_or_ids and not str(path_or_ids[0]).endswith('.json'):
            p = COMPOSE / default_name(path_or_ids, scales)
            if not (p / 'library.json').exists():      # a named library of exactly these ids: the most searched one
                want = (sorted(map(str, path_or_ids)), [float(x) for x in scales])
                best = None
                for q in COMPOSE.glob('*/ids.json'):
                    try:
                        m = json.loads(q.read_text())
                    except Exception:
                        continue
                    if (m.get('ids'), [float(x) for x in m.get('scales', [])]) == want and \
                            (q.parent / 'library.json').exists() and (best is None or m['elapsed_s'] > best[0]):
                        best = (m['elapsed_s'], q.parent)
                if best is not None:
                    p = best[1]
        else:
            p = Path(path_or_ids)
            if not p.exists() and (COMPOSE / str(path_or_ids)).exists():
                p = COMPOSE / str(path_or_ids)
        if p.is_dir():
            p = p / 'library.json'
        meta = json.loads(p.read_text())
        arrs = {}
        npz = p.with_suffix('.npz')
        if npz.exists():
            with np.load(npz) as z:
                arrs = {k: z[k] for k in z.files}
        comps = []
        for d in meta.pop('compositions'):
            c = Composition(d)
            for side, s in (c.get('silhouettes') or {}).items():
                k = s.get('key')
                if k in arrs:
                    s['mask'] = np.unpackbits(arrs[k])[:int(np.prod(s['shape']))].reshape(s['shape']).astype(bool)
            comps.append(c)
        pm = meta.pop('pair_matrix', {}) or {}
        for k, v in list(pm.items()):
            if k not in ('ids', 'asset_ids', 'scales', 'best_comp', 'index'):
                pm[k] = np.array([[np.nan if x is None else x for x in row] for row in v], float)
        return cls(meta, comps, pm, path=p.parent)

    def save(self, d):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        arrs = {}
        comps = []
        for c in self.compositions:
            cc = dict(c)
            sil = {}
            for side, s in (c.get('silhouettes') or {}).items():
                s2 = {k: v for k, v in s.items() if k != 'mask'}
                if 'mask' in s:
                    s2['key'] = f'{c["id"]}/{side}'
                    arrs[s2['key']] = np.packbits(np.asarray(s['mask'], bool).ravel())
                    s2['shape'] = list(np.asarray(s['mask']).shape)
                sil[side] = s2
            cc['silhouettes'] = sil
            comps.append(cc)
        pm = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.pair_matrix.items()}
        out = dict(self.meta, pair_matrix=pm, compositions=comps)
        tmp = d / f'.library.{os.getpid()}.tmp.npz'
        np.savez_compressed(tmp, **arrs)
        os.replace(tmp, d / 'library.npz')
        _atomic_write(d / 'library.json', json.dumps(_jsonable(out)))
        self.path = d


def instantiate(comp, world_pose7=IDENT7, scale=1.0):
    """[(asset_id, pose7, scale_mult)] of a composition placed at world_pose7 (composition frame -> world; use a yaw
    about z plus a translation, z = 0 for the floor) and uniformly scaled by `scale` about its origin. Uniform scaling
    keeps static stability (every mass scales by s^3 together)."""
    W = np.asarray(world_pose7, float)
    out = []
    for o in comp['objects']:
        p = np.asarray(o['pose'], float).copy()
        p[:3] *= scale
        out.append((o['asset_id'], pose_compose(W, p), float(o['scale']) * float(scale)))
    return out


def verify(comp, world_pose7=IDENT7, scale=1.0, settle_s=5.0, tilt=True, cfg=None):
    """Re-simulate one composition from its stored poses: settle (>= settle_s s), check nothing moved beyond
    clip(3% bbox diag, 5 mm, 3 cm) / 5 deg and the support relation is the stored one, then the 8-direction tilt
    test. -> dict(ok, rested, max_disp_m, moved, relation_ok, tilt_min_deg, tilt_dirs_deg)."""
    cfg = (cfg or Config()).d()
    pl = instantiate(comp, world_pose7, scale)
    sc = Scene([Placement(a, p[:3], p[3:], s) for a, p, s in pl])
    try:
        P0 = sc.poses()
        res = sc.settle(max_time=settle_s, min_time=min(settle_s, 1.0))
        if res.blew_up or not np.isfinite(res.poses).all():
            return dict(ok=False, rested=False, blew_up=True)
        cd, rot = _disp(sc, P0, res.poses)
        thr = _move_thr(sc)
        moved = [int(i) for i in np.flatnonzero((cd > thr) | (rot > GP.BASE_ROT_MAX))]
        _, share = _loads(sc)
        rel, _ = _relation(share, cfg['major_share'])
        ref = [frozenset(o['parents']) for o in comp['objects']]
        out = dict(rested=bool(res.rested), max_disp_m=float(cd.max()), moved=moved, relation_ok=rel == ref,
                   relation=[sorted(r) for r in rel])
        out['ok'] = bool(res.rested and not moved and out['relation_ok'])
        if tilt:
            tl = sc.tilt_test(n_dirs=8, max_deg=cfg['tilt_max_deg'], iters=cfg['tilt_iters'])
            out.update(tilt_min_deg=float(tl.crit_deg.min()), tilt_dirs_deg=[float(x) for x in tl.crit_deg])
        return out
    finally:
        sc.close()


def test_placement(placements, parents=None, cfg=None, seed=0, basin=True, settled=False, **overrides):
    """Run one hand-made placement through the library's own pipeline: drop/settle, the stacked rule, then the
    perturbation protocol (+ the tolerance radius of the last object if basin and robust).
    placements: [(asset_id, pose7, scale)] in support order; parents[i]: list of parent indices (-1 = floor),
    default object 0 on the floor and each next one on the previous.
    -> dict(outcome, accepted, robustness (as stored in compositions, + 'robust'), poses (settled))."""
    cfg = cfg if cfg is not None else Config(**overrides)
    n = len(placements)
    parents = parents or [[-1]] + [[i - 1] for i in range(1, n)]
    objs = [dict(asset=str(a), scale=float(s), pose=np.asarray(p, float), parents=list(par),
                 pre=list(par) == [-1]) for (a, p, s), par in zip(placements, parents)]
    return _build(dict(cfg=cfg.d(), objs=objs, settled=settled, seed=seed, basin_idx=(n - 1) if basin else None))


test_placement.__test__ = False          # not a pytest test


# ================================================================================================
# finalize: library files, pair matrix, statistics, pictures

def _silhouettes(comp, res):
    objs = [(_asset(o['asset_id']), np.asarray(o['pose'], float), o['scale']) for o in comp['objects']]
    out = {}
    for side, d in (('front', (0.0, 1.0, 0.0)), ('side', (-1.0, 0.0, 0.0))):
        s = G.scene_silhouette(objs, np.array(d), up_hint=Z, res=res)
        out[side] = dict(mask=s.mask, origin=s.origin.tolist(), pixel_size=float(s.pixel_size), u=s.u.tolist(),
                         v=s.v.tolist(), view_dir=s.view_dir.tolist(), area=float(s.area), shape=list(s.mask.shape))
    return out


def pair_matrix(st):
    items = st['items']
    N = len(items)
    ix = {k: i for i, k in enumerate(items)}
    M = dict(survive=np.full((N, N), np.nan), tilt_min_deg=np.full((N, N), np.nan),
             tolerance_m=np.full((N, N), np.nan), n_trials=np.zeros((N, N)), n_stacked=np.zeros((N, N)),
             n_tested=np.zeros((N, N)), n_robust=np.zeros((N, N)))
    best = [[None] * N for _ in range(N)]
    bestkey = {}
    for rec in st['trials']:
        t, b, _ = st['cells'][rec['cell']]
        i, j = ix[t], ix[b]
        M['n_trials'][i, j] += len(rec['src'])
        M['n_stacked'][i, j] += int((rec['outcome'] == 'stacked').sum())
    for cl in st['clusters']:
        if not cl.get('tested') or cl.get('dropped'):
            continue
        t, b, _ = st['cells'][cl['cell']]
        i, j = ix[t], ix[b]
        r = cl.get('rob') or {}
        M['n_tested'][i, j] += 1
        M['n_robust'][i, j] += int(bool(cl.get('robust')))
        key = (bool(cl.get('robust')), float(r.get('survive_frac') or 0.0), float(r.get('tilt_min_deg') or 0.0))
        if (i, j) not in bestkey or key > bestkey[(i, j)]:
            bestkey[(i, j)] = key
            M['survive'][i, j] = key[1]
            M['tilt_min_deg'][i, j] = key[2] if key[0] else np.nan
            M['tolerance_m'][i, j] = r.get('tolerance_m') if key[0] and r.get('tolerance_m') is not None else np.nan
            best[i][j] = cl.get('comp_id')
    M['ids'] = items
    M['asset_ids'] = [parse_key(k)[0] for k in items]
    M['scales'] = [parse_key(k)[1] for k in items]
    M['best_comp'] = best
    M['index'] = '[a, b] = item a placed on item b (row = top, column = base)'
    return M


def source_table(st, cfg):
    """Per proposal source: stacked rate (single sample), best-of-k per (top, base view) cell, robust rate among the
    stacked trials whose placement was perturbation-tested. Wilson 95% intervals."""
    if not st['trials']:
        return {}
    src = np.concatenate([r['src'] for r in st['trials']])
    oc = np.concatenate([r['outcome'] for r in st['trials']])
    cl = np.concatenate([r['cluster'] for r in st['trials']])
    cell = np.concatenate([np.full(len(r['src']), r['cell']) for r in st['trials']])
    rnd = np.concatenate([np.full(len(r['src']), r['round']) for r in st['trials']])
    stacked = oc == 'stacked'
    tested = np.array([st['clusters'][c].get('tested', False) if c >= 0 else False for c in cl])
    robust = np.array([bool(st['clusters'][c].get('robust')) if c >= 0 else False for c in cl])
    K = cfg.n_screen * cfg.screen_rounds
    out = {}
    for s in [x for x in SOURCES if x in set(src)]:
        m = src == s
        n, k = int(m.sum()), int(stacked[m].sum())
        mt = m & stacked & tested
        nt, kr = int(mt.sum()), int(robust[mt].sum())
        # best-of-K per cell (first K samples of this source in round order)
        cells_ok, cells_n = 0, 0
        idx = np.flatnonzero(m)
        by_cell = defaultdict(list)
        for q in idx:
            by_cell[cell[q]].append((rnd[q], q))
        bor_n = bor_k = 0
        for c, lst in by_cell.items():
            if len(lst) < K:
                continue
            lst.sort()
            qs = [q for _, q in lst[:K]]
            cells_n += 1
            cells_ok += int(stacked[qs].any())
            if any(stacked[q] and tested[q] for q in qs):
                bor_n += 1
                bor_k += int(any(stacked[q] and robust[q] for q in qs))
        out[s] = dict(n=n, stacked=k, stacked_rate=k / max(n, 1), stacked_ci=_wilson(k, n),
                      no_proposal=int((oc[m] == 'no_proposal').sum()),
                      best_of_k=K, cells=cells_n, cells_any_stacked=cells_ok,
                      best_of_k_rate=cells_ok / max(cells_n, 1), best_of_k_ci=_wilson(cells_ok, cells_n),
                      stacked_tested=nt, robust=kr, robust_rate=kr / max(nt, 1), robust_ci=_wilson(kr, nt),
                      robust_per_trial=(k / max(n, 1)) * (kr / max(nt, 1)),
                      distinct_robust=len({int(c) for c in cl[m & robust]}),
                      outcomes=dict(Counter(oc[m].tolist())))
    return out


def library_stats(st, comps, cfg):
    tested = [c for c in st['clusters'] if c.get('tested') and not c.get('dropped')]
    n_rob = sum(1 for c in tested if c.get('robust'))
    w_t = sum(c['n'] for c in tested)
    w_r = sum(c['n'] for c in tested if c.get('robust'))
    by_kind = defaultdict(Counter)
    tilts = defaultdict(list)
    for c in comps:
        by_kind[c['kind']][c['n']] += 1
        tilts[c['kind']].append(float(c['robustness'].get('tilt_min_deg') or 0.0))
    cols = [c for c in comps if c['kind'] in ('pair', 'column')]
    tall = max(cols, key=lambda c: c['height'], default=None)
    most = max(cols, key=lambda c: (c['n'], c['height']), default=None)
    br = [c for c in comps if c['kind'] == 'bridge' and c.get('opening')]
    wide = max(br, key=lambda c: c['opening']['width'], default=None)
    tilt_summary = {}
    for k, v in tilts.items():
        a = np.array(v)
        tilt_summary[k] = dict(n=len(a), median=float(np.median(a)), q25=float(np.percentile(a, 25)),
                               q75=float(np.percentile(a, 75)), frac_ge_2=float((a >= 2).mean()),
                               frac_ge_5=float((a >= 5).mean()), min=float(a.min()), max=float(a.max()))
    comp_counts = {k: st['counts'].get(k, 0) for k in st['counts'] if str(k).startswith('comp_')}
    el = float(st['elapsed_s'])
    return dict(
        elapsed_s=el, wall_runs=[r.get('search_wall_s') for r in st['runs']],
        finalize_wall=[r.get('finalize_wall_s') for r in st['runs']],
        n_items=len(st['items']), n_views=sum(len(v['views']) for v in st['views'].values()),
        n_cells=len(st['cells']), n_screen_trials=int(st['counts']['screen_trials']),
        n_screen_stacked=int(st['counts']['screen_stacked']),
        screen_trials_per_s=st['counts']['screen_trials'] / max(el, 1e-9),
        n_settles=int(st['counts']['settles']), n_tilt_sims=int(st['counts']['tilt_sims']),
        settles_per_s=st['counts']['settles'] / max(el, 1e-9), sim_seconds=float(st['counts']['sim_s']),
        placer_s=float(st['counts'].get('placer_s', 0.0)),
        n_clusters=len(st['clusters']), n_tested=len(tested), n_robust=n_rob,
        prune_frac_placements=1 - n_rob / max(len(tested), 1), prune_frac_trials=1 - w_r / max(w_t, 1),
        n_compositions=len(comps), by_kind={k: dict(sorted(v.items())) for k, v in by_kind.items()},
        tallest_column=None if tall is None else dict(id=tall['id'], height=tall['height'], n=tall['n'],
                                                      objects=[short_name(o['asset_id']) for o in tall['objects']],
                                                      tilt_min_deg=tall['robustness'].get('tilt_min_deg')),
        most_objects_column=None if most is None else dict(id=most['id'], height=most['height'], n=most['n']),
        widest_bridge=None if wide is None else dict(id=wide['id'], width=wide['opening']['width'],
                                                     opening_height=wide['opening']['height'], n=wide['n'],
                                                     objects=[short_name(o['asset_id']) for o in wide['objects']],
                                                     tilt_min_deg=wide['robustness'].get('tilt_min_deg')),
        tilt=tilt_summary, comp_tasks=comp_counts, task_errors=int(st['counts'].get('task_errors', 0)),
        records=_records(comps))


def _records(comps, thresholds=(0.0, 2.0, 5.0)):
    """Per tilt-margin threshold: the tallest stack (pair / column / nest), the tallest with >= 3 objects, the
    most objects in one stack, the widest bridge opening and the longest row."""
    out = []
    for th in thresholds:
        ok = [c for c in comps if float(c['robustness'].get('tilt_min_deg') or 0.0) >= th - 1e-9]
        st_ = [c for c in ok if c['kind'] in ('pair', 'column', 'nest')]
        s3 = [c for c in st_ if c['n'] >= 3]
        br = [c for c in ok if c['kind'] == 'bridge' and c.get('opening')]
        rw = [c for c in ok if c['kind'] == 'row']

        def brief(c, extra=None):
            if c is None:
                return None
            d = dict(id=c['id'], n=c['n'], height=float(c['height']), tilt_min_deg=float(
                c['robustness'].get('tilt_min_deg') or 0.0), objects=[short_name(o['asset_id']) for o in c['objects']])
            d.update(extra or {})
            return d
        tall = max(st_, key=lambda c: c['height'], default=None)
        tall3 = max(s3, key=lambda c: c['height'], default=None)
        most = max(st_, key=lambda c: (c['n'], c['height']), default=None)
        wide = max(br, key=lambda c: c['opening']['width'], default=None)
        long_ = max(rw, key=lambda c: c['size'][0], default=None)
        out.append(dict(min_tilt_deg=th, n=len(ok), tallest=brief(tall), tallest_3plus=brief(tall3),
                        most_objects=brief(most),
                        widest_bridge=brief(wide, None if wide is None else dict(
                            width=float(wide['opening']['width']), opening_height=float(wide['opening']['height']))),
                        longest_row=brief(long_, None if long_ is None else dict(length=float(long_['size'][0])))))
    return out


def protocol(cfg):
    c = cfg.d()
    return dict(
        stacked='gen_pairs.PairGen.simulate rule (sim settle <= 4 s + 2 s creep; top carried by base > 5% weight, '
                'load 0.5-1.5, no floor contact, lowest point > 1 mm; base moved <= clip(3% diag, 5 mm, 3 cm) and '
                '<= 5 deg; penetration <= 5 mm); n objects: gen_towers acceptance',
        trials=c['n_trials'], nudge_frac=c['nudge_frac'], robust_frac=c['robust_frac'],
        jitter=dict(xy_sigma='max(%g m, %g x bbox diag)' % (c['jitter_xy_min'], c['jitter_xy_frac']),
                    yaw_sigma_deg=c['jitter_yaw_deg'], tilt_sigma_deg=c['jitter_tilt_deg'],
                    lift='%g m + U(0, %g m), cumulative up the support chain, then de-penetrated' %
                         (c['lift_min'], c['lift_extra']),
                    who='every object not resting on the floor (all objects if none)'),
        kick=dict(speed_m_s=c['kick_speed'], who='every floor object, same random horizontal direction'),
        tilt_nudge=dict(deg=c['nudge_deg'], seconds=c['nudge_s']),
        survive='rested; same major support parents (>= %g of weight) for every object; pose relative to its primary '
                'parent within max(%g m, %g x diag), up vector within %g deg, yaw within %g deg' %
                (c['major_share'], c['tol_pos_min'], c['tol_pos_frac'], c['tol_up_deg'], c['tol_yaw_deg']),
        tilt_test=dict(n_dirs=8, max_deg=c['tilt_max_deg'], iters=c['tilt_iters'],
                       resolution_deg=c['tilt_max_deg'] / 2 ** c['tilt_iters']),
        basin=dict(dirs=c['basin_dirs'], ladder_m=list(c['basin_ladder']), bisection_steps=2,
                   success='same support parents, nothing else moved (pose may differ)'),
        scale_note='poses are stored at scale 1; uniform scaling preserves static stability (all masses scale '
                   'together), dynamic perturbation sizes do not scale exactly')


def finalize_library(st, d, render=True, log=print):
    cfg = _cfg_from(st['cfg'])
    d = Path(d)
    comps = []
    for c in st['comps'].values():
        if 'silhouettes' not in c:
            try:
                c['silhouettes'] = _silhouettes(c, cfg.sil_res)
            except Exception as e:
                c['silhouettes'] = {}
                c['sil_error'] = str(e)
        comps.append(Composition(c))
    comps.sort(key=lambda c: (KINDS.index(c['kind']), -c['n'], -_score(c)))
    pm = pair_matrix(st)
    stats = library_stats(st, comps, cfg)
    srcs = source_table(st, cfg)
    meta = dict(version=LIB_VERSION, name=st['name'], ids=st['ids'], scales=st['scales'], items=st['items'],
                created=time.strftime('%Y-%m-%d %H:%M:%S'), budget_s=cfg.budget_s, elapsed_s=st['elapsed_s'],
                config=cfg.d(), protocol=protocol(cfg), stats=stats, sources=srcs,
                views={k: [dict({kk: vv for kk, vv in v.items() if kk not in ('single_rob',)},
                                single_robust=bool((v.get('single_rob') or {}).get('robust')),
                                single_survive=(v.get('single_rob') or {}).get('survive_frac'))
                           for v in st['views'][k]['views']] for k in st['items']},
                frame='composition frame: z up, floor z = 0, origin at the centre of the footprint AABB, long side '
                      'of the footprint on x (bridges / rows: their axis); poses pose7 (x y z qw qx qy qz) at scale 1')
    lib = Library(meta, comps, pm, path=d)
    lib.save(d)
    _atomic_write(d / 'ids.json', json.dumps(dict(name=st['name'], ids=sorted(st['ids']), scales=st['scales'],
                                                  elapsed_s=st['elapsed_s'], n_compositions=len(comps))))
    _write_trials(st, d)
    write_report(lib, st, d)
    if render:
        try:
            make_pictures(lib, st, d, log=log)
        except Exception as e:
            log(f'[compose] pictures failed: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}')
    log(f'[compose] library {d}: {len(comps)} compositions ' +
        ', '.join(f'{k} {sum(v.values())}' for k, v in stats['by_kind'].items()))
    return lib


def _write_trials(st, d):
    try:
        import pandas as pd
        if not st['trials']:
            return
        rows = []
        for r in st['trials']:
            t, b, vb = st['cells'][r['cell']]
            n = len(r['src'])
            rows.append(pd.DataFrame(dict(top=[t] * n, base=[b] * n, base_view=[vb] * n, round=[r['round']] * n,
                                          source=r['src'], top_view_req=r['vreq'], outcome=r['outcome'],
                                          top_view=r['top_view'], height=r['height'], below_rim=r['below_rim'],
                                          cluster=r['cluster'])))
        df = pd.concat(rows, ignore_index=True)
        cl = st['clusters']
        df['tested'] = [bool(cl[c].get('tested')) if c >= 0 else False for c in df.cluster]
        df['robust'] = [bool(cl[c].get('robust')) if c >= 0 else False for c in df.cluster]
        tmp = d / f'.trials.{os.getpid()}.parquet'
        df.to_parquet(tmp, index=False)
        os.replace(tmp, d / 'trials.parquet')
    except Exception:
        pass


def _fmt_ci(ci):
    return f'[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]' if ci and np.isfinite(ci[0]) else '-'


def write_report(lib, st, d):
    m = lib.meta
    s = m['stats']
    L = [f'# Composition library `{m["name"]}`', '',
         f'{len(m["ids"])} assets x scales {m["scales"]}; budget {m["budget_s"]:.0f} s, searched '
         f'{m["elapsed_s"]:.0f} s over {len(st["runs"])} run(s); {s["n_views"]} rest views, {s["n_cells"]} '
         f'(top, base view) cells.', '',
         '## Throughput', '',
         f'- pair screening trials: {s["n_screen_trials"]} ({s["screen_trials_per_s"]:.1f}/s), stacked '
         f'{s["n_screen_stacked"]}',
         f'- simulations (settles): {s["n_settles"]} ({s["settles_per_s"]:.1f}/s); tilt-test sims {s["n_tilt_sims"]}; '
         f'{s["sim_seconds"]:.0f} simulated s; placer GPU time {s["placer_s"]:.1f} s',
         f'- distinct stacked placements (clusters) {s["n_clusters"]}, perturbation-tested {s["n_tested"]}, robust '
         f'{s["n_robust"]}: **{100 * s["prune_frac_placements"]:.0f}% of tested stacked placements are not robust** '
         f'({100 * s["prune_frac_trials"]:.0f}% weighted by trials)', '',
         '## Proposal sources (pairwise stage)', '',
         '| source | trials | stacked | stacked rate [95% CI] | best-of-k cells | best-of-k rate [CI] | stacked & tested '
         '| robust | robust given stacked [CI] | robust per trial | distinct robust |', '|' + '---|' * 11]
    for k, v in m['sources'].items():
        L.append(f'| {k} | {v["n"]} | {v["stacked"]} | {100 * v["stacked_rate"]:.1f}% {_fmt_ci(v["stacked_ci"])} | '
                 f'{v["cells"]} (k={v["best_of_k"]}) | {100 * v["best_of_k_rate"]:.1f}% {_fmt_ci(v["best_of_k_ci"])} | '
                 f'{v["stacked_tested"]} | {v["robust"]} | {100 * v["robust_rate"]:.1f}% {_fmt_ci(v["robust_ci"])} | '
                 f'{100 * v["robust_per_trial"]:.1f}% | {v["distinct_robust"]} |')
    L += ['', '## Robust compositions by kind and size', '', '| kind | total | by number of objects |', '|---|---|---|']
    for k in KINDS:
        v = s['by_kind'].get(k, {})
        L.append(f'| {k} | {sum(v.values())} | ' + ', '.join(f'{n}: {c}' for n, c in v.items()) + ' |')
    tc, wb = s['tallest_column'], s['widest_bridge']
    L += ['', '## Records', '',
          '- tallest robust column (or pair): ' + ('none' if tc is None else
                                         f'{tc["height"]:.3f} m, {tc["n"]} objects ({" / ".join(reversed(tc["objects"]))}), '
                                         f'tilt min {tc["tilt_min_deg"] or 0:.1f} deg (`{tc["id"]}`)'),
          '- most objects in a robust column: ' + ('none' if s['most_objects_column'] is None else
                                                  f'{s["most_objects_column"]["n"]} '
                                                  f'({s["most_objects_column"]["height"]:.3f} m)'),
          '- widest robust bridge opening: ' + ('none' if wb is None else
                                                f'{wb["width"]:.3f} m wide, {wb["opening_height"]:.3f} m high, '
                                                f'{wb["n"]} objects ({", ".join(wb["objects"])}), tilt min '
                                                f'{wb["tilt_min_deg"] or 0:.1f} deg (`{wb["id"]}`)'), '',
          '### Records by minimum tilt margin', '',
          '| tilt >= | robust units | tallest stack | tallest with >= 3 objects | most objects | widest bridge '
          'opening (w x h) | longest row |', '|---|---|---|---|---|---|---|']
    def _r(d, f):
        return '-' if d is None else f(d)
    for r in s.get('records', []):
        L.append(f'| {r["min_tilt_deg"]:g} deg | {r["n"]} | '
                 + _r(r['tallest'], lambda d: f'{d["height"]:.3f} m ({d["n"]}, {d["tilt_min_deg"]:.1f} deg)') + ' | '
                 + _r(r['tallest_3plus'], lambda d: f'{d["height"]:.3f} m ({d["n"]}, {d["tilt_min_deg"]:.1f} deg)')
                 + ' | ' + _r(r['most_objects'], lambda d: f'{d["n"]} ({d["height"]:.3f} m)') + ' | '
                 + _r(r['widest_bridge'], lambda d: f'{d["width"]:.3f} x {d["opening_height"]:.3f} m '
                                                    f'({d["tilt_min_deg"]:.1f} deg)') + ' | '
                 + _r(r['longest_row'], lambda d: f'{d["length"]:.3f} m ({d["n"]})') + ' |')
    L += ['', '## Tilt margins of robust compositions (deg; 8-direction tilt test, max %g, resolution %.2f)' %
          (m['protocol']['tilt_test']['max_deg'], m['protocol']['tilt_test']['resolution_deg']), '',
          '| kind | n | median | q25 | q75 | >= 2 deg | >= 5 deg |', '|---|---|---|---|---|---|---|']
    for k in KINDS:
        v = s['tilt'].get(k)
        if v:
            L.append(f'| {k} | {v["n"]} | {v["median"]:.1f} | {v["q25"]:.1f} | {v["q75"]:.1f} | '
                     f'{100 * v["frac_ge_2"]:.0f}% | {100 * v["frac_ge_5"]:.0f}% |')
    ct = s['comp_tasks']
    L += ['', '## Composition search', '']
    for g in ('chain', 'bridge', 'row'):
        n = ct.get(f'comp_tasks_{g}', 0)
        if n:
            L.append(f'- {g}: {n} candidates simulated, {ct.get(f"comp_accepted_{g}", 0)} built (accepted), '
                     f'{ct.get(f"comp_robust_{g}", 0)} robust')
    L += ['', 'Pictures: `pair_matrix.png`, `contact_<kind>.png`, `contact_tallest.png`, `contact_bridges.png`.', '']
    _atomic_write(Path(d) / 'report.md', '\n'.join(L))


def _thumb(asset_id, scale, view, size=96):
    sc = Scene([Placement(asset_id, np.asarray(view['settled'])[:3], np.asarray(view['settled'])[3:], scale)])
    try:
        return sc.render(width=size, height=size, camera=dict(azimuth=135.0, elevation=-20.0, margin=1.05))
    finally:
        sc.close()


def make_pictures(lib, st, d, log=print, n_sheet=12):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = Path(d)
    pm = lib.pair_matrix
    items = pm['ids']
    N = len(items)
    names = [short_name(a) + (f'@{s:g}' if len(lib.meta['scales']) > 1 else '') for a, s in
             zip(pm['asset_ids'], pm['scales'])]
    # pair matrix: best survival fraction and tilt margin of the best robust placement
    figsz = max(6.0, 0.28 * N + 3)
    fig, axs = plt.subplots(1, 2, figsize=(2 * figsz + 1, figsz))
    for ax, key, title, cmap, vmax in ((axs[0], 'survive', 'best survival fraction (A on B)', 'viridis', 1.0),
                                       (axs[1], 'tilt_min_deg', 'tilt margin of best robust placement (deg)',
                                        'magma', 20.0)):
        M = np.asarray(pm[key], float)
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad((0.85, 0.85, 0.85))
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cm, vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=10)
        fs = max(3.5, min(8.0, 200.0 / max(N, 1)))
        ax.set_xticks(range(N))
        ax.set_yticks(range(N))
        ax.set_xticklabels(names, rotation=90, fontsize=fs)
        ax.set_yticklabels(names, fontsize=fs)
        ax.set_xlabel('base B')
        ax.set_ylabel('top A')
        if N <= 20:
            for i in range(N):
                for j in range(N):
                    v = M[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f'{v:.2f}' if key == 'survive' else f'{v:.0f}', ha='center', va='center',
                                fontsize=6, color='w' if v < 0.6 * vmax else 'k')
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle(f'How your stuff stacks: {lib.meta["name"]} (grey: nothing robust / untested)')
    fig.tight_layout()
    fig.savefig(d / 'pair_matrix.png', dpi=110)
    plt.close(fig)
    if N <= 20:
        try:
            _thumb_matrix(lib, st, d)
        except Exception as e:
            log(f'[compose] thumbnail matrix failed: {e}')
    # contact sheets (best first, at most one per object sequence before repeating one)
    for kind in KINDS:
        cs = sorted(lib.by_kind(kind), key=lambda c: (-_score(c), -c['n']))
        if kind in ('column', 'nest'):
            cs = sorted(lib.by_kind(kind), key=lambda c: (-c['n'], -_score(c)))
        cs = _diverse(cs, n_sheet)
        if cs:
            contact_sheet(cs, d / f'contact_{kind}.png')
    tilt = lambda c: float(c['robustness'].get('tilt_min_deg') or 0.0)    # noqa: E731
    cols = sorted([c for c in lib.compositions if c['kind'] in ('pair', 'column', 'nest')], key=lambda c: -c['height'])
    if cols:
        contact_sheet(_diverse(cols, 8), d / 'contact_tallest.png')
        c2 = [c for c in cols if tilt(c) >= 2.0 and c['n'] >= 3]
        if c2:
            contact_sheet(_diverse(c2, 8), d / 'contact_tallest_tilt2.png')
    br = sorted([c for c in lib.by_kind('bridge') if c.get('opening') and tilt(c) >= 2.0],
                key=lambda c: -c['opening']['width'] * c['opening']['height'])
    if br:
        contact_sheet(_diverse(br, 8), d / 'contact_bridges.png', azimuth=100.0)


def _diverse(cs, n):
    """First n of cs, taking one composition per object sequence before any second one."""
    seen, first, rest = set(), [], []
    for c in cs:
        sig = tuple(o['asset_id'] for o in c['objects'])
        (rest if sig in seen else first).append(c)
        seen.add(sig)
    return (first + rest)[:n]


def _thumb_matrix(lib, st, d, size=72):
    from PIL import Image, ImageDraw
    pm = lib.pair_matrix
    items = pm['ids']
    N = len(items)
    th = []
    for k in items:
        vs = st['views'][k]['views']
        a, s = parse_key(k)
        th.append(_thumb(a, s, vs[0], size) if vs else np.full((size, size, 3), 255, np.uint8))
    M = np.asarray(pm['survive'], float)
    T = np.asarray(pm['tilt_min_deg'], float)
    cell = size
    W = (N + 1) * cell
    img = Image.new('RGB', (W, W + 20), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    for i in range(N):
        img.paste(Image.fromarray(th[i]), (0, (i + 1) * cell))
        img.paste(Image.fromarray(th[i]), ((i + 1) * cell, 0))
    import matplotlib.pyplot as plt
    cm = plt.get_cmap('viridis')
    for i in range(N):
        for j in range(N):
            x0, y0 = (j + 1) * cell, (i + 1) * cell
            v = M[i, j]
            col = (215, 215, 215) if not np.isfinite(v) else tuple(int(255 * c) for c in cm(v)[:3])
            dr.rectangle([x0 + 1, y0 + 1, x0 + cell - 2, y0 + cell - 2], fill=col)
            if np.isfinite(v):
                txt = f'{v:.2f}' + (f'\n{T[i, j]:.0f} deg' if np.isfinite(T[i, j]) else '')
                dr.text((x0 + 6, y0 + cell // 3), txt, fill=(255, 255, 255) if v < 0.6 else (0, 0, 0))
    dr.text((4, W + 4), 'row = top object, column = base object; value = best survival fraction, deg = tilt margin',
            fill=(0, 0, 0))
    img.save(d / 'pair_matrix_thumbs.png')


def contact_sheet(comps, path, cols=4, size=(360, 360), azimuth=135.0, elevation=-18.0):
    from PIL import Image, ImageDraw
    ims = []
    for c in comps:
        try:
            pl = instantiate(c)
            sc = Scene([Placement(a, p[:3], p[3:], s) for a, p, s in pl])
            img = sc.render(width=size[0], height=size[1], camera=dict(azimuth=azimuth, elevation=elevation,
                                                                        margin=1.1))
            sc.close()
        except Exception:
            img = np.full((size[1], size[0], 3), 255, np.uint8)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        r = c['robustness']
        names = ' / '.join(short_name(o['asset_id'])[:14] for o in reversed(c['objects']))
        extra = ''
        if c['kind'] == 'bridge' and c.get('opening'):
            extra = f' open {100 * c["opening"]["width"]:.0f}x{100 * c["opening"]["height"]:.0f}cm'
        tol = r.get('tolerance_m')
        txt = (f'{c["id"]} n={c["n"]} h={c["height"]:.2f}m{extra}\n'
               f'survive {r.get("n_survive")}/{r.get("n_trials")} tilt {r.get("tilt_min_deg") or 0:.1f}deg'
               + (f' tol {1000 * tol:.0f}mm' if tol is not None else '') + f'\n{names[:60]}')
        dr.rectangle([0, 0, size[0], 40], fill=(255, 255, 255))
        dr.text((3, 1), txt, fill=(0, 0, 0))
        ims.append(im)
    if not ims:
        return None
    rows = int(np.ceil(len(ims) / cols))
    sheet = Image.new('RGB', (cols * size[0], rows * size[1]), (255, 255, 255))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % cols) * size[0], (i // cols) * size[1]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


# ================================================================================================
# public entry points

def build_library(ids, budget_s=120.0, workers=8, max_objects=6, scales=(1.0,), out=None, log=print, name=None,
                  resume=True, render=True, **kw):
    """Search how `ids` stack (pairwise screening from several proposal sources, perturbation tests, compositions)
    within budget_s seconds (cumulative over runs on the same library: a second call with a bigger budget extends
    it) and write data/stackgen/compose/<name or hash of ids>/. Returns the Library. Extra keyword arguments set
    Config fields (e.g. sources=('guided', 'random'), kinds=('pair', 'bridge'), n_trials=16)."""
    cfg = Config(budget_s=float(budget_s), workers=int(workers), max_objects=int(max_objects),
                 scales=tuple(float(s) for s in scales))
    for k, v in kw.items():
        if not hasattr(cfg, k):
            raise TypeError(f'unknown option {k}')
        setattr(cfg, k, v)
    b = Builder(ids, cfg, out=out, name=name, resume=resume, log=log)
    return b.run(render=render)


def report_only(d, render=True, log=print):
    d = Path(d)
    with open(d / 'state.pkl', 'rb') as f:
        st = pickle.load(f)
    return finalize_library(st, d, render=render, log=log)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Build a composition library for a pool of objects (see COMPOSE.md).')
    ap.add_argument('--ids', nargs='*', default=None)
    ap.add_argument('--ids-file', default=None, help='file with one asset id per line')
    ap.add_argument('--name', default=None)
    ap.add_argument('--budget', type=float, default=120.0, help='total search seconds (cumulative with --resume)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-objects', type=int, default=6)
    ap.add_argument('--scales', type=float, nargs='*', default=[1.0])
    ap.add_argument('--resume', action='store_true', help='extend an existing library (same ids) instead of a new one')
    ap.add_argument('--pair-frac', type=float, default=None)
    ap.add_argument('--sources', nargs='*', default=None)
    ap.add_argument('--kinds', nargs='*', default=None)
    ap.add_argument('--n-trials', type=int, default=None)
    ap.add_argument('--screen-rounds', type=int, default=None)
    ap.add_argument('--max-base-views', type=int, default=None)
    ap.add_argument('--max-tests-per-cell', type=int, default=None)
    ap.add_argument('--n-screen', type=int, default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-render', action='store_true')
    ap.add_argument('--report', default=None, help='rebuild library files, tables and pictures from a state.pkl dir')
    a = ap.parse_args(argv)
    if a.report:
        report_only(a.report, render=not a.no_render)
        return
    ids = list(a.ids or [])
    if a.ids_file:
        ids += [x.strip() for x in Path(a.ids_file).read_text().split() if x.strip()]
    if not ids:
        raise SystemExit('give --ids or --ids-file')
    kw = dict(seed=a.seed)
    for k in ('pair_frac', 'n_trials', 'screen_rounds', 'max_base_views', 'max_tests_per_cell', 'n_screen'):
        if getattr(a, k) is not None:
            kw[k] = getattr(a, k)
    if a.sources:
        kw['sources'] = tuple(a.sources)
    if a.kinds:
        kw['kinds'] = tuple(a.kinds)
    t0 = time.time()
    lib = build_library(ids, budget_s=a.budget, workers=a.workers, max_objects=a.max_objects, scales=a.scales,
                        name=a.name, resume=a.resume, render=not a.no_render, **kw)
    print(f'[compose] done in {time.time() - t0:.0f} s wall: {lib.path}')


if __name__ == '__main__':
    from stackgen.compose import main as _main
    _main()
