"""Pair trials: a base object resting on the floor plus a top object placed or dropped onto it, simulated to rest
and labelled (stacked?, contacts, multi-direction tilt stability). See SPEC.md, section "Trial shards".

    python -m stackgen.gen_pairs --workers 24 --hours 4 --out data/stackgen/pairs --seed 1
    python -m stackgen.gen_pairs --qa data/stackgen/pilot/pairs            # contact sheets into data/stackgen/qa/gen/

Shared machinery (asset table, splits, sampling, geometry cache, shard writer, worker harness) lives here and is
reused by gen_towers.py.
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('MUJOCO_GL', 'egl')

import argparse
import gc
import hashlib
import json
import pickle
import signal
import sys
import time
import traceback
from collections import Counter, OrderedDict, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import sim as S
from .paths import ASSETS, DATA, GEOM, PAIRS, QA, SYNTH
from .sim import Placement, Scene

try:                                          # a broken geometry module must not kill the generator
    from . import geometry as G
    GEOM_IMPORT_ERROR = ''
    # geometry's cache files written by `python -m stackgen.geometry` pickle their dataclasses as __main__.RestPose
    # etc.; without these aliases every other process fails to unpickle them and silently recomputes (~0.5 s/asset).
    import __main__ as _main
    for _n in ('RestPose', 'Patch', 'AxisInfo', 'Silhouette'):
        if hasattr(G, _n) and not hasattr(_main, _n):
            setattr(_main, _n, getattr(G, _n))
except Exception as _e:                       # pragma: no cover
    G = None
    GEOM_IMPORT_ERROR = f'{type(_e).__name__}: {_e}'

try:
    from scipy.optimize import linprog
except Exception:                             # pragma: no cover
    linprog = None

GEN_VERSION = 1
GRAV = 9.81
MU = 0.6                                      # sim.Scene default friction
SCALE_GRID = np.exp(np.linspace(np.log(0.8), np.log(1.25), 9))     # scale_mult jitter (discrete: base cache hits)
SPLITS = ('train', 'val', 'test')
SPLIT_P = (0.90, 0.05, 0.05)
MIN_EXTENT = 0.02                             # m: assets whose largest bbox extent is below this are not used
GEN_CACHE = DATA / 'gen_cache'                # slim per-asset geometry for the generators
MAX_MASS_RATIO = 1000.0                       # MuJoCo degrades past ~1000:1 between touching bodies

# label thresholds
BASE_MOVE_FRAC, BASE_MOVE_MIN, BASE_MOVE_MAX = 0.03, 0.005, 0.03   # base corner displacement: frac of bbox diag, clipped
BASE_ROT_MAX = 5.0                            # deg
FLOOR_GAP = 0.001                             # m: top's lowest hull vertex must be this far above the floor
MAX_PEN = 0.005                               # m: deeper penetration at rest = broken trial
MAX_LOAD_FRAC = 1.5                            # more than this = not a static equilibrium (solver fighting)
MIN_LOAD_FRAC = 0.5                           # fraction of the top's weight carried by the base


# ================================================================================================
# small math (wxyz quaternions), independent of geometry.py

def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qmat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def qyaw(t):
    return np.array([np.cos(t / 2), 0.0, 0.0, np.sin(t / 2)])


def qangle_deg(a, b):
    return float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b))))))


def qrandom(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def pose_compose(A, B):
    """A o B for pose7s (apply B, then A)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    return np.r_[qmat(A[3:]) @ B[:3] + A[:3], qmul(A[3:], B[3:])]


def pose_inv(A):
    A = np.asarray(A, float)
    qi = qconj(A[3:])
    return np.r_[-(qmat(qi) @ A[:3]), qi]


def pose_rel(A, B):
    """B expressed in A's frame: A^-1 o B."""
    return pose_compose(pose_inv(A), B)


def yaw_about_z(pose, psi, center=(0.0, 0.0)):
    """Rotate a pose7 about the vertical axis through `center` by psi."""
    p = np.asarray(pose, float).copy()
    c = np.r_[center, 0.0]
    p[:3] = qmat(qyaw(psi)) @ (p[:3] - c) + c
    p[3:] = qmul(qyaw(psi), p[3:])
    return p


def world_verts(asset, pose, s):
    return (np.asarray(asset.hull_verts, float) * s) @ qmat(pose[3:]).T + pose[:3]


# ================================================================================================
# assets, splits, sampling

def split_of(anno_id):
    """Deterministic 90/5/5 train/val/test split from md5(anno_id)."""
    h = int(hashlib.md5(str(anno_id).encode()).hexdigest()[:8], 16) % 100
    return 'test' if h < 5 else ('val' if h < 10 else 'train')


def load_asset_table(root=ASSETS, min_extent=MIN_EXTENT):
    """ok rows of assets/index.csv whose npz exists, with a `split` column. Re-read at start-up (the index grows)."""
    root = Path(root)
    idx = pd.read_csv(root / 'index.csv', dtype={'anno_id': str})
    idx = idx[idx.status == 'ok']
    idx = idx[[(root / f'{a}.npz').exists() for a in idx.anno_id]]
    idx = idx[idx[['ex', 'ey', 'ez']].max(axis=1) >= min_extent]
    idx = idx.drop_duplicates('anno_id').reset_index(drop=True)
    idx['split'] = [split_of(a) for a in idx.anno_id]
    return idx[['anno_id', 'category', 'mass', 'ex', 'ey', 'ez', 'n_pieces', 'split']].copy()


class AssetSampler:
    """Draw assets per split: uniformly over assets, or category-balanced (category uniform, then asset uniform)."""

    def __init__(self, table):
        self.table = table.reset_index(drop=True)
        self.by_split = {}
        for sp in SPLITS:
            t = self.table[self.table.split == sp]
            cats = sorted(t.category.unique())
            self.by_split[sp] = dict(
                ids=t.anno_id.values, cats=cats, n=len(t),
                by_cat={c: t.anno_id.values[t.category.values == c] for c in cats})
        self.info = {r.anno_id: r for r in self.table.itertuples(index=False)}
        sp = np.array([p if self.by_split[k]['n'] else 0.0 for k, p in zip(SPLITS, SPLIT_P)])
        self.split_p = sp / sp.sum()          # renormalised over non-empty splits

    def draw_split(self, rng):
        return SPLITS[int(rng.choice(len(SPLITS), p=self.split_p))]

    def draw(self, rng, split, how):
        """-> (anno_id, probability of drawing it under `how`)."""
        d = self.by_split[split]
        if d['n'] == 0:
            raise RuntimeError(f'no assets in split {split}')
        if how == 'uniform':
            return str(d['ids'][rng.integers(d['n'])]), 1.0 / d['n']
        c = d['cats'][rng.integers(len(d['cats']))]
        ids = d['by_cat'][c]
        return str(ids[rng.integers(len(ids))]), 1.0 / (len(d['cats']) * len(ids))

    def p_uniform(self, split):
        return 1.0 / self.by_split[split]['n']


def parse_mix(s, names):
    out = dict.fromkeys(names, 0.0)
    for part in s.split(','):
        k, v = part.split('=')
        if k.strip() not in out:
            raise ValueError(f'unknown key {k} (expected {names})')
        out[k.strip()] = float(v)
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items()}


def pick(rng, mix):
    keys = list(mix)
    return keys[rng.choice(len(keys), p=np.array([mix[k] for k in keys]))]


def compat_weight(top_ext, base_surface, s_top=1.0):
    """Size compatibility of a top (canonical extents) with a base's usable surface size (m).
    Log-normal in r = top footprint size / base surface size, centred at 0.7, sigma 0.6, floor 0.02."""
    e = np.sort(np.asarray(top_ext, float))[::-1] * s_top
    fp = np.sqrt(e[0] * e[1])
    r = fp / max(base_surface, 1e-3)
    return float(0.02 + np.exp(-0.5 * ((np.log(r) - np.log(0.7)) / 0.6) ** 2))


# ================================================================================================
# geometry cache (per process LRU over geometry.geom_cache), scaled copies of rest poses and patches

class GeomLRU:
    def __init__(self, maxn=300):
        self.maxn = maxn
        self.d = OrderedDict()
        self.bad = {}
        self.counts = Counter()           # hit / slim / full / recompute / fail

    def get(self, anno_id):
        """dict(rest_poses, patches (reachable only, per rest pose), shape_class, elongation, has_cavity) or None
        if geometry failed for this asset. Backed by a slim on-disk copy of geometry.geom_cache (GEN_CACHE):
        loading the full gzip pickle costs ~0.5 s, the slim one a few ms."""
        if anno_id in self.bad:
            return None
        g = self.d.get(anno_id)
        if g is not None:
            self.d.move_to_end(anno_id)
            self.counts['hit'] += 1
            return g
        if G is None:
            self.bad[anno_id] = GEOM_IMPORT_ERROR
            return None
        path = GEN_CACHE / f'{anno_id}.v{getattr(G, "GEOM_VERSION", 0)}.pkl'
        g = None
        a_mt = _mtime((SYNTH if anno_id.startswith('synth_') else ASSETS) / f'{anno_id}.npz')
        if path.exists():
            try:
                with open(path, 'rb') as f:
                    g = pickle.load(f)
                gp = (GEOM / 'synth' if anno_id.startswith('synth_') else GEOM) / f'{anno_id}.pkl.gz'
                if g.get('asset_mtime') != a_mt or g.get('geom_mtime') != _mtime(gp):   # asset or geometry redone
                    g = None
                else:
                    self.counts['slim'] += 1
            except Exception:
                g = None
        if g is None:
            try:
                gp = (GEOM / 'synth' if anno_id.startswith('synth_') else GEOM) / f'{anno_id}.pkl.gz'
                redo = _mtime(gp) < a_mt                  # geometry missing or older than the (rebuilt) asset
                self.counts['recompute' if redo else 'full'] += 1
                full = G.geom_cache(anno_id, recompute=redo)
                for ps in full['patches']:      # memory: we only ever use reachable patches, never their points
                    for p in ps:
                        p.points = None
                        p.point_idx = None
                        p._mask = None
                ax = full.get('axis')
                g = dict(rest_poses=list(full['rest_poses']),
                         patches=[[p for p in ps if p.reachable] for ps in full['patches']],
                         shape_class=getattr(ax, 'shape_class', ''), elongation=float(getattr(ax, 'elongation', np.nan)),
                         has_cavity=bool(full.get('summary', {}).get('has_cavity', False)), asset_mtime=a_mt,
                         geom_mtime=_mtime(gp))
                del full
                try:
                    GEN_CACHE.mkdir(parents=True, exist_ok=True)
                    tmp = GEN_CACHE / f'.{anno_id}.{os.getpid()}.tmp'
                    with open(tmp, 'wb') as f:
                        pickle.dump(g, f, protocol=pickle.HIGHEST_PROTOCOL)
                    tmp.rename(path)
                except Exception:
                    pass
            except Exception as e:
                self.bad[anno_id] = f'{type(e).__name__}: {e}'
                self.counts['fail'] += 1
                return None
        self.d[anno_id] = g
        if len(self.d) > self.maxn:
            self.d.popitem(last=False)
        return g

    def clear(self):
        self.d.clear()


def _mtime(p):
    try:
        return os.stat(p).st_mtime
    except OSError:
        return 0.0


def scale_rest(r, s):
    if s == 1.0:
        return r
    return replace(r, z=r.z * s, footprint=np.asarray(r.footprint) * s, com_xy=np.asarray(r.com_xy) * s,
                   com_height=r.com_height * s, height=r.height * s,
                   shadow=None if r.shadow is None else np.asarray(r.shadow) * s,
                   footprint_area=r.footprint_area * s * s)


def scale_patch(p, s):
    if s == 1.0:
        return p
    kw = dict(height=p.height * s, polygon=np.asarray(p.polygon) * s, area=p.area * s * s,
              clearance=p.clearance * s, points=None if p.points is None else np.asarray(p.points) * s, z_min=p.z_min * s, z_max=p.z_max * s,
              cavity_depth=p.cavity_depth * s, hull_area=p.hull_area * s * s, inradius=p.inradius * s, cell=p.cell * s,
              _mask=None)
    for k in ('centroid', 'incenter', 'grid_origin'):
        if getattr(p, k, None) is not None:
            kw[k] = np.asarray(getattr(p, k)) * s
    for k in ('cell_z', 'cell_clear'):
        if getattr(p, k, None) is not None:
            kw[k] = (np.asarray(getattr(p, k), np.float64) * s).astype(np.float32)
    if getattr(p, 'obst', None) is not None:
        kw['obst'] = (np.asarray(p.obst, np.float64) * s).astype(np.float32)
    return replace(p, **kw)


def choose_rest(rng, rest_poses, p_upright=0.5):
    """Index into rest_poses: the canonical upright pose with prob p_upright (if it exists), else prob-weighted.
    Returns (index, selection probability)."""
    pr = np.array([max(r.prob, 1e-6) for r in rest_poses])
    pr = pr / pr.sum()
    up = np.array([bool(r.is_upright) for r in rest_poses])
    sel = (1 - p_upright) * pr + (p_upright * up / up.sum() if up.any() else p_upright * pr)
    sel = sel / sel.sum()
    i = int(rng.choice(len(sel), p=sel))
    return i, float(sel[i])


# ================================================================================================
# LP tilt label (rigid-block equilibrium, friction pyramid; RESEARCH.md `max_tilt_tan`)

def _tangent_basis(n):
    h = np.where(np.abs(n[:, [2]]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    t1 = np.cross(n, h)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    return t1, np.cross(n, t1)


def max_tilt_tan(p, n, a, b, m, c, mu, phi, E=8, g=GRAV, lam_max=1.0):
    """p, n (K,3) world contact points / unit normals pointing from body a[k] into b[k] (-1 = floor);
    m (N,), c (N,3) masses and world COMs. tan of the critical tilt toward azimuth phi (capped at lam_max),
    or nan if even the untilted stack has no equilibrium."""
    K, N = len(p), len(m)
    if K == 0:
        return float('nan')
    t1, t2 = _tangent_basis(n)
    ang = 2 * np.pi * np.arange(E) / E
    d = n[:, None] + mu * (np.cos(ang)[None, :, None] * t1[:, None] + np.sin(ang)[None, :, None] * t2[:, None])
    A = np.zeros((6 * N, K * E + 1))
    rhs = np.zeros(6 * N)
    for k in range(K):
        for body, sgn in ((b[k], 1.0), (a[k], -1.0)):
            if body < 0:
                continue
            cols = slice(k * E, (k + 1) * E)
            A[6 * body:6 * body + 3, cols] += sgn * d[k].T
            A[6 * body + 3:6 * body + 6, cols] += sgn * np.cross(p[k] - c[body], d[k]).T
    e = np.array([np.cos(phi), np.sin(phi), 0.0])
    for i in range(N):
        A[6 * i:6 * i + 3, -1] = m[i] * g * e
        rhs[6 * i + 2] = m[i] * g
    # moments are about each body's COM; scale rows for conditioning
    cost = np.zeros(K * E + 1)
    cost[-1] = -1.0
    res = linprog(cost, A_eq=A, b_eq=rhs, bounds=[(0, None)] * (K * E) + [(0.0, lam_max)], method='highs')
    return float(res.x[-1]) if res.status == 0 else float('nan')


def interface_points(contacts, max_pts=12):
    """Contact set for the LP: per interacting pair, the raw MuJoCo points plus the convex hull of those points
    (2D, in the plane of the mean normal), with one mean normal per interface. Returns p, n, a, b arrays."""
    P, N, A, B = [], [], [], []
    pairs = sorted(set(zip(contacts.a.tolist(), contacts.b.tolist())))
    for (a, b) in pairs:
        m = (contacts.a == a) & (contacts.b == b) & (contacts.force > 0)
        if not m.any():
            continue
        pts = contacts.pos_world[m]
        nrm = contacts.normal_world[m].mean(0)
        nn = np.linalg.norm(nrm)
        if nn < 1e-6:
            for p_, n_ in zip(pts, contacts.normal_world[m]):
                P.append(p_); N.append(n_); A.append(a); B.append(b)
            continue
        nrm = nrm / nn
        if len(pts) >= 3:
            t1, t2 = _tangent_basis(nrm[None])
            uv = np.c_[pts @ t1[0], pts @ t2[0]]
            try:
                from scipy.spatial import ConvexHull
                hv = ConvexHull(uv).vertices
                pts = pts[hv]
            except Exception:
                pass
        if len(pts) > max_pts:
            pts = pts[np.linspace(0, len(pts) - 1, max_pts).astype(int)]
        for p_ in pts:
            P.append(p_); N.append(nrm); A.append(a); B.append(b)
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, int)
    return np.array(P), np.array(N), np.array(A, int), np.array(B, int)


def lp_tilt(scene, contacts, n_dirs=8, mu=MU, max_deg=45.0):
    """(n_dirs,) LP critical tilt (deg, capped at max_deg) for the scene's free bodies at rest."""
    if linprog is None:
        return np.full(n_dirs, np.nan)
    p, n, a, b = interface_points(contacts)
    poses = scene.poses()
    com = np.array([poses[i, :3] + qmat(poses[i, 3:]) @ scene._com_local[i] for i in range(scene.n)])
    out = np.full(n_dirs, np.nan)
    lam_max = np.tan(np.radians(max_deg))
    for k in range(n_dirs):
        t = max_tilt_tan(p, n, a, b, scene.masses, com, mu, 2 * np.pi * k / n_dirs, lam_max=lam_max)
        out[k] = np.degrees(np.arctan(t)) if np.isfinite(t) else np.nan
    return out


# ================================================================================================
# contacts -> ragged record

CONTACT_KEYS = ('a', 'b', 'pos_a', 'pos_b', 'pos_world', 'normal_world', 'force', 'force_t', 'dist',
                'piece_a', 'piece_b', 'part_a', 'part_b', 'part_name_a', 'part_name_b')


def contact_record(c, assets, keep=None):
    """dict of arrays for the contacts (optionally a boolean mask), with PartNet part index/name per side.
    `assets` maps placement index -> Asset."""
    keep = np.ones(len(c), bool) if keep is None else keep
    a, b = c.a[keep], c.b[keep]
    pa, pb = c.geom_piece_a[keep], c.geom_piece_b[keep]

    def parts(objs, pieces):
        idx = np.full(len(objs), -1, np.int32)
        names = np.full(len(objs), '', dtype=object)
        for j, (o, k) in enumerate(zip(objs, pieces)):
            if o >= 0 and k >= 0:
                ast = assets[int(o)]
                pi = int(ast.piece_part[k]) if k < len(ast.piece_part) else -1
                idx[j] = pi
                names[j] = str(ast.part_names[pi]) if 0 <= pi < len(ast.part_names) else ''
        return idx, names

    part_a, name_a = parts(a, pa)
    part_b, name_b = parts(b, pb)
    return dict(a=a.astype(np.int16), b=b.astype(np.int16), pos_a=c.pos_a[keep].astype(np.float32),
                pos_b=c.pos_b[keep].astype(np.float32), pos_world=c.pos_world[keep].astype(np.float32),
                normal_world=c.normal_world[keep].astype(np.float32), force=c.force[keep].astype(np.float32),
                force_t=c.force_t[keep].astype(np.float32), dist=c.dist[keep].astype(np.float32),
                piece_a=pa.astype(np.int16), piece_b=pb.astype(np.int16), part_a=part_a, part_b=part_b,
                part_name_a=name_a, part_name_b=name_b)


def empty_contacts():
    return dict(a=np.zeros(0, np.int16), b=np.zeros(0, np.int16), pos_a=np.zeros((0, 3), np.float32),
                pos_b=np.zeros((0, 3), np.float32), pos_world=np.zeros((0, 3), np.float32),
                normal_world=np.zeros((0, 3), np.float32), force=np.zeros(0, np.float32),
                force_t=np.zeros(0, np.float32), dist=np.zeros(0, np.float32), piece_a=np.zeros(0, np.int16),
                piece_b=np.zeros(0, np.int16), part_a=np.zeros(0, np.int32), part_b=np.zeros(0, np.int32),
                part_name_a=np.zeros(0, object), part_name_b=np.zeros(0, object))


# ================================================================================================
# shard writer, status, worker harness (shared with gen_towers)

def rss_mb():
    try:
        with open('/proc/self/statm') as f:
            return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2 ** 20
    except Exception:
        return 0.0


def next_shard_index(out, kind, seed, wid):
    pat = f'{kind}_s{seed}_w{wid:03d}_'
    ks = [-1]
    for p in Path(out).glob(pat + '*'):
        try:
            ks.append(int(p.name[len(pat):].split('.')[0]))
        except ValueError:
            pass
    return max(ks) + 1


class ShardWriter:
    """Accumulates rows (dicts) and ragged contact records; writes <name>.npz then <name>.parquet atomically.
    A shard is complete iff its parquet exists."""

    def __init__(self, out, kind, seed, wid):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.kind, self.seed, self.wid = kind, seed, wid
        self.shard = next_shard_index(out, kind, seed, wid)
        self.reset()
        self.n_written = 0

    def reset(self):
        self.rows, self.cons = [], []
        self.t_start = time.time()

    @property
    def name(self):
        return f'{self.kind}_s{self.seed}_w{self.wid:03d}_{self.shard:05d}'

    def add(self, row, con):
        row['shard'] = self.name
        self.rows.append(row)
        self.cons.append(con if con is not None else empty_contacts())

    def __len__(self):
        return len(self.rows)

    def flush(self):
        if not self.rows:
            return None
        name = self.name
        counts = np.array([len(c['a']) for c in self.cons], np.int64)
        arrs = dict(trial_id=np.array([r['trial_id'] for r in self.rows]),
                    offsets=np.r_[0, np.cumsum(counts)].astype(np.int64))
        for k in CONTACT_KEYS:
            v = [c[k] for c in self.cons]
            arr = np.concatenate(v) if len(v) else np.zeros(0)
            if arr.dtype == object:
                arr = arr.astype(str) if len(arr) else np.zeros(0, 'U1')
            arrs[k] = arr
        tmp = self.out / f'.{name}.tmp.npz'
        np.savez_compressed(tmp, **arrs)
        tmp.rename(self.out / f'{name}.npz')
        df = pd.DataFrame(self.rows)
        df['contact_offset'] = arrs['offsets'][:-1]
        df['n_contacts_stored'] = counts
        tmpp = self.out / f'.{name}.tmp.parquet'
        try:
            df.to_parquet(tmpp, index=False)
        except Exception:                      # mixed-type column: stringify the offenders rather than lose the shard
            import pyarrow as pa
            for c in df.columns:
                try:
                    pa.array(df[c])
                except Exception:
                    df[c] = df[c].map(lambda v: None if v is None else str(v))
            df.to_parquet(tmpp, index=False)
        tmpp.rename(self.out / f'{name}.parquet')
        self.n_written += len(self.rows)
        self.shard += 1
        self.reset()
        return name


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout('trial timed out')


def _term(signum, frame):
    raise KeyboardInterrupt


_STOP = [False]


def _stop_flag(signum, frame):
    """Worker SIGTERM/SIGINT: finish the current trial, flush, exit (raising here could land in a __del__ or C callback)."""
    _STOP[0] = True


def worker_loop(kind, make_gen, wid, args):
    """Generic worker: make_gen(args, wid) -> object with .trial(rng, ids) -> (row, contacts) and .stats dict."""
    signal.signal(signal.SIGTERM, _stop_flag)
    signal.signal(signal.SIGINT, _stop_flag)
    signal.signal(signal.SIGALRM, _alarm)
    S._CACHE_MAX = args.asset_cache          # bound sim's per-process asset cache (memory over hours)
    out = Path(args.out)
    status_dir = out / 'status'
    status_dir.mkdir(parents=True, exist_ok=True)
    log = open(out / 'status' / f'{kind}_s{args.seed}_w{wid:03d}.log', 'a')
    writer = ShardWriter(out, kind, args.seed, wid)
    gen = make_gen(args, wid)
    t0 = time.time()
    deadline = t0 + args.hours * 3600 if args.hours else float('inf')
    n_target = int(np.ceil(args.n_trials / args.workers)) if args.n_trials else None
    shard_rng = np.random.default_rng([args.seed, wid, writer.shard])
    done, errs = 0, Counter()
    last_status, i_in_shard = 0.0, 0
    stat = gen.stats

    def write_status(final=False):
        el = time.time() - t0
        st = dict(kind=kind, wid=wid, seed=args.seed, pid=os.getpid(), trials=done, elapsed_s=round(el, 1),
                  trials_per_s=round(done / max(el, 1e-9), 3), errors=dict(errs), rss_mb=round(rss_mb(), 1),
                  shards_written=writer.n_written, final=final, time=time.strftime('%H:%M:%S'),
                  **{k: (dict(v) if isinstance(v, (Counter, defaultdict, dict)) else v) for k, v in stat.items()})
        tmp = status_dir / f'.{kind}_w{wid:03d}.json.tmp'
        tmp.write_text(json.dumps(st, default=str))
        tmp.rename(status_dir / f'{kind}_w{wid:03d}.json')

    try:
        while time.time() < deadline and (n_target is None or done < n_target) and not _STOP[0]:
            tseed = int(shard_rng.integers(2 ** 62))
            ids = dict(trial_id=f'{kind[0]}{args.seed}-{wid}-{writer.shard}-{i_in_shard}', seed=args.seed, worker=wid,
                       shard_idx=writer.shard, trial_idx=i_in_shard, trial_seed=tseed, gen_version=GEN_VERSION)
            i_in_shard += 1
            try:
                signal.alarm(args.trial_timeout)
                res = gen.trial(np.random.default_rng(tseed), ids)
                signal.alarm(0)
                if res is not None:
                    for row, con in (res if isinstance(res, list) else [res]):
                        writer.add(row, con)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                signal.alarm(0)
                errs[type(e).__name__] += 1
                if sum(errs.values()) <= 50:
                    log.write(f'--- {ids["trial_id"]} {time.strftime("%H:%M:%S")}\n{traceback.format_exc()}\n')
                    log.flush()
            done += 1
            if len(writer) >= args.shard_size or time.time() - writer.t_start > args.flush_minutes * 60:
                writer.flush()
                shard_rng = np.random.default_rng([args.seed, wid, writer.shard])
                i_in_shard = 0
            if done % 50 == 0 and rss_mb() > args.max_rss_mb:
                S.clear_cache()
                if hasattr(gen, 'clear_caches'):
                    gen.clear_caches()
                gc.collect()
                stat['cache_clears'] = stat.get('cache_clears', 0) + 1
            if time.time() - last_status > 20:
                write_status()
                last_status = time.time()
    except KeyboardInterrupt:
        pass
    except BaseException:
        log.write(f'--- worker died {time.strftime("%H:%M:%S")}\n{traceback.format_exc()}\n')
        log.flush()
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)      # a second signal must not interrupt the final flush
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        writer.flush()
        write_status(final=True)
        log.close()


def aggregate_status(out, kind):
    status_dir = Path(out) / 'status'
    sts = []
    for p in status_dir.glob(f'{kind}_w*.json'):
        try:
            sts.append(json.loads(p.read_text()))
        except Exception:
            pass
    if not sts:
        return {}
    agg = dict(kind=kind, workers=len(sts), time=time.strftime('%Y-%m-%d %H:%M:%S'),
               trials=sum(s['trials'] for s in sts), trials_per_s=round(sum(s['trials_per_s'] for s in sts), 2),
               rss_mb_max=max(s['rss_mb'] for s in sts), errors=dict(sum((Counter(s['errors']) for s in sts), Counter())))
    for key in ('by_mode', 'by_outcome', 'skips'):
        tot = defaultdict(lambda: [0, 0]) if key == 'by_mode' else Counter()
        for s in sts:
            for k, v in (s.get(key) or {}).items():
                if key == 'by_mode':
                    tot[k][0] += v[0]
                    tot[k][1] += v[1]
                else:
                    tot[k] += v
        if key == 'by_mode':
            agg['by_mode'] = {k: dict(n=v[0], success=v[1], rate=round(v[1] / max(v[0], 1), 3)) for k, v in tot.items()}
        else:
            agg[key] = dict(tot)
    for k in ('n_towers', 'objects_placed', 'max_height'):
        if any(k in s for s in sts):
            vals = [s.get(k, 0) for s in sts]
            agg[k] = max(vals) if k == 'max_height' else sum(vals)
    tmp = Path(out) / f'.status_{kind}.json.tmp'
    tmp.write_text(json.dumps(agg, indent=1))
    tmp.rename(Path(out) / f'status_{kind}.json')
    return agg


def run_main(kind, make_gen, args):
    import multiprocessing as mp
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'status').mkdir(exist_ok=True)
    for w in range(args.workers):
        p = out / 'status' / f'{kind}_w{w + args.worker_offset:03d}.json'
        if p.exists():
            p.unlink()
    (out / f'run_{kind}_s{args.seed}_{time.strftime("%Y%m%d_%H%M%S")}.json').write_text(json.dumps(vars(args), indent=1, default=str))
    signal.signal(signal.SIGTERM, _term)                     # kill <pid> -> workers flush their shards and exit
    ctx = mp.get_context('fork')
    procs = [ctx.Process(target=worker_loop, args=(kind, make_gen, w + args.worker_offset, args), daemon=False)
             for w in range(args.workers)]
    for p in procs:
        p.start()
    try:
        while any(p.is_alive() for p in procs):
            time.sleep(10)
            agg = aggregate_status(out, kind)
            if agg and args.verbose:
                bm = ' '.join(f'{k}:{v["success"]}/{v["n"]}' for k, v in sorted(agg.get('by_mode', {}).items()))
                print(f'[{kind}] {agg["time"]} trials={agg["trials"]} rate={agg["trials_per_s"]}/s {bm} '
                      f'err={sum(agg["errors"].values())} rss_max={agg["rss_mb_max"]:.0f}MB', flush=True)
    except KeyboardInterrupt:
        print('interrupted: telling workers to flush their shards and stop', flush=True)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=180)
    for p in procs:
        p.join()
    agg = aggregate_status(out, kind)
    print(json.dumps(agg, indent=1))
    return agg


def common_args(ap, default_out):
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--worker-offset', type=int, default=0, help='first worker id (to run several launches side by side)')
    ap.add_argument('--hours', type=float, default=None)
    ap.add_argument('--n-trials', type=int, default=None, help='total trials over all workers')
    ap.add_argument('--out', default=str(default_out))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--shard-size', type=int, default=2000)
    ap.add_argument('--flush-minutes', type=float, default=15.0)
    ap.add_argument('--trial-timeout', type=int, default=90, help='seconds; a slower trial is abandoned and counted')
    ap.add_argument('--max-rss-mb', type=float, default=2500.0, help='clear per-process caches above this RSS')
    ap.add_argument('--asset-cache', type=int, default=300, help='max assets in sim\'s per-process cache')
    ap.add_argument('--tilt-iters', type=int, default=4, help='bisection iterations of Scene.tilt_test')
    ap.add_argument('--n-dirs', type=int, default=8)
    ap.add_argument('--no-lp', action='store_true', help='skip the LP tilt label')
    ap.add_argument('--verbose', type=int, default=1)
    return ap


# ================================================================================================
# the pair generator

class PairGen:
    def __init__(self, args, wid=0, table=None):
        self.args = args
        self.table = table if table is not None else load_asset_table()
        self.samp = AssetSampler(self.table)
        self.geom = GeomLRU(maxn=getattr(args, 'geom_cache', 300))
        self.base_cache = OrderedDict()
        self.mode_mix = parse_mix(args.mix, ('guided', 'random', 'nest'))
        self.scheme_mix = parse_mix(args.schemes, ('uniform', 'balanced', 'compat'))
        self.stats = dict(by_mode=defaultdict(lambda: [0, 0]), by_outcome=Counter(), skips=Counter(),
                          n_assets=len(self.table), t_sim=0.0, t_tilt=0.0, t_lp=0.0, t_total=0.0, t_geom=0.0,
                          geom_loads=self.geom.counts)

    def clear_caches(self):
        self.geom.clear()
        self.base_cache.clear()

    # -- sampling ---------------------------------------------------------------------------------
    def _geom(self, anno):
        t = time.perf_counter()
        g = self.geom.get(anno)
        self.stats['t_geom'] += time.perf_counter() - t
        return g

    def base_state(self, anno, ri, si):
        """Settled pose of the base alone (yaw 0, at the origin), its top height and whether it rested. Cached."""
        key = (anno, ri, si)
        st = self.base_cache.get(key)
        if st is not None:
            self.base_cache.move_to_end(key)
            return st
        g = self._geom(anno)
        r = g['rest_poses'][ri]
        s = float(SCALE_GRID[si])
        ast = S.get_asset(anno)
        p0 = np.r_[0.0, 0.0, r.z * s + 0.001, r.quat]
        sc = Scene([Placement(anno, p0[:3], p0[3:], s)])
        res = sc.settle(max_time=3.0)
        pose = res.poses[0]
        V = world_verts(ast, pose, s)
        st = dict(pose=pose, nominal=np.r_[0.0, 0.0, r.z * s, r.quat], rested=bool(res.rested and not res.blew_up),
                  moved=float(res.corner_disp[0]), rot=float(res.rot_deg[0]), top_z=float(V[:, 2].max()),
                  xy_lo=V[:, :2].min(0), xy_hi=V[:, :2].max(0), tilt_min=None)
        self.base_cache[key] = st
        if len(self.base_cache) > 3000:
            self.base_cache.popitem(last=False)
        return st

    def sample_base(self, rng, split, scheme, need_cavity):
        how = 'uniform' if scheme == 'uniform' else 'balanced'
        for tries in range(1, 13):
            anno, p_asset = self.samp.draw(rng, split, how)
            g = self._geom(anno)
            if g is None:
                self.stats['skips']['base_geom_fail'] += 1
                continue
            if not g['rest_poses']:
                self.stats['skips']['base_no_rest'] += 1
                continue
            ri, p_rest = choose_rest(rng, g['rest_poses'])
            si = int(rng.integers(len(SCALE_GRID)))
            s = float(SCALE_GRID[si])
            pats = [scale_patch(p, s) for p in g['patches'][ri] if p.reachable]
            cav = [p for p in pats if p.is_cavity]
            if need_cavity and not cav and tries < 12:
                self.stats['skips']['nest_base_no_cavity'] += 1
                continue
            st = self.base_state(anno, ri, si)
            if not st['rested']:
                self.stats['skips']['base_unrested'] += 1
                continue
            return dict(anno=anno, p_asset=p_asset, ri=ri, p_rest=p_rest, si=si, s=s, g=g, st=st, patches=pats,
                        cavities=cav, tries=tries, rest=scale_rest(g['rest_poses'][ri], s))
        return None

    def sample_top(self, rng, split, scheme, base):
        how = 'uniform' if scheme == 'uniform' else 'balanced'
        bsurf = max([p.area for p in base['patches']], default=0.0)
        bsize = np.sqrt(bsurf) if bsurf > 0 else 0.3 * np.sqrt(abs(G.poly_area(base['rest'].shadow))) if G else 0.1
        bmass = self.samp.info[base['anno']].mass * base['s'] ** 3
        for tries in range(1, 9):
            if scheme == 'compat':
                cands = [self.samp.draw(rng, split, how) for _ in range(self.args.compat_m)]
                si_c = rng.integers(len(SCALE_GRID), size=len(cands))
                w = []
                for (a, _), si in zip(cands, si_c):
                    inf = self.samp.info[a]
                    s = SCALE_GRID[si]
                    ww = compat_weight((inf.ex, inf.ey, inf.ez), bsize, s)
                    mr = max(inf.mass * s ** 3 / bmass, bmass / max(inf.mass * s ** 3, 1e-9))
                    if mr > MAX_MASS_RATIO:
                        ww *= 0.01
                    w.append(ww)
                w = np.array(w)
                j = int(rng.choice(len(w), p=w / w.sum()))
                anno, p_asset = cands[j]
                si = int(si_c[j])
                cw, cwn = float(w[j]), float(w[j] / w.mean())
            else:
                anno, p_asset = self.samp.draw(rng, split, how)
                si = int(rng.integers(len(SCALE_GRID)))
                cw, cwn = float('nan'), 1.0
            g = self._geom(anno)
            if g is None:
                self.stats['skips']['top_geom_fail'] += 1
                continue
            inf = self.samp.info[anno]
            s = float(SCALE_GRID[si])
            if not np.isfinite(cw):
                cw = compat_weight((inf.ex, inf.ey, inf.ez), bsize, s)
            return dict(anno=anno, p_asset=p_asset, si=si, s=s, g=g, tries=tries, compat_w=cw, compat_wnorm=cwn,
                        base_surface=bsize)
        return None

    # -- proposals --------------------------------------------------------------------------------
    def propose(self, rng, mode, base, top, base_pose):
        """-> (top pose7 world, info dict). base_pose: the base's settled world pose this trial."""
        info = dict(mode=mode, patch_idx=-1, patch_part='', patch_area=np.nan, patch_height=np.nan,
                    patch_is_cavity=False, fit_support_frac=np.nan, fit_margin=np.nan, fit_score=np.nan,
                    top_ri=-1, top_rest_p=np.nan, top_rest_prob=np.nan, top_is_upright=False, gap=np.nan,
                    support_frac=np.nan, n_patch_cands=0)
        tg = top['g']
        s_t = top['s']
        base_nom = base['nominal_pose']                # nominal (rest-pose) world pose of the base this trial
        T = pose_compose(base_pose, pose_inv(base_nom))  # nominal -> settled correction (tiny tilt / shift)
        if mode in ('guided', 'nest') and tg['rest_poses'] and G is not None:
            pats = base['cavities'] if mode == 'nest' else base['patches']
            if pats:
                for attempt in range(4):
                    ti, tp = choose_rest(rng, tg['rest_poses'])
                    tr = scale_rest(tg['rest_poses'][ti], s_t)
                    if mode == 'nest':
                        k = int(rng.integers(len(pats)))
                        pat = pats[k]
                        psi = G._patch_yaw(pat, base_nom)
                        c = G.rot2(psi) @ pat.incenter + base_nom[:2]
                        jit = rng.normal(size=2) * 0.15 * pat.inradius
                        yaw = rng.uniform(0, 2 * np.pi)
                        q = qmul(qyaw(yaw), tr.quat)
                        R = qmat(q)
                        com_off = R @ (np.asarray(top['asset'].com) * s_t)
                        V = (np.asarray(top['asset'].hull_verts, float) * s_t) @ R.T
                        gap = float(rng.uniform(0.003, 0.015))
                        xy = c + jit - com_off[:2]
                        z = base['top_z_nominal'] + gap - V[:, 2].min()
                        pose = np.r_[xy, z, q]
                        fs = G.fit_score(tr, pat)
                        info.update(patch_idx=k, n_patch_cands=len(pats))
                    else:
                        fits = [G.fit_score(tr, p) for p in pats]
                        w = np.array([np.sqrt(p.area) * (0.25 + f['score']) for p, f in zip(pats, fits)])
                        order = rng.choice(len(pats), size=min(3, len(pats)), replace=False, p=w / w.sum())
                        pose = None
                        for k in order:
                            gap = float(rng.uniform(0.002, 0.01))
                            pose, pin = G.propose_on_patch(tr, base_nom, pats[k], rng, gap=gap, return_info=True)
                            if pose is not None:
                                break
                        if pose is None:
                            continue
                        k = int(k)
                        pat, fs = pats[k], fits[k]
                        info.update(patch_idx=k, n_patch_cands=len(pats), support_frac=pin.get('support_frac', np.nan))
                    info.update(patch_part=pat.part_name, patch_area=pat.area, patch_height=pat.height + base_nom[2],
                                patch_is_cavity=bool(pat.is_cavity), fit_support_frac=fs['support_frac'],
                                fit_margin=fs['margin'], fit_score=fs['score'], top_ri=ti, top_rest_p=tp,
                                top_rest_prob=tr.prob, top_is_upright=bool(tr.is_upright), gap=gap)
                    return pose_compose(T, pose), info
        # random drop (also the fallback)
        info['mode'] = 'random'
        q = qrandom(rng)
        R = qmat(q)
        V = (np.asarray(top['asset'].hull_verts, float) * s_t) @ R.T
        com_off = R @ (np.asarray(top['asset'].com) * s_t)
        lo, hi = base['xy_lo'], base['xy_hi']
        c, h = (lo + hi) / 2, (hi - lo) / 2 * 1.15
        xy = c + rng.uniform(-1, 1, 2) * h - com_off[:2]
        gap = float(rng.uniform(0.002, 0.02))
        z = base['top_z'] + gap - V[:, 2].min()
        info['gap'] = gap
        return np.r_[xy, z, q], info

    # -- one trial ---------------------------------------------------------------------------------
    def trial(self, rng, ids):
        t_start = time.perf_counter()
        a = self.args
        split = self.samp.draw_split(rng)
        scheme = pick(rng, self.scheme_mix)
        mode_req = pick(rng, self.mode_mix)
        base = self.sample_base(rng, split, scheme, need_cavity=(mode_req == 'nest'))
        if base is None:
            self.stats['skips']['no_base'] += 1
            return None
        top = self.sample_top(rng, split, scheme, base)
        if top is None:
            self.stats['skips']['no_top'] += 1
            return None
        ast_b, ast_t = S.get_asset(base['anno']), S.get_asset(top['anno'])
        top['asset'] = ast_t
        s_b, s_t = base['s'], top['s']
        psi = float(rng.uniform(0, 2 * np.pi))
        st = base['st']
        base_pose0 = yaw_about_z(st['pose'], psi)
        base['nominal_pose'] = yaw_about_z(st['nominal'], psi)
        Vb = world_verts(ast_b, base_pose0, s_b)
        base['xy_lo'], base['xy_hi'] = Vb[:, :2].min(0), Vb[:, :2].max(0)
        base['top_z'] = float(Vb[:, 2].max())
        base['top_z_nominal'] = base['top_z']
        mode = mode_req
        if mode == 'nest' and not base['cavities']:
            mode = 'guided'
        top_pose0, pinfo = self.propose(rng, mode, base, top, base_pose0)
        resamples = 0
        while pinfo['mode'] != mode and mode == 'guided' and resamples < a.top_resample:
            t2 = self.sample_top(rng, split, scheme, base)          # the top did not fit anywhere: draw another
            resamples += 1
            if t2 is None:
                break
            t2['asset'] = S.get_asset(t2['anno'])
            p2, i2 = self.propose(rng, mode, base, t2, base_pose0)
            if i2['mode'] == mode:
                top, top_pose0, pinfo = t2, p2, i2
                ast_t = t2['asset']
                s_t = top['s']
        top['resamples'] = resamples
        mode = pinfo.pop('mode')
        m_b, m_t = ast_b.mass * s_b ** 3, ast_t.mass * s_t ** 3
        inf_b, inf_t = self.samp.info[base['anno']], self.samp.info[top['anno']]
        row = dict(ids)
        row.update(
            split=split, split_base=split_of(base['anno']), split_top=split_of(top['anno']), scheme=scheme,
            mode=mode, mode_req=mode_req, fallback=mode != mode_req,
            base_id=base['anno'], top_id=top['anno'], base_cat=ast_b.category, top_cat=ast_t.category,
            base_scale=s_b, top_scale=s_t, base_mass=m_b, top_mass=m_t,
            mass_ratio=float(max(m_b, m_t) / max(min(m_b, m_t), 1e-12)),
            base_ext=((np.asarray(ast_b.bbox_max) - ast_b.bbox_min) * s_b).astype(np.float32).tolist(),
            top_ext=((np.asarray(ast_t.bbox_max) - ast_t.bbox_min) * s_t).astype(np.float32).tolist(),
            base_n_pieces=int(ast_b.n_pieces), top_n_pieces=int(ast_t.n_pieces),
            base_p_asset=base['p_asset'], top_p_asset=top['p_asset'],
            base_p_uniform=self.samp.p_uniform(split), base_tries=base['tries'], top_tries=top['tries'],
            top_compat_w=top['compat_w'], top_compat_wnorm=top['compat_wnorm'], base_surface=top['base_surface'],
            base_rest_idx=base['ri'], base_rest_p=base['p_rest'], base_rest_prob=base['rest'].prob,
            base_is_upright=bool(base['rest'].is_upright), base_n_rest=len(base['g']['rest_poses']),
            top_n_rest=len(top['g']['rest_poses']),
            base_n_patches=len(base['patches']), base_has_cavity=bool(base['cavities']),
            base_shape=base['g'].get('shape_class', ''), top_shape=top['g'].get('shape_class', ''),
            top_elongation=float(top['g'].get('elongation', np.nan)), top_resamples=top.get('resamples', 0),
            base_yaw=psi, base_settle_disp=st['moved'], base_height=st['top_z'])
        pinfo['top_rest_idx'] = pinfo.pop('top_ri')
        pinfo['drop_gap'] = pinfo.pop('gap')
        row.update(pinfo)
        out = [self.simulate(row, base['anno'], top['anno'], ast_b, ast_t, s_b, s_t, base_pose0, top_pose0, st,
                             time.perf_counter() - t_start)]
        row, con, P = out[0]
        if row['stacked'] and a.perturb_frac > 0 and rng.random() < a.perturb_frac:
            try:
                out.append(self.perturb(rng, row, ast_b, ast_t, s_b, s_t, P, st))
            except Exception as e:
                self.stats['skips'][f'perturb_error_{type(e).__name__}'] += 1
        return [(r, c) for r, c, _ in out]

    def perturb(self, rng, parent, ast_b, ast_t, s_b, s_t, P, st):
        """Hard negative / near-boundary case: the parent's settled top shifted 2-15 cm horizontally (and, half the
        time, yawed up to +-45 deg about its COM), lifted until it does not penetrate, then simulated like any trial."""
        t0 = time.perf_counter()
        keep = ('trial_id', 'seed', 'worker', 'shard_idx', 'trial_idx', 'trial_seed', 'gen_version', 'split',
                'split_base', 'split_top', 'scheme', 'base_id', 'top_id', 'base_cat', 'top_cat', 'base_scale',
                'top_scale', 'base_mass', 'top_mass', 'mass_ratio', 'base_ext', 'top_ext', 'base_n_pieces',
                'top_n_pieces', 'base_p_asset', 'top_p_asset', 'base_p_uniform', 'base_tries', 'top_tries',
                'top_compat_w', 'top_compat_wnorm', 'base_surface', 'base_rest_idx', 'base_rest_p', 'base_rest_prob',
                'base_is_upright', 'base_n_rest', 'top_n_rest', 'base_n_patches', 'base_has_cavity', 'base_shape',
                'top_shape', 'top_elongation', 'base_yaw', 'base_settle_disp', 'base_height', 'top_rest_idx',
                'top_rest_p', 'top_rest_prob', 'top_is_upright')
        row = {k: parent[k] for k in keep if k in parent}
        row['trial_id'] = parent['trial_id'] + 'p'
        row.update(mode='perturb', mode_req='perturb', fallback=False, parent_trial_id=parent['trial_id'],
                   parent_mode=parent['mode'], parent_tilt_min_deg=parent.get('tilt_min_deg', np.nan))
        d = float(rng.uniform(0.02, 0.15))
        ang = float(rng.uniform(0, 2 * np.pi))
        dyaw = float(np.radians(rng.uniform(-45, 45))) if rng.random() < 0.5 else 0.0
        top = P[1].copy()
        com = top[:3] + qmat(top[3:]) @ (np.asarray(ast_t.com) * s_t)
        top = yaw_about_z(top, dyaw, center=com[:2])
        top[:2] += d * np.array([np.cos(ang), np.sin(ang)])
        top[2] += 0.003
        row.update(perturb_dxy=d, perturb_dir=ang, perturb_dyaw_deg=float(np.degrees(dyaw)))
        sc = Scene([Placement(row['base_id'], P[0, :3], P[0, 3:], s_b), Placement(row['top_id'], top[:3], top[3:], s_t)])
        lift = 0.0
        for _ in range(6):
            c0 = sc.contacts()
            pen = float(max(0.0, -c0.dist[(c0.b == 1)].min())) if (c0.b == 1).any() else 0.0
            if pen < 0.001:
                break
            top[2] += pen + 0.003
            lift += pen + 0.003
            sc.set_poses(np.stack([P[0], top]))
        del sc
        row['perturb_lift'] = lift
        row['drop_gap'] = 0.003
        return self.simulate(row, row['base_id'], row['top_id'], ast_b, ast_t, s_b, s_t, P[0], top, st,
                             time.perf_counter() - t0)

    def simulate(self, row, base_id, top_id, ast_b, ast_t, s_b, s_t, base_pose0, top_pose0, st, t_prep=0.0):
        """Simulate one base+top start state to rest and fill the labels into `row`. -> (row, contacts, poses)."""
        t_start = time.perf_counter() - t_prep
        a = self.args
        mode = row['mode']
        m_b, m_t = ast_b.mass * s_b ** 3, ast_t.mass * s_t ** 3
        row['base_pose0'] = np.asarray(base_pose0, np.float64).tolist()
        row['top_pose0'] = np.asarray(top_pose0, np.float64).tolist()
        scene = Scene([Placement(base_id, base_pose0[:3], base_pose0[3:], s_b),
                       Placement(top_id, top_pose0[:3], top_pose0[3:], s_t)])
        c0 = scene.contacts()
        row['init_pen'] = float(max(0.0, -c0.dist.min())) if len(c0) else 0.0
        t = time.perf_counter()
        res = scene.settle(max_time=a.max_time)
        if not res.rested and not res.blew_up and res.max_speed < 0.05:   # slow creep: give it 2 s more
            r2 = scene.settle(max_time=2.0)
            r2.sim_time += res.sim_time
            r2.wall_time += res.wall_time
            P0 = np.stack([np.asarray(base_pose0, float), np.asarray(top_pose0, float)])
            r2.disp = np.linalg.norm(scene._world_com(r2.poses) - scene._world_com(P0), axis=1)
            r2.corner_disp = np.array([np.linalg.norm(x - y, axis=1).max() for x, y in zip(
                scene._world_corners(r2.poses), scene._world_corners(P0))])
            r2.rot_deg = np.array([qangle_deg(x, y) for x, y in zip(r2.poses[:, 3:], P0[:, 3:])])
            res = r2
            row['settle_extended'] = True
        self.stats['t_sim'] += time.perf_counter() - t
        row.update(rested=res.rested, blew_up=res.blew_up, blowup_reason=res.reason, sim_time=res.sim_time,
                   settle_wall=res.wall_time, final_speed=res.max_speed)
        con = None
        P = None
        assets = {0: ast_b, 1: ast_t}
        if res.blew_up or not np.isfinite(res.poses).all():
            row.update(top_on_base=False, base_stayed=False, stacked=False)
            outcome = 'blew_up'
        else:
            P = res.poses
            row['base_pose'] = P[0].astype(np.float64).tolist()
            row['top_pose'] = P[1].astype(np.float64).tolist()
            rel = pose_rel(P[0], P[1])
            row['rel_pose'] = rel.astype(np.float64).tolist()
            row['base_corner_disp'] = float(res.corner_disp[0])
            row['base_rot_deg'] = float(res.rot_deg[0])
            row['top_corner_disp'] = float(res.corner_disp[1])
            row['top_rot_deg'] = float(res.rot_deg[1])
            row['top_slide_xy'] = float(np.linalg.norm(P[1, :2] - top_pose0[:2]))
            row['top_drop_z'] = float(top_pose0[2] - P[1, 2])
            Vb = world_verts(ast_b, P[0], s_b)
            Vt = world_verts(ast_t, P[1], s_t)
            row['top_min_z'] = float(Vt[:, 2].min())
            row['base_min_z'] = float(Vb[:, 2].min())
            row['pair_height'] = float(max(Vb[:, 2].max(), Vt[:, 2].max()))
            row['height_gain'] = row['pair_height'] - st['top_z']
            row['top_below_rim'] = float(Vb[:, 2].max() - Vt[:, 2].min())
            c = scene.contacts()
            L = scene.support_loads(c)
            Sg = L > 0.05 * (scene.masses * GRAV)[:, None]
            tb = (c.a == 0) & (c.b == 1)
            tf = (c.a == -1) & (c.b == 1)
            bf = (c.a == -1) & (c.b == 0)
            row.update(n_contacts_tb=int(tb.sum()), n_contacts_top_floor=int(tf.sum()), n_contacts_base_floor=int(bf.sum()),
                       max_pen=float(max(0.0, -c.dist.min())) if len(c) else 0.0,
                       top_load_frac=float(L[1, 0] / (m_t * GRAV)), top_floor_load_frac=float(L[1, 2] / (m_t * GRAV)),
                       base_on_top=bool(Sg[0, 1]), force_tb=float(c.force[tb].sum()))
            top_on_base = bool(Sg[1, 0] and not tf.any() and row['top_min_z'] > FLOOR_GAP
                               and row['top_load_frac'] >= MIN_LOAD_FRAC)
            diag = float(np.linalg.norm(np.asarray(ast_b.bbox_max) - ast_b.bbox_min) * s_b)
            thr = float(np.clip(BASE_MOVE_FRAC * diag, BASE_MOVE_MIN, BASE_MOVE_MAX))
            base_stayed = bool(res.corner_disp[0] <= thr and res.rot_deg[0] <= BASE_ROT_MAX and not Sg[0, 1]
                               and Sg[0, 2])
            stacked = bool(res.rested and top_on_base and base_stayed and row['max_pen'] <= MAX_PEN
                           and row['top_load_frac'] <= MAX_LOAD_FRAC)
            row.update(top_on_base=top_on_base, base_stayed=base_stayed, base_move_thr=thr, stacked=stacked)
            con = contact_record(c, assets)
            outcome = 'stacked' if stacked else ('unrested' if not res.rested else
                                                 ('top_fell' if not top_on_base else
                                                  ('base_moved' if not base_stayed else 'penetration')))
            if stacked:
                self.stability_labels(row, scene, c, Sg, [(ast_b, P[0], s_b), (ast_t, P[1], s_t)])
                if st['tilt_min'] is None:          # base alone (cached; the min over azimuths is yaw-invariant)
                    sb = Scene([Placement(base_id, st['pose'][:3], st['pose'][3:], s_b)])
                    st['tilt_min'] = float(sb.tilt_test(n_dirs=a.n_dirs, max_deg=45.0, iters=a.tilt_iters).crit_deg.min())
                    del sb
                row['base_alone_tilt_min'] = st['tilt_min']
        row['outcome'] = outcome
        bm = self.stats['by_mode'][mode]
        bm[0] += 1
        bm[1] += int(row['stacked'])
        self.stats['by_outcome'][outcome] += 1
        row['wall_time'] = time.perf_counter() - t_start
        self.stats['t_total'] += row['wall_time']
        del scene
        return row, con, P

    def stability_labels(self, row, scene, c, Sg, objects):
        """Simulated tilt test (n_dirs azimuths), geometry-module analytic estimate and LP estimate, into row."""
        a = self.args
        t = time.perf_counter()
        z = scene.tilt_test(n_dirs=1, max_deg=0.01, iters=0)       # untilted hold: does anything move at all?
        row['tilt_static0'] = bool(z.capped[0])
        tilt = scene.tilt_test(n_dirs=a.n_dirs, max_deg=45.0, iters=a.tilt_iters)
        self.stats['t_tilt'] += time.perf_counter() - t
        k = int(np.argmin(tilt.crit_deg))
        row.update(tilt_crit_deg=tilt.crit_deg.astype(np.float32).tolist(),
                   tilt_min_deg=float(tilt.crit_deg.min()), tilt_mean_deg=float(tilt.crit_deg.mean()),
                   tilt_argmin_az=float(tilt.azimuth_deg[k]),
                   tilt_mode=[str(x) for x in tilt.mode], tilt_first_obj=tilt.first_obj.astype(int).tolist(),
                   tilt_capped=tilt.capped.astype(bool).tolist(), tilt_resolution=tilt.resolution_deg,
                   tilt_n_sims=tilt.n_trials, tilt_wall=tilt.wall_time, tilt_min_first_obj=int(tilt.first_obj[k]),
                   tilt_min_mode=str(tilt.mode[k]))
        try:
            if G is not None:
                n = len(objects)
                pts = []
                for i in range(n):          # world contact points between object i and its supporters
                    m = (c.b == i) & (c.force > 0) & np.isin(c.a, np.r_[-1, np.flatnonzero(Sg[i, :n])])
                    pts.append(c.pos_world[m] if m.any() else None)
                an = G.analytic_stack_stability(objects, n_dirs=a.n_dirs, mu=MU, support=Sg, contacts=pts)
                row['analytic_crit_deg'] = np.asarray(an, np.float32).tolist()
                row['analytic_min_deg'] = float(np.min(an))
        except Exception as e:
            row['analytic_error'] = f'{type(e).__name__}: {e}'[:200]
        if not a.no_lp:
            try:
                t = time.perf_counter()
                lp = lp_tilt(scene, c, n_dirs=a.n_dirs)
                self.stats['t_lp'] += time.perf_counter() - t
                row['lp_crit_deg'] = lp.astype(np.float32).tolist()
                row['lp_min_deg'] = float(np.nanmin(lp)) if np.isfinite(lp).any() else np.nan
                row['lp_disagree'] = bool(abs(row['lp_min_deg'] - row['tilt_min_deg']) > 10.0) \
                    if np.isfinite(row['lp_min_deg']) else True
            except Exception as e:
                row['lp_error'] = f'{type(e).__name__}: {e}'[:200]
        return tilt


def make_pair_gen(args, wid):
    return PairGen(args, wid)


def pair_args(argv=None):
    ap = argparse.ArgumentParser(description='Generate pair stacking trials (see SPEC.md "Trial shards").')
    common_args(ap, PAIRS)
    ap.add_argument('--mix', default='guided=0.55,random=0.35,nest=0.1', help='proposal mode mix')
    ap.add_argument('--schemes', default='uniform=0.15,balanced=0.15,compat=0.7', help='pair sampling scheme mix')
    ap.add_argument('--compat-m', type=int, default=24, help='candidates per compat draw')
    ap.add_argument('--top-resample', type=int, default=3, help='guided: redraw the top this often if it fits nowhere')
    ap.add_argument('--max-time', type=float, default=4.0, help='settle max simulated seconds')
    ap.add_argument('--geom-cache', type=int, default=150)
    ap.add_argument('--perturb-frac', type=float, default=0.3,
                    help='fraction of stacked successes re-run with the top shifted 2-15 cm (mode perturb)')
    ap.add_argument('--qa', default=None, help='render QA contact sheets from the shards in this directory and exit')
    return ap.parse_args(argv)


# ================================================================================================
# QA contact sheets

def load_shards(d):
    d = Path(d)
    fs = sorted(d.glob('*.parquet'))
    if not fs:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def render_rows(rows, path, poses_fn, caption_fn, cols=4, size=(420, 360), camera=None):
    from PIL import Image, ImageDraw
    ims = []
    for _, r in rows.iterrows():
        try:
            placements = poses_fn(r)
            sc = Scene(placements)
            img = sc.render(width=size[0], height=size[1], camera=camera or dict(elevation=-12.0, azimuth=135.0))
            sc.close()
        except Exception as e:
            img = np.full((size[1], size[0], 3), 255, np.uint8)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        txt = caption_fn(r)
        dr.rectangle([0, 0, size[0], 12 * (txt.count('\n') + 1) + 2], fill=(255, 255, 255))
        dr.text((3, 1), txt, fill=(0, 0, 0))
        ims.append(im)
    if not ims:
        return None
    rws = int(np.ceil(len(ims) / cols))
    sheet = Image.new('RGB', (cols * size[0], rws * size[1]), (255, 255, 255))
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % cols) * size[0], (i // cols) * size[1]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def qa_pairs(d, out=QA / 'gen', n=16, seed=0, prefix='pairs'):
    df = load_shards(d)
    rng = np.random.default_rng(seed)
    ok = df[df.stacked & df.base_pose.notna()]
    bad = df[~df.stacked & df.base_pose.notna()]

    def placements(r):
        return [Placement(r.base_id, np.array(r.base_pose[:3]), np.array(r.base_pose[3:]), r.base_scale),
                Placement(r.top_id, np.array(r.top_pose[:3]), np.array(r.top_pose[3:]), r.top_scale)]

    def cap_ok(r):
        return (f'{r.top_cat}/{r.top_id} on {r.base_cat}/{r.base_id} [{r["mode"]}]\n'
                f'tilt min {r.tilt_min_deg:.1f} ({r.tilt_min_mode}) gain {r.height_gain:.2f}m topz {r.top_min_z:.3f}')

    def cap_bad(r):
        return (f'{r.top_cat}/{r.top_id} on {r.base_cat}/{r.base_id} [{r["mode"]}]\n'
                f'{r.outcome} topz {r.top_min_z:.3f} load {r.top_load_frac:.2f} bdisp {r.base_corner_disp*1e3:.0f}mm')

    paths = []
    for name, sub, cap in ((f'{prefix}_stacked', ok, cap_ok), (f'{prefix}_failed', bad, cap_bad)):
        if len(sub):
            pick_ = sub.iloc[rng.choice(len(sub), size=min(n, len(sub)), replace=False)]
            paths.append(render_rows(pick_, Path(out) / f'{name}.png', placements, cap))
    return paths


def main(argv=None):
    args = pair_args(argv)
    if args.qa:
        print(qa_pairs(args.qa))
        return
    if not args.hours and not args.n_trials:
        raise SystemExit('give --hours and/or --n-trials')
    run_main('pairs', make_pair_gen, args)


if __name__ == '__main__':
    main()
