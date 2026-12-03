"""Procedural, search-based stacker (no training): grow a structure one object at a time, bottom-up, so that
its side-view silhouette matches a 2D target (targets.py), or so that it is as tall as possible
(--objective height). Every step is verified in MuJoCo (sim.py) and the final structure is re-settled from its
saved poses for >= 5 simulated seconds before any metric is reported.

Search (one step)
  1. Views. Each asset in the pool gets "views": a stable rest pose (geometry.stable_poses) x a yaw that puts
     its broad face (major axis of its xy shadow) toward the camera, plus the mirrored and the side-on yaw.
     Per view, at scale 1: silhouette samples in the view plane (x, z), bottom samples (x, y, z_bottom) of the
     underside, the projected main axis (geometry.principal_axes), the plateau width of its top.
  2. Frontier. Per target column, the lowest unfilled target material above the current structure; adjacent
     columns at a similar height form "runs". A run whose columns all sit right on the structure (or floor)
     is supportable; a run over empty space needs a bridge (an object spanning two supports).
  3. Proposals. For a random subset of the pool: every view x scale in [scale_min, scale_max] (a log grid
     plus scales fitted to run widths / heights and, for skeleton targets, to segment lengths when the
     view's main axis is aligned with a segment) x horizontal position (a uniform grid over the target plus
     run-aligned positions). The resting height is computed by dropping the object onto a world height map
     of the structure (exact for convex pieces; this is what makes bridges and cantilevers land on their
     supports). A proposal is pre-scored by integrating the value map (gain inside the target, penalty
     outside, heavy penalty in keep_out) over its scaled silhouette samples, and kept only if its COM lies
     over the bounding box of its contact samples.
  4. Physics. The top K proposals (diverse: <= 2 per asset) are settled in parallel from the saved poses
     (object added slightly above its intended pose). Accept only if everything came to rest, nothing
     already placed moved more than move_tol, and the new object ended within pose_tol of its intended pose.
  5. Score. J = w_in * coverage - w_out * outside / |T| - w_keep * keep_out_hit / |T| + w_tilt * min(tilt, cap)/cap,
     where tilt is sim.tilt_test's minimum critical angle over 8 directions (so out-of-plane robustness
     counts). The best accepted candidates by geometry are tilt-tested in parallel; the best J with
     min tilt >= min_tilt wins. Beam width > 1 keeps the best B partial structures.
  6. Stop after `patience` steps in a row without improvement (each retry samples a fresh subset of the
     pool), at the object budget, or at the time budget.

Height mode: J = structure height; proposals sit near the tower axis and are pre-scored by height gain plus a
bonus for a wide flat top; acceptance requires min tilt >= height_min_tilt (default 5 deg) in all 8 directions.

Outputs (data/stackgen/builds/<name>/): build.json, final.png, front.png, silhouette.png, build.gif, tilt.png,
target.png. Run `python -m stackgen.planner --help`.
"""
from __future__ import annotations

import os

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import json
import math
import pickle
import sys
import time
import traceback
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from . import geometry as G
from . import sim
from .paths import ASSETS
from .targets import BUILDS, Target, make_target, save_preview

VIEW_CACHE = BUILDS / '_cache' / 'views'
VIEW_VERSION = 3            # 3: assets rebuilt 2026-12-03 03:35 (hollow bowls etc.); cache also keyed on the npz mtime

# MuJoCo's default arena overflows (FatalError) with several hundred contacts in big structures; give our scenes
# 64 MB (malloc'd lazily). Same wrap as gen_towers.py; per process, inherited by forked workers.
_ARENA = 64 << 20
if not getattr(sim.Scene._make_spec, '_arena_patched', False):
    _orig_make_spec = sim.Scene._make_spec

    def _make_spec_arena(self, *a, **k):
        spec = _orig_make_spec(self, *a, **k)
        if spec.memory < _ARENA:
            spec.memory = _ARENA
        return spec
    _make_spec_arena._arena_patched = True
    sim.Scene._make_spec = _make_spec_arena


def _asset_mtime(asset_id):
    try:
        return (ASSETS / f'{asset_id}.npz').stat().st_mtime_ns
    except OSError:
        return None


# ------------------------------------------------------------------------------------------------
# configuration

@dataclass
class Config:
    objective: str = 'target'          # 'target' or 'height'
    # search
    k: int = 48                        # proposals verified in physics per beam state per step
    tilt_top: int = 24                 # accepted proposals tilt-tested per beam state per step
    assets_per_step: int = 40          # pool subset pre-scored per step
    beam: int = 1
    max_objects: int = 30
    patience: int = 3
    time_budget: float = 1800.0        # s of search (verification and rendering come after)
    scale_min: float = 0.5
    scale_max: float = 2.0
    n_scales: int = 6
    n_x: int = 21
    max_sil: int = 400                 # silhouette samples per view used by the pre-score
    max_bot: int = 300                 # underside samples per view used by the pre-score drop
    y_layers: int = 0                  # 1: also propose each object just in front of / behind the structure
                                       # (depth layers: lets objects stand beside, not only on, what is there)
    max_poses: int = 4
    seed: int = 0
    workers: int = 8
    # score weights
    w_in: float = 1.0
    w_out: float = 1.0
    w_keep: float = 10.0
    max_keep: float = 0.03             # hard cap: reject any step leaving > 3 % of the keep-out area covered
    w_tilt: float = 0.05
    w_band: float = 2.0                # extra penalty for non-bridging material in an active span's support band
    w_block: float = 1.0               # unfilled target material directly above an object whose top plateau is
                                       # narrow (q = 2 * plateau / width < 1) counts as lost: -w_block*(1-q)*area
    tilt_cap: float = 15.0             # deg: the tilt term saturates here
    min_tilt: float = 2.0              # deg: accept a step only if min tilt over 8 dirs >= this ...
    tilt_reserve: float = 8.0          # ... + tilt_reserve * (1 - coverage): a partial structure must keep
                                       # spare stability for the material still to come (target mode)
    height_min_tilt: float = 5.0       # deg: same, in height mode
    height_flat_bonus: float = 0.6     # height mode: rank = H + flat * top plateau width (m, capped at 1.5)
    height_tilt_bonus: float = 0.3     #   + tilt * min(tilt - height_min_tilt, 15) / 15  (a stackable lookahead)
    # physics
    friction: float = 0.6
    gap: float = 0.006                 # m: drop gap above the computed resting height
    settle_time: float = 3.0
    move_tol: float = 0.015            # m (or move_tol_rel x size if larger): placed objects may move this much
    move_tol_rel: float = 0.015
    pose_tol: float = 0.03             # m (or pose_tol_rel x size if larger): new object vs intended pose
    pose_tol_rel: float = 0.08
    rot_tol_deg: float = 12.0
    tilt_iters: int = 4                # bisection steps during search (45/2^4 = 2.8 deg brackets)
    verify_time: float = 6.0           # final settle (>= 5 s simulated is enforced)
    verify_tol: float = 0.02           # m (or 2% of size) movement allowed in the final settle
    # output
    gif: bool = True
    render_size: tuple = (1200, 900)


# ------------------------------------------------------------------------------------------------
# small geometry helpers

def raster_polys(polys, origin, px, shape, labels=None):
    """Rasterise 2D polygons (plane metres) onto a grid: mask[iy, ix], pixel centre = origin + (ix+.5, iy+.5)*px.
    With labels (list of ints, one per polygon) returns an int32 label image (-1 background) instead."""
    from PIL import Image, ImageDraw
    H, W = shape
    im = Image.new('I', (W, H), -1 if labels is not None else 0)
    dr = ImageDraw.Draw(im)
    for k, p in enumerate(polys):
        p = np.asarray(p, float)
        if len(p) == 0:
            continue
        q = (p - origin) / px - 0.5
        f = int(labels[k]) if labels is not None else 1
        if len(q) >= 3:
            dr.polygon([tuple(x) for x in q], fill=f)
        elif len(q) == 2:
            dr.line([tuple(x) for x in q], fill=f)
    a = np.array(im, dtype=np.int32)
    return a if labels is not None else a > 0


def _hull_planes(V):
    V = np.asarray(V, float)
    if len(V) < 4:
        return None
    c = V - V.mean(0)
    try:
        s = np.linalg.svd(c, compute_uv=False)
    except Exception:
        return None
    if s[-1] < 1e-7 * max(s[0], 1e-12):          # flat piece: thicken (sim.py does the same, +-0.5 mm)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        d = vt[-1]
        V = np.concatenate([V + 5e-4 * d, V - 5e-4 * d])
    for opt in (None, 'QJ'):
        try:
            h = ConvexHull(V, qhull_options=opt) if opt else ConvexHull(V)
            return h.equations[:, :3].copy(), -h.equations[:, 3].copy(), V[h.vertices].copy()
        except Exception:
            continue
    return None


_PLANES = {}


def asset_planes(asset_id):
    """[(A (F,3), b (F,), verts (V,3))] half-spaces A x <= b of each convex piece, canonical frame."""
    p = _PLANES.get(asset_id)
    if p is None:
        a = sim.get_asset(asset_id)
        p = [h for h in (_hull_planes(a.piece(i)[0]) for i in range(a.n_pieces)) if h is not None]
        _PLANES[asset_id] = p
    return p


def world_planes(asset_id, pose7, s=1.0):
    """Half-spaces and vertices of each piece of an object placed at pose7 with scale s."""
    pose7 = np.asarray(pose7, float)
    R = G.quat_to_mat(pose7[3:])
    t = pose7[:3]
    out = []
    for A, b, V in asset_planes(asset_id):
        A2 = A @ R.T
        out.append((A2, s * b + A2 @ t, (s * V) @ R.T + t))
    return out


def zrange(A, b, X, Y):
    """For columns at (X, Y) (flat arrays): (zlo, zhi, ok) of the convex piece {A x <= b}."""
    r = b[:, None] - A[:, :1] * X[None] - A[:, 1:2] * Y[None]
    nz = A[:, 2]
    up, dn = nz > 1e-9, nz < -1e-9
    if not up.any() or not dn.any():
        n = len(X)
        return np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool)
    zhi = (r[up] / nz[up, None]).min(0)
    zlo = (r[dn] / nz[dn, None]).max(0)
    ok = zlo <= zhi + 1e-9
    sd = ~(up | dn)
    if sd.any():
        ok &= (r[sd] >= -1e-9).all(0)
    return zlo, zhi, ok


# ------------------------------------------------------------------------------------------------
# views: (asset, rest pose, yaw) at scale 1

@dataclass
class View:
    asset_id: str
    category: str
    pose_idx: int
    yaw_idx: int
    yaw: float
    quat: np.ndarray            # (4,) world orientation (yaw * rest quat)
    prob: float
    upright: bool
    lo: np.ndarray              # (3,) posed bbox min, relative to the canonical origin
    hi: np.ndarray
    sil: np.ndarray             # (m, 2) float32 (x, z) silhouette sample centres
    sil_a: float                # area per silhouette sample (m^2 at scale 1)
    bot: np.ndarray             # (k, 3) float32 underside samples (x, y, z)
    com: np.ndarray             # (3,) posed COM
    top_flat: float             # min(x, y) extent of the top plateau (within 1.5 % of the height of the max)
    margin: float               # deg: single-object no-slip tilt margin (min over 8 dirs)
    axis: np.ndarray            # (2, 2) projected main axis endpoints (x, z)
    shape_class: str
    mass: float

    @property
    def width(self):
        return float(self.hi[0] - self.lo[0])

    @property
    def tall(self):
        return float(self.hi[2] - self.lo[2])

    @property
    def key(self):
        return (self.asset_id, self.pose_idx, self.yaw_idx)


def compute_views(asset_id, max_poses=4, n_sil=40, n_bot=28, min_prob=0.03):
    a = sim.get_asset(asset_id)
    rps = G.stable_poses(a, max_poses=8)
    sel = [r for r in rps if r.is_upright or r.prob >= min_prob][:max_poses]
    if not sel:
        return []
    planes = asset_planes(asset_id)
    if not planes:
        return []
    try:
        ai = G.principal_axes(a)
        seg, cls = ai.segments[0], ai.shape_class
    except Exception:
        seg, cls = None, 'blob'
    out = []
    V0 = np.concatenate([V for _, _, V in planes])
    for pi, r in enumerate(sel):
        R0 = G.quat_to_mat(r.quat)
        xy = (V0 @ R0.T)[:, :2]
        xy = xy - xy.mean(0)
        w, v = np.linalg.eigh(np.cov(xy.T) + 1e-12 * np.eye(2))
        yaw0 = -math.atan2(v[1, -1], v[0, -1])
        for yi, yaw in enumerate((yaw0, yaw0 + math.pi, yaw0 + math.pi / 2)):
            q = G.quat_mul(G.yaw_quat(yaw), r.quat)
            q = q / np.linalg.norm(q)
            R = G.quat_to_mat(q)
            Vs = [V @ R.T for _, _, V in planes]
            allV = np.concatenate(Vs)
            lo, hi = allV.min(0), allV.max(0)
            # silhouette samples in the view plane (x, z)
            ext = max(hi[0] - lo[0], hi[2] - lo[2], 1e-4)
            px = ext / n_sil
            org = np.array([lo[0], lo[2]]) - px
            shape = (int(math.ceil((hi[2] - lo[2]) / px)) + 3, int(math.ceil((hi[0] - lo[0]) / px)) + 3)
            m = raster_polys([G.hull2d(V[:, [0, 2]]) for V in Vs], org, px, shape)
            iz, ix = np.nonzero(m)
            sil = (org + (np.c_[ix, iz] + 0.5) * px).astype(np.float32)
            # underside samples: per-column lowest point of the union of pieces, plus low hull vertices
            extxy = max(hi[0] - lo[0], hi[1] - lo[1], 1e-4)
            c = extxy / n_bot
            xs = np.arange(lo[0] + c / 2, hi[0], c)
            ys = np.arange(lo[1] + c / 2, hi[1], c)
            X, Y = [g.ravel() for g in np.meshgrid(xs, ys, indexing='ij')]
            zb = np.full(len(X), np.inf)
            zt = np.full(len(X), -np.inf)
            for A, b, _ in planes:
                zlo, zhi, ok = zrange(A @ R.T, b, X, Y)
                zb[ok] = np.minimum(zb[ok], zlo[ok])
                zt[ok] = np.maximum(zt[ok], zhi[ok])
            g = np.isfinite(zb)
            bot = np.c_[X[g], Y[g], zb[g]]
            # vertices lower than (or missing from) their grid column's bottom
            ci = np.clip(((allV[:, 0] - lo[0]) / c).astype(int), 0, len(xs) - 1)
            cj = np.clip(((allV[:, 1] - lo[1]) / c).astype(int), 0, len(ys) - 1)
            zcol = zb[ci * len(ys) + cj]
            low = ~np.isfinite(zcol) | (allV[:, 2] <= zcol + 0.02 * (hi[2] - lo[2]) + 1e-4)
            vb = allV[low]
            if len(vb) > 400:
                vb = vb[np.argsort(vb[:, 2])[:400]]
            bot = np.concatenate([bot, vb]).astype(np.float32)
            # top plateau
            tp = np.isfinite(zt) & (zt >= hi[2] - 0.015 * max(hi[2] - lo[2], 1e-3) - 1e-4)
            top_flat = float(min(np.ptp(X[tp]), np.ptp(Y[tp])) + c) if tp.sum() >= 2 else 0.0
            ax2 = (seg @ R.T)[:, [0, 2]] if seg is not None else np.array([[lo[0], 0.0], [hi[0], 0.0]])
            out.append(View(asset_id=str(asset_id), category=str(a.category), pose_idx=pi, yaw_idx=yi, yaw=float(yaw),
                            quat=q, prob=float(r.prob), upright=bool(r.is_upright), lo=lo, hi=hi, sil=sil,
                            sil_a=float(px * px), bot=bot, com=R @ np.asarray(a.com, float), top_flat=top_flat,
                            margin=float(r.min_margin_deg), axis=ax2, shape_class=cls, mass=float(a.mass)))
    return out


def views_cached(asset_id):
    path = VIEW_CACHE / f'{asset_id}.pkl'
    mt = _asset_mtime(asset_id)
    if path.exists():
        try:
            with open(path, 'rb') as f:
                d = pickle.load(f)
            if d.get('version') == VIEW_VERSION and d.get('mtime') == mt:
                return d['views']
        except Exception:
            pass
    views = compute_views(asset_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    with open(tmp, 'wb') as f:
        pickle.dump(dict(version=VIEW_VERSION, mtime=mt, views=views), f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)
    return views


def _views_task(asset_id):
    try:
        return asset_id, views_cached(asset_id), ''
    except Exception as e:
        return asset_id, [], f'{type(e).__name__}: {e}'


# ------------------------------------------------------------------------------------------------
# object pool

def default_pool(n=300, seed=0, categories=None, ids=None, min_extent=0.03, prefer=None, prefer_frac=0.5):
    """Seeded random sample of assets whose npz exists, stratified across categories.

    prefer: list of geometry shape classes ('stick', 'plate', 'blob') and/or 'stable' (can stand with a
    >= 5 deg margin in some pose); prefer_frac of the pool is then drawn from assets matching any of them
    (geometry summary.parquet), the rest as usual."""
    import pandas as pd
    if ids:
        return [str(i) for i in ids]
    idx = pd.read_csv(ASSETS / 'index.csv', dtype={'anno_id': str})
    idx = idx[idx.status == 'ok']
    if categories:
        idx = idx[idx.category.isin(categories)]
    idx = idx[idx[['ex', 'ey', 'ez']].max(axis=1) >= min_extent]
    idx = idx[[(ASSETS / f'{a}.npz').exists() for a in idx.anno_id]]
    rng = np.random.default_rng(seed)

    def strat(df, k):
        cats = sorted(df.category.unique())
        per = max(1, int(math.ceil(k / max(len(cats), 1))))
        out = []
        for c in cats:
            ids_c = df[df.category == c].anno_id.tolist()
            rng.shuffle(ids_c)
            out += ids_c[:per]
        rng.shuffle(out)
        return out[:k]

    out = []
    summ = G.GEOM / 'summary.parquet'
    if prefer and summ.exists():
        sm = pd.read_parquet(summ, columns=['anno_id', 'shape_class', 'can_stand'])
        sm['anno_id'] = sm.anno_id.astype(str)
        keep = sm.shape_class.isin([p for p in prefer if p != 'stable'])
        if 'stable' in prefer:
            keep |= sm.can_stand.fillna(False).astype(bool)
        good = set(sm.anno_id[keep])
        out = strat(idx[idx.anno_id.isin(good)], int(prefer_frac * n))
    rest = idx[~idx.anno_id.isin(set(out))]
    out += strat(rest, n - len(out))
    rng.shuffle(out)
    return out


# ------------------------------------------------------------------------------------------------
# evaluation grid, structure silhouette, frontier

class Grid:
    """The target on a padded grid (so material far outside the target is still counted)."""

    def __init__(self, target: Target, pad_frac=0.6):
        self.t = target
        p = target.pixel_size
        H, W = target.mask.shape
        P = int(math.ceil(pad_frac * max(H, W)))
        self.pad = P
        self.px = p
        self.origin = np.array([target.origin[0] - P * p, target.origin[1]])
        self.shape = (H + P, W + 2 * P)
        self.T = np.zeros(self.shape, bool)
        self.K = np.zeros(self.shape, bool)
        self.T[:H, P:P + W] = target.mask
        self.K[:H, P:P + W] = target.keep_out_mask
        self.area_T = float(self.T.sum())
        self.xs = self.origin[0] + (np.arange(self.shape[1]) + 0.5) * p
        self.zs = self.origin[1] + (np.arange(self.shape[0]) + 0.5) * p

    def crop(self, m):
        H, W = self.t.mask.shape
        return m[:H, self.pad:self.pad + W]

    def object_polys(self, asset_id, pose7, s):
        return [G.hull2d(V[:, [0, 2]]) for _, _, V in world_planes(asset_id, pose7, s)]

    def silhouette(self, objs, labels=False):
        """objs: [(asset_id, pose7, s)] -> mask (or label image) on the padded grid."""
        polys, lab = [], []
        for k, (a, p, s) in enumerate(objs):
            ps = self.object_polys(a, p, s)
            polys += ps
            lab += [k] * len(ps)
        return raster_polys(polys, self.origin, self.px, self.shape, labels=lab if labels else None)

    def metrics(self, S):
        T, K = self.T, self.K
        inter = float((S & T).sum())
        union = float((S | T).sum())
        n_s = float(S.sum())
        out = float((S & ~T).sum())
        return dict(iou=inter / max(union, 1), coverage=inter / max(self.area_T, 1),
                    outside_frac=out / max(n_s, 1), outside_rel=out / max(self.area_T, 1),
                    keep_out_violation=float((S & K).sum()) / max(float(K.sum()), 1),
                    keep_out_rel=float((S & K).sum()) / max(self.area_T, 1))


def above_prefix(U):
    """P[iz, ix] = number of True pixels of U in rows >= iz and columns < ix; shape (H+1, W+1)."""
    A = np.cumsum(U[::-1].astype(np.int32), 0)[::-1]           # rows >= iz
    A = np.vstack([A, np.zeros((1, U.shape[1]), np.int32)])
    return np.hstack([np.zeros((A.shape[0], 1), np.int32), np.cumsum(A, 1)])


def blocked_area(grid, S, objs, k, view_top_flat, view_width):
    """Unfilled target pixels directly above object k (its x-range, above its top), times (1 - q)."""
    q = min(1.0, 2.0 * view_top_flat / max(view_width, 1e-6))
    if q >= 1.0:
        return 0.0
    a, p, s = objs[k]
    V = np.concatenate([V for _, _, V in world_planes(a, p, s)])
    U = grid.T & ~S
    ix0 = int(np.clip((V[:, 0].min() - grid.origin[0]) / grid.px, 0, grid.shape[1]))
    ix1 = int(np.clip((V[:, 0].max() - grid.origin[0]) / grid.px + 1, 0, grid.shape[1]))
    iz = int(np.clip((V[:, 2].max() - grid.origin[1]) / grid.px, 0, grid.shape[0]))
    return (1 - q) * float(U[iz:, ix0:ix1].sum())


def geo_score(m, cfg):
    return cfg.w_in * m['coverage'] - cfg.w_out * m['outside_rel'] - cfg.w_keep * m['keep_out_rel']


def tilt_term(min_tilt, cfg):
    return cfg.w_tilt * float(np.clip(min_tilt / cfg.tilt_cap, 0, 1))


@dataclass
class Run:
    x0: float
    x1: float
    z: float           # lowest unfilled target z in the run (median over columns)
    thick: float       # median contiguous material thickness above z
    supported: float   # fraction of columns whose unfilled material starts right on the structure / floor


def frontier(grid: Grid, S, tol_px=2):
    return frontier_T(grid, grid.T, S, tol_px)


def frontier_T(grid: Grid, T, S, tol_px=2):
    """Runs of columns with unfilled target material above the current structure (see module doc)."""
    H, W = T.shape
    rows = np.arange(H)[:, None]
    filled_top = np.where(S.any(0), H - np.argmax(S[::-1], 0), 0)       # first row above the structure
    unf = T & ~S & (rows >= filled_top[None])
    has = unf.any(0)
    zrow = np.where(has, np.argmax(unf, 0), -1)
    thick = np.zeros(W, int)
    for ix in np.nonzero(has)[0]:
        col = unf[zrow[ix]:, ix]
        thick[ix] = int(np.argmin(col)) if not col.all() else len(col)
    sup = has & (zrow - filled_top <= tol_px)
    runs = []
    ix = 0
    while ix < W:
        if not has[ix]:
            ix += 1
            continue
        j = ix
        while j + 1 < W and has[j + 1] and abs(zrow[j + 1] - zrow[ix]) <= max(tol_px, 0.03 * H):
            j += 1
        cols = np.arange(ix, j + 1)
        runs.append(Run(x0=float(grid.origin[0] + ix * grid.px), x1=float(grid.origin[0] + (j + 1) * grid.px),
                        z=float(grid.origin[1] + np.median(zrow[cols]) * grid.px),
                        thick=float(np.median(thick[cols]) * grid.px), supported=float(sup[cols].mean())))
        ix = j + 1
    return runs


@dataclass
class Span:
    """Columns of the target whose material starts above the floor (over a hollow), next to columns that
    start on the floor (supports). The material over the gap must be bridged (or cantilevered when only one
    side is supported); supports must stop level at the span's underside zb until the bridge is placed."""
    ia: int                     # gap columns [ia, ib) on the padded grid
    ib: int
    izb: int                    # row of the underside
    sup: list                   # [(ja, jb)] support column ranges
    x0: float
    x1: float
    zb: float
    two_sided: bool


def find_spans(grid, max_sup_frac=0.6, min_width_frac=0.06, cant_sup_frac=1.5):
    T = grid.T
    H, W = T.shape
    has = T.any(0)
    zlow = np.where(has, np.argmax(T, 0), -1)
    br = has & (zlow > max(3, int(0.04 * H)))
    tol = max(3, int(0.05 * H))
    cols = np.nonzero(has)[0]
    min_w = max(4, int(min_width_frac * (cols.max() - cols.min() + 1))) if len(cols) else 4
    spans = []

    def make_span(ia, ib):
        return _find_spans_make(grid, has, zlow, tol, max_sup_frac, cant_sup_frac, ia, ib)

    def split(ia, ib):                               # pieces whose underside stays within tol of their first column
        k = ia
        while k < ib:
            j = k
            while j + 1 < ib and abs(zlow[j + 1] - zlow[k]) <= tol:
                j += 1
            if j + 1 - k >= min_w:
                sp = make_span(k, j + 1)
                if sp is not None:
                    spans.append(sp)
            k = j + 1

    ix = 0
    while ix < W:
        if not br[ix]:
            ix += 1
            continue
        j = ix                                       # chain columns whose underside changes gradually (curved arch)
        while j + 1 < W and br[j + 1] and abs(zlow[j + 1] - zlow[j]) <= tol:
            j += 1
        ia, ib = ix, j + 1
        ix = ib
        if ib - ia < min_w:
            continue
        if zlow[ia:ib].max() - zlow[ia:ib].min() <= tol:
            sp = make_span(ia, ib)
            if sp is not None:
                spans.append(sp)
            continue
        sp = make_span(ia, ib)                        # a curved underside counts as one span only if bridged
        if sp is not None and sp.two_sided:
            # a flat bridge has to clear the crown: supports may rise to the highest underside, not the lowest
            sp.izb = int(zlow[ia:ib].max())
            sp.zb = float(grid.origin[1] + sp.izb * grid.px)
            spans.append(sp)
        else:
            split(ia, ib)
    return spans


def _find_spans_make(grid, has, zlow, tol, max_sup_frac, cant_sup_frac, ia, ib):
    """Span over gap columns [ia, ib) with its support column ranges, or None when nothing supports it."""
    W = len(has)
    izb = int(zlow[ia:ib].min())
    lower = has & (zlow <= izb - tol)                # columns whose material starts clearly lower
    wmax = max(2, int(max_sup_frac * (ib - ia)))
    sup = []
    k = ia - 1
    while k >= 0 and lower[k] and ia - k <= wmax:
        k -= 1
    if k + 1 < ia:
        sup.append((k + 1, ia))
    k = ib
    while k < W and lower[k] and k - ib < wmax:
        k += 1
    if k > ib:
        sup.append((ib, k))
    if len(sup) == 1:                                # cantilever: reserve room for the counterweight too
        wc = max(2, int(cant_sup_frac * (ib - ia)))
        if sup[0][1] == ia:
            k = ia - 1
            while k >= 0 and lower[k] and ia - k <= wc:
                k -= 1
            sup = [(k + 1, ia)]
        else:
            k = ib
            while k < W and lower[k] and k - ib < wc:
                k += 1
            sup = [(ib, k)]
    if not sup:
        return None
    return Span(ia=ia, ib=ib, izb=izb, sup=sup, x0=float(grid.origin[0] + ia * grid.px),
                x1=float(grid.origin[0] + ib * grid.px), zb=float(grid.origin[1] + izb * grid.px),
                two_sided=len(sup) == 2)


def span_band(grid, spans, S):
    """Active spans (bottom layer of the gap material < 60% filled, i.e. not bridged yet) and the mask of target pixels in their support columns at or
    above the underside: material there is forbidden for objects that do not span the gap."""
    band = np.zeros(grid.shape, bool)
    act = []
    for sp in spans:
        gap = grid.T[sp.izb:, sp.ia:sp.ib]
        n = max(3, int(0.1 * gap.any(1).sum()))         # the bottom layer of the gap material
        low = gap[:n]
        if gap.sum() == 0 or low.sum() == 0 or (low & S[sp.izb:sp.izb + n, sp.ia:sp.ib]).sum() / low.sum() >= 0.6:
            continue
        act.append(sp)
        for ja, jb in sp.sup:
            band[max(sp.izb - 1, 0):, ja:jb] |= grid.T[max(sp.izb - 1, 0):, ja:jb]
        band[_span_rows(sp, grid)[1]:, sp.ia:sp.ib] |= grid.T[_span_rows(sp, grid)[1]:, sp.ia:sp.ib]
    return act, band


def _span_rows(sp, grid):
    tol = max(3, int(0.04 * grid.shape[0]))
    return max(sp.izb - 2, 0), sp.izb + tol


def span_need(sp):
    return 0.85 if sp.two_sided else 0.7


def spans_covered_samples(spans, grid, ix, iz, half_cols):
    """(n,) bool per combo: the object's silhouette samples (ix, iz grid indices, shape (n, m), already offset
    by +1 for the padded value map; half_cols (n,) = half the sample spacing in columns) form the bottom layer
    of some active span: within a few pixels of the span's underside they cover >= 85 % (two-sided) or 70 %
    (cantilever) of the gap's width (sample x-interval, so coarse samples are not undercounted)."""
    n = ix.shape[0]
    out = np.zeros(n, bool)
    cx, cz = ix - 1, iz - 1
    for sp in spans:
        r0, r1 = _span_rows(sp, grid)
        m = (cz >= r0) & (cz < r1) & (cx >= sp.ia - 1) & (cx <= sp.ib)
        if not m.any():
            continue
        lo = np.where(m, cx, np.inf).min(1) - half_cols
        hi = np.where(m, cx, -np.inf).max(1) + 1 + half_cols
        cov = np.clip(np.minimum(hi, sp.ib) - np.maximum(lo, sp.ia), 0, None)
        out |= cov >= span_need(sp) * (sp.ib - sp.ia)
    return out


def spans_covered_mask(spans, grid, obj_mask):
    """Same test for one object's exact silhouette mask on the padded grid."""
    for sp in spans:
        r0, r1 = _span_rows(sp, grid)
        if obj_mask[r0:r1, sp.ia:sp.ib].any(0).sum() >= span_need(sp) * (sp.ib - sp.ia):
            return True
    return False


# ------------------------------------------------------------------------------------------------
# world height map (top of the structure) and drops

class HeightMap:
    def __init__(self, x0, x1, y0, y1, cell):
        self.cell = cell
        self.o = np.array([x0, y0])
        self.nx = int(math.ceil((x1 - x0) / cell))
        self.ny = int(math.ceil((y1 - y0) / cell))
        self.top = np.zeros((self.nx, self.ny), np.float32)      # floor = 0

    def copy(self):
        h = HeightMap.__new__(HeightMap)
        h.cell, h.o, h.nx, h.ny, h.top = self.cell, self.o, self.nx, self.ny, self.top.copy()
        return h

    def _cells(self, lo, hi):
        i0 = max(int((lo[0] - self.o[0]) / self.cell), 0)
        i1 = min(int((hi[0] - self.o[0]) / self.cell) + 1, self.nx)
        j0 = max(int((lo[1] - self.o[1]) / self.cell), 0)
        j1 = min(int((hi[1] - self.o[1]) / self.cell) + 1, self.ny)
        if i1 <= i0 or j1 <= j0:
            return None
        I, J = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing='ij')
        I, J = I.ravel(), J.ravel()
        return I, J, self.o[0] + (I + 0.5) * self.cell, self.o[1] + (J + 0.5) * self.cell

    def _vcells(self, V):
        I = ((V[:, 0] - self.o[0]) / self.cell).astype(int)
        J = ((V[:, 1] - self.o[1]) / self.cell).astype(int)
        ok = (I >= 0) & (I < self.nx) & (J >= 0) & (J < self.ny)
        return I[ok], J[ok], V[ok, 2]

    def add_object(self, asset_id, pose7, s):
        for A, b, V in world_planes(asset_id, pose7, s):
            c = self._cells(V.min(0), V.max(0))
            if c is not None:
                I, J, X, Y = c
                _, zhi, ok = zrange(A, b, X, Y)
                np.maximum.at(self.top, (I[ok], J[ok]), zhi[ok].astype(np.float32))
            I, J, z = self._vcells(V)
            np.maximum.at(self.top, (I, J), z.astype(np.float32))

    def lookup(self, x, y):
        I = np.clip(((x - self.o[0]) / self.cell).astype(np.int64), 0, self.nx - 1)
        J = np.clip(((y - self.o[1]) / self.cell).astype(np.int64), 0, self.ny - 1)
        inside = (x >= self.o[0]) & (y >= self.o[1]) & (x < self.o[0] + self.nx * self.cell) & \
                 (y < self.o[1] + self.ny * self.cell)
        return np.where(inside, self.top[I, J], 0.0)

    def exact_drop(self, asset_id, quat, s, X, Y=0.0):
        """Height of the canonical origin at which the object (at x=X, y=Y, orientation quat, scale s) first
        touches the structure or floor when lowered from above (column-exact at the map resolution)."""
        drop = -np.inf
        for A, b, V in world_planes(asset_id, np.r_[X, Y, 0.0, quat], s):
            drop = max(drop, float(-V[:, 2].min()))           # floor
            c = self._cells(V.min(0), V.max(0))
            if c is not None:
                I, J, Xc, Yc = c
                zlo, _, ok = zrange(A, b, Xc, Yc)
                if ok.any():
                    drop = max(drop, float((self.top[I[ok], J[ok]] - zlo[ok]).max()))
            I, J, z = self._vcells(V)
            if len(z):
                drop = max(drop, float((self.top[I, J] - z).max()))
        return drop


# ------------------------------------------------------------------------------------------------
# proposals

@dataclass
class Proposal:
    view: View
    s: float
    X: float
    drop: float                 # z of the canonical origin when resting
    pre: float                  # pre-score
    kind: str = 'grid'
    Y: float = 0.0

    def pose(self, gap):
        return np.r_[self.X, self.Y, self.drop + gap, self.view.quat]


def _eval_view(view, S, X, ctx, kinds, Y=None):
    """Vectorised pre-score of (scale, X[, Y]) combos for one view."""
    S = np.asarray(S, float)
    X = np.asarray(X, float)
    Y = np.zeros_like(X) if Y is None else np.asarray(Y, float)
    hm = ctx['hm']
    b = view.bot
    bx = X[:, None] + S[:, None] * b[None, :, 0]
    by = Y[:, None] + S[:, None] * b[None, :, 1]
    bz = S[:, None] * b[None, :, 2]
    need = hm.lookup(bx, by) - bz
    drop = need.max(1)
    tol = np.maximum(0.006, 0.01 * S * view.tall)
    contact = need >= (drop - tol)[:, None]
    cxmin = np.where(contact, bx, np.inf).min(1)
    cxmax = np.where(contact, bx, -np.inf).max(1)
    cymin = np.where(contact, by, np.inf).min(1)
    cymax = np.where(contact, by, -np.inf).max(1)
    comx = X + S * view.com[0]
    comy = Y + S * view.com[1]
    mx = 0.08 * (cxmax - cxmin)
    my = 0.08 * (cymax - cymin)
    sup = (comx > cxmin + mx) & (comx < cxmax - mx) & (comy > cymin + my) & (comy < cymax - my)
    top = drop + S * view.hi[2]
    if ctx['mode'] == 'height':
        gain = top - ctx['H']
        pre = gain + 0.5 * S * view.top_flat
        pre = np.where(gain > 0.01, pre, -np.inf)
    else:
        g = ctx['grid']
        sx = X[:, None] + S[:, None] * view.sil[None, :, 0]
        sz = drop[:, None] + S[:, None] * view.sil[None, :, 1]
        ix = np.floor((sx - g.origin[0]) / g.px).astype(np.int64) + 1
        iz = np.floor((sz - g.origin[1]) / g.px).astype(np.int64) + 1
        Vm = ctx['value']
        ix = np.clip(ix, 0, Vm.shape[1] - 1)
        iz = np.clip(iz, 0, Vm.shape[0] - 1)
        norm = view.sil_a * S * S / max(g.area_T * g.px * g.px, 1e-12)
        pre = Vm[iz, ix].sum(1) * norm
        if ctx['keep_budget'] is not None:
            keep_px = ctx['keep_map'][iz, ix].sum(1) * view.sil_a * S * S / (g.px * g.px)
            pre = np.where(keep_px > ctx['keep_budget'], -np.inf, pre)
        if ctx['spans']:
            span_ok = spans_covered_samples(ctx['spans'], g, ix, iz, 0.5 * np.sqrt(view.sil_a) * S / g.px)
            pre_ns = ctx['value_ns'][iz, ix].sum(1) * norm
            pre = np.where(span_ok, pre, pre_ns)
        if view.margin < 12:
            pre = np.where(pre > 0, pre * (0.6 + 0.4 * view.margin / 12.0), pre)
        q = min(1.0, 2.0 * view.top_flat / max(view.width, 1e-6))
        if q < 1.0 and ctx['cfg'].w_block > 0:
            P = ctx['above_prefix']                      # (H+1, W+1): unfilled target above row iz, cols < ix
            it = np.clip(np.floor((top - g.origin[1]) / g.px).astype(np.int64), 0, P.shape[0] - 1)
            i0 = np.clip(np.floor((X + S * view.lo[0] - g.origin[0]) / g.px).astype(np.int64), 0, P.shape[1] - 1)
            i1 = np.clip(np.floor((X + S * view.hi[0] - g.origin[0]) / g.px).astype(np.int64) + 1, 0, P.shape[1] - 1)
            blocked = P[it, i1] - P[it, i0]
            pre = pre - ctx['cfg'].w_block * (1 - q) * blocked / max(g.area_T, 1)
    pre = np.where(sup, pre, -np.inf)
    return [Proposal(view, float(s), float(x), float(d), float(p), k, float(y))
            for s, x, d, p, k, y in zip(S, X, drop, pre, kinds, Y) if np.isfinite(p)]


def _combos_target(view, ctx, scales):
    g = ctx['grid']
    t = g.t
    x0, x1, _, _ = t.bbox('all')
    cfg = ctx['cfg']
    w, h = max(view.width, 1e-4), max(view.tall, 1e-4)
    off = 0.5 * (view.lo[0] + view.hi[0])
    S, X, K = [], [], []
    xg = np.linspace(x0, x1, cfg.n_x)
    for s in scales:
        for xc in xg:
            S.append(s); X.append(xc - s * off); K.append('grid')
    for r in ctx['runs']:
        rw = r.x1 - r.x0
        for f in (1.0, 1.3, 1.7, 2.2):
            s = float(np.clip(f * rw / w, cfg.scale_min, cfg.scale_max))
            for xc, kind in ((0.5 * (r.x0 + r.x1), 'run_c'), (r.x0 + 0.5 * s * w, 'run_l'), (r.x1 - 0.5 * s * w, 'run_r')):
                S.append(s); X.append(xc - s * off); K.append(kind)
        if r.thick > 0:
            s = float(np.clip(r.thick / h, cfg.scale_min, cfg.scale_max))
            for xc in (0.5 * (r.x0 + r.x1), r.x0 + 0.5 * s * w, r.x1 - 0.5 * s * w):
                S.append(s); X.append(xc - s * off); K.append('run_h')
    for seg in ctx['segs']:
        a = view.axis
        d_obj = a[1] - a[0]
        L_obj = float(np.linalg.norm(d_obj))
        if L_obj < 1e-4:
            continue
        d_seg = np.asarray(seg['p1']) - np.asarray(seg['p0'])
        L_seg = float(np.linalg.norm(d_seg))
        cosang = abs(float(d_obj @ d_seg)) / (L_obj * L_seg + 1e-12)
        if cosang < math.cos(math.radians(22)):
            continue
        s = float(np.clip(L_seg / L_obj, cfg.scale_min, cfg.scale_max))
        mid_obj = 0.5 * (a[0] + a[1])
        mid_seg = 0.5 * (np.asarray(seg['p0']) + np.asarray(seg['p1']))
        for dx in (0.0, -0.05 * L_seg, 0.05 * L_seg):
            S.append(s); X.append(mid_seg[0] + dx - s * mid_obj[0]); K.append('seg')
    return S, X, K


def _combos_height(view, ctx, scales):
    xc = ctx['axis_x']
    off = 0.5 * (view.lo[0] + view.hi[0])
    S, X, K = [], [], []
    for s in scales:
        for dx in (0.0, -0.03, 0.03):
            S.append(s); X.append(xc + dx * s * view.width - s * off); K.append('axis')
    return S, X, K


def propose(state, views_by_asset, assets, ctx, cfg, rng):
    scales = np.exp(np.linspace(np.log(cfg.scale_min), np.log(cfg.scale_max), cfg.n_scales))
    props = []
    for aid in assets:
        for v in views_by_asset.get(aid, []):
            if ctx['mode'] == 'height':
                if v.margin < 6.0:
                    continue
                S, X, K = _combos_height(v, ctx, scales)
            else:
                S, X, K = _combos_target(v, ctx, scales)
            if S:
                props += _eval_view(v, S, X, ctx, K)
                ys = ctx.get('y_half', 0.0)
                if cfg.y_layers and ys > 0 and ctx['mode'] != 'height':
                    S_, X_ = np.asarray(S), np.asarray(X)
                    hd = 0.5 * (v.hi[1] - v.lo[1]) * S_
                    cy = 0.5 * (v.hi[1] + v.lo[1]) * S_
                    for sgn in (-1.0, 1.0):
                        Y_ = sgn * (ys + hd + 0.02) - cy
                        props += _eval_view(v, S_, X_, ctx, [k + ('_front' if sgn < 0 else '_back') for k in K], Y_)
    props.sort(key=lambda p: -p.pre)
    return props


def pick_diverse(props, k, per_asset=2, min_pre=-np.inf):
    out, cnt = [], {}
    for p in props:
        if len(out) >= k or p.pre <= min_pre:
            break
        a = p.view.asset_id
        if cnt.get(a, 0) >= per_asset:
            continue
        dup = False
        for q in out:
            if q.view.key == p.view.key and abs(q.s - p.s) < 0.12 * p.s and \
                    abs(q.X - p.X) < 0.08 * max(p.s * p.view.width, 1e-3):
                dup = True
                break
        if dup:
            continue
        out.append(p)
        cnt[a] = cnt.get(a, 0) + 1
    return out


# ------------------------------------------------------------------------------------------------
# physics workers

def _placements(objs):
    return [sim.Placement(a, np.asarray(p, float)[:3], np.asarray(p, float)[3:], float(s)) for a, p, s in objs]


def _corner_disp(scene, p0, p1):
    c0 = scene._world_corners(p0)
    c1 = scene._world_corners(p1)
    return np.array([np.linalg.norm(a - b, axis=1).max() for a, b in zip(c1, c0)])


def settle_quasi(scene, max_time, quiet_window=0.3, quiet_tol=0.002, min_time=0.0):
    """settle(); if it did not report rest, simulate quiet_window more and call it 'quasi-rested' when no
    bbox corner moved more than quiet_tol (stiff stacks keep a decaying rocking vibration whose speed
    bound stays above the rest threshold while the poses no longer change)."""
    res = scene.settle(max_time=max_time, min_time=min_time)
    if res.blew_up:
        return res, False, 'blew up: ' + res.reason
    if res.rested:
        return res, True, ''
    p1 = scene.poses()
    scene.step(int(round(quiet_window / scene.timestep)))
    p2 = scene.poses()
    if not np.isfinite(p2).all():
        return res, False, 'nan'
    cd = _corner_disp(scene, p1, p2)
    if cd.max() <= quiet_tol:
        return res, True, 'quasi'
    return res, False, f'still moving ({cd.max() * 1000:.1f} mm in {quiet_window}s)'


def _settle_task(task):
    """Phase A: add the candidate to the saved structure, settle, check. Returns a plain dict."""
    t0 = time.perf_counter()
    try:
        cfg = task['cfg']
        objs = task['base'] + [task['cand']]
        scene = sim.Scene(_placements(objs), friction=cfg['friction'])
        p0 = scene.poses()
        res, rested, why = settle_quasi(scene, cfg['settle_time'])
        p1 = scene.poses()
        out = dict(ok=False, reason=why, poses=p1, sim_time=res.sim_time, rested=rested, quasi=why == 'quasi')
        if not rested:
            return {**out, 'wall': time.perf_counter() - t0}
        cd = _corner_disp(scene, p0, p1)
        n = len(objs) - 1
        tol_old = np.maximum(cfg['move_tol'], cfg['move_tol_rel'] * scene.sizes[:n])
        tol_new = max(cfg['pose_tol'], cfg['pose_tol_rel'] * scene.sizes[n])
        rot = np.degrees(sim._qangle(p0[n, 3:], p1[n, 3:]))
        out.update(disp_old=float(cd[:n].max()) if n else 0.0, disp_new=float(cd[n]), rot_new=float(rot))
        if n and (cd[:n] > tol_old).any():
            out['reason'] = f'placed object {int(np.argmax(cd[:n] / tol_old))} moved {cd[:n].max() * 100:.1f} cm'
        elif cd[n] > tol_new or rot > cfg['rot_tol_deg']:
            out['reason'] = f'new object off target ({cd[n] * 100:.1f} cm, {rot:.0f} deg)'
        else:
            out['ok'] = True
            out['reason'] = ''
            out['support'] = scene.support_graph()[n].tolist()
        return {**out, 'wall': time.perf_counter() - t0}
    except Exception as e:
        return dict(ok=False, reason=f'error {type(e).__name__}: {e}', tb=traceback.format_exc(),
                    wall=time.perf_counter() - t0)


def _tilt_task(task):
    """Phase B: critical tilt per direction of a settled structure (from a zero-velocity reset)."""
    t0 = time.perf_counter()
    try:
        cfg = task['cfg']
        scene = sim.Scene(_placements(task['objs']), friction=cfg['friction'])
        scene.step(int(round(0.1 / scene.timestep)))
        tr = scene.tilt_test(n_dirs=8, max_deg=45.0, iters=task.get('iters', cfg['tilt_iters']))
        return dict(ok=True, crit=tr.crit_deg.tolist(), mode=tr.mode.tolist(), first=tr.first_obj.tolist(),
                    wall=time.perf_counter() - t0, sim_time=tr.sim_time)
    except Exception as e:
        return dict(ok=False, crit=[0.0] * 8, reason=f'error {type(e).__name__}: {e}', wall=time.perf_counter() - t0)


def _pool_init():
    os.environ['OMP_NUM_THREADS'] = '1'
    try:
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass


# ------------------------------------------------------------------------------------------------
# state

@dataclass
class State:
    objs: list = field(default_factory=list)       # [(asset_id, pose7, s)] committed (settled) poses
    info: list = field(default_factory=list)       # per object: dict (view, intended pose, step record)
    J: float = 0.0
    geo: float = 0.0
    min_tilt: float = 45.0
    tilt: list = None
    metrics: dict = field(default_factory=dict)
    S: np.ndarray = None                           # silhouette on the padded grid (target mode)
    H: float = 0.0                                 # structure height
    hm: HeightMap = None

    def clone(self):
        return State(objs=list(self.objs), info=list(self.info), J=self.J, geo=self.geo, min_tilt=self.min_tilt,
                     tilt=self.tilt, metrics=dict(self.metrics), S=None if self.S is None else self.S.copy(),
                     H=self.H, hm=self.hm)


def structure_height(objs):
    return max([float(V[:, 2].max()) for a, p, s in objs for _, _, V in world_planes(a, p, s)], default=0.0)


class Planner:
    def __init__(self, cfg: Config, target: Target = None, pool_ids=None, name='build', log=print):
        self.cfg = cfg
        self.target = target
        self.name = name
        self.log = log
        self.rng = np.random.default_rng(cfg.seed)
        self.grid = Grid(target) if target is not None else None
        self.spans = find_spans(self.grid) if self.grid is not None else []
        for sp in self.spans:
            log(f'[planner] span x=[{sp.x0:.2f},{sp.x1:.2f}] underside z={sp.zb:.2f} '
                f'{"two-sided" if sp.two_sided else "cantilever"} supports={len(sp.sup)}')
        self.pool_ids = list(pool_ids)
        self.views = {}
        self.stats = dict(steps=[], n_prescored=0, n_physics=0, n_settle_ok=0, n_tilt=0, n_tilt_ok=0)
        self._pool = None

    # -- workers -----------------------------------------------------------------------------------
    def pool(self):
        if self._pool is None and self.cfg.workers > 1:
            import multiprocessing as mp
            self._pool = mp.get_context('fork').Pool(self.cfg.workers, initializer=_pool_init, maxtasksperchild=200)
        return self._pool

    def map(self, fn, tasks):
        if not tasks:
            return []
        p = self.pool()
        if p is None:
            return [fn(t) for t in tasks]
        return p.map(fn, tasks, chunksize=1)

    def close(self):
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def load_views(self):
        t0 = time.time()
        res = self.map(_views_task, self.pool_ids)
        errs = 0
        rs = np.random.default_rng(12345)
        for aid, vs, err in res:
            for v in vs:                      # cap the samples: pre-score cost is linear in them
                if len(v.sil) > self.cfg.max_sil:
                    k = rs.choice(len(v.sil), self.cfg.max_sil, replace=False)
                    v.sil_a *= len(v.sil) / self.cfg.max_sil
                    v.sil = v.sil[k]
                if len(v.bot) > self.cfg.max_bot:
                    low = np.argsort(v.bot[:, 2])[:self.cfg.max_bot // 3]
                    rest = rs.choice(len(v.bot), self.cfg.max_bot - len(low), replace=False)
                    v.bot = v.bot[np.unique(np.r_[low, rest])]
            if vs:
                self.views[aid] = vs
            if err:
                errs += 1
        self.pool_ids = [a for a in self.pool_ids if a in self.views]
        nv = sum(len(v) for v in self.views.values())
        self.log(f'[planner] views: {len(self.views)} assets, {nv} views ({errs} errors) in {time.time() - t0:.1f}s')

    # -- context -----------------------------------------------------------------------------------
    def make_hm(self):
        if self.target is not None:
            x0, x1, _, z1 = self.target.bbox('all')
            m = max(1.5, 0.6 * (x1 - x0))
            cell = float(np.clip(self.target.pixel_size / 2, 0.005, 0.02))
            return HeightMap(x0 - m, x1 + m, -2.5, 2.5, cell)
        return HeightMap(-4.0, 4.0, -4.0, 4.0, 0.01)

    def context(self, st: State):
        cfg = self.cfg
        ctx = dict(cfg=cfg, hm=st.hm, mode=cfg.objective, H=st.H)
        if cfg.y_layers and st.objs:
            # depth of the in-plane core only, so front/back objects form one layer each side of it instead of
            # a row receding ever further from the view plane
            core = [o for o, inf in zip(st.objs, st.info + [{}] * len(st.objs))
                    if not str(inf.get('kind', '')).endswith(('_front', '_back'))] or st.objs
            ys = [float(np.abs(V[:, 1]).max()) for a, p, s_ in core for _, _, V in world_planes(a, p, s_)]
            ctx['y_half'] = max(ys)
        if cfg.objective == 'height':
            if st.objs:
                top = max(range(len(st.objs)), key=lambda i: st.objs[i][1][2])
                ctx['axis_x'] = float(st.objs[top][1][0])
            else:
                ctx['axis_x'] = 0.0
            return ctx
        g = self.grid
        S = st.S if st.S is not None else np.zeros(g.shape, bool)
        val = np.where(g.T & ~S, cfg.w_in, 0.0) - np.where(~g.T & ~S & ~g.K, cfg.w_out, 0.0) \
            - np.where(g.K & ~S, cfg.w_keep, 0.0)
        act, band = span_band(g, self.spans, S)
        val_ns = np.where(band & ~S, -cfg.w_out - cfg.w_band, val)
        val = np.pad(val, 1, constant_values=-cfg.w_out)
        val_ns = np.pad(val_ns, 1, constant_values=-cfg.w_out)
        val[0, :] = -cfg.w_keep                      # below the floor: never
        val_ns[0, :] = -cfg.w_keep
        nK = float(g.K.sum())
        if nK > 0:
            ctx['keep_map'] = np.pad((g.K & ~S).astype(np.float32), 1)
            ctx['keep_budget'] = max(0.0, cfg.max_keep * nK - float((g.K & S).sum()))
        else:
            ctx['keep_map'], ctx['keep_budget'] = None, None
        Tf = g.T & ~band                             # frontier/fits without the bridge bands
        ctx.update(grid=g, value=val, value_ns=val_ns, spans=act, band=band,
                   runs=frontier_T(g, Tf, S) + [Run(sp.x0, sp.x1, sp.zb, float(g.T[sp.izb:, sp.ia:sp.ib].any(1).sum() * g.px), 0.0)
                                                 for sp in act],
                   above_prefix=above_prefix(Tf & ~S))
        segs = []
        for sg in self.target.segments or []:
            from .targets import segment_mask
            m = segment_mask(g.origin, g.shape, g.px, sg['p0'], sg['p1'], sg['thickness'])
            if m.any() and (m & S).sum() / m.sum() < 0.6:
                segs.append(sg)
        ctx['segs'] = segs
        return ctx

    # -- scoring -------------------------------------------------------------------------------------
    def score_objs(self, objs, S_prev=None, new_only=None):
        """(metrics, S) for objects; with S_prev and new_only (index) the old silhouette is reused."""
        g = self.grid
        if S_prev is not None and new_only is not None:
            a, p, s = objs[new_only]
            S = S_prev | g.silhouette([(a, p, s)])
        else:
            S = g.silhouette(objs)
        return g.metrics(S), S

    # -- one step ------------------------------------------------------------------------------------
    def step(self, beam, step_idx):
        cfg = self.cfg
        t0 = time.time()
        rec = dict(step=step_idx, n_prescored=0, n_physics=0, n_settle_ok=0, n_tilt=0, n_tilt_ok=0)
        cands = []                                   # (rank, new State)
        reasons = {}
        for bi, st in enumerate(beam):
            ctx = self.context(st)
            n_sub = min(cfg.assets_per_step, len(self.pool_ids))
            sub = list(self.rng.choice(self.pool_ids, n_sub, replace=False))
            used = list(dict.fromkeys(o[0] for o in st.objs))      # reuse assets that already worked
            sub = list(dict.fromkeys(used[-8:] + sub))
            tp = time.time()
            props = propose(st, self.views, sub, ctx, cfg, self.rng)
            rec['n_prescored'] += len(props)
            rec['t_propose'] = time.time() - tp
            min_pre = 0.002 if cfg.objective == 'target' else 0.0
            per_asset = max(2, int(math.ceil(cfg.k / max(len(sub), 1))))     # small pools: more variants each
            picks = pick_diverse(props, cfg.k, per_asset=per_asset, min_pre=min_pre)
            if not picks:
                continue
            # exact drop on the height map
            for p in picks:
                d = st.hm.exact_drop(p.view.asset_id, p.view.quat, p.s, p.X, p.Y)
                if np.isfinite(d):
                    p.drop = max(p.drop, d)
            base = [(a, np.asarray(p, float), s) for a, p, s in st.objs]
            cdict = asdict_cfg(cfg)
            tasks = [dict(base=base, cand=(p.view.asset_id, p.pose(cfg.gap + 0.002 * p.s), p.s), cfg=cdict)
                     for p in picks]
            ts = time.time()
            res = self.map(_settle_task, tasks)
            rec['t_settle'] = time.time() - ts
            rec['n_physics'] += len(tasks)
            ok = []
            for p, r in zip(picks, res):
                if r.get('tb'):
                    self.log(r['tb'])
                if not r['ok']:
                    key = r['reason'].split(' (')[0].split(' moved')[0]
                    reasons[key] = reasons.get(key, 0) + 1
                    continue
                objs = base + [(p.view.asset_id, r['poses'][-1], p.s)]
                objs = [(a, r['poses'][i], s) for i, (a, _, s) in enumerate(objs)]
                if cfg.objective == 'height':
                    H = structure_height(objs)
                    ok.append((H, p, r, objs, None, None))
                else:
                    m, S = self.score_objs(objs, st.S, len(objs) - 1)
                    if m['keep_out_violation'] > cfg.max_keep:
                        reasons['keep-out'] = reasons.get('keep-out', 0) + 1
                        continue
                    blk = blocked_area(self.grid, S, objs, len(objs) - 1, p.view.top_flat, p.view.width) \
                        / max(self.grid.area_T, 1)
                    m['blocked_rel'] = blk
                    pen = 0.0
                    if ctx['spans']:
                        if not spans_covered_mask(ctx['spans'], self.grid, self.grid.silhouette([objs[-1]])):
                            pen = float((S & ~st.S & ctx['band']).sum()) / max(self.grid.area_T, 1)
                    m['band_rel'] = pen
                    ok.append((geo_score(m, cfg) - cfg.w_block * blk - (cfg.w_in + cfg.w_out + cfg.w_band) * pen,
                               p, r, objs, m, S))
            rec['n_settle_ok'] += len(ok)
            if not ok:
                continue
            ok.sort(key=lambda t: -t[0])
            # only candidates that could still beat the current state are worth a tilt test
            if cfg.objective == 'target':
                ok = [t for t in ok if t[0] + cfg.w_tilt > st.J + 1e-4][:cfg.tilt_top]
            else:
                ok = [t for t in ok if t[0] > st.H + 0.005][:cfg.tilt_top]
            tt = time.time()
            tres = self.map(_tilt_task, [dict(objs=t[3], cfg=cdict) for t in ok])
            rec['t_tilt'] = time.time() - tt
            rec['n_tilt'] += len(ok)
            thr = cfg.height_min_tilt if cfg.objective == 'height' else cfg.min_tilt
            for (geo, p, r, objs, m, S), tr in zip(ok, tres):
                mt = float(min(tr['crit']))
                need = thr if cfg.objective == 'height' else thr + cfg.tilt_reserve * max(0.0, 1 - m['coverage'])
                if mt < need:
                    reasons['tilt below min'] = reasons.get('tilt below min', 0) + 1
                    continue
                rec['n_tilt_ok'] += 1
                ns = st.clone()
                ns.objs = objs
                ns.min_tilt = mt
                ns.tilt = tr['crit']
                info = dict(asset_id=p.view.asset_id, category=p.view.category, scale_mult=p.s,
                            pose_idx=p.view.pose_idx, yaw=p.view.yaw, intended=p.pose(cfg.gap).tolist(),
                            kind=p.kind, pre_score=p.pre, settle_wall=r['wall'], tilt_wall=tr['wall'],
                            disp_new=r.get('disp_new'), disp_old=r.get('disp_old'), support=r.get('support'),
                            quasi_rest=r.get('quasi', False), min_tilt=mt, step=step_idx)
                if cfg.objective == 'height':
                    ns.H = geo
                    w_top = min(1.5, p.s * p.view.top_flat)
                    ns.J = geo + cfg.height_flat_bonus * w_top + cfg.height_tilt_bonus * min(mt - thr, 15.0) / 15.0
                    info.update(height=geo, J=ns.J, top_plateau=w_top)
                else:
                    ns.geo = geo
                    ns.J = geo + tilt_term(mt, cfg)
                    ns.metrics = m
                    ns.S = S
                    ns.H = structure_height(objs)
                    info.update(J=ns.J, geo=geo, **{k: m[k] for k in ('iou', 'coverage', 'outside_frac', 'keep_out_violation')})
                ns.info = st.info + [info]
                cands.append((ns.J, ns))
        rec['t_total'] = time.time() - t0
        rec['reject_reasons'] = reasons
        for k in ('n_prescored', 'n_physics', 'n_settle_ok', 'n_tilt', 'n_tilt_ok'):
            self.stats[k] += rec[k]
        cands.sort(key=lambda c: -c[0])
        return [c[1] for c in cands], rec

    # -- search --------------------------------------------------------------------------------------
    def search(self):
        cfg = self.cfg
        root = State(hm=self.make_hm())
        if self.grid is not None:
            root.S = np.zeros(self.grid.shape, bool)
        beam = [root]
        best = root
        tallest = root
        stall = 0
        t0 = time.time()
        step = 0
        while True:
            if len(best.objs) >= cfg.max_objects:
                self.log('[planner] object budget reached')
                break
            if time.time() - t0 > cfg.time_budget:
                self.log('[planner] time budget reached')
                break
            new, rec = self.step(beam, step)
            improving = [s for s in new if s.J > best.J + 1e-4]
            rec['beam_J'] = [round(s.J, 4) for s in new[:cfg.beam]]
            if improving:
                # beam: the best B distinct new states (dedupe by asset sequence)
                seen, nb = set(), []
                for s in new:
                    key = tuple((a, round(float(p[0]), 2)) for a, p, _ in s.objs)
                    if key in seen:
                        continue
                    seen.add(key)
                    nb.append(s)
                    if len(nb) >= cfg.beam:
                        break
                for s in nb:
                    s.hm = s.hm.copy()
                    a, p, sc = s.objs[-1]
                    # objects may have shifted a little: rebuild the map from the committed poses
                    hm = self.make_hm()
                    for a2, p2, s2 in s.objs:
                        hm.add_object(a2, p2, s2)
                    s.hm = hm
                beam = nb
                best = nb[0] if nb[0].J > best.J else best
                for s_ in nb:
                    if s_.H > tallest.H:
                        tallest = s_
                stall = 0
                rec['accepted'] = True
            else:
                stall += 1
                rec['accepted'] = False
            rec['best_J'] = best.J
            rec['n_objs'] = len(best.objs)
            self.stats['steps'].append(rec)
            m = best.metrics
            self.log(f'[planner] step {step:2d} objs={len(best.objs):2d} J={best.J:.4f} '
                     + (f'iou={m.get("iou", 0):.3f} cov={m.get("coverage", 0):.3f} out={m.get("outside_frac", 0):.3f} '
                        f'keep={m.get("keep_out_violation", 0):.3f} ' if cfg.objective == 'target' else f'H={best.H:.2f}m ')
                     + f'tilt={best.min_tilt:.1f} | pre={rec["n_prescored"]} phys={rec["n_physics"]} '
                     f'ok={rec["n_settle_ok"]} tilt_ok={rec["n_tilt_ok"]} {rec["t_total"]:.1f}s '
                     f'{"" if rec["accepted"] else "(stall " + str(stall) + ")"} {rec["reject_reasons"]}')
            step += 1
            if stall >= cfg.patience:
                self.log('[planner] no improvement: stop')
                break
        self.stats['search_s'] = time.time() - t0
        if cfg.objective == 'height':
            self.log(f'[planner] tallest state: H={tallest.H:.2f}m n={len(tallest.objs)} (best J state H={best.H:.2f}m)')
            return tallest
        return best


def asdict_cfg(cfg):
    d = asdict(cfg)
    d['render_size'] = list(cfg.render_size)
    return d


# ------------------------------------------------------------------------------------------------
# final verification

def verify(objs, cfg, log=print):
    """Re-settle the structure from its saved poses for >= 5 simulated seconds; metrics come from here."""
    scene = sim.Scene(_placements(objs), friction=cfg.friction)
    p0 = scene.poses()
    res, rested, why = settle_quasi(scene, max(cfg.verify_time, 5.0), min_time=5.0)
    p1 = scene.poses()
    cd = _corner_disp(scene, p0, p1) if np.isfinite(p1).all() else np.full(len(objs), np.inf)
    tol = np.maximum(cfg.verify_tol, 0.02 * scene.sizes)
    ok = bool(rested and (cd <= tol).all() and res.sim_time >= 5.0 - 1e-6)
    out = dict(ok=ok, rested=bool(rested), quasi=why == 'quasi', reason=why, sim_time=float(res.sim_time),
               max_disp=float(cd.max()) if len(cd) else 0.0, poses=p1)
    if ok:
        scene2 = sim.Scene(_placements([(a, p1[i], s) for i, (a, _, s) in enumerate(objs)]), friction=cfg.friction)
        scene2.step(int(round(0.1 / scene2.timestep)))
        tr = scene2.tilt_test(n_dirs=8, max_deg=45.0, iters=5)
        out.update(tilt=tr.crit_deg.tolist(), tilt_mode=tr.mode.tolist(), tilt_first=tr.first_obj.tolist(),
                   support=scene2.support_graph().tolist())
    return out


def verify_with_rollback(objs, cfg, log=print, max_pop=4):
    """Verify; if the full structure fails, drop objects from the top of the build order until it passes.

    The search tilt test uses coarse bisection brackets (tilt_iters), so the finer final test can come out below
    the bar (min_tilt, or height_min_tilt in height mode). Then up to max_pop more objects are dropped from the top
    and the first prefix that meets the bar is kept; if none does, the full verified structure is kept as is
    (v['tilt_ok'] = False)."""
    bar = cfg.height_min_tilt if cfg.objective == 'height' else cfg.min_tilt
    for k in range(max_pop + 1):
        cur = objs[:len(objs) - k] if k else objs
        if not cur:
            break
        v = verify(cur, cfg)
        log(f'[verify] {len(cur)} objects: ok={v["ok"]} rested={v["rested"]} sim={v["sim_time"]:.1f}s '
            f'max_disp={v["max_disp"] * 100:.2f}cm {v["reason"]}' +
            (f' min_tilt={min(v["tilt"]):.2f}' if v['ok'] else ''))
        if v['ok']:
            v['tilt_ok'] = bool(min(v['tilt']) >= bar)
            v['objects_removed_for_tilt'] = 0
            if v['tilt_ok']:
                return cur, v, k
            for j in range(1, max_pop + 1):
                cur2 = cur[:len(cur) - j]
                if not cur2:
                    break
                v2 = verify(cur2, cfg)
                log(f'[verify] tilt {min(v["tilt"]):.2f} < {bar}: {len(cur2)} objects: ok={v2["ok"]}' +
                    (f' min_tilt={min(v2["tilt"]):.2f}' if v2['ok'] else ''))
                if v2['ok'] and min(v2['tilt']) >= bar:
                    v2['tilt_ok'] = True
                    v2['objects_removed_for_tilt'] = j
                    return cur2, v2, k
            return cur, v, k
    return [], dict(ok=False), max_pop + 1


# ------------------------------------------------------------------------------------------------
# outputs

def _camera_for(objs, azimuth, elevation, margin=1.15):
    pts = np.concatenate([V for a, p, s in objs for _, _, V in world_planes(a, p, s)])
    lo, hi = pts.min(0), pts.max(0)
    lo[2] = min(lo[2], 0.0)
    c = (lo + hi) / 2
    r = max(float(np.linalg.norm(hi - lo)) / 2, 0.05)
    return dict(lookat=c.tolist(), distance=margin * r / math.sin(math.radians(22.5)), azimuth=azimuth,
                elevation=elevation)


def _front_camera(objs, target=None, margin=1.08):
    """Orthographic camera looking along +y at the view plane (so the image shows the same projection as the
    silhouette), framing the structure (and target)."""
    pts = np.concatenate([V for a, p, s in objs for _, _, V in world_planes(a, p, s)])
    x0, x1, z1 = pts[:, 0].min(), pts[:, 0].max(), pts[:, 2].max()
    if target is not None:
        b = target.bbox('all')
        x0, x1, z1 = min(x0, b[0]), max(x1, b[1]), max(z1, b[3])
    c = np.array([(x0 + x1) / 2, 0.5 * (pts[:, 1].min() + pts[:, 1].max()), z1 / 2])
    half = max((x1 - x0) / 2 * 0.75, z1 / 2) * margin        # 4:3 frame, 45 deg vertical fov
    # orthographic: the camera only has to sit in front of the nearest object (a larger distance zooms out)
    return dict(lookat=c.tolist(), distance=max(half / math.tan(math.radians(22.5)), 0.5 * float(np.ptp(pts[:, 1])) + 0.3),
                azimuth=90.0, elevation=-0.5, ortho=True)


def _mjv_camera(cam):
    """dict camera -> mujoco.MjvCamera when it asks for an orthographic view (free camera: the visible height
    is 2 * distance * tan(fovy / 2), as for the perspective framing at the look-at point)."""
    if not isinstance(cam, dict) or not cam.get('ortho'):
        return cam
    import mujoco
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = cam['lookat']
    c.distance = cam['distance']
    c.azimuth = cam['azimuth']
    c.elevation = cam['elevation']
    c.orthographic = 1
    return c


def render_outputs(out_dir, objs, info, target, grid, metrics, tilt, cfg, log=print):
    out_dir = Path(out_dir)
    scene = sim.Scene(_placements(objs), friction=cfg.friction)
    W, H = cfg.render_size
    scene.render(out_dir / 'final.png', width=W, height=H, camera=_camera_for(objs, 60.0, -20.0))
    front_cam = _mjv_camera(_front_camera(objs, target))
    scene.render(out_dir / 'front.png', width=W, height=H, camera=front_cam)
    scene.close()
    if grid is not None:
        save_silhouette_png(out_dir / 'silhouette.png', objs, target, grid, metrics)
    save_tilt_png(out_dir / 'tilt.png', tilt, cfg)
    if cfg.gif:
        try:
            save_build_gif(out_dir / 'build.gif', objs, info, front_cam, cfg)
        except Exception as e:
            log(f'[render] gif failed: {e}')


def save_silhouette_png(path, objs, target, grid, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    lab = grid.silhouette(objs, labels=True)
    pts = np.concatenate([V for a, p, s in objs for _, _, V in world_planes(a, p, s)])
    b = target.bbox('all')
    x0 = min(b[0], pts[:, 0].min()) - 0.1 * target.width
    x1 = max(b[1], pts[:, 0].max()) + 0.1 * target.width
    z1 = max(b[3], pts[:, 2].max()) * 1.08
    aspect = max(z1, 0.1) / max(x1 - x0, 0.1)
    fig, axs = plt.subplots(1, 2, figsize=(13 if aspect < 1.5 else 9, min(10.0, 6.5 * aspect + 1.2) if aspect < 1.5
                                           else 10.0))
    ext = (grid.origin[0], grid.origin[0] + grid.shape[1] * grid.px, grid.origin[1], grid.origin[1] + grid.shape[0] * grid.px)
    for k, ax in enumerate(axs):
        rgb = np.ones(grid.shape + (3,))
        if k == 0:
            rgb[grid.T] = (0.82, 0.82, 0.84)
            rgb[grid.K] = (1.0, 0.88, 0.88)
            for i in range(len(objs)):
                rgb[lab == i] = 0.35 * rgb[lab == i] + 0.65 * sim.object_color(i)[:3]
            title = 'structure silhouette (colour per object)\nover target (grey), keep-out (pink)'
        else:
            S = lab >= 0
            rgb[grid.T & S] = (0.30, 0.65, 0.35)
            rgb[grid.T & ~S] = (0.85, 0.85, 0.88)
            rgb[~grid.T & S & ~grid.K] = (0.25, 0.45, 0.90)
            rgb[grid.K & S] = (0.90, 0.15, 0.15)
            rgb[grid.K & ~S] = (1.0, 0.90, 0.90)
            title = 'green: matched, grey: missing,\nblue: outside, red: in keep-out'
        ax.imshow(rgb, origin='lower', extent=ext, interpolation='nearest')
        ax.contour(grid.xs, grid.zs, grid.T.astype(float), levels=[0.5], colors='r', linewidths=1.6)
        if grid.K.any():
            ax.contour(grid.xs, grid.zs, grid.K.astype(float), levels=[0.5], colors='m', linewidths=1.0,
                       linestyles='dashed')
        ax.axhline(0, color='k', lw=1.5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(-0.02 * z1, z1)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=9)
    fig.suptitle(f'{target.name}: IoU {metrics["iou"]:.3f}, coverage {metrics["coverage"]:.3f}, '
                 f'outside {metrics["outside_frac"]:.3f},\nkeep-out violation {metrics["keep_out_violation"]:.3f}, '
                 f'{len(objs)} objects (red line: target outline)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def save_tilt_png(path, tilt, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    crit = np.asarray(tilt, float)
    az = np.radians(np.arange(len(crit)) * 360.0 / len(crit))
    fig = plt.figure(figsize=(5.2, 5.2))
    ax = fig.add_subplot(111, projection='polar')
    a2 = np.r_[az, az[:1]]
    c2 = np.r_[crit, crit[:1]]
    ax.fill(a2, c2, alpha=0.3, color='tab:blue')
    ax.plot(a2, c2, 'o-', color='tab:blue')
    th = np.linspace(0, 2 * np.pi, 100)
    ax.plot(th, np.full_like(th, cfg.height_min_tilt), 'r--', lw=1, label=f'{cfg.height_min_tilt:.0f} deg')
    ax.plot(th, np.full_like(th, math.degrees(math.atan(cfg.friction))), ':', color='gray', lw=1,
            label=f'friction limit {math.degrees(math.atan(cfg.friction)):.0f} deg')
    ax.set_ylim(0, max(35.0, crit.max() * 1.05))
    ax.set_title(f'critical tilt by direction (min {crit.min():.1f} deg)\n'
                 '0 deg = +x (right in the view), 90 deg = +y (away from camera)', fontsize=9)
    ax.legend(loc='lower right', fontsize=7, bbox_to_anchor=(1.12, -0.08))
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def save_build_gif(path, objs, info, cam, cfg, fps=12, seconds=0.6, size=(480, 360)):
    """Objects appear one by one: each is dropped from its intended pose onto the earlier ones (shown at
    their final verified poses) and simulated for a moment; the camera faces the view plane."""
    from PIL import Image
    frames = []
    for k in range(len(objs)):
        cur = [(a, p, s) for a, p, s in objs[:k]]
        a, p, s = objs[k]
        start = np.asarray(info[k].get('intended', p), float) if k < len(info) else np.asarray(p, float)
        sc = sim.Scene(_placements(cur + [(a, start, s)]), friction=cfg.friction)
        # earlier objects fixed in place for the animation (pure visual)
        fr = sc.record(seconds, fps=fps, path=None, width=size[0], height=size[1], camera=cam, stop_when_rested=False)
        frames += list(fr[::max(1, len(fr) // 6)])
        sc.close()
    sc = sim.Scene(_placements(objs), friction=cfg.friction)
    last = sc.render(width=size[0], height=size[1], camera=cam)
    sc.close()
    frames += [last] * (fps * 2)
    pal = Image.fromarray(np.concatenate([frames[0], frames[-1]], 1)).quantize(colors=192, method=Image.Quantize.MEDIANCUT)
    ims = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0, optimize=False,
                disposal=1)


# ------------------------------------------------------------------------------------------------
# top level

def run(name, cfg: Config, target=None, pool_ids=None, log=print):
    out_dir = BUILDS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    if target is not None:
        save_preview(target, out_dir / 'target.png')
        target.save(out_dir / 'target')
    planner = Planner(cfg, target, pool_ids, name, log)
    try:
        planner.load_views()
        best = planner.search()
    finally:
        planner.close()
    objs = best.objs
    info = best.info
    log(f'[planner] search done: {len(objs)} objects, J={best.J:.4f}, {planner.stats["search_s"]:.0f}s')
    result = dict(name=name, objective=cfg.objective, config=asdict_cfg(cfg),
                  command='python -m stackgen.planner ' + __import__('shlex').join(sys.argv[1:]),
                  target=target.to_json() if target is not None else None,
                  pool=dict(n=len(planner.pool_ids), n_with_views=len(planner.views), ids=list(planner.pool_ids)),
                  search=dict(J=best.J, n_objects=len(objs), min_tilt=best.min_tilt, height=best.H,
                              metrics=best.metrics, seconds=planner.stats['search_s']),
                  stats={k: v for k, v in planner.stats.items() if k != 'steps'},
                  steps=planner.stats['steps'])
    if not objs:
        result['verified'] = False
        result['note'] = 'no object could be placed'
        (out_dir / 'build.json').write_text(json.dumps(result, indent=1, default=_json_default))
        log('[planner] nothing placed')
        return result
    vobjs, v, popped = verify_with_rollback(objs, cfg, log)
    result['verified'] = bool(v.get('ok'))
    result['verify'] = {k: v[k] for k in ('ok', 'rested', 'quasi', 'reason', 'sim_time', 'max_disp', 'tilt_ok',
                                          'objects_removed_for_tilt', 'tilt_first') if k in v}
    result['verify']['objects_removed_by_rollback'] = popped
    if not v.get('ok'):
        (out_dir / 'build.json').write_text(json.dumps(result, indent=1, default=_json_default))
        log('[planner] final verification failed for every rollback depth')
        return result
    poses = v['poses']
    fobjs = [(a, poses[i], s) for i, (a, _, s) in enumerate(vobjs)]
    finfo = info[:len(vobjs)]
    metrics = {}
    grid = planner.grid
    if grid is not None:
        S = grid.silhouette(fobjs)
        metrics = grid.metrics(S)
    H = structure_height(fobjs)
    tilt = v['tilt']
    metrics.update(height_m=H, n_objects=len(fobjs), min_tilt_deg=float(min(tilt)), tilt_deg=tilt,
                   tilt_mode=v['tilt_mode'], tilt_azimuth_deg=[k * 45.0 for k in range(8)],
                   total_mass_kg=float(sum(sim.get_asset(a).mass * s ** 3 for a, _, s in fobjs)))
    if grid is not None:
        metrics['J'] = geo_score(metrics, cfg) + tilt_term(metrics['min_tilt_deg'], cfg)
    support = v['support']
    placements = []
    for i, ((a, p, s), inf) in enumerate(zip(fobjs, finfo)):
        par = [j for j in range(len(fobjs)) if support[i][j]] + (['floor'] if support[i][len(fobjs)] else [])
        placements.append(dict(index=i, asset_id=a, category=sim.get_asset(a).category, pose=list(map(float, p)),
                               scale_mult=float(s), parents=par,
                               **{k: v_ for k, v_ in inf.items() if k not in ('asset_id', 'category', 'scale_mult')}))
    result.update(placements=placements, final=metrics)
    nsteps = max(len(planner.stats['steps']), 1)
    st = planner.stats
    result['cost'] = dict(seconds_per_step=st['search_s'] / nsteps, steps=nsteps,
                          prescored_per_step=st['n_prescored'] / nsteps, physics_per_step=st['n_physics'] / nsteps,
                          settle_accept_rate=st['n_settle_ok'] / max(st['n_physics'], 1),
                          tilt_pass_rate=st['n_tilt_ok'] / max(st['n_tilt'], 1))
    (out_dir / 'build.json').write_text(json.dumps(result, indent=1, default=_json_default))
    np.savez(out_dir / 'poses.npz', poses=np.array([p for _, p, _ in fobjs]),
             scales=np.array([s for _, _, s in fobjs]), ids=np.array([a for a, _, _ in fobjs]))
    try:
        render_outputs(out_dir, fobjs, finfo, target, grid, metrics, tilt, cfg, log)
    except Exception:
        log('[render] failed:\n' + traceback.format_exc())
    result['wall_s'] = time.time() - t_start
    (out_dir / 'build.json').write_text(json.dumps(result, indent=1, default=_json_default))
    log(f'[planner] {name}: ' + ', '.join(f'{k}={metrics[k]:.3f}' for k in
                                         ('iou', 'coverage', 'outside_frac', 'keep_out_violation', 'height_m',
                                          'min_tilt_deg') if k in metrics) + f', n={len(fobjs)} -> {out_dir}')
    return result


def rerender(name, log=print):
    """Re-draw the images / GIF of a finished build from its build.json (no search, no physics change)."""
    out_dir = BUILDS / name
    d = json.loads((out_dir / 'build.json').read_text())
    cfg = Config(**{k: v for k, v in d['config'].items() if k in Config.__dataclass_fields__ and k != 'render_size'})
    target = Target.load(out_dir / 'target') if (out_dir / 'target.json').exists() else None
    grid = Grid(target) if target is not None else None
    objs = [(p['asset_id'], np.asarray(p['pose'], float), float(p['scale_mult'])) for p in d['placements']]
    render_outputs(out_dir, objs, d['placements'], target, grid, d['final'], d['final']['tilt_deg'], cfg, log)
    log(f'[rerender] {name}: {len(objs)} objects')


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', default='tower', help='tower | arch | stick_bug | hiding_spot | image:<path> | saved target')
    ap.add_argument('--target-args', default='{}', help='JSON kwargs for the target builder')
    ap.add_argument('--objective', default='target', choices=['target', 'height'])
    ap.add_argument('--name', default=None)
    ap.add_argument('--pool', type=int, default=300, help='random pool size (stratified over categories)')
    ap.add_argument('--categories', nargs='*', default=None)
    ap.add_argument('--ids', nargs='*', default=None, help='explicit asset ids (overrides --pool)')
    ap.add_argument('--prefer', nargs='*', default=None,
                    help="oversample shape classes for half the pool: stick plate blob stable")
    for f in Config.__dataclass_fields__.values():
        if f.name in ('objective', 'render_size'):
            continue
        flag = '--' + f.name.replace('_', '-')
        if f.type in ('bool', bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ('1', 'true', 'yes'), default=f.default)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    ap.add_argument('--rerender', default=None, help='only re-draw the outputs of an existing build')
    args = ap.parse_args(argv)
    if args.rerender:
        rerender(args.rerender)
        return
    cfg = Config(**{k: getattr(args, k) for k in Config.__dataclass_fields__ if k not in ('render_size',)})
    target = None
    if cfg.objective == 'target':
        target = make_target(args.target, **json.loads(args.target_args))
    name = args.name or (args.target.split(':')[-1].split('/')[-1] if cfg.objective == 'target' else 'height')
    pool = default_pool(args.pool, cfg.seed, args.categories, args.ids, prefer=args.prefer)
    print(f'[planner] {name}: objective={cfg.objective} pool={len(pool)} workers={cfg.workers}', flush=True)
    run(name, cfg, target, pool, log=lambda s: print(s, flush=True))


if __name__ == '__main__':
    main()
