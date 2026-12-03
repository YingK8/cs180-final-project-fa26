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

Masonry strategy (--strategy masonry, or auto for scan pools): many small objects laid in courses, several per
step, inside a slab of bounded depth; see the section comment above MASONRY_VIEW_VERSION.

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
from .paths import ASSETS, asset_root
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
        return (asset_root(asset_id) / f'{asset_id}.npz').stat().st_mtime_ns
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
    # strategy (target mode): 'greedy' = one object per step, best J (furniture: a few large objects);
    # 'masonry' = many small objects laid bottom-up in courses, in a slab of bounded depth, several per step
    # (see the masonry section below); 'auto' = masonry when the pool is scans or small objects vs the target
    strategy: str = 'greedy'
    masonry_depth: float = 0.0         # m: slab depth (y) the wall may occupy; 0 = auto (0.3 x target height,
                                       # clipped to [0.12, 0.35])
    masonry_batch: int = 12            # max objects proposed together in one physics task
    masonry_bar: float = 3.0           # deg: every committed step passes an 8-direction tilt check at this angle
    masonry_min_margin: float = 10.0   # deg: rest poses whose own tipping margin (geometric and simulated) is lower are not used
    masonry_max_objects: int = 250
    masonry_dx: float = 0.02           # m: x grid step of the proposals (plus edge-snapped positions)
    masonry_restarts: int = 50         # a run that stops early (stall) is followed by fresh runs from the floor
                                       # (other random draws) while the time budget lasts; the best by J is kept
    masonry_pose_tol: float = 0.05     # m (or pose_tol_rel x size): a new object that settles further than this
    masonry_rot_tol: float = 20.0      #   from its intended pose, or turns more than this (deg), is removed
    masonry_merge: bool = True         # per step, also commit other passing batches whose footprints do not
                                       # overlap the best one's, after settling and checking all of them together
    masonry_max_share: float = 0.15    # variety: copies of one asset <= max(2, share x objects placed); the share
                                       # is raised to 1.5 / n_assets for small pools (6 assets: 0.25); 0 = off
    w_repeat: float = 0.5              # diminishing return: proposal rank / (1 + w_repeat x copies already placed)
    masonry_top_floor: float = 0.25    # fallback when no proposal scores > 0 (pools of rounded things): an object
                                       # with a non-flat top keeps this share of its gain instead of being charged
                                       # the whole target volume above it; 0 = off
    masonry_cap_fallback: bool = True  # if still nothing scores > 0, lift the variety cap for that step (w_repeat
                                       # stays)
    masonry_max_size: float = 0.2      # granularity: no placement whose x-z extent (scaled) exceeds this x target
                                       # width; 0 = off
    fit_target: float = 0.0            # > 0: scale the target so its width = fit_target x the pool's median longest
                                       # object side (at the geometric mid scale), e.g. 8; volumetric targets: the
                                       # whole volume, so its longest horizontal extent = fit_target x that side
    accept: str = ''                   # acceptance preset, overrides masonry_bar / min_tilt: 'strict' (3 deg per
                                       # step, 2 deg final), 'low' (1 / 1), 'rest' (only settling is enforced; tilt
                                       # measured and reported); '' = use masonry_bar / min_tilt as given
    tilt_thresh_rel: float = 0.0       # > 0: tilt tests (per step and final) count an object as moved when it moves
                                       # more than this x structure height (uniform; default: 2 % of its own size)
    w_fill3d: float = 1.0              # masonry pre-score weights: target volume filled in the slab,
    w_void: float = 1.5                #   target volume trapped under the object,
    w_low: float = 0.3                 #   height of the object's bottom (x target height): lowest first,
    w_top: float = 1.0                 #   target volume above a non-flat top
    # volumetric targets (target.volume; see VoxelGrid)
    w_out3d: float = 0.5               # charge per unit of object volume outside the target volume (pre-score)
    w_keep3d: float = 5.0              # charge per unit of object volume inside the keep-out volume
    w_views: float = 0.5               # J = (1 - w_views) x iou_3d + w_views x mean silhouette IoU (8 azimuths + top)
    masonry_dxy: float = 0.03          # m: grid step of the candidate centres over the target's footprint
    masonry_max_size_3d: float = 0.0   # size limit for volumetric targets (x the largest target dimension; 0 = off:
                                       # long items are needed for bodies and bridges, w_out3d charges overhang)
    prefer_color: str = ''             # masonry: prefer items of this colour, a name (red, orange, yellow, green,
                                       # cyan, blue, purple, pink) or a hue in degrees; '' = off (see color_fraction)
    w_color: float = 1.0               # bonus per unit of target volume filled x the item's colour fraction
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
    col: np.ndarray = None      # masonry views: (k, 4) float32 per underside grid column (x, y, z_bottom, z_top)
    col_a: float = 0.0          # area of one column cell (m^2 at scale 1)
    top_q: float = 1.0          # fraction of the columns whose top is on the top plateau (1 = flat top)
    sim_margin: float = None    # masonry views: min critical tilt (deg) of the object alone on the floor in MuJoCo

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


class VoxelGrid:
    """A volumetric target (Target.volume) on a padded, world-aligned voxel grid (z up, floor at z = 0), the
    structure's occupancy and the direction-invariant metrics.

    Occupancy of a structure: the voxels whose centres lie inside a convex collision piece of an object (a piece
    thinner than a voxel marks the voxel of its centroid). Metrics: iou_3d = |S & V| / |S | V| over voxels
    (coverage_3d, outside_3d, keep_out_3d likewise); silhouettes seen from 8 azimuths around the vertical axis
    (0, 45, ..., 315 deg; azimuth 0 = the front view, camera looking along +y, image axis u = x cos a + y sin a)
    and from the top, both for the structure and the target, from the same voxels (each voxel splatted as its
    projected footprint), iou_views = per azimuth IoU, iou_top, iou_mean_views = mean of those 9."""

    AZ = tuple(range(0, 360, 45))

    def __init__(self, target, pad_frac=0.3):
        V0 = np.asarray(target.volume, bool)
        v = float(target.voxel)
        nx, ny, nz = V0.shape
        P = int(math.ceil(pad_frac * max(nx, ny, nz)))
        self.v, self.P = v, P
        self.origin = np.asarray(target.vorigin, float) - np.array([P * v, P * v, 0.0])
        self.shape = (nx + 2 * P, ny + 2 * P, nz + P)
        self.V = np.zeros(self.shape, bool)
        self.V[P:P + nx, P:P + ny, :nz] = V0
        self.K = np.zeros(self.shape, bool)
        if target.keep_volume is not None:
            self.K[P:P + nx, P:P + ny, :nz] = target.keep_volume
        self.nV, self.nK = int(self.V.sum()), int(self.K.sum())
        self.C3 = self._cum(self.V)
        self.K3 = self._cum(self.K) if self.nK else None
        b = target.bbox3()
        self.center = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2])
        cx = self.origin[0] + np.array([0, self.shape[0]]) * v - self.center[0]
        cy = self.origin[1] + np.array([0, self.shape[1]]) * v - self.center[1]
        self.R = float(np.hypot(np.abs(cx).max(), np.abs(cy).max())) + v
        self.nu = int(math.ceil(2 * self.R / v)) + 2
        I = np.nonzero(self.V)
        self.tviews = [self.project(I, az) for az in self.AZ] + [self.top(I)]
        self.foot = self.V.any(2)

    @staticmethod
    def _cum(M):
        """C[iz, ix, iy] = number of True voxels of column (ix, iy) below layer iz; shape (nz + 1, nx, ny)."""
        return np.concatenate([np.zeros((1,) + M.shape[:2], np.int32),
                               np.cumsum(M.transpose(2, 0, 1), 0, dtype=np.int32)], 0)

    def voxels_of(self, objs):
        """(n, 3) indices of the voxels occupied by objs [(asset_id, pose7, s)]."""
        out = []
        top = np.array(self.shape) - 1
        for a, p, s in objs:
            for A, b, Vv in world_planes(a, p, s):
                lo = np.maximum(np.ceil((Vv.min(0) - self.origin) / self.v - 0.5).astype(int), 0)
                hi = np.minimum(np.floor((Vv.max(0) - self.origin) / self.v - 0.5).astype(int), top)
                hit = None
                if (hi >= lo).all():
                    ax = [np.arange(lo[k], hi[k] + 1) for k in range(3)]
                    Gi = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
                    pts = self.origin + (Gi + 0.5) * self.v
                    inside = (pts @ A.T <= b + 1e-9).all(1)
                    if inside.any():
                        hit = Gi[inside]
                if hit is None:                          # thinner than a voxel: the voxel of its centroid
                    c = np.floor((Vv.mean(0) - self.origin) / self.v).astype(int)
                    if (c >= 0).all() and (c <= top).all():
                        hit = c[None]
                if hit is not None:
                    out.append(hit)
        return np.concatenate(out) if out else np.zeros((0, 3), int)

    def occupancy(self, objs):
        occ = np.zeros(self.shape, bool)
        I = self.voxels_of(objs)
        occ[I[:, 0], I[:, 1], I[:, 2]] = True
        return occ

    def project(self, I, az):
        """Silhouette (nz, nu) of the voxels I = (ix, iy, iz) seen from azimuth az (deg)."""
        ix, iy, iz = (np.asarray(a) for a in I)
        img = np.zeros((self.shape[2], self.nu), bool)
        if len(ix) == 0:
            return img
        x = self.origin[0] + (ix + 0.5) * self.v - self.center[0]
        y = self.origin[1] + (iy + 0.5) * self.v - self.center[1]
        c, s_ = math.cos(math.radians(az)), math.sin(math.radians(az))
        u = x * c + y * s_ + self.R
        h = 0.5 * self.v * (abs(c) + abs(s_))
        lo = np.floor((u - h) / self.v).astype(int)
        hi = np.floor((u + h) / self.v - 1e-9).astype(int)
        for k in range(3):
            col = lo + k
            m = (col <= hi) & (col >= 0) & (col < self.nu)
            img[iz[m], col[m]] = True
        return img

    def top(self, I):
        img = np.zeros(self.shape[:2], bool)
        img[np.asarray(I[0]), np.asarray(I[1])] = True
        return img

    def views_of(self, I):
        """Silhouettes of the voxel index array I (n, 3) or tuple, 8 azimuths then the top."""
        if not isinstance(I, tuple):
            I = (I[:, 0], I[:, 1], I[:, 2])
        return [self.project(I, az) for az in self.AZ] + [self.top(I)]

    def metrics(self, occ, views=None):
        """Metrics dict of an occupancy (and its views, computed if None); returns (metrics, views)."""
        if views is None:
            views = self.views_of(np.nonzero(occ))
        inter = float((occ & self.V).sum())
        n = float(occ.sum())
        union = n + self.nV - inter
        kin = float((occ & self.K).sum()) if self.nK else 0.0

        def iou(a, b):
            return float((a & b).sum()) / max(float((a | b).sum()), 1.0)
        ious = [iou(a, b) for a, b in zip(views[:-1], self.tviews[:-1])]
        itop = iou(views[-1], self.tviews[-1])
        m = dict(iou_3d=inter / max(union, 1.0), coverage_3d=inter / max(self.nV, 1),
                 outside_3d=(n - inter) / max(n, 1.0), outside_rel_3d=(n - inter) / max(self.nV, 1),
                 keep_out_3d=kin / max(self.nK, 1), keep_out_rel_3d=kin / max(self.nV, 1),
                 iou_views=[dict(azimuth_deg=float(a), iou=x) for a, x in zip(self.AZ, ious)], iou_top=itop,
                 iou_mean_views=float(np.mean(ious + [itop])), volume_m3=n * self.v ** 3)
        return m, views


HUES = dict(red=0.0, orange=30.0, yellow=58.0, green=120.0, cyan=185.0, blue=225.0, purple=275.0, pink=330.0)


def color_fraction(asset_id, color, tol_deg=25.0, min_sat=0.35, min_val=0.18):
    """Fraction of an asset's visible surface (area-weighted faces of its visual mesh, data/.../visual/<id>.npz,
    see SCANS.md) whose colour has the hue `color` (a name in HUES or degrees) within tol_deg, saturation >= min_sat
    and value >= min_val. A face's colour is the texture at its UV centroid (times the material colour) or the
    material colour. 0 for assets without a visual (PartNet, synthetic)."""
    from . import sim
    vm = sim.load_visual(asset_id)
    if vm is None:
        return 0.0
    hue = HUES[color] if str(color) in HUES else float(color)
    V, F = np.asarray(vm.verts, float), np.asarray(vm.faces)
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    rgba = np.asarray(vm.rgba if vm.rgba is not None else (1.0, 1.0, 1.0, 1.0), float)
    if vm.texture is not None and vm.uv is not None:
        tex = np.asarray(vm.texture)
        H, W = tex.shape[:2]
        uvc = np.asarray(vm.uv, float)[np.asarray(vm.face_uv)].mean(1) % 1.0
        col = tex[np.clip(((1.0 - uvc[:, 1]) * H).astype(int), 0, H - 1),
                  np.clip((uvc[:, 0] * W).astype(int), 0, W - 1)].astype(float) / 255.0 * rgba[:3]
    else:
        col = np.tile(rgba[:3], (len(F), 1))
    mx, mn = col.max(1), col.min(1)
    d = np.maximum(mx - mn, 1e-9)
    r, g, b = col[:, 0], col[:, 1], col[:, 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0.0)
    dh = np.abs((h - hue + 180.0) % 360.0 - 180.0)
    ok = (dh <= tol_deg) & (sat >= min_sat) & (mx >= min_val)
    return float((area * ok).sum() / max(area.sum(), 1e-12))


def geo_score3(m, cfg):
    """J of a volumetric target: (1 - w_views) x iou_3d + w_views x mean silhouette IoU - keep-out charge."""
    return (1.0 - cfg.w_views) * m['iou_3d'] + cfg.w_views * m['iou_mean_views'] - cfg.w_keep * m['keep_out_rel_3d']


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
        signal.signal(signal.SIGTERM, signal.SIG_DFL)     # run() turns SIGTERM into BuildCancelled in the parent only
    except Exception:
        pass


def _pool_init_build():
    """Initializer of the planner's own worker pools (stopped with _stop_pool): workers ignore SIGINT and SIGTERM,
    so a SIGTERM to the whole process group cannot kill one while it holds a pool queue lock (Pool.terminate()
    in the main process would then wait forever); the main process stops them with SIGKILL. A watchdog thread
    ends a worker whose main process is gone (e.g. SIGKILLed)."""
    os.environ['OMP_NUM_THREADS'] = '1'
    try:
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    except Exception:
        pass
    import threading
    ppid = os.getppid()

    def watch():
        while True:
            time.sleep(0.5)
            if os.getppid() != ppid:
                os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def _make_pool(n, maxtasksperchild=None):
    import multiprocessing as mp
    return mp.get_context('fork').Pool(n, initializer=_pool_init_build, maxtasksperchild=maxtasksperchild)


def _stop_pool(pool, hard=False):
    """Stop a pool made by _make_pool. Normal (all tasks done, workers idle): close + join, each worker takes a
    sentinel and exits. hard (an exception such as BuildCancelled is propagating; workers may be busy): stop the
    worker handler so nothing is respawned, SIGKILL the workers and drop the pool's finaliser, whose terminate()
    can wait forever on a queue lock a killed worker held. Takes well under a second."""
    if pool is None:
        return
    if not hard:
        pool.close()
        pool.join()
        return
    import signal
    from multiprocessing.pool import TERMINATE
    try:
        pool._worker_handler._state = TERMINATE
        pool._change_notifier.put(None)
        pool._worker_handler.join(1.0)
    except Exception:
        pass
    procs = list(getattr(pool, '_pool', None) or [])
    for w in procs:
        try:
            os.kill(w.pid, signal.SIGKILL)
        except Exception:
            pass
    for w in procs:
        try:
            w.join(1.0)
        except Exception:
            pass
    try:
        pool._state = TERMINATE
        pool._terminate.cancel()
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
            self._pool = _make_pool(self.cfg.workers, maxtasksperchild=200)
        return self._pool

    def map(self, fn, tasks):
        if not tasks:
            return []
        p = self.pool()
        if p is None:
            return [fn(t) for t in tasks]
        return p.map(fn, tasks, chunksize=1)

    def close(self, hard=False):
        if self._pool is not None:
            p, self._pool = self._pool, None
            _stop_pool(p, hard)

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
            pr = getattr(self, 'progress', None)
            if pr is not None and rec.get('accepted'):
                show = tallest if cfg.objective == 'height' else best
                pr.write('searching', show.objs, show.metrics, None, f'step {step}: {len(show.objs)} objects')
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
# masonry strategy: a large target from many small objects (scans, copies allowed)
#
# The greedy step above picks the single object that adds the most silhouette, with a tilt bonus in J. With
# objects much smaller than the target that builds one shaky column and stalls (one small object adds less area
# than the tilt term it costs; one marginal object vetoes every later step). Masonry instead:
#   * views: only rest poses whose own tipping margin is >= masonry_min_margin, yawed so the minimum-area
#     footprint rectangle is axis-aligned (bricks line up), 4 yaws (deduplicated by symmetry);
#   * the target is extruded into a slab of depth D (y in +-D/2) and filled in 3D: the pre-score is the x-z
#     silhouette gain (as in greedy) + target volume filled in the slab - target volume trapped under the object
#     (between the structure's top and the object's underside: bad bed joints, gaps) - a little for height
#     (lowest first, i.e. courses) - target volume above a non-flat top (a mug's rim blocks the next course);
#     keep-out and outside are penalised in the x-z view exactly as in greedy. Positions: an x grid plus x / y
#     positions flush against the faces of what is already there, the slab faces and the target's edges;
#   * several non-overlapping proposals are dropped together (a batch). Each worker settles one batch,
#     removes members that end off their intended pose or push placed objects, then runs an 8-direction tilt
#     check of the whole structure at masonry_bar degrees (pass / fail, cheaper than bisection; a failing new
#     object is removed and the check repeated). The best surviving batch by (actual x-z gain + volume terms)
#     is committed. No tilt term in the score: stability is a constraint at every step;
#     A batch that passes is checked again on a fresh scene built from its settled poses (as verify() does);
#   * placement checks before physics: the COM must lie >= max(1 cm, 10 %) inside the contact box (underside
#     samples within 2.5 mm of the support; scanned boxes have rounded edges). Trapped volume is not counted
#     where the support lies below a keep-out region (an overhang over a chamber: nothing can fill it from below);
#   * proposals that failed are not re-simulated in the same state; the x grid gets a random phase each step;
#     an old object that keeps failing the tilt check of every batch is removed if nothing rests on it, or the
#     last batch is undone (bounded number of backtracks); placements removed that way are not proposed again;
#   * a run ends when no batch passes for `patience` steps; fresh runs from the floor (other random draws) follow
#     while the time budget lasts (masonry_restarts) and the best final state by J is verified. If the verified
#     structure is below min_tilt, the object that moves first in the failing directions is removed (if nothing
#     rests on it; else the last placed), up to 6 times (verify_with_rollback_masonry).

MASONRY_VIEW_VERSION = 4
MASONRY_VIEW_CACHE = BUILDS / '_cache' / 'views_masonry'
_MV = []                    # flat list of masonry views; set in the parent before the worker pool forks
_VOL = None                 # volumetric target arrays for the pre-score (C3, K3, origin, v, nV); same rule


def _min_rect_yaw(xy):
    """Yaw (about z) that makes the minimum-area bounding rectangle of the 2D points axis-aligned, long side on x."""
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


def compute_views_masonry(asset_id, min_margin=8.0, max_poses=6, n_sil=24, n_bot=14, min_prob=0.02, max_low=60):
    """Masonry views of one asset: stable rest poses with tipping margin >= min_margin (deg), each at 4 yaws
    (0/90/180/270 deg from the min-area footprint rectangle; symmetric duplicates dropped). Like compute_views,
    plus `col` (x, y, z_bottom, z_top per underside grid column) for the slab volume terms."""
    a = sim.get_asset(asset_id)
    rps = G.stable_poses(a, max_poses=8)
    sel = [r for r in rps if r.min_margin_deg >= min_margin and (r.is_upright or r.prob >= min_prob)][:max_poses]
    planes = asset_planes(asset_id)
    if not sel or not planes:
        return []
    try:
        ai = G.principal_axes(a)
        seg, cls = ai.segments[0], ai.shape_class
    except Exception:
        seg, cls = None, 'blob'
    V0 = np.concatenate([V for _, _, V in planes])
    out = []
    kept = []
    rad = float(np.linalg.norm(V0, axis=1).max()) + 0.01
    spx = max(rad / 40, 0.002)
    sshape = (int(2 * rad / spx) + 1,) * 2

    def projections(Vs):
        """x-z, y-z and x-y masks of the posed pieces on a fixed grid (to recognise symmetric poses / yaws)."""
        return [raster_polys([G.hull2d(V[:, list(ax)]) for V in Vs], np.array([-rad, -rad]), spx, sshape)
                for ax in ((0, 2), (1, 2), (0, 1))]

    def same(lo, hi, pr, k, tol):
        if np.abs(lo - k[0]).max() >= tol or np.abs(hi - k[1]).max() >= tol:
            return False
        return all((a_ & b_).sum() >= 0.92 * max((a_ | b_).sum(), 1) for a_, b_ in zip(pr, k[2]))
    for pi, r in enumerate(sel):
        R0 = G.quat_to_mat(r.quat)
        yaw0 = _min_rect_yaw((V0 @ R0.T)[:, :2])
        for yi in range(4):
            yaw = yaw0 + yi * math.pi / 2
            q = G.quat_mul(G.yaw_quat(yaw), r.quat)
            q = q / np.linalg.norm(q)
            R = G.quat_to_mat(q)
            Vs = [V @ R.T for _, _, V in planes]
            allV = np.concatenate(Vs)
            lo, hi = allV.min(0), allV.max(0)
            tol = 0.004 + 0.03 * float((hi - lo).max())
            pr = projections(Vs)
            if any(same(lo, hi, pr, k, tol) for k in kept):
                continue                                  # same shape as a pose / yaw already kept (symmetry)
            kept.append((lo, hi, pr))
            ext = max(hi[0] - lo[0], hi[2] - lo[2], 1e-4)
            px = ext / n_sil
            org = np.array([lo[0], lo[2]]) - px
            shape = (int(math.ceil((hi[2] - lo[2]) / px)) + 3, int(math.ceil((hi[0] - lo[0]) / px)) + 3)
            m = raster_polys([G.hull2d(V[:, [0, 2]]) for V in Vs], org, px, shape)
            iz, ix = np.nonzero(m)
            sil = (org + (np.c_[ix, iz] + 0.5) * px).astype(np.float32)
            c = max(hi[0] - lo[0], hi[1] - lo[1], 1e-4) / n_bot
            xs = np.arange(lo[0] + c / 2, hi[0], c)
            ys = np.arange(lo[1] + c / 2, hi[1], c)
            X, Y = [g_.ravel() for g_ in np.meshgrid(xs, ys, indexing='ij')]
            zb = np.full(len(X), np.inf)
            zt = np.full(len(X), -np.inf)
            for A, b, _ in planes:
                zlo, zhi, ok = zrange(A @ R.T, b, X, Y)
                zb[ok] = np.minimum(zb[ok], zlo[ok])
                zt[ok] = np.maximum(zt[ok], zhi[ok])
            g = np.isfinite(zb)
            col = np.c_[X[g], Y[g], zb[g], zt[g]].astype(np.float32)
            ci = np.clip(((allV[:, 0] - lo[0]) / c).astype(int), 0, len(xs) - 1)
            cj = np.clip(((allV[:, 1] - lo[1]) / c).astype(int), 0, len(ys) - 1)
            zcol = zb[ci * len(ys) + cj]
            low = ~np.isfinite(zcol) | (allV[:, 2] <= zcol + 0.02 * (hi[2] - lo[2]) + 1e-4)
            vb = allV[low]
            if len(vb) > max_low:
                vb = vb[np.argsort(vb[:, 2])[:max_low]]
            bot = np.concatenate([np.c_[X[g], Y[g], zb[g]], vb]).astype(np.float32)
            h = max(hi[2] - lo[2], 1e-3)
            tp = g & (zt >= hi[2] - max(0.004, 0.03 * h))
            top_flat = float(min(np.ptp(X[tp]), np.ptp(Y[tp])) + c) if tp.sum() >= 2 else 0.0
            top_q = float(tp.sum() / max(g.sum(), 1))
            ax2 = (seg @ R.T)[:, [0, 2]] if seg is not None else np.array([[lo[0], 0.0], [hi[0], 0.0]])
            out.append(View(asset_id=str(asset_id), category=str(a.category), pose_idx=pi, yaw_idx=yi, yaw=float(yaw),
                            quat=q, prob=float(r.prob), upright=bool(r.is_upright), lo=lo, hi=hi, sil=sil,
                            sil_a=float(px * px), bot=bot, com=R @ np.asarray(a.com, float), top_flat=top_flat,
                            margin=float(r.min_margin_deg), axis=ax2, shape_class=cls, mass=float(a.mass),
                            col=col, col_a=float(c * c), top_q=top_q))
    # the geometric margin assumes a flat underside; scanned objects' convex pieces can rock. Measure each pose
    # alone on the floor in MuJoCo (yaw does not matter for the minimum) and drop the ones that tip early.
    sm = {}
    for v in out:
        if v.pose_idx not in sm:
            sm[v.pose_idx] = _alone_margin(asset_id, v)
        v.sim_margin = sm[v.pose_idx]
    return [v for v in out if v.sim_margin >= min_margin]


def _alone_margin(asset_id, view):
    """Min critical tilt (deg, 8 directions, 3.75 deg brackets, capped at 30) of the object alone on the floor."""
    try:
        d = -float(min(V[:, 2].min() for _, _, V in world_planes(asset_id, np.r_[0, 0, 0, view.quat], 1.0)))
        sc = sim.Scene([sim.Placement(asset_id, np.array([0.0, 0.0, d + 0.002]), view.quat, 1.0)])
        sc.settle(2.0)
        sc.step(25)
        return float(sc.tilt_test(n_dirs=8, max_deg=30.0, iters=3).crit_deg.min())
    except Exception:
        return 0.0


def _masonry_view_path(asset_id, min_margin):
    # the default margin keeps the old file name; the lower-margin fallback (load_views) gets its own file
    return MASONRY_VIEW_CACHE / (f'{asset_id}.pkl' if float(min_margin) == 10.0 else f'{asset_id}@{min_margin:g}.pkl')


def views_masonry_cached(asset_id, min_margin=8.0):
    path = _masonry_view_path(asset_id, min_margin)
    key = (MASONRY_VIEW_VERSION, _asset_mtime(asset_id), float(min_margin))
    if path.exists():
        try:
            with open(path, 'rb') as f:
                d = pickle.load(f)
            if d.get('key') == key:
                return d['views']
        except Exception:
            pass
    views = compute_views_masonry(asset_id, min_margin=min_margin)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    with open(tmp, 'wb') as f:
        pickle.dump(dict(key=key, views=views), f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)
    return views


def _masonry_views_task(args):
    asset_id, min_margin = args
    try:
        return asset_id, views_masonry_cached(asset_id, min_margin), ''
    except Exception as e:
        return asset_id, [], f'{type(e).__name__}: {e}'


def masonry_depth(cfg, target):
    if getattr(target, 'volume', None) is not None:       # volumetric: the y extent of the volume (height map)
        b = target.bbox3()
        return 2.0 * max(abs(b[2]), abs(b[3])) + 0.1
    if cfg.masonry_depth > 0:
        return float(cfg.masonry_depth)
    return float(np.clip(0.3 * target.bbox()[3], 0.12, 0.35))


def choose_strategy(cfg, target, pool_ids):
    """'greedy' or 'masonry' for cfg.strategy ('auto' decides: masonry when every pool object is a scan, or the
    pool's median largest extent at the geometric mid scale is <= 0.25 m and the target is >= 4x that)."""
    if cfg.objective != 'target' or target is None:
        return 'greedy'
    if getattr(target, 'volume', None) is not None:
        return 'masonry'                                   # only masonry handles volumetric targets
    if cfg.strategy in ('greedy', 'masonry'):
        return cfg.strategy
    ids = list(pool_ids)
    if ids and all(str(a).startswith('scan_') for a in ids):
        return 'masonry'
    rs = np.random.default_rng(0)
    sample = list(rs.choice(ids, min(len(ids), 60), replace=False)) if ids else []
    ext = []
    for a in sample:
        try:
            g = sim.get_asset(a)
            ext.append(float(np.max(np.asarray(g.bbox_max) - np.asarray(g.bbox_min))))
        except Exception:
            pass
    if not ext:
        return 'greedy'
    e = float(np.median(ext)) * math.sqrt(cfg.scale_min * cfg.scale_max)
    b = target.bbox()
    return 'masonry' if e <= 0.25 and max(b[1] - b[0], b[3]) >= 4 * e else 'greedy'


def _column_cumsum(T):
    """C[iz, ix] = number of True pixels of column ix in rows < iz; shape (H+1, W)."""
    return np.vstack([np.zeros((1, T.shape[1]), np.int32), np.cumsum(T, 0, dtype=np.int32)])


def _masonry_combos(view, ctx, rng):
    """(S, X, Y, kind) arrays of candidate placements of one view: an x grid (random phase) plus x positions
    flush with the edges in ctx['xedges'] (faces of placed objects, target / keep-out boundaries), at y positions
    flush with the slab's faces, centred, or flush with faces of placed objects (ctx['yedges'])."""
    D = ctx['D']
    x0, x1 = ctx['xr']
    dx = ctx['dx']
    lo, hi = view.lo, view.hi
    offx = 0.5 * (lo[0] + hi[0])
    offy = 0.5 * (lo[1] + hi[1])
    if ctx.get('vol') is not None:                       # volumetric target: centres on a grid over its footprint
        xy = ctx['vol']['xy']
        if len(xy) > 900:
            xy = xy[rng.choice(len(xy), 900, replace=False)]
        S_, X_, Y_ = [], [], []
        for s in ctx['scales']:
            if ctx.get('max_size') and s * max(hi[0] - lo[0], hi[1] - lo[1], view.tall) > ctx['max_size']:
                continue
            S_.append(np.full(len(xy), s))
            X_.append(xy[:, 0] - s * offx)
            Y_.append(xy[:, 1] - s * offy)
        if not S_:
            return None
        S_ = np.concatenate(S_)
        return S_, np.concatenate(X_), np.concatenate(Y_), np.zeros(len(S_), np.int8)
    ytol = ctx['ytol']
    gap = 0.004
    S_, X_, Y_, K_ = [], [], [], []
    for s in ctx['scales']:
        w = s * (hi[0] - lo[0])
        d = s * (hi[1] - lo[1])
        if ctx.get('max_size') and s * max(hi[0] - lo[0], view.tall) > ctx['max_size']:
            continue                                     # too coarse for this target (masonry_max_size)
        xc = np.arange(x0 - 0.3 * w + rng.uniform(0, dx), x1 + 0.3 * w, dx) - s * offx
        xe = ctx['xedges']
        xs = np.r_[xc, xe + gap - s * lo[0], xe - gap - s * hi[0]]
        kx = np.r_[np.zeros(len(xc), np.int8), np.ones(2 * len(xe), np.int8)]
        keep = (xs + s * hi[0] > x0) & (xs + s * lo[0] < x1)
        xs, kx = xs[keep], kx[keep]
        if d >= D - 0.01:
            ys = [-s * offy]
        else:
            ye = ctx['yedges']
            ys = np.r_[-0.5 * D - s * lo[1], 0.5 * D - s * hi[1], -s * offy, ye[0] + gap - s * lo[1],
                       ye[1] - gap - s * hi[1]]
            ys = ys[(ys + s * lo[1] >= -0.5 * D - ytol) & (ys + s * hi[1] <= 0.5 * D + ytol)]
            ys = np.unique(np.round(ys / 0.003) * 0.003)
        for y in ys:
            S_.append(np.full(len(xs), s))
            X_.append(xs)
            Y_.append(np.full(len(xs), y))
            K_.append(kx)
    if not S_:
        return None
    return np.concatenate(S_), np.concatenate(X_), np.concatenate(Y_), np.concatenate(K_)


def _eval_view_masonry(view, S, X, Y, ctx):
    """Vectorised masonry pre-score of (scale, X, Y) combos of one view (see the section comment). Returns
    (mask of the combos kept, dict of arrays for them) or None; combos whose COM is not over their contact area
    are dropped."""
    hm = ctx['hm']
    g = ctx['grid']
    b = view.bot
    bx = X[:, None] + S[:, None] * b[None, :, 0]
    by = Y[:, None] + S[:, None] * b[None, :, 1]
    need = hm.lookup(bx, by) - S[:, None] * b[None, :, 2]
    drop = need.max(1)
    # contact = underside samples within 2.5 mm of the support (scanned boxes have rounded edges: a looser band
    # reaches past the real support edge); the COM must be >= max(10 % of the contact box, 1 cm) inside it
    contact = need >= (drop - 0.0025)[:, None]
    cxmin = np.where(contact, bx, np.inf).min(1)
    cxmax = np.where(contact, bx, -np.inf).max(1)
    cymin = np.where(contact, by, np.inf).min(1)
    cymax = np.where(contact, by, -np.inf).max(1)
    comx = X + S * view.com[0]
    comy = Y + S * view.com[1]
    mx = np.maximum(0.1 * (cxmax - cxmin), 0.01)
    my = np.maximum(0.1 * (cymax - cymin), 0.01)
    ok = (comx > cxmin + mx) & (comx < cxmax - mx) & (comy > cymin + my) & (comy < cymax - my)
    if not ok.any():
        return None
    # bed joint: fraction of the underside grid columns within 3 mm of their support (1 = flat on flat); columns
    # over an open keep-out (support below the keep-out top: a cantilever over a chamber) are left out
    ng = len(view.col)
    g0 = ctx['grid']
    jb = np.clip(np.floor((bx[ok, :ng] - g0.origin[0]) / g0.px).astype(np.int64), 0, len(ctx['ktop']) - 1)
    open_b = (need[ok, :ng] + S[ok, None] * b[None, :ng, 2]) < ctx['ktop'][jb] - 0.01
    seated = need[ok, :ng] >= (drop[ok] - 0.003)[:, None]
    bed = (seated & ~open_b).sum(1) / np.maximum((~open_b).sum(1), 1)
    sup_dy = (cymax - cymin)[ok]                       # depth (y) of what carries the object
    S, X, Y, drop = S[ok], X[ok], Y[ok], drop[ok]
    if ctx.get('vol') is not None:
        return ok, _eval_volume(view, S, X, Y, drop, bed, sup_dy, ctx)
    # x-z silhouette: gain inside the target, penalty outside / in keep-out (as in greedy)
    Vm = ctx['value']
    sx = X[:, None] + S[:, None] * view.sil[None, :, 0]
    sz = drop[:, None] + S[:, None] * view.sil[None, :, 1]
    ix = np.clip(np.floor((sx - g.origin[0]) / g.px).astype(np.int64) + 1, 0, Vm.shape[1] - 1)
    iz = np.clip(np.floor((sz - g.origin[1]) / g.px).astype(np.int64) + 1, 0, Vm.shape[0] - 1)
    gxz = Vm[iz, ix].sum(1) * (view.sil_a * S * S / max(g.area_T * g.px * g.px, 1e-12))
    if ctx['keep_budget'] is not None:
        keep_px = ctx['keep_map'][iz, ix].sum(1) * view.sil_a * S * S / (g.px * g.px)
        gxz = np.where(keep_px > ctx['keep_budget'], -np.inf, gxz)
    # slab volumes from the column cumulative count of target pixels
    c = view.col
    cx = X[:, None] + S[:, None] * c[None, :, 0]
    cy = Y[:, None] + S[:, None] * c[None, :, 1]
    zlo = drop[:, None] + S[:, None] * c[None, :, 2]
    zhi = drop[:, None] + S[:, None] * c[None, :, 3]
    inslab = np.abs(cy) <= 0.5 * ctx['D']
    C = ctx['ccum']
    Hc = C.shape[0] - 1
    jx = np.clip(np.floor((cx - g.origin[0]) / g.px).astype(np.int64), 0, C.shape[1] - 1)

    def row(z):
        return np.clip(np.floor((z - g.origin[1]) / g.px + 0.5).astype(np.int64), 0, Hc)
    c_lo = C[row(zlo), jx]
    c_hi = C[row(zhi), jx]
    fill = np.where(inslab, c_hi - c_lo, 0)
    # trapped void: target pixels between the support surface and the object's underside. Not counted in columns
    # whose support lies below a keep-out region (an overhang over a chamber): nothing could fill them from below.
    hz = hm.lookup(cx, cy)
    fillable = hz >= ctx['ktop'][jx] - 0.01
    void = np.where(inslab & fillable, np.maximum(c_lo - C[row(hz), jx], 0), 0)
    above = np.where(inslab, C[Hc, jx] - c_hi, 0)
    w3 = S * S * view.col_a * g.px / (ctx['area_m2'] * ctx['D'])
    f3 = fill.sum(1) * w3
    v3 = void.sum(1) * w3
    a3 = above.sum(1) * w3
    zbot = drop + S * view.lo[2]
    W = ctx['w']
    pre = gxz + W['fill3d'] * f3 - W['void'] * v3 - W['top'] * (1.0 - view.top_q) * a3     # + course term: propose()
    tf = ctx.get('top_floor', 0.0)
    if tf > 0:                                          # fallback (see _search_once): a non-flat top costs at most
        base = gxz + W['fill3d'] * f3 - W['void'] * v3  # (1 - tf) of the gain
        pre = np.where(base > 0, np.maximum(pre, tf * base), pre)
    # slender placements (much taller than deep in y, e.g. a cereal box on end) make columns that rock out of the
    # view plane; flat ones tie the slab together
    slender = view.tall / max(min(view.width, view.hi[1] - view.lo[1]), 1e-3)
    margin = view.margin if view.sim_margin is None else min(view.margin, view.sim_margin)
    stab = (0.7 + 0.3 * min(margin, 30.0) / 30.0) * (0.4 + 0.6 * bed) / (1.0 + max(0.0, slender - 1.0)) ** 1.5
    # column slenderness out of the view plane: the object's top height over the depth of its support. A row one
    # object deep keeps rising until the wall rocks toward +-y; objects laid across both rows (headers) tie it.
    col_sl = (zbot + S * view.tall) / np.maximum(sup_dy, 0.02)
    stab = stab / (1.0 + np.maximum(0.0, col_sl - 2.5))
    pre = np.where(pre > 0, pre * stab, pre)
    if ctx['scale_pen'] > 0:
        pre = pre - ctx['scale_pen'] * np.abs(np.log(S))
    return ok, dict(S=S, X=X, Y=Y, drop=drop, pre=pre, gxz=gxz, f3=f3, v3=v3, zbot=zbot, bed=bed)


def _eval_volume(view, S, X, Y, drop, bed, sup_dy, ctx):
    """Pre-score terms against a volumetric target (module global _VOL, see VoxelGrid), per underside column of
    the object (view.col): target voxels filled inside the object (f3), object volume outside the target (o3),
    target voxels trapped between the support and the object (v3), target voxels above a non-flat top (a3) and
    keep-out voxels inside the object (k3), all as fractions of the target volume.
    pre = w_fill3d f3 - w_out3d o3 - w_void v3 - w_keep3d k3 - w_top (1 - top_q) a3, times the stability factor."""
    VG = _VOL
    C, o, v = VG['C3'], VG['origin'], VG['v']
    nz1, nx, ny = C.shape[0] - 1, C.shape[1], C.shape[2]
    c = view.col
    cx = X[:, None] + S[:, None] * c[None, :, 0]
    cy = Y[:, None] + S[:, None] * c[None, :, 1]
    zlo = drop[:, None] + S[:, None] * c[None, :, 2]
    zhi = drop[:, None] + S[:, None] * c[None, :, 3]
    jx = np.floor((cx - o[0]) / v).astype(np.int64)
    jy = np.floor((cy - o[1]) / v).astype(np.int64)
    inb = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
    jx, jy = np.clip(jx, 0, nx - 1), np.clip(jy, 0, ny - 1)

    def row(z):
        return np.clip(np.floor((z - o[2]) / v + 0.5).astype(np.int64), 0, nz1)
    r_lo, r_hi = row(zlo), row(zhi)
    c_lo = C[r_lo, jx, jy]
    c_hi = C[r_hi, jx, jy]
    fill = np.where(inb, c_hi - c_lo, 0)
    outside = np.maximum(np.maximum(zhi - zlo, 0) / v - fill, 0)
    hz = ctx['hm'].lookup(cx, cy)
    void = np.where(inb, np.maximum(c_lo - C[row(hz), jx, jy], 0), 0)
    above = np.where(inb, C[nz1, jx, jy] - c_hi, 0)
    w3 = S * S * view.col_a / (VG['nV'] * v * v)
    f3 = fill.sum(1) * w3
    o3 = outside.sum(1) * w3
    v3 = void.sum(1) * w3
    a3 = above.sum(1) * w3
    W = ctx['w']
    base = W['fill3d'] * f3 - W['out3d'] * o3 - W['void'] * v3
    if VG.get('K3') is not None:
        K = VG['K3']
        base = base - W['keep3d'] * np.where(inb, K[r_hi, jx, jy] - K[r_lo, jx, jy], 0).sum(1) * w3
    pre = base - W['top'] * (1.0 - view.top_q) * a3
    tf = ctx.get('top_floor', 0.0)
    if tf > 0:
        pre = np.where(base > 0, np.maximum(pre, tf * base), pre)
    zbot = drop + S * view.lo[2]
    slender = view.tall / max(min(view.width, view.hi[1] - view.lo[1]), 1e-3)
    margin = view.margin if view.sim_margin is None else min(view.margin, view.sim_margin)
    stab = (0.7 + 0.3 * min(margin, 30.0) / 30.0) * (0.4 + 0.6 * bed) / (1.0 + max(0.0, slender - 1.0)) ** 1.5
    col_sl = (zbot + S * view.tall) / np.maximum(sup_dy, 0.02)
    stab = stab / (1.0 + np.maximum(0.0, col_sl - 2.5))
    pre = np.where(pre > 0, pre * stab, pre)
    if ctx['scale_pen'] > 0:
        pre = pre - ctx['scale_pen'] * np.abs(np.log(S))
    return dict(S=S, X=X, Y=Y, drop=drop, pre=pre, gxz=f3 - o3, f3=f3, v3=v3, zbot=zbot, bed=bed)


def _masonry_prescore_task(task):
    """Pre-score every combo of a subset of the masonry views (indices into _MV); returns the best `top`."""
    ctx = task['ctx']
    rng = np.random.default_rng(task['seed'])
    cols = {k: [] for k in ('vi', 'S', 'X', 'Y', 'drop', 'pre', 'gxz', 'f3', 'v3', 'zbot', 'kind')}
    n = 0
    for vi in task['views']:
        v = _MV[vi]
        cb = _masonry_combos(v, ctx, rng)
        if cb is None:
            continue
        S, X, Y, K = cb
        n += len(S)
        r = _eval_view_masonry(v, S, X, Y, ctx)
        if r is None:
            continue
        ok, d = r
        keep = d['pre'] > ctx['min_pre']
        if not keep.any():
            continue
        for k in ('S', 'X', 'Y', 'drop', 'pre', 'gxz', 'f3', 'v3', 'zbot'):
            cols[k].append(d[k][keep])
        cols['kind'].append(K[ok][keep])
        cols['vi'].append(np.full(int(keep.sum()), vi))
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    if len(out['pre']) > task['top']:
        idx = np.argpartition(-out['pre'], task['top'])[:task['top']]
        out = {k: v[idx] for k, v in out.items()}
    out['n_combos'] = n
    return out


def _quat_mats(Q):
    """(n, 4) wxyz -> (n, 3, 3) rotation matrices."""
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    w, x, y, z = Q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def tilt_bar(scene, bar_deg, order=(90, 270, 0, 180, 45, 135, 225, 315), hold=0.2, quiet_after=0.06,
             quiet_speed=0.002, thresh=None):
    """Pass / fail version of sim.Scene.tilt_test at a single angle: for each azimuth (the order puts the
    out-of-plane directions of a wall first), tilt gravity by bar_deg and simulate from the current state;
    fail as soon as any object's bbox corners move more than scene.tilt_thresholds() or the scene is not quiet
    (point speeds < quiet_speed after quiet_after s) by `hold` s, exactly as a tilt_test trial. Returns
    (ok, index of the first object that moved or -1, azimuth). State and gravity are restored."""
    free = scene._free
    if len(free) == 0:
        return True, -1, None
    m, d = scene.model, scene.data
    state0 = scene.get_state()
    gmag = float(np.linalg.norm(m.opt.gravity))
    p0 = scene.poses()
    corners = np.stack([scene._corners[i] for i in free])                   # (k, 8, 3) body frame
    c0 = np.stack([scene._world_corners(p0)[i] for i in free])
    thr = scene.tilt_thresholds(thresh)[free]
    dt = m.opt.timestep
    chunk = max(1, int(round(0.01 / dt)))
    nhold = int(math.ceil(hold / dt))
    nquiet = int(math.ceil(quiet_after / dt))
    t = math.radians(bar_deg)
    try:
        for az in order:
            scene.set_state(state0)
            a = math.radians(az)
            m.opt.gravity[:] = gmag * np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)])
            steps, quiet = 0, False
            while steps < nhold:
                mujoco_step(m, d, chunk)
                steps += chunk
                p = scene.poses()[free]
                if not np.isfinite(p).all():
                    return False, int(free[0]), az
                c1 = p[:, None, :3] + np.einsum('kij,kcj->kci', _quat_mats(p[:, 3:]), corners)
                cd = np.linalg.norm(c1 - c0, axis=2).max(1)
                over = cd > thr
                if over.any():
                    return False, int(free[int(np.argmax(np.where(over, cd / thr, -1)))]), az
                if steps >= nquiet:
                    sp = scene._point_speeds()
                    if sp.max() < quiet_speed:
                        quiet = True
                        break
            if not quiet:
                return False, int(np.argmax(scene._point_speeds())), az
        return True, -1, None
    finally:
        scene.set_state(state0)


def mujoco_step(m, d, n):
    import mujoco
    mujoco.mj_step(m, d, nstep=int(n))


def _rest_check(objs, poses, cfg, n, seconds=0.5):
    """Rebuild the scene from settled poses and simulate `seconds`: (ok, index of the object that moved most or
    -1, None). Moved = corners beyond max(5 mm, 1 % of its size), or still moving at the end."""
    sc = sim.Scene(_placements([(a, poses[i], s) for i, (a, _, s) in enumerate(objs)]), friction=cfg['friction'])
    p0 = sc.poses()
    sc.step(int(round(seconds / sc.timestep)))
    p1 = sc.poses()
    if not np.isfinite(p1).all():
        return False, int(np.argmax(np.nan_to_num(sc._point_speeds(), nan=np.inf))), None
    cd = _corner_disp(sc, p0, p1) / np.maximum(0.005, 0.01 * sc.sizes)
    sp = sc._point_speeds()
    if cd.max() > 1.0:
        return False, int(np.argmax(cd)), None
    if sp.max() > 0.01:
        return False, int(np.argmax(sp)), None
    return True, -1, None


def _near_new(scene, n, alive_k, old_idx, poses, dist=0.02):
    """Indices j (into the k new objects) touching or within `dist` of any old object in old_idx."""
    out = set()
    try:
        c = scene.contacts()
        for a, b in zip(c.a, c.b):
            for o, q in ((a, b), (b, a)):
                if o in old_idx and q >= n:
                    out.add(int(q - n))
    except Exception:
        pass
    if out:
        return sorted(out)
    wc = scene._world_corners(poses)
    for i in old_idx:
        lo_i, hi_i = wc[i].min(0) - dist, wc[i].max(0) + dist
        for j in range(alive_k):
            lo_j, hi_j = wc[n + j].min(0), wc[n + j].max(0)
            if (lo_j <= hi_i).all() and (hi_j >= lo_i).all():
                out.add(j)
    return sorted(out)


def _masonry_task(task):
    """Settle a batch of new objects on the saved structure; drop members that end off their intended pose or
    push placed objects, then check the whole structure at the tilt bar (dropping the new object that moves
    first, or the new objects touching an old one that does). Returns a plain dict."""
    t0 = time.perf_counter()
    cfg = task['cfg']
    base, cands = task['base'], task['cands']
    n = len(base)
    alive = list(range(len(cands)))
    log, blame_old = [], []
    sim_time = 0.0
    try:
        for rnd in range(task.get('rounds', 4)):
            if not alive:
                break
            objs = base + [cands[i] for i in alive]
            k = len(alive)
            scene = sim.Scene(_placements(objs), friction=cfg['friction'])
            p0 = scene.poses()
            res, rested, why = settle_quasi(scene, cfg['settle_time'])
            sim_time += res.sim_time
            p1 = scene.poses()
            if res.blew_up or not np.isfinite(p1).all():
                log.append('blew up')
                sp = np.nan_to_num(scene._point_speeds(), nan=np.inf)
                j = int(np.argmax(sp))
                if j >= n:
                    alive.pop(j - n)
                    continue
                break
            cd = _corner_disp(scene, p0, p1)
            tol_old = np.maximum(0.01, cfg['move_tol_rel'] * scene.sizes[:n])
            tol_new = np.maximum(cfg.get('masonry_pose_tol', 0.02), cfg['pose_tol_rel'] * scene.sizes[n:])
            rot = np.array([np.degrees(sim._qangle(p0[n + j, 3:], p1[n + j, 3:])) for j in range(k)])
            bad = [j for j in range(k) if cd[n + j] > tol_new[j] or rot[j] > cfg.get('masonry_rot_tol', 8.0)]
            moved = [i for i in range(n) if cd[i] > tol_old[i]]
            if not rested and not bad:
                sp = scene._point_speeds()
                i = int(np.argmax(sp))
                if i >= n:
                    bad = [i - n]
                else:
                    moved = sorted(set(moved) | {i})
            if bad:
                log.append(f'new off pose x{len(bad)}')
                alive = [a for j, a in enumerate(alive) if j not in bad]
                continue
            if moved:
                near = _near_new(scene, n, k, set(moved), p1)
                log.append(f'old moved x{len(moved)}')
                if not near:
                    blame_old += moved
                    break
                alive = [a for j, a in enumerate(alive) if j not in near]
                continue
            thresh = None
            if cfg.get('tilt_thresh_rel', 0) > 0:
                thresh = cfg['tilt_thresh_rel'] * float(scene._world_corners(p1)[:, :, 2].max())
            if cfg['masonry_bar'] <= 0:
                # acceptance 'rest': no tilt check; the structure rebuilt from the settled poses must stay put
                ok, j, _ = _rest_check(objs, p1, cfg, n)
                az, sim_time = 'rest', sim_time + 0.5
            else:
                ok, j, az = tilt_bar(scene, cfg['masonry_bar'], thresh=thresh)
            if ok:
                # again on a fresh scene built from the settled poses (as verify() does): warm contacts can hold
                # a structure that a re-built one does not
                scene2 = sim.Scene(_placements([(a, p1[i], s) for i, (a, _, s) in enumerate(objs)]),
                                   friction=cfg['friction'])
                scene2.step(int(round(0.1 / scene2.timestep)))
                sim_time += 0.1
                if cfg['masonry_bar'] > 0:
                    ok, j, az = tilt_bar(scene2, cfg['masonry_bar'], thresh=thresh)
                if ok:
                    sup = scene2.support_graph()
                    return dict(ok=True, alive=alive, poses=p1, support=[sup[n + j].tolist() for j in range(k)],
                                log=log, rounds=rnd + 1, sim_time=sim_time, wall=time.perf_counter() - t0)
                az = f'{az} (fresh)'
            if j >= n:
                log.append(f'tilt: new moved at {az}')
                alive.pop(j - n)
                continue
            near = _near_new(scene, n, k, {j}, p1)
            log.append(f'tilt: old {j} moved at {az}')
            if not near:
                blame_old.append(j)
                break
            alive = [a for jj, a in enumerate(alive) if jj not in near]
        return dict(ok=False, log=log, blame_old=blame_old, sim_time=sim_time, wall=time.perf_counter() - t0)
    except Exception as e:
        return dict(ok=False, log=[f'error {type(e).__name__}: {e}'], tb=traceback.format_exc(), blame_old=[],
                    sim_time=sim_time, wall=time.perf_counter() - t0)


@dataclass
class MProp:
    """A masonry proposal (one view at scale s, x, y)."""
    vi: int
    s: float
    X: float
    Y: float
    drop: float
    pre: float
    gxz: float
    f3: float
    v3: float
    kind: str
    zbot: float = 0.0
    rank: float = 0.0           # pre minus the course term: the order in which proposals are tried

    @property
    def view(self):
        return _MV[self.vi]

    @property
    def key(self):
        """Tried-set key: same view and scale within ~1.5 cm (a failed proposal's near twins are skipped too)."""
        return (self.vi, round(self.s, 3), int(round(self.X / 0.015)), int(round(self.Y / 0.015)))

    def aabb(self):
        v = self.view
        return (self.X + self.s * v.lo[0], self.X + self.s * v.hi[0], self.Y + self.s * v.lo[1], self.Y + self.s * v.hi[1])

    def pose(self, gap):
        return np.r_[self.X, self.Y, self.drop + gap, self.view.quat]


class MasonryPlanner:
    """Search loop of the masonry strategy (target objective). Shares Grid / HeightMap / verification /
    outputs with Planner; see the section comment above."""

    def __init__(self, cfg: Config, target: Target, pool_ids, name='build', log=print):
        self.cfg = cfg
        self.target = target
        self.name = name
        self.log = log
        self.rng = np.random.default_rng(cfg.seed)
        self.grid = Grid(target)
        self.D = masonry_depth(cfg, target)
        self.vg = None
        global _VOL
        _VOL = None
        if getattr(target, 'volume', None) is not None:
            self.vg = VoxelGrid(target)
            _VOL = dict(C3=self.vg.C3, K3=self.vg.K3, origin=self.vg.origin, v=self.vg.v, nV=self.vg.nV)
            from scipy.ndimage import binary_dilation
            r = max(1, int(round(0.06 / self.vg.v)))           # centres up to 6 cm off the footprint
            fx, fy = np.nonzero(binary_dilation(self.vg.foot, iterations=r))
            self.vxy = np.c_[self.vg.origin[0] + (fx + 0.5) * self.vg.v, self.vg.origin[1] + (fy + 0.5) * self.vg.v]
            self.vfoot = (fx, fy)
        self.pool_ids = list(pool_ids)
        self.color = {}
        if cfg.prefer_color:
            self.color = {a: color_fraction(a, cfg.prefer_color) for a in self.pool_ids}
            top = sorted(self.color.items(), key=lambda kv: -kv[1])[:8]
            log(f'[masonry] prefer colour {cfg.prefer_color}: ' + ' '.join(f'{a}={c:.2f}' for a, c in top if c > 0))
        self.views = {}
        self.usable, self.max_size = list(self.pool_ids), 0.0     # set by load_views / size_limit
        self.filler, self.cap_add = False, 0                      # per run: filler phase, copy-cap relaxation
        self.last_props = 0
        self.banned = set()                    # placements removed by backtracking are not proposed again
        self.stats = dict(steps=[], n_prescored=0, n_physics=0, n_settle_ok=0, n_tilt=0, n_tilt_ok=0,
                          n_batches=0, n_batches_ok=0, n_objects_tried=0, n_objects_kept=0, backtracks=0)
        self._pool = None
        b = target.bbox()
        self.HT = max(b[3], 1e-3)
        self.xr = (b[0], b[1])
        self.ccum = _column_cumsum(self.grid.T)
        K = self.grid.K                        # per column: top of the keep-out (z), -inf where there is none
        rows = np.arange(K.shape[0])[:, None]
        self.ktop = np.where(K.any(0), self.grid.origin[1] + (np.where(K, rows, -1).max(0) + 1) * self.grid.px,
                             -np.inf)
        log(f'[masonry] slab depth D={self.D:.3f} m, target {b[1] - b[0]:.2f} x {b[3]:.2f} m, '
            f'bar {cfg.masonry_bar:.1f} deg')

    # -- workers (forked after the views are loaded, so they see _MV) ------------------------------
    def pool(self):
        if self._pool is None and self.cfg.workers > 1:
            import multiprocessing as mp
            self._pool = _make_pool(self.cfg.workers, maxtasksperchild=400)
        return self._pool

    def map(self, fn, tasks):
        if not tasks:
            return []
        p = self.pool()
        if p is None:
            return [fn(t) for t in tasks]
        return p.map(fn, tasks, chunksize=1)

    def close(self, hard=False):
        if self._pool is not None:
            p, self._pool = self._pool, None
            _stop_pool(p, hard)

    def load_views(self):
        global _MV
        t0 = time.time()
        m0 = self.cfg.masonry_min_margin

        def compute(args):
            missing = [a for a in args if not _masonry_view_path(a[0], a[1]).exists()]
            if len(missing) > 2 and self.cfg.workers > 1:
                p = _make_pool(min(self.cfg.workers, len(missing)))
                try:
                    p.map(_masonry_views_task, missing, chunksize=1)
                except BaseException:
                    _stop_pool(p, hard=True)
                    raise
                _stop_pool(p)
            return [_masonry_views_task(a) for a in args]
        res = compute([(a, m0) for a in self.pool_ids])
        # an asset without a rest pose of margin >= m0 (a shoe, a toy) may still have one of >= m0 / 2
        none = [aid for aid, vs, err in res if not vs and not err]
        if none and m0 > 2.0:
            res2 = {aid: (aid, vs, err) for aid, vs, err in compute([(a, 0.5 * m0) for a in none])}
            res = [res2.get(r[0], r) for r in res]
            got = [a for a in none if res2[a][1]]
            if got:
                self.log(f'[masonry] no rest pose with a >= {m0:g} deg margin, using >= {0.5 * m0:g} deg: '
                         + ' '.join(got))
        _MV = []
        errs = 0
        for aid, vs, err in res:
            if vs:
                self.views[aid] = list(range(len(_MV), len(_MV) + len(vs)))
                _MV.extend(vs)
            errs += bool(err)
            if err:
                self.log(f'[masonry] views {aid}: {err}')
        unused = [a for a in self.pool_ids if a not in self.views]
        if unused:
            self.log(f'[masonry] not used (no stable rest pose): {" ".join(unused)}')
        self.pool_ids = [a for a in self.pool_ids if a in self.views]
        self.log(f'[masonry] views: {len(self.views)} assets, {len(_MV)} views ({errs} errors) in {time.time() - t0:.1f}s')
        if not self.pool_ids:
            self.log('[masonry] no pool asset has a stable rest pose: nothing can be placed')
        self.size_limit()

    def size_limit(self):
        """Granularity: the largest x-z extent of a placement is masonry_max_size x the larger target dimension
        (width or height, so tall narrow targets work too), raised so that the 3 smallest assets always fit;
        sets self.max_size and self.usable (assets with a view within the limit at scale_min)."""
        cfg = self.cfg
        def size(vw):                                   # volumetric targets: the y extent counts too
            return max(vw.hi[0] - vw.lo[0], vw.tall) if self.vg is None else max(vw.hi[0] - vw.lo[0],
                                                                                  vw.hi[1] - vw.lo[1], vw.tall)
        ext = {a: cfg.scale_min * min(size(_MV[vi]) for vi in self.views[a]) for a in self.pool_ids}
        self.max_size, self.usable = 0.0, list(self.pool_ids)
        frac = cfg.masonry_max_size if self.vg is None else cfg.masonry_max_size_3d
        if frac <= 0 or not ext:
            if self.vg is not None:
                self.log(f'[masonry] volumetric target: no size limit ({len(self.pool_ids)} assets usable)')
            return
        b = self.target.bbox()
        dim = max(b[1] - b[0], b[3] - b[2])
        if self.vg is not None:
            b3 = self.target.bbox3()
            dim = max(b3[1] - b3[0], b3[3] - b3[2], b3[5] - b3[4])
        L0 = frac * dim
        k = min(3, len(ext))
        floor = sorted(ext.values())[k - 1] * 1.001
        L = max(L0, floor)
        self.max_size = L
        self.usable = [a for a in self.pool_ids if ext[a] <= L]
        out = [a for a in self.pool_ids if ext[a] > L]
        self.log(f'[masonry] size limit {L:.3f} m ({frac:g} x {dim:.2f} m'
                 + (f', raised from {L0:.3f} m so that the {k} smallest assets fit' if L > L0 else '') + f'): '
                 f'{len(self.usable)} of {len(self.pool_ids)} assets fit'
                 + (f'; too large: {" ".join(out)}' if out and len(out) <= 12 else ''))

    def make_hm(self):
        x0, x1 = self.xr
        cell = float(np.clip(self.target.pixel_size / 2, 0.003, 0.01))
        h = 0.5 * self.D + 0.4
        return HeightMap(x0 - 0.6, x1 + 0.6, -h, h, cell)

    # -- context -----------------------------------------------------------------------------------
    def context(self, st):
        cfg, g = self.cfg, self.grid
        S = st.S
        val = np.where(g.T & ~S, cfg.w_in, 0.0) - np.where(~g.T & ~S & ~g.K, cfg.w_out, 0.0) \
            - np.where(g.K & ~S, cfg.w_keep, 0.0)
        val = np.pad(val, 1, constant_values=-cfg.w_out)
        val[0, :] = -cfg.w_keep
        nK = float(g.K.sum())
        keep_map, keep_budget = None, None
        if nK > 0:
            keep_map = np.pad((g.K & ~S).astype(np.float32), 1)
            keep_budget = max(0.0, cfg.max_keep * nK - float((g.K & S).sum()))
        xe, ye = self.edges(st)
        scales = np.exp(np.linspace(np.log(cfg.scale_min), np.log(cfg.scale_max), cfg.n_scales)) \
            if cfg.n_scales > 1 and cfg.scale_max > cfg.scale_min else np.array([cfg.scale_min])
        return dict(hm=st.hm, grid=g, value=val, keep_map=keep_map, keep_budget=keep_budget, ccum=self.ccum, ktop=self.ktop,
                    D=self.D, ytol=0.03, xr=self.xr, HT=self.HT, dx=cfg.masonry_dx, xedges=xe, yedges=ye,
                    scales=scales, area_m2=g.area_T * g.px * g.px, min_pre=5e-4,
                    max_size=self.max_size, top_floor=cfg.masonry_top_floor if self.filler else 0.0,
                    scale_pen=0.004 if len(scales) > 1 else 0.0, vol=self.vol_ctx(),
                    w=dict(fill3d=cfg.w_fill3d, void=cfg.w_void, low=cfg.w_low, top=cfg.w_top, out3d=cfg.w_out3d,
                           keep3d=cfg.w_keep3d))

    def vol_ctx(self):
        """Volumetric target: candidate centres for this step, a grid of step masonry_dxy (random phase) over the
        footprint dilated by 6 cm (the voxel arrays themselves reach the workers as the global _VOL)."""
        if self.vg is None:
            return None
        k = max(1, int(round(self.cfg.masonry_dxy / self.vg.v)))
        fx, fy = self.vfoot
        px, py = self.rng.integers(k), self.rng.integers(k)
        sel = ((fx + px) % k == 0) & ((fy + py) % k == 0)
        return dict(xy=self.vxy[sel])

    def edges(self, st):
        """x positions of vertical faces (placed objects' bbox faces, target and keep-out boundaries) and the
        y positions of placed objects' front / back faces (rounded, unique)."""
        g = self.grid
        xs = []
        for M in (g.T, g.K):
            if M.any():
                dcol = np.diff(M.astype(np.int8), axis=1)
                ixs = np.unique(np.nonzero(dcol)[1])
                xs += list(g.origin[0] + (ixs + 1) * g.px)
        xs = np.unique(np.round(np.array(xs) / 0.01) * 0.01) if xs else np.zeros(0)
        ox, fy, by = [], [], []
        for a, p, s in st.objs:
            V = np.concatenate([V for _, _, V in world_planes(a, p, s)])
            lo, hi = V.min(0), V.max(0)
            ox += [lo[0], hi[0]]
            fy.append(lo[1])
            by.append(hi[1])
        ox = np.unique(np.round(np.array(ox) / 0.004) * 0.004) if ox else np.zeros(0)
        ye =(np.unique(np.round(np.array(by) / 0.004) * 0.004) if by else np.zeros(0),     # back faces: flush behind
              np.unique(np.round(np.array(fy) / 0.004) * 0.004) if fy else np.zeros(0))     # front faces: flush in front
        return np.unique(np.r_[xs, ox]), ye

    # -- proposals -----------------------------------------------------------------------------------
    def propose(self, st, ctx, tried, step):
        cfg = self.cfg
        counts = self.counts(st)
        cap = self.cap(len(st.objs))
        aids = [a for a in self.pool_ids if counts.get(a, 0) < cap]       # variety: assets at their cap rest
        if len(aids) > cfg.assets_per_step:
            aids = list(self.rng.choice(aids, cfg.assets_per_step, replace=False))
        vidx = [vi for a in aids for vi in self.views[a]]
        if not vidx:
            return [], 0
        self.rng.shuffle(vidx)
        nt = max(1, min(len(vidx), 2 * max(cfg.workers, 1)))
        tasks = [dict(views=list(c), ctx=ctx, seed=int(self.rng.integers(1 << 30)), top=600)
                 for c in np.array_split(np.array(vidx, int), nt) if len(c)]
        res = self.map(_masonry_prescore_task, tasks)
        n_combos = sum(r['n_combos'] for r in res)
        cols = {k: np.concatenate([r[k] for r in res]) for k in ('vi', 'S', 'X', 'Y', 'drop', 'pre', 'gxz', 'f3', 'v3',
                                                                'zbot', 'kind')}
        if not len(cols['pre']):
            return [], n_combos
        # courses: lowest first. Rank = pre - w_low x (bottom height above the reference) / target height, the
        # reference being the lowest bottom among proposals worth >= 25 % of the best (so one low scrap does not
        # push everything else down; anything below it gets no bonus)
        good = cols['pre'] >= 0.25 * cols['pre'].max()
        zref = float(cols['zbot'][good].min())
        rank = cols['pre'] - cfg.w_low * np.maximum(cols['zbot'] - zref, 0.0) / self.HT
        if cfg.w_repeat > 0 and counts:                  # diminishing return on copies of one asset
            rep = np.array([counts.get(_MV[int(vi)].asset_id, 0) for vi in cols['vi']], float)
            rank = np.where(rank > 0, rank / (1.0 + cfg.w_repeat * rep), rank)
        if self.color:                                   # colour preference: rank + w_color x colour x volume filled
            col = np.array([self.color.get(_MV[int(vi)].asset_id, 0.0) for vi in cols['vi']], float)
            rank = rank + cfg.w_color * col * np.maximum(cols['f3'], 0.0)
        order = np.argsort(-rank)
        props, seen = [], set()
        for i in order:
            p = MProp(int(cols['vi'][i]), float(cols['S'][i]), float(cols['X'][i]), float(cols['Y'][i]),
                      float(cols['drop'][i]), float(cols['pre'][i]), float(cols['gxz'][i]), float(cols['f3'][i]),
                      float(cols['v3'][i]), 'edge' if cols['kind'][i] else 'grid', float(cols['zbot'][i]),
                      float(rank[i]))
            if p.key in tried or p.key in self.banned:
                continue
            dk =(p.vi, round(p.s, 3), int(round(p.X / 0.01)), int(round(p.Y / 0.01)))
            if dk in seen:
                continue
            seen.add(dk)
            props.append(p)
            if len(props) >= 1500:
                break
        return props, n_combos

    def batches(self, st, props, n_batches):
        """Batches of non-overlapping proposals (xy bboxes >= 4 mm apart): batch b starts from the b-th best
        proposal by rank (preferring distinct assets / places as anchors) and adds the best-ranked compatible ones
        in the same course (bottom at most 0.6 x the anchor's height above the anchor's; some rank noise for
        b > 0). Proposals are first checked with the exact drop on the height map."""
        cfg = self.cfg
        pool, checked = [], 0
        for p in props:
            if len(pool) >= 12 * cfg.masonry_batch + n_batches or checked >= 400:
                break
            checked += 1
            v = p.view
            d = st.hm.exact_drop(v.asset_id, v.quat, p.s, p.X, p.Y)
            if np.isfinite(d) and d > p.drop + 0.005:
                continue                                  # it would rest on something the samples missed
            if np.isfinite(d):
                p.drop = max(p.drop, d)
            pool.append(p)
        if not pool:
            return []
        boxes = np.array([p.aabb() for p in pool])
        rank = np.array([p.rank for p in pool])
        zb = np.array([p.zbot for p in pool])
        band = np.array([0.02 + 0.6 * p.s * p.view.tall for p in pool])
        spread = float(np.std(rank)) if len(rank) > 1 else 0.0
        gap = 0.004

        def compatible(i, sel):
            b = boxes[i]
            for j in sel:
                c = boxes[j]
                if b[0] < c[1] + gap and c[0] < b[1] + gap and b[2] < c[3] + gap and c[2] < b[3] + gap:
                    return False
            return True
        anchors, used = [], set()
        for i in range(len(pool)):                         # distinct (asset, rounded place) anchors first
            k = (pool[i].view.asset_id, int(round(pool[i].X / 0.05)), int(round(pool[i].Y / 0.05)))
            if k not in used:
                used.add(k)
                anchors.append(i)
            if len(anchors) >= n_batches:
                break
        for i in range(len(pool)):
            if len(anchors) >= n_batches:
                break
            if i not in anchors:
                anchors.append(i)
        counts = self.counts(st)
        cap = self.cap(len(st.objs))
        aid = [p.view.asset_id for p in pool]
        out, sigs = [], set()
        for b, a in enumerate(anchors):
            sc = rank + (0.0 if b == 0 else 0.3 * spread) * self.rng.standard_normal(len(rank))
            sel = [a]
            used = {aid[a]: counts.get(aid[a], 0) + 1}
            for i in np.argsort(-sc):
                if len(sel) >= cfg.masonry_batch:
                    break
                if i == a or zb[i] > zb[a] + band[a]:
                    continue
                if used.get(aid[i], counts.get(aid[i], 0)) >= cap:
                    continue
                if compatible(i, sel):
                    sel.append(int(i))
                    used[aid[i]] = used.get(aid[i], counts.get(aid[i], 0)) + 1
            sig = tuple(sorted(sel))
            if sig in sigs:
                continue
            sigs.add(sig)
            out.append([pool[i] for i in sel])
        return out

    def merge_batches(self, st, base, best_c, oks, cd, gap, rec):
        """Add other batches that passed on their own and whose xy footprints are >= 5 mm from everything already merged (and
        keep within the copy cap), then settle and check the union in one more physics task. Returns the union
        if it passes and scores higher than the best batch alone, else the best batch."""
        cfg = self.cfg
        score0, bt0, r0, mem0 = best_c

        def apart(b, c, g=0.005):
            return b[0] >= c[1] + g or c[0] >= b[1] + g or b[2] >= c[3] + g or c[2] >= b[3] + g
        counts = self.counts(st)
        cap = self.cap(len(st.objs) + len(mem0))
        used = dict(counts)
        for p in mem0:
            used[p.view.asset_id] = used.get(p.view.asset_id, 0) + 1
        merged, boxes, n_src = list(mem0), [p.aabb() for p in mem0], 1
        for sc_, bt_, r_, mem_ in sorted(oks, key=lambda t: -t[0]):
            if bt_ is bt0:
                continue
            bx = [p.aabb() for p in mem_]
            if not all(apart(b, c) for b in bx for c in boxes):
                continue
            add = {}
            for p in mem_:
                add[p.view.asset_id] = add.get(p.view.asset_id, 0) + 1
            if any(used.get(a, 0) + k > cap for a, k in add.items()):
                continue
            for a, k in add.items():
                used[a] = used.get(a, 0) + k
            merged += mem_
            boxes += bx
            n_src += 1
        if n_src == 1:
            return best_c
        t = time.time()
        rj = self.map(_masonry_task, [dict(base=base, cfg=cd,
                                          cands=[(p.view.asset_id, p.pose(gap + 0.001 * p.s), p.s) for p in merged])])[0]
        rec['t_merge'] = time.time() - t
        self.stats['n_physics'] += 1
        if not rj['ok']:
            rec['merge'] = f'{n_src} batches: failed'
            return best_c
        memj = [merged[j] for j in rj['alive']]
        newj = [(p.view.asset_id, rj['poses'][len(base) + j], p.s) for j, p in enumerate(memj)]
        sj, kv = self.batch_value(st, newj, memj)
        if kv > cfg.max_keep:
            rec['merge'] = f'{n_src} batches: keep-out'
            return best_c
        if sj <= score0 or len(memj) <= len(mem0):
            rec['merge'] = f'{n_src} batches: no gain'
            return best_c
        rec['merge'] = f'{n_src} batches: {len(memj)} objects'
        return (sj, merged, rj, memj)

    # -- state helpers -------------------------------------------------------------------------------
    def batch_value(self, st, new, mem):
        """(value, keep-out violation) of adding the settled objects `new` (proposals `mem`) to state st.
        2D target: actual x-z gain on the settled silhouette + slab volume filled - trapped. Volumetric: the
        change in J (geo_score3) with the new objects' voxels and silhouettes added to the state's."""
        cfg = self.cfg
        cb = cfg.w_color * sum(self.color.get(_MV[p.vi].asset_id, 0.0) * max(p.f3, 0.0) for p in mem) \
            if self.color else 0.0
        if self.vg is None:
            m = self.grid.metrics(st.S | self.grid.silhouette(new))
            extra = sum(cfg.w_fill3d * p.f3 - cfg.w_void * p.v3 for p in mem)
            return geo_score(m, cfg) - st.geo + extra + cb, m['keep_out_violation']
        I = self.vg.voxels_of(new)
        occ = st.occ.copy()
        occ[I[:, 0], I[:, 1], I[:, 2]] = True
        views = [a | b for a, b in zip(st.views, self.vg.views_of(I))]
        m, _ = self.vg.metrics(occ, views)
        return geo_score3(m, cfg) - st.J + cb, m['keep_out_3d']

    def score_objs(self, objs):
        """(metrics, J) of a list of objects, as for a search state (used to rank verification candidates)."""
        m = self.grid.metrics(self.grid.silhouette(objs)) if objs else self.grid.metrics(np.zeros(self.grid.shape, bool))
        if self.vg is None:
            return m, geo_score(m, self.cfg)
        m3, _ = self.vg.metrics(self.vg.occupancy(objs))
        m.update(m3)
        return m, geo_score3(m3, self.cfg)

    def cap(self, n_objs):
        """Max copies of one asset with n_objs placed: max(2, share x n_objs) + cap_add, share = masonry_max_share
        raised to 1.5 / n for small pools, n = the assets that can be placed at all (a stable rest pose within the
        size limit); cap_add grows when the cap would stop a run (see relax and _search_once)."""
        sh = self.cfg.masonry_max_share
        if sh <= 0:
            return 1 << 30
        sh = max(sh, 1.5 / max(len(self.usable), 1))
        return max(2, int(math.floor(sh * n_objs + 1e-9))) + self.cap_add

    def relax(self, st):
        """Called when a run has stalled for `patience` steps, before it stops: first the filler phase (objects
        with non-flat tops at a reduced charge, e.g. shoes and toys in the top course and in gaps), then, while the
        copy cap binds (an asset is at the cap and either fewer than max(3, usable / 3) assets are below it or the
        last step had fewer proposals than its batches could take), one more copy per asset. True if relaxed."""
        cfg = self.cfg
        if not self.filler and cfg.masonry_top_floor > 0:
            self.filler = True
            self.log('[masonry] stalled: filler phase (objects with non-flat tops allowed at a reduced charge)')
            return True
        if cfg.masonry_cap_fallback and cfg.masonry_max_share > 0:
            n, c = len(st.objs), self.counts(st)
            cap = self.cap(n)
            free = sum(1 for a in self.usable if c.get(a, 0) < cap)
            at_cap = any(c.get(a, 0) >= cap for a in self.usable)
            short = self.last_props < max(cfg.workers, 1) * cfg.masonry_batch
            if cap <= n and at_cap and (free < max(3, math.ceil(len(self.usable) / 3)) or short):
                self.cap_add += 1
                self.log(f'[masonry] stalled with {free} assets below the copy cap: cap raised to {self.cap(n)}')
                return True
        return False

    @staticmethod
    def counts(st):
        c = {}
        for a, _, _ in st.objs:
            c[a] = c.get(a, 0) + 1
        return c

    @staticmethod
    def is_leaf(objs, j):
        """Nothing rests on object j: no other object overlaps its xy box (shrunk 5 mm) from above its top."""
        boxes = []
        for a, p, s in objs:
            V = np.concatenate([V for _, _, V in world_planes(a, p, s)])
            boxes.append((V.min(0), V.max(0)))
        lo, hi = boxes[j]
        for i, (lo2, hi2) in enumerate(boxes):
            if i == j:
                continue
            if lo2[2] >= hi[2] - 0.01 and lo2[0] < hi[0] - 0.005 and hi2[0] > lo[0] + 0.005 and \
                    lo2[1] < hi[1] - 0.005 and hi2[1] > lo[1] + 0.005:
                return False
        return True

    def make_state(self, objs, info):
        """State from settled objects; J = x-z geometry score + 0.25 x slab volume filled (pre-score terms), so
        objects that only thicken the wall still count as progress."""
        st = State(objs=list(objs), info=list(info))
        st.S = self.grid.silhouette(objs) if objs else np.zeros(self.grid.shape, bool)
        m = self.grid.metrics(st.S)
        st.metrics = m
        st.geo = geo_score(m, self.cfg)
        st.J = st.geo + 0.25 * sum(float(inf.get('fill3d', 0.0)) for inf in info)
        if self.vg is not None:                      # volumetric: J from the 3D fit and the 9 silhouettes
            st.occ = self.vg.occupancy(objs)
            m3, st.views = self.vg.metrics(st.occ)
            m.update(m3)
            st.geo = st.J = geo_score3(m3, self.cfg)
        hm = self.make_hm()
        for a, p, s in objs:
            hm.add_object(a, p, s)
        st.hm = hm
        st.H = structure_height(objs) if objs else 0.0
        return st

    # -- search --------------------------------------------------------------------------------------
    def search(self):
        """Runs from scratch while the time budget lasts (at most 1 + masonry_restarts); the random draws (asset
        subsets, x grid phase, batch rank noise) differ between runs. Returns the best final state by J."""
        cfg = self.cfg
        t0 = time.time()
        best, runs = None, []
        self.run_states = []
        self._gbest = None
        while True:
            self.banned = set()
            b = self._search_once(t0, len(runs))
            self.run_states.append(b)
            m = b.metrics or {}
            runs.append(dict(J=b.J, n_objects=len(b.objs), iou=m.get('iou', 0.0), t_end=time.time() - t0))
            self.log(f'[masonry] run {len(runs) - 1}: J={b.J:.4f} iou={m.get("iou", 0):.3f} n={len(b.objs)} '
                     f't={time.time() - t0:.0f}s')
            if best is None or b.J > best.J:
                best = b
            if len(runs) > cfg.masonry_restarts or time.time() - t0 > cfg.time_budget - 2.0:
                break
        self.stats['runs'] = runs
        self.stats['search_s'] = time.time() - t0
        self.log(f'[masonry] best of {len(runs)} runs: J={best.J:.4f}')
        return best

    def _search_once(self, t0, run_idx):
        cfg = self.cfg
        self.filler, self.cap_add = False, 0
        st = self.make_state([], [])
        best = st
        history = []
        tried = set()
        stall, step = 0, 0
        while True:
            if len(st.objs) >= cfg.masonry_max_objects:
                self.log('[masonry] object budget reached')
                break
            if time.time() - t0 > cfg.time_budget:
                self.log('[masonry] time budget reached')
                break
            ts = time.time()
            rec = dict(run=run_idx, step=step, n_objs_before=len(st.objs))
            ctx = self.context(st)
            props, n_combos = self.propose(st, ctx, tried, step)
            # fallbacks when nothing scores > 0 (e.g. a pool of rounded things, whose tops are charged the target
            # volume above them, with the few flat-topped assets at their cap): the filler phase (non-flat tops at
            # a reduced charge) for the rest of the run, then the copy cap raised just enough to free an asset
            if not props and cfg.masonry_top_floor > 0 and not self.filler:
                self.filler = True
                ctx = self.context(st)
                props, n2 = self.propose(st, ctx, tried, step)
                n_combos += n2
                rec['fallback'] = 'filler'
            if not props and cfg.masonry_cap_fallback and cfg.masonry_max_share > 0:
                n = len(st.objs)
                while not props:
                    c = self.counts(st)
                    over = [c.get(a, 0) for a in self.usable if c.get(a, 0) >= self.cap(n)]
                    if not over:
                        break
                    self.cap_add += min(over) + 1 - self.cap(n)
                    props, n2 = self.propose(st, ctx, tried, step)
                    n_combos += n2
                    rec['fallback'] = f'cap {self.cap(n)}'
            rec['n_combos'] = n_combos
            rec['n_props'] = self.last_props = len(props)
            rec['t_propose'] = time.time() - ts
            self.stats['n_prescored'] += n_combos
            if not props:
                self.log('[masonry] no proposal with a positive score: stop')
                self.stats['steps'].append(rec)
                break
            batches = self.batches(st, props, max(cfg.workers, 1))
            gap = 0.003
            base = [(a, np.asarray(p, float), s) for a, p, s in st.objs]
            cd = asdict_cfg(cfg)
            tasks = [dict(base=base, cands=[(p.view.asset_id, p.pose(gap + 0.001 * p.s), p.s) for p in bt], cfg=cd)
                     for bt in batches]
            tp = time.time()
            res = self.map(_masonry_task, tasks)
            rec['t_physics'] = time.time() - tp
            rec['n_batches'] = len(tasks)
            self.stats['n_batches'] += len(tasks)
            self.stats['n_physics'] += len(tasks)
            self.stats['n_objects_tried'] += sum(len(b) for b in batches)
            reasons, blame = {}, {}
            best_c, oks = None, []
            for bt, r in zip(batches, res):
                if r.get('tb'):
                    self.log(r['tb'])
                for L in r.get('log', []):
                    kk = L.split(' at ')[0].split(' x')[0]
                    kk = 'tilt: old moved' if kk.startswith('tilt: old') else kk
                    reasons[kk] = reasons.get(kk, 0) + 1
                for j in r.get('blame_old', []):
                    blame[j] = blame.get(j, 0) + 1
                if not r['ok']:
                    continue
                self.stats['n_batches_ok'] += 1
                mem = [bt[j] for j in r['alive']]
                new = [(p.view.asset_id, r['poses'][len(base) + j], p.s) for j, p in enumerate(mem)]
                score, kv = self.batch_value(st, new, mem)
                if kv > cfg.max_keep:
                    reasons['keep-out'] = reasons.get('keep-out', 0) + 1
                    continue
                if score <= 1e-5:
                    reasons['no gain'] = reasons.get('no gain', 0) + 1
                    continue
                oks.append((score, bt, r, mem))
                if best_c is None or score > best_c[0]:
                    best_c = (score, bt, r, mem)
            rec['reject_reasons'] = reasons
            if best_c is not None and cfg.masonry_merge and len(oks) > 1:
                best_c = self.merge_batches(st, base, best_c, oks, cd, gap, rec)
            if best_c is not None:
                score, bt, r, mem = best_c
                poses = r['poses']
                objs = [(a, poses[i], s) for i, (a, _, s) in enumerate(base)]
                info = list(st.info)
                for j, p in enumerate(mem):
                    v = p.view
                    objs.append((v.asset_id, poses[len(base) + j], p.s))
                    info.append(dict(asset_id=v.asset_id, category=v.category, scale_mult=p.s, pose_idx=v.pose_idx,
                                     yaw=v.yaw, intended=p.pose(gap).tolist(), kind=p.kind, pre_score=p.pre,
                                     gain_xz=p.gxz, fill3d=p.f3, void3d=p.v3, run=run_idx, step=step, batch=step,
                                     support=r['support'][j], rest_margin_deg=v.margin, key=list(p.key)))
                history = (history + [(st, set(tried))])[-4:]
                st = self.make_state(objs, info)
                st.min_tilt = cfg.masonry_bar
                tried = set()
                stall = 0
                if st.J > best.J + 1e-6:
                    best = st
                if self._gbest is None or st.J > self._gbest.J:
                    self._gbest = st
                pr = getattr(self, 'progress', None)
                if pr is not None:
                    g = self._gbest
                    pr.write('searching', g.objs, g.metrics, None,
                             f'run {run_idx} step {step}: best {len(g.objs)} objects, current run {len(st.objs)}')
                rec.update(accepted=True, n_added=len(mem), batch_rounds=r['rounds'], score=score,
                           added=[p.view.asset_id.replace('scan_', '') + f'@{p.X:+.2f},{p.Y:+.2f}' for p in mem])
                self.stats['n_objects_kept'] += len(mem)
            else:
                for bt in batches:
                    for p in bt:
                        tried.add(p.key)
                stall += 1
                rec.update(accepted=False, n_added=0)
                # an old object that fails the tilt check for most batches vetoes everything: remove it if nothing
                # rests on it, else undo the last batch (bounded)
                if blame and self.stats['backtracks'] < 12:
                    j, cnt = max(blame.items(), key=lambda t: t[1])
                    if cnt >= max(2, len(batches) // 3):
                        if self.is_leaf(st.objs, j):
                            if st.info[j].get('key'):
                                self.banned.add(tuple(st.info[j]['key']))
                            objs = [o for i, o in enumerate(st.objs) if i != j]
                            info = [o for i, o in enumerate(st.info) if i != j]
                            st = self.make_state(objs, info)
                            tried = set()
                            self.log(f'[masonry] backtrack: removed object {j} (blamed by {cnt} batches)')
                        elif history:
                            prev, tried = history.pop()
                            for inf in st.info[len(prev.info):]:
                                if inf.get('key'):
                                    self.banned.add(tuple(inf['key']))
                            st, tried = prev, set(tried)
                            self.log(f'[masonry] backtrack: undid the last batch (object {j} blamed by {cnt})')
                        self.stats['backtracks'] += 1
                        stall = max(0, stall - 1)
            rec['t_total'] = time.time() - ts
            rec['n_objs'] = len(st.objs)
            rec['best_J'] = best.J
            self.stats['steps'].append(rec)
            m = st.metrics
            self.log(f'[masonry] {run_idx}.{step:<3d} objs={len(st.objs):3d} (+{rec["n_added"]}) J={st.J:.4f} '
                     f'iou={m.get("iou", 0):.3f} cov={m.get("coverage", 0):.3f} out={m.get("outside_frac", 0):.3f} '
                     f'keep={m.get("keep_out_violation", 0):.3f} H={st.H:.2f} | combos={n_combos} props={len(props)} '
                     f'batches={len(tasks)} ok={sum(r["ok"] for r in res)} prop {rec["t_propose"]:.1f}s '
                     f'phys {rec["t_physics"]:.1f}s t={time.time() - t0:.0f}s'
                     + ('' if rec['accepted'] else f' (stall {stall})') + f' {reasons}'
                     + (f' [fallback: {rec["fallback"]}]' if rec.get('fallback') else '')
                     + (' ' + ' '.join(rec['added']) if rec.get('added') else ''))
            step += 1
            if stall >= cfg.patience:
                if self.relax(st):
                    stall = cfg.patience // 2
                    continue
                self.log('[masonry] no batch passed for `patience` steps: stop')
                break
        if best is not st and st.J >= best.J - 1e-9:
            best = st
        return best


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
        thresh = cfg.tilt_thresh_rel * structure_height(objs) if cfg.tilt_thresh_rel > 0 else None
        tr = scene2.tilt_test(n_dirs=8, max_deg=45.0, iters=5, thresh=thresh)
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


def verify_with_rollback_masonry(objs, cfg, log=print, max_remove=6):
    """verify_with_rollback for masonry builds, where the object that fails the tilt test is usually not the
    last one placed: while the verified structure is below min_tilt, remove the object that moved first in the
    failing directions if nothing rests on it (else the last placed one), up to max_remove times. A structure
    that does not settle falls back to verify_with_rollback. Returns (objs, verify dict, n removed, kept indices)."""
    keep = list(range(len(objs)))
    v = verify(objs, cfg)
    log(f'[verify] {len(objs)} objects: ok={v["ok"]} rested={v["rested"]} sim={v["sim_time"]:.1f}s '
        f'max_disp={v["max_disp"] * 100:.2f}cm' + (f' min_tilt={min(v["tilt"]):.2f}' if v['ok'] else ''))
    if not v['ok']:
        vobjs, v, popped = verify_with_rollback(objs, cfg, log)
        return vobjs, v, popped, list(range(len(vobjs)))
    first = v
    for r in range(max_remove + 1):
        if min(v['tilt']) >= cfg.min_tilt:
            v['tilt_ok'] = True
            v['objects_removed_for_tilt'] = r
            return [objs[i] for i in keep], v, 0, keep
        if r == max_remove:
            break
        cur = [objs[i] for i in keep]
        movers = [int(f) for t, f in zip(v['tilt'], v['tilt_first']) if t < cfg.min_tilt and 0 <= f < len(cur)]
        leaves = [j for j in dict.fromkeys(movers) if MasonryPlanner.is_leaf(cur, j)]
        j = max(leaves, key=movers.count) if leaves else len(cur) - 1
        trial = keep[:j] + keep[j + 1:]
        v2 = verify([objs[i] for i in trial], cfg)
        log(f'[verify] tilt {min(v["tilt"]):.2f} < {cfg.min_tilt}: removed object {keep[j]} '
            f'({"first mover" if leaves else "last placed"}): ok={v2["ok"]}' +
            (f' min_tilt={min(v2["tilt"]):.2f}' if v2['ok'] else ''))
        if not v2['ok']:
            break
        keep, v = trial, v2
    first['tilt_ok'] = False
    first['objects_removed_for_tilt'] = 0
    return list(objs), first, 0, list(range(len(objs)))


def _verify_masonry_task(args):
    objs, cfg, max_remove = args
    logs = []
    try:
        vobjs, v, popped, keep = verify_with_rollback_masonry(objs, cfg, logs.append, max_remove=max_remove)
        return dict(keep=keep, v=v, popped=popped, log=logs)
    except Exception:
        return dict(keep=None, v=dict(ok=False), popped=0, log=logs + [traceback.format_exc()])


def verify_masonry_candidates(states, cfg, grid, log=print, max_full=6, n_prefix=5, scorer=None):
    """Verify in parallel the final states of the best masonry runs (verify_with_rollback_masonry) and, for the
    best two, the states after each of their last n_prefix batches (rollback limited to 2 removals); return
    (state, (objs, verify dict, popped, kept indices)) for the best verified geometry score among candidates
    meeting min_tilt (else the best verified at all). scorer(objs) -> (metrics, score) replaces the x-z
    geometry score (volumetric targets)."""
    if scorer is None:
        def scorer(objs):
            m_ = grid.metrics(grid.silhouette(objs))
            return m_, geo_score(m_, cfg)
    seen, full = set(), []
    for st in sorted([s for s in states if s.objs], key=lambda s: -s.J):
        sig = (len(st.objs), round(st.J, 6))
        if sig not in seen:
            seen.add(sig)
            full.append(st)
    cap = max(1, min(cfg.workers, 16))
    cands = [(st, 6) for st in full[:min(max_full, cap)]]
    for st in full[:2]:
        steps = [inf.get('step') for inf in st.info]
        ends = [k for k in range(1, len(steps)) if steps[k] != steps[k - 1]][::-1][:n_prefix]
        for k in ends:
            if len(cands) >= cap:
                break
            m, sc_ = scorer(st.objs[:k])
            cands.append((State(objs=st.objs[:k], info=st.info[:k], metrics=m, min_tilt=st.min_tilt,
                                J=sc_ + (0.0 if 'iou_3d' in m else
                                         0.25 * sum(float(i.get('fill3d', 0.0)) for i in st.info[:k])),
                                H=structure_height(st.objs[:k])), 2))
    tasks = [([(a, np.asarray(p, float), s) for a, p, s in st.objs], cfg, mr) for st, mr in cands]
    cands = [st for st, _ in cands]
    if len(tasks) > 1 and cfg.workers > 1:
        pool = _make_pool(min(len(tasks), cfg.workers))
        try:
            res = pool.map(_verify_masonry_task, tasks, chunksize=1)
        except BaseException:
            _stop_pool(pool, hard=True)
            raise
        _stop_pool(pool)
    else:
        res = [_verify_masonry_task(t) for t in tasks]
    best_i, best_key = None, None
    for i, (st, r) in enumerate(zip(cands, res)):
        v = r['v']
        if not v.get('ok') or r['keep'] is None:
            log(f'[verify] candidate {i} (J={st.J:.4f}, {len(st.objs)} objects): not verified')
            continue
        fobjs = [(st.objs[k][0], v['poses'][j], st.objs[k][2]) for j, k in enumerate(r['keep'])]
        m, sc_ = scorer(fobjs)
        key = (bool(v.get('tilt_ok')), sc_)
        log(f'[verify] candidate {i} (J={st.J:.4f}, {len(st.objs)} objects): {len(r["keep"])} kept, '
            f'min_tilt={min(v["tilt"]):.2f}, iou={m["iou"]:.3f}'
            + (f', iou_3d={m["iou_3d"]:.3f}, views={m["iou_mean_views"]:.3f}' if 'iou_3d' in m else ''))
        if best_key is None or key > best_key:
            best_i, best_key = i, key
    if best_i is None:
        st = cands[0]
        objs = [(a, np.asarray(p, float), s) for a, p, s in st.objs]
        vobjs, v, popped = verify_with_rollback(objs, cfg, log)
        return st, (vobjs, v, popped, list(range(len(vobjs))))
    st, r = cands[best_i], res[best_i]
    for L in r['log']:
        log(L)
    log(f'[verify] using candidate {best_i}')
    return st, ([st.objs[k] for k in r['keep']], r['v'], r['popped'], r['keep'])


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
    if target is not None and getattr(target, 'volume', None) is not None:
        save_volume_outputs(out_dir, objs, target, cfg, log)
    if cfg.gif:
        try:
            save_build_gif(out_dir / 'build.gif', objs, info, front_cam, cfg)
        except Exception as e:
            log(f'[render] gif failed: {e}')


def save_volume_outputs(out_dir, objs, target, cfg, log=print, n_frames=36, size=(480, 360)):
    """Volumetric targets: top.png (orthographic, straight down), turntable.gif (orbit of the final structure,
    n_frames) and views.png (structure vs target silhouettes from azimuths 0 / 45 / 90 / 135 and the top)."""
    out_dir = Path(out_dir)
    vg = VoxelGrid(target)
    try:
        save_views_png(out_dir / 'views.png', objs, target, vg)
    except Exception:
        log('[render] views.png failed:\n' + traceback.format_exc())
    pts = np.concatenate([V for a, p, s in objs for _, _, V in world_planes(a, p, s)])
    b = target.bbox3()
    x0, x1 = min(pts[:, 0].min(), b[0]), max(pts[:, 0].max(), b[1])
    y0, y1 = min(pts[:, 1].min(), b[2]), max(pts[:, 1].max(), b[3])
    W, H = cfg.render_size
    scene = sim.Scene(_placements(objs), friction=cfg.friction)
    try:
        half = max((x1 - x0) / 2 * H / W, (y1 - y0) / 2) * 1.08
        top = dict(lookat=[(x0 + x1) / 2, (y0 + y1) / 2, 0.0], distance=max(half / math.tan(math.radians(22.5)),
                                                                           float(pts[:, 2].max()) + 0.5),
                   azimuth=90.0, elevation=-89.9, ortho=True)
        scene.render(out_dir / 'top.png', width=W, height=H, camera=_mjv_camera(top))
        from PIL import Image
        frames = []
        for k in range(n_frames):
            cam = _camera_for(objs, 90.0 + k * 360.0 / n_frames, -25.0, margin=1.05)
            frames.append(scene.render(width=size[0], height=size[1], camera=cam))
        pal = Image.fromarray(np.concatenate([frames[0], frames[len(frames) // 2]], 1)).quantize(
            colors=192, method=Image.Quantize.MEDIANCUT)
        ims = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
        ims[0].save(out_dir / 'turntable.gif', save_all=True, append_images=ims[1:], duration=110, loop=0,
                    optimize=False, disposal=1)
    except Exception:
        log('[render] top / turntable failed:\n' + traceback.format_exc())
    finally:
        scene.close()


def save_views_png(path, objs, target, vg, az_list=(0, 45, 90, 135)):
    """Contact sheet: for each azimuth (and the top view) the structure's silhouette over the target's, coloured
    as silhouette.png (green matched, grey missing, blue outside, red in keep-out)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    occ = vg.occupancy(objs)
    m, views = vg.metrics(occ)
    I = np.nonzero(vg.K)
    kviews = vg.views_of(I) if len(I[0]) else [np.zeros_like(x) for x in views]
    idx = [vg.AZ.index(a) for a in az_list] + [len(vg.AZ)]
    fig, axs = plt.subplots(1, len(idx), figsize=(4.2 * len(idx), 4.4))
    for ax, i in zip(axs, idx):
        S, T, K = views[i], vg.tviews[i], kviews[i] & ~vg.tviews[i]
        rgb = np.ones(S.shape + (3,))
        rgb[T & S] = (0.30, 0.65, 0.35)
        rgb[T & ~S] = (0.85, 0.85, 0.88)
        rgb[~T & S & ~K] = (0.25, 0.45, 0.90)
        rgb[K & S] = (0.90, 0.15, 0.15)
        rgb[K & ~S] = (1.0, 0.90, 0.90)
        if i < len(vg.AZ):
            ext = (-vg.R, -vg.R + vg.nu * vg.v, 0.0, S.shape[0] * vg.v)
            img = rgb
            ttl = f'azimuth {vg.AZ[i]} deg: IoU {m["iou_views"][i]["iou"]:.3f}'
            xl, yl = 'u (m)', 'z (m)'
        else:
            img = rgb.transpose(1, 0, 2)
            ext = (vg.origin[0], vg.origin[0] + vg.shape[0] * vg.v, vg.origin[1], vg.origin[1] + vg.shape[1] * vg.v)
            ttl = f'top: IoU {m["iou_top"]:.3f}'
            xl, yl = 'x (m)', 'y (m)'
        ax.imshow(img, origin='lower', extent=ext, interpolation='nearest')
        anyc = (S | T).any(0) if i < len(vg.AZ) else (S | T).any(1)
        anyr = (S | T).any(1) if i < len(vg.AZ) else (S | T).any(0)
        if anyc.any() and anyr.any():
            c0, c1 = np.nonzero(anyc)[0][[0, -1]]
            r0, r1 = np.nonzero(anyr)[0][[0, -1]]
            pad = 4
            ax.set_xlim(ext[0] + (c0 - pad) * vg.v, ext[0] + (c1 + pad) * vg.v)
            ax.set_ylim(ext[2] + max(r0 - pad, 0) * vg.v if i < len(vg.AZ) else ext[2] + (r0 - pad) * vg.v,
                        ext[2] + (r1 + pad) * vg.v)
        ax.set_aspect('equal')
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
    fig.suptitle(f'{target.name}: iou_3d {m["iou_3d"]:.3f}, mean silhouette IoU (8 azimuths + top) '
                 f'{m["iou_mean_views"]:.3f}, {len(objs)} objects -- green: matched, grey: missing, blue: outside, '
                 f'red: in keep-out', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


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
    their final verified poses) and simulated for a moment; the camera faces the view plane. Masonry builds
    (info has 'batch') drop each batch of objects together, as they were placed."""
    from PIL import Image
    frames = []
    groups, k = [], 0
    while k < len(objs):
        b = info[k].get('batch') if k < len(info) else None
        j = k + 1
        while b is not None and j < len(objs) and j < len(info) and info[j].get('batch') == b:
            j += 1
        groups.append((k, j))
        k = j
    per = 6 if len(groups) <= 40 else 3
    for k, j in groups:
        cur = [(a, p, s) for a, p, s in objs[:k]]
        new = [(a, np.asarray(info[i].get('intended', p), float) if i < len(info) else np.asarray(p, float), s)
               for i, (a, p, s) in enumerate(objs[k:j], start=k)]
        sc = sim.Scene(_placements(cur + new), friction=cfg.friction)
        # earlier objects at their final poses (pure visual)
        fr = sc.record(seconds, fps=fps, path=None, width=size[0], height=size[1], camera=cam, stop_when_rested=False)
        frames += list(fr[::max(1, len(fr) // per)])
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

class BuildCancelled(Exception):
    pass


_PROGRESS = None          # the running build's Progress (for the SIGTERM handler)


def _on_sigterm(signum, frame):
    """SIGTERM in the main process: progress.json says 'failed' / 'cancelled' at once, further SIGTERMs are
    ignored (the clean-up must not be interrupted), and BuildCancelled unwinds the build, whose pools are stopped
    with SIGKILL on the way (_stop_pool)."""
    import signal
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if _PROGRESS is not None:
        _PROGRESS.write('failed', message='cancelled')
    raise BuildCancelled('cancelled')


class Progress:
    """<build dir>/progress.json for a live front end, rewritten atomically (temp file + os.replace):
    {name, status: searching|verifying|rendering|done|failed, elapsed_s, time_budget, n_objects, iou, coverage,
    keep_out_violation, min_tilt_deg (null while searching), objects: [{asset_id, pose [x,y,z,qw,qx,qy,qz],
    scale}], message}; at the end also `verified`. During the search the objects are the best state so far."""

    def __init__(self, out_dir, name, cfg):
        self.path = Path(out_dir) / 'progress.json'
        self.name, self.cfg = name, cfg
        self.t0 = time.time()
        self.objs, self.metrics, self.min_tilt = [], {}, None

    def write(self, status, objs=None, metrics=None, min_tilt=None, message='', **extra):
        if objs is not None:
            self.objs, self.metrics, self.min_tilt = list(objs), dict(metrics or {}), min_tilt
        m = self.metrics

        def f(x):
            return None if x is None else float(x)
        d = dict(name=self.name, status=status, elapsed_s=round(time.time() - self.t0, 2),
                 time_budget=float(self.cfg.time_budget), n_objects=len(self.objs), iou=f(m.get('iou')),
                 coverage=f(m.get('coverage')), keep_out_violation=f(m.get('keep_out_violation')),
                 min_tilt_deg=f(self.min_tilt),
                 objects=[dict(asset_id=a, pose=[float(v) for v in p], scale=float(s)) for a, p, s in self.objs],
                 message=message)
        for k in ('iou_3d', 'iou_mean_views'):          # volumetric targets only (extra keys)
            if k in m:
                d[k] = f(m[k])
        d.update(extra)
        try:
            tmp = self.path.with_name(f'.progress.json.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(d))
            os.replace(tmp, self.path)
        except OSError:
            pass


ACCEPT = dict(strict=(3.0, 2.0), low=(1.0, 1.0), rest=(0.0, 0.0))     # (per-step masonry bar, final min tilt)


def apply_accept(cfg):
    """cfg with masonry_bar / min_tilt set from the acceptance preset (cfg.accept), if any."""
    if not cfg.accept:
        return cfg
    if cfg.accept not in ACCEPT:
        raise ValueError(f'unknown --accept {cfg.accept!r} (strict, low, rest)')
    from dataclasses import replace
    bar, mt = ACCEPT[cfg.accept]
    return replace(cfg, masonry_bar=bar, min_tilt=mt)


def pool_median_size(pool_ids, cfg):
    """Median longest bbox side of the pool's assets at the geometric mid scale (m)."""
    ext = []
    for a in pool_ids:
        try:
            g = sim.get_asset(a)
            ext.append(float(np.max(np.asarray(g.bbox_max) - np.asarray(g.bbox_min))))
        except Exception:
            pass
    return float(np.median(ext)) * math.sqrt(cfg.scale_min * cfg.scale_max) if ext else 0.0


def run(name, cfg: Config, target=None, pool_ids=None, log=print):
    """Search, verify and render one build into data/stackgen/builds/<name>/ (see the module docstring); keeps
    progress.json up to date. SIGTERM (main thread) stops it cleanly: workers terminated, progress.json
    status 'failed' with message 'cancelled', BuildCancelled raised."""
    import signal
    import threading
    out_dir = BUILDS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = apply_accept(cfg)
    progress = Progress(out_dir, name, cfg)
    progress.write('searching', [], {}, None, 'starting')
    global _PROGRESS
    _PROGRESS = progress
    prev = None
    if threading.current_thread() is threading.main_thread():
        prev = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return _run(name, cfg, target, pool_ids, log, out_dir, progress)
    except BuildCancelled:
        progress.write('failed', message='cancelled')
        log('[planner] cancelled (SIGTERM)')
        raise
    except BaseException as e:
        progress.write('failed', message=f'{type(e).__name__}: {e}')
        raise
    finally:
        _PROGRESS = None
        if prev is not None:
            signal.signal(signal.SIGTERM, prev)


def _run(name, cfg, target, pool_ids, log, out_dir, progress):
    t_start = time.time()
    if target is not None and cfg.fit_target > 0:
        med = pool_median_size(pool_ids, cfg)
        if med > 0:
            # 2D: width = R x median item; volumetric: longest horizontal extent (x or y) = R x median item
            f = cfg.fit_target * med / max(target.longest_horizontal, 1e-6)
            target = target.scaled(f)
            dims = (f'{target.width:.2f} x {target.height:.2f} m' if target.volume is None else
                    'x'.join(f'{target.bbox3()[2 * k + 1] - target.bbox3()[2 * k]:.2f}' for k in range(3)) + ' m')
            log(f'[planner] fit_target {cfg.fit_target:g}: median object {med:.3f} m -> target scaled x{f:.3f} '
                f'to {dims}')
    if target is not None:
        save_preview(target, out_dir / 'target.png')
        target.save(out_dir / 'target')
    strategy = choose_strategy(cfg, target, pool_ids)
    log(f'[planner] strategy: {strategy}' + (f' (auto)' if cfg.strategy == 'auto' else '')
        + (f', acceptance {cfg.accept}' if cfg.accept else '') + f' (step bar {cfg.masonry_bar:g}, final {cfg.min_tilt:g} deg)')
    planner = (MasonryPlanner if strategy == 'masonry' else Planner)(cfg, target, pool_ids, name, log)
    planner.progress = progress
    try:
        planner.load_views()
        best = planner.search()
    except BaseException:
        planner.close(hard=True)
        raise
    planner.close()
    pre_verified = None
    if strategy == 'masonry' and best.objs:
        # verify the final state of every run (in parallel) and keep the best verified one: tall walls of small
        # objects sit near the tilt bar and the final verification can disagree with the per-step check
        progress.write('verifying', best.objs, best.metrics, None, 'verifying the best states of the search')
        t_v = time.time()
        best, pre_verified = verify_masonry_candidates(getattr(planner, 'run_states', [best]), cfg, planner.grid,
                                                       log, scorer=planner.score_objs if planner.vg is not None else None)
        planner.stats['verify_candidates_s'] = time.time() - t_v
    else:
        progress.write('verifying', best.objs, best.metrics, None, 'verifying')
    objs = best.objs
    info = best.info
    log(f'[planner] search done: {len(objs)} objects, J={best.J:.4f}, {planner.stats["search_s"]:.0f}s')
    result = dict(name=name, objective=cfg.objective, strategy=strategy, config=asdict_cfg(cfg),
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
        progress.write('done', [], {}, None, 'no object could be placed', verified=False)
        return result
    if strategy == 'masonry':
        vobjs, v, popped, keep = pre_verified
        info = [info[i] for i in keep]
    else:
        vobjs, v, popped = verify_with_rollback(objs, cfg, log)
    result['verified'] = bool(v.get('ok'))
    result['verify'] = {k: v[k] for k in ('ok', 'rested', 'quasi', 'reason', 'sim_time', 'max_disp', 'tilt_ok',
                                          'objects_removed_for_tilt', 'tilt_first') if k in v}
    result['verify']['objects_removed_by_rollback'] = popped
    if not v.get('ok'):
        (out_dir / 'build.json').write_text(json.dumps(result, indent=1, default=_json_default))
        log('[planner] final verification failed for every rollback depth')
        progress.write('done', message='final verification failed', verified=False)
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
    vg = getattr(planner, 'vg', None)
    if vg is not None:
        m3, _ = vg.metrics(vg.occupancy(fobjs))
        metrics.update(m3)
        metrics['J'] = geo_score3(m3, cfg) + tilt_term(metrics['min_tilt_deg'], cfg)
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
    progress.write('rendering', fobjs, metrics, metrics['min_tilt_deg'], 'rendering images')
    try:
        render_outputs(out_dir, fobjs, finfo, target, grid, metrics, tilt, cfg, log)
    except BuildCancelled:
        raise
    except Exception:
        log('[render] failed:\n' + traceback.format_exc())
    result['wall_s'] = time.time() - t_start
    (out_dir / 'build.json').write_text(json.dumps(result, indent=1, default=_json_default))
    progress.write('done', fobjs, metrics, metrics['min_tilt_deg'],
                   f'{len(fobjs)} objects, verified' + ('' if v.get('tilt_ok', True) else ' (below the tilt bar)'),
                   verified=True)
    log(f'[planner] {name}: ' + ', '.join(f'{k}={metrics[k]:.3f}' for k in
                                         ('iou', 'coverage', 'outside_frac', 'keep_out_violation', 'iou_3d',
                                          'iou_mean_views', 'iou_top', 'height_m', 'min_tilt_deg') if k in metrics)
        + f', n={len(fobjs)} -> {out_dir}')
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
    ap.add_argument('--target', default='tower', help='tower | arch | stick_bug | hiding_spot | image:<path> | 3D: stick_bug_3d | lying_figure | '
                    'boxes_3d | mesh:<path> | saved target')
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
    try:
        run(name, cfg, target, pool, log=lambda s: print(s, flush=True))
    except BuildCancelled:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(143)            # workers are already gone; skip interpreter finalisers (nothing left to wait for)


if __name__ == '__main__':
    main()
