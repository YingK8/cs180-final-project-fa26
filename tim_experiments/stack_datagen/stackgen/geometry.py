"""Deterministic geometry for stacking: rest poses, support surfaces, placement proposals, analytic stability,
principal axes and silhouettes. See SPEC.md (Geometry API) for the contract; conventions below.

Frames and units
  * Metres, wxyz quaternions, z up. Everything is computed from the convex collision pieces (what MuJoCo
    collides with); the PartNet surface points are used for part labels, centroid/PCA and nothing else.
  * "Posed frame" of a quaternion q: the canonical asset frame rotated by q about the canonical origin
    (no translation). An object placed at pose7 = (pos, q) maps posed-frame point y to world pos + y.
  * Azimuth k of n_dirs is the world direction (cos a, sin a, 0), a = 2*pi*k/n_dirs. A tilt "toward" it
    pushes the object toward that direction (same convention as sim.Scene.tilt_test).

Algorithms (thresholds are keyword arguments with these defaults)
  stable_poses: convex hull of all hull vertices; hull triangles merged into facets when their normals
    are within merge_deg=3 deg; a facet is a stable rest if the COM projection is inside it with every
    per-azimuth no-slip tipping angle > min_margin_deg=0.5. Probability (quasi-static, deterministic):
    a random orientation first lands on hull triangle t with prob = solid angle of t seen from the COM
    / 4pi; triangles of unstable facets roll over the edge the COM projection lies beyond (lowest
    neighbour if beyond two) until a stable facet. Poses with prob < min_prob=0.01 are dropped (so a
    tessellated ball returns [] and a cylinder lying on its side is dropped) EXCEPT the canonical
    upright pose, which is always kept when stable: flagged is_upright when its facet normal is within
    5 deg of -z, and its quat is exactly identity only when within 0.5 deg (otherwise the exact rest
    rotation, so that uneven legs give the real 3-leg footprint).
  support_surfaces: exact per-column height field of the union of convex pieces on an n_grid=128 grid
    (cell = longest xy extent / 128): every piece gives a [zlo, zhi] interval per column from its
    half-spaces; intervals overlapping or within 3 mm are merged into solid stacks; each stack top with
    slope <= 15 deg and >= 1 cm of free space above is a candidate cell; candidates are grouped by
    8-connectivity (plus 2-cell offsets to bridge 1-cell seams) with a neighbour height tolerance
    max(4 mm, 0.3 cell). Patches with area < min_area (5 cm^2), < 4 cells or 10th-percentile clearance
    < 2 cm are dropped. Cavity: open patch with walls higher than max(1 cm, 0.15 sqrt(area)) beyond
    the patch on >= 80% of 16 horizontal rays from its centroid.
"""
from __future__ import annotations

import argparse
import gzip
import os
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from .assets import load_asset
from .paths import ASSETS, GEOM, QA

GEOM_VERSION = 1
Z = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------------------------------
# small math helpers

def quat_to_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def yaw_quat(theta):
    return np.array([np.cos(theta / 2), 0.0, 0.0, np.sin(theta / 2)])


def rot_between(a, b):
    """Minimal rotation matrix mapping unit vector a onto unit vector b."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    s, c = np.linalg.norm(v), float(a @ b)
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        p = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        p -= a * (a @ p)
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def pose_transform(pts, pose7, scale_mult=1.0):
    pose7 = np.asarray(pose7, float)
    return (np.asarray(pts, float) * scale_mult) @ quat_to_mat(pose7[3:]).T + pose7[:3]


# ---------------------------------------------------------------------------------------------------
# 2D convex polygon helpers (all polygons CCW, (k,2))

def hull2d(P):
    """CCW convex hull of 2D points. Degenerate input returns the extreme points (<=2 rows)."""
    P = np.asarray(P, float).reshape(-1, 2)
    if len(P) == 0:
        return P
    P = np.unique(np.round(P, 9), axis=0)
    if len(P) < 3:
        return P
    try:
        return P[ConvexHull(P).vertices]
    except Exception:
        d = P - P.mean(0)
        ax = np.linalg.svd(d, full_matrices=False)[2][0]
        t = d @ ax
        return P[[t.argmin(), t.argmax()]]


def poly_area(P):
    P = np.asarray(P, float)
    if len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def poly_centroid(P):
    P = np.asarray(P, float)
    a = poly_area(P)
    if abs(a) < 1e-14:
        return P.mean(0) if len(P) else np.zeros(2)
    x, y = P[:, 0], P[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    return np.array([((x + xn) * cr).sum(), ((y + yn) * cr).sum()]) / (6 * a)


def _poly_halfplanes(P):
    """Outward unit normals m (k,2) and offsets b (k,) of a CCW polygon: inside iff m @ x <= b."""
    e = np.roll(P, -1, axis=0) - P
    L = np.linalg.norm(e, axis=1)
    keep = L > 1e-12
    m = np.c_[e[keep, 1], -e[keep, 0]] / L[keep, None]
    return m, (m * P[keep]).sum(1)


def poly_signed_dist(P, X):
    """Signed distance-like value of points X to convex polygon P: >0 inside (exact distance to the
    boundary), <0 outside (lower bound of the true distance)."""
    X = np.atleast_2d(np.asarray(X, float))
    if len(P) < 3:
        return np.full(len(X), -np.inf)
    m, b = _poly_halfplanes(P)
    return (b[None] - X @ m.T).min(1)


def ray_exit(P, p, dirs):
    """Distance from p (inside convex P) to the boundary along each unit 2D direction (n,2)."""
    if len(P) < 3:
        return np.zeros(len(dirs))
    m, b = _poly_halfplanes(P)
    num = b - m @ p                      # >= 0 when p inside
    den = dirs @ m.T                     # (n, k)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(den > 1e-12, num[None] / den, np.inf)
    t = t.min(1)
    if (num < 0).any():
        t[:] = 0.0
    return np.where(np.isfinite(t), t, 0.0)


def clip_convex(P, Q):
    """Intersection of convex polygons P and Q (both CCW), Sutherland-Hodgman."""
    out = np.asarray(P, float)
    Q = np.asarray(Q, float)
    if len(out) < 3 or len(Q) < 3:
        return np.zeros((0, 2))
    m, b = _poly_halfplanes(Q)
    for mj, bj in zip(m, b):
        if len(out) == 0:
            break
        s = bj - out @ mj                # >= 0 inside
        nxt = np.roll(out, -1, axis=0)
        sn = np.roll(s, -1)
        pts = []
        for k in range(len(out)):
            if s[k] >= 0:
                pts.append(out[k])
            if (s[k] >= 0) != (sn[k] >= 0):
                t = s[k] / (s[k] - sn[k])
                pts.append(out[k] + t * (nxt[k] - out[k]))
        out = np.array(pts).reshape(-1, 2)
    return hull2d(out) if len(out) >= 3 else np.zeros((0, 2))


def azimuth_dirs(n_dirs, yaw=0.0):
    a = yaw + 2 * np.pi * np.arange(n_dirs) / n_dirs
    return np.c_[np.cos(a), np.sin(a)]


def tilt_margins(polygon, com_xy, com_height, n_dirs=8, yaw=0.0):
    """No-slip tipping angle (deg) per azimuth for a rigid body with horizontal convex support polygon
    (world xy), COM at com_xy and com_height above the support plane: atan(dist to edge along d / h).
    0 where the COM projection is outside the polygon or the polygon is degenerate."""
    P = np.asarray(polygon, float)
    if len(P) < 3 or abs(poly_area(P)) < 1e-12:
        return np.zeros(n_dirs)
    t = ray_exit(P, np.asarray(com_xy, float), azimuth_dirs(n_dirs, yaw))
    return np.degrees(np.arctan2(np.maximum(t, 0), max(float(com_height), 1e-9)))


def _poly_samples(P, n=96):
    """Deterministic ~n points covering a convex polygon (grid inside + shrunken vertices)."""
    P = np.asarray(P, float)
    if len(P) < 3:
        return P.copy()
    lo, hi = P.min(0), P.max(0)
    a = max(abs(poly_area(P)), 1e-12)
    h = np.sqrt(a / n)
    xs = np.arange(lo[0] + h / 2, hi[0], h)
    ys = np.arange(lo[1] + h / 2, hi[1], h)
    G = np.stack(np.meshgrid(xs, ys, indexing='ij'), -1).reshape(-1, 2)
    G = G[poly_signed_dist(P, G) >= 0] if len(G) else G
    c = poly_centroid(P)
    return np.concatenate([G, c + 0.98 * (P - c), c[None]])


# ---------------------------------------------------------------------------------------------------
# per-asset cached geometry

def _convex_hull3(V):
    try:
        return ConvexHull(V)
    except Exception:
        return ConvexHull(V, qhull_options='QJ')


def _piece_planes(asset):
    """[(piece index, A (F,3), b (F,), verts)] half-spaces A x <= b of every convex piece (canonical)."""
    if '_planes' in asset.extra:
        return asset.extra['_planes']
    out = []
    for i in range(asset.n_pieces):
        v = np.asarray(asset.piece(i)[0], float)
        if len(v) < 4:
            continue
        try:
            h = _convex_hull3(v)
        except Exception:
            continue
        A, b = h.equations[:, :3], -h.equations[:, 3]
        _, ui = np.unique(np.round(np.c_[A, b], 7), axis=0, return_index=True)
        out.append((i, A[ui], b[ui], v[h.vertices]))
    asset.extra['_planes'] = out
    return out


def _all_hull(asset):
    if '_hull' in asset.extra:
        return asset.extra['_hull']
    V = np.asarray(asset.hull_verts, float)
    h = _convex_hull3(V)
    tri = V[h.simplices]
    areas = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    out = dict(V=V, verts=V[h.vertices], normals=h.equations[:, :3].copy(), offsets=h.equations[:, 3].copy(),
               simplices=h.simplices, neighbors=h.neighbors, areas=areas)
    asset.extra['_hull'] = out
    return out


# ---------------------------------------------------------------------------------------------------
# 1. stable rest poses

@dataclass
class RestPose:
    quat: np.ndarray             # (4,) wxyz rotation canonical -> world
    z: float                     # height of the canonical origin above the floor when resting on z=0
    prob: float                  # quasi-static probability of landing in this pose (sum over list <= 1)
    footprint: np.ndarray        # (k,2) CCW convex support polygon, world xy, object at pose7 (0,0,z,quat)
    com_xy: np.ndarray           # (2,) world xy of the COM for that pose7
    com_height: float            # COM height above the floor
    tilt_margin_deg: np.ndarray  # (n_dirs,) no-slip tipping angle toward azimuth k*360/n_dirs (world)
    is_upright: bool = False     # the canonical upright pose (PartNet modelling orientation)
    normal: np.ndarray = None    # (3,) canonical-frame outward normal of the resting facet
    height: float = 0.0          # top of the object above the floor in this pose
    shadow: np.ndarray = None    # (k,2) CCW convex hull of the whole object's xy projection (same frame)
    footprint_area: float = 0.0
    n_dirs: int = 8

    @property
    def pose7(self):
        return np.r_[0.0, 0.0, self.z, self.quat]

    @property
    def min_margin_deg(self):
        return float(np.min(self.tilt_margin_deg)) if len(self.tilt_margin_deg) else 0.0

    def margins_for_yaw(self, yaw):
        """Tilt margins (world azimuths) after rotating this pose by `yaw` about world z."""
        return tilt_margins(self.footprint, self.com_xy, self.com_height, self.n_dirs, -yaw)


def _pose_from_R(asset, R, member_verts, n_dirs):
    H = _all_hull(asset)
    Vr = H['verts'] @ R.T
    z = -float(Vr[:, 2].min())
    fp = hull2d((member_verts @ R.T)[:, :2])
    c = R @ np.asarray(asset.com, float)
    com_h = float(c[2] + z)
    marg = tilt_margins(fp, c[:2], com_h, n_dirs)
    return dict(z=z, footprint=fp, com_xy=c[:2].copy(), com_height=com_h, tilt_margin_deg=marg,
                height=float(Vr[:, 2].max() + z), shadow=hull2d(Vr[:, :2]), footprint_area=abs(poly_area(fp)))


def _facets(asset, merge_deg):
    H = _all_hull(asset)
    N, A = H['normals'], H['areas']
    cos_tol = np.cos(np.radians(merge_deg))
    label = np.full(len(N), -1)
    k = 0
    for t in np.argsort(-A):
        if label[t] >= 0:
            continue
        m = (label < 0) & (N @ N[t] > cos_tol)
        label[m] = k
        k += 1
    facets = []
    for j in range(k):
        m = label == j
        n = (N[m] * A[m, None]).sum(0)
        n /= np.linalg.norm(n)
        facets.append(dict(normal=n, verts=H['V'][np.unique(H['simplices'][m])], area=float(A[m].sum())))
    return facets, label


def _rolling_probs(asset, tri_facet, facet_stable):
    """Quasi-static landing probability per merged facet.

    Static part: a random orientation first touches down on hull triangle t with probability
    (solid angle of t seen from the COM) / 4pi. Rolling: a triangle whose merged facet is not stable
    tips over the edge the COM projection lies beyond (the lowest such neighbour when beyond two
    edges); followed to a stable facet (COM height strictly decreases, so no cycles except numerical)."""
    H = _all_hull(asset)
    V, S, Nb = H['V'], H['simplices'], H['neighbors']
    c = np.asarray(asset.com, float)
    a, b, cc = V[S[:, 0]] - c, V[S[:, 1]] - c, V[S[:, 2]] - c
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, cc))
    num = np.abs(np.einsum('ij,ij->i', a, np.cross(b, cc)))
    den = la * lb * lc + (a * b).sum(1) * lc + (a * cc).sum(1) * lb + (b * cc).sum(1) * la
    omega = 2 * np.arctan2(num, den)
    w = omega / omega.sum()                          # == omega / 4pi when the COM is inside the hull
    # barycentric coordinates of the COM projection in every triangle
    n = H['normals']
    p = c[None] - ((c[None] - V[S[:, 0]]) * n).sum(1, keepdims=True) * n
    A0, A1, A2 = V[S[:, 0]], V[S[:, 1]], V[S[:, 2]]
    tot = np.einsum('ij,ij->i', np.cross(A1 - A0, A2 - A0), n)
    lam = np.stack([np.einsum('ij,ij->i', np.cross(A1 - p, A2 - p), n),
                    np.einsum('ij,ij->i', np.cross(A2 - p, A0 - p), n),
                    np.einsum('ij,ij->i', np.cross(A0 - p, A1 - p), n)], 1) / np.where(np.abs(tot) > 1e-18, tot, 1e-18)[:, None]
    hgt = -(c @ n.T + H['offsets'])                  # COM height above each triangle's plane
    T = len(S)
    nxt = np.arange(T)
    sink = facet_stable[tri_facet]
    for t in np.nonzero(~sink)[0]:
        neg = np.nonzero(lam[t] < 0)[0]
        if len(neg) == 0:
            continue                                 # COM over this triangle but its facet is unstable: lost
        cand = Nb[t, neg]
        nxt[t] = cand[np.argmin(hgt[cand])]
    for _ in range(int(np.ceil(np.log2(T + 1))) + 3):
        nxt = nxt[nxt]
    ok = sink[nxt]
    return np.bincount(tri_facet[nxt[ok]], weights=w[ok], minlength=len(facet_stable))


def stable_poses(asset, max_poses=8, n_dirs=8, min_prob=0.01, merge_deg=3.0, min_margin_deg=0.5,
                 upright_snap_deg=0.5, upright_tol_deg=5.0):
    """Stable resting orientations on a flat floor, upright first (if stable), then by probability.

    Returns [] for objects with no rest of probability >= min_prob (e.g. a tessellated ball) unless the
    canonical upright pose is stable. Tilt margins are pure tipping (no friction limit)."""
    facets, tri_facet = _facets(asset, merge_deg)
    cand, stable = [], np.zeros(len(facets), bool)
    for fi, f in enumerate(facets):
        R = rot_between(f['normal'], -Z)
        d = _pose_from_R(asset, R, f['verts'], n_dirs)
        if d['footprint_area'] > 1e-10 and d['tilt_margin_deg'].min() > min_margin_deg:
            cand.append((f, R, d))
            stable[fi] = True
    probs = _rolling_probs(asset, tri_facet, stable)[stable]
    # canonical upright: facet whose normal is closest to -z
    up_i = -1
    if cand:
        dots = np.array([-c[0]['normal'][2] for c in cand])
        i = int(dots.argmax())
        if dots[i] > np.cos(np.radians(upright_tol_deg)):
            up_i = i
    out = []
    for i, ((f, R, d), p) in enumerate(zip(cand, probs)):
        up = i == up_i
        if not up and p < min_prob:
            continue
        if up and -f['normal'][2] > np.cos(np.radians(upright_snap_deg)):
            R = np.eye(3)
            d = _pose_from_R(asset, R, f['verts'], n_dirs)
            if d['tilt_margin_deg'].min() <= min_margin_deg:
                continue
        out.append(RestPose(quat=mat_to_quat(R), prob=float(p), is_upright=up, normal=f['normal'].copy(),
                            n_dirs=n_dirs, **d))
    out.sort(key=lambda r: (not r.is_upright, -r.prob))
    return out[:max_poses]


# ---------------------------------------------------------------------------------------------------
# 2. support surfaces

@dataclass
class Patch:
    height: float                # median surface z of the patch cells, posed frame
    polygon: np.ndarray          # (k,2) CCW convex hull of the patch cells (cell corners), posed-frame xy
    area: float                  # true area (cells x cell^2), not the hull area
    clearance: float             # 10th percentile over cells of the free height above the surface (inf = open)
    part: int                    # dominant part index (asset.part_ids / part_names)
    points: np.ndarray           # (m,3) asset surface points on the patch, posed frame
    point_idx: np.ndarray = None # (m,) indices into asset.points
    part_name: str = ''
    quat: np.ndarray = None      # (4,) the orientation the patch is expressed in
    z_min: float = 0.0
    z_max: float = 0.0
    slope_deg: float = 0.0       # mean slope of the cells
    open_frac: float = 0.0       # fraction of cells with nothing above (straight up)
    reachable: bool = False      # open_frac >= 0.5: something can be lowered onto it from straight above
    is_cavity: bool = False      # open floor surrounded by walls (bowl/bin/mug interior): nesting target
    cavity_depth: float = 0.0    # median wall height above the patch (0 if not a cavity)
    wall_frac: float = 0.0       # fraction of 16 horizontal rays from the centroid that hit a wall
    hull_area: float = 0.0
    centroid: np.ndarray = None  # (2,) area centroid of the cells
    inradius: float = 0.0        # radius of the largest disc inside the patch cells
    incenter: np.ndarray = None  # (2,)
    cell: float = 0.0            # grid cell size (m)
    grid_origin: np.ndarray = None  # (2,) xy of the grid corner; cell (i,j) centre = origin + (i+.5, j+.5)*cell
    cells_ij: np.ndarray = None  # (n,2) int32 grid indices of patch cells
    cell_z: np.ndarray = None    # (n,) float32 surface height per cell
    cell_clear: np.ndarray = None  # (n,) float32 free height above each cell (inf = open)
    obst: np.ndarray = None      # (nx,ny) float16 free height above `height` in EVERY grid column (inf = free,
                                 # 0 = solid at patch level); used to keep a placed object out of walls
    _mask: object = field(default=None, repr=False, compare=False)

    def _grid(self):
        if self._mask is None:
            lo = self.cells_ij.min(0)
            shape = self.cells_ij.max(0) - lo + 1
            m = np.zeros(shape, bool)
            zz = np.full(shape, np.nan, np.float32)
            m[tuple((self.cells_ij - lo).T)] = True
            zz[tuple((self.cells_ij - lo).T)] = self.cell_z
            self._mask = (lo, m, zz)
        return self._mask

    def _lookup(self, xy):
        lo, m, zz = self._grid()
        ij = np.floor((np.atleast_2d(xy) - self.grid_origin) / self.cell).astype(int) - lo
        ok = (ij >= 0).all(1) & (ij < m.shape).all(1)
        return ij, ok, m, zz

    def contains(self, xy):
        """(n,) bool: posed-frame xy points lying on the patch cells."""
        ij, ok, m, _ = self._lookup(xy)
        out = np.zeros(len(ij), bool)
        out[ok] = m[ij[ok, 0], ij[ok, 1]]
        return out

    def height_at(self, xy):
        """(n,) surface z at xy (nan off the patch)."""
        ij, ok, _, zz = self._lookup(xy)
        out = np.full(len(ij), np.nan)
        out[ok] = zz[ij[ok, 0], ij[ok, 1]]
        return out

    def obst_at(self, xy):
        """(n,) free height above `height` at xy (inf outside the grid)."""
        ij = np.floor((np.atleast_2d(xy) - self.grid_origin) / self.cell).astype(int)
        ok = (ij >= 0).all(1) & (ij < self.obst.shape).all(1)
        out = np.full(len(ij), np.inf)
        out[ok] = self.obst[ij[ok, 0], ij[ok, 1]].astype(float)
        return out

    def sample(self, rng, n=1):
        """(n,2) xy points uniformly distributed over the true patch area (posed frame)."""
        k = rng.integers(len(self.cells_ij), size=n)
        return self.grid_origin + (self.cells_ij[k] + rng.random((n, 2))) * self.cell

    def to_world(self, base_pose7):
        """(height_world, polygon_world) for a base object at base_pose7 (pose quat = yaw * self.quat)."""
        psi = _patch_yaw(self, base_pose7)
        p = np.asarray(base_pose7, float)[:3]
        return p[2] + self.height, self.polygon @ rot2(psi).T + p[:2]


def _heightfield(asset, R, n_grid=128, merge_tol=0.003):
    """Solid stacks per grid column for the asset rotated by R. Returns a dict of dense (L, nx*ny) arrays."""
    planes = _piece_planes(asset)
    Vall = np.asarray(asset.hull_verts, float) @ R.T
    lo, hi = Vall[:, :2].min(0), Vall[:, :2].max(0)
    cell = max(float((hi - lo).max()) / n_grid, 5e-4)
    origin = lo - cell
    nx = int(np.ceil((hi[0] - lo[0]) / cell)) + 2
    ny = int(np.ceil((hi[1] - lo[1]) / cell)) + 2
    xs = origin[0] + (np.arange(nx) + 0.5) * cell
    ys = origin[1] + (np.arange(ny) + 0.5) * cell
    G, P = nx * ny, len(planes)
    LO = np.full((P, G), np.nan)
    HI = np.full((P, G), np.nan)
    SL = np.full((P, G), np.nan)
    PC = np.zeros(P, int)
    for k, (pi, A, b, V) in enumerate(planes):
        PC[k] = pi
        Vr = V @ R.T
        i0 = max(int(np.floor((Vr[:, 0].min() - origin[0]) / cell - 0.5)), 0)
        i1 = min(int(np.ceil((Vr[:, 0].max() - origin[0]) / cell - 0.5)), nx - 1)
        j0 = max(int(np.floor((Vr[:, 1].min() - origin[1]) / cell - 0.5)), 0)
        j1 = min(int(np.ceil((Vr[:, 1].max() - origin[1]) / cell - 0.5)), ny - 1)
        if i1 < i0 or j1 < j0:
            continue
        gx, gy = np.meshgrid(xs[i0:i1 + 1], ys[j0:j1 + 1], indexing='ij')
        cols = (np.arange(i0, i1 + 1)[:, None] * ny + np.arange(j0, j1 + 1)[None]).ravel()
        Ar = A @ R.T
        r = b[:, None] - Ar[:, :1] * gx.ravel()[None] - Ar[:, 1:2] * gy.ravel()[None]
        nz = Ar[:, 2]
        up, dn = nz > 1e-9, nz < -1e-9
        if not up.any() or not dn.any():
            continue
        zu = r[up] / nz[up, None]
        amin = zu.argmin(0)
        zhi = zu[amin, np.arange(zu.shape[1])]
        zlo = (r[dn] / nz[dn, None]).max(0)
        ok = zlo <= zhi + 1e-9
        sd = ~(up | dn)
        if sd.any():
            ok &= (r[sd] >= -1e-9).all(0)
        LO[k, cols[ok]] = zlo[ok]
        HI[k, cols[ok]] = zhi[ok]
        SL[k, cols[ok]] = np.degrees(np.arccos(np.clip(nz[up][amin[ok]], -1, 1)))
    # merge intervals bottom-up into solid stacks
    order = np.argsort(np.where(np.isnan(LO), np.inf, LO), axis=0)
    lo_s = np.take_along_axis(LO, order, 0)
    hi_s = np.take_along_axis(HI, order, 0)
    sl_s = np.take_along_axis(SL, order, 0)
    pc_s = PC[order]
    cur_lo = np.full(G, np.nan); cur_hi = np.full(G, np.nan)
    cur_sl = np.full(G, np.nan); cur_pc = np.full(G, -1)
    em = []                                    # (cols, lo, hi, slope, piece, next_lo)

    def emit(mask, nxt):
        c = np.nonzero(mask)[0]
        em.append((c, cur_lo[c].copy(), cur_hi[c].copy(), cur_sl[c].copy(), cur_pc[c].copy(), nxt[c].copy()))

    for k in range(P):
        l, h, s, p = lo_s[k], hi_s[k], sl_s[k], pc_s[k]
        valid = ~np.isnan(l)
        has = ~np.isnan(cur_hi)
        new = valid & (~has | (l > np.where(has, cur_hi, -np.inf) + merge_tol))
        emit(new & has, l)
        cur_lo[new], cur_hi[new], cur_sl[new], cur_pc[new] = l[new], h[new], s[new], p[new]
        mrg = valid & ~new & (h > cur_hi)
        cur_hi[mrg], cur_sl[mrg], cur_pc[mrg] = h[mrg], s[mrg], p[mrg]
    emit(~np.isnan(cur_hi), np.full(G, np.inf))
    cnt = np.zeros(G, int)
    rows = []
    for c, l, h, s, p, nx_ in em:
        rows.append(cnt[c].copy())
        cnt[c] += 1
    L = max(int(cnt.max()), 1)
    S = {k: np.full((L, G), np.nan) for k in ('lo', 'hi', 'sl', 'clr')}
    S['pc'] = np.full((L, G), -1)
    for (c, l, h, s, p, nx_), r in zip(em, rows):
        S['lo'][r, c], S['hi'][r, c], S['sl'][r, c], S['pc'][r, c] = l, h, s, p
        S['clr'][r, c] = nx_ - h
    S.update(L=L, nx=nx, ny=ny, cell=cell, origin=origin, xs=xs, ys=ys)
    return S


def support_surfaces(asset, quat=(1, 0, 0, 0), min_area=5e-4, max_slope_deg=15.0, min_clearance=0.02,
                     n_grid=128, merge_tol=0.003, min_cells=4, bridge_seams=True):
    """Near-horizontal upward-facing patches of the object rotated by `quat` (posed frame, see module doc),
    sorted by area (largest first). Height is relative to the canonical origin: for an object resting in
    RestPose r (quat = r.quat), the height above the floor is patch.height + r.z."""
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    quat = np.asarray(quat, float)
    R = quat_to_mat(quat)
    S = _heightfield(asset, R, n_grid, merge_tol)
    L, nx, ny, cell = S['L'], S['nx'], S['ny'], S['cell']
    G = nx * ny
    flat = ~np.isnan(S['hi']) & (S['sl'] <= max_slope_deg) & (S['clr'] >= 0.01)
    ntol = max(0.004, 0.3 * cell)
    idx = np.arange(L * G).reshape(L, nx, ny)
    F3, H3 = flat.reshape(L, nx, ny), S['hi'].reshape(L, nx, ny)
    ea, eb = [], []

    def sl(o, n):
        return (slice(None, n - o) if o >= 0 else slice(-o, None)), (slice(o, None) if o >= 0 else slice(None, n + o))

    # 8-connectivity plus offsets up to 2 cells so that 1-cell seams between coplanar pieces
    # (e.g. a cabinet top and its door frame) do not split a patch; seam cells stay excluded
    offs = [(1, 0), (0, 1), (1, 1), (1, -1)] + ([(2, 0), (0, 2), (2, 1), (1, 2), (2, -1), (1, -2), (2, 2), (2, -2)]
                                                if bridge_seams else [])
    for di, dj in offs:
        (ai, bi), (aj, bj) = sl(di, nx), sl(dj, ny)
        sa, sb = (ai, aj), (bi, bj)
        for l1 in range(L):
            for l2 in range(L):
                m = F3[l1][sa] & F3[l2][sb] & (np.abs(H3[l1][sa] - H3[l2][sb]) <= ntol * max(abs(di), abs(dj)))
                ea.append(idx[l1][sa][m]); eb.append(idx[l2][sb][m])
    ea, eb = np.concatenate(ea), np.concatenate(eb)
    nodes = np.nonzero(flat.ravel())[0]
    if len(nodes) == 0:
        return []
    g = coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(L * G, L * G))
    _, lab = connected_components(g, directed=False)
    lab_n = lab[nodes]
    uniq, inv, counts = np.unique(lab_n, return_inverse=True, return_counts=True)
    top_max = np.nanmax(np.where(np.isnan(S['hi']), -np.inf, S['hi']), axis=0)
    # asset points in the posed frame, mapped to columns
    pts = np.asarray(asset.points, float) @ R.T
    nrm = np.asarray(asset.normals, float) @ R.T
    pij = np.floor((pts[:, :2] - S['origin']) / cell).astype(int)
    pok = (pij >= 0).all(1) & (pij[:, 0] < nx) & (pij[:, 1] < ny)
    pcol = np.where(pok, pij[:, 0] * ny + pij[:, 1], 0)
    ptol = max(0.006, 1.5 * cell)
    piece_part = np.asarray(asset.piece_part)
    part_names = np.asarray(asset.part_names)
    patches = []
    for u_i, cnt in enumerate(counts):
        if cnt < min_cells or cnt * cell * cell < min_area:
            continue
        nd = nodes[inv == u_i]
        lay, col = nd // G, nd % G
        z = S['hi'][lay, col]
        clr = S['clr'][lay, col]
        clearance = float(np.percentile(clr, 10, method='lower'))
        if clearance < min_clearance:
            continue
        ci, cj = col // ny, col % ny
        h = float(np.median(z))
        cells_ij = np.c_[ci, cj].astype(np.int32)
        centers = S['origin'] + (cells_ij + 0.5) * cell
        corners = (centers[:, None, :] + 0.5 * cell * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])[None]).reshape(-1, 2)
        poly = hull2d(corners)
        open_frac = float(np.isinf(clr).mean())
        # obstruction map: free height above h in every column
        otol = max(0.005, float(z.max()) - h + 0.002)
        above = S['hi'] > h + otol
        ob = np.where(above, np.maximum(S['lo'] - h, 0.0), np.inf)
        ob = np.where(np.isnan(ob), np.inf, ob).min(0).reshape(nx, ny)
        # points on the patch
        on = np.zeros(len(pts), bool)
        patch_col = np.zeros(G, bool)
        patch_col[col] = True
        zc = np.full(G, np.nan)
        zc[col] = z
        cand = pok & patch_col[pcol]
        on[cand] = (np.abs(pts[cand, 2] - zc[pcol[cand]]) < ptol) & (np.abs(nrm[cand, 2]) > 0.7)
        pidx = np.nonzero(on)[0]
        if len(pidx) >= 5:
            part = int(np.bincount(np.asarray(asset.point_part)[pidx]).argmax())
        else:
            pcs = S['pc'][lay, col]
            part = int(np.bincount(piece_part[pcs]).argmax())
        # inscribed disc
        lo_ij = cells_ij.min(0) - 1
        m = np.zeros(cells_ij.max(0) - lo_ij + 2, bool)
        m[tuple((cells_ij - lo_ij).T)] = True
        dt = distance_transform_edt(m)
        am = np.unravel_index(dt.argmax(), dt.shape)
        incenter = S['origin'] + (np.array(am) + lo_ij + 0.5) * cell
        inradius = max(float(dt.max()) - 0.5, 0.0) * cell
        centroid = centers.mean(0)
        # cavity test: 16 horizontal rays from the centroid looking for walls higher than the patch
        is_cav, depth, wall_frac = False, 0.0, 0.0
        if open_frac >= 0.5:
            dmin = max(0.01, 0.15 * np.sqrt(cnt) * cell)
            c0 = (centroid - S['origin']) / cell
            steps = np.arange(0, max(nx, ny) * 1.5)
            walls = []
            for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                q = np.floor(c0[None] + steps[:, None] * np.array([np.cos(a), np.sin(a)])[None]).astype(int)
                q = q[(q >= 0).all(1) & (q[:, 0] < nx) & (q[:, 1] < ny)]
                cc = q[:, 0] * ny + q[:, 1]
                inp = np.nonzero(patch_col[cc])[0]
                cc = cc[inp[-1] + 1:] if len(inp) else cc[:0]     # only beyond the last patch cell on the ray
                hmax = top_max[cc].max() if len(cc) else -np.inf
                walls.append(hmax - h if hmax > h + dmin else 0.0)
            walls = np.array(walls)
            wall_frac = float((walls > 0).mean())
            if wall_frac >= 0.8:
                is_cav, depth = True, float(np.median(walls[walls > 0]))
        patches.append(Patch(
            height=h, polygon=poly, area=float(cnt * cell * cell), clearance=clearance, part=part,
            points=pts[pidx].astype(np.float32), point_idx=pidx.astype(np.int32),
            part_name=str(part_names[part]) if part < len(part_names) else '', quat=quat.copy(),
            z_min=float(z.min()), z_max=float(z.max()), slope_deg=float(np.mean(S['sl'][lay, col])),
            open_frac=open_frac, reachable=open_frac >= 0.5, is_cavity=is_cav, cavity_depth=depth,
            wall_frac=wall_frac, hull_area=abs(poly_area(poly)), centroid=centroid, inradius=inradius,
            incenter=incenter, cell=cell, grid_origin=S['origin'].copy(), cells_ij=cells_ij,
            cell_z=z.astype(np.float32), cell_clear=clr.astype(np.float32), obst=ob.astype(np.float16)))
    patches.sort(key=lambda p: -p.area)
    return patches


# ---------------------------------------------------------------------------------------------------
# 3. placement proposals

def _patch_yaw(patch, base_pose7):
    Rb = quat_to_mat(np.asarray(base_pose7, float)[3:])
    Rrel = Rb @ quat_to_mat(patch.quat).T
    if Rrel[2, 2] < 1 - 1e-3:
        raise ValueError('base_pose7 orientation must equal patch.quat up to a yaw about world z')
    return float(np.arctan2(Rrel[1, 0], Rrel[0, 0]))


def propose_on_patch(top, base_pose7, patch, rng, min_support=0.6, gap=0.005, max_tries=64,
                     check_clearance=True, return_info=False, yaws=None, yaw_jitter_deg=0.0,
                     center=False, xy_jitter=0.0):
    """World pose7 for `top` (a RestPose of the top object) resting on `patch` of a base object placed at
    base_pose7 (whose quat must be patch.quat composed with any yaw), dropped from `gap` metres.

    Random yaw; random footprint-centroid position uniform over the true patch area; accepted when at
    least `min_support` of the footprint area lies over patch cells and (check_clearance) the base has
    no solid within top.height above the support anywhere under the top's xy shadow. The drop height
    uses the highest patch cell under the footprint. Returns None if no proposal is found in
    max_tries; with return_info returns (pose7, info dict) or (None, info).
    yaws: optional candidate yaws (rad, relative to the patch frame, e.g. np.arange(4) * np.pi / 2 for
    edge-aligned stacking of boxes) drawn uniformly, plus uniform jitter of +-yaw_jitter_deg.
    center: put the footprint centroid at patch.incenter (+ gaussian xy_jitter metres) instead of
    uniformly over the patch (use for exact-fit stacking, e.g. equal boxes with min_support ~1)."""
    psi = _patch_yaw(patch, base_pose7)
    bp = np.asarray(base_pose7, float)[:3]
    fc = poly_centroid(top.footprint)
    S = _poly_samples(top.footprint, 96) - fc
    Sh = _poly_samples(top.shadow, 96) - fc if check_clearance and top.shadow is not None else None
    info = dict(tries=0)
    for t in range(max_tries):
        target = (patch.incenter + rng.normal(0, xy_jitter, 2)) if center else patch.sample(rng, 1)[0]
        th = float(rng.uniform(0, 2 * np.pi)) if yaws is None else float(rng.choice(np.asarray(yaws, float)))
        if yaw_jitter_deg:
            th += float(np.radians(rng.uniform(-yaw_jitter_deg, yaw_jitter_deg)))
        Rt = rot2(th)
        pts = target + S @ Rt.T
        ins = patch.contains(pts)
        frac = float(ins.mean())
        if frac < min_support:
            continue
        zloc = float(np.nanmax(patch.height_at(pts[ins])))
        if Sh is not None:
            free = patch.obst_at(target + Sh @ Rt.T) - (zloc - patch.height)
            if (free < top.height + gap - 1e-4).any():
                continue
        yaw = psi + th
        Rw = rot2(yaw)
        xy = rot2(psi) @ target + bp[:2] - Rw @ fc
        pos = np.r_[xy, bp[2] + zloc + gap + top.z]
        pose = np.r_[pos, quat_mul(yaw_quat(yaw), top.quat)]
        info.update(tries=t + 1, support_frac=frac, yaw=yaw, support_z=bp[2] + zloc,
                    target_xy=rot2(psi) @ target + bp[:2])
        return (pose, info) if return_info else pose
    info['tries'] = max_tries
    return (None, info) if return_info else None


def fit_score(top, patch, n_yaw=12):
    """Deterministic score of placing RestPose `top` on `patch`:
      support_frac  best fraction of the footprint over the patch, footprint centroid at the patch
                    incenter, best of n_yaw yaws in [0, pi)
      margin        patch.inradius - footprint circumradius about its centroid (m); > 0 fits at any yaw
      area_ratio    footprint area / patch area
      clearance_ok  patch.clearance >= top.height
      fits          support_frac >= 0.999 and clearance_ok
      score         support_frac * clearance_ok"""
    fc = poly_centroid(top.footprint)
    S = _poly_samples(top.footprint, 96) - fc
    best = 0.0
    for th in np.linspace(0, np.pi, n_yaw, endpoint=False):
        best = max(best, float(patch.contains(patch.incenter + S @ rot2(th).T).mean()))
    r_out = float(np.linalg.norm(top.footprint - fc, axis=1).max()) if len(top.footprint) else 0.0
    cl = bool(patch.clearance >= top.height)
    return dict(support_frac=best, margin=patch.inradius - r_out, area_ratio=top.footprint_area / max(patch.area, 1e-12),
                clearance_ok=cl, fits=bool(best >= 0.999 and cl), score=best * cl)


# ---------------------------------------------------------------------------------------------------
# 4. analytic stack stability

def _section(verts, zs):
    """Points of the cross-section of convex piece `verts` (world) with plane z = zs."""
    z = verts[:, 2]
    if z.min() > zs or z.max() < zs:
        return np.zeros((0, 2))
    a, b = verts[z <= zs], verts[z > zs]
    if len(b) == 0:
        return a[np.abs(a[:, 2] - zs) < 1e-9, :2]
    t = ((zs - a[:, None, 2]) / (b[None, :, 2] - a[:, None, 2]))[..., None]
    return (a[:, None, :2] + t * (b[None, :, :2] - a[:, None, :2])).reshape(-1, 2)


def _tip_angles(pts, com, n_dirs, max_deg=90.0):
    """No-slip tipping angle per azimuth for a rigid body with contact points pts (m,3) and COM com (3,).
    Uses the closed form for (near-)coplanar horizontal contacts, otherwise bisection on the projection of
    contacts and COM along the tilted gravity onto a horizontal plane."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    if len(pts) < 3:
        return np.zeros(n_dirs)
    z0 = float(pts[:, 2].mean())
    if np.ptp(pts[:, 2]) < 2e-3:
        P = hull2d(pts[:, :2])
        return np.minimum(tilt_margins(P, com[:2], com[2] - z0, n_dirs), max_deg)
    dirs = azimuth_dirs(n_dirs)
    out = np.zeros(n_dirs)

    def inside(d, th):
        tau = np.tan(np.radians(th))
        P = hull2d(pts[:, :2] + (pts[:, 2:3] - z0) * tau * d[None])
        q = com[:2] + (com[2] - z0) * tau * d
        return len(P) >= 3 and poly_signed_dist(P, q[None])[0] > 0

    for k, d in enumerate(dirs):
        if not inside(d, 0.0):
            continue
        lo, hi = 0.0, max_deg
        if inside(d, max_deg - 1e-6):
            out[k] = max_deg
            continue
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if inside(d, mid) else (lo, mid)
        out[k] = lo
    return out


def analytic_stack_stability(objects, n_dirs=8, mu=0.6, support=None, contacts=None, return_details=False,
                             bottom_tol=None):
    """No-slip rigid tipping estimate of the critical tilt (deg) per azimuth for a stack.

    objects : list of (asset, pose7) or (asset, pose7, scale_mult), bottom-to-top.
    support : optional (n, n+1) bool, [i, j] = object i rests on object j, last column = floor
              (sim.Scene.support_graph()). Default: a chain, object i rests on i-1 and object 0 on the floor.
    contacts: optional list of n arrays (m_i, 3) of world contact points between object i and its
              supporters (None entries fall back to the geometric estimate).
    mu      : friction coefficient; the result is capped at atan(mu) (None = no cap).

    For each object i the load is i plus everything (transitively) resting on it; the support polygon is
    the hull of the contacts, else (upper footprint = its hull vertices within bottom_tol of its lowest
    point) intersected with the cross-section of the supporters' pieces just below that height (floor:
    the footprint itself). crit = min over objects of the per-direction tipping angle."""
    n = len(objects)
    W = []
    for o in objects:
        asset, pose7 = o[0], np.asarray(o[1], float)
        s = float(o[2]) if len(o) > 2 else 1.0
        Rm = quat_to_mat(pose7[3:])
        pieces = [(np.asarray(asset.piece(i)[0], float) * s) @ Rm.T + pose7[:3] for i in range(asset.n_pieces)]
        V = np.concatenate(pieces)
        W.append(dict(pieces=pieces, V=V, com=Rm @ (np.asarray(asset.com, float) * s) + pose7[:3],
                      mass=float(asset.mass) * s ** 3))
    if support is None:
        sup = [[n] if i == 0 else [i - 1] for i in range(n)]
    else:
        support = np.asarray(support, bool)
        sup = [list(np.nonzero(support[i])[0]) for i in range(n)]
    children = [[] for _ in range(n + 1)]
    for i, ss in enumerate(sup):
        for j in ss:
            children[j].append(i)
    per = []
    details = []
    for i in range(n):
        grp, stack = set(), [i]
        while stack:
            k = stack.pop()
            if k in grp:
                continue
            grp.add(k)
            stack.extend(children[k])
        grp = sorted(grp)
        ms = np.array([W[k]['mass'] for k in grp])
        com = (np.array([W[k]['com'] for k in grp]) * ms[:, None]).sum(0) / ms.sum()
        if contacts is not None and contacts[i] is not None and len(contacts[i]):
            pts = np.asarray(contacts[i], float).reshape(-1, 3)
            poly = hull2d(pts[:, :2])
        else:
            V = W[i]['V']
            zb = float(V[:, 2].min())
            tol = bottom_tol if bottom_tol is not None else max(0.002, 0.01 * float(np.ptp(V[:, :2], 0).max()))
            fp = hull2d(V[V[:, 2] <= zb + tol, :2])
            lower = [j for j in sup[i] if j < n]
            if not sup[i] or not lower:
                poly = fp
            else:
                # section of the supporters just below the contact; deeper sections are tried when the
                # shallow one covers < half the footprint (tilted or slightly separated surfaces)
                poly, fa = np.zeros((0, 2)), abs(poly_area(fp))
                for eps in (0.003, 0.01, 0.03):
                    sec = [_section(pv, zb - eps) for j in lower for pv in W[j]['pieces']]
                    sec = np.concatenate(sec) if sec else np.zeros((0, 2))
                    if len(sec) >= 3:
                        cand = clip_convex(fp, hull2d(sec))
                        if abs(poly_area(cand)) > abs(poly_area(poly)):
                            poly = cand
                        if abs(poly_area(poly)) >= 0.5 * fa:
                            break
            pts = np.c_[poly, np.full(len(poly), zb)] if len(poly) else np.zeros((0, 3))
        crit = _tip_angles(pts, com, n_dirs)
        per.append(crit)
        details.append(dict(obj=i, group=grp, com=com, support_poly=poly, crit_deg=crit))
    crit = np.min(per, axis=0) if per else np.zeros(n_dirs)
    if mu is not None:
        crit = np.minimum(crit, np.degrees(np.arctan(mu)))
    return (crit, details) if return_details else crit


# ---------------------------------------------------------------------------------------------------
# 5. principal axes (stick-figure descriptor)

@dataclass
class AxisInfo:
    centroid: np.ndarray     # (3,) area-weighted centroid of the surface points, canonical frame
    com: np.ndarray          # (3,) mass centre (asset.com)
    axes: np.ndarray         # (3,3) rows: unit PCA axes, right-handed, sorted by decreasing extent
    extents: np.ndarray      # (3,) full length of the object along each axis (hull vertices)
    sigmas: np.ndarray       # (3,) PCA std devs of the surface points along each axis
    segments: np.ndarray     # (3,2,3) per axis: endpoints of the line through centroid along it, clipped
    elongation: float        # extents[0] / extents[1]
    flatness: float          # extents[1] / extents[2]
    shape_class: str         # 'stick' (elongation >= 2.5), 'plate' (else flatness >= 2.5), 'blob'
    up_angle_deg: float      # angle between axes[0] and canonical +z, in [0, 90]

    @property
    def segment(self):
        return self.segments[0]


def principal_axes(asset, stick_ratio=2.5, plate_ratio=2.5, degenerate_ratio=0.9, canon_tol=0.05):
    """PCA of the surface points. If the covariance is already nearly diagonal in the canonical frame
    (off-diagonal Frobenius norm < canon_tol of the total; true for boxes, cylinders, most PartNet shapes,
    and for isotropic shapes whose PCA basis is arbitrary) the canonical axes are used, so sampling noise
    does not tilt axes by a degree or turn a cube's axes diagonal."""
    P = np.asarray(asset.points, float)
    c = P.mean(0)
    C = np.cov((P - c).T)
    V = np.concatenate([np.asarray(asset.hull_verts, float), P])
    canon = np.linalg.norm(C - np.diag(np.diag(C))) < canon_tol * np.linalg.norm(C)
    if canon:
        ax, w = np.eye(3), np.diag(C).copy()
    else:
        w, v = np.linalg.eigh(C)
        ax = v.T.copy()
    proj = (V - c) @ ax.T
    ext = np.ptp(proj, 0)
    o = np.argsort(-ext, kind='stable')
    ax, w = ax[o], w[o]
    # near-degenerate pairs (round / square cross-sections): the PCA basis inside the pair is arbitrary,
    # so align it with the canonical axis lying most in that plane (keeps squares and cylinders tidy)
    sig = np.sqrt(np.maximum(w, 0))
    for i, j in ((0, 1), (1, 2)):
        if not canon and sig[j] > degenerate_ratio * sig[i]:
            B = ax[[i, j]]
            best = max(range(3), key=lambda e: np.linalg.norm(B[:, e]))
            e = B[:, best] @ B
            e /= np.linalg.norm(e)
            g = B[int(np.argmin(np.abs(B @ e)))]
            f = g - (g @ e) * e
            f /= np.linalg.norm(f)
            pe, pf = np.ptp((V - c) @ e), np.ptp((V - c) @ f)
            ax[i], ax[j] = (e, f) if pe >= pf else (f, e)
    for k in range(2):
        j = np.argmax(np.abs(ax[k]))
        if ax[k, j] < 0:
            ax[k] = -ax[k]
    ax[2] = np.cross(ax[0], ax[1])
    proj = (V - c) @ ax.T
    lo, hi = proj.min(0), proj.max(0)
    ext = hi - lo
    segs = np.stack([np.stack([c + lo[k] * ax[k], c + hi[k] * ax[k]]) for k in range(3)])
    el = float(ext[0] / max(ext[1], 1e-9))
    fl = float(ext[1] / max(ext[2], 1e-9))
    cls = 'stick' if el >= stick_ratio else ('plate' if fl >= plate_ratio else 'blob')
    return AxisInfo(centroid=c, com=np.asarray(asset.com, float).copy(), axes=ax, extents=ext,
                    sigmas=np.sqrt(np.maximum(w, 0)), segments=segs, elongation=el, flatness=fl,
                    shape_class=cls, up_angle_deg=float(np.degrees(np.arccos(min(abs(ax[0, 2]), 1.0)))))


def world_segments(axis_info, pose7, scale_mult=1.0):
    """(3,2,3) principal segments of a placed object in world coordinates."""
    return pose_transform(axis_info.segments.reshape(-1, 3), pose7, scale_mult).reshape(3, 2, 3)


# ---------------------------------------------------------------------------------------------------
# 6. silhouettes

@dataclass
class Silhouette:
    mask: np.ndarray         # (res,res) bool, mask[iy, ix]; pixel centre = origin + (ix+.5, iy+.5)*pixel_size
    outline: list            # outer boundaries, list of (k,2) polygons in plane metres (u, v coordinates)
    holes: list              # hole boundaries, same format
    origin: np.ndarray       # (2,) plane coords of the image corner (ix=0, iy=0)
    pixel_size: float        # metres per pixel
    u: np.ndarray            # (3,) 3D unit vector of image +x
    v: np.ndarray            # (3,) 3D unit vector of image +y
    view_dir: np.ndarray     # (3,) viewing direction (from the eye into the scene); u x v = -view_dir
    area: float              # m^2
    labels: np.ndarray = None  # (res,res) int16 per-object index, -1 background (scene_silhouette only)

    @property
    def bbox_fill(self):
        """area / area of the axis-aligned (u, v) bounding rectangle of the mask."""
        if not self.mask.any():
            return 0.0
        iy, ix = np.nonzero(self.mask)
        return float(self.mask.sum() / ((np.ptp(ix) + 1) * (np.ptp(iy) + 1)))


def _view_frame(view_dir, up_hint):
    d = np.asarray(view_dir, float)
    d = d / np.linalg.norm(d)
    if up_hint is None:
        up_hint = Z if abs(d[2]) < 0.95 else np.array([0.0, 1.0, 0.0])
    v = np.asarray(up_hint, float) - d * (d @ up_hint)
    if np.linalg.norm(v) < 1e-9:
        v = np.array([0.0, 1.0, 0.0]) - d * d[1]
    v /= np.linalg.norm(v)
    return d, np.cross(d, v), v


def _rasterize(polys_by_obj, res, pad, extent=None):
    from PIL import Image, ImageDraw
    allp = np.concatenate([p for ps in polys_by_obj for p in ps]) if any(polys_by_obj) else np.zeros((1, 2))
    if extent is None:
        lo, hi = allp.min(0), allp.max(0)
        size = float((hi - lo).max()) * (1 + 2 * pad) + 1e-9
        origin = (lo + hi) / 2 - size / 2
    else:
        origin, size = np.asarray(extent[0], float), float(extent[1])
    px = size / res
    lab = Image.new('I', (res, res), -1)
    dr = ImageDraw.Draw(lab)
    for k, ps in enumerate(polys_by_obj):
        for p in ps:
            q = (p - origin) / px - 0.5
            if len(q) >= 3:
                dr.polygon([tuple(x) for x in q], fill=k)
            elif len(q) == 2:
                dr.line([tuple(x) for x in q], fill=k)
    return np.array(lab, dtype=np.int32), origin, px


def _trace(mask, origin, px):
    import contourpy
    from matplotlib.path import Path as MPath
    if not mask.any():
        return [], []
    m = np.pad(mask.astype(float), 1)
    lines = contourpy.contour_generator(z=m).lines(0.5)
    polys = [origin + (np.asarray(l)[:, :2] - 1 + 0.5) * px for l in lines if len(l) >= 3]
    polys.sort(key=lambda p: -abs(poly_area(p)))
    outer, holes = [], []
    for i, p in enumerate(polys):
        depth = sum(MPath(q).contains_point(p[0]) for q in polys[:i])
        (holes if depth % 2 else outer).append(p)
    return outer, holes


def silhouette(pieces_world, view_dir, up_hint=None, res=128, pad=0.05, _labels=None):
    """Orthographic silhouette of convex pieces [(verts (V,3), faces)] seen along view_dir."""
    d, u, v = _view_frame(view_dir, up_hint)
    polys = [hull2d(np.asarray(pv, float) @ np.c_[u, v]) for pv, _ in pieces_world]
    lab, origin, px = _rasterize([polys], res, pad)
    mask = lab >= 0
    outer, holes = _trace(mask, origin, px)
    return Silhouette(mask=mask, outline=outer, holes=holes, origin=origin, pixel_size=px, u=u, v=v,
                      view_dir=d, area=float(mask.sum() * px * px))


def object_silhouettes(asset, axis_info=None, res=128, pad=0.05):
    """3 silhouettes of the object in its canonical frame looking along each principal axis.
    [0]: along axes[2] (largest face), image x = axes[0], y = axes[1]
    [1]: along axes[1],               image x = axes[0], y = axes[2]
    [2]: along axes[0],               image x = axes[1], y = axes[2]"""
    ai = axis_info or principal_axes(asset)
    a = ai.axes
    pcs = [(np.asarray(asset.piece(i)[0], float), None) for i in range(asset.n_pieces)]
    return [silhouette(pcs, -a[2], a[1], res, pad), silhouette(pcs, a[1], a[2], res, pad),
            silhouette(pcs, -a[0], a[2], res, pad)]


def scene_silhouette(objects, view_dir, up_hint=None, res=128, pad=0.05):
    """Union silhouette of placed objects [(asset, pose7[, scale_mult])] plus `labels` (res,res) int16
    object index per pixel (-1 background); nearer objects (smaller mean depth along view_dir) win."""
    d, u, v = _view_frame(view_dir, up_hint)
    polys, depth = [], []
    for o in objects:
        asset, pose7 = o[0], o[1]
        s = float(o[2]) if len(o) > 2 else 1.0
        pw = [pose_transform(asset.piece(i)[0], pose7, s) for i in range(asset.n_pieces)]
        polys.append([hull2d(p @ np.c_[u, v]) for p in pw])
        depth.append(float((np.concatenate(pw) @ d).mean()))
    order = np.argsort(-np.array(depth))            # far first, near drawn last
    lab, origin, px = _rasterize([polys[k] for k in order], res, pad)
    labels = np.where(lab >= 0, order[np.maximum(lab, 0)], -1).astype(np.int16)
    mask = labels >= 0
    outer, holes = _trace(mask, origin, px)
    return Silhouette(mask=mask, outline=outer, holes=holes, origin=origin, pixel_size=px, u=u, v=v,
                      view_dir=d, area=float(mask.sum() * px * px), labels=labels)


# ---------------------------------------------------------------------------------------------------
# 7. cache, summary table, QA figures, CLI

STANDABLE_MIN_AREA = 25e-4      # m^2: a reachable non-cavity patch at least 5 x 5 cm ...
STANDABLE_MIN_INRADIUS = 0.02   # ... containing a 4 cm disc counts as "can be stood on"
CAN_STAND_MIN_MARGIN = 5.0      # deg: a rest pose whose smallest tilt margin is >= 5 deg counts as "can stand"


def _sil_pack(s):
    return dict(mask=np.packbits(s.mask), shape=s.mask.shape, outline=s.outline, holes=s.holes, origin=s.origin,
                pixel_size=s.pixel_size, u=s.u, v=s.v, view_dir=s.view_dir, area=s.area)


def _sil_unpack(d):
    d = dict(d)
    shape = d.pop('shape')
    d['mask'] = np.unpackbits(d['mask'])[:shape[0] * shape[1]].reshape(shape).astype(bool)
    return Silhouette(**d)


def _best_patch(patches, reachable_only=True, standable=False):
    ps = [p for p in patches if (p.reachable or not reachable_only)]
    if standable:
        ps = [p for p in ps if not p.is_cavity and p.area >= STANDABLE_MIN_AREA and p.inradius >= STANDABLE_MIN_INRADIUS]
    return max(ps, key=lambda p: p.area) if ps else None


def summary_row(asset, rest, patches, axis, sils):
    nan = float('nan')
    ext = np.asarray(asset.bbox_max) - np.asarray(asset.bbox_min)
    row = dict(anno_id=asset.anno_id, category=asset.category, mass=float(asset.mass),
               ex=float(ext[0]), ey=float(ext[1]), ez=float(ext[2]), n_stable=len(rest),
               top_prob=max([r.prob for r in rest], default=0.0))
    up = [i for i, r in enumerate(rest) if r.is_upright]
    ui = up[0] if up else None
    ref = ui if ui is not None else (int(np.argmax([r.prob for r in rest])) if rest else None)
    row['upright_stable'] = ui is not None
    for k, i in (('upright', ui), ('ref', ref)):
        r = rest[i] if i is not None else None
        row[f'{k}_prob'] = r.prob if r else nan
        row[f'{k}_min_margin_deg'] = r.min_margin_deg if r else nan
        row[f'{k}_footprint_area'] = r.footprint_area if r else nan
        row[f'{k}_com_height'] = r.com_height if r else nan
        row[f'{k}_height'] = r.height if r else nan
    row['footprint_area'] = row['ref_footprint_area']
    row['ref_is_upright'] = ui is not None
    if ref is not None:
        ps, z = patches[ref], rest[ref].z
        big = max(ps, key=lambda p: p.area) if ps else None
        br = _best_patch(ps)
        bs = _best_patch(ps, standable=True)
        row.update(n_patches=len(ps), largest_patch_area=big.area if big else 0.0,
                   largest_patch_height=big.height + z if big else nan,
                   largest_patch_clearance=big.clearance if big else nan,
                   largest_patch_reachable=bool(big.reachable) if big else False,
                   largest_patch_part=big.part_name if big else '',
                   reachable_area=br.area if br else 0.0, reachable_height=br.height + z if br else nan,
                   reachable_inradius=br.inradius if br else 0.0, reachable_part=br.part_name if br else '',
                   n_reachable=sum(p.reachable for p in ps), n_sheltered=sum(not p.reachable for p in ps),
                   has_cavity=any(p.is_cavity for p in ps),
                   cavity_depth=max([p.cavity_depth for p in ps if p.is_cavity], default=0.0),
                   standable_ref=bs is not None)
    else:
        row.update(n_patches=0, largest_patch_area=0.0, largest_patch_height=nan, largest_patch_clearance=nan,
                   largest_patch_reachable=False, largest_patch_part='', reachable_area=0.0, reachable_height=nan,
                   reachable_inradius=0.0, reachable_part='', n_reachable=0, n_sheltered=0, has_cavity=False,
                   cavity_depth=0.0, standable_ref=False)
    row['standable_any'] = any(_best_patch(ps, standable=True) is not None for ps in patches)
    row['can_stand'] = any(r.min_margin_deg >= CAN_STAND_MIN_MARGIN for r in rest)
    row['max_min_margin_deg'] = max([r.min_margin_deg for r in rest], default=0.0)
    row.update(elongation=axis.elongation, flatness=axis.flatness, shape_class=axis.shape_class,
               main_axis_len=float(axis.extents[0]), axis_up_angle_deg=axis.up_angle_deg,
               face_area=sils[0].area, face_fill=sils[0].bbox_fill)
    return row


def compute_geom(asset):
    rest = stable_poses(asset)
    patches = [support_surfaces(asset, r.quat) for r in rest]
    if rest and rest[0].is_upright and np.allclose(rest[0].quat, [1, 0, 0, 0]):
        upright_patches = patches[0]
    else:
        upright_patches = support_surfaces(asset)
    for ps in patches + [upright_patches]:
        for p in ps:
            p._mask = None
    axis = principal_axes(asset)
    sils = object_silhouettes(asset, axis)
    return dict(version=GEOM_VERSION, anno_id=asset.anno_id, category=asset.category, rest_poses=rest,
                patches=patches, upright_patches=upright_patches, axis=axis, silhouettes=sils,
                summary=summary_row(asset, rest, patches, axis, sils))


class _GeomUnpickler(pickle.Unpickler):
    """Cache files written by `python -m stackgen.geometry` pickled the classes under `__main__`."""

    def find_class(self, module, name):
        if module == '__main__' and name in globals():
            return globals()[name]
        return super().find_class(module, name)


def geom_cache(anno_id, recompute=False, root=None, asset=None):
    """Compute-once cache: dict(version, anno_id, category, rest_poses [RestPose], patches [[Patch] per rest
    pose], upright_patches [Patch] (identity quat), axis AxisInfo, silhouettes [3 Silhouette], summary dict).
    Stored as GEOM/<anno_id>.pkl.gz; synthetic ids go to GEOM/synth/."""
    anno_id = str(anno_id)
    root = Path(root) if root is not None else (GEOM / 'synth' if anno_id.startswith('synth_') else GEOM)
    path = root / f'{anno_id}.pkl.gz'
    if path.exists() and not recompute:
        try:
            with gzip.open(path, 'rb') as f:
                d = _GeomUnpickler(f).load()
            if d.get('version') == GEOM_VERSION:
                d['silhouettes'] = [_sil_unpack(s) for s in d['silhouettes']]
                return d
        except Exception:
            pass
    asset = asset if asset is not None else load_asset(anno_id)
    d = compute_geom(asset)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f'.{anno_id}.{os.getpid()}.tmp'
    with gzip.open(tmp, 'wb', compresslevel=4) as f:
        pickle.dump({**d, 'silhouettes': [_sil_pack(s) for s in d['silhouettes']]}, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)
    return d


def qa_figure(asset, path, cache=None, max_poses=3):
    """Side (xz), top (xy) and side (yz) views per rest pose with patches, footprint, COM and main axis;
    last row: the largest-face silhouette with its outline and the projected main segment."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly

    d = cache if cache is not None else compute_geom(asset)
    rest = d['rest_poses'][:max_poses]
    pats = d['patches'][:max_poses]
    if not rest:
        rest = [None]
        pats = [d['upright_patches']]
    nr = len(rest) + 1
    fig, axs = plt.subplots(nr, 3, figsize=(13, 3.6 * nr))
    axs = np.atleast_2d(axs)
    cols = plt.cm.tab10.colors
    for r_i, (r, ps) in enumerate(zip(rest, pats)):
        quat = r.quat if r is not None else np.array([1.0, 0, 0, 0])
        pose = r.pose7 if r is not None else np.r_[0, 0, -asset.bbox_min[2], 1, 0, 0, 0]
        zoff = pose[2]
        pcs = [pose_transform(asset.piece(i)[0], pose) for i in range(asset.n_pieces)]
        seg = world_segments(d['axis'], pose)[0]
        for c_i, (ia, ib, name) in enumerate([(0, 2, 'side x-z'), (0, 1, 'top x-y'), (1, 2, 'side y-z')]):
            ax = axs[r_i, c_i]
            for pv in pcs:
                h = hull2d(pv[:, [ia, ib]])
                if len(h) >= 3:
                    ax.add_patch(MPoly(h, closed=True, fc=(0.6, 0.6, 0.6, 0.35), ec=(0.3, 0.3, 0.3, 0.6), lw=0.5))
            for k, p in enumerate(ps[:8]):
                col = cols[k % 10]
                cen = p.grid_origin + (p.cells_ij + 0.5) * p.cell
                if ib == 2:
                    xs = cen[:, ia]
                    ls = '--' if p.is_cavity else ('-' if p.reachable else ':')
                    ax.plot([xs.min(), xs.max()], [p.height + zoff] * 2, ls, color=col, lw=2.5)
                else:
                    ax.scatter(cen[:, 0], cen[:, 1], s=2, color=col, marker='s', lw=0)
                    ax.add_patch(MPoly(p.polygon, closed=True, fill=False, ec=col, lw=0.8))
                    ax.text(*p.centroid, str(k), color='k', fontsize=8, ha='center', va='center')
            if r is not None:
                com3 = np.r_[r.com_xy, r.com_height]
                if ib == 2:
                    ax.axhline(0, color='k', lw=1)
                    fpx = r.footprint[:, ia]
                    ax.plot([fpx.min(), fpx.max()], [0, 0], color='r', lw=3)
                else:
                    ax.add_patch(MPoly(r.footprint, closed=True, fill=False, ec='r', lw=1.5))
                ax.plot(com3[ia], com3[ib], 'r*', ms=10)
            ax.plot(seg[:, ia], seg[:, ib], 'm-', lw=1.5)
            ax.set_aspect('equal')
            ax.autoscale_view()
            if c_i == 2:
                ax.set_title(name, fontsize=8)
        if r is not None:
            hdr = (f'pose {r_i}: {"UPRIGHT " if r.is_upright else ""}p={r.prob:.2f} z={r.z:.3f} '
                   f'min tilt={r.min_margin_deg:.1f}deg com_h={r.com_height:.3f}')
        else:
            hdr = 'no stable pose (canonical orientation shown)'
        lines = [f'{k}: A={p.area * 1e4:.0f}cm2 h={p.height + zoff:.3f} clr={p.clearance:.2f} '
                 f'{"R" if p.reachable else "-"}{"C" if p.is_cavity else ""} {p.part_name.split("/")[-1]}'
                 for k, p in enumerate(ps[:6])]
        axs[r_i, 0].set_title(hdr + '\nside x-z (red: footprint, *: COM, magenta: main axis)', fontsize=8, loc='left')
        axs[r_i, 1].set_title('\n'.join(['top x-y; patches (R reachable, C cavity):'] + lines), fontsize=7, loc='left')
    # silhouette row
    for k in range(3):
        ax = axs[-1, k]
        s = d['silhouettes'][k]
        ext = [s.origin[0], s.origin[0] + s.pixel_size * s.mask.shape[1],
               s.origin[1], s.origin[1] + s.pixel_size * s.mask.shape[0]]
        ax.imshow(s.mask, origin='lower', extent=ext, cmap='Greys', alpha=0.4)
        for o in s.outline:
            ax.plot(o[:, 0], o[:, 1], 'b-', lw=1)
        for o in s.holes:
            ax.plot(o[:, 0], o[:, 1], 'c-', lw=1)
        sg = d['axis'].segments[0]
        ax.plot(sg @ s.u, sg @ s.v, 'm-', lw=1.5)
        ax.set_aspect('equal')
        ax.set_title(f'silhouette {k} area={s.area * 1e4:.0f}cm2 fill={s.bbox_fill:.2f}', fontsize=8)
    a = d['axis']
    fig.suptitle(f'{asset.anno_id} {asset.category} mass={asset.mass:.2f}kg  axis: {a.shape_class} '
                 f'elong={a.elongation:.1f} flat={a.flatness:.1f} up={a.up_angle_deg:.0f}deg', fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def _work(args):
    anno_id, force, fig_dir = args
    t0 = time.time()
    try:
        d = geom_cache(anno_id, recompute=force)
        if fig_dir is not None:
            qa_figure(load_asset(anno_id), Path(fig_dir) / f'{d["category"]}_{anno_id}.png', cache=d)
        return dict(d['summary'], geom_s=round(time.time() - t0, 2), error='')
    except Exception as e:
        import traceback
        return dict(anno_id=str(anno_id), error=f'{type(e).__name__}: {e}', tb=traceback.format_exc())


def main(argv=None):
    ap = argparse.ArgumentParser(description='Fill the geometry cache for all built assets and write the summary.')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--ids', nargs='*', help='anno ids (default: all ok rows of assets/index.csv)')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--force', action='store_true', help='recompute cached entries')
    ap.add_argument('--figures', type=int, default=0, help='also write QA figures for the first N ids per category')
    ap.add_argument('--out', default=str(GEOM / 'summary.parquet'))
    args = ap.parse_args(argv)
    import multiprocessing as mp
    import pandas as pd

    idx = pd.read_csv(ASSETS / 'index.csv', dtype={'anno_id': str}) if (ASSETS / 'index.csv').exists() else None
    cats = dict(zip(idx.anno_id, idx.category)) if idx is not None else {}
    if args.ids:
        ids = list(args.ids)
    else:
        idx = idx[idx.status == 'ok']
        idx = idx[[(ASSETS / f'{a}.npz').exists() for a in idx.anno_id]]
        ids = list(idx.anno_id)
    if args.limit:
        ids = ids[:args.limit]
    fig_ids, per = set(), {}
    for a in ids:
        c = cats.get(a, '')
        if per.get(c, 0) < args.figures:
            fig_ids.add(a)
            per[c] = per.get(c, 0) + 1
    fig_dir = QA / 'geometry'
    jobs = [(a, args.force, fig_dir if a in fig_ids else None) for a in ids]
    rows, errs, t0 = [], [], time.time()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    with mp.get_context('fork').Pool(args.workers, maxtasksperchild=50) as pool:
        for k, r in enumerate(pool.imap_unordered(_work, jobs, chunksize=1)):
            (errs if r.get('error') else rows).append(r)
            if (k + 1) % 50 == 0 or k + 1 == len(jobs):
                print(f'[geometry] {k + 1}/{len(jobs)} ok={len(rows)} err={len(errs)} {time.time() - t0:.0f}s', flush=True)
    for e in errs[:10]:
        print('ERROR', e['anno_id'], e['error'], file=sys.stderr)
    if errs:
        GEOM.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(errs).to_csv(GEOM / 'errors.csv', index=False)
    if not args.ids:   # full table: merge with any previously cached rows not in this run
        df = pd.DataFrame(rows)
        df.to_parquet(args.out, index=False)
        print(f'[geometry] wrote {args.out} ({len(df)} rows)')
    else:
        print(pd.DataFrame(rows).T.to_string())


if __name__ == '__main__':
    from stackgen import geometry as _geometry
    _geometry.main()
