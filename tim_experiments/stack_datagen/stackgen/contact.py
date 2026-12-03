"""Object-agnostic contact model: does object A stand on object B, and how far can the pair be tilted?

Everything here is computed from each object's own geometry, never from trials of the pair. See GENERALIZE.md.

Per object (once, cached): for each stable rest pose, a top height map (the highest surface over every xy cell) and
a bottom height map (the lowest surface), at a fixed number of cells across the object, plus mass and centre of
mass. Cost is linear in the number of objects.

Per placement (A on B at a world pose): drop A straight down until it touches B (or the floor), take the cells
that touch (gap within `tol`), and read off
  - stands: A's centre of mass projects inside the convex hull of the touching cells, the pair's combined centre
    of mass projects inside B's floor footprint, and A does not reach the floor;
  - critical tilt per world azimuth k*45 deg: min(atan(d_k / h) for A on B, atan(D_k / H) for the pair on the
    floor, atan(mu)), with d_k / D_k the distance from the centre-of-mass projection to the support-polygon edge
    along azimuth k and h / H the centre-of-mass height above the contact plane / floor.

    from stackgen import contact as C
    d = C.describe('scan_mug')                                       # cached per object
    s = C.score_poses('scan_mug', 1.0, top_pose7, 'scan_bowl', 1.0, base_pose7)   # dict, see score_maps
    props = C.propose('scan_mug', 1.0, 'scan_bowl', 1.0, base_pose7, base_rest_quat, k=8)   # ranked pose7s

`propose` returns resting guesses (dropped to contact); lift them a few mm before simulating
(eval_placement.drop_pose does exactly that).
"""
import os
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import geometry as G
from .paths import DATA

CONTACT = DATA / 'contact'
DESC = CONTACT / 'desc'
MU = 0.6
SLIDE_DEG = float(np.degrees(np.arctan(MU)))     # 30.96: friction limit, both interfaces
N_CELLS = 96                                      # cells across the largest xy extent of an object
CELL_MIN, CELL_MAX = 0.001, 0.025                 # m
TOL_ABS, TOL_REL = 0.0015, 0.25                   # stands: contact tolerance = TOL_ABS + TOL_REL * coarser cell
TOL_TILT = 0.0003                                 # tilt: contacts within 0.3 mm (both fit on 3,000 train trials)
FLOOR_GAP = 0.001                                 # A must stay this far above the floor (stacked definition)
DESC_VERSION = 1
DIRS8 = np.c_[np.cos(2 * np.pi * np.arange(8) / 8), np.sin(2 * np.pi * np.arange(8) / 8)]


# ================================================================================================
# small rotation helpers (wxyz)

def qmat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qyaw(t):
    return np.array([np.cos(t / 2), 0.0, 0.0, np.sin(t / 2)])


def rot2(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def yaw_of(R_world, R_rest):
    """Yaw psi such that R_world ~= Rz(psi) @ R_rest."""
    M = R_world @ R_rest.T
    return float(np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1]))


# ================================================================================================
# height maps

@dataclass
class Maps:
    """Top / bottom height maps of an object in a fixed orientation (no yaw, no translation).

    Frame: the object's canonical origin rotated by R (world-aligned axes), scaled by `scale`. Cell (i, j) centre
    is origin + (i + 0.5, j + 0.5) * cell. top = -inf / bot = +inf where the object has no material."""
    top: np.ndarray            # (nx, ny) float32
    bot: np.ndarray            # (nx, ny) float32
    origin: np.ndarray         # (2,)
    cell: float
    com: np.ndarray            # (3,) centre of mass in this frame
    mass: float
    R: np.ndarray = None       # (3,3) canonical -> this frame
    z_lo: float = 0.0          # lowest point (bottom map min)
    z_hi: float = 0.0
    extra: dict = field(default_factory=dict)

    def scaled(self, s):
        if s == 1.0:
            return self
        return Maps(self.top * s, self.bot * s, self.origin * s, self.cell * s, self.com * s, self.mass * s ** 3,
                    self.R, self.z_lo * s, self.z_hi * s)

    def cells(self, which):
        """(n, 3) points (cell centre xy, height) where the map has material."""
        M = self.top if which == 'top' else self.bot
        ii, jj = np.nonzero(np.isfinite(M))
        xy = self.origin + (np.c_[ii, jj] + 0.5) * self.cell
        return np.c_[xy, M[ii, jj]]

    def cells_cached(self, which):
        k = '_cells_' + which
        if k not in self.extra:
            self.extra[k] = self.cells(which)
        return self.extra[k]

    def lookup(self, which, xy):
        """Height at local xy (n, 2) (nearest cell); -inf (top) / +inf (bot) outside."""
        M = self.top if which == 'top' else self.bot
        ij = np.floor((xy - self.origin) / self.cell).astype(np.int64)
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < M.shape[0]) & (ij[:, 1] < M.shape[1])
        out = np.full(len(xy), -np.inf if which == 'top' else np.inf, np.float64)
        out[ok] = M[ij[ok, 0], ij[ok, 1]]
        return out


def _posed_planes(asset, R):
    out = []
    for (_, A, b, V) in G._piece_planes(asset):
        out.append((A @ R.T, b, V @ R.T))
    return out


def height_maps(asset, R=np.eye(3), scale=1.0, cell=None, n_cells=N_CELLS):
    """Maps of `asset` rotated by R (canonical -> world-aligned frame) at scale_mult `scale`.

    Exact for the convex collision pieces at the cell centres: for every vertical line the top of a piece is the
    smallest upper bound of its upward-facing half-spaces, the bottom the largest lower bound."""
    R = np.asarray(R, float)
    planes = _posed_planes(asset, R)
    V = np.concatenate([p[2] for p in planes]) if planes else np.asarray(asset.hull_verts, float) @ R.T
    lo, hi = V[:, :2].min(0), V[:, :2].max(0)
    if cell is None:
        cell = float(np.clip((hi - lo).max() / n_cells, CELL_MIN, CELL_MAX))
    cell = float(cell)
    nx, ny = (np.ceil((hi - lo) / cell).astype(int) + 1)
    origin = lo - 0.5 * cell * ((np.r_[nx, ny]) - (hi - lo) / cell)   # centre the grid on the bbox
    top = np.full((nx, ny), -np.inf)
    bot = np.full((nx, ny), np.inf)
    for (A, b, Vp) in planes:
        plo, phi = Vp[:, :2].min(0), Vp[:, :2].max(0)
        i0, j0 = np.maximum(np.floor((plo - origin) / cell - 0.5).astype(int), 0)
        i1, j1 = np.minimum(np.ceil((phi - origin) / cell - 0.5).astype(int), [nx - 1, ny - 1])
        if i1 < i0 or j1 < j0:
            continue
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing='ij')
        ii, jj = ii.ravel(), jj.ravel()
        P = origin + (np.c_[ii, jj] + 0.5) * cell
        rhs = b[None] - P @ A[:, :2].T                       # (m, F): A_z z <= rhs
        az = A[:, 2]
        up, dn = az > 1e-7, az < -1e-7
        vert = ~(up | dn)
        zt = (rhs[:, up] / az[up]).min(1) if up.any() else np.full(len(P), np.inf)
        zb = (rhs[:, dn] / az[dn]).max(1) if dn.any() else np.full(len(P), -np.inf)
        ok = zt >= zb - 1e-9
        if vert.any():
            ok &= (rhs[:, vert] >= -1e-7).all(1)
        if not ok.any():
            continue
        ii, jj, zt, zb = ii[ok], jj[ok], zt[ok], zb[ok]
        np.maximum.at(top, (ii, jj), zt)
        np.minimum.at(bot, (ii, jj), zb)
    com = R @ np.asarray(asset.com, float)
    m = Maps(top.astype(np.float32), bot.astype(np.float32), origin, cell, com, float(asset.mass), R,
             float(V[:, 2].min()), float(V[:, 2].max()))
    return m.scaled(scale)


# ================================================================================================
# scoring one placement

def _signed_tilts(xy, com_xy, h, dirs=DIRS8):
    """Signed tipping angle (deg) per direction of a body with support points xy (n,2), COM projection com_xy,
    COM height h above the support plane. Inside: atan(ray exit / h) > 0. Outside / degenerate: atan(-dist / h)."""
    h = max(float(h), 1e-4)
    if len(xy) == 0:
        return np.full(len(dirs), -90.0), -np.inf
    P = G.hull2d(xy)
    if len(P) >= 3 and abs(G.poly_area(P)) > 1e-10:
        sd = float(G.poly_signed_dist(P, com_xy[None])[0])
        if sd >= 0:
            d = G.ray_exit(P, com_xy, dirs)
            return np.degrees(np.arctan2(d, h)), sd
        # outside: distance to the polygon (exact via edges)
        dist = _dist_to_poly(P, com_xy)
        return np.full(len(dirs), np.degrees(np.arctan2(-dist, h))), -dist
    dist = _dist_to_poly(P, com_xy)
    return np.full(len(dirs), np.degrees(np.arctan2(-dist, h))), -dist


def _dist_to_poly(P, p):
    P = np.asarray(P, float).reshape(-1, 2)
    if len(P) == 1:
        return float(np.linalg.norm(P[0] - p))
    A, B = P, np.roll(P, -1, 0)
    AB = B - A
    t = np.clip(((p - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-18), 0, 1)
    return float(np.linalg.norm(A + t[:, None] * AB - p, axis=1).min())


def _to_local(xy, yaw, t):
    return (xy - t[:2]) @ rot2(yaw)          # == rot2(-yaw) @ (xy - t)


def _to_world(xy, yaw, t):
    return xy @ rot2(yaw).T + t[:2]


def _closest_on_hull(S2, p):
    H = G.hull2d(S2)
    if len(H) == 1:
        return H[0]
    A, B = (H, np.roll(H, -1, 0)) if len(H) >= 3 else (H[:1], H[1:2])
    AB = B - A
    t = np.clip(((p - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-18), 0, 1)
    Q = A + t[:, None] * AB
    return Q[np.argmin(np.linalg.norm(Q - p, axis=1))]


_ALPHAS = np.radians(np.r_[np.arange(0.25, 10.01, 0.25), np.arange(11, 90.1, 1.0)])


def _tip_once(P, c, S, zB, tol):
    """Rotate A (bottom points P, COM c) about the support-hull point nearest to the COM projection, downhill,
    until a point not on the pivot touches B. -> (P, c, contacts, angle deg) or None if it reaches the floor first
    or nothing stops it within 90 deg."""
    p2 = _closest_on_hull(S[:, :2], c[:2])
    u = c[:2] - p2
    nu = np.linalg.norm(u)
    if nu < 1e-9:
        return None
    u /= nu
    piv = np.r_[p2, np.median(S[:, 2])]
    axis = np.r_[-u[1], u[0], 0.0]                   # z x u: rotating by +alpha about it moves +u downward
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    D = P - piv
    dist_axis = np.abs(D[:, :2] @ u)                  # horizontal distance from the pivot line
    far = dist_axis > 2 * tol + 1e-3
    if not far.any():
        return None
    Df = D[far]
    if len(Df) > 800:
        Df = Df[np.linspace(0, len(Df) - 1, 800).astype(int)]
    KK = K @ K
    Rs = np.eye(3)[None] + np.sin(_ALPHAS)[:, None, None] * K[None] + (1 - np.cos(_ALPHAS))[:, None, None] * KK[None]
    Q = np.einsum('aij,nj->ani', Rs, Df) + piv                 # (n_alpha, n, 3)
    zq = zB(Q[..., :2].reshape(-1, 2)).reshape(Q.shape[:2])
    hitB = ((Q[..., 2] - zq) <= 0).any(1)
    hitF = (Q[..., 2] <= FLOOR_GAP).any(1)
    ia = np.flatnonzero(hitB | hitF)
    if not len(ia) or hitF[ia[0]]:
        return None
    R = Rs[ia[0]]
    Pn = D @ R.T + piv
    gn = Pn[:, 2] - zB(Pn[:, :2])
    m = gn <= tol
    Sn = Pn[m].copy()
    Sn[:, 2] -= np.maximum(gn[m], 0)
    cn = R @ (c - piv) + piv
    return Pn, cn, Sn, float(np.degrees(_ALPHAS[ia[0]])), np.maximum(gn[m], 0)


def score_maps(mA, yawA, tA, mB, yawB, tB, tol=None, mu=MU, floor_fp=None, return_contacts=False, max_tips=3,
               tol_tilt=TOL_TILT):
    """Analytic stability of A (maps mA, yaw yawA, translation tA of its map frame) dropped vertically onto B.

    tA[2] is the height of A's frame origin at release; A is lowered until its first contact (B or floor).
    Returns dict(stands_score deg (signed, >0 = stands), tilt (8,) deg predicted critical tilt per world azimuth,
    tilt_min, top_tilt (8,), floor_tilt (8,), dz drop, on_floor (A reaches the floor first), contact_frac
    (touching cells / A's bottom cells), n_contact, contact_area m^2, h_com (A's COM above the contact plane),
    sd_top m (signed COM distance to the contact hull), pose_z (A's frame z after the drop))."""
    tA, tB = np.asarray(tA, float), np.asarray(tB, float)
    cell = max(mA.cell, mB.cell)
    tol = TOL_ABS + TOL_REL * cell if tol is None else tol
    a = mA.cells_cached('bot')                                 # A's bottom cells, local
    aw = _to_world(a[:, :2], yawA, tA)
    za = a[:, 2] + tA[2]
    zb_at_a = mB.lookup('top', _to_local(aw, yawB, tB)) + tB[2]
    b = mB.cells_cached('top')
    if len(aw):                                                # only B's cells under A's xy box matter
        lo, hi = aw.min(0) - mA.cell, aw.max(0) + mA.cell
        cl = _to_local(np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], [hi[0], hi[1]]]), yawB, tB)
        llo, lhi = cl.min(0), cl.max(0)
        b = b[(b[:, 0] >= llo[0]) & (b[:, 0] <= lhi[0]) & (b[:, 1] >= llo[1]) & (b[:, 1] <= lhi[1])]
    bw = _to_world(b[:, :2], yawB, tB)
    zb = b[:, 2] + tB[2]
    za_at_b = mA.lookup('bot', _to_local(bw, yawA, tA)) + tA[2]
    g1 = za - zb_at_a                                          # gaps over A's cells (inf where no B)
    g2 = za_at_b - zb                                          # gaps over B's cells (inf where no A)
    gmin = min(g1.min() if len(g1) else np.inf, g2.min() if len(g2) else np.inf)
    floor_gap = float(za.min())                                # A's lowest point above the floor
    out = dict(dz=np.nan, on_floor=False, contact_frac=0.0, n_contact=0, contact_area=0.0, h_com=np.nan,
               sd_top=-np.inf, pose_z=np.nan, tol=tol)
    if not np.isfinite(gmin) or floor_gap <= gmin + FLOOR_GAP:
        out.update(stands_score=-90.0, tilt=np.zeros(8), tilt_min=0.0, top_tilt=np.full(8, -90.0),
                   floor_tilt=np.zeros(8), on_floor=True, dz=floor_gap)
        return out
    dz = float(gmin)
    c1 = g1 <= dz + tol
    c2 = g2 <= dz + tol
    pts = np.r_[np.c_[aw[c1], zb_at_a[c1]], np.c_[bw[c2], zb[c2]]]
    pgap = np.r_[g1[c1], g2[c2]] - dz
    comA = np.r_[_to_world(mA.com[None, :2], yawA, tA)[0], mA.com[2] + tA[2] - dz]
    zc = float(np.median(pts[:, 2]))
    h = comA[2] - zc
    top_t, sd = _signed_tilts(pts[:, :2], comA[:2], h)
    n_tips, tip_deg = 0, 0.0
    if sd < 0 and max_tips > 0:            # quasi-static settling: tip about the support edge until a new contact
        P = np.c_[aw, za - dz]
        if len(P) > 2500:
            P = P[np.linspace(0, len(P) - 1, 2500).astype(int)]
        zB = lambda xy: mB.lookup('top', _to_local(xy, yawB, tB)) + tB[2]   # noqa: E731
        S, c = pts, comA.copy()
        for _ in range(max_tips):
            res = _tip_once(P, c, S, zB, tol)
            if res is None:                  # fell off B or onto the floor
                out.update(stands_score=-90.0, tilt=np.zeros(8), tilt_min=0.0, top_tilt=np.full(8, -90.0),
                           floor_tilt=np.zeros(8), on_floor=True, dz=dz, n_tips=n_tips + 1, tip_deg=tip_deg)
                return out
            P, c, S, ang, pgap = res
            n_tips += 1
            tip_deg += ang
            zc = float(np.median(S[:, 2]))
            h = c[2] - zc
            top_t, sd = _signed_tilts(S[:, :2], c[:2], h)
            if sd >= 0:
                break
        pts, comA = S, c
    # pair on the floor: B's floor footprint (cells within tol of its lowest point) and the combined COM
    if floor_fp is None:
        floor_fp = _floor_footprint(mB)
    fpw = _to_world(floor_fp, yawB, tB)
    comB = np.r_[_to_world(mB.com[None, :2], yawB, tB)[0], mB.com[2] + tB[2]]
    M = mA.mass + mB.mass
    comAB = (mA.mass * comA + mB.mass * comB) / M
    zfloor = mB.z_lo + tB[2]
    floor_t, sdf = _signed_tilts(fpw, comAB[:2], comAB[2] - zfloor)
    slide = np.degrees(np.arctan(mu))
    top_tt = top_t
    if sd >= 0 and tol_tilt is not None and tol_tilt < tol:
        # tilt from a second pass with the tight tolerance: contacts within tol_tilt, settled by tipping
        s2 = score_maps(mA, yawA, tA, mB, yawB, tB, tol=tol_tilt, mu=mu, floor_fp=floor_fp, max_tips=max(max_tips, 3),
                        tol_tilt=None)
        if not s2['on_floor']:
            top_tt = np.minimum(np.maximum(s2['top_tilt'], 0.0), top_t)
        else:
            top_tt = np.zeros_like(top_t)
    tilt = np.minimum(np.minimum(top_tt, floor_t), slide)
    out.update(dz=dz, contact_frac=float(c1.sum() / max(len(a), 1)), n_contact=int(c1.sum() + c2.sum()),
               contact_area=float(c1.sum() * mA.cell ** 2), h_com=float(h), sd_top=float(sd), sd_floor=float(sdf),
               pose_z=float(tA[2] - dz), top_tilt=top_t, floor_tilt=floor_t, tilt=np.maximum(tilt, 0.0),
               tilt_min=float(max(tilt.min(), 0.0)), stands_score=float(min(top_t.min(), floor_t.min(), slide)),
               com_xy=comA[:2], contact_z=zc, contact_xy=pts[:, :2].mean(0), n_tips=n_tips, tip_deg=tip_deg,
               top_tilt_tight=top_tt)
    if return_contacts:
        out['contacts'] = pts
    return out


def _floor_footprint(mB, tol=None):
    """xy (local) of B's bottom cells within tol of its lowest point (its footprint on the floor)."""
    if 'floor_fp' in mB.extra:
        return mB.extra['floor_fp']
    b = mB.cells('bot')
    tol = TOL_ABS + TOL_REL * mB.cell if tol is None else tol
    fp = b[b[:, 2] <= b[:, 2].min() + tol, :2]
    if len(fp) >= 3:
        H = G.hull2d(fp)
        fp = H if len(H) >= 3 else fp
    mB.extra['floor_fp'] = fp
    return fp


def pose_to_maps_frame(pose7):
    """World pose7 -> (R (3,3), translation (3,)). Maps are built for the full rotation R, yaw 0."""
    p = np.asarray(pose7, float)
    return qmat(p[3:]), p[:3]


_MAP_CACHE = {}


def _asset(asset_id):
    from .sim import get_asset
    return get_asset(str(asset_id))


def maps_for(asset_id, R, scale=1.0, cache=True):
    """Maps for an exact orientation (rounded to ~0.1 deg for the in-process cache)."""
    key = (str(asset_id), tuple(np.round(np.asarray(R).ravel(), 3)))
    m = _MAP_CACHE.get(key) if cache else None
    if m is None:
        m = height_maps(_asset(asset_id), R)
        if cache:
            if len(_MAP_CACHE) > 4000:
                _MAP_CACHE.clear()
            _MAP_CACHE[key] = m
    return m.scaled(scale)


def score_poses(top_id, s_top, top_pose7, base_id, s_base, base_pose7, tol=None, return_contacts=False):
    """Analytic score of the top released at world pose top_pose7 over the base resting at base_pose7."""
    RA, tA = pose_to_maps_frame(top_pose7)
    RB, tB = pose_to_maps_frame(base_pose7)
    mA = maps_for(top_id, RA, s_top)
    mB = maps_for(base_id, RB, s_base)
    return score_maps(mA, 0.0, tA, mB, 0.0, tB, tol=tol, return_contacts=return_contacts)


# ================================================================================================
# per-object description (cached), used by propose()

def describe(asset_id, max_rest=6, cache=True, recompute=False):
    """One-off surface description of an object: per stable rest pose (geometry.stable_poses / geom_cache) the
    top and bottom height maps at scale 1, its floor footprint, COM and mass, and the reachable support patches
    (polygon, height, area). Cached under data/stackgen/contact/desc/<id>.pkl."""
    asset_id = str(asset_id)
    path = DESC / f'{asset_id}.pkl'
    if cache and path.exists() and not recompute:
        try:
            with open(path, 'rb') as f:
                d = pickle.load(f)
            if d.get('version') == DESC_VERSION:
                return d
        except Exception:
            pass
    t0 = time.perf_counter()
    ast = _asset(asset_id)
    try:
        g = G.geom_cache(asset_id)
        rests, patches = g['rest_poses'], g['patches']
    except Exception:
        rests = G.stable_poses(ast)
        patches = [[] for _ in rests]
    rest_out = []
    for ri, r in enumerate(rests[:max_rest]):
        R = qmat(r.quat)
        m = height_maps(ast, R)
        _floor_footprint(m)
        pats = [dict(polygon=np.asarray(p.polygon, float), height=float(p.height), area=float(p.area),
                     incenter=None if p.incenter is None else np.asarray(p.incenter, float),
                     inradius=float(p.inradius), is_cavity=bool(p.is_cavity))
                for p in (patches[ri] if ri < len(patches) else []) if getattr(p, 'reachable', True)]
        rest_out.append(dict(idx=ri, quat=np.asarray(r.quat, float), z=float(r.z), prob=float(r.prob),
                             upright=bool(r.is_upright), maps=m, patches=pats,
                             footprint=np.asarray(r.footprint, float), com_height=float(r.com_height),
                             tilt_margin_deg=np.asarray(r.tilt_margin_deg, float)))
    ext = np.asarray(ast.bbox_max) - np.asarray(ast.bbox_min)
    d = dict(version=DESC_VERSION, id=asset_id, category=str(ast.category), mass=float(ast.mass),
             com=np.asarray(ast.com, float), ext=ext, rest=rest_out, wall_s=time.perf_counter() - t0)
    if cache:
        DESC.mkdir(parents=True, exist_ok=True)
        tmp = DESC / f'.{asset_id}.{os.getpid()}.tmp'
        with open(tmp, 'wb') as f:
            pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    return d


def descriptor(d, ri=None):
    """Cheap shape descriptor (retrieval): sorted rest-pose box sizes (log), flat-top area share, footprint
    aspect and area share, COM height share. Uses the upright / most probable rest pose unless ri is given."""
    if not d['rest']:
        e = np.sort(np.log(np.maximum(d['ext'], 1e-3)))
        return np.r_[e, 0, 0, 0, 0.5]
    r = d['rest'][0 if ri is None else ri]
    m = r['maps']
    top = m.top
    n = np.isfinite(top).sum()
    zt = top[np.isfinite(top)]
    flat = (zt >= zt.max() - max(0.005, 0.03 * (m.z_hi - m.z_lo))).sum() / max(n, 1)
    xy = m.cells('top')[:, :2]
    ex = xy.max(0) - xy.min(0) + m.cell
    ez = m.z_hi - m.z_lo
    fp = _floor_footprint(m)
    fa = abs(G.poly_area(fp)) if len(fp) >= 3 else 0.0
    e = np.log(np.maximum(np.r_[np.sort(ex)[::-1], ez], 1e-3))
    return np.r_[e, flat, fa / max(ex[0] * ex[1], 1e-9), min(ex) / max(ex), (m.com[2] - m.z_lo) / max(ez, 1e-3)]


# ================================================================================================
# proposals

def rank_score(s):
    """Ranking score of one analytic result: the pair's predicted min tilt, plus a bonus for the top's own margin
    on the base (the floor term is the same for most placements on one base), minus a penalty for placements
    that only stand after tipping (their final pose is less certain)."""
    top = float(np.min(s['top_tilt']))
    return s['stands_score'] + 0.5 * min(top, SLIDE_DEG) - 5.0 * float(s.get('n_tips', 0) > 0)


def candidate_grid(mB, yawB, tB, patches=None, n_xy=48, rng=None):
    """World xy targets on B's top: cells of B's top map (uniform) plus patch incentres / centroids."""
    rng = np.random.default_rng(0) if rng is None else rng
    b = mB.cells('top')
    pick = rng.choice(len(b), size=min(n_xy, len(b)), replace=False) if len(b) else []
    xy = b[pick, :2] if len(b) else np.zeros((0, 2))
    extra = []
    for p in patches or []:
        if p.get('incenter') is not None:
            extra.append(p['incenter'])
        if len(p['polygon']) >= 3:
            extra.append(G.poly_centroid(p['polygon']))
    if extra:
        xy = np.r_[xy, np.asarray(extra)]
    return _to_world(xy, yawB, tB)


def propose(top_id, s_top, base_id, s_base, base_pose7, base_rest_quat=None, k=8, n_yaw=6, n_xy=36,
            max_top_rest=3, rng=None, scorer=None, min_sep=None, return_all=False, shortlist=48):
    """Rank placements of the top on the base by the analytic score (or `scorer`), return the best k.

    base_pose7: the base's world pose (resting on the floor). base_rest_quat: the rest pose it is in (if None, the
    base's maps are built for its exact orientation). Candidates: the top's most probable rest poses (and upright),
    n_yaw yaws, its COM over n_xy points of the base's top surface and over the base's patch centres. Every
    candidate is dropped to first contact. -> (k, 7) world resting poses, (k,) scores, info."""
    rng = np.random.default_rng(0) if rng is None else rng
    t0 = time.perf_counter()
    dA = describe(top_id)
    base_pose7 = np.asarray(base_pose7, float)
    RBw, tB = pose_to_maps_frame(base_pose7)
    patches = None
    if base_rest_quat is not None:
        dB = describe(base_id)
        Rr = qmat(base_rest_quat)
        rb = min(dB['rest'], key=lambda r: abs(abs(float(np.dot(r['quat'], base_rest_quat))) - 1))
        mB = rb['maps'].scaled(s_base)
        mB.extra['floor_fp'] = _floor_footprint(rb['maps']) * s_base
        yawB = yaw_of(RBw, Rr)
        patches = [dict(p, polygon=p['polygon'] * s_base,
                        incenter=None if p['incenter'] is None else p['incenter'] * s_base) for p in rb['patches']]
    else:
        mB = maps_for(base_id, RBw, s_base)
        yawB = 0.0
    xy = candidate_grid(mB, yawB, tB, patches, n_xy, rng)
    rests = dA['rest'][:max_top_rest]
    cands = []
    ztop = mB.z_hi + tB[2]
    for r in rests:
        mA = r['maps'].scaled(s_top)
        for yaw in np.arange(n_yaw) * 2 * np.pi / n_yaw + rng.uniform(0, 2 * np.pi / n_yaw):
            cxy = _to_world(mA.com[None, :2], yaw, np.zeros(3))[0]
            for p in xy:
                t = np.r_[p - cxy, ztop - mA.z_lo + 0.05]
                s = score_maps(mA, yaw, t, mB, yawB, tB, max_tips=0, tol_tilt=None)
                q = qmul(qyaw(yaw), r['quat'])
                pose = np.r_[t[:2], s['pose_z'] if np.isfinite(s['pose_z']) else t[2], q]
                cands.append((s, pose, r['idx'], yaw))
    if not cands:
        return np.zeros((0, 7)), np.zeros(0), dict(n_cands=0)
    sc = np.array([rank_score(c[0]) for c in cands])
    if scorer is not None:                          # re-rank an analytic shortlist with another scorer
        short = np.argsort(-sc, kind='stable')[:shortlist]
        s2 = np.asarray(scorer([cands[i][0] for i in short], [cands[i][1] for i in short]), float)
        sc = np.full(len(cands), -np.inf)
        sc[short] = s2
    order = np.argsort(-sc, kind='stable')
    sep = 0.15 * float(np.sqrt(np.prod(np.sort(dA['ext'])[-2:]))) * s_top if min_sep is None else min_sep
    chosen = []
    for i in order:
        p = cands[i][1]
        if all(np.linalg.norm(p[:2] - cands[j][1][:2]) > sep or cands[j][2] != cands[i][2]
               or abs(np.angle(np.exp(1j * (cands[j][3] - cands[i][3])))) > np.radians(30) for j in chosen):
            chosen.append(i)
        if len(chosen) == k:
            break
    for i in order:                                  # not enough distinct ones: fill with the next best
        if len(chosen) == k:
            break
        if i not in chosen:
            chosen.append(i)
    poses = np.array([cands[i][1] for i in chosen])
    info = dict(n_cands=len(cands), wall_s=time.perf_counter() - t0, scores_all=sc if return_all else None,
                details=[cands[i][0] for i in chosen])
    return poses, sc[chosen], info


# ================================================================================================
# learned contact model (contact_train.py) as a scorer

_NETS = {}


def load_learned(path=None, device='cpu'):
    """(net, stats) of the patch model trained by contact_train.py."""
    import torch
    from .contact_train import build_net
    path = Path(path) if path is not None else CONTACT / 'contact_net_patch.pt'
    key = (str(path), device)
    if key not in _NETS:
        ck = torch.load(path, map_location=device, weights_only=False)
        net = build_net(ck['patches']).to(device)
        net.load_state_dict(ck['model'])
        net.eval()
        _NETS[key] = (net, ck['stats'])
    return _NETS[key]


def predict_learned(top_id, s_top, top_poses, base_id, s_base, base_pose7, device='cpu', lift=0.004):
    """Learned P(stands) and min tilt (deg) for top poses (k, 7) released `lift` above the given poses."""
    import torch
    from .contact_eval import row_features
    from .contact_train import make_x
    net, stats = load_learned(device=device)
    F, P = [], []
    for p in np.asarray(top_poses, float):
        q = p.copy()
        q[2] += lift
        f, pa, _ = row_features(top_id, s_top, q, base_id, s_base, base_pose7)
        F.append(f)
        P.append(pa)
    import pandas as pd
    X, S, _ = make_x(np.stack(P), pd.DataFrame(F), stats)
    with torch.no_grad():
        o = net(torch.as_tensor(X, device=device), torch.as_tensor(S, device=device)).float().cpu().numpy()
    return 1 / (1 + np.exp(-o[:, 0])), o[:, 1] * 45.0


def learned_scorer(top_id, s_top, base_id, s_base, base_pose7, device='cpu'):
    """A propose() scorer: P(stands) from the learned model, ties broken by its predicted tilt."""
    def f(details, poses):
        p, t = predict_learned(top_id, s_top, poses, base_id, s_base, base_pose7, device)
        return p + 0.002 * np.clip(t, 0, 31)
    return f
