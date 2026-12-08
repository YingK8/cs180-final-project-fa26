"""Scanned objects: turn a mesh from a phone scanning app (or any mesh file) into a stackgen Asset.

    python -m stackgen.scans add mug=~/scans/mug.glb shoe=~/scans/shoe.obj      # NAME=PATH, or just PATH
    python -m stackgen.scans add scan.ply --name mug --up z --longest-m 0.12
    python -m stackgen.scans add burger=burger.glb --base remove                   # table under it: auto|keep|remove
    python -m stackgen.scans add mug=geometry.ply --visual textured.obj           # appearance from another file
    python -m stackgen.scans visual mug=~/scans/mug_textured.obj                 # replace only the appearance
    python -m stackgen.scans list
    python -m stackgen.scans sheet                                               # picture of every scan

The asset is saved as data/stackgen/scans/scan_<name>.npz and is then usable anywhere an asset id is
(`sim.Placement('scan_mug', ...)`, `geometry.geom_cache('scan_mug')`, `planner --ids scan_mug ...`). Its
appearance goes to data/stackgen/scans/visual/scan_<name>.npz and is what sim renders (SCANS.md).

What happens to the mesh:
  1. All geometry in the file is merged into one mesh; vertices are welded; loose fragments smaller than
     `min_fragment` of the largest connected part (scanner debris) are dropped.
  2. Axes: stackgen is z-up. glTF/GLB/USD files are y-up by convention and are converted; other formats
     are taken as z-up unless `--up y` is given.
     Base: phone scans often include the table, board, paper or ground the object stood on. `--base auto`
     (default) finds a near-horizontal plane at the bottom and removes it only when it is clearly a cropped
     sheet sticking out all around the object (find_base); `remove` always removes the best such plane, `keep`
     never does. A removed base levels the scan (the plane becomes the floor), is cut identically from the
     collision and visual meshes, leaves the object open where it stood, and is recorded in index.csv (`base`).
  3. Units: metres are assumed (what phone scanners export). `--scale` multiplies, `--longest-m` sets the
     longest side instead (of the object without its base, if one was removed). A warning is printed when the result is under 1 cm or over 3 m.
  4. Collision shape: the same route as the PartNet assets (build_assets.py): one convex hull per connected
     part, and concave parts (a mug, a bowl, a banana) are split into up to 24 hulls that keep cavities
     open.
     A closed part that fills at least 85% of its hull (a can with a rim) stays one hull.
  5. Mass and inertia at a uniform density (default 350 kg/m^3: scans do not say what is hollow, so this
     is a guess between an empty box and a full bottle), from the scan's own volume when the mesh is
     closed and solid, and from the collision pieces otherwise (the heavier of the two estimates).
  6. Appearance (visual mesh): the same file (or `--visual FILE`, which must be in the same frame) read again
     WITHOUT the collision weld, so UV seams survive, moved by exactly the same transform as the collision
     mesh. Textures (OBJ+MTL+PNG/JPG, GLB/GLTF with embedded images) keep their UVs; several images are
     packed into one atlas; vertex or face colours and untextured material colours are baked to one texel
     per face; a mesh with none of these is drawn in a neutral grey. Meshes over `--max-visual-faces`
     (40k) are decimated by vertex clustering and textures are downsized to `--max-texture` (1024 px).
"""
import argparse
import csv
import io
import os
import re
import sys
from pathlib import Path

import numpy as np

from . import build_assets as B
from .assets import Asset, load_asset, save_asset
from .paths import SCANS

Y_UP_SUFFIXES = {'.glb', '.gltf', '.usd', '.usdz', '.usda', '.usdc'}
UNREADABLE_SUFFIXES = {'.usd', '.usdz', '.usda', '.usdc'}      # trimesh has no USD reader
DEFAULT_DENSITY = 350.0
MAX_FACES = 60000
SOLID_FRAC = 0.85           # closed part filling this much of its hull: use the hull as is
INDEX = SCANS / 'index.csv'
INDEX_COLS = ['anno_id', 'category', 'n_pieces', 'mass', 'ex', 'ey', 'ez', 'n_faces', 'scale', 'up', 'source', 'base']

# supporting surface ("base") that phone scans carry: the table, a board, a sheet of paper, a patch of ground.
# Lengths are fractions of the scan's longest side; see find_base() and SCANS.md.
BASE_MODES = ('auto', 'keep', 'remove')
BASE_MAX_TILT = 25.0        # deg: the supporting plane is at most this far from horizontal after the up conversion
BASE_LOW = 0.35             # it is fitted to up-facing faces in the lowest 35% of the height
BASE_FIT_TOL = 0.006        # plane inlier distance
BASE_CUT_MARGIN = 0.004     # cut this far above the 95th percentile of the plane inliers' heights
BASE_UPPER = 0.3            # the object's footprint: everything above 30% of the way from the cut to the top
BASE_RIM = 0.25             # auto: plane area outside that footprint >= 0.25 x the footprint's area ...
BASE_SURROUND = 0.75        # ... the plane reaches >= BASE_REACH beyond the object in >= 75% of 24 directions ...
BASE_REACH = 0.03
BASE_OPEN = 0.3             # ... and open mesh edges near the plane, outside the object, add up to >= 0.3 x the
BASE_OPEN_DIST = 0.03       #     plane's perimeter (a cropped sheet of table or ground, not part of a closed object)
BASE_KEEP_FRAC = 0.25       # after a cut: keep connected parts with at least this fraction of the largest's area

VISUAL_VERSION = 2
MAX_VISUAL_FACES = 40000    # 150 copies x a few scales stay cheap to draw; textures carry the detail
MAX_TEXTURE = 1024          # px, longest side of the stored texture (atlas)
NEUTRAL_RGB = (184, 184, 184)
ALIGN_TOL = 0.02            # visual vs collision bbox mismatch (fraction of the size) that rejects a visual


def slug(name):
    s = re.sub(r'[^a-z0-9]+', '_', str(name).lower()).strip('_')
    if not s:
        raise ValueError(f'cannot make an id from {name!r}')
    return s


def scan_id(name):
    s = slug(name)
    return s if s.startswith('scan_') else 'scan_' + s


def _check_readable(path):
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in UNREADABLE_SUFFIXES:
        raise ValueError(f'{path.name}: USD/USDZ cannot be read here; export GLB or OBJ from the scanning app '
                         f'(or convert, e.g. with Blender or usdcat)')


def _load(path):
    import trimesh
    _check_readable(Path(path))
    m = trimesh.load(str(path), force='mesh', process=False)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise ValueError(f'{path}: no triangles (point clouds are not supported; export a mesh)')
    colors = None
    try:
        vis = m.visual
        if getattr(vis, 'kind', None) == 'texture':
            vis = vis.to_color()
        vc = np.asarray(vis.vertex_colors)
        if vc.shape == (len(m.vertices), 4):
            colors = vc[:, :3].astype(np.uint8)
    except Exception:
        colors = None
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), colors


def _weld(V, F, C, tol):
    """Merge vertices closer than tol (grid snap), drop degenerate and duplicate faces."""
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    V2 = V[first]
    C2 = C[first] if C is not None else None
    F2 = inv[F]
    ok = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    F2 = F2[ok]
    _, keep = np.unique(np.sort(F2, axis=1), axis=0, return_index=True)
    return V2, F2[np.sort(keep)], C2


def _fragment_mask(V, F, min_fragment):
    """(face mask, n dropped parts): keep connected parts with at least min_fragment of the largest's area."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(V)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    fl = lab[F[:, 0]]
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    per = np.bincount(fl, weights=area, minlength=lab.max() + 1)
    keep = per >= min_fragment * per.max()
    return keep[fl], int((~keep & (per > 0)).sum())


def _drop_fragments(V, F, min_fragment):
    """Keep connected parts whose surface area is at least min_fragment of the largest part's."""
    mask, n = _fragment_mask(V, F, min_fragment)
    return F[mask], n


def _nearly_closed(m):
    """True if at most 1% of the mesh's edges are open or non-manifold (a scan with a few pinholes)."""
    if m.is_watertight:
        return True
    if len(m.faces) < 4:
        return False
    cnt = np.bincount(m.edges_unique_inverse)
    return float(np.mean(cnt != 2)) <= 0.01


def _closed_volume(V, F):
    """Enclosed volume of the faces F if they form a (nearly) closed surface, else 0."""
    import trimesh
    m = trimesh.Trimesh(V, F, process=False)
    return abs(float(m.volume)) if _nearly_closed(m) else 0.0


def _closed_mass(V, F, density):
    """(mass, com, inertia about the com) of a (nearly) closed mesh at uniform density, or None."""
    import trimesh
    m = trimesh.Trimesh(V.copy(), F.copy(), process=False)
    if not _nearly_closed(m):
        return None
    if m.volume < 0:
        m.invert()
    m.density = density
    mp = m.mass_properties
    I = np.asarray(mp['inertia'], np.float64)
    if not (mp['mass'] > 0 and np.all(np.isfinite(I)) and np.linalg.eigvalsh(I).min() > 0):
        return None
    return float(mp['mass']), np.asarray(mp['center_mass'], np.float64), 0.5 * (I + I.T)


def _resolve_up(path, up):
    if up == 'auto':
        return 'y' if Path(path).suffix.lower() in Y_UP_SUFFIXES else 'z'
    if up not in ('y', 'z'):
        raise ValueError("up must be 'auto', 'y' or 'z'")
    return up


def _hull2(P):
    from scipy.spatial import ConvexHull
    if len(P) < 3:
        return None
    try:
        return ConvexHull(P)
    except Exception:                                       # collinear / degenerate
        return None


def find_base(V, F, mode='auto', seed=0):
    """Supporting surface under a scanned object, or None.

    V: vertices after the up conversion (any units), F: faces. A plane within BASE_MAX_TILT of horizontal is fitted
    by RANSAC to the up-facing faces in the lowest BASE_LOW of the height (score: their projected area within
    BASE_FIT_TOL of the plane), then refined by weighted PCA. In mode 'remove' that plane is the base. In mode
    'auto' it is only a base if it is clearly a cropped table/ground sheet sticking out around the object:
      rim      plane area outside the object's footprint (the convex hull, in the plane, of everything above
               BASE_UPPER of the way from the cut to the top, dilated by 2%) >= BASE_RIM x the footprint's area;
      surround in >= BASE_SURROUND of 24 directions around the object the plane reaches BASE_REACH beyond it;
      open     open mesh edges within BASE_OPEN_DIST of the plane and outside the footprint add up to
               >= BASE_OPEN x the plane's perimeter (scanners crop the table; a closed object has no such edge).
    Returns dict(plane=(nx, ny, nz, d, cut) with n.p = d the plane (n up) and faces whose centroid is at most `cut`
    above it the base, plus the measurements) in V's units."""
    V = np.asarray(V, np.float64)
    L = float(np.ptp(V, 0).max())
    if not np.isfinite(L) or L <= 0:
        return None
    Vn, Fw, _ = _weld(V / L, np.asarray(F), None, 1e-5)    # positions only: UV seams would look like open edges
    tri = Vn[Fw]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    a2 = np.linalg.norm(nrm, axis=1)
    area = 0.5 * a2
    fn = nrm / (a2[:, None] + 1e-30)
    c = tri.mean(1)
    zmin, zmax = float(Vn[:, 2].min()), float(Vn[:, 2].max())
    cos_t = np.cos(np.radians(BASE_MAX_TILT))
    cand = (a2 > 0) & (fn[:, 2] > cos_t) & (c[:, 2] < zmin + BASE_LOW * (zmax - zmin))
    if cand.sum() < 10:
        return None
    idx = np.flatnonzero(cand)
    cc, fc, ac = c[idx], fn[idx], area[idx]
    rng = np.random.default_rng(seed)
    best, plane = -1.0, None
    for s3 in rng.choice(len(idx), (400, 3), p=ac / ac.sum()):
        p0, p1, p2 = cc[s3]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n = n / nn * np.sign(n[2] or 1.0)
        if n[2] < cos_t:
            continue
        cosn = fc @ n
        inl = (np.abs(cc @ n - n @ p0) <= BASE_FIT_TOL) & (cosn > cos_t)
        score = float((ac[inl] * cosn[inl]).sum())
        if score > best:
            best, plane = score, (n, float(n @ p0))
    if plane is None:
        return None
    n, d = plane
    for _ in range(3):                                      # refine on the inliers
        inl = cand & (np.abs(c @ n - d) <= BASE_FIT_TOL) & (fn @ n > cos_t)
        if inl.sum() < 3:
            return None
        w = area[inl]
        mu = (c[inl] * w[:, None]).sum(0) / w.sum()
        X = c[inl] - mu
        n = np.linalg.eigh((X * w[:, None]).T @ X)[1][:, 0]
        n = n * np.sign(n[2] or 1.0)
        d = float(n @ mu)
    if n[2] < cos_t:
        return None
    dist = c @ n - d
    inl = cand & (np.abs(dist) <= BASE_FIT_TOL) & (fn @ n > cos_t)
    di, wi = dist[inl], area[inl] * (fn[inl] @ n)
    o = np.argsort(di)
    q95 = float(di[o][min(np.searchsorted(np.cumsum(wi[o]) / wi.sum(), 0.95), len(o) - 1)])
    cut = max(q95, 0.0) + BASE_CUT_MARGIN
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    hv = Vn @ n - d
    hmax = float(hv.max())
    info = dict(plane=np.array([*n, d * L, cut * L]), tilt_deg=float(np.degrees(np.arccos(min(1.0, n[2])))),
                plane_area=float(wi.sum()), height_above=hmax - cut, rim=0.0, surround=0.0, open=0.0, mode=mode)
    upper = hv > cut + BASE_UPPER * (hmax - cut)
    Pu = np.stack([Vn[upper] @ u, Vn[upper] @ v], 1)
    Pin = np.stack([c[inl] @ u, c[inl] @ v], 1)
    hu, hb = _hull2(Pu), _hull2(Pin)
    if hu is not None and hb is not None and hmax > cut:
        out = (Pin @ hu.equations[:, :2].T + hu.equations[:, 2] > 0.02).any(1)
        info['rim'] = float(wi[out].sum() / max(hu.volume, 1e-12))         # 2-D hull: volume = area
        cu = Pu.mean(0)
        k = 24
        def reach(P):
            r = np.zeros(k)
            sec = ((np.arctan2(P[:, 1] - cu[1], P[:, 0] - cu[0]) + np.pi) / (2 * np.pi) * k).astype(int) % k
            np.maximum.at(r, sec, np.linalg.norm(P - cu, axis=1))
            return r
        info['surround'] = float(np.mean(reach(Pin) > reach(Pu) + BASE_REACH))
        e = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), 1)
        uq, cnt = np.unique(e, axis=0, return_counts=True)
        bd = uq[cnt == 1]
        if len(bd):
            mid = Vn[bd].mean(1)
            pm = np.stack([mid @ u, mid @ v], 1)
            sel = (np.abs(mid @ n - d) <= BASE_OPEN_DIST) & (pm @ hu.equations[:, :2].T + hu.equations[:, 2] > 0.02).any(1)
            info['open'] = float(np.linalg.norm(Vn[bd[sel, 0]] - Vn[bd[sel, 1]], axis=1).sum() / hb.area)  # 2-D: perimeter
    info['is_base'] = bool(info['rim'] >= BASE_RIM and info['surround'] >= BASE_SURROUND and info['open'] >= BASE_OPEN)
    if mode == 'remove' or info['is_base']:
        return info
    return None


def _base_rotation(n):
    """Rotation taking the unit vector n to +z (the base plane becomes the floor)."""
    n = np.asarray(n, np.float64) / np.linalg.norm(n)
    z = np.array([0.0, 0, 1])
    k = np.cross(n, z)
    s, c = np.linalg.norm(k), float(n @ z)
    if s < 1e-12:
        return np.eye(3)
    k /= s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def _base_cut(V, F, plane):
    """Face mask (faces kept: centroid more than `cut` above the plane) and the levelled vertices."""
    plane = np.asarray(plane, np.float64)
    n, d, cut = plane[:3], plane[3], plane[4]
    keep = V[F].mean(1) @ n - d > cut
    return keep, V @ _base_rotation(n).T


def _base_str(plane):
    return '' if plane is None else ' '.join(f'{x:.9g}' for x in plane)


def _row_base(row):
    """Base plane of an imported scan from its index row (None: no base was removed)."""
    v = (row or {}).get('base') or ''
    return np.array([float(x) for x in v.split()]) if v.strip() else None


def build_scan(path, name=None, up='auto', scale=1.0, longest_m=None, density=DEFAULT_DENSITY,
               category='Scan', min_fragment=0.02, log=print, visual=None, max_visual_faces=MAX_VISUAL_FACES,
               max_texture=MAX_TEXTURE, base='auto'):
    """Mesh file -> (Asset, stats dict, visual dict or None). Does not write anything.

    visual: optional second file to take the appearance from (same frame as `path`); default `path` itself.
    The visual dict is None (with a logged warning) if the appearance could not be read.
    base: 'auto' (remove a table/ground surface the scan stands on when find_base is sure), 'keep' or 'remove'
    (remove the best supporting plane whatever it is). A removed base levels the scan (the plane becomes the
    floor), is cut identically from the collision and the visual mesh, and `longest_m` then measures the object
    without it."""
    path = Path(path).expanduser()
    anno_id = scan_id(name or path.stem)
    rng = B.anno_rng(anno_id, 2)
    V, F, C = _load(path)
    n_src = len(F)
    up = _resolve_up(path, up)
    if up == 'y':
        V = V @ B.R_ZUP.T
    if base not in BASE_MODES:
        raise ValueError(f'base must be one of {BASE_MODES}')
    bplane = None
    if base != 'keep':
        binfo = find_base(V, F, mode=base)
        if binfo is None and base == 'remove':
            raise ValueError(f'{path}: --base remove: no supporting plane found')
        if binfo is not None:
            bplane = binfo['plane']
            keep, V = _base_cut(V, F, bplane)
            F = F[keep]
            if len(F) == 0:
                raise ValueError(f'{path}: nothing left above the base')
            # the parts that will be kept (scraps of the base go), so that longest_m measures the object itself
            L0 = float(np.ptp(V[np.unique(F)], 0).max())
            winv = np.unique(np.round(V / max(L0 * 1e-5, 1e-12)).astype(np.int64), axis=0, return_inverse=True)[1]
            F_obj = F[_fragment_mask(V, winv.reshape(-1)[F], max(min_fragment, BASE_KEEP_FRAC))[0]]
            log(f"[scans] {anno_id}: removed a base ({base}): plane tilted {binfo['tilt_deg']:.1f} deg, "
                f"{(~keep).sum()} of {len(keep)} faces cut; rim {binfo['rim']:.2f}, surround {binfo['surround']:.2f}, "
                f"open edges {binfo['open']:.2f}")
    if bplane is None:
        raw = float((V.max(0) - V.min(0)).max())
    else:                                                    # the object alone (cut faces leave unused vertices)
        Vu = V[np.unique(F_obj)]
        raw = float((Vu.max(0) - Vu.min(0)).max())
    if not np.isfinite(raw) or raw <= 0:
        raise ValueError(f'{path}: degenerate bounding box')
    s = float(longest_m) / raw if longest_m else float(scale)
    V = V * s
    size = raw * s
    if size < 0.01 or size > 3.0:
        log(f'[scans] warning: {anno_id} is {size:.3f} m on its longest side; check units '
            f'(--scale 0.001 for millimetres, or --longest-m)')

    V, F, C = _weld(V, F, C, tol=max(size * 1e-5, 1e-7))
    if len(F) > MAX_FACES:                                   # coarser weld until the mesh is small enough
        tol = size / 400
        while len(F) > MAX_FACES:
            V, F, C = _weld(V, F, C, tol)
            tol *= 1.4
    F, n_dropped = _drop_fragments(V, F, min_fragment if bplane is None else max(min_fragment, BASE_KEEP_FRAC))
    used = np.unique(F)
    c0 = (V[used].min(0) + V[used].max(0)) / 2
    V = V - c0
    size = float((V[used].max(0) - V[used].min(0)).max())

    tmin = float(np.clip(B.THICK_REL * size, B.THICK_LO, B.THICK_HI))
    tau = B.CONCAVE_TAU_REL * size
    groups = B.split_components(V, F, size) or [np.arange(len(F))]
    pieces, n_concave = [], 0
    for g in groups:
        Fg = F[g]
        h = B.make_hull(V[np.unique(Fg)], tmin)
        if h is None:
            continue
        hv, hf, _ = h
        out = None
        solid = (bplane is None                                                  # a dented but full solid (a cut
                 and _closed_volume(V, Fg) >= SOLID_FRAC * B._piece(h, 0)['vol'])  # base leaves the object open)
        if (not solid and len(Fg) >= 8
                and B.hull_excess(hv, hf, B.mesh_tree_of(V, Fg, rng), tau, rng) > B.CONCAVE_FRAC):
            n_concave += 1
            out = [B._piece(hh, 0) for hh in B.hsd_hulls(V, Fg, tmin, tau, rng)]
        pieces += out or [B._piece(h, 0)]
    if not pieces:
        raise ValueError(f'{path}: no valid collision piece')
    pieces, n_merged = B.merge_small_pieces(pieces, B.MAX_PIECES, tmin)

    allv = np.concatenate([p['v'] for p in pieces])
    cc = (allv.min(0) + allv.max(0)) / 2
    for p in pieces:
        p['v'] = p['v'] - cc
    V = V - cc

    tri = V[F]
    pts, fi = B.sample_tris(tri, B.N_POINTS, rng)
    if len(pts) != B.N_POINTS:
        raise ValueError(f'{path}: mesh has zero area')
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[fi]
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-18
    plist = [(p['v'], p['f']) for p in pieces]
    mass, com, inertia = B.mass_properties(plist, density)
    closed = None if bplane is not None else _closed_mass(V, F, density)   # a closed solid scan knows its own
                                                                           # volume; hull shells do not.
    if closed is not None and closed[0] > mass:  # (a thin-walled bowl encloses almost nothing: keep the pieces)
        mass, com, inertia = closed
    ev = np.linalg.eigvalsh(inertia)
    if not (np.isfinite(mass) and mass > 0 and np.all(np.isfinite(inertia)) and ev.min() > 0):
        raise ValueError(f'{path}: bad mass properties m={mass} eig={ev}')
    normals, _ = B.orient_normals(pts, fn, plist, com, delta=max(tmin * 0.25, 1e-4))

    hv = np.concatenate([p['v'] for p in pieces])
    asset = Asset(
        anno_id=anno_id, category=category, model_id=path.name, scale=float(s),
        src_center=(c0 + cc).astype(np.float64),
        hull_verts=hv.astype(np.float32),
        hull_faces=np.concatenate([p['f'] for p in pieces]).astype(np.int32),
        piece_vert_offsets=np.cumsum([0] + [len(p['v']) for p in pieces]).astype(np.int32),
        piece_face_offsets=np.cumsum([0] + [len(p['f']) for p in pieces]).astype(np.int32),
        piece_part=np.zeros(len(pieces), np.int32),
        part_ids=np.zeros(1, np.int32), part_names=np.array([anno_id[5:]]),
        points=pts.astype(np.float32), normals=normals.astype(np.float32),
        point_part=np.zeros(len(pts), np.int32),
        mass=mass, com=com.astype(np.float64), inertia=inertia.astype(np.float64),
        bbox_min=hv.min(0).astype(np.float64), bbox_max=hv.max(0).astype(np.float64))
    ext = asset.bbox_max - asset.bbox_min
    stats = dict(anno_id=anno_id, category=category, n_pieces=asset.n_pieces, mass=round(mass, 4),
                 ex=round(float(ext[0]), 4), ey=round(float(ext[1]), 4), ez=round(float(ext[2]), 4),
                 n_faces=len(F), scale=round(s, 6), up=up, source=str(path), base=_base_str(bplane),
                 n_faces_source=n_src, n_fragments_dropped=n_dropped, n_concave=n_concave, n_merged=n_merged)
    vsrc = Path(visual).expanduser() if visual else path
    try:
        vis = build_visual(vsrc, up, s, c0 + cc, min_fragment=min_fragment, max_faces=max_visual_faces,
                           max_texture=max_texture, base=bplane)
        check_alignment(vis, asset, strict=visual is not None)
    except Exception as e:
        if visual is not None:
            raise
        log(f'[scans] warning: {anno_id}: appearance not imported ({type(e).__name__}: {e}); '
            f'renders will show the collision pieces')
        vis = None
    return asset, stats, vis


# ------------------------------------------------------------------------------------------------
# appearance: visual mesh in the collision asset's canonical frame

def _texture_image(img, factor=None):
    """PIL image (any mode) -> RGB PIL image, multiplied by a glTF baseColorFactor if one is given."""
    from PIL import Image
    im = img.convert('RGB')
    if factor is not None:
        f = np.asarray(factor, np.float64).ravel()[:3]
        if f.max() > 1.0 + 1e-6:
            f = f / 255.0
        if np.any(np.abs(f - 1.0) > 1e-3):
            im = Image.fromarray(np.clip(np.asarray(im, np.float64) * f, 0, 255).astype(np.uint8))
    return im


def _material_rgb(mat):
    try:
        c = np.asarray(mat.main_color, np.float64).ravel()[:3]
        return c if c.size == 3 and np.all(np.isfinite(c)) else np.array(NEUTRAL_RGB, np.float64)
    except Exception:
        return np.array(NEUTRAL_RGB, np.float64)


def _color_255(c):
    """(n,k) colours, uint8 / uint16 / float 0..1 -> (n,3) float 0..255, taken as display (sRGB) values.

    glTF says COLOR_0 is linear, but the scan GLBs we have store photo colours sRGB-encoded (median channel
    ~0.5; read as linear they come out washed out), so no transfer function is applied."""
    c = np.asarray(c)[:, :3]
    x = c.astype(np.float64)
    if np.issubdtype(c.dtype, np.integer):
        return x if x.max(initial=0) <= 255 else x / 257.0
    if x.max(initial=0) <= 1.0 + 1e-6:
        x = x * 255.0
    return np.clip(x, 0.0, 255.0)


# where scanners and model sets put textures that an OBJ's MTL names without a usable path (GSO: map_Kd
# texture.png next to the OBJ, image in ../materials/textures/)
TEXTURE_DIRS = ('.', 'textures', 'materials/textures', 'material', '../materials/textures', '../textures',
                '../materials', '..')


def _search_resolver(path):
    """trimesh resolver that finds referenced files next to the mesh or in TEXTURE_DIRS (case-insensitive)."""
    from trimesh.resolvers import FilePathResolver

    class SearchResolver(FilePathResolver):
        def get(self, name):
            name = str(name).strip().replace('\\', '/')
            par = Path(self.parent)
            direct = (par / name)
            if direct.is_file():
                return direct.read_bytes()
            base = name.rsplit('/', 1)[-1]
            for d in TEXTURE_DIRS:
                folder = (par / d)
                c = folder / base
                if c.is_file():
                    return c.read_bytes()
                if folder.is_dir():
                    for f in folder.iterdir():
                        if f.name.lower() == base.lower() and f.is_file():
                            return f.read_bytes()
            raise FileNotFoundError(name)

    return SearchResolver(str(path), allow_anywhere=True)


def load_appearance(path):
    """Mesh file -> (parts, images): every mesh instance of the file in the file's frame (scene-graph node
    transforms applied, as trimesh's force='mesh' load does for the collision mesh) with V (n,3), F (m,3),
    kind ('texture', 'vertex', 'face', 'material' or 'plain'), uv (n,2) + image index (texture parts, OBJ uv
    convention: v = 0 at the image bottom), corner colours (m,3,3) sRGB 0..255 (colour parts); images: RGB PIL."""
    import trimesh
    from trimesh.visual.material import PBRMaterial
    path = Path(path).expanduser()
    _check_readable(path)
    loaded = trimesh.load(str(path), process=False, resolver=_search_resolver(path))
    if isinstance(loaded, trimesh.Scene):       # walk the graph ourselves: Scene.dump() copies drop the vertex
        items = []                              # colours glTF stores next to a material (vertex_attributes)
        for node in loaded.graph.nodes_geometry:
            T, gname = loaded.graph[node]
            items.append((loaded.geometry.get(gname), np.asarray(T, np.float64)))
    else:
        items = [(loaded, np.eye(4))]
    parts, images, seen = [], [], {}
    for m, T in items:
        if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
            continue
        V = np.asarray(m.vertices, np.float64) @ T[:3, :3].T + T[:3, 3]
        F = np.asarray(m.faces, np.int64)
        if np.linalg.det(T[:3, :3]) < 0:        # mirrored instance: keep faces outward
            F = F[:, ::-1]
        part = dict(V=V, F=F, kind='plain', uv=None, image=-1, colors=None)
        vis = m.visual
        kind = getattr(vis, 'kind', None)
        try:
            if kind == 'texture':
                mat = vis.material
                pbr = isinstance(mat, PBRMaterial)
                img = getattr(mat, 'baseColorTexture', None) if pbr else getattr(mat, 'image', None)
                uv = None if vis.uv is None else np.asarray(vis.uv, np.float64)
                vcol = getattr(vis, 'vertex_attributes', {}).get('color')
                if img is not None and uv is not None and uv.shape == (len(V), 2) and np.isfinite(uv).all():
                    key = id(img)
                    if key not in seen:
                        seen[key] = len(images)
                        images.append(_texture_image(img, getattr(mat, 'baseColorFactor', None) if pbr else None))
                    part.update(kind='texture', uv=uv, image=seen[key])
                elif vcol is not None and len(vcol) == len(V):          # glTF COLOR_0 + untextured material
                    part.update(kind='vertex', colors=_color_255(vcol)[F])
                else:
                    part.update(kind='material', colors=np.broadcast_to(_material_rgb(mat), (len(F), 3, 3)))
            elif kind == 'vertex':
                part.update(kind='vertex', colors=_color_255(vis.vertex_colors)[F])
            elif kind == 'face':
                part.update(kind='face', colors=np.repeat(_color_255(vis.face_colors)[:, None], 3, 1))
        except Exception:                                  # unusual visuals: draw that part plain
            part.update(kind='plain', uv=None, image=-1, colors=None)
        parts.append(part)
    if not parts:
        raise ValueError(f'{path}: no triangles')
    return parts, images


def _combine(parts):
    """Parts -> one mesh with per-face appearance: V, F, face_img (-1 = colour face), FU (uv ids per corner,
    -1 for colour faces), UV, CC (corner colours, colour faces) and the set of part kinds."""
    plain_only = all(p['kind'] == 'plain' for p in parts)
    Vs, Fs, imgs, FUs, UVs, CCs = [], [], [], [], [], []
    nv = nuv = 0
    for p in parts:
        m = len(p['F'])
        Vs.append(p['V'])
        Fs.append(p['F'] + nv)
        if p['kind'] == 'texture':
            imgs.append(np.full(m, p['image'], np.int64))
            FUs.append(p['F'] + nuv)
            UVs.append(p['uv'])
            CCs.append(np.zeros((m, 3, 3)))
            nuv += len(p['uv'])
        else:
            imgs.append(np.full(m, -1, np.int64))
            FUs.append(np.full((m, 3), -1, np.int64))
            col = p['colors'] if p['colors'] is not None else np.broadcast_to(np.array(NEUTRAL_RGB, float), (m, 3, 3))
            CCs.append(np.asarray(col, np.float64))
        nv += len(p['V'])
    UV = np.concatenate(UVs) if UVs else np.zeros((0, 2))
    return (np.concatenate(Vs), np.concatenate(Fs), np.concatenate(imgs), np.concatenate(FUs), UV,
            np.concatenate(CCs), plain_only, sorted({p['kind'] for p in parts}))


def _sorted_face_key(Fn):
    """int64 key per face, equal for faces with the same vertex set."""
    s = np.sort(Fn, axis=1).astype(np.int64)
    n = int(s.max()) + 1 if len(s) else 1
    if n < (1 << 21):
        return (s[:, 0] * n + s[:, 1]) * n + s[:, 2]
    return np.unique(s, axis=0, return_inverse=True)[1].reshape(-1)


def _first_unique_faces(Fn, idx):
    """Subset of face indices idx: non-degenerate under Fn and first of each duplicate vertex set."""
    f = Fn[idx]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    idx = idx[ok]
    if len(idx) == 0:
        return idx
    _, first = np.unique(_sorted_face_key(Fn[idx]), return_index=True)
    return idx[np.sort(first)]


def _group_mean(inv, X, n):
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    return np.stack([np.bincount(inv, weights=X[:, k], minlength=n) for k in range(X.shape[1])], 1) / cnt[:, None]


def _decimate(V, F, face_img, FU, UV, CC, target):
    """Vertex-clustering decimation to at most `target` faces that keeps the appearance.

    Vertices are grouped per cubic cell (largest cell count whose result fits `target`), split further by
    which side of the cell's dominant normal they face (so the two sides of a thin wall stay apart), and
    replaced by the group mean; faces whose corners collapse together are dropped. Positions are shared, so
    no cracks open. Texture coordinates are grouped per (position group, UV chart, UV cell) and averaged,
    which keeps UV seams (and a chart meeting itself) intact; corner colours are averaged per position group.
    Returns V, F, face_img, FU, UV, CC of the result (CC per corner of the kept faces)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.stack([np.bincount(F.ravel(), weights=np.repeat(fn[:, k], 3), minlength=len(V)) for k in range(3)], 1)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-30
    lo = V.min(0)
    size = float((V.max(0) - lo).max())
    tex = face_img >= 0

    def cluster(n):
        h = size / n
        c = np.minimum(np.floor((V - lo) / h).astype(np.int64), n)
        _, cinv = np.unique((c[:, 0] * (n + 1) + c[:, 1]) * (n + 1) + c[:, 2], return_inverse=True)
        cinv = cinv.reshape(-1)
        k = int(cinv.max()) + 1
        M = np.zeros((k, 3, 3))
        for a in range(3):
            for b in range(a, 3):
                M[:, a, b] = M[:, b, a] = np.bincount(cinv, weights=vn[:, a] * vn[:, b], minlength=k)
        d = np.linalg.eigh(M)[1][:, :, 2]
        mean = np.stack([np.bincount(cinv, weights=vn[:, a], minlength=k) for a in range(3)], 1)
        d *= np.where((mean * d).sum(1) < 0, -1.0, 1.0)[:, None]
        side = ((vn * d[cinv]).sum(1) < -0.5).astype(np.int64)
        _, ginv = np.unique(cinv * 2 + side, return_inverse=True)
        ginv = ginv.reshape(-1)
        idx = _first_unique_faces(ginv[F], np.arange(len(F)))
        return h, ginv, idx

    a, b = 2, 4096
    best = cluster(a)
    while b - a > 1:
        mid = (a + b) // 2
        r = cluster(mid)
        if len(r[2]) <= target:
            a, best = mid, r
        else:
            b = mid
    h, ginv, idx = best
    G = int(ginv.max()) + 1
    V2 = _group_mean(ginv, V, G)
    F2 = ginv[F[idx]]
    img2 = face_img[idx]
    FU2 = np.full((len(idx), 3), -1, np.int64)
    UV2 = np.zeros((0, 2))
    if tex.any():
        ft = np.flatnonzero(tex)
        nuv = len(UV)
        e = FU[ft]
        g = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 2]])), shape=(nuv, nuv))
        _, chart = connected_components(g, directed=False)
        a1, a2 = UV[e[:, 1]] - UV[e[:, 0]], UV[e[:, 2]] - UV[e[:, 0]]
        uv_area = 0.5 * np.abs(a1[:, 0] * a2[:, 1] - a1[:, 1] * a2[:, 0]).sum()
        xyz_area = 0.5 * np.linalg.norm(fn[ft], axis=1).sum()
        q = max(2.0 * h * np.sqrt(uv_area / max(xyz_area, 1e-30)), 1e-6)       # UV span of ~2 cells
        cu = e.ravel()                                                         # corner uv ids
        cp = ginv[F[ft]].ravel()                                               # corner position groups
        cell = np.floor(UV[cu] / q).astype(np.int64)
        key = np.stack([cp, chart[cu], cell[:, 0], cell[:, 1]], 1)
        _, kinv = np.unique(key, axis=0, return_inverse=True)
        kinv = kinv.reshape(-1)
        UV2 = _group_mean(kinv, UV[cu], int(kinv.max()) + 1)
        corner_group = np.full(len(F), -1, np.int64)
        pos = np.full(len(F), -1, np.int64)
        pos[ft] = np.arange(len(ft))
        kt = np.flatnonzero(tex[idx])
        FU2[kt] = kinv.reshape(-1, 3)[pos[idx[kt]]]
        used, inv = np.unique(FU2[kt], return_inverse=True)                    # drop UVs of removed faces
        UV2 = UV2[used]
        FU2[kt] = inv.reshape(-1, 3)
    CC2 = np.zeros((len(idx), 3, 3))
    col = ~tex
    if col.any():
        fc = np.flatnonzero(col)
        cp = ginv[F[fc]].ravel()
        cm = _group_mean(cp, CC[fc].reshape(-1, 3), G)
        kc = np.flatnonzero(col[idx])
        CC2[kc] = cm[F2[kc]]
    return V2, F2, img2, FU2, UV2, CC2


def _fit_image(im, max_px):
    from PIL import Image
    w, h = im.size
    if max(w, h) <= max_px:
        return im
    k = max_px / max(w, h)
    return im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)


def _atlas(F, face_img, FU, UV, CC, images, max_tex):
    """One texture for the whole mesh: (uv (T,2) OBJ convention, face_uv (F,3), texture (H,W,3) uint8) or
    (None, None, None) when there is nothing to show but a plain colour. A single image is used as is
    (downsized); several images are packed into a grid with edge-padded gutters; colour faces get one texel
    each in a band below. Packed images clip their UVs to [0, 1] (scans do not tile textures)."""
    from PIL import Image
    tex = face_img >= 0
    col = ~tex
    img_ids = np.unique(face_img[tex])
    n_img, n_col = len(img_ids), int(col.sum())
    if n_img == 1 and n_col == 0:
        im = np.asarray(_fit_image(images[int(img_ids[0])], max_tex).convert('RGB'))
        used, inv = np.unique(FU, return_inverse=True)
        return UV[used].astype(np.float32), inv.reshape(-1, 3).astype(np.int32), im
    if n_img:
        k = int(np.ceil(np.sqrt(n_img)))
        cell = max_tex // k
        W = k * cell
        Himg = int(np.ceil(n_img / k)) * cell
    else:
        cell, Himg = 0, 0
        W = int(min(max_tex, max(1, np.ceil(np.sqrt(n_col)))))
    Hcol = int(np.ceil(n_col / W)) if n_col else 0
    H = Himg + Hcol
    atlas = np.zeros((H, W, 3), np.uint8)
    face_uv = np.full((len(F), 3), -1, np.int64)
    uvs, off = [], 0
    pad = max(2, cell // 64) if cell else 0
    for j, iid in enumerate(img_ids):
        r, c = divmod(j, k)
        x0, y0, inner = c * cell, r * cell, cell - 2 * pad
        im = np.asarray(images[int(iid)].convert('RGB').resize((inner, inner), Image.LANCZOS))
        atlas[y0:y0 + cell, x0:x0 + cell] = np.pad(im, ((pad, pad), (pad, pad), (0, 0)), mode='edge')
        fs = np.flatnonzero(face_img == iid)
        used, inv = np.unique(FU[fs], return_inverse=True)
        u = np.clip(UV[used], 0.0, 1.0)
        X = x0 + pad + u[:, 0] * inner
        Y = y0 + pad + (1.0 - u[:, 1]) * inner
        uvs.append(np.stack([X / W, 1.0 - Y / H], 1))
        face_uv[fs] = inv.reshape(-1, 3) + off
        off += len(used)
    if n_col:
        fs = np.flatnonzero(col)
        t = np.arange(n_col)
        x, y = t % W, Himg + t // W
        atlas[y, x] = np.clip(np.rint(CC[fs].mean(1)), 0, 255).astype(np.uint8)
        uvs.append(np.stack([(x + 0.5) / W, 1.0 - (y + 0.5) / H], 1))
        face_uv[fs] = (t + off)[:, None]
    return np.concatenate(uvs).astype(np.float32), face_uv.astype(np.int32), atlas


def build_visual(source, up, scale, center, min_fragment=0.02, max_faces=MAX_VISUAL_FACES, max_texture=MAX_TEXTURE,
                 base=None):
    """Appearance of a mesh file as a visual-mesh dict (the npz contents, SCANS.md) in the canonical frame
    canon = (R_base R_up p) * scale - center, i.e. the collision asset's frame when (up, scale, center, base) are
    its (up, Asset.scale, Asset.src_center, removed base plane or None); the base is cut exactly as in build_scan."""
    from PIL import Image
    source = Path(source).expanduser()
    parts, images = load_appearance(source)
    V, F, face_img, FU, UV, CC, plain_only, kinds = _combine(parts)
    n_src = len(F)
    if up == 'y':
        V = V @ B.R_ZUP.T
    elif up != 'z':
        raise ValueError("up must be 'y' or 'z'")
    if base is not None:
        keep, V = _base_cut(V, F, base)
        F, face_img, FU, CC = F[keep], face_img[keep], FU[keep], CC[keep]
        if len(F) == 0:
            raise ValueError(f'{source}: nothing left above the base')
        min_fragment = max(min_fragment, BASE_KEEP_FRAC)
    V = V * float(scale) - np.asarray(center, np.float64)
    size = float((V.max(0) - V.min(0)).max())
    key = np.round(V / max(size * 1e-5, 1e-7)).astype(np.int64)            # weld positions only (UVs stay
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)   # per corner)
    V = V[first]
    Fw = inv.reshape(-1)[F]
    idx = _first_unique_faces(Fw, np.arange(len(F)))
    mask, n_dropped = _fragment_mask(V, Fw[idx], min_fragment)
    idx = idx[mask]
    used, vinv = np.unique(Fw[idx], return_inverse=True)
    V, F = V[used], vinv.reshape(-1, 3)
    face_img, FU, CC = face_img[idx], FU[idx], CC[idx]
    n_welded = len(F)
    tri = V[F] - V.mean(0)                                  # an inside-out scan (all faces inward) would be lit
    svol = float(np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()) / 6    # from behind
    inverted = svol < -0.02 * float(np.prod(np.maximum(np.ptp(V, 0), 1e-9)))
    if inverted:
        F, FU, CC = F[:, ::-1].copy(), FU[:, ::-1].copy(), CC[:, ::-1].copy()
    if len(F) > max_faces:
        V, F, face_img, FU, UV, CC = _decimate(V, F, face_img, FU, UV, CC, max_faces)
    if plain_only:
        uv = fu = img = None
        rgba = np.r_[np.array(NEUTRAL_RGB) / 255.0, 1.0]
    else:
        uv, fu, img = _atlas(F, face_img, FU, UV, CC, images, max_texture)
        rgba = np.ones(4)
    kind = kinds[0] if len(kinds) == 1 else 'mixed'
    vis = dict(version=np.int32(VISUAL_VERSION), kind=np.str_(kind), verts=V.astype(np.float32),
               faces=F.astype(np.int32), rgba=rgba.astype(np.float32), up=np.str_(up),
               scale=np.float64(scale), src_center=np.asarray(center, np.float64), source=np.str_(str(source)),
               n_faces_source=np.int64(n_src), n_faces_welded=np.int64(n_welded), inverted=np.bool_(inverted),
               n_fragments_dropped=np.int64(n_dropped))
    if base is not None:
        vis['base_plane'] = np.asarray(base, np.float64)
    if img is not None:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format='PNG', compress_level=6)
        vis.update(uv=uv, face_uv=fu, texture_png=np.frombuffer(buf.getvalue(), np.uint8),
                   texture_size=np.array(img.shape[:2][::-1], np.int32))
    return vis


def check_alignment(vis, asset, strict=True, tol=ALIGN_TOL):
    """Max bbox mismatch (fraction of the size) between the visual mesh and the asset's surface samples (both
    canonical). Raises if above tol and strict (a visual file in another frame / units than the geometry)."""
    v = np.asarray(vis['verts'], np.float64)
    p = np.asarray(asset.points, np.float64)
    size = float((p.max(0) - p.min(0)).max())
    err = float(max(np.abs(v.min(0) - p.min(0)).max(), np.abs(v.max(0) - p.max(0)).max())) / max(size, 1e-9)
    if err > tol and strict:
        raise ValueError(f'visual mesh does not line up with {asset.anno_id} (bbox off by {err:.1%} of its size): '
                         f'is it in the same frame and units as the geometry file? (--up)')
    return err


def visual_summary(vis):
    n = len(vis['faces'])
    if 'texture_size' in vis:
        w, h = (int(x) for x in vis['texture_size'])
        return f"{vis['kind']}, {n} faces, {w}x{h} texture"
    return f"{vis['kind']}, {n} faces"


# ------------------------------------------------------------------------------------------------
# files

def _index_path(root):
    return Path(root) / 'index.csv'


def _write_index(rows, root=None):
    root = Path(root) if root is not None else SCANS
    index = _index_path(root)
    old = {}
    if index.exists():
        with open(index, newline='') as f:
            old = {r['anno_id']: r for r in csv.DictReader(f)}
    for r in rows:
        old[r['anno_id']] = {k: r.get(k, '') for k in INDEX_COLS}
    old = {k: v for k, v in old.items() if (root / f'{k}.npz').exists()}
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / '.index.csv.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLS)
        w.writeheader()
        for k in sorted(old):
            w.writerow(old[k])
    os.replace(tmp, index)


def _index_row(anno_id, root=None):
    index = _index_path(root if root is not None else SCANS)
    if not index.exists():
        return None
    with open(index, newline='') as f:
        for r in csv.DictReader(f):
            if r['anno_id'] == anno_id:
                return r
    return None


def save_visual(anno_id, vis, root=None):
    """Write <root>/visual/<anno_id>.npz atomically (readers never see a partial file)."""
    d = Path(root if root is not None else SCANS) / 'visual'
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f'.{anno_id}.tmp.npz'
    np.savez_compressed(tmp, **vis)
    os.replace(tmp, d / f'{anno_id}.npz')


def _clear_sim_cache():
    try:                                                    # a re-import must not be served from old caches
        from . import sim
        sim.clear_cache()
    except Exception:
        pass


def add_scan(path, name=None, log=print, root=None, **kw):
    """Import one mesh and save it (collision asset + visual mesh). Returns the asset id."""
    root = Path(root) if root is not None else SCANS
    asset, stats, vis = build_scan(path, name=name, log=log, **kw)
    save_asset(asset, root)
    if vis is not None:
        save_visual(asset.anno_id, vis, root)
    else:
        (root / 'visual' / f'{asset.anno_id}.npz').unlink(missing_ok=True)   # stale appearance of an old import
    _clear_sim_cache()
    _write_index([stats], root)
    log(f"[scans] {asset.anno_id}: {stats['ex'] * 100:.1f} x {stats['ey'] * 100:.1f} x {stats['ez'] * 100:.1f} cm, "
        f"{stats['mass']:.3f} kg, {stats['n_pieces']} collision pieces "
        f"({stats['n_faces_source']} -> {stats['n_faces']} faces, {stats['n_fragments_dropped']} fragments dropped)"
        + (f"; appearance: {visual_summary(vis)}" if vis is not None else ''))
    return asset.anno_id


def set_visual(name, path, root=None, up=None, min_fragment=0.02, max_visual_faces=MAX_VISUAL_FACES,
               max_texture=MAX_TEXTURE, force=False, log=print):
    """Replace only the appearance of an imported scan (its collision asset is not touched). The file must be
    in the same frame and units as the one the scan was imported from; `up` defaults to the import's."""
    root = Path(root) if root is not None else SCANS
    anno_id = scan_id(name)
    asset = load_asset(anno_id, root)
    row = _index_row(anno_id, root)
    up = up or (row['up'] if row and row.get('up') in ('y', 'z') else _resolve_up(path, 'auto'))
    vis = build_visual(path, up, asset.scale, asset.src_center, min_fragment=min_fragment,
                       max_faces=max_visual_faces, max_texture=max_texture, base=_row_base(row))
    err = check_alignment(vis, asset, strict=not force)
    save_visual(anno_id, vis, root)
    _clear_sim_cache()
    log(f'[scans] {anno_id}: appearance from {Path(path).name}: {visual_summary(vis)} '
        f'(bbox vs collision surface {err:.2%} of the size)')
    return anno_id


def list_scans(root=None):
    return sorted(p.stem for p in Path(root if root is not None else SCANS).glob('scan_*.npz'))


def read_manifest(manifest, sets=None):
    """Manifest JSON: a list (or {'entries': [...]}) of {name, path (relative to the manifest's folder), up,
    longest_m (null: metres already), set, optional base (auto | keep | remove)}. Returns the entries (optionally of the given sets) with absolute
    paths."""
    import json
    manifest = Path(manifest).expanduser()
    data = json.loads(manifest.read_text())
    ents = data.get('entries', []) if isinstance(data, dict) else data
    out = []
    for e in ents:
        if sets and e.get('set') not in sets:
            continue
        e = dict(e)
        e['path'] = str((manifest.parent / e['path']).resolve())
        out.append(e)
    return out


def _manifest_job(job):
    """Worker: build (do not write) one manifest entry. Returns (entry, action, payload or error str, seconds)."""
    import time
    import traceback
    t0 = time.perf_counter()
    e, action, root, kw = job
    msgs = []
    try:
        if action == 'add':
            kw = dict(kw)
            if e.get('base'):
                kw['base'] = e['base']
            asset, stats, vis = build_scan(e['path'], name=e['name'], up=e.get('up') or 'auto',
                                           longest_m=e.get('longest_m'), log=msgs.append, **kw)
            out = (asset, stats, vis)
        else:                                              # appearance only: collision asset stays as it is
            aid = scan_id(e['name'])
            asset = load_asset(aid, root)
            row = _index_row(aid, root)
            up = row['up'] if row and row.get('up') in ('y', 'z') else _resolve_up(e['path'], e.get('up') or 'auto')
            vis = build_visual(e['path'], up, asset.scale, asset.src_center,
                               min_fragment=kw.get('min_fragment', 0.02),
                               max_faces=kw.get('max_visual_faces', MAX_VISUAL_FACES),
                               max_texture=kw.get('max_texture', MAX_TEXTURE), base=_row_base(row))
            out = (vis, check_alignment(vis, asset, strict=True))
        return e, action, out, msgs, time.perf_counter() - t0
    except Exception as ex:
        return e, action, f'{type(ex).__name__}: {ex}', msgs + [traceback.format_exc(limit=3)], time.perf_counter() - t0


def import_manifest(manifest, sets=None, workers=4, rebuild=False, root=None, log=print, **kw):
    """Import every manifest entry as scan_<name>. Scans that already exist keep their collision asset and only
    get their appearance from the entry's file (`rebuild=True` re-imports them fully). Failures are reported
    and skipped. Workers only build; this process writes every file (atomically) and the index.
    Returns a list of (id, status, detail) rows."""
    import time
    from concurrent.futures import ProcessPoolExecutor
    root = Path(root) if root is not None else SCANS
    ents = read_manifest(manifest, sets)
    have = set(list_scans(root))
    jobs = [(e, 'visual' if scan_id(e['name']) in have and not rebuild else 'add', str(root), kw) for e in ents]
    log(f'[scans] manifest {manifest}: {len(jobs)} entries '
        f'({sum(j[1] == "add" for j in jobs)} to import, {sum(j[1] == "visual" for j in jobs)} existing: appearance only)')
    rows, index_rows = [], []
    t0 = time.perf_counter()
    workers = max(1, min(int(workers), len(jobs) or 1))
    if workers > 1:
        for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ.setdefault(k, '1')
        ex = ProcessPoolExecutor(workers)
        results = ex.map(_manifest_job, jobs)
    else:
        ex = None
        results = map(_manifest_job, jobs)
    try:
        for e, action, out, msgs, dt in results:
            aid = scan_id(e['name'])
            for m in msgs[:-1] if isinstance(out, str) else msgs:
                log(f'  {m}')
            if isinstance(out, str):
                rows.append((aid, 'FAILED', out))
                log(f'[scans] FAILED {aid} ({e.get("set", "")}, {Path(e["path"]).name}): {out}')
                continue
            if action == 'add':
                asset, stats, vis = out
                save_asset(asset, root)
                if vis is not None:
                    save_visual(aid, vis, root)
                else:
                    (root / 'visual' / f'{aid}.npz').unlink(missing_ok=True)
                index_rows.append(stats)
                _write_index([stats], root)                # as we go: an interrupted run keeps a valid index
                detail = (f"{stats['ex'] * 100:.1f} x {stats['ey'] * 100:.1f} x {stats['ez'] * 100:.1f} cm, "
                          f"{stats['mass']:.3f} kg, {stats['n_pieces']} pieces; "
                          f"{visual_summary(vis) if vis is not None else 'NO APPEARANCE'}")
                rows.append((aid, 'imported' if vis is not None else 'imported (no appearance)', detail))
            else:
                vis, err = out
                save_visual(aid, vis, root)
                detail = f'{visual_summary(vis)} (bbox vs collision {err:.2%})'
                rows.append((aid, 'appearance', detail))
            log(f'[scans] {rows[-1][1]:>10} {aid} ({dt:.1f}s): {rows[-1][2]}')
    finally:
        if ex is not None:
            ex.shutdown()
        if index_rows:
            _write_index(index_rows, root)
        _clear_sim_cache()
    n_fail = sum(r[1] == 'FAILED' for r in rows)
    log(f'[scans] manifest done in {time.perf_counter() - t0:.0f}s: {len(rows) - n_fail} ok '
        f'({sum(r[1].startswith("imported") for r in rows)} imported, {sum(r[1] == "appearance" for r in rows)} '
        f'appearance only), {n_fail} failed')
    for r in rows:
        if r[1] == 'FAILED':
            log(f'  failed: {r[0]}: {r[2]}')
    return rows


def render_sheet(ids, path, root=None, size=260, ncol=4, log=print):
    """Contact sheet: per scan, a render of its visual mesh next to its collision pieces (sim rendering)."""
    from PIL import Image, ImageDraw, ImageFont
    from . import sim
    root = Path(root) if root is not None else SCANS
    sroot = None if root == SCANS else root
    cap = 30
    tiles = []
    for aid in ids:
        a = sim.get_asset(aid, sroot)
        sc = sim.Scene([sim.Placement(aid, [0.0, 0.0, -float(a.bbox_min[2]) + 1e-4], [1.0, 0, 0, 0])],
                       assets_root=sroot)
        cam = dict(azimuth=135.0, elevation=-28.0, margin=1.2)
        vis = sim.load_visual(aid, sroot)
        iv = sc.render(width=size, height=size, camera=cam, geoms='visual')
        ic = sc.render(width=size, height=size, camera=cam, geoms='collision')
        sc.close()
        tile = Image.new('RGB', (2 * size, size + cap), 'white')
        tile.paste(Image.fromarray(iv), (0, cap))
        tile.paste(Image.fromarray(ic), (size, cap))
        e = (a.bbox_max - a.bbox_min) * 100
        dr = ImageDraw.Draw(tile)
        try:
            font = ImageFont.load_default(size=12)
        except TypeError:
            font = ImageFont.load_default()
        dr.text((4, 1), f'{aid}  {e[0]:.0f}x{e[1]:.0f}x{e[2]:.0f} cm  {a.mass:.2f} kg', fill='black', font=font)
        dr.text((4, 15), (f'visual: {vis.kind}' if vis is not None else 'visual: none (collision shown)')
                + f'   |   {a.n_pieces} collision pieces', fill=(70, 70, 70), font=font)
        tiles.append(tile)
    nrow = int(np.ceil(len(tiles) / ncol))
    sheet = Image.new('RGB', (ncol * 2 * size + (ncol - 1) * 8, nrow * (size + cap) + (nrow - 1) * 8), (225, 225, 225))
    for k, t in enumerate(tiles):
        r, c = divmod(k, ncol)
        sheet.paste(t, (c * (2 * size + 8), r * (size + cap + 8)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def _split_spec(spec, default_name=None):
    name, _, path = spec.rpartition('=') if '=' in spec else (default_name, '', spec)
    return name or None, path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('add', help='import mesh files')
    a.add_argument('meshes', nargs='*', help='PATH or NAME=PATH')
    a.add_argument('--manifest', default=None, help='JSON list of {name, path (relative to it), up, longest_m, set}: '
                                                    'import every entry (existing scans: appearance only)')
    a.add_argument('--set', nargs='+', default=None, help='with --manifest: only these sets (e.g. phone gso ycb)')
    a.add_argument('--workers', type=int, default=4, help='with --manifest: parallel builds')
    a.add_argument('--rebuild', action='store_true', help='with --manifest: fully re-import scans that exist')
    a.add_argument('--name', default=None, help='object name (single file only)')
    a.add_argument('--up', default='auto', choices=['auto', 'y', 'z'])
    a.add_argument('--scale', type=float, default=1.0, help='multiply the mesh (0.001 for millimetres)')
    a.add_argument('--longest-m', type=float, default=None, help='set the longest side in metres instead')
    a.add_argument('--density', type=float, default=DEFAULT_DENSITY, help='kg/m^3')
    a.add_argument('--category', default='Scan')
    a.add_argument('--min-fragment', type=float, default=0.02)
    a.add_argument('--visual', default=None, help='take the appearance from this file instead (single mesh only; '
                                                  'same frame and units as the geometry file)')
    a.add_argument('--max-visual-faces', type=int, default=MAX_VISUAL_FACES)
    a.add_argument('--max-texture', type=int, default=MAX_TEXTURE, help='px, longest texture side')
    a.add_argument('--base', default='auto', choices=list(BASE_MODES),
                   help='table/ground surface under the object: auto (remove when clearly one), keep, remove '
                        '(a manifest entry\'s "base" overrides)')
    v = sub.add_parser('visual', help='replace only the appearance of imported scans (collision untouched)')
    v.add_argument('meshes', nargs='+', help='NAME=PATH (NAME: the scan name or id)')
    v.add_argument('--up', default=None, choices=['y', 'z'], help='default: as when the scan was imported')
    v.add_argument('--min-fragment', type=float, default=0.02)
    v.add_argument('--max-visual-faces', type=int, default=MAX_VISUAL_FACES)
    v.add_argument('--max-texture', type=int, default=MAX_TEXTURE)
    v.add_argument('--force', action='store_true', help='accept a visual that does not line up with the geometry')
    sub.add_parser('list', help='list imported scans')
    s = sub.add_parser('sheet', help='contact sheet of every scan: rendered appearance | collision pieces')
    s.add_argument('--out', default=str(SCANS / 'sheet.png'))
    s.add_argument('--size', type=int, default=260, help='px per thumbnail')
    s.add_argument('--points', action='store_true', help='old matplotlib sheet: surface points | pieces')
    s.add_argument('--match', nargs='+', default=None, help="only ids matching these globs, e.g. 'scan_ps_*'")
    s.add_argument('--ncol', type=int, default=4)
    args = ap.parse_args(argv)
    if args.cmd == 'add':
        if args.manifest:
            if args.meshes or args.visual or args.name:
                ap.error('--manifest takes no mesh files, --name or --visual')
            rows = import_manifest(args.manifest, sets=args.set, workers=args.workers, rebuild=args.rebuild,
                                   density=args.density, category=args.category, min_fragment=args.min_fragment,
                                   base=args.base,
                                   max_visual_faces=args.max_visual_faces, max_texture=args.max_texture)
            sys.exit(1 if any(r[1] == 'FAILED' for r in rows) else 0)
        if not args.meshes:
            ap.error('give mesh files or --manifest')
        if args.name and len(args.meshes) > 1:
            ap.error('--name works with one file; use NAME=PATH for several')
        if args.visual and len(args.meshes) > 1:
            ap.error('--visual works with one file')
        failed = 0
        for spec in args.meshes:
            name, path = _split_spec(spec, args.name)
            try:
                add_scan(path, name=name, up=args.up, scale=args.scale, longest_m=args.longest_m,
                         density=args.density, category=args.category, min_fragment=args.min_fragment, base=args.base,
                         visual=args.visual, max_visual_faces=args.max_visual_faces, max_texture=args.max_texture)
            except Exception as e:
                failed += 1
                print(f'[scans] FAILED {spec}: {type(e).__name__}: {e}', file=sys.stderr)
        sys.exit(1 if failed else 0)
    if args.cmd == 'visual':
        failed = 0
        for spec in args.meshes:
            name, path = _split_spec(spec)
            try:
                set_visual(name or Path(path).stem, path, up=args.up, min_fragment=args.min_fragment,
                           max_visual_faces=args.max_visual_faces, max_texture=args.max_texture, force=args.force)
            except Exception as e:
                failed += 1
                print(f'[scans] FAILED {spec}: {type(e).__name__}: {e}', file=sys.stderr)
        sys.exit(1 if failed else 0)
    if args.cmd == 'list':
        if INDEX.exists():
            print(INDEX.read_text(), end='')
            from . import sim
            for aid in list_scans():
                vm = sim.load_visual(aid)
                desc = 'none (renders show the collision pieces)'
                if vm is not None:
                    t = '' if vm.texture is None else f', {vm.texture.shape[1]}x{vm.texture.shape[0]} texture'
                    desc = f'{vm.kind}, {len(vm.faces)} faces{t}'
                print(f'  visual {aid}: {desc}')
        else:
            print('no scans imported yet')
        return
    if args.cmd == 'sheet':
        import fnmatch
        ids = [i for i in list_scans() if not args.match or any(fnmatch.fnmatch(i, m) for m in args.match)]
        if not ids:
            print('no scans imported yet' if not args.match else 'no scan matches')
            return
        if args.points:
            B.qa_sheet(ids, Path(args.out), title='scanned objects', root=SCANS)
        else:
            render_sheet(ids, Path(args.out), size=args.size, ncol=args.ncol)
        print(args.out)


if __name__ == '__main__':
    main()
