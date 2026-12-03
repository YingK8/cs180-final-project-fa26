"""PartNet annotation -> physics-ready Asset npz (see SPEC.md). Owner: assets agent.

    python -m stackgen.build_assets --workers 8 [--limit K] [--categories Bowl Mug] [--annos 123 456]
    python -m stackgen.build_assets --workers 18 --upgrade       # build missing + rebuild outdated assets
    python -m stackgen.build_assets --follow ...                 # keep rescanning while 7z is extracting
    python -m stackgen.build_assets --calibrate                  # suggest densities from TARGET_MEDIAN_MASS
    python -m stackgen.build_assets --remass                     # apply CATEGORY_DENSITY to built assets
    python -m stackgen.build_assets --qa [--qa-n 12]             # contact sheets -> data/stackgen/qa/assets/
    python -m stackgen.build_assets --mjcheck 100                # compile + drop test a sample in MuJoCo
    python -m stackgen.build_assets --reindex                    # rewrite index.csv from the build log

Pipeline per anno: read the leaf parts of result.json and their obj pieces (one shared vertex list per
anno), rotate to z-up, scale so the largest bbox side matches the category size (with a deterministic
per-anno jitter), then turn every obj piece into convex collision hulls:
  * hull of the piece, with any axis thinner than the min thickness Minkowski-thickened (zero-thickness
    sheets, wires), vertex count capped at MAX_HULL_VERTS by keeping support points;
  * concave pieces (more than CONCAVE_FRAC of the hull's surface lies farther than tau from the real
    mesh: bowls, open boxes, curved sheets, a piece that is really several disconnected bars) are first
    split into connected components; components that are still concave and large (>= HSD_MIN_REL of the
    object) are decomposed by hsd_hulls, a hierarchical surface split (median cuts along the principal
    axis, worst node first, until each node's hull hugs its own surface). CoACD is supported but off by
    default (COACD_CATEGORIES): it took 12-150 s per concave piece here;
  * if more than MAX_PIECES hulls remain, the smallest are greedily merged into the neighbour that adds
    the least filled volume.
Then the canonical origin is moved to the collision AABB centre, 4096 surface points are sampled from the
visual mesh, and mass/COM/inertia come from the hulls at the category density.

Every build appends one JSON row to assets/build_log.jsonl; index.csv is derived from it (latest row per
anno), so concurrent or interrupted runs never corrupt it. Failed annos are recorded with the reason and
skipped on later runs unless --retry-failed.
"""
import argparse
import json
import os
import sys
import time
import traceback
import zlib
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from .assets import Asset, load_asset, save_asset
from .paths import ASSETS, LOGS, PARTNET, QA

# --------------------------------------------------------------------------------------------------
# Tables you may want to change. Changing them only affects assets built afterwards (use --force).
# --------------------------------------------------------------------------------------------------

# Target largest bounding-box dimension in metres, per PartNet category.
CATEGORY_SIZE = {
    'Bag': 0.40, 'Bed': 2.00, 'Bottle': 0.28, 'Bowl': 0.18, 'Chair': 0.95, 'Clock': 0.35,
    'Dishwasher': 0.85, 'Display': 0.55, 'Door': 2.00, 'Earphone': 0.19, 'Faucet': 0.25, 'Hat': 0.32,
    'Keyboard': 0.44, 'Knife': 0.25, 'Lamp': 0.55, 'Laptop': 0.34, 'Microwave': 0.50, 'Mug': 0.12,
    'Refrigerator': 1.75, 'Scissors': 0.20, 'StorageFurniture': 1.20, 'Table': 1.20, 'TrashCan': 0.50,
    'Vase': 0.35,
}
# Overrides keyed by (category, name of the root's single child node in result.json).
SUBTYPE_SIZE = {
    ('Lamp', 'table_lamp'): 0.55, ('Lamp', 'floor_lamp'): 1.60, ('Lamp', 'ceiling_lamp'): 0.60,
    ('Lamp', 'wall_lamp'): 0.40, ('Lamp', 'street_lamp'): 2.50, ('Lamp', 'landscape_lamp'): 0.60,
    ('Lamp', 'lava_lamp'): 0.40,
    ('Bed', 'hammock'): 2.60,
    ('Table', 'desk'): 1.30, ('Table', 'picnic_table'): 1.80, ('Table', 'game_table'): 1.60,
    ('Bag', 'paper_bag'): 0.35, ('Bag', 'backpack'): 0.48,
    ('Earphone', 'earbud'): 0.04,
    ('Faucet', 'shower_faucet'): 0.60,
    ('Knife', 'dagger'): 0.30,
    ('Hat', 'cap'): 0.28,
    ('Clock', 'pendulum_clock'): 1.80, ('Clock', 'table_clock'): 0.25, ('Clock', 'wall_clock'): 0.35,
    ('Clock', 'watch'): 0.10, ('Clock', 'digital_clock'): 0.20,
}
SIZE_JITTER = 0.15          # largest dimension x exp(U(-log(1+j), log(1+j))), seeded by anno_id

# Effective density of the convex collision pieces (kg/m^3). Hull-filled furniture is mostly air and the
# concave categories are hollow shells, so these are not material densities. Calibrated at 03:18 on all
# 32,537 built assets with `--calibrate` so the median mass per category equals TARGET_MEDIAN_MASS.
CATEGORY_DENSITY = {
    'Bag': 160, 'Bed': 110, 'Bottle': 510, 'Bowl': 930, 'Chair': 200, 'Clock': 760, 'Dishwasher': 530,
    'Display': 690, 'Door': 210, 'Earphone': 990, 'Faucet': 3800, 'Hat': 130, 'Keyboard': 610, 'Knife': 3000,
    'Lamp': 490, 'Laptop': 1000, 'Microwave': 640, 'Mug': 1400, 'Refrigerator': 230, 'Scissors': 2600,
    'StorageFurniture': 490, 'Table': 360, 'TrashCan': 200, 'Vase': 340,
}
DEFAULT_DENSITY = 300
# Plausible median real-world mass (kg) per category; `--calibrate` suggests CATEGORY_DENSITY values that
# reproduce these medians on the built assets, `--remass` applies the current densities to built assets.
TARGET_MEDIAN_MASS = {
    'Bag': 1.0, 'Bed': 70, 'Bottle': 0.6, 'Bowl': 0.35, 'Chair': 7, 'Clock': 1.5, 'Dishwasher': 45,
    'Display': 4, 'Door': 30, 'Earphone': 0.25, 'Faucet': 1.2, 'Hat': 0.15, 'Keyboard': 0.7, 'Knife': 0.12,
    'Lamp': 2.5, 'Laptop': 2.0, 'Microwave': 13, 'Mug': 0.35, 'Refrigerator': 80, 'Scissors': 0.1,
    'StorageFurniture': 35, 'Table': 20, 'TrashCan': 3, 'Vase': 1.5,
}

# Concave pieces left after the connected-component split are decomposed with the fast hierarchical
# surface decomposition (hsd_hulls, ~0.1-1 s/piece). CoACD was 12-150 s per concave bowl/mug piece on this
# machine, too slow for 32k objects, so it is only used for categories listed here (empty by default).
COACD_CATEGORIES = set()
HSD_MAX_LEAVES = 24         # max hulls per concave source piece
HSD_MIN_REL = 0.2           # only pieces with bbox diagonal >= rel * size are decomposed

# Leaf names (last path component) that are not rigid: excluded from collision pieces and surface points
# (the part entry is kept, with no pieces/points). PartNet mugs/bowls/vases/bottles often contain a liquid
# surface that would otherwise act as a solid lid just below the rim.
NON_RIGID_LEAVES = {'liquid'}

MAX_PIECES = 64             # per object, after CoACD; smallest pieces are merged beyond this
MAX_HULL_VERTS = 48         # per convex piece
N_POINTS = 4096
THICK_REL, THICK_LO, THICK_HI = 0.012, 0.003, 0.012   # min thickness = clip(rel * size, lo, hi) metres
CONCAVE_TAU_REL = 0.035     # hull surface farther than tau = rel * size from the mesh counts as "filled"
CONCAVE_FRAC = 0.06         # piece is concave if more than this fraction of its hull area is filled
CONCAVE_MIN_REL = 0.08      # only pieces whose bbox diagonal is at least rel * size are checked
COACD_MAX_HULLS = 12        # per concave piece
BUILD_VERSION = 3

R_ZUP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # (x, y, z) -> (x, -z, y)
BUILD_LOG = ASSETS / 'build_log.jsonl'
INDEX = ASSETS / 'index.csv'
INDEX_COLS = ['anno_id', 'category', 'model_id', 'scale', 'n_pieces', 'mass', 'ex', 'ey', 'ez', 'status',
              'subtype', 'size_target', 'n_parts', 'n_objs', 'n_concave', 'n_split', 'n_coacd_src',
              'n_coacd_pieces', 'n_hsd_src', 'n_hsd_pieces', 'n_unresolved', 'n_thickened', 'n_merged', 'density', 'build_s', 'version', 'error']


def anno_rng(anno_id, salt=0):
    return np.random.default_rng([zlib.crc32(str(anno_id).encode()), salt])


def target_size(anno_id, category, subtype):
    base = SUBTYPE_SIZE.get((category, subtype), CATEGORY_SIZE.get(category, 0.5))
    j = np.log1p(SIZE_JITTER)
    return float(base * np.exp(anno_rng(anno_id, 1).uniform(-j, j)))


# --------------------------------------------------------------------------------------------------
# PartNet reading
# --------------------------------------------------------------------------------------------------

def leaves_of(tree):
    """[(leaf id, slash path of names from the root, [obj names])] in DFS order."""
    out = []

    def rec(n, path):
        p = path + [str(n.get('name', n.get('text', '?')))]
        ch = n.get('children') or []
        if ch:
            for c in ch:
                rec(c, p)
        else:
            out.append((int(n['id']), '/'.join(p), list(n.get('objs', []))))

    for root in tree:
        rec(root, [])
    return out


def subtype_of(tree):
    ch = tree[0].get('children') or []
    return str(ch[0].get('name', '')) if len(ch) == 1 else ''


def _parse_obj(data, known_vblock=None):
    """Parse a PartNet obj ('v x y z' lines then 'f a b c' lines). Returns (verts|None, faces, vblock).

    If the raw vertex block equals known_vblock (PartNet repeats the anno's full vertex list in every obj),
    verts is None and the caller reuses its already parsed copy."""
    if b'/' in data or b'vn' in data or b'#' in data or b'\nvt' in data:
        vs, fs = [], []
        for line in data.split(b'\n'):
            t = line.split()
            if not t:
                continue
            if t[0] == b'v':
                vs.append([float(x) for x in t[1:4]])
            elif t[0] == b'f':
                idx = [int(x.split(b'/')[0]) for x in t[1:]]
                for k in range(1, len(idx) - 1):
                    fs.append([idx[0], idx[k], idx[k + 1]])
        return np.array(vs, float).reshape(-1, 3), np.array(fs, np.int64).reshape(-1, 3) - 1, None
    i = data.find(b'\nf ')
    vpart, fpart = (data, b'') if i < 0 else (data[:i], data[i + 1:])
    f = np.array(fpart.replace(b'f', b' ').split(), dtype=np.int64).reshape(-1, 3) - 1
    if known_vblock is not None and vpart == known_vblock:
        return None, f, vpart
    v = np.array(vpart.replace(b'v', b' ').split(), dtype=np.float64).reshape(-1, 3)
    return v, f, vpart


def read_anno(anno_dir):
    anno_dir = Path(anno_dir)
    meta = json.loads((anno_dir / 'meta.json').read_text())
    tree = json.loads((anno_dir / 'result.json').read_text())
    leaves = leaves_of(tree)
    V, vblock, base = None, None, 0
    objs = []          # (leaf index, obj name, faces)
    for li, (_, _, names) in enumerate(leaves):
        for nm in names:
            v, f, vb = _parse_obj((anno_dir / 'objs' / f'{nm}.obj').read_bytes(), vblock)
            if v is None:            # same shared vertex list as the first obj
                f = f + base
            elif V is None:
                V, vblock, base = v, vb, 0
            elif len(v) == len(V) and np.array_equal(v, V):
                f = f + base
            elif len(v):             # an obj with its own vertex list: append and reindex
                f = f + len(V)
                V = np.concatenate([V, v])
            if len(f):
                objs.append((li, nm, f))
    if V is None or not objs:
        raise ValueError('no geometry')
    if max(int(f.max()) for _, _, f in objs) >= len(V) or min(int(f.min()) for _, _, f in objs) < 0:
        raise ValueError('face index out of range')
    return meta, tree, leaves, V, objs


# --------------------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------------------

def _fib_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


_AX6 = np.concatenate([np.eye(3), -np.eye(3)])
_DIRS_CACHE = {}


def _support_dirs(n):
    if n not in _DIRS_CACHE:
        _DIRS_CACHE[n] = np.concatenate([_AX6, _fib_dirs(n - 6)])
    return _DIRS_CACHE[n]


def _qhull(pts):
    from scipy.spatial import ConvexHull
    try:
        return ConvexHull(pts)
    except Exception:
        return ConvexHull(pts, qhull_options='QJ')


def _pca_axes(X):
    """Rows = principal axes (largest variance first), always a full orthonormal 3x3 basis."""
    if len(X) >= 2:
        _, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    else:
        Vt = np.zeros((0, 3))
    if Vt.shape[0] < 3:
        Q = np.linalg.qr(np.concatenate([Vt, np.eye(3)]).T)[0].T[:3]
        Q[:len(Vt)] = Vt
        Vt = Q
    return Vt


def make_hull(pts, tmin, max_verts=MAX_HULL_VERTS):
    """Convex hull of pts, thickened to >= tmin along thin principal axes, <= max_verts vertices.

    Returns (verts (V,3), faces (F,3) outward-wound, thickened: bool) or None if degenerate.
    """
    from scipy.spatial import ConvexHull
    pts = np.asarray(pts, np.float64)
    if len(pts) == 0 or not np.all(np.isfinite(pts)):
        return None
    cand = None
    if len(pts) >= 4:
        try:
            cand = pts[ConvexHull(pts).vertices]
        except Exception:
            cand = None
    if cand is None:   # flat or collinear: reduce to the 2D hull in the PCA plane
        sub = pts if len(pts) <= 20000 else pts[::len(pts) // 20000 + 1]
        Vt = _pca_axes(sub)
        P2 = (pts - pts.mean(0)) @ Vt[:2].T
        try:
            cand = pts[ConvexHull(P2).vertices]
        except Exception:
            s = (pts - pts.mean(0)) @ Vt[0]
            cand = pts[[int(np.argmin(s)), int(np.argmax(s))]]
    cand = np.unique(cand, axis=0)
    Vt = _pca_axes(cand)
    proj = (cand - cand.mean(0)) @ Vt.T
    ext = proj.max(0) - proj.min(0)
    add = np.maximum(tmin - ext, 0.0)
    thick = bool((add > 0).any())
    if thick:
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * (add / 2)
        offs = np.unique(np.round(corners @ Vt, 12), axis=0)
        cand = (cand[:, None, :] + offs[None]).reshape(-1, 3)
    try:
        h = _qhull(cand)
    except Exception:
        return None
    hv = cand[h.vertices]
    if len(hv) > max_verts:
        hv = hv[np.unique(np.argmax(hv @ _support_dirs(max_verts).T, axis=0))]
        try:
            h = _qhull(hv)
        except Exception:
            return None
    if h.volume <= 1e-12:
        return None
    verts = h.points[h.vertices]
    remap = np.full(len(h.points), -1)
    remap[h.vertices] = np.arange(len(h.vertices))
    faces = remap[h.simplices]
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum('ij,ij->i', n, h.equations[:, :3]) < 0
    faces[flip] = faces[flip][:, ::-1]
    return verts, faces.astype(np.int64), thick


def sample_tris(tri, n, rng):
    """Area-weighted samples on triangles tri (T,3,3). Returns (points, triangle index)."""
    a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    tot = a.sum()
    if not np.isfinite(tot) or tot <= 0:
        return np.zeros((0, 3)), np.zeros(0, int)
    fi = rng.choice(len(tri), size=n, p=a / tot)
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    return np.einsum('nk,nkd->nd', w, tri[fi]), fi


def hull_excess(hv, hf, mesh_tree, tau, rng, n=400):
    """Fraction of hull surface area farther than tau from the mesh (mesh given as a KD-tree of samples)."""
    p, _ = sample_tris(hv[hf], n, rng)
    if not len(p):
        return 0.0
    d, _ = mesh_tree.query(p)
    return float(np.mean(d > tau))


def mesh_tree_of(V, F, rng, n=3000):
    from scipy.spatial import cKDTree
    p, _ = sample_tris(V[F], n, rng)
    used = V[np.unique(F)]
    if len(used) > 20000:
        used = used[rng.choice(len(used), 20000, replace=False)]
    return cKDTree(np.concatenate([p, used]) if len(p) else used)


def split_components(V, F, size, max_big=32):
    """Group faces into connected components (vertices welded at 1e-5*size); tiny components join the
    nearest big one. Returns a list of face-index arrays, or None if there are < 2 or > max_big."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    used, inv_f = np.unique(F, return_inverse=True)
    inv_f = inv_f.reshape(F.shape)
    q = np.round(V[used] / (1e-5 * size)).astype(np.int64)
    _, weld = np.unique(q, axis=0, return_inverse=True)
    weld = weld.ravel()
    F2 = weld[inv_f]
    n = int(weld.max()) + 1
    r = np.concatenate([F2[:, 0], F2[:, 1]])
    c = np.concatenate([F2[:, 1], F2[:, 2]])
    ncomp, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    if ncomp < 2:
        return None
    flab = lab[F2[:, 0]]
    lo = np.full((ncomp, 3), np.inf)
    hi = np.full((ncomp, 3), -np.inf)
    tri = V[F]
    np.minimum.at(lo, flab, tri.min(1))
    np.maximum.at(hi, flab, tri.max(1))
    diag = np.linalg.norm(hi - lo, axis=1)
    big = np.where(diag >= 0.15 * diag.max())[0]
    if len(big) < 2 or len(big) > max_big:
        return None
    cen = (lo + hi) / 2
    owner = big[np.argmin(np.linalg.norm(cen[:, None] - cen[big][None], axis=2), axis=1)]
    owner[big] = big
    return [np.where(owner[flab] == b)[0] for b in big]


def subdivide_tris(tri, max_edge, max_tris=20000):
    """Split triangles longer than max_edge into 4 (a few rounds), so surface splits have granularity."""
    for _ in range(5):
        e = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(1)
        big = e > max_edge
        if not big.any() or len(tri) + 3 * big.sum() > max_tris:
            break
        t = tri[big]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        new = np.stack([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1), np.stack([ca, bc, c], 1),
                        np.stack([ab, bc, ca], 1)], 1).reshape(-1, 3, 3)
        tri = np.concatenate([tri[~big], new])
    return tri


def hsd_hulls(V, F, tmin, tau, rng, max_leaves=None):
    """Hierarchical surface decomposition: recursively split the piece's triangles at the area-weighted
    median along their largest principal axis, worst node first (most hull area farther than tau from its
    own surface), until every node's hull hugs its surface or max_leaves is reached. Each node becomes the
    (thickened) hull of its triangles. Works on open, non-manifold, zero-thickness input, and keeps
    cavities (bowls, mugs, open boxes) open. Returns a list of make_hull results."""
    import heapq
    from scipy.spatial import cKDTree
    max_leaves = max_leaves or HSD_MAX_LEAVES
    tri = V[F]
    diag = float(np.linalg.norm(tri.reshape(-1, 3).max(0) - tri.reshape(-1, 3).min(0)))
    tri = subdivide_tris(tri, max(diag / 10, tau))
    cen = tri.mean(1)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)

    def evaluate(idx):
        t = tri[idx]
        h = make_hull(t.reshape(-1, 3), tmin)
        if h is None:
            return None, 0.0, 0.0
        p, _ = sample_tris(t, int(min(2000, 200 + 4 * len(idx))), rng)
        ref = np.concatenate([p, t.reshape(-1, 3)]) if len(p) else t.reshape(-1, 3)
        hv, hf, _ = h
        hp, _ = sample_tris(hv[hf], 240, rng)
        d, _ = cKDTree(ref).query(hp)
        exc = float(np.mean(d > tau))
        harea = 0.5 * np.linalg.norm(np.cross(hv[hf][:, 1] - hv[hf][:, 0], hv[hf][:, 2] - hv[hf][:, 0]), axis=1).sum()
        return h, exc, exc * harea

    root = np.arange(len(tri))
    h, exc, pri = evaluate(root)
    heap = [(-pri, 0, root, h, exc)]
    done, k = [], 1
    while heap and len(heap) + len(done) < max_leaves:
        negp, _, idx, h, exc = heapq.heappop(heap)
        if exc <= CONCAVE_FRAC or len(idx) < 2:
            done.append(h)
            continue
        X = cen[idx]
        w = area[idx] + 1e-18
        mu = (w[:, None] * X).sum(0) / w.sum()
        cov = ((X - mu) * w[:, None]).T @ (X - mu)
        axis = np.linalg.eigh(cov)[1][:, -1]
        s = (X - mu) @ axis
        order = np.argsort(s)
        cw = np.cumsum(w[order])
        cut = int(np.searchsorted(cw, cw[-1] / 2))
        cut = min(max(cut, 1), len(idx) - 1)
        for part in (idx[order[:cut]], idx[order[cut:]]):
            hh, ee, pp = evaluate(part)
            if hh is not None:
                heapq.heappush(heap, (-pp, k, part, hh, ee))
                k += 1
    return [h for h in done if h is not None] + [e[3] for e in heap if e[3] is not None]


_COACD_READY = False


def coacd_hulls(V, F, seed=0):
    global _COACD_READY
    import coacd
    if not _COACD_READY:
        coacd.set_log_level('error')
        _COACD_READY = True
    used, inv = np.unique(F, return_inverse=True)
    m = coacd.Mesh(V[used].astype(np.float64), inv.reshape(F.shape).astype(np.int32))
    parts = coacd.run_coacd(m, threshold=0.05, max_convex_hull=COACD_MAX_HULLS, preprocess_mode='auto',
                            preprocess_resolution=40, resolution=1000, mcts_nodes=12, mcts_iterations=60,
                            mcts_max_depth=2, merge=True, max_ch_vertex=MAX_HULL_VERTS, seed=seed)
    return [np.asarray(v, np.float64) for v, _ in parts]


def merge_small_pieces(pieces, max_pieces, tmin):
    """Greedy: merge the smallest-volume piece into the nearby piece that adds the least hull volume."""
    from scipy.spatial import ConvexHull
    n = len(pieces)
    if n <= max_pieces:
        return pieces, 0
    pieces = list(pieces)
    vols = np.array([p['vol'] for p in pieces])
    lo = np.array([p['v'].min(0) for p in pieces])
    hi = np.array([p['v'].max(0) for p in pieces])
    active = np.ones(n, bool)
    n_merged, n_active = 0, n
    while n_active > max_pieces:
        i = int(np.argmin(np.where(active, vols, np.inf)))
        gap = np.linalg.norm(np.maximum(0, np.maximum(lo - hi[i], lo[i] - hi)), axis=1)
        gap[~active] = np.inf
        gap[i] = np.inf
        k = min(6, n_active - 1)
        cand = np.argpartition(gap, k - 1)[:k] if k < n else np.argsort(gap)[:k]
        best, best_cost = None, np.inf
        for j in cand:
            if not np.isfinite(gap[j]):
                continue
            try:
                v = ConvexHull(np.concatenate([pieces[i]['v'], pieces[j]['v']])).volume
            except Exception:
                continue
            cost = (v - vols[i] - vols[j]) * (1.0 if pieces[i]['part'] == pieces[j]['part'] else 1.5)
            if cost < best_cost:
                best, best_cost = int(j), cost
        active[i] = False
        n_active -= 1
        if best is None:
            continue
        j = best
        h = make_hull(np.concatenate([pieces[i]['v'], pieces[j]['v']]), tmin)
        if h is not None:
            part = pieces[j]['part'] if vols[j] >= vols[i] else pieces[i]['part']
            pieces[j] = _piece(h, part)
            vols[j] = pieces[j]['vol']
            lo[j], hi[j] = pieces[j]['v'].min(0), pieces[j]['v'].max(0)
        n_merged += 1
    return [pieces[k] for k in np.where(active)[0]], n_merged


def _piece(h, part):
    from scipy.spatial import ConvexHull
    v, f, _ = h
    return {'v': v, 'f': f, 'part': part, 'vol': float(ConvexHull(v).volume)}


def mass_properties(pieces, density):
    """Total mass, COM and inertia about the COM (canonical axes) of the union of convex pieces
    (overlaps double counted)."""
    masses, coms, inerts = [], [], []
    for v, f in pieces:
        tri = v[f]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        d6 = np.einsum('ij,ij->i', a, np.cross(b, c))          # 6 x signed tet volume (origin apex)
        vol = d6.sum() / 6.0
        cm = (d6[:, None] * (a + b + c)).sum(0) / 24.0 / vol
        # second moments  int x_i x_j dV over tets (origin, a, b, c)
        S = np.zeros((3, 3))
        for k in range(3):
            for l in range(3):
                S[k, l] = (d6 * (2 * (a[:, k] * a[:, l] + b[:, k] * b[:, l] + c[:, k] * c[:, l])
                                 + a[:, k] * b[:, l] + a[:, l] * b[:, k] + a[:, k] * c[:, l] + a[:, l] * c[:, k]
                                 + b[:, k] * c[:, l] + b[:, l] * c[:, k])).sum() / 120.0
        m = density * vol
        S_c = density * S - m * np.outer(cm, cm)                # covariance about own com
        masses.append(m); coms.append(cm); inerts.append(S_c)
    masses = np.array(masses)
    M = masses.sum()
    com = (masses[:, None] * np.array(coms)).sum(0) / M
    C = np.zeros((3, 3))
    for m, cm, S_c in zip(masses, coms, inerts):
        d = cm - com
        C += S_c + m * np.outer(d, d)
    I = np.trace(C) * np.eye(3) - C
    return float(M), com, 0.5 * (I + I.T)


def orient_normals(points, normals, pieces, com, delta):
    """Flip normals so that moving along them leaves the collision pieces (best effort). Where that is
    ambiguous (inside a thin slab, or far from every piece) point away from the COM."""
    A = np.concatenate([_plane_eqs(v, f)[0] for v, f in pieces])
    b = np.concatenate([_plane_eqs(v, f)[1] for v, f in pieces])
    owner = np.concatenate([np.full(len(f), k) for k, (v, f) in enumerate(pieces)])
    starts = np.r_[0, np.cumsum([len(f) for _, f in pieces])[:-1]]

    def sdf(q):
        out = np.empty(len(q))
        for s in range(0, len(q), 1024):
            d = q[s:s + 1024] @ A.T + b                         # (n, planes)
            per = np.maximum.reduceat(d, starts, axis=1)       # max over each piece's planes
            out[s:s + 1024] = per.min(1)
        return out

    sp, sm = sdf(points + delta * normals), sdf(points - delta * normals)
    decisive = np.abs(sp - sm) > 0.5 * delta
    flip = np.where(decisive, sp < sm, np.einsum('ij,ij->i', normals, points - com) < 0)
    normals = normals.copy()
    normals[flip] *= -1
    return normals, float(decisive.mean())


def _plane_eqs(v, f):
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-18
    return n, -np.einsum('ij,ij->i', n, tri[:, 0])


# --------------------------------------------------------------------------------------------------
# Build one asset
# --------------------------------------------------------------------------------------------------

def build_asset(anno_id, partnet=PARTNET, use_coacd=None, use_hsd=True, detect_concave=True):
    """Build the Asset for one anno. Returns (asset, stats dict)."""
    t0 = time.time()
    anno_id = str(anno_id)
    meta, tree, leaves, V0, objs = read_anno(Path(partnet) / anno_id)
    rigid = [o for o in objs if leaves[o[0]][1].split('/')[-1] not in NON_RIGID_LEAVES]
    n_nonrigid = len(objs) - len(rigid)
    if not rigid:
        raise ValueError('only non-rigid parts')
    objs = rigid
    category = meta['model_cat']
    subtype = subtype_of(tree)
    rng = anno_rng(anno_id, 2)
    used = np.unique(np.concatenate([f.ravel() for _, _, f in objs]))
    lo, hi = V0[used].min(0), V0[used].max(0)
    c0 = (lo + hi) / 2
    raw_size = float((hi - lo).max())
    if not np.isfinite(raw_size) or raw_size <= 0:
        raise ValueError('degenerate bbox')
    size = target_size(anno_id, category, subtype)
    scale = size / raw_size
    V = ((V0 - c0) @ R_ZUP.T) * scale
    tmin = float(np.clip(THICK_REL * size, THICK_LO, THICK_HI))
    tau = CONCAVE_TAU_REL * size
    if use_coacd is None:
        use_coacd = category in COACD_CATEGORIES
    st = defaultdict(int)

    def hulls_for(F, part, depth):
        h = make_hull(V[np.unique(F)], tmin)
        if h is None:
            st['n_degenerate'] += 1
            return []
        hv, hf, thick = h
        ext = hv.max(0) - hv.min(0)
        if detect_concave and len(F) >= 8 and np.linalg.norm(ext) >= CONCAVE_MIN_REL * size:
            tree_ = mesh_tree_of(V, F, rng)
            exc = hull_excess(hv, hf, tree_, tau, rng)
            if exc > CONCAVE_FRAC:
                if depth == 0:
                    st['n_concave'] += 1
                    groups = split_components(V, F, size)
                    if groups is not None:
                        st['n_split'] += 1
                        out = []
                        for g in groups:
                            out += hulls_for(F[g], part, 1)
                        return out
                if use_coacd:
                    try:
                        cv = coacd_hulls(V, F)
                    except Exception:
                        cv = []
                    out = []
                    for v in cv:
                        hh = make_hull(v, tmin)
                        if hh is not None:
                            out.append(_piece(hh, part))
                            st['n_thickened'] += int(hh[2])
                    if out:
                        st['n_coacd_src'] += 1
                        st['n_coacd_pieces'] += len(out)
                        return out
                if use_hsd and np.linalg.norm(ext) >= HSD_MIN_REL * size:
                    out = [_piece(hh, part) for hh in hsd_hulls(V, F, tmin, tau, rng)]
                    if out:
                        st['n_hsd_src'] += 1
                        st['n_hsd_pieces'] += len(out)
                        return out
                st['n_unresolved'] += 1
        st['n_thickened'] += int(thick)
        return [_piece(h, part)]

    pieces = []
    for li, _, F in objs:
        pieces += hulls_for(F, li, 0)
    if not pieces:
        raise ValueError('no valid collision piece')
    pieces, n_merged = merge_small_pieces(pieces, MAX_PIECES, tmin)
    st['n_merged'] = n_merged

    allv = np.concatenate([p['v'] for p in pieces])
    cc = (allv.min(0) + allv.max(0)) / 2
    for p in pieces:
        p['v'] = p['v'] - cc
    V = V - cc
    src_center = c0 + R_ZUP.T @ cc / scale

    # surface points of the visual mesh
    allF = np.concatenate([f for _, _, f in objs])
    face_leaf = np.concatenate([np.full(len(f), li) for li, _, f in objs])
    tri = V[allF]
    pts, fi = sample_tris(tri, N_POINTS, rng)
    if len(pts) != N_POINTS:
        raise ValueError('visual mesh has zero area')
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[fi]
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-18

    density = CATEGORY_DENSITY.get(category, DEFAULT_DENSITY)
    plist = [(p['v'], p['f']) for p in pieces]
    mass, com, inertia = mass_properties(plist, density)
    ev = np.linalg.eigvalsh(inertia)
    if not (np.isfinite(mass) and mass > 0 and np.all(np.isfinite(inertia)) and ev.min() > 0):
        raise ValueError(f'bad mass properties m={mass} eig={ev}')
    normals, frac_decisive = orient_normals(pts, fn, plist, com, delta=max(tmin * 0.25, 1e-4))

    hv = np.concatenate([p['v'] for p in pieces])
    asset = Asset(
        anno_id=anno_id, category=category, model_id=str(meta.get('model_id', '')), scale=float(scale),
        src_center=src_center.astype(np.float64),
        hull_verts=hv.astype(np.float32),
        hull_faces=np.concatenate([p['f'] for p in pieces]).astype(np.int32),
        piece_vert_offsets=np.cumsum([0] + [len(p['v']) for p in pieces]).astype(np.int32),
        piece_face_offsets=np.cumsum([0] + [len(p['f']) for p in pieces]).astype(np.int32),
        piece_part=np.array([p['part'] for p in pieces], np.int32),
        part_ids=np.array([l[0] for l in leaves], np.int32),
        part_names=np.array([l[1] for l in leaves]),
        points=pts.astype(np.float32), normals=normals.astype(np.float32),
        point_part=face_leaf[fi].astype(np.int32),
        mass=mass, com=com.astype(np.float64), inertia=inertia.astype(np.float64),
        bbox_min=hv.min(0).astype(np.float64), bbox_max=hv.max(0).astype(np.float64))
    ext = asset.bbox_max - asset.bbox_min
    stats = dict(anno_id=anno_id, category=category, model_id=asset.model_id, scale=round(float(scale), 6),
                 n_pieces=asset.n_pieces, mass=round(mass, 5), ex=round(float(ext[0]), 4),
                 ey=round(float(ext[1]), 4), ez=round(float(ext[2]), 4), status='ok', subtype=subtype,
                 size_target=round(size, 4), n_parts=len(leaves), n_objs=len(objs),
                 n_concave=st['n_concave'], n_split=st['n_split'], n_coacd_src=st['n_coacd_src'],
                 n_coacd_pieces=st['n_coacd_pieces'], n_hsd_src=st['n_hsd_src'], n_hsd_pieces=st['n_hsd_pieces'],
                 n_unresolved=st['n_unresolved'],
                 n_thickened=st['n_thickened'], n_merged=n_merged, n_nonrigid_objs=n_nonrigid, coacd=int(bool(use_coacd)),
                 density=density, normal_decisive=round(frac_decisive, 3), build_s=round(time.time() - t0, 3),
                 version=BUILD_VERSION, error='')
    return asset, stats


def build_and_save(anno_id, root=ASSETS, **kw):
    try:
        asset, stats = build_asset(anno_id, **kw)
        save_asset(asset, root)
        return stats
    except Exception as e:  # never crash the run on one bad anno
        msg = f'{type(e).__name__}: {e}'.replace('\n', ' ')[:300]
        row = dict(anno_id=str(anno_id), status='failed', error=msg, version=BUILD_VERSION,
                   trace=traceback.format_exc()[-1500:])
        try:
            meta = json.loads((Path(kw.get('partnet', PARTNET)) / str(anno_id) / 'meta.json').read_text())
            row.update(category=meta.get('model_cat', ''), model_id=meta.get('model_id', ''))
        except Exception:
            pass
        return row


# --------------------------------------------------------------------------------------------------
# Discovering ready annos
# --------------------------------------------------------------------------------------------------

def extractor_running():
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            cmd = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        except OSError:
            continue
        if cmd and cmd[0].endswith(b'7z') and any(b'data_v0_chunk' in c for c in cmd):
            return True
    return False


def anno_ready(d, extracting, quiet_s=30.0):
    """(category, tree) if every obj named in result.json exists (and, while 7z is still running, nothing
    in the directory changed for quiet_s seconds), else None."""
    try:
        meta = json.loads((d / 'meta.json').read_text())
        tree = json.loads((d / 'result.json').read_text())
        names = [n for _, _, objs in leaves_of(tree) for n in objs]
        if not names:
            return None
        now = time.time()
        if extracting:
            for p in (d, d / 'objs'):
                if now - p.stat().st_mtime < quiet_s:
                    return None
        for n in names:
            st = (d / 'objs' / f'{n}.obj').stat()
            if extracting and now - st.st_mtime < quiet_s:
                return None
        return meta['model_cat']
    except (OSError, ValueError, KeyError):
        return None


def scan_ready(partnet=PARTNET, known=None, workers=8):
    """Return {anno_id: category} for ready annos. `known` (same dict) is reused and extended."""
    from concurrent.futures import ThreadPoolExecutor
    known = {} if known is None else known
    extracting = extractor_running()
    # NTFS listdir returns names more than once while 7z is writing: de-duplicate.
    todo = sorted(set(os.listdir(partnet)) - set(known))
    with ThreadPoolExecutor(workers) as ex:
        cats = list(ex.map(lambda d: anno_ready(Path(partnet) / d, extracting), todo, chunksize=64))
    for d, c in zip(todo, cats):
        if c is not None:
            known[d] = c
    return known


def round_robin(anno_cat):
    by = defaultdict(list)
    for a, c in anno_cat.items():
        by[c].append(a)
    for c in by:
        by[c].sort(key=lambda a: zlib.crc32(a.encode()))
    out, i = [], 0
    while any(i < len(v) for v in by.values()):
        for c in sorted(by):
            if i < len(by[c]):
                out.append(by[c][i])
        i += 1
    return out


# --------------------------------------------------------------------------------------------------
# Build log / index
# --------------------------------------------------------------------------------------------------

def append_log(rows, path=BUILD_LOG):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def read_log(path=BUILD_LOG):
    latest = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                latest[r['anno_id']] = r
    return latest


def write_index(root=ASSETS):
    import pandas as pd
    latest = read_log(root / 'build_log.jsonl')
    rows = []
    for a, r in latest.items():
        if r.get('status') == 'ok' and not (root / f'{a}.npz').exists():
            continue
        rows.append({k: r.get(k, '') for k in INDEX_COLS})
    df = pd.DataFrame(rows, columns=INDEX_COLS)
    if len(df):
        df = df.sort_values(['category', 'anno_id'])
    tmp = root / '.index.csv.tmp'
    df.to_csv(tmp, index=False)
    tmp.rename(root / 'index.csv')
    return df


# --------------------------------------------------------------------------------------------------
# Parallel driver with per-anno timeout
# --------------------------------------------------------------------------------------------------

def _worker(task_q, res_q, kw):
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    while True:
        a = task_q.get()
        if a is None:
            return
        res_q.put(('start', os.getpid(), a, time.time()))
        res_q.put(('done', os.getpid(), a, build_and_save(a, **kw)))


def run_parallel(source, workers, timeout=600.0, log=print, kw=None, replaced=None):
    """source() -> (list of new anno ids to build, more_may_come: bool). Called whenever the queue runs dry.
    Successful builds of ids in `replaced` (a set, may grow) are appended to assets/rebuilt_ids.txt."""
    replaced = set() if replaced is None else replaced
    import multiprocessing as mp
    ctx = mp.get_context('forkserver')
    task_q, res_q = ctx.Queue(), ctx.Queue()
    kw = kw or {}
    procs = {}

    def spawn():
        p = ctx.Process(target=_worker, args=(task_q, res_q, kw), daemon=True)
        p.start()
        procs[p.pid] = [p, None, None]

    import signal

    def _term(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    for _ in range(workers):
        spawn()
    pending, inflight = deque(), 0
    more, last_src = True, 0.0
    n_done, n_fail, t0, last_print, last_index = 0, 0, time.time(), time.time(), time.time()
    reasons = defaultdict(int)
    buf = []
    interrupted = False
    try:
        while True:
            if not pending and more and inflight < workers and time.time() - last_src > 20:
                new, more = source()
                pending.extend(new)
                last_src = time.time()
                if new:
                    log(f'[src] +{len(new)} annos queued (more_may_come={more})')
            while pending and inflight < 2 * workers:
                task_q.put(pending.popleft())
                inflight += 1
            if not pending and not more and inflight == 0:
                break
            try:
                msg = res_q.get(timeout=1.0)
            except Exception:
                msg = None
            if msg is not None:
                kind, pid, a, payload = msg
                if kind == 'start':
                    if pid in procs:
                        procs[pid][1], procs[pid][2] = a, payload
                else:
                    inflight -= 1
                    if pid in procs:
                        procs[pid][1] = None
                    buf.append(payload)
                    n_done += 1
                    if payload.get('status') == 'ok' and a in replaced:
                        with open(ASSETS / 'rebuilt_ids.txt', 'a') as f:
                            f.write(f'{a}\n')
                    if payload.get('status') != 'ok':
                        n_fail += 1
                        reasons[payload.get('error', '?').split(':')[0]] += 1
            now = time.time()
            for pid, (p, a, ts) in list(procs.items()):
                dead = not p.is_alive()
                if a is not None and (dead or now - ts > timeout):
                    if not dead:
                        p.kill()
                    p.join(1)
                    del procs[pid]
                    inflight -= 1
                    why = 'timeout' if not dead else f'worker died (exit {p.exitcode})'
                    buf.append(dict(anno_id=a, status='failed', error=f'{why}', version=BUILD_VERSION))
                    n_done += 1
                    n_fail += 1
                    reasons[why.split(' (')[0]] += 1
                    spawn()
                elif dead:
                    del procs[pid]
                    spawn()
            if buf and (len(buf) >= 50 or now - last_print > 30):
                append_log(buf)
                buf = []
            if now - last_print > 30:
                rate = n_done / max(now - t0, 1e-9) * 60
                log(f'[{time.strftime("%H:%M:%S")}] done {n_done} fail {n_fail} queued {len(pending) + inflight} '
                    f'rate {rate:.0f}/min fails={dict(reasons)}')
                last_print = now
            if now - last_index > 120:
                append_log(buf)
                buf = []
                write_index()
                last_index = now
    except KeyboardInterrupt:
        interrupted = True
        log(f'[{time.strftime("%H:%M:%S")}] interrupted, flushing log')
    append_log(buf)
    for _ in procs:
        task_q.put(None)
    for p, _, _ in procs.values():
        if interrupted:
            p.kill()
        p.join(5)
        if p.is_alive():
            p.kill()
    write_index()
    log(f'[{time.strftime("%H:%M:%S")}] finished: done {n_done} fail {n_fail} in {time.time() - t0:.0f}s '
        f'fails={dict(reasons)}')
    return n_done, n_fail


# --------------------------------------------------------------------------------------------------
# MuJoCo check and QA
# --------------------------------------------------------------------------------------------------

def mjcf_for(assets, positions, quats=None):
    """MJCF with each asset as a free body of convex mesh geoms with the asset's mass properties."""
    meshes, bodies = [], []
    for k, (a, pos) in enumerate(zip(assets, positions)):
        q = (1, 0, 0, 0) if quats is None else quats[k]
        geoms = []
        for i in range(a.n_pieces):
            v, f = a.piece(i)
            meshes.append(f'<mesh name="m{k}_{i}" vertex="{" ".join(f"{x:.6g}" for x in v.ravel())}" '
                          f'face="{" ".join(str(int(x)) for x in f.ravel())}"/>')
            geoms.append(f'<geom type="mesh" mesh="m{k}_{i}" rgba="{(i * 0.37) % 1:.2f} .5 .7 1"/>')
        I = a.inertia
        bodies.append(
            f'<body name="b{k}" pos="{pos[0]} {pos[1]} {pos[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}"><freejoint/>'
            f'<inertial pos="{a.com[0]} {a.com[1]} {a.com[2]}" mass="{a.mass}" '
            f'fullinertia="{I[0, 0]} {I[1, 1]} {I[2, 2]} {I[0, 1]} {I[0, 2]} {I[1, 2]}"/>'
            + ''.join(geoms) + '</body>')
    return ('<mujoco><option timestep="0.002"/><compiler boundmass="1e-6" boundinertia="1e-10"/>'
            '<asset>' + ''.join(meshes) + '</asset><worldbody>'
            '<geom type="plane" size="10 10 .1" friction="0.8"/>' + ''.join(bodies) + '</worldbody></mujoco>')


def drop_test(asset, seconds=3.0, quat=None):
    """Compile, drop from 5 cm above the floor, simulate. Returns dict(rested, max_speed, z_final, ok)."""
    import mujoco
    z0 = -asset.bbox_min[2] + 0.05
    if quat is not None:
        z0 = np.linalg.norm(asset.bbox_max - asset.bbox_min) / 2 + 0.05
    m = mujoco.MjModel.from_xml_string(mjcf_for([asset], [(0, 0, z0)], None if quat is None else [quat]))
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, nstep=int(seconds / m.opt.timestep))
    speed = float(np.abs(d.qvel).max())
    pos = d.qpos[:3]
    ok = bool(np.all(np.isfinite(d.qpos)) and abs(pos[0]) < 2 and abs(pos[1]) < 2 and pos[2] > -0.05
              and pos[2] < z0 + 0.1)
    return dict(rested=speed < 0.05, max_speed=speed, z_final=float(pos[2]), ok=ok, ngeom=int(m.ngeom))


def cavity_test(asset, seconds=3.0, box_rel=0.2):
    """Drop a small box (side box_rel * smaller footprint side) from above the asset's AABB centre.
    Returns dict(inside: box bottom >= 30% of the object height below the rim, within the footprint, ...)."""
    import mujoco
    ext = asset.bbox_max - asset.bbox_min
    b = max(0.01, box_rel * min(ext[0], ext[1])) / 2
    z0 = -asset.bbox_min[2]
    top = z0 + asset.bbox_max[2]
    xml = mjcf_for([asset], [(0, 0, z0)]).replace(
        '</worldbody>', f'<body name="box" pos="0 0 {top + b + 0.02}"><freejoint/>'
        f'<geom type="box" size="{b} {b} {b}" density="500" rgba="1 .2 .2 1"/></body></worldbody>')
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, nstep=int(seconds / m.opt.timestep))
    bp = d.qpos[7:10]
    speed = float(np.abs(d.qvel[6:]).max())
    # inside: the box bottom sits at least 30% of the object height below the rim, within the footprint
    inside = bool(top - (bp[2] - b) >= 0.3 * ext[2] + 1e-4 and bp[2] - b < top
                  and abs(bp[0]) < ext[0] / 2 and abs(bp[1]) < ext[1] / 2 and bp[2] > 0)
    return dict(inside=inside, box_z=float(bp[2]), rim=float(top), depth=float(top - bp[2]), speed=speed,
                obj_moved=float(np.linalg.norm(d.qpos[:3] - (0, 0, z0))))


def cavity_report(categories, n=40, seed=0, log=print):
    """Fraction of assets per category for which a dropped box ends up inside below the rim."""
    import pandas as pd
    df = pd.read_csv(INDEX, dtype={'anno_id': str})
    df = df[df.status == 'ok']
    out = {}
    for cat in categories:
        sub = df[df.category == cat]
        ids = list(np.random.default_rng(seed).choice(sub.anno_id.values, size=min(n, len(sub)), replace=False))
        res = [(a, cavity_test(load_asset(a))) for a in ids]
        frac = float(np.mean([r['inside'] for _, r in res])) if res else float('nan')
        out[cat] = frac
        log(f'cavity {cat:12s} n={len(res):3d} box ends inside below rim: {frac:.0%}  '
            f'e.g. ' + ', '.join(f"{a}:{'in' if r['inside'] else 'out'}({r['depth']*100:.1f}cm)" for a, r in res[:6]))
    return out


def mjcheck(n, seed=0, log=print):
    import pandas as pd
    df = pd.read_csv(INDEX, dtype={'anno_id': str})
    df = df[df.status == 'ok']
    rng = np.random.default_rng(seed)
    ids = list(rng.choice(df.anno_id.values, size=min(n, len(df)), replace=False))
    bad, unrested = [], []
    for a in ids:
        asset = load_asset(a)
        try:
            r = drop_test(asset)
            r2 = drop_test(asset, quat=(np.cos(0.6), np.sin(0.6) * 0.6, np.sin(0.6) * 0.8, 0.0))
        except Exception as e:
            bad.append((a, f'compile: {e}'))
            continue
        if not (r['ok'] and r2['ok']):
            bad.append((a, f'exploded {r} {r2}'))
        elif not (r['rested'] and r2['rested']):
            unrested.append((a, asset.category, r['max_speed'], r2['max_speed']))
    log(f'mjcheck: {len(ids)} assets, {len(bad)} failed, {len(unrested)} still moving after 3 s')
    for b in bad[:20]:
        log('  BAD', b)
    for u in unrested[:20]:
        log('  moving', u)
    return ids, bad, unrested


def qa_sheet(ids, path, title='', root=None):
    """One contact sheet: for each asset, visual surface points coloured by part | collision pieces."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ncol = 6
    nrow = max(1, int(np.ceil(len(ids) * 2 / ncol)))
    fig = plt.figure(figsize=(ncol * 3.2, nrow * 3.4), dpi=70)
    cmap = plt.get_cmap('tab20')
    for k, a in enumerate(ids):
        asset = load_asset(a, root=root)
        lim = (asset.bbox_max - asset.bbox_min).max() / 2 * 1.05
        ax = fig.add_subplot(nrow, ncol, 2 * k + 1, projection='3d')
        ax.scatter(*asset.points.T, c=cmap(asset.point_part % 20), s=0.4, depthshade=False)
        ax.set_title(f'{a} {asset.category}\n{np.round(asset.bbox_max - asset.bbox_min, 2)} m', fontsize=8)
        ax2 = fig.add_subplot(nrow, ncol, 2 * k + 2, projection='3d')
        polys, cols = [], []
        for i in range(asset.n_pieces):
            v, f = asset.piece(i)
            polys.extend(v[f])
            cols.extend([cmap(i % 20)] * len(f))
        ax2.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=(0, 0, 0, 0.15), linewidths=0.2))
        ax2.set_title(f'{asset.n_pieces} pcs  {asset.mass:.2f} kg', fontsize=8)
        for x in (ax, ax2):
            x.set_xlim(-lim, lim); x.set_ylim(-lim, lim); x.set_zlim(-lim, lim)
            x.set_box_aspect((1, 1, 1))
            x.view_init(elev=28, azim=-60)
            x.set_xticks([]); x.set_yticks([]); x.set_zticks([])
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def qa_sheets(categories=None, n=12, seed=0, out=QA / 'assets', log=print):
    import pandas as pd
    df = pd.read_csv(INDEX, dtype={'anno_id': str})
    df = df[df.status == 'ok']
    cats = categories or sorted(df.category.unique())
    paths = []
    for cat in cats:
        sub = df[df.category == cat]
        if not len(sub):
            continue
        ids = list(np.random.default_rng(seed).choice(sub.anno_id.values, size=min(n, len(sub)), replace=False))
        p = qa_sheet(ids, out / f'{cat}.png',
                     f'{cat}: visual surface points (by part) | collision pieces  ({len(sub)} built)')
        paths.append(p)
        log(f'qa: wrote {p}')
    return paths


def _piece_volumes(asset):
    return float(sum(mass_properties([(v.astype(np.float64), f)], 1.0)[0] for v, f in asset.pieces()))


def _remass_one(a):
    try:
        asset = load_asset(a)
        density = CATEGORY_DENSITY.get(asset.category, DEFAULT_DENSITY)
        mass, com, inertia = mass_properties([(v.astype(np.float64), f) for v, f in asset.pieces()], density)
        if abs(mass - asset.mass) <= 1e-6 * max(mass, 1e-9):
            return a, None
        asset.mass, asset.com, asset.inertia = mass, com, inertia
        save_asset(asset)
        return a, (round(mass, 5), density)
    except Exception as e:
        return a, ('error', str(e))


def remass(workers=8, log=print):
    """Recompute mass/com/inertia of every built asset at the current CATEGORY_DENSITY (no geometry change)."""
    from concurrent.futures import ProcessPoolExecutor
    latest = read_log()
    ids = [a for a, r in latest.items() if r.get('status') == 'ok' and (ASSETS / f'{a}.npz').exists()]
    rows, n_err = [], 0
    with ProcessPoolExecutor(workers) as ex:
        for a, res in ex.map(_remass_one, ids, chunksize=64):
            if res is None:
                continue
            if res[0] == 'error':
                n_err += 1
                continue
            r = dict(latest[a])
            r['mass'], r['density'] = res
            rows.append(r)
    append_log(rows)
    write_index()
    log(f'remass: {len(ids)} assets, {len(rows)} updated, {n_err} errors')


def calibrate(log=print):
    """Suggest per-category densities so the median built mass matches TARGET_MEDIAN_MASS."""
    import pandas as pd
    df = pd.read_csv(INDEX, dtype={'anno_id': str})
    df = df[(df.status == 'ok') & ((df.version == BUILD_VERSION) | (df.n_unresolved == 0))]   # final geometry
    out = {}
    for cat, g in df.groupby('category'):
        dens = CATEGORY_DENSITY.get(cat, DEFAULT_DENSITY)
        vol = g.mass / dens   # mass was computed at the table density current at build time
        d = TARGET_MEDIAN_MASS.get(cat, 1.0) / float(np.median(vol))
        d = float(f'{d:.2g}')
        out[cat] = d
        log(f'{cat:18s} n={len(g):5d} median vol {np.median(vol) * 1e3:9.3f} L  density {dens:6.0f} -> {d:7.0f}  '
            f'(median mass {np.median(g.mass):.3g} -> {np.median(vol) * d:.3g} kg)')
    log('CATEGORY_DENSITY = ' + repr(out))
    return out


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None, help='build at most K new assets')
    ap.add_argument('--categories', nargs='*', default=None)
    ap.add_argument('--annos', nargs='*', default=None)
    ap.add_argument('--force', action='store_true', help='rebuild even if the npz exists')
    ap.add_argument('--retry-failed', action='store_true')
    ap.add_argument('--follow', action='store_true', help='keep rescanning until extraction has finished')
    ap.add_argument('--rebuild-concave', action='store_true',
                    help='only rebuild assets from an older BUILD_VERSION that had unresolved concave pieces')
    ap.add_argument('--upgrade', action='store_true',
                    help='build missing assets, then rebuild outdated ones as in --rebuild-concave')
    ap.add_argument('--no-coacd', action='store_true')
    ap.add_argument('--timeout', type=float, default=600.0)
    ap.add_argument('--qa', action='store_true')
    ap.add_argument('--qa-n', type=int, default=12)
    ap.add_argument('--mjcheck', type=int, default=0)
    ap.add_argument('--reindex', action='store_true')
    ap.add_argument('--cavity', nargs='*', default=None, help='box-drop cavity test for these categories')
    ap.add_argument('--remass', action='store_true', help='apply current CATEGORY_DENSITY to built assets')
    ap.add_argument('--calibrate', action='store_true', help='suggest densities from TARGET_MEDIAN_MASS')
    args = ap.parse_args(argv)

    def log(*a):
        print(*a, flush=True)

    if args.reindex:
        df = write_index()
        log(f'index: {len(df)} rows')
        return
    if args.remass:
        remass(args.workers)
        return
    if args.calibrate:
        calibrate()
        return
    if args.cavity is not None:
        cavity_report(args.cavity or ['Bowl', 'Mug', 'TrashCan', 'Vase', 'Bag', 'Hat'], n=args.qa_n)
        return
    if args.qa:
        qa_sheets(args.categories, n=args.qa_n)
        return
    if args.mjcheck:
        mjcheck(args.mjcheck)
        return

    os.environ.setdefault('OMP_NUM_THREADS', '1')
    ASSETS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    cats = set(args.categories) if args.categories else None
    known = {}
    queued = set()
    replaced = set()   # existing npz being rebuilt -> appended to rebuilt_ids.txt
    state = {'n': 0}

    def source():
        latest = read_log()
        if args.annos is not None:
            ready = {a: (anno_ready(PARTNET / a, extractor_running()) or '?') for a in args.annos}
            more = False
        else:
            scan_ready(known=known)
            ready = known
            more = args.follow and extractor_running()
        todo = []
        for a in round_robin(ready):
            if a in queued:
                continue
            if cats and ready[a] not in cats:
                continue
            r = latest.get(a)
            exists = (ASSETS / f'{a}.npz').exists()
            outdated = exists and (r is None or (r.get('status') == 'ok' and r.get('version', 0) < BUILD_VERSION
                                                 and r.get('n_unresolved', 0) > 0))
            if args.rebuild_concave:
                if not outdated:
                    continue
            elif not args.force:
                if exists and not (args.upgrade and outdated):
                    continue
                if r and r.get('status') == 'failed' and not args.retry_failed:
                    continue
            todo.append((exists, a))
        replaced.update(a for e, a in todo if e)
        todo = [a for _, a in sorted(todo, key=lambda t: t[0])]   # missing assets first (stable: round-robin kept)
        if args.limit is not None:
            todo = todo[:max(0, args.limit - state['n'])]
        state['n'] += len(todo)
        queued.update(todo)
        return todo, more and (args.limit is None or state['n'] < args.limit)

    log(f'[{time.strftime("%H:%M:%S")}] build_assets v{BUILD_VERSION}: workers={args.workers} '
        f'extracting={extractor_running()}')
    run_parallel(source, args.workers, timeout=args.timeout, log=log,
                 kw={'use_coacd': False} if args.no_coacd else {}, replaced=replaced)


if __name__ == '__main__':
    main()
