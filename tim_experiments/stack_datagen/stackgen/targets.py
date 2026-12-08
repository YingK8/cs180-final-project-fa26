"""Target shapes for the procedural stacker (planner.py): 2D masks in the view plane, optionally with a 3D volume.

A target lives in the vertical view plane: world x is horizontal, z is up, and the camera looks along +y.
Conventions match geometry.Silhouette: `mask[iz, ix]`, pixel centre = origin + (ix + .5, iz + .5) * pixel_size,
row 0 is the BOTTOM row (z = origin[1]); show with imshow(origin='lower').

Volumetric targets (stick_bug_3d, lying_figure, boxes_3d, mesh:<path>) also carry
  volume       (nx, ny, nz) bool occupancy, volume[ix, iy, iz], voxel centre = vorigin + (i + .5) * voxel
  vorigin      (3,) world (x, y, z) of the voxel grid corner; vorigin[2] = 0 (the floor)
  voxel        voxel edge (m)
  keep_volume  (nx, ny, nz) bool or None: space that must stay empty
and their `mask` / `keep_out` are the projections along y (the front view, same pixel size), so every 2D code
path, picture and metric works unchanged for them.

  mask      (H, W) bool   where material should be
  keep_out  (H, W) bool   hollows that must stay empty (or None)
  segments  list of dict(p0=(x, z), p1=(x, z), thickness=t, name=str) for stick-figure targets (or None);
            when given, `mask` is the union of the thick segments
  ground    the floor is z = 0; every builder puts the target's lowest material on it

Builders: tower, arch, stick_bug, hiding_spot, from_image; 3D: stick_bug_3d, lying_figure, boxes_3d,
volume_from_mesh. `save_preview(target, path)` writes a PNG (three views for a volumetric target).
Run `python -m stackgen.targets` to write previews of every built-in target to data/stackgen/builds/targets/.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .paths import DATA

BUILDS = DATA / 'builds'


@dataclass
class Target:
    name: str
    mask: np.ndarray                 # (H, W) bool, row 0 at the bottom
    origin: np.ndarray               # (2,) world (x, z) of the grid corner
    pixel_size: float                # metres per pixel
    keep_out: np.ndarray = None      # (H, W) bool or None
    segments: list = None            # [{'p0': (x, z), 'p1': (x, z), 'thickness': t, 'name': str}] or None
    params: dict = field(default_factory=dict)
    volume: np.ndarray = None        # (nx, ny, nz) bool or None (2D target)
    vorigin: np.ndarray = None       # (3,) world (x, y, z) of the voxel grid corner
    voxel: float = 0.0               # voxel edge (m)
    keep_volume: np.ndarray = None   # (nx, ny, nz) bool or None

    @property
    def is_volume(self):
        return self.volume is not None

    def bbox3(self):
        """(x0, x1, y0, y1, z0, z1) of the volume's material."""
        if self.volume is None or not self.volume.any():
            return (0.0,) * 6
        out = []
        for ax in range(3):
            idx = np.nonzero(self.volume.any(tuple(a for a in range(3) if a != ax)))[0]
            out += [self.vorigin[ax] + idx.min() * self.voxel, self.vorigin[ax] + (idx.max() + 1) * self.voxel]
        return tuple(float(v) for v in out)

    @property
    def longest_horizontal(self):
        """Longest horizontal extent (x or y) of the volume, else the 2D width."""
        if self.volume is None:
            return self.width
        b = self.bbox3()
        return max(b[1] - b[0], b[3] - b[2])

    @property
    def volume_m3(self):
        return float(self.volume.sum()) * self.voxel ** 3 if self.volume is not None else 0.0

    # -- grid helpers ----------------------------------------------------------------------------
    @property
    def shape(self):
        return self.mask.shape

    @property
    def xs(self):
        return self.origin[0] + (np.arange(self.mask.shape[1]) + 0.5) * self.pixel_size

    @property
    def zs(self):
        return self.origin[1] + (np.arange(self.mask.shape[0]) + 0.5) * self.pixel_size

    @property
    def extent(self):
        """(x0, x1, z0, z1) of the whole grid, for imshow."""
        H, W = self.mask.shape
        return (self.origin[0], self.origin[0] + W * self.pixel_size,
                self.origin[1], self.origin[1] + H * self.pixel_size)

    def bbox(self, which='mask'):
        """(x0, x1, z0, z1) of the material (or 'keep_out', or 'all')."""
        m = {'mask': self.mask, 'keep_out': self.keep_out_mask,
             'all': self.mask | self.keep_out_mask}[which]
        if not m.any():
            return (0.0, 0.0, 0.0, 0.0)
        iz, ix = np.nonzero(m)
        p = self.pixel_size
        return (self.origin[0] + ix.min() * p, self.origin[0] + (ix.max() + 1) * p,
                self.origin[1] + iz.min() * p, self.origin[1] + (iz.max() + 1) * p)

    @property
    def keep_out_mask(self):
        return self.keep_out if self.keep_out is not None else np.zeros_like(self.mask)

    @property
    def area(self):
        return float(self.mask.sum()) * self.pixel_size ** 2

    @property
    def width(self):
        b = self.bbox()
        return b[1] - b[0]

    @property
    def height(self):
        b = self.bbox()
        return b[3]

    # -- io ----------------------------------------------------------------------------------------
    def to_json(self):
        return dict(name=self.name, origin=[float(v) for v in self.origin], pixel_size=float(self.pixel_size),
                    shape=list(self.mask.shape), params=self.params,
                    segments=[dict(p0=list(map(float, s['p0'])), p1=list(map(float, s['p1'])),
                                   thickness=float(s['thickness']), name=s.get('name', ''))
                              for s in (self.segments or [])] or None,
                    area_m2=self.area, bbox=list(self.bbox()),
                    **(dict(volume=dict(shape=list(self.volume.shape), voxel=float(self.voxel),
                                        origin=[float(v) for v in self.vorigin], volume_m3=self.volume_m3,
                                        n_voxels=int(self.volume.sum()), bbox3=list(self.bbox3()),
                                        keep_voxels=int(self.keep_volume.sum()) if self.keep_volume is not None else 0))
                       if self.volume is not None else {}))

    def scaled(self, f):
        """The same shape f times larger (same pixels, pixel size and origin scaled; the floor stays at z = 0)."""
        f = float(f)
        segs = None
        if self.segments:
            segs = [dict(s, p0=tuple(f * np.asarray(s['p0'], float)), p1=tuple(f * np.asarray(s['p1'], float)),
                         thickness=f * float(s['thickness'])) for s in self.segments]
        params = dict(self.params)
        params['scaled_by'] = f * float(params.get('scaled_by', 1.0))
        return Target(self.name, self.mask.copy(), np.asarray(self.origin, float) * f, self.pixel_size * f,
                      None if self.keep_out is None else self.keep_out.copy(), segs, params,
                      None if self.volume is None else self.volume.copy(),
                      None if self.vorigin is None else np.asarray(self.vorigin, float) * f, self.voxel * f,
                      None if self.keep_volume is None else self.keep_volume.copy())

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {}
        if self.volume is not None:
            extra = dict(volume=self.volume, vorigin=np.asarray(self.vorigin, float), voxel=self.voxel,
                         keep_volume=self.keep_volume if self.keep_volume is not None else np.zeros(0, bool))
        np.savez_compressed(path.with_suffix('.npz'), mask=self.mask, keep_out=self.keep_out_mask,
                            origin=self.origin, pixel_size=self.pixel_size, **extra)
        path.with_suffix('.json').write_text(json.dumps(self.to_json(), indent=1))

    @staticmethod
    def load(path):
        path = Path(path)
        meta = json.loads(path.with_suffix('.json').read_text())
        with np.load(path.with_suffix('.npz')) as z:
            ko = z['keep_out'].astype(bool)
            vol = dict(volume=None, vorigin=None, voxel=0.0, keep_volume=None)
            if 'volume' in z.files:
                kv = z['keep_volume'].astype(bool)
                vol = dict(volume=z['volume'].astype(bool), vorigin=z['vorigin'], voxel=float(z['voxel']),
                           keep_volume=kv if kv.size and kv.any() else None)
            return Target(meta['name'], z['mask'].astype(bool), z['origin'], float(z['pixel_size']),
                          ko if ko.any() else None, meta.get('segments'), meta.get('params', {}), **vol)


# ------------------------------------------------------------------------------------------------
# rasterisation on a metre grid

def _grid(x0, x1, z1, pixel_size, pad=0.15):
    """Grid covering x in [x0, x1], z in [0, z1] with `pad` (fraction of the size) of margin on the sides
    and top; the bottom row starts exactly at z = 0 (the floor)."""
    w, h = x1 - x0, z1
    m = pad * max(w, h)
    ox = x0 - m
    W = int(np.ceil((w + 2 * m) / pixel_size))
    H = int(np.ceil((h + m) / pixel_size))
    return np.array([ox, 0.0]), (H, W)


def _centres(origin, shape, p):
    H, W = shape
    X = origin[0] + (np.arange(W) + 0.5) * p
    Z = origin[1] + (np.arange(H) + 0.5) * p
    return np.meshgrid(X, Z)               # (H, W) each


def rect_mask(origin, shape, p, x0, x1, z0, z1):
    X, Z = _centres(origin, shape, p)
    return (X >= x0) & (X < x1) & (Z >= z0) & (Z < z1)


def segment_mask(origin, shape, p, p0, p1, thickness):
    """Capsule of diameter `thickness` around segment p0-p1."""
    X, Z = _centres(origin, shape, p)
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    d = b - a
    L2 = max(float(d @ d), 1e-12)
    t = np.clip(((X - a[0]) * d[0] + (Z - a[1]) * d[1]) / L2, 0, 1)
    dist = np.hypot(X - (a[0] + t * d[0]), Z - (a[1] + t * d[1]))
    return dist <= thickness / 2


# ------------------------------------------------------------------------------------------------
# builders

def tower(height=5.0, width=0.8, pixel_size=None):
    """A plain column centred on x = 0, from the floor to `height`."""
    p = pixel_size or max(height, width) / 150
    origin, shape = _grid(-width / 2, width / 2, height, p, pad=0.25)
    mask = rect_mask(origin, shape, p, -width / 2, width / 2, 0, height)
    return Target('tower', mask, origin, p, None, None, dict(height=height, width=width))


def arch(width=1.8, height=1.4, pillar_width=0.45, lintel=0.35, pixel_size=None):
    """Two pillars and a lintel; keep_out is the opening under the lintel (needs a bridging object)."""
    p = pixel_size or max(width, height) / 150
    origin, shape = _grid(-width / 2, width / 2, height, p)
    x0, x1 = -width / 2, width / 2
    zl = height - lintel
    left = rect_mask(origin, shape, p, x0, x0 + pillar_width, 0, zl)
    right = rect_mask(origin, shape, p, x1 - pillar_width, x1, 0, zl)
    top = rect_mask(origin, shape, p, x0, x1, zl, height)
    hole = rect_mask(origin, shape, p, x0 + pillar_width, x1 - pillar_width, 0, zl)
    return Target('arch', left | right | top, origin, p, hole, None,
                  dict(width=width, height=height, pillar_width=pillar_width, lintel=lintel))


def stick_bug(length=2.4, body_z=0.7, body_t=0.14, leg_t=0.10, leg_angle_deg=14.0, antenna_len=0.75,
              antenna_t=0.07, antenna_deg=(18.0, 34.0), tail_len=0.0, head_r=0.0, under_keep_out=True,
              pixel_size=None):
    """Stylised stick insect in side view, drawn from segments (head toward +x).

    body: a long thin horizontal beam at height body_z (centre line); legs: three visible pairs, each pair
    an inverted V from an attachment point on the body down to the floor, leg_angle_deg from vertical
    (small angles keep them buildable as pillars); antennae: two thin lines from the head, angled up.
    keep_out (optional): the space under the body between the legs, so the body has to be raised on legs
    rather than sit on a block."""
    p = pixel_size or length / 200
    x_tail, x_head = -length / 2, length / 2
    zt = body_z
    segs = [dict(p0=(x_tail, zt), p1=(x_head, zt), thickness=body_t, name='body')]
    if tail_len > 0:
        segs.append(dict(p0=(x_tail - tail_len, zt + 0.02), p1=(x_tail, zt), thickness=body_t * 0.7, name='tail'))
    leg_bottom = 0.0
    spread = np.tan(np.radians(leg_angle_deg)) * (zt - body_t / 2 - leg_bottom)
    for k, xa in enumerate((-0.30 * length, 0.02 * length, 0.33 * length)):
        za = zt - body_t / 2
        for side, sgn in (('back', -1), ('front', 1)):
            xb = xa + sgn * spread
            # legs end on the floor: the foot of the capsule sits at z = leg_t / 2 so material starts at 0
            segs.append(dict(p0=(xa, za), p1=(xb, leg_t / 2), thickness=leg_t, name=f'leg{k}_{side}'))
    for j, ang in enumerate(antenna_deg):
        a = np.radians(ang)
        segs.append(dict(p0=(x_head, zt), p1=(x_head + antenna_len * np.cos(a), zt + antenna_len * np.sin(a)),
                         thickness=antenna_t, name=f'antenna{j}'))
    xs = [s['p0'][0] for s in segs] + [s['p1'][0] for s in segs]
    zs = [s['p0'][1] for s in segs] + [s['p1'][1] for s in segs]
    tmax = max(s['thickness'] for s in segs)
    origin, shape = _grid(min(xs) - tmax, max(xs) + tmax, max(zs) + tmax, p, pad=0.08)
    mask = np.zeros(shape, bool)
    for s in segs:
        mask |= segment_mask(origin, shape, p, s['p0'], s['p1'], s['thickness'])
    if head_r > 0:
        X, Z = _centres(origin, shape, p)
        mask |= np.hypot(X - x_head, Z - zt) <= head_r
    keep = None
    if under_keep_out:
        from scipy.ndimage import binary_dilation
        legs = np.zeros(shape, bool)
        for s in segs:
            if s['name'].startswith('leg'):
                legs |= segment_mask(origin, shape, p, s['p0'], s['p1'], s['thickness'])
        r = max(1, int(round(0.6 * leg_t / p)))
        legs = binary_dilation(legs, iterations=r)
        under = rect_mask(origin, shape, p, x_tail + 0.05 * length, x_head - 0.05 * length,
                          0, zt - body_t / 2 - 2 * p)
        keep = under & ~legs & ~mask
    return Target('stick_bug', mask, origin, p, keep, segs,
                  dict(length=length, body_z=body_z, body_t=body_t, leg_t=leg_t, leg_angle_deg=leg_angle_deg,
                       antenna_len=antenna_len, antenna_t=antenna_t, antenna_deg=list(antenna_deg)))


def hiding_spot(width=3.6, depth=2.0, shaft_x=(-1.0, -0.5), chamber_x1=0.35, chamber_h=0.6, lid_t=0.18,
                lid_over=0.15, pixel_size=None):
    """Side-view cutaway of the underground 'spider hole': a block of ground (x in +-width/2, z in
    [0, depth]) with a narrow vertical entrance shaft (x in shaft_x, from the surface down to the chamber)
    opening into a low horizontal chamber (from the shaft's left wall to chamber_x1, z in [0, chamber_h])
    where a person could lie; a small lid caps the shaft on the surface (lid_over past each side).

    mask = (block + lid) - (shaft + chamber); keep_out = shaft + chamber. The chamber roof right of the
    shaft is a cantilever anchored on the right part of the block (the chamber starts at the shaft's left
    wall, so the left part of the block is a plain column)."""
    p = pixel_size or max(width, depth) / 180
    x0, x1 = -width / 2, width / 2
    s0, s1 = shaft_x
    origin, shape = _grid(x0, x1, depth + lid_t, p, pad=0.1)
    block = rect_mask(origin, shape, p, x0, x1, 0, depth)
    chamber = rect_mask(origin, shape, p, s0, chamber_x1, 0, chamber_h)
    shaft = rect_mask(origin, shape, p, s0, s1, chamber_h - p, depth)
    lid = rect_mask(origin, shape, p, s0 - lid_over, s1 + lid_over, depth, depth + lid_t)
    hollow = chamber | shaft
    return Target('hiding_spot', (block | lid) & ~hollow, origin, p, hollow, None,
                  dict(width=width, depth=depth, shaft_x=list(shaft_x), chamber_x1=chamber_x1,
                       chamber_h=chamber_h, lid_t=lid_t, lid_over=lid_over))


def from_image(path, height_m, threshold=0.5, invert=None, fill_holes=False, red_keep_out=False,
               pixel_size=None, name=None, keep_out_under=False, keep_margin=0.03):
    """Threshold any image into a target of total height `height_m` (metres), standing on the floor and
    centred on x = 0. Material = dark pixels (auto-inverted when most of the image is dark, or force with
    invert=True/False). fill_holes fills closed outlines (for line drawings). red_keep_out: strongly red
    pixels become keep_out (hollows) instead of material. keep_out_under: empty pixels with material above
    them in the same column and on both sides in the same row (arch openings, the gaps between legs, not the
    open space under an overhang) become keep_out, except within keep_margin x max(width, height) of material
    (tolerance for coarse objects)."""
    from PIL import Image
    from scipy.ndimage import binary_dilation, binary_fill_holes, zoom

    im = np.asarray(Image.open(path).convert('RGB'), float) / 255.0
    gray = im.mean(2)
    red = (im[..., 0] > 0.6) & (im[..., 1] < 0.4) & (im[..., 2] < 0.4)
    mat = gray < threshold
    if invert is None:                     # background = what dominates the top/left/right borders
        border = np.concatenate([mat[0], mat[:, 0], mat[:, -1]])
        invert = border.mean() > 0.5
    if invert:
        mat = ~mat
    if red_keep_out:
        mat &= ~red
    if fill_holes:
        filled = binary_fill_holes(mat | red if red_keep_out else mat)
        ko = (filled & red) if red_keep_out else None
        mat = filled & ~red if red_keep_out else filled
    else:
        ko = red if red_keep_out else None
    allm = mat | (ko if ko is not None else False)
    if not allm.any():
        raise ValueError(f'{path}: no material after thresholding')
    r, c = np.nonzero(allm)
    sl = (slice(r.min(), r.max() + 1), slice(c.min(), c.max() + 1))
    mat = mat[sl][::-1]                    # image rows go down; target rows go up
    ko = ko[sl][::-1] if ko is not None else None
    h_px, w_px = mat.shape
    src_p = height_m / h_px
    p = pixel_size or max(height_m, w_px * src_p) / 160
    f = src_p / p
    mat = zoom(mat.astype(float), f, order=1) > 0.5
    ko = zoom(ko.astype(float), f, order=1) > 0.5 if ko is not None else None
    w = mat.shape[1] * p
    origin, shape = _grid(-w / 2, w / 2, mat.shape[0] * p, p, pad=0.12)
    off_x = int(round((-w / 2 - origin[0]) / p))
    M = np.zeros(shape, bool)
    K = np.zeros(shape, bool)
    hh, ww = min(mat.shape[0], shape[0]), min(mat.shape[1], shape[1] - off_x)
    M[:hh, off_x:off_x + ww] = mat[:hh, :ww]
    if ko is not None:
        K[:hh, off_x:off_x + ww] = ko[:hh, :ww]
    if keep_out_under:
        above = np.flip(np.logical_or.accumulate(np.flip(M, 0), 0), 0)     # material at this row or higher
        left = np.logical_or.accumulate(M, 1)
        right = np.flip(np.logical_or.accumulate(np.flip(M, 1), 1), 1)
        d = max(1, int(round(keep_margin * max(M.shape))))
        near = binary_dilation(M, iterations=d)
        K |= above & left & right & ~M & ~near
    stem = Path(path).stem
    if name is None:
        name = Path(path).parent.name if stem in ('target', 'target_simplified') else stem
    return Target(name, M, origin, p, K if K.any() else None, None,
                  dict(image=str(path), height_m=height_m, threshold=threshold, invert=bool(invert),
                       keep_out_under=bool(keep_out_under), keep_margin=keep_margin))


# ------------------------------------------------------------------------------------------------
# volumetric targets: occupancy on a world-aligned voxel grid (z up, floor at z = 0)

def from_volume(name, occ, vorigin, voxel, keep=None, params=None, segments3d=None):
    """Target from an occupancy volume: the 2D mask / keep_out are its projections along y (front view)."""
    occ = np.asarray(occ, bool)
    vorigin = np.asarray(vorigin, float)
    mask = occ.any(1).T.copy()                       # (nz, nx), row 0 at the bottom
    ko = None
    if keep is not None and np.asarray(keep).any():
        keep = np.asarray(keep, bool)
        ko = keep.any(1).T & ~mask
        ko = ko if ko.any() else None
    else:
        keep = None
    p = dict(params or {})
    if segments3d:
        p['segments3d'] = segments3d
    return Target(name, mask, np.array([vorigin[0], vorigin[2]]), float(voxel), ko, None, p, occ, vorigin,
                  float(voxel), keep)


def _vgrid(lo, hi, voxel, pad=0.08):
    """Voxel grid covering the box lo..hi (x, y, z) with a margin of pad x the largest size on the sides and
    the top; the bottom layer starts exactly at z = 0."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    m = pad * float((hi - lo).max())
    o = np.array([lo[0] - m, lo[1] - m, 0.0])
    top = np.array([hi[0] + m, hi[1] + m, hi[2] + m])
    shape = tuple(int(np.ceil((top[k] - o[k]) / voxel)) for k in range(3))
    return o, shape


class _Raster3:
    """Accumulates primitives (capsules, spheres, ellipsoids, boxes) into an occupancy grid."""

    def __init__(self, o, shape, v):
        self.o, self.shape, self.v = np.asarray(o, float), shape, float(v)
        self.occ = np.zeros(shape, bool)

    def _sub(self, lo, hi):
        i0 = np.clip(np.floor((np.asarray(lo) - self.o) / self.v).astype(int), 0, self.shape)
        i1 = np.clip(np.ceil((np.asarray(hi) - self.o) / self.v).astype(int) + 1, 0, self.shape)
        sl = tuple(slice(a, b) for a, b in zip(i0, i1))
        axes = [self.o[k] + (np.arange(i0[k], i1[k]) + 0.5) * self.v for k in range(3)]
        X, Y, Z = np.meshgrid(*axes, indexing='ij')
        return sl, X, Y, Z

    def capsule(self, a, b, d):
        a, b, r = np.asarray(a, float), np.asarray(b, float), d / 2
        sl, X, Y, Z = self._sub(np.minimum(a, b) - r, np.maximum(a, b) + r)
        if X.size == 0:
            return
        P = np.stack([X, Y, Z], -1) - a
        ab = b - a
        t = np.clip(P @ ab / max(float(ab @ ab), 1e-12), 0, 1)
        dist = np.linalg.norm(P - t[..., None] * ab, axis=-1)
        self.occ[sl] |= dist <= r

    def ellipsoid(self, c, semi):
        c, semi = np.asarray(c, float), np.asarray(semi, float)
        sl, X, Y, Z = self._sub(c - semi, c + semi)
        if X.size == 0:
            return
        self.occ[sl] |= ((X - c[0]) / semi[0]) ** 2 + ((Y - c[1]) / semi[1]) ** 2 + ((Z - c[2]) / semi[2]) ** 2 <= 1

    def box(self, lo, hi):
        sl, X, Y, Z = self._sub(lo, hi)
        if X.size == 0:
            return
        self.occ[sl] |= (X >= lo[0]) & (X < hi[0]) & (Y >= lo[1]) & (Y < hi[1]) & (Z >= lo[2]) & (Z < hi[2])


def _drop_to_floor(occ, keep=None):
    """Shift the occupancy down so that its lowest layer is z = 0 (layer 0)."""
    zs = np.nonzero(occ.any((0, 1)))[0]
    if len(zs) and zs[0] > 0:
        k = int(zs[0])
        occ = np.concatenate([occ[:, :, k:], np.zeros(occ.shape[:2] + (k,), bool)], 2)
        if keep is not None:
            keep = np.concatenate([keep[:, :, k:], np.zeros(keep.shape[:2] + (k,), bool)], 2)
    return occ, keep


def stick_bug_3d(length=1.6, body_z=0.28, body_t=0.12, leg_t=0.10, leg_reach=0.20,
                 attach_x=(0.25, 0.02, -0.22), feet_x=(0.33, 0.02, -0.32), knees=True, head_r=0.065,
                 antenna_len=0.40, antenna_t=0.06, antenna_deg=12.0, antenna_spread_deg=14.0, raised_front_legs=False,
                 keep_under=False, voxel=None):
    """Stick insect as a skeleton of capsules (head toward +x, body along x at y = 0).

    body: a horizontal capsule of diameter body_t at height body_z (centre line), from -length/2 to +length/2,
    with a small head sphere at the front; legs: three pairs (front, middle, hind), splayed sideways (+-leg_reach
    in y) and fore / aft (from the body at attach_x[k] x length to the foot at feet_x[k] x length), diameter
    leg_t. knees=True (default): the insect's bent leg, a horizontal femur from the underside of the body out to
    the knee and a vertical tibia from the floor up to the underside of the femur. The femurs form a layer just
    under the body (legs attach under the thorax), so the target is buildable in courses: a column under each
    knee, an item across each pair of columns (the femurs), long items along x from pair to pair (the body);
    knees=False: one straight slanted capsule from the body to the foot (a stair of items, rarely buildable
    beyond a course or two). antennae: two capsules from the head, forward,
    antenna_deg up and +-antenna_spread_deg to the sides (they are cantilevers: stacking cannot make them).
    raised_front_legs: the classic pose, the front pair stretched forward beside the antennae instead of
    standing. The thicknesses are deliberately fat (about one item wide) so real items can make the limbs.
    keep_under: the open space under the body between the legs (below the femur layer, inside the leg columns,
    a leg_t / 2 margin off the material) is keep-out, so the body may not stand on posts of its own.
    All lengths in metres; voxel defaults to length / 120."""
    L = float(length)
    v = float(voxel or L / 120)
    segs = []
    xt, xh = -L / 2, L / 2
    segs.append(dict(name='body', a=(xt, 0.0, body_z), b=(xh - head_r, 0.0, body_z), d=body_t))
    for k, (fa, ff) in enumerate(zip(attach_x, feet_x)):
        for sgn, side in ((1, 'left'), (-1, 'right')):
            a = (fa * L, sgn * 0.25 * body_t, body_z)
            if k == 0 and raised_front_legs:
                b = (xh + 0.35 * L, sgn * 0.6 * leg_reach, body_z + 0.15 * L * np.tan(np.radians(10)))
                segs.append(dict(name=f'leg{k}_{side}', a=a, b=b, d=leg_t))
            elif knees:
                # femur layer under the body (slight overlap), tibia column ending under the femur layer, so each
                # course rests on the one below: columns, then an item across each pair, then the body on those
                zf = body_z - 0.5 * body_t - 0.4 * leg_t
                segs.append(dict(name=f'femur{k}_{side}', a=(fa * L, sgn * 0.25 * body_t, zf),
                                 b=(ff * L, sgn * leg_reach, zf), d=leg_t))
                segs.append(dict(name=f'tibia{k}_{side}', a=(ff * L, sgn * leg_reach, max(zf - leg_t, leg_t / 2)),
                                 b=(ff * L, sgn * leg_reach, leg_t / 2), d=leg_t))
            else:
                b = (ff * L, sgn * leg_reach, leg_t / 2)
                segs.append(dict(name=f'leg{k}_{side}', a=a, b=b, d=leg_t))
    for sgn, side in ((1, 'left'), (-1, 'right')):
        e, az = np.radians(antenna_deg), np.radians(antenna_spread_deg)
        a = np.array([xh, 0.0, body_z + 0.3 * head_r])
        b = a + antenna_len * np.array([np.cos(e) * np.cos(az), sgn * np.cos(e) * np.sin(az), np.sin(e)])
        segs.append(dict(name=f'antenna_{side}', a=tuple(a), b=tuple(b), d=antenna_t))
    pts = np.array([s['a'] for s in segs] + [s['b'] for s in segs])
    r = max(s['d'] for s in segs) / 2 + head_r
    o, shape = _vgrid(pts.min(0) - r, pts.max(0) + r, v)
    R = _Raster3(o, shape, v)
    for s in segs:
        R.capsule(s['a'], s['b'], s['d'])
    R.ellipsoid((xh - head_r, 0.0, body_z), (head_r * 1.3, head_r, head_r))
    keep = None
    if keep_under:
        from scipy.ndimage import binary_dilation
        X, Y, Z = (o[k] + (np.arange(shape[k]) + 0.5) * v for k in range(3))
        zf = body_z - 0.5 * body_t - 0.4 * leg_t if knees else body_z - 0.5 * body_t
        m = 0.5 * leg_t
        keep = ((X[:, None, None] >= xt) & (X[:, None, None] <= xh - head_r)
                & (np.abs(Y)[None, :, None] <= leg_reach - 0.5 * leg_t - m)
                & (Z[None, None, :] <= zf - 0.5 * leg_t - m))
        keep &= ~binary_dilation(R.occ, iterations=max(1, int(round(m / v))))
    occ, keep = _drop_to_floor(R.occ, keep)
    segs3 = [dict(name=s['name'], p0=[float(x) for x in s['a']], p1=[float(x) for x in s['b']], thickness=float(s['d']))
             for s in segs]
    return from_volume('stick_bug_3d', occ, o, v, keep,
                       dict(length=L, body_z=body_z, body_t=body_t, leg_t=leg_t, leg_reach=leg_reach,
                            attach_x=list(attach_x), feet_x=list(feet_x), knees=bool(knees), head_r=head_r,
                            antenna_len=antenna_len,
                            antenna_t=antenna_t, antenna_deg=antenna_deg, antenna_spread_deg=antenna_spread_deg,
                            raised_front_legs=bool(raised_front_legs), keep_under=bool(keep_under), voxel=v), segs3)


def lying_figure(length=1.7, limb_t=0.12, torso_w=0.40, torso_t=0.22, head_r=0.11, arm_angle_deg=14.0,
                 leg_angle_deg=5.0, bent_knees=False, knee_h=0.38, feet_up=True, voxel=None):
    """A generic mannequin lying on its back on the floor, head toward +x, centred on y = 0 (a pictogram, not a
    likeness): head (sphere), neck, torso and pelvis (ellipsoids), two arms slightly away from the body
    (arm_angle_deg), two legs slightly apart (leg_angle_deg), feet pointing up; optional bent knees (knee_h
    high). Every size is given for length = 1.7 m and scales with `length`; limbs are fattened (limb_t ~ an
    item's width) so real items can make them. voxel defaults to length / 120."""
    f = float(length) / 1.7
    L = 1.7
    v = float(voxel or length / 120)
    leg_t = 1.15 * limb_t
    x_head = L / 2 - head_r
    x_sh = L / 2 - 0.27                                # shoulders
    x_w = x_sh - 0.48                                  # waist
    x_hip = x_w - 0.12
    x_ank = -L / 2 + 0.09
    prims = []                                         # (kind, args) in the 1.7 m frame
    prims.append(('ellipsoid', (x_head, 0.0, head_r), (head_r * 1.08, head_r * 0.9, head_r)))
    prims.append(('capsule', (x_head - 0.6 * head_r, 0.0, 0.07), (x_sh, 0.0, 0.08), 0.11))
    prims.append(('ellipsoid', (0.5 * (x_sh + x_w), 0.0, torso_t / 2), (0.5 * (x_sh - x_w) + 0.03, torso_w / 2,
                                                                         torso_t / 2)))
    prims.append(('ellipsoid', (x_hip + 0.04, 0.0, 0.10), (0.15, 0.85 * torso_w / 2, 0.10)))
    arm_len = 0.62
    for sgn in (1, -1):
        ya = sgn * (torso_w / 2 + 0.01)
        a = np.array([x_sh - 0.04, ya, limb_t / 2])
        ang = np.radians(arm_angle_deg)
        b = a + arm_len * np.array([-np.cos(ang), sgn * np.sin(ang), 0.0])
        prims.append(('capsule', tuple(a), tuple(b), limb_t))
        prims.append(('ellipsoid', tuple(b + np.array([-0.06, 0, 0])), (0.09, 0.055, limb_t / 2)))   # hand
        yh = sgn * 0.10
        ang = np.radians(leg_angle_deg)
        hip = np.array([x_hip, yh, leg_t / 2])
        if bent_knees:
            ank = np.array([x_ank + 0.22, yh + sgn * 0.85 * np.sin(ang), leg_t / 2])
            knee = np.array([0.5 * (hip[0] + ank[0]), 0.5 * (hip[1] + ank[1]), knee_h])
            prims.append(('capsule', tuple(hip), tuple(knee), leg_t))
            prims.append(('capsule', tuple(knee), tuple(ank), 0.9 * leg_t))
        else:
            ank = np.array([x_ank, yh + sgn * (hip[0] - x_ank) * np.tan(ang), leg_t / 2])
            prims.append(('capsule', tuple(hip), tuple(ank), leg_t))
        if feet_up:
            prims.append(('capsule', tuple(ank + np.array([-0.02, 0, 0])), tuple(ank + np.array([-0.05, 0, 0.17])),
                          0.09))
        else:
            prims.append(('capsule', tuple(ank), tuple(ank + np.array([-0.18, 0, 0])), 0.09))
    pts = []
    for p in prims:
        if p[0] == 'capsule':
            pts += [np.asarray(p[1]) * f, np.asarray(p[2]) * f]
        else:
            pts += [np.asarray(p[1]) * f - np.asarray(p[2]) * f, np.asarray(p[1]) * f + np.asarray(p[2]) * f]
    pts = np.array(pts)
    o, shape = _vgrid(pts.min(0) - 0.1 * f, pts.max(0) + 0.1 * f, v)
    R = _Raster3(o, shape, v)
    for p in prims:
        if p[0] == 'capsule':
            R.capsule(np.asarray(p[1]) * f, np.asarray(p[2]) * f, p[3] * f)
        else:
            R.ellipsoid(np.asarray(p[1]) * f, np.asarray(p[2]) * f)
    occ, _ = _drop_to_floor(R.occ)
    return from_volume('lying_figure', occ, o, v, None,
                       dict(length=float(length), limb_t=limb_t, torso_w=torso_w, torso_t=torso_t, head_r=head_r,
                            arm_angle_deg=arm_angle_deg, leg_angle_deg=leg_angle_deg, bent_knees=bool(bent_knees),
                            knee_h=knee_h, feet_up=bool(feet_up), voxel=v))


def boxes_3d(boxes=((-0.25, 0.25, -0.05, 0.05, 0.0, 0.2), (0.15, 0.25, 0.05, 0.25, 0.0, 0.2)), keep=(), voxel=None):
    """Union of axis-aligned boxes [x0, x1, y0, y1, z0, z1] (default: an L-shaped block 0.5 x 0.3 x 0.2 m),
    keep: boxes that must stay empty. For tests and simple volumes."""
    B = np.array(boxes, float).reshape(-1, 6)
    lo, hi = B[:, [0, 2, 4]].min(0), B[:, [1, 3, 5]].max(0)
    v = float(voxel or max(float((hi - lo).max()) / 60, 0.005))
    o, shape = _vgrid(lo, hi, v, pad=0.15)
    R = _Raster3(o, shape, v)
    for b in B:
        R.box(b[[0, 2, 4]], b[[1, 3, 5]])
    K = None
    if len(keep):
        RK = _Raster3(o, shape, v)
        for b in np.array(keep, float).reshape(-1, 6):
            RK.box(b[[0, 2, 4]], b[[1, 3, 5]])
        K = RK.occ & ~R.occ
    return from_volume('boxes_3d', R.occ, o, v, K, dict(boxes=B.tolist(), keep=np.array(keep).tolist(), voxel=v))


def volume_from_mesh(path, longest_m=1.6, thicken_m=0.0, up='y', yaw_deg=0.0, voxel=None, name=None):
    """Any 3D model (anything trimesh loads: .glb, .obj, .stl, ...) as a reference volume.

    up: the model's up axis ('y' for glTF, 'z', 'x', or '-y' ...), turned to +z; yaw_deg: then rotate about z;
    scaled so its longest HORIZONTAL extent (x or y) is longest_m; centred on x = y = 0 and dropped on the
    floor (lowest material at z = 0). Voxelised robustly (watertight or not): surface samples marked on the
    grid, closed (dilate, fill enclosed cavities, erode, union with the surface), then thickened: every voxel
    within thicken_m of the material is added (each limb grows by thicken_m on every side, so a thin leg
    ends up about 2 x thicken_m thick). voxel defaults to longest_m / 120."""
    import trimesh
    from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, distance_transform_edt

    m = trimesh.load(str(path), force='mesh')
    Vt = np.asarray(m.vertices, float)
    F = np.asarray(m.faces, int)
    axes = {'x': 0, 'y': 1, 'z': 2}
    sign = -1.0 if str(up).startswith('-') else 1.0
    ua = axes[str(up).lstrip('+-')]
    # rotation taking the up axis to +z (right-handed)
    if ua == 2:
        R = np.eye(3) * np.array([sign, 1, sign]) if sign < 0 else np.eye(3)
    elif ua == 1:
        R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float) if sign > 0 else np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    else:
        R = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float) if sign > 0 else np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    c, s_ = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    V = Vt @ (Rz @ R).T
    lo, hi = V.min(0), V.max(0)
    sc = float(longest_m) / max(hi[0] - lo[0], hi[1] - lo[1], 1e-9)
    V = (V - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])) * sc
    v = float(voxel or longest_m / 120)
    lo, hi = V.min(0), V.max(0)
    margin = thicken_m + 3 * v
    o = np.array([lo[0] - margin, lo[1] - margin, lo[2] - margin])
    shape = tuple(int(np.ceil((hi[k] + margin - o[k]) / v)) + 1 for k in range(3))
    mesh = trimesh.Trimesh(V, F, process=False)
    n = int(min(6e6, max(2e4, mesh.area / (0.35 * v) ** 2)))
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=0)
    pts = np.concatenate([pts, V])
    idx = np.clip(np.floor((pts - o) / v).astype(int), 0, np.array(shape) - 1)
    surf = np.zeros(shape, bool)
    surf[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    occ = binary_erosion(binary_fill_holes(binary_dilation(surf, iterations=1)), iterations=1) | surf
    if thicken_m > 0:
        occ = distance_transform_edt(~occ) * v <= thicken_m
    # floor: material may not go below z = 0 (the grid corner o[2] sits below the lowest material)
    occ, _ = _drop_to_floor(occ)
    o = np.array([o[0], o[1], 0.0])
    zs = np.nonzero(occ.any((0, 1)))[0]
    occ = occ[:, :, :int(zs[-1]) + 1 + max(2, int(0.08 * len(zs)))] if len(zs) else occ
    nm = name or Path(str(path)).stem
    return from_volume(nm, occ, o, v, None, dict(mesh=str(path), longest_m=float(longest_m), thicken_m=float(thicken_m),
                                                 up=str(up), yaw_deg=float(yaw_deg), voxel=v, n_faces=int(len(F))))


BUILTIN = dict(tower=tower, arch=arch, stick_bug=stick_bug, hiding_spot=hiding_spot, stick_bug_3d=stick_bug_3d,
               lying_figure=lying_figure, boxes_3d=boxes_3d)


def make_target(spec, **kw):
    """'tower' | 'arch' | 'stick_bug' | 'hiding_spot' | 'stick_bug_3d' | 'lying_figure' | 'boxes_3d' |
    'image:<path>' (kw: height_m, ...) | 'mesh:<path>' (kw: longest_m, thicken_m, up, yaw_deg, voxel) | a saved
    target path (.json/.npz) -> Target."""
    if isinstance(spec, Target):
        return spec
    if spec in BUILTIN:
        return BUILTIN[spec](**kw)
    if spec.startswith('image:'):
        kw.setdefault('height_m', 2.0)
        return from_image(spec[6:], **kw)
    if spec.startswith('mesh:'):
        return volume_from_mesh(spec[5:], **kw)
    if Path(spec).with_suffix('.json').exists():
        return Target.load(spec)
    raise ValueError(f'unknown target {spec!r}')


# ------------------------------------------------------------------------------------------------
# preview

def save_preview(t, path, title=None):
    if t.volume is not None:
        return save_preview_3d(t, path, title)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7 * t.shape[0] / max(t.shape[1], 1) * 0.9 + 1.0))
    rgb = np.ones(t.shape + (3,))
    rgb[t.mask] = (0.35, 0.35, 0.38)
    if t.keep_out is not None:
        rgb[t.keep_out] = (1.0, 0.82, 0.82)
    ax.imshow(rgb, origin='lower', extent=t.extent, interpolation='nearest')
    if t.keep_out is not None and t.keep_out.any():
        ax.contour(t.xs, t.zs, t.keep_out.astype(float), levels=[0.5], colors='r', linewidths=1.5)
    for s in t.segments or []:
        ax.plot([s['p0'][0], s['p1'][0]], [s['p0'][1], s['p1'][1]], '-', color=(0.2, 0.5, 1.0), lw=1)
    ax.axhline(0, color='k', lw=1.5)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('z (m)')
    ax.set_title(title or f'{t.name}: {t.area:.2f} m^2 material'
                 + (f', {t.keep_out.sum() * t.pixel_size ** 2:.2f} m^2 keep-out (red)' if t.keep_out is not None else ''),
                 fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def save_preview_3d(t, path, title=None):
    """Three projections of a volumetric target: front (x-z, camera along +y), side (y-z, camera along -x) and
    top (x-y); darker = more material along the view direction; keep-out in pink."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    V, o, v = t.volume, np.asarray(t.vorigin, float), t.voxel
    K = t.keep_volume
    nx, ny, nz = V.shape
    ext = {'x': (o[0], o[0] + nx * v), 'y': (o[1], o[1] + ny * v), 'z': (o[2], o[2] + nz * v)}
    panels = [('front (x-z)', 1, ('x', 'z')), ('side (y-z, from +x)', 0, ('y', 'z')), ('top (x-y)', 2, ('x', 'y'))]
    wx, wy, wz = nx * v, ny * v, nz * v
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[wx, wy, wx]))
    for ax, (ttl, axis, (ha, va)) in zip(axs, panels):
        d = V.sum(axis).astype(float)                  # depth of material along the view direction
        img = d.T if axis != 2 else d.T                # rows = vertical axis
        rgb = np.ones(img.shape + (3,))
        if img.max() > 0:
            g = 0.75 - 0.55 * np.clip(img / max(np.percentile(img[img > 0], 95), 1), 0, 1)
            rgb[img > 0] = np.stack([g, g, g + 0.03], -1)[img > 0]
        if K is not None:
            kp = K.any(axis).T & (img == 0)
            rgb[kp] = (1.0, 0.85, 0.85)
        ax.imshow(rgb, origin='lower', extent=ext[ha] + ext[va], interpolation='nearest')
        if va == 'z':
            ax.axhline(0, color='k', lw=1.5)
        ax.set_aspect('equal')
        ax.set_xlabel(f'{ha} (m)')
        ax.set_ylabel(f'{va} (m)')
        ax.set_title(ttl, fontsize=9)
    b = t.bbox3()
    fig.suptitle(title or f'{t.name}: {b[1] - b[0]:.2f} x {b[3] - b[2]:.2f} x {b[5]:.2f} m, {t.volume_m3 * 1000:.1f} '
                 f'litres, voxel {v * 100:.1f} cm', fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    out = BUILDS / 'targets'
    for name, fn in BUILTIN.items():
        t = fn()
        save_preview(t, out / f'{name}.png')
        t.save(out / name)
        print(name, t.shape, f'{t.pixel_size * 100:.1f} cm/px', f'area {t.area:.2f} m2', 'bbox', np.round(t.bbox(), 2))


if __name__ == '__main__':
    main()
