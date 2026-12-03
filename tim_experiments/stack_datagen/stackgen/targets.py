"""2D target shapes for the procedural stacker (planner.py).

A target lives in the vertical view plane: world x is horizontal, z is up, and the camera looks along +y.
Conventions match geometry.Silhouette: `mask[iz, ix]`, pixel centre = origin + (ix + .5, iz + .5) * pixel_size,
row 0 is the BOTTOM row (z = origin[1]); show with imshow(origin='lower').

  mask      (H, W) bool   where material should be
  keep_out  (H, W) bool   hollows that must stay empty (or None)
  segments  list of dict(p0=(x, z), p1=(x, z), thickness=t, name=str) for stick-figure targets (or None);
            when given, `mask` is the union of the thick segments
  ground    the floor is z = 0; every builder puts the target's lowest material on it

Builders: tower, arch, stick_bug, hiding_spot, from_image. `save_preview(target, path)` writes a PNG.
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
                    area_m2=self.area, bbox=list(self.bbox()))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix('.npz'), mask=self.mask, keep_out=self.keep_out_mask,
                            origin=self.origin, pixel_size=self.pixel_size)
        path.with_suffix('.json').write_text(json.dumps(self.to_json(), indent=1))

    @staticmethod
    def load(path):
        path = Path(path)
        meta = json.loads(path.with_suffix('.json').read_text())
        with np.load(path.with_suffix('.npz')) as z:
            ko = z['keep_out'].astype(bool)
            return Target(meta['name'], z['mask'].astype(bool), z['origin'], float(z['pixel_size']),
                          ko if ko.any() else None, meta.get('segments'), meta.get('params', {}))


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


BUILTIN = dict(tower=tower, arch=arch, stick_bug=stick_bug, hiding_spot=hiding_spot)


def make_target(spec, **kw):
    """'tower' | 'arch' | 'stick_bug' | 'hiding_spot' | 'image:<path>' (kw: height_m, ...) | a saved
    target path (.json/.npz) -> Target."""
    if isinstance(spec, Target):
        return spec
    if spec in BUILTIN:
        return BUILTIN[spec](**kw)
    if spec.startswith('image:'):
        kw.setdefault('height_m', 2.0)
        return from_image(spec[6:], **kw)
    if Path(spec).with_suffix('.json').exists():
        return Target.load(spec)
    raise ValueError(f'unknown target {spec!r}')


# ------------------------------------------------------------------------------------------------
# preview

def save_preview(t, path, title=None):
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


def main():
    out = BUILDS / 'targets'
    for name, fn in BUILTIN.items():
        t = fn()
        save_preview(t, out / f'{name}.png')
        t.save(out / name)
        print(name, t.shape, f'{t.pixel_size * 100:.1f} cm/px', f'area {t.area:.2f} m2', 'bbox', np.round(t.bbox(), 2))


if __name__ == '__main__':
    main()
