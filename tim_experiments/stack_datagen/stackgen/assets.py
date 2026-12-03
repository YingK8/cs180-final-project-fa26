"""Asset contract shared by every stackgen module. See SPEC.md."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .paths import ASSETS, SYNTH


@dataclass
class Asset:
    anno_id: str
    category: str
    model_id: str
    scale: float
    src_center: np.ndarray
    hull_verts: np.ndarray
    hull_faces: np.ndarray
    piece_vert_offsets: np.ndarray
    piece_face_offsets: np.ndarray
    piece_part: np.ndarray
    part_ids: np.ndarray
    part_names: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    point_part: np.ndarray
    mass: float
    com: np.ndarray
    inertia: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    extra: dict = field(default_factory=dict)

    @property
    def n_pieces(self):
        return len(self.piece_vert_offsets) - 1

    def piece(self, i):
        v = self.hull_verts[self.piece_vert_offsets[i]:self.piece_vert_offsets[i + 1]]
        f = self.hull_faces[self.piece_face_offsets[i]:self.piece_face_offsets[i + 1]]
        return v, f

    def pieces(self):
        return [self.piece(i) for i in range(self.n_pieces)]


FIELDS = [f for f in Asset.__dataclass_fields__ if f != 'extra']
SCALARS = {'anno_id': str, 'category': str, 'model_id': str, 'scale': float, 'mass': float}


def save_asset(asset, root=ASSETS):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f'.{asset.anno_id}.tmp.npz'
    np.savez_compressed(tmp, **{k: np.asarray(getattr(asset, k)) for k in FIELDS})
    tmp.rename(root / f'{asset.anno_id}.npz')


def load_asset(anno_id, root=None):
    anno_id = str(anno_id)
    if root is None:
        root = SYNTH if anno_id.startswith('synth_') else ASSETS
    with np.load(Path(root) / f'{anno_id}.npz', allow_pickle=False) as z:
        kw = {k: z[k] for k in FIELDS}
    for k, cast in SCALARS.items():
        kw[k] = cast(kw[k])
    return Asset(**kw)


def asset_from_pieces(anno_id, category, pieces, part_names=None, density=300.0, n_points=4096, seed=0):
    """Build a valid Asset from a list of convex (verts, faces) pieces already in the canonical frame.

    Used for synthetic fixtures; build_assets.py may reuse it or replace the internals, as long as
    the saved fields keep their meaning.
    """
    import trimesh

    rng = np.random.default_rng(seed)
    meshes = [trimesh.Trimesh(np.asarray(v, float), np.asarray(f), process=False) for v, f in pieces]
    hulls = [m.convex_hull for m in meshes]
    vols = np.array([h.volume for h in hulls])
    masses = density * vols
    mass = float(masses.sum())
    com = sum(m * h.center_mass for m, h in zip(masses, hulls)) / mass
    inertia = np.zeros((3, 3))
    for m, h in zip(masses, hulls):
        d = h.center_mass - com
        inertia += density * h.moment_inertia + m * (d @ d * np.eye(3) - np.outer(d, d))
    areas = np.array([h.area for h in hulls])
    counts = rng.multinomial(n_points, areas / areas.sum())
    pts, nrm, lab = [], [], []
    for i, (h, c) in enumerate(zip(hulls, counts)):
        if c == 0:
            continue
        p, fi = trimesh.sample.sample_surface(h, int(c), seed=int(rng.integers(1 << 31)))
        pts.append(p); nrm.append(h.face_normals[fi]); lab.append(np.full(len(p), i))
    all_v = np.concatenate([h.vertices for h in hulls])
    names = part_names or [f'piece_{i}' for i in range(len(hulls))]
    return Asset(
        anno_id=str(anno_id), category=category, model_id='', scale=1.0, src_center=np.zeros(3),
        hull_verts=all_v.astype(np.float32),
        hull_faces=np.concatenate([h.faces for h in hulls]).astype(np.int32),
        piece_vert_offsets=np.cumsum([0] + [len(h.vertices) for h in hulls]).astype(np.int32),
        piece_face_offsets=np.cumsum([0] + [len(h.faces) for h in hulls]).astype(np.int32),
        piece_part=np.arange(len(hulls), dtype=np.int32),
        part_ids=np.arange(len(hulls), dtype=np.int32), part_names=np.array(names),
        points=np.concatenate(pts).astype(np.float32), normals=np.concatenate(nrm).astype(np.float32),
        point_part=np.concatenate(lab).astype(np.int32),
        mass=mass, com=com.astype(np.float64), inertia=inertia,
        bbox_min=all_v.min(0), bbox_max=all_v.max(0))


def make_synthetic(root=SYNTH):
    """Write a handful of hand-made fixtures: synth_box, synth_slab, synth_table, synth_bowl, synth_stick, synth_ball."""
    import trimesh

    def box(ext, at=(0, 0, 0)):
        m = trimesh.creation.box(extents=ext)
        m.apply_translation(at)
        return m.vertices, m.faces

    out = []
    out.append(asset_from_pieces('synth_box', 'Synth', [box((0.2, 0.2, 0.2))]))
    out.append(asset_from_pieces('synth_slab', 'Synth', [box((0.6, 0.4, 0.04))]))
    legs = [box((0.05, 0.05, 0.7), (sx * 0.5, sy * 0.3, -0.02)) for sx in (-1, 1) for sy in (-1, 1)]
    out.append(asset_from_pieces('synth_table', 'Synth', [box((1.2, 0.8, 0.04), (0, 0, 0.35))] + legs,
                                 ['table/tabletop'] + ['table/leg'] * 4))
    wall, r, h, n = 0.02, 0.15, 0.1, 12
    staves = []
    for k in range(n):
        a = 2 * np.pi * k / n
        m = trimesh.creation.box(extents=(wall, 2 * r * np.tan(np.pi / n) + wall, h))
        m.apply_transform(trimesh.transformations.rotation_matrix(a, [0, 0, 1]) @
                          trimesh.transformations.translation_matrix([r, 0, 0]))
        staves.append((m.vertices, m.faces))
    bottom = trimesh.creation.cylinder(radius=r + wall / 2, height=wall, sections=n)
    bottom.apply_translation([0, 0, -h / 2])
    out.append(asset_from_pieces('synth_bowl', 'Synth', [(bottom.vertices, bottom.faces)] + staves,
                                 ['bowl/bottom'] + ['bowl/wall'] * n))
    out.append(asset_from_pieces('synth_stick', 'Synth', [box((0.03, 0.03, 0.6))]))
    ball = trimesh.creation.icosphere(subdivisions=2, radius=0.1)
    out.append(asset_from_pieces('synth_ball', 'Synth', [(ball.vertices, ball.faces)]))
    for a in out:
        save_asset(a, root)
    return [a.anno_id for a in out]


if __name__ == '__main__':
    print(make_synthetic())
