"""The 3D models: MesaTask models from Kevin's mesh library.

assets/meshes holds meshes.zip ({uid}.glb, already turned upright: z up) and library.json ({type: [{uid, size}]},
the size each model really has, in metres). Both come from kevin_experiments/stack_up/render_3d/mesh_library/
mesh_library.py, run on Kaggle. They are not in git: they are large and MesaTask's dataset is gated.

A new object takes the size of one of its type's models, so the model is drawn at its real proportions and never
stretched. 180 of the 197 types have a model; the rest are left out when filling with models. Models listed in
assets/hidden_models.json (a wine bottle as "bottle", a broken jug as "pot", ...) are never used.
"""
import io
import json
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MESH_DIR = Path(__file__).resolve().parents[2] / 'assets' / 'meshes'
HIDDEN_FILE = Path(__file__).resolve().parents[2] / 'assets' / 'hidden_models.json'   # {uid: why}


@dataclass
class Part:
    """One piece of a model as separate triangles (3 vertices each), in the model's own frame."""
    positions: np.ndarray            # (n, 3) float32
    normals: np.ndarray              # (n, 3) float32
    colours: np.ndarray              # (n, 4) float32, 0 to 1: vertex colour times the material's colour
    uv: np.ndarray | None            # (n, 2) float32, or None without a picture
    texture: np.ndarray | None       # (h, w, 4) uint8, its first row the bottom of the picture (OpenGL's order)


@dataclass
class Model:
    uid: str
    size: np.ndarray                 # real size (x, y, z) in metres, from library.json
    parts: list
    low: np.ndarray                  # corners of the box around all parts, model frame
    high: np.ndarray

    def to_box(self, box):
        """4x4 from the model's frame to the table frame: scaled into the box (centred on it, bottom on its bottom),
        long side along the box's long side, turned by its yaw."""
        x, y, z, size_x, size_y, size_z, _, yaw = (float(v) for v in box)
        extents = np.maximum(self.high - self.low, 1e-9)
        quarter_turn = (extents[1] > extents[0]) != (size_y > size_x)
        if quarter_turn:
            extents = extents[[1, 0, 2]]
        to_origin = np.eye(4)
        to_origin[:3, 3] = [-(self.low[0] + self.high[0]) / 2, -(self.low[1] + self.high[1]) / 2, -self.low[2]]
        turn = np.eye(4)
        if quarter_turn:
            turn[:2, :2] = [[0, -1], [1, 0]]
        scale = np.diag([*(np.array([size_x, size_y, size_z]) / extents), 1.0])
        c, s = np.cos(yaw), np.sin(yaw)
        place = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z - size_z / 2], [0, 0, 0, 1]])
        return place @ scale @ turn @ to_origin


class Library:
    def __init__(self, folder=MESH_DIR):
        folder = Path(folder)
        index = json.loads((folder / 'library.json').read_text())
        hidden = json.loads(HIDDEN_FILE.read_text()) if HIDDEN_FILE.exists() else {}
        self.entries = {name: [(e['uid'], np.array(e['size'], np.float32)) for e in models if e['uid'] not in hidden]
                        for name, models in index.items()}
        zip_path = folder / 'meshes.zip'
        self.archive = zipfile.ZipFile(zip_path) if zip_path.exists() else None
        self.files = {} if self.archive else {path.stem: path for path in folder.rglob('*.glb')}   # unzipped instead
        if self.archive is None and not self.files:
            raise FileNotFoundError(f'No meshes.zip (or unzipped .glb files) in {folder}')
        self.models = {}
        self.lock = threading.Lock()

    def has(self, class_name):
        return bool(self.entries.get(class_name))

    def sizes(self, class_name):
        """(uids, sizes (m, 3)) of the type's models."""
        models = self.entries.get(class_name, [])
        return [uid for uid, _ in models], np.array([size for _, size in models], np.float32).reshape(-1, 3)

    def pick(self, class_name, box_size):
        """The model whose real size is closest to a box's (long sides compared with long sides), or None."""
        uids, sizes = self.sizes(class_name)
        if not uids:
            return None
        sizes = sizes.copy()
        sizes[:, :2].sort(1)
        wanted = np.array([*sorted(box_size[:2]), box_size[2]])
        mismatch = np.abs(np.log(np.maximum(sizes, 0.005) / np.maximum(wanted, 0.005))).max(1)
        return uids[int(mismatch.argmin())]

    def model(self, uid):
        with self.lock:
            if uid not in self.models:
                data = self.archive.read(f'{uid}.glb') if self.archive else self.files[uid].read_bytes()
                size = next(size for models in self.entries.values() for u, size in models if u == uid)
                self.models[uid] = read_glb(uid, size, data)
            return self.models[uid]


def read_glb(uid, size, data):
    import trimesh
    scene = trimesh.load(io.BytesIO(data), file_type='glb', force='scene', process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph[node]
        mesh = scene.geometry[geometry_name]
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            continue
        faces = mesh.faces
        vertices = trimesh.transform_points(mesh.vertices, transform)
        normals = mesh.vertex_normals @ np.linalg.inv(transform[:3, :3])   # = (inverse transpose) applied to rows
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        visual = mesh.visual
        colours = np.ones((len(mesh.vertices), 4), np.float32)
        uv = texture = None
        if visual.kind == 'vertex':
            colours = np.asarray(visual.vertex_colors, np.float32) / 255
        elif visual.kind == 'face':
            colours = np.repeat(np.asarray(visual.face_colors, np.float32) / 255, 3, 0)
        material = getattr(visual, 'material', None)
        if material is not None:
            factor = getattr(material, 'baseColorFactor', None)
            if factor is None:
                factor = getattr(material, 'diffuse', None)
            if factor is not None:
                factor = np.asarray(factor, np.float32)
                colours = colours * (factor / 255 if factor.max() > 1 else factor)
            image = getattr(material, 'baseColorTexture', None) or getattr(material, 'image', None)
            if image is not None and getattr(visual, 'uv', None) is not None and len(visual.uv) == len(mesh.vertices):
                uv = np.asarray(visual.uv, np.float32)[faces].reshape(-1, 2)
                texture = np.ascontiguousarray(np.asarray(image.convert('RGBA'))[::-1])
        per_corner = (lambda values: values[faces].reshape(-1, values.shape[1])) if visual.kind != 'face' else (lambda values: values)
        parts.append(Part(vertices[faces].reshape(-1, 3).astype(np.float32), normals[faces].reshape(-1, 3).astype(np.float32),
                          per_corner(colours).astype(np.float32), uv, texture))
    if not parts:
        raise ValueError(f'model {uid} has no triangles')
    points = np.concatenate([part.positions for part in parts])
    return Model(uid, size, parts, points.min(0), points.max(0))


def load(folder=MESH_DIR):
    """The library, or None if its files are not there."""
    folder = Path(folder)
    if not (folder / 'library.json').exists():
        return None
    try:
        return Library(folder)
    except FileNotFoundError:
        return None
