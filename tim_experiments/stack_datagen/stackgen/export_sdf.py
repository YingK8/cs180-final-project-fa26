"""Export stackgen assets and planner builds to Gazebo (SDF).

    python -m stackgen.export_sdf asset <id> --out DIR     ->  DIR/<id>/{model.config, model.sdf, meshes/}
    python -m stackgen.export_sdf build <name> --out DIR   ->  DIR/world.sdf, DIR/world.json, DIR/models/...

Gazebo finds the models through `GZ_SIM_RESOURCE_PATH=DIR/models` (asset export: `DIR`). See ROS.md.

Conventions (SPEC.md):
- Metres, kilograms, z up. The floor of stackgen.sim is the plane z = 0; with a table, everything is lifted by the
  table height, so the table top plays the part of that floor.
- A stackgen pose is (x, y, z, qw, qx, qy, qz): it maps the asset's canonical frame (origin at the bbox centre)
  to the world. The SDF model frame IS the canonical frame. SDF poses are written as `x y z roll pitch yaw` with
  R = Rz(yaw) Ry(pitch) Rx(roll) (fixed axes X, then Y, then Z), converted from the wxyz quaternion.
- The link's inertial frame sits at the asset's centre of mass (`asset.com`); the inertia tensor is about the COM,
  in canonical axes, so the inertial pose has no rotation.
- `scale_mult` s scales the meshes by s, the mass by s^3, the inertia by s^5 and the COM by s. Every
  (asset, scale) pair is its own model (`<id>` at scale 1, `<id>__s1p500000` at 1.5) with its own collision
  meshes; the textured visual is stored once per asset and drawn with `<scale>s s s</scale>`.
- Collision: one mesh file per convex piece, each its own `<collision>` with `optimization="convex_hull"`, so
  bullet-featherstone builds a convex hull shape (as MuJoCo does) instead of a triangle-soup shape with a 1 cm
  margin. Bullet adds a 1 mm margin around each hull, so for that engine every piece is shrunk by 1 mm
  (faces moved inward; at most half the distance from the piece's centre to its nearest face): hull + margin
  is then the MuJoCo surface. Flat pieces first get the same +-0.5 mm thickness stackgen.sim gives them.
- Visual: scans get their textured mesh (OBJ + MTL + PNG, from `<scans>/visual/<id>.npz`); other assets are drawn
  with their collision pieces in a flat colour.
"""
import argparse
import io
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .assets import load_asset
from .paths import DATA

FRICTION = 0.6                      # stackgen.sim.Scene default, and the planner's config.friction
BULLET_FRICTION = math.sqrt(FRICTION)
ENGINES = {
    'bullet-featherstone': 'gz-physics-bullet-featherstone-plugin',
    'dart': 'gz-physics-dartsim-plugin',
}
DEFAULT_ENGINE = 'bullet-featherstone'
# Bullet adds a 1 mm collision margin around every convex hull (gz-physics bullet-featherstone, hard-coded), so
# resting objects float about 1 mm per surface and stacked objects start 2 mm "inside" each other. Pieces are
# shrunk by that margin so hull + margin = the MuJoCo surface. DART uses the meshes as they are.
COLLISION_MARGIN = {'bullet-featherstone': 0.001, 'dart': 0.0}
ROS_OUT = DATA / 'ros'
BUILDS = DATA / 'builds'

PIECE_RGBA = (0.80, 0.55, 0.35, 1.0)


# ----------------------------------------------------------------------------------------------
# rotations

def quat_to_mat(q):
    """(4,) wxyz unit quaternion -> (3,3) rotation matrix."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    """(3,3) rotation matrix -> (4,) wxyz quaternion with w >= 0."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * math.sqrt(1.0 + t)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def rpy_to_mat(rpy):
    """SDF / URDF convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr]])


def mat_to_rpy(R):
    """Inverse of rpy_to_mat (pitch in [-pi/2, pi/2]; at gimbal lock roll is set to 0)."""
    R = np.asarray(R, float)
    sp = -R[2, 0]
    if abs(sp) > 1 - 1e-12:
        pitch = math.copysign(math.pi / 2, sp)
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    else:
        pitch = math.asin(sp)
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def quat_to_rpy(q):
    return mat_to_rpy(quat_to_mat(q))


def rpy_to_quat(rpy):
    return mat_to_quat(rpy_to_mat(rpy))


def pose7_to_sdf(pose7):
    """stackgen pose (x y z qw qx qy qz) -> SDF pose text `x y z roll pitch yaw`."""
    p = np.asarray(pose7, float)
    return _fmt(np.r_[p[:3], quat_to_rpy(p[3:7])])


def sdf_to_pose7(text):
    """SDF pose text `x y z roll pitch yaw` -> stackgen pose (x y z qw qx qy qz)."""
    v = np.array([float(t) for t in text.split()])
    if len(v) != 6:
        raise ValueError(f'expected 6 numbers in an SDF pose, got {text!r}')
    return np.r_[v[:3], rpy_to_quat(v[3:])]


def _fmt(v):
    return ' '.join(f'{float(x):.10g}' for x in np.ravel(v))


# ----------------------------------------------------------------------------------------------
# mesh files

def _write_obj(path, verts, faces, normals=None, uv=None, face_uv=None, mtllib=None, material=None):
    lines = ['# stackgen export']
    if mtllib:
        lines.append(f'mtllib {mtllib}')
    lines.append('o mesh')
    lines += [f'v {x:.7g} {y:.7g} {z:.7g}' for x, y, z in verts]
    if uv is not None:
        lines += [f'vt {u:.7g} {v:.7g}' for u, v in uv]
    if normals is not None:
        lines += [f'vn {x:.5g} {y:.5g} {z:.5g}' for x, y, z in normals]
    if material:
        lines.append(f'usemtl {material}')
    F = np.asarray(faces, int) + 1
    if uv is not None and normals is not None:
        FU = np.asarray(face_uv, int) + 1
        lines += [f'f {a}/{ta}/{a} {b}/{tb}/{b} {c}/{tc}/{c}' for (a, b, c), (ta, tb, tc) in zip(F, FU)]
    elif normals is not None:
        lines += [f'f {a}//{a} {b}//{b} {c}//{c}' for a, b, c in F]
    else:
        lines += [f'f {a} {b} {c}' for a, b, c in F]
    Path(path).write_text('\n'.join(lines) + '\n')


def _vertex_normals(verts, faces):
    v = np.asarray(verts, float)
    f = np.asarray(faces, int)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])      # area weighted
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 1e-20, n / np.maximum(ln, 1e-20), [0.0, 0.0, 1.0])


def _hull(points):
    """Convex hull of points -> (verts, faces) with outward faces."""
    from scipy.spatial import ConvexHull
    h = ConvexHull(np.asarray(points, float))
    v = h.points[h.vertices]
    remap = -np.ones(len(h.points), int)
    remap[h.vertices] = np.arange(len(h.vertices))
    f = remap[h.simplices]
    c = v.mean(0)
    for i, (a, b, d) in enumerate(f):                              # orient outward
        if np.dot(np.cross(v[b] - v[a], v[d] - v[a]), v[a] - c) < 0:
            f[i] = (a, d, b)
    return v, f


def collision_pieces(asset):
    """Convex pieces as MuJoCo sees them: list of (verts, faces), flat pieces thickened by +-0.5 mm."""
    from .sim import _thicken_if_degenerate
    out = []
    for i in range(asset.n_pieces):
        v, f = asset.piece(i)
        v = np.asarray(v, float)
        thick = _thicken_if_degenerate(v)
        out.append(_hull(thick if thick is not None else v))
    return out


def shrink_hull(verts, d):
    """Move every face of a convex hull inward by d metres -> (verts, faces, d used). d is capped at half the
    distance from the centroid to the nearest face, so thin pieces keep a body."""
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    v = np.asarray(verts, float)
    if d <= 0:
        return (*_hull(v), 0.0)
    h = ConvexHull(v)
    c = v[h.vertices].mean(0)
    eq = h.equations.copy()                                     # n.x + off <= 0 inside, |n| = 1
    depth = -(eq[:, :3] @ c + eq[:, 3])
    d = float(min(d, 0.5 * depth.min()))
    eq[:, 3] += d
    pts = HalfspaceIntersection(eq, c).intersections
    return (*_hull(pts), d)


# ----------------------------------------------------------------------------------------------
# asset -> model folder

def model_name(asset_id, scale=1.0):
    s = float(scale)
    return str(asset_id) if abs(s - 1.0) < 1e-9 else f'{asset_id}__s{s:.6f}'.replace('.', 'p')


def _friction_xml(parent, mu=FRICTION):
    surf = ET.SubElement(parent, 'surface')
    fr = ET.SubElement(surf, 'friction')
    ode = ET.SubElement(fr, 'ode')
    ET.SubElement(ode, 'mu').text = f'{mu:.6g}'
    ET.SubElement(ode, 'mu2').text = f'{mu:.6g}'
    bl = ET.SubElement(fr, 'bullet')
    ET.SubElement(bl, 'friction').text = f'{math.sqrt(mu):.6g}'
    ET.SubElement(bl, 'friction2').text = f'{math.sqrt(mu):.6g}'
    ET.SubElement(bl, 'rolling_friction').text = '0'
    tor = ET.SubElement(fr, 'torsional')
    ET.SubElement(tor, 'coefficient').text = '0'
    bounce = ET.SubElement(surf, 'bounce')
    ET.SubElement(bounce, 'restitution_coefficient').text = '0'
    return surf


def _mesh_geom(parent, uri, scale, optimization=None):
    g = ET.SubElement(parent, 'geometry')
    m = ET.SubElement(g, 'mesh')
    if optimization:
        m.set('optimization', optimization)
    ET.SubElement(m, 'uri').text = uri
    ET.SubElement(m, 'scale').text = _fmt([scale] * 3)
    return m


def _write_xml(root, path):
    ET.indent(root, space='  ')
    Path(path).write_text('<?xml version="1.0"?>\n' + ET.tostring(root, encoding='unicode') + '\n')


def _write_visual(asset, base):
    """Write <base>/meshes/<id>.{obj,mtl,png} for an asset with a visual mesh (scans). Returns True if written.
    File and material names carry the asset id: Gazebo's renderer caches textures and materials by name, so two
    scans with a texture called visual.png would share one image."""
    from .sim import read_visual, visual_path
    vp = visual_path(asset.anno_id)
    if not vp.exists():
        return False
    mesh_dir = base / 'meshes'
    mesh_dir.mkdir(parents=True, exist_ok=True)
    vm = read_visual(vp)
    normals = _vertex_normals(vm.verts, vm.faces)
    rgba = np.asarray(vm.rgba if vm.rgba is not None else (0.72, 0.72, 0.72, 1.0), float)
    aid = str(asset.anno_id)
    mtl = [f'newmtl {aid}', f'Ka {rgba[0]:.4f} {rgba[1]:.4f} {rgba[2]:.4f}', f'Kd {rgba[0]:.4f} {rgba[1]:.4f} {rgba[2]:.4f}',
           'Ks 0.1 0.1 0.1', 'Ns 10', 'd 1', 'illum 2']
    if vm.texture is not None:
        with np.load(vp, allow_pickle=False) as z:
            png = z['texture_png'].tobytes() if 'texture_png' in z else None
        if png is None:                               # version-1 file baked on the fly
            from PIL import Image
            buf = io.BytesIO()
            Image.fromarray(vm.texture).save(buf, format='PNG')
            png = buf.getvalue()
        (mesh_dir / f'{aid}.png').write_bytes(png)
        mtl.append(f'map_Kd {aid}.png')
        _write_obj(mesh_dir / f'{aid}.obj', vm.verts, vm.faces, normals=normals, uv=vm.uv, face_uv=vm.face_uv,
                   mtllib=f'{aid}.mtl', material=aid)
    else:
        _write_obj(mesh_dir / f'{aid}.obj', vm.verts, vm.faces, normals=normals, mtllib=f'{aid}.mtl', material=aid)
    (mesh_dir / f'{aid}.mtl').write_text('\n'.join(mtl) + '\n')
    return True


def _write_collision(asset, mdir, s, margin):
    """Write <mdir>/meshes/piece_XXX.obj: the convex pieces scaled by s (metres), each shrunk by `margin`.
    Returns the shrink actually applied per piece."""
    mesh_dir = mdir / 'meshes'
    mesh_dir.mkdir(parents=True, exist_ok=True)
    (mesh_dir / 'piece.mtl').write_text('newmtl piece\nKa {0} {1} {2}\nKd {0} {1} {2}\nd 1\nillum 1\n'.format(*PIECE_RGBA[:3]))
    used = []
    for i, (v, f) in enumerate(collision_pieces(asset)):
        v2, f2, d = shrink_hull(v * s, margin)
        used.append(d)
        _write_obj(mesh_dir / f'{mdir.name}_piece_{i:03d}.obj', v2, f2, mtllib='piece.mtl', material='piece')
    return used


def export_asset(asset_id, out_dir, scale=1.0, friction=FRICTION, margin=COLLISION_MARGIN[DEFAULT_ENGINE],
                 overwrite=False):
    """Write a Gazebo model folder for one asset at one scale_mult; returns the folder.

    `<out_dir>/<model>/` holds model.config, model.sdf and the collision meshes at this scale (convex pieces x
    scale, shrunk by `margin` to make up for the physics engine's collision margin). The textured visual of a
    scan is written once, to `<out_dir>/<asset_id>/meshes/<asset_id>.*`, and every scale points at it with <scale>.
    """
    out_dir = Path(out_dir)
    asset = load_asset(asset_id)
    s = float(scale)
    base = out_dir / str(asset_id)
    if overwrite or not (base / 'meshes' / f'{asset_id}.obj').exists():
        has_visual = _write_visual(asset, base)
    else:
        has_visual = True
    mdir = out_dir / model_name(asset_id, s)
    if overwrite and mdir.exists():
        for f in (mdir / 'meshes').glob('*piece*'):
            f.unlink()
    used = _write_collision(asset, mdir, s, margin)
    _write_model(asset, mdir, s, friction, has_visual, margin, used)
    return mdir


def _write_model(asset, mdir, s, friction, has_visual, margin=0.0, used=()):
    aid = str(asset.anno_id)
    name = mdir.name
    sdf = ET.Element('sdf', version='1.11')
    model = ET.SubElement(sdf, 'model', name=name)
    link = ET.SubElement(model, 'link', name='body')
    inertial = ET.SubElement(link, 'inertial')
    com = np.asarray(asset.com, float) * s
    ET.SubElement(inertial, 'pose').text = _fmt(np.r_[com, 0, 0, 0])
    ET.SubElement(inertial, 'mass').text = f'{float(asset.mass) * s ** 3:.10g}'
    I = np.asarray(asset.inertia, float) * s ** 5
    it = ET.SubElement(inertial, 'inertia')
    for k, (a, b) in {'ixx': (0, 0), 'ixy': (0, 1), 'ixz': (0, 2), 'iyy': (1, 1), 'iyz': (1, 2), 'izz': (2, 2)}.items():
        ET.SubElement(it, k).text = f'{I[a, b]:.10g}'
    for i in range(asset.n_pieces):
        col = ET.SubElement(link, 'collision', name=f'piece_{i:03d}')
        _mesh_geom(col, f'model://{name}/meshes/{name}_piece_{i:03d}.obj', 1.0, optimization='convex_hull')
        _friction_xml(col, friction)
    if has_visual:
        vis = ET.SubElement(link, 'visual', name='visual')
        _mesh_geom(vis, f'model://{aid}/meshes/{aid}.obj', s)
    else:
        for i in range(asset.n_pieces):
            vis = ET.SubElement(link, 'visual', name=f'piece_{i:03d}')
            _mesh_geom(vis, f'model://{name}/meshes/{name}_piece_{i:03d}.obj', 1.0)
            mat = ET.SubElement(vis, 'material')
            ET.SubElement(mat, 'diffuse').text = _fmt(PIECE_RGBA)
            ET.SubElement(mat, 'ambient').text = _fmt(PIECE_RGBA)
    _write_xml(sdf, mdir / 'model.sdf')
    cfg = ET.Element('model')
    ET.SubElement(cfg, 'name').text = name
    ET.SubElement(cfg, 'version').text = '1.0'
    ET.SubElement(cfg, 'sdf', version='1.11').text = 'model.sdf'
    ET.SubElement(cfg, 'description').text = (
        f'stackgen asset {aid} ({asset.category}), scale_mult {s:g}, mass {float(asset.mass) * s ** 3:.4g} kg, '
        f'collision pieces shrunk by {1000 * margin:g} mm (max applied {1000 * max(used, default=0):.2f} mm), '
        f'{asset.n_pieces} convex pieces')
    _write_xml(cfg, mdir / 'model.config')


# ----------------------------------------------------------------------------------------------
# worlds

def _box(link, name, size, pose, rgba, friction=FRICTION):
    """One box collision + visual on a link."""
    col = ET.SubElement(link, 'collision', name=name)
    ET.SubElement(col, 'pose').text = _fmt(pose)
    g = ET.SubElement(ET.SubElement(col, 'geometry'), 'box')
    ET.SubElement(g, 'size').text = _fmt(size)
    _friction_xml(col, friction)
    vis = ET.SubElement(link, 'visual', name=name)
    ET.SubElement(vis, 'pose').text = _fmt(pose)
    g = ET.SubElement(ET.SubElement(vis, 'geometry'), 'box')
    ET.SubElement(g, 'size').text = _fmt(size)
    mat = ET.SubElement(vis, 'material')
    for k in ('ambient', 'diffuse'):
        ET.SubElement(mat, k).text = _fmt(rgba)


def table_model(parent, height=0.75, size=(1.2, 0.8), center=(0.0, 0.0), top=0.04, friction=FRICTION):
    """Static table, one link (top + 4 legs): top surface at z = height."""
    m = ET.SubElement(parent, 'model', name='table')
    ET.SubElement(m, 'static').text = 'true'
    ET.SubElement(m, 'pose').text = _fmt([center[0], center[1], 0, 0, 0, 0])
    link = ET.SubElement(m, 'link', name='link')
    _box(link, 'top', [size[0], size[1], top], [0, 0, height - top / 2, 0, 0, 0], (0.55, 0.42, 0.30, 1), friction)
    leg = 0.05
    lh = height - top
    for k, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        _box(link, f'leg{k}', [leg, leg, lh], [sx * (size[0] / 2 - leg), sy * (size[1] / 2 - leg), lh / 2, 0, 0, 0],
             (0.35, 0.27, 0.2, 1), friction)
    return m


def camera_model(parent, eye, target, name='camera', topic='stackgen/camera/image', width=960, height=720,
                 hfov=1.0, rate=5.0):
    """Static RGB camera at `eye` looking at `target` (SDF cameras look along their +x axis)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    d = target - eye
    yaw = math.atan2(d[1], d[0])
    pitch = math.atan2(-d[2], math.hypot(d[0], d[1]))
    m = ET.SubElement(parent, 'model', name=name)
    ET.SubElement(m, 'static').text = 'true'
    ET.SubElement(m, 'pose').text = _fmt(np.r_[eye, 0, pitch, yaw])
    link = ET.SubElement(m, 'link', name='link')
    sen = ET.SubElement(link, 'sensor', name='rgb', type='camera')
    ET.SubElement(sen, 'always_on').text = 'true'
    ET.SubElement(sen, 'update_rate').text = f'{rate:g}'
    ET.SubElement(sen, 'topic').text = topic
    cam = ET.SubElement(sen, 'camera')
    ET.SubElement(cam, 'horizontal_fov').text = f'{hfov:g}'
    img = ET.SubElement(cam, 'image')
    ET.SubElement(img, 'width').text = str(width)
    ET.SubElement(img, 'height').text = str(height)
    ET.SubElement(img, 'format').text = 'R8G8B8'
    clip = ET.SubElement(cam, 'clip')
    ET.SubElement(clip, 'near').text = '0.02'
    ET.SubElement(clip, 'far').text = '50'
    return m


def world_xml(name='stackgen', engine=DEFAULT_ENGINE, step=0.001, rtf=1.0, sensors=False):
    sdf = ET.Element('sdf', version='1.11')
    w = ET.SubElement(sdf, 'world', name=name)
    ph = ET.SubElement(w, 'physics', name='default', type='ignored')
    ET.SubElement(ph, 'max_step_size').text = f'{step:g}'
    ET.SubElement(ph, 'real_time_factor').text = f'{rtf:g}'
    p = ET.SubElement(w, 'plugin', filename='gz-sim-physics-system', name='gz::sim::systems::Physics')
    ET.SubElement(ET.SubElement(p, 'engine'), 'filename').text = ENGINES[engine]
    ET.SubElement(w, 'plugin', filename='gz-sim-user-commands-system', name='gz::sim::systems::UserCommands')
    ET.SubElement(w, 'plugin', filename='gz-sim-scene-broadcaster-system', name='gz::sim::systems::SceneBroadcaster')
    if sensors:
        p = ET.SubElement(w, 'plugin', filename='gz-sim-sensors-system', name='gz::sim::systems::Sensors')
        ET.SubElement(p, 'render_engine').text = 'ogre2'
    ET.SubElement(w, 'gravity').text = '0 0 -9.81'
    sc = ET.SubElement(w, 'scene')
    ET.SubElement(sc, 'ambient').text = '0.55 0.55 0.55 1'
    ET.SubElement(sc, 'background').text = '0.86 0.89 0.93 1'
    ET.SubElement(sc, 'shadows').text = 'true'
    ET.SubElement(sc, 'grid').text = 'false'
    li = ET.SubElement(w, 'light', type='directional', name='sun')
    ET.SubElement(li, 'cast_shadows').text = 'true'
    ET.SubElement(li, 'pose').text = '0 0 10 0 0 0'
    ET.SubElement(li, 'diffuse').text = '0.8 0.8 0.8 1'
    ET.SubElement(li, 'specular').text = '0.15 0.15 0.15 1'
    ET.SubElement(li, 'direction').text = '-0.4 0.25 -0.9'
    g = ET.SubElement(w, 'model', name='ground')
    ET.SubElement(g, 'static').text = 'true'
    link = ET.SubElement(g, 'link', name='link')
    col = ET.SubElement(link, 'collision', name='collision')
    pl = ET.SubElement(ET.SubElement(col, 'geometry'), 'plane')
    ET.SubElement(pl, 'normal').text = '0 0 1'
    ET.SubElement(pl, 'size').text = '40 40'
    _friction_xml(col)
    vis = ET.SubElement(link, 'visual', name='visual')
    pl = ET.SubElement(ET.SubElement(vis, 'geometry'), 'plane')
    ET.SubElement(pl, 'normal').text = '0 0 1'
    ET.SubElement(pl, 'size').text = '40 40'
    mat = ET.SubElement(vis, 'material')
    for k in ('ambient', 'diffuse'):
        ET.SubElement(mat, k).text = '0.7 0.72 0.75 1'
    return sdf, w


def instance_name(i, asset_id):
    return f'obj{i:02d}_{asset_id}'


def export_world(placements, out_dir, name='stackgen', table=None, camera=None, engine=DEFAULT_ENGINE,
                 step=0.001, rtf=1.0, meta=None, friction=FRICTION, margin=None):
    """Write out_dir/world.sdf, out_dir/world.json and out_dir/models/ for a list of placements.

    placements: dicts or objects with asset_id, pose (7, stackgen convention, floor at z=0), scale_mult.
    table: None (objects on the ground plane, like stackgen.sim) or dict(height=, size=(sx, sy), center=(x, y)):
      a static table whose top is at `height`; every pose is lifted by that height.
    camera: None or dict(eye=, target=, width=, height=, hfov=, topic=) in world coordinates.
    margin: collision shrink in metres; None = the engine's collision margin (COLLISION_MARGIN).
    world.json lists per object: name, asset_id, model, scale_mult, pose (Gazebo world, table height included),
    mass and aabb ([min xyz, max xyz] of its convex pieces in the world, e.g. for a MoveIt planning scene).
    """
    margin = COLLISION_MARGIN[engine] if margin is None else float(margin)
    out_dir = Path(out_dir)
    models = out_dir / 'models'
    models.mkdir(parents=True, exist_ok=True)
    sdf, w = world_xml(name, engine, step, rtf, sensors=camera is not None)
    z0 = 0.0
    if table:
        z0 = float(table.get('height', 0.75))
        table_model(w, z0, tuple(table.get('size', (1.2, 0.8))), tuple(table.get('center', (0.0, 0.0))),
                    friction=friction)
    rows = []
    done = set()
    for i, p in enumerate(placements):
        get = (lambda k, d=None: p.get(k, d)) if isinstance(p, dict) else (lambda k, d=None: getattr(p, k, d))
        aid = str(get('asset_id'))
        s = float(get('scale_mult', 1.0) or 1.0)
        pose = np.asarray(get('pose') if get('pose') is not None else np.r_[get('pos'), get('quat')], float).copy()
        pose[2] += z0
        mname = model_name(aid, s)
        if mname not in done:
            export_asset(aid, models, s, friction, margin)
            done.add(mname)
        inc = ET.SubElement(w, 'include')
        ET.SubElement(inc, 'uri').text = f'model://{mname}'
        ET.SubElement(inc, 'name').text = instance_name(i, aid)
        ET.SubElement(inc, 'pose').text = pose7_to_sdf(pose)
        asset = load_asset(aid)
        wv = np.asarray(asset.hull_verts, float) * s @ quat_to_mat(pose[3:]).T + pose[:3]
        rows.append(dict(name=instance_name(i, aid), asset_id=aid, model=mname, scale_mult=s,
                         pose=pose.tolist(), mass=float(asset.mass) * s ** 3,
                         aabb=[wv.min(0).round(5).tolist(), wv.max(0).round(5).tolist()]))
    if camera:
        camera_model(w, camera['eye'], camera['target'], topic=camera.get('topic', 'stackgen/camera/image'),
                     width=camera.get('width', 960), height=camera.get('height', 720), hfov=camera.get('hfov', 1.0))
    _write_xml(sdf, out_dir / 'world.sdf')
    info = dict(world=name, engine=engine, step=step, rtf=rtf, table=table, table_height=z0, camera=camera,
                friction=friction, collision_shrink=margin, models_dir='models', objects=rows, meta=meta or {})
    (out_dir / 'world.json').write_text(json.dumps(info, indent=1))
    return out_dir / 'world.sdf'


def load_build(name):
    p = Path(name)
    path = p if p.suffix == '.json' else (p / 'build.json' if p.is_dir() else BUILDS / str(name) / 'build.json')
    with open(path) as f:
        return json.load(f), path


def export_build(name, out_dir, table=None, camera=None, engine=DEFAULT_ENGINE, step=0.001, rtf=1.0, margin=None):
    """build.json -> world.sdf with every object at its final (verified) pose and scale."""
    b, path = load_build(name)
    pl = [dict(asset_id=q['asset_id'], pose=q['pose'], scale_mult=q.get('scale_mult', 1.0)) for q in b['placements']]
    meta = dict(build=b.get('name', str(name)), build_json=str(path), n_objects=len(pl),
                friction=b.get('config', {}).get('friction', FRICTION))
    return export_world(pl, out_dir, name='stackgen', table=table, camera=camera, engine=engine, step=step,
                        rtf=rtf, meta=meta, friction=float(meta['friction']), margin=margin)


# ----------------------------------------------------------------------------------------------
# reading back (used by the tests)

def read_model(model_dir):
    """Parse a model.sdf -> dict(name, mass, com (3,), inertia (3,3), n_collisions, visual_scale)."""
    root = ET.parse(Path(model_dir) / 'model.sdf').getroot()
    m = root.find('model')
    inert = m.find('link/inertial')
    I = {k: float(inert.find(f'inertia/{k}').text) for k in ('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz')}
    cols = m.findall('link/collision')
    vis = m.find("link/visual[@name='visual']")
    return dict(name=m.get('name'), mass=float(inert.find('mass').text),
                com=np.array([float(t) for t in inert.find('pose').text.split()[:3]]),
                inertia=np.array([[I['ixx'], I['ixy'], I['ixz']], [I['ixy'], I['iyy'], I['iyz']],
                                  [I['ixz'], I['iyz'], I['izz']]]),
                n_collisions=len(cols),
                visual_scale=float(vis.find('geometry/mesh/scale').text.split()[0]) if vis is not None else None)


def read_world(world_sdf):
    """Parse world.sdf -> list of dict(name, uri, pose7) for the <include>d objects."""
    root = ET.parse(world_sdf).getroot()
    return [dict(name=inc.find('name').text, uri=inc.find('uri').text, pose=sdf_to_pose7(inc.find('pose').text))
            for inc in root.find('world').findall('include')]


# ----------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('asset', help='one asset -> Gazebo model folder')
    a.add_argument('asset_id')
    a.add_argument('--out', default=str(ROS_OUT / 'models'))
    a.add_argument('--scale', type=float, default=1.0)
    a.add_argument('--overwrite', action='store_true')
    a.add_argument('--engine', choices=sorted(ENGINES), default=DEFAULT_ENGINE,
                   help='sets the collision shrink (bullet-featherstone: 1 mm, dart: 0)')
    b = sub.add_parser('build', help='planner build -> world.sdf')
    b.add_argument('name', help='build name under data/stackgen/builds, or a path to build.json')
    b.add_argument('--out', default=None, help='default data/stackgen/ros/worlds/<name>')
    b.add_argument('--table', type=float, default=None, metavar='HEIGHT',
                   help='put a table under the build, top at HEIGHT m (default: ground plane only, like MuJoCo)')
    b.add_argument('--engine', choices=sorted(ENGINES), default=DEFAULT_ENGINE)
    b.add_argument('--step', type=float, default=0.001)
    b.add_argument('--rtf', type=float, default=1.0, help='real-time factor target; 0 = as fast as possible')
    b.add_argument('--camera', action='store_true', help='add an RGB camera looking at the build')
    args = ap.parse_args(argv)
    if args.cmd == 'asset':
        d = export_asset(args.asset_id, args.out, args.scale, margin=COLLISION_MARGIN[args.engine],
                         overwrite=args.overwrite)
        info = read_model(d)
        print(f'{d}  mass {info["mass"]:.4f} kg, {info["n_collisions"]} collision pieces')
        print(f'GZ_SIM_RESOURCE_PATH={Path(args.out).resolve()}')
        return
    out = Path(args.out) if args.out else ROS_OUT / 'worlds' / Path(args.name).name
    bjs, _ = load_build(args.name)
    table = None
    poses = np.array([q['pose'] for q in bjs['placements']], float)
    lo, hi = poses[:, :2].min(0), poses[:, :2].max(0)
    if args.table is not None:
        table = dict(height=args.table, size=[float(hi[0] - lo[0] + 0.6), float(hi[1] - lo[1] + 0.6)],
                     center=[float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2)])
    cam = None
    if args.camera:
        c = np.r_[(lo + hi) / 2, (args.table or 0) + 0.3]
        span = float(max(hi[0] - lo[0], 0.5))
        cam = dict(eye=(c + np.array([0.0, -1.6 * span - 0.8, 0.6 * span + 0.4])).tolist(), target=c.tolist())
    w = export_build(args.name, out, table=table, camera=cam, engine=args.engine, step=args.step, rtf=args.rtf)
    print(f'{w}  ({len(bjs["placements"])} objects)')
    print(f'GZ_SIM_RESOURCE_PATH={(out / "models").resolve()}')


if __name__ == '__main__':
    main()
