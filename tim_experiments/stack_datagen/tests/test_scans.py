"""Tests for stackgen.scans (import + appearance) and the visual render path of stackgen.sim.
Run: python tests/test_scans.py  (from tim_experiments/stack_datagen). Writes only to a temp dir and QA/scans_test."""
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import trimesh
from PIL import Image

from stackgen import scans, sim
from stackgen.assets import asset_from_pieces
from stackgen.paths import QA, SCANS

OUT = QA / 'scans_test'
TMP = Path(tempfile.mkdtemp(prefix='stackgen_scans_test_'))
I = np.array([1.0, 0, 0, 0])
EXT = np.array([0.08, 0.06, 0.04])          # textured box: x, y, z extents (m)


def write_textured_box(d):
    """OBJ + MTL + PNG box, one quad (4 own vertices / UVs) per side. Texture: upper half of the image red
    (left) | green (right), lower half blue. The +z side maps x -> u and y -> v in [0.5, 1] (OBJ convention),
    so seen from above the -x half is red and the +x half green; every other side is blue. The MTL names the
    image without a folder while it lives in textures/ (like Google Scanned Objects)."""
    d = Path(d)
    (d / 'textures').mkdir(parents=True, exist_ok=True)
    img = np.zeros((64, 64, 3), np.uint8)
    img[:32, :32] = (255, 0, 0)
    img[:32, 32:] = (0, 255, 0)
    img[32:] = (0, 0, 255)
    Image.fromarray(img).save(d / 'textures' / 'tex.png')
    (d / 'box.mtl').write_text('newmtl mat\nKd 1 1 1\nmap_Kd tex.png\n')
    h = EXT / 2
    sides = []                               # (4 corners CCW seen from outside, top?)
    for ax in range(3):
        for sgn in (-1, 1):
            u, v = [a for a in range(3) if a != ax]
            n = np.zeros(3); n[ax] = sgn
            if np.cross(np.eye(3)[u], np.eye(3)[v]) @ n < 0:          # counter-clockwise seen from outside
                u, v = v, u
            c = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = n * h
                p = p.copy(); p[u] = a * h[u]; p[v] = b * h[v]
                c.append(p)
            sides.append((np.array(c), ax == 2 and sgn > 0))
    lines, vt, faces = ['mtllib box.mtl'], [], []
    k = 0
    for c, top in sides:
        for p in c:
            lines.append('v %.6f %.6f %.6f' % tuple(p))
            if top:
                vt.append(((p[0] / EXT[0] + 0.5), 0.5 + 0.5 * (p[1] / EXT[1] + 0.5)))
            else:
                vt.append((0.25 + 0.5 * (p[0] / EXT[0] + 0.5), 0.1 + 0.3 * (p[1] / EXT[1] + 0.5)))
        faces += [(k + 1, k + 2, k + 3), (k + 1, k + 3, k + 4)]
        k += 4
    lines += ['vt %.6f %.6f' % t for t in vt] + ['usemtl mat']
    lines += ['f %d/%d %d/%d %d/%d' % (a, a, b, b, c, c) for a, b, c in faces]
    (d / 'box.obj').write_text('\n'.join(lines) + '\n')
    return d / 'box.obj'


def colour_masks(img):
    x = img.astype(np.float64)
    mx = x.max(2)
    sat = (mx > 90) & (x.min(2) < 0.35 * mx)
    red = sat & (x[..., 0] == mx) & (x[..., 1] < 0.35 * mx) & (x[..., 2] < 0.35 * mx)
    green = sat & (x[..., 1] == mx) & (x[..., 0] < 0.35 * mx) & (x[..., 2] < 0.35 * mx)
    blue = sat & (x[..., 2] == mx) & (x[..., 0] < 0.35 * mx) & (x[..., 1] < 0.35 * mx)
    return red, green, blue


def model_bytes(m):
    buf = np.zeros(mujoco.mj_sizeModel(m), np.uint8)
    mujoco.mj_saveModel(m, None, buf)
    return buf


def marker(name='marker_box', ext=(0.03, 0.03, 0.03)):
    m = trimesh.creation.box(extents=ext)
    a = asset_from_pieces(name, 'Test', [(m.vertices, m.faces)])
    sim.register_asset(a, TMP)
    return a


# ------------------------------------------------------------------------------------------------

def test_import_textured_obj():
    obj = write_textured_box(TMP / 'src_box')
    aid = scans.add_scan(obj, name='tex_box', root=TMP, log=lambda *a: None)
    assert aid == 'scan_tex_box'
    a = sim.get_asset(aid, TMP)
    assert np.allclose(a.bbox_max - a.bbox_min, EXT, atol=1e-6), a.bbox_max - a.bbox_min
    vm = sim.load_visual(aid, TMP)
    assert vm is not None and vm.kind == 'texture' and vm.texture is not None, vm
    assert vm.texture.shape == (64, 64, 3)
    # same canonical frame as the collision asset; welded positions (8 corners), UV seams kept (24 uvs)
    assert np.allclose(vm.verts.min(0), a.bbox_min, atol=1e-6) and np.allclose(vm.verts.max(0), a.bbox_max, atol=1e-6)
    assert len(vm.verts) == 8 and len(vm.faces) == 12 and len(vm.uv) == 24, (len(vm.verts), len(vm.uv))
    assert scans.list_scans(TMP) == ['scan_tex_box']


def test_render_texture_orientation():
    """Seen from above: red on the -x half, green on the +x half, no blue (a v flip would show blue, a u mirror
    would swap red and green). The image direction of +x is calibrated with a marker cube at +x."""
    OUT.mkdir(parents=True, exist_ok=True)
    marker()
    pl = [sim.Placement('scan_tex_box', [0, 0, EXT[2] / 2 + 1e-4], I),
          sim.Placement('marker_box', [0.12, 0, 0.0151], I)]
    sc = sim.Scene(pl, assets_root=TMP)
    cam = dict(lookat=[0.06, 0, 0], distance=0.45, azimuth=90.0, elevation=-89.5)
    iv = sc.render(OUT / 'top_visual.png', 480, 360, camera=cam)                    # default mode: visual
    ic = sc.render(OUT / 'top_collision.png', 480, 360, camera=cam, geoms='collision')
    io = sc.render(OUT / 'top_overlay.png', 480, 360, camera=cam, geoms='overlay')
    red, green, blue = colour_masks(iv)
    assert red.sum() > 500 and green.sum() > 500, (red.sum(), green.sum())
    assert blue.sum() < 0.05 * (red.sum() + green.sum()), blue.sum()
    cols = np.arange(iv.shape[1])[None, :]
    # collision render: the textured box is palette colour 0 (orange), the marker palette 1 (blue-ish)
    x = ic.astype(float)
    box_px = (x[..., 0] > 1.5 * x[..., 2]) & (x[..., 0] > 120)
    mark_px = (x[..., 2] > 1.4 * x[..., 0]) & (x[..., 2] > 120)
    plus_x_right = (np.broadcast_to(cols, mark_px.shape)[mark_px].mean() > np.broadcast_to(cols, box_px.shape)[box_px].mean())
    red_left = np.broadcast_to(cols, red.shape)[red].mean() < np.broadcast_to(cols, green.shape)[green].mean()
    assert red_left == plus_x_right, 'texture mirrored along u'
    # collision mode shows no texture colours; overlay shows both
    r2, g2, b2 = colour_masks(ic)
    assert g2.sum() < 50, g2.sum()
    assert np.abs(io.astype(int) - iv.astype(int)).max() > 30


def test_physics_unchanged():
    """Visual meshes never enter the physics model: same compiled model with or without the visual file,
    and identical trajectories whether or not (visual / overlay) frames are rendered in between."""
    pl = [sim.Placement('scan_tex_box', [0, 0, EXT[2] / 2 + 0.002], I),
          sim.Placement('scan_tex_box', [0.01, 0.005, EXT[2] * 1.5 + 0.006], sim.quat_from_axis_angle([0, 0, 1], 0.4),
                        scale_mult=0.8),
          sim.Placement('marker_box', [0.005, 0.0, EXT[2] * 2 + 0.03], I)]
    a, b = sim.Scene(pl, assets_root=TMP), sim.Scene(pl, assets_root=TMP)
    vpath = sim.visual_path('scan_tex_box', TMP)
    hidden = vpath.with_suffix('.off')
    shutil.move(vpath, hidden)
    try:
        c = sim.Scene(pl, assets_root=TMP)
        assert sim.load_visual('scan_tex_box', TMP) is None
        assert c._render_model() is None
    finally:
        shutil.move(hidden, vpath)
    assert np.array_equal(model_bytes(a.model), model_bytes(c.model))
    a.render(width=200, height=150)
    ra = a.settle(max_time=2.0)
    a.render(width=200, height=150, geoms='overlay')
    rb = b.settle(max_time=2.0)
    assert ra.steps == rb.steps and np.array_equal(ra.poses, rb.poses)
    per = int(round(1.0 / (20 * b.model.opt.timestep)))         # record(0.05 s, 20 fps) = 2 frames x `per` steps
    for k in range(4):
        a.step(50)
        a.record(0.05, fps=20, path=None, width=120, height=90, geoms='visual')
        b.step(50 + 2 * per)
    assert np.array_equal(a.data.qpos, b.data.qpos) and np.array_equal(a.data.qvel, b.data.qvel)
    assert a._rmodel and a._rmodel.ngeom == a.model.ngeom + 2       # one visual geom per textured copy
    assert a._r_scaled                                              # the 0.8 copy is scaled when drawn


def object_mask(sc, geoms, cam, w=480, h=300):
    """Pixels covered by any object (segmentation render of the scene just drawn in mode `geoms`)."""
    sc.render(width=w, height=h, camera=cam, geoms=geoms)
    r = sc._renderer
    r.enable_segmentation_rendering()
    try:
        seg = r.render().copy()
    finally:
        r.disable_segmentation_rendering()
    return (seg[..., 0] > 0) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))      # geom 0 is the floor


def test_sharing_and_scale():
    """N copies share one texture, material and mesh (scale_mult is applied per drawn instance), and every
    copy's visual silhouette matches its collision silhouette at scales 0.5, 1 and 2."""
    scales = (1.0, 2.0, 0.5, 2.0, 1.0, 0.5)
    pl = [sim.Placement('scan_tex_box', [0.17 * k - 0.4, 0.05 * (k % 2), EXT[2] / 2 * s + 1e-4],
                        sim.quat_from_axis_angle([0, 0, 1], 0.5 * k), scale_mult=s) for k, s in enumerate(scales)]
    sc = sim.Scene(pl, assets_root=TMP)
    for cam in (dict(azimuth=90.0, elevation=-25.0), dict(azimuth=200.0, elevation=-60.0)):
        mv, mc = object_mask(sc, 'visual', cam), object_mask(sc, 'collision', cam)
        iou = (mv & mc).sum() / max((mv | mc).sum(), 1)
        assert mc.sum() > 2000 and iou > 0.97, (mc.sum(), iou)
    info = sc.render_compile_info
    assert info['n_textures'] == 1 and info['n_visual_objects'] == 6, info
    assert info['n_meshes'] == (1 if sim.SHARED_VIS_MESHES else 3), info
    sc.render(OUT / 'scales_overlay.png', 480, 300, camera=dict(azimuth=90.0, elevation=-25.0), geoms='overlay')


def test_vertex_colors_and_multi_texture_glb():
    """PLY with vertex colours -> per-face colour texture; GLB with two textured nodes -> one packed atlas."""
    s = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    col = np.where(s.vertices[:, 2:3] > 0, [[255, 0, 0, 255]], [[0, 0, 255, 255]]).astype(np.uint8)
    s.visual.vertex_colors = col
    (TMP / 'src_ply').mkdir(exist_ok=True)
    s.export(TMP / 'src_ply' / 'ball.ply')
    aid = scans.add_scan(TMP / 'src_ply' / 'ball.ply', name='vc_ball', root=TMP, log=lambda *a: None)
    vm = sim.load_visual(aid, TMP)
    assert vm.kind == 'vertex' and vm.texture is not None
    sc = sim.Scene([sim.Placement(aid, [0, 0, 0.0501], I)], assets_root=TMP)
    img = sc.render(OUT / 'vertex_colors.png', 320, 240, camera=dict(elevation=-5.0))
    r, g, b = colour_masks(img)
    assert r.sum() > 300 and b.sum() > 300, (r.sum(), b.sum())
    # two textured boxes in one GLB scene, placed by node transforms
    parts = []
    for k, c in enumerate(((255, 0, 0), (0, 255, 0))):
        m = trimesh.creation.box(extents=(0.04, 0.04, 0.04))
        uv = np.c_[(m.vertices[:, 0] > 0), (m.vertices[:, 1] > 0)].astype(float) * 0.5 + 0.25
        im = Image.fromarray(np.full((16, 16, 3), c, np.uint8))
        m.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=im))
        parts.append(m)
    scene = trimesh.Scene()
    scene.add_geometry(parts[0], node_name='a', transform=trimesh.transformations.translation_matrix([-0.05, 0, 0]))
    scene.add_geometry(parts[1], node_name='b', transform=trimesh.transformations.translation_matrix([0.05, 0, 0]))
    (TMP / 'src_glb').mkdir(exist_ok=True)
    scene.export(TMP / 'src_glb' / 'two.glb')
    aid = scans.add_scan(TMP / 'src_glb' / 'two.glb', name='two_boxes', root=TMP, log=lambda *a: None)
    a, vm = sim.get_asset(aid, TMP), sim.load_visual(aid, TMP)
    assert vm.kind == 'texture' and vm.texture.shape[:2] == (512, 1024), vm.texture.shape     # 2 cells of 512
    assert np.allclose(a.bbox_max - a.bbox_min, (0.14, 0.04, 0.04), atol=1e-5), a.bbox_max - a.bbox_min   # y-up -> z-up
    sc = sim.Scene([sim.Placement(aid, [0, 0, 0.0201], I)], assets_root=TMP)
    img = sc.render(OUT / 'two_textures.png', 320, 240, camera=dict(elevation=-30.0))
    r, g, b = colour_masks(img)
    assert r.sum() > 300 and g.sum() > 300, (r.sum(), g.sum())


def test_decimation():
    """A dense textured mesh is reduced below the face budget, stays in place and keeps its texture."""
    s = trimesh.creation.icosphere(subdivisions=6, radius=0.06)            # 81920 faces
    v = s.vertices / 0.06
    uv = np.c_[0.5 + np.arctan2(v[:, 1], v[:, 0]) / (2 * np.pi), 0.5 + np.arcsin(np.clip(v[:, 2], -1, 1)) / np.pi]
    img = np.zeros((64, 64, 3), np.uint8)
    img[:32] = (255, 0, 0)                 # upper half of the image = northern hemisphere: red
    img[32:] = (0, 0, 255)
    s.visual = trimesh.visual.TextureVisuals(uv=uv, image=Image.fromarray(img))
    (TMP / 'src_dense').mkdir(exist_ok=True)
    s.export(TMP / 'src_dense' / 'dense.obj')
    t0 = time.perf_counter()
    aid = scans.add_scan(TMP / 'src_dense' / 'dense.obj', name='dense', root=TMP, max_visual_faces=6000,
                         log=lambda *a: None)
    dt = time.perf_counter() - t0
    a, vm = sim.get_asset(aid, TMP), sim.load_visual(aid, TMP)
    assert 2000 < len(vm.faces) <= 6000, len(vm.faces)
    assert np.abs(vm.verts.min(0) - a.points.min(0)).max() < 0.004 and np.abs(vm.verts.max(0) - a.points.max(0)).max() < 0.004
    r = np.linalg.norm(vm.verts, axis=1)
    assert np.abs(r - 0.06).max() < 0.004, np.abs(r - 0.06).max()
    sc = sim.Scene([sim.Placement(aid, [0, 0, 0.0601], I)], assets_root=TMP)
    img = sc.render(OUT / 'decimated.png', 320, 240, camera=dict(elevation=-5.0))
    rr, gg, bb = colour_masks(img)
    rows = np.arange(img.shape[0])[:, None]
    assert rr.sum() > 300 and bb.sum() > 300
    assert np.broadcast_to(rows, rr.shape)[rr].mean() < np.broadcast_to(rows, bb.shape)[bb].mean()   # red on top
    print(f'  81920 -> {len(vm.faces)} visual faces, import {dt:.1f}s')


def test_set_visual_and_fallbacks():
    """`visual` replaces only the appearance (collision file untouched); a misaligned file is rejected; a
    broken or legacy visual file still renders."""
    obj = TMP / 'src_box' / 'box.obj'
    npz = TMP / 'scan_tex_box.npz'
    before = npz.read_bytes()
    scans.set_visual('tex_box', obj, root=TMP, log=lambda *a: None)
    assert npz.read_bytes() == before
    big = TMP / 'src_box' / 'big.obj'                         # same box, 1.5x larger: must not line up
    lines = obj.read_text().splitlines()
    big.write_text('\n'.join('v ' + ' '.join('%.6f' % (1.5 * float(t)) for t in ln.split()[1:4])
                             if ln.startswith('v ') else ln for ln in lines) + '\n')
    try:
        scans.set_visual('tex_box', big, root=TMP, log=lambda *a: None)
        raise AssertionError('misaligned visual was accepted')
    except ValueError as e:
        assert 'line up' in str(e)
    inv = TMP / 'src_box' / 'inside_out.obj'                  # every face wound inward: stored outward
    inv.write_text('\n'.join(('f ' + ' '.join(ln.split()[1:][::-1])) if ln.startswith('f ') else ln
                             for ln in obj.read_text().splitlines()) + '\n')
    vis = scans.build_visual(inv, 'z', 1.0, sim.get_asset('scan_tex_box', TMP).src_center)
    tri = vis['verts'][vis['faces']].astype(np.float64)
    assert bool(vis['inverted']) and np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() > 0
    vpath = sim.visual_path('scan_tex_box', TMP)
    good = vpath.read_bytes()
    try:
        vpath.write_bytes(b'not an npz')
        sim.WARNINGS.clear()
        sc = sim.Scene([sim.Placement('scan_tex_box', [0, 0, 0.0201], I)], assets_root=TMP)
        img = sc.render(width=160, height=120)
        assert sc._render_model() is None and any('unreadable' in w for w in sim.WARNINGS)
        assert img.std() > 5
        a = sim.get_asset('scan_tex_box', TMP)                 # legacy format: welded mesh + vertex colours
        v, f = a.piece(0)
        np.savez(vpath.with_name('.legacy.npz'), verts=v, faces=f, colors=np.tile([[0, 255, 0]], (len(v), 1)).astype(np.uint8))
        os.replace(vpath.with_name('.legacy.npz'), vpath)
        sc = sim.Scene([sim.Placement('scan_tex_box', [0, 0, 0.0201], I)], assets_root=TMP)
        img = sc.render(width=160, height=120, camera=dict(elevation=-40.0))
        assert sim.load_visual('scan_tex_box', TMP).kind == 'legacy_vertex_colors'
        assert colour_masks(img)[1].sum() > 200
    finally:
        vpath.write_bytes(good)


def test_many_copies():
    """Report only: 150 copies of real scans (several scales) rendered at 1200x900."""
    import resource
    ids = [i for i in scans.list_scans() if sim.load_visual(i) is not None][:15]
    if not ids:
        print('  (no imported scans with appearance: skipped)')
        return
    rng = np.random.default_rng(0)
    pl = []
    for k in range(150):
        a = ids[k % len(ids)]
        s = float(rng.choice([0.5, 0.75, 1.0, 1.25, 1.5, 2.0]))
        A = sim.get_asset(a)
        x, y = (k % 15) * 0.35 - 2.45, (k // 15) * 0.35 - 1.6
        pl.append(sim.Placement(a, [x, y, -A.bbox_min[2] * s + 1e-3], sim.quat_from_axis_angle([0, 0, 1], rng.uniform(0, 6.28)), s))
    t0 = time.perf_counter()
    sc = sim.Scene(pl)
    t1 = time.perf_counter()
    sc.render(OUT / 'many_copies.png', 1200, 900)
    t2 = time.perf_counter()
    sc.render(width=1200, height=900, camera=dict(azimuth=60.0, elevation=-35.0))
    t3 = time.perf_counter()
    info = sc.render_compile_info
    print(f'  150 copies of {len(ids)} scans: physics build {t1 - t0:.2f}s, first 1200x900 render {t2 - t1:.2f}s '
          f'(render model + GL upload), next render {t3 - t2:.3f}s; {info["n_meshes"]} meshes, '
          f'{info["n_textures"]} textures, {info["nmeshvert"]} mesh verts, {info["ntexdata"] / 1e6:.1f} MB texels; '
          f'peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB')
    sc.close()


BOX = np.array([0.06, 0.05, 0.08])         # object standing on a base in the base-removal tests


def _coloured(m, rgb):
    m.visual = trimesh.visual.ColorVisuals(m, face_colors=np.tile([*rgb, 255], (len(m.faces), 1)).astype(np.uint8))
    return m


def write_on_base(path, base='sheet', tilt_deg=0.0):
    """PLY of a red box (BOX) standing on a blue base: 'sheet' = an open 0.30 x 0.25 m grid one surface thick (what
    a phone scan keeps of the table), 'slab' = a closed 0.30 x 0.25 x 0.01 m board, None = the box alone. The whole
    scene is optionally tilted about x (a scan whose up axis is a little off)."""
    box = trimesh.creation.box(extents=BOX)
    z0 = 0.01 if base == 'slab' else 0.0
    box.apply_translation([0, 0, z0 + BOX[2] / 2])
    parts = [_coloured(box, (220, 30, 30))]
    if base == 'sheet':
        nx, ny = 12, 10
        x, y = np.meshgrid(np.linspace(-0.15, 0.15, nx + 1), np.linspace(-0.125, 0.125, ny + 1), indexing='ij')
        V = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
        k = lambda i, j: i * (ny + 1) + j
        F = [f for i in range(nx) for j in range(ny)
             for f in ((k(i, j), k(i + 1, j), k(i + 1, j + 1)), (k(i, j), k(i + 1, j + 1), k(i, j + 1)))]
        parts.append(_coloured(trimesh.Trimesh(V, F, process=False), (30, 30, 220)))
    elif base == 'slab':
        slab = trimesh.creation.box(extents=(0.30, 0.25, 0.01))
        slab.apply_translation([0, 0, 0.005])
        for _ in range(3):
            slab = slab.subdivide()
        parts.append(_coloured(slab, (30, 30, 220)))
    m = trimesh.util.concatenate(parts)
    if tilt_deg:
        m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(tilt_deg), [1, 0, 0]))
    m.export(path)
    return path


def write_plate(path):
    """A closed plate: flat 18 cm well, rim rising to 2.2 cm at 26 cm across (a flat object that is itself a slab)."""
    prof = np.array([[0, 0], [0.09, 0], [0.13, 0.018], [0.13, 0.022], [0.125, 0.022], [0.085, 0.004], [0, 0.004]])
    m = trimesh.creation.revolve(prof, sections=64)
    _coloured(m, (240, 240, 240)).export(path)
    return path


def _face_colours(vis):
    """Mean texture colour per visual face (face colours are baked to one texel per face)."""
    tex = np.asarray(Image.open(__import__('io').BytesIO(vis['texture_png'].tobytes())).convert('RGB'))
    h, w = tex.shape[:2]
    uv = vis['uv'][vis['face_uv']].mean(1)
    return tex[np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]


def test_base_removal():
    d = TMP / 'base'
    d.mkdir(exist_ok=True)
    root = TMP / 'base_root'
    ext = lambda a: a.bbox_max - a.bbox_min
    # a box on an open sheet: auto finds the sheet, cuts it from collision and visual alike, and keeps the box whole
    src = write_on_base(d / 'box_on_sheet.ply', 'sheet')
    info = scans.find_base(*scans._load(src)[:2])
    assert info is not None and info['is_base'] and info['tilt_deg'] < 0.5, info
    a, st, vis = scans.build_scan(src, name='on_sheet', log=lambda *x: None)
    # the box is now open where it stood (as a scanned object is): an open scan's collision pieces have walls of at
    # least build_assets.THICK_LO (3 mm), so the extents may grow by up to that much
    assert (ext(a) > BOX - 0.001).all() and (ext(a) < BOX + 0.0035).all(), ext(a)
    assert st['base'] and scans.check_alignment(vis, a) < 0.01
    col = _face_colours(vis)
    assert len(col) and (col[:, 0] > 150).all() and (col[:, 2] < 100).all(), 'base faces left in the visual mesh'
    k, _, kvis = scans.build_scan(src, name='on_sheet', base='keep', log=lambda *x: None)
    assert np.abs(ext(k)[:2] - (0.30, 0.25)).max() < 0.002 and (_face_colours(kvis)[:, 2] > 150).any()
    # longest_m measures the object without its base; a tilted scan is levelled by the base plane
    a2, _, _ = scans.build_scan(write_on_base(d / 'tilted.ply', 'sheet', tilt_deg=12.0), name='tilted', longest_m=0.16,
                                log=lambda *x: None)
    assert (ext(a2) > 2 * BOX - 0.002).all() and (ext(a2) < 2 * BOX + 0.0045).all(), ext(a2)
    assert abs(float(np.max(ext(a2))) - 0.16) < 0.0035
    # the cut is remembered: set_visual / manifest appearance updates apply the same plane
    scans.add_scan(src, name='on_sheet', root=root, log=lambda *x: None)
    row = scans._index_row('scan_on_sheet', root)
    assert scans._row_base(row) is not None
    scans.set_visual('on_sheet', src, root=root, log=lambda *x: None)        # strict alignment check inside
    v2 = np.load(sim.visual_path('scan_on_sheet', root))
    assert (_face_colours(v2)[:, 2] < 100).all() and 'base_plane' in v2.files
    # objects that are slabs themselves, or stand on a closed board, are left alone by auto
    plate = write_plate(d / 'plate.ply')
    assert scans.find_base(*scans._load(plate)[:2]) is None
    p_auto, s_auto, _ = scans.build_scan(plate, name='plate', log=lambda *x: None)
    p_keep, _, _ = scans.build_scan(plate, name='plate', base='keep', log=lambda *x: None)
    assert s_auto['base'] == '' and np.array_equal(p_auto.hull_verts, p_keep.hull_verts) and p_auto.mass == p_keep.mass
    assert np.abs(ext(p_auto) - (0.26, 0.26, 0.022)).max() < 0.003, ext(p_auto)
    slab = write_on_base(d / 'box_on_slab.ply', 'slab')
    s_auto, st, _ = scans.build_scan(slab, name='on_slab', log=lambda *x: None)
    assert st['base'] == '' and np.abs(ext(s_auto)[:2] - (0.30, 0.25)).max() < 0.002
    s_rm, st, vis = scans.build_scan(slab, name='on_slab', base='remove', log=lambda *x: None)
    assert st['base'] and (ext(s_rm) > BOX - 0.001).all() and (ext(s_rm) < BOX + 0.0035).all(), ext(s_rm)
    assert (_face_colours(vis)[:, 2] < 100).all()
    try:
        scans.build_scan(write_on_base(d / 'box.ply', None), name='box', base='remove', log=lambda *x: None)
        raise AssertionError('--base remove without any supporting plane must fail')
    except ValueError:
        pass


TESTS = [test_import_textured_obj, test_render_texture_orientation, test_physics_unchanged, test_sharing_and_scale,
         test_vertex_colors_and_multi_texture_glb, test_decimation, test_set_visual_and_fallbacks, test_base_removal,
         test_many_copies]


if __name__ == '__main__':
    only = sys.argv[1:]
    failed = 0
    try:
        for t in TESTS:
            if only and t.__name__ not in only:
                continue
            t0 = time.time()
            try:
                t()
                print(f'PASS {t.__name__} ({time.time() - t0:.1f}s)')
            except Exception as e:
                failed += 1
                import traceback
                traceback.print_exc()
                print(f'FAIL {t.__name__}: {e!r}')
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print('all passed' if not failed else f'{failed} failed')
    sys.exit(1 if failed else 0)
