"""Checks of the 3D drawing. The OpenGL ones are skipped where there is no OpenGL, and the ones that need Kevin's
model library are skipped when assets/meshes is empty. Run: uv run pytest"""
import numpy as np
import pytest
import trimesh
from scipy import ndimage

from tablefill import draw, fill, meshes, model, render, scan, synthetic, theme
from tablefill.fill import FillResult

needs_gl = pytest.mark.skipif(not render.available(), reason='no OpenGL here')
needs_library = pytest.mark.skipif(meshes.load() is None, reason='no 3D models in assets/meshes')


def cube_model(colour=(0.9, 0.1, 0.1, 1.0)):
    """A made-up model: a 1 x 2 x 3 block (so its sides can be told apart)."""
    block = trimesh.creation.box(extents=(1.0, 2.0, 3.0))
    faces = block.faces
    positions = block.vertices[faces].reshape(-1, 3).astype(np.float32)
    normals = np.repeat(block.face_normals, 3, 0).astype(np.float32)
    colours = np.tile(np.array(colour, np.float32), (len(positions), 1))
    part = meshes.Part(positions, normals, colours, None, None)
    return meshes.Model('cube', np.array([1.0, 2.0, 3.0], np.float32), [part], positions.min(0), positions.max(0))


class CubeLibrary:
    def __init__(self):
        self.cube = cube_model()

    def pick(self, class_name, box_size):
        return 'cube'

    def model(self, uid):
        return self.cube


@pytest.fixture(scope='module')
def frame_and_scan():
    frame, _ = synthetic.make_frame()
    return frame, scan.scan_table(frame)


def result_with(boxes):
    boxes = np.array(boxes, np.float32).reshape(-1, 8)
    return FillResult(boxes, [-1] * len(boxes), ['box'] * len(boxes), np.zeros((0, 8), np.float32), None, [], [None] * len(boxes))


def test_model_fills_its_box_exactly():
    box = np.array([0.1, -0.2, 0.04, 0.3, 0.12, 0.08, 0, 0.6])        # long side along x, so a quarter turn is needed
    cube = cube_model()
    transform = cube.to_box(box)
    corners = np.array([[x, y, z] for x in (cube.low[0], cube.high[0]) for y in (cube.low[1], cube.high[1])
                        for z in (cube.low[2], cube.high[2])])
    placed = corners @ transform[:3, :3].T + transform[:3, 3]
    expected = draw.box_corners(box)
    distances = np.linalg.norm(placed[:, None] - expected[None], axis=-1)
    assert distances.min(1).max() < 1e-6


def tallest_real_object(table_scan):
    return max(table_scan.real_objects, key=lambda thing: thing.height)


def pixel_of(frame, table_scan, point):
    camera = table_scan.to_camera(np.array([point]))[0]
    u, v = (frame.K @ camera)[:2] / camera[2]
    return int(round(v)), int(round(u))


@needs_gl
def test_new_object_hides_behind_a_real_one(frame_and_scan):
    """A small block right behind the tall bottle (seen from the phone) is hidden; the same block in front shows."""
    frame, table_scan = frame_and_scan
    bottle = tallest_real_object(table_scan)
    eye = table_scan.to_table(np.zeros(3))
    away = bottle.centre_xy - eye[:2]
    away /= np.linalg.norm(away)
    library = CubeLibrary()
    photo = frame.rgb.astype(int)
    for side, hidden in ((+1, True), (-1, False)):
        centre = bottle.centre_xy + side * 0.12 * away
        box = [*centre, 0.03, 0.03, 0.03, 0.06, 0, 0.0]
        picture = np.asarray(render.render(frame, table_scan, result_with([box]), library)).astype(int)
        v, u = pixel_of(frame, table_scan, [*centre, 0.05])
        changed = np.abs(picture[v - 1:v + 2, u - 1:u + 2] - photo[v - 1:v + 2, u - 1:u + 2]).max()
        assert (changed <= 2) if hidden else (changed > 30), (side, changed)


@needs_gl
def test_shadows_only_darken_and_stay_on_the_table(frame_and_scan):
    frame, table_scan = frame_and_scan
    free = table_scan.grid.centres()[table_scan.free]
    centre = free[np.argmin(np.linalg.norm(free - free.mean(0), axis=1))]
    box = [*centre, 0.05, 0.08, 0.08, 0.10, 0, 0.3]
    picture = np.asarray(render.render(frame, table_scan, result_with([box]), CubeLibrary())).astype(int)
    photo = frame.rgb.astype(int)
    red = (picture[..., 0] > 150) & (picture[..., 1] < 100)            # the block itself
    rest = ~ndimage.binary_dilation(red, iterations=2)                 # all but the block and its edge pixels
    assert red.sum() > 100
    assert (picture[rest] <= photo[rest] + 1).all()                    # nothing brighter: shadows only darken
    assert (picture[rest] < photo[rest] - 3).any(axis=-1).sum() > 50   # and there is a shadow
    assert (picture[:40] == photo[:40]).all()                          # the wall behind the table is untouched


@needs_library
def test_fill_with_models_uses_each_models_real_size(frame_and_scan):
    _, table_scan = frame_and_scan
    loaded, library = model.load(), meshes.load()
    result = fill.fill(table_scan, loaded, theme.resolve('kitchen', loaded.class_names, use_claude=False), seed=0, library=library)
    assert len(result.names) >= 3
    for name, box, uid in zip(result.names, result.boxes, result.models):
        uids, sizes = library.sizes(name)
        assert uid in uids
        assert np.allclose(box[3:6], sizes[uids.index(uid)], atol=1e-5)
