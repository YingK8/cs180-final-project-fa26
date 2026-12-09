"""A webcam photo as the input Grant's tablefill expects from the iPhone's LiDAR: a Frame and a TableScan.

A webcam has no depth sensor. Instead the user clicks the table top's four corners and types its width, and
yoko_experiments/post_edits/table_camera.py works out where the camera was. From that, every pixel's depth is known
as long as it shows the table top (a plane), so this module makes the depth image the phone would have sent:
  - the table top where the clicks say it is;
  - the floor 75 cm below it elsewhere (far enough that new objects are never hidden by it);
  - for each thing already on the table, its silhouette (edge_table.silhouette; else its whole box) as a wall
    standing at the thing's front edge, so new objects behind it are hidden exactly where the thing is, as Grant's
    renderer does with real depth. The depth image has the photo's own resolution, so that border is sharp.
The free-space map is built directly from the clicked rectangle (no plane fitting): the whole top is free except
where the things are. A thing's silhouette, projected onto the table plane, is the table it covers or hides from
the camera (as with LiDAR, space hidden behind a thing is not free), up to 1.5 times its width behind its front;
without a silhouette, a square as deep as the box is wide.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'grant_experiments/src'))
sys.path.insert(0, str(REPO / 'yoko_experiments/post_edits'))
import table_camera as C  # noqa: E402
from tablefill import scan as S  # noqa: E402

FLOOR_BELOW_M = 0.75        # where the floor is assumed to be, below the table top
FAR_M = 20.0                # depth of pixels that look above the horizon
MAX_DEPTH_WIDTH = 1600      # the made-up depth image has the photo's resolution, up to this width
REACH = 1.5                 # a thing covers the table up to this many times its width behind its front edge
MAX_OUTSIDE = 0.6           # a corner may be this many photo widths (heights) outside the photo, if the frame cuts it off
MAX_THING_HEIGHT_M = 0.6    # a dragged box is at most this tall (scan.CLUTTER_MAX)


def quarter_turn():
    """Rotation taking the long-side-first frame to the clicked frame, when the table is deeper than it is wide."""
    return np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def to_table_plane(K, rotation, translation, pixels):
    """Table-frame points (n, 3) where the rays through these pixels meet the table top, and their depths (NaN if
    the ray never reaches it)."""
    rays = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(K).T     # camera frame, z = 1
    normal = rotation[:, 2]                                                         # table z, in camera frame
    with np.errstate(divide='ignore', invalid='ignore'):
        depth = (normal @ translation) / (rays @ normal)
    depth = np.where(depth > 0, depth, np.nan)
    return (rays * depth[:, None] - translation) @ rotation, depth


def thing_on_table(K, rotation, translation, box_px):
    """Footprint corners (4, 2) and height of something already on the table, from a box dragged around it in the
    photo: its bottom edge is taken as the thing's front edge on the table, its footprint as deep as it is wide
    (going away from the camera), and its height as what reaches the box's top edge above its back edge."""
    x0, y0, x1, y1 = box_px
    x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    front, _ = to_table_plane(K, rotation, translation, np.array([[x0, y1], [x1, y1]], float))
    if not np.isfinite(front).all():
        return None
    left, right = front[0, :2], front[1, :2]
    width = np.linalg.norm(right - left)
    if width < 0.01:
        return None
    eye = -rotation.T @ translation
    across = (right - left) / width
    away = np.array([-across[1], across[0]])
    if away @ ((left + right) / 2 - eye[:2]) < 0:
        away = -away
    footprint = np.array([left, right, right + away * width, left + away * width])

    back = np.array([*(footprint[2] + footprint[3]) / 2, 0.0])  # the box's top edge is the thing's top at its back
    low, high = 0.0, MAX_THING_HEIGHT_M                     # the height whose top projects onto the box's top edge
    for _ in range(40):
        height = (low + high) / 2
        point = rotation @ (back + [0, 0, height]) + translation
        v = K[1, 1] * point[1] / point[2] + K[1, 2]
        low, high = (height, high) if v > y0 else (low, height)
    return footprint, (low + high) / 2


def depth_image(K, rotation, translation, size, half_extents, walls):
    """The depth the phone would have measured (metres), at `size` = (width, height) pixels of the photo's K.
    walls: (depth, mask of `size`) for each thing: where the mask is set, the thing is that far away."""
    width, height = size
    v, u = np.mgrid[:height, :width]
    pixels = np.column_stack([u.ravel(), v.ravel()]).astype(float)
    on_table, depth = to_table_plane(K, rotation, translation, pixels)
    inside = np.isfinite(depth) & (np.abs(on_table[:, 0]) <= half_extents[0]) & (np.abs(on_table[:, 1]) <= half_extents[1])
    floor_t = translation - rotation[:, 2] * FLOOR_BELOW_M               # a point on the floor, camera frame
    rays = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(K).T
    with np.errstate(divide='ignore', invalid='ignore'):
        floor = (rotation[:, 2] @ floor_t) / (rays @ rotation[:, 2])
    floor = np.where((floor > 0) & (floor < FAR_M), floor, FAR_M)
    out = np.where(inside, depth, floor).reshape(height, width)
    for wall_depth, mask in walls:
        out[mask] = np.minimum(out[mask], wall_depth)
    return out.astype(np.float32)


DEPTH_MISMATCH = 1.5        # a typed depth this far from the photo's is taken as a slip


def checked_depth(corners, image_size, width_m, depth_m):
    """(depth to use, note or None). A typed depth more than DEPTH_MISMATCH times off the depth the photo gives
    (a slip, such as the box's arrow setting it to its 15 cm minimum) squashes the table and makes every new object
    far too big, so the photo's depth is used instead and a note says so."""
    if depth_m is None:
        return None, None
    try:
        from_photo = C.solve_camera(corners, image_size, width_m, None, outside=MAX_OUTSIDE)
    except ValueError:
        return depth_m, None
    if from_photo['focal_estimated'] and not 1 / DEPTH_MISMATCH <= depth_m / from_photo['depth_m'] <= DEPTH_MISMATCH:
        return None, (f'the depth typed ({depth_m * 100:.0f} cm) does not match the photo (about '
                      f'{from_photo["depth_m"] * 100:.0f} cm), so the photo\'s was used; clear the depth box or fix it')
    return depth_m, None


def full_mask(silhouette, box, shape):
    """A thing's mask in photo pixels: its silhouette (mask, (x0, y0)) placed there, or its whole box."""
    out = np.zeros(shape, bool)
    if silhouette is not None:
        mask, (x0, y0) = silhouette
        h, w = mask.shape
        h, w = min(h, shape[0] - y0), min(w, shape[1] - x0)
        out[y0:y0 + h, x0:x0 + w] = mask[:h, :w]
    else:
        x0, y0, x1, y1 = box
        x0, x1, y0, y1 = sorted((x0, x1)) + sorted((y0, y1))
        out[max(0, int(y0)):max(0, int(np.ceil(y1)) + 1), max(0, int(x0)):max(0, int(np.ceil(x1)) + 1)] = True
    return out


def tight_box(mask):
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)] if len(xs) else None


def scan_from_photo(rgb, corners, width_m, depth_m=None, things_px=(), silhouettes=None, labels=None):
    """(Frame, TableScan, camera) for a photo (h, w, 3 uint8) whose table corners were clicked (front left, front
    right, back right, back left) and whose front edge is width_m long. things_px: boxes (x0, y0, x1, y1) around
    things already on the table; silhouettes: for each box, (mask, (x0, y0)) from edge_table.silhouette, or None;
    labels: for each box, its name ('laptop', 'thing', ...), kept on its RealObject with its front width in m.
    Raises ValueError, with a message for the user, when the clicks do not work."""
    height, width = rgb.shape[:2]
    camera = C.solve_camera(corners, (width, height), width_m, depth_m, outside=MAX_OUTSIDE)
    K = np.array([[camera['focal'], 0, camera['cx']], [0, camera['focal'], camera['cy']], [0, 0, 1.0]])
    rotation, translation = camera['rotation'], camera['translation']
    size_x, size_y = camera['width_m'], camera['depth_m']

    silhouettes = list(silhouettes) if silhouettes is not None else [None] * len(things_px)
    depth_width = min(width, MAX_DEPTH_WIDTH)
    depth_size = (depth_width, max(8, round(depth_width * height / width)))
    labels = list(labels) if labels is not None else [None] * len(things_px)
    things = []                       # (footprint square, height, covered table points or None, label)
    walls = []
    for box, outline, label in zip(things_px, silhouettes, labels):
        mask = full_mask(outline, box, (height, width))
        tight = tight_box(mask) if outline is not None else box
        thing = thing_on_table(K, rotation, translation, tight) if tight is not None else None
        if thing is None:
            continue
        square, thing_height = thing
        covered = None
        if outline is not None:
            ys, xs = np.nonzero(mask)
            if len(xs) > 20000:
                keep = np.random.default_rng(0).choice(len(xs), 20000, replace=False)
                ys, xs = ys[keep], xs[keep]
            points, _ = to_table_plane(K, rotation, translation, np.column_stack([xs, ys]).astype(float) + 0.5)
            points = points[np.isfinite(points).all(1), :2]
            front_mid = square[:2].mean(0)
            width_m_thing = np.linalg.norm(square[1] - square[0])
            away = (square[3] - square[0]) / max(width_m_thing, 1e-9)
            covered = points[(points - front_mid) @ away <= REACH * width_m_thing]
        things.append((square, thing_height, covered, label))
        front = rotation @ np.array([*square[:2].mean(0), 0.0]) + translation          # the wall stands at its front
        small = mask if depth_size == (width, height) else np.asarray(Image.fromarray(mask).resize(depth_size, Image.NEAREST))
        walls.append((float(front[2]), small))

    depth_K = np.diag([depth_size[0] / width, depth_size[1] / height, 1.0]) @ K
    depth = depth_image(depth_K, rotation, translation, depth_size, (size_x / 2, size_y / 2), walls)
    frame = S.Frame(depth, np.ascontiguousarray(rgb[..., :3]), K)

    # Grant's table frame has x along the long side
    turn = np.eye(3) if size_x >= size_y else quarter_turn()
    pose = np.eye(4)
    pose[:3, :3] = rotation @ turn
    pose[:3, 3] = translation
    long_side, short_side = max(size_x, size_y), min(size_x, size_y)
    outline = np.array([[-long_side, -short_side], [long_side, -short_side], [long_side, short_side], [-long_side, short_side]]) / 2
    lo, hi = outline.min(0), outline.max(0)
    grid = S.Grid(float(lo[0]), float(lo[1]), tuple(int(n) for n in np.ceil((hi - lo) / S.CELL).astype(int) + 1))
    centres = grid.centres().reshape(-1, 2)
    inside = S.inside_polygon(centres, outline).reshape(grid.shape)

    occupied = np.zeros(grid.shape, bool)
    real_objects = []
    for footprint, thing_height, covered, label in things:
        if covered is not None and len(covered):
            under = grid.mark(covered @ turn[:2, :2]) > 0       # clicked frame -> long-side-first frame
            under = ndimage.binary_fill_holes(ndimage.binary_closing(under, np.ones((3, 3)), border_value=0)) & inside
        else:
            under = S.inside_polygon(centres, footprint @ turn[:2, :2]).reshape(grid.shape) & inside
        if not under.any():
            continue
        cells = np.argwhere(under)
        real = S.RealObject(cells, float(thing_height), grid.centres()[cells[:, 0], cells[:, 1]].mean(0))
        real.label, real.front_width = label, float(np.linalg.norm(footprint[1] - footprint[0]))
        real_objects.append(real)
        occupied |= under
    if occupied.any():
        occupied = ndimage.binary_dilation(occupied, np.ones((3, 3)), iterations=max(1, round(S.CLEARANCE / S.CELL)))
    table = S.TableScan(pose, outline, (long_side, short_side), grid, inside, inside.copy(), occupied,
                        inside & ~occupied, real_objects)
    return frame, table, camera


def project(table, K, points):
    """Photo pixels (n, 2) of points (n, 3) in the scan's table frame."""
    in_camera = table.to_camera(np.asarray(points, float))
    return (in_camera @ K.T)[:, :2] / in_camera[:, 2:]
