"""Made-up RGB-D frames of a cluttered table, for working without a phone.

The scene is ray-cast exactly: a table top, a floor, and boxes and cylinders standing on the table. The depth image is
lower resolution than the colour image, as on an iPhone, so the code that scales the camera matrix is exercised too.
"""
from dataclasses import dataclass

import numpy as np

from .scan import Frame

TABLE_THICKNESS = 0.03
FLOOR_Z = -0.75
TABLE_RGB = np.array([176, 128, 82])
FLOOR_RGB = np.array([120, 124, 130])
LIGHT = np.array([0.3, -0.5, 1.0]) / np.linalg.norm([0.3, -0.5, 1.0])


@dataclass
class Thing:
    """A box (radius None) or an upright cylinder standing on the table top."""
    centre_xy: tuple
    size: tuple            # box: (x, y, z); cylinder: (diameter, diameter, height)
    yaw: float = 0.0
    radius: float | None = None
    rgb: tuple = (200, 60, 60)


DEFAULT_CLUTTER = [
    Thing((-0.30, 0.10), (0.23, 0.16, 0.035), 0.3, rgb=(60, 90, 170)),        # a book
    Thing((0.05, -0.12), (0.09, 0.09, 0.10), radius=0.045, rgb=(230, 230, 225)),  # a mug
    Thing((0.32, 0.12), (0.34, 0.24, 0.025), -0.2, rgb=(40, 40, 45)),         # a laptop, closed
    Thing((-0.05, 0.18), (0.07, 0.07, 0.22), radius=0.035, rgb=(60, 160, 90)),   # a bottle
]


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """4x4 camera -> world, OpenCV axes (x right, y down, z forward)."""
    eye, target, up = map(np.asarray, (eye, target, up))
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, down, forward], 1)
    pose[:3, 3] = eye
    return pose


def _hit_box(origin, direction, lo, hi):
    """Distance along each ray to an axis-aligned box, and the normal there (inf where missed)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        t1, t2 = (lo - origin) / direction, (hi - origin) / direction
    near, far = np.minimum(t1, t2), np.maximum(t1, t2)
    t_near, t_far = np.nanmax(near, -1), np.nanmin(far, -1)
    hit = (t_near <= t_far) & (t_far > 0) & (t_near > 0)
    axis = np.nanargmax(near, -1)
    normal = np.zeros(direction.shape)
    rows = np.arange(len(direction))
    normal[rows, axis] = -np.sign(direction[rows, axis])
    return np.where(hit, t_near, np.inf), normal


def _hit_thing(origin, direction, thing):
    cx, cy = thing.centre_xy
    if thing.radius is None:
        cos, sin = np.cos(-thing.yaw), np.sin(-thing.yaw)
        rot = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
        local_origin = (origin - [cx, cy, 0]) @ rot.T
        local_direction = direction @ rot.T
        half = np.array(thing.size[:2]) / 2
        t, local_normal = _hit_box(local_origin, local_direction, np.array([-half[0], -half[1], 0]), np.array([half[0], half[1], thing.size[2]]))
        return t, local_normal @ rot  # back to world (rot is orthonormal)
    r, h = thing.radius, thing.size[2]
    ox, oy = origin[0] - cx, origin[1] - cy
    dx, dy = direction[:, 0], direction[:, 1]
    a, b, c = dx ** 2 + dy ** 2, 2 * (ox * dx + oy * dy), ox ** 2 + oy ** 2 - r ** 2
    disc = b ** 2 - 4 * a * c
    with np.errstate(invalid='ignore', divide='ignore'):
        t_side = (-b - np.sqrt(disc)) / (2 * a)
    z_side = origin[2] + t_side * direction[:, 2]
    side_ok = (disc >= 0) & (t_side > 0) & (z_side >= 0) & (z_side <= h)
    with np.errstate(divide='ignore', invalid='ignore'):
        t_top = (h - origin[2]) / direction[:, 2]
    top_xy = origin[:2] + t_top[:, None] * direction[:, :2]
    top_ok = (t_top > 0) & (((top_xy[:, 0] - cx) ** 2 + (top_xy[:, 1] - cy) ** 2) <= r ** 2)
    t = np.where(side_ok, t_side, np.inf)
    t = np.where(top_ok & (t_top < t), t_top, t)
    normal = np.zeros(direction.shape)
    side_xy = origin[:2] + np.where(np.isfinite(t_side), t_side, 0)[:, None] * direction[:, :2] - [cx, cy]
    normal[:, :2] = side_xy / r
    normal[top_ok & (t == t_top)] = [0, 0, 1]
    return t, normal


def render(camera_pose, K, width, height, table_size=(1.2, 0.7), things=DEFAULT_CLUTTER):
    """Depth (z along the camera axis, metres) and colour of the scene; camera_pose is camera -> world."""
    v, u = np.mgrid[:height, :width] + 0.5
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    direction = rays @ camera_pose[:3, :3].T
    origin = camera_pose[:3, 3]
    half = np.array(table_size) / 2
    t_table, n_table = _hit_box(origin, direction, np.array([-half[0], -half[1], -TABLE_THICKNESS]), np.array([half[0], half[1], 0.0]))
    with np.errstate(divide='ignore', invalid='ignore'):
        t_floor = (FLOOR_Z - origin[2]) / direction[:, 2]
    t_floor = np.where(t_floor > 0, t_floor, np.inf)
    best_t, best_rgb, best_normal = t_floor, np.tile(FLOOR_RGB, (len(direction), 1)).astype(float), np.tile([0.0, 0, 1], (len(direction), 1))
    for t, rgb, normal in [(t_table, TABLE_RGB, n_table)] + [(*_hit_thing(origin, direction, thing)[:1], np.array(thing.rgb), _hit_thing(origin, direction, thing)[1]) for thing in things]:
        closer = t < best_t
        best_t = np.where(closer, t, best_t)
        best_rgb[closer] = rgb
        best_normal[closer] = normal[closer]
    shade = 0.45 + 0.55 * np.clip(best_normal @ LIGHT, 0, 1)
    colour = np.clip(best_rgb * shade[:, None], 0, 255).astype(np.uint8).reshape(height, width, 3)
    depth = (best_t * rays[:, 2]).reshape(height, width)   # rays have z = 1 in camera coordinates
    depth[~np.isfinite(depth)] = 0
    return depth, colour


def camera_matrix(width, height, horizontal_fov_deg=63.0):
    f = width / 2 / np.tan(np.radians(horizontal_fov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def make_frame(eye=(0.15, -0.85, 0.62), target=(0.0, 0.02, 0.0), table_size=(1.2, 0.7), things=DEFAULT_CLUTTER,
               rgb_size=(640, 480), depth_size=(256, 192), depth_noise=0.002, seed=0):
    """A frame as the phone would send it, plus the camera pose (camera -> table frame) used to make it."""
    pose = look_at(eye, target)
    K = camera_matrix(*rgb_size)
    _, rgb = render(pose, K, *rgb_size, table_size, things)
    depth_K = np.diag([depth_size[0] / rgb_size[0], depth_size[1] / rgb_size[1], 1.0]) @ K
    depth, _ = render(pose, depth_K, *depth_size, table_size, things)
    rng = np.random.default_rng(seed)
    depth = np.where(depth > 0, depth + rng.normal(0, depth_noise, depth.shape), 0).astype(np.float32)
    return Frame(depth, rgb, K), pose
