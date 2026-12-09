"""From one depth frame to a table: its outline, the objects already on it, and the space that is free.

The plane finder is Kevin's (kevin_experiments/07_table_plane/detect_table.ipynb on the kevin-experiments branch).
What is new here is the map of free space: a cell is free only if the camera actually saw bare table there and no
point sticks up above it. Cells hidden behind an object were not seen, so they are not free either.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

MAX_DEPTH = 1.5          # m; further points are ignored
PLANE_TOLERANCE = 0.01   # m; points this close to the plane are table
PLANE_ITERATIONS = 500
BLOB_CELL = 0.02         # m; grid for keeping the largest connected piece of the plane
CELL = 0.01              # m; resolution of the free-space map
CLUTTER_MIN = 0.012      # m above the table: lower points are table (noise, paper, cloth)
CLUTTER_MAX = 0.6        # m above the table: higher points are not on it (a person, a shelf)
CLUTTER_MIN_POINTS = 2   # points a cell needs to count as an object (single points are noise)
CLEARANCE = 0.01         # m kept clear around real objects
SEEN_CLOSING = 2         # cells; closes gaps between depth samples on bare table


@dataclass
class Frame:
    """One RGB-D frame. depth in metres (0 = no reading); K is the colour camera's matrix in rgb pixels."""
    depth: np.ndarray
    rgb: np.ndarray
    K: np.ndarray
    confidence: np.ndarray | None = None

    @property
    def depth_K(self):
        scale = np.diag([self.depth.shape[1] / self.rgb.shape[1], self.depth.shape[0] / self.rgb.shape[0], 1.0])
        return scale @ self.K

    def save(self, path):
        np.savez_compressed(path, depth=self.depth, rgb=self.rgb, K=self.K,
                            **({} if self.confidence is None else {'confidence': self.confidence}))

    @classmethod
    def load(cls, path):
        data = np.load(path)
        return cls(data['depth'], data['rgb'], data['K'], data['confidence'] if 'confidence' in data else None)


def backproject(depth, K, confidence=None):
    v, u = np.mgrid[:depth.shape[0], :depth.shape[1]]
    keep = np.isfinite(depth) & (depth > 0) & (depth < MAX_DEPTH)
    if confidence is not None and confidence.size:
        keep &= confidence == 2
    z = depth[keep]
    return np.stack([(u[keep] - K[0, 2]) * z / K[0, 0], (v[keep] - K[1, 2]) * z / K[1, 1], z], 1)


def fit_plane(points, rng):
    best = np.zeros(len(points), bool)
    for _ in range(PLANE_ITERATIONS):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-9:
            continue
        inliers = np.abs((points - a) @ (normal / np.linalg.norm(normal))) < PLANE_TOLERANCE
        if inliers.sum() > best.sum():
            best = inliers
    centre = points[best].mean(0)
    normal = np.linalg.svd(points[best] - centre, full_matrices=False)[2][-1]
    normal = normal if normal[2] < 0 else -normal  # towards the camera, which looks along +z
    return normal, -normal @ centre, np.abs((points - centre) @ normal) < PLANE_TOLERANCE


def min_area_rect(polygon):
    best = None
    for i in range(len(polygon)):
        edge = polygon[(i + 1) % len(polygon)] - polygon[i]
        edge = edge / np.linalg.norm(edge)
        R = np.array([edge, [-edge[1], edge[0]]])
        q = polygon @ R.T
        lo, hi = q.min(0), q.max(0)
        if best is None or np.prod(hi - lo) < best[0]:
            best = (np.prod(hi - lo), R, lo, hi)
    _, R, lo, hi = best
    return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) @ R


class NoTable(Exception):
    pass


def detect_table(points, seed=0):
    """Kevin's table finder: the largest plane, its largest connected piece, its outline and best rectangle (camera frame)."""
    if len(points) < 100:
        raise NoTable(f'Only {len(points)} depth points closer than {MAX_DEPTH} m. Move the phone closer to the table.')
    normal, d, inliers = fit_plane(points, np.random.default_rng(seed))
    on_plane = points[inliers]
    centre = on_plane.mean(0) - (on_plane.mean(0) @ normal + d) * normal
    e1 = np.cross(normal, [1.0, 0, 0] if abs(normal[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    E = np.stack([e1, np.cross(normal, e1)])
    uv = (on_plane - centre) @ E.T
    ij = np.floor((uv - uv.min(0)) / BLOB_CELL).astype(int)
    grid = np.zeros(ij.max(0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    labels = ndimage.label(grid)[0][ij[:, 0], ij[:, 1]]
    blob = labels == np.bincount(labels).argmax()
    uv = uv[blob]
    inliers[np.flatnonzero(inliers)[~blob]] = False
    hull = ConvexHull(uv)
    polygon = uv[hull.vertices]
    rect = min_area_rect(polygon)
    size = sorted([np.linalg.norm(rect[1] - rect[0]), np.linalg.norm(rect[2] - rect[1])], reverse=True)
    return dict(normal=normal, d=d, polygon=centre + polygon @ E, rect=centre + rect @ E, area=hull.volume, size=size, inliers=inliers)


def inside_polygon(points_xy, polygon_xy):
    """Even-odd test of many points against one simple polygon."""
    x, y = points_xy[:, 0:1], points_xy[:, 1:2]
    x1, y1 = polygon_xy[:, 0][None], polygon_xy[:, 1][None]
    x2, y2 = np.roll(polygon_xy[:, 0], -1)[None], np.roll(polygon_xy[:, 1], -1)[None]
    crosses = (y1 > y) != (y2 > y)
    with np.errstate(divide='ignore', invalid='ignore'):
        x_at_y = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    return ((crosses & (x < x_at_y)).sum(1) % 2) == 1


@dataclass
class Grid:
    """A map over the table frame's xy: cell (i, j) covers [x0 + i * CELL, x0 + (i + 1) * CELL) x [y0 + j * CELL, ...)."""
    x0: float
    y0: float
    shape: tuple

    def cell_of(self, xy):
        return np.floor((np.asarray(xy) - [self.x0, self.y0]) / CELL).astype(int)

    def centres(self):
        i, j = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), indexing='ij')
        return np.stack([self.x0 + (i + 0.5) * CELL, self.y0 + (j + 0.5) * CELL], -1)

    def mark(self, xy, values=None):
        """How many of these points fall in each cell (points outside the map are dropped)."""
        cells = self.cell_of(xy)
        keep = (cells >= 0).all(1) & (cells < self.shape).all(1)
        out = np.zeros(self.shape, int)
        np.add.at(out, (cells[keep, 0], cells[keep, 1]), 1)
        return out


@dataclass
class RealObject:
    """Something that was already on the table, as seen from the camera (its footprint and its highest point)."""
    cells: np.ndarray        # (k, 2) cells of the free-space map
    height: float            # m above the table
    centre_xy: np.ndarray


@dataclass
class TableScan:
    pose: np.ndarray             # 4x4: table frame -> camera frame (x along the long side, z up, origin on the table top)
    outline_xy: np.ndarray       # convex outline of the table top, table frame
    size: tuple                  # best rectangle, long side first (m)
    grid: Grid
    inside: np.ndarray           # cells inside the outline
    seen: np.ndarray             # cells where bare table was seen
    occupied: np.ndarray         # cells under a real object (with CLEARANCE around it)
    free: np.ndarray             # inside & seen & not occupied
    real_objects: list = field(default_factory=list)

    def to_camera(self, points_table):
        return points_table @ self.pose[:3, :3].T + self.pose[:3, 3]

    def to_table(self, points_camera):
        return (points_camera - self.pose[:3, 3]) @ self.pose[:3, :3]


def table_frame(rect, normal):
    """x along the rectangle's long side, z = the normal, origin at the rectangle's centre."""
    sides = rect[1] - rect[0], rect[2] - rect[1]
    x_axis = max(sides, key=np.linalg.norm)
    x_axis = x_axis - (x_axis @ normal) * normal
    x_axis /= np.linalg.norm(x_axis)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([x_axis, np.cross(normal, x_axis), normal], 1)
    pose[:3, 3] = rect.mean(0)
    return pose


def scan_table(frame, seed=0):
    """The table in this frame, with the objects already on it and the free space around them."""
    points = backproject(frame.depth, frame.depth_K, frame.confidence)
    table = detect_table(points, seed)
    pose = table_frame(table['rect'], table['normal'])
    to_table = lambda p: (p - pose[:3, 3]) @ pose[:3, :3]
    outline = to_table(table['polygon'])[:, :2]
    lo, hi = outline.min(0), outline.max(0)
    grid = Grid(float(lo[0]), float(lo[1]), tuple(np.ceil((hi - lo) / CELL).astype(int) + 1))
    inside = inside_polygon(grid.centres().reshape(-1, 2), outline).reshape(grid.shape)

    local = to_table(points)
    seen = grid.mark(local[table['inliers'], :2]) > 0
    seen = ndimage.binary_closing(seen, np.ones((3, 3)), iterations=SEEN_CLOSING, border_value=1) & inside
    height = local[:, 2]
    above = (height > CLUTTER_MIN) & (height < CLUTTER_MAX)
    above &= inside_polygon(local[:, :2], outline) if above.any() else above
    counts = grid.mark(local[above, :2])
    clutter = counts >= CLUTTER_MIN_POINTS
    occupied = ndimage.binary_dilation(clutter, np.ones((3, 3)), iterations=max(1, round(CLEARANCE / CELL))) if clutter.any() else clutter

    real_objects = []
    labels, count = ndimage.label(ndimage.binary_closing(clutter, np.ones((3, 3))))
    cells_of_points = grid.cell_of(local[above, :2])
    heights_above = height[above]
    for k in range(1, count + 1):
        cells = np.argwhere(labels == k)
        if len(cells) < 4:
            continue
        in_blob = labels[np.clip(cells_of_points[:, 0], 0, grid.shape[0] - 1), np.clip(cells_of_points[:, 1], 0, grid.shape[1] - 1)] == k
        top = float(np.percentile(heights_above[in_blob], 95)) if in_blob.any() else CLUTTER_MIN
        real_objects.append(RealObject(cells, top, grid.centres()[cells[:, 0], cells[:, 1]].mean(0)))
    return TableScan(pose, outline, tuple(table['size']), grid, inside, seen, occupied, inside & seen & ~occupied, real_objects)
