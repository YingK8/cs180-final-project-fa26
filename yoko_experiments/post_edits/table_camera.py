"""Where the camera was, from a photo of a rectangular table top whose four corners were clicked.

The corners give the homography from the table plane to the photo. With square pixels and the principal point
at the photo's centre, that homography also fixes the focal length (the two table edges must be at right angles)
and the table's depth-to-width ratio (they must be equally long once the focal length is known), so only the
width has to be typed. When the photo is taken straight down, the focal length cannot be read off the table;
a typical webcam field of view is assumed instead.

Frames: the table frame is the generated scenes' (x along the first clicked edge, the width; y across; z up from
the table top; origin at the table's centre). The camera frame is the usual one in vision (x right, y down,
z forward); `gl_camera_pose` turns it into pyrender's.
"""

import math

import numpy as np

DEFAULT_FOV_DEG = 65.0                 # horizontal field of view assumed when the photo cannot tell (webcams: 60-78)
FOCAL_RANGE = (0.3, 5.0)               # accepted focal lengths, in photo widths
DEPTH_RANGE_M = (0.15, 4.0)


def homography(src, dst):
    """3x3 H with dst ~ H src for four or more point pairs (normalised direct linear transform)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)

    def normaliser(points):
        centre = points.mean(0)
        scale = math.sqrt(2) / max(np.linalg.norm(points - centre, axis=1).mean(), 1e-12)
        return np.array([[scale, 0, -scale * centre[0]], [0, scale, -scale * centre[1]], [0, 0, 1]])

    Ts, Td = normaliser(src), normaliser(dst)
    s = (Ts @ np.column_stack([src, np.ones(len(src))]).T).T
    d = (Td @ np.column_stack([dst, np.ones(len(dst))]).T).T
    rows = []
    for (x, y, _), (u, v, _) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    H = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]


def cross_2d(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def check_corners(corners, image_size, outside=0.05):
    """The four clicked corners as an array, or ValueError saying what is wrong with them. A corner may be up to
    `outside` photo widths (heights) beyond the photo's edge, for tables the frame cuts off."""
    corners = np.asarray(corners, float)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError('click exactly four table corners')
    width, height = image_size
    if (corners[:, 0] < -outside * width).any() or (corners[:, 1] < -outside * height).any() \
            or (corners[:, 0] > (1 + outside) * width).any() or (corners[:, 1] > (1 + outside) * height).any():
        raise ValueError('a corner lies outside the photo')
    edges = np.roll(corners, -1, 0) - corners
    turns = cross_2d(edges, np.roll(edges, -1, 0))
    if not ((turns > 0).all() or (turns < 0).all()):
        raise ValueError('the corners must go around the table in order (front left, front right, back right, back left)')
    if abs(cross_2d(corners[2] - corners[0], corners[3] - corners[1])) / 2 < 1e-3 * width * height:
        raise ValueError('the marked table is too small in the photo')
    return corners


def focal_from_rectangle(corners, principal):
    """Focal length (pixels) that makes the clicked rectangle's corners right angles, or None if the photo cannot tell."""
    unit_square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    h1, h2, _ = homography(unit_square, corners - principal).T
    if abs(h1[2] * h2[2]) < 1e-12:
        return None
    f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / (h1[2] * h2[2])
    return math.sqrt(f2) if np.isfinite(f2) and f2 > 0 else None


def solve_camera(corners, image_size, width_m, depth_m=None, fov_deg=DEFAULT_FOV_DEG, outside=0.05):
    """Camera intrinsics and pose from the clicked table corners (front left, front right, back right, back left,
    in photo pixels) and the table's width (the first edge). Without depth_m the depth comes from the photo."""
    corners = check_corners(corners, image_size, outside)
    width, height = image_size
    principal = np.array([width / 2, height / 2])
    focal = focal_from_rectangle(corners, principal)
    focal_estimated = focal is not None and FOCAL_RANGE[0] * width <= focal <= FOCAL_RANGE[1] * width
    if not focal_estimated:
        focal = width / (2 * math.tan(math.radians(fov_deg) / 2))
    K_inv = np.linalg.inv(np.array([[focal, 0, 0], [0, focal, 0], [0, 0, 1]]))
    depth_estimated = depth_m is None
    if depth_estimated:
        h1, h2, _ = (K_inv @ homography([(0, 0), (1, 0), (1, 1), (0, 1)], corners - principal)).T
        depth_m = width_m * np.linalg.norm(h2) / np.linalg.norm(h1)
    if not DEPTH_RANGE_M[0] <= depth_m <= DEPTH_RANGE_M[1]:
        raise ValueError(f'the table would be {depth_m:.2f} m deep; type its depth, or check the corners and width')
    for side in (1.0, -1.0):        # the clicks may go round either way; the camera must end up above the table
        table = np.array([(-width_m / 2, -side * depth_m / 2), (width_m / 2, -side * depth_m / 2),
                          (width_m / 2, side * depth_m / 2), (-width_m / 2, side * depth_m / 2)])
        columns = K_inv @ homography(table, corners - principal)
        scale = (np.linalg.norm(columns[:, 0]) + np.linalg.norm(columns[:, 1])) / 2
        if columns[2, 2] < 0:
            scale = -scale          # the table is in front of the camera
        r1, r2, t = (columns / scale).T
        U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
        rotation = U @ Vt
        if np.linalg.det(rotation) < 0:
            continue
        camera_centre = -rotation.T @ t
        if camera_centre[2] > 0:
            camera = dict(focal=focal, cx=principal[0], cy=principal[1], width=width, height=height,
                          rotation=rotation, translation=t, width_m=float(width_m), depth_m=float(depth_m),
                          focal_estimated=bool(focal_estimated), depth_estimated=bool(depth_estimated))
            camera['reprojection_px'] = float(np.abs(project(camera, np.column_stack([table, np.zeros(4)])) - corners).max())
            return camera
    raise ValueError('these corners do not look like a table seen from above')


def project(camera, points):
    """Pixels (n, 2) of table-frame points (n, 3); points behind the camera come out as NaN."""
    in_camera = np.asarray(points, float) @ camera['rotation'].T + camera['translation']
    z = np.where(in_camera[:, 2] > 1e-6, in_camera[:, 2], np.nan)
    return np.column_stack([camera['focal'] * in_camera[:, 0] / z + camera['cx'],
                            camera['focal'] * in_camera[:, 1] / z + camera['cy']])


def gl_camera_pose(camera):
    """4x4 camera-to-table pose in pyrender's convention (x right, y up, looking along -z)."""
    pose = np.eye(4)
    pose[:3, :3] = camera['rotation'].T @ np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = -camera['rotation'].T @ camera['translation']
    return pose


def summary(camera):
    """The camera as JSON-friendly numbers."""
    return {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in camera.items()}
