"""A printed ArUco board (dictionary ARUCO_MIP_36h12: markers 0 to COLS x ROWS - 1 in a grid) lying flat on the
table, next to what is on it. Many markers give many corners, so the camera's pose shakes far less than with one.

The page finds the markers itself, with js-aruco2, the same library that tracks the board in the live view, so the
corner order on the photo and in every live frame always agrees. Here those corners give:
  - the photo a real scale: the table's width and depth, measured on the board's plane (it lies on the table top);
  - the board's place on the table, which the live view needs to draw the objects where the fill put them.

The board's own frame: origin at its centre, x along each marker's corner 0 -> 1 (marker 0 is top left, ids go along
rows), y along 0 -> 3, z = x cross y. The corners go clockwise on screen, so z points down into the table.
"""

COLS, ROWS = 4, 3          # markers on the board
GAP = 0.25                 # white between markers, as a share of a marker's side (scales with it, as a screen does)
import numpy as np


def homography(source, target):
    """3x3 H with target ~ H @ source, from four or more point pairs (n, 2)."""
    rows = []
    for (x, y), (u, v) in zip(np.asarray(source, float), np.asarray(target, float)):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    h = np.linalg.svd(np.asarray(rows))[2][-1]
    return h.reshape(3, 3) / h[8]


def apply(H, points):
    points = np.c_[np.asarray(points, float), np.ones(len(points))] @ H.T
    return points[:, :2] / points[:, 2:]


def square(side_m):
    """The tag's corners in its own frame (metres)."""
    return np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * side_m / 2


def board_points(markers, side_m):
    """(on the board, in pixels): every corner of the board's markers found, [{'id', 'corners'}] in pixels."""
    on_board, pixels = [], []
    for marker in markers:
        k = int(marker['id'])
        if k >= COLS * ROWS:
            continue                                    # not one of the board's
        centre = (np.array([k % COLS, k // COLS]) - [(COLS - 1) / 2, (ROWS - 1) / 2]) * side_m * (1 + GAP)
        on_board += list(centre + square(side_m))
        pixels += list(np.asarray(marker['corners'], float).reshape(4, 2))
    return np.array(on_board).reshape(-1, 2), np.array(pixels).reshape(-1, 2)


def table_size(table_corners_px, on_board, board_px):
    """(width, depth) in metres of the table top (corners front left, front right, back right, back left, in photo
    pixels), measured on the board's plane. Rough when the board is small next to the table, but in metres."""
    c = apply(homography(board_px, on_board), table_corners_px)
    width = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
    depth = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
    return float(width), float(depth)


def tag_from_table(photo_from_table, on_board, board_px):
    """4x4 from the scan's table frame (x, y on the top, z up) to the board's frame. photo_from_table: the 3x3
    homography from the table plane to photo pixels, in the same pixels as board_px."""
    c = apply(np.linalg.inv(photo_from_table), board_px)
    a, b = on_board - on_board.mean(0), c - c.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    Q = u @ vt                                   # b ~ a Q: the board's axes on the table (a mirror: its z points down)
    X, Y = np.r_[Q[0], 0.0], np.r_[Q[1], 0.0]
    table_from_tag = np.eye(4)
    table_from_tag[:3, :3] = np.c_[X, Y, np.cross(X, Y)]
    table_from_tag[:2, 3] = c.mean(0) - on_board.mean(0) @ Q
    return np.linalg.inv(table_from_tag)
