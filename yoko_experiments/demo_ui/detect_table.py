"""Find the table top and the things on it in one photo, for the page to show as editable marks.

The outline and the things come from edges and colour (edge_table.py: Canny, Hough, region growing), in about a
second. Mask R-CNN (below) is optional: name_things gives the things names, and detect(use_net=True) also tries its
table mask as a starting region.

torchvision's Mask R-CNN (COCO, weights downloaded once, about 170 MB) finds a "dining table" and everyday things
(cups, bottles, laptops, books, keyboards, ...). The table's four corners come from its mask:
  1. the mask without thin parts (legs) and holes (things standing on it), its largest piece;
  2. its convex hull, cut down to the four corners that keep the most area;
  3. each side refitted as a straight line through the mask's edge near it, and the corners where the lines meet.
Corners may lie outside the photo when the table is cut off by the frame; the lines still say where they are.
Things count as on the table when the middle of their bottom edge is on the table top.
"""
import threading

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

MIN_TABLE_SCORE = 0.3
MIN_THING_SCORE = 0.4
NOT_ON_TABLES = {'person', 'dining table', 'chair', 'couch', 'bed', 'toilet', 'bench', 'refrigerator', 'oven',
                 'car', 'bicycle', 'motorcycle', 'bus', 'truck', 'train', 'airplane', 'boat', 'horse', 'cow', 'elephant',
                 'bear', 'zebra', 'giraffe', 'sheep', 'tv'}
DETECT_SIDE = 1024          # pixels; the photo is shrunk to this before detection
MAX_OUTSIDE = 0.6           # a corner may be this many photo widths (heights) outside the photo
NAME_IOU = 0.3             # an edge-found thing takes Mask R-CNN's name for it at this overlap
ADD_SCORE = 0.7            # Mask R-CNN things the edges missed are added from this score
INSIDE_ANOTHER = 0.8        # a box this much inside a bigger kept box is a part of it (a laptop's keyboard)

_model = None
_lock = threading.Lock()


def model():
    """The detector and its class names, loaded on first use."""
    global _model
    with _lock:
        if _model is None:
            from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
            weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            _model = maskrcnn_resnet50_fpn_v2(weights=weights).eval(), weights.meta['categories']
        return _model


def run_detector(rgb):
    """[(name, score, box (x0, y0, x1, y1), mask (h, w) bool)] in the photo's pixels."""
    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image
    net, names = model()
    height, width = rgb.shape[:2]
    factor = min(1.0, DETECT_SIDE / max(width, height))
    small = Image.fromarray(rgb).resize((round(width * factor), round(height * factor))) if factor < 1 else Image.fromarray(rgb)
    with _lock, torch.no_grad():
        out = net([TF.to_tensor(small)])[0]
    found = []
    for box, label, score, mask in zip(out['boxes'], out['labels'], out['scores'], out['masks']):
        found.append((names[int(label)], float(score), (box.numpy() / factor).tolist(), mask[0].numpy() > 0.5))
    return found, factor


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def visvalingam(points, keep=4):
    """The polygon cut down to `keep` vertices, each time dropping the one whose triangle with its neighbours is smallest."""
    points = [np.asarray(p, float) for p in points]
    while len(points) > keep:
        areas = [abs(cross(points[i] - points[i - 1], points[(i + 1) % len(points)] - points[i - 1])) for i in range(len(points))]
        points.pop(int(np.argmin(areas)))
    return np.array(points)


def fit_line(points):
    """(point, unit direction) of the total-least-squares line through points."""
    centre = points.mean(0)
    direction = np.linalg.svd(points - centre, full_matrices=False)[2][0]
    return centre, direction


def meet(line_a, line_b):
    (p, d), (q, e) = line_a, line_b
    matrix = np.array([d, -e]).T
    if abs(np.linalg.det(matrix)) < 1e-9:
        return None
    s, _ = np.linalg.solve(matrix, q - p)
    return p + s * d


def corners_from_mask(mask):
    """Four corners (front left, front right, back right, back left) of the table top in a mask, or None."""
    height, width = mask.shape
    mask = ndimage.binary_fill_holes(mask)
    thin = max(3, round(0.04 * max(np.ptp(np.nonzero(mask)[1]) if mask.any() else 0, 1)))
    opened = ndimage.maximum_filter(ndimage.minimum_filter(mask, thin), thin)   # opening: legs and thin edges go
    labels, count = ndimage.label(opened)
    if count == 0:
        return None
    mask = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    if mask.sum() < 0.01 * height * width:
        return None
    edge = np.argwhere(mask & ~ndimage.binary_erosion(mask, border_value=0))[:, ::-1].astype(float)   # x, y
    on_frame = (edge[:, 0] <= 1) | (edge[:, 0] >= width - 2) | (edge[:, 1] <= 1) | (edge[:, 1] >= height - 2)
    hull = edge[ConvexHull(edge).vertices]
    rough = visvalingam(hull, 4)
    real_edge = edge[~on_frame]                                       # where the photo's border cuts the table, it is no table edge
    sides = []
    for i in range(4):
        a, b = rough[i], rough[(i + 1) % 4]
        direction = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        normal = np.array([-direction[1], direction[0]])
        along = (real_edge - a) @ direction
        near = (np.abs((real_edge - a) @ normal) < 0.03 * np.hypot(height, width)) & (along > 0.1 * np.linalg.norm(b - a)) & (along < 0.9 * np.linalg.norm(b - a))
        sides.append(fit_line(real_edge[near]) if near.sum() >= 10 else (a, direction))
    corners = [meet(sides[i - 1], sides[i]) for i in range(4)]
    if any(c is None for c in corners):
        return None
    corners = np.array(corners)
    if (corners[:, 0] < -MAX_OUTSIDE * width).any() or (corners[:, 0] > (1 + MAX_OUTSIDE) * width).any() \
            or (corners[:, 1] < -MAX_OUTSIDE * height).any() or (corners[:, 1] > (1 + MAX_OUTSIDE) * height).any():
        corners = rough                                               # the lines meet far away: keep the hull's corners
    return in_table_order(corners)


def in_table_order(corners):
    """Front left, front right, back right, back left: the front edge is the lowest in the photo."""
    corners = np.asarray(corners, float)
    centre = corners.mean(0)
    corners = corners[np.argsort(np.arctan2(corners[:, 1] - centre[1], corners[:, 0] - centre[0]))]   # clockwise on screen
    lowest = max(range(4), key=lambda i: corners[i, 1] + corners[(i + 1) % 4, 1])
    edge = [corners[lowest], corners[(lowest + 1) % 4]]                # the front edge, as a pair going clockwise
    start = lowest if edge[0][0] < edge[1][0] else (lowest + 1) % 4
    step = 1 if edge[0][0] < edge[1][0] else -1
    return np.array([corners[(start + step * k) % 4] for k in range(4)])


def inside_quad(point, quad):
    signs = [cross(quad[(i + 1) % 4] - quad[i], point - quad[i]) for i in range(4)]
    return all(s >= 0 for s in signs) or all(s <= 0 for s in signs)


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def overlap_share(box, other):
    """How much of `box` lies inside `other`."""
    x0, y0, x1, y1 = box
    inter = max(0, min(x1, other[2]) - max(x0, other[0])) * max(0, min(y1, other[3]) - max(y0, other[1]))
    return inter / max((x1 - x0) * (y1 - y0), 1e-9)


def within_limits(corners, width, height):
    return corners is not None and not ((corners[:, 0] < -MAX_OUTSIDE * width).any() or (corners[:, 0] > (1 + MAX_OUTSIDE) * width).any()
                                        or (corners[:, 1] < -MAX_OUTSIDE * height).any() or (corners[:, 1] > (1 + MAX_OUTSIDE) * height).any())


def detect(rgb, use_net=False):
    """{'corners': 4 x [x, y] or None, 'things': [{'box', 'label', 'score'}], 'problem': text or None, 'how': ...}.
    The corners and the unlabelled things come from edges and colour (edge_table.py); Mask R-CNN, when torchvision
    is there, adds its table mask as a second starting region and names the things it recognises."""
    import edge_table
    height, width = rgb.shape[:2]
    found, prior = [], None
    if use_net:
        try:
            found, _ = run_detector(rgb)
        except ImportError:
            found = []
        tables = [f for f in found if f[0] == 'dining table' and f[1] >= MIN_TABLE_SCORE]
        if tables:
            prior = max(tables, key=lambda f: f[1] * f[3].sum())[3]
    edges = edge_table.find_table(rgb, prior)
    corners = edges['corners']
    if not within_limits(corners, width, height):
        return {'corners': None, 'things': [], 'problem': 'The table\u2019s outline was not found. Click its four corners yourself.'}
    corners = in_table_order(corners)
    named = []                                                        # Mask R-CNN's things standing on the table
    for name, score, box, _ in found:
        x0, y0, x1, y1 = box
        if name not in NOT_ON_TABLES and score >= MIN_THING_SCORE and inside_quad(np.array([(x0 + x1) / 2, y1 - 0.05 * (y1 - y0)]), corners):
            named.append((name, score, box))
    things = []
    for box in sorted(edges['boxes'], key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):   # the edge-found things lead
        match = max(named, key=lambda n: iou(box, n[2]), default=None)
        label = match[0] if match is not None and iou(box, match[2]) > NAME_IOU else 'thing'
        things.append({'box': [round(float(v), 1) for v in box], 'label': label, 'score': None})
    for name, score, box in sorted(named, key=lambda n: -n[1]):     # and confident ones the edges missed
        if score >= ADD_SCORE and not any(iou(box, t['box']) > 0.2 or overlap_share(box, t['box']) > 0.5 for t in things):
            things.append({'box': [round(v, 1) for v in box], 'label': name, 'score': round(score, 2)})
    return {'corners': corners.round(1).tolist(), 'things': things, 'problem': None, 'edge_support': round(edges['support'], 2),
            'round': edges.get('round', False)}


def name_things(rgb, boxes):
    """Mask R-CNN's name for each box (where one of its detections overlaps it enough), else None."""
    found, _ = run_detector(rgb)
    named = [(name, box) for name, score, box, _ in found if name not in NOT_ON_TABLES and score >= MIN_THING_SCORE]
    out = []
    for box in boxes:
        match = max(named, key=lambda n: iou(box, n[1]), default=None)
        out.append(match[0] if match is not None and iou(box, match[1]) > NAME_IOU else None)
    return out
