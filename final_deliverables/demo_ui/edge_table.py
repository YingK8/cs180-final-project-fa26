"""The table top and the things on it, found with classical image processing (no learned model).

1. Edges (canny): Gaussian blur, Sobel gradients (convolution), non-maximum suppression, hysteresis.
2. A rough table region (table_region): k-means on Lab colour; the cluster whose connected piece is large, solid
   and in the lower middle of the photo, with its holes (the things on it) filled. A region from elsewhere (Mask
   R-CNN's table mask) can be used instead.
3. A rough quad from the region (detect_table.corners_from_mask), then each side snapped to the strongest straight
   edge near it (snap_sides): a Hough transform over the edge pixels in a band around the side whose gradient points
   across it. On the front side, where the table's thickness gives two parallel edges, the inner (upper) one is taken,
   because that is the top surface's edge. The corners are where the snapped lines meet, so they can lie outside the
   photo when the frame cuts the table off.
4. Things on the table (things_on_table): inside the table top, pixels whose colour differs from the table's (not
   just darker: shadows) or that edges enclose, cleaned with opening and closing, as connected components.
5. Each thing's silhouette (silhouette): the same test inside its box, at full resolution, so generated objects are
   hidden only by the thing itself and keep clear only of the table it really covers.
Everything works on a copy at most WORK_SIDE pixels on its long side; results are in the photo's pixels.
"""
import math

import numpy as np
from scipy import ndimage

WORK_SIDE = 640
SNAP_PASSES = 4
SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8


def srgb_to_lab(rgb):
    """CIE Lab (L 0..100) of sRGB pixels (..., 3) in 0..255."""
    c = np.asarray(rgb, np.float64) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz /= [0.95047, 1.0, 1.08883]
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def gaussian_kernel(sigma):
    radius = max(1, int(math.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-x ** 2 / (2 * sigma ** 2))
    return kernel / kernel.sum()


def blur(image, sigma):
    """Gaussian blur as two 1-D convolutions (the 2-D Gaussian is separable)."""
    kernel = gaussian_kernel(sigma)
    return ndimage.convolve1d(ndimage.convolve1d(image, kernel, axis=0, mode='reflect'), kernel, axis=1, mode='reflect')


def canny(gray, sigma=1.4, low=0.08, high=0.2):
    """Edge pixels (bool) and the gradient (gx, gy) of a grey image. Thresholds are shares of the 99th percentile of
    the gradient magnitude after non-maximum suppression, so they adapt to the photo's contrast."""
    smooth = blur(gray, sigma)
    gx, gy = ndimage.correlate(smooth, SOBEL_X, mode='reflect'), ndimage.correlate(smooth, SOBEL_X.T, mode='reflect')
    magnitude = np.hypot(gx, gy)
    direction = (np.round(np.arctan2(gy, gx) / (np.pi / 4)) % 4).astype(int)      # 0: across x, 1: diagonal, ...
    keep = np.zeros(gray.shape, bool)
    for k, (dy, dx) in enumerate([(0, 1), (1, 1), (1, 0), (1, -1)]):
        ahead = np.roll(magnitude, (-dy, -dx), (0, 1))
        behind = np.roll(magnitude, (dy, dx), (0, 1))
        keep |= (direction == k) & (magnitude >= ahead) & (magnitude >= behind)
    thin = magnitude * keep
    thin[[0, -1], :] = 0
    thin[:, [0, -1]] = 0
    if not (thin > 0).any():
        return np.zeros(gray.shape, bool), gx, gy
    reference = np.percentile(thin[thin > 0], 99)
    strong, weak = thin > high * reference, thin > low * reference
    labels, _ = ndimage.label(weak, structure=np.ones((3, 3)))                      # hysteresis: weak edges that touch strong ones
    good = np.unique(labels[strong])
    return np.isin(labels, good[good > 0]), gx, gy


def kmeans(values, k, iterations=15, seed=0):
    """Cluster labels and centres of rows of `values` (plain Lloyd's algorithm, k-means++ start)."""
    rng = np.random.default_rng(seed)
    centres = [values[rng.integers(len(values))]]
    for _ in range(1, k):
        distance = np.min([((values - c) ** 2).sum(1) for c in centres], 0)
        centres.append(values[rng.choice(len(values), p=distance / distance.sum())])
    centres = np.array(centres)
    for _ in range(iterations):
        labels = ((values[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
        centres = np.array([values[labels == j].mean(0) if (labels == j).any() else centres[j] for j in range(k)])
    return labels, centres


def convex_hull_mask(mask):
    from scipy.spatial import ConvexHull
    points = np.argwhere(mask)
    try:
        hull = points[ConvexHull(points).vertices]
    except Exception:
        return None
    return polygon_mask(hull[:, ::-1] + 0.5, mask.shape) | mask


def solidity(mask):
    from scipy.spatial import ConvexHull
    points = np.argwhere(mask)
    if len(points) < 10:
        return 0.0
    try:
        return mask.sum() / max(ConvexHull(points).volume, 1)
    except Exception:
        return 0.0


def table_region(lab, edges=None, k=6):
    """The best of candidate_regions (see there), or None."""
    regions = candidate_regions(lab, edges, k, keep=1)
    return regions[0] if regions else None


def candidate_regions(lab, edges=None, k=6, keep=4):
    """The pixels of the table top, roughly: the k-means colour cluster whose largest connected piece is big, solid
    (convex) and in the lower middle of the photo, without touching the top of the photo much; the `keep` best such
    pieces, best first. With edges, each is then completed by the areas the edges enclose ("cells") that are mostly
    that colour: shadows and uneven light break the colour cluster but not the cells."""
    height, width = lab.shape[:2]
    step = max(1, round(max(height, width) / 200))
    small = lab[::step, ::step]
    h, w = small.shape[:2]
    weights = np.array([0.5, 1.0, 1.0])                        # lightness counts half: one surface is lit unevenly
    labels, _ = kmeans(small.reshape(-1, 3) * weights, k)
    labels = labels.reshape(h, w)
    yy, xx = np.mgrid[:h, :w]
    centrality = np.exp(-((xx / w - 0.5) / 0.4) ** 2 - ((yy / h - 0.62) / 0.38) ** 2)
    scored = []
    for j in range(k):
        mask = ndimage.binary_opening(labels == j, np.ones((3, 3)))
        pieces, count = ndimage.label(mask)
        if count == 0:
            continue
        sizes = np.bincount(pieces.ravel())[1:]
        for piece in np.argsort(sizes)[::-1][:3] + 1:
            region = ndimage.binary_fill_holes(ndimage.binary_closing(pieces == piece, np.ones((5, 5))))
            area = region.sum() / (h * w)
            if not 0.03 < area < 0.85:
                continue
            top_touch = region[0].mean()
            score = (centrality * region).sum() / (h * w) * solidity(region) ** 2 * (1 - top_touch) ** 2
            scored.append((score, region))
    out = []
    for _, region in sorted(scored, key=lambda pair: -pair[0])[:keep]:
        full = np.kron(region, np.ones((step, step), bool))[:height, :width]
        full = np.pad(full, ((0, height - full.shape[0]), (0, width - full.shape[1])), mode='edge')
        out.append(complete_with_cells(grow(full, lab, edges), edges) if edges is not None else full)
    return out


def cell_regions(edges, keep=3):
    """The biggest areas the edges close off (holes, the things on the table, filled), as table candidates: a table
    top outlined all round by its own edges is one such area, whatever its colour and whatever is near it."""
    cells, count = ndimage.label(~ndimage.binary_dilation(edges, iterations=2))
    if count == 0:
        return []
    height, width = edges.shape
    yy, xx = np.mgrid[:height, :width]
    centrality = np.exp(-((xx / width - 0.5) / 0.4) ** 2 - ((yy / height - 0.62) / 0.38) ** 2)
    sizes = np.bincount(cells.ravel())
    sizes[0] = 0
    scored = []
    for index in np.argsort(sizes)[::-1][:8]:
        if not 0.03 < sizes[index] / (height * width) < 0.85:
            continue
        region = ndimage.binary_fill_holes(cells == index)
        scored.append(((centrality * region).sum() * (1 - region[0].mean()) ** 2, convex_table(region)))
    return [region for _, region in sorted(scored, key=lambda pair: -pair[0])[:keep]]


def border_share(mask):
    return np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]).mean()


def grow(seed, lab, edges):
    """The seed region flood-filled into neighbouring pixels of about its colour, never across an edge (the table's
    outline stops it; a glare or a shadow inside the table does not). If the fill leaks out to the photo's border
    through a gap in the outline, the seed is kept as it was."""
    pixels = lab[seed]
    if len(pixels) < 50:
        return seed
    median = np.median(pixels, 0)
    spread = np.median(np.abs(pixels - median), 0) * 1.4826
    chroma = np.hypot(lab[..., 1] - median[1], lab[..., 2] - median[2])
    close = (chroma < max(6.0, 3 * np.hypot(spread[1], spread[2]))) & (np.abs(lab[..., 0] - median[0]) < max(25.0, 4 * spread[0]))
    allowed = close & ~ndimage.binary_dilation(edges, iterations=1)
    grown = ndimage.binary_propagation(seed & allowed, mask=allowed) | seed
    if border_share(grown) > border_share(seed) + 0.05:
        return seed
    return ndimage.binary_fill_holes(ndimage.binary_closing(grown, np.ones((3, 3)), iterations=2))


def complete_with_cells(region, edges, share=0.5):
    """The region joined with every area between edges that it mostly covers, holes (things standing on it) filled."""
    cells, count = ndimage.label(~ndimage.binary_dilation(edges, iterations=2))
    if count == 0:
        return region
    inside = np.bincount(cells[region], minlength=count + 1)
    size = np.bincount(cells.ravel(), minlength=count + 1)
    chosen = (inside / np.maximum(size, 1) > share) & (size > 20)
    chosen[0] = False
    joined = ndimage.binary_closing(region | chosen[cells], np.ones((3, 3)), iterations=2)
    return convex_table(joined)


def convex_table(mask, keep_share=0.15):
    """The table top as one convex piece: thin parts (legs) removed, then every piece at least keep_share the size
    of the largest kept (a shadow or a thing reaching the table's edge can cut the top in two), and the convex hull
    of them filled."""
    from scipy.spatial import ConvexHull
    if not mask.any():
        return mask
    thin = max(3, round(0.04 * np.ptp(np.nonzero(mask)[1])))
    opened = ndimage.maximum_filter(ndimage.minimum_filter(mask, thin), thin)
    pieces, count = ndimage.label(opened)
    if count == 0:
        return mask
    sizes = np.bincount(pieces.ravel())[1:]
    kept = np.isin(pieces, np.flatnonzero(sizes >= keep_share * sizes.max()) + 1)
    points = np.argwhere(kept)
    try:
        hull = points[ConvexHull(points).vertices]
    except Exception:
        return kept
    return polygon_mask(hull[:, ::-1], mask.shape)


def snap_sides(corners, edges, gx, gy, band_share=0.08, max_turn_deg=8.0):
    """The quad (front left, front right, back right, back left) with each side moved onto the strongest straight
    edge near it; a side with too little edge near it stays where it was."""
    from detect_table import meet, fit_line
    height, width = edges.shape
    ys, xs = np.nonzero(edges)
    points = np.column_stack([xs, ys]).astype(float)
    gradient = np.column_stack([gx[ys, xs], gy[ys, xs]])
    gradient /= np.maximum(np.linalg.norm(gradient, axis=1, keepdims=True), 1e-9)
    band = band_share * math.hypot(height, width)
    centre = corners.mean(0)
    lines, support = [], []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        length = np.linalg.norm(b - a)
        d = (b - a) / max(length, 1e-9)
        n = np.array([-d[1], d[0]])
        rel = points - a
        along, off = rel @ d, rel @ n
        chosen = (np.abs(off) < band) & (along > -0.1 * length) & (along < 1.1 * length) & (np.abs(gradient @ n) > math.cos(math.radians(25)))
        if chosen.sum() < max(15, 0.1 * length):
            lines.append((a, d))
            support.append(0.0)
            continue
        p = points[chosen]
        base = math.atan2(n[1], n[0])
        thetas = base + np.radians(np.arange(-max_turn_deg, max_turn_deg + 1e-9, 0.25))
        normals = np.stack([np.cos(thetas), np.sin(thetas)], 1)                         # (T, 2)
        rho = p @ normals.T - (a @ normals.T)[None]                                     # distance from the rough side
        bins = np.round(rho + band).astype(int)
        size = int(2 * band) + 2
        accumulator = np.zeros((len(thetas), size))
        ok = (bins >= 0) & (bins < size)
        t_index = np.broadcast_to(np.arange(len(thetas)), bins.shape)
        np.add.at(accumulator, (t_index[ok], bins[ok]), 1)
        accumulator = ndimage.gaussian_filter(accumulator, 0.8)
        peaks = (accumulator == ndimage.maximum_filter(accumulator, size=(9, 9))) & (accumulator >= 0.45 * accumulator.max())
        candidates = np.argwhere(peaks)
        if i == 0 and len(candidates) > 1:                                              # the front: the inner (top-surface) edge
            distance = []
            for ti, ri in candidates:
                normal, r = normals[ti], ri - band + a @ normals[ti]
                distance.append(abs(centre @ normal - r))
            ti, ri = candidates[int(np.argmin(distance))]
        else:
            ti, ri = np.unravel_index(accumulator.argmax(), accumulator.shape)
        normal, r = normals[ti], ri - band + a @ normals[ti]
        inliers = p[np.abs(p @ normal - r) < 2.0]
        lines.append(fit_line(inliers) if len(inliers) >= 10 else (a + (r - a @ normal) * normal, np.array([-normal[1], normal[0]])))
        support.append(len(inliers) / max(length, 1))
    corners_out = [meet(lines[i - 1], lines[i]) for i in range(4)]
    if any(c is None for c in corners_out):
        return corners, support
    return np.array(corners_out), support


def side_candidates(a, b, points, gradient, band, max_turn_deg, keep=6):
    """Strong straight edges near the side a-b: up to `keep` Hough peaks as (point, direction), strongest first.
    Only edge pixels within `band` of the side, along its length, whose gradient points across it, vote."""
    from detect_table import fit_line
    length = np.linalg.norm(b - a)
    d = (b - a) / max(length, 1e-9)
    n = np.array([-d[1], d[0]])
    rel = points - a
    along, off = rel @ d, rel @ n
    chosen = (np.abs(off) < band) & (along > -0.1 * length) & (along < 1.1 * length) & (np.abs(gradient @ n) > math.cos(math.radians(25)))
    if chosen.sum() < max(15, 0.1 * length):
        return []
    p = points[chosen]
    thetas = math.atan2(n[1], n[0]) + np.radians(np.arange(-max_turn_deg, max_turn_deg + 1e-9, 0.5))
    normals = np.stack([np.cos(thetas), np.sin(thetas)], 1)
    offsets = a @ normals.T
    bins = np.round(p @ normals.T - offsets[None] + band).astype(int)
    size = int(2 * band) + 2
    accumulator = np.zeros((len(thetas), size))
    ok = (bins >= 0) & (bins < size)
    np.add.at(accumulator, (np.broadcast_to(np.arange(len(thetas)), bins.shape)[ok], bins[ok]), 1)
    accumulator = ndimage.gaussian_filter(accumulator, 0.8)
    peaks = np.argwhere((accumulator == ndimage.maximum_filter(accumulator, size=(9, 9))) & (accumulator >= 0.25 * accumulator.max()))
    peaks = sorted(peaks, key=lambda tr: -accumulator[tr[0], tr[1]])[:keep]
    out = []
    for ti, ri in peaks:
        normal, r = normals[ti], ri - band + offsets[ti]
        inliers = p[np.abs(p @ normal - r) < 2.0]
        out.append(fit_line(inliers) if len(inliers) >= 10 else (normal * r, np.array([-normal[1], normal[0]])))
    return out


def quad_from_lines(lines):
    from detect_table import meet
    corners = [meet(lines[i - 1], lines[i]) for i in range(4)]
    return None if any(c is None for c in corners) else np.array(corners)


def refine_sides(corners, edges, gx, gy, region, passes=2):
    """The quad whose sides, chosen among the strong straight edges near each side (in a wide band), give the best
    edge support times overlap with the table-coloured region: the true outline is both on edges and around the
    table's colour; a line along a thing on the table is on edges but cuts the table off."""
    from detect_table import fit_line, in_table_order
    height, width = edges.shape
    ys, xs = np.nonzero(edges)
    points = np.column_stack([xs, ys]).astype(float)
    gradient = np.column_stack([gx[ys, xs], gy[ys, xs]])
    gradient /= np.maximum(np.linalg.norm(gradient, axis=1, keepdims=True), 1e-9)
    near_edge = ndimage.binary_dilation(edges, iterations=2)

    def score(quad):
        if quad is None or not np.isfinite(quad).all() or np.abs(quad).max() > 5 * max(width, height):
            return -1.0
        mask = polygon_mask(quad, edges.shape)
        overlap = (mask & region).sum() / max((mask | region).sum(), 1)
        return edge_support(quad, edges, near_edge=near_edge) * overlap

    lines = [fit_line(np.array([corners[i], corners[(i + 1) % 4]])) for i in range(4)]
    best = score(quad_from_lines(lines))
    band = 0.2 * math.hypot(height, width)
    for _ in range(passes):
        for i in range(4):
            quad = quad_from_lines(lines)
            if quad is None:
                break
            centre = quad.mean(0)
            current_reach = line_distance(lines[i], centre)
            front_on_edges = i == 0 and side_support(quad[0], quad[1], near_edge) >= 0.5
            for line in side_candidates(quad[i], quad[(i + 1) % 4], points, gradient, band, 15.0):
                if front_on_edges and line_distance(line, centre) > current_reach + 2:
                    continue        # the front's top edge is on edges: do not trade it for the table's bottom edge
                trial = lines[:i] + [line] + lines[i + 1:]
                value = score(quad_from_lines(trial))
                if value > best * 1.05 + 1e-6:
                    best, lines = value, trial
    quad = quad_from_lines(lines)
    return (in_table_order(quad) if quad is not None else corners), best


def line_distance(line, point):
    origin, direction = line
    rel = point - origin
    return abs(rel[0] * direction[1] - rel[1] * direction[0])


def side_support(a, b, near_edge, samples=50, border=4):
    """Share of the points along a-b that are inside the photo, away from its border, and on or next to an edge."""
    height, width = near_edge.shape
    hits = total = 0
    for t in np.linspace(0.05, 0.95, samples):
        x, y = a + t * (b - a)
        if -border <= x < width + border and -border <= y < height + border:
            total += 1
            if border <= x < width - border and border <= y < height - border:
                hits += near_edge[int(y), int(x)]
    return hits / total if total else 0.0


def edge_support(corners, edges, samples=200, tolerance=2, border=4, near_edge=None):
    """Share of points along the quad's sides that lie on or next to an edge pixel. Points outside the photo are not
    counted; points along its border count as misses (a region cut off by the frame is not outlined by edges there)."""
    if near_edge is None:
        near_edge = ndimage.binary_dilation(edges, iterations=tolerance)
    height, width = edges.shape
    hits = total = 0
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        for t in np.linspace(0.05, 0.95, samples // 4):
            x, y = a + t * (b - a)
            if -border <= x < width + border and -border <= y < height + border:
                total += 1
                if border <= x < width - border and border <= y < height - border:
                    hits += near_edge[int(y), int(x)]
    return hits / total if total else 0.0


def polygon_mask(corners, shape):
    from PIL import Image, ImageDraw
    picture = Image.new('L', (shape[1], shape[0]), 0)
    ImageDraw.Draw(picture).polygon([tuple(c) for c in corners], fill=1)
    return np.asarray(picture).astype(bool)


def things_on_table(lab, edges, corners, min_share=0.002):
    """Boxes (x0, y0, x1, y1) around things on the table top: colour unlike the table's (shadows, which are only
    darker, do not count) or enclosed by edges, as connected pieces."""
    centre = corners.mean(0)
    inner = polygon_mask(centre + 0.94 * (corners - centre), lab.shape[:2])
    if inner.sum() < 100:
        return []
    table = lab[inner]
    median = np.median(table, 0)
    spread = np.median(np.abs(table - median), 0) * 1.4826
    chroma = np.hypot(lab[..., 1] - median[1], lab[..., 2] - median[2])
    lighter = lab[..., 0] - median[0]
    unlike = (chroma > max(10.0, 4 * np.hypot(spread[1], spread[2]))) | (lighter > max(18.0, 4 * spread[0])) \
        | (lab[..., 0] < 0.4 * median[0])
    deep_inside = polygon_mask(centre + 0.9 * (corners - centre), lab.shape[:2])
    enclosed = ndimage.binary_fill_holes(ndimage.binary_dilation(edges & deep_inside, iterations=1))
    found = ndimage.binary_closing(ndimage.binary_opening((unlike | enclosed) & inner, np.ones((3, 3))), np.ones((7, 7)))
    pieces, count = ndimage.label(found)
    boxes = []
    for piece_slice, index in zip(ndimage.find_objects(pieces), range(1, count + 1)):
        area = (pieces[piece_slice] == index).sum()
        if area < min_share * inner.sum() or area > 0.6 * inner.sum():
            continue
        ys, xs = piece_slice
        boxes.append([xs.start, ys.start, xs.stop, ys.stop])
    return boxes


def table_colour(rgb, corners, boxes=()):
    """(median, spread) of the table top's Lab colour: inside the outline, away from its edge and from the boxes."""
    from PIL import Image
    height, width = rgb.shape[:2]
    factor = min(1.0, WORK_SIDE / max(height, width))
    small = np.asarray(Image.fromarray(rgb).resize((round(width * factor), round(height * factor)), Image.BILINEAR)) if factor < 1 else rgb
    lab = srgb_to_lab(small)
    corners = np.asarray(corners, float) * factor
    centre = corners.mean(0)
    table = polygon_mask(centre + 0.94 * (corners - centre), lab.shape[:2])
    for x0, y0, x1, y1 in boxes:
        table[max(0, int(y0 * factor)):int(np.ceil(y1 * factor)) + 1, max(0, int(x0 * factor)):int(np.ceil(x1 * factor)) + 1] = False
    pixels = lab[table] if table.sum() >= 50 else lab.reshape(-1, 3)
    median = np.median(pixels, 0)
    return median, np.median(np.abs(pixels - median), 0) * 1.4826


def unlike_table(lab, colour):
    """Pixels whose colour is not the table's: another hue, clearly lighter, or nearly black. Only darker (a shadow)
    is still table."""
    median, spread = colour
    chroma = np.hypot(lab[..., 1] - median[1], lab[..., 2] - median[2])
    return (chroma > max(10.0, 4 * np.hypot(spread[1], spread[2]))) | (lab[..., 0] - median[0] > max(18.0, 4 * spread[0])) \
        | (lab[..., 0] < 0.4 * median[0])


SILHOUETTE_SIDE = 480        # pixels; a box's crop is shrunk to this before finding its silhouette
SOLID_ENOUGH = 0.6          # a silhouette piece this solid is taken as its convex hull
SILHOUETTE_PAD = 8           # pixels of table kept around the box, so the thing's outline can close


def silhouette(rgb, corners, box, colour):
    """The thing inside `box` (x0, y0, x1, y1), as a bool mask the size of the box (rounded to whole pixels; row 0 at
    y0). On the table top: pixels unlike the table's colour or enclosed by edges; beyond the table's outline (a
    laptop's screen above the back edge): only what edges enclose. If almost nothing is found, the whole box."""
    from PIL import Image
    height, width = rgb.shape[:2]
    x0, y0 = max(0, int(math.floor(box[0]))), max(0, int(math.floor(box[1])))
    x1, y1 = min(width, int(math.ceil(box[2]))), min(height, int(math.ceil(box[3])))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return np.ones((max(1, y1 - y0), max(1, x1 - x0)), bool), (x0, y0)
    X0, Y0, X1, Y1 = max(0, x0 - SILHOUETTE_PAD), max(0, y0 - SILHOUETTE_PAD), min(width, x1 + SILHOUETTE_PAD), min(height, y1 + SILHOUETTE_PAD)
    crop = rgb[Y0:Y1, X0:X1]
    factor = min(1.0, SILHOUETTE_SIDE / max(crop.shape[:2]))
    if factor < 1:
        crop = np.asarray(Image.fromarray(crop).resize((max(1, round(crop.shape[1] * factor)), max(1, round(crop.shape[0] * factor))), Image.BILINEAR))
    lab = srgb_to_lab(crop)
    edges, _, _ = canny(lab[..., 0], sigma=1.2)
    h, w = lab.shape[:2]
    on_table = polygon_mask((np.asarray(corners, float) - [X0, Y0]) * factor, (h, w))
    in_box = np.zeros((h, w), bool)
    in_box[int((y0 - Y0) * factor):int(np.ceil((y1 - Y0) * factor)), int((x0 - X0) * factor):int(np.ceil((x1 - X0) * factor))] = True
    enclosed = ndimage.binary_fill_holes(ndimage.binary_dilation(edges, iterations=1))
    thing = ((unlike_table(lab, colour) | enclosed) & on_table | enclosed & ~on_table) & in_box
    thing = ndimage.binary_closing(ndimage.binary_opening(thing, np.ones((3, 3))), np.ones((5, 5)), border_value=0)
    thing = ndimage.binary_fill_holes(thing) & in_box
    pieces, count = ndimage.label(thing)
    if count:
        sizes = np.bincount(pieces.ravel())[1:]
        solid = np.zeros_like(thing)
        for index in np.flatnonzero(sizes >= 0.05 * sizes.sum()) + 1:
            piece = pieces == index
            if solidity(piece) > SOLID_ENOUGH:                  # a compact thing with a faint part (silver on white):
                hull = convex_hull_mask(piece)                  # its convex hull
                piece = hull if hull is not None else piece
            solid |= piece
        thing = solid & in_box
    full = np.asarray(Image.fromarray(thing.astype(np.uint8) * 255).resize((X1 - X0, Y1 - Y0), Image.NEAREST)) > 0
    mask = full[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    if mask.sum() < 0.04 * mask.size:
        mask = np.ones_like(mask)
    return mask, (x0, y0)


def find_table(rgb, prior_mask=None):
    """{'corners': (4, 2) or None, 'boxes': [...], 'support': share of the outline on edges} in the photo's pixels.
    prior_mask: a table mask from elsewhere (any size), tried alongside the colour region; the better-supported
    outline wins."""
    from PIL import Image
    from detect_table import corners_from_mask, in_table_order
    height, width = rgb.shape[:2]
    factor = min(1.0, WORK_SIDE / max(height, width))
    small = np.asarray(Image.fromarray(rgb).resize((round(width * factor), round(height * factor)), Image.BILINEAR)) if factor < 1 else rgb
    lab = srgb_to_lab(small)
    edges, gx, gy = canny(lab[..., 0])
    regions = []
    if prior_mask is not None:
        regions.append(np.asarray(Image.fromarray(prior_mask).resize(small.shape[1::-1], Image.NEAREST)))
    regions += candidate_regions(lab, edges) + cell_regions(edges)
    best = None
    for region in regions:
        rough = corners_from_mask(region)
        if rough is None:
            continue
        snapped = rough
        for _ in range(SNAP_PASSES):                                # each pass may turn a side up to 8 degrees
            moved, _ = snap_sides(snapped, edges, gx, gy)
            moved = in_table_order(moved)
            if not np.isfinite(moved).all() or np.abs(moved).max() > 10 * max(lab.shape):
                break
            done = np.abs(moved - snapped).max() < 0.5
            snapped = moved
            if done:
                break
        snapped, _ = refine_sides(snapped, edges, gx, gy, region)
        support = edge_support(snapped, edges)
        score = support * math.sqrt(region.mean())                  # outlined by edges, and big
        if best is None or score > best[2]:
            best = (snapped, support, score, region)
    if best is None:
        return {'corners': None, 'boxes': [], 'support': 0.0}
    corners, score, _, region = best
    rim = round_rim(region, corners)
    if rim is not None:                       # a round top: its four rim points stand in for the corners
        corners, outline = in_table_order(rim[0]), rim[1]
    boxes = things_on_table(lab, edges, corners if rim is None else outline)
    return {'corners': corners / factor, 'boxes': [list(np.array(b) / factor) for b in boxes], 'support': float(score),
            'round': rim is not None}


ROUND_FIT = 0.92           # share of overlap (IoU) with its ellipse for a top to count as round


def round_rim(region, corners):
    """(four rim points (4, 2), outline (n, 2)) when the region's top is an ellipse rather than four-sided, else None.
    The ellipse has the region's own spread (second moments); its axes' ends stand for two diameters at right angles
    (exact when seen from far away; a little off in a close, slanted photo)."""
    mask = ndimage.binary_fill_holes(region)
    labels, count = ndimage.label(mask)
    if count == 0:
        return None
    mask = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    ys, xs = np.nonzero(mask)
    if len(xs) < 200:
        return None
    centre = np.array([xs.mean(), ys.mean()])
    spread, axes = np.linalg.eigh(np.cov(np.c_[xs, ys].T))
    half = 2 * np.sqrt(np.maximum(spread, 1e-9))          # a filled ellipse's half axes from its variance
    v, u = np.indices(mask.shape)
    local = (np.c_[u.ravel(), v.ravel()] - centre) @ axes
    ellipse = (((local / half) ** 2).sum(1) <= 1).reshape(mask.shape)
    iou_of = lambda a: (a & mask).sum() / max((a | mask).sum(), 1)
    if iou_of(ellipse) < ROUND_FIT or iou_of(ellipse) < iou_of(polygon_mask(corners, mask.shape)) + 0.02:
        return None
    rim = centre + np.array([[half[0], 0], [0, half[1]], [-half[0], 0], [0, -half[1]]]) @ axes.T
    angle = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    return rim, centre + (np.c_[np.cos(angle), np.sin(angle)] * half) @ axes.T
