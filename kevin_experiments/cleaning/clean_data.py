# Clean layouts: related objects are grouped (v5's own class links), then packed by slicing cuts, straight and close, on surfaces of any shape.
from base import *
GAP = 0.015
def resample(corners_xy):
    corners = torch.as_tensor(corners_xy, dtype=torch.float32)
    edges = corners.roll(-1, 0) - corners
    start = torch.cat([torch.zeros(1), edges.norm(dim=1).cumsum(0)])
    distance = torch.arange(OUTLINE_POINTS) * (start[-1] / OUTLINE_POINTS)
    edge = (torch.searchsorted(start, distance, right=True) - 1).clamp(max=len(corners) - 1)
    return corners[edge] + edges[edge] * ((distance - start[edge]) / edges[edge].norm(dim=1))[:, None]
SHAPES = ('rectangle', 'ellipse', 'rounded', 'triangle', 'hexagon', 'trapezoid', 'L', 'scanned')
def random_surface(rng, shape=None, long_side=None):
    shape = shape or SHAPES[rng.integers(len(SHAPES))]
    length = long_side or float(np.exp(rng.uniform(np.log(0.25), np.log(1.8))))
    width = length * rng.uniform(0.45, 1.0)
    angle = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    if shape == 'rectangle': corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / 2
    elif shape == 'ellipse': corners = np.stack([np.cos(angle), np.sin(angle)], 1) / 2
    elif shape == 'rounded': corners = np.stack([np.sign(np.cos(angle)) * abs(np.cos(angle)) ** 0.5, np.sign(np.sin(angle)) * abs(np.sin(angle)) ** 0.5], 1) / 2
    elif shape == 'triangle': corners = np.array([[-.5, -.5], [.5, -.5], [0, .5]])
    elif shape == 'hexagon': corners = np.stack([np.cos(angle[::8]), np.sin(angle[::8])], 1) / 2
    elif shape == 'trapezoid': corners = np.array([[-.5, -.5], [.5, -.5], [.3, .5], [-.3, .5]])
    elif shape == 'L': corners = np.array([[-.5, -.5], [.5, -.5], [.5, 0], [0, 0], [0, .5], [-.5, .5]])
    else:
        outline = held_out_table_outlines[rng.integers(len(held_out_table_outlines))].numpy()
        corners = outline / (outline.max(0) - outline.min(0))
    return shape, corners * [length, width]
def inside(boxes, corners):
    """True if every box lies on the polygon: its edge points are inside, and no polygon corner is inside a box."""
    grid = np.linspace(-.5, .5, 5)
    rim = np.array([(x, y) for x in grid for y in grid if abs(x) == .5 or abs(y) == .5])
    cos, sin = np.cos(boxes[:, 7]), np.sin(boxes[:, 7])
    local = rim[None] * boxes[:, None, 3:5]
    pts = np.stack([cos[:, None] * local[..., 0] - sin[:, None] * local[..., 1], sin[:, None] * local[..., 0] + cos[:, None] * local[..., 1]], -1) + boxes[:, None, :2]
    on = PolygonPath(corners).contains_points(pts.reshape(-1, 2), radius=0).reshape(len(boxes), -1).all(1)
    offset = corners[None] - boxes[:, None, :2]
    u, v = cos[:, None] * offset[..., 0] + sin[:, None] * offset[..., 1], -sin[:, None] * offset[..., 0] + cos[:, None] * offset[..., 1]
    return on & ~((abs(u) < boxes[:, None, 3] / 2 - 1e-6) & (abs(v) < boxes[:, None, 4] / 2 - 1e-6)).any(1)
def group_order(links, rng):
    """Order objects so that linked ones are neighbours (spectral ordering)."""
    if len(links) < 3: return rng.permutation(len(links))
    weights = links + 1e-3 + 1e-3 * rng.random(links.shape); weights = (weights + weights.T) / 2; np.fill_diagonal(weights, 0)
    return np.argsort(np.linalg.eigh(np.diag(weights.sum(1)) - weights)[1][:, 1])
def pack(sizes, rng):
    """Slicing tree, bottom up. Returns centres, turned flags and the size of the whole block."""
    if len(sizes) == 1:
        turned = rng.random() < 0.3
        return np.zeros((1, 2)), np.array([turned]), sizes[0, :2][::-1] if turned else sizes[0, :2]
    half = len(sizes) // 2
    (ca, ta, sa), (cb, tb, sb) = pack(sizes[:half], rng), pack(sizes[half:], rng)
    def waste(axis):
        other = 1 - axis
        long, across = sa[axis] + sb[axis] + GAP, max(sa[other], sb[other])
        return long * across * max(long, across) / min(long, across)
    axis = int(waste(1) < waste(0))
    if rng.random() < 0.15: axis = 1 - axis
    total = np.zeros(2); total[axis] = sa[axis] + sb[axis] + GAP; total[1 - axis] = max(sa[1 - axis], sb[1 - axis])
    align = rng.choice([-1, 0, 1])
    shift_a, shift_b = np.zeros(2), np.zeros(2)
    shift_a[axis], shift_b[axis] = -(total[axis] - sa[axis]) / 2, (total[axis] - sb[axis]) / 2
    shift_a[1 - axis], shift_b[1 - axis] = align * (total - sa)[1 - axis] / 2, align * (total - sb)[1 - axis] / 2
    return np.concatenate([ca + shift_a, cb + shift_b]), np.concatenate([ta, tb]), total
MESA = SOURCE_NAMES.index('MesaTask')
bank = size_bank_boxes[size_bank_sources == MESA].numpy()
bank = bank[(bank[:, 3] < 0.6) & (bank[:, 5] < 0.6)]
def clean_scene(rng, links, shape=None, long_side=None, count=None, tries=40):
    for _ in range(tries):
        kind, corners = random_surface(rng, shape, long_side)
        n = count or rng.integers(2, 11)
        limit = (corners.max(0) - corners.min(0)).min() * 0.6
        fitting = bank[bank[:, 3] < limit]
        if len(fitting) < 20: continue
        chosen = fitting[rng.choice(len(fitting), n)]
        if chosen[:, 3:5].prod(1).sum() > 0.5 * (corners.max(0) - corners.min(0)).prod(): continue
        classes = chosen[:, 6].astype(int)
        chosen = chosen[group_order(links[classes][:, classes], rng)]
        centres, turned, total = pack(chosen[:, 3:6], rng)
        room = np.maximum(corners.max(0) - corners.min(0) - total, 0)
        for _ in range(30):
            shift = corners.min(0) + total / 2 + rng.random(2) * room
            boxes = np.concatenate([centres + shift, chosen[:, 5:6] / 2, chosen[:, 3:7], np.where(turned, np.pi / 2, 0)[:, None]], 1)
            if inside(boxes, corners).all():
                return kind, corners, boxes.astype(np.float32)
    return None
def v5_links():
    """Symmetric log-lift between classes on an empty 1.3 m table, from v5."""
    outline = held_out_table_outlines[5]
    with torch.no_grad():
        def logits(poses, classes):
            n = len(poses)
            scene, _ = model.encode_scene(outline[None].expand(n, -1, -1), torch.full((n,), MESA), poses, classes, torch.zeros(n, poses.shape[1], dtype=torch.bool))
            return model.class_logits(scene)[:, :CLASS_COUNT].log_softmax(-1)
        empty = logits(torch.zeros(1, 0, 8), torch.zeros(1, 0, dtype=torch.long))[0]
        sizes = torch.stack([torch.as_tensor(bank[bank[:, 6] == c][:, 3:6]).median(0).values if (bank[:, 6] == c).any() else torch.tensor([.1, .1, .1]) for c in range(CLASS_COUNT)])
        lift = 0
        for x, y in ((.3, .1), (-.3, -.1), (0, 0)):
            boxes = torch.cat([torch.tensor([[x, y]]).expand(CLASS_COUNT, -1), sizes[:, 2:] / 2, sizes, torch.arange(CLASS_COUNT)[:, None].float(), torch.zeros(CLASS_COUNT, 1)], 1)
            lift = lift + (logits(box_to_pose(boxes)[:, None], torch.arange(CLASS_COUNT)[:, None]) - empty) / 3
    return ((lift + lift.T) / 2).clamp(0, 3).numpy()
if __name__ == '__main__':
    links = v5_links(); rng = np.random.default_rng(0)
    def check(n, seed):
        rng = np.random.default_rng(seed); scenes = []
        while len(scenes) < n:
            s = clean_scene(rng, links)
            if s: scenes.append(s)
        return scenes
    t = time.time(); train, val = check(6000, 1), check(300, 2); print('seconds', round(time.time() - t), Counter(s[0] for s in train))
    for kind, corners, boxes in val:
        b = torch.from_numpy(boxes)
        for i in range(len(b) - 1): assert overlap_depth(b[i:i + 1], b[None, i + 1:]).max() < 1e-5
    print('objects per scene', np.mean([len(s[2]) for s in train]))
    def pack_up(scenes):
        N = 10; boxes = torch.zeros(len(scenes), N, 8); n = torch.zeros(len(scenes), dtype=torch.long); outlines = torch.zeros(len(scenes), 64, 2)
        for i, (k, c, b) in enumerate(scenes): boxes[i, :len(b)], n[i], outlines[i] = torch.from_numpy(b), len(b), resample(c)
        return {'boxes': boxes, 'n': n, 'outlines': outlines, 'shape': [s[0] for s in scenes], 'corners': [s[1] for s in scenes]}
    torch.save({'train': pack_up(train), 'val': pack_up(val), 'links': links}, 'kevin_experiments/cleaning/results/clean.pt')
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, want in zip(axes.flat, SHAPES):
        k, c, b = next(s for s in val if s[0] == want and len(s[2]) > 3)
        ax.fill(*c.T, fc='0.93', ec='k')
        for box, corners in zip(b, box_footprint_corners(torch.from_numpy(b))):
            ax.fill(*corners.numpy().T, alpha=.6); ax.text(box[0], box[1], CLASS_NAMES[int(box[6])], fontsize=6, ha='center')
        ax.set_title(want); ax.set_aspect('equal'); ax.axis('off')
    fig.savefig('kevin_experiments/cleaning/results/clean.png', dpi=70)
