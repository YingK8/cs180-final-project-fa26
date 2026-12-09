"""Fill a scanned table: one object at a time, each chosen from what still fits.

Each step:
  1. Work out which object types still fit somewhere: on free table, or on top of an object placed earlier.
     Types that cannot fit are crossed out before anything is chosen.
  2. Pick a type. Kevin's type picker alone decides whether the table is done (the theme does not change how
     likely that is). If not, the next type comes from its odds tilted by the theme's scores, and a little
     against types already placed.
  3. Pick a size: a real object of that type whose size fits. With 3D models (library), the size of one of the
     type's models, so the model can be drawn as it is; types without a model are left out.
  4. Pick what it rests on: Kevin's support picker, among the supports it fits on.
  5. Pick a place: Kevin's flow model proposes spots, and only spots that are free are kept. If none is,
     the free spot nearest to its proposals is used.
The objects already on the table only shape the free-space map. Giving them to the model as generic 'object' boxes
(tell_model=True) makes it stop after 0 to 3 objects: those boxes look like a full table to it.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial import ConvexHull

from .model import EULER_STEPS, SOURCE_NAMES, TABLE, TABLE_TYPES, box_footprint_corners, outline_points, rotate_2d
from .scan import CELL, min_area_rect

DRAWS = 16                 # flow proposals per object
ON_SUPPORT_TOLERANCE = 0.005
GAP = 0.005                # m kept between neighbours (one cell is marked around each footprint)
MAX_RETRIES = 6            # types tried per step before giving up on the step
MAX_SUPPORT_HEIGHT = 0.15  # m; taller objects (a mixer, a lamp) never carry anything
REPEAT_PENALTY = 0.7       # subtracted from a type's log-odds for each copy already placed (7 bowls out of 9 otherwise)
MODEL_SIZE_RANGE = (20, 70)  # percentiles of real volume a 3D model's size must fall in (MesaTask's sizes run large)


@dataclass
class FillResult:
    boxes: np.ndarray                         # (n, 8) generated objects, table frame
    supports: list                            # per object: -1 = table, else index into boxes
    names: list
    real_boxes: np.ndarray                    # (k, 8) the objects that were already there, as the model saw them
    free_after: np.ndarray                    # free table cells after filling
    notes: list = field(default_factory=list)
    models: list = field(default_factory=list)  # per object: the uid of its 3D model, or None (filled without models)


def footprint_points(box, spacing=CELL / 2):
    """Points covering a box's footprint (edges included), table frame."""
    nx, ny = (int(math.ceil(s / spacing)) + 1 for s in box[3:5])
    gx, gy = np.meshgrid(np.linspace(-box[3] / 2, box[3] / 2, nx), np.linspace(-box[4] / 2, box[4] / 2, ny), indexing='ij')
    local = np.stack([gx.ravel(), gy.ravel()], 1)
    c, s = math.cos(box[7]), math.sin(box[7])
    return local @ np.array([[c, s], [-s, c]]) + box[:2]


def footprint_cells(grid, box):
    cells = np.unique(grid.cell_of(footprint_points(box)), axis=0)
    return cells, ((cells >= 0) & (cells < grid.shape)).all()


def window_fits(free, w, h):
    """Bool map of lower-left cells where a w x h block of cells is all free."""
    nx, ny = free.shape
    if w > nx or h > ny or w < 1 or h < 1:
        return np.zeros((0, 0), bool)
    taken = np.pad((~free).astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (taken[w:, h:] - taken[:-w, h:] - taken[w:, :-h] + taken[:-w, :-h]) == 0


def cells_for(length):
    return max(1, int(math.ceil(length / CELL)) + 1)


def fits_on_table(free, size_xy):
    w, h = cells_for(size_xy[0]), cells_for(size_xy[1])
    return bool(window_fits(free, w, h).any() or window_fits(free, h, w).any())


def boxes_overlap(box, others, tolerance=0.001):
    """Whether a box overlaps each of the others (footprints by separating axes, and heights)."""
    if not len(others):
        return np.zeros(0, bool)
    def axes(b):
        c, s = np.cos(b[..., 7]), np.sin(b[..., 7])
        return np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)
    a_axes, o_axes = axes(box[None]).repeat(len(others), 0), axes(others)
    all_axes = np.concatenate([a_axes, o_axes], 1)
    offset = np.abs(((others[:, None, :2] - box[None, None, :2]) * all_axes).sum(-1))
    radius = (np.abs(all_axes @ a_axes.transpose(0, 2, 1)) * box[None, None, 3:5]).sum(-1) / 2
    radius += (np.abs(all_axes @ o_axes.transpose(0, 2, 1)) * others[:, None, 3:5]).sum(-1) / 2
    footprints_meet = (radius - offset > tolerance).all(-1)
    heights_meet = np.abs(box[2] - others[:, 2]) < (box[5] + others[:, 5]) / 2 - tolerance
    return footprints_meet & heights_meet


def on_top_of(box, support, tolerance=ON_SUPPORT_TOLERANCE):
    corners = box_footprint_corners(torch.as_tensor(box, dtype=torch.float32)).numpy()
    local = rotate_2d(torch.as_tensor(corners - support[:2]), torch.full((4,), -float(support[7]), dtype=torch.float64)).numpy()
    return bool((np.abs(local) <= support[3:5] / 2 + tolerance).all())


def fits_on_object(size_xy, support):
    return (size_xy[0] <= support[3] and size_xy[1] <= support[4]) or (size_xy[1] <= support[3] and size_xy[0] <= support[4])


def real_object_boxes(scan, object_class):
    """Each real object as a box: the smallest rectangle around its footprint, as tall as its highest point."""
    boxes = []
    for thing in scan.real_objects:
        xy = scan.grid.centres()[thing.cells[:, 0], thing.cells[:, 1]]
        corners = np.concatenate([xy + [dx, dy] for dx in (-CELL / 2, CELL / 2) for dy in (-CELL / 2, CELL / 2)])
        try:
            rect = min_area_rect(corners[ConvexHull(corners).vertices])
        except Exception:
            continue
        side_a, side_b = rect[1] - rect[0], rect[2] - rect[1]
        yaw = math.atan2(side_a[1], side_a[0])
        height = max(thing.height, 0.01)
        boxes.append([*rect.mean(0), height / 2, np.linalg.norm(side_a), np.linalg.norm(side_b), height, object_class, yaw])
    return np.array(boxes, dtype=np.float32).reshape(-1, 8)


@torch.no_grad()
def fill(scan, loaded, theme, seed=0, max_objects=25, strength=2.0, draws=DRAWS, source='MesaTask', table_type=None, tell_model=False,
         library=None):
    model, names, bank = loaded.model, loaded.class_names, loaded.bank
    scales = model.scales
    generator = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    source_index = SOURCE_NAMES.index(source)
    table_type = table_type or theme.table_type
    outline = outline_points(scan.outline_xy)[None]
    sources = torch.tensor([source_index])
    types = torch.tensor([TABLE_TYPES.index(table_type if table_type in TABLE_TYPES else 'unknown')])

    scores = theme.score_vector(names)
    with np.errstate(divide='ignore'):
        theme_bias = torch.tensor(strength * np.log(scores), dtype=torch.float32)  # -inf for excluded types
    real = real_object_boxes(scan, names.index('object'))
    k_real = len(real) if tell_model else 0
    boxes = torch.tensor(real[:k_real])            # real objects first (if the model is told), then the generated ones
    supports = [TABLE] * k_real
    free = scan.free.copy()
    required = [names.index(n) for n in theme.required]
    notes, models = [], []

    sizes_by_class, uids_by_class = {}, {}
    def class_sizes(c):
        if c not in sizes_by_class:
            sizes = bank.sizes_of(c, source_index).numpy()
            typical = None
            if len(sizes) >= 10:                   # leave out the oddest 10% at each end, by volume
                volume = sizes.prod(1)
                typical = np.percentile(volume, MODEL_SIZE_RANGE)
                sizes = sizes[(volume >= np.percentile(volume, 10)) & (volume <= np.percentile(volume, 90))]
            if library is not None:                # the models' own sizes, kept to the typical ones (a 31 cm mug is not)
                uids, sizes = library.sizes(names[c])
                keep = (sizes > 0.003).all(1)
                if typical is not None and keep.any():
                    volume = sizes.prod(1)
                    in_range = keep & (volume >= typical[0]) & (volume <= typical[1])
                    if not in_range.any():         # none: the one nearest the typical range
                        nearest = np.abs(np.log(volume[keep] / np.sqrt(typical.prod()))).argmin()
                        in_range[np.flatnonzero(keep)[nearest]] = True
                    keep = in_range
                uids_by_class[c], sizes = [u for u, k in zip(uids, keep) if k], sizes[keep]
            sizes_by_class[c] = sizes
        return sizes_by_class[c]

    def size_fits(size, generated):
        on_table = fits_on_table(free, size[:2])
        on_objects = [j for j in generated if boxes[j, 5] <= MAX_SUPPORT_HEIGHT and fits_on_object(size[:2], boxes[j].numpy())]
        return on_table, on_objects

    def class_fits(c, generated):
        sizes = class_sizes(c)
        if not len(sizes):
            return False
        for size in sizes[np.argsort(sizes[:, 0] * sizes[:, 1])][:3]:   # the three smallest footprints
            on_table, on_objects = size_fits(size, generated)
            if on_table or on_objects:
                return True
        return False

    while len(boxes) - k_real < max_objects:
        generated = list(range(k_real, len(boxes)))
        padding = torch.zeros(1, len(boxes), dtype=torch.bool)
        scene, scene_padding, support_tokens = model.encode_scene(outline, sources, types, scales.box_to_pose(boxes)[None],
                                                                  boxes[None, :, 6].long(), padding)
        logits = model.class_logits(scene)[0].float()
        banned = set()
        placed = False
        for _ in range(MAX_RETRIES):
            fits = torch.tensor([c not in banned and theme_bias[c] > -math.inf and class_fits(c, generated) for c in range(len(names))] + [True])
            if required:
                c = required.pop(0)
                if not fits[c]:
                    notes.append(f'{names[c]} was asked for but ' + ('has no 3D model' if library is not None and not library.has(names[c]) else 'does not fit'))
                    continue
                next_class = c
            else:
                stop_chance = logits.masked_fill(~fits, -float('inf')).softmax(-1)[-1]
                if torch.rand(1, generator=generator) < stop_chance:
                    break                               # the model says the table is done
                copies = torch.bincount(boxes[k_real:, 6].long(), minlength=len(names)).float()
                tilted = (logits[:-1] + theme_bias - REPEAT_PENALTY * copies).masked_fill(~fits[:-1], -float('inf'))
                next_class = int(torch.multinomial(tilted.softmax(-1), 1, generator=generator))
            sizes = class_sizes(next_class)
            options = [(k, size, *size_fits(size, generated)) for k, size in enumerate(sizes)]
            options = [o for o in options if o[2] or o[3]]
            if not options:
                banned.add(next_class)
                continue
            option, size, on_table, on_objects = options[rng.integers(len(options))]
            size_t = torch.tensor(size, dtype=torch.float32)[None]
            class_t = torch.tensor([next_class])
            support_logits = model.support_logits(scene, support_tokens, padding, class_t, size_t)[0]
            allowed = torch.zeros_like(support_logits, dtype=torch.bool)
            allowed[0] = on_table
            for j in on_objects:
                allowed[j + 1] = True
            support = int(torch.multinomial(support_logits.masked_fill(~allowed, -float('inf')).softmax(-1), 1, generator=generator)) - 1
            box = place(model, scales, scene, scene_padding, support_tokens, support, next_class, size_t, boxes, free, scan.grid, draws, generator)
            if box is None:
                banned.add(next_class)
                notes.append(f'no free spot for {names[next_class]}')
                continue
            boxes = torch.cat([boxes, torch.tensor(box, dtype=torch.float32)[None]])
            supports.append(support)
            models.append(uids_by_class[next_class][option] if next_class in uids_by_class else None)
            if support == TABLE:
                cells, _ = footprint_cells(scan.grid, np.r_[box[:3], box[3:5] + 2 * GAP, box[5:]])
                inside = ((cells >= 0) & (cells < scan.grid.shape)).all(1)
                free[cells[inside, 0], cells[inside, 1]] = False
            placed = True
            break
        if not placed:
            break

    out = boxes[k_real:].numpy()
    out_supports = [s - k_real if s >= 0 else TABLE for s in supports[k_real:]]
    return FillResult(out, out_supports, [names[int(c)] for c in out[:, 6]], real, free, notes, models)


def place(model, scales, scene, scene_padding, support_tokens, support, next_class, size, boxes, free, grid, draws, generator):
    """A free spot for one object: the flow's proposals that are free, else the free spot nearest to them."""
    anchors = torch.zeros(1, 3) if support == TABLE else torch.cat([boxes[support, :2], boxes[support, 2:3] + boxes[support, 5:6] / 2])[None]
    placements = torch.randn(draws, 4, generator=generator)
    expand = lambda values: values.expand(draws, *values.shape[1:])
    for step in range(EULER_STEPS):
        t = torch.full((draws,), step / EULER_STEPS)
        placements = placements + model.placement_velocity(expand(scene), expand(scene_padding), expand(support_tokens[:, support + 1]), placements, t,
                                                           torch.tensor([next_class]).expand(draws), expand(size)).float() / EULER_STEPS
    candidates = scales.placement_to_box(placements, expand(size), torch.tensor([next_class]).expand(draws), expand(anchors)).numpy()
    others = boxes.numpy()

    def valid(box):
        if support == TABLE:
            cells, in_map = footprint_cells(grid, box)
            return in_map and bool(free[cells[:, 0], cells[:, 1]].all())
        neighbours = np.delete(others, support, 0)
        return on_top_of(box, others[support]) and not boxes_overlap(box, neighbours).any()

    for box in candidates:
        if valid(box):
            return box
    proposal = candidates[:, :2].mean(0)
    if support != TABLE:
        box = candidates[0].copy()
        box[:2], box[7] = others[support][:2], others[support][7]
        return box if valid(box) else None
    sx, sy = float(size[0, 0]), float(size[0, 1])
    best = None
    for yaw, (w, h) in ((0.0, (cells_for(sx), cells_for(sy))), (math.pi / 2, (cells_for(sy), cells_for(sx)))):
        ok = np.argwhere(window_fits(free, w, h))
        if not len(ok):
            continue
        centres = np.stack([grid.x0 + (ok[:, 0] + w / 2) * CELL, grid.y0 + (ok[:, 1] + h / 2) * CELL], 1)
        k = np.argmin(((centres - proposal) ** 2).sum(1))
        distance = float(((centres[k] - proposal) ** 2).sum())
        if best is None or distance < best[0]:
            box = candidates[0].copy()
            box[:2], box[7] = centres[k], yaw
            best = (distance, box)
    if best is None or not valid(best[1]):
        return None
    return best[1]
