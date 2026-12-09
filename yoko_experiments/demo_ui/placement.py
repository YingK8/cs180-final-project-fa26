"""Grant's fill (tablefill.fill.fill), with what people know about desks added on top. Grant's code is not changed.

Three additions, each optional:
  1. Real-world sizes. A 3D model is used only if its size is one the object really has (a mug at most 13 cm across
     and 12 cm tall, a lamp at most 50 cm tall). Kevin's library has some odd sizes, such as a 36 cm cup.
  2. How many of a kind. At most one mouse, keyboard, lamp, ... counting the real things already on the table
     (named by Mask R-CNN) and the objects placed before.
  3. Where people put things. Kevin's flow model does not know where the person sits or what is already on the
     table. The person sits at the front edge (corners 1 and 2, the camera side). Among the model's free proposals,
     and the free spots nearest a rule's target, the one that best follows the rules is kept:
       - a lamp in a back corner, away from the person;
       - a keyboard in front of the computer, toward the person;
       - a mouse to the right of the keyboard (or of the computer);
       - a mug or glass within reach of the front edge.
     Objects without a rule are placed as in Grant's fill.

It also checks the scale: a real laptop or keyboard that measures far from its usual width means the width typed
for the table is probably wrong, and says by how much.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch

from tablefill import fill as F
from tablefill.model import EULER_STEPS, SOURCE_NAMES, TABLE, TABLE_TYPES, outline_points
from tablefill.scan import CELL

# Largest real size: (longest side of the footprint, height), in metres.
SIZE_LIMITS = {
    ('mug', 'cup', 'teacup'): (0.13, 0.12),
    ('drinking_glass', 'glass', 'cocktail_glass', 'wineglass'): (0.10, 0.20),
    ('lamp', 'table_lamp'): (0.32, 0.50),
    ('mouse',): (0.13, 0.05),
    ('keyboard', 'computer_keyboard'): (0.46, 0.05),
    ('laptop', 'laptop_computer'): (0.40, 0.30),
    ('monitor', 'computer_monitor', 'display', 'screen'): (0.70, 0.55),
    ('phone', 'cellular_telephone'): (0.18, 0.03),
    ('pen', 'pencil', 'marker', 'writing_instrument'): (0.18, 0.03),
    ('notebook', 'notepad', 'book', 'magazine', 'folder', 'binder'): (0.34, 0.07),
    ('pen_holder', 'desk_organizer'): (0.25, 0.16),
    ('clock', 'alarm_clock', 'alarm'): (0.22, 0.22),
    ('stapler', 'tape_dispenser', 'calculator'): (0.20, 0.10),
    ('plant', 'plant_pot', 'flowerpot', 'vase'): (0.30, 0.45),
    ('bottle',): (0.10, 0.32),
    ('mouse_pad',): (0.32, 0.01),
    ('tissue_box',): (0.26, 0.14),
}
# At most this many of a kind on the table, the real things included.
MAX_COPIES = {
    ('mouse',): 1,
    ('keyboard', 'computer_keyboard'): 1,
    ('lamp', 'table_lamp'): 1,
    ('laptop', 'laptop_computer'): 1,
    ('monitor', 'computer_monitor', 'display', 'screen', 'tv'): 1,
    ('mouse_pad',): 1,
    ('clock', 'alarm_clock', 'alarm'): 1,
    ('printer',): 1,
    ('phone', 'cellular_telephone', 'telephone'): 1,
    ('calculator',): 1,
    ('mug', 'cup', 'teacup', 'drinking_glass', 'glass'): 2,
}
COMPUTERS = ('laptop', 'laptop_computer', 'monitor', 'computer_monitor', 'display', 'screen')
KEYBOARDS = ('keyboard', 'computer_keyboard')
LAMPS = ('lamp', 'table_lamp')
DRINKS = ('mug', 'cup', 'teacup', 'drinking_glass', 'glass')
REACH = 0.45               # m from the front edge a drink should stay within
SIDE_GAP = 0.06            # m between a keyboard and the mouse, or the computer and what is in front of it
RULE_TOLERANCE = 0.2       # m; a proposal this close to the rule's target is as good as the target

# Mask R-CNN (COCO) names -> the fill's names, for the real things on the table.
COCO_TO_CLASS = {'laptop': 'laptop', 'keyboard': 'keyboard', 'mouse': 'mouse', 'cell phone': 'phone', 'cup': 'mug',
                 'book': 'book', 'tv': 'monitor', 'bottle': 'bottle', 'potted plant': 'plant', 'vase': 'vase',
                 'clock': 'clock', 'scissors': 'scissors', 'remote': 'remote_control', 'wine glass': 'wineglass'}
# Usual width (m) of a real thing seen from its front, to check the scale; and how far off is still believable.
USUAL_WIDTH = {'laptop': (0.30, 0.36), 'keyboard': (0.35, 0.46)}
SCALE_SLACK = 1.25


def group_of(name, table):
    for names, value in table.items():
        if name in names:
            return names, value
    return None, None


@dataclass
class Thing:
    """Something on the table the rules can refer to, in Grant's table frame."""
    name: str
    points: np.ndarray       # (k, 2) footprint points


def real_things(scan):
    """The real things that Mask R-CNN named (label set by webcam_scan), as Things with the fill's names."""
    things = []
    for real in scan.real_objects:
        name = COCO_TO_CLASS.get(getattr(real, 'label', None) or '')
        if name:
            things.append(Thing(name, scan.grid.centres()[real.cells[:, 0], real.cells[:, 1]]))
    return things


def corners_of(box):
    x, y, _, sx, sy, _, _, yaw = [float(v) for v in box[:8]]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[x + c * dx - s * dy, y + s * dx + c * dy] for dx in (-sx / 2, sx / 2) for dy in (-sy / 2, sy / 2)])


def placed_things(result):
    return [Thing(name, corners_of(box)) for name, box in zip(result.names, result.boxes)]


def scale_check(scan, width_m):
    """A note when a real laptop or keyboard says the typed width is off, with the width it suggests; else None."""
    found = width_from_things(scan, width_m)
    return found[1] if found else None


def width_from_things(scan, width_m):
    """(the table width a real laptop or keyboard of usual width gives, note), when the typed width makes it come
    out far from its usual width; else None."""
    for real in scan.real_objects:
        name = COCO_TO_CLASS.get(getattr(real, 'label', None) or '')
        measured = getattr(real, 'front_width', None)
        if name not in USUAL_WIDTH or not measured:
            continue
        low, high = USUAL_WIDTH[name]
        if low / SCALE_SLACK <= measured <= high * SCALE_SLACK:
            return None
        usual = (low + high) / 2
        width = width_m * usual / measured
        return width, (f'the {name} measures {measured * 100:.0f} cm wide (most are {low * 100:.0f}–{high * 100:.0f} cm), '
                       f'so the table is probably about {width * 100:.0f} cm wide, not {width_m * 100:.0f} cm')
    return None


class Desk:
    """Where the person sits, and the rules' targets, in Grant's table frame."""

    def __init__(self, scan, known):
        camera = scan.to_table(np.zeros(3))[:2]
        corners = np.asarray(scan.outline_xy)
        half = np.abs(corners).max(0)
        # the front is the table edge the camera is beyond (corners 1 and 2), not just the direction to the camera,
        # which is slanted when the photo is taken from off to one side
        sides = [(np.array([sign * (axis == 0), sign * (axis == 1)], float), half[axis]) for axis in (0, 1) for sign in (1, -1)]
        toward_person = max(sides, key=lambda side: side[0] @ camera - side[1])[0]
        self.away = -toward_person                                       # from the person to the far side
        self.right = np.array([self.away[1], -self.away[0]])             # the person's right
        self.corners = corners
        self.half = half
        self.front = (corners @ self.away).min()
        self.known = list(known)

    def first(self, names):
        for thing in self.known:
            if thing.name in names:
                return thing
        return None

    def target(self, name, size):
        """(target point(s), along) for an object of this kind and footprint size (sx, sy), or None for no rule.
        along: the direction its long side should lie, or None. Targets stay on the table: with no room in front
        of the computer, a keyboard's target is at the table's front edge, so the nearest free spot is beside the
        computer rather than behind it."""
        rule = self.raw_target(name, size)
        if rule is None:
            return None
        points, along = rule
        room = np.maximum(self.half - max(size) / 2 - 0.02, 0)
        return np.clip(points, -room, room), along

    def raw_target(self, name, size):
        depth, width = min(size), max(size)
        computer = self.first(COMPUTERS)
        if name in LAMPS:
            back = self.corners[np.argsort(self.corners @ self.away)[-2:]]
            inset = (self.corners.mean(0) - back)
            inset = inset / np.linalg.norm(inset, axis=1, keepdims=True) * (width / 2 + 0.03) * math.sqrt(2)
            spots = back + inset
            if computer is not None:                                     # the back corner away from the computer first
                spots = spots[np.argsort(-np.linalg.norm(spots - computer.points.mean(0), axis=1))]
            return spots, None
        if name in KEYBOARDS and computer is not None:                 # in front of it, else beside it at the front
            front_of = (computer.points @ self.away).min()
            sides = computer.points @ self.right
            middle = sides.mean()
            return np.array([middle * self.right + (front_of - SIDE_GAP - depth / 2) * self.away,
                             (sides.min() - SIDE_GAP - width / 2) * self.right + (front_of + depth / 2) * self.away,
                             (sides.max() + SIDE_GAP + width / 2) * self.right + (front_of + depth / 2) * self.away]), self.right
        if name == 'mouse':
            keyboard = self.first(KEYBOARDS)
            anchor = keyboard or computer
            if anchor is not None:
                side = (anchor.points @ self.right).max()
                along = anchor.points.mean(0) @ self.away if keyboard else (anchor.points @ self.away).min() - SIDE_GAP - depth
                return (side + SIDE_GAP + width / 2) * self.right + along * self.away, None
        return None

    def score(self, name, box):
        """Higher is better; 0 for kinds without a rule."""
        xy = np.asarray(box[:2], float)
        if name in DRINKS:
            return -max(0.0, xy @ self.away - self.front - REACH)
        rule = self.target(name, box[3:5])
        if rule is None:
            return 0.0
        target, along = rule
        targets = np.atleast_2d(target)
        miss = min(max(0.0, np.linalg.norm(t - xy) - RULE_TOLERANCE) + 0.05 * k for k, t in enumerate(targets))
        computer = self.first(COMPUTERS)
        if name in KEYBOARDS + ('mouse',) and computer is not None:     # never behind the computer
            miss += max(0.0, xy @ self.away - computer.points.mean(0) @ self.away)
        if along is not None:                                            # long side across, as a keyboard lies
            long_axis = np.array([math.cos(box[7]), math.sin(box[7])]) if box[3] >= box[4] else \
                np.array([-math.sin(box[7]), math.cos(box[7])])
            miss += 0.1 * abs(long_axis @ along)
        return -miss

    def has_rule(self, name):
        return name in DRINKS or self.target(name, (0.1, 0.1)) is not None


def capped_sizes(name, uids, sizes):
    """The models whose size the object really has; if none, the one closest to it."""
    _, limit = group_of(name, SIZE_LIMITS)
    if limit is None or not len(sizes):
        return uids, sizes
    over = np.maximum(sizes[:, :2].max(1) / limit[0], sizes[:, 2] / limit[1])
    keep = over <= 1.0
    if not keep.any():
        keep = over == over.min()
    return [u for u, k in zip(uids, keep) if k], sizes[keep]


def too_many(name, counts):
    group, limit = group_of(name, MAX_COPIES)
    return limit is not None and sum(counts.get(n, 0) for n in group) >= limit


@torch.no_grad()
def fill(scan, loaded, theme, seed=0, max_objects=25, strength=2.0, draws=F.DRAWS, source='MesaTask', table_type=None,
         library=None, known=(), sizes=True, copies=True, rules=True):
    """tablefill.fill.fill plus the three additions (each can be turned off). known: Things already on the table
    (real ones Mask R-CNN named, objects placed before) for the copy limits and the rules."""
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
        theme_bias = torch.tensor(strength * np.log(scores), dtype=torch.float32)
    real = F.real_object_boxes(scan, names.index('object'))
    boxes = torch.zeros(0, 8)
    supports = []
    free = scan.free.copy()
    required = [names.index(n) for n in theme.required]
    notes, models = [], []
    desk = Desk(scan, known)
    counts = {}
    for thing in known:
        counts[thing.name] = counts.get(thing.name, 0) + 1

    sizes_by_class, uids_by_class = {}, {}
    def class_sizes(c):
        if c not in sizes_by_class:
            found = bank.sizes_of(c, source_index).numpy()
            typical = None
            if len(found) >= 10:
                volume = found.prod(1)
                typical = np.percentile(volume, F.MODEL_SIZE_RANGE)
                found = found[(volume >= np.percentile(volume, 10)) & (volume <= np.percentile(volume, 90))]
            uids = None
            if library is not None:
                uids, found = library.sizes(names[c])
                keep = (found > 0.003).all(1)
                if typical is not None and keep.any():
                    volume = found.prod(1)
                    in_range = keep & (volume >= typical[0]) & (volume <= typical[1])
                    if not in_range.any():
                        nearest = np.abs(np.log(volume[keep] / np.sqrt(typical.prod()))).argmin()
                        in_range[np.flatnonzero(keep)[nearest]] = True
                    keep = in_range
                uids, found = [u for u, k in zip(uids, keep) if k], found[keep]
            if sizes:
                uids, found = capped_sizes(names[c], uids if uids is not None else [None] * len(found), found)
            if library is not None:
                uids_by_class[c] = uids
            sizes_by_class[c] = found
        return sizes_by_class[c]

    def size_fits(size, generated):
        on_table = F.fits_on_table(free, size[:2])
        on_objects = [j for j in generated if boxes[j, 5] <= F.MAX_SUPPORT_HEIGHT and F.fits_on_object(size[:2], boxes[j].numpy())]
        return on_table, on_objects

    def class_fits(c, generated):
        if copies and too_many(names[c], counts):
            return False
        found = class_sizes(c)
        if not len(found):
            return False
        for size in found[np.argsort(found[:, 0] * found[:, 1])][:3]:
            on_table, on_objects = size_fits(size, generated)
            if on_table or on_objects:
                return True
        return False

    while len(boxes) < max_objects:
        generated = list(range(len(boxes)))
        padding = torch.zeros(1, len(boxes), dtype=torch.bool)
        scene, scene_padding, support_tokens = model.encode_scene(outline, sources, types, scales.box_to_pose(boxes)[None],
                                                                  boxes[None, :, 6].long(), padding)
        logits = model.class_logits(scene)[0].float()
        banned = set()
        placed = False
        for _ in range(F.MAX_RETRIES):
            fits = torch.tensor([c not in banned and theme_bias[c] > -math.inf and class_fits(c, generated) for c in range(len(names))] + [True])
            if required:
                c = required.pop(0)
                if not fits[c]:
                    reason = 'has no 3D model' if library is not None and not library.has(names[c]) else \
                        'is there already' if copies and too_many(names[c], counts) else 'does not fit'
                    notes.append(f'{names[c]} was asked for but {reason}')
                    continue
                next_class = c
            else:
                stop_chance = logits.masked_fill(~fits, -float('inf')).softmax(-1)[-1]
                if torch.rand(1, generator=generator) < stop_chance:
                    break
                placed_counts = torch.bincount(boxes[:, 6].long(), minlength=len(names)).float()
                tilted = (logits[:-1] + theme_bias - F.REPEAT_PENALTY * placed_counts).masked_fill(~fits[:-1], -float('inf'))
                next_class = int(torch.multinomial(tilted.softmax(-1), 1, generator=generator))
            found = class_sizes(next_class)
            options = [(k, size, *size_fits(size, generated)) for k, size in enumerate(found)]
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
            name = names[next_class]
            if rules and on_table and desk.has_rule(name):
                allowed[1:] = False                   # a lamp, keyboard, mouse or mug with a rule stands on the table
            support = int(torch.multinomial(support_logits.masked_fill(~allowed, -float('inf')).softmax(-1), 1, generator=generator)) - 1
            if rules and support == TABLE and desk.has_rule(name):
                box = place_by_rules(desk, name, model, scales, scene, scene_padding, support_tokens, next_class, size_t,
                                     boxes, free, scan.grid, draws, generator)
            else:
                box = F.place(model, scales, scene, scene_padding, support_tokens, support, next_class, size_t, boxes,
                              free, scan.grid, draws, generator)
            if box is None:
                banned.add(next_class)
                notes.append(f'no free spot for {name}')
                continue
            boxes = torch.cat([boxes, torch.tensor(box, dtype=torch.float32)[None]])
            supports.append(support)
            models.append(uids_by_class[next_class][option] if next_class in uids_by_class else None)
            counts[name] = counts.get(name, 0) + 1
            desk.known.append(Thing(name, corners_of(box)))
            if support == TABLE:
                cells, _ = F.footprint_cells(scan.grid, np.r_[box[:3], box[3:5] + 2 * F.GAP, box[5:]])
                inside = ((cells >= 0) & (cells < scan.grid.shape)).all(1)
                free[cells[inside, 0], cells[inside, 1]] = False
            placed = True
            break
        if not placed:
            break

    return F.FillResult(boxes.numpy(), list(supports), [names[int(c)] for c in boxes[:, 6]], real, free, notes, models)


def place_by_rules(desk, name, model, scales, scene, scene_padding, support_tokens, next_class, size, boxes, free, grid,
                   draws, generator):
    """The free spot on the table that best follows the rule for this kind: among Kevin's flow proposals and, for
    rules with a target, the free spots nearest that target. Ties go to the flow's proposals."""
    anchors = torch.zeros(1, 3)
    placements = torch.randn(draws, 4, generator=generator)
    expand = lambda values: values.expand(draws, *values.shape[1:])
    for step in range(EULER_STEPS):
        t = torch.full((draws,), step / EULER_STEPS)
        placements = placements + model.placement_velocity(expand(scene), expand(scene_padding), expand(support_tokens[:, 0]),
                                                           placements, t, torch.tensor([next_class]).expand(draws), expand(size)).float() / EULER_STEPS
    candidates = list(scales.placement_to_box(placements, expand(size), torch.tensor([next_class]).expand(draws), expand(anchors)).numpy())

    def valid(box):
        cells, in_map = F.footprint_cells(grid, box)
        return in_map and bool(free[cells[:, 0], cells[:, 1]].all())

    sx, sy = float(size[0, 0]), float(size[0, 1])
    rule = desk.target(name, (sx, sy))
    if rule is not None:
        targets = np.atleast_2d(rule[0])
    else:                                             # a drink: where the flow proposes, pulled within reach
        targets = np.array([np.mean([c[:2] for c in candidates], 0)])
        beyond = targets[0] @ desk.away - desk.front - REACH + 0.05
        if beyond > 0:
            targets[0] -= beyond * desk.away
    template = candidates[0].copy()
    for yaw, (w, h) in ((0.0, (F.cells_for(sx), F.cells_for(sy))), (math.pi / 2, (F.cells_for(sy), F.cells_for(sx)))):
        ok = np.argwhere(F.window_fits(free, w, h))
        if not len(ok):
            continue
        centres = np.stack([grid.x0 + (ok[:, 0] + w / 2) * CELL, grid.y0 + (ok[:, 1] + h / 2) * CELL], 1)
        for target in targets:
            k = np.argmin(((centres - target) ** 2).sum(1))
            box = template.copy()
            box[:2], box[7] = centres[k], yaw
            candidates.append(box)
    best, best_score = None, -math.inf
    for box in candidates:                            # the flow's own proposals come first, so they win ties
        if not valid(box):
            continue
        score = desk.score(name, box)
        if score > best_score + 1e-6:
            best, best_score = box, score
    return best
