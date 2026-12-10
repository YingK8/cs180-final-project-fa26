"""Grant's fill (tablefill.fill.fill), step by step, with every decision written down so the page can show it.

The loop is the same as Grant's: same model calls, same rules, same order. Grant's code is not changed. What is
added is a record of each step:

  - what comes next: the model's own odds for every type and for "stop", then the odds after the theme's scores,
    the penalty for repeats and the types that cannot fit (the ones a type is actually drawn from);
  - its size: how many 3D models of that type fit, and which one was drawn (the model does not choose sizes);
  - what it rests on: the model's odds for the table and for each object placed before;
  - where: the flow model run HEAT_SAMPLES times from random noise; where those runs land is the heatmap. The
    first DRAWS of them are the tries Grant's fill makes, in order: the first whose footprint is on free table is
    kept. When none is, the free spot nearest their average is used, which is a rule, not the model.

Only the heatmap costs extra (the flow is run HEAT_SAMPLES times instead of DRAWS). Its extra runs use random numbers
of their own, so the fill decides exactly what Grant's fill decides for the same seed. heat_samples=0 skips it.
"""
import math

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

from tablefill import draw
from tablefill import fill as F
from tablefill.model import EULER_STEPS, SOURCE_NAMES, TABLE, TABLE_TYPES, box_footprint_corners, outline_points
from tablefill.scan import CELL

HEAT_SAMPLES = 32          # flow runs per object for the heatmap (the first F.DRAWS are the fill's own tries)
HEAT_BLUR_M = 0.03         # blur at 128 runs; fewer runs blur wider (Scott's rule), filling in between them
FLOW_EVERY = 2             # flow steps kept for the live view (of EULER_STEPS), for each run
TOP = 10                   # types shown per list
TOP_SCALE = 4              # px per cm in the view from above
PHOTO_WIDTH = 960


def label(name):
    return draw.label(name)


def top_odds(probabilities, names, chosen=None, count=TOP, model_alone=None, scores=None, copies=None, boost=None):
    """[{'name', 'p', 'chosen'}] for the most likely types, with the chosen one always included; with model_alone,
    also each type's odds from the model alone ('model_p'); with scores and copies, the prompt's score for the type
    ('score', 0..1), how many are already placed ('copies'), and what the two multiply its odds by ('boost'), before
    the odds are scaled back to add up to 1."""
    order = [int(k) for k in torch.argsort(probabilities, descending=True)[:count]]
    if chosen is not None and chosen not in order:
        order[-1] = chosen
    if model_alone is not None:            # also the model's own favourites, to show what the prompt pushed down
        order += [k for k in map(int, torch.argsort(model_alone[:len(probabilities)], descending=True)[:3]) if k not in order]
    return [{'name': label(names[k]) if k < len(names) else 'stop', 'p': round(float(probabilities[k]), 4), 'chosen': k == chosen,
             **({'model_p': round(float(model_alone[k]), 4)} if model_alone is not None else {}),
             **({'score': round(float(scores[k]), 3), 'copies': int(copies[k]), 'boost': float(f'{float(boost[k]):.3g}')} if scores is not None and k < len(names) else {})}
            for k in order if float(probabilities[k]) > 0 or (model_alone is not None and float(model_alone[k]) > 0.01)]


@torch.no_grad()
def traced_fill(scan, loaded, theme, seed=0, max_objects=25, keep_going=False, strength=2.0, repeat_penalty=F.REPEAT_PENALTY, min_support_p=0.0, use_rule=True, max_retries=F.MAX_RETRIES, draws=F.DRAWS, source='MesaTask',
                table_type=None, library=None, heat_samples=HEAT_SAMPLES, on_step=None, stop=None):
    """(FillResult, steps): Grant's fill, and one dict per step (see the module's docstring). on_step(step) is
    called as each step is decided, so a page can show it while the rest is still being worked out. stop() is asked
    before each object; when it says True, the fill ends there with what it has placed."""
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
    supports, notes, models, steps = [], [], [], []
    free = scan.free.copy()
    required = [names.index(n) for n in theme.required]

    sizes_by_class, uids_by_class = {}, {}
    def class_sizes(c):                                       # as in Grant's fill
        if c not in sizes_by_class:
            sizes = bank.sizes_of(c, source_index).numpy()
            typical = None
            if len(sizes) >= 10:
                volume = sizes.prod(1)
                typical = np.percentile(volume, F.MODEL_SIZE_RANGE)
                sizes = sizes[(volume >= np.percentile(volume, 10)) & (volume <= np.percentile(volume, 90))]
            if library is not None:
                uids, sizes = library.sizes(names[c])
                keep = (sizes > 0.003).all(1)
                if typical is not None and keep.any():
                    volume = sizes.prod(1)
                    in_range = keep & (volume >= typical[0]) & (volume <= typical[1])
                    if not in_range.any():
                        nearest = np.abs(np.log(volume[keep] / np.sqrt(typical.prod()))).argmin()
                        in_range[np.flatnonzero(keep)[nearest]] = True
                    keep = in_range
                uids_by_class[c], sizes = [u for u, k in zip(uids, keep) if k], sizes[keep]
            sizes_by_class[c] = sizes
        return sizes_by_class[c]

    def size_fits(size, generated):
        on_table = F.fits_on_table(free, size[:2])
        on_objects = [j for j in generated if boxes[j, 5] <= F.MAX_SUPPORT_HEIGHT and F.fits_on_object(size[:2], boxes[j].numpy())]
        return on_table, on_objects

    def class_fits(c, generated):
        sizes = class_sizes(c)
        if not len(sizes):
            return False
        for size in sizes[np.argsort(sizes[:, 0] * sizes[:, 1])][:3]:
            on_table, on_objects = size_fits(size, generated)
            if on_table or on_objects:
                return True
        return False

    def emit(step):
        steps.append(step)
        if on_step is not None:
            on_step(step)

    while len(boxes) < max_objects:
        if stop is not None and stop():                       # the person stopped it: keep what is placed so far
            emit({'number': len(boxes), 'kind': 'stop', 'tries': [], 'how': 'you stopped it here'})
            break
        generated = list(range(len(boxes)))
        padding = torch.zeros(1, len(boxes), dtype=torch.bool)
        scene, scene_padding, support_tokens = model.encode_scene(outline, sources, types, scales.box_to_pose(boxes)[None],
                                                                  boxes[None, :, 6].long(), padding)
        logits = model.class_logits(scene)[0].float()
        own = logits.softmax(-1)                              # the model alone, over every type and stop
        step = {'number': len(boxes), 'tries': [], 'model_odds': top_odds(own, names), 'model_stop': round(float(own[-1]), 4)}
        banned = set()
        placed = False
        for _ in range(max_retries):
            fits = torch.tensor([c not in banned and theme_bias[c] > -math.inf and class_fits(c, generated) for c in range(len(names))] + [True])
            step['crossed_out'] = {'off_theme': int((theme_bias == -math.inf).sum()),
                                   'do_not_fit': int(sum(1 for c in range(len(names)) if theme_bias[c] > -math.inf and not fits[c]))}
            if required:
                c = required.pop(0)
                if not fits[c]:
                    reason = 'has no 3D model' if library is not None and not library.has(names[c]) else 'does not fit'
                    notes.append(f'{names[c]} was asked for but {reason}')
                    step['tries'].append({'name': label(names[c]), 'why': f'asked for by the theme, but it {reason}'})
                    continue
                next_class = c
                step['how'] = 'asked for by name in the theme, so placed before anything is drawn'
                step['odds'] = []
                step['stop'] = None
            else:
                stop_chance = float(logits.masked_fill(~fits, -float('inf')).softmax(-1)[-1])
                draw_value = float(torch.rand(1, generator=generator))
                step['stop'] = {'chance': round(stop_chance, 4), 'drawn': round(draw_value, 4), 'ignored': keep_going}
                if not keep_going and draw_value < stop_chance:          # keep_going: only the limit or a full table ends it
                    step.update(kind='stop', how=f'the model\'s chance of stopping, among the types that still fit, was '
                                                 f'{stop_chance:.0%}; the random draw ({draw_value:.2f}) fell under it, so the table is done')
                    emit(step)
                    break
                copies = torch.bincount(boxes[:, 6].long(), minlength=len(names)).float()
                tilted = (logits[:-1] + theme_bias - repeat_penalty * copies).masked_fill(~fits[:-1], -float('inf'))
                odds = tilted.softmax(-1)
                next_class = int(torch.multinomial(odds, 1, generator=generator))
                step['odds'] = top_odds(odds, names, next_class, model_alone=own, scores=scores, copies=copies,
                                         boost=(theme_bias - repeat_penalty * copies).exp())
                step['how'] = (f'drawn at random from these odds ({float(odds[next_class]):.0%} for it): the model\'s scores, '
                               f'plus the theme\'s, minus a penalty for each copy already placed, among the types that fit')
            sizes = class_sizes(next_class)
            options = [(k, size, *size_fits(size, generated)) for k, size in enumerate(sizes)]
            options = [o for o in options if o[2] or o[3]]
            if not options:
                banned.add(next_class)
                step['tries'].append({'name': label(names[next_class]), 'why': 'no size of it fits anywhere now; crossed out, drawn again'})
                continue
            option, size, on_table, on_objects = options[rng.integers(len(options))]
            size_t = torch.tensor(size, dtype=torch.float32)[None]
            class_t = torch.tensor([next_class])
            support_logits = model.support_logits(scene, support_tokens, padding, class_t, size_t)[0]
            allowed = torch.zeros_like(support_logits, dtype=torch.bool)
            allowed[0] = on_table
            for j in on_objects:
                allowed[j + 1] = True
            support_odds = support_logits.masked_fill(~allowed, -float('inf')).softmax(-1)
            if min_support_p > 0:         # unlikely supports (a teapot on a teapot) are not drawn; the likeliest always stays
                unlikely = (support_odds < min_support_p) & (support_odds < support_odds.max())
                support_odds = support_odds.masked_fill(unlikely, 0.0)
                support_odds = support_odds / support_odds.sum()
            support = int(torch.multinomial(support_odds, 1, generator=generator)) - 1
            extra = torch.Generator().manual_seed(seed * 1000 + len(boxes) * 10 + len(step['tries']))
            box, where = traced_place(model, scales, scene, scene_padding, support_tokens, support, next_class, size_t, boxes,
                                      free, scan.grid, draws, generator, heat_samples, extra, use_rule)
            if box is None:
                banned.add(next_class)
                notes.append(f'no free spot for {names[next_class]}')
                step['tries'].append({'name': label(names[next_class]), 'why': 'no free spot for it; crossed out, drawn again'})
                continue
            step.update(kind='object', name=label(names[next_class]), type=names[next_class], box=[round(float(v), 4) for v in box],
                        size_cm=[round(float(v) * 100, 1) for v in size], size_options=len(options),
                        support=support, support_odds=[{'name': 'the table' if j == 0 else f'{j - 1}: {label(names[int(boxes[j - 1, 6])])}',
                                                        'p': round(float(support_odds[j]), 4), 'chosen': j - 1 == support}
                                                       for j in range(len(support_odds)) if float(support_odds[j]) > 0],
                        where=where)
            boxes = torch.cat([boxes, torch.tensor(box, dtype=torch.float32)[None]])
            supports.append(support)
            models.append(uids_by_class[next_class][option] if next_class in uids_by_class else None)
            step['model'] = models[-1]
            if support == TABLE:
                cells, _ = F.footprint_cells(scan.grid, np.r_[box[:3], box[3:5] + 2 * F.GAP, box[5:]])
                inside = ((cells >= 0) & (cells < scan.grid.shape)).all(1)
                free[cells[inside, 0], cells[inside, 1]] = False
            step['free_after'] = free.copy()
            emit(step)
            placed = True
            break
        if not placed:
            if step.get('kind') != 'stop':
                step.update(kind='stop', how='table full')     # the items tried and turned away stay in step['tries']
                emit(step)
            break
    else:
        emit({'number': len(boxes), 'kind': 'stop', 'tries': [], 'how': f'the limit of {max_objects} objects was reached'})

    result = F.FillResult(boxes.numpy(), list(supports), [names[int(c)] for c in boxes[:, 6]], real, free, notes, models)
    return result, steps


def flow_path(to_box, frames):
    """[frame][run] = x, y, z, turn, every FLOW_EVERY-th flow step. The model's turn is half an angle, so it is only
    known up to a half turn (a box looks the same): it is unwrapped along each run, so it turns smoothly instead of
    jumping by half a turn."""
    path = np.stack([to_box(f)[:, [0, 1, 2, 7]] for f in frames[::FLOW_EVERY]])
    path[..., 3] = np.unwrap(path[..., 3], period=math.pi, axis=0)
    return path.round(3).tolist()


def traced_place(model, scales, scene, scene_padding, support_tokens, support, next_class, size, boxes, free, grid,
                 draws, generator, heat_samples, extra_generator, use_rule=True):
    """Grant's place(), also returning what happened: (box or None, {'landings', 'tries', 'kept', 'how'}). The
    fill's DRAWS tries take their noise from the fill's generator, as in Grant's place(); the heatmap's other runs
    from extra_generator."""
    runs = max(draws, heat_samples)
    anchors = torch.zeros(1, 3) if support == TABLE else torch.cat([boxes[support, :2], boxes[support, 2:3] + boxes[support, 5:6] / 2])[None]
    placements = torch.cat([torch.randn(draws, 4, generator=generator), torch.randn(runs - draws, 4, generator=extra_generator)])
    expand = lambda values: values.expand(runs, *values.shape[1:])
    frames = [placements]                                     # each run's state along the flow, noise first
    for step in range(EULER_STEPS):
        t = torch.full((runs,), step / EULER_STEPS)
        placements = placements + model.placement_velocity(expand(scene), expand(scene_padding), expand(support_tokens[:, support + 1]),
                                                           placements, t, torch.tensor([next_class]).expand(runs), expand(size)).float() / EULER_STEPS
        frames.append(placements)
    to_box = lambda p: scales.placement_to_box(p, expand(size), torch.tensor([next_class]).expand(runs), expand(anchors)).numpy()
    landed = to_box(placements)
    # use_rule=False: every run is a try, and with none free the object is not placed (no rule moves it), so whatever
    # is placed has a run of the model that ends exactly there
    candidates, others = (landed[:draws] if use_rule else landed), boxes.numpy()

    def valid(box):
        if support == TABLE:
            cells, in_map = F.footprint_cells(grid, box)
            return in_map and bool(free[cells[:, 0], cells[:, 1]].all())
        neighbours = np.delete(others, support, 0)
        return F.on_top_of(box, others[support]) and not F.boxes_overlap(box, neighbours).any()

    oks = [bool(valid(box)) for box in candidates]
    where = {'landings': landed[:, :2].round(4).tolist(), 'tries': [[*map(float, box[:2]), ok] for box, ok in zip(candidates, oks)],
             'runs': runs, 'draws': draws,
             'flow': flow_path(to_box, frames)}
    for k, (box, ok) in enumerate(zip(candidates, oks)):
        if ok:
            where.update(kept=k, how=f'of {len(candidates)} runs (the tries), {sum(oks)} landed on free '
                                     f'{"table" if support == TABLE else "space on top"}; it kept the first, run {k + 1}')
            return box, where
    if not use_rule:
        where.update(kept=None, how=f'none of the {len(candidates)} runs landed on free space, so it was not placed')
        return None, where
    proposal = candidates[:, :2].mean(0)
    if support != TABLE:
        box = candidates[0].copy()
        box[:2], box[7] = others[support][:2], others[support][7]
        where.update(kept=None, how=f'none of the {draws} tries fitted on top, so it was centred on what it rests on (a rule, not the model)')
        return (box, where) if valid(box) else (None, where)
    sx, sy = float(size[0, 0]), float(size[0, 1])
    best = None
    for yaw, (w, h) in ((0.0, (F.cells_for(sx), F.cells_for(sy))), (math.pi / 2, (F.cells_for(sy), F.cells_for(sx)))):
        ok = np.argwhere(F.window_fits(free, w, h))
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
        return None, where
    where.update(kept=None, how=f'none of the {draws} tries landed on free table, so it went to the free spot nearest their '
                                f'average, {math.sqrt(best[0]) * 100:.0f} cm away (a rule, not the model)')
    return best[1], where


# ---- pictures ----

HEAT_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])      # blue where few runs land, through green and yellow, to orange at the
HEAT_COLOURS = np.array([[40, 60, 220, 0], [30, 170, 235, 130], [60, 215, 110, 170], [250, 225, 40, 200], [255, 140, 20, 225]], float)
                                                         # peak (not red: red marks what already stands there); see-through where none land
OBSTACLE_SCALE = 4         # px per cell in the obstacles picture


def coloured(heat):
    """RGBA uint8 for heat values 0..1."""
    return np.stack([np.interp(heat, HEAT_STOPS, HEAT_COLOURS[:, k]) for k in range(4)], -1).astype(np.uint8)


def heat_map(scan, landings):
    """Share of runs landing in each cell of the table's map, blurred, scaled so the peak is 1. A kernel density:
    the blur widens as n^(-1/6) when there are fewer runs, so 32 runs give a smooth map, not 32 spots."""
    landings = np.asarray(landings, float).reshape(-1, 2)
    counts = scan.grid.mark(landings).astype(float)
    blur = HEAT_BLUR_M * (128 / max(len(landings), 1)) ** (1 / 6)
    heat = ndimage.gaussian_filter(counts, blur / CELL, mode='constant')
    return heat / heat.max() if heat.max() > 0 else heat


def footprint(box):
    return box_footprint_corners(torch.tensor(np.asarray(box, np.float32))[None])[0].numpy()


def obstacles(scan):
    """What already stands on the table, red: hatched, with a dashed edge. RGBA over the table's map (rows: far
    side first), OBSTACLE_SCALE px a cell."""
    k = OBSTACLE_SCALE
    mask = np.kron((scan.inside & scan.occupied).T[::-1], np.ones((k, k), bool))
    v, u = np.indices(mask.shape)
    out = np.zeros((*mask.shape, 4), np.uint8)
    out[mask] = (230, 50, 50, 45)
    out[mask & ((u + v) % 12 < 3)] = (230, 50, 50, 190)                       # hatching
    edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
    out[edge & ((u + v) // 10 % 2 == 0)] = (230, 50, 50, 255)                 # dashed edge
    return out


def from_above(scan, result_boxes, step):
    """The table from above for one step: what was there (red), what was placed before (outlined), the heatmap
    and where the object went."""
    grid = scan.grid
    w, h = grid.shape[0] * TOP_SCALE, grid.shape[1] * TOP_SCALE
    to_px = lambda xy: [((x - grid.x0) / CELL * TOP_SCALE, h - (y - grid.y0) / CELL * TOP_SCALE) for x, y in np.asarray(xy).reshape(-1, 2)]
    base = np.full((grid.shape[1], grid.shape[0], 4), (40, 44, 48, 255), np.uint8)
    inside, occupied = scan.inside.T[::-1], scan.occupied.T[::-1]
    base[inside] = (205, 196, 178, 255)
    picture = Image.fromarray(base, 'RGBA').resize((w, h), Image.NEAREST)
    picture.alpha_composite(Image.fromarray(obstacles(scan), 'RGBA').resize((w, h), Image.NEAREST))
    landings = (step.get('where') or {}).get('landings')
    if landings:
        heat = coloured(heat_map(scan, landings).T[::-1])
        picture.alpha_composite(Image.fromarray(heat, 'RGBA').resize((w, h), Image.BILINEAR))
    pen = ImageDraw.Draw(picture)
    for box in result_boxes:
        pen.polygon(to_px(footprint(box)), outline=(30, 30, 30), width=2)
    if step.get('box'):
        pen.polygon(to_px(footprint(step['box'])), outline=(255, 255, 255), width=3)
    return picture.convert('RGB')


def table_to_photo(scan, K):
    """The 3x3 homography from the table plane (x, y in its frame) to photo pixels."""
    rotation, translation = scan.pose[:3, :3], scan.pose[:3, 3]
    return K @ np.column_stack([rotation[:, 0], rotation[:, 1], translation])


def on_photo(rgb, K, scan, result_boxes, step):
    """The photo with one step's heatmap laid on the table top, earlier objects' footprints and where the object went."""
    height, width = rgb.shape[:2]
    scale = min(1.0, PHOTO_WIDTH / width)
    picture = Image.fromarray(rgb).resize((round(width * scale), round(height * scale)), Image.BILINEAR).convert('RGBA')
    H = np.diag([scale, scale, 1.0]) @ table_to_photo(scan, K)
    project = lambda xy: [tuple(p[:2] / p[2]) for p in (np.c_[np.asarray(xy).reshape(-1, 2), np.ones(len(np.asarray(xy).reshape(-1, 2)))] @ H.T)]
    landings = (step.get('where') or {}).get('landings')
    if landings:
        heat = heat_map(scan, landings)
        u, v = np.meshgrid(np.arange(picture.width) + 0.5, np.arange(picture.height) + 0.5)
        table_xy = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(H).T
        with np.errstate(divide='ignore', invalid='ignore'):
            xy = table_xy[..., :2] / table_xy[..., 2:]
        cells = np.floor((xy - [scan.grid.x0, scan.grid.y0]) / CELL)
        good = (table_xy[..., 2] > 0) & np.isfinite(cells).all(-1)
        cells = np.where(good[..., None], cells, -1).astype(int)
        good &= (cells >= 0).all(-1) & (cells < scan.grid.shape).all(-1)
        values = np.zeros(u.shape)
        values[good] = heat[cells[good][:, 0], cells[good][:, 1]] * scan.inside[cells[good][:, 0], cells[good][:, 1]]
        picture.alpha_composite(Image.fromarray(coloured(values), 'RGBA'))
    pen = ImageDraw.Draw(picture)
    for box in result_boxes:
        pen.polygon(project(footprint(box)), outline=(255, 255, 255, 200), width=2)
    if step.get('box'):
        pen.polygon(project(footprint(step['box'])), outline=(255, 255, 255, 255), width=4)
    return picture.convert('RGB')


def for_page(step, scan, K, rgb, earlier, data_url):
    """The step as JSON for the page, with its two pictures. earlier: the boxes placed before it."""
    out = {k: v for k, v in step.items() if k not in ('free_after',)}
    where = dict(out.get('where') or {})
    landings = where.pop('landings', None)
    if landings:                  # the heatmap alone, over the table's map (rows: far side first), for the 3D view
        heat = coloured((heat_map(scan, landings) * scan.inside).T[::-1])
        g = scan.grid
        out['heat'] = {'png': data_url(Image.fromarray(heat, 'RGBA'), 'PNG'),
                       'extent': [g.x0, g.y0, g.x0 + g.shape[0] * CELL, g.y0 + g.shape[1] * CELL]}
    if where:
        out['where'] = where
    if step.get('kind') == 'object':
        out['images'] = {'photo': data_url(on_photo(rgb, K, scan, earlier, step)),
                         'above': data_url(from_above(scan, earlier, step), 'PNG')}
    return out
