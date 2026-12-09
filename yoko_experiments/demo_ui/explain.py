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

HEAT_SAMPLES = 128         # flow runs per object for the heatmap (the first F.DRAWS are the fill's own tries)
HEAT_BLUR_M = 0.03
TOP = 6                    # types shown per list
TOP_SCALE = 4              # px per cm in the view from above
PHOTO_WIDTH = 960


def label(name):
    return draw.label(name)


def top_odds(probabilities, names, chosen=None, count=TOP, model_alone=None):
    """[{'name', 'p', 'chosen'}] for the most likely types, with the chosen one always included; with model_alone,
    also each type's odds from the model alone ('model_p')."""
    order = [int(k) for k in torch.argsort(probabilities, descending=True)[:count]]
    if chosen is not None and chosen not in order:
        order[-1] = chosen
    return [{'name': label(names[k]) if k < len(names) else 'stop', 'p': round(float(probabilities[k]), 4), 'chosen': k == chosen,
             **({'model_p': round(float(model_alone[k]), 4)} if model_alone is not None else {})}
            for k in order if float(probabilities[k]) > 0]


@torch.no_grad()
def traced_fill(scan, loaded, theme, seed=0, max_objects=25, strength=2.0, draws=F.DRAWS, source='MesaTask',
                table_type=None, library=None, heat_samples=HEAT_SAMPLES, on_step=None):
    """(FillResult, steps): Grant's fill, and one dict per step (see the module's docstring). on_step(step) is
    called as each step is decided, so a page can show it while the rest is still being worked out."""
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
        generated = list(range(len(boxes)))
        padding = torch.zeros(1, len(boxes), dtype=torch.bool)
        scene, scene_padding, support_tokens = model.encode_scene(outline, sources, types, scales.box_to_pose(boxes)[None],
                                                                  boxes[None, :, 6].long(), padding)
        logits = model.class_logits(scene)[0].float()
        own = logits.softmax(-1)                              # the model alone, over every type and stop
        step = {'number': len(boxes), 'tries': [], 'model_odds': top_odds(own, names), 'model_stop': round(float(own[-1]), 4)}
        banned = set()
        placed = False
        for _ in range(F.MAX_RETRIES):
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
                step['stop'] = {'chance': round(stop_chance, 4), 'drawn': round(draw_value, 4)}
                if draw_value < stop_chance:
                    step.update(kind='stop', how=f'the model\'s chance of stopping, among the types that still fit, was '
                                                 f'{stop_chance:.0%}; the random draw ({draw_value:.2f}) fell under it, so the table is done')
                    emit(step)
                    break
                copies = torch.bincount(boxes[:, 6].long(), minlength=len(names)).float()
                tilted = (logits[:-1] + theme_bias - F.REPEAT_PENALTY * copies).masked_fill(~fits[:-1], -float('inf'))
                odds = tilted.softmax(-1)
                next_class = int(torch.multinomial(odds, 1, generator=generator))
                step['odds'] = top_odds(odds, names, next_class, model_alone=own)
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
            support = int(torch.multinomial(support_odds, 1, generator=generator)) - 1
            extra = torch.Generator().manual_seed(seed * 1000 + len(boxes) * 10 + len(step['tries']))
            box, where = traced_place(model, scales, scene, scene_padding, support_tokens, support, next_class, size_t, boxes,
                                      free, scan.grid, draws, generator, heat_samples, extra)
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
                step.update(kind='stop', how='nothing more could be placed: ' + ('; '.join(t['name'] + ' ' + t['why'] for t in step['tries'])
                                                                                 or 'no type fits'))
                emit(step)
            break
    else:
        emit({'number': len(boxes), 'kind': 'stop', 'tries': [], 'how': f'the limit of {max_objects} objects was reached'})

    result = F.FillResult(boxes.numpy(), list(supports), [names[int(c)] for c in boxes[:, 6]], real, free, notes, models)
    return result, steps


def traced_place(model, scales, scene, scene_padding, support_tokens, support, next_class, size, boxes, free, grid,
                 draws, generator, heat_samples, extra_generator):
    """Grant's place(), also returning what happened: (box or None, {'landings', 'tries', 'kept', 'how'}). The
    fill's DRAWS tries take their noise from the fill's generator, as in Grant's place(); the heatmap's other runs
    from extra_generator."""
    runs = max(draws, heat_samples)
    anchors = torch.zeros(1, 3) if support == TABLE else torch.cat([boxes[support, :2], boxes[support, 2:3] + boxes[support, 5:6] / 2])[None]
    placements = torch.cat([torch.randn(draws, 4, generator=generator), torch.randn(runs - draws, 4, generator=extra_generator)])
    expand = lambda values: values.expand(runs, *values.shape[1:])
    for step in range(EULER_STEPS):
        t = torch.full((runs,), step / EULER_STEPS)
        placements = placements + model.placement_velocity(expand(scene), expand(scene_padding), expand(support_tokens[:, support + 1]),
                                                           placements, t, torch.tensor([next_class]).expand(runs), expand(size)).float() / EULER_STEPS
    landed = scales.placement_to_box(placements, expand(size), torch.tensor([next_class]).expand(runs), expand(anchors)).numpy()
    candidates, others = landed[:draws], boxes.numpy()

    def valid(box):
        if support == TABLE:
            cells, in_map = F.footprint_cells(grid, box)
            return in_map and bool(free[cells[:, 0], cells[:, 1]].all())
        neighbours = np.delete(others, support, 0)
        return F.on_top_of(box, others[support]) and not F.boxes_overlap(box, neighbours).any()

    oks = [bool(valid(box)) for box in candidates]
    where = {'landings': landed[:, :2].round(4).tolist(), 'tries': [[*map(float, box[:2]), ok] for box, ok in zip(candidates, oks)],
             'runs': runs, 'draws': draws}
    for k, (box, ok) in enumerate(zip(candidates, oks)):
        if ok:
            where.update(kept=k, how=f'of the first {draws} runs (the fill\'s tries), {sum(oks)} landed on free '
                                     f'{"table" if support == TABLE else "space on top"}; it kept the first, run {k + 1}')
            return box, where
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

HEAT_STOPS = np.array([0.0, 0.12, 0.4, 0.7, 1.0])
HEAT_COLOURS = np.array([[40, 10, 90, 0], [80, 20, 130, 110], [190, 50, 120, 165], [250, 140, 60, 200], [255, 245, 170, 230]], float)


def coloured(heat):
    """RGBA uint8 for heat values 0..1."""
    return np.stack([np.interp(heat, HEAT_STOPS, HEAT_COLOURS[:, k]) for k in range(4)], -1).astype(np.uint8)


def heat_map(scan, landings):
    """Share of runs landing in each cell of the table's map, blurred, scaled so the peak is 1."""
    counts = scan.grid.mark(np.asarray(landings, float).reshape(-1, 2)).astype(float)
    heat = ndimage.gaussian_filter(counts, HEAT_BLUR_M / CELL, mode='constant')
    return heat / heat.max() if heat.max() > 0 else heat


def footprint(box):
    return box_footprint_corners(torch.tensor(np.asarray(box, np.float32))[None])[0].numpy()


def from_above(scan, result_boxes, step):
    """The table from above for one step: what was there (grey), what was placed before (outlined), the heatmap,
    the fill's tries (green: on free table, red: blocked) and where the object went."""
    grid = scan.grid
    w, h = grid.shape[0] * TOP_SCALE, grid.shape[1] * TOP_SCALE
    to_px = lambda xy: [((x - grid.x0) / CELL * TOP_SCALE, h - (y - grid.y0) / CELL * TOP_SCALE) for x, y in np.asarray(xy).reshape(-1, 2)]
    base = np.full((grid.shape[1], grid.shape[0], 4), (40, 44, 48, 255), np.uint8)
    inside, occupied = scan.inside.T[::-1], scan.occupied.T[::-1]
    base[inside] = (205, 196, 178, 255)
    base[inside & occupied] = (128, 128, 128, 255)
    picture = Image.fromarray(base, 'RGBA').resize((w, h), Image.NEAREST)
    landings = (step.get('where') or {}).get('landings')
    if landings:
        heat = coloured(heat_map(scan, landings).T[::-1])
        picture.alpha_composite(Image.fromarray(heat, 'RGBA').resize((w, h), Image.BILINEAR))
    pen = ImageDraw.Draw(picture)
    for box in result_boxes:
        pen.polygon(to_px(footprint(box)), outline=(30, 30, 30), width=2)
    for x, y, ok in (step.get('where') or {}).get('tries', []):
        (px, py), = to_px([x, y])
        pen.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(60, 200, 90) if ok else (230, 60, 60), outline=(0, 0, 0))
    if step.get('box'):
        pen.polygon(to_px(footprint(step['box'])), outline=(255, 255, 255), width=3)
    return picture.convert('RGB')


def table_to_photo(scan, K):
    """The 3x3 homography from the table plane (x, y in its frame) to photo pixels."""
    rotation, translation = scan.pose[:3, :3], scan.pose[:3, 3]
    return K @ np.column_stack([rotation[:, 0], rotation[:, 1], translation])


def on_photo(rgb, K, scan, result_boxes, step):
    """The photo with one step's heatmap laid on the table top, earlier objects' footprints, the fill's tries and
    where the object went."""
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
    for x, y, ok in (step.get('where') or {}).get('tries', []):
        (px, py), = project([[x, y]])
        pen.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(60, 200, 90, 255) if ok else (230, 60, 60, 255), outline=(0, 0, 0, 255))
    if step.get('box'):
        pen.polygon(project(footprint(step['box'])), outline=(255, 255, 255, 255), width=4)
    return picture.convert('RGB')


def for_page(step, scan, K, rgb, earlier, data_url):
    """The step as JSON for the page, with its two pictures. earlier: the boxes placed before it."""
    out = {k: v for k, v in step.items() if k not in ('free_after',)}
    where = dict(out.get('where') or {})
    where.pop('landings', None)
    if where:
        out['where'] = where
    if step.get('kind') == 'object':
        out['images'] = {'photo': data_url(on_photo(rgb, K, scan, earlier, step)),
                         'above': data_url(from_above(scan, earlier, step), 'PNG')}
    return out
