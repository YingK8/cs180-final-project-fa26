"""The two-phase tabletop pipeline on the 30 text prompts of prompts.json, and its physics scores.

  phase 1  StackTableModel (kevin_experiments/stacking) picks each object's class, size and support and places it.
  phase 2  the boxes are released in MuJoCo (tim_experiments/stack_datagen/stackgen) and left to settle for 5 s.
           With a pool, bridge.py's transfer first puts a real model in place of every box (transfer_kernel/).

  generate <tag> [run_dir]  phase 1, one scene per prompt            -> scenes/<tag>_phase1/<prompt id>.json
  generate <tag> '' <prompt id> [seconds]  one table filled for 60 s, keeping only objects that fit (fill_table)
  settle <tag> [pool]       phase 2 and the scores of both phases    -> scenes/<tag>_two_phase/, scores/<tag>.json
  render_file [folders]     scenes (all, or the named folders of scenes/) -> render_kernel/scenes_to_render.json

<tag> names the weights: `all_data` (runs/no_dataset_label, the default run_dir) or `mesatask_only`.
Scores are stackgen.benchmark.score unchanged (Col_O, Col_S, DSS as in the TabletopGen paper) plus SS below.
Collision shapes are the generated boxes, or with a pool the convex pieces of the models that are drawn.

Run from the repo root: MUJOCO_GL=glfw .venv/bin/python final_deliverables/baselines/run_baselines.py <command>
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'tim_experiments/stack_datagen'))
from stackgen import benchmark as M  # noqa: E402
from stackgen import bridge as B  # noqa: E402

# Tim's matcher may lay a model in any stable rest pose, and gives a support a flat top at almost any cost: it turned a
# basket upside down so that bottles could stand on its base. The generated boxes are upright, so only upright poses.
_match = B.match
B.match = lambda *args, **kwargs: _match(*args, **{**kwargs, 'w_upright': 100.0})

PROMPTS = json.loads((HERE / 'prompts.json').read_text())
SCENES, SCORES = HERE / 'scenes', HERE / 'scores'
FRAME_S, FRAMES = 0.1, 50          # phase 2: 50 frames of 0.1 s = benchmark.SETTLE_S
# seed = prompt number: the model does not read the text, so one seed would give the same scene for every prompt with the same table


def objects_that_fit(g, boxes, supports, trajectories, outline):
    """Without the stop choice the model fills all MAX_TABLE_OBJECTS slots, far more than a table holds. Keeps, in
    the order generated, each object that fits: its box meets no kept box, a table object lies wholly on the table,
    and a stacked object's support was kept and the object lies wholly on it, bottom no lower than the support's top
    (share_off_support's own 5 mm slack). Uses the generator's own overlap and overhang functions."""
    kept = []
    for i in range(len(boxes)):
        lifted = boxes[i:i + 1].clone()
        lifted[:, 2] += 0.001  # touching is not overlapping, as in generate_table
        if supports[i] >= 0 and supports[i] not in kept:
            continue
        support_box = boxes[supports[i]] if supports[i] >= 0 else None
        if g['share_off_support'](boxes[i:i + 1], support_box, outline).sum() > 0:
            continue
        if support_box is not None and boxes[i, 2] - boxes[i, 5] / 2 < support_box[2] + support_box[5] / 2 - 0.005:
            continue
        if kept and g['overlap_fraction'](lifted[:, None], boxes[kept][None]).sum() > 0:
            continue
        kept.append(i)
    return boxes[kept], [kept.index(supports[i]) if supports[i] >= 0 else -1 for i in kept], [trajectories[i] for i in kept]


def fill_table(g, model, table_index, seconds, seed=0, stack_after_s=None):
    """One table filled for `seconds`: generate_table's own step, but an object is kept only if it fits (objects_that_fit),
    and the next object is conditioned on the kept objects alone. No cap on the number of objects.
    After `stack_after_s` seconds the table is no longer offered as a support, so every further object is stacked."""
    import torch
    generator = torch.Generator().manual_seed(seed)
    outline = g['tables']['table_outlines'][table_index]
    table_source, table_type = g['table_tensors']['table_sources'][table_index][None], g['table_tensors']['table_types'][table_index][None]
    draws, steps = g['CANDIDATE_PLACEMENTS'], g['EULER_STEPS']
    wide = lambda values: values.expand(draws, *values.shape[1:])
    boxes, supports, trajectories, tried, start = torch.zeros(0, 8), [], [], 0, time.perf_counter()
    with torch.no_grad():
        while time.perf_counter() - start < seconds:
            tried += 1
            padding = torch.zeros(1, len(boxes), dtype=torch.bool)
            scene, scene_padding, support_tokens = model.encode_scene(outline[None], table_type, g['box_to_pose'](boxes)[None], boxes[None, :, 6].long(), padding)
            logits = model.class_logits(scene)[0].float().masked_fill(~g['class_can_be_placed'], -float('inf'))
            next_class = torch.multinomial(logits.softmax(-1), 1, generator=generator)
            size = g['real_size_of_class'](next_class, table_source[0], generator)
            support_logits = model.support_logits(scene, support_tokens, padding, next_class, size)[0].float()
            if stack_after_s is not None and len(boxes) and time.perf_counter() - start > stack_after_s:
                support_logits[0] = -float('inf')   # index 0 is the table
            support = torch.multinomial(support_logits.softmax(-1), 1, generator=generator).item() - 1
            anchors = g['support_anchors'](boxes[None], torch.tensor([support])) if len(boxes) else torch.zeros(1, 3)
            placements = torch.randn(draws, 4, generator=generator)
            path = [placements]
            for step in range(steps):
                t = torch.full((draws,), step / steps)
                placements = placements + model.placement_velocity(wide(scene), wide(scene_padding), wide(support_tokens[:, support + 1]), placements, t,
                                                                   next_class.expand(draws), wide(size)).float() / steps
                path.append(placements)
            path_boxes = g['placement_to_box'](torch.stack(path), size.expand(steps + 1, draws, 3), next_class.expand(steps + 1, draws), anchors.expand(steps + 1, draws, 3))
            for d in range(draws):   # the first draw that fits
                candidate = torch.cat([boxes, path_boxes[-1, d][None]])
                if len(objects_that_fit(g, candidate, supports + [support], trajectories + [None], outline)[0]) == len(candidate):
                    boxes, supports = candidate, supports + [support]
                    trajectories.append(path_boxes[:, d].numpy().round(4).tolist())
                    break
    print(f'[fill] {len(boxes)} of {tried} proposed objects fit', flush=True)
    return boxes, supports, trajectories


def generate(tag, run_dir=None, fill_prompt=None, fill_seconds=60, fill_width_m=None, fill_depth_m=None, stack_after_s=None):
    import torch
    from scipy.spatial import ConvexHull
    if fill_width_m:   # the fill on a table of another size, e.g. a small one: once it is full only stacked objects still fit
        next(p for p in PROMPTS if p['id'] == fill_prompt).update(width_m=float(fill_width_m), depth_m=float(fill_depth_m))
    if run_dir:
        M.RUN = Path(run_dir).resolve()
        M.NOTEBOOK = M.RUN / 'notebook.ipynb'
    generate_table, model, g = M.load_generator('cpu', source='MesaTask')   # sizes come from MesaTask objects
    g['class_can_be_placed'][g['STOP']] = False   # the model may not stop: it places objects up to MAX_TABLE_OBJECTS
    cells = [''.join(c['source']) for c in json.loads(M.NOTEBOOK.read_text())['cells'] if c['cell_type'] == 'code']
    g['ConvexHull'] = ConvexHull
    exec(M._between(M._one(cells, 'def table_outline_of'), 'def table_outline_of', '\n\n\n'), g)
    corners = torch.tensor([[-1.0, -1.0, 0], [1.0, -1.0, 0], [1.0, 1.0, 0], [-1.0, 1.0, 0]])
    g['tables'] = {'table_outlines': torch.stack([
        g['table_outline_of'](corners * torch.tensor([p['width_m'] / 2, p['depth_m'] / 2, 1.0])) for p in PROMPTS]).float()}
    g['table_tensors'] = {
        'table_sources': torch.full((len(PROMPTS),), g['SOURCE_NAMES'].index('MesaTask')),
        'table_types': torch.tensor([g['TABLE_TYPES'].index(p['table_type']) for p in PROMPTS])}
    out = SCENES / f'{tag}_phase1'
    out.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(PROMPTS):
        trajectories, t0 = [], time.perf_counter()
        if fill_prompt:
            if p['id'] != fill_prompt:
                continue
            boxes, supports, trajectories = fill_table(g, model, i, float(fill_seconds), seed=i, stack_after_s=stack_after_s and float(stack_after_s))
        else:
            boxes, supports = generate_table(model, i, seed=i, trajectories=trajectories)
            boxes, supports, trajectories = objects_that_fit(g, boxes, supports, trajectories, g['tables']['table_outlines'][i])
        seconds = time.perf_counter() - t0
        boxes = boxes.numpy()
        (out / f'{p["id"]}.json').write_text(json.dumps(dict(
            **p, weights=tag, run=str(M.RUN.relative_to(REPO)), seed=i, draws=g['CANDIDATE_PLACEMENTS'],
            table_outline=g['tables']['table_outlines'][i].numpy().round(5).tolist(),
            boxes=boxes.round(5).tolist(), classes=[g['CLASS_NAMES'][int(c)] for c in boxes[:, 6]],
            supports=[int(s) for s in supports], trajectories=trajectories, phase1_seconds=seconds)))
        print(f'[phase 1] {tag} {p["id"]}: {len(boxes)} objects, {sum(s >= 0 for s in supports)} stacked, {seconds:.1f} s', flush=True)


def support_stability(xy, yaw, sizes, supports, outline):
    """SS: how many objects have their centre, seen from above, inside what they rest on (table outline or box)."""
    from matplotlib.path import Path as PolygonPath
    table, inside = PolygonPath(outline), 0
    for i, s in enumerate(supports):
        if s < 0:
            inside += bool(table.contains_point(xy[i]))
        else:
            d = xy[i] - xy[s]
            c, n = math.cos(-yaw[s]), math.sin(-yaw[s])
            inside += abs(c * d[0] - n * d[1]) <= sizes[s][0] / 2 and abs(n * d[0] + c * d[1]) <= sizes[s][1] / 2
    return int(inside)


def own_class_models():
    """With transfer_kernel's pool of MesaTask models: an object takes a model of its own class when the pool has one."""
    classes = json.loads((B.SCANS / 'mesatask_classes.json').read_text())     # asset id -> class
    word, match = B.asset_word, B.match
    B.asset_word = lambda asset_id, category='': classes.get(str(asset_id)) or word(asset_id, category)
    B.CLASS_WORDS = {c: {c} for c in classes.values()}
    B.match = lambda *a, **k: match(*a, **dict(k, class_bonus=10.0))


def transferred_scene(d, pool):
    """bridge.py's transfer: a real model for every box, lowered onto its support and nudged clear of its neighbours.
    What falls in bridge.verdict's settle is re-placed by bridge.repair."""
    sc = B.load_scene(d)
    layout = B.place(sc, B.choose_real(sc, pool), 'real')
    scene = B.build_scene(layout)
    _, per = B.verdict(scene, layout, tilt=False, stack_tilt=False)
    scene.close()
    if not all(per['ok']):
        layout, _ = B.repair(layout, per, B.get_index(pool))
    scene = B.build_scene(layout)
    scene.layout = layout
    return M.lift_table(scene)


def settle(tag, pool=None):
    if pool and (B.SCANS / 'mesatask_classes.json').exists():
        own_class_models()
    out = SCENES / f'{tag}_two_phase'
    out.mkdir(parents=True, exist_ok=True)
    SCORES.mkdir(exist_ok=True)
    rows = {}
    for path in sorted((SCENES / f'{tag}_phase1').glob('*.json')):
        d = json.loads(path.read_text())
        n = len(d['boxes'])
        if n == 0:
            (out / path.name).write_text(json.dumps(dict(d, phase2_seconds=0.0)))
            rows[d['id']] = dict(phase1=None, two_phase=None, phase1_seconds=d.get('phase1_seconds'), phase2_seconds=0.0)
            continue
        sc = B.load_scene(d)
        objects, stacked = np.arange(1, n + 1), sc['supports'] >= 0
        start = M.score(M.raw_box_scene(sc), objects, stacked, table=0)
        start['support_stable'] = support_stability(sc['boxes'][:, :2], sc['boxes'][:, 7], sc['boxes'][:, 3:6], sc['supports'], sc['outline'])

        t0 = time.perf_counter()                          # phase 2
        scene = transferred_scene(d, pool) if pool else M.raw_box_scene(sc)
        frames = [scene.poses()[1:]]
        for _ in range(FRAMES):
            scene.step(round(FRAME_S / scene.model.opt.timestep))
            frames.append(scene.poses()[1:])
        phase2_seconds = time.perf_counter() - t0
        final_poses = scene.poses()
        frames = np.array(frames)                         # [frame][object] -> x y z qw qx qy qz
        frames[:, :, 2] -= M.TABLE_H                      # heights above the table top, as in the boxes
        final = frames[-1]
        settled_boxes = sc['boxes'].copy()
        models = {}
        if pool:                                          # a pose is the model's own frame, not the box centre
            turned = Rotation.from_quat(final[:, [4, 5, 6, 3]]) * Rotation.from_quat(frames[0][:, [4, 5, 6, 3]]).inv()
            settled_boxes[:, :3] += final[:, :3] - frames[0][:, :3]
            settled_boxes[:, 7] += turned.as_euler('zyx')[:, 0]
            models = dict(models=[dict(asset_id=c.asset_id, scale=c.scale) for c in scene.layout.choices])
        else:
            settled_boxes[:, :3] = final[:, :3]
            settled_boxes[:, 7] = 2 * np.arctan2(final[:, 6], final[:, 3])

        scene.set_poses(final_poses)
        end = M.score(scene, objects, stacked, table=0)
        end['support_stable'] = support_stability(settled_boxes[:, :2], settled_boxes[:, 7], sc['boxes'][:, 3:6], sc['supports'], sc['outline'])
        end['fell_off_table'] = int((settled_boxes[:, 2] < -0.05).sum())

        d.pop('trajectories', None)
        (out / path.name).write_text(json.dumps(dict(
            d, boxes=settled_boxes.round(5).tolist(), poses=frames.transpose(1, 0, 2).round(4).tolist(),
            frame_seconds=FRAME_S, phase2_seconds=phase2_seconds, **models)))
        rows[d['id']] = dict(phase1=start, two_phase=end, phase1_seconds=d.get('phase1_seconds'), phase2_seconds=phase2_seconds)
        print(f'[phase 2] {tag} {d["id"]}: colliding pairs {start["colliding_pairs"]} -> {end["colliding_pairs"]}, '
              f'stayed put {start["settled"]}/{n} -> {end["settled"]}/{n}', flush=True)
    (SCORES / f'{tag}.json').write_text(json.dumps(rows, indent=1))


def render_file(*folders):
    """Rows in the format of kevin_experiments/stacking/render_3d/render_scenes.py. The name is <method>__<prompt id>."""
    rows = []
    for folder in sorted(SCENES / f for f in folders) if folders else sorted(SCENES.iterdir()):
        for path in sorted(folder.glob('*.json')):
            d = json.loads(path.read_text())
            row = dict(name=f'{folder.name}__{d["id"]}', title=f'{folder.name.replace("_", " ")}: {d["id"]}', prompt=d.get('prompt', ''),
                       outline_xy=d['table_outline'], classes=d['classes'], boxes=d['boxes'], supports=d['supports'])
            if d.get('trajectories'):
                row.update(trajectories=d['trajectories'], animation='one_by_one')
            if d.get('poses'):
                row.update(poses=d['poses'], frame_seconds=d['frame_seconds'])
            rows.append(row)
    (HERE / 'render_kernel').mkdir(exist_ok=True)
    (HERE / 'render_kernel/scenes_to_render.json').write_text(json.dumps(rows))
    print(len(rows), 'scenes to render')


if __name__ == '__main__':
    {'generate': generate, 'settle': settle, 'render_file': render_file}[sys.argv[1]](*sys.argv[2:])
