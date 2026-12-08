"""Our model on TabletopGen's own tables, so that both fill the same tabletops.

For each of TabletopGen's 18 released scenes: the outline of its table top (tabletopgen_footprints.json) and a table
type (matched_table_types.json: one Claude Opus 5.5 call, from the names of the objects in their scene) go to our
phase 1. One scene per table, seed = scene number, no picking.

  generate   -> scenes/matched_phase1/scene_<n>.json and scores/matched.json (box physics, as run_baselines.py)
  report     after rendering and judging both -> matched.json, matched.md, matched_section.html

Run from the repo root: MUJOCO_GL=glfw .venv/bin/python final_deliverables/baselines/matched_tabletopgen.py generate
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'tim_experiments/stack_datagen'))
from stackgen import benchmark as M  # noqa: E402
from stackgen import bridge as B  # noqa: E402
sys.path.insert(0, str(HERE))
from run_baselines import objects_that_fit  # noqa: E402


def generate():
    import torch
    from scipy.spatial import ConvexHull
    footprints = json.loads((HERE / 'tabletopgen_footprints.json').read_text())
    types = json.loads((HERE / 'matched_table_types.json').read_text())
    scenes = sorted(footprints, key=lambda name: int(name.split('_')[1]))
    corners = {name: next(node['table_outline'] for node in footprints[name] if 'table_outline' in node) for name in scenes}
    generate_table, model, g = M.load_generator('cpu', source='MesaTask')
    g['class_can_be_placed'][g['STOP']] = False   # the model may not stop: it places objects up to MAX_TABLE_OBJECTS
    cells = [''.join(c['source']) for c in json.loads(M.NOTEBOOK.read_text())['cells'] if c['cell_type'] == 'code']
    g['ConvexHull'] = ConvexHull
    exec(M._between(M._one(cells, 'def table_outline_of'), 'def table_outline_of', '\n\n\n'), g)
    g['tables'] = {'table_outlines': torch.stack([
        g['table_outline_of'](torch.cat([torch.tensor(corners[name]), torch.zeros(len(corners[name]), 1)], 1).float()) for name in scenes]).float()}
    g['table_tensors'] = {'table_sources': torch.full((len(scenes),), g['SOURCE_NAMES'].index('MesaTask')),
                          'table_types': torch.tensor([g['TABLE_TYPES'].index(types[name]) for name in scenes])}
    out = HERE / 'scenes/matched_phase1'
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for i, name in enumerate(scenes):
        trajectories, t0 = [], time.perf_counter()
        boxes, supports = generate_table(model, i, seed=int(name.split('_')[1]), trajectories=trajectories)
        boxes, supports, trajectories = objects_that_fit(g, boxes, supports, trajectories, g['tables']['table_outlines'][i])
        seconds = time.perf_counter() - t0
        boxes = boxes.numpy()
        d = dict(id=name, prompt=None, table_type=types[name], weights='all_data', seed=int(name.split('_')[1]),
                 table_outline=g['tables']['table_outlines'][i].numpy().round(5).tolist(), boxes=boxes.round(5).tolist(),
                 classes=[g['CLASS_NAMES'][int(c)] for c in boxes[:, 6]], supports=[int(s) for s in supports],
                 trajectories=trajectories, phase1_seconds=seconds)
        (out / f'{name}.json').write_text(json.dumps(d))
        sc = B.load_scene(d)
        n = len(boxes)
        rows[name] = dict(phase1=M.score(M.raw_box_scene(sc), np.arange(1, n + 1), sc['supports'] >= 0, table=0) if n else None,
                          phase1_seconds=seconds)
        print(name, types[name], n, 'objects', flush=True)
    (HERE / 'scores').mkdir(exist_ok=True)
    (HERE / 'scores/matched.json').write_text(json.dumps(rows, indent=1))


def report():
    """matched.json, matched.md and matched_section.html (make_report.py puts the last into report.html)."""
    import html
    keys = ['OQR', 'LCR', 'PP']
    names = {'OQR': 'Object quality and recognizability', 'LCR': 'Layout coherence and realism', 'PP': 'Physical plausibility'}
    footprints = json.loads((HERE / 'tabletopgen_footprints.json').read_text())
    scenes = sorted(footprints, key=lambda name: int(name.split('_')[1]))
    judge_file = lambda m, s: HERE / 'judge' / f'{m}__{s}.json'
    judged = {m: {s: json.loads(judge_file(m, s).read_text()) for s in scenes} if all(judge_file(m, s).exists() for s in scenes) else None
              for m in ('matched_phase1', 'tabletopgen')}   # None: these pictures have not been judged
    mean = lambda values: float(np.mean(values))
    judge_mean = lambda m: {k: mean([judged[m][s][k] for s in scenes]) if judged[m] else None for k in keys}
    import physics_and_density as density
    packing = lambda scene_rows: dict(objects_per_m2=mean([r['objects'] / r['table_m2'] for r in scene_rows]),
                                      covered=100 * mean([r['covered'] for r in scene_rows]))
    ours_physics = [r['phase1'] for r in json.loads((HERE / 'scores/matched.json').read_text()).values() if r['phase1']]
    total = lambda k: sum(r[k] for r in ours_physics)
    theirs = json.loads((REPO / 'tim_experiments/stack_datagen/results/benchmark/per_scene/tabletopgen.json').read_text())['rows']
    their_total = lambda k: sum(r['real'][k] for r in theirs)
    rows = {
        'Ours, phase 1, on the same 18 tables': dict(
            objects=total('objects') / len(scenes), **judge_mean('matched_phase1'), **packing(density.our_rows('matched_phase1')),
            col_o=100 * total('colliding_pairs') / total('pairs'), col_s=100 * sum(r['colliding_pairs'] > 0 for r in ours_physics) / len(scenes),
            dss=100 * total('settled') / total('objects')),
        'TabletopGen, 18 released scenes': dict(
            objects=their_total('objects') / len(theirs), **judge_mean('tabletopgen'), **packing(density.tabletopgen_rows()),
            col_o=100 * their_total('colliding_pairs') / their_total('pairs'),
            col_s=100 * sum(r['real']['colliding_pairs'] > 0 for r in theirs) / len(theirs), dss=100 * their_total('settled') / their_total('objects'))}
    for r in rows.values():
        r['avg'] = mean([r[k] for k in keys]) if r[keys[0]] is not None else None
    score = lambda m, s: mean([judged[m][s][k] for k in keys])
    wins = dict(ours=sum(score('matched_phase1', s) > score('tabletopgen', s) for s in scenes),
                ties=sum(score('matched_phase1', s) == score('tabletopgen', s) for s in scenes),
                theirs=sum(score('matched_phase1', s) < score('tabletopgen', s) for s in scenes)) if all(judged.values()) else None
    (HERE / 'matched.json').write_text(json.dumps(dict(rows=rows, scenes_won=wins), indent=1))
    columns = [(names[k] + ' \u2191', k, 2, max) for k in keys] + [
        ('Average judge score \u2191', 'avg', 2, max), ('Object pairs that collide % \u2193', 'col_o', 2, min),
        ('Scenes with a collision % \u2193', 'col_s', 1, min), ('Objects that stay put in 5 s of simulation % \u2191', 'dss', 1, max)]
    table = '| Method | Scenes | Objects / scene | Objects / m² | Table covered % | ' + ' | '.join(c[0] for c in columns) + ' |\n|' + '---|' * (5 + len(columns)) + '\n'
    for label, r in rows.items():
        cells = []
        for _, k, digits, best in columns:
            if r[k] is None:
                cells.append('not judged yet')
                continue
            text = f'{r[k]:.{digits}f}'
            cells.append(f'**{text}**' if r[k] == best(x[k] for x in rows.values() if x[k] is not None) else text)
        table += f"| {label} | {len(scenes)} | {r['objects']:.1f} | {r['objects_per_m2']:.1f} | {r['covered']:.1f} | " + ' | '.join(cells) + ' |\n'
    judged_line = (f"Per scene, the mean of the three scores is higher for ours in {wins['ours']} of 18, equal in {wins['ties']}, higher for TabletopGen in {wins['theirs']}."
                   if wins else 'Our scenes were regenerated and have not been judged again yet.')
    notes = f"""
- **Same tables.** Our model was given the outline of each of TabletopGen's 18 released tables and a table type chosen from the names of the objects in their scene (one Claude Opus 5.5 call). One scene per table, no picking. The model may not stop: it fills all 40 slots, and each object that touches no earlier one and lies on the table is kept.
- **Same pictures.** Both are drawn on the same light grey slab with the same camera and light; TabletopGen's own table model is not shown.
- **Same judge, blind.** The 36 scenes were shuffled together and scored by Claude Opus 5.5 without method names. {judged_line}
- **No text score.** These scenes have no prompts. A caption written from TabletopGen's own objects would favour it by construction, so consistency with text is left out here.
- **What still differs.** The objects: TabletopGen generates a mesh per object; ours are MesaTask library models stretched into generated boxes, and our model chooses which objects to place. The released scenes are the authors' selection; ours are not selected.
- **Physics.** Ours is phase 1 only, measured on the generated boxes, which overstates collisions. TabletopGen's is measured on its meshes (Tim's MuJoCo run). The two-phase result for the 30 prompts is in the main table.
"""
    (HERE / 'matched.md').write_text('# Matched comparison: the same 18 tables\n\n\u2191 higher is better, \u2193 lower is better. Bold marks the better value.\n\n' + table + notes)
    bold = lambda text: __import__('re').sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', html.escape(text))
    table_rows = [[c.strip() for c in l.strip('|').split('|')] for l in table.strip().split('\n') if not set(l) <= set('|- ')]
    page = ('<h2>Matched comparison: the same 18 tables</h2><p>\u2191 higher is better, \u2193 lower is better. Bold marks the better value.</p><table>'
            + ''.join('<tr>' + ''.join(f'<{"th" if i == 0 else "td"}>{bold(c)}</{"th" if i == 0 else "td"}>' for c in row) + '</tr>' for i, row in enumerate(table_rows))
            + '</table><pre>' + html.escape(notes) + '</pre><table><tr><th>Table</th><th>Ours, phase 1</th><th>TabletopGen</th></tr>')
    for s in scenes:
        cell = lambda m: (f"<td><img src='renders/{m}__{s}.gif'>" + (' '.join(f'{k} {judged[m][s][k]}' for k in keys) if judged[m] else '') + '</td>')
        page += f"<tr><td class='prompt'><b>{s.replace('_', ' ')}</b></td>{cell('matched_phase1')}{cell('tabletopgen')}</tr>"
    (HERE / 'matched_section.html').write_text(page + '</table>')
    print(table, wins)


if __name__ == '__main__':
    {'generate': generate, 'report': report}[sys.argv[1]]()
