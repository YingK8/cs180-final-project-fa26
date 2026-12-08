"""Two additions to the report: what MuJoCo does in phase 2, and how full the tables are.

  mujoco    every phase-1 scene of scenes/all_data_phase1 as MuJoCo simulates it (the generated boxes): a picture at
            the start and one after 5 s  -> renders/mujoco/<prompt id>_start.png, _settled.png, phase2_mujoco.json,
            phase2_section.html (make_report.py puts it into report.html)
  density   share of the table covered by objects, ours against TabletopGen's released scenes
            -> packing_density.json, packing_density.md (make_report.py puts it into report.html and results.md)

Run from the repo root: MUJOCO_GL=glfw .venv/bin/python final_deliverables/baselines/physics_and_density.py <command>
"""
import html
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROMPTS = json.loads((HERE / 'prompts.json').read_text())


def mujoco():
    sys.path.insert(0, str(REPO / 'tim_experiments/stack_datagen'))
    from stackgen import benchmark as M
    from stackgen import bridge as B
    out = HERE / 'renders/mujoco'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in PROMPTS:
        sc = B.load_scene(json.loads((HERE / 'scenes/all_data_phase1' / f'{p["id"]}.json').read_text()))
        n = len(sc['boxes'])
        objects, stacked = np.arange(1, n + 1), sc['supports'] >= 0
        camera = B.table_camera(sc)
        camera['lookat'][2] += M.TABLE_H - B.TABLE_T
        before = M.score(M.raw_box_scene(sc), objects, stacked, table=0)['colliding_pairs']
        scene = M.raw_box_scene(sc)
        start = scene.poses()
        scene.render(str(out / f'{p["id"]}_start.png'), 640, 480, camera=camera)
        scene.step(round(M.SETTLE_S / scene.model.opt.timestep))
        scene.render(str(out / f'{p["id"]}_settled.png'), 640, 480, camera=camera)
        end = scene.poses()
        moved = np.linalg.norm(end[1:, :3] - start[1:, :3], axis=1)
        again = M.raw_box_scene(sc)
        again.set_poses(end)
        after = M.score(again, objects, stacked, table=0)['colliding_pairs']
        rows.append(dict(id=p['id'], objects=n, colliding_pairs_before=before, colliding_pairs_after=after,
                         moved_over_3cm=int((moved > M.MOVE_M).sum()), largest_move_m=float(moved.max()),
                         fell_off_table=int((end[1:, 2] - M.TABLE_H < -0.05).sum())))
        print(rows[-1], flush=True)
    (HERE / 'phase2_mujoco.json').write_text(json.dumps(rows, indent=1))
    total = lambda k: sum(r[k] for r in rows)
    page = (f'<h2>Phase 2: what MuJoCo does</h2><p>Phase 2 hands the generated boxes to MuJoCo and simulates 5 s. Left and middle: '
            f'MuJoCo\'s own view of what it simulates, the boxes at the start and after 5 s (blue rests on the table, orange on '
            f'another object). Right: the same 5 s drawn with the coloured models. Over the 30 scenes: colliding pairs '
            f'{total("colliding_pairs_before")} to {total("colliding_pairs_after")}, {total("moved_over_3cm")} of {total("objects")} '
            f'objects moved more than 3 cm, {total("fell_off_table")} ended off the table. Scenes where most moved come first; '
            f'in scenes near the bottom nothing overlapped, so nothing moves.</p>'
            '<table><tr><th>Prompt</th><th>MuJoCo, start (phase-1 boxes)</th><th>MuJoCo, after 5 s</th><th>The same 5 s, coloured models</th></tr>')
    for r in sorted(rows, key=lambda r: (-r['moved_over_3cm'], -r['largest_move_m'])):
        prompt = next(p['prompt'] for p in PROMPTS if p['id'] == r['id'])
        page += (f"<tr><td class='prompt'><b>{r['id']}</b> {html.escape(prompt)}<br>colliding pairs {r['colliding_pairs_before']} to "
                 f"{r['colliding_pairs_after']}<br>{r['moved_over_3cm']} of {r['objects']} objects moved over 3 cm (largest "
                 f"{100 * r['largest_move_m']:.0f} cm)<br>{r['fell_off_table']} off the table</td>"
                 f"<td><img src='renders/mujoco/{r['id']}_start.png'></td>"
                 f"<td><img src='renders/mujoco/{r['id']}_settled.png'></td>"
                 f"<td><img src='renders/all_data_two_phase__{r['id']}.gif'></td></tr>")
    (HERE / 'phase2_section.html').write_text(page + '</table>')


def polygon_area(xy):
    x, y = np.asarray(xy, float).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def our_rows(folder):
    rows = []
    for path in sorted((HERE / 'scenes' / folder).glob('*.json')):
        d = json.loads(path.read_text())
        boxes, on_table = np.array(d['boxes']).reshape(-1, 8), np.array(d['supports']) < 0
        if 'poses' in d:                                   # after phase 2: what fell off the table no longer covers it
            on_table &= boxes[:, 2] > -0.05
        table = polygon_area(d['table_outline'])
        rows.append(dict(table_m2=table, objects=len(boxes), on_table=int(on_table.sum()),
                         covered=float((boxes[on_table, 3] * boxes[on_table, 4]).sum() / table)))
    return rows


def tabletopgen_rows():
    footprints = json.loads((HERE / 'tabletopgen_footprints.json').read_text())
    scored = json.loads((REPO / 'tim_experiments/stack_datagen/results/benchmark/per_scene/tabletopgen.json').read_text())['rows']
    stacked = {r['scene']: dict(zip(r['real']['names'], r['real']['per_object']['stacked'])) for r in scored}
    rows = []
    for scene, nodes in footprints.items():
        tables = [n for n in nodes if n['name'].lower().startswith('table')]
        table = tables[0] if len(tables) == 1 else max(nodes, key=lambda n: n['hull_m2'])   # as Tim's importer picks it
        objects = [n for n in nodes if n is not table]
        on_table = [n for n in objects if not stacked[scene].get(n['name'], False)]
        rows.append(dict(table_m2=table['hull_m2'], objects=len(objects), on_table=len(on_table),
                         covered=sum(n['footprint_m2'] for n in on_table) / table['hull_m2']))
    return rows


def density():
    methods = {'Real MesaTask-10K tables (reference, not a method)': our_rows('mesatask_reference_phase1'),
               'Ours, phase 1': our_rows('all_data_phase1'), 'Ours, two-phase': our_rows('all_data_two_phase'),
               'TabletopGen, 18 released scenes': tabletopgen_rows()}
    mean = lambda rows, k: float(np.mean([r[k] for r in rows]))
    summary = {name: dict(scenes=len(rows), table_m2=mean(rows, 'table_m2'), objects=mean(rows, 'objects'),
                          objects_per_m2=float(np.mean([r['objects'] / r['table_m2'] for r in rows])),
                          covered_percent=100 * mean(rows, 'covered'),
                          covered_percent_median=100 * float(np.median([r['covered'] for r in rows])),
                          covered_percent_max=100 * max(r['covered'] for r in rows)) for name, rows in methods.items()}
    (HERE / 'packing_density.json').write_text(json.dumps(dict(summary=summary, per_scene=methods), indent=1))
    table = ('| Method | Scenes | Table area m2 | Objects / scene | Objects / m2 | Table covered %, mean | median | fullest scene |\n'
             '|---|---|---|---|---|---|---|---|\n')
    for name, s in summary.items():
        table += (f"| {name} | {s['scenes']} | {s['table_m2']:.2f} | {s['objects']:.1f} | {s['objects_per_m2']:.1f} | "
                  f"{s['covered_percent']:.1f} | {s['covered_percent_median']:.1f} | {s['covered_percent_max']:.1f} |\n")
    notes = '''
- Density has no better or worse direction: it says how full the tables are. The real MesaTask tables are the reference.
- **Objects / m2** is the mean over scenes of each scene's objects divided by its table area, so small tables weigh in fully.
- **Table covered** is the summed footprint of the objects that rest on the table, divided by the table area, averaged over scenes. An object's footprint is the smallest rectangle around it seen from above: our generated box, or that rectangle fitted to a TabletopGen mesh. Rectangles overstate round objects, in every row alike.
- Objects resting on other objects do not add to the covered area. For TabletopGen, which objects are stacked comes from Tim's MuJoCo run of its scenes. In our two-phase row, objects that fell off the table do not count.
- Table area: ours is the outline the scene was generated on; TabletopGen's is the convex outline of its table mesh seen from above.
- The tables differ: ours come from the 30 prompts (sizes chosen by the front end), TabletopGen's are the 18 scenes its authors released. This compares how full the scenes are, not the same tables.
'''
    (HERE / 'packing_density.md').write_text('# Packing density\n\n' + table + notes)
    print(table)


if __name__ == '__main__':
    {'mujoco': mujoco, 'density': density}[sys.argv[1]]()
