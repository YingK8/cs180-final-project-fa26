"""results.json, results.md, timing.md and report.html from scores/, judge/, renders/ and Tim's benchmark.json.

Run from the repo root: .venv/bin/python final_deliverables/baselines/make_report.py
"""
import html
import json
from pathlib import Path

import physics_and_density as density

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROMPTS = json.loads((HERE / 'prompts.json').read_text())
JUDGE_KEYS = ['CwT', 'OQR', 'LCR', 'PP']
BOLD = __import__('re').compile(r'\*\*(.+?)\*\*')
REFERENCE_NOTE = 'The reference row is real data, not a method. For each prompt it takes one held-out MesaTask table of the same table type: a different table size and different objects from the prompt. It shows what real tables score with this judge and this physics check. Its CwT is what a table gets when it was not made for the prompt.'
# folder of scenes/ and renders/ -> (row label, scores file, phase key)
METHODS = {
    'mesatask_reference_phase1': ('Real MesaTask-10K tables of the same table type (reference; not made for the prompts)', 'mesatask_reference', 'phase1'),
    'all_data_phase1': ('Ours, phase 1 only (trained on all 4 datasets, generation masked to MesaTask)', 'all_data', 'phase1'),
    'all_data_two_phase': ('Ours, two-phase (trained on all 4 datasets, generation masked to MesaTask)', 'all_data', 'two_phase'),
    'mesatask_only_phase1': ('Ours, phase 1 only (retrained on MesaTask only)', 'mesatask_only', 'phase1'),
    'mesatask_only_two_phase': ('Ours, two-phase (retrained on MesaTask only)', 'mesatask_only', 'two_phase'),
    'tabletopgen': ('TabletopGen, 18 released gallery scenes', None, None),
}
PUBLISHED_TEXT = [  # TabletopGen paper (arXiv 2512.01204v4), Table 2: 30 text prompts, GPT-4o judge, Isaac Sim
    ('TabletopGen (published)', 6.63, 6.10, 6.07, 6.27, 6.27, 0.20, 6.67),
    ('MesaTask (published)', 3.63, 4.23, 4.07, 4.57, 4.12, 4.95, 63.33),
    ('Holodeck-table (published)', 3.57, 4.17, 3.90, 4.70, 4.08, 0.00, 0.00)]


def pct(a, b):
    return 100.0 * a / b if b else None


PER_SECOND_NOTE = ("Each value is the metric of the main table divided by the generation time of one scene. Times are phase 1 (PyTorch) plus, "
                   "for two-phase rows, phase 2 (MuJoCo), on an Apple M1 Pro CPU: no GPU, no MLX. TabletopGen's time is an estimate, not a measurement: "
                   "its paper, project page and code repository state no generation time, and it was not run here (it needs paid Seedream, "
                   "Hunyuan3D and OpenRouter keys and a CUDA machine). The estimate is about 20 minutes for a scene of 7 objects, plausibly "
                   "10 to 30, from reading its pipeline.py: one Seedream redraw and one Hunyuan3D mesh job per object, three at a time, polled "
                   "every 15 s (about 7 min at an assumed 2 min per mesh); a rotation search per object on the GPU, 72 rendered angles then "
                   "8 candidates of 140 optimiser steps each, plus one GPT-4.1 call (about 5 min); about 12 further calls to GPT-4.1, GPT-5, "
                   "Gemini 2.5 Pro and Seedream for the scene image, segmentation, inpainting, sizes, top view and placement order (about 6 min); "
                   "local segmentation and assembly (about 2 min). The service latencies are assumed typical values.")
TABLETOPGEN_ESTIMATED_SECONDS = 1200


def fmt(v, digits=2):
    return 'n/a' if v is None else f'{v:.{digits}f}'


def bold_best(md):
    """The markdown table with the best value of every column that has an arrow in bold. Rows that are not a
    method (the real-data reference) do not compete. Ties are all bold."""
    lines = md.rstrip('\n').split('\n')
    rows = [[c.strip() for c in l.strip('|').split('|')] for l in lines]
    for column, name in enumerate(rows[0]):
        if name[-1] not in '\u2191\u2193':
            continue
        values = {}
        for r, row in enumerate(rows[2:], 2):
            try:
                if 'reference' not in row[0]:
                    values[r] = float(row[column])
            except ValueError:
                pass
        if values:
            best = (max if name[-1] == '\u2191' else min)(values.values())
            for r, v in values.items():
                if v == best:
                    rows[r][column] = f'**{rows[r][column]}**'
    return '\n'.join('| ' + ' | '.join(row) + ' |' for row in rows) + '\n'


def judge_means(folder):
    rows = [json.loads(p.read_text()) for p in sorted((HERE / 'judge').glob(f'{folder}__*.json'))]
    out = {'judged_scenes': len(rows)}
    for k in JUDGE_KEYS:
        values = [r[k] for r in rows if r.get(k) is not None]
        out[k] = sum(values) / len(values) if values else None
    given = [out[k] for k in JUDGE_KEYS if out[k] is not None]
    out['Avg'] = sum(given) / len(given) if given else None
    return out


def physics(scores_file, phase):
    path = HERE / 'scores' / f'{scores_file}.json'
    if not path.exists():
        return None
    rows = [r[phase] for r in json.loads(path.read_text()).values() if r[phase]]
    total = lambda k: sum(r[k] for r in rows)
    return dict(scenes=len(rows), objects_per_scene=total('objects') / len(rows), stacked_per_scene=total('stacked') / len(rows),
                col_o=pct(total('colliding_pairs'), total('pairs')), col_s=pct(sum(r['colliding_pairs'] > 0 for r in rows), len(rows)),
                dss=pct(total('settled'), total('objects')), ss=pct(total('support_stable'), total('objects')),
                fell_off_table=total('fell_off_table') if phase == 'two_phase' else None)


def tabletopgen_physics():
    bench = json.loads((REPO / 'tim_experiments/stack_datagen/results/benchmark/benchmark.json').read_text())
    found = []
    def walk(node):
        if isinstance(node, dict):
            if 'col_o' in node and node.get('scenes') == 18:
                found.append(node)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(bench['scored'])
    r = found[0]
    return dict(scenes=18, objects_per_scene=r['objects_per_scene'], stacked_per_scene=r['stacked_per_scene'],
                col_o=r['col_o'], col_s=r['col_s'], dss=r['dss'], ss=None, fell_off_table=None)


def timing():
    out = {}
    for tag in ('all_data', 'mesatask_only'):
        path = HERE / 'scores' / f'{tag}.json'
        if not path.exists():
            continue
        rows = [r for r in json.loads(path.read_text()).values() if r['phase1']]
        objects = sum(r['phase1']['objects'] for r in rows)
        p1, p2 = sum(r['phase1_seconds'] for r in rows), sum(r['phase2_seconds'] for r in rows)
        out[tag] = dict(scenes=len(rows), objects=objects, phase1_scene=p1 / len(rows), phase1_object=p1 / objects,
                        phase2_scene=p2 / len(rows), phase2_object=p2 / objects)
    return out


def main():
    results = {}
    for folder, (label, scores_file, phase) in METHODS.items():
        phys = tabletopgen_physics() if folder == 'tabletopgen' else physics(scores_file, phase)
        if phys is None:
            continue
        scene_rows = density.tabletopgen_rows() if folder == 'tabletopgen' else density.our_rows(folder)
        results[folder] = dict(label=label, **phys, **judge_means(folder),
                               objects_per_m2=sum(r['objects'] / r['table_m2'] for r in scene_rows) / len(scene_rows),
                               table_covered_percent=100 * sum(r['covered'] for r in scene_rows) / len(scene_rows))
    times = timing()
    training = json.loads((HERE / 'training_times.json').read_text())
    (HERE / 'results.json').write_text(json.dumps(dict(methods=results, timing=times, training=training,
                                                        published_text_driven=PUBLISHED_TEXT), indent=1))

    head = '| Method | Scenes | Objects / scene | Objects / m² | Table covered % | Consistency with text ↑ | Object quality and recognizability ↑ | Layout coherence and realism ↑ | Physical plausibility ↑ | Average judge score ↑ | Object pairs that collide % ↓ | Scenes with a collision % ↓ | Objects that stay put in 5 s of simulation % ↑ | Objects centred over their support % ↑ | Training time (Kaggle T4) | Generation time, seconds per scene (M1 Pro CPU) ↓ |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n'
    table = head
    ours = times.get('all_data')
    for folder, r in results.items():
        trained = 'none: training-free' if folder == 'tabletopgen' else 'n/a'
        runtime = 'n/a'  # real data and TabletopGen's released scenes were not generated here
        if folder == 'tabletopgen':
            runtime = f'about {TABLETOPGEN_ESTIMATED_SECONDS} (estimated from its code, not measured)'
        tag = folder.split('_phase1')[0].split('_two_phase')[0]
        if tag in times:
            trained = next(t['minutes'] for t in training if t.get('tag') == tag).split(' training')[0]
            runtime = f"{times[tag]['phase1_scene'] + times[tag]['phase2_scene'] * folder.endswith('two_phase'):.2f}"
        table += (f"| {r['label']} | {r['scenes']} | {r['objects_per_scene']:.1f} | {r['objects_per_m2']:.1f} | {r['table_covered_percent']:.1f} | " + ' | '.join(fmt(r[k]) for k in JUDGE_KEYS + ['Avg'])
                  + f" | {fmt(r['col_o'])} | {fmt(r['col_s'], 1)} | {fmt(r['dss'], 1)} | {fmt(r['ss'], 1)} | {trained} | {runtime} |\n")
    for name, cwt, oqr, lcr, pp, avg, col_o, col_s in PUBLISHED_TEXT:
        table += f'| {name} | 30 | n/a | n/a | n/a | {cwt:.2f} | {oqr:.2f} | {lcr:.2f} | {pp:.2f} | {avg:.2f} | {col_o:.2f} | {col_s:.1f} | n/a | n/a | {'none: training-free' if name.startswith('TabletopGen') else 'not stated'} | not stated |\n'
    table = bold_best(table)
    per_second = ('| Method | Objects per scene | Seconds per scene ↓ | Objects placed per second ↑ | Objects that stay put per second ↑ '
                  '| Collision-free scenes per minute ↑ | Table covered, % per second ↑ | Average judge score per second ↑ |\n' + '| --- ' * 8 + '|\n')
    for folder, r in results.items():
        tag = folder.split('_phase1')[0].split('_two_phase')[0]
        if tag not in times:
            continue
        seconds = times[tag]['phase1_scene'] + times[tag]['phase2_scene'] * folder.endswith('two_phase')
        per_second += (f"| {r['label']} | {r['objects_per_scene']:.1f} | {seconds:.2f} | {r['objects_per_scene'] / seconds:.2f} | {r['objects_per_scene'] * r['dss'] / 100 / seconds:.2f} "
                       f"| {60 * (1 - r['col_s'] / 100) / seconds:.2f} | {r['table_covered_percent'] / seconds:.2f} | {fmt(r['Avg'] and r['Avg'] / seconds, 3)} |\n")
    per_second = bold_best(per_second)
    r, seconds = results['tabletopgen'], TABLETOPGEN_ESTIMATED_SECONDS
    per_second += (f"| {r['label']} (time estimated from its code, not measured) | {r['objects_per_scene']:.1f} | about {seconds} | {r['objects_per_scene'] / seconds:.3f} "
                   f"| {r['objects_per_scene'] * r['dss'] / 100 / seconds:.3f} | {60 * (1 - r['col_s'] / 100) / seconds:.2f} | {r['table_covered_percent'] / seconds:.3f} | {r['Avg'] / seconds:.4f} |\n")
    (HERE / 'per_second.md').write_text('# Metrics for each second of generation\n\n' + per_second + '\n' + PER_SECOND_NOTE + '\n')
    notes = (HERE / 'results_notes.md').read_text()
    (HERE / 'results.md').write_text('# Text-driven comparison in the style of TabletopGen Table 2\n\n↑ higher is better, ↓ lower is better. The first five score columns are judge scores from 1 to 7. Under the pictures they are abbreviated: CwT consistency with text, OQR object quality and recognizability, LCR layout coherence and realism, PP physical plausibility. In the paper, the two collision columns are called Col_O and Col_S, and the two stability columns DSS and SS.\n\n' + table + '\n' + notes)

    t = '| Model | Training data | Steps | Training time (Kaggle T4) |\n|---|---|---|---|\n'
    for row in training:
        t += f"| {row['model']} | {row['data']} | {row['steps']} | {row['minutes']} |\n"
    t += '\n| Weights | Scenes | Objects | Phase 1 s / scene | Phase 1 s / object | Phase 2 s / scene | Phase 2 s / object | Both s / scene |\n|---|---|---|---|---|---|---|---|\n'
    for tag, r in times.items():
        t += (f"| {tag.replace('_', ' ')} | {r['scenes']} | {r['objects']} | {r['phase1_scene']:.2f} | {r['phase1_object']:.3f} | "
              f"{r['phase2_scene']:.3f} | {r['phase2_object']:.4f} | {r['phase1_scene'] + r['phase2_scene']:.2f} |\n")
    timing_notes = (HERE / 'timing_notes.md').read_text()
    (HERE / 'timing.md').write_text('# Timing\n\n' + t + '\n' + timing_notes)

    def md_table_html(md):
        lines = [l for l in md.strip().split('\n') if l.startswith('|')]
        rows = [[c.strip() for c in l.strip('|').split('|')] for l in lines if not set(l) <= set('|- ')]
        return '<table>' + ''.join('<tr>' + ''.join(f'<{"th" if i == 0 else "td"}>{BOLD.sub(r"<b>\\1</b>", html.escape(c))}</{"th" if i == 0 else "td"}>' for c in row) + '</tr>'
                                   for i, row in enumerate(rows)) + '</table>'

    scene_seconds = {p.stem: json.loads(p.read_text()) for p in (HERE / 'scores').glob('*.json')}   # tag -> prompt id -> seconds

    def cell(folder, pid, kind='gif'):
        name = f'{folder}__{pid}'
        if not (HERE / 'renders' / f'{name}.{kind}').exists():
            return '<td>n/a</td>'
        judged = HERE / 'judge' / f'{name}.json'
        scores = ''
        if judged.exists():
            j = json.loads(judged.read_text())
            scores = '<br>' + ' '.join(f'{k} {j[k] if j.get(k) is not None else "n/a"}' for k in JUDGE_KEYS)
        seconds = scene_seconds.get(folder.split('_phase1')[0].split('_two_phase')[0], {}).get(pid)
        took = ''
        if seconds:
            took = f"<br>generated in {seconds['phase1_seconds']:.1f} s" + (f" + {seconds['phase2_seconds']:.1f} s physics" if folder.endswith('two_phase') else '')
        return f'<td><img src="renders/{name}.{kind}">{took}{scores}</td>'

    shown = [f for f in METHODS if f not in ('tabletopgen', 'mesatask_reference_phase1') and f in results]   # the reference tables are not the prompts' scenes
    reference = sorted((HERE / 'renders').glob('mesatask_reference_phase1__p??.gif'))
    reference_html = ('<h2>Real MesaTask tables (reference, not a method)</h2><p>' + REFERENCE_NOTE + '</p><div class="row">' + ''.join(
        f'<figure><img src="renders/{p.name}"><figcaption>type matched to {p.stem.split("__")[1]}</figcaption></figure>' for p in reference) + '</div>')
    grid = '<table><tr><th>Prompt</th>' + ''.join(f'<th>{html.escape(METHODS[f][0])}</th>' for f in shown) + '</tr>'
    for p in PROMPTS:
        grid += (f"<tr><td class='prompt'><b>{p['id']}</b> {html.escape(p['prompt'])}<br><i>{p['table_type']}, {p['width_m']} x {p['depth_m']} m</i></td>"
                 + ''.join(cell(f, p['id']) for f in shown) + '</tr>')
    grid += '</table>'
    stills = '<table><tr><th>Prompt</th>' + ''.join(f'<th>{html.escape(METHODS[f][0])}</th>' for f in shown) + '</tr>'
    for p in PROMPTS:
        stills += f"<tr><td class='prompt'><b>{p['id']}</b></td>" + ''.join(cell(f, p['id'], 'png').replace('.png', '_perspective.png') for f in shown) + '</tr>'
    stills += '</table>'
    ttg = sorted((HERE / 'renders').glob('tabletopgen__*.gif'))
    ttg_html = '<div class="row">' + ''.join(f'<figure><img src="renders/{p.name}"><figcaption>{p.stem.split("__")[1]}</figcaption></figure>' for p in ttg) + '</div>'
    sections = [s.split('\n\n', 1) for s in (HERE / 'results.md').read_text().split('\n# ')]
    read = lambda name: (HERE / name).read_text() if (HERE / name).exists() else ''   # written by physics_and_density.py
    phase2_html, density_md = read('phase2_section.html'), read('packing_density.md')
    matched_html = read('matched_section.html')                                    # written by matched_tabletopgen.py
    density_html = ('<h2>Packing density</h2>' + md_table_html(density_md) + '<pre>' + html.escape(density_md.split('|\n\n')[-1]) + '</pre>') if density_md else ''
    page = f'''<!doctype html><meta charset="utf-8"><title>Two-phase tabletop pipeline: baselines</title>
<style>body{{font:15px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1500px;padding:0 16px;color:#111}}
table{{border-collapse:collapse;margin:12px 0}}th,td{{border:1px solid #ccc;padding:5px 8px;text-align:center;vertical-align:top;font-size:13px}}
th{{background:#f1f1f1}}td.prompt{{text-align:left;max-width:220px}}td img{{width:250px;display:block}}
.row{{display:flex;flex-wrap:wrap;gap:8px}}figure{{margin:0}}figure img{{width:280px}}figcaption{{font-size:12px;text-align:center}}pre{{white-space:pre-wrap}}</style>
<h1>Two-phase tabletop pipeline: baselines in the style of TabletopGen</h1>
<p>Phase 1: the stacking model picks each object's class, size and support and places it with a flow. Phase 2: a real MesaTask model takes the place of every box, is lowered onto its support, and the scene settles in MuJoCo for 5 s. Phase-1 pictures draw MesaTask models stretched into the boxes; two-phase pictures draw the models the physics used. Full definitions and deviations from the paper: results.md.</p>
<h2>Metrics</h2><p>↑ higher is better, ↓ lower is better. The first five score columns are judge scores from 1 to 7. Under the pictures they are abbreviated: CwT consistency with text, OQR object quality and recognizability, LCR layout coherence and realism, PP physical plausibility. In the paper, the two collision columns are called Col_O and Col_S, and the two stability columns DSS and SS.</p>{md_table_html(table)}<h2>Metrics for each second of generation</h2>{md_table_html(per_second)}<p>{PER_SECOND_NOTE}</p>
{matched_html}
{density_html}
{phase2_html}
<h2>How a scene is made, and side by side</h2>
<p>Phase-1 columns play the generation: objects appear one at a time and move along their flow. Two-phase columns play the 5 s of physics on the real models placed from the phase-1 result. Scores under a picture are the judge's for that scene.</p>{grid}
<h2>Final scenes, still</h2>{stills}
{reference_html}
<h2>TabletopGen's released scenes, same camera</h2>{ttg_html}
<h2>Notes</h2><pre>{html.escape(notes)}</pre><pre>{html.escape(timing_notes)}</pre>'''
    (HERE / 'report.html').write_text(page)
    print(table)


if __name__ == '__main__':
    main()
