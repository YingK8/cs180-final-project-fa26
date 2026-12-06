"""Write results/stack_report.html: the table stacking model
(stack_table_model.ipynb), its scores and coloured 3D GIFs.

Inputs (Kaggle downloads in .kaggle-outputs/; a run not downloaded yet is
left out):
  stack-tidy/stacktable/                    v6 weights scored by the same
                                            evaluation code (kernel stack-tidy)
  stack-table-model/v6/stacktable/          v6 training history
  stack-table-t-weighted-strong/stacktable/ geometry losses weighted by t,
                                            4 times Mingliang's weights
  table-scenes-render/                      GIFs and rendered.json
The GIFs are copied to results/stack_3d/.

    python kevin_experiments/stack_up/make_stack_report.py
"""

import html, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOWNLOADS = HERE.parents[1] / '.kaggle-outputs'
GIF_DIR = HERE / 'results/stack_3d'
SOURCES = ('MesaTask', 'TO-Scene', 'InternScenes scans',
           'InternScenes generated')
# run name: (scores, training history, method names for best of 8 and one
# draw in that run's evaluation.json)
RUNS = {
    'v6: losses for t ≥ 0.5, weights 1 and 10': (
        'stack-tidy/stacktable/evaluation.json',
        'stack-table-model/v6/stacktable/history.json',
        ('generated, best of 8 by a hand-written check (old)',
         'generated, one draw')),
    'losses weighted by t, weights 4 and 40': (
        'stack-table-t-weighted-strong/stacktable/evaluation.json',
        'stack-table-t-weighted-strong/stacktable/history.json',
        ('generated, best of 8', 'generated, one draw (the model alone)')),
}
SCORES = ('objects', 'pair overlap', 'any corner off its support',
          'over the table edge (> 1 cm)', 'stayed put in physics',
          'stacked share', 'stacked pairs seen in training',
          'class mix difference')
LOSSES = ('class', 'support', 'pose', 'overlap', 'boundary')


def load(path):
    return json.loads((DOWNLOADS / path).read_text())


def table(header, rows):
    head = ''.join(f'<th>{html.escape(h)}</th>' for h in header)
    body = ''.join('<tr>' + ''.join(
        f'<td>{html.escape(str(cell))}</td>' for cell in row) + '</tr>'
        for row in rows)
    return f'<table><tr>{head}</tr>{body}</table>'


def mean_and_error(score):
    if not score:
        return '–'
    if score['standard error'] is None:
        return f'{score["mean"]:.3f}'
    return f'{score["mean"]:.3f} ± {score["standard error"]:.3f}'


def main():
    runs = {name: (load(scores), load(history), methods)
            for name, (scores, history, methods) in RUNS.items()
            if (DOWNLOADS / scores).exists()}
    any_scores = next(iter(runs.values()))[0]
    score_tables = ''
    for source in SOURCES:
        rows = [['real tables', *(mean_and_error(
            any_scores[f'{source}: real table'].get(score))
            for score in SCORES)]]
        for name, (scores, _, methods) in runs.items():
            for label, method in zip(('best of 8', 'one draw'), methods):
                rows.append([f'{name}, {label}', *(mean_and_error(
                    scores[f'{source}: {method}'].get(score))
                    for score in SCORES)])
        score_tables += f'<h3>{source}</h3>' + table(['', *SCORES], rows)
    history_tables = ''
    for name, (_, history, _) in runs.items():
        best = min(history, key=lambda row: sum(row[k] for k in LOSSES))
        history_tables += (
            f'<h3>{html.escape(name)}: lowest held-out loss at step '
            f'{best["step"]}</h3>' + table(['step', *LOSSES, 'sum'], [
                [row['step'], *(f'{row[k]:.3f}' for k in LOSSES),
                 f'{sum(row[k] for k in LOSSES):.3f}'] for row in history]))

    rendered = load('table-scenes-render/rendered.json')
    GIF_DIR.mkdir(parents=True, exist_ok=True)
    for scene in rendered:
        shutil.copy(DOWNLOADS / f'table-scenes-render/{scene["name"]}.gif',
                    GIF_DIR / f'{scene["name"]}.gif')
    missing = sorted({name for scene in rendered
                      for name in scene['objects without a model']})
    gifs = ''.join(
        f'<figure><img src="stack_3d/{scene["name"]}.gif" loading="lazy" '
        f'alt="{html.escape(scene["title"])}"><figcaption>'
        f'{html.escape(scene["title"])}</figcaption></figure>'
        for scene in rendered)
    following = '; '.join(
        f'{name}: ' + load(str(Path(RUNS[name][0]).parent / 'label_following.json'))[
            'closest to asked type'] for name in runs)

    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Table stacking model: scores and 3D results</title>
<style>
body {{ font: 15px/1.5 -apple-system, Helvetica, Arial, sans-serif;
  max-width: 1500px; margin: 2rem auto; padding: 0 1rem; color: #111; }}
h1 {{ font-size: 1.6rem; }} h2 {{ border-bottom: 1px solid #000;
  margin-top: 2.5rem; }}
table {{ border-collapse: collapse; margin: .5rem 0 1rem; font-size: 12px; }}
th, td {{ border: 1px solid #ccc; padding: 3px 6px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
.grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: .6rem; }}
figure {{ margin: 0; }} img {{ width: 100%; border: 1px solid #ddd; }}
figcaption {{ font-size: 12px; color: #444; }}
</style></head><body>
<h1>Table stacking model: scores and 3D results</h1>
<p>The model builds a table one object at a time. For each object it
chooses a class, a real size, what the object rests on (the table or an
object already placed) and a placement on that support from a flow; the
height is the support's top. It is trained on four datasets as one pool
(TO-Scene, InternScenes scans and generated, MesaTask) with class and
support cross-entropy, the flow loss, and Mingliang's overlap and boundary
losses on where the flow would end.</p>
<p>Generation draws 8 placements for each object and keeps the one a
hand-written check scores best (overhang off its support plus overlap with
placed objects). "One draw" is the model alone, scored on the same tables to
show what the check adds.</p>

<h2>1. What changed in training</h2>
<p>Mingliang's losses were applied only for flow time t ≥ 0.5 (an estimate
of where the flow ends is poor early on). They are now weighted by t
instead: the same idea without the 0.5 cut-off. The weights are 4 times his
(4 for overlap, 40 for the boundary). Trained from scratch for 15,000 steps
on a T4. A run with his original weights was not done, so this does not
show which of the two changes made the gain.</p>

<h2>2. Scores</h2>
<p>100 held-out tables per dataset; mean ± standard error over tables
(physics: the first 40, MuJoCo, the table shaped like its outline). Shares
are per table: pair overlap is the share of object pairs that overlap by
more than 10% of the smaller one; "over the table edge" counts footprints
more than 1 cm past it; "stayed put" counts objects that move less than
2 cm in 2 s. Table types whose generated tables are closest to the type
asked for: {html.escape(following)}.</p>
{score_tables}

<h2>3. Held-out losses during training</h2>
{history_tables}

<h2>4. Generated tables (best of 8)</h2>
<p>The first 6 held-out tables of each dataset, as generated (not picked),
drawn with coloured MesaTask 3D models; each object appears with every flow
step. Classes without a model are grey boxes:
{html.escape(', '.join(missing) or 'none')}.</p>
<div class="grid">{gifs}</div>

<h2>5. What is set by hand</h2>
<ul>
<li>Model and training: width, layers, heads, learning rate, batch, steps,
flow steps, the two geometry-loss weights and their 0.01 margin.</li>
<li>Generation: 8 draws, and the check that keeps one of them.</li>
<li>Data labels: what counts as resting on an object (bottom over 1.5 cm
up, within 3 cm of its top, at least 30% of its base over it).</li>
<li>Scores only: their thresholds (10% overlap, 1 cm, 2 cm).</li>
</ul>
</body></html>
'''
    (HERE / 'results/stack_report.html').write_text(page)
    print('wrote', HERE / 'results/stack_report.html', len(runs), 'runs,',
          len(rendered), 'GIFs')


if __name__ == '__main__':
    main()
