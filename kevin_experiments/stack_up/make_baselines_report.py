"""Write kevin_experiments/stack_up/results/baselines_report.html (run with .venv) from the saved
baseline and comparison metrics, with top-down sketches of the start layouts."""

import html, json, math
from pathlib import Path

REPO = Path('/Users/meli/Desktop/Kevin/UCB/cs180/final')
RESULTS = REPO / 'kevin_experiments/stack_up/results'
metrics = {
    **json.loads((RESULTS / 'stack_metrics.json').read_text()),
    **json.loads((RESULTS / 'baseline_metrics.json').read_text()),
}
scene_rows = json.loads((RESULTS / 'baseline_scene_rows.json').read_text())
exemplars = json.loads((REPO / '.kaggle-outputs/knn_exemplars/knn_exemplars.json').read_text())
llm_scenes = json.loads((REPO / '.kaggle-outputs/layoutgpt_qwen/layoutgpt_scenes.json').read_text())
CLASS_NAMES = exemplars['class_names']
test_tables = {t['outline_index']: t for t in exemplars['test_tables']}
KNN_COPY_INDEX = {0: 4, 1: 0}  # torch.randint(5, generator seeded with the seed), as knn_copy

ROWS = [  # (metrics key, label, group)
    ('random', 'Random', 'empty table'),
    ('flow', 'Flow (ours)', 'empty table'),
    ('flow, nudge 2', 'Flow + nudge 2 (ours)', 'empty table'),
    ('knn', 'KNN copy', 'start layout as it is'),
    ('layoutgpt', 'LayoutGPT (Qwen2.5-3B)', 'start layout as it is'),
    ('knn + refine', 'KNN + refine', 'start layout, then ours'),
    ('layoutgpt + refine', 'LayoutGPT + refine', 'start layout, then ours'),
]
COLUMNS = [  # (metrics key, header, kind)
    ('objects', 'Objects', 'count'),
    ('stacked', 'Stacked', 'count'),
    ('highest level', 'Highest level', 'level'),
    ('distinct classes', 'Classes', 'count'),
    ('most common class share', 'Top class share', 'share'),
    ('start boxes kept', 'Start boxes passing checks', 'share'),
    ('all stayed put', 'All stayed put', 'share'),
    ('stacked stayed put', 'Stacked stayed put', 'share'),
]


def cell(value, kind):
    if value is None:
        return '<td class="na">–</td>'
    text = f'{value:.0%}' if kind == 'share' else f'{value:.1f}'
    return f'<td>{text}</td>'


def results_table():
    head = ''.join(f'<th>{h}</th>' for _, h, _ in COLUMNS)
    body, last_group = [], None
    for key, label, group in ROWS:
        if group != last_group:
            body.append(f'<tr class="group"><td colspan="{len(COLUMNS) + 1}">{group}</td></tr>')
            last_group = group
        row_class = ' class="best"' if key == 'layoutgpt + refine' else ''
        body.append(f'<tr{row_class}><th>{label}</th>'
                    + ''.join(cell(metrics[key].get(c), kind) for c, _, kind in COLUMNS) + '</tr>')
    return f'<table class="results"><thead><tr><th>Method</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def bar_chart(column, title, kind):
    top = max(metrics[k].get(column) or 0 for k, _, _ in ROWS)
    if kind == 'share':
        top = 1
    bars = []
    for key, label, group in ROWS:
        value = metrics[key].get(column)
        width = 0 if value is None else 100 * value / top
        text = '–' if value is None else (f'{value:.0%}' if kind == 'share' else f'{value:.1f}')
        tone = {'empty table': 'ours' if 'flow' in key else 'plain',
                'start layout as it is': 'raw', 'start layout, then ours': 'refined'}[group]
        bars.append(f'<div class="bar-row"><span class="bar-label">{label}</span>'
                    f'<span class="bar-track"><span class="bar {tone}" style="width:{width:.1f}%"></span></span>'
                    f'<span class="bar-value">{text}</span></div>')
    return f'<figure class="chart"><figcaption>{title}</figcaption>{"".join(bars)}</figure>'


def box_corners(x, y, size_x, size_y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * dx - s * dy, y + s * dx + c * dy)
            for dx, dy in ((size_x / 2, size_y / 2), (-size_x / 2, size_y / 2),
                           (-size_x / 2, -size_y / 2), (size_x / 2, -size_y / 2))]


def top_down_svg(outline_xy, boxes, supports, labels):
    """boxes: [x, y, size_x, size_y, yaw]; stacked boxes (support >= 0) are drawn orange."""
    xs = [p[0] for p in outline_xy]
    ys = [p[1] for p in outline_xy]
    pad = 0.05
    x0, y0, width, height = min(xs) - pad, min(ys) - pad, max(xs) - min(xs) + 2 * pad, max(ys) - min(ys) + 2 * pad
    to_svg = lambda p: f'{p[0]:.3f},{-p[1]:.3f}'  # flip y so +y is up
    parts = [f'<polygon class="outline" points="{" ".join(map(to_svg, outline_xy))}"/>']
    for box, support, label in zip(boxes, supports, labels):
        corners = ' '.join(map(to_svg, box_corners(*box)))
        parts.append(f'<polygon class="{"stacked" if support >= 0 else "on-table"}" points="{corners}">'
                     f'<title>{html.escape(label)}</title></polygon>')
    view = f'{x0:.3f} {-(y0 + height):.3f} {width:.3f} {height:.3f}'
    return f'<svg viewBox="{view}" preserveAspectRatio="xMidYMid meet">{"".join(parts)}</svg>'


def knn_sketch(outline_index, seed):
    table = test_tables[outline_index]
    copied = table['nearest_tables'][KNN_COPY_INDEX[seed]]
    stretch = [t / c for t, c in zip(table['extent_xy'], copied['extent_xy'])]
    boxes = [[b[0] * stretch[0], b[1] * stretch[1], b[3], b[4], b[6]] for b in copied['boxes']]
    return top_down_svg(table['outline_xy'], boxes, copied['supports'], copied['classes'])


def llm_sketch(scene):
    table = test_tables[scene['outline_index']]
    boxes = [[b[0], b[1], b[3], b[4], b[7]] for b in scene['boxes']]
    labels = [CLASS_NAMES[int(b[6])] for b in scene['boxes']]
    return top_down_svg(table['outline_xy'], boxes, scene['supports'], labels)


def scene_row(arm, outline_index, seed):
    return next(r for r in scene_rows if (r['arm'], r['table'], r['seed']) == (arm, outline_index, seed))


def sketches():
    cards = []
    for scene in sorted(llm_scenes, key=lambda s: (s['outline_index'], s['seed'])):
        o, seed = scene['outline_index'], scene['seed']
        extent = test_tables[o]['extent_xy']
        stats = []
        for arm in ('knn', 'layoutgpt', 'knn + refine', 'layoutgpt + refine'):
            r = scene_row(arm, o, seed)
            stats.append(f'<tr><th>{arm}</th><td>{r["objects"]}</td><td>{r["stacked"]}</td>'
                         f'<td>{r["all stayed put"]:.0%}</td></tr>')
        cards.append(f'''<div class="scene">
  <h4>Table {o} ({extent[0]:.2f} m × {extent[1]:.2f} m), seed {seed}</h4>
  <div class="pair">
    <figure>{knn_sketch(o, seed)}<figcaption>KNN copy</figcaption></figure>
    <figure>{llm_sketch(scene)}<figcaption>LayoutGPT, {len(scene["boxes"])} lines, {scene["seconds"]:.0f} s on CPU</figcaption></figure>
  </div>
  <table class="mini"><thead><tr><th></th><th>Objects</th><th>Stacked</th><th>Stayed put</th></tr></thead>
  <tbody>{"".join(stats)}</tbody></table>
</div>''')
    return '\n'.join(cards)


example_scene = next(s for s in llm_scenes if (s['outline_index'], s['seed']) == (5, 1))
example_reply = html.escape(example_scene['reply'].strip())

page = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Table filling and stacking: baselines</title>
<style>
:root {{ --ink:#1d2330; --muted:#5f6878; --line:#d9dde4; --paper:#fbfaf7;
  --plain:#9aa3b2; --ours:#2f6fb0; --raw:#c2553a; --refined:#2e8b6a; --stack:#e08a1e; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--paper); color:var(--ink);
  font:16px/1.55 "Iowan Old Style","Palatino Linotype",Georgia,serif; }}
main {{ max-width:1040px; margin:0 auto; padding:48px 28px 80px; }}
h1 {{ font-size:2.1rem; line-height:1.2; margin:0 0 6px; }}
h2 {{ font-size:1.35rem; margin:52px 0 12px; padding-top:12px; border-top:2px solid var(--ink); }}
h3 {{ font-size:1.05rem; margin:0 0 4px; }}
h4 {{ margin:0 0 8px; font-size:.95rem; }}
.sub {{ color:var(--muted); margin:0 0 28px; }}
p, li {{ max-width:72ch; }}
code, pre, .results, .mini, .bar-row, .tag {{ font-family:"SF Mono",Menlo,Consolas,monospace; }}
code {{ font-size:.85em; background:#eef0f3; padding:1px 4px; border-radius:3px; }}
.methods {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:14px; }}
.method {{ background:#fff; border:1px solid var(--line); border-left:5px solid var(--plain); padding:14px 16px; border-radius:4px; }}
.method.ours {{ border-left-color:var(--ours); }} .method.raw {{ border-left-color:var(--raw); }}
.method.refined {{ border-left-color:var(--refined); }}
.method p {{ margin:6px 0 0; font-size:.93rem; }}
.tag {{ font-size:.7rem; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); }}
.results {{ width:100%; border-collapse:collapse; font-size:.82rem; background:#fff; }}
.results th, .results td {{ padding:7px 9px; border-bottom:1px solid var(--line); text-align:right; }}
.results thead th {{ font-weight:600; vertical-align:bottom; border-bottom:2px solid var(--ink); }}
.results tbody th, .results thead th:first-child {{ text-align:left; white-space:nowrap; }}
.results tr.group td {{ text-align:left; color:var(--muted); font-style:italic; background:#f3f4f6; font-size:.78rem; }}
.results tr.best {{ background:#e9f5ef; }} .results tr.best th {{ font-weight:700; }}
.na {{ color:#aab; }}
.charts {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr)); gap:22px; margin-top:22px; }}
.chart {{ margin:0; }} .chart figcaption {{ font-weight:600; margin-bottom:6px; }}
.bar-row {{ display:grid; grid-template-columns:165px 1fr 48px; align-items:center; gap:8px; font-size:.75rem; margin:3px 0; }}
.bar-track {{ background:#eceef1; height:14px; border-radius:2px; overflow:hidden; }}
.bar {{ display:block; height:100%; }}
.bar.plain {{ background:var(--plain); }} .bar.ours {{ background:var(--ours); }}
.bar.raw {{ background:var(--raw); }} .bar.refined {{ background:var(--refined); }}
.bar-value {{ text-align:right; }}
.legend {{ font-size:.8rem; color:var(--muted); margin-top:10px; }}
.legend span {{ display:inline-block; width:11px; height:11px; margin:0 4px 0 12px; vertical-align:-1px; }}
.scenes {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(470px,1fr)); gap:18px; }}
.scene {{ background:#fff; border:1px solid var(--line); border-radius:4px; padding:14px; }}
.pair {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
.pair figure {{ margin:0; }} .pair figcaption {{ font-size:.75rem; color:var(--muted); text-align:center; }}
svg {{ width:100%; height:150px; background:#f6f7f9; border-radius:3px; }}
svg .outline {{ fill:#fff; stroke:#7c8594; stroke-width:.006; }}
svg .on-table {{ fill:rgba(47,111,176,.35); stroke:var(--ours); stroke-width:.004; }}
svg .stacked {{ fill:rgba(224,138,30,.55); stroke:var(--stack); stroke-width:.004; }}
.mini {{ width:100%; border-collapse:collapse; font-size:.72rem; margin-top:8px; }}
.mini th, .mini td {{ padding:2px 6px; text-align:right; border-bottom:1px solid #eef0f3; }}
.mini tbody th {{ text-align:left; font-weight:400; }}
pre {{ background:#1d2330; color:#e6e8ec; padding:14px 16px; border-radius:4px; font-size:.75rem; overflow-x:auto; line-height:1.5; }}
.three-d figure {{ margin:0 0 22px; }} .three-d img {{ width:100%; border:1px solid var(--line); border-radius:4px; background:#fff; }}
.three-d figcaption {{ font-size:.8rem; color:var(--muted); text-align:center; }}
.note {{ background:#fff7e8; border:1px solid #f0d8a8; padding:12px 16px; border-radius:4px; font-size:.92rem; }}
</style></head>
<body><main>

<h1>Filling and stacking a table: baselines</h1>
<p class="sub">kevin_experiments/stack_up · 3 held-out TO-Scene tables (4, 5, 7) × 2 seeds per method · physics check in MuJoCo · 2026-12-04</p>

<p>The task: given only a table outline, place objects on it and stack objects on each other so that the
scene looks like a real tabletop and stays put under physics. Our model fills an empty table. The baselines
are a retrieval method (KNN) and an LLM method (LayoutGPT). We score each baseline twice: <b>as it is</b>, and
<b>refined</b>, meaning its layout is used as the starting point for our model.</p>

<h2>1 · The methods</h2>
<div class="methods">
  <div class="method"><span class="tag">empty table</span><h3>Random</h3>
    <p>Picks a random class and a random pose on any free flat top. It keeps the pose only if the box passes
    the same overhang and overlap limits as every other method. This is the floor.</p></div>
  <div class="method ours"><span class="tag">empty table · ours</span><h3>Flow</h3>
    <p>The v5 table model. A transformer reads the objects placed so far and picks the next class (197 classes
    or Stop). Flow matching then places it: 50 Euler steps over x, y and the yaw (as cos 2θ, sin 2θ). The size
    comes from a bank of real sizes. Each flat top of a placed object becomes a new small "table", so the
    same model also stacks.</p></div>
  <div class="method ours"><span class="tag">empty table · ours</span><h3>Flow + nudge 2</h3>
    <p>Flow with a nudge: during the Euler steps, the gradient of an overhang + overlap cost (weight 2)
    pushes the pose to a free spot. A pose is accepted with less than 1 cm overhang and 5 mm overlap. It runs
    until 100 objects or until the model stops.</p></div>
  <div class="method raw"><span class="tag">start layout as it is</span><h3>KNN copy</h3>
    <p>The <code>nearest_training_table</code> baseline from object_ar v5. Find the 5 TO-Scene training
    tables closest in outline size, pick one by the seed, and stretch its objects in x and y to fit the
    new table. It copies real layouts, so its class mix is realistic. TO-Scene tables have no stacks.</p></div>
  <div class="method raw"><span class="tag">start layout as it is</span><h3>LayoutGPT</h3>
    <p>The LLM baseline from <a href="https://arxiv.org/abs/2305.15393">Feng et al., NeurIPS 2023</a>
    (<a href="https://github.com/UCSB-AI/LayoutGPT">code</a>), adapted to tables. The prompt shows the 8 nearest
    TO-Scene tables and 2 nearest MesaTask tables with stacks as earlier chat turns, one CSS-like line per
    object. The LLM then writes lines for the test table. <code>on:</code> names the line of the support,
    and z comes from that support's top. Model: Qwen2.5-3B-Instruct on Kaggle CPU, temperature 0.7.</p></div>
  <div class="method refined"><span class="tag">start layout, then ours</span><h3>KNN + refine / LayoutGPT + refine</h3>
    <p>The baseline layout goes into our model as start boxes. A start box is dropped if it fails the
    overhang or overlap limits, or if its support was dropped or has no flat top. Flow + nudge 2 then
    keeps filling and stacking from there, up to 100 objects.</p></div>
</div>

<h2>2 · Results</h2>
<p>Means over 6 scenes per method. <b>Start boxes passing checks</b> is the share of the baseline's boxes
that pass the limits. <b>Stayed put</b>: after a MuJoCo drop test, the share of objects that moved less than
2 cm. <b>Highest level</b>: 1 = on an object, 2 = on an object on an object. <b>Top class share</b>: the share
of the most common class; lower means more variety.</p>
{results_table()}

<div class="charts">
{bar_chart('objects', 'Objects per table', 'count')}
{bar_chart('stacked', 'Stacked objects per table', 'count')}
{bar_chart('distinct classes', 'Distinct classes per table', 'count')}
{bar_chart('all stayed put', 'Objects that stayed put in MuJoCo', 'share')}
</div>
<p class="legend"><span style="background:var(--plain)"></span>random
<span style="background:var(--ours)"></span>ours, empty table
<span style="background:var(--raw)"></span>baseline as it is
<span style="background:var(--refined)"></span>baseline + our refine</p>

<h2>3 · What the numbers say</h2>
<ul>
  <li><b>Raw LayoutGPT fails the physics check.</b> Only 64% of its boxes pass the limits. In MuJoCo, 31%
  of its objects move, and 5 of 6 stacked objects fall. This is the known weak spot of LLM layouts:
  the numbers read well but the boxes collide or float. It is also the only method where the physics check
  separates the methods. Every method that places with the limits stays put about 100% of the time.</li>
  <li><b>Raw baselines are sparse.</b> KNN copies about 7 objects and LayoutGPT writes about 6, with no
  stacks from KNN and less than one from LayoutGPT.</li>
  <li><b>LayoutGPT + refine is the best row</b>: 54 objects, 24.5 stacked, 21.5 classes, all staying put.
  This is more than our model from an empty table (47 / 17 / 19). The LLM's few kept boxes seem to give the
  model good flat tops to build on.</li>
  <li><b>KNN + refine is worse than starting empty</b> (37.5 objects vs 47). The stretched copies seem to
  take up space badly; on table 4 (0.48 m × 0.45 m) it adds almost nothing.</li>
</ul>
<p class="note"><b>Limits.</b> 6 scenes per row, so the gaps are noisy. "More objects" is not the same as
"more realistic": these numbers do not measure how real a table looks. The LLM is a small 3B model run on CPU
(5–15 minutes per reply). A stronger LLM (DeepSeek, GPT-4) is the fairer LayoutGPT and is not run yet.</p>

<h2>4 · Side by side in 3D</h2>
<p>Seed 1 on each test table, with MesaTask meshes of the same class and closest size. All three methods place
one object per step. Our model shows its flow: each object starts as noise and moves to its spot over the
50 denoising steps (shown at steps 0, 25 and 50). KNN and LayoutGPT drop their boxes in one by one, in the
order they were copied or written. The dark strip is the LayoutGPT reply, with the line being placed highlighted;
grey lines were skipped by the parser. The baselines are shown as they are, before any checks, so boxes
that overlap or float in the LLM layout stay that way.</p>
<div class="three-d">
  <figure><a href="baselines_3d_table_4.gif"><img src="baselines_3d_table_4.gif" alt="Table 4: ours, KNN and LayoutGPT"></a><figcaption>table 4 (0.48 m × 0.45 m)</figcaption></figure>
  <figure><a href="baselines_3d_table_5.gif"><img src="baselines_3d_table_5.gif" alt="Table 5: ours, KNN and LayoutGPT"></a><figcaption>table 5 (1.28 m × 0.68 m)</figcaption></figure>
  <figure><a href="baselines_3d_table_7.gif"><img src="baselines_3d_table_7.gif" alt="Table 7: ours, KNN and LayoutGPT"></a><figcaption>table 7 (1.55 m × 0.82 m)</figcaption></figure>
</div>

<h2>5 · Start layouts, top-down</h2>
<p>The two baselines' start layouts on each test table. <span style="color:var(--ours)">Blue</span> boxes
rest on the table, <span style="color:var(--stack)">orange</span> boxes rest on another object. Hover over a box
to see its class. The small table gives each scene's numbers for all four baseline methods.</p>
<div class="scenes">
{sketches()}
</div>

<h3 style="margin-top:28px">An example LayoutGPT reply (table 5, seed 1)</h3>
<pre>{example_reply}</pre>

</main></body></html>
'''
(RESULTS / 'baselines_report.html').write_text(page)
print('wrote', RESULTS / 'baselines_report.html')
