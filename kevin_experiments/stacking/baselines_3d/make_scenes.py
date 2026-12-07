"""Build the scenes the 3D baseline GIFs show, one per test table (seed 1):
- ours: flow + nudge 2 from an empty table, with every denoising step of
  each placed object, so the GIF can show the flow;
- knn: the stretched nearest training table, as knn_copy in rule_stacker.ipynb;
- layoutgpt: the Qwen boxes, with the reply line each box came from.

Run from the repo root with .venv: python kevin_experiments/stacking/baselines_3d/make_scenes.py
Writes baselines_3d/scenes.pkl and mesh_targets.json (the class and size of
every object, for the Kaggle kernel that picks a MesaTask mesh for each).
"""

import json, os, pickle, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.chdir(REPO)
from layoutgpt_baseline import parse_layout

notebook = json.loads((HERE.parent / 'rule_stacker.ipynb').read_text())
code_cells = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
g = {}
for source in code_cells[:5]:  # setup, model, surfaces, placement, build_scene
    exec(source, g)

# Same flow as the notebook, but it also keeps every step, so the path of the
# chosen candidate can be drawn.
flow_source = next(
    c[c.index('def flow_with_nudge') : c.index('def random_placements')]
    for c in code_cells
    if 'def flow_with_nudge' in c
)
loop_line = '    for step in range(EULER_STEPS):\n'
step_line = '        placements = placements + velocity / EULER_STEPS\n'
assert flow_source.count(loop_line) == 1 and flow_source.count(step_line) == 1
flow_source = flow_source.replace(
    loop_line,
    '    flow_steps.clear()\n'
    '    flow_steps.append(placement_to_box(placements, box_sizes, classes))\n'
    + loop_line,
).replace(
    step_line,
    step_line
    + '        flow_steps.append(placement_to_box(placements.detach(), box_sizes, classes))\n',
)
g['flow_steps'] = []
exec(flow_source, g)

place_object, flow_paths = g['place_object'], []


def place_and_record(boxes, supports, surface, class_counts, arm, generator):
    new_box = place_object(boxes, supports, surface, class_counts, arm, generator)
    if new_box is not None:
        steps = g['torch'].stack(g['flow_steps'])
        ends = g['to_table_frame'](steps[-1], surface)
        chosen = (ends - new_box).abs().sum(1).argmin()
        assert (ends[chosen] - new_box).abs().max() < 1e-4
        flow_paths.append(g['to_table_frame'](steps[:, chosen], surface))
    return new_box


g['place_object'] = place_and_record

SEED, KNN_COPY_FROM, TABLES = 1, 5, (4, 5, 7)
TARGET_OBJECTS = 15 if g['QUICK'] else 100  # as rule_stacker.ipynb
torch, CLASS_NAMES = g['torch'], g['CLASS_NAMES']
exemplars = json.loads(Path('.kaggle-outputs/knn_exemplars/knn_exemplars.json').read_text())
test_tables = {t['outline_index']: t for t in exemplars['test_tables']}
llm_scenes = {
    (s['outline_index'], s['seed']): s
    for s in json.loads(Path('.kaggle-outputs/layoutgpt_qwen/layoutgpt_scenes.json').read_text())
}

scenes = {}
for outline_index in TABLES:
    outline = g['held_out_table_outlines'][outline_index]
    flow_paths.clear()
    ours = g['build_scene'](outline, g['arm_settings'](nudge=2.0), TARGET_OBJECTS, SEED)
    assert len(flow_paths) == len(ours['boxes'])
    print(outline_index, 'ours:', len(ours['boxes']), 'objects,', int((ours['supports'] >= 0).sum()), 'stacked', flush=True)

    # knn_copy from rule_stacker.ipynb
    test_table = test_tables[outline_index]
    copy_index = int(torch.randint(KNN_COPY_FROM, (1,), generator=torch.Generator().manual_seed(SEED)))
    copied = test_table['nearest_tables'][copy_index]
    stretch = torch.tensor(test_table['extent_xy']) / torch.tensor(copied['extent_xy'])
    knn_boxes = torch.tensor([[*b[:6], CLASS_NAMES.index(c), b[6]] for b, c in zip(copied['boxes'], copied['classes'])])
    knn_boxes[:, :2] *= stretch

    llm = llm_scenes[(outline_index, SEED)]
    reply_lines = [line for line in llm['reply'].strip().splitlines() if line.strip()]
    boxes, supports, skipped = parse_layout(
        llm['reply'], torch.tensor(test_table['outline_xy']).amin(0).tolist(), CLASS_NAMES
    )
    assert torch.allclose(torch.tensor(boxes), torch.tensor(llm['boxes']), atol=1e-5)
    kept_lines = [i for i, line in enumerate(reply_lines) if '{' in line and line not in skipped]
    assert len(kept_lines) == len(boxes)

    scenes[outline_index] = {
        'outline': outline.numpy(),
        'ours': {
            'paths': torch.stack(flow_paths).numpy(),  # objects x 51 steps x 8
            'boxes': ours['boxes'].numpy(),
            'supports': ours['supports'].numpy(),
        },
        'knn': {
            'boxes': knn_boxes.numpy(),
            'supports': [-1] * len(knn_boxes),
            'copied_table': copied['table_id'],
            'stretch': stretch.tolist(),
        },
        'layoutgpt': {
            'boxes': torch.tensor(llm['boxes']).view(-1, 8).numpy(),
            'supports': llm['supports'],
            'reply_lines': reply_lines,
            'line_of_box': kept_lines,
            'seconds': llm['seconds'],
        },
    }

pickle.dump({'class_names': CLASS_NAMES, 'scenes': scenes}, open(HERE / 'scenes.pkl', 'wb'))
mesh_targets = [
    [f'{outline_index}/{method}', i, CLASS_NAMES[int(b[6])], *[round(float(s), 4) for s in b[3:6]]]
    for outline_index, scene in scenes.items()
    for method in ('ours', 'knn', 'layoutgpt')
    for i, b in enumerate(scene[method]['boxes'])
]
(HERE / 'mesh_targets.json').write_text(json.dumps(mesh_targets))
print(len(mesh_targets), 'objects to find meshes for')
