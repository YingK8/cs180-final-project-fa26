"""Make the "before" scene on the same table as the "after" scene.

After: the MesaTask scene from stack_model.ipynb, fine-tuned with
the geometry losses (Kaggle kernel stack-table-geometry), with the most
stacked objects.
Before: rule_stacker.ipynb's build_scene on the same outline, with the settings
of its GIFs (the nudge arm that placed the most objects, 120 objects, seed 1).

    python kevin_experiments/stacking/render_3d/before_scene.py

Run from the top folder of the repo. Writes scenes.json next to this file:
both scenes, for render_before_after.py.
"""

import json
from pathlib import Path

import torch

HERE = Path(__file__).parent
NOTEBOOK_PATH = HERE.parent / 'rule_stacker.ipynb'
METRICS_PATH = HERE.parent / 'results/rule_stacker_metrics.json'
AFTER_SCENES_PATH = Path(
    '.kaggle-outputs/stack-table-geometry/stacktable/generated_scenes.json'
)
GIF_OBJECTS, GIF_SEED = 120, 1  # as in rule_stacker.ipynb's GIF cell


def stacked_count(scene):
    return sum(support >= 0 for support in scene['supports'])


def run_rule_stacker_cells():
    """rule_stacker.ipynb's code cells, without the baselines cell (it starts
    long runs). Returns the notebook's variables."""
    notebook = json.loads(NOTEBOOK_PATH.read_text())
    variables = {}
    for cell in notebook['cells']:
        source = ''.join(cell['source'])
        is_baselines_cell = 'compare_one_baseline' in source
        if cell['cell_type'] == 'code' and not is_baselines_cell:
            exec(compile(source, str(NOTEBOOK_PATH), 'exec'), variables)
    return variables


def main():
    mesatask_scenes = [
        scene
        for scene in json.loads(AFTER_SCENES_PATH.read_text())
        if scene['source'] == 'MesaTask'
    ]
    after = max(mesatask_scenes, key=stacked_count)

    metrics = json.loads(METRICS_PATH.read_text())
    nudge_arms = [
        name
        for name in metrics
        if name.startswith('flow, nudge') and name.count(',') == 1
    ]
    gif_arm = max(nudge_arms, key=lambda name: metrics[name]['objects'])

    rule_stacker = run_rule_stacker_cells()
    outline_xy = torch.tensor(after['outline_xy'])
    scene = rule_stacker['build_scene'](
        outline_xy, rule_stacker['ARMS'][gif_arm], GIF_OBJECTS, seed=GIF_SEED
    )
    class_names = rule_stacker['CLASS_NAMES']
    before = {
        'source': 'MesaTask',
        'index': after['index'],
        'table_type': after['table_type'],
        'outline_xy': after['outline_xy'],
        'classes': [class_names[int(c)] for c in scene['boxes'][:, 6]],
        'boxes': scene['boxes'].tolist(),
        'supports': scene['supports'].tolist(),
        'method': f'rule_stacker.ipynb build_scene, {gif_arm}, seed {GIF_SEED}',
    }
    after['method'] = 'stack_model.ipynb, fine-tuned with geometry losses'
    (HERE / 'scenes.json').write_text(
        json.dumps({'before': before, 'after': after})
    )
    for name, chosen in (('before', before), ('after', after)):
        print(
            f'{name}: MesaTask table {chosen["index"]}, '
            f'{len(chosen["boxes"])} objects, '
            f'{stacked_count(chosen)} stacked'
        )


if __name__ == '__main__':
    main()
