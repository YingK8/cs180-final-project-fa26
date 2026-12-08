"""One GIF of a scene through both phases -> renders/<tag>_combined__<prompt id>.gif

  1. phase 1: the model places the objects one by one (library models stretched into the generated boxes)
  2. phase 2 swaps each of them, one at a time, for the model it chose itself, at the pose it starts from
  3. phase 2: the MuJoCo settle

Uses the drawing code of kevin_experiments/stacking/render_3d/render_scenes.py. data/stackgen/scans must hold the
pool of this tag (the last `transfer_two_phase.py local <folder> <tag>` run).

Run from the repo root: MUJOCO_GL=glfw .venv/bin/python final_deliverables/baselines/combined_gif.py <tag> <prompt id> [boxes]

With `boxes`, step 1 draws the generated bounding boxes themselves, appearing one by one, and step 2 swaps each box
for phase 2's model -> renders/<tag>_boxes_combined__<prompt id>.gif. This mode needs no mesh library and no flow
steps in the phase-1 scene, so transfer_kernel/transfer_two_phase.py can run it on Kaggle.
"""
import colorsys
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SWAP_FRAMES = 3   # frames each replaced model is held before the next one
BOX_FRAMES = 2    # frames each new bounding box is held before the next one

if __name__ == '__main__':
    tag, prompt_id = sys.argv[1:3]
    boxes_first = sys.argv[3:4] == ['boxes']
    phase1 = json.loads((HERE / f'scenes/{tag}_phase1/{prompt_id}.json').read_text())
    phase2 = json.loads((HERE / f'scenes/{tag}_two_phase/{prompt_id}.json').read_text())
    count = len(phase1['boxes'])

    library_dir = REPO / '.kaggle-outputs/mesatask-mesh-library'
    sys.argv[1:3] = [str(library_dir), str(HERE / 'renders')]       # render_scenes.py reads its folders from argv
    source = (REPO / 'kevin_experiments/stacking/render_3d/render_scenes.py').read_text()
    draw = {'__name__': 'render_scenes'}
    exec(source[:source.rindex('\nmain()')], draw)
    spec = importlib.util.spec_from_file_location('transfer_two_phase', HERE / 'transfer_kernel/transfer_two_phase.py')
    transfer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transfer)
    sys.path.insert(0, str(REPO / 'tim_experiments/stack_datagen'))
    from stackgen import sim

    if boxes_first:
        phase1_meshes = [draw['grey_box'](box) for box in phase1['boxes']]
        for k, (mesh,) in enumerate(phase1_meshes):   # one colour per box, spread round the colour wheel
            mesh.visual.face_colors = [*(round(255 * c) for c in colorsys.hsv_to_rgb(k * 0.618 % 1, 0.45, 0.95)), 255]
        in_place = [draw['box_pose'](box) for box in phase1['boxes']]
        build = [(in_place[:k + 1] + [None] * (count - k - 1), f'bounding box {k + 1} of {count}') for k in range(count)
                 for _ in range(BOX_FRAMES)]
    else:
        library, load = json.loads((library_dir / 'library.json').read_text()), draw['model_meshes_loader']()
        phase1_meshes = [draw['placed_meshes'](load(draw['pick_model'](c, box[3:6], library)), box)
                         for c, box in zip(phase1['classes'], phase1['boxes'])]
        build = draw['frame_plan'](dict(boxes=phase1['boxes'], trajectories=phase1['trajectories']))
    chosen = [[transfer.model_mesh(sim, m['asset_id'], m['scale'])] for m in phase2['models']]

    plan = [(matrices + [None] * count, f'phase 1: {text}') for matrices, text in build]
    boxes_in_place = build[-1][0]
    start = [draw['pose_matrix'](path[0]) for path in phase2['poses']]
    for k in range(count):   # object k's box or stretched model goes, the model phase 2 chose appears
        frame = ([None] * (k + 1) + boxes_in_place[k + 1:] + start[:k + 1] + [None] * (count - k - 1),
                 f'phase 2: model {k + 1} of {count} replaced')
        plan += [frame] * SWAP_FRAMES
    settle = draw['frame_plan'](dict(boxes=phase1['boxes'], poses=phase2['poses'], frame_seconds=phase2['frame_seconds']))
    plan += [([None] * count + matrices, f'phase 2: physics, {text}') for matrices, text in settle]

    draw['frame_plan'] = lambda scene: plan
    name = f'{tag}_boxes_combined__{prompt_id}' if boxes_first else f'{tag}_combined__{prompt_id}'
    draw['render_scene'](dict(name=name, title=phase1.get('prompt', prompt_id)[:60], outline_xy=phase1['table_outline'],
                              boxes=phase1['boxes'] * 2, supports=phase1['supports'] * 2, poses=True), phase1_meshes + chosen)
    print('drew', name, len(plan), 'frames', flush=True)
