"""Where the model would put each object, one object at a time, for saved phase-1 scenes.

For object i of a scene, the objects before it are on the table. The flow is run SAMPLES times from noise for
object i's own class, size and support, and the landing points of its centre are drawn as a heatmap. Then the
object is shown where the scene has it. One GIF per scene -> renders/heatmaps/<folder>__<prompt id>.gif

Run from the repo root:
  .venv/bin/python final_deliverables/baselines/placement_heatmap.py <scenes folder> <prompt id> [<prompt id> ...]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Polygon
from PIL import Image
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'tim_experiments/stack_datagen'))
from stackgen import benchmark as M  # noqa: E402

SAMPLES, CELLS, BLUR_M, MARGIN_M = 1000, 80, 0.03, 0.1


@torch.no_grad()
def landing_points(model, g, scene, boxes, i):
    """Centre x, y of SAMPLES flows of object i, given objects 0..i-1."""
    placed, box, support = boxes[:i], boxes[i], scene['supports'][i]
    padding = torch.zeros(1, i, dtype=torch.bool)
    outline = torch.tensor(scene['table_outline'])[None].float()
    table_type = torch.tensor([g['TABLE_TYPES'].index(scene['table_type'])])
    tokens, token_padding, support_tokens = model.encode_scene(outline, table_type, g['box_to_pose'](placed)[None], placed[None, :, 6].long(), padding)
    anchors = g['support_anchors'](placed[None], torch.tensor([support])) if i else torch.zeros(1, 3)
    wide = lambda values: values.expand(SAMPLES, *values.shape[1:])
    classes, sizes = box[6].long().expand(SAMPLES), box[3:6].expand(SAMPLES, 3)
    placements = torch.randn(SAMPLES, 4, generator=torch.Generator().manual_seed(i))
    for step in range(g['EULER_STEPS']):
        t = torch.full((SAMPLES,), step / g['EULER_STEPS'])
        placements = placements + model.placement_velocity(wide(tokens), wide(token_padding), wide(support_tokens[:, support + 1]),
                                                           placements, t, classes, sizes).float() / g['EULER_STEPS']
    return g['placement_to_box'](placements, sizes, classes, wide(anchors))[:, :2].numpy()


def footprint(g, box):
    return g['box_footprint_corners'](box[None])[0].numpy()


def write_gif(path, model, g, scene):
    boxes = torch.tensor(scene['boxes']).float()
    outline = np.array(scene['table_outline'])
    low, high = outline.min(0) - MARGIN_M, outline.max(0) + MARGIN_M
    cells = np.maximum((CELLS * (high - low) / (high - low).max()).round().astype(int), 8)
    blur_cells = BLUR_M / ((high - low) / cells)
    maps = []
    for i in range(len(boxes)):
        counts, _, _ = np.histogram2d(*landing_points(model, g, scene, boxes, i).T, bins=cells, range=list(zip(low, high)))
        heat = gaussian_filter(counts, blur_cells, mode='constant')
        maps.append(heat / heat.max())   # each object's map on its own scale: a stacked object's peak is far sharper
    fig, ax = plt.subplots(figsize=(6, 5), dpi=90)
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 1), 'Blues'), ax=ax, shrink=0.8).set_label("chance the centre lands here (this object's peak = 1)")
    frames = []
    for i, heat in enumerate(maps):
        support = scene['supports'][i]
        under = 'the table' if support < 0 else f"the {scene['classes'][support]}"
        for placed_count in (i, i + 1):
            ax.clear()
            ax.imshow(heat.T, origin='lower', extent=(low[0], high[0], low[1], high[1]), cmap='Blues', vmin=0, vmax=1, zorder=0)
            ax.add_patch(Polygon(outline, fill=False, edgecolor='black', linewidth=1.5))
            for j in range(placed_count):
                ax.add_patch(Polygon(footprint(g, boxes[j]), fill=False, linewidth=2 if j == i else 1, edgecolor='crimson' if j == i else 'dimgray'))
            ax.set_title(f"object {i + 1} of {len(boxes)}: {scene['classes'][i]}, on {under}", fontsize=10)
            ax.set_aspect('equal')
            ax.set_xlabel('m')
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).quantize(colors=128))
    plt.close(fig)
    durations = [900, 600] * len(maps)
    durations[-1] = 2500
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)


if __name__ == '__main__':
    folder, prompt_ids = Path(sys.argv[1]), sys.argv[2:]
    first = json.loads((folder / f'{prompt_ids[0]}.json').read_text())
    M.RUN = (HERE.parents[1] / first['run']).resolve()
    M.NOTEBOOK = M.RUN / 'notebook.ipynb'
    _, model, g = M.load_generator('cpu', source='MesaTask')
    out = HERE / 'renders/heatmaps'
    out.mkdir(exist_ok=True)
    for prompt_id in prompt_ids:
        write_gif(out / f'{folder.name}__{prompt_id}.gif', model, g, json.loads((folder / f'{prompt_id}.json').read_text()))
        print('wrote', prompt_id, flush=True)
