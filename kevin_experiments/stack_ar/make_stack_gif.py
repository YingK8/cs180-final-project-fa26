"""GIF: objects of real TO-Scene tables leave the table one by one and build a pile, in the model's order.

Runs the notebook's definition cells (piles, model, stacking), loads results/stack_ema.pt, and
regenerates the 40,000 training piles to recover the pose statistics when results/stack_stats.pt
is missing. Inference only, on CPU.

Usage (from the repo root):  .venv/bin/python kevin_experiments/stack_ar/make_stack_gif.py
Writes results/stack_build.gif
"""
import json

NB = 'kevin_experiments/stack_ar/stack_ar.ipynb'
cells = [''.join(c['source']) for c in json.load(open(NB))['cells'] if c['cell_type'] == 'code']
DEVICE = "'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'"
assert cells[0].count(DEVICE) == 1
cells[0] = cells[0].replace(DEVICE, "'cpu'")
# The weights were trained with statistics of the Kaggle run's 40,000 piles: rebuild them exactly.
assert cells[2].count('2000 if not ON_KAGGLE else 40_000') == 1
cells[2] = cells[2].replace('2000 if not ON_KAGGLE else 40_000', '40_000').split('fig = plt.figure')[0]
for cell in cells[:6]:  # setup, piles, drawing, model, training (loads the weights), stacking
    exec(cell)

from PIL import Image

TABLES, MOVE_FRAMES, HOLD = 3, 10, 6
LIFT = 0.15  # arc height of a moving object, metres


# Pairs each pile row with the table object it came from (same size and class).
def table_origin(pile, table_rows):
    unused, origin = list(range(len(table_rows))), []
    for row in pile:
        match = next(i for i in unused if np.allclose(table_rows[i, 3:7], row[3:7]))
        unused.remove(match)
        origin.append(table_rows[match])
    return np.array(origin)


# One scene per frame: which objects have moved, and the moving one's progress from 0 to 1.
def scene_frames(count):
    frames = [(0, 0.0)] * HOLD
    for moved in range(count):
        frames += [(moved, step / MOVE_FRAMES) for step in range(1, MOVE_FRAMES + 1)]
        frames += [(moved + 1, 0.0)] * 2
    return frames


# Draws the table, the objects still on it, the pile so far and the object in flight.
def draw_scene(ax, outline, origin, pile, offset, moved, progress, title):
    ax.add_collection3d(Poly3DCollection([np.c_[outline[:, :2], np.zeros(len(outline))]], facecolor=(0.85, 0.85, 0.85, 0.35), edgecolor='k', lw=0.6))  # see-through: matplotlib can't sort it
    for index, (start, end) in enumerate(zip(origin, pile)):
        target = end.copy()
        target[0] += offset
        if index < moved:
            row = target
        elif index == moved and progress > 0:
            row = start + (target - start) * progress
            row[2] += LIFT * math.sin(math.pi * progress)
            row[7] = end[7] if progress > 0.5 else start[7]
        else:
            row = start
        draw_box(ax, row, PALETTE[int(row[6]) % len(PALETTE)])
    low = min(outline[:, 0].min(), offset - 0.4)
    high = max(outline[:, 0].max(), offset + 0.4)
    side = max(np.abs(outline[:, 1]).max(), 0.4)
    top = max(0.4, float((pile[:, 2] + pile[:, 5] / 2).max()) + 0.05)
    ax.set(xlim=(low, high), ylim=(-side, side), zlim=(0, top))
    ax.set_box_aspect((high - low, 2 * side, top), zoom=1.2)
    ax.view_init(elev=28, azim=-70)
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()


tables = [s for s in val_scenes.tolist() if 6 <= cache['n'][s] <= 12][:TABLES]
object_sets = [np.c_[cache['obj'][s, : cache['n'][s]].numpy(), np.zeros(int(cache['n'][s]))].astype(np.float32) for s in tables]
piles_built, fallbacks = stack_objects(model, object_sets, seed=0)
scenes = []
for scene, rows, pile, fell_back in zip(tables, object_sets, piles_built, fallbacks):
    outline = cache['table'][scene].numpy()
    title = f'{len(pile)} objects -> pile, fill {fill_rate(pile):.0%}' + (f' ({fell_back} by fallback)' if fell_back else '')
    scenes.append((outline, table_origin(pile, rows), pile, float(outline[:, 0].max()) + 0.55, title))
    print(title)

length = max(len(scene_frames(len(p))) for _, _, p, _, _ in scenes) + 15
fig = plt.figure(figsize=(6.5 * len(scenes), 4.6))
axes = [fig.add_subplot(1, len(scenes), i + 1, projection='3d') for i in range(len(scenes))]
images = []
for index in range(length):
    for ax, (outline, origin, pile, offset, title) in zip(axes, scenes):
        frames = scene_frames(len(pile))
        moved, progress = frames[min(index, len(frames) - 1)] if index < len(frames) else (len(pile), 0.0)
        ax.clear()
        draw_scene(ax, outline, origin, pile, offset, moved, progress, title)
    fig.suptitle('Stacking the objects of real TO-Scene tables: the model picks each next object and where it goes', fontsize=11)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9, wspace=0)
    fig.canvas.draw()
    images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
plt.close(fig)
images[0].save(OUTPUT_DIR / 'stack_build.gif', save_all=True, append_images=images[1:], duration=80, loop=0)
print('wrote', OUTPUT_DIR / 'stack_build.gif', f'({length} frames)')
