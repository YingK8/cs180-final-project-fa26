"""GIF demos of a trained v2 model (run E or G, both scene-graph capable). Inference only, on CPU.

Runs the notebook's own definition cells, loads results/v2<RUN>_ema.pt, and records every object's
flow from noise to its pose. Needs that file and objects_full_cache.pt from the Kaggle runs
in kevin_experiments/object_ar/results/.

Usage (from the repo root):  .venv/bin/python kevin_experiments/object_ar/make_v2_gifs.py [E|G]
Writes results/v2<RUN>_gifs/{build,graph,continue,custom,deconstruct}.gif, scene_lists.txt and comparison.png
"""
import json, sys, textwrap
from collections import Counter, defaultdict

NB = 'kevin_experiments/object_ar/object_ar_v2.ipynb'
cells = [''.join(c['source']) for c in json.load(open(NB))['cells'] if c['cell_type'] == 'code']
DEVICE = "'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'"
assert cells[0].count(DEVICE) == 1
cells[0] = cells[0].replace(DEVICE, "'cpu'")
for cell in cells[:7]:  # setup, data, metrics, cleaning, model, training, sampling
    exec(cell)
exec(cells[7].split('\ncheck_overlap_and_table_edge_geometry()\n')[0])  # drawing, without the ladder

from PIL import Image

RUN = sys.argv[1] if len(sys.argv) > 1 else 'G'
GIF_DIR = OUTPUT_DIR / f'v2{RUN}_gifs'
GIF_DIR.mkdir(exist_ok=True)
config = RUNS[RUN]
FIXED_SIZE = config.get('fixed_size', False)
select_tabletop_dataset(config['yaw'])
options = {k: v for k, v in config.items() if k not in ('yaw', 'ctx_noise', 'fixed_size', 'local')}
model = ObjectARv2(POSE_SIZE, class_prior, flow_size=len(flowed_dims()), **options)
model.load_state_dict(torch.load(OUTPUT_DIR / f'v2{RUN}_ema.pt', map_location=device))
model.eval()
in_training = is_train_scene[dataset['bank_scene']]

# Recording: the sampler calls these two globals, so wrapping them captures each placed object's path.
last_path, last_sizes, placements = [], [], defaultdict(list)
plain_place_object_on_table, plain_resting_pose = place_object_on_table, resting_pose


# Remembers the sizes the sampler drew, so recorded flow steps can be turned back into boxes.
def resting_pose(flowed, given):
    last_sizes[:] = [given]
    return plain_resting_pose(flowed, given)


# Same Euler integration as the notebook, but keeps every intermediate pose.
def euler_sample(x_start, t_start, step_size, velocity):
    x, path = x_start.clone(), [x_start.clone()]
    for step in range(math.ceil((1.0 - t_start) / step_size - 1e-9)):
        t = t_start + step * step_size
        x = x + min(step_size, 1.0 - t) * velocity(x, torch.as_tensor(t, device=x_start.device))
        path.append(x)
    last_path[:] = path

    return x


# Logs each placed box with its flow path; objects given up front have no path.
def place_object_on_table(state, scene, box):
    path = None
    if last_path:
        sizes, classes = last_sizes[0], box[6].long().expand(len(last_path[-1]))
        ends = decode_object_pose(plain_resting_pose(last_path[-1], sizes), classes)
        match = ((ends - box).abs().amax(1) < 1e-5).nonzero()
        if len(match):
            row = match[0, 0]
            steps = torch.stack([plain_resting_pose(pose[row], sizes[row]) for pose in last_path])
            path = decode_object_pose(steps, box[6].long().expand(len(steps)))
    placements[scene].append((box.cpu(), None if path is None else path.cpu()))
    plain_place_object_on_table(state, scene, box)


# Generates tables and returns, per table, the logged (box, path) placements in order.
def generate_logged(outlines, **options):
    last_path.clear()
    placements.clear()
    generate_tabletops(model, outlines, **options)

    return [placements[scene] for scene in range(len(outlines))]


# Turns placements into frames of (placed boxes, moving box): each new object flows in, then holds.
def flow_frames(log, flow=10, hold=4):
    placed = [box for box, path in log if path is None]
    frames = [(list(placed), None)] * hold

    for box, path in log:
        if path is None:
            continue
        for step in torch.linspace(0, len(path) - 1, flow).round().long():
            frames.append((list(placed), path[step]))
        placed.append(box)
        frames += [(list(placed), None)] * hold

    return frames


# Draws a table with its objects and retrieved shapes, framed on the table outline.
def draw_scene(ax, outline, placed, title):
    boxes = torch.stack(list(placed)) if len(placed) else torch.zeros(0, 8)
    draw_tabletop(ax, outline, boxes, random.Random(0), in_training, title)  # same seed: shapes don't flicker
    reach = outline[:, :2].abs().amax(0) + 0.08
    ax.set_xlim(-reach[0], reach[0])
    ax.set_ylim(-reach[1], reach[1])


# Draws one frame: table, placed objects with shapes, and the moving object as a dashed box.
def draw_frame(ax, outline, placed, moving, title):
    draw_scene(ax, outline, placed, title)
    if moving is not None:
        corners = object_footprint_corners(moving[None])[0].numpy()
        color = PALETTE[int(moving[6]) % len(PALETTE)]
        ax.add_patch(PolygonPatch(corners, fc='none', ec=color, lw=1.8, ls='--'))
        ax.text(*moving[:2].tolist(), CLASS_NAMES[int(moving[6])].replace('_', ' '), fontsize=6,
                ha='center', va='center', color=color)
    listed = '   '.join(f'{i + 1} {object_name(box)}' for i, box in enumerate(placed))
    listed += f'   next: {object_name(moving)}' if moving is not None else ''
    ax.text(0.5, -0.03, textwrap.fill(listed, 58), transform=ax.transAxes, ha='center', va='top', fontsize=7)


# Readable class name of one object box.
def object_name(box):
    return CLASS_NAMES[int(box[6])].replace('_', ' ')


# Saves side-by-side panels as one GIF; shorter panels hold their last frame.
def save_gif(panels, name, suptitle, end_hold=15, ms=90):
    length = max(len(frames) for _, frames, _ in panels) + end_hold
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4), squeeze=False)
    images = []

    for index in range(length):
        for ax, (outline, frames, title) in zip(axes[0], panels):
            ax.clear()
            draw_frame(ax, outline, *frames[min(index, len(frames) - 1)], title)
        fig.suptitle(suptitle, fontsize=11)
        fig.tight_layout()
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))

    plt.close(fig)
    images[0].save(GIF_DIR / f'{name}.gif', save_all=True, append_images=images[1:], duration=ms, loop=0)
    print('wrote', GIF_DIR / f'{name}.gif', f'({length} frames)')


# A convex table outline in the format the model reads, from corner or rim points in metres.
def table_outline(xy):
    return downsample_relax_table_outline(torch.cat([xy, torch.zeros(len(xy), 1)], 1))


val = val_ids.tolist()
long_side = (dataset['table'][..., :2].amax(1) - dataset['table'][..., :2].amin(1)).amax(1)
# ponytail: a few big ScanNet outlines are hulls around several desks (objects only on the rim); skip them here
busy = [scene for scene in val if 6 <= dataset['n'][scene] <= 14 and long_side[scene] <= 2.0]

# 1. Free generation on four validation tables, object by object.
tables = val[:4]
logs = generate_logged(dataset['table'][tables], seed=0)
save_gif([(dataset['table'][s], flow_frames(log), 'generated') for s, log in zip(tables, logs)],
         'build', 'Each object: class from the model, pose flowed from noise (dashed)')

# 2. Rebuilding two real tables from their scene graphs (classes + relations, no positions).
tables = busy[:2]
graph = scene_graphs_of(dataset['obj'][tables], dataset['n'][tables])
# More candidates and tries than the notebook's 16 x 3: a node that never fits ends the whole scene.
logs = generate_logged(dataset['table'][tables], seed=1, graph=graph, candidates=64, class_tries=10)
panels = []
for scene, log in zip(tables, logs):
    real = list(dataset['obj'][scene, : dataset['n'][scene]])
    panels += [(dataset['table'][scene], [(real, None)], 'real'),
               (dataset['table'][scene], flow_frames(log), 'from its scene graph')]
save_gif(panels, 'graph', 'Scene graph in (classes + left/right/front/behind/near), layout out')

# 3. Continuing real tables: keep half the real objects, the model adds the rest.
tables = busy[2:6]
existing = [dataset['obj'][s, : dataset['n'][s] // 2] for s in tables]
logs = generate_logged(dataset['table'][tables], existing=existing, seed=2)
save_gif([(dataset['table'][s], flow_frames(log), f'{len(e)} real + generated')
          for s, log, e in zip(tables, logs, existing)],
         'continue', 'Starting from half of a real table')

# 4. Tables drawn by hand: rectangle, long bench, round, square (metres).
angles = torch.linspace(0, 2 * math.pi, 65)[:-1]
rectangle = lambda w, d: torch.tensor([[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]])
custom = {
    '1.4 x 0.7 m desk': rectangle(1.4, 0.7),
    '2.0 x 0.5 m bench': rectangle(2.0, 0.5),
    'round, 1.0 m': 0.5 * torch.stack([angles.cos(), angles.sin()], 1),
    '0.8 m square': rectangle(0.8, 0.8),
}
outlines = torch.stack([table_outline(xy) for xy in custom.values()])
logs = generate_logged(outlines, seed=3)
save_gif([(o, flow_frames(log), name) for o, log, name in zip(outlines, logs, custom)],
         'custom', 'Tables the model has never seen')

# 5. Training: a real table taken apart in random order; each cut is one training example.
panels = []
for scene in busy[6:8]:
    objects = dataset['obj'][scene, : dataset['n'][scene]]
    order = list(objects[torch.randperm(len(objects), generator=torch.Generator().manual_seed(scene))])
    frames = []
    for cut in range(len(order), -1, -1):  # full table first, then remove one object at a time
        frames += [(order[:cut], order[cut] if cut < len(order) else None)] * 8
    panels.append((dataset['table'][scene], frames, 'placed; dashed = target'))
save_gif(panels, 'deconstruct', 'Training by taking scenes apart: placed objects in, next object (or STOP) out',
         ms=110)


# 6. Semantic check in text: object names on real tables next to two generated fills of the same tables.
def name_counts(boxes):
    counts = Counter(object_name(box) for box in boxes)
    return ', '.join(f'{name} x{k}' if k > 1 else name for name, k in sorted(counts.items())) or '(empty)'


tables = val[:20]
fills = [generate_tabletops(model, dataset['table'][tables], seed=seed) for seed in (10, 11)]
lines = []
for index, scene in enumerate(tables):
    lines += [f'table {index + 1} ({raw["keys"][scene].split("/")[0]}, {dataset["n"][scene]} real objects)',
              f'  real:        {name_counts(dataset["obj"][scene, : dataset["n"][scene]])}',
              f'  generated 1: {name_counts(fills[0][index])}',
              f'  generated 2: {name_counts(fills[1][index])}', '']
(GIF_DIR / 'scene_lists.txt').write_text('\n'.join(lines))
print('wrote', GIF_DIR / 'scene_lists.txt')


# Lists objects as rows of colour dot + name, matching each object's colour in the scene.
def draw_object_list(ax, x, header, boxes, kept=0, rows=16):
    ax.text(x, 0.98, header, transform=ax.transAxes, fontsize=8.5, weight='bold', va='top')
    for row, box in enumerate(boxes):
        y = 0.98 - (row + 1.4) * 0.92 / rows
        ax.scatter([x + 0.03], [y], s=28, color=[PALETTE[int(box[6]) % len(PALETTE)]], transform=ax.transAxes)
        ax.text(x + 0.07, y, object_name(box) + (' (kept)' if row < kept else ''), transform=ax.transAxes,
                fontsize=8, va='center')


# 7. Five validation tables: real; from the empty table; from the table plus one random real object.
tables = [s for s in val if 4 <= dataset['n'][s] <= 12 and long_side[s] <= 2.0][:5]
rng = torch.Generator().manual_seed(7)
kept = [dataset['obj'][s, torch.randint(int(dataset['n'][s]), (1,), generator=rng)] for s in tables]
from_table = generate_tabletops(model, dataset['table'][tables], seed=20)
from_object = generate_tabletops(model, dataset['table'][tables], existing=kept, seed=20)
fig, axes = plt.subplots(4, 5, figsize=(21, 16), gridspec_kw={'height_ratios': [1, 1, 1, 1.15]})
for column, scene in enumerate(tables):
    outline = dataset['table'][scene]
    draw_scene(axes[0, column], outline, dataset['obj'][scene, : dataset['n'][scene]], 'real')
    draw_scene(axes[1, column], outline, from_table[column], 'table only')
    draw_scene(axes[2, column], outline, from_object[column], f'table + kept {object_name(kept[column][0])}')
    axes[3, column].axis('off')
    draw_object_list(axes[3, column], 0.0, 'table only', from_table[column])
    draw_object_list(axes[3, column], 0.5, 'table + 1 object', from_object[column], kept=1)
for row, label in enumerate(['real (validation)', 'generated:\ntable only', 'generated:\ntable + 1 object']):
    axes[row, 0].text(-0.08, 0.5, label, transform=axes[row, 0].transAxes, rotation=90, ha='center',
                      va='center', fontsize=11)
fig.tight_layout()
fig.savefig(GIF_DIR / 'comparison.png', dpi=110, facecolor='white')
plt.close(fig)
print('wrote', GIF_DIR / 'comparison.png')
