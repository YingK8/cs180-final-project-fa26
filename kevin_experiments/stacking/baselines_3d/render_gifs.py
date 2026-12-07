"""Spinning 3D GIFs of our model next to the KNN and LayoutGPT baselines, one
GIF per test table, with coloured MesaTask meshes.

Each method places one object per step: ours shows the flow (denoising steps
0, 25, 50), KNN and LayoutGPT drop their boxes in one by one. Under the
panels: the LayoutGPT reply, with the line being placed highlighted.

usage (needs pyvista + trimesh): python render_gifs.py [scenes.pkl] [models dir with picks.json]
Writes results/baselines_3d_table_<index>.gif. An object with no MesaTask mesh
of its class is drawn as a plain box.
"""

import hashlib, json, pickle, sys
from pathlib import Path
import numpy as np, trimesh, pyvista as pv
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
scenes_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'scenes.pkl'
mesh_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / '.kaggle-outputs/table_baseline_meshes'
OUTPUT_DIR = REPO / 'kevin_experiments/stacking/results'
PANEL_W, PANEL_H, TITLE_H, REPLY_LINE_H, REPLY_LINES = 460, 360, 66, 17, 12
FLOW_STEPS_SHOWN = (0, 25, 50)  # frames per object
SPIN_FRAMES_PER_TURN, END_SPIN_FRAMES = 150, 72
DROP_M = 0.12
METHODS = (('ours', 'Ours: flow + nudge 2'), ('knn', 'KNN copy'), ('layoutgpt', 'LayoutGPT (Qwen2.5-3B)'))

data = pickle.load(open(scenes_path, 'rb'))
CLASS_NAMES = data['class_names']
picks_path = mesh_dir / 'picks.json'
picks = {}
if picks_path.exists():
    picks = {(p['scene'], p['object']): p for p in json.loads(picks_path.read_text())['picks']}
models = next(mesh_dir.rglob('*.glb')).parent if picks else None
font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 16)
title_font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 17)
mono = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc', 12)
unit_cache = {}


def unit_parts(pick):
    """Model parts scaled to a 1x1x1 box with the long side on x, standing up
    (as mesa_gif.py, which made the MesaTask demo GIFs)."""
    if pick['uid'] not in unit_cache:
        parts = list(trimesh.load(models / f"{pick['uid']}.glb", force='scene', process=False).dump())
        vertices = [g.vertices @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) for g in parts]  # y-up to z-up
        if pick['swapped']:
            vertices = [np.column_stack([v[:, 1], -v[:, 0], v[:, 2]]) for v in vertices]
        low = np.min([v.min(0) for v in vertices], 0)
        high = np.max([v.max(0) for v in vertices], 0)
        unit_cache[pick['uid']] = [(g, (v - (low + high) / 2) / np.maximum(high - low, 1e-9)) for g, v in zip(parts, vertices)]
    return unit_cache[pick['uid']]


def class_colour(name):
    h = hashlib.md5(name.encode()).digest()
    return np.array([0.35 + 0.5 * h[0] / 255, 0.35 + 0.5 * h[1] / 255, 0.35 + 0.5 * h[2] / 255])


def add_object(plotter, pick, class_name):
    """Actors of one object, hidden; returns them."""
    style = dict(ambient=0.35, diffuse=0.75, smooth_shading=False)
    if pick is None:
        actor = plotter.add_mesh(pv.Box((-0.5, 0.5, -0.5, 0.5, -0.5, 0.5)), color=class_colour(class_name), **style)
        actor.visibility = False
        return [actor]
    actors = []
    for g, v in unit_parts(pick):
        mesh = pv.PolyData(v, np.column_stack([np.full(len(g.faces), 3), g.faces]).ravel())
        visual, material = g.visual, getattr(g.visual, 'material', None)
        image = getattr(material, 'baseColorTexture', None) or getattr(material, 'image', None)
        uv = getattr(visual, 'uv', None)
        if image is not None and uv is not None and len(uv) == len(v):
            mesh.active_texture_coordinates = np.asarray(uv, np.float32)
            actor = plotter.add_mesh(mesh, texture=pv.Texture(np.asarray(image.convert('RGB'))), **style)
        elif isinstance(visual, trimesh.visual.ColorVisuals) and visual.kind == 'vertex':
            mesh['colour'] = np.asarray(visual.vertex_colors)[:, :3]
            actor = plotter.add_mesh(mesh, scalars='colour', rgb=True, **style)
        else:
            c = getattr(material, 'baseColorFactor', None)
            c = np.array([0.7, 0.7, 0.7]) if c is None else np.asarray(c[:3], float) / (255 if np.max(c) > 1 else 1)
            actor = plotter.add_mesh(mesh, color=c, **style)
        actor.visibility = False
        actors.append(actor)
    return actors


def show(actors, box, opacity=1.0, lift=0.0):
    """box: x y z size_x size_y size_z class yaw. The unit model's long side
    goes along the box's long side."""
    cos, sin = np.cos(box[7]), np.sin(box[7])
    turn = np.eye(3) if box[3] >= box[4] else np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    matrix = np.eye(4)
    matrix[:3, :3] = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]]) @ np.diag(box[3:6]) @ turn
    matrix[:3, 3] = [box[0], box[1], box[2] + lift]
    for actor in actors:
        actor.user_matrix = matrix
        actor.visibility = True
        actor.prop.opacity = opacity


def make_plotter(outline):
    plotter = pv.Plotter(off_screen=True, window_size=(PANEL_W, PANEL_H), lighting='none')
    plotter.set_background('white')
    plotter.add_light(pv.Light(position=(1.2, -1.5, 3), focal_point=(0, 0, 0), intensity=0.75))
    plotter.add_light(pv.Light(position=(-2, 1.5, 1.5), focal_point=(0, 0, 0), intensity=0.35))
    plotter.add_light(pv.Light(light_type='headlight', intensity=0.3))
    top = pv.PolyData(np.column_stack([outline, np.zeros(len(outline))]), np.r_[len(outline), np.arange(len(outline))]).triangulate()
    plotter.add_mesh(top.extrude((0, 0, -0.04), capping=True), color='#c9a27a', ambient=0.25, diffuse=0.8)
    return plotter


def render_table(outline_index, scene):
    outline = scene['outline']
    reach = float(np.abs(outline).max())
    plotters, actors, missing = {}, {}, 0
    for method, _ in METHODS:
        plotters[method] = make_plotter(outline)
        actors[method] = []
        for i, box in enumerate(scene[method]['boxes']):
            pick = picks.get((f'{outline_index}/{method}', i))
            missing += pick is None
            actors[method].append(add_object(plotters[method], pick, CLASS_NAMES[int(box[6])]))
        plotters[method].show(auto_close=False)
    print(f'table {outline_index}: objects drawn as plain boxes: {missing}', flush=True)

    def set_view(azimuth):
        r, elevation = reach * 3.8, np.radians(32)
        for p in plotters.values():
            p.camera.position = (r * np.cos(azimuth) * np.cos(elevation), r * np.sin(azimuth) * np.cos(elevation), r * np.sin(elevation))
            p.camera.focal_point, p.camera.up, p.camera.view_angle = (0, 0, 0.08), (0, 0, 1), 30
            p.reset_camera_clipping_range()

    ours, knn, llm = scene['ours'], scene['knn'], scene['layoutgpt']
    counts = {m: len(scene[m]['boxes']) for m, _ in METHODS}
    steps = max(counts.values())
    frames_per_step = len(FLOW_STEPS_SHOWN)
    reply_h = REPLY_LINE_H * (min(len(llm['reply_lines']), REPLY_LINES) + 1) + 16
    frames, durations = [], []

    def stacked_count(method, placed):
        return sum(s >= 0 for s in list(scene[method]['supports'])[:placed])

    def captions(step, sub):
        last, lines = sub == frames_per_step - 1, {}
        for method, _ in METHODS:
            if step < counts[method]:
                name = CLASS_NAMES[int(scene[method]['boxes'][step][6])].replace('_', ' ')
                doing = 'placed' if last else f'denoising step {FLOW_STEPS_SHOWN[sub]} of 50' if method == 'ours' else 'dropping in'
                n = step + last
                lines[method] = (f'object {step + 1}: {name}, {doing}', f'{n} placed, {stacked_count(method, n)} stacked')
            else:
                lines[method] = ('done', f'{counts[method]} objects, {stacked_count(method, counts[method])} stacked')
        return lines

    def compose(lines, active_line):
        canvas = Image.new('RGB', (PANEL_W * 3, TITLE_H + PANEL_H + reply_h), 'white')
        draw = ImageDraw.Draw(canvas)
        for k, (method, title) in enumerate(METHODS):
            p = plotters[method]
            p.render()
            canvas.paste(Image.fromarray(p.screenshot(None, return_img=True)[..., :3]).resize((PANEL_W, PANEL_H)), (k * PANEL_W, TITLE_H))
            draw.text((k * PANEL_W + 12, 4), title, fill=(20, 20, 20), font=title_font)
            draw.text((k * PANEL_W + 12, 25), lines[method][0], fill=(80, 85, 95), font=font)
            draw.text((k * PANEL_W + 12, 45), lines[method][1], fill=(80, 85, 95), font=font)
            if k:
                draw.line([(k * PANEL_W, 0), (k * PANEL_W, TITLE_H + PANEL_H)], fill=(220, 223, 228), width=1)
        y0 = TITLE_H + PANEL_H
        draw.rectangle([0, y0, PANEL_W * 3, y0 + reply_h], fill=(29, 35, 48))
        draw.text((12, y0 + 6), f'LayoutGPT reply (Qwen2.5-3B, {llm["seconds"]:.0f} s on CPU); the line being placed is highlighted.'
                  f'   KNN: copied training table {knn["copied_table"]}, stretched x{knn["stretch"][0]:.2f} by y{knn["stretch"][1]:.2f}.',
                  fill=(170, 178, 192), font=mono)
        reply = llm['reply_lines']
        first = 0 if active_line is None else max(0, min(active_line - REPLY_LINES // 2, len(reply) - REPLY_LINES))
        for row, line_number in enumerate(range(first, min(first + REPLY_LINES, len(reply)))):
            y = y0 + 8 + REPLY_LINE_H * (row + 1)
            is_active = line_number == active_line
            is_skipped = '{' in reply[line_number] and line_number not in llm['line_of_box']
            if is_active:
                draw.rectangle([6, y - 1, PANEL_W * 3 - 6, y + REPLY_LINE_H - 2], fill=(70, 90, 60))
            colour = (255, 236, 160) if is_active else (120, 126, 138) if is_skipped else (220, 224, 230)
            draw.text((12, y), f'{line_number + 1:>2}  {reply[line_number]}' + ('   <- skipped' if is_skipped else ''), fill=colour, font=mono)
        return canvas

    azimuth0, frame_index = -1.1, 0
    for step in range(steps):
        for sub, flow_step in enumerate(FLOW_STEPS_SHOWN):
            set_view(azimuth0 + 2 * np.pi * frame_index / SPIN_FRAMES_PER_TURN)
            last = sub == frames_per_step - 1
            if step < counts['ours']:
                show(actors['ours'][step], ours['paths'][step, flow_step], 1 if last else 0.55)
            for method in ('knn', 'layoutgpt'):
                if step < counts[method]:
                    show(actors[method][step], scene[method]['boxes'][step], 1 if last else 0.55, DROP_M * (1 - sub / (frames_per_step - 1)))
            active = llm['line_of_box'][step] if step < counts['layoutgpt'] else None
            frames.append(compose(captions(step, sub), active))
            durations.append(260 if last else 90)
            frame_index += 1
    end_lines = {m: ('done', f'{counts[m]} objects, {stacked_count(m, counts[m])} stacked') for m, _ in METHODS}
    for j in range(END_SPIN_FRAMES):
        set_view(azimuth0 + 2 * np.pi * (frame_index + j) / SPIN_FRAMES_PER_TURN + 2 * np.pi * j / END_SPIN_FRAMES)
        frames.append(compose(end_lines, None))
        durations.append(70)
    for p in plotters.values():
        p.close()

    palette = Image.fromarray(np.concatenate([np.asarray(frames[-1]), np.asarray(frames[len(frames) // 2])])).quantize(255)
    quantised = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path = OUTPUT_DIR / f'baselines_3d_table_{outline_index}.gif'
    quantised[0].save(path, save_all=True, append_images=quantised[1:], duration=durations, loop=0, optimize=True)
    print('wrote', path, len(frames), 'frames', round(path.stat().st_size / 1e6, 1), 'MB', flush=True)


for outline_index, scene in data['scenes'].items():
    render_table(outline_index, scene)
