"""Draw the before and after stacking scenes with MesaTask 3D models, and
find and draw failure cases.

Runs on Kaggle with a GPU: pyrender draws offscreen with EGL. Inputs:
scenes.json from before_scene.py (dataset stack-before-after-scenes), the
model's generated scenes (kernel stack-table-scenes), the MesaTask layouts
(kernel table-data-prep) and the HF token (dataset hf-token).

Failure cases: the before scene and the model's 100 MesaTask scenes are
simulated with MuJoCo, objects as boxes (as rule_stacker's simulate_scene). The
objects that moved most, one per scene, are drawn close up as they move.
A box has a flat top even when the object does not, so stacks on a support
with no flat top (not a flat class, or standing taller than it is wide, like
a book on its edge) are found from classes and sizes and drawn too. Pairs that
overlap by more than 5 mm at the start are listed in failures.json.

Each box gets the MesaTask model of its class whose real size is closest (as
in the kernel mesatask-demo-assets). The model is turned upright, stretched to
the box and turned by the box's yaw. A class with no MesaTask model is drawn
as a grey box. Output in /kaggle/working: before_3d.gif, after_3d.gif, the
last frame of each as PNG, picks.json, failures.json and failure_*.gif
(with the first and last frame as PNG).
"""

import gzip, itertools, json, math, os, re, subprocess, sys, tarfile
import threading, time
from pathlib import Path

subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q', 'trimesh', 'pyrender',
     'fast-simplification', 'shapely', 'mapbox-earcut', 'mujoco'],
    check=True,
)
# pyrender pins PyOpenGL 3.1.0, whose EGL support fails on recent drivers.
subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q', '--no-deps',
     'PyOpenGL==3.1.7'],
    check=True,
)
os.environ['PYOPENGL_PLATFORM'] = 'egl'
import mujoco
import numpy as np
import pyrender
import shapely
import trimesh
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

INPUT_DIR, OUTPUT_DIR = Path('/kaggle/input'), Path('/kaggle/working')
ASSET_DIR = Path('/kaggle/tmp/assets')
ARCHIVE_PARTS = ('aa', 'ab', 'ac', 'ad', 'ae', 'af')
MAX_FACES, TEXTURE_SIDE = 20000, 512  # per model, to keep scenes light
WIDTH, HEIGHT, HOLD_FRAMES = 720, 540, 30
CAMERA_DISTANCE = 3.2  # in half-lengths of the table
TABLE_THICKNESS, TABLE_COLOUR = 0.03, [200, 160, 120, 255]
MISSING_COLOUR = [170, 170, 170, 255]
MOVED_LIMIT = 0.02  # as simulate_scene: moved more than 2 cm
OVERLAP_LIMIT = 0.005  # as rule_stacker's tabletop rejection: 5 mm
SIM_SECONDS, SIM_FRAME_EVERY = 2.0, 20  # a frame each 0.04 s
MOVER_CASES, NO_FLAT_TOP_CASES = 4, 2
FLAT_CLASSES = {  # rule_stacker.ipynb's flat classes
    'book', 'notebook', 'cutting_board', 'plate', 'dishes', 'microwave',
    'books', 'book_stack', 'box', 'tray', 'magazine', 'binder', 'folder',
    'notepad', 'wooden_cutting_board', 'porcelain_plate', 'place_mat',
}
TITLES = {
    'before': 'Before: fill the table, then flat tops',
    'after': 'After: trained on real stacks',
}


def check_renderer():
    """Fail now, not after the download, if offscreen drawing is broken."""
    scene = pyrender.Scene()
    scene.add(pyrender.Mesh.from_trimesh(trimesh.creation.box()))
    camera_pose = np.eye(4)
    camera_pose[2, 3] = 3
    scene.add(pyrender.PerspectiveCamera(yfov=1.0), pose=camera_pose)
    renderer = pyrender.OffscreenRenderer(64, 64)
    colour, _ = renderer.render(scene)
    renderer.delete()
    assert colour.std() > 0, 'renderer drew a blank image'
    print('renderer works', flush=True)


def category_name(layout_category):
    """As in mesatask-demo-assets."""
    without_count = re.sub(r'\(\d+\)$', '', layout_category.lower())
    return without_count.removesuffix('factory').replace(' ', '_')


def model_sizes_by_class():
    """For each class: (uid, real size x y z in metres) of every placed
    MesaTask object."""
    layouts_path = next(INPUT_DIR.rglob('mesatask_layouts.json.gz'))
    with gzip.open(layouts_path, 'rt') as packed_file:
        packed = json.load(packed_file)
    category_of = {
        uid: category_name(entry['category'])
        for uid, entry in packed['asset_annotation'].items()
    }
    sizes = {}
    for layout in packed['layouts'].values():
        for layout_object in layout['objects']:
            uid = layout_object['retrieved_uid']
            if uid in category_of:
                size = np.array(layout_object['size'], float) / 100
                sizes.setdefault(category_of[uid], []).append((uid, size))
    return sizes


def pick_model(class_name, box_size, sizes_by_class):
    """The model whose real size is closest to the box (long sides
    compared with long sides). None if the class has no model."""
    options = sizes_by_class.get(class_name)
    if not options:
        return None
    option_sizes = np.array([size for _, size in options])
    option_sizes[:, :2].sort(1)
    wanted = np.array([*sorted(box_size[:2]), box_size[2]])
    log_ratio = np.log(np.maximum(option_sizes, 0.01) / wanted)
    mismatch = np.abs(log_ratio).max(1)
    best = int(mismatch.argmin())
    uid, layout_size = options[best]
    return {'uid': uid, 'layout_size': layout_size.tolist(),
            'stretch': float(math.exp(mismatch[best]))}


def download_models(uids):
    """Stream the MesaTask asset archive, keeping only these models (as in
    mesatask-demo-assets)."""
    token = next(INPUT_DIR.rglob('hf_token.txt')).read_text().strip()
    unzip = subprocess.Popen(
        ['gzip', '-dc'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        bufsize=1 << 20,
    )
    started, failures = time.time(), []

    def feed_archive():
        try:
            for part in ARCHIVE_PARTS:
                part_path = Path(hf_hub_download(
                    'InternRobotics/MesaTask-10K',
                    f'Assets_library_archive/Assets_library_backup.tar.gz.'
                    f'{part}',
                    repo_type='dataset', token=token, local_dir='/tmp/parts',
                ))
                print('part', part, round(time.time() - started), 's',
                      flush=True)
                with open(part_path, 'rb') as part_file:
                    while block := part_file.read(1 << 22):
                        unzip.stdin.write(block)
                part_path.unlink()
        except Exception as error:
            failures.append(repr(error))
        finally:
            unzip.stdin.close()

    threading.Thread(target=feed_archive, daemon=True).start()
    with tarfile.open(fileobj=unzip.stdout, mode='r|') as archive:
        for member in archive:
            uid = Path(member.name).stem
            if member.isfile() and member.name.endswith('.glb') and \
                    uid in uids:
                model_path = ASSET_DIR / f'{uid}.glb'
                model_path.parent.mkdir(parents=True, exist_ok=True)
                model_path.write_bytes(archive.extractfile(member).read())
    found = {path.stem for path in ASSET_DIR.glob('*.glb')}
    print(f'{len(found)} of {len(uids)} models in '
          f'{round(time.time() - started)} s; failures {failures}; '
          f'missing {sorted(uids - found)}', flush=True)


def lighter_mesh(mesh):
    """Fewer faces and smaller textures (as in mesatask-demo-models-small)."""
    material = getattr(mesh.visual, 'material', None)
    image = getattr(material, 'baseColorTexture', None)
    if len(mesh.faces) > MAX_FACES:
        if isinstance(mesh.visual, trimesh.visual.TextureVisuals):
            mesh.visual = mesh.visual.to_color()
        colours = np.asarray(mesh.visual.vertex_colors)
        welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
        welded.merge_vertices(merge_tex=True, merge_norm=True)
        small = welded.simplify_quadric_decimation(
            percent=1 - MAX_FACES / len(mesh.faces)
        )
        nearest = cKDTree(mesh.vertices).query(small.vertices)[1]
        return trimesh.Trimesh(small.vertices, small.faces,
                               vertex_colors=colours[nearest], process=False)
    if image is not None and max(image.size) > TEXTURE_SIDE:
        small_image = image.convert('RGB')
        small_image.thumbnail((TEXTURE_SIDE, TEXTURE_SIDE))
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=mesh.visual.uv,
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=small_image,
                baseColorFactor=getattr(material, 'baseColorFactor', None),
            ),
        )
    return mesh


def upright_model(uid, layout_size):
    """The model's meshes, turned so its axes are the layout's x, y, z
    (z up): the axis order whose scale to the layout size is most even."""
    loaded = trimesh.load(ASSET_DIR / f'{uid}.glb', force='scene',
                          process=False)
    meshes = []
    for node in loaded.graph.nodes_geometry:
        transform, geometry_name = loaded.graph[node]
        mesh = loaded.geometry[geometry_name].copy()
        mesh.apply_transform(transform)
        meshes.append(lighter_mesh(mesh))
    extents = loaded.bounds[1] - loaded.bounds[0]
    log_layout_size = np.log(np.maximum(layout_size, 1e-4))
    axis_order = min(
        itertools.permutations(range(3)),
        key=lambda order: np.ptp(
            log_layout_size - np.log(np.maximum(extents[list(order)], 1e-6))
        ),
    )
    turn = np.eye(4)
    turn[:3, :3] = np.eye(3)[list(axis_order)]
    if np.linalg.det(turn[:3, :3]) < 0:  # keep it a turn, not a mirror
        turn[0, :3] *= -1
    for mesh in meshes:
        mesh.apply_transform(turn)
    return meshes


def box_pose(box):
    x, y, z, _, _, _, _, yaw = box
    return trimesh.transformations.translation_matrix(
        [x, y, z]
    ) @ trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])


def placed_meshes(model_meshes, box):
    """Copies of the model stretched into the box, in the box's own frame
    (centre at 0, not turned): bottom on the box bottom, long side along the
    box's long side. box_pose places them."""
    size_x, size_y, size_z = box[3:6]
    bounds = np.array([mesh.bounds for mesh in model_meshes])
    low, high = bounds[:, 0].min(0), bounds[:, 1].max(0)
    extents = high - low
    quarter_turn = (extents[1] > extents[0]) != (size_y > size_x)
    if quarter_turn:
        extents = extents[[1, 0, 2]]
    to_origin = trimesh.transformations.translation_matrix(
        [-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]]
    )
    turn = trimesh.transformations.rotation_matrix(
        math.pi / 2 if quarter_turn else 0.0, [0, 0, 1]
    )
    stretch = np.diag([*(np.array([size_x, size_y, size_z]) / extents), 1])
    down = trimesh.transformations.translation_matrix([0, 0, -size_z / 2])
    transform = down @ stretch @ turn @ to_origin
    placed = []
    for mesh in model_meshes:
        copy = mesh.copy()
        copy.apply_transform(transform)
        placed.append(copy)
    return placed


def grey_box(box):
    mesh = trimesh.creation.box(extents=box[3:6])
    mesh.visual.face_colors = MISSING_COLOUR
    return [mesh]


def table_mesh(outline_xy):
    slab = trimesh.creation.extrude_polygon(
        shapely.Polygon(outline_xy), TABLE_THICKNESS
    )
    slab.apply_translation([0, 0, -TABLE_THICKNESS])
    slab.visual.face_colors = TABLE_COLOUR
    return slab


def camera_pose(reach, azimuth_degrees, elevation_degrees=35,
                target=(0.0, 0.0, 0.1)):
    azimuth = math.radians(azimuth_degrees)
    elevation = math.radians(elevation_degrees)
    target = np.array(target)
    eye = target + CAMERA_DISTANCE * reach * np.array([
        math.cos(elevation) * math.cos(azimuth),
        math.cos(elevation) * math.sin(azimuth),
        math.sin(elevation),
    ])
    backward = (eye - target) / np.linalg.norm(eye - target)
    right = np.cross([0, 0, 1], backward)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, np.cross(backward, right),
                                    backward])
    pose[:3, 3] = eye
    return pose


def caption_font():
    try:
        return ImageFont.load_default(size=22)
    except TypeError:  # Pillow older than 10.1
        return ImageFont.load_default()


def pyrender_mesh(mesh):
    """Flat shading for face colours: pyrender cannot smooth them."""
    return pyrender.Mesh.from_trimesh(mesh, smooth=mesh.visual.kind != 'face')


def new_view(outline_xy):
    """A scene with the table, a camera and a light that follows it."""
    # Floats: pyrender reads integer colours as 0 to 255.
    scene = pyrender.Scene(ambient_light=[0.45] * 3, bg_color=[1.0] * 4)
    scene.add(pyrender_mesh(table_mesh(outline_xy)))
    camera = scene.add(pyrender.PerspectiveCamera(yfov=math.pi / 4.5))
    light = scene.add(pyrender.DirectionalLight(intensity=3.0))
    return scene, camera, light, pyrender.OffscreenRenderer(WIDTH, HEIGHT)


def write_gif(name, scene_data, object_meshes, output_dir=OUTPUT_DIR):
    outline_xy = np.array(scene_data['outline_xy'])
    reach = np.abs(outline_xy).max()
    scene, camera, light, renderer = new_view(outline_xy)
    font, frames = caption_font(), []
    supports = scene_data['supports']
    count = len(object_meshes)
    for shown in list(range(1, count + 1)) + [count] * HOLD_FRAMES:
        if len(frames) < count:
            pose = box_pose(scene_data['boxes'][shown - 1])
            for mesh in object_meshes[shown - 1]:
                scene.add(pyrender_mesh(mesh), pose=pose)
        pose = camera_pose(reach, -60 + 1.5 * len(frames))
        scene.set_pose(camera, pose)
        scene.set_pose(light, pose)
        colour, _ = renderer.render(scene)
        frame = Image.fromarray(colour)
        stacked = sum(support >= 0 for support in supports[:shown])
        ImageDraw.Draw(frame).text(
            (14, 10),
            f'{TITLES[name]}\n{shown} objects: {shown - stacked} on the '
            f'table, {stacked} stacked',
            fill=(0, 0, 0), font=font,
        )
        frames.append(frame.quantize(colors=128))
    renderer.delete()
    frames[-1].convert('RGB').save(output_dir / f'{name}_3d.png')
    frames[0].save(output_dir / f'{name}_3d.gif', save_all=True,
                   append_images=frames[1:], duration=150, loop=0)
    print(f'wrote {name}_3d.gif: {len(frames)} frames', flush=True)


def simulate(outline_xy, boxes):
    """rule_stacker's simulate_scene, also keeping every object's pose each
    SIM_FRAME_EVERY steps and the overlaps at the start. Returns poses
    (frames, objects, 7: x y z, quaternion w x y z) and overlaps
    [(object, other object or -1 for the table, depth in m)]."""
    half_table = np.abs(outline_xy).max(0).tolist()
    bodies = ''.join(
        f'<body pos="{b[0]:.5f} {b[1]:.5f} {b[2] + 0.0005:.5f}" '
        f'euler="0 0 {math.degrees(b[7]):.4f}"><freejoint/>'
        f'<geom type="box" size="{b[3] / 2:.5f} {b[4] / 2:.5f} '
        f'{b[5] / 2:.5f}" density="500" friction="0.6"/></body>'
        for b in boxes.tolist()
    )
    xml = (
        '<mujoco><option timestep="0.002" integrator="implicitfast"/>'
        '<worldbody><geom type="box" pos="0 0 -0.02" '
        f'size="{half_table[0]} {half_table[1]} 0.02" friction="0.6"/>'
        f'{bodies}</worldbody></mujoco>'
    )
    physics = mujoco.MjModel.from_xml_string(xml)
    state = mujoco.MjData(physics)
    mujoco.mj_forward(physics, state)
    contacts = state.contact  # geom 0 is the table, geom i + 1 object i
    geom_pairs = (  # newer MuJoCo has only geom, older only geom1 and geom2
        contacts.geom if hasattr(contacts, 'geom')
        else np.column_stack([contacts.geom1, contacts.geom2])
    ).reshape(-1, 2)
    overlaps = [
        (int(max(pair)) - 1, int(min(pair)) - 1, float(-distance))
        for pair, distance in zip(geom_pairs, contacts.dist)
        if distance < -OVERLAP_LIMIT
    ]
    poses = [state.qpos.reshape(-1, 7).copy()]
    for step in range(1, round(SIM_SECONDS / physics.opt.timestep) + 1):
        mujoco.mj_step(physics, state)
        if step % SIM_FRAME_EVERY == 0:
            poses.append(state.qpos.reshape(-1, 7).copy())
    return np.array(poses), overlaps


def has_no_flat_top(class_name, box):
    return class_name not in FLAT_CLASSES or box[5] > min(box[3], box[4])


def find_failures(scenes):
    """Simulate every scene. Returns the poses of each scene and the cases
    to draw; writes failures.json."""
    poses_by_scene, flagged = {}, []
    movers, no_flat_tops = [], []
    for name, scene in scenes.items():
        boxes, classes = np.array(scene['boxes']), scene['classes']
        poses, overlaps = simulate(np.array(scene['outline_xy']), boxes)
        poses_by_scene[name] = poses
        moved = np.linalg.norm(poses[-1, :, :3] - poses[0, :, :3], axis=1)
        movers.append((moved.max(), name, int(moved.argmax())))
        for i, support in enumerate(scene['supports']):
            row = {'scene': name, 'object': i, 'class': classes[i],
                   'support': classes[support] if support >= 0 else 'table',
                   'moved_cm': round(100 * float(moved[i]), 1)}
            if support >= 0 and has_no_flat_top(classes[support],
                                                boxes[support]):
                no_flat_tops.append((boxes[support][5], name, i))
                flagged.append({**row, 'failure': 'support has no flat top'})
            if moved[i] > MOVED_LIMIT:
                flagged.append({**row, 'failure': 'moved over 2 cm'})
        for i, other, depth in overlaps:
            flagged.append({
                'scene': name, 'object': i, 'class': classes[i],
                'other': classes[other] if other >= 0 else 'table',
                'depth_mm': round(1000 * depth, 1),
                'failure': 'overlaps at the start',
            })

    summary = {}
    for group, names in (('before', ['before']),
                         ('model', [n for n in scenes if n != 'before'])):
        rows = [row for row in flagged if row['scene'] in names]
        stacked = np.concatenate([np.array(scenes[n]['supports']) >= 0
                                  for n in names])
        summary[group] = {
            'scenes': len(names), 'objects': len(stacked),
            'stacked': int(stacked.sum()),
            **{failure: sum(row['failure'] == failure for row in rows)
               for failure in ('moved over 2 cm', 'support has no flat top',
                               'overlaps at the start')},
            'stacked and moved over 2 cm': sum(
                row['failure'] == 'moved over 2 cm' and row['support']
                != 'table' for row in rows),
        }
    print('failures', json.dumps(summary, indent=1), flush=True)
    (OUTPUT_DIR / 'failures.json').write_text(
        json.dumps({'summary': summary, 'flagged': flagged}, indent=1))

    cases = [{'scene': name, 'object': i, 'failure': 'moved most'}
             for _, name, i in sorted(movers, reverse=True)[:MOVER_CASES]]
    for _, name, i in sorted(no_flat_tops, reverse=True):
        if len(cases) == MOVER_CASES + NO_FLAT_TOP_CASES:
            break
        if all(case['scene'] != name for case in cases):
            cases.append({'scene': name, 'object': i,
                          'failure': 'support has no flat top'})
    return poses_by_scene, cases


def write_sim_gif(file_name, scene_data, object_meshes, poses, focus,
                  output_dir=OUTPUT_DIR):
    """The simulation, close up on object focus."""
    scene, camera, light, renderer = new_view(
        np.array(scene_data['outline_xy']))
    nodes = [[scene.add(pyrender_mesh(mesh)) for mesh in meshes]
             for meshes in object_meshes]
    classes, supports = scene_data['classes'], scene_data['supports']
    support = supports[focus]
    focus_box = scene_data['boxes'][focus]
    view = camera_pose(max(0.12, 2 * max(focus_box[3:6])), -60, 30,
                       focus_box[:3])
    scene.set_pose(camera, view)
    scene.set_pose(light, view)
    where = ('Before (flat tops)' if file_name.startswith('failure_before')
             else f'Model, MesaTask table {scene_data["index"]}')
    on = classes[support] if support >= 0 else 'the table'
    font, frames = caption_font(), []
    last = len(poses) - 1
    for frame_index in list(range(len(poses))) + [last] * (HOLD_FRAMES // 2):
        for object_nodes, pose in zip(nodes, poses[frame_index]):
            matrix = trimesh.transformations.quaternion_matrix(pose[3:])
            matrix[:3, 3] = pose[:3]
            for node in object_nodes:
                scene.set_pose(node, matrix)
        colour, _ = renderer.render(scene)
        frame = Image.fromarray(colour)
        moved = np.linalg.norm(poses[frame_index, focus, :3]
                               - poses[0, focus, :3])
        time_s = frame_index * SIM_FRAME_EVERY * 0.002
        ImageDraw.Draw(frame).text(
            (14, 10),
            f'{where}\n{classes[focus]} on {on}\n'
            f'{time_s:.2f} s: moved {100 * moved:.1f} cm',
            fill=(0, 0, 0), font=font,
        )
        frames.append(frame.quantize(colors=128))
    renderer.delete()
    frames[0].convert('RGB').save(output_dir / f'{file_name}_start.png')
    frames[-1].convert('RGB').save(output_dir / f'{file_name}_end.png')
    frames[0].save(output_dir / f'{file_name}.gif', save_all=True,
                   append_images=frames[1:], duration=80, loop=0)
    print(f'wrote {file_name}.gif', flush=True)


def dry_run(scene_data):
    """Draw the scene with a made-up model before the long download, so a
    drawing error shows in minutes, not after it."""
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    stand_in = trimesh.creation.cylinder(radius=0.05, height=0.2)
    # Stored y up, as in the GLB files.
    stand_in.apply_transform(
        trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])
    )
    stand_in.visual.vertex_colors = [90, 140, 200, 255]
    stand_in.export(ASSET_DIR / 'stand_in.glb')
    model = upright_model('stand_in', [0.1, 0.1, 0.2])
    object_meshes = [placed_meshes(model, box) for box in scene_data['boxes']]
    object_meshes[0] = grey_box(scene_data['boxes'][0])
    write_gif('after', scene_data, object_meshes, Path('/kaggle/tmp'))
    poses, _ = simulate(np.array(scene_data['outline_xy']),
                        np.array(scene_data['boxes']))
    write_sim_gif('failure_dry_run', scene_data, object_meshes, poses[:3], 0,
                  Path('/kaggle/tmp'))


def main():
    check_renderer()
    scenes = json.loads(next(INPUT_DIR.rglob('scenes.json')).read_text())
    dry_run(scenes['after'])
    generated_path = next(INPUT_DIR.rglob('generated_scenes.json'))
    tested = {'before': scenes['before'], **{
        f'model_MesaTask_{scene["index"]}': scene
        for scene in json.loads(generated_path.read_text())
        if scene['source'] == 'MesaTask'
    }}
    poses_by_scene, cases = find_failures(tested)
    print('cases', cases, flush=True)
    drawn = {**scenes, **{case['scene']: tested[case['scene']]
                          for case in cases}}
    sizes_by_class = model_sizes_by_class()
    picks = {
        name: [pick_model(class_name, box[3:6], sizes_by_class)
               for class_name, box in zip(scene['classes'], scene['boxes'])]
        for name, scene in drawn.items()
    }
    (OUTPUT_DIR / 'picks.json').write_text(json.dumps(picks, indent=1))
    wanted = {pick['uid'] for name in picks for pick in picks[name] if pick}
    missing = sorted({
        class_name for name, scene in drawn.items()
        for class_name, pick in zip(scene['classes'], picks[name])
        if pick is None
    })
    print(f'{len(wanted)} models to fetch; classes without a model: '
          f'{missing}', flush=True)
    download_models(wanted)

    models, meshes_by_scene = {}, {}
    for name, scene in drawn.items():
        object_meshes = []
        for box, pick in zip(scene['boxes'], picks[name]):
            if pick is None or not (ASSET_DIR / f'{pick["uid"]}.glb').exists():
                object_meshes.append(grey_box(box))
                continue
            if pick['uid'] not in models:
                models[pick['uid']] = upright_model(pick['uid'],
                                                    pick['layout_size'])
            object_meshes.append(placed_meshes(models[pick['uid']], box))
        meshes_by_scene[name] = object_meshes
    for name in scenes:
        write_gif(name, scenes[name], meshes_by_scene[name])
    for number, case in enumerate(cases):
        name = case['scene']
        write_sim_gif(f'failure_{name}_{number}', drawn[name],
                      meshes_by_scene[name], poses_by_scene[name],
                      case['object'])


main()
