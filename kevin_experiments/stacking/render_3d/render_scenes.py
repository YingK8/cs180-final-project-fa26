"""Draw table scenes with coloured MesaTask 3D models: a Kaggle script kernel.

Inputs: the kernel mesatask-mesh-library (library.json, meshes.zip) and any
kernels whose outputs hold scenes_to_render.json. Every scene in every such
file is drawn. Runs on CPU (OSMesa) or GPU (EGL).

Scene format (a JSON list of these objects):
  name          output file name, unique
  title         caption
  outline_xy    table outline, [[x, y], ...] in metres
  classes       class name of each object
  boxes         final boxes [x, y, z, size_x, size_y, size_z, class, yaw]
                (z is the box centre; class is a number, not used here)
  supports      optional: what each object rests on (index, -1 table,
                -2 nothing); the caption counts objects with support >= 0
  trajectories  optional: [object][step] -> box, every flow step
  poses         optional: [object][frame] -> [x, y, z, qw, qx, qy, qz],
                e.g. a physics simulation (objects may tip over)
  animation     'one_by_one': objects appear in order, each moving along
                its trajectory (an autoregressive model); 'together': all
                objects move at once (physics)
  focus         optional: object index for a close-up camera
  frame_seconds optional: seconds per pose frame, for the caption
  styles        optional: one entry per object, null or {"colour": [r, g, b],
                "strength": 0 to 1}: the object is recoloured (see restyle)
Without trajectories or poses the scene is drawn still, then turned.

Output in /kaggle/working: {name}.gif and {name}.png (last frame) per scene,
{name}_front.png and {name}_perspective.png (final scene, no caption),
and rendered.json listing name, title and objects without a model.
"""

import io, json, math, os, shutil, subprocess, sys, zipfile
from pathlib import Path

ON_KAGGLE = Path('/kaggle').exists()
if ON_KAGGLE:
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '-q', 'trimesh', 'pyrender',
         'shapely', 'mapbox-earcut'],
        check=True,
    )
    # pyrender pins PyOpenGL 3.1.0, whose EGL and OSMesa support fails today.
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '-q', '--no-deps',
         'PyOpenGL==3.1.7'],
        check=True,
    )
    if shutil.which('nvidia-smi'):
        os.environ['PYOPENGL_PLATFORM'] = 'egl'
    else:
        subprocess.run(['apt-get', 'install', '-y', '-qq', 'libosmesa6'],
                       check=True)
        os.environ['PYOPENGL_PLATFORM'] = 'osmesa'
import numpy as np
import pyrender
import shapely
import trimesh
from PIL import Image, ImageDraw, ImageFont

# On this machine: python render_scenes.py <folder with meshes.zip, library.json, scenes_to_render.json> <output folder>
# Imported (yoko_experiments/post_edits/style_chat.py), the importer sets INPUT_DIR and OUTPUT_DIR.
if ON_KAGGLE:
    INPUT_DIR, OUTPUT_DIR = Path('/kaggle/input'), Path('/kaggle/working')
elif __name__ == '__main__':
    INPUT_DIR, OUTPUT_DIR = map(Path, sys.argv[1:3])
else:
    INPUT_DIR = OUTPUT_DIR = None
WIDTH, HEIGHT = 640, 480
STEP_STRIDE = {'one_by_one': 5, 'together': 2}  # flow steps per frame
HOLD_FRAMES, TURN_FRAMES = 15, 36
# Stills of the final scene without a caption (name, azimuth, elevation in
# degrees), e.g. for an LLM judge that must not see the method's name.
STILL_VIEWS = [('front', -90, 15), ('perspective', -60, 35)]
# Also drawn, from any generated_scenes.json: scene name -> objects to draw a
# close-up of (see close_up).
EXTRA_SCENES = {'stack_MesaTask_6': [5], 'stack_MesaTask_8': [],
                'stack_MesaTask_37': [13], 'stack_MesaTask_39': [],
                'stack_MesaTask_64': [], 'stack_MesaTask_95': [4]}
CAMERA_DISTANCE = 3.2  # in half-lengths of the table
TABLE_THICKNESS, TABLE_COLOUR = 0.03, [225, 225, 225, 255]
MISSING_COLOUR = [170, 170, 170, 255]


def model_meshes_loader():
    """uid -> list of upright meshes, read once from meshes.zip."""
    meshes_zip = zipfile.ZipFile(next(INPUT_DIR.rglob('meshes.zip')))
    cache = {}

    def load(uid):
        if uid not in cache:
            loaded = trimesh.load(
                io.BytesIO(meshes_zip.read(f'{uid}.glb')), file_type='glb',
                force='scene', process=False)
            cache[uid] = [loaded.geometry[name].copy().apply_transform(
                transform) for transform, name in
                (loaded.graph[node] for node in loaded.graph.nodes_geometry)]
        return cache[uid]
    return load


def pick_model(class_name, box_size, library):
    """The library model whose size is closest to the box (long sides
    compared with long sides). None if the class has no model."""
    options = library.get(class_name)
    if not options:
        return None
    option_sizes = np.array([option['size'] for option in options])
    option_sizes[:, :2].sort(1)
    wanted = np.array([*sorted(box_size[:2]), box_size[2]])
    mismatch = np.abs(np.log(np.maximum(option_sizes, 0.01) / wanted))
    return options[int(mismatch.max(1).argmin())]['uid']


def placed_meshes(model_meshes, box):
    """Copies of the model stretched into the box, in the box's own frame
    (centre at 0, not turned): bottom on the box bottom, long side along the
    box's long side."""
    size_x, size_y, size_z = box[3:6]
    bounds = np.array([mesh.bounds for mesh in model_meshes])
    low, high = bounds[:, 0].min(0), bounds[:, 1].max(0)
    extents = np.maximum(high - low, 1e-6)
    quarter_turn = (extents[1] > extents[0]) != (size_y > size_x)
    if quarter_turn:
        extents = extents[[1, 0, 2]]
    transform = (
        trimesh.transformations.translation_matrix([0, 0, -size_z / 2])
        @ np.diag([*(np.array([size_x, size_y, size_z]) / extents), 1])
        @ trimesh.transformations.rotation_matrix(
            math.pi / 2 if quarter_turn else 0.0, [0, 0, 1])
        @ trimesh.transformations.translation_matrix(
            [-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]])
    )
    return [mesh.copy().apply_transform(transform) for mesh in model_meshes]


def grey_box(box):
    mesh = trimesh.creation.box(extents=np.maximum(box[3:6], 1e-3))
    mesh.visual.face_colors = MISSING_COLOUR
    return [mesh]


def tinted(rgb, colour, strength):
    """uint8 colours (..., 3) mixed toward `colour` by `strength`. Each
    colour keeps its brightness relative to the object's brightest colours,
    so shading, patterns and labels stay visible on the new colour."""
    rgb = np.asarray(rgb, float) / 255
    brightness = rgb @ np.array([0.299, 0.587, 0.114])
    brightness = np.clip(brightness / max(np.quantile(brightness, 0.95), 0.05), 0, 1)
    target = brightness[..., None] * np.asarray(colour, float) / 255
    return np.round(255 * ((1 - strength) * rgb + strength * target)).astype(np.uint8)


def tinted_image(image, colour, strength):
    pixels = np.asarray(image.convert('RGBA'))
    rgba = np.dstack([tinted(pixels[..., :3], colour, strength), pixels[..., 3]])
    return Image.fromarray(rgba, 'RGBA').convert(image.mode if image.mode in ('RGB', 'RGBA') else 'RGBA')


def restyle(meshes, style):
    """Copies of one object's meshes recoloured by `style`, {"colour":
    [r, g, b], "strength": 0 to 1} (see tinted): textures, base colours and
    face or vertex colours. The given meshes, which model_meshes_loader shares
    between objects, are left as they were."""
    colour, strength = style['colour'], float(style.get('strength', 1.0))
    styled = []
    for mesh in meshes:
        mesh = mesh.copy()
        if mesh.visual.kind == 'texture':
            material = mesh.visual.material.copy()
            if isinstance(material, trimesh.visual.material.PBRMaterial):
                if material.baseColorTexture is not None:
                    material.baseColorTexture = tinted_image(material.baseColorTexture, colour, strength)
                else:
                    factor = material.baseColorFactor if material.baseColorFactor is not None else [255] * 4
                    material.baseColorFactor = [*tinted(factor[:3], colour, strength), factor[3]]
            else:
                if material.image is not None:
                    material.image = tinted_image(material.image, colour, strength)
                material.diffuse = [*tinted(material.diffuse[:3], colour, strength), material.diffuse[3]]
            mesh.visual.material = material
        elif mesh.visual.kind == 'vertex':
            vertex_colours = mesh.visual.vertex_colors
            mesh.visual.vertex_colors = np.column_stack([tinted(vertex_colours[:, :3], colour, strength), vertex_colours[:, 3]])
        else:
            face_colours = mesh.visual.face_colors
            mesh.visual.face_colors = np.column_stack([tinted(face_colours[:, :3], colour, strength), face_colours[:, 3]])
        styled.append(mesh)
    return styled


def box_pose(box):
    return trimesh.transformations.translation_matrix(box[:3]) @ \
        trimesh.transformations.rotation_matrix(box[7], [0, 0, 1])


def pose_matrix(pose):
    matrix = trimesh.transformations.quaternion_matrix(pose[3:])
    matrix[:3, 3] = pose[:3]
    return matrix


def table_mesh(outline_xy):
    slab = trimesh.creation.extrude_polygon(
        shapely.Polygon(outline_xy), TABLE_THICKNESS)
    slab.apply_translation([0, 0, -TABLE_THICKNESS])
    slab.visual.face_colors = TABLE_COLOUR
    return slab


def camera_pose(reach, azimuth_degrees, elevation_degrees, target):
    azimuth = math.radians(azimuth_degrees)
    elevation = math.radians(elevation_degrees)
    target = np.array(target, float)
    eye = target + CAMERA_DISTANCE * reach * np.array([
        math.cos(elevation) * math.cos(azimuth),
        math.cos(elevation) * math.sin(azimuth), math.sin(elevation)])
    backward = (eye - target) / np.linalg.norm(eye - target)
    right = np.cross([0, 0, 1], backward)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, np.cross(backward, right),
                                    backward])
    pose[:3, 3] = eye
    return pose


def pyrender_mesh(mesh):
    """Flat shading for face colours: pyrender cannot smooth them."""
    return pyrender.Mesh.from_trimesh(mesh,
                                      smooth=mesh.visual.kind != 'face')


def frame_plan(scene):
    """One list per frame: (object poses as 4x4 matrices or None for not
    shown yet, caption line)."""
    boxes, count = scene['boxes'], len(scene['boxes'])
    final = [box_pose(box) for box in boxes]
    if 'poses' in scene:
        seconds = scene.get('frame_seconds', 0)
        frames = [([pose_matrix(path[frame]) for path in scene['poses']],
                   f'{frame * seconds:.2f} s')
                  for frame in range(len(scene['poses'][0]))]
    elif 'trajectories' in scene and scene.get('animation') == 'together':
        steps = len(scene['trajectories'][0])
        shown = list(range(0, steps - 1, STEP_STRIDE['together']))
        frames = [([box_pose(path[step]) for path in scene['trajectories']],
                   f'step {step} of {steps - 1}')
                  for step in shown + [steps - 1]]
    elif 'trajectories' in scene:
        frames = []
        for k, path in enumerate(scene['trajectories']):
            shown = list(range(0, len(path) - 1, STEP_STRIDE['one_by_one']))
            for step in shown + [len(path) - 1]:
                frames.append((final[:k] + [box_pose(path[step])]
                               + [None] * (count - k - 1),
                               f'object {k + 1} of {count}'))
    else:
        frames = [(final, '')]
    return frames + [frames[-1]] * HOLD_FRAMES


def caption_font():
    try:
        return ImageFont.load_default(size=18)
    except TypeError:  # Pillow older than 10.1
        return ImageFont.load_default()


def render_scene(scene, object_meshes):
    outline_xy = np.array(scene['outline_xy'])
    view = pyrender.Scene(ambient_light=[0.45] * 3, bg_color=[1.0] * 4)
    view.add(pyrender_mesh(table_mesh(outline_xy)))
    camera = view.add(pyrender.PerspectiveCamera(yfov=math.pi / 4.5,
                                                 znear=0.02))
    light = view.add(pyrender.DirectionalLight(intensity=3.0))
    nodes = [[view.add(pyrender_mesh(mesh)) for mesh in meshes]
             for meshes in object_meshes]
    focus = scene.get('focus')
    if focus is None:
        reach, target, elevation = np.abs(outline_xy).max(), (0, 0, 0.1), 35
    else:
        box = scene['boxes'][focus]
        reach, target, elevation = max(0.12, 2 * max(box[3:6])), box[:3], 30
    supports = scene.get('supports') or [-1] * len(object_meshes)
    plan = frame_plan(scene)
    if 'trajectories' not in scene and 'poses' not in scene:
        plan = plan[:1] * TURN_FRAMES  # a still scene, turned
    font, frames = caption_font(), []
    renderer = pyrender.OffscreenRenderer(WIDTH, HEIGHT)
    for number, (matrices, step_text) in enumerate(plan):
        for object_nodes, matrix in zip(nodes, matrices):
            for node in object_nodes:
                node.mesh.is_visible = matrix is not None
                if matrix is not None:
                    view.set_pose(node, matrix)
        turn = 0 if focus is not None else 1.0 * number
        pose = camera_pose(reach, -60 + turn, elevation, target)
        view.set_pose(camera, pose)
        view.set_pose(light, pose)
        colour, _ = renderer.render(view)
        frame = Image.fromarray(colour)
        shown = [i for i, matrix in enumerate(matrices) if matrix is not None]
        stacked = sum(supports[i] >= 0 for i in shown)
        ImageDraw.Draw(frame).text(
            (12, 8), f'{scene["title"]}\n{len(shown)} objects, {stacked} '
            f'stacked   {step_text}', fill=(0, 0, 0), font=font)
        frames.append(frame.quantize(colors=128))
    for view_name, azimuth, view_elevation in STILL_VIEWS:
        pose = camera_pose(reach, azimuth, view_elevation, target)
        view.set_pose(camera, pose)
        view.set_pose(light, pose)
        Image.fromarray(renderer.render(view)[0]).save(
            OUTPUT_DIR / f'{scene["name"]}_{view_name}.png')
    renderer.delete()  # a renderer per scene: one for all kept every mesh
    frames[-1].convert('RGB').save(OUTPUT_DIR / f'{scene["name"]}.png')
    frames[0].save(OUTPUT_DIR / f'{scene["name"]}.gif', save_all=True,
                   append_images=frames[1:], duration=90, loop=0)


def close_up(scene, focus):
    """The scene up to object `focus`, seen from close by: the earlier
    objects are there from the start, then `focus` moves along its flow."""
    cut = {key: scene[key][:focus + 1]
           for key in ('classes', 'boxes', 'supports')}
    paths = [[box] for box in scene['boxes'][:focus]]
    return {**scene, **cut, 'name': f'{scene["name"]}_object_{focus}',
            'trajectories': paths + [scene['trajectories'][focus]],
            'focus': focus}


def main():
    library = json.loads(next(INPUT_DIR.rglob('library.json')).read_text())
    load = model_meshes_loader()
    scene_files = sorted(INPUT_DIR.rglob('scenes_to_render.json'))
    scenes = [scene for path in scene_files
              for scene in json.loads(path.read_text())]
    names = [scene['name'] for scene in scenes]
    for path in sorted(INPUT_DIR.rglob('generated_scenes.json')):
        for scene in json.loads(path.read_text()):
            if scene['name'] in EXTRA_SCENES and scene['name'] not in names:
                scenes.append(scene)
            scenes += [close_up(scene, focus)
                       for focus in EXTRA_SCENES.get(scene['name'], [])]
    names = [scene['name'] for scene in scenes]
    assert len(set(names)) == len(names), 'scene names must be unique'
    print(f'{len(scenes)} scenes, {len(library)} classes with models, '
          f'{os.environ.get("PYOPENGL_PLATFORM", "window")}', flush=True)
    rendered = []
    for scene in scenes:
        object_meshes, missing = [], []
        for class_name, box in zip(scene['classes'], scene['boxes']):
            uid = pick_model(class_name, box[3:6], library)
            if uid is None:
                missing.append(class_name)
            object_meshes.append(grey_box(box) if uid is None
                                 else placed_meshes(load(uid), box))
        styles = scene.get('styles') or [None] * len(object_meshes)
        object_meshes = [restyle(meshes, style) if style else meshes
                         for meshes, style in zip(object_meshes, styles)]
        render_scene(scene, object_meshes)
        rendered.append({'name': scene['name'], 'title': scene['title'],
                         'objects without a model': missing})
        print('drew', scene['name'], 'missing', missing, flush=True)
        (OUTPUT_DIR / 'rendered.json').write_text(
            json.dumps(rendered, indent=1))


if __name__ == '__main__':
    main()
