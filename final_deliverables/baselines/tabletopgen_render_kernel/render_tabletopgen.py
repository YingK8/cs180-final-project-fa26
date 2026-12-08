"""Draw TabletopGen's released gallery scenes (GLB, their own textured meshes; their table model is replaced by a
slab like ours) with the camera of
kevin_experiments/stacking/render_3d/render_scenes.py: a Kaggle script kernel, CPU.

Output in /kaggle/working per scene: tabletopgen__{scene}.gif (turning), tabletopgen__{scene}.png,
tabletopgen__{scene}_front.png and tabletopgen__{scene}_perspective.png (no caption).
"""
import math, os, subprocess, sys
from pathlib import Path

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'trimesh', 'pyrender', 'huggingface_hub', 'shapely', 'mapbox-earcut'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'PyOpenGL==3.1.7'], check=True)
subprocess.run(['apt-get', 'install', '-y', '-qq', 'libosmesa6'], check=True)
os.environ['PYOPENGL_PLATFORM'] = 'osmesa'
import numpy as np
import pyrender
import shapely
import trimesh
from scipy.spatial import ConvexHull
from huggingface_hub import snapshot_download
from PIL import Image

OUTPUT_DIR = Path('/kaggle/working')
WIDTH, HEIGHT, CAMERA_DISTANCE, TURN_FRAMES = 640, 480, 3.2, 36
TABLE_THICKNESS, TABLE_COLOUR = 0.03, [200, 160, 120, 255]   # as in render_scenes.py
STILL_VIEWS = [('front', -90, 15), ('perspective', -60, 35)]


def camera_pose(reach, azimuth_degrees, elevation_degrees, target):  # as in render_scenes.py
    azimuth, elevation = math.radians(azimuth_degrees), math.radians(elevation_degrees)
    target = np.array(target, float)
    eye = target + CAMERA_DISTANCE * reach * np.array([
        math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)])
    backward = (eye - target) / np.linalg.norm(eye - target)
    right = np.cross([0, 0, 1], backward)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, np.cross(backward, right), backward])
    pose[:3, 3] = eye
    return pose


gallery = Path(snapshot_download('xinjue1/TabletopGen-Assets', repo_type='dataset', allow_patterns=['scene_gallery/*.glb']))
for glb in sorted(gallery.rglob('*.glb')):
    loaded = trimesh.load(str(glb))
    loaded.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))  # the files are y up
    # Their table model is replaced by a slab like ours (render_scenes.py: same colour, thickness and camera), so
    # that the pictures differ from ours only in the objects and their layout.
    world = {node: trimesh.transform_points(loaded.geometry[loaded.graph[node][1]].vertices, loaded.graph[node][0])
             for node in loaded.graph.nodes_geometry}
    named = [node for node in world if str(node).lower().startswith('table')]
    table = named[0] if len(named) == 1 else max(world, key=lambda node: np.ptp(world[node][:, 0]) * np.ptp(world[node][:, 1]))
    top = float(np.median([points[:, 2].min() for node, points in world.items() if node != table]))  # where the objects stand
    surface = world[table][np.abs(world[table][:, 2] - top) < 0.05][:, :2]
    outline = surface[ConvexHull(surface).vertices]
    centre = (outline.min(0) + outline.max(0)) / 2
    loaded.delete_geometry(loaded.graph[table][1])
    slab = trimesh.creation.extrude_polygon(shapely.Polygon(outline), TABLE_THICKNESS)
    slab.apply_translation([0, 0, top - TABLE_THICKNESS])
    slab.unmerge_vertices()                       # flat shading: pyrender smooths per vertex
    slab.visual.vertex_colors = TABLE_COLOUR
    loaded.add_geometry(slab, node_name='slab')
    loaded.apply_translation([-centre[0], -centre[1], -top])   # table centre at the origin, top at height 0, as ours
    reach, target = float(np.abs(outline - centre).max()), (0, 0, 0.1)
    view = pyrender.Scene.from_trimesh_scene(loaded, ambient_light=[0.45] * 3, bg_color=[1.0] * 4)
    camera = view.add(pyrender.PerspectiveCamera(yfov=math.pi / 4.5, znear=0.02))
    light = view.add(pyrender.DirectionalLight(intensity=3.0))
    renderer = pyrender.OffscreenRenderer(WIDTH, HEIGHT)

    def picture(azimuth, elevation):
        pose = camera_pose(reach, azimuth, elevation, target)
        view.set_pose(camera, pose)
        view.set_pose(light, pose)
        return Image.fromarray(renderer.render(view)[0])

    name = f'tabletopgen__{glb.stem}'
    frames = [picture(-60 + 360 / TURN_FRAMES * k, 35).quantize(colors=128) for k in range(TURN_FRAMES)]
    frames[0].save(OUTPUT_DIR / f'{name}.gif', save_all=True, append_images=frames[1:], duration=90, loop=0)
    picture(-60, 35).save(OUTPUT_DIR / f'{name}.png')
    for view_name, azimuth, elevation in STILL_VIEWS:
        picture(azimuth, elevation).save(OUTPUT_DIR / f'{name}_{view_name}.png')
    renderer.delete()
    print(name, len(loaded.geometry), 'meshes', flush=True)
