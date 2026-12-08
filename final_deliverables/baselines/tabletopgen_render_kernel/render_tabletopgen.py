"""Draw TabletopGen's released gallery scenes (GLB, their own textured meshes) with the camera of
kevin_experiments/stacking/render_3d/render_scenes.py: a Kaggle script kernel, CPU.

Output in /kaggle/working per scene: tabletopgen__{scene}.gif (turning), tabletopgen__{scene}.png,
tabletopgen__{scene}_front.png and tabletopgen__{scene}_perspective.png (no caption).
"""
import math, os, subprocess, sys
from pathlib import Path

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'trimesh', 'pyrender', 'huggingface_hub'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'PyOpenGL==3.1.7'], check=True)
subprocess.run(['apt-get', 'install', '-y', '-qq', 'libosmesa6'], check=True)
os.environ['PYOPENGL_PLATFORM'] = 'osmesa'
import numpy as np
import pyrender
import trimesh
from huggingface_hub import snapshot_download
from PIL import Image

OUTPUT_DIR = Path('/kaggle/working')
WIDTH, HEIGHT, CAMERA_DISTANCE, TURN_FRAMES = 640, 480, 3.2, 36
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
    low, high = loaded.bounds
    # Their table is part of the file and has no outline: look at the top of the scene, where the objects are.
    reach = max(high[0] - low[0], high[1] - low[1]) / 2
    target = [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, high[2] - 0.25 * min(high[2] - low[2], 2 * reach)]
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
