"""TabletopGen's released gallery scenes as small per-object meshes for our cartoon renderer: a Kaggle script kernel, CPU.

Each scene GLB (170-550 MB, about 500k triangles and three 4K textures per object) is read as
tabletopgen_render_kernel/render_tabletopgen.py reads it: turned to z up, the table's top outline found, the table
centre moved to the origin and its top to height 0. Every object is then cut to FACES triangles, its texture kept as
one colour per corner, and written on its own. The files hold no pose per object (the corners are already in the
scene's frame), so neither do these.

Output in /kaggle/working: {scene}__{object}.glb (z up, metres, in the table's frame) and {scene}.json: the table
outline and per object its name, file and box corners (lowest, highest).
"""
import json, math, re, subprocess, sys
from pathlib import Path

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'trimesh', 'huggingface_hub', 'fast_simplification'], check=True)
import numpy as np
import trimesh
from huggingface_hub import hf_hub_download
from scipy.spatial import ConvexHull, cKDTree

OUTPUT_DIR = Path('/kaggle/working')
FACES = 20000                     # per object: enough for the crease lines, about 0.3 MB a file

for number in range(1, 19):
    scene_name = f'scene_{number}'
    glb = hf_hub_download('xinjue1/TabletopGen-Assets', f'scene_gallery/{scene_name}.glb', repo_type='dataset')
    loaded = trimesh.load(glb, process=False)
    own_pose = [str(node) for node in loaded.graph.nodes_geometry if not np.allclose(loaded.graph[node][0], np.eye(4))]
    loaded.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))  # the files are y up
    world = {str(node): trimesh.transform_points(loaded.geometry[loaded.graph[node][1]].vertices, loaded.graph[node][0])
             for node in loaded.graph.nodes_geometry}
    geometry_of = {str(node): loaded.geometry[loaded.graph[node][1]] for node in loaded.graph.nodes_geometry}
    table, = [node for node in world if re.fullmatch(r'table_\d+', node)]  # every released scene has exactly one
    top = float(np.median([points[:, 2].min() for node, points in world.items() if node != table]))  # where the objects stand
    surface = world[table][np.abs(world[table][:, 2] - top) < 0.05][:, :2]
    outline = surface[ConvexHull(surface).vertices]
    centre = (outline.min(0) + outline.max(0)) / 2
    shift = np.array([-centre[0], -centre[1], -top])
    objects = []
    for node, points in world.items():
        if node == table:
            continue
        source = geometry_of[node]
        corner_colours = np.asarray(source.visual.to_color().vertex_colors)[:, :3]   # the texture, read at each corner
        dense = trimesh.Trimesh(points + shift, source.faces, process=False)
        dense.merge_vertices(merge_tex=True, merge_norm=True)                        # corners doubled along texture seams: one surface again
        small = dense.simplify_quadric_decimation(face_count=FACES) if len(dense.faces) > FACES else dense
        nearest = cKDTree(points + shift).query(small.vertices)[1]
        # the renderer reads painted corners as linear light (three.js) and turns them back to the screen's curve
        linear = np.round(255 * (corner_colours[nearest] / 255.0) ** 2.2).astype(np.uint8)
        small.visual.vertex_colors = np.c_[linear, np.full(len(linear), 255, np.uint8)]
        file_name = f'{scene_name}__{node}.glb'
        small.export(OUTPUT_DIR / file_name)
        objects.append(dict(name=node, file=file_name, lowest=small.bounds[0].round(4).tolist(), highest=small.bounds[1].round(4).tolist(),
                            triangles=len(small.faces), triangles_released=len(source.faces)))
    (OUTPUT_DIR / f'{scene_name}.json').write_text(json.dumps(dict(
        scene=scene_name, table_outline=(outline - centre).round(4).tolist(), objects=objects,
        objects_with_a_pose_in_the_file=own_pose)))
    print(scene_name, len(objects), 'objects', [o['triangles'] for o in objects], flush=True)
    del loaded, world, geometry_of
    Path(glb).resolve().unlink()                                                     # the disk: one scene at a time
