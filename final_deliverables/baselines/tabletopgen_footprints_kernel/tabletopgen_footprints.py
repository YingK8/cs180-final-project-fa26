"""Footprints of the table and of every object in TabletopGen's released gallery scenes: a Kaggle script kernel, CPU.

Output /kaggle/working/tabletopgen_footprints.json: per scene, per node in file order: name, footprint_m2 (smallest
rectangle around the object seen from above, as our boxes are), hull_m2 (convex outline seen from above), height_m.
"""
import json, math, subprocess, sys
from pathlib import Path

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'trimesh', 'huggingface_hub', 'shapely'], check=True)
import numpy as np
import trimesh
from huggingface_hub import snapshot_download
from scipy.spatial import ConvexHull

gallery = Path(snapshot_download('xinjue1/TabletopGen-Assets', repo_type='dataset', allow_patterns=['scene_gallery/*.glb']))
scenes = {}
for glb in sorted(gallery.rglob('*.glb')):
    loaded = trimesh.load(str(glb), skip_materials=True, process=False)
    nodes = []
    for node in loaded.graph.nodes_geometry:
        transform, geometry = loaded.graph[node]
        points = trimesh.transform_points(loaded.geometry[geometry].vertices, transform)   # y is up in these files
        seen_from_above = points[:, [0, 2]]
        hull = ConvexHull(seen_from_above)
        rectangle = trimesh.bounds.oriented_bounds_2D(seen_from_above[hull.vertices])[1]
        nodes.append(dict(name=str(node), footprint_m2=float(rectangle[0] * rectangle[1]), hull_m2=float(hull.volume),
                          height_m=float(np.ptp(points[:, 1])), bottom_m=float(points[:, 1].min())))
    # the table top's outline, as render_tabletopgen.py finds it: x right, y back, centred, in metres
    named = [k for k, n in enumerate(nodes) if n['name'].lower().startswith('table')]
    table = named[0] if len(named) == 1 else max(range(len(nodes)), key=lambda k: nodes[k]['hull_m2'])
    top = float(np.median([n['bottom_m'] for k, n in enumerate(nodes) if k != table]))
    transform, geometry = loaded.graph[list(loaded.graph.nodes_geometry)[table]]
    points = trimesh.transform_points(loaded.geometry[geometry].vertices, transform)
    surface = points[np.abs(points[:, 1] - top) < 0.05][:, [0, 2]] * [1, -1]
    outline = surface[ConvexHull(surface).vertices]
    outline -= (outline.min(0) + outline.max(0)) / 2
    nodes[table]['table_outline'] = outline.round(4).tolist()
    scenes[glb.stem] = nodes
    print(glb.stem, len(nodes), flush=True)
Path('/kaggle/working/tabletopgen_footprints.json').write_text(json.dumps(scenes))
