"""For each object in the 3D baseline GIFs, pick the MesaTask asset of the same
class closest in size, download only those assets and shrink them.

Kaggle kernel kevinseriousying/table-baseline-meshes (CPU, internet).
Inputs: mesh_targets.json (dataset table-baseline-mesh-targets, written by
make_scenes.py), mesatask_layouts.json.gz (table-data-prep), hf_token.txt.
Output: /kaggle/working/picks.json and models/<uid>.glb.
Merges the mesatask-demo-assets and mesatask-demo-models-small kernels.
"""

import gzip, json, math, re, subprocess, sys, tarfile, threading, time
from pathlib import Path
import numpy as np

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'trimesh', 'fast-simplification'], check=True)
import trimesh
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.spatial import cKDTree

MAX_FACES, TEXTURE_SIDE = 20000, 256
# TO-Scene class names that MesaTask spells differently
ALIASES = {
    'alarm': 'alarm_clock', 'eye_glasses': 'eyeglasses', 'glasses': 'eyeglasses',
    'sunglasses': 'eyeglasses', 'phone': 'cellular_telephone', 'telephone': 'cellular_telephone',
    'display': 'computer_monitor', 'monitor': 'computer_monitor', 'screen': 'computer_monitor',
    'tv': 'computer_monitor', 'keyboard': 'computer_keyboard', 'laptop_computer': 'laptop',
    'tea_pot': 'teapot', 'dishes': 'plate', 'porcelain_plate': 'plate', 'dish': 'plate',
    'vegetables': 'vegetable', 'file_box': 'box', 'books': 'book', 'book_stack': 'book',
    'candleholder': 'candle_holder', 'coffee_machine': 'coffee_maker', 'picture_frame': 'photo_frame',
    'frame': 'photo_frame', 'picture': 'photo_frame', 'cap': 'hat', 'drinking_glass': 'glass',
    'wineglass': 'glass', 'cocktail_glass': 'glass', 'plant_pot': 'flowerpot', 'teacup': 'cup',
    'saucepan': 'pot', 'frying_pan': 'pan', 'wooden_cutting_board': 'cutting_board',
    'table_lamp': 'lamp', 'notepad': 'notebook', 'writing_instrument': 'pen',
}
INPUT, OUT = Path('/kaggle/input'), Path('/kaggle/working')


def category_name(layout_category):
    return re.sub(r'\(\d+\)$', '', layout_category.lower()).removesuffix('factory').replace(' ', '_')


targets = json.loads(next(INPUT.rglob('mesh_targets.json')).read_text())
with gzip.open(next(INPUT.rglob('mesatask_layouts.json.gz')), 'rt') as packed:
    packed = json.load(packed)
category_of = {uid: category_name(entry['category']) for uid, entry in packed['asset_annotation'].items()}
by_class = {}
for layout in packed['layouts'].values():
    for o in layout['objects']:
        if o['retrieved_uid'] in category_of:
            by_class.setdefault(category_of[o['retrieved_uid']], {})[o['retrieved_uid']] = o['size']

picks, no_model = [], {}
for scene, index, name, *size in targets:
    options = by_class.get(name) or by_class.get(ALIASES.get(name, ''), {})
    if not options:
        no_model[name] = no_model.get(name, 0) + 1
        continue
    uids = list(options)
    sizes = np.array([options[u] for u in uids], float) / 100
    swapped = sizes[:, 1] > sizes[:, 0]
    sizes[swapped] = sizes[swapped][:, [1, 0, 2]]
    long_first = sorted(size[:2], reverse=True) + [size[2]]
    mismatch = np.abs(np.log(np.maximum(sizes, 0.01) / np.maximum(long_first, 0.01))).max(1)
    k = int(mismatch.argmin())
    picks.append({'scene': scene, 'object': index, 'class': name, 'size': size, 'uid': uids[k],
                  'swapped': bool(swapped[k]), 'stretch': float(math.exp(mismatch[k]))})
wanted = {p['uid'] for p in picks}
print('PICKS', len(picks), 'of', len(targets), 'distinct models', len(wanted),
      'median size stretch', round(float(np.median([p['stretch'] for p in picks])), 2), flush=True)
print('NO MODEL (drawn as boxes)', no_model, flush=True)
(OUT / 'picks.json').write_text(json.dumps({'picks': picks, 'no_model': no_model}))

# Stream the asset archive and keep only the picked models.
token = next(INPUT.rglob('hf_token.txt')).read_text().strip()
unzip = subprocess.Popen(['gzip', '-dc'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=1 << 20)
started, failed = time.time(), []


def feed():
    try:
        for part in ('aa', 'ab', 'ac', 'ad', 'ae', 'af'):
            path = Path(hf_hub_download('InternRobotics/MesaTask-10K', f'Assets_library_archive/Assets_library_backup.tar.gz.{part}',
                                        repo_type='dataset', token=token, local_dir='/tmp/parts'))
            print('PART', part, round(time.time() - started), 's', flush=True)
            with open(path, 'rb') as f:
                while block := f.read(1 << 22):
                    unzip.stdin.write(block)
            path.unlink()
    except Exception as e:
        failed.append(repr(e))
    finally:
        unzip.stdin.close()


threading.Thread(target=feed, daemon=True).start()
raw_dir, found = Path('/tmp/raw'), set()
with tarfile.open(fileobj=unzip.stdout, mode='r|') as tar:
    for member in tar:
        uid = next((part for part in re.split(r'[/.]', member.name) if part in wanted), None)
        if member.isfile() and uid and member.name.endswith(uid + '.glb'):
            (raw_dir / uid).mkdir(parents=True, exist_ok=True)
            (raw_dir / uid / f'{uid}.glb').write_bytes(tar.extractfile(member).read())
            found.add(uid)
print('DOWNLOADED', len(found), 'of', len(wanted), round(time.time() - started), 's', failed, flush=True)

# Shrink: at most MAX_FACES faces (vertex colours after decimation), small textures.
models = OUT / 'models'
models.mkdir(exist_ok=True)
for uid in sorted(found):
    try:
        loaded = trimesh.load(raw_dir / uid / f'{uid}.glb', force='scene', process=False)
        faces = sum(len(g.faces) for g in loaded.geometry.values())
        meshes = []
        for node in loaded.graph.nodes_geometry:
            transform, name = loaded.graph[node]
            g = loaded.geometry[name].copy()
            g.apply_transform(transform)
            material = getattr(g.visual, 'material', None)
            image = getattr(material, 'baseColorTexture', None)
            if faces > MAX_FACES and len(g.faces) > 100:
                if isinstance(g.visual, trimesh.visual.TextureVisuals):
                    g.visual = g.visual.to_color()
                colours = np.asarray(g.visual.vertex_colors)
                welded = trimesh.Trimesh(g.vertices, g.faces, process=False)
                welded.merge_vertices(merge_tex=True, merge_norm=True)
                small = welded.simplify_quadric_decimation(percent=1 - max(MAX_FACES / faces, 0.01))
                nearest = cKDTree(g.vertices).query(small.vertices)[1]
                g = trimesh.Trimesh(small.vertices, small.faces, vertex_colors=colours[nearest], process=False)
            elif image is not None and max(image.size) > TEXTURE_SIDE:
                small_image = image.convert('RGB')
                small_image.thumbnail((TEXTURE_SIDE, TEXTURE_SIDE))
                g.visual = trimesh.visual.TextureVisuals(uv=g.visual.uv, material=trimesh.visual.material.PBRMaterial(
                    baseColorTexture=small_image, baseColorFactor=getattr(material, 'baseColorFactor', None)))
            meshes.append(g)
        trimesh.Scene(meshes).export(models / f'{uid}.glb')
    except Exception as e:
        print('SHRINK FAILED', uid, repr(e)[:200], flush=True)
print('MODELS', len(list(models.iterdir())), 'MB', round(sum(f.stat().st_size for f in models.iterdir()) / 1e6))
