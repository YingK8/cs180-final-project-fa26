"""Coloured MesaTask models for drawing any table scene: run once on Kaggle.

For every class the models use (tables_cache_official.pt), keeps up to
MODELS_PER_CLASS MesaTask models spread over the class's real sizes. Each is
turned upright (z up, axes in the order of its layout size), given fewer
faces and smaller textures, and saved as GLB. Inputs: the MesaTask layouts and
class names (kernel table-data-prep) and the HF token (dataset hf-token).

Output in /kaggle/working:
  meshes.zip    {uid}.glb for every kept model, metres, upright
  library.json  {class name: [{"uid": ..., "size": [x, y, z]}, ...]}, size
                in metres (median over MesaTask layouts), smallest first
render_scenes.py reads both.
"""

import gzip, itertools, json, math, multiprocessing, re, subprocess, sys
import tarfile, threading, time, zipfile
from pathlib import Path

subprocess.run(
    [sys.executable, '-m', 'pip', 'install', '-q', 'trimesh',
     'fast-simplification'],
    check=True,
)
import numpy as np
import torch
import trimesh
from huggingface_hub import hf_hub_download
from scipy.spatial import cKDTree

INPUT_DIR, OUTPUT_DIR = Path('/kaggle/input'), Path('/kaggle/working')
RAW_DIR, UPRIGHT_DIR = Path('/kaggle/tmp/raw'), Path('/kaggle/tmp/upright')
ARCHIVE_PARTS = ('aa', 'ab', 'ac', 'ad', 'ae', 'af')
MODELS_PER_CLASS, MAX_FACES, TEXTURE_SIDE = 12, 8000, 256
# Below this gap (log of a size ratio) between the best and the second-best up
# axis, the model's sizes do not say which axis is up.
UP_AXIS_MARGIN = math.log(1.25)


def category_name(layout_category):
    """As in stack_model.ipynb."""
    without_count = re.sub(r'\(\d+\)$', '', layout_category.lower())
    return without_count.removesuffix('factory').replace(' ', '_')


def chosen_models():
    """{class: [(uid, median size)]}: up to MODELS_PER_CLASS per class,
    evenly spread from the smallest to the largest by volume."""
    class_names = set(torch.load(
        next(INPUT_DIR.rglob('tables_cache_official.pt')), weights_only=True
    )['class_names'])
    with gzip.open(next(INPUT_DIR.rglob('mesatask_layouts.json.gz')),
                   'rt') as packed_file:
        packed = json.load(packed_file)
    class_of = {
        uid: category_name(entry['category'])
        for uid, entry in packed['asset_annotation'].items()
    }
    sizes_of_uid = {}
    for layout in packed['layouts'].values():
        for layout_object in layout['objects']:
            uid = layout_object['retrieved_uid']
            if class_of.get(uid) in class_names:
                sizes_of_uid.setdefault(uid, []).append(
                    np.array(layout_object['size'], float) / 100)
    by_class = {}
    for uid, sizes in sizes_of_uid.items():
        by_class.setdefault(class_of[uid], []).append(
            (uid, np.median(sizes, 0)))
    chosen = {}
    for class_name, models in by_class.items():
        models.sort(key=lambda model: np.prod(model[1]))
        picks = np.linspace(0, len(models) - 1, MODELS_PER_CLASS).round()
        chosen[class_name] = [models[int(i)] for i in sorted(set(picks))]
    print(f'{len(chosen)} of {len(class_names)} classes have MesaTask '
          f'models; {sum(map(len, chosen.values()))} models chosen',
          flush=True)
    return chosen


def download_models(uids):
    """Stream the MesaTask asset archive, keeping only these models (as in
    the kernel mesatask-demo-assets)."""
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
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=unzip.stdout, mode='r|') as archive:
        for member in archive:
            uid = Path(member.name).stem
            if member.isfile() and member.name.endswith('.glb') and \
                    uid in uids:
                (RAW_DIR / f'{uid}.glb').write_bytes(
                    archive.extractfile(member).read())
    found = {path.stem for path in RAW_DIR.glob('*.glb')}
    print(f'{len(found)} of {len(uids)} models in '
          f'{round(time.time() - started)} s; failures {failures}',
          flush=True)


def lighter_mesh(mesh):
    """Fewer faces (colours kept per vertex) or smaller textures (as in the
    kernel mesatask-demo-models-small)."""
    material = getattr(mesh.visual, 'material', None)
    image = getattr(material, 'baseColorTexture', None)
    if len(mesh.faces) > MAX_FACES:
        if isinstance(mesh.visual, trimesh.visual.TextureVisuals):
            mesh.visual = mesh.visual.to_color()
        colours = np.asarray(mesh.visual.vertex_colors)
        welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
        welded.merge_vertices(merge_tex=True, merge_norm=True)
        small = welded.simplify_quadric_decimation(
            percent=1 - MAX_FACES / len(mesh.faces))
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
                baseColorFactor=getattr(material, 'baseColorFactor', None)),
        )
    return mesh


def upright_model(job):
    """Turn the model so its axes are the layout's x, y, z (the order whose
    scale to the layout size is most even), lighten it, save it. Returns
    (uid, the model axis that is up, saved). A model as wide as it is tall
    (a jar) fits several ways: it is saved only when the job names the up
    axis; main() names the one that most clear models have."""
    uid, layout_size, known_up_axis = job
    try:
        loaded = trimesh.load(RAW_DIR / f'{uid}.glb', force='scene',
                              process=False)
        extents = loaded.bounds[1] - loaded.bounds[0]
        log_layout_size = np.log(np.maximum(layout_size, 1e-4))
        unevenness = {order: np.ptp(log_layout_size - np.log(
            np.maximum(extents[list(order)], 1e-6)))
            for order in itertools.permutations(range(3))}
        best_of_up_axis = sorted(
            (min((unevenness[order], order) for order in unevenness
                 if order[2] == up_axis) for up_axis in range(3)))
        if known_up_axis is None:
            if best_of_up_axis[1][0] - best_of_up_axis[0][0] < UP_AXIS_MARGIN:
                return uid, None, False
            axis_order = best_of_up_axis[0][1]
        else:
            axis_order = next(order for _, order in best_of_up_axis
                              if order[2] == known_up_axis)
        turn = np.eye(4)
        turn[:3, :3] = np.eye(3)[list(axis_order)]
        if np.linalg.det(turn[:3, :3]) < 0:  # a turn, not a mirror
            turn[0, :3] *= -1
        upright = trimesh.Scene()
        for node in loaded.graph.nodes_geometry:
            transform, geometry_name = loaded.graph[node]
            mesh = loaded.geometry[geometry_name].copy()
            mesh.apply_transform(turn @ transform)
            upright.add_geometry(lighter_mesh(mesh))
        upright.export(UPRIGHT_DIR / f'{uid}.glb')
        return uid, axis_order[2], True
    except Exception as error:
        print('failed', uid, repr(error), flush=True)
        return uid, None, None


def main():
    chosen = chosen_models()
    size_of = {uid: size for models in chosen.values()
               for uid, size in models}
    download_models(set(size_of))
    UPRIGHT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(uid, size_of[uid], None) for uid in size_of
            if (RAW_DIR / f'{uid}.glb').exists()]
    saved, up_axis_counts, unclear = set(), [0, 0, 0], []
    # Two workers, each restarted every 20 models: large meshes take a lot
    # of memory to simplify.
    with multiprocessing.Pool(2, maxtasksperchild=20) as pool:
        for done, (uid, up_axis, was_saved) in enumerate(
                pool.imap_unordered(upright_model, jobs), 1):
            if was_saved:
                saved.add(uid)
                up_axis_counts[up_axis] += 1
            elif was_saved is False:
                unclear.append(uid)
            if done % 50 == 0:
                print(f'{done} of {len(jobs)} models processed', flush=True)
        usual_up_axis = int(np.argmax(up_axis_counts))
        print(f'up axis of the clear models (x, y, z): {up_axis_counts}; '
              f'{len(unclear)} unclear models get axis {usual_up_axis}',
              flush=True)
        for uid, _, was_saved in pool.imap_unordered(
                upright_model,
                [(uid, size_of[uid], usual_up_axis) for uid in unclear]):
            if was_saved:
                saved.add(uid)
    library = {
        class_name: [{'uid': uid, 'size': size.round(4).tolist()}
                     for uid, size in models if uid in saved]
        for class_name, models in sorted(chosen.items())
    }
    library = {name: models for name, models in library.items() if models}
    with zipfile.ZipFile(OUTPUT_DIR / 'meshes.zip', 'w') as meshes_zip:
        for uid in sorted(saved):
            meshes_zip.write(UPRIGHT_DIR / f'{uid}.glb', f'{uid}.glb')
    (OUTPUT_DIR / 'library.json').write_text(json.dumps(library, indent=1))
    zip_megabytes = (OUTPUT_DIR / 'meshes.zip').stat().st_size / 1e6
    print(f'done: {len(saved)} models, {len(library)} classes, '
          f'meshes.zip {zip_megabytes:.0f} MB', flush=True)


if __name__ == '__main__':
    main()
