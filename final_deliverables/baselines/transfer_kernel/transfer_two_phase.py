"""Phase 2 with real shapes, on Kaggle (the MesaTask models are there, not on our machines).

Every MesaTask model of the classes in the phase-1 scenes is imported into Tim's object format by his importer
(stackgen.scans: convex collision pieces and the textured mesh, in one frame). Then
`run_baselines.py settle all_data scans` runs bridge.py's transfer on the 30 phase-1 scenes and settles them for
5 s, and the scenes are drawn by render_scenes.py with the same models the physics used.

Input: the kernel mesatask-mesh-library (library.json, meshes.zip). The repo files are packed into PAYLOAD:

  python transfer_two_phase.py pack <folder> [tag] [boxes]   writes <folder>/transfer_two_phase.py and kernel-metadata.json
                                                             boxes: draw combined_gif.py's boxes-first GIFs instead
  kaggle kernels push -p <folder>
  python transfer_two_phase.py local <folder> [tag] [boxes]  the same run on this machine (needs .kaggle-outputs/mesatask-mesh-library)

Output in /kaggle/working: scenes/<prompt id>.json, scores.json, all_data_two_phase__<prompt id>.gif and .png,
pool.json (asset id -> class, MesaTask uid).
"""
import base64, io, json, os, shutil, subprocess, sys, tarfile, zipfile
from pathlib import Path

PAYLOAD = ''
STACKGEN = ['__init__', 'paths', 'assets', 'sim', 'geometry', 'planner', 'targets', 'bridge', 'benchmark', 'scans', 'build_assets']
PACKED = [f'tim_experiments/stack_datagen/stackgen/{module}.py' for module in STACKGEN] + [
    'final_deliverables/baselines/run_baselines.py', 'final_deliverables/baselines/prompts.json',
    'final_deliverables/baselines/combined_gif.py', 'final_deliverables/baselines/transfer_kernel/transfer_two_phase.py',
    'kevin_experiments/stacking/render_3d/render_scenes.py']
SCENES = 'final_deliverables/baselines/scenes/{tag}_phase1'
TAG = 'all_data'
BOXES_FIRST = False

# MuJoCo refuses some models (a few mm across: "inertia must satisfy A + B >= C"). Their files are removed, so the pool skips them.
DROP_UNUSABLE = """
import numpy as np
from stackgen import sim
from stackgen.paths import SCANS
for path in sorted(SCANS.glob('scan_*.npz')):
    try:
        for scale in (0.5, 2.0):                 # the range the transfer scales a model by
            sim.Scene([sim.Placement(path.stem, np.zeros(3), np.array([1.0, 0, 0, 0]), scale)]).close()
    except Exception as error:
        print('dropped', path.stem, str(error).splitlines()[0], flush=True)
        path.unlink()
"""


def pack(folder):
    here = Path(__file__).resolve()
    repo, folder, packed = here.parents[3], Path(folder), io.BytesIO()
    with tarfile.open(fileobj=packed, mode='w:gz') as archive:
        for path in PACKED:
            archive.add(repo / path, path)
        for path in sorted((repo / SCENES.format(tag=TAG)).glob('*.json')):      # without the flow steps: Kaggle takes 1 MB
            scene = json.loads(path.read_text())
            scene.pop('trajectories', None)
            data = json.dumps(scene).encode()
            info = tarfile.TarInfo(f'{SCENES.format(tag=TAG)}/{path.name}')
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    folder.mkdir(parents=True, exist_ok=True)
    payload = base64.b64encode(packed.getvalue()).decode()
    (folder / here.name).write_text(here.read_text().replace("PAYLOAD = ''", f"PAYLOAD = '{payload}'", 1)
                                     .replace("TAG = 'all_data'", f'TAG = {TAG!r}', 1)
                                     .replace('BOXES_FIRST = False', f'BOXES_FIRST = {BOXES_FIRST}', 1))
    shutil.copy(here.parent / 'kernel-metadata.json', folder)
    print(f'{len(payload) / 1e6:.2f} MB of payload in', folder)


def build_pool(repo, library, meshes_zip, classes, meshes):
    """The MesaTask models of these classes as Tim's 'scans' pool. A model's longest side is set to the longest side
    of its median size in MesaTask's layouts (library.json); the transfer then scales it by 0.5 to 2."""
    pool, entries = {}, []
    meshes.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(meshes_zip) as archive:
        for class_name in sorted(classes & set(library)):
            for model in library[class_name]:
                name = f'mt_{len(entries):03d}'
                archive.extract(f'{model["uid"]}.glb', meshes)
                entries.append(dict(name=name, path=f'{model["uid"]}.glb', up='z', longest_m=max(model['size']), set='mesatask'))
                pool[f'scan_{name}'] = dict(class_name=class_name, uid=model['uid'])
    (meshes / 'manifest.json').write_text(json.dumps(entries))
    subprocess.run([sys.executable, '-W', 'ignore', '-m', 'stackgen.scans', 'add', '--manifest', str(meshes / 'manifest.json'),
                    '--base', 'keep', '--workers', '4'], cwd=repo / 'tim_experiments/stack_datagen')   # exit status 1 = some failed
    scans = repo / 'data/stackgen/scans'
    subprocess.run([sys.executable, '-W', 'ignore', '-c', DROP_UNUSABLE], cwd=repo / 'tim_experiments/stack_datagen', check=True)
    pool = {asset_id: row for asset_id, row in pool.items() if (scans / f'{asset_id}.npz').exists()}
    (scans / 'mesatask_classes.json').write_text(json.dumps({a: row['class_name'] for a, row in pool.items()}))
    print(f'pool: {len(pool)} of {len(entries)} models usable, {len(classes - set(library))} classes without a model', flush=True)
    return pool


def model_mesh(sim, asset_id, scale):
    """The drawn mesh of a pool object in the frame its poses are in (stackgen.sim.VisualMesh -> trimesh)."""
    import numpy as np
    import trimesh
    from PIL import Image
    visual = sim.load_visual(asset_id)
    if visual.texture is None:
        return trimesh.Trimesh(visual.verts * scale, visual.faces, process=False,
                               face_colors=(np.asarray(visual.rgba) * 255).astype(np.uint8))
    corners = visual.faces.reshape(-1)                       # one vertex per face corner: uv is stored per corner
    return trimesh.Trimesh(visual.verts[corners] * scale, np.arange(len(corners)).reshape(-1, 3), process=False,
                           visual=trimesh.visual.TextureVisuals(uv=visual.uv[visual.face_uv.reshape(-1)],
                                                                image=Image.fromarray(visual.texture)))


def main(local_out=None):
    """On Kaggle, or with local_out on this machine: this checkout, the mesh library in .kaggle-outputs, no installs."""
    if local_out:
        repo, out = Path(__file__).resolve().parents[3], Path(local_out).resolve()
        inputs, meshes = repo / '.kaggle-outputs/mesatask-mesh-library', out / 'meshes'
        out.mkdir(parents=True, exist_ok=True)
    else:
        repo, out, inputs, meshes = Path('/kaggle/tmp/repo'), Path('/kaggle/working'), Path('/kaggle/input'), Path('/kaggle/tmp/meshes')
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode='r:gz') as archive:
            archive.extractall(repo)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'mujoco', 'trimesh'], check=True)
        gpu = shutil.which('nvidia-smi')                       # as in render_scenes.py: without a GPU, draw in software
        if not gpu:
            subprocess.run(['apt-get', 'install', '-y', '-qq', 'libosmesa6'], check=True)
        os.environ['MUJOCO_GL'] = 'egl' if gpu else 'osmesa'
    baselines = repo / 'final_deliverables/baselines'
    phase1 = [json.loads(p.read_text()) for p in sorted((repo / SCENES.format(tag=TAG)).glob('*.json'))]
    pool = build_pool(repo, json.loads(next(inputs.rglob('library.json')).read_text()), next(inputs.rglob('meshes.zip')),
                      {c for d in phase1 for c in d['classes']}, meshes)
    (out / 'pool.json').write_text(json.dumps(pool, indent=1))

    subprocess.run([sys.executable, '-W', 'ignore', str(baselines / 'run_baselines.py'), 'settle', TAG, 'scans'], cwd=repo, check=True)
    (out / 'scenes').mkdir(exist_ok=True)
    settled = sorted((baselines / f'scenes/{TAG}_two_phase').glob('*.json'))
    for path in settled:
        shutil.copy(path, out / 'scenes')
    shutil.copy(baselines / f'scores/{TAG}.json', out / 'scores.json')

    if BOXES_FIRST:
        for path in settled:
            drawn = subprocess.run([sys.executable, '-W', 'ignore', str(baselines / 'combined_gif.py'), TAG, path.stem, 'boxes'], cwd=repo)
            if drawn.returncode:                               # Kaggle's software renderer was killed on a 51-object scene
                print('NOT DRAWN', path.stem, 'exit status', drawn.returncode, flush=True)
        return
    source = (repo / 'kevin_experiments/stacking/render_3d/render_scenes.py').read_text()
    draw = {'__name__': 'render_scenes'}
    exec(source[:source.rindex('\nmain()')], draw)             # its functions and its pip installs, not its main()
    draw['OUTPUT_DIR'] = out
    sys.path.insert(0, str(repo / 'tim_experiments/stack_datagen'))
    from stackgen import sim
    for path in settled:
        d = json.loads(path.read_text())
        if not d.get('poses'):
            continue
        row = dict(name=f'{TAG}_two_phase__{d["id"]}', title=f'{TAG.replace("_", " ")} two phase: {d["id"]}',
                   outline_xy=d['table_outline'], classes=d['classes'], boxes=d['boxes'], supports=d['supports'],
                   poses=d['poses'], frame_seconds=d['frame_seconds'])
        draw['render_scene'](row, [[model_mesh(sim, m['asset_id'], m['scale'])] for m in d['models']])
        print('drew', row['name'], flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] in (['local'], ['pack']) and sys.argv[3:]:
        TAG, BOXES_FIRST = sys.argv[3], sys.argv[4:5] == ['boxes']   # another set of phase-1 scenes
    pack(sys.argv[2]) if sys.argv[1:2] == ['pack'] else main(sys.argv[2] if sys.argv[1:2] == ['local'] else None)
