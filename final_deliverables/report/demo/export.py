"""Everything the report's "Try it" section needs to fill a table in the browser, written next to this file:

  encode.onnx, support.onnx, velocity.onnx   Kevin's stacking model (run t_weighted_strong), weights stored as fp16
  data.json                                  class names, normalisation constants, each class's mesh and size, saved themes
  meshes/<uid>.glb                           one 3D model per class: PICKS where chosen by eye, else the smallest file among
                                             the typically sized ones; classes in DROP get none and are never placed
                                             (both chosen from contact sheets of every candidate, 2026-12-11)

Run once from the repo root (needs node for npx, which compresses the meshes with gltf-transform):
  uv run --project grant_experiments --with onnx --with onnxruntime python final_deliverables/report/demo/export.py
The model code is read from the demo-ui-yoko branch (this checkout has only its __pycache__). The ONNX graphs are checked
against torch on random inputs before anything is written.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from onnx import helper, numpy_helper

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]
RUN = REPO / '.kaggle-outputs/stack-table-t-weighted-strong/stacktable'
SIZE_BANK = REPO.parent / 'final_kevin_experiments/.kaggle-outputs/table_ar_v5_scales/v5_scales.pt'
MESHES = REPO / 'grant_experiments/assets/meshes'
THEMES_COMMIT = '492bbaf'
MODEL_SIZE_RANGE = (20, 70)  # as fill.MODEL_SIZE_RANGE: percentiles of real volume a 3D model's size must fall in
MESATASK = 3                 # index in SOURCE_NAMES
# meshes picked by eye where the default one reads badly (an unreadable laptop lid, a cupcake for "cake")
PICKS = {
    'laptop': 'a86a3018defd44a28bceca44be216723',   # stickers; 8018f263 (stickers too) flickered: overlapping decal faces
    'cellular_telephone': 'e893e916a18e41cda830073fb94ad0d5', 'notepad': 'cee4802cafe3483c9d72f27d6f3e06d1',   # the defaults flickered (duplicate faces)
    'laptop_computer': '8ac16bda501c4bcc8ba93ac3eb63a8e1',
    'book': '81b2805c028f422f9b6beee1fe86af42', 'alarm_clock': '4c820629af294e50af725ad1f5f01cb0',
    'coffee_maker': 'fd10645b800248cab0dba99d372bc43a', 'lamp': '1198ef61edb04eaeadc0ed22541f0796',
    'bouquet': '06bbbb56-6c6c-4ae9-9041-24a0c2f40a95', 'plant': 'c926cea98b1a461c95232fccd0c62133',
    'cake': '3abfab02e5d645d6a1409c7bc0567fb1', 'teapot': '9a8e3464238c484f9f88df75a52a3b53',
    'mug': '7c9e859d68f241b8a86ee9ed4c427e32', 'vegetable': 'aef570243a09466e818dd97d27cbd9dc',
    'camera': '5307c0b7622e479db9112f75835b91ee', 'clock': 'b01c06636ed24d55b39e8254ee3c4600',
}
# classes left out: their mesh is a plain slab or blob, a near-duplicate of a better one, or not recognisable
DROP = {
    'ball', 'block', 'book_stack', 'bottle', 'bouquet_of_pampas_grass', 'box', 'candleholder', 'card', 'case', 'charger',
    'container', 'container-industrial', 'cosmetic_compact', 'cylinder', 'eraser', 'fabric', 'faucet', 'folder', 'frame',
    'glasses', 'hat', 'keyboard', 'kitchen', 'kitchen-appliance,_electric_tea_kettle', 'kitchen_towel', 'kitchen_utensil',
    'microwave', 'nut', 'office', 'paintbrush', 'phone', 'picture_frame', 'remote_control', 'saucepan', 'scale', 'screen',
    'shelf', 'spatula', 'speaker', 'storage', 'tray', 'usb', 'window', 'writing_instrument',
}

source = tempfile.mkdtemp()
(Path(source) / 'model.py').write_text(subprocess.run(
    ['git', 'show', 'origin/demo-ui-yoko:grant_experiments/src/tablefill/model.py'], cwd=REPO, capture_output=True, text=True, check=True).stdout)
sys.path.insert(0, source)
import model as M  # noqa: E402

scales_file = torch.load(RUN / 'stack_table_scales.pt', weights_only=False)
names = list(scales_file['class_names'])
scales = M.Scales(scales_file['XY_SCALE'], scales_file['Z_MEAN'], scales_file['Z_STD'], scales_file['LOG_SIZE_MEAN'], scales_file['LOG_SIZE_STD'])
net = M.StackTableModel(scales, len(names))
net.load_state_dict(torch.load(RUN / 'stack_table_model.pt', map_location='cpu', weights_only=True))
net.requires_grad_(False)
net.train()  # dropout is 0, so this only turns off the fused fast path, which ONNX cannot export


class Wrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = net  # a submodule, so the tracer exports its weights as weights


class Encode(Wrapper):
    """Placed boxes (1, n, 8) in the table frame -> scene tokens, the type picker's logits and the support tokens."""
    def forward(self, outline, source, table_type, boxes, padding):
        scene, _, support_tokens = net.encode_scene(outline, source, table_type, scales.box_to_pose(boxes), boxes[..., 6].long(), padding)
        return scene, net.class_logits(scene), support_tokens


class Support(Wrapper):
    def forward(self, scene, support_tokens, padding, next_class, size):
        return net.support_logits(scene, support_tokens, padding, next_class, size)


class Velocity(Wrapper):
    """One Euler step's velocity for a batch of draws, all for the same scene, support, class and size.

    model.placement_velocity with the draws as one sequence of queries instead of a batch: a diagonal mask keeps each
    draw's self-attention to itself (as with its one token alone), and the scene is attended to once, not once per draw."""
    def __init__(self, draws):
        super().__init__()
        self.register_buffer('alone', ~torch.eye(draws, dtype=torch.bool))   # a constant in the graph (ONNX has no bool EyeLike)

    def forward(self, scene, scene_padding, chosen_support, placements, t, next_class, size):
        draws = placements.shape[0]
        features = torch.cat([M.fourier_features(placements[..., :2]), placements[..., 2:]], -1)
        query = (net.noisy_placement_input(features) + net.box_size_input(scales.normalised_log_size(size))
                 + net.flow_time_input(M.flow_time_features(t.expand(draws))) + net.class_embedding(next_class) + net.support_input(chosen_support))
        return net.velocity_head(net.pose_decoder(query[None], scene, tgt_mask=self.alone, memory_key_padding_mask=scene_padding)[0])


def half_weights(path):
    """Large float initializers stored as fp16 and cast back to fp32 on load: half the download, fp32 maths."""
    graph = onnx.load(path)
    casts = []
    for init in list(graph.graph.initializer):
        if init.data_type != onnx.TensorProto.FLOAT or np.prod(init.dims) < 1024:
            continue
        half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + '_fp16')
        graph.graph.initializer.remove(init)
        graph.graph.initializer.append(half)
        casts.append(helper.make_node('Cast', [half.name], [init.name], to=onnx.TensorProto.FLOAT))
    nodes = casts + list(graph.graph.node)
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    onnx.save(graph, path)


# Fixed shapes (the exporter bakes sequence lengths into attention's reshapes): SLOTS placed objects, the unused ones
# masked, and DRAWS proposals. The check below runs ONNX on a padded scene and torch on the same scene unpadded.
SLOTS, DRAWS = 25, 16
real = torch.tensor([[0.1, 0.05, 0.05, 0.2, 0.2, 0.1, 5, 0.3], [-0.2, 0.1, 0.03, 0.1, 0.08, 0.06, 12, 1.0]])
boxes = torch.zeros(1, SLOTS, 8)
boxes[..., 3:6] = 0.1                               # unused slots: any size that has a log
boxes[0, :len(real)] = real
padding = (torch.arange(SLOTS) >= len(real))[None]
scene_padding = torch.cat([torch.zeros(1, M.OUTLINE_POINTS + 2, dtype=torch.bool), padding, torch.zeros(1, 1, dtype=torch.bool)], 1)
outline = M.outline_points(torch.tensor([[-0.6, -0.4], [0.6, -0.4], [0.6, 0.4], [-0.6, 0.4]]))[None]
table = (torch.tensor([MESATASK]), torch.tensor([6]))
size, next_class, placements, t = torch.tensor([[0.1, 0.08, 0.06]]), torch.tensor([7]), torch.randn(DRAWS, 4), torch.tensor([0.3])
with torch.no_grad():
    scene, _, support_tokens = Encode()(outline, *table, boxes, padding)
    unpadded = Encode()(outline, *table, real[None], torch.zeros(1, len(real), dtype=torch.bool))
    expected = {'encode': [unpadded[1]],
                'support': [Support()(unpadded[0], unpadded[2], torch.zeros(1, len(real), dtype=torch.bool), next_class, size)],
                'velocity': [Velocity(DRAWS)(unpadded[0], scene_padding[:, :M.OUTLINE_POINTS + 2 + len(real) + 1] & False, unpadded[2][:, 1],
                                        placements, t, next_class, size)]}
graphs = {
    'encode': (Encode(), (outline, *table, boxes, padding), ['outline', 'source', 'table_type', 'boxes', 'padding'],
               ['scene', 'class_logits', 'support_tokens'], lambda got: [got[1]]),
    'support': (Support(), (scene, support_tokens, padding, next_class, size), ['scene', 'support_tokens', 'padding', 'next_class', 'size'],
                ['support_logits'], lambda got: [got[0][:, :1 + len(real)]]),
    'velocity': (Velocity(DRAWS), (scene, scene_padding, support_tokens[:, 1], placements, t, next_class, size),
                 ['scene', 'scene_padding', 'chosen_support', 'placements', 't', 'next_class', 'size'], ['velocity'], lambda got: got),
}
for name, (module, args, input_names, output_names, compared) in graphs.items():
    path = OUT / f'{name}.onnx'
    torch.onnx.export(module, args, path, input_names=input_names, output_names=output_names, opset_version=17, dynamo=False,
                      training=torch.onnx.TrainingMode.PRESERVE)
    half_weights(path)
    got = compared(onnxruntime.InferenceSession(path).run(None, {k: v.numpy() for k, v in zip(input_names, args)}))
    for e, g in zip(expected[name], got):        # fp16 weights: allow 2% of the output's range
        error = np.abs(e.numpy() - g).max() / max(1.0, np.abs(e.numpy()).max())
        assert error < 2e-2, f'{name}: ONNX differs from torch by {error}'
    print(f'{name}.onnx {path.stat().st_size / 1e6:.1f} MB, matches torch ({error:.4f})')

# each class's mesh: among its library models of a typical size (as fill.class_sizes), the smallest file
bank = torch.load(SIZE_BANK, map_location='cpu', weights_only=False)
assert list(bank['class_names']) == names
bank_boxes, bank_sources = bank['size_bank_boxes'].float().numpy(), bank['size_bank_sources'].long().numpy()
library = json.loads((MESHES / 'library.json').read_text())
archive = zipfile.ZipFile(MESHES / 'meshes.zip')
file_size = {info.filename.rsplit('/', 1)[-1][:-4]: info.file_size for info in archive.infolist()}
meshes_out = OUT / 'meshes'
shutil.rmtree(meshes_out, ignore_errors=True)
meshes_out.mkdir()
classes = []
for c, name in enumerate(names):
    rows = bank_boxes[:, 6].astype(int) == c
    same = rows & (bank_sources == MESATASK)
    sizes = bank_boxes[same if same.any() else rows, 3:6]
    models = [m for m in library.get(name, []) if m['uid'] in file_size and min(m['size']) > 0.003]
    if len(sizes) >= 10 and models:
        typical = np.percentile(sizes.prod(1), MODEL_SIZE_RANGE)
        volume = np.array([np.prod(m['size']) for m in models])
        in_range = [m for m, v in zip(models, volume) if typical[0] <= v <= typical[1]]
        models = in_range or [models[int(np.abs(np.log(volume / np.sqrt(typical.prod()))).argmin())]]
    if name in PICKS:
        models = [m for m in library[name] if m['uid'] == PICKS[name]]
    if not models or name in DROP:
        classes.append(None)
        continue
    chosen = min(models, key=lambda m: file_size[m['uid']])
    (meshes_out / f"{chosen['uid']}.glb").write_bytes(archive.read(next(i for i in archive.namelist() if i.endswith(chosen['uid'] + '.glb'))))
    classes.append({'uid': chosen['uid'], 'size': [round(s, 4) for s in chosen['size']]})

themes = json.loads(subprocess.run(['git', 'show', f'{THEMES_COMMIT}:grant_experiments/themes.json'], cwd=REPO, capture_output=True, text=True, check=True).stdout)
data = {
    'class_names': names, 'slots': SLOTS, 'draws': DRAWS, 'table_types': M.TABLE_TYPES, 'outline_points': M.OUTLINE_POINTS, 'euler_steps': M.EULER_STEPS,
    'scales': {'xy': scales.XY_SCALE, 'z_mean': scales.Z_MEAN, 'z_std': scales.Z_STD},
    'classes': classes,
    'themes': {k: {'table_type': v.get('table_type', 'unknown'), 'scores': v.get('scores', {}), 'required': v.get('required', []),
                   'excluded': v.get('excluded', [])} for k, v in sorted(themes.items())},
}
(OUT / 'data.json').write_text(json.dumps(data, separators=(',', ':')))
# meshes compressed for the web (meshopt geometry, WebP textures at most 512 px): 14.4 MB -> 3.1 MB; try.js decodes them
for glb in sorted(meshes_out.iterdir()):
    subprocess.run(['npx', '-y', '@gltf-transform/cli@4.5.1', 'optimize', str(glb), str(glb), '--compress', 'meshopt',
                    '--texture-compress', 'webp', '--texture-size', '512'], check=True, capture_output=True)
mesh_mb = sum(p.stat().st_size for p in meshes_out.iterdir()) / 1e6
print(f'{sum(c is not None for c in classes)} of {len(names)} classes have a mesh ({mesh_mb:.1f} MB); {len(themes)} themes')
