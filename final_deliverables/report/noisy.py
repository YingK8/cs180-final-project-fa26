"""Where the noisy placement x_t sits during sampling: 300 noise draws for object 4 of the "bathroom" run, integrated with
the trained decoder (50 Euler steps); records (x, y) on the table at t = 0, 0.25, 0.5, 0.75, 1. Writes noisy.json."""
import json, sys
import numpy as np, torch
sys.path.insert(0, 'grant_experiments/src')
from tablefill.model import StackTableModel, Scales, outline_points, SOURCE_NAMES, TABLE_TYPES, EULER_STEPS
R = 'kevin_experiments/stacking/runs/t_weighted_strong/'
sf = torch.load(R + 'stack_table_scales.pt', map_location='cpu', weights_only=False)
names = list(sf['class_names'])
scales = Scales(sf['XY_SCALE'], sf['Z_MEAN'], sf['Z_STD'], sf['LOG_SIZE_MEAN'], sf['LOG_SIZE_STD'])
model = StackTableModel(scales, len(names)); model.load_state_dict(torch.load(R + 'stack_table_model.pt', map_location='cpu', weights_only=True)); model.eval()
run = json.load(open('yoko_experiments/demo_ui/demo_gifs/rectangle/rectangle_bathroom_0.json'))
steps = [s for s in run['steps'] if s.get('kind') == 'object']
outline = outline_points(np.array(run['info']['outline']))[None]
k, B = 3, 300
boxes = torch.tensor([s['box'] for s in steps[:k]], dtype=torch.float32)
nxt = steps[k]; c = int(nxt['box'][6]); size = torch.tensor(nxt['box'][3:6])[None].expand(B, 3)
torch.manual_seed(0)
keep = {0, EULER_STEPS // 4, EULER_STEPS // 2, 3 * EULER_STEPS // 4, EULER_STEPS}
with torch.no_grad():
    scene, pad, sup = model.encode_scene(outline, torch.tensor([SOURCE_NAMES.index('MesaTask')]), torch.tensor([TABLE_TYPES.index('bathroom_vanity')]),
                                         scales.box_to_pose(boxes)[None], boxes[None, :, 6].long(), torch.zeros(1, k, dtype=torch.bool))
    scene, pad, h_s = scene.expand(B, -1, -1), pad.expand(B, -1), sup[:, 0].expand(B, -1)   # support: the table
    x, out = torch.randn(B, 4), {}
    for step in range(EULER_STEPS + 1):
        if step in keep:
            out[f'{step / EULER_STEPS:.2f}'] = np.round((x[:, :2] * scales.XY_SCALE).numpy(), 4).tolist()
        if step < EULER_STEPS:
            x = x + model.placement_velocity(scene, pad, h_s, x, torch.full((B,), step / EULER_STEPS), torch.full((B,), c), size) / EULER_STEPS
print({t: np.round(np.std(v, 0), 3).tolist() for t, v in out.items()}, 'logged', nxt['box'][:2])
json.dump({'name': nxt['name'], 'outline': np.round(np.array(run['info']['outline']), 4).tolist(), 'objects': [s['box'] for s in steps[:k]],
           'logged': nxt['box'][:2], 'xy': out}, open(sys.argv[1], 'w'))
