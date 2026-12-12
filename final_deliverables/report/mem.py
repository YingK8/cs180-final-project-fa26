"""Peak memory of one model step on CPU: encoder on 1 table, decoder on 32 draws x 50 Euler steps (the demo's settings)."""
import resource, sys, json
import numpy as np, torch
def rss_mb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20   # macOS reports bytes
sys.path.insert(0, 'grant_experiments/src')
from tablefill.model import StackTableModel, Scales, outline_points, SOURCE_NAMES, TABLE_TYPES, EULER_STEPS
base = rss_mb()
R = 'kevin_experiments/stacking/runs/t_weighted_strong/'
sf = torch.load(R + 'stack_table_scales.pt', map_location='cpu', weights_only=False)
scales = Scales(sf['XY_SCALE'], sf['Z_MEAN'], sf['Z_STD'], sf['LOG_SIZE_MEAN'], sf['LOG_SIZE_STD'])
model = StackTableModel(scales, len(sf['class_names'])); model.load_state_dict(torch.load(R + 'stack_table_model.pt', map_location='cpu', weights_only=True)); model.eval()
loaded = rss_mb()
run = json.load(open('yoko_experiments/demo_ui/demo_gifs/rectangle/rectangle_bathroom_0.json'))
steps = [s for s in run['steps'] if s.get('kind') == 'object']
k, B = 30, 32
boxes = torch.tensor([s['box'] for s in steps[:k]], dtype=torch.float32)
with torch.no_grad():
    scene, pad, sup = model.encode_scene(outline_points(np.array(run['info']['outline']))[None], torch.tensor([SOURCE_NAMES.index('MesaTask')]),
                                         torch.tensor([TABLE_TYPES.index('bathroom_vanity')]), scales.box_to_pose(boxes)[None], boxes[None, :, 6].long(), torch.zeros(1, k, dtype=torch.bool))
    x = torch.randn(B, 4); c = torch.full((B,), int(steps[k]['box'][6])); size = torch.tensor(steps[k]['box'][3:6])[None].expand(B, 3)
    for i in range(EULER_STEPS):
        x = x + model.placement_velocity(scene.expand(B, -1, -1), pad.expand(B, -1), sup[:, 0].expand(B, -1), x, torch.full((B,), i / EULER_STEPS), c, size) / EULER_STEPS
params = sum(p.numel() for p in model.parameters())
print(f'params {params/1e6:.2f}M = {params*4/2**20:.1f} MiB fp32; peak RSS: python+torch {base:.0f} MiB, +model {loaded:.0f} MiB, after a 30-object step {rss_mb():.0f} MiB')
