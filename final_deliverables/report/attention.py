"""Per-head attention of the trained model, "bathroom" run step 4 (3 objects placed): last encoder layer's self-attention
and last decoder layer's cross-attention at flow time t = 0.5. Writes attention.json."""
import json, sys
import numpy as np, torch
sys.path.insert(0, 'grant_experiments/src')
from tablefill.model import StackTableModel, Scales, outline_points, SOURCE_NAMES, TABLE_TYPES, EULER_STEPS
torch.backends.mha.set_fastpath_enabled(False)
R = 'kevin_experiments/stacking/runs/t_weighted_strong/'
sf = torch.load(R + 'stack_table_scales.pt', map_location='cpu', weights_only=False)
names = list(sf['class_names'])
scales = Scales(sf['XY_SCALE'], sf['Z_MEAN'], sf['Z_STD'], sf['LOG_SIZE_MEAN'], sf['LOG_SIZE_STD'])
model = StackTableModel(scales, len(names)); model.load_state_dict(torch.load(R + 'stack_table_model.pt', map_location='cpu', weights_only=True)); model.eval()
run = json.load(open('yoko_experiments/demo_ui/demo_gifs/rectangle/rectangle_bathroom_0.json'))
steps = [s for s in run['steps'] if s.get('kind') == 'object']
outline_xy = np.array(run['info']['outline'])
outline = outline_points(outline_xy)[None]
caught = {}
def catch(name, mha):
    forward = mha.forward
    def f(*a, **kw):
        kw['need_weights'], kw['average_attn_weights'] = True, False
        out, w = forward(*a, **kw)
        caught[name] = w.detach()
        return out, w
    mha.forward = f
catch('enc', model.scene_encoder.layers[-1].self_attn)
catch('dec', model.pose_decoder.layers[-1].multihead_attn)
k = 3
boxes = torch.tensor([s['box'] for s in steps[:k]], dtype=torch.float32)
nxt = steps[k]; c = int(nxt['box'][6]); size = torch.tensor(nxt['box'][3:6])[None]
torch.manual_seed(0)
with torch.no_grad():
    scene, pad, sup = model.encode_scene(outline, torch.tensor([SOURCE_NAMES.index('MesaTask')]), torch.tensor([TABLE_TYPES.index('bathroom_vanity')]),
                                         scales.box_to_pose(boxes)[None], boxes[None, :, 6].long(), torch.zeros(1, k, dtype=torch.bool))
    enc = caught['enc'][0]                                   # 8 x N x N
    x = torch.randn(1, 4)
    for step in range(EULER_STEPS):
        model.placement_velocity(scene, pad, sup[:, 0], x, torch.full((1,), step / EULER_STEPS), torch.tensor([c]), size)
        if step == EULER_STEPS // 2:
            dec = caught['dec'][0, :, 0]                      # 8 x N, the placement token's weights
        x = x + model.placement_velocity(scene, pad, sup[:, 0], x, torch.full((1,), step / EULER_STEPS), torch.tensor([c]), size) / EULER_STEPS
    final = scales.placement_to_box(x, size, torch.tensor([c]), torch.zeros(1, 3))[0]
pts = outline[0].numpy() if hasattr(outline[0], 'numpy') else np.array(outline[0])
N = enc.shape[-1]
print('N', N, 'enc', tuple(enc.shape), 'dec', tuple(dec.shape), 'rows sum', float(enc[0, 0].sum()), float(dec[0].sum()))
for h in range(8):
    d = dec[h]; top = d.topk(3)
    print('head', h, 'outline', round(float(d[:64].sum()), 2), 'src/type', round(float(d[64:66].sum()), 2), 'objects', [round(float(v), 2) for v in d[66:66 + k]], 'query', round(float(d[-1]), 2))
json.dump({'N': N, 'k': k, 'outline': np.round(pts, 4).tolist(), 'objects': [{'name': s['name'], 'box': s['box']} for s in steps[:k]],
           'placed': {'name': nxt['name'], 'box': [round(float(v), 4) for v in final.tolist()]},
           'enc': np.round(enc.numpy(), 4).tolist(), 'dec': np.round(dec.numpy(), 4).tolist()}, open(sys.argv[1], 'w'))
