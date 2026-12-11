"""Real values per diagram block for several steps of the "bathroom" rectangle run; writes examples.json."""
import json, sys, math
import numpy as np, torch
sys.path.insert(0, 'grant_experiments/src')
from tablefill.model import StackTableModel, Scales, outline_points, SOURCE_NAMES, TABLE_TYPES, EULER_STEPS
from tablefill.theme import resolve
R = 'kevin_experiments/stacking/runs/t_weighted_strong/'
sf = torch.load(R + 'stack_table_scales.pt', map_location='cpu', weights_only=False)
names = list(sf['class_names'])
scales = Scales(sf['XY_SCALE'], sf['Z_MEAN'], sf['Z_STD'], sf['LOG_SIZE_MEAN'], sf['LOG_SIZE_STD'])
model = StackTableModel(scales, len(names)); model.load_state_dict(torch.load(R + 'stack_table_model.pt', map_location='cpu', weights_only=True)); model.eval()
run = json.load(open('yoko_experiments/demo_ui/demo_gifs/rectangle/rectangle_bathroom_0.json'))
steps = [s for s in run['steps'] if s.get('kind') == 'object']
outline = outline_points(np.array(run['info']['outline']))[None]
theme = resolve('bathroom', names, use_claude=False)
score = torch.tensor(theme.score_vector(names), dtype=torch.float32)
grab = {}
model.scene_encoder.register_forward_pre_hook(lambda m, a, kw: grab.__setitem__('X', (a[0] if a else kw['src']).detach()), with_kwargs=True)
v3 = lambda t: '[' + ', '.join(f'{v:+.2f}' for v in t.flatten()[:3].tolist()) + ', …]'
v4 = lambda t: '[' + ', '.join(f'{v:+.2f}' for v in t.flatten()[:4].tolist()) + ']'
short = lambda n: n.replace('_', ' ')
def odds(p, k=3):
    top = p.topk(k)
    return [(names[i] if i < len(names) else 'stop', float(v)) for v, i in zip(top.values, top.indices)]
out = []
for k in (1, 2, 3):
    boxes = torch.tensor([s['box'] for s in steps[:k]], dtype=torch.float32)
    nxt = steps[k]; c = int(nxt['box'][6]); size = torch.tensor(nxt['box'][3:6])[None]
    torch.manual_seed(k)
    with torch.no_grad():
        scene, pad, sup = model.encode_scene(outline, torch.tensor([SOURCE_NAMES.index('MesaTask')]), torch.tensor([TABLE_TYPES.index('bathroom_vanity')]),
                                             scales.box_to_pose(boxes)[None], boxes[None, :, 6].long(), torch.zeros(1, k, dtype=torch.bool))
        logits = model.class_logits(scene)[0]
        copies = torch.bincount(boxes[:, 6].long(), minlength=len(names)).float()
        tilted = (logits[:-1] + 2.0 * torch.log(score) - 1.5 * copies).softmax(-1)
        ps = model.support_logits(scene, sup, torch.zeros(1, k, dtype=torch.bool), torch.tensor([c]), size)[0].softmax(-1)
        s_idx = nxt['support'] + 1 if nxt['support'] >= 0 else 0
        x = torch.randn(1, 4); x0 = x.clone()
        v0 = model.placement_velocity(scene, pad, sup[:, s_idx], x, torch.zeros(1), torch.tensor([c]), size)
    X = grab['X'][0]; N = X.shape[0]
    sup_names = ['the table'] + [short(steps[j]['name']) for j in range(k)]
    order = ps.argsort(descending=True)[:2].tolist()
    b = nxt['box']
    out.append({
        'n': k,
        'objects': [f"{{'name': '{short(s['name'])}', 'xyz': ({s['box'][0]:+.2f}, {s['box'][1]:+.2f}, {s['box'][2]:+.2f})}}" for s in steps[:k]],
        'X': [f'X: {N}×256', '[' + v3(X[0]) + ',', '  …', ' ' + v3(X[-1]) + ']'],
        'H': [f'H: {N}×256', '[' + v3(scene[0, 0]) + ', …]'],
        'h_q': [f'h_q: {v3(scene[0, -1])}'],
        'logits': ['softmax(ℓ): {' + ', '.join(f"'{short(n)}': {p:.2f}" for n, p in odds(logits.softmax(-1))[:2]) + ', …}'],
        'tilted': ["p′(c): {" + ', '.join(f"'{short(n)}': {p:.2f}" for n, p in odds(tilted)[:2]) + ', …}'],
        'c': [f"c = {c}  # '{short(names[c])}'"],
        'support': ['p(s): {' + ', '.join(f"'{sup_names[j]}': {float(ps[j]):.3f}" for j in order) + ', …}'],
        'h_s': [f"h_s = token of {sup_names[s_idx]}"],
        'x0': [f'x₀ ~ N(0, I): {v4(x0)}'],
        'size': [f"b = ({b[3]:.3f}, {b[4]:.3f}, {b[5]:.3f}) m"],
        'v': [f'v_θ(x₀, 0) = {v4(v0)}'],
        'placed': [f"{{'name': '{short(nxt['name'])}', 'xyz': ({b[0]:+.2f}, {b[1]:+.2f}, {b[2]:+.2f}),", f"  'yaw': {math.degrees(b[7]):.0f}°, 'mesh': '{nxt['model'][:8]}….glb'}}"],
        'dims_cm': [round(v * 100, 1) for v in b[3:6]],
    })
json.dump(out, open(sys.argv[1], 'w'), indent=1, ensure_ascii=False)
print(json.dumps([{k: v for k, v in o.items() if k in ('n', 'logits', 'tilted', 'support', 'placed')} for o in out], ensure_ascii=False, indent=0)[:1600])
