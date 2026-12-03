from base import *
from clean_data import inside, SHAPES, MESA
import copy
from torch.nn.utils import parametrize
S = 'kevin_experiments/cleaning/results/'
STEPS, BATCH = int(os.environ.get('STEPS', 1000)), 32
dev = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
import base
base.LOG_SIZE_MEAN, base.LOG_SIZE_STD = base.LOG_SIZE_MEAN.to(dev), base.LOG_SIZE_STD.to(dev)
data = torch.load(S + 'clean.pt', weights_only=False)
v5_scenes = [s for p in range(4) for s in torch.load(S + f'v5_scenes_{p}.pt')]
def tensors(scenes):
    boxes, n = torch.zeros(len(scenes), 10, 8), torch.zeros(len(scenes), dtype=torch.long)
    for i, (_, b) in enumerate(scenes): boxes[i, :len(b)], n[i] = b[:10], min(len(b), 10)
    return {'boxes': boxes, 'n': n, 'outlines': torch.stack([s[0] for s in scenes])}
held = [i for i in range(48) if i % 4 == 3]
old_train, old_val = tensors([v5_scenes[i] for i in range(48) if i % 4 != 3]), tensors([v5_scenes[i] for i in held])
def batch_of(source, ids, g, flip):
    boxes, n, outlines = source['boxes'][ids].clone(), source['n'][ids], source['outlines'][ids].clone()
    if flip:
        sign = torch.where(torch.rand(len(ids), 1, 2, generator=g) < .5, -1., 1.)
        boxes = torch.cat([boxes[..., :2] * sign, boxes[..., 2:7], boxes[..., 7:] * sign.prod(-1, keepdim=True)], -1); outlines = outlines * sign
    order = torch.rand(len(ids), 10, generator=g).masked_fill(torch.arange(10)[None] >= n[:, None], 9).argsort(1)
    boxes = boxes[torch.arange(len(ids))[:, None], order]
    shown = (torch.rand(len(ids), generator=g) * n).long()          # 0 .. n-1 placed objects; the next one is predicted
    target = boxes[torch.arange(len(ids)), shown]
    pad = torch.arange(10)[None] >= shown[:, None]
    noise, t = torch.randn(len(ids), 4, generator=g), torch.rand(len(ids), generator=g)
    safe = boxes.clone(); safe[..., 3:6] = safe[..., 3:6].clamp_min(0.01)
    return [x.to(dev) for x in (outlines, torch.full((len(ids),), MESA), safe, pad, target, noise, t)]
def predict(m, b):
    outlines, sources, boxes, pad, target, noise, t = b
    poses = box_to_pose(boxes).masked_fill(pad[..., None], 0); classes = boxes[..., 6].long().masked_fill(pad, 0)
    scene, scene_pad = m.encode_scene(outlines, sources, poses, classes, pad)
    truth = torch.cat([target[:, :2] / XY_SCALE, (2 * target[:, 7:]).cos(), (2 * target[:, 7:]).sin()], 1)
    x = (1 - t[:, None]) * noise + t[:, None] * truth
    return m.placement_velocity(scene, scene_pad, x, t, target[:, 6].long(), target[:, 3:6]), truth - noise, m.class_logits(scene)
teacher = TableModel().to(dev); teacher.load_state_dict(torch.load(MODEL_PATH, map_location=dev, weights_only=True)); teacher.eval()
class LoRA(nn.Module):
    def __init__(self, w, r=8):
        super().__init__(); self.a = nn.Parameter(torch.randn(r, w.shape[1], device=w.device) * 0.02); self.b = nn.Parameter(torch.zeros(w.shape[0], r, device=w.device))
    def forward(self, w): return w + self.b @ self.a
def make(arm):
    m = TableModel().to(dev)
    if arm != 'from scratch': m.load_state_dict(teacher.state_dict())
    keep = {'decoder only': ('noisy_placement_input', 'box_size_input', 'flow_time_input', 'pose_decoder', 'velocity_head'), 'last decoder layer': ('pose_decoder.layers.3', 'pose_decoder.norm', 'velocity_head'), 'output layer only': ('velocity_head',)}.get(arm)
    lr = 1e-4
    if arm == 'all weights, 10x smaller steps': lr = 1e-5
    if keep:
        for k, p in m.named_parameters(): p.requires_grad_(k.startswith(keep))
    if arm == 'small add-on (LoRA)':
        for p in m.parameters(): p.requires_grad_(False)
        for mod in [x for x in m.pose_decoder.modules()] + [x for x in m.scene_encoder.modules()]:
            if isinstance(mod, nn.Linear) and not isinstance(mod, nn.modules.linear.NonDynamicallyQuantizableLinear): parametrize.register_parametrization(mod, 'weight', LoRA(mod.weight))
            if isinstance(mod, nn.MultiheadAttention): parametrize.register_parametrization(mod, 'in_proj_weight', LoRA(mod.in_proj_weight))
        lr = 5e-4
    return m, lr
@torch.no_grad()
def losses(m, source, reps):
    m.eval(); clean, gap, kl = [], [], []
    for r in range(reps):
        for s in range(0, len(source['n']), 60):
            b = batch_of(source, torch.arange(s, min(s + 60, len(source['n']))), torch.Generator().manual_seed(r * 1000 + s), False)
            v, u, logits = predict(m, b); v0, _, l0 = predict(teacher, b)
            clean.append(((v - u) ** 2).mean().item()); gap.append(((v - v0) ** 2).mean().item())
            kl.append((l0.softmax(-1) * (l0.log_softmax(-1) - logits.log_softmax(-1))).sum(-1).mean().item())
    return np.mean(clean), np.mean(gap), np.mean(kl)
@torch.no_grad()
def rebuild(m, ids, seed=0):
    """Empty surface, largest object first, one sample each, no collision push, no choosing: the model alone."""
    m.eval(); g = torch.Generator().manual_seed(seed); rows = []
    boxes, n, outlines = data['val']['boxes'][ids], data['val']['n'][ids], data['val']['outlines'][ids].to(dev)
    order = boxes[..., 3:5].prod(-1).masked_fill(torch.arange(10)[None] >= n[:, None], -1).argsort(1, descending=True)
    boxes = boxes[torch.arange(len(ids))[:, None], order].to(dev); placed = boxes.clone(); placed[..., 3:6].clamp_(min=.01)
    for k in range(int(n.max())):
        pad = torch.arange(10, device=dev)[None].expand(len(ids), -1) >= k
        scene, sp = m.encode_scene(outlines, torch.full((len(ids),), MESA, device=dev), box_to_pose(placed).masked_fill(pad[..., None], 0), placed[..., 6].long().masked_fill(pad, 0), pad)
        x = torch.randn(len(ids), 4, generator=g).to(dev); size, cls = boxes[:, k, 3:6].clamp_min(.01), boxes[:, k, 6].long()
        for s in range(EULER_STEPS): x = x + m.placement_velocity(scene, sp, x, torch.full((len(ids),), s / EULER_STEPS, device=dev), cls, size) / EULER_STEPS
        placed[:, k] = placement_to_box(x, size, cls)
    for i, b in enumerate(placed.cpu()): rows.append(b[:n[i]])
    return rows
def score(rows, ids):
    angle, hit, off, compact = [], [], [], []
    for i, b in zip(ids.tolist(), rows):
        angle += (((b[:, 7] + math.pi / 4) % (math.pi / 2) - math.pi / 4).abs() * 180 / math.pi).tolist()
        for j in range(len(b) - 1): hit += (overlap_depth(b[j:j + 1], b[None, j + 1:])[0] * XY_SCALE > .005).float().tolist()
        off += (~inside(b.numpy(), data['val']['corners'][i])).tolist()
        c = box_footprint_corners(b).reshape(-1, 2); compact.append((b[:, 3:5].prod(1).sum() / (c.amax(0) - c.amin(0)).prod()).item())
    return dict(angle=np.mean(angle), colliding_pairs=np.mean(hit), off_surface=np.mean(off), compact=np.mean(compact))
ids = torch.arange(300)[data['val']['n'] >= 3]
goal = [data['val']['boxes'][i, :data['val']['n'][i]] for i in ids]
res = {'clean layouts (the goal)': score(goal, ids)}
ARMS = ['v5 unchanged', 'from scratch', 'all weights', 'all weights, 10x smaller steps', 'decoder only', 'last decoder layer', 'output layer only', 'small add-on (LoRA)', 'all weights + remember v5']
for arm in (os.environ['ARMS'].split('|') if 'ARMS' in os.environ else ARMS):
    torch.manual_seed(0); m, lr = make(arm); params = [p for p in m.parameters() if p.requires_grad]; t0 = time.time()
    if arm != 'v5 unchanged':
        opt = torch.optim.AdamW(params, lr=lr); g = torch.Generator().manual_seed(7); m.train()
        for step in range(STEPS):
            for q in opt.param_groups: q['lr'] = lr * min(1, (step + 1) / 50) * (0.05 + 0.95 * (1 + math.cos(math.pi * step / STEPS)) / 2)
            v, u, _ = predict(m, batch_of(data['train'], torch.randint(6000, (BATCH,), generator=g), g, True)); loss = ((v - u) ** 2).mean()
            if arm == 'all weights + remember v5':
                b = batch_of(old_train, torch.randint(36, (BATCH,), generator=g), g, True); v, _, l = predict(m, b)
                with torch.no_grad(): v0, _, l0 = predict(teacher, b)
                loss = loss + ((v - v0) ** 2).mean() + (l0.softmax(-1) * (l0.log_softmax(-1) - l.log_softmax(-1))).sum(-1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 1.); opt.step()
    lc = losses(m, data['val'], 2)[0]; _, gap, kl = losses(m, old_val, 10)
    res[arm] = dict(trained_share=0 if arm == 'v5 unchanged' else sum(p.numel() for p in params) / 9166282, minutes=(time.time() - t0) / 60, clean_loss=lc, placement_change_on_v5_scenes=gap, class_change_on_v5_scenes=kl, **score(rebuild(m, ids), ids))
    print(arm, {k: round(float(v), 4) for k, v in res[arm].items()}, flush=True)
    torch.save({k: v for k, v in m.state_dict().items()}, S + 'arm_' + ''.join(c if c.isalnum() else '_' for c in arm) + '.pt') if arm in ('all weights', 'all weights + remember v5', 'decoder only') else None
    json.dump({k: {a: float(b) for a, b in v.items()} for k, v in res.items()}, open(S + os.environ.get('OUT', 'pilot.json'), 'w'), indent=1)
print('goal', {k: round(float(v), 3) for k, v in res['clean layouts (the goal)'].items()})
