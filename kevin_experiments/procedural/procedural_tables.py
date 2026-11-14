"""Procedural table scenes from pretrained models, no training.

semantic tree -> rule-based layout on any table outline -> Point-E shape per object class
-> PointGPT (ModelNet40 classifier) checks that every placed object reads as its class.

Usage (from the repo root): .venv/bin/python kevin_experiments/procedural/procedural_tables.py
The first run generates and caches 2 Point-E shapes per class (a few minutes per class on an M1 CPU).
"""
import math, os, random
from pathlib import Path

import certifi
os.environ.setdefault('SSL_CERT_FILE', certifi.where())   # python.org Python on macOS ships without CA certs
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.path import Path as Polygon
from scipy.spatial import ConvexHull
from PIL import Image

OUT = Path('kevin_experiments/procedural/results')
SHAPES = OUT / 'shapes'
CACHE = os.path.expanduser('~/.cache/point_e')            # Point-E + CLIP weights, outside the repo
NT = 256                                                  # outline points per table (as in table_fill_fm)
SEED = 180

# ---------------------------------------------------------------- semantic tree
# class -> (Point-E prompt, size prior (w, d, h) in metres, ModelNet40 class or None)
CLASSES = {
    'monitor':  ('a computer monitor',     (0.55, 0.20, 0.40), 'monitor'),
    'keyboard': ('a computer keyboard',    (0.45, 0.15, 0.04), 'keyboard'),
    'mouse':    ('a computer mouse',       (0.07, 0.11, 0.04), None),
    'laptop':   ('an open laptop',         (0.34, 0.24, 0.22), 'laptop'),
    'lamp':     ('a desk lamp',            (0.18, 0.18, 0.45), 'lamp'),
    'plant':    ('a small potted plant',   (0.18, 0.18, 0.30), 'plant'),
    'cup':      ('a coffee mug',           (0.09, 0.09, 0.10), 'cup'),
    'bottle':   ('a water bottle',         (0.07, 0.07, 0.24), 'bottle'),
    'bowl':     ('a bowl',                 (0.20, 0.20, 0.08), 'bowl'),
    'vase':     ('a flower vase',          (0.14, 0.14, 0.30), 'vase'),
    'plate':    ('a dinner plate',         (0.26, 0.26, 0.03), None),
    'books':    ('a stack of books',       (0.22, 0.16, 0.12), None),
}
# table type -> groups: (group, min count, max count, alternatives (class, placement rule))
TREE = {
    'desk':   [('workstation', 1, 1, [('monitor', 'back'), ('laptop', 'back')]),
               ('input',       1, 1, [('keyboard', 'front')]),
               ('input',       1, 1, [('mouse', 'right_of keyboard')]),
               ('drink',       0, 2, [('cup', 'front_corner'), ('bottle', 'front_corner')]),
               ('decor',       0, 2, [('plant', 'back_corner'), ('lamp', 'back_corner')])],
    'dining': [('place setting', 1, 1, [('plate', 'settings')]),
               ('centre',      1, 1, [('vase', 'center'), ('bowl', 'center')])],
    'coffee': [('centre',      1, 1, [('vase', 'center'), ('plant', 'center'), ('bowl', 'center')]),
               ('extras',      1, 3, [('books', 'random'), ('cup', 'random')])],
}
CORNER = {'back': (0, 1), 'front': (0, -1), 'front_corner': (1, -1), 'back_corner': (1, 1), 'center': (0, 0)}
PALETTE = plt.get_cmap('tab10').colors + plt.get_cmap('Dark2').colors
COLOR = {c: np.array(PALETTE[i]) for i, c in enumerate(CLASSES)}


def outline(top, k=NT):  # copied verbatim from table_fill_fm.ipynb (data cell)
    """(M >= 3, 3) table-top points -> (k, 3) points evenly spaced along the convex hull of their xy,
    at their median height. Any 3+ corners work too, e.g. the 4 corners of a rectangle."""
    # ponytail: convex hull, so an L-shaped desk becomes a triangle-ish blob; use an alpha shape if those matter
    top = torch.as_tensor(top, dtype=torch.float32)
    v = top[ConvexHull(top[:, :2].numpy()).vertices, :2]               # polygon corners, in order
    seg = v.roll(-1, 0) - v
    cum = torch.cat([torch.zeros(1), seg.norm(dim=1).cumsum(0)])        # arc length at each corner
    s = torch.arange(k) * (cum[-1] / k)                                 # k evenly spaced arc lengths
    i = (torch.searchsorted(cum, s, right=True) - 1).clamp(max=len(v) - 1)
    xy = v[i] + seg[i] * ((s - cum[i]) / (cum[i + 1] - cum[i]))[:, None]
    return torch.cat([xy, top[:, 2].median().expand(k, 1)], 1)


def table_frame(o):
    """(K, 3) outline -> centre (2,), axes R (2, 2) with rows u (long) and v (short), half extents (2,)."""
    xy = o[:, :2]
    c = xy.mean(0)
    R = torch.linalg.eigh((xy - c).T @ (xy - c))[1].flip(1).T
    return c, R, ((xy - c) @ R.T).abs().amax(0)


def sample_tree(kind, o, rng):
    """Expand TREE[kind] into a list of items {group, cls, rule}. 'settings' becomes one plate + cup per
    seat, spaced along the table edge (number of seats from the perimeter)."""
    items = []
    for group, lo_, hi_, alts in TREE[kind]:
        for _ in range(rng.randint(lo_, hi_)):
            cls, rule = rng.choice(alts)
            if rule != 'settings':
                items.append(dict(group=group, cls=cls, rule=rule))
                continue
            c, R, _ = table_frame(o)
            perim = (o[:, :2] - o[:, :2].roll(-1, 0)).norm(dim=1).sum().item()
            for p in outline(o, int(np.clip(perim / 0.8, 2, 8)))[:, :2]:     # seats along the edge
                r = p - c
                for name, inset, turn in [('plate', 0.2, 0.0), ('cup', 0.24, 0.22)]:
                    a = turn / max(r.norm().item() - inset, 0.1)             # cup a little to the side
                    q = (r * (1 - inset / r.norm())) @ torch.tensor([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
                    items.append(dict(group=group, cls=name, rule=tuple((q @ R.T).tolist())))
    return items


def layout(o, items, rng, jitter=0.04, tries=50, gap=0.02):
    """Place items (each with footprint w, d in m, aligned with the table axes) on outline o.
    Fills in u, v (table frame). Rejection sampling: inside the polygon, no overlaps; the target is
    pulled 5% towards the centre per failed try. Items that never fit are dropped. -> placed items."""
    c, R, h = table_frame(o)
    poly = Polygon(o[:, :2].numpy())
    placed = []

    def fits(u, v, w, d):
        box = torch.tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * torch.tensor([w / 2 + gap, d / 2 + gap])
        if not poly.contains_points(((box + torch.tensor([u, v])) @ R + c).numpy()).all():
            return False
        return all(abs(u - p['u']) > (w + p['w']) / 2 + gap or abs(v - p['v']) > (d + p['d']) / 2 + gap for p in placed)

    for it in items:
        w, d, rule = it['w'], it['d'], it['rule']
        if isinstance(rule, tuple):
            tu, tv = rule
        elif rule.startswith('right_of'):
            anchor = next((p for p in placed if p['cls'] == rule.split()[1]), None)
            if anchor is None:
                continue
            tu, tv = anchor['u'] + anchor['w'] / 2 + w / 2 + 0.06, anchor['v']
        elif rule == 'random':
            tu, tv = rng.uniform(-1, 1) * h[0].item(), rng.uniform(-1, 1) * h[1].item()
        else:
            su, sv = CORNER[rule]
            su *= rng.choice([-1, 1])
            tu, tv = su * (h[0].item() - w / 2 - 0.05), sv * (h[1].item() - d / 2 - 0.05)
        for k in range(tries):
            u, v = tu * 0.95 ** k + rng.gauss(0, jitter), tv * 0.95 ** k + rng.gauss(0, jitter)
            if fits(u, v, w, d):
                placed.append(dict(it, u=u, v=v))
                break
    return placed


def show_tree(kind, placed):
    groups = {}
    for p in placed:
        groups.setdefault(p['group'], []).append(f"{p['cls']}({p['rule'] if isinstance(p['rule'], str) else 'seat'})")
    return '\n'.join([kind] + [f"  {'└' if i == len(groups) - 1 else '├'}─ {g}: {', '.join(v)}" for i, (g, v) in enumerate(groups.items())])


# ---------------------------------------------------------------- shapes (Point-E) and placement
def point_e_shapes(k=2):
    """Generate and cache k Point-E shapes per class -> {cls: (k, 1024, 3) xyz, z up}.
    ponytail: base model only (1024 points), no 4096-point upsampler, which is ~5x the cost on CPU (MPS fails:
    Point-E's diffusion uses float64). Add 'upsample' back if denser shapes matter."""
    SHAPES.mkdir(parents=True, exist_ok=True)
    missing = [c for c in CLASSES if not (SHAPES / f'{c}.pt').exists()]
    if missing:
        import point_e.models.download as dl, point_e.models.pretrained_clip as pc
        dl.default_cache_dir = pc.default_cache_dir = lambda: CACHE   # CLIP would otherwise land in the cwd
        from point_e.diffusion.configs import DIFFUSION_CONFIGS, diffusion_from_config
        from point_e.diffusion.sampler import PointCloudSampler
        from point_e.models.configs import MODEL_CONFIGS, model_from_config
        dev = torch.device('cpu')
        n = 'base40M-textvec'
        m = model_from_config(MODEL_CONFIGS[n], dev); m.eval()
        m.load_state_dict(dl.load_checkpoint(n, dev, cache_dir=CACHE))
        sampler = PointCloudSampler(device=dev, models=[m], diffusions=[diffusion_from_config(DIFFUSION_CONFIGS[n])],
                                    num_points=[1024], aux_channels=['R', 'G', 'B'], guidance_scale=[3.0],
                                    use_karras=[True], karras_steps=[64], sigma_min=[1e-3], sigma_max=[120], s_churn=[3],
                                    model_kwargs_key_filter=('texts',))
        for c in missing:
            print(f'Point-E: {c!r} ...', flush=True)
            for x in sampler.sample_batch_progressive(batch_size=k, model_kwargs=dict(texts=[CLASSES[c][0]] * k)):
                out = x
            pcs = sampler.output_to_point_clouds(out)
            torch.save({'xyz': torch.stack([torch.tensor(p.coords) for p in pcs]).float(),
                        'rgb': torch.stack([torch.tensor(np.stack([p.channels[ch] for ch in 'RGB'], -1)) for p in pcs]).float()},
                       SHAPES / f'{c}.pt')
    return {c: torch.load(SHAPES / f'{c}.pt')['xyz'] for c in CLASSES}


def normalise(p):
    """(N, 3) shape, z up -> long horizontal axis along x, centred in xy, resting on z = 0."""
    xy = p[:, :2] - p[:, :2].mean(0)
    R = torch.linalg.eigh(xy.T @ xy)[1].flip(1).T
    p = torch.cat([xy @ R.T, p[:, 2:]], 1)
    return p - torch.cat([(p[:, :2].amin(0) + p[:, :2].amax(0)) / 2, p[:, 2:].amin(0)])


def size_items(items, shapes, rng):
    """Pick a shape variant per item and scale it uniformly (aspect kept) to fit its size prior x U(0.85, 1.15).
    Sets pts (object frame) and footprint w, d."""
    for it in items:
        p = normalise(shapes[it['cls']][rng.randrange(len(shapes[it['cls']]))])
        size = torch.tensor(CLASSES[it['cls']][1]) * rng.uniform(0.85, 1.15)
        p = p * (size / (p.amax(0) - p.amin(0)).clamp(min=1e-3)).min()
        it.update(pts=p, w=(p[:, 0].amax() - p[:, 0].amin()).item(), d=(p[:, 1].amax() - p[:, 1].amin()).item())
    return items


def to_world(o, p, it):  # object-frame points -> world, at the item's (u, v) in the table frame
    c, R, _ = table_frame(o)
    return torch.cat([(p[:, :2] + torch.tensor([it['u'], it['v']])) @ R + c, p[:, 2:] + o[0, 2]], 1)


# ---------------------------------------------------------------- PointGPT classifier check
def pointgpt():
    """ModelNet40 PointGPT-L. ponytail: pure-torch fps/knn stand in for pyg-lib, which has no wheel for
    torch 2.15 on macOS; O(N^2) memory, fine for single objects (<= 8k points)."""
    import torch_geometric.nn.pool as pool

    def fps(src, batch=None, ratio=0.5, random_start=True, batch_size=None):
        batch = torch.zeros(len(src), dtype=torch.long) if batch is None else batch
        out = []
        for b in batch.unique():
            idx = (batch == b).nonzero().view(-1)
            p, m = src[idx], math.ceil(float(ratio) * len(idx))
            sel = torch.zeros(m, dtype=torch.long)
            if random_start:
                sel[0] = torch.randint(len(p), ())
            dist = (p - p[sel[0]]).pow(2).sum(-1)
            for i in range(1, m):
                sel[i] = dist.argmax()
                dist = torch.minimum(dist, (p - p[sel[i]]).pow(2).sum(-1))
            out.append(idx[sel])
        return torch.cat(out)

    def knn(x, y, k, batch_x=None, batch_y=None, cosine=False, num_workers=1, batch_size=None):
        bx = torch.zeros(len(x), dtype=torch.long) if batch_x is None else batch_x
        by = torch.zeros(len(y), dtype=torch.long) if batch_y is None else batch_y
        dist, col = torch.cdist(y, x).masked_fill(by[:, None] != bx[None], float('inf')).topk(min(k, len(x)), largest=False)
        keep = dist.isfinite().view(-1)
        return torch.stack([torch.arange(len(y)).repeat_interleave(col.shape[1])[keep], col.view(-1)[keep]])

    pool.fps, pool.knn = fps, knn
    import torch_pointcloud as tp
    from torch_pointcloud.utils.data import collate
    model, info = tp.create_model('pointgpt-l.modelnet40.guangyan-chen', pretrained=True, return_info=True)
    model.eval()
    names = info['weights']['classes']

    @torch.no_grad()
    def classify(p):  # (N, 3) z-up object -> top-3 [(class, prob)]; this checkpoint expects y up
        q = p[:, [0, 2, 1]]
        d = collate([info['transform']({'pos': q, 'normal': torch.zeros_like(q)})])
        top = model(d.get('x'), d['pos'], d['batch']).softmax(-1)[0].topk(3)
        return [(names[i], v.item()) for v, i in zip(top.values, top.indices)]
    return classify


# ---------------------------------------------------------------- rendering
lo, hi = torch.tensor([-1.05, -1.05, -0.02]), torch.tensor([1.05, 1.05, 0.6])   # plot box (world, m)
BEIGE, ACCENT = '#F2E8D5', np.array([0.85, 0.25, 0.10])


def animate(frames, path, elev=30, azim=-60, fps=10, max_grey=0.75, color_from=None, colors=None):
    """Copied from table_fill_fm.ipynb; changes: optional per-point `colors` (B, N, 3) instead of ACCENT,
    and no inline-HTML return. frames: list of (B, N, 3) world-coord clouds -> GIF at `path`."""
    swap = [0, 1, 2]
    pts = torch.stack(frames).numpy()[..., swap]             # (T, B, N, 3)
    box_lo, box_hi = lo.numpy()[swap], hi.numpy()[swap]
    T_, B = pts.shape[:2]

    e, a = np.radians(elev), np.radians(azim)
    to_cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    dist = -(pts @ to_cam)                                   # bigger = farther from camera
    grey = max_grey * (dist - np.nanmin(dist)) / (np.nanmax(dist) - np.nanmin(dist))   # NaN = hidden point

    def rgb(i, b):
        c = np.repeat(grey[i, b, :, None], 3, -1)
        if color_from is not None:
            tint = ACCENT if colors is None else colors[b, color_from:]
            c[color_from:] = tint + (1 - tint) * c[color_from:]   # colour, paler with distance
        return c

    fig = plt.figure(figsize=(3 * B, 3), facecolor=BEIGE)
    plots = []
    for b in range(B):
        ax = fig.add_subplot(1, B, b + 1, projection='3d', facecolor=BEIGE)
        ax.view_init(elev, azim); ax.set_axis_off()
        ax.set(xlim=(box_lo[0], box_hi[0]), ylim=(box_lo[1], box_hi[1]), zlim=(box_lo[2], box_hi[2]))
        ax.set_box_aspect(box_hi - box_lo)
        plots.append(ax.scatter(*pts[0, b].T, s=1, c=rgb(0, b), linewidths=0, depthshade=False))
    fig.subplots_adjust(0, 0, 1, 1, 0, 0)

    def update(i):
        for b, sc in enumerate(plots):
            sc._offsets3d = tuple(pts[i, b].T)
            sc.set_facecolor(rgb(i, b))
        return plots

    anim = FuncAnimation(fig, update, frames=T_, interval=1000 / fps)
    anim.save(path, writer=PillowWriter(fps=fps), savefig_kwargs={'facecolor': BEIGE})
    plt.close(fig)


def scene_cloud(o, placed, per_obj=512, shown=None):
    """-> (NT + sum of objects, 3) world points and (same, 3) colours. shown: per-object bool for the
    placement animation; hidden objects get NaN points, which are not drawn."""
    g = torch.Generator().manual_seed(0)
    pts, cols = [o], [np.zeros((len(o), 3))]
    for k, it in enumerate(placed):
        p = it['pts'][torch.randperm(len(it['pts']), generator=g)[:per_obj]]
        if shown is not None and not shown[k]:
            p = torch.full_like(p, float('nan'))
        pts.append(to_world(o, p, it)); cols.append(np.tile(COLOR[it['cls']], (len(p), 1)))
    return torch.cat(pts), np.concatenate(cols)


def pad(clouds):  # list of (N_i, 3) points + colours -> stacked (B, N, 3), repeating each cloud's last point
    n = max(len(p) for p, _ in clouds)
    P = torch.stack([torch.cat([p, p[-1:].expand(n - len(p), 3)]) for p, _ in clouds])
    C = np.stack([np.concatenate([c, np.repeat(c[-1:], n - len(c), 0)]) for _, c in clouds])
    return P, C


def rect(w, d):
    return torch.tensor([[-w / 2, -d / 2, 0], [w / 2, -d / 2, 0], [w / 2, d / 2, 0], [-w / 2, d / 2, 0]])


def ellipse(a, b, n=64):
    t = torch.arange(n) * 2 * math.pi / n
    return torch.stack([a * t.cos(), b * t.sin(), torch.zeros(n)], 1)


def ngon(n, r, rot=0.0):
    t = torch.arange(n) * 2 * math.pi / n + rot
    return torch.stack([r * t.cos(), r * t.sin(), torch.zeros(n)], 1)


ROWS = [  # (table type, outline corners) x 3 per row; outlines as in sample_outline.py where they overlap
    [('desk', rect(1.4, 0.7)), ('desk', rect(1.6, 0.8)), ('desk', rect(1.2, 0.6))],
    [('dining', ellipse(0.6, 0.6)), ('dining', rect(1.8, 0.9)), ('dining', ngon(6, 0.75))],
    [('coffee', ellipse(0.6, 0.35)), ('coffee', rect(1.0, 0.5)), ('coffee', ngon(3, 0.6, math.pi / 2))],
    [('desk', rect(2.0, 0.4)), ('dining', ellipse(0.8, 0.45)), ('coffee', ngon(6, 0.6))],
]


def self_check(n=20):
    """Every placed footprint lies inside its table and no two overlap, for n random layouts per
    table type x outline (size priors as footprints, no shapes needed)."""
    rng = random.Random(0)
    for row in ROWS:
        for _, corners in row:
            o = outline(corners)
            c, R, _ = table_frame(o)
            poly = Polygon(o[:, :2].numpy())
            for kind in TREE:
                for _ in range(n):
                    items = sample_tree(kind, o, rng)
                    for it in items:
                        it['w'], it['d'] = CLASSES[it['cls']][1][:2]
                    placed = layout(o, items, rng)
                    for i, p in enumerate(placed):
                        box = torch.tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * torch.tensor([p['w'] / 2, p['d'] / 2])
                        assert poly.contains_points(((box + torch.tensor([p['u'], p['v']])) @ R + c).numpy()).all(), p
                        for q in placed[i + 1:]:
                            assert abs(p['u'] - q['u']) >= (p['w'] + q['w']) / 2 or abs(p['v'] - q['v']) >= (p['d'] + q['d']) / 2
                    if kind == 'desk':
                        assert any(p['cls'] in ('monitor', 'laptop') for p in placed), 'desk lost its workstation'
    print('self-check ok: footprints inside the table, no overlaps')


if __name__ == '__main__':
    self_check()
    rng = random.Random(SEED)
    shapes = point_e_shapes()
    classify = pointgpt()
    OUT.mkdir(parents=True, exist_ok=True)

    stills, hits, total, rows_txt = [], {}, {}, []
    for r, row in enumerate(ROWS):
        clouds = []
        for kind, corners in row:
            o = outline(corners)
            placed = layout(o, size_items(sample_tree(kind, o, rng), shapes, rng), rng)
            rows_txt.append(show_tree(kind, placed))
            clouds.append(scene_cloud(o, placed))
            for it in placed:
                want = CLASSES[it['cls']][2]
                if want is None:
                    continue
                top = classify(it['pts'])
                total[it['cls']] = total.get(it['cls'], 0) + 1
                hits[it['cls']] = hits.get(it['cls'], 0) + (top[0][0] == want)
                print(f"  {it['cls']:>9} -> {', '.join(f'{n} {p:.2f}' for n, p in top)}")
        P, C = pad(clouds)
        animate([P], OUT / f'row{r}.gif', color_from=NT, colors=C)
        stills.append(Image.open(OUT / f'row{r}.gif').convert('RGB'))
    W, H = stills[0].size
    grid = Image.new('RGB', (W, H * len(stills)))
    for k, im in enumerate(stills):
        grid.paste(im, (0, H * k))
    grid.save(OUT / 'demo_grid.png')
    (OUT / 'trees.txt').write_text('\n\n'.join(rows_txt) + '\n')
    print('\n'.join(rows_txt[:3]))
    print('\nPointGPT top-1 agreement (classes in ModelNet40):')
    for c in total:
        print(f'  {c:>9}: {hits[c]}/{total[c]}')
    print(f'  overall: {sum(hits.values())}/{sum(total.values())}')

    # placement animation: one desk, objects pop in one at a time, in tree order
    o = outline(rect(1.4, 0.7))
    placed = layout(o, size_items(sample_tree('desk', o, random.Random(1)), shapes, rng), rng)
    f, frames = 6, []
    for i in range(f * len(placed) + 10):
        shown = [i > f * k for k in range(len(placed))]
        frames.append(scene_cloud(o, placed, shown=shown)[0][None])
    animate(frames, OUT / 'desk_build.gif', color_from=NT, colors=scene_cloud(o, placed)[1][None], fps=12)
    print('wrote', OUT / 'demo_grid.png', OUT / 'desk_build.gif', OUT / 'trees.txt')
