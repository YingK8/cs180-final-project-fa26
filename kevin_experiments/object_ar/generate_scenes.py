"""Local inference for the object-by-object table model (no training).
Runs the notebook's own definition cells (data cache, model, train() -> loads results/objar_ema.pt,
sampler, retrieval, rendering), then fills tables and writes a still and a snapshot grid labelled by the number of objects k.

Usage (from the repo root), with objar_ema.pt and objects_cache.pt from the Kaggle output in results/:
  .venv/bin/python kevin_experiments/object_ar/generate_scenes.py                    # 4 validation tables, from empty
  .venv/bin/python kevin_experiments/object_ar/generate_scenes.py --rect 1.4 0.7     # your own table (m)
  .venv/bin/python kevin_experiments/object_ar/generate_scenes.py --continue         # keep half of a real scene, add the rest
  .venv/bin/python kevin_experiments/object_ar/generate_scenes.py --more 8           # ignore STOP: add 8 more objects
"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument('--rect', nargs=2, type=float, metavar=('W', 'D'), help='rectangular table, metres')
ap.add_argument('--n', type=int, default=4, help='validation tables to fill (ignored with --rect)')
ap.add_argument('--continue', dest='cont', action='store_true', help='start from half of the real objects')
ap.add_argument('--more', type=int, default=0, help='after the model stops, force this many extra objects')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--explain', action='store_true', help='worked example: real objects in -> tokens -> sampled next objects')
ap.add_argument('--train-viz', action='store_true', help='one training step on a real scene, step by step')
ap.add_argument('--train-steps', action='store_true', help='one image per training step (train_step1..5.png)')
ap.add_argument('--grid', action='store_true', help='labelled results grid: real vs two generated fills of 4 validation tables')
args = ap.parse_args()

NB = 'kevin_experiments/object_ar/object_ar_fm.ipynb'
cells = [''.join(c['source']) for c in json.load(open(NB))['cells'] if c['cell_type'] == 'code']
for c in cells[:7]:          # setup, data defs, data cache, model, training defs, load weights, sampling
    exec(c)

if args.grid:
    import textwrap
    name = lambda o: CLASS_NAMES[SMALL_IDS[int(o[6])]].replace('_', ' ')
    show = val_idx[:4].tolist()
    real = [C['obj'][s, :C['n'][s]] for s in show]
    rows = [('real objects (from the scan)', real)] + [(f'model run {j + 1} (different random start)', generate(ema_model, C['table'][show], seed=10 + j)) for j in range(2)]
    fig = plt.figure(figsize=(17, 13), facecolor='white')
    rng = random.Random(0)
    for r, (rname, objs_rows) in enumerate(rows):
        for c, (s, objs) in enumerate(zip(show, objs_rows)):
            ax = fig.add_subplot(3, 4, r * 4 + c + 1, projection='3d')
            tab = C['table'][s]; ring = outline(tab, 256).numpy()
            ax.plot(*np.vstack([ring, ring[:1]]).T, c='black', lw=0.8)
            for o in objs:
                p = shape_for(o, rng).numpy()
                ax.scatter(*p.T, s=2, c=[COLOR[int(o[6])]], linewidths=0, depthshade=False)
            ex, ey = (tab[:, :2].abs().amax(0) + 0.06).tolist()
            ax.set(xlim=(-ex, ex), ylim=(-ey, ey), zlim=(0, 0.45)); ax.set_box_aspect((2 * ex, 2 * ey, 0.45)); ax.view_init(38, -90); ax.set_axis_off()
            if r == 0:
                ax.set_title(f'validation table {c + 1}\n({len(real[c])} real objects)', fontsize=11)
            names = ', '.join(sorted(name(o) for o in objs)) or '(nothing)'
            ax.text2D(0.5, -0.02, f'{len(objs)} object{"" if len(objs) == 1 else "s"}: ' + '\n'.join(textwrap.wrap(names, 48)), transform=ax.transAxes, ha='center', va='top', fontsize=8)
        fig.text(0.008, 0.83 - r * 0.315, rname, rotation=90, va='center', fontsize=12, fontweight='bold')
    fig.subplots_adjust(left=0.03, right=0.99, top=0.95, bottom=0.04, hspace=0.35, wspace=0.05)
    fig.savefig(OUT / 'grid_labelled.png', dpi=100, facecolor='white'); plt.close(fig)
    print('wrote', OUT / 'grid_labelled.png')
    raise SystemExit

if args.train_steps:
    import textwrap
    from matplotlib.patches import Polygon as Poly, Rectangle, FancyArrowPatch
    name = lambda o: 'STOP' if int(o[6]) == STOP else CLASS_NAMES[SMALL_IDS[int(o[6])]].replace('_', ' ')
    def scene_pts(s):
        n = int(C['n'][s]); objs = C['obj'][s, :n]
        return objs, [(p.float() * o[3:6] + o[:3]).numpy() for p, o in zip(C['bank'][C['bank_scene'] == s][:n], objs)]
    def draw3d(ax, s, style=None, labels=True):
        tab = C['table'][s]; ring = outline(tab, 256).numpy(); objs, pts = scene_pts(s)
        ax.plot(*np.vstack([ring, ring[:1]]).T, c='black', lw=0.8)
        for i, (p, o) in enumerate(zip(pts, objs)):
            c, a, sz = style(i, o) if style else (COLOR[int(o[6])], 1.0, 3)
            ax.scatter(*p.T, s=sz, c=[c], alpha=a, linewidths=0, depthshade=False)
            if labels:
                ax.text(o[0], o[1], o[2] + o[5] / 2 + 0.03, f'o{i + 1} {name(o)}', fontsize=8, ha='center', color='black' if a > 0.5 else '#999999')
        ex, ey = (tab[:, :2].abs().amax(0) + 0.06).tolist()
        ax.set(xlim=(-ex, ex), ylim=(-ey, ey), zlim=(0, 0.45)); ax.set_box_aspect((2 * ex, 2 * ey, 0.45)); ax.view_init(38, -90); ax.set_axis_off()
    def top(ax, tab, ctx):
        ex, ey = (tab[:, :2].abs().amax(0) + 0.06).tolist()
        ax.add_patch(Poly(tab[:, :2].numpy(), closed=True, fill=False, ec='black', lw=1))
        for o in ctx:
            ax.add_patch(Rectangle((o[0] - o[3] / 2, o[1] - o[4] / 2), o[3], o[4], fc=COLOR[int(o[6])], ec='none', alpha=0.55))
        ax.set_aspect('equal'); ax.set_xlim(-ex, ex); ax.set_ylim(-ey, ey); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
    def rect(ax, o, **kw):
        ax.add_patch(Rectangle((o[0] - o[3] / 2, o[1] - o[4] / 2), o[3], o[4], fill=False, **kw))
    def save(fig, k, title):
        fig.suptitle(textwrap.fill(title, 88), fontsize=13, x=0.02, ha='left'); fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(OUT / f'train_step{k}.png', dpi=110, facecolor='white'); plt.close(fig)

    # step 1: a batch of real scenes (8 of the 256 shown)
    g = torch.Generator().manual_seed(5)
    batch = train_idx[torch.randperm(len(train_idx), generator=g)[:8]].tolist()
    fig = plt.figure(figsize=(16, 6.4), facecolor='white')
    for j, s in enumerate(batch):
        ax = fig.add_subplot(2, 4, j + 1, projection='3d'); draw3d(ax, s, labels=False)
        ax.set_title(f'{int(C["n"][s])} objects', fontsize=9)
    save(fig, 1, 'Step 1. Take a batch of 256 real training scenes (8 shown): a table outline and its scanned objects')

    # the scene followed through steps 2-5
    s = next(s for s in train_idx.tolist() if C['n'][s] == 5)
    tab, (objs, pts) = C['table'][s], scene_pts(s)
    order = torch.randperm(5, generator=torch.Generator().manual_seed(3)).tolist(); k = 3
    ctx_i, tgt_i, unused_i = order[:k], order[k], order[k + 1:]
    tgt = objs[tgt_i]

    # step 2: shuffle and cut
    fig = plt.figure(figsize=(14, 6), facecolor='white')
    ax = fig.add_subplot(1, 2, 1, projection='3d'); draw3d(ax, s); ax.set_title('the scene as scanned', fontsize=10)
    def cut_style(i, o):
        if i in ctx_i: return COLOR[int(o[6])], 1.0, 3
        if i == tgt_i: return COLOR[int(o[6])], 1.0, 10
        return np.array([0.7, 0.7, 0.7]), 0.35, 2
    ax = fig.add_subplot(1, 2, 2, projection='3d'); draw3d(ax, s, cut_style)
    ax.set_title(f'shuffled order {", ".join(f"o{i + 1}" for i in order)}, cut at k = {k}:\n'
                 f'context C = o{ctx_i[0] + 1}, o{ctx_i[1] + 1}, o{ctx_i[2] + 1}   target = o{tgt_i + 1} {name(tgt)} (large points)   '
                 f'unused = o{unused_i[0] + 1} (grey)', fontsize=10)
    save(fig, 2, 'Step 2. Shuffle the objects and cut at a random k: the first k are the context, the next one is the target (STOP if k = n)')

    # steps 3-5: one top view each; boxes are decoded tokens (centre + footprint), filled boxes are the context
    RED = '#a8524c'
    x1 = encode(tgt); x0 = torch.randn(TOK, generator=torch.Generator().manual_seed(78)); t = 0.6   # seed picked so the noise box starts far from the target
    xt = (1 - t) * x0 + t * x1
    o0, ot = decode(x0), decode(xt)
    def view(title):
        fig, ax = plt.subplots(figsize=(9, 7.4), facecolor='white'); top(ax, tab, objs[ctx_i])
        for o, lab in zip(objs[ctx_i], ctx_i):
            ax.text(o[0], o[1], f'o{lab + 1} {name(o)}', ha='center', va='center', fontsize=8, color='#333333')
        ax.set_title(title, fontsize=10); return fig, ax
    def fit(ax, boxes):      # widen the view so every drawn box is visible
        b = torch.stack(boxes); lo = (b[:, :2] - b[:, 3:5] / 2).amin(0) - 0.05; hi = (b[:, :2] + b[:, 3:5] / 2).amax(0) + 0.05
        ax.set_xlim(min(ax.get_xlim()[0], lo[0]), max(ax.get_xlim()[1], hi[0])); ax.set_ylim(min(ax.get_ylim()[0], lo[1]), max(ax.get_ylim()[1], hi[1]))
    def arrow(ax, a, b, **kw):
        ax.add_patch(FancyArrowPatch((a[0], a[1]), (b[0], b[1]), arrowstyle='-|>', mutation_scale=14, shrinkA=0, shrinkB=0, **kw))

    # step 3: the straight path from noise to target; the sampled t = 0.6 draft is the one the model sees
    fig, ax = view(r'$x_t = (1-t)\,x_0 + t\,x_1$: every $t$ lies on the straight line from the noise to the target')
    cloud = decode(torch.randn(400, TOK, generator=torch.Generator().manual_seed(12)))
    ax.scatter(cloud[:, 0], cloud[:, 1], s=5, c='#cccccc', linewidths=0, zorder=0, label='other draws of the noise $x_0$ (centres)')
    path = decode((1 - torch.linspace(0, 1, 60))[:, None] * x0 + torch.linspace(0, 1, 60)[:, None] * x1)
    ax.plot(path[:, 0], path[:, 1], c='#999999', lw=1, zorder=1)
    d = (tgt[:2] - o0[:2]) / (tgt[:2] - o0[:2]).norm(); nrm = torch.stack([-d[1], d[0]]) * 48   # labels sit beside the path
    for s_ in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        o = decode((1 - s_) * x0 + s_ * x1); g = str(round(0.75 * (1 - s_), 2))
        rect(ax, o, ec=RED if s_ == t else g, lw=2.4 if s_ in (t, 1.0) else 1, ls='-' if s_ in (t, 1.0) else '--', zorder=3)
        tag = {0.0: 'noise $x_0$', 1.0: 'target $x_1$', t: 'draft $x_t$ (sampled)'}.get(s_, '')
        ax.annotate(f't = {s_:g}: "{name(o)}"' + (f'\n{tag}' if tag else ''), (o[0], o[1]), xytext=nrm.tolist(), textcoords='offset points',
                    fontsize=8, color=RED if s_ == t else 'black', ha='center', va='center')
    fit(ax, [o0, tgt]); ax.legend(loc='lower left', fontsize=8, frameon=False)
    save(fig, 3, f'Step 3. Draw a random time t (here {t}) and Gaussian noise x0, and blend them with the target into the draft x_t')

    # step 4: one forward pass; the model's velocity at the sampled draft, plus at 40 other drafts (other noise, same t) in grey
    ctx_tok = torch.zeros(1, M, TOK); ctx_tok[0, :k] = encode(objs[ctx_i]); pad = torch.arange(M)[None] >= k
    others = torch.randn(40, TOK, generator=torch.Generator().manual_seed(13))
    xs_t = torch.cat([xt[None], (1 - t) * others + t * x1])
    ema_model.eval()
    with torch.no_grad():
        V = ema_model(norm_table(tab)[None].repeat(len(xs_t), 1, 1).to(device), ctx_tok.repeat(len(xs_t), 1, 1).to(device), pad.repeat(len(xs_t), 1).to(device),
                      xs_t.to(device), torch.full((len(xs_t),), t, device=device)).cpu()
    v = V[0]; x1_hat, true_v = decode(xt + (1 - t) * v), x1 - x0
    fig, ax = view(f'inputs: table outline, context C ({k} objects), draft $x_t$ at t = {t}.\noutput: velocity $\\hat v$ (arrow = $(1-t)\\,\\hat v$, where the draft lands at t = 1)')
    for xj, vj in zip(xs_t[1:], V[1:]):
        a, b = decode(xj), decode(xj + (1 - t) * vj)
        ax.plot(a[0], a[1], 'o', ms=2, c='#999999', zorder=1); arrow(ax, a, b, color='#bbbbbb', lw=0.8, zorder=1)
    rect(ax, tgt, ec='black', lw=2, label=f'target $x_1$: {name(tgt)}', zorder=3)
    rect(ax, ot, ec='#444444', lw=1.4, ls='--', label=f'draft $x_t$: reads as "{name(ot)}"', zorder=3)
    rect(ax, x1_hat, ec=RED, lw=1.8, label=f'where $\\hat v$ takes the draft: "{name(x1_hat)}"', zorder=3)
    arrow(ax, ot, x1_hat, color=RED, lw=1.8, zorder=4)
    ax.plot([], [], c='#bbbbbb', lw=0.8, marker='o', ms=2, label='$\\hat v$ from 40 other drafts (dot = draft; other noise, same t)')
    fit(ax, [ot, tgt, x1_hat]); ax.legend(loc='lower left', fontsize=8, frameon=False)
    save(fig, 4, 'Step 4. One forward pass: the model reads the table, the context and the noisy draft, and predicts the draft\'s velocity v̂')

    # step 5: the error between predicted and true velocity, drawn where it lands; loss split by token part
    err = (v - true_v) ** 2
    fig, ax = view('error = $\\hat v - (x_1 - x_0)$, shown as the gap between\nwhere each velocity takes the draft at t = 1')
    rect(ax, ot, ec='#444444', lw=1.4, ls='--', label='draft $x_t$', zorder=3)
    rect(ax, tgt, ec='black', lw=2, label=f'true: $x_t + (1-t)(x_1 - x_0) = x_1$ ({name(tgt)})', zorder=3)
    rect(ax, x1_hat, ec=RED, lw=1.8, label=f'predicted: $x_t + (1-t)\\,\\hat v$ ({name(x1_hat)})', zorder=3)
    arrow(ax, ot, tgt, color='black', lw=1.2, ls='--', zorder=4); arrow(ax, ot, x1_hat, color=RED, lw=1.6, zorder=4)
    g = (tgt[:2] - x1_hat[:2]); off = torch.stack([g[1], -g[0]]) / g.norm() * 0.04    # error bracket, offset so it doesn't hide the true arrow
    a, b = x1_hat[:2] + off, tgt[:2] + off
    ax.annotate('', b.tolist(), a.tolist(), arrowprops=dict(arrowstyle='|-|', color=RED, lw=1.6, mutation_scale=4), zorder=5)
    ax.text(*((a + b) / 2 + off).tolist(), f'position error\n{g.norm():.2f} m', color=RED, fontsize=9, ha='left', va='top')
    fit(ax, [ot, tgt, x1_hat]); ax.legend(loc='upper left', fontsize=8, frameon=False)
    parts = f'position {err[:3].sum():.2f} + size {err[3:6].sum():.2f} + class bits {err[6:].sum():.2f}'
    ax.text(0.99, 0.99, f'loss = mean of the 12 squared errors\n= ({parts}) / 12\n= {err.mean():.2f}\n'
            'then backpropagate, update all weights\n(AdamW), and update the EMA copy',
            transform=ax.transAxes, ha='right', va='top', fontsize=9, bbox=dict(fc='white', ec='black', lw=0.8))
    save(fig, 5, 'Step 5. The loss is the mean squared error between v̂ and the true velocity x1 − x0')
    print('scene', C['keys'][s], '| target', name(tgt), '| loss', round(err.mean().item(), 3))
    print('wrote', ', '.join(str(OUT / f'train_step{i}.png') for i in range(1, 6)))
    raise SystemExit

if args.train_viz:
    # One training step, drawn: a real 5-object training scene -> shuffle + cut -> noisy target -> prediction
    from matplotlib.patches import Polygon as Poly, Rectangle, FancyArrowPatch
    s = next(s for s in train_idx.tolist() if C['n'][s] == 5)
    tab, objs = C['table'][s], C['obj'][s, :5]
    pts = [(p.float() * o[3:6] + o[:3]).numpy() for p, o in zip(C['bank'][C['bank_scene'] == s][:5], objs)]
    name = lambda o: 'STOP' if int(o[6]) == STOP else CLASS_NAMES[SMALL_IDS[int(o[6])]].replace('_', ' ')
    order = torch.randperm(5, generator=torch.Generator().manual_seed(3)).tolist()
    k = 3
    ctx_i, tgt_i, unused_i = order[:k], order[k], order[k + 1:]
    ring = outline(tab, 256).numpy()
    ex, ey = (tab[:, :2].abs().amax(0) + 0.06).tolist()

    fig = plt.figure(figsize=(18, 10.5), facecolor='white')
    def view3d(pos, title, style):
        ax = fig.add_subplot(2, 3, pos, projection='3d')
        ax.plot(*np.vstack([ring, ring[:1]]).T, c='black', lw=0.8)
        for i, (p, o) in enumerate(zip(pts, objs)):
            c, a, sz = style(i, o)
            ax.scatter(*p.T, s=sz, c=[c], alpha=a, linewidths=0, depthshade=False)
            ax.text(o[0], o[1], o[2] + o[5] / 2 + 0.03, f'o{i + 1} {name(o)}', fontsize=8, ha='center', color='black' if a > 0.5 else '#999999')
        ax.set(xlim=(-ex, ex), ylim=(-ey, ey), zlim=(0, 0.45)); ax.set_box_aspect((2 * ex, 2 * ey, 0.45))
        ax.view_init(38, -90); ax.set_axis_off(); ax.set_title(title, fontsize=11, loc='left')
    view3d(1, '1. Take a real training scene (5 objects)', lambda i, o: (COLOR[int(o[6])], 1.0, 3))
    def cut_style(i, o):
        if i in ctx_i: return COLOR[int(o[6])], 1.0, 3
        if i == tgt_i: return COLOR[int(o[6])], 1.0, 9
        return np.array([0.7, 0.7, 0.7]), 0.35, 2
    view3d(2, f'2. Shuffle ({", ".join(f"o{i + 1}" for i in order)}), cut at k = 3:\n'
              f'context = o{ctx_i[0] + 1}, o{ctx_i[1] + 1}, o{ctx_i[2] + 1}; target = o{tgt_i + 1} (large points); o{unused_i[0] + 1} unused', cut_style)

    def top(pos, title):
        ax = fig.add_subplot(2, 3, pos)
        ax.add_patch(Poly(tab[:, :2].numpy(), closed=True, fill=False, ec='black', lw=1))
        for i in ctx_i:
            o = objs[i]
            ax.add_patch(Rectangle((o[0] - o[3] / 2, o[1] - o[4] / 2), o[3], o[4], fc=COLOR[int(o[6])], ec='none', alpha=0.55))
        ax.set_aspect('equal'); ax.set_xlim(-ex, ex); ax.set_ylim(-ey, ey); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title(title, fontsize=11, loc='left')
        return ax
    def rect(ax, o, **kw):
        ax.add_patch(Rectangle((o[0] - o[3] / 2, o[1] - o[4] / 2), o[3], o[4], fill=False, **kw))

    tgt = objs[tgt_i]
    x1 = encode(tgt)
    x0 = torch.randn(TOK, generator=torch.Generator().manual_seed(11))
    ts = [0.25, 0.6, 0.9]
    ax = top(3, '3. Blend the target token with random numbers\n'
                r'$x_t = (1-t)\,x_0 + t\,x_1$  (filled: context; solid: target $x_1$)')
    rect(ax, tgt, ec='black', lw=2, label=f'target x1: {name(tgt)}')
    for t, ls in zip(ts, [':', '--', '-.']):
        o = decode((1 - t) * x0 + t * x1)
        rect(ax, o, ec='#555555', lw=1.2, ls=ls, label=f'x_t at t = {t}: reads as "{name(o)}"')
    ax.legend(loc='lower right', fontsize=8, frameon=False)

    ctx_tok = torch.zeros(1, M, TOK); ctx_tok[0, :k] = encode(objs[ctx_i])
    pad = torch.arange(M)[None] >= k
    ema_model.eval()
    for j, t in enumerate(ts):
        xt = (1 - t) * x0 + t * x1
        with torch.no_grad():
            v = ema_model(norm_table(tab)[None].to(device), ctx_tok.to(device), pad.to(device), xt[None].to(device), torch.tensor([t], device=device)).cpu()[0]
        loss = ((v - (x1 - x0)) ** 2).mean().item()
        x1_hat = decode(xt + (1 - t) * v)
        o_t = decode(xt)
        ax = top(4 + j, f'4. Model at t = {t}: it predicts "{name(x1_hat)}"\nsquared error of v̂ vs (x1 − x0): {loss:.2f}')
        rect(ax, tgt, ec='black', lw=2, label='target x1')
        rect(ax, o_t, ec='#555555', lw=1.2, ls='--', label='input x_t')
        rect(ax, x1_hat, ec='#a8524c', lw=1.6, label='where v̂ points (predicted x1)')
        ax.add_patch(FancyArrowPatch((o_t[0], o_t[1]), (x1_hat[0], x1_hat[1]), arrowstyle='-|>', mutation_scale=12, color='#a8524c', lw=1.3))
        ax.legend(loc='lower right', fontsize=8, frameon=False)
    fig.text(0.5, 0.015, '5. Backpropagate the squared error and update the weights. The next step uses a different scene, '
             'a new shuffle and cut, a new t and new random numbers.', ha='center', fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / 'ar_training.png', dpi=110, facecolor='white'); plt.close(fig)
    print('scene', C['keys'][s], '| order', [f'o{i + 1}' for i in order], '| target', name(tgt))
    print('wrote', OUT / 'ar_training.png')
    raise SystemExit

if args.explain:
    # A real validation table with >= 5 objects; its first 3 objects are the context, the model samples the 4th
    from PIL import Image
    from matplotlib.patches import Polygon as Poly, Rectangle
    s = next(s for s in val_idx.tolist() if C['n'][s] >= 5)
    tab, ctx = C['table'][s], C['obj'][s, :3]
    ex, ey = (tab[:, :2].abs().amax(0) + 0.05).tolist()                  # zoom the 3-D plots to this table
    lo, hi = torch.tensor([-ex, -ey, -0.02]), torch.tensor([ex, ey, 0.4])
    K = 12
    outs = generate(ema_model, tab[None].repeat(K, 1, 1), objs=[ctx] * K, max_n=[len(ctx) + 1] * K, seed=args.seed)
    nxt = [o[len(ctx)] for o in outs if len(o) > len(ctx)]               # K minus the STOP samples
    name = lambda o: CLASS_NAMES[SMALL_IDS[int(o[6])]]

    fig = plt.figure(figsize=(16, 5.2), facecolor='white')
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.7, 1])
    def top_view(ax, title):
        ax.add_patch(Poly(tab[:, :2].numpy(), closed=True, fill=False, ec='black', lw=1))
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=11)
        for sp in ax.spines.values(): sp.set_visible(False)
        ex, ey = (tab[:, :2].abs().amax(0) + 0.08).tolist(); ax.set_xlim(-ex, ex); ax.set_ylim(-ey, ey)
    def box(ax, o, **kw):
        ax.add_patch(Rectangle((o[0] - o[3] / 2, o[1] - o[4] / 2), o[3], o[4], **kw))
    ax = fig.add_subplot(gs[0]); top_view(ax, f'1. In: table + {len(ctx)} placed objects (top view, m)')
    for j, o in enumerate(ctx):
        box(ax, o, fc=COLOR[int(o[6])], ec='black', lw=1, alpha=0.8)
        ax.annotate(f'o{j + 1} {name(o)}', (o[0], o[1] + o[4] / 2), ha='center', va='bottom', fontsize=9)

    ax = fig.add_subplot(gs[1]); ax.axis('off'); ax.set_title('2. As tokens: 12 numbers per object, after standardising', fontsize=11)
    tok = encode(ctx)
    rows = [[f'o{j + 1} {name(o)}', ' '.join(f'{v:+.2f}' for v in o[:3].tolist()), ' '.join(f'{v:.2f}' for v in o[3:6].tolist()),
             ' '.join(f'{v:+.1f}' for v in t[:6].tolist()), ''.join('+' if b > 0 else '−' for b in t[6:].tolist())]
            for j, (o, t) in enumerate(zip(ctx, tok))]
    tb = ax.table(cellText=rows, colLabels=['object', 'centre x y z (m)', 'size (m)', 'token 1-6: centre, log size', 'token 7-12: class'],
                  loc='center', cellLoc='center', colWidths=[0.13, 0.2, 0.16, 0.35, 0.16])
    tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.8)
    ax.text(0.5, 0.12, 'These 3 tokens + 64 table tokens + 1 noisy token go through the 8 transformer blocks;\n'
            'the noisy token is integrated with 50 Euler steps into the next object.', ha='center', fontsize=9, transform=ax.transAxes)

    ax = fig.add_subplot(gs[2]); top_view(ax, f'3. Out: {K} samples of the next object (STOP in {K - len(nxt)}/{K})')
    for j, o in enumerate(ctx):
        box(ax, o, fc='#dddddd', ec='#999999', lw=0.8)
        ax.annotate(f'o{j + 1}', (o[0], o[1] - o[4] / 2), ha='center', va='top', fontsize=7.5, color='#666666')
    for j, o in enumerate(nxt):
        box(ax, o, fc='none', ec=COLOR[int(o[6])], lw=1.6, ls='--')
        ax.annotate(name(o), (o[0], o[1]), ha='center', va='center', fontsize=7.5, color='black')
    fig.tight_layout()
    fig.savefig(OUT / 'ar_example.png', dpi=130, facecolor='white'); plt.close(fig)

    P, Cc = pad_clouds([scene_cloud(tab, ctx), scene_cloud(tab, torch.cat([ctx, nxt[0][None]]) if nxt else ctx)])
    animate([P], OUT / 'ar_example_3d.gif', color_from=256, colors=Cc)
    Image.open(OUT / 'ar_example_3d.gif').convert('RGB').save(OUT / 'ar_example_3d.png'); (OUT / 'ar_example_3d.gif').unlink()
    # Thumbnails of the scene's first 5 objects: their own scanned points (from the cache), true proportions
    import json
    pts_s, objs5 = C['bank'][C['bank_scene'] == s].float(), C['obj'][s, :5]
    for j, (p, o) in enumerate(zip(pts_s[:5], objs5)):
        q = (p * o[3:6]).numpy()
        f2 = plt.figure(figsize=(1.6, 1.6), facecolor='white'); a3 = f2.add_subplot(projection='3d')
        a3.scatter(q[:, 0], q[:, 1], q[:, 2], s=3, c=[COLOR[int(o[6])]], linewidths=0, depthshade=False)
        r = float(np.abs(q).max()); a3.set(xlim=(-r, r), ylim=(-r, r), zlim=(-r, r)); a3.set_box_aspect((1, 1, 1))
        a3.set_axis_off(); a3.view_init(25, -60); f2.subplots_adjust(0, 0, 1, 1)
        f2.savefig(OUT / f'thumb_o{j + 1}.png', dpi=100, facecolor='white'); plt.close(f2)
    json.dump([name(o) for o in objs5], open(OUT / 'thumbs.json', 'w'))

    # Shape retrieval, illustrated: a mug-sized box -> the 3 training mugs closest in size -> one scaled into the box
    q = ctx[0]
    same = (bank_obj[:, 6] == q[6]).nonzero().view(-1)
    top3 = same[(bank_obj[same, 3:6].log() - q[3:6].log()).norm(dim=1).argsort()[:3]]
    cm = lambda v: ' × '.join(f'{x * 100:.0f}' for x in v.tolist()) + ' cm'
    r = 0.6 * float(torch.cat([q[3:6], bank_obj[top3, 3:6].flatten()]).max())
    fr = plt.figure(figsize=(14, 3.3), facecolor='white')
    def wire(ax, size):
        sx, sy, sz = (size / 2).tolist()
        for a in (-1, 1):
            for b in (-1, 1):
                ax.plot([-sx, sx], [a * sy] * 2, [b * sz] * 2, c='k', lw=0.8)
                ax.plot([a * sx] * 2, [-sy, sy], [b * sz] * 2, c='k', lw=0.8)
                ax.plot([a * sx] * 2, [b * sy] * 2, [-sz, sz], c='k', lw=0.8)
    def frame(ax, title):
        ax.set(xlim=(-r, r), ylim=(-r, r), zlim=(-r, r)); ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()
        ax.view_init(25, -60); ax.set_title(title, fontsize=9.5)
    ax = fr.add_subplot(1, 5, 1, projection='3d'); wire(ax, q[3:6])
    frame(ax, f'1. model output: class "{name(q)}"\nbox {cm(q[3:6])}')
    for i, j in enumerate(top3.tolist()):
        p = bank_pts[j] * bank_obj[j, 3:6]
        ax = fr.add_subplot(1, 5, 2 + i, projection='3d')
        ax.scatter(*p.T.numpy(), s=2, c=[COLOR[int(q[6])]], linewidths=0, depthshade=False)
        frame(ax, f'2. real {name(q)} from training, #{i + 1}\nscanned box {cm(bank_obj[j, 3:6])}')
    ax = fr.add_subplot(1, 5, 5, projection='3d'); wire(ax, q[3:6])
    ax.scatter(*(bank_pts[top3[0]] * q[3:6]).T.numpy(), s=2, c=[COLOR[int(q[6])]], linewidths=0, depthshade=False)
    frame(ax, '3. one of the 3, stretched\nto fill the box (drawn)')
    fr.subplots_adjust(0, 0, 1, 0.86, 0.02); fr.savefig(OUT / 'ar_retrieval.png', dpi=120, facecolor='white'); plt.close(fr)

    # More and more objects: the same table from empty, 10 objects (STOP resampled), a snapshot after each
    seq = generate(ema_model, tab[None], max_n=10, allow_stop=False, seed=args.seed + 7)[0]
    from PIL import ImageChops, ImageDraw, ImageFont
    font = ImageFont.load_default(size=30)
    strip = []
    for ks in (range(0, 6), range(6, len(seq) + 1)):
        P_s, C_s = pad_clouds([scene_cloud(tab, seq[:k]) for k in ks])
        animate([P_s], OUT / 'strip.gif', color_from=256, colors=C_s)
        r = Image.open(OUT / 'strip.gif').convert('RGB')
        bg = r.getpixel((0, 0))
        top, bot = ImageChops.difference(r, Image.new('RGB', r.size, bg)).getbbox()[1::2]
        r = r.crop((0, max(0, top - 50), r.size[0], min(r.size[1], bot + 10)))
        d, w = ImageDraw.Draw(r), r.size[0] / len(ks)
        for i, k in enumerate(ks):
            d.text((i * w + 20, 8), f'{k} objects' + (f' (+ {name(seq[k - 1])})' if k else ' (empty table)'), fill=(0, 0, 0), font=font)
        strip.append(r)
    (OUT / 'strip.gif').unlink()
    g = Image.new('RGB', (max(r.size[0] for r in strip), sum(r.size[1] for r in strip)), (242, 232, 213))
    for k, r in enumerate(strip):
        g.paste(r, (0, sum(x.size[1] for x in strip[:k])))
    g.save(OUT / 'ar_strip.png')
    json.dump([name(o) for o in seq], open(OUT / 'strip.json', 'w'))
    print('strip:', [name(o) for o in seq])
    print(f'scene {C["keys"][s]}: context', [name(o) for o in ctx], '| real next:', name(C['obj'][s, 3]),
          '| sampled:', [name(o) for o in nxt])
    print('wrote', OUT / 'ar_example.png', OUT / 'ar_example_3d.png')
    raise SystemExit

if args.rect:
    w, d = args.rect
    corners = torch.tensor([[-w / 2, -d / 2, 0], [w / 2, -d / 2, 0], [w / 2, d / 2, 0], [-w / 2, d / 2, 0]])
    tables, start = outline(corners, NT)[None].repeat(args.n, 1, 1), None
else:
    show = val_idx[:args.n].tolist()
    tables = C['table'][show]
    real = [C['obj'][s, :C['n'][s]] for s in show]
    start = [o[:max(1, len(o) // 2)] for o in real] if args.cont else None

objs = generate(ema_model, tables, objs=start, seed=args.seed)
if args.more:
    objs = generate(ema_model, tables, objs=objs, max_n=[len(o) + args.more for o in objs],
                    allow_stop=False, seed=args.seed + 1)
for b, o in enumerate(objs):
    print(f'table {b}: ' + ', '.join(CLASS_NAMES[SMALL_IDS[int(r[6])]] for r in o))

from PIL import Image
P, Cc = pad_clouds([scene_cloud(t, o) for t, o in zip(tables, objs)])
animate([P], OUT / 'generated.gif', color_from=256, colors=Cc)
Image.open(OUT / 'generated.gif').convert('RGB').save(OUT / 'generated.png')

# Snapshot grid: rows = scene after k objects (k = 1, 3, 6, final), columns = tables, labelled
from PIL import ImageDraw, ImageFont
K = max(len(o) for o in objs)
ks = sorted({1, 3, 6} & set(range(1, K))) + [K]
rows = []
for k in ks:
    P_k, C_k = pad_clouds([scene_cloud(t, o[:k]) for t, o in zip(tables, objs)])
    animate([P_k], OUT / f'iter_{k}.gif', color_from=256, colors=C_k)
    rows.append(Image.open(OUT / f'iter_{k}.gif').convert('RGB'))
    (OUT / f'iter_{k}.gif').unlink()
from PIL import ImageChops
bg = Image.new('RGB', rows[0].size, rows[0].getpixel((0, 0)))
boxes = [ImageChops.difference(im, bg).getbbox() for im in rows]          # drawn content of each row
top, bot = min(b[1] for b in boxes if b), max(b[3] for b in boxes if b)
pad_px = (bot - top) // 6
rows = [im.crop((0, max(0, top - pad_px), im.width, min(im.height, bot + 4 * pad_px))) for im in rows]
W, H = rows[0].size
cw = W // len(objs)                                     # width of one table
LW = cw * 3 // 4                                        # label column width
font = None
for name in ('/System/Library/Fonts/Supplemental/Arial.ttf', '/System/Library/Fonts/Helvetica.ttc', 'DejaVuSans.ttf'):
    try:
        font, small = ImageFont.truetype(name, cw // 7), ImageFont.truetype(name, cw // 11)
        break
    except OSError:
        pass
if font is None:
    font = small = ImageFont.load_default()
grid = Image.new('RGB', (LW + W, H * len(rows)), rows[0].getpixel((0, 0)))
draw = ImageDraw.Draw(grid)
for r, (k, im) in enumerate(zip(ks, rows)):
    grid.paste(im, (LW, H * r))
    draw.text((LW // 2, H * r + H // 2), f'k = {k}' if k < K else 'final', fill='black', font=font, anchor='mm')
    for b, o in enumerate(objs):                        # per-table count where it differs from the row's k
        note = f'{len(o)} objects' if k == K else (f'stopped at {len(o)}' if len(o) < k else '')
        if note:
            draw.text((LW + cw * b + cw // 2, H * r + H - cw // 14), note, fill='#555555', font=small, anchor='mm')
grid.save(OUT / 'iterations.png')
print('wrote', OUT / 'generated.png', OUT / 'iterations.png')
