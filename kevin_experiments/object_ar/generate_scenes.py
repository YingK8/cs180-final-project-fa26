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
args = ap.parse_args()

NB = 'kevin_experiments/object_ar/object_ar_fm.ipynb'
cells = [''.join(c['source']) for c in json.load(open(NB))['cells'] if c['cell_type'] == 'code']
for c in cells[:7]:          # setup, data defs, data cache, model, training defs, load weights, sampling
    exec(c)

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
