"""Fill simple geometric table outlines with a trained 'clean' checkpoint, locally.
Runs the notebook's own cells (data/box stats, model, train() -> loads OUT/clean_ema.pt, samplers),
then calls fill_table on hand-made shapes. Usage (from the repo root): .venv/bin/python kevin_experiments/table_fill/sample_outline.py [ckpt.pt]"""
import json, math, shutil, sys
from pathlib import Path

ckpt = Path(sys.argv[1] if len(sys.argv) > 1 else 'kevin_experiments/table_fill/results/clean_ema.pt')
dst = Path('kevin_experiments/table_fill/results/clean_ema.pt')
dst.parent.mkdir(parents=True, exist_ok=True)
if ckpt.resolve() != dst.resolve():
    shutil.copy(ckpt, dst)                               # train() loads this and skips training

cells = [''.join(c['source']) for c in json.load(open('kevin_experiments/table_fill/table_fill_fm.ipynb'))['cells'] if c['cell_type'] == 'code']
def build_cache_from_tar(tar_path):
    """Cell 5's caching loop, reading .npz straight out of the tarball (the unpacked set is ~10+ GB).
    Uses the same label-aware scene_tokens() as the notebook. ponytail: tar order, not sorted(), so
    pick()'s random object subsets differ from Kaggle's; scenes are re-sorted by name so the val split
    matches. Box stats are 0.5/99.5% quantiles, so the effect is tiny."""
    import io, tarfile
    scenes, classes, sizes, n_big = {}, {}, [], 0
    with tarfile.open(tar_path, 'r|gz') as tf:
        for m in tqdm(tf, desc='caching from tar'):
            if not m.name.endswith('.npz'):
                continue
            d = np.load(io.BytesIO(tf.extractfile(m).read()))
            xyz = torch.from_numpy(d['xyz']).float().view(-1, 3)
            sem = torch.from_numpy(d['semantic_label']).long().view(-1) if 'semantic_label' in d.files else torch.zeros(len(xyz), dtype=torch.long)
            inst = torch.from_numpy(d['instance_label']).long().view(-1) if 'instance_label' in d.files else torch.zeros(len(xyz), dtype=torch.long)
            out = scene_tokens(xyz, sem, inst)
            if out is None:
                n_big += 1
                continue
            pts, cls = out
            scenes[m.name], classes[m.name] = pts, cls
            sizes.append(pts[:CACHE_NT, :2].amax(0) - pts[:CACHE_NT, :2].amin(0))
    print(f'kept {len(scenes)} scenes ({n_big} dropped)')
    keys = sorted(scenes)
    torch.save({'points': torch.stack([scenes[k] for k in keys]),
                'classes': torch.stack([classes[k] for k in keys])}, cache)


TAR = Path('data/TO-Scene/npz-TO-crowd.tar.gz')
for i in [0, 1, 2, 4, 5, 6, 7, 8, 12]:                   # setup, animate, data, model, train cfg, load, samplers, metrics
    src = cells[i]
    if i == 2:                                           # defs, then cache from the tarball, then the rest of the cell
        pre, post = src.split("\nif not cache.exists():")
        exec(pre)
        cache = OUT / 'TO_Crowd_clean_cache.pt'
        if not cache.exists():
            build_cache_from_tar(TAR)
        src = "if not cache.exists():" + post
    if i == 12:                                          # metric defs only, not the 128-scene eval
        src = src.split('\n\n\nev = ')[0]
    exec(src)
print('loaded', ckpt, '| center', center.tolist(), 'half', half.tolist())


def poly(n, r, rot=0.0):                                 # regular n-gon corners, radius r, at z = 0
    a = torch.arange(n) * 2 * math.pi / n + rot
    return torch.stack([r * a.cos(), r * a.sin(), torch.zeros(n)], 1)


def rect(w, d):
    return torch.tensor([[-w / 2, -d / 2, 0], [w / 2, -d / 2, 0], [w / 2, d / 2, 0], [-w / 2, d / 2, 0]])


a = torch.linspace(0, 2 * math.pi, 65)[:-1]
SHAPES = {                                               # metres; tables at z = 0 so they sit in the plot box
    'desk_1.4x0.7': rect(1.4, 0.7),
    'square_0.9': rect(0.9, 0.9),
    'round_d0.9': poly(64, 0.45),
    'oval_1.6x0.9': torch.stack([.8 * a.cos(), .45 * a.sin(), torch.zeros_like(a)], 1),
    'hexagon_r0.6': poly(6, 0.6),
    'triangle_r0.6': poly(3, 0.6, math.pi / 2),
    'bench_2.0x0.4': rect(2.0, 0.4),
}

from PIL import Image
stills = []
for name, top in SHAPES.items():
    x, frames = fill_table(top, n=3)
    animate(frames, OUT / f'shape_{name}.gif', color_from=NT)
    animate([x], OUT / f'shape_{name}_final.gif', color_from=NT)       # 1 frame = still
    stills.append(Image.open(OUT / f'shape_{name}_final.gif').convert('RGB'))
    print(f'{name:>14}: on-table rate {on_table(x):.1%}')

W, H = stills[0].size
grid = Image.new('RGB', (W, H * len(stills)))
for k, im in enumerate(stills):
    grid.paste(im, (0, H * k))
grid.save(OUT / 'shapes_grid.png')
print('wrote', OUT / 'shapes_grid.png')
