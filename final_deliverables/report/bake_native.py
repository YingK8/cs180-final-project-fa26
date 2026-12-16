"""Bake Fig. 4 from frames the demo rendered with a transparent background (WebGL alpha, so edges and the translucent
bounding boxes keep true partial alpha): per theme, a 2x4 grid of the 8 table shapes as a generation video (2x speed,
plays once) and a spin video (one turn, 1.25x slower, loops). Each output frame is one source frame. Writes VP9 WebM with
alpha (Chrome, Firefox) and HEVC .mov with alpha (Safari). Usage: bake_native.py <frames dir> <out dir> [theme ...]
comparison_renders.py bakes Results C's grids with bake() too."""
import subprocess, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

SHAPES = ['circle', 'hexagon', 'oval', 'pentagon', 'polygon', 'rectangle', 'semicircle', 'square']
THEMES = ['bathroom', 'birthday', 'cafe', 'dinner-party', 'kitchen', 'none', 'office', 'picnic', 'studying', 'toys']
CELL = (480, 360)

def frames(d, kind):
    """The scene's PNG frames (80 ms each, as in the GIFs; the build holds its last frame 1.5 s)."""
    paths = sorted(d.glob('*.png'))
    ends = 0.08 * np.arange(1, len(paths) + 1)
    if kind == 'build': ends[-1] += 1.5
    return paths, ends

def load_cell(path):
    """Shrink premultiplied, so edges do not pick up a dark or white fringe; give clear pixels the nearest visible
    colour, so the codec has nothing to smear into the edges."""
    im = Image.open(path).convert('RGBA').convert('RGBa').resize(CELL, Image.LANCZOS).convert('RGBA')
    a = np.array(im); clear = a[..., 3] == 0
    if clear.any() and not clear.all():
        idx = ndimage.distance_transform_edt(clear, return_distances=False, return_indices=True)
        a[..., :3] = a[idx[0], idx[1], :3]
    return Image.fromarray(a, 'RGBA')

def bake(folders, kind, name, columns, speed, fps, hold=0.0):
    """One video pair <name>.webm and <name>.mov: the folders' frames side by side, columns to a row."""
    cells = []
    for folder in folders:
        paths, ends = frames(folder, kind)
        cells.append((lru_cache(None)(lambda k, paths=paths: load_cell(paths[k])), ends))
    seconds = max(e[-1] for _, e in cells) / speed + hold
    n = round(seconds * fps)
    out, name, size = Path(name).parent, Path(name).name, (columns * CELL[0], -(-len(folders) // columns) * CELL[1])
    raw = ['-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', f'{size[0]}x{size[1]}', '-r', str(fps), '-i', '-']
    webm = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', *raw, '-c:v', 'libvpx-vp9', '-pix_fmt', 'yuva420p', '-b:v', '0', '-crf', '34',
                             '-row-mt', '1', '-deadline', 'good', '-cpu-used', '3', '-auto-alt-ref', '0', str(out / f'{name}.webm')], stdin=subprocess.PIPE)
    mov = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', *raw, '-vf', 'format=bgra', '-c:v', 'hevc_videotoolbox', '-alpha_quality', '0.75',
                            '-q:v', '60', '-tag:v', 'hvc1', '-movflags', '+faststart', str(out / f'{name}.mov')], stdin=subprocess.PIPE)
    for k in range(n):
        t = k / fps * speed + 1e-6                     # source time of this output frame
        grid = Image.new('RGBA', size, (0, 0, 0, 0))
        for i, (cell, ends) in enumerate(cells):
            grid.paste(cell(min(int(np.searchsorted(ends, t, side='right')), len(ends) - 1)), ((i % columns) * CELL[0], (i // columns) * CELL[1]))
        g = np.asarray(grid); webm.stdin.write(g.tobytes())
        pm = g.copy(); pm[..., :3] = (g[..., :3].astype(np.uint16) * g[..., 3:] // 255).astype(np.uint8)
        mov.stdin.write(pm.tobytes())                # Safari composites HEVC alpha as premultiplied
    for p in (webm, mov): p.stdin.close(); p.wait()
    print(name, f'{seconds:.1f}s', n, 'frames', (out / f'{name}.webm').stat().st_size // 1024, 'KB webm', (out / f'{name}.mov').stat().st_size // 1024, 'KB mov', flush=True)

if __name__ == '__main__':
    frames_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    for theme in sys.argv[3:] or THEMES:
        cells = lambda kind: [frames_dir / f'{s}_{theme}_0' / kind for s in SHAPES]
        bake(cells('spin'), 'spin', out / f'{theme}_spin', 4, speed=0.8, fps=10)              # 72 frames per turn: at 0.8x, exactly one per output frame
        bake(cells('build'), 'build', out / f'{theme}_build', 4, speed=2.0, fps=25, hold=0.4)   # GIF frames are 80 ms: at 2x, one source frame per output frame
