"""Bake Fig. 4 with transparent backgrounds: per theme, a 2x4 grid of the 8 table shapes as a generation video (2x
speed, plays once) and a spin video (one turn, 1.25x slower, loops). The white around each table (the white that
touches the frame's edge) becomes transparent; anti-aliased edges get partial alpha, so outlines stay smooth on any
colour. Each output frame is one source frame, so the motion is even. Writes VP9 WebM with alpha (Chrome, Firefox)
and HEVC .mov with alpha (Safari). Usage: bake_alpha.py <demo_gifs dir> <out dir> [theme ...]"""
import subprocess, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

gifs, out = Path(sys.argv[1]), Path(sys.argv[2])
SHAPES = ['circle', 'hexagon', 'oval', 'pentagon', 'polygon', 'rectangle', 'semicircle', 'square']
THEMES = sys.argv[3:] or ['bathroom', 'birthday', 'cafe', 'dinner-party', 'kitchen', 'none', 'office', 'picnic', 'studying', 'toys']
CELL = (480, 360)

def frames(path):
    im = Image.open(path); ims, ends, t = [], [], 0
    for k in range(im.n_frames):
        im.seek(k); t += im.info.get('duration', 80); ims.append(im.convert('RGB')); ends.append(t / 1000)
    return ims, np.array(ends)

def cutout(rgb):
    a = np.asarray(rgb).astype(np.float32)
    white = a.min(2) >= 250
    # thicken every drawn line by 3 px first, so a faint table edge with gaps still walls the tabletop off
    lab, _ = ndimage.label(white & ~ndimage.binary_dilation(~white, iterations=3))
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]); edge = edge[edge > 0]
    bg = ndimage.binary_dilation(np.isin(lab, edge), iterations=3) & white   # give back the 3 px taken from the background
    band = ndimage.binary_dilation(bg, iterations=2) & ~bg          # anti-aliased pixels next to the background
    alpha = np.ones(a.shape[:2], np.float32); alpha[bg] = 0
    # a band pixel is colour c blended over white with opacity al: c = al*x + (1-al)*255, smallest al that keeps x >= 0
    al = np.clip((255 - a[band].min(1)) / 255, 1e-3, 1)
    alpha[band] = al
    a[band] = np.clip((a[band] - (1 - al)[:, None] * 255) / al[:, None], 0, 255)
    alpha *= np.clip(ndimage.gaussian_filter((~bg).astype(np.float32), 0.7) * 1.4, 0, 1)   # feather the stair-stepped mask edge
    # resize premultiplied, so the colour hidden under transparent pixels can't bleed into the edges
    small = Image.fromarray(np.dstack([a, alpha * 255]).astype(np.uint8), 'RGBA').convert('RGBa').resize(CELL, Image.LANCZOS).convert('RGBA')
    out = np.asarray(small).copy()
    # give fully transparent pixels the nearest visible colour: the codec's chroma blur then has nothing white or black to smear in
    clear = out[..., 3] == 0
    if clear.any() and not clear.all():
        idx = ndimage.distance_transform_edt(clear, return_distances=False, return_indices=True)
        out[..., :3] = out[idx[0], idx[1], :3]
    return Image.fromarray(out, 'RGBA')

def bake(theme, kind, speed, fps, hold=0.0):
    cells = []
    for s in SHAPES:
        ims, ends = frames(gifs / f'{s}/{s}_{theme}_0_{kind}.gif')
        cells.append((lru_cache(None)(lambda k, ims=ims: cutout(ims[k])), ends))
    seconds = max(e[-1] for _, e in cells) / speed + hold
    n = round(seconds * fps)
    name = f'{theme}_{kind}'
    raw = ['-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', f'{4 * CELL[0]}x{2 * CELL[1]}', '-r', str(fps), '-i', '-']
    webm = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', *raw, '-c:v', 'libvpx-vp9', '-pix_fmt', 'yuva420p', '-b:v', '0', '-crf', '34',
                             '-row-mt', '1', '-deadline', 'good', '-cpu-used', '3', '-auto-alt-ref', '0', str(out / f'{name}.webm')], stdin=subprocess.PIPE)
    mov = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', *raw, '-vf', 'format=bgra', '-c:v', 'hevc_videotoolbox', '-alpha_quality', '0.75',
                            '-q:v', '60', '-tag:v', 'hvc1', '-movflags', '+faststart', str(out / f'{name}.mov')], stdin=subprocess.PIPE)
    for k in range(n):
        t = k / fps * speed + 1e-6                     # source time of this output frame
        grid = Image.new('RGBA', (4 * CELL[0], 2 * CELL[1]), (0, 0, 0, 0))
        for i, (cell, ends) in enumerate(cells):
            grid.paste(cell(min(int(np.searchsorted(ends, t, side='right')), len(ends) - 1)), ((i % 4) * CELL[0], (i // 4) * CELL[1]))
        b = grid.tobytes(); webm.stdin.write(b); mov.stdin.write(b)
    for p in (webm, mov): p.stdin.close(); p.wait()
    print(name, f'{seconds:.1f}s', n, 'frames', (out / f'{name}.webm').stat().st_size // 1024, 'KB webm', (out / f'{name}.mov').stat().st_size // 1024, 'KB mov', flush=True)

for theme in THEMES:
    bake(theme, 'spin', speed=0.8, fps=10)              # 72 frames per turn: at 0.8x, exactly one per output frame
    bake(theme, 'build', speed=2.0, fps=25, hold=0.4)   # GIF frames are 80 ms: at 2x, one source frame per output frame
