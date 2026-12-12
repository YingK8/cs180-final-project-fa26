"""Give the report's white-background renders transparent backgrounds: the white touching the image edge goes clear,
anti-aliased edges get partial alpha. PNGs are rewritten in place; GIFs become animated WebP (alpha) next to them.
Usage: make_transparent.py <file> ..."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

def cutout(rgb):
    a = np.asarray(rgb.convert('RGB')).astype(np.float32)
    white = a.min(2) >= 250
    lab, _ = ndimage.label(white & ~ndimage.binary_dilation(~white, iterations=2))   # thin outlines still wall areas off
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]); edge = edge[edge > 0]
    bg = ndimage.binary_dilation(np.isin(lab, edge), iterations=2) & white
    band = ndimage.binary_dilation(bg, iterations=2) & ~bg
    alpha = np.ones(a.shape[:2], np.float32); alpha[bg] = 0
    al = np.clip((255 - a[band].min(1)) / 255, 1e-3, 1)          # band pixel = al*x + (1-al)*white
    alpha[band] = al
    a[band] = np.clip((a[band] - (1 - al)[:, None] * 255) / al[:, None], 0, 255)
    alpha *= np.clip(ndimage.gaussian_filter((~bg).astype(np.float32), 0.6) * 1.4, 0, 1)
    a[alpha == 0] = 0
    return Image.fromarray(np.dstack([a, alpha * 255]).astype(np.uint8), 'RGBA')

for f in map(Path, sys.argv[1:]):
    im = Image.open(f)
    if f.suffix == '.gif':
        frames, durations = [], []
        for k in range(im.n_frames):
            im.seek(k); frames.append(cutout(im)); durations.append(im.info.get('duration', 80))
        out = f.with_suffix('.webp')
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, quality=82, alpha_quality=90, method=4)
    else:
        out = f; cutout(im).save(out, optimize=True)
    print(out, out.stat().st_size // 1024, 'KB', flush=True)
