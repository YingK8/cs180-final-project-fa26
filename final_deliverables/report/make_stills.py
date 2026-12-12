"""Report renders from the demo's alpha frames: animated WebP for build/spin, PNG for the final frame.
Usage: make_stills.py <frames dir> <report dir>"""
import sys
from pathlib import Path
from PIL import Image

F, R = Path(sys.argv[1]), Path(sys.argv[2])
def load(scene, kind): return [Image.open(p).convert('RGBA') for p in sorted((F / scene / kind).glob('*.png'))]
def webp(ims, out, hold=0):
    d = [80] * len(ims); d[-1] += hold
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=d, loop=0, quality=85, alpha_quality=100, method=4)
    print(out.relative_to(R), out.stat().st_size // 1024, 'KB')
def final(scene, out):
    load(scene, 'build')[-1].save(out, optimize=True); print(out.relative_to(R), out.stat().st_size // 1024, 'KB')

webp(load('rectangle_bathroom_0', 'build'), R / 'demo_gifs/rectangle/rectangle_bathroom_0_build.webp', 1500)
webp(load('rectangle_bathroom_0', 'spin'), R / 'demo_gifs/rectangle/rectangle_bathroom_0_spin.webp')
final('rectangle_bathroom_0', R / 'demo_gifs/rectangle/rectangle_bathroom_0_final.png')
webp(load('stack-on-book_studying_0', 'build'), R / 'demo_gifs/stack on objects/stack-on-book_studying_0_build.webp', 1500)
final('stack-on-book_studying_0', R / 'demo_gifs/stack on objects/stack-on-book_studying_0_final.png')
for n in ['001', '005', '010', '015', '020', '027']:
    final(f'n{n}', R / f'object_sweep/n{n}_final.png')
