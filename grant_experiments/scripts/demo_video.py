"""The demo video (64 s, 1920x1080, with sound): the stacking transformer filling virtual tables in simulation, a
LiDAR-style switch to a real phone scan, then real tables filling up, all to an original soundtrack (soundtrack.py).

Run from grant_experiments:   uv run python scripts/demo_video.py
Needs the scans in captures/, the 3D models in assets/meshes/ and the simulation GIFs in assets/simulation/ (copied
from kevin_experiments). Writes outputs/presentation/demo.mp4. The rendered fills are kept in
outputs/presentation/demo_cache/ and reused on later runs (delete it to render them again).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import soundtrack  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / 'outputs' / 'presentation'
CACHE = OUT / 'demo_cache'
SIM = PROJECT / 'assets' / 'simulation'
W, H, FPS = 1920, 1080, 30
PW, PH = 1440, 1080                    # a phone picture (4:3), centred
PX = (W - PW) // 2
DURATION = 64.0
DARK = np.array([18, 20, 24], np.float32)
AMBER = (232, 165, 75)
LIGHT = (242, 238, 230)
GREY = (185, 194, 204)
CYAN = (90, 215, 255)
FONT = '/System/Library/Fonts/Avenir Next.ttc'
HEAVY, DEMI, MEDIUM, REGULAR = 8, 2, 5, 7

RUNS = {  # name: (scan in captures/, frame or None for the best one, theme, seed)
    'drone': ('clutterd_table.zip', None, 'a cozy study break: tea, cookies and a good book', 0),
    'office': ('office_table.zip', 15, 'office', 0),
    'art': ('office_table.zip', 15, 'art supplies', 0),
    'tea': ('office_table.zip', 15, 'tea party', 0),
    'dining': ('dining_table.zip', 18, 'dining', 0),
    'bathroom': ('bathroom_vanity.zip', 261, 'bathroom', 0),
    'kitchen': ('kitchen_counter.zip', 138, 'kitchen', 0),
}

# the timeline (s); 120 BPM, so a beat is 0.5 s and a bar 2 s
T_SIM, T_DENSE, T_GLITCH, T_TEXT, T_DOTS, T_DROP = 4.0, 12.0, 15.5, 16.0, 16.8, 18.0
T_FREE, T_TYPE, T_FILL, T_DESK, T_ROOMS, T_MONTAGE, T_END = 21.0, 23.0, 25.0, 32.0, 44.0, 50.0, 56.0
DESK = [('office', 32.0), ('art', 36.0), ('tea', 40.0)]
ROOMS = [('dining', 44.0, 'Dining table'), ('bathroom', 46.0, 'Bathroom vanity'), ('kitchen', 48.0, 'Kitchen counter')]
MONTAGE = [('drone', 'Workbench'), ('office', 'Desk, “office”'), ('tea', 'Desk, “tea party”'),
           ('dining', 'Dining table'), ('bathroom', 'Bathroom'), ('kitchen', 'Kitchen')]
SIM_TILES = ['stack_MesaTask_1.gif', 'stack_MesaTask_2.gif', 'stack_TO-Scene_0.gif', 'stack_InternScenes_scans_0.gif']
DENSE = 'mesatask_denoising_25_2.gif'


# ---------- the real fills, rendered once ----------

def turbo(x):
    x = np.clip(x, 0, 1)
    r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))))
    g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))))
    b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))))
    return np.clip(np.stack([r, g, b], -1), 0, 1)


def depth_dots(frame):
    """The phone's depth readings as a grid of dots coloured by distance (near warm, far cool), picture size."""
    depth = frame.depth
    dh, dw = depth.shape
    ys, xs = np.mgrid[0:PH, 0:PW]
    cy, cx = (ys + 0.5) * dh / PH, (xs + 0.5) * dw / PW
    iy, ix = np.minimum(cy.astype(int), dh - 1), np.minimum(cx.astype(int), dw - 1)
    distance = np.hypot(cy - iy - 0.5, cx - ix - 0.5) * PW / dw
    d = depth[iy, ix]
    valid = (d > 0) & (d < 3.0)
    lo, hi = np.percentile(depth[(depth > 0) & (depth < 3.0)], [2, 98])
    colour = turbo(1 - (d - lo) / (hi - lo))
    alpha = np.clip(2.3 - distance, 0, 1) * valid
    return (colour * alpha[..., None] * 255).astype(np.uint8)


def free_overlay(frame, table):
    """The free-space map drawn onto the photo: an amber square on every free 1 cm cell, and the table's outline."""
    from tablefill.scan import CELL
    height, width = frame.rgb.shape[:2]
    layer = Image.new('RGBA', (width, height))
    pen = ImageDraw.Draw(layer)
    centres = table.grid.centres()[table.free]
    half = CELL * 0.4
    corners = np.stack([centres + [dx, dy] for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half))], 1)
    points = table.to_camera(np.c_[corners.reshape(-1, 2), np.zeros(corners.size // 2)])
    pixels = ((points @ frame.K.T)[:, :2] / points[:, 2:]).reshape(-1, 4, 2)
    for quad, z in zip(pixels, points[::4, 2]):
        if z > 0.05:
            pen.polygon([tuple(p) for p in quad], fill=AMBER + (165,))
    outline = table.to_camera(np.c_[table.outline_xy, np.zeros(len(table.outline_xy))])
    outline_px = (outline @ frame.K.T)[:, :2] / outline[:, 2:]
    pen.line([tuple(p) for p in np.vstack([outline_px, outline_px[:1]])], fill=AMBER + (255,), width=5)
    return layer.resize((PW, PH), Image.LANCZOS)


def prepare():
    todo = [name for name in RUNS if not (CACHE / name / 'meta.json').exists()]
    if todo:
        from tablefill import fill, model, render, scan, stray, theme
        loaded = model.load()
        library = render.library_if_drawable(True)
        if library is None:
            raise SystemExit('The 3D models are needed (assets/meshes): see the README.')
        for name in todo:
            recording, index, prompt, seed = RUNS[name]
            frame, index = stray.load_frame(str(PROJECT / 'captures' / recording), index)
            table = scan.scan_table(frame)
            result = fill.fill(table, loaded, theme.resolve(prompt, loaded.class_names), seed=seed, library=library)
            pictures = render.growing_pictures(frame, table, result, library, PW)
            folder = CACHE / name
            folder.mkdir(parents=True, exist_ok=True)
            for k, picture in enumerate(pictures):
                Image.fromarray(np.clip(picture + 0.5, 0, 255).astype(np.uint8)).save(folder / f'{k:03d}.jpg', quality=94)
            if name == 'drone':
                Image.fromarray(depth_dots(frame)).save(folder / 'dots.png')
                free_overlay(frame, table).save(folder / 'free.png')
            (folder / 'meta.json').write_text(json.dumps({'frame': index, 'objects': result.names, 'prompt': prompt}))
            print(f'{name}: frame {index}, {len(result.names)} objects')
    runs = {}
    for name in RUNS:
        folder = CACHE / name
        meta = json.loads((folder / 'meta.json').read_text())
        meta['pictures'] = [np.asarray(Image.open(p).convert('RGB')) for p in sorted(folder.glob('[0-9][0-9][0-9].jpg'))]
        meta['backdrop'] = backdrop(meta['pictures'][0])
        runs[name] = meta
    runs['drone']['dots'] = np.asarray(Image.open(CACHE / 'drone' / 'dots.png').convert('RGB'), np.float32)
    runs['drone']['free'] = np.asarray(Image.open(CACHE / 'drone' / 'free.png'), np.float32) / 255
    return runs


def backdrop(picture):
    """The picture blurred, darkened and stretched across the whole frame, behind the 4:3 picture."""
    tall = round(PH * W / PW)
    small = Image.fromarray(picture).resize((W // 8, tall // 8), Image.BILINEAR).filter(ImageFilter.GaussianBlur(5))
    big = np.asarray(small.resize((W, tall), Image.BILINEAR), np.float32)
    top = (tall - H) // 2
    return big[top:top + H] * 0.32 + DARK * 0.4


# ---------- the simulation GIFs ----------

class Clip:
    """A GIF played over a span of time: only the frames the video will show are decoded, resized to `size`."""
    def __init__(self, path, crop_top, size, samples):
        image = Image.open(path)
        starts, t = [], 0
        for i in range(image.n_frames):
            image.seek(i)
            starts.append(t)
            t += image.info.get('duration') or 100
        self.starts = np.array(starts, float)
        self.build = self.starts[-1]
        wanted = set(self.index(p) for p in np.linspace(0, 1, samples))
        self.frames = {}
        for i in sorted(wanted):
            image.seek(i)
            picture = image.convert('RGB')
            picture = picture.crop((0, crop_top, picture.width, picture.height)).resize(size, Image.LANCZOS)
            self.frames[i] = np.asarray(picture, np.float32)

    def index(self, progress):
        return int(np.clip(np.searchsorted(self.starts, np.clip(progress, 0, 1) * self.build, 'right') - 1, 0, len(self.starts) - 1))

    def at(self, progress):
        i = self.index(progress)
        if i not in self.frames:
            i = min(self.frames, key=lambda k: abs(k - i))
        return self.frames[i]


def rounded_mask(width, height, radius):
    mask = Image.new('L', (width, height))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, width - 1, height - 1), radius, fill=255)
    return np.asarray(mask, np.float32)[..., None] / 255


# ---------- text ----------

_fonts, _sprites = {}, {}


def font(size, weight=DEMI):
    if (size, weight) not in _fonts:
        _fonts[size, weight] = ImageFont.truetype(FONT, size, index=weight)
    return _fonts[size, weight]


def spaced_width(text, face, spacing):
    pen = ImageDraw.Draw(Image.new('L', (1, 1)))
    return sum(pen.textlength(c, font=face) for c in text) + spacing * max(0, len(text) - 1)


def spaced_text(pen, xy, text, face, fill, spacing):
    x, y = xy
    for c in text:
        pen.text((x, y), c, font=face, fill=fill)
        x += pen.textlength(c, font=face) + spacing


def sprite(key, draw_it, size):
    """An RGBA picture (floats 0..1) drawn once and kept."""
    if key not in _sprites:
        image = Image.new('RGBA', size)
        draw_it(ImageDraw.Draw(image))
        _sprites[key] = np.asarray(image, np.float32) / 255
    return _sprites[key]


def caption(kicker, text):
    big, small = font(46, DEMI), font(24, DEMI)
    pen = ImageDraw.Draw(Image.new('L', (1, 1)))
    width = int(max(pen.textlength(text, font=big) if text else 0, spaced_width(kicker, small, 4) if kicker else 0)) + 68
    height = 40 + (38 if kicker else 0) + (58 if text else 0)

    def draw_it(pen):
        pen.rounded_rectangle((0, 0, width - 1, height - 1), 18, fill=(18, 20, 24, 214))
        y = 18
        if kicker:
            spaced_text(pen, (34, y), kicker, small, AMBER + (255,), 4)
            y += 38
        if text:
            pen.text((34, y - 4), text, font=big, fill=LIGHT + (255,))
    return sprite(('caption', kicker, text), draw_it, (width, height))


def blend(canvas, picture, x, y, opacity=1.0):
    """Paint an RGBA float picture (0..1) onto the canvas (0..255) at x, y."""
    h, w = picture.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0 or opacity <= 0:
        return
    part = picture[y0 - y:y1 - y, x0 - x:x1 - x]
    alpha = part[..., 3:4] * opacity
    canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1 - alpha) + part[..., :3] * 255 * alpha


def prompt_box(typed, cursor):
    width, height = PW - 80, 88
    label, words = font(26, DEMI), font(40, MEDIUM)

    def draw_it(pen):
        pen.rounded_rectangle((0, 0, width - 1, height - 1), 22, fill=(18, 20, 24, 222))
        spaced_text(pen, (34, 29), 'THEME', label, AMBER + (255,), 4)
        x = 34 + spaced_width('THEME', label, 4) + 30
        pen.text((x, height / 2), typed, font=words, anchor='lm', fill=LIGHT + (255,))
        if cursor:
            end = x + pen.textlength(typed, font=words) + 4
            pen.rectangle((end, 24, end + 3, height - 24), fill=AMBER + (255,))
    return sprite(('prompt', typed, cursor), draw_it, (width, height))


def ease(x):
    x = float(np.clip(x, 0, 1))
    return 1 - (1 - x) ** 3


def window(t, start, end, fade=0.25):
    """1 inside [start, end], easing in and out over `fade` seconds."""
    return min(ease((t - start) / fade), ease((end - t) / fade))


# ---------- the timeline ----------

def pop_times(count, start, longest, step=0.25):
    """When each object appears: on 8th notes, or 16ths if there are too many to fit in `longest` seconds."""
    if count * step > longest:
        step = 0.125
    if count * step > longest:
        step = longest / count
    return [start + k * step for k in range(count)]


def typing_times(text, start, length):
    return [start + length * (k + 1) / len(text) for k in range(len(text))]


def build_timeline(runs):
    timeline = {'pops': [], 'keys': [], 'captions': [], 'segments': {}}
    for k in range(len(SIM_TILES)):
        timeline['pops'].append(T_SIM + 0.5 * k)
    drone = runs['drone']
    drone['pops'] = pop_times(len(drone['objects']), T_FILL, 5.5)
    drone['typing'] = typing_times(drone['prompt'], T_TYPE + 0.1, 1.5)
    for name, start in DESK:
        run = runs[name]
        run['pops'] = pop_times(len(run['objects']), start + 1.0, 2.6)
        run['typing'] = typing_times(run['prompt'], start + 0.1, 0.6)
    for name, start, _ in ROOMS:
        run = runs[name]
        run['pops'] = pop_times(len(run['objects']), start + 0.5, 1.3, step=0.125)
        run['typing'] = typing_times(run['prompt'], start + 0.05, 0.35)
    for name in ['drone'] + [d[0] for d in DESK] + [r[0] for r in ROOMS]:
        timeline['pops'] += runs[name]['pops']
        timeline['keys'] += runs[name]['typing']
    timeline['pops'] += [T_MONTAGE + 0.5 * k for k in range(len(MONTAGE))]
    done = drone['pops'][-1] + 0.4
    timeline['captions'] = [
        (T_SIM + 0.3, T_DENSE - 0.1, 'IN SIMULATION', 'A transformer learns to set a table, one object at a time'),
        (T_DENSE + 0.3, T_GLITCH, 'IN SIMULATION', 'Trained on thousands of virtual tables'),
        (T_DOTS + 0.1, T_DROP - 0.05, 'REAL PHONE SCAN', 'Depth from the phone’s LiDAR'),
        (T_DROP + 0.15, T_FREE - 0.1, 'REAL PHONE SCAN', 'A real, cluttered workbench'),
        (T_FREE + 0.1, T_TYPE - 0.05, 'FREE SPACE', 'Only where the phone saw bare table'),
        (done, T_DESK - 0.1, '', 'Around the drones, never on them'),
        (T_DESK + 0.1, T_ROOMS - 0.1, 'ONE REAL DESK', 'Same desk, three themes'),
    ] + [(start + 0.05, start + 1.95, 'REAL PHONE SCAN', label) for _, start, label in ROOMS] + [
        (T_MONTAGE + 0.4, T_END - 0.1, 'FILLED IN SECONDS, ON A LAPTOP', 'Any table the phone can see'),
    ]
    timeline['whooshes'] = [T_DENSE] + [start for _, start in DESK] + [start for _, start, _ in ROOMS] + [T_MONTAGE]
    return timeline


# ---------- the frames ----------

class Video:
    def __init__(self, runs, timeline):
        self.runs, self.timeline = runs, timeline
        ys, xs = np.mgrid[0:H, 0:W]
        glow = np.exp(-(((xs - W / 2) / (W * 0.7)) ** 2 + ((ys - H / 2) / (H * 0.8)) ** 2))[..., None]
        self.plain = DARK + glow * np.array([10, 10, 12], np.float32)
        tile = (640, 420)
        samples = int((T_DENSE - T_SIM) * FPS)
        self.tiles = [Clip(SIM / name, 60, tile, samples) for name in SIM_TILES]
        self.tile_mask = rounded_mask(*tile, 16)
        self.dense = Clip(SIM / DENSE, 50, (1240, 852), int((T_GLITCH - T_DENSE) * FPS))
        self.dense_mask = rounded_mask(1240, 852, 20)
        self.glows = {}
        self.grid_still = None

    # pieces

    def place(self, canvas, picture, x, y, mask=None, scale=1.0, opacity=1.0):
        h, w = picture.shape[:2]
        if scale != 1.0:
            w2, h2 = max(1, round(w * scale)), max(1, round(h * scale))
            picture = np.asarray(Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).resize((w2, h2), Image.BILINEAR), np.float32)
            if mask is not None:
                mask = np.asarray(Image.fromarray((mask[..., 0] * 255).astype(np.uint8)).resize((w2, h2), Image.BILINEAR), np.float32)[..., None] / 255
            x, y, w, h = x + (w - w2) // 2, y + (h - h2) // 2, w2, h2
        alpha = (mask if mask is not None else np.ones((h, w, 1), np.float32)) * opacity
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        part, a = picture[y0 - y:y1 - y, x0 - x:x1 - x], alpha[y0 - y:y1 - y, x0 - x:x1 - x]
        canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1 - a) + part * a

    def grown(self, name, t):
        """The run's picture at time t: objects appear at their pop times with a short fade and a glow."""
        run = self.runs[name]
        pictures, pops = run['pictures'], run['pops']
        k = int(np.searchsorted(pops, t, 'right'))
        if k == 0:
            return pictures[0].astype(np.float32)
        dt = t - pops[k - 1]
        after = pictures[k].astype(np.float32)
        if dt >= 0.35:
            return after
        before = pictures[k - 1].astype(np.float32)
        picture = before + (after - before) * min(1.0, dt / 0.1)
        if (name, k) not in self.glows:
            changed = (np.abs(after - before).sum(-1) > 30).astype(np.uint8) * 255
            changed = Image.fromarray(changed).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(4))
            self.glows[name, k] = np.asarray(changed, np.float32)[..., None] / 255
        return picture + (255 - picture) * self.glows[name, k] * 0.45 * np.exp(-dt / 0.1)

    def real(self, name, t, zoom=1.0, flash=0.0, picture=None):
        canvas = self.runs[name]['backdrop'].copy()
        picture = self.grown(name, t) if picture is None else picture
        if zoom != 1.0:
            big = Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8)).resize((round(PW * zoom), round(PH * zoom)), Image.BILINEAR)
            left, top = (big.width - PW) // 2, (big.height - PH) // 2
            picture = np.asarray(big.crop((left, top, left + PW, top + PH)), np.float32)
        canvas[:, PX:PX + PW] = picture
        if flash > 0:
            canvas += (255 - canvas) * flash
        return canvas

    def prompt(self, canvas, name, t, shown_from, shown_until):
        run = self.runs[name]
        opacity = window(t, shown_from, shown_until, 0.15)
        if opacity <= 0:
            return
        typed_count = int(np.searchsorted(run['typing'], t, 'right'))
        typing = typed_count < len(run['prompt'])
        cursor = typing or (t - run['typing'][-1] < 0.6 and int(t * 4) % 2 == 0)
        box = prompt_box(run['prompt'][:typed_count], cursor)
        blend(canvas, box, PX + 40, 34, opacity)

    # scenes

    def title(self, t):
        canvas = self.plain.copy()
        out = 1 - ease((t - (T_SIM - 0.4)) / 0.4)
        kicker = sprite('title-kicker', lambda p: spaced_text(p, (0, 0), 'CS 180 FINAL PROJECT', font(30, DEMI), AMBER + (255,), 6), (700, 44))
        name = sprite('title', lambda p: p.text((0, 0), 'Fill My Table', font=font(160, HEAVY), fill=LIGHT + (255,)), (1200, 220))
        sub = sprite('title-sub', lambda p: p.text((0, 0), 'From virtual tables to your real one', font=font(44, MEDIUM), fill=GREY + (255,)), (1000, 70))
        widths = [spaced_width('CS 180 FINAL PROJECT', font(30, DEMI), 6), font(160, HEAVY).getlength('Fill My Table'),
                  font(44, MEDIUM).getlength('From virtual tables to your real one')]
        for picture, width, y, start in ((kicker, widths[0], 330, 0.3), (name, widths[1], 380, 0.55), (sub, widths[2], 600, 0.9)):
            rise = 20 * (1 - ease((t - start) / 0.6))
            blend(canvas, picture, int((W - width) / 2), int(y + rise), ease((t - start) / 0.6) * out)
        return canvas

    def grid(self, t):
        canvas = self.plain.copy()
        tile_w, tile_h = 640, 420
        x0, y0, gap = (W - 2 * tile_w - 28) // 2, 30, 28
        for k, clip in enumerate(self.tiles):
            appear = T_SIM + 0.5 * k
            if t < appear:
                continue
            progress = (t - appear - 0.2) / (T_DENSE - 0.6 - appear - 0.2)
            x, y = x0 + (k % 2) * (tile_w + gap), y0 + (k // 2) * (tile_h + gap)
            grow = ease((t - appear) / 0.35)
            self.place(canvas, clip.at(progress), x, y, self.tile_mask, scale=0.9 + 0.1 * grow, opacity=grow)
        return canvas

    def dense_scene(self, t):
        canvas = self.plain.copy()
        grow = ease((t - T_DENSE) / 0.35)
        progress = (t - T_DENSE - 0.1) / (T_GLITCH - 0.2 - T_DENSE - 0.1)
        self.place(canvas, self.dense.at(progress), (W - 1240) // 2, 20, self.dense_mask, scale=0.85 + 0.15 * grow, opacity=grow)
        if t < T_DENSE + 0.35:
            if self.grid_still is None:
                self.grid_still = self.grid(T_DENSE - 1e-3)
            canvas = self.grid_still * (1 - grow) + canvas * grow
        if t >= T_GLITCH:
            canvas = glitch(canvas, (t - T_GLITCH) / (T_TEXT - T_GLITCH), int(t * FPS))
        return canvas

    def text_card(self, t):
        canvas = self.plain.copy() * 0.6
        face = font(80, DEMI)
        text = 'But real tables aren’t empty.'
        words = sprite('but', lambda p: p.text((0, 0), text, font=face, fill=(255, 255, 255, 255)), (1300, 120))
        alpha = words[..., 3]
        x, y = int((W - face.getlength(text)) / 2), 470
        split = int(16 * np.exp(-(t - T_TEXT) / 0.15)) + (3 if int(t * FPS) % 5 == 0 else 0)
        fade = 1 - ease((t - (T_DOTS - 0.15)) / 0.15)
        h, w = alpha.shape
        for channel, dx in zip(range(3), (split, 0, -split)):
            region = canvas[y:y + h, x + dx:x + dx + w, channel]
            region += (LIGHT[channel] - region) * alpha[:, :region.shape[1]] * fade
        return canvas

    def dots(self, t):
        canvas = self.plain.copy() * 0.5
        sweep = PX + ease((t - T_DOTS) / 0.9) * (PW + 60)
        dots = self.runs['drone']['dots']
        xs = np.arange(PW) + PX
        shown = (xs < sweep).astype(np.float32)[None, :, None]
        twinkle = 1.0 if t < T_DOTS + 0.9 else 0.92 + 0.08 * np.sin(t * 40)
        region = canvas[:, PX:PX + PW]
        canvas[:, PX:PX + PW] = np.maximum(region, dots * shown * twinkle)
        if t < T_DOTS + 0.95:
            columns = np.arange(W)
            line = np.exp(-((columns - sweep) / 5) ** 2) + 0.35 * np.exp(-np.abs(columns - sweep) / 70) * (columns < sweep)
            canvas += line[None, :, None] * np.array(AMBER, np.float32) * 0.9
        return canvas

    def drone_scene(self, t):
        run = self.runs['drone']
        flash = 0.85 * np.exp(-(t - T_DROP) / 0.18)
        zoom = 1.0 + 0.06 * (1 - ease((t - T_DROP) / 0.6))
        canvas = self.real('drone', t, zoom=zoom, flash=flash)
        if T_FREE <= t < T_TYPE + 0.2:                     # the free cells in cyan (amber vanishes on a wooden table)
            free = run['free'][..., 3:4]
            sweep = ease((t - T_FREE) / 0.7) * (PW + 40)
            shown = (np.arange(PW) < sweep).astype(np.float32)[None, :, None]
            fade = 1 - ease((t - (T_TYPE - 0.25)) / 0.4)
            strength = shown * fade
            alpha = np.clip(free * 1.6, 0, 1) * 0.7 * strength
            region = canvas[:, PX:PX + PW] * (1 - 0.45 * strength)
            canvas[:, PX:PX + PW] = region * (1 - alpha) + np.array(CYAN, np.float32) * alpha
            if t < T_FREE + 0.75:
                columns = np.arange(PW)
                line = np.exp(-((columns - sweep) / 5) ** 2)
                canvas[:, PX:PX + PW] += line[None, :, None] * np.array(CYAN, np.float32)
        self.prompt(canvas, 'drone', t, T_TYPE - 0.1, T_DESK - 0.1)
        return canvas

    def desk_scene(self, t):
        name, start = max((d for d in DESK if d[1] <= t), key=lambda d: d[1])
        flash = 0.5 * np.exp(-(t - start) / 0.12)
        zoom = 1.0 + 0.03 * (1 - ease((t - start) / 0.4))
        canvas = self.real(name, t, zoom=zoom, flash=flash)
        self.prompt(canvas, name, t, start, start + 3.95)
        return canvas

    def room_scene(self, t):
        name, start, _ = max((r for r in ROOMS if r[1] <= t), key=lambda r: r[1])
        flash = 0.5 * np.exp(-(t - start) / 0.12)
        zoom = 1.0 + 0.03 * (1 - ease((t - start) / 0.4))
        canvas = self.real(name, t, zoom=zoom, flash=flash)
        self.prompt(canvas, name, t, start, start + 1.97)
        return canvas

    def montage(self, t):
        canvas = self.plain.copy()
        tile_w, tile_h, gap = 560, 420, 24
        x0, y0 = (W - 3 * tile_w - 2 * gap) // 2, 30
        mask = rounded_mask(tile_w, tile_h, 14) if not hasattr(self, 'montage_mask') else self.montage_mask
        self.montage_mask = mask
        for k, (name, label) in enumerate(MONTAGE):
            appear = T_MONTAGE + 0.5 * k
            if t < appear:
                continue
            if (name, 'small') not in self.glows:
                final = Image.fromarray(self.runs[name]['pictures'][-1]).resize((tile_w, tile_h), Image.LANCZOS)
                self.glows[name, 'small'] = np.asarray(final, np.float32)
            grow = ease((t - appear) / 0.3)
            x, y = x0 + (k % 3) * (tile_w + gap), y0 + (k // 3) * (tile_h + gap)
            picture = self.glows[name, 'small'] + (255 - self.glows[name, 'small']) * 0.4 * np.exp(-(t - appear) / 0.1)
            self.place(canvas, picture, x, y, mask, scale=0.9 + 0.1 * grow, opacity=grow)
            tag = sprite(('tag', label), lambda p, label=label: (p.rounded_rectangle((0, 0, font(24, DEMI).getlength(label) + 31, 43), 10,
                                                                                       fill=(18, 20, 24, 220)),
                                                                  p.text((16, 21), label, font=font(24, DEMI), anchor='lm', fill=LIGHT + (255,))),
                         (int(font(24, DEMI).getlength(label)) + 34, 46))
            blend(canvas, tag, x + 14, y + 14, grow)
        flash = 0.6 * np.exp(-(t - T_MONTAGE) / 0.12)
        return canvas + (255 - canvas) * flash

    def outro(self, t):
        canvas = self.plain.copy()
        lines = [('CS 180 FINAL PROJECT', font(30, DEMI), AMBER, 300, 0.2, 6),
                 ('Fill My Table', font(150, HEAVY), LIGHT, 350, 0.4, 0),
                 ('Scan a table. Type a theme. Fill it.', font(48, MEDIUM), LIGHT, 560, 0.8, 0),
                 ('Layout transformer trained on MesaTask-10K, TO-Scene and InternScenes  ·  3D models from MesaTask-10K',
                  font(26, REGULAR), GREY, 690, 1.3, 0)]
        out = 1 - ease((t - (DURATION - 1.5)) / 1.5)
        for text, face, colour, y, start, spacing in lines:
            width = spaced_width(text, face, spacing) if spacing else face.getlength(text)
            picture = sprite(('outro', text), lambda p, text=text, face=face, colour=colour, spacing=spacing:
                             spaced_text(p, (0, 0), text, face, colour + (255,), spacing) if spacing else
                             p.text((0, 0), text, font=face, fill=colour + (255,)), (int(width) + 10, int(face.size * 1.5)))
            rise = 16 * (1 - ease((t - T_END - start) / 0.6))
            blend(canvas, picture, int((W - width) / 2), int(y + rise), ease((t - T_END - start) / 0.6) * out)
        flash = 0.8 * np.exp(-(t - T_END) / 0.2)
        canvas = canvas + (255 - canvas) * flash
        return canvas * out + DARK * 0 * (1 - out)

    def frame(self, t):
        if t < T_SIM:
            canvas = self.title(t)
        elif t < T_DENSE:
            canvas = self.grid(t)
        elif t < T_TEXT:
            canvas = self.dense_scene(t)
        elif t < T_DOTS:
            canvas = self.text_card(t)
        elif t < T_DROP:
            canvas = self.dots(t)
        elif t < T_DESK:
            canvas = self.drone_scene(t)
        elif t < T_ROOMS:
            canvas = self.desk_scene(t)
        elif t < T_MONTAGE:
            canvas = self.room_scene(t)
        elif t < T_END:
            canvas = self.montage(t)
        else:
            canvas = self.outro(t)
        for start, end, kicker, text in self.timeline['captions']:
            opacity = window(t, start, end, 0.2)
            if opacity > 0:
                box = caption(kicker, text)
                rise = int(14 * (1 - opacity))
                blend(canvas, box, (W - box.shape[1]) // 2, H - 52 - box.shape[0] + rise, opacity)
        return np.clip(canvas, 0, 255).astype(np.uint8)


def glitch(picture, amount, seed):
    rng = np.random.default_rng(seed)
    out = picture.copy()
    shift = int(4 + 40 * amount)
    out[..., 0] = np.roll(picture[..., 0], shift, axis=1)
    out[..., 2] = np.roll(picture[..., 2], -shift, axis=1)
    for _ in range(int(3 + 12 * amount)):
        y, h = int(rng.integers(0, H - 60)), int(rng.integers(6, 70))
        out[y:y + h] = np.roll(out[y:y + h], int(rng.integers(-140, 140) * amount), axis=1)
    if rng.random() < 0.35 * amount:
        out *= 0.45
    return out


def main():
    import av
    OUT.mkdir(parents=True, exist_ok=True)
    runs = prepare()
    timeline = build_timeline(runs)
    for name, run in runs.items():
        print(f'{name:9s} {len(run["objects"]):2d} objects, last at {run["pops"][-1]:.2f} s' if 'pops' in run else name)
    music, levels = soundtrack.make(DURATION, {'drop': T_DROP, 'glitch': T_TEXT, 'end': T_END, 'arp_in': T_SIM, 'busy': T_ROOMS,
                                               'pops': timeline['pops'], 'keys': timeline['keys'], 'whooshes': timeline['whooshes']})
    print('soundtrack levels (RMS):', {k: round(v, 3) for k, v in levels.items()})
    audio_path, silent_path, final_path = CACHE / 'soundtrack.wav', CACHE / 'video.mp4', OUT / 'demo.mp4'
    soundtrack.write_wav(audio_path, music)
    video = Video(runs, timeline)
    with av.open(str(silent_path), 'w') as container:
        stream = container.add_stream('libx264', rate=FPS)
        stream.width, stream.height, stream.pix_fmt = W, H, 'yuv420p'
        stream.options = {'crf': '18', 'preset': 'medium'}
        for i in range(int(DURATION * FPS)):
            picture = video.frame(i / FPS)
            for packet in stream.encode(av.VideoFrame.from_ndarray(picture, format='rgb24')):
                container.mux(packet)
            if i % 300 == 0:
                print(f'  frame {i} ({i / FPS:.0f} s)')
        for packet in stream.encode():
            container.mux(packet)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(silent_path), '-i', str(audio_path), '-c:v', 'copy',
                    '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(final_path)], check=True)
    print(f'Wrote {final_path}')


if __name__ == '__main__':
    main()
