"""Demo GIFs of one table being filled, drawn by the demo page itself (index.html's 3D view, in one of its looks).

    uv run --project grant_experiments --with mujoco --with coacd python yoko_experiments/demo_ui/make_demo_gifs.py \
        --shape square --theme cafe --out yoko_experiments/demo_ui/demo_gifs

For a table outline and a theme it writes three files, named <shape>_<theme>_<seed>:
  .json        everything the fill decided, step by step (each object's odds, support odds, box and flow), the final
               boxes with their 3D models and simulated paths, the outline and the camera: enough to draw the
               transformer's output and the histograms later, and to render the GIFs again (--scene) without filling
  _build.gif   the bare table, the boxes flying in, each box becoming its model, gravity
  _spin.gif    the finished table turning once: it loops for ever

The fill runs once, in Python (the same calls the app makes). The page then replays it in a headless Firefox on a
made-up clock, one frame at a time, and posts each frame back here.
"""
import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image

# the demo page and its app. DEMO_UI: another copy of that folder (the report's Fig. 4 was drawn by a copy with a restyled page)
HERE = Path(os.environ.get('DEMO_UI') or Path(__file__).resolve().parents[2] / 'final_deliverables' / 'demo_ui').resolve()
sys.path.insert(0, str(HERE))
import app as A  # noqa: E402
import explain as X  # noqa: E402
import scene_edits as E  # noqa: E402
from tablefill import fill as F, scan as S, theme  # noqa: E402

FIREFOX = os.environ.get('FIREFOX', '/Applications/Firefox.app/Contents/MacOS/firefox')
WIDTH, HEIGHT = 720, 540      # px of each frame
FPS = 12
BOX_GAP_MS = 350              # a new box starts flying in this long after the one before (as the fill outputs them)
SPIN_FRAMES = 72              # frames in one full turn
WHITE_PIXEL = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=='


def ring(count, radius_x, radius_y=None, turn=0.0):
    angle = turn + np.linspace(0, 2 * np.pi, count, endpoint=False)
    return np.c_[np.cos(angle) * radius_x, np.sin(angle) * (radius_y or radius_x)]


# table tops (m, centred, the long side along x, corners in order). All convex: the fill's inside test needs that
SHAPES = {
    'square': np.array([[-0.45, -0.45], [0.45, -0.45], [0.45, 0.45], [-0.45, 0.45]]),
    'rectangle': np.array([[-0.7, -0.4], [0.7, -0.4], [0.7, 0.4], [-0.7, 0.4]]),
    'circle': ring(72, 0.5),
    'oval': ring(72, 0.7, 0.42),
    'hexagon': ring(6, 0.55),
    'pentagon': ring(5, 0.55),
    'semicircle': np.array([[0.65 * np.cos(t), 0.65 * np.sin(t) - 0.28] for t in np.linspace(0, np.pi, 37)]),   # a D: flat side at the front
    'polygon': np.array([[-0.62, -0.3], [-0.1, -0.44], [0.55, -0.34], [0.68, 0.12], [0.2, 0.45], [-0.5, 0.36]]),   # irregular
}


def table_from_outline(outline):
    """(TableScan, K) for a bare table with this outline, seen from the front and above by a made-up camera."""
    outline = np.asarray(outline, float)
    lo, hi = outline.min(0), outline.max(0)
    grid = S.Grid(float(lo[0]), float(lo[1]), tuple(int(n) for n in np.ceil((hi - lo) / S.CELL).astype(int) + 1))
    inside = S.inside_polygon(grid.centres().reshape(-1, 2), outline).reshape(grid.shape)
    reach = float(np.linalg.norm(hi - lo))
    eye = np.array([0.0, -1.45 * reach, 1.05 * reach])                      # in the table's frame: in front, above
    forward = np.array([0.0, 0.0, 0.06]) - eye
    forward /= np.linalg.norm(forward)
    right = np.array([1.0, 0.0, 0.0])
    rotation = np.stack([right, np.cross(forward, right), forward])         # camera axes: x right, y down, z forward
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, -rotation @ eye
    K = np.array([[1.45 * WIDTH, 0, WIDTH / 2], [0, 1.45 * WIDTH, HEIGHT * 0.47], [0, 0, 1.0]])
    size = tuple(float(v) for v in sorted(hi - lo, reverse=True))
    return S.TableScan(pose, outline, size, grid, inside, inside.copy(), np.zeros(grid.shape, bool), inside.copy(), []), K


def fill(app, shape, theme_text, seed, max_objects=None):
    """The fill, as the app runs it: (table, K, steps, result). steps: what it decided for each object, for JSON."""
    table, K = table_from_outline(SHAPES[shape])
    steps = []

    def record(step):
        page = {key: value for key, value in step.items() if key != 'free_after'}
        where = dict(page.get('where') or {})
        where.pop('landings', None)                                         # the heatmap's runs: not drawn here
        page['where'] = where
        if step.get('kind') == 'object':
            page['colour'] = A.colour_hex(step['type'])
        steps.append(page)
    chosen = theme.resolve(theme_text, app.loaded.class_names)
    result, _ = X.traced_fill(table, app.loaded, chosen, seed=seed, library=app.fill_library(), heat_samples=0, on_step=record,
                              max_objects=max_objects or A.MAX_OBJECTS, keep_going=True, repeat_penalty=A.REPEAT_PENALTY,
                              min_support_p=A.MIN_SUPPORT_P, use_rule=False, max_retries=A.TYPES_PER_STEP)
    return table, K, steps, E.with_models(result, app.library)


def tims_models(app, result, seed):
    """(the result with the 3D model Tim's matching picks for each box, his matches), as the page's OK does with the
    Tim's switch on: a model near the box in size and of its class, with a flat top where something rests on it,
    kept at its real proportions. Without it each box gets the model its size came from, stretched to the box."""
    matches = app.match_scene(result, seed)
    return (replace(result, models=[c.asset_id for c in matches]), matches) if matches else (result, [])


def scene_of(app, table, K, steps, result, count=None, matches=(), **labels):
    """What the page needs to replay the fill's first count objects (all of them by default): they are simulated on
    their own, so each stands as it would without the later ones. Returns (the scene, JSON-ready; that result; paths)."""
    count = len(result.boxes) if count is None else count
    result = replace(result, boxes=result.boxes[:count], supports=result.supports[:count], names=result.names[:count], models=result.models[:count])
    kept, seen = [], 0
    for step in steps:                                                      # the steps up to the count-th object
        seen += step.get('kind') == 'object'
        if seen > count:
            break
        kept.append(step)
    session = SimpleNamespace(result=result, matches=list(matches[:count]), seed=labels.get('seed', 0))
    paths = app.settle(session)
    boxes = []
    for k, (box, name) in enumerate(zip(result.boxes, result.names)):
        mesh = app.mesh_of(session, k)
        if mesh and paths[k] is not None:
            mesh['path'] = paths[k]
        boxes.append({'box': [round(float(v), 4) for v in box], 'name': X.label(name), 'colour': A.colour_hex(name), 'tint': None, 'mesh': mesh})
    g = table.grid
    info = {'tag_from_table': None, 'camera_from_table': table.pose.round(6).tolist(),
            'camera': {'focal': float(K[0, 0]), 'cx': float(K[0, 2]), 'cy': float(K[1, 2])},
            'outline': np.asarray(table.outline_xy).round(4).tolist(),
            'top': {'png': WHITE_PIXEL, 'extent': [g.x0, g.y0, g.x0 + g.shape[0] * S.CELL, g.y0 + g.shape[1] * S.CELL]}}
    scene = {**labels, 'width': WIDTH, 'height': HEIGHT, 'fps': FPS, 'gap_ms': BOX_GAP_MS, 'spin_frames': SPIN_FRAMES,
             'info': info, 'steps': kept, 'boxes': boxes}
    return scene, result, paths


def fill_scene(app, shape, theme_text, seed, look, tims=True):
    table, K, steps, result = fill(app, shape, theme_text, seed)
    result, matches = tims_models(app, result, seed) if tims else (result, [])
    return scene_of(app, table, K, steps, result, matches=matches, shape=shape, theme=theme_text, seed=seed, look=look, tims=bool(matches))[0]


def stack_scene(app, base, theme_text, seed, look, tims=True, max_objects=12, view_turn_deg=45.0, fill_frame=0.94):
    """A fill in which only the first object, a base (a book), stands on the table: everything after it has to go on
    top of it or of what is already on it. The model is the same and so is its placement step: it gives an offset
    from the middle of the support's top, whether the support is the table or an object (model.placement_to_box's
    anchors). Only "does it fit on the table" is switched off here once the base is down. The camera is then framed
    closely on the pile, the table is not drawn, and there is no spin."""
    table, K = table_from_outline(SHAPES['square'])
    steps, fits_on_table = [], F.fits_on_table

    def record(step):
        page = {key: value for key, value in step.items() if key != 'free_after'}
        where = dict(page.get('where') or {})
        where.pop('landings', None)
        page['where'] = where
        if step.get('kind') == 'object':
            page['colour'] = A.colour_hex(step['type'])
        steps.append(page)
    chosen = replace(theme.resolve(theme_text, app.loaded.class_names), required=[base])
    F.fits_on_table = lambda free, size: not any(s.get('kind') == 'object' for s in steps) and fits_on_table(free, size)
    try:
        result, _ = X.traced_fill(table, app.loaded, chosen, seed=seed, library=app.fill_library(), heat_samples=0, on_step=record,
                                  max_objects=max_objects, keep_going=True, repeat_penalty=A.REPEAT_PENALTY,
                                  min_support_p=A.MIN_SUPPORT_P, use_rule=False, max_retries=A.TYPES_PER_STEP)
    finally:
        F.fits_on_table = fits_on_table
    result = E.with_models(result, app.library)
    result, matches = tims_models(app, result, seed) if tims else (result, [])
    scene = scene_of(app, table, K, steps, result, matches=matches, base=base, theme=theme_text, seed=seed, look=look, tims=bool(matches), spin=False, hide_table=True)[0]
    # the camera, close on the pile: the same height, turned about the vertical until the base is seen view_turn_deg
    # from square on, aimed at the pile's middle, and scaled so the boxes fill fill_frame of the frame
    boxes = np.asarray(result.boxes, float)
    corners = []
    for b in boxes:                                                               # each box's own eight corners, turned as it is
        c, s_ = np.cos(b[7]), np.sin(b[7])
        local = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * b[3:6] / 2
        corners.append(np.c_[local[:, 0] * c - local[:, 1] * s_, local[:, 0] * s_ + local[:, 1] * c, local[:, 2]] + b[:3])
    corners = np.concatenate(corners)
    turn = boxes[0, 7] + np.radians(view_turn_deg)
    about_up = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1.0]])
    rotation = table.pose[:3, :3] @ about_up.T                                    # the table frame turned under the camera
    seen = corners @ rotation.T
    centre = (seen.min(0) + seen.max(0)) / 2                                      # the middle of what the camera sees
    eye = (centre - [0, 0, 2.0]) @ rotation                                       # 2 m back along the view, in the table frame
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, -rotation @ eye
    per_metre = fill_frame * min(WIDTH / np.ptp(seen[:, 0]), HEIGHT / np.ptp(seen[:, 1]))   # px per m, without perspective
    away = float(pose[2, 3])                                                      # the table's middle, along the view
    scene['info'].update(camera_from_table=pose.round(6).tolist(), camera={'focal': per_metre * away, 'cx': WIDTH / 2, 'cy': HEIGHT / 2})
    scene['supports'] = [int(v) for v in result.supports]
    return scene


def dataset_scene(app, example, look, tims=True, **labels):
    """A training table (one example of the Kaggle run table-shape-exemplars) as a scene the page can replay: its own
    outline, boxes, classes and supports; the 3D models are picked here, as for a fill, and it is simulated the same."""
    boxes = np.asarray(example['boxes'], np.float32)
    order = np.argsort(boxes[:, 2] - boxes[:, 5] / 2, kind='stable')        # what carries comes before what it carries
    new = {int(old): k for k, old in enumerate(order)}
    supports = [new[example['supports'][old]] if example['supports'][old] >= 0 else -1 for old in order]
    table, K = table_from_outline(example['outline_xy'])
    result = F.FillResult(boxes[order], supports, [example['classes'][old] for old in order], np.zeros((0, 8), np.float32), table.free)
    result = E.with_models(result, app.library)
    result, matches = tims_models(app, result, 0) if tims else (result, [])
    return scene_of(app, table, K, [], result, matches=matches, look=look, tims=bool(matches), **labels,
                    dataset={key: example[key] for key in ('table_id', 'source', 'table_type', 'theme_fit', 'iou')})[0]


def plain(value):               # numpy and tensors, for json
    return value.tolist() if hasattr(value, 'tolist') else str(value)


# the page's clock: time only moves when the replay says so, so every frame is drawn at an exact moment
CLOCK = '''<script>
const __realTimeout = window.setTimeout.bind(window), __timers = []
let __clock = 0
performance.now = () => __clock
window.setTimeout = (run, ms = 0, ...given) => __timers.push({ at: __clock + (ms || 0), run, given })
window.clearTimeout = id => { if (__timers[id - 1]) __timers[id - 1].run = null }
window.requestAnimationFrame = () => 0
const __advance = ms => {
  __clock += ms
  for (let k = 0; k < __timers.length; k++) { const t = __timers[k]; if (t.run && t.at <= __clock) { const run = t.run; t.run = null; run(...t.given) } }
}
</script>'''
REPLAY = '''<script>
;(async () => {
  const say = (path, body) => fetch(path, { method: 'POST', body })
  try {
    const scene = await (await fetch('/scene.json')).json(), dt = 1000 / scene.fps
    look = scene.look; $('look').value = look; stage.classList.toggle('drawn', drawn())
    photoW = scene.width; photoH = scene.height; photo = new Image(); photoUrl = scene.info.top.png
    trace = { steps: scene.steps }; liveInfo = scene.info
    await startLive(scene.info)
    if (scene.hide_table) ar.edge.visible = false                  // no table drawn: only what stands on it, and the shadows
    for (const b of scene.boxes) if (b.mesh) loadModel(b.mesh.uid)
    await Promise.allSettled([...ar.models.values()])
    const sheet = document.createElement('canvas'); sheet.width = scene.width; sheet.height = scene.height
    const pen = sheet.getContext('2d'), count = { build: 0, spin: 0 }
    const settle = async () => {          // let loads and promises land, with the clock standing still
      await new Promise(done => __realTimeout(done, 0)); await Promise.allSettled([...ar.models.values()]); await new Promise(done => __realTimeout(done, 0))
    }
    const frame = async gif => {
      __advance(dt); await settle()
      track(__clock)                                               // draws; copied before anything else runs
      pen.clearRect(0, 0, sheet.width, sheet.height)
      if (!scene.alpha) { pen.fillStyle = '#fff'; pen.fillRect(0, 0, sheet.width, sheet.height) }   // alpha: the paper stays clear, as the page draws it
      pen.drawImage($('live'), 0, 0, sheet.width, sheet.height)
      const picture = await new Promise(done => sheet.toBlob(done, 'image/png'))
      await say(`/frame?gif=${gif}&i=${count[gif]++}`, picture)
    }
    const hold = async ms => { for (const until = __clock + ms; __clock < until;) await frame('build') }
    await hold(600)                                                // the bare table
    const flying = scene.steps.map((step, index) => ({ step, index })).filter(i => i.step.kind === 'object' && i.step.where && i.step.where.flow)
    for (let next = 0, due = 0; next < flying.length || flowQueue.length;) {     // the boxes, as the fill gives them
      if (next < flying.length && __clock >= due) { flowQueue.push(flying[next++]); due = __clock + scene.gap_ms }
      await frame('build')
    }
    await hold(500)
    rebuild(scene.boxes, SWAP_MS)                                  // the OK: each box becomes its model, then gravity
    const longest = Math.max(0, ...scene.boxes.map(b => b.mesh && b.mesh.path ? b.mesh.path.length : 0))
    await hold(scene.boxes.length * SWAP_MS + LOWER_MS + TILT_MS + 300 + longest * FRAME_MS + 800)
    if (scene.spin !== false) {
      startSpin(scene.info.top); ar.spin.drag = {}                 // held, so the turn is set here: one full turn
      for (let i = 0; i < scene.spin_frames; i++) { ar.spin.turn = 2 * Math.PI * i / scene.spin_frames; await frame('spin') }
    }
    await say('/done', 'ok')
  } catch (problem) { await say('/done', 'ERROR ' + problem.message + '\\n' + problem.stack) }
})()
</script>'''


def render_gifs(app, scene, out, name, replay=REPLAY, mesh_bytes=None, frames_dir=None):
    """Replay the scene in the page (headless Firefox) and write <name>_build.gif and <name>_spin.gif into out.
    replay: the script that drives the page. mesh_bytes(uid): a model's GLB, the app's library by default. frames_dir:
    write the frames as they are instead (PNG, with their alpha if scene['alpha']) to
    frames_dir/<name>/{build,spin}/0000.png ..., what report/bake_native.py and report/make_stills.py read."""
    mesh_bytes = mesh_bytes or app.mesh_file
    page = (HERE / 'index.html').read_text()
    assert '<body>' in page and '</body>' in page
    page = page.replace('<body>', '<body>' + ('<script>window.DARK_TABLE = true</script>' if scene.get('dark_table') else '') + CLOCK, 1).replace('</body>', replay + '<iframe src="/hold" hidden></iframe></body>', 1)
    frames, done, said = defaultdict(dict, build={}, spin={}), threading.Event(), []   # a replay may post other kinds too

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind='application/json', status=200):
            body = body if isinstance(body, bytes) else json.dumps(body, default=plain).encode()
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == '/':
                return self.reply(page.encode(), 'text/html; charset=utf-8')
            if path == '/scene.json':
                return self.reply(scene)
            if path == '/hold':                       # keeps the page "loading", so Firefox does not leave before the last frame
                done.wait(1800)
                return self.reply(b'ok', 'text/html')
            if path.startswith('/mesh/') and path.endswith('.glb'):
                return self.reply(mesh_bytes(unquote(path[len('/mesh/'):-len('.glb')])), 'model/gltf-binary')
            if path == '/fonts/Penlore.otf':
                return self.reply((HERE / 'fonts' / 'Penlore.otf').read_bytes(), 'font/otf')
            self.reply({'error': 'not here'}, status=404)

        def do_POST(self):
            address = urlparse(self.path)
            body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            if address.path == '/frame':
                query = parse_qs(address.query)
                frames[query['gif'][0]][int(query['i'][0])] = body
            elif address.path == '/done':
                said.append(body.decode())
                done.set()
            else:
                return self.reply({'error': 'not here'}, status=404)
            self.reply({})

        def log_message(self, *arguments):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as scratch:
            subprocess.run([FIREFOX, '--headless', '--no-remote', '--profile', scratch, f'--window-size={WIDTH + 400},{HEIGHT + 300}',
                            '--screenshot', str(Path(scratch) / 'last.png'), f'http://127.0.0.1:{server.server_address[1]}/'],
                           capture_output=True, timeout=1800)
    finally:
        done.set()
        server.shutdown()
    if not said or said[0] != 'ok':
        raise RuntimeError(f'the page did not finish the replay: {said[0] if said else "no word from it"}')
    if frames_dir:
        for kind, pictures in frames.items():
            folder = Path(frames_dir) / name / kind
            folder.mkdir(parents=True, exist_ok=True)
            for i in sorted(pictures):
                (folder / f'{i:04d}.png').write_bytes(pictures[i])
        return [(Path(frames_dir) / name / kind, len(pictures)) for kind, pictures in frames.items()]
    written = []
    final = out / f'{name}_final.png'                            # the finished scene, as one picture
    Image.open(io.BytesIO(frames['build'][max(frames['build'])])).convert('RGB').save(final)
    written.append((final, 1))
    for gif, hold_last_ms in (('build', 1500), ('spin', 0)):
        if not frames[gif]:
            continue
        pictures = [Image.open(io.BytesIO(frames[gif][i])).convert('RGB') for i in sorted(frames[gif])]
        durations = [round(1000 / scene['fps'])] * len(pictures)
        durations[-1] += hold_last_ms
        # one palette for the whole GIF, taken from its last frame (every model is in it), so colours do not flicker
        palette = pictures[-1].quantize(255, method=Image.Quantize.MEDIANCUT)
        colours = palette.getpalette()[:765]                     # its lightest colour is the paper: keep that pure white
        lightest = max(range(0, len(colours), 3), key=lambda k: sum(colours[k:k + 3]))
        colours[lightest:lightest + 3] = [255, 255, 255]
        palette = Image.new('P', (1, 1))
        palette.putpalette(colours)
        white = lightest // 3
        coloured = []
        for picture in pictures:                                   # PIL's nearest-colour search is coarse: it sends white to a near-white
            indexed = np.array(picture.quantize(palette=palette, dither=Image.Dither.NONE))
            indexed[(np.asarray(picture) == 255).all(-1)] = white
            frame = Image.fromarray(indexed, 'P')
            frame.putpalette(colours)
            coloured.append(frame)
        path = out / f'{name}_{gif}.gif'
        coloured[0].save(path, save_all=True, append_images=coloured[1:], duration=durations, loop=0, optimize=False, disposal=1)
        written.append((path, len(pictures)))
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--shape', choices=sorted(SHAPES), default='square')
    parser.add_argument('--theme', default='cafe', help='a saved theme (grant_experiments/themes.json); another one asks Claude for its scores')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--look', choices=['plan', 'flat', 'textured'], default='flat', help="the page's look: line drawing, flat colour, or textured")
    parser.add_argument('--out', type=Path, default=HERE / 'demo_gifs')
    parser.add_argument('--no-tims', action='store_true', help="each box keeps the model its size came from, stretched to the box, instead of Tim's matched model")
    parser.add_argument('--stack-on', metavar='TYPE', help='the special scene: this type (book) alone on the table, and everything else stacked on it')
    parser.add_argument('--dataset', type=Path, help='shape_exemplars.json from the Kaggle run table-shape-exemplars: draw the training table most like each shape and theme into <out>/<shape>/dataset/; a shape the training data does not have gets OUT_OF_DISTRIBUTION.md instead')
    parser.add_argument('--scene', type=Path, help='a .json written earlier: render it again without filling')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    app = A.App()
    if args.scene:
        scene = json.loads(args.scene.read_text())
        scene['look'] = args.look
        name = args.scene.stem
    elif args.dataset:
        found = json.loads(args.dataset.read_text())
        for shape, entry in found['shapes'].items():
            folder = args.out / shape / 'dataset'
            folder.mkdir(parents=True, exist_ok=True)
            if not entry['in_distribution']:
                (folder / 'OUT_OF_DISTRIBUTION.md').write_text(
                    f"# {shape}: out of distribution\n\nNo training table's outline overlaps this shape by {found['in_distribution_iou']} or more "
                    f"(intersection over union); the nearest of {found['training_tables']} overlaps it by {entry['best_iou']}.\n")
                print(f'{shape}: out of distribution (nearest overlap {entry["best_iou"]})', flush=True)
                continue
            for theme_text, examples in entry['themes'].items():
                name = f'{shape}_{theme_text.replace(" ", "-")}_dataset'
                if (folder / f'{name}_spin.gif').exists() or not examples:
                    continue
                scene = dataset_scene(app, examples[0], args.look, tims=not args.no_tims, shape=shape, theme=theme_text)
                (folder / f'{name}.json').write_text(json.dumps(scene, default=plain))
                print(f'{folder / (name + ".json")}: {len(scene["boxes"])} objects, table {examples[0]["table_id"]} ({examples[0]["source"]})', flush=True)
                render_gifs(app, scene, folder, name)
        return
    elif args.stack_on:
        scene = stack_scene(app, args.stack_on, args.theme, args.seed, args.look, tims=not args.no_tims)
        name = f'stack-on-{args.stack_on}_{args.theme.replace(" ", "-")}_{args.seed}'
        (args.out / f'{name}.json').write_text(json.dumps(scene, default=plain))
        print(f'{args.out / (name + ".json")}: {len(scene["boxes"])} objects, resting on {scene["supports"]}', flush=True)
    else:
        scene = fill_scene(app, args.shape, args.theme, args.seed, args.look, tims=not args.no_tims)
        name = f'{args.shape}_{args.theme.replace(" ", "-")}_{args.seed}'
        (args.out / f'{name}.json').write_text(json.dumps(scene, default=plain))
        print(f'{args.out / (name + ".json")}: {len(scene["boxes"])} objects', flush=True)
    for path, count in render_gifs(app, scene, args.out, name):
        print(f'{path}: {count} frames, {path.stat().st_size / 1e6:.1f} MB', flush=True)


if __name__ == '__main__':
    main()
