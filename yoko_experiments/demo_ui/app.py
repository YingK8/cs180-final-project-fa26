"""Fill my table, from a webcam: Grant's tablefill with a webcam photo in place of the iPhone, and a chat with Claude.

    cd grant_experiments && uv sync && cd ..
    uv run --project grant_experiments python yoko_experiments/demo_ui/app.py
    # then open http://localhost:8766

1. Take a photo of a table with the webcam (or upload one). The table's corners and the things on it are found
   automatically from edges and colour (edge_table.py) and marked; drag the marks if they are off. Mask R-CNN then
   names the things it recognises (detect_table.py), if torchvision is installed. Type the table's width.
2. Things already on the table keep their boxes: new objects keep clear of them and hide behind them.
3. Pick a theme and press Fill: Grant's fill loop (Kevin's model) fills the free space, and Grant's renderer
   draws the objects into the photo with shadows.
4. Chat: "make it an office desk", "add two mugs", "remove 3", "make the bowls pink", "undo".

The 3D models come from grant_experiments/assets/meshes (Kevin's MesaTask library, not in git); without them the
objects are coloured boxes, still lit, shadowed and recolourable.
"""
import argparse
import base64
import io
import json
import secrets
import threading
import time
import traceback
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image, ImageDraw, ImageOps

import webcam_scan as W
import scene_edits as E
import chat as CH
import detect_table as D
import edge_table as ET
import explain as X
from tablefill import draw, fill, model, render, theme

HERE = Path(__file__).resolve().parent
PAGE = HERE / 'index.html'
PORT = 8766
MAX_SESSIONS = 8
MAX_PHOTOS = 8               # photos kept for silhouettes of edited boxes
SILHOUETTE_RGBA = (255, 179, 71)
MAX_PHOTO_SIDE = 1600
MAX_BODY_BYTES = 40 * 1024 * 1024


def data_url(picture, kind='JPEG'):
    buffer = io.BytesIO()
    picture.convert('RGB').save(buffer, kind, quality=88)
    return f'data:image/{kind.lower()};base64,' + base64.b64encode(buffer.getvalue()).decode()


def read_photo(text):
    """A data URL or base64 photo as RGB pixels (EXIF-turned, at most MAX_PHOTO_SIDE), and the factor applied."""
    data = base64.b64decode(text.split(',', 1)[-1])
    picture = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    factor = min(1.0, MAX_PHOTO_SIDE / max(picture.size))
    if factor < 1:
        picture = picture.resize((round(picture.width * factor), round(picture.height * factor)), Image.LANCZOS)
    return np.asarray(picture), factor


def silhouette_png(mask):
    """A thing's silhouette as a see-through PNG for the page: tinted inside, its outline solid."""
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[..., :3] = SILHOUETTE_RGBA
    from scipy import ndimage
    outline = mask & ~ndimage.binary_erosion(mask, iterations=max(1, round(max(mask.shape) / 150)), border_value=0)
    rgba[..., 3] = np.where(outline, 255, np.where(mask, 90, 0))
    buffer = io.BytesIO()
    Image.fromarray(rgba, 'RGBA').save(buffer, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def font(size):
    return draw.font(size)


class Session:
    """One photographed table: its scan, the objects on it now, their colours, and the turns to undo."""

    def __init__(self, frame, table, camera, theme_text, seed):
        self.frame, self.table, self.camera = frame, table, camera
        self.theme_text, self.seed = theme_text, seed
        self.result, self.styles, self.history = None, [], []
        self.brain, self.pictures, self.notes = None, {}, []

    def where(self, k):
        """Where object k is in the photo, in words."""
        box = self.result.boxes[k]
        u = W.project(self.table, self.frame.K, box[None, :3])[0, 0] / self.frame.rgb.shape[1]
        side = 'left' if u < 0.36 else 'right' if u > 0.64 else 'middle'
        eye = self.table.to_table(np.zeros(3))[:2]
        corners = np.array([[x, y] for x in self.table.outline_xy[:, 0] for y in self.table.outline_xy[:, 1]])
        near, far = np.linalg.norm(corners - eye, axis=1).min(), np.linalg.norm(corners - eye, axis=1).max()
        share = (np.linalg.norm(box[:2] - eye) - near) / max(far - near, 1e-6)
        distance = 'near' if share < 0.36 else 'far' if share > 0.64 else 'halfway back'
        return f'{side}, {distance}'

    def objects(self):
        out = []
        for k, name in enumerate(self.result.names):
            support = self.result.supports[k]
            out.append({'number': k, 'name': draw.label(name), 'type': name, 'where': self.where(k),
                        'colour': self.styles[k]['colour'] if self.styles[k] else None,
                        'on_top_of': int(support) if support >= 0 else None})
        return out

    def objects_text(self):
        lines = [f'{o["number"]}: {o["name"]} ({o["where"]})' + (f', on top of {o["on_top_of"]}' if o['on_top_of'] is not None else '')
                 + (f', recoloured {o["colour"]}' if o['colour'] else '') for o in self.objects()]
        return '\n'.join(lines) or '(no generated objects)'


MAX_JOBS = 8


class Job:
    """A fill running in the background: what it is doing now, and the steps decided so far, for the page to poll."""

    def __init__(self):
        self.status, self.steps, self.theme = 'Starting', [], None
        self.done, self.result, self.error = False, None, None


def user_message(problem):
    """(message, HTTP status) for an error raised while handling a request."""
    if isinstance(problem, KeyError):
        return str(problem).strip("'\""), 404
    if isinstance(problem, CH.NoClaude):
        return str(problem), 503
    if isinstance(problem, (ValueError, LookupError)):            # bad clicks or sizes; a theme nobody can look up
        return str(problem).strip("'\""), 400
    traceback.print_exception(problem)
    return f'{type(problem).__name__}: {problem}', 500


def theme_summary(chosen, text):
    """What the theme gives the fill, for the page: where it came from and the types it scores highest."""
    top = sorted(chosen.scores.items(), key=lambda item: -item[1])[:10]
    return {'text': text, 'origin': chosen.origin, 'table_type': chosen.table_type,
            'required': [draw.label(n) for n in chosen.required], 'excluded': [draw.label(n) for n in chosen.excluded],
            'top': [{'name': draw.label(n), 'score': round(float(v), 2)} for n, v in top],
            'off_theme_score': theme.OFF_THEME_SCORE}


class App:
    def __init__(self, brain_kind='auto', client=None, boxes=False):
        self.loaded = model.load()
        base = None if boxes else render.library_if_drawable()
        self.models_found = base is not None
        self.library = E.StyledLibrary(base if base is not None else E.BoxLibrary())
        self.brain_kind, self.client = brain_kind, client
        self.sessions = OrderedDict()
        self.photos = OrderedDict()                  # photo id -> (pixels, factor), for silhouettes of edited boxes
        self.lock = threading.Lock()                 # one fill or drawing at a time
        self.jobs = OrderedDict()                    # job id -> Job, for fills the page watches as they run

    def fill_library(self):
        return None if isinstance(self.library.base, E.BoxLibrary) else self.library

    def resolve_theme(self, text):
        return theme.resolve(text, self.loaded.class_names)

    def fill_table(self, session, theme_text, job=None):
        """Grant's fill, traced step by step (explain.py): the same decisions, each written down with its
        pictures. A job sees each step as soon as it is decided."""
        if job is not None:
            job.status = 'Reading the theme' + ('' if theme_text.strip().lower() in theme.saved_themes() or not theme_text.strip()
                                                else ' (not saved yet, so Claude is asked for its scores first)')
        chosen = self.resolve_theme(theme_text)
        summary = theme_summary(chosen, theme_text)
        if job is not None:
            job.theme, job.status = summary, 'Step 0: choosing what comes first'
        earlier, steps = [], []

        def record(step):
            page = X.for_page(step, session.table, session.frame.K, session.frame.rgb, earlier, data_url)
            if step.get('kind') == 'object':
                earlier.append(step['box'])
            steps.append(page)
            if job is not None:
                job.steps.append(page)
                job.status = f'Step {len(earlier)}: choosing what comes next' if page.get('kind') == 'object' else 'Stopped'
        heat = X.HEAT_SAMPLES if getattr(session, 'explain', True) else 0
        result, _ = X.traced_fill(session.table, self.loaded, chosen, seed=session.seed, library=self.fill_library(),
                                  heat_samples=heat, on_step=record)
        session.theme_text, session.notes = theme_text, list(result.notes)
        session.trace = {'theme': summary, 'steps': steps, 'heat_runs': max(heat, fill.DRAWS)}
        return E.with_models(result, self.library), [None] * len(result.names), chosen

    def draw_pictures(self, session):
        drawable = E.styled(session.result, session.styles)
        overlay = render.picture(session.frame, session.table, drawable, self.library)
        numbered = overlay.copy()
        pen = ImageDraw.Draw(numbered)
        size = max(14, round(numbered.width / 70))
        writing = font(size)
        tops = np.array([[b[0], b[1], b[2] + b[5] / 2] for b in session.result.boxes]).reshape(-1, 3)
        for k, (x, y) in enumerate(W.project(session.table, session.frame.K, tops) if len(tops) else []):
            text = str(k)
            box = pen.textbbox((x, y), text, font=writing, anchor='mm')
            pen.rounded_rectangle((box[0] - 5, box[1] - 3, box[2] + 5, box[3] + 3), radius=6, fill=(255, 255, 255), outline=(20, 20, 20), width=2)
            pen.text((x, y), text, font=writing, anchor='mm', fill=(10, 10, 10))
        session.pictures = {'overlay': overlay, 'numbered': numbered, 'top': draw.top_view(session.table, drawable)}

    def describe(self, session, trace=True, **extra):
        t = session.table
        return {'session': next(key for key, value in self.sessions.items() if value is session),
                'objects': session.objects(), 'theme': session.theme_text, 'seed': session.seed,
                'table_m': [round(float(t.size[0]), 3), round(float(t.size[1]), 3)],
                'depth_estimated': session.camera['depth_estimated'], 'focal_estimated': session.camera['focal_estimated'],
                'already_there': len(t.real_objects), 'notes': session.notes, 'boxes_only': not self.models_found,
                'images': {kind: data_url(picture, 'PNG' if kind == 'top' else 'JPEG') for kind, picture in session.pictures.items()},
                **({'trace': getattr(session, 'trace', None)} if trace else {}), **extra}

    def detect(self, request):
        """The table's corners and the things on it, found in the photo, in the photo's own pixels."""
        rgb, factor = read_photo(request['photo'])
        started = time.monotonic()
        found = D.detect(rgb, use_net=False)
        photo_id = secrets.token_urlsafe(9)
        self.photos[photo_id] = (rgb, factor)
        while len(self.photos) > MAX_PHOTOS:
            self.photos.popitem(last=False)
        scale = lambda values: [round(v / factor, 1) for v in values]
        things = []
        if found['corners']:
            colour = ET.table_colour(rgb, found['corners'], [t['box'] for t in found['things']])
            for t in found['things']:
                mask, _ = ET.silhouette(rgb, found['corners'], t['box'], colour)
                things.append(dict(t, box=scale(t['box']), mask=silhouette_png(mask)))
        return {'corners': [scale(c) for c in found['corners']] if found['corners'] else None,
                'things': things, 'problem': found['problem'], 'photo_id': photo_id,
                'seconds': round(time.monotonic() - started, 1)}

    def outline(self, request):
        """The silhouette of the thing in one (edited) box, as the page shows it."""
        if request.get('photo_id') not in self.photos:
            raise KeyError('That photo is no longer here; mark it again.')
        rgb, factor = self.photos[request['photo_id']]
        corners = np.asarray(request['corners'], float) * factor
        boxes = [[v * factor for v in box] for box in request.get('boxes', [])]
        box = [v * factor for v in request['box']]
        mask, _ = ET.silhouette(rgb, corners, box, ET.table_colour(rgb, corners, boxes))
        return {'mask': silhouette_png(mask)}

    def name(self, request):
        """Names for the boxes on the photo (Mask R-CNN), or none when torchvision is missing."""
        rgb, factor = read_photo(request['photo'])
        boxes = [[v * factor for v in box] for box in request.get('boxes', [])]
        try:
            return {'names': D.name_things(rgb, boxes)}
        except ImportError:
            return {'names': [None] * len(boxes)}

    def start_scene(self, request):
        """Start a fill in the background; the page polls job_state for its steps."""
        job, job_id = Job(), secrets.token_urlsafe(9)
        self.jobs[job_id] = job
        while len(self.jobs) > MAX_JOBS:
            self.jobs.popitem(last=False)

        def run():
            try:
                job.result = self.new_scene(request, job)
            except Exception as problem:
                job.error = user_message(problem)[0]
            finally:
                job.done = True
        threading.Thread(target=run, daemon=True).start()
        return {'job': job_id}

    def job_state(self, query):
        job = self.jobs.get(query.get('id', [''])[0])
        if job is None:
            raise KeyError('That fill is no longer here. Fill again.')
        since = int(query.get('since', ['0'])[0] or 0)
        return {'status': job.status, 'theme': job.theme, 'steps': job.steps[since:], 'done': job.done,
                'result': job.result if job.done else None, 'error': job.error}

    def new_scene(self, request, job=None):
        if job is not None:
            job.status = 'Reading the photo, the corners and the outlines of what is already there'
        rgb, factor = read_photo(request['photo'])
        corners = np.asarray(request['corners'], float) * factor
        things = [list(np.asarray(box, float) * factor) for box in request.get('things', [])]
        width_m = float(request['width_cm']) / 100
        depth_m = float(request['depth_cm']) / 100 if str(request.get('depth_cm') or '').strip() else None
        silhouettes = None
        if things:
            colour = ET.table_colour(rgb, corners, things)
            silhouettes = [ET.silhouette(rgb, corners, box, colour) for box in things]
        frame, table, camera = W.scan_from_photo(rgb, corners, width_m, depth_m, things, silhouettes)
        seed = int(request.get('seed') or 0)
        session = Session(frame, table, camera, str(request.get('theme', '')), seed)
        session.explain = bool(request.get('explain', True))
        started = time.monotonic()
        with self.lock:
            session.result, session.styles, chosen = self.fill_table(session, session.theme_text, job)
            if job is not None:
                job.status = 'Drawing the finished table into your photo (Grant\'s renderer)'
            self.draw_pictures(session)
        self.sessions[secrets.token_urlsafe(9)] = session
        while len(self.sessions) > MAX_SESSIONS:
            self.sessions.popitem(last=False)
        return self.describe(session, trace=job is None, seconds=round(time.monotonic() - started, 1),
                             theme_origin=chosen.origin, table_type=chosen.table_type)

    def apply(self, session, actions):
        """Do the actions in order; returns notes for the user about what could not be done."""
        notes = []
        for action in actions:
            kind = action['action']
            if kind == 'undo':
                if session.history:
                    session.result, session.styles = session.history.pop()
                else:
                    notes.append('nothing to undo')
                continue
            session.history.append((session.result, list(session.styles)))
            if kind == 'fill':
                session.seed += 1
                session.result, session.styles, _ = self.fill_table(session, action['theme'])
            elif kind == 'add':
                session.seed += 1
                chosen = self.resolve_theme(action['theme'])
                session.result, session.styles, added, more_notes = E.add_more(
                    session.table, session.result, session.styles, self.loaded, chosen, action['count'] or 3,
                    session.seed, self.library if self.fill_library() else E.BoxLibrary())
                if added == 0:
                    notes.append(f'no {action["theme"] or "objects"} fit in the space that is left')
                notes += more_notes
            elif kind == 'remove':
                session.result, session.styles, gone = E.remove(session.result, session.styles, action['objects'])
                stacked = sorted(set(gone) - set(action['objects']))
                if stacked:
                    notes.append(f'also removed {", ".join(map(str, stacked))}, which stood on them')
            elif kind in ('set_colour', 'reset'):
                for k in action['objects']:
                    if not 0 <= k < len(session.styles):
                        notes.append(f'there is no object {k}')
                    elif kind == 'reset':
                        session.styles[k] = None
                    else:
                        try:
                            E.colour_from_hex(action['colour'])
                        except ValueError:
                            notes.append(f'{action["colour"]!r} is not a colour')
                            break
                        strength = action['strength'] if 0 < action['strength'] <= 1 else E.DEFAULT_STRENGTH
                        session.styles[k] = {'colour': action['colour'].lower(), 'strength': strength}
        return notes

    def chat(self, request):
        session = self.sessions.get(request.get('session'))
        if session is None:
            raise KeyError('That table is no longer here (the app keeps the last few). Fill it again.')
        message = str(request.get('message', '')).strip()[:2000]
        if not message:
            raise ValueError('Type something first.')
        if session.brain is None:
            session.brain = CH.make_brain(self.brain_kind, self.client)
        reply, actions = session.brain.answer(message, session.objects_text(), session.pictures['numbered'])
        with self.lock:
            notes = self.apply(session, actions)
            if actions:
                self.draw_pictures(session)
        refilled = any(a['action'] == 'fill' for a in actions)
        return self.describe(session, trace=refilled, reply=reply + ''.join(f' ({note})' for note in notes), actions=actions)


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, content_type='application/json', status=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        address = urlparse(self.path)
        if address.path == '/':
            page = PAGE.read_text().replace('__THEMES__', json.dumps(sorted(theme.saved_themes())))
            return self.reply(page.encode(), 'text/html; charset=utf-8')
        if address.path == '/api/job':
            try:
                return self.reply(self.server.app.job_state(parse_qs(address.query)))
            except Exception as problem:
                message, status = user_message(problem)
                return self.reply({'error': message}, status=status)
        self.reply({'error': 'no such page'}, status=404)

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        if length > MAX_BODY_BYTES:
            return self.reply({'error': 'That photo is too large.'}, status=413)
        try:
            request = json.loads(self.rfile.read(length) or b'{}')
        except ValueError:
            return self.reply({'error': 'bad request'}, status=400)
        app = self.server.app
        try:
            if self.path == '/api/detect':
                return self.reply(app.detect(request))
            if self.path == '/api/outline':
                return self.reply(app.outline(request))
            if self.path == '/api/name':
                return self.reply(app.name(request))
            if self.path == '/api/scene':
                return self.reply(app.start_scene(request) if request.get('stream') else app.new_scene(request))
            if self.path == '/api/chat':
                return self.reply(app.chat(request))
        except Exception as problem:
            message, status = user_message(problem)
            return self.reply({'error': message}, status=status)
        self.reply({'error': 'no such page'}, status=404)

    def log_message(self, *arguments):
        pass


def warm_up_detector():
    """Loads the object namer (downloading its weights the first time) so the first photo is not slow."""
    try:
        D.model()
    except ImportError:
        print('torchvision is not installed: things found on the table will not be named.', flush=True)


def make_server(app, port=PORT, host='127.0.0.1'):
    server = ThreadingHTTPServer((host, port), Handler)
    server.app = app
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--port', type=int, default=PORT)
    parser.add_argument('--brain', choices=['auto', 'api', 'claude-code'], default='auto',
                        help='how the chat reaches Claude (auto: the API if ANTHROPIC_API_KEY is set, else Claude Code)')
    parser.add_argument('--boxes', action='store_true', help='draw coloured boxes even if the 3D models are there')
    args = parser.parse_args()
    print('Loading the model...', flush=True)
    app = App(args.brain, boxes=args.boxes)
    threading.Thread(target=warm_up_detector, daemon=True).start()
    try:
        server = make_server(app, args.port)
    except OSError:
        raise SystemExit(f'Port {args.port} is busy. Is the app already running?')
    print(f'Open http://localhost:{args.port}  (Ctrl-C stops)', flush=True)
    if not app.models_found:
        print('No 3D models in grant_experiments/assets/meshes: objects are coloured boxes.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
