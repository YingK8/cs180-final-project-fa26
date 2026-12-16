"""Fill this table: Grant's tablefill from one camera photo in place of the iPhone's LiDAR, with a prompt that fills the
table and then changes it through Claude.

    cd grant_experiments && uv sync && cd ..
    uv run --project grant_experiments python yoko_experiments/demo_ui/app.py
    # then open http://localhost:8766 (on a phone: see README.md, "On a phone")

1. Take a photo. The table's corners and the things on it are found automatically from edges and colour
   (edge_table.py); drag the marks if they are off. The front edge is assumed DEFAULT_WIDTH_CM wide.
2. Things already on the table keep their outlines: new objects keep clear of them and hide behind them.
3. The first prompt is the theme: Grant's fill loop (Kevin's model) fills the free space, and Grant's renderer
   draws the objects into the photo with shadows.
4. Later prompts go to Claude: "add two mugs", "remove 3", "make the bowls pink", "undo".

The 3D models come from grant_experiments/assets/meshes (Kevin's MesaTask library, not in git); without them the
objects are coloured boxes, still lit, shadowed and recolourable.
"""
import argparse
import base64
import io
import json
import os
import sys
import secrets
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw, ImageOps

import webcam_scan as W
import tag as T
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
MAX_PHOTO_SIDE = 1600
MAX_BODY_BYTES = 40 * 1024 * 1024
DEFAULT_WIDTH_CM = 120       # without a typed length, one photo cannot tell the table's size
TAG_CM = 3.6                 # side of one of the board's black squares; measure yours and pass --tag-cm
MANIFEST = {'name': 'Fill this table', 'short_name': 'Fill table', 'start_url': '/', 'display': 'standalone',
            'background_color': '#ffffff', 'theme_color': '#ffffff',
            'icons': [{'src': '/icon.svg', 'sizes': 'any', 'type': 'image/svg+xml'}]}
ARUCO_JS = 'https://cdn.jsdelivr.net/npm/js-aruco2@2.0.0/src/'
TAG_PAGE = '''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Board to print</title>
<style>body {{ font: 15px system-ui, sans-serif; margin: 1.5cm; background: #fff }}
#board {{ display: grid; grid-template-columns: repeat({cols}, {cell}cm); padding: {margin}cm; width: fit-content; background: #fff }}
#board svg {{ display: block; width: 100%; height: auto }}</style></head>
<body><div id="board"></div>
<p>Print at 100% scale (no "fit to page"), or show it on a tablet lying flat. Measure one black square's side: if it is
not {cm} cm, start the app with <code>--tag-cm</code> and what you measured. Lay it flat on the table, in view.</p>
<script src="''' + ARUCO_JS + '''cv.js"></script><script src="''' + ARUCO_JS + '''aruco.js"></script>
<script>const d = new AR.Dictionary('ARUCO_MIP_36h12')
document.getElementById('board').innerHTML = Array.from({{ length: {count} }}, (_, k) => d.generateSVG(k)).join('')</script></body></html>'''
ICON = (b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><rect width="100" height="100" rx="22" fill="#fff"/>'
        b'<path d="M18 70 30 36h40l12 34z" fill="#4be07b"/><circle cx="44" cy="52" r="7" fill="#e63c3c"/></svg>')
MAX_OBJECTS = 40          # the fill does not stop by itself: it goes on until this many, or until nothing more fits
MIN_SUPPORT_P = 0.1       # what an object rests on is drawn only among supports the model gives at least this (else a
                          # cake on a mug at 0.3% while the table had 62%, or a teapot on a teapot); the likeliest always stays
TYPES_PER_STEP = 20       # items tried per step before the fill gives up. Placed by the model alone (no rule moving an
                          # object), a full-ish table turns many away. On a 1.6 m cafe table: 6 (Grant's) gave 10 objects
                          # in 12 s, 20 gave 17 in 44 s, 100 gave 40 in 242 s with up to 23 s waiting for one object
REPEAT_PENALTY = 1.5      # off an item's log-odds per copy already placed (Grant's 0.7 gives 9 to 12 kinds in 30 objects on a
                          # cafe table, 1.5 gives 18 to 21 in 32 to 40: without the model's stop, its favourites repeat)


def tim_bridge():
    """Tim's matching of a box to a 3D model (stackgen/bridge.py). It imports MuJoCo: start the app with --with mujoco."""
    os.environ.setdefault('MUJOCO_GL', 'glfw')     # its own default, egl, does not exist on a Mac; nothing is drawn with it
    sys.path.insert(0, str(HERE.parents[1] / 'tim_experiments' / 'stack_datagen'))
    try:
        from stackgen import bridge
    except ImportError as error:
        raise ValueError(f"Tim's matching needs MuJoCo: restart the app with --with mujoco ({error}).") from error
    return bridge


PIECES_FOLDER = HERE / '.collision_pieces'     # one .npz per 3D model: its convex pieces, worked out once
CARRY_DIP_M = 0.025         # a model carries things on what faces up within this of its highest point: the library's plates
                            # and trays have their wells up to 2 cm below their rims (measured), a vase's inside is far deeper
START_GAP_M = 0.01          # each model starts this far above what it rests on, and comes down onto it
SETTLE_S = 2.5              # the models, set in their places, are simulated for at most this long,
FPS = 30                    # their poses sent this many times a second


TOP_PX = 900                 # the flattened table top's long side


def table_top(session):
    """The table top cut out of the photo and seen from straight above: RGBA over the table's map (rows: far side
    first, as the obstacles picture), see-through outside the outline. Each pixel is the photo's colour where its
    point on the table plane is seen (bilinear)."""
    g, t = session.table.grid, session.table
    x1, y1 = g.x0 + g.shape[0] * X.CELL, g.y0 + g.shape[1] * X.CELL
    step = max(x1 - g.x0, y1 - g.y0) / TOP_PX
    xs = g.x0 + (np.arange(round((x1 - g.x0) / step)) + 0.5) * step
    ys = y1 - (np.arange(round((y1 - g.y0) / step)) + 0.5) * step
    x, y = np.meshgrid(xs, ys)
    px = W.project(t, session.frame.K, np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1))
    rgb = session.frame.rgb
    colour = np.stack([ndimage.map_coordinates(rgb[..., c].astype(float), [px[:, 1], px[:, 0]], order=1, mode='nearest')
                       for c in range(3)], -1).reshape(*x.shape, 3)
    mask = Image.new('L', (len(xs), len(ys)), 0)
    ImageDraw.Draw(mask).polygon([((ox - g.x0) / step, (y1 - oy) / step) for ox, oy in t.outline_xy], fill=255)
    picture = Image.fromarray(colour.clip(0, 255).astype(np.uint8), 'RGB').convert('RGBA')
    picture.putalpha(mask)
    return picture


def data_url(picture, kind='JPEG'):
    buffer = io.BytesIO()
    (picture if kind == 'PNG' else picture.convert('RGB')).save(buffer, kind, quality=88)
    return f'data:image/{kind.lower()};base64,' + base64.b64encode(buffer.getvalue()).decode()


def read_photo(text):
    """A data URL or base64 photo as RGB pixels (EXIF-turned, at most MAX_PHOTO_SIDE), and the factor applied."""
    data = base64.b64decode(text.split(',', 1)[-1])
    picture = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    factor = min(1.0, MAX_PHOTO_SIDE / max(picture.size))
    if factor < 1:
        picture = picture.resize((round(picture.width * factor), round(picture.height * factor)), Image.LANCZOS)
    return np.asarray(picture), factor


def colour_hex(name):
    return '#%02x%02x%02x' % tuple(int(round(v * 255)) for v in E.class_colour(name))


def hull(mask, origin, factor=1.0):
    """The convex hull of a thing's silhouette, as [x, y] points on the photo the page sent."""
    from scipy.spatial import ConvexHull, QhullError
    rows, cols = np.nonzero(mask)
    points = np.column_stack([cols, rows]) + origin
    points = np.concatenate([points, points + [1, 0], points + [0, 1], points + [1, 1]])   # pixel corners, not centres
    try:
        points = points[ConvexHull(points).vertices]
    except (QhullError, ValueError):
        pass                                                 # a line or a dot: send it as it is
    return [[round(x / factor, 1), round(y / factor, 1)] for x, y in points[:200]]


def font(size):
    return draw.font(size)


class Session:
    """One photographed table: its scan, the objects on it now, their colours, and the turns to undo."""

    def __init__(self, frame, table, camera, theme_text, seed):
        self.frame, self.table, self.camera = frame, table, camera
        self.theme_text, self.seed = theme_text, seed
        self.result, self.styles, self.history = None, [], []
        self.brain, self.pictures, self.notes = None, {}, []
        self.tag_from_table, self.factor = None, 1.0     # set when the photo has the tag
        self.matches = []                                # Tim's choice per box, when the OK used it
        self.own_models = None                           # (the result with Tim's models, the models it had before)
        self.paths, self.paths_for = [], None            # each model's simulated drop (App.settle), for that result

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
        self.ar = None                # what the live view needs, as soon as the table is known (see App.ar_info)
        self.stop = False             # set by the page's stop button; the fill ends before its next object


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
        self.bridge, self.shape_index = None, None   # Tim's matching, loaded on its first use
        self.pieces = {}                                 # model uid: its convex pieces for the physics (collision_pieces)
        self.brain_kind, self.client = brain_kind, client
        self.sessions = OrderedDict()
        self.photos = OrderedDict()                  # photo id -> (pixels, factor), for silhouettes of edited boxes
        self.lock = threading.Lock()                 # one fill or drawing at a time
        self.jobs = OrderedDict()                    # job id -> Job, for fills the page watches as they run
        self.tag_m = TAG_CM / 100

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
        session.models_placed = False                               # boxes only, until the person says OK (place_models)

        def record(step):
            page = X.for_page(step, session.table, session.frame.K, session.frame.rgb, earlier, data_url)
            if step.get('kind') == 'object':
                earlier.append(step['box'])
                page['colour'] = colour_hex(step['type'])
            steps.append(page)
            if job is not None:
                job.steps.append(page)
                job.status = f'Step {len(earlier)}: choosing what comes next' if page.get('kind') == 'object' else 'Stopped'
        heat = X.HEAT_SAMPLES if getattr(session, 'explain', True) else 0
        result, _ = X.traced_fill(session.table, self.loaded, chosen, seed=session.seed, library=self.fill_library(),
                                  heat_samples=heat, on_step=record, stop=lambda: job is not None and job.stop,
                                  max_objects=MAX_OBJECTS, keep_going=True, repeat_penalty=REPEAT_PENALTY,
                                  min_support_p=MIN_SUPPORT_P, use_rule=False,   # placed by the model alone: no jumps
                                  max_retries=TYPES_PER_STEP)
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
                'scale_from': 'tag' if session.tag_from_table is not None else 'assumed', 'ar': self.ar_info(session),
                'models_placed': getattr(session, 'models_placed', True),
                **({'trace': getattr(session, 'trace', None)} if trace else {}), **extra}

    def ar_info(self, session, boxes=True):
        """What the page's 3D view needs to draw the objects on the table: the camera's lens (in the page's photo
        pixels) and its pose for the photo, where the tag lies on the table (None without one: then the view stays
        on the photo; with one it follows the live camera), the table's outline, and the objects (table frame, metres,
        z up)."""
        K, f = session.frame.K, session.factor
        tag = session.tag_from_table
        out = {'tag_from_table': tag.round(5).tolist() if tag is not None else None, 'tag_m': self.tag_m,
               'board': {'cols': T.COLS, 'rows': T.ROWS, 'pitch_m': self.tag_m * (1 + T.GAP)},
               'camera_from_table': np.asarray(session.table.pose).round(6).tolist(),
               'camera': {'focal': float(K[0, 0] / f), 'cx': float(K[0, 2] / f), 'cy': float(K[1, 2] / f)},
               'outline': np.asarray(session.table.outline_xy).round(4).tolist()}
        g = session.table.grid                    # what already stands on the table, as a picture to lay on it
        out['obstacles'] = {'png': data_url(Image.fromarray(X.obstacles(session.table), 'RGBA'), 'PNG'),
                            'extent': [g.x0, g.y0, g.x0 + g.shape[0] * X.CELL, g.y0 + g.shape[1] * X.CELL]}
        if getattr(session, 'top', None) is None:
            session.top = {'png': data_url(table_top(session), 'PNG'), 'extent': out['obstacles']['extent']}
        out['top'] = session.top
        if boxes and session.result is not None:
            placed = getattr(session, 'models_placed', True)              # False: boxes only, until OK
            out['boxes'] = [{'box': [round(float(v), 4) for v in box], 'name': X.label(name), 'colour': (session.styles[k] or {}).get('colour') or colour_hex(name),
                             'tint': (session.styles[k] or {}).get('colour'), 'mesh': self.mesh_of(session, k) if placed else None}
                            for k, (box, name) in enumerate(zip(session.result.boxes, session.result.names))]
            for k, path in enumerate(session.paths if placed and session.paths_for is session.result else []):
                if path is not None and out['boxes'][k]['mesh']:
                    out['boxes'][k]['mesh']['path'] = path
        return out

    def mesh_of(self, session, k):
        """Object k's 3D model (mesh_info), with Tim's match if the OK used it for this object."""
        uid, matches = session.result.models[k], session.matches
        match = matches[k] if k < len(matches) and matches[k].asset_id == (uid or '').split('|')[0] else None
        return self.mesh_info(uid, session.result.boxes[k], match)

    def settle(self, session):
        """Real physics once the models are in place: Tim's MuJoCo scene (stackgen/sim.py), every 3D model as convex
        pieces that keep its hollows (collision_pieces), starting at rest just above where the fill put it, START_GAP_M clear of its support (the page lowers it there first, as an
        animation), then gravity for all at once: on the table (the floor, z = 0) and on each other. Per object its pose [x, y, z, qw, qx, qy, qz] FPS times a second until all are
        still (None without a model). All None without MuJoCo or if the simulation blows up."""
        n = len(session.result.boxes)
        try:
            tim_bridge()
            from stackgen import assets as tim_assets, sim
            import trimesh
        except (ValueError, ImportError) as error:
            print(f'No physics for the models: {error}')
            return [None] * n
        placements, objects = [], []
        foot, top = {}, {}            # per simulated object: where its foot starts (m above the table), and its model's height
        supports = list(getattr(session.result, 'supports', []))
        for k, box in enumerate(session.result.boxes):
            info = self.mesh_of(session, k)
            if info is None:
                continue
            fit = np.asarray(info['fit'])
            hulls = [trimesh.Trimesh(piece @ fit[:3, :3].T + fit[:3, 3]).convex_hull for piece in self.collision_pieces(info['uid'])]   # in the object's own frame
            name = f'demo-{id(session)}-{k}-{info["uid"]}'
            sim.register_asset(tim_assets.asset_from_pieces(name, '', [(hull.vertices, hull.faces) for hull in hulls], n_points=64))
            x, y, z, _, _, height, _, yaw = (float(v) for v in box)
            # it starts START_GAP_M clear of what it rests on: the table, or the top of that object's model as it really is
            # (Tim's model can be taller than the box it stands for, and a model started inside another is thrown out)
            under = supports[k] if k < len(supports) else -1
            foot[k] = (foot[under] + top[under] if under in foot else max(0.0, z - height / 2)) + START_GAP_M
            top[k] = max(float(hull.vertices[:, 2].max()) for hull in hulls)
            placements.append(sim.Placement(name, np.array([x, y, foot[k]]), np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])))
            objects.append(k)
        if not placements:
            return [None] * n
        scene = sim.Scene(placements)
        frames = [scene.poses()]
        for _ in range(int(SETTLE_S * FPS)):
            scene.step(round(1 / FPS / scene.timestep))
            frames.append(scene.poses())
            if not np.isfinite(frames[-1]).all() or np.abs(frames[-1][:, :3] - frames[0][:, :3]).max() > 0.5:
                print('The physics blew up; the models stay where the fill put them.')
                return [None] * n
        frames = np.array(frames)
        moving = np.flatnonzero(np.abs(frames - frames[-1]).max(axis=(1, 2)) > 1e-4)       # cut the still end
        frames = frames[:moving[-1] + 2] if len(moving) else frames[-1:]
        paths = [None] * n
        for j, k in enumerate(objects):
            paths[k] = frames[:, j].round(5).tolist()
        return paths

    def collision_pieces(self, uid):
        """The model's shape for the physics, in its own frame: convex pieces (each its corner points) that keep its
        hollows, so a bowl stays a bowl and things rest inside it. CoACD with Tim's settings (build_assets.coacd_hulls);
        slow the first time a model is met (a bowl: 20 s), so kept in memory and in PIECES_FOLDER. Without CoACD
        (start the app with --with coacd): the model's one convex hull, as a filled lump."""
        if uid in self.pieces:
            return self.pieces[uid]
        file = PIECES_FOLDER / f'{uid}.npz'
        if file.exists():
            with np.load(file) as saved:
                pieces = [saved[key] for key in saved.files]
        else:
            points = np.concatenate([part.positions for part in self.library.base.model(uid).parts]).astype(float)
            try:
                import trimesh
                from stackgen import build_assets
                mesh = trimesh.Trimesh(points, np.arange(len(points)).reshape(-1, 3))
                mesh.merge_vertices()                                  # the model comes as separate triangles
                pieces = [v for v in build_assets.coacd_hulls(np.asarray(mesh.vertices), np.asarray(mesh.faces)) if len(v) >= 4]
            except ImportError as error:
                print(f'No CoACD, so {uid} collides as its convex hull: restart the app with --with coacd ({error}).')
                return [points]                                        # not kept: CoACD may be there next time
            PIECES_FOLDER.mkdir(exist_ok=True)
            np.savez_compressed(file, *pieces)
        self.pieces[uid] = pieces
        return pieces

    def mesh_info(self, uid, box, match=None):
        """An object's 3D model for the live view: its uid (served at /mesh/<uid>.glb) and the 4x4 from the model's
        frame into the object's own (centred, bottom at 0, not yet turned). Its own model (the one its size was drawn
        from) is fitted to its box as Grant's renderer does; Tim's match keeps its real size times his one scale, and
        his turn. None: a box."""
        if not uid or not self.models_found:
            return None
        uid = uid.split('|')[0]                                  # a recoloured copy's original
        if match is None:
            own = [0, 0, float(box[5]) / 2, *map(float, box[3:6]), 0, 0]
        else:
            size = np.asarray(match.ext) * match.scale                 # the library's size in metres (the files are not)
            own = [0, 0, float(size[2]) / 2, *map(float, size), 0, match.yaw_offset]
        return {'uid': uid, 'fit': self.library.base.model(uid).to_box(own).round(6).tolist()}

    def place_models(self, request):
        """The OK after a fill: the boxes become 3D models. tims: Tim's choice for every box at once
        (bridge.choose_real), now that the whole table is known; else each box's own model. Asked again (the switch
        flipped after the OK), it places them anew the other way."""
        session = self.sessions.get(request.get('session'))
        if session is None:
            raise KeyError('That table is no longer here (the app keeps the last few). Fill it again.')
        changed = False
        # ponytail: after a chat edit the result is a new one, so its own models can no longer be brought back
        if session.own_models and session.own_models[0] is session.result:      # back to each box's own model
            session.result, session.matches, session.own_models, changed = replace(session.result, models=session.own_models[1]), [], None, True
        if request.get('tims'):
            matches = self.match_scene(session.result, session.seed)
            if matches:
                own = session.result.models
                session.matches, session.result = matches, replace(session.result, models=[c.asset_id for c in matches])
                session.own_models, changed = (session.result, own), True
        if changed:
            self.draw_pictures(session)
        session.models_placed = True
        session.paths, session.paths_for = self.settle(session), session.result
        return self.describe(session, trace=False)

    def match_scene(self, result, seed):
        """Tim's bridge.choose_real over the MesaTask library: for each box, in order of how high it is stacked, the
        model nearest in size after one scale, with a bonus for its own class, a flat top if something rests on it,
        a penalty per earlier use, and a random half turn. [] without the 3D models or without boxes."""
        if not self.models_found or not len(result.boxes):
            return []
        if self.bridge is None:
            self.bridge = tim_bridge()
        B = self.bridge
        if self.shape_index is None:
            # ponytail: every model counts as upright, and its flat top is measured from its triangles (flat_top_share),
            # not from Tim's geometry cache (geometry.geom_cache), which would also give the top's true shape and slope
            entries = []
            tops = self.flat_top_shares(CARRY_DIP_M)
            for class_name, models in self.library.base.entries.items():
                B.CLASS_WORDS.setdefault(class_name, set()).add(class_name)     # each class is its own word: the class bonus
                for uid, size in models:
                    sx, sy, sz = map(float, size)
                    share = tops[uid]
                    entries.append(dict(asset_id=uid, rest_idx=0, quat=[1.0, 0, 0, 0], ext=[sx, sy, sz], ctr=[0.0, 0, 0],
                                        top_area=share * sx * sy, top_inr=share ** 0.5 * min(sx, sy) / 2, top_h=sz, top_slope=0.0, top_poly=[],
                                        mass=1.0, word=class_name, category=class_name, prob=1.0, upright=True, margin=90.0,
                                        points=np.zeros((1, 3))))
            self.shape_index = B.ShapeIndex.from_entries('mesatask', entries)
        supports = np.asarray(result.supports, int)
        levels = []
        for support in supports:
            levels.append(0 if support < 0 else levels[support] + 1)
        scene = {'boxes': np.asarray(result.boxes, float), 'supports': supports, 'classes': list(result.names), 'levels': levels}
        return B.choose_real(scene, pool=self.shape_index, seed=seed)

    def flat_top_shares(self, dip_m):
        """{model: how much of its footprint is flat top, 0 to 1}: the area of its triangles that face up (within 20
        degrees) and lie within dip_m of its highest point (a plate's well counts, a vase's inside does not), over the
        area of its footprint's box. What Tim's matching needs to know before it puts something on a model. Read
        from every model once (about 15 s) and kept in PIECES_FOLDER/flat_tops.json."""
        file = PIECES_FOLDER / 'flat_tops.json'
        shares = json.loads(file.read_text()) if file.exists() else {}
        missing = [(uid, size) for models in self.library.base.entries.values() for uid, size in models if uid not in shares]
        for uid, size in missing:
            triangles = np.concatenate([part.positions for part in self.library.base.model(uid).parts]).astype(float).reshape(-1, 3, 3)
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            twice_area = np.linalg.norm(normals, axis=1)
            low, high = triangles.reshape(-1, 3).min(0), triangles.reshape(-1, 3).max(0)
            dip = dip_m * (high[2] - low[2]) / max(float(size[2]), 1e-6)          # dip_m in the model's own units
            on_top = (normals[:, 2] > 0.94 * twice_area) & (triangles[:, :, 2].mean(1) >= high[2] - dip)
            shares[uid] = float(min(1.0, twice_area[on_top].sum() / 2 / max((high[0] - low[0]) * (high[1] - low[1]), 1e-12)))
        if missing:
            PIECES_FOLDER.mkdir(exist_ok=True)
            file.write_text(json.dumps(shares))
        return shares

    def mesh_file(self, uid):
        base = self.library.base
        if not self.models_found or not any(uid == u for models in base.entries.values() for u, _ in models):
            raise KeyError('No such model.')
        return base.archive.read(f'{uid}.glb') if base.archive else base.files[uid].read_bytes()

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
            top = W.outline_px(found['corners'], found.get('round', False))
            colour = ET.table_colour(rgb, top, [t['box'] for t in found['things']])
            for t in found['things']:
                mask, origin = ET.silhouette(rgb, top, t['box'], colour)
                things.append(dict(t, box=scale(t['box']), hull=hull(mask, origin, factor)))
        return {'corners': [scale(c) for c in found['corners']] if found['corners'] else None,
                'things': things, 'problem': found['problem'], 'photo_id': photo_id, 'round': found.get('round', False),
                'seconds': round(time.monotonic() - started, 1)}

    def outline(self, request):
        """The silhouette of the thing in one (edited) box, as the page shows it."""
        if request.get('photo_id') not in self.photos:
            raise KeyError('That photo is no longer here; mark it again.')
        rgb, factor = self.photos[request['photo_id']]
        corners = W.outline_px(np.asarray(request['corners'], float) * factor, bool(request.get('round')))
        boxes = [[v * factor for v in box] for box in request.get('boxes', [])]
        box = [v * factor for v in request['box']]
        mask, origin = ET.silhouette(rgb, corners, box, ET.table_colour(rgb, corners, boxes))
        return {'hull': hull(mask, origin, factor)}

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

    def stop_job(self, request):
        job = self.jobs.get(request.get('job'))
        if job is None:
            raise KeyError('That fill is no longer here.')
        job.stop = True
        return {'stopping': not job.done}

    def job_state(self, query):
        job = self.jobs.get(query.get('id', [''])[0])
        if job is None:
            raise KeyError('That fill is no longer here. Fill again.')
        since = int(query.get('since', ['0'])[0] or 0)
        return {'status': job.status, 'theme': job.theme, 'steps': job.steps[since:], 'done': job.done, 'ar': job.ar,
                'result': job.result if job.done else None, 'error': job.error}

    def new_scene(self, request, job=None):
        if job is not None:
            job.status = 'Reading the photo, the corners and the outlines of what is already there'
        rgb, factor = read_photo(request['photo'])
        corners = np.asarray(request['corners'], float) * factor
        things = [list(np.asarray(box, float) * factor) for box in request.get('things', [])]
        # the lengths typed on the edges: the front (or a round table's diameter) and the side; either may be missing.
        # A side alone sets the scale: the photo's own proportions give the front
        round_table = bool(request.get('round'))
        given = lambda key: float(request[key]) / 100 if str(request.get(key) or '').strip() else None
        width_m, depth_m = given('width_cm'), None if round_table else given('depth_cm')
        if width_m is None and depth_m is not None:
            width_m = depth_m / W.C.solve_camera(corners, rgb.shape[1::-1], 1.0, outside=W.MAX_OUTSIDE)['depth_m']
        width_m = width_m or DEFAULT_WIDTH_CM / 100
        on_board, board_px = T.board_points(request.get('tag') or [], self.tag_m)   # the board's markers in the photo
        board_px = board_px * factor if len(board_px) else None
        if board_px is not None and not request.get('width_cm') and not round_table:
            width_m, depth_m = T.table_size(corners, on_board, board_px)
        silhouettes = None
        if things:
            top = W.outline_px(corners, round_table)
            colour = ET.table_colour(rgb, top, things)
            silhouettes = [ET.silhouette(rgb, top, box, colour) for box in things]
        frame, table, camera = W.scan_from_photo(rgb, corners, width_m, depth_m, things, silhouettes, round_table)
        seed = int(request.get('seed') or 0)
        session = Session(frame, table, camera, str(request.get('theme', '')), seed)
        session.explain = bool(request.get('explain', True))
        session.factor = factor
        if board_px is not None:
            session.tag_from_table = T.tag_from_table(X.table_to_photo(table, frame.K), on_board, board_px)
        if job is not None:
            job.ar = self.ar_info(session, boxes=False)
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
        if address.path.startswith('/demo_photos/'):     # the saved photos behind the page's upload button
            saved = {f.name: f for f in (HERE / 'demo_photos').glob('*.jpeg')}     # only a file the folder lists
            if address.path[len('/demo_photos/'):] in saved:
                return self.reply(saved[address.path[len('/demo_photos/'):]].read_bytes(), 'image/jpeg')
        if address.path == '/':
            return self.reply(PAGE.read_bytes(), 'text/html; charset=utf-8')
        if address.path == '/manifest.json':
            return self.reply(MANIFEST, 'application/manifest+json')
        if address.path.startswith('/mesh/') and address.path.endswith('.glb'):
            try:
                return self.reply(self.server.app.mesh_file(address.path[len('/mesh/'):-len('.glb')]), 'model/gltf-binary')
            except KeyError as problem:
                return self.reply({'error': str(problem)}, status=404)
        if address.path == '/tag':
            cm = self.server.app.tag_m * 100
            # js-aruco2 draws each marker 10 cells wide: a white cell all round, then 8 black-edged cells. So a cell of
            # 10/8 of the black side makes the black exactly cm, and next to each other they are 2 white cells apart:
            # the GAP of a quarter side that tag.py expects
            assert T.GAP == 0.25
            page = TAG_PAGE.format(cm=round(cm, 2), cell=round(cm * 10 / 8, 4), margin=round(cm / 4, 3), cols=T.COLS, count=T.COLS * T.ROWS)
            return self.reply(page.encode(), 'text/html; charset=utf-8')
        if address.path == '/fonts/Penlore.otf':
            return self.reply((HERE / 'fonts' / 'Penlore.otf').read_bytes(), 'font/otf')
        if address.path == '/icon.svg':
            return self.reply(ICON, 'image/svg+xml')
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
            if self.path == '/api/models':
                return self.reply(app.place_models(request))
            if self.path == '/api/stop':
                return self.reply(app.stop_job(request))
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
    parser.add_argument('--tag-cm', type=float, default=TAG_CM, help="side of one of the board's black squares, in cm")
    parser.add_argument('--host', default='127.0.0.1', help='0.0.0.0 lets a phone on the same Wi-Fi open the app')
    parser.add_argument('--cert', help='HTTPS certificate (PEM); a phone browser only opens the live camera over HTTPS')
    parser.add_argument('--key', help='its private key (PEM)')
    args = parser.parse_args()
    print('Loading the model...', flush=True)
    app = App(args.brain, boxes=args.boxes)
    app.tag_m = args.tag_cm / 100
    threading.Thread(target=warm_up_detector, daemon=True).start()
    try:
        server = make_server(app, args.port, args.host)
    except OSError:
        raise SystemExit(f'Port {args.port} is busy. Is the app already running?')
    if args.cert:
        import ssl
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        try:
            context.load_cert_chain(args.cert, args.key)
        except FileNotFoundError:
            raise SystemExit(f'No certificate at {args.cert} or no key at {args.key}. Make them with the openssl command '
                             'in yoko_experiments/demo_ui/README.md ("On a phone"), from the same folder you run this in.')
        server.socket = context.wrap_socket(server.socket, server_side=True)
    scheme = 'https' if args.cert else 'http'
    print(f'Open {scheme}://localhost:{args.port}  (Ctrl-C stops)', flush=True)
    if args.host != '127.0.0.1':
        import socket
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:  # sends nothing; finds this computer's address
                probe.connect(('10.255.255.255', 1))
                print(f'On a phone on the same Wi-Fi: {scheme}://{probe.getsockname()[0]}:{args.port}', flush=True)
        except OSError:
            pass
    if not app.models_found:
        print('No 3D models in grant_experiments/assets/meshes: objects are coloured boxes.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
