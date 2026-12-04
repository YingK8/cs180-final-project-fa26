"""Stack your stuff: a small local web app around stackgen (see APP.md).

    python -m stackgen.app [--host 127.0.0.1] [--port 8180] [--workers N]

People upload 3D scans of their own items (GLB, OBJ + MTL + textures, PLY, STL, or a ZIP of those), pick a
shape (a preset, a silhouette image, or a text prompt drawn by stackgen.prompt), and watch the masonry planner
(stackgen.planner, run as a subprocess) stack copies of their items into that shape, with a live textured
view redrawn from the planner's progress.json.

Processes:
  server   this module (Starlette + uvicorn, one asyncio loop; never imports mujoco or torch)
  planner  `python -m stackgen.planner ...` per build, in its own process group (cancel = SIGTERM to the group)
  import   `python -m stackgen.scans add ...` per upload, with a timeout
  render   `python -m stackgen.app --worker render`: thumbnails and live frames (sim.Scene, EGL), long-lived
  prompt   `python -m stackgen.app --worker prompt`: SDXL-Turbo + CLIP silhouettes, started on first use, exits
           when idle (frees the GPU)

The planner command line is built in one place: DEMO_SETTINGS + planner_command() below.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import itertools
import json
import math
import os
import re
import secrets
import select
import shutil
import signal
import socket
import statistics
import sys
import threading
import time
import zipfile
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from .paths import DATA, GEOM, SCANS

PKG_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PKG_DIR.parent                      # tim_experiments/stack_datagen (cwd of every subprocess)
STATIC = PKG_DIR / 'app_static'
BUILDS = DATA / 'builds'
UPLOADS = DATA / 'uploads'
APP_DATA = DATA / 'app'
THUMBS = APP_DATA / 'thumbs'
LIVE = APP_DATA / 'live'
PROMPTS = APP_DATA / 'prompts'
PREVIEWS = APP_DATA / 'previews'
ITEMS = APP_DATA / 'items'                       # one JSON sidecar per app-created scan (where it came from)
GALLERY = APP_DATA / 'gallery'
LOGS = APP_DATA / 'logs'
MANIFEST = DATA / 'scan_src' / 'manifest.json'
CAT_IMAGE = DATA / 'targets' / 'a-cat-sitting' / 'target_simplified.png'
TARGET_SRC = DATA / 'target_src'                 # reference 3D models (attribution in its sources.json)
STICK_BUG_GLB = TARGET_SRC / 'stick_bug_lowpoly_merrittfx.glb'

# ==============================================================================================================
# DEMO SETTINGS: the planner command line used for every build lives here (and only here).
# Keys are planner flags without the leading '--'; a value of None leaves the flag out. planner_command() adds
# --target, --target-args, --name, --ids and --time-budget, and --workers comes from `--workers` of this app.
# A flag the installed planner does not list in its --help is dropped (with a note in the server log), so this
# dict can name newer options safely.
DEMO_SETTINGS = {
    'strategy': 'masonry',
    'scale-min': 1.0,
    'scale-max': 1.5,
    'n-scales': 3,
    'patience': 4,
    'seed': 'random',             # 'random': a new seed per build (recorded in build.json's command)
    'gif': 'true',
    'workers': 16,
    # acceptance preset (strict | low | rest). 'rest': the structure must stand still through the final settle;
    # its tilt margin is measured and shown but not enforced. With a tilt bar, walls of small loose items stall
    # at about half a metre (60 s, 8 mixed items: 52% outline match with rest, 40% with strict)
    'accept': 'rest',
}
TIME_BUDGET = dict(min=15, max=180, default=60)    # s of planner search (verification + images come after)
SIZE_RULE = dict(median_per_width=5.0,             # default size: target width = 5 x the pool's median item ...
                 max_height_medians=5.0)           # ... unless that makes it taller than 5 x the median item
# 3D (volumetric) shapes. These keys replace the ones above: the planner's 3D results (PLANNER.md, "3D targets")
# were made with items at their real size.
VOLUME_SETTINGS = {'scale-min': 1.0, 'scale-max': 1.0, 'n-scales': 1}
VOLUME_FIT = 7.0                  # automatic 3D size: longest horizontal extent = 7 x the pool's median item (the
                                  # planner's --fit-target rule, passed to it as --fit-target 7)
MESH_THICKEN_MEDIANS = 0.5        # 3D model targets: every surface grown by half a median item (thin legs -> item-wide)
# Gravity (the page's "Gravity" choice; default on). On: the settings above, unchanged. Off: these keys replace
# them: the items are arranged in the air to match the shape and nothing has to stand (planner strategy
# 'arrange'; PLANNER.md, "Gravity off: arranged builds").
GRAVITY_OFF_SETTINGS = {'gravity': 'off', 'strategy': 'arrange'}
# ==============================================================================================================

LIMITS = dict(
    file_bytes=200 * 2 ** 20,            # per uploaded file
    session_bytes=600 * 2 ** 20,         # per upload (all files of one item)
    session_files=64,
    zip_members=600,
    zip_bytes=1024 * 2 ** 20,            # uncompressed total of one ZIP
    image_bytes=25 * 2 ** 20,            # silhouette images
    image_pixels=40_000_000,
    json_bytes=64 * 1024,
    pool_items=40,
    prompt_chars=200,
)
MESH_EXTS = ('.glb', '.gltf', '.obj', '.ply', '.stl')              # in order of preference
UPLOAD_EXTS = set(MESH_EXTS) | {'.mtl', '.bin', '.png', '.jpg', '.jpeg', '.webp', '.zip'}
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif'}
IMPORT_TIMEOUT_S = 420
LIVE_PERIOD_S = 1.0
LIVE_SIZE = (640, 480)
PROMPT_IDLE_S = 600                  # the prompt worker exits (and frees ~9 GB of GPU memory) after this idle time
SCALE_MID = math.sqrt(DEMO_SETTINGS['scale-min'] * DEMO_SETTINGS['scale-max'])   # the planner's "median item" scale
VOLUME_SCALE_MID = math.sqrt(dict(DEMO_SETTINGS, **VOLUME_SETTINGS)['scale-min']
                             * dict(DEMO_SETTINGS, **VOLUME_SETTINGS)['scale-max'])

ID_RE = re.compile(r'^scan_[a-z0-9_]{1,90}$')
APP_ID_RE = re.compile(r'^scan_u_[a-z0-9_]{1,60}$')
BUILD_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$')
TOKEN_RE = re.compile(r'^\d{8}_\d{6}_[0-9a-f]{8}$')
SAFE_CHARS = re.compile(r'[^A-Za-z0-9 ._()-]+')
BUILD_FILES = ('final.png', 'top.png', 'front.png', 'silhouette.png', 'views.png', 'tilt.png', 'build.gif',
               'turntable.gif', 'target.png', 'build.json', 'poses.npz', 'progress.json', 'app_build.json',
               'app_log.txt')
LIVE_FILES = ('front.jpg', 'persp.jpg', 'top.jpg')
NO_PROGRESS_FILE = False             # --no-progress-file: ignore progress.json (tests the stdout fallback)
SET_LABELS = dict(yours='Your items', phone='Phone scans', gso='Google Scanned Objects', ycb='YCB objects',
                  other='Other scans')


def new_token():
    return time.strftime('%Y%m%d_%H%M%S') + '_' + secrets.token_hex(4)


def slug(text, maxlen=40):
    s = re.sub(r'[^a-z0-9]+', '_', str(text).lower()).strip('_')
    return s[:maxlen].strip('_')


def safe_filename(name):
    """A client-supplied file name -> a plain file name (no directories), or ValueError."""
    base = str(name).replace('\\', '/').rsplit('/', 1)[-1].strip()
    base = SAFE_CHARS.sub('_', base).strip(' .')
    if len(base) > 120:
        stem, dot, ext = base.rpartition('.')
        base = (stem[:100] + dot + ext[:10]) if dot else base[:120]
    if not base or base.startswith('.') or base in ('.', '..'):
        raise ValueError(f'bad file name {name!r}')
    return base


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp')
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode())
    os.replace(tmp, path)


def write_json(path, obj):
    atomic_write(path, json.dumps(obj, indent=1, default=str))


def read_json_file(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def _within(path, root):
    try:
        return Path(path).resolve().is_relative_to(Path(root).resolve())
    except OSError:
        return False


def subprocess_env(**extra):
    env = dict(os.environ)
    env.update(MUJOCO_GL=env.get('MUJOCO_GL', 'egl'), PYTHONUNBUFFERED='1', **extra)
    return env


def kill_group(pid, sig):
    try:
        os.killpg(pid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


# ==============================================================================================================
# planner command line

_FLAGS = {'mtime': None, 'flags': None}


def planner_flags():
    """Set of '--flag' names the installed planner accepts (from its --help; re-read when planner.py changes).
    None if --help could not be run (then every setting is passed)."""
    import subprocess
    src = PKG_DIR / 'planner.py'
    try:
        mt = src.stat().st_mtime_ns
    except OSError:
        return None
    if _FLAGS['mtime'] != mt:
        try:
            r = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'stackgen.planner', '--help'],
                               cwd=str(PROJECT_DIR), env=subprocess_env(), capture_output=True, text=True,
                               timeout=60)
            flags = set(re.findall(r'(--[a-z0-9][a-z0-9-]*)', r.stdout)) if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            flags = None
        _FLAGS.update(mtime=mt, flags=flags)
    return _FLAGS['flags']


def planner_command(name, target_spec, target_args, ids, time_budget, workers=None, seed=None, width_m=None,
                    median_m=None, known_flags=None, log=print, extra=None):
    """argv of one planner run (DEMO_SETTINGS, then `extra` (e.g. VOLUME_SETTINGS), + the build's own arguments)."""
    s = dict(DEMO_SETTINGS, **(extra or {}))
    if workers:
        s['workers'] = int(workers)
    if s.get('seed') == 'random':
        s['seed'] = seed if seed is not None else secrets.randbelow(1000)
    if s.get('masonry-max-size') == 'auto':
        s['masonry-max-size'] = (round(min(1.0, max(0.25, 2.0 * median_m / width_m)), 3)
                                 if width_m and median_m else None)
    argv = [sys.executable, '-W', 'ignore', '-m', 'stackgen.planner',
            '--target', target_spec, '--target-args', json.dumps(target_args, separators=(',', ':')),
            '--name', name, '--time-budget', str(int(time_budget))]
    for k, v in s.items():
        flag = '--' + k.replace('_', '-')
        if v is None:
            continue
        if known_flags is not None and flag not in known_flags:
            log(f'[app] note: the planner has no {flag} option; leaving it out')
            continue
        argv += [flag, str(v)]
    argv += ['--ids', *ids]
    return argv


# ==============================================================================================================
# scans: index, sets, app items

_INDEX = {'mtime': None, 'rows': {}}
_SETS = {'mtime': None, 'sets': {}, 'names': {}}


def read_index():
    p = SCANS / 'index.csv'
    try:
        mt = p.stat().st_mtime_ns
    except OSError:
        return {}
    if _INDEX['mtime'] != mt:
        with open(p, newline='') as f:
            _INDEX['rows'] = {r['anno_id']: r for r in csv.DictReader(f)}
        _INDEX['mtime'] = mt
    return _INDEX['rows']


def manifest_sets():
    try:
        mt = MANIFEST.stat().st_mtime_ns
    except OSError:
        return {}, {}
    if _SETS['mtime'] != mt:
        sets, names = {}, {}
        data = read_json_file(MANIFEST, [])
        for e in data.get('entries', []) if isinstance(data, dict) else data:
            aid = 'scan_' + slug(e.get('name', ''), 90)
            sets[aid] = e.get('set') or 'other'
            names[aid] = e.get('name', '')
        _SETS.update(mtime=mt, sets=sets, names=names)
    return _SETS['sets'], _SETS['names']


def scan_exists(aid):
    return bool(ID_RE.match(aid)) and (SCANS / f'{aid}.npz').is_file()


def item_extent(aid):
    r = read_index().get(aid)
    if not r:
        return None
    try:
        return [float(r['ex']), float(r['ey']), float(r['ez'])]
    except (KeyError, ValueError):
        return None


def size_warning(longest_m):
    if longest_m is None:
        return None
    if longest_m < 0.01:
        return (f'only {longest_m * 100:.2f} cm long: the file probably is not in metres; set its real size '
                f'(longest side in cm)')
    if longest_m > 3.0:
        return f'{longest_m:.1f} m long: the file probably is not in metres; set its real size (longest side in cm)'
    return None


def pretty_name(aid, set_name, manifest_name):
    n = manifest_name or aid[5:]
    for pre in ('ps_', 'gso_', 'u_'):
        if n.startswith(pre):
            n = n[len(pre):]
    return n.replace('_', ' ')


def item_info(aid):
    sets, names = manifest_sets()
    st = 'yours' if aid.startswith('scan_u_') else sets.get(aid, 'other')
    ext = item_extent(aid)
    side = read_json_file(ITEMS / f'{aid}.json', {}) if st == 'yours' else {}
    longest = max(ext) if ext else None
    try:
        v = int(max((SCANS / f'{aid}.npz').stat().st_mtime, (SCANS / 'visual' / f'{aid}.npz').stat().st_mtime
                    if (SCANS / 'visual' / f'{aid}.npz').exists() else 0))
    except OSError:
        v = 0
    return dict(id=aid, name=side.get('name') or pretty_name(aid, st, names.get(aid)), set=st,
                extent_cm=[round(e * 100, 1) for e in ext] if ext else None,
                longest_cm=round(longest * 100, 1) if longest else None,
                warning=size_warning(longest), removable=st == 'yours',
                textured=(SCANS / 'visual' / f'{aid}.npz').exists(),
                thumb=f'/api/thumb/{aid}?v={v}', source=side.get('source'))


def list_items():
    ids = sorted(p.stem for p in SCANS.glob('scan_*.npz') if ID_RE.match(p.stem))
    out = {k: [] for k in ('yours', 'phone', 'gso', 'ycb', 'other')}
    for aid in ids:
        it = item_info(aid)
        out.setdefault(it['set'], []).append(it)
    out['yours'].sort(key=lambda it: -(read_json_file(ITEMS / f"{it['id']}.json", {}).get('created', 0)))
    return out


def pool_median_m(ids, scale_mid=SCALE_MID):
    """The planner's pool_median_size: median longest side of the pool's items at the mid scale (m)."""
    ext = [max(e) for e in (item_extent(a) for a in ids) if e]
    return statistics.median(ext) * scale_mid if ext else 0.2


def purge_caches(aid):
    """Delete every derived file of a scan id (geometry / view caches, thumbnail): a later scan with the same id
    must never be served from them (geometry.geom_cache is not keyed on the asset's mtime)."""
    assert ID_RE.match(aid)
    paths = [GEOM / 'scan' / f'{aid}.pkl.gz', THUMBS / f'{aid}.jpg']
    paths += list((BUILDS / '_cache').glob(f'*/{aid}.pkl'))
    for p in paths:
        try:
            p.unlink()
        except FileNotFoundError:
            pass


# ==============================================================================================================
# shapes

HS2 = {'width': 1.0, 'depth': 0.55, 'shaft_x': [-0.28, -0.14], 'chamber_x1': -0.03, 'chamber_h': 0.16,
       'lid_t': 0.05, 'lid_over': 0.04}
# in the order of the preset row. 3D shapes (volume=True) are sized by their longest horizontal extent (see
# size_volume); 2D ones by scaling the builder's length arguments listed in `scale`
PRESETS = {
    'lying_figure': dict(label='Lying figure', spec='lying_figure', args={}, volume=True),
    'stick_bug_3d': dict(label='Stick bug (3D)', spec='stick_bug_3d', args={}, volume=True),
    # PLANNER.md "3D targets": up y, yaw 90 (body along x, head at +x), thickened by about half a median item
    'stick_bug_model': dict(label='Stick bug (3D model)', mesh=STICK_BUG_GLB, args={'up': 'y', 'yaw_deg': 90.0},
                            volume=True),
    'hiding_spot': dict(label='Hiding spot', spec='hiding_spot', args=HS2,
                        scale=('width', 'depth', 'shaft_x', 'chamber_x1', 'chamber_h', 'lid_t', 'lid_over')),
    'tower': dict(label='Tower', spec='tower', args={'height': 0.8, 'width': 0.3}, scale=('height', 'width')),
    'arch': dict(label='Arch', spec='arch', args={'width': 1.8, 'height': 1.4, 'pillar_width': 0.45, 'lintel': 0.35},
                 scale=('width', 'height', 'pillar_width', 'lintel')),
    'cat': dict(label='Cat', image=CAT_IMAGE, args={'height_m': 1.0, 'keep_out_under': True}, scale=('height_m',)),
    'stick_bug': dict(label='Stick bug', spec='stick_bug',
                      args={'length': 2.4, 'body_z': 0.7, 'body_t': 0.14, 'leg_t': 0.10, 'antenna_len': 0.75,
                            'antenna_t': 0.07},
                      scale=('length', 'body_z', 'body_t', 'leg_t', 'antenna_len', 'antenna_t')),
}
_DIMS = {}


def preset_available(p):
    return all(Path(p[k]).is_file() for k in ('image', 'mesh') if k in p)


def model_credit(path):
    """Attribution of a reference model in data/stackgen/target_src (from its sources.json), or None."""
    data = read_json_file(TARGET_SRC / 'sources.json', [])
    for e in data if isinstance(data, list) else []:
        if isinstance(e, dict) and e.get('file') == Path(path).name:
            lic = {'by': 'CC BY'}.get(e.get('license'), e.get('license') or '')
            return dict(title=e.get('title', ''), author=e.get('author', ''), url=e.get('url', ''), license=lic,
                        text=f'3D model “{e.get("title", "")}” by {e.get("author", "")} ({lic})')
    return None


def preset_list():
    out = []
    for k, p in PRESETS.items():
        if preset_available(p):
            out.append(dict(key=k, label=p['label'], volume=bool(p.get('volume')),
                            credit=model_credit(p['mesh']) if 'mesh' in p else None))
    return out


class HTTPError(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status, self.msg = status, msg


def shape_base(shape):
    """Client shape object -> dict(label, spec, args, scale | volume). Never takes a path from the client."""
    if not isinstance(shape, dict):
        raise HTTPError(400, 'pick a shape')
    kind = shape.get('kind')
    if kind == 'preset':
        p = PRESETS.get(shape.get('key'))
        if p is None or not preset_available(p):
            raise HTTPError(400, 'unknown shape preset')
        if p.get('volume'):
            spec = 'mesh:' + str(p['mesh']) if 'mesh' in p else p['spec']
            return dict(label=p['label'], spec=spec, args=dict(p['args']), volume=True, mesh='mesh' in p,
                        key=shape['key'], credit=model_credit(p['mesh']) if 'mesh' in p else None)
        spec = p['spec'] if 'spec' in p else 'image:' + str(p['image'])
        return dict(label=p['label'], spec=spec, args=dict(p['args']), scale=p['scale'], key=shape['key'])
    if kind == 'image':
        tok = str(shape.get('id', ''))
        path = UPLOADS / tok / 'shape.png'
        if not TOKEN_RE.match(tok) or not path.is_file():
            raise HTTPError(400, 'that silhouette upload is gone; upload it again')
        return dict(label='Your silhouette', spec='image:' + str(path), args={'height_m': 1.0, 'keep_out_under': True},
                    scale=('height_m',), key='image:' + tok)
    if kind == 'prompt':
        tok, idx = str(shape.get('job', '')), shape.get('idx')
        if not TOKEN_RE.match(tok) or not isinstance(idx, int) or not 0 <= idx < 64:
            raise HTTPError(400, 'bad prompt candidate')
        path = PROMPTS / tok / f'mask_{idx}.png'
        if not path.is_file():
            raise HTTPError(400, 'that drawing is gone; draw it again')
        meta = read_json_file(PROMPTS / tok / 'job.json', {})
        return dict(label=f"“{meta.get('text', 'prompt')}”", spec='image:' + str(path),
                    args={'height_m': 1.0, 'keep_out_under': True}, scale=('height_m',), key=f'prompt:{tok}:{idx}')
    raise HTTPError(400, 'pick a shape')


def _make_target(spec, args):
    from .targets import make_target
    return make_target(spec, **args)


def base_dims(base):
    """(width, height) in metres of a shape at its base arguments (bbox of material + keep-out)."""
    key = (base['spec'], json.dumps(base['args'], sort_keys=True))
    if key not in _DIMS:
        t = _make_target(base['spec'], base['args'])
        b = t.bbox('all')
        _DIMS[key] = (b[1] - b[0], b[3])
    return _DIMS[key]


def _scaled(v, f):
    return [round(x * f, 4) for x in v] if isinstance(v, list) else round(v * f, 4)


def size_shape(base, size, ids):
    """Base shape + size request -> (spec, args, width_m, height_m, auto). size: {dim: width|height|auto, m}."""
    w0, h0 = base_dims(base)
    dim = (size or {}).get('dim', 'auto')
    m = (size or {}).get('m')
    auto = dim == 'auto' or not isinstance(m, (int, float)) or not m > 0
    if auto:
        med = pool_median_m(ids)
        w = SIZE_RULE['median_per_width'] * med
        h = w * h0 / w0
        if h > SIZE_RULE['max_height_medians'] * med:
            h = SIZE_RULE['max_height_medians'] * med
            w = h * w0 / h0
        f = w / w0
    else:
        m = float(m)
        f = m / w0 if dim == 'width' else m / h0
    f = min(max(f, 0.1 / max(w0, h0)), 6.0 / max(w0, h0))     # largest side 0.1 .. 6 m
    args = dict(base['args'])
    for k in base['scale']:
        if k in args:
            args[k] = _scaled(args[k], f)
    return base['spec'], args, w0 * f, h0 * f, auto


_VCACHE = {}                         # (spec, args) -> 3D Target at the builder's own size (a few entries)
_VLOCK = threading.Lock()


def _volume_target(spec, args):
    key = (spec, json.dumps(args, sort_keys=True))
    with _VLOCK:
        t = _VCACHE.get(key)
        if t is None:
            t = _make_target(spec, args)
            if not t.is_volume:
                raise ValueError('not a 3D shape')
            while len(_VCACHE) >= 8:
                _VCACHE.pop(next(iter(_VCACHE)))
            _VCACHE[key] = t
        return t


def size_volume(base, size, ids):
    """3D shape + size request -> dict(spec, args, fit, target, dims, auto, median_m).

    automatic: longest horizontal extent = VOLUME_FIT x the pool's median item. The planner then gets the shape at
    the builder's own size with --fit-target VOLUME_FIT and applies that rule itself; `target` is the same result
    (for the preview and the live view). Manual: size['m'] = the longest horizontal extent in metres (clamped to
    0.1 .. 6 m, as is an automatic size outside that range: fit None); the planner then gets the scaled target
    as a saved file. A 3D model is thickened by MESH_THICKEN_MEDIANS median items (before the scaling)."""
    med = pool_median_m(ids, VOLUME_SCALE_MID)
    dim, m = (size or {}).get('dim', 'auto'), (size or {}).get('m')
    auto = dim == 'auto' or not isinstance(m, (int, float)) or not m > 0
    want = VOLUME_FIT * med if auto else float(m)
    L = min(max(want, 0.1), 6.0)
    args = dict(base['args'])
    if base.get('mesh'):
        th = MESH_THICKEN_MEDIANS * med
        args.update(longest_m=round(max(L - 2 * th, 0.3 * L), 4), thicken_m=round(th, 4))
    t0 = _volume_target(base['spec'], args)
    t = t0.scaled(L / max(t0.longest_horizontal, 1e-6))
    b = t.bbox3()
    return dict(spec=base['spec'], args=args, fit=VOLUME_FIT if auto and L == want else None, target=t, auto=auto,
                median_m=med, dims=[round(b[1] - b[0], 3), round(b[3] - b[2], 3), round(b[5], 3)])


def volume_preview_png(t, path, tile=False, max_w=640, max_h=380):
    """Three-direction picture of a 3D target, laid out like a technical drawing: the front (x-z) and the side
    from +x (y-z) on top, the view from above (x-y) under the front; darker = more material along the view;
    pink: space that must stay empty. tile: the view from above only."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    V = t.volume
    K = t.keep_volume if t.keep_volume is not None and t.keep_volume.any() else None
    occ = V | K if K is not None else V
    rng = []
    for ax in range(3):
        idx = np.nonzero(occ.any(tuple(a for a in range(3) if a != ax)))[0]
        lo = 0 if ax == 2 else max(int(idx.min()) - 2, 0)
        rng.append(slice(lo, min(int(idx.max()) + 3, V.shape[ax])))
    V = V[tuple(rng)]
    K = K[tuple(rng)] if K is not None else None

    def view(axis):
        """(rows = vertical image axis, top row first) RGB array of the projection along `axis`."""
        d = V.sum(axis).astype(float).T[::-1]
        rgb = np.full(d.shape + (3,), 255, np.uint8)
        if d.max() > 0:
            f = np.clip(d / max(np.percentile(d[d > 0], 95), 1.0), 0, 1)[..., None]
            col = (1 - f) * np.array([168, 170, 178]) + f * np.array([48, 50, 58])
            rgb[d > 0] = col[d > 0].astype(np.uint8)
        if K is not None:
            kp = K.any(axis).T[::-1] & (d == 0)
            rgb[kp] = (255, 196, 196)
        return rgb

    def up(a, s):
        return np.asarray(Image.fromarray(a).resize((max(1, round(a.shape[1] * s)), max(1, round(a.shape[0] * s))),
                                                    Image.NEAREST))
    top = view(2)
    if tile:
        s = min(300 / top.shape[1], 200 / top.shape[0])
        im = Image.fromarray(up(top, s))
    else:
        front, side = view(1), view(0)
        nx, ny, nz = V.shape
        gap, lab = 8, 18
        s = min((max_w - 3 * gap) / (nx + ny), (max_h - 2 * lab - 3 * gap) / (nz + ny))
        A, B, C = up(front, s), up(side, s), up(top, s)
        W = A.shape[1] + B.shape[1] + 3 * gap
        H = lab + A.shape[0] + gap + lab + C.shape[0] + gap
        canvas = np.full((H, W, 3), 255, np.uint8)
        y0 = lab
        canvas[y0:y0 + A.shape[0], gap:gap + A.shape[1]] = A
        canvas[y0:y0 + B.shape[0], 2 * gap + A.shape[1]:2 * gap + A.shape[1] + B.shape[1]] = B
        y1 = y0 + A.shape[0] + gap + lab
        canvas[y1:y1 + C.shape[0], gap:gap + C.shape[1]] = C
        im = Image.fromarray(canvas)
        d = ImageDraw.Draw(im)
        try:
            font = ImageFont.load_default(size=13)
        except (TypeError, OSError):
            font = ImageFont.load_default()
        floor = y0 + A.shape[0]
        d.line([(gap - 4, floor), (gap + A.shape[1] + 4, floor)], fill=(0, 0, 0), width=2)
        bx = 2 * gap + A.shape[1]
        d.line([(bx - 4, floor), (bx + B.shape[1] + 4, floor)], fill=(0, 0, 0), width=2)
        for x, y, text in ((gap, 2, 'front'), (bx, 2, 'side'), (gap, y1 - lab + 2, 'from above')):
            d.text((x, y), text, fill=(90, 90, 100), font=font)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{secrets.token_hex(3)}.tmp.png')
    im.save(tmp)
    os.replace(tmp, path)


def target_preview_png(t, path, max_w=480, max_h=320):
    import numpy as np
    from PIL import Image, ImageDraw
    m = t.mask[::-1]
    ko = t.keep_out_mask[::-1]
    H, W = m.shape
    rgb = np.full((H, W, 3), 255, np.uint8)
    rgb[m] = (64, 66, 76)
    rgb[ko] = (255, 196, 196)
    s = min(max_w / W, max_h / H)
    im = Image.fromarray(rgb).resize((max(1, round(W * s)), max(1, round(H * s))), Image.NEAREST)
    d = ImageDraw.Draw(im)
    d.line([(0, im.height - 1), (im.width, im.height - 1)], fill=(0, 0, 0), width=3)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{secrets.token_hex(3)}.tmp.png')
    im.save(tmp)
    os.replace(tmp, path)


def shape_preview(shape, size, ids, tile=False):
    """Size and preview picture of a shape for the page. 3D shapes: the three-direction picture (tile: the view
    from above, for the preset row)."""
    base = shape_base(shape)
    if base.get('volume'):
        plan = size_volume(base, size, ids)
        t = plan['target']
        key = hashlib.sha1(json.dumps([plan['spec'], plan['args'], plan['dims'], bool(tile)],
                                      sort_keys=True).encode()).hexdigest()[:16]
        out = PREVIEWS / f'{key}.png'
        if not out.exists():
            volume_preview_png(t, out, tile=tile)
        cm = round(plan['median_m'] / VOLUME_SCALE_MID * 100, 1) if ids else None
        return dict(label=base['label'], volume=True, spec=plan['spec'], dims_m=plan['dims'],
                    longest_m=round(t.longest_horizontal, 3), width_m=plan['dims'][0], height_m=plan['dims'][2],
                    volume_l=round(t.volume_m3 * 1000, 1),
                    keep_out=bool(t.keep_volume is not None and t.keep_volume.any()),
                    preview=f'/files/previews/{key}.png', auto=plan['auto'], fit=plan['fit'], median_item_cm=cm,
                    credit=base.get('credit'),
                    size_note=(f'automatic: {VOLUME_FIT:g} × the median pool item ({cm:.0f} cm) along the longest '
                               f'side' if plan['auto'] else f'median pool item: {cm:.0f} cm') if cm else None)
    spec, args, w, h, auto = size_shape(base, size, ids)
    key = hashlib.sha1(json.dumps([spec, args], sort_keys=True).encode()).hexdigest()[:16]
    out = PREVIEWS / f'{key}.png'
    t = _make_target(spec, args)
    if not out.exists():
        target_preview_png(t, out)
    b = t.bbox('all')
    med = pool_median_m(ids) if ids else None
    cm = round(med / SCALE_MID * 100, 1) if med else None
    return dict(label=base['label'], volume=False, spec=spec, args=args, width_m=round(b[1] - b[0], 3),
                height_m=round(b[3], 3), area_m2=round(t.area, 4),
                keep_out=bool(t.keep_out is not None and t.keep_out.any()),
                preview=f'/files/previews/{key}.png', auto=auto, median_item_cm=cm,
                size_note=(f'automatic: the median pool item ({cm:.0f} cm) is about '
                           f'1/{SIZE_RULE["median_per_width"]:g} of the width' if auto
                           else f'median pool item: {cm:.0f} cm') if cm else None)


def build_plan(shape, size, ids, time_budget, name, workers=None, known_flags=None, log=print, gravity='on'):
    """(argv, meta) of a build: the planner's command line and what the app records about the build.

    3D shapes: the scaled target is saved as BUILDS/<name>/app_target.{json,npz}. It draws the live view's outline
    until the planner writes its own target.json, and it is the planner's input when the size is manual (an
    automatic size goes to the planner as --fit-target, so its command line stays the plain shape).
    gravity 'off': GRAVITY_OFF_SETTINGS replace the matching settings (an arranged build)."""
    if gravity not in ('on', 'off'):
        raise ValueError('gravity must be "on" or "off"')
    if gravity == 'off' and known_flags is not None and '--gravity' not in known_flags:
        raise ValueError('the installed planner has no gravity option')
    goff = dict(GRAVITY_OFF_SETTINGS) if gravity == 'off' else {}
    base = shape_base(shape)
    if base.get('volume'):
        plan = size_volume(base, size, ids)
        tpath = BUILDS / name / 'app_target'
        plan['target'].save(tpath)
        extra = dict(VOLUME_SETTINGS)
        if plan['fit'] and (known_flags is None or '--fit-target' in known_flags):
            spec, args = plan['spec'], plan['args']
            extra['fit-target'] = plan['fit']
        else:
            spec, args = str(tpath), {}
        extra.update(goff)
        argv = planner_command(name, spec, args, ids, time_budget, workers=workers, known_flags=known_flags, log=log,
                               extra=extra)
        meta = dict(ids=ids, shape=shape, shape_label=base['label'], volume=True, target_spec=str(tpath),
                    target_args={}, target_size_m=plan['dims'], size_auto=plan['auto'], time_budget=time_budget,
                    credit=base.get('credit'), gravity=gravity, settings=dict(DEMO_SETTINGS, **extra, workers=workers))
        return argv, meta
    spec, args, w, h, auto = size_shape(base, size, ids)
    argv = planner_command(name, spec, args, ids, time_budget, workers=workers, width_m=w, median_m=pool_median_m(ids),
                           known_flags=known_flags, log=log, extra=goff or None)
    meta = dict(ids=ids, shape=shape, shape_label=base['label'], volume=False, target_spec=spec, target_args=args,
                target_size_m=[round(w, 3), round(h, 3)], size_auto=auto, time_budget=time_budget, gravity=gravity,
                settings=dict(DEMO_SETTINGS, **goff, workers=workers))
    return argv, meta


# ==============================================================================================================
# workers (separate processes speaking JSON lines on stdin / stdout)

class WorkerError(Exception):
    pass


class Worker:
    """Client side of a worker process: one request at a time (priority queue), restarted when it dies."""

    def __init__(self, kind, timeout=120.0):
        self.kind = kind
        self.timeout = timeout
        self.proc = None
        self.queue = None
        self.seq = itertools.count(1)
        self.dispatcher = None
        self.busy = False
        self.status = 'stopped'
        self.message = ''
        self.started = None

    def _ensure_dispatcher(self):
        if self.queue is None:
            self.queue = asyncio.PriorityQueue()
        if self.dispatcher is None or self.dispatcher.done():
            self.dispatcher = asyncio.get_running_loop().create_task(self._dispatch())

    async def request(self, payload, priority=1, timeout=None, on_event=None):
        self._ensure_dispatcher()
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((priority, next(self.seq), payload, fut, on_event, timeout or self.timeout))
        return await fut

    @property
    def running(self):
        return self.proc is not None and self.proc.returncode is None

    async def _start(self):
        LOGS.mkdir(parents=True, exist_ok=True)
        err = open(LOGS / f'{self.kind}_worker.log', 'ab')
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, '-W', 'ignore', '-m', 'stackgen.app', '--worker', self.kind, cwd=str(PROJECT_DIR),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=err, env=subprocess_env(),
            start_new_session=True, limit=1 << 22)
        err.close()
        self.started = time.time()
        self.status = 'running'

    async def stop(self):
        p = self.proc
        if p is not None and p.returncode is None:
            kill_group(p.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(p.wait(), 5)
            except TimeoutError:
                kill_group(p.pid, signal.SIGKILL)
        self.proc = None
        self.status = 'stopped'

    async def _dispatch(self):
        while True:
            prio, seq, payload, fut, on_event, timeout = await self.queue.get()
            if fut.done():
                continue
            self.busy = True
            try:
                for attempt in (0, 1):
                    if not self.running:
                        await self._start()
                    msg = dict(payload, id=seq)
                    try:
                        self.proc.stdin.write((json.dumps(msg) + '\n').encode())
                        await self.proc.stdin.drain()
                    except (BrokenPipeError, ConnectionResetError):
                        await self.stop()
                        continue                         # it exited (e.g. idle timeout) just now: start again
                    got_event = False
                    deadline = time.monotonic() + timeout
                    while True:
                        left = deadline - time.monotonic()
                        if left <= 0:
                            await self.stop()
                            raise WorkerError(f'{self.kind} worker took longer than {timeout:.0f} s')
                        try:
                            line = await asyncio.wait_for(self.proc.stdout.readline(), left)
                        except TimeoutError:
                            continue
                        if not line:
                            await self.stop()
                            if attempt == 0 and not got_event:
                                break                     # died before working on it: one retry
                            raise WorkerError(f'{self.kind} worker exited (see {LOGS / (self.kind + "_worker.log")})')
                        try:
                            r = json.loads(line)
                        except ValueError:
                            continue
                        if r.get('id') != seq:
                            continue
                        if 'event' in r:
                            got_event = True
                            self.message = r.get('msg', '')
                            if on_event is not None:
                                on_event(r)
                            continue
                        if r.get('ok'):
                            fut.set_result(r.get('result'))
                        else:
                            fut.set_exception(WorkerError(r.get('error', 'worker error')))
                        break
                    if fut.done():
                        break
                if not fut.done():
                    raise WorkerError(f'{self.kind} worker could not be started')
            except Exception as e:  # noqa: BLE001 - report to the waiting request
                if not fut.done():
                    fut.set_exception(e if isinstance(e, WorkerError) else WorkerError(f'{type(e).__name__}: {e}'))
            finally:
                self.busy = False


RENDER = Worker('render', timeout=90.0)
PROMPT = Worker('prompt', timeout=900.0)


# ==============================================================================================================
# uploads and imports

class ImportJob:
    def __init__(self, uid, item_id, name, mesh, longest_m, up, base, kind='upload'):
        self.uid, self.item_id, self.name, self.mesh = uid, item_id, name, mesh
        self.longest_m, self.up, self.base, self.kind = longest_m, up, base, kind
        self.state, self.message, self.log = 'queued', 'waiting for the importer', ''
        self.created, self.finished, self.warning = time.time(), None, None

    def to_dict(self):
        d = dict(upload_id=self.uid, item_id=self.item_id, name=self.name, state=self.state, message=self.message,
                 warning=self.warning, mesh=Path(self.mesh).name, log_tail=self.log[-1500:],
                 elapsed_s=round((self.finished or time.time()) - self.created, 1))
        if self.state == 'done' and scan_exists(self.item_id):
            d['item'] = item_info(self.item_id)
        return d


IMPORTS = {}
IMPORT_LOCK = None          # asyncio.Lock, made in the lifespan (needs the running loop)
RESERVED_IDS = set()


def session_dir(uid):
    if not TOKEN_RE.match(uid or ''):
        raise HTTPError(404, 'no such upload')
    d = UPLOADS / uid
    if not (d / '.session.json').is_file():
        raise HTTPError(404, 'no such upload')
    return d


def session_files(d):
    return [p for p in d.rglob('*') if p.is_file() and not p.name.startswith('.')]


def safe_extract_zip(zpath, dest):
    """Extract an uploaded ZIP into dest. Rejects (ValueError) absolute paths, '..', drive letters and
    symlinks; skips files with extensions outside UPLOAD_EXTS (and macOS resource forks); caps member count and
    uncompressed size (counted while extracting, not taken from the header). Returns the extracted paths."""
    out = []
    total = 0
    dest = Path(dest)
    with zipfile.ZipFile(zpath) as z:
        infos = z.infolist()
        if len(infos) > LIMITS['zip_members']:
            raise ValueError(f'ZIP has more than {LIMITS["zip_members"]} entries')
        plan = []
        for info in infos:
            raw = info.filename.replace('\\', '/')
            if raw.startswith('/') or re.match(r'^[A-Za-z]:', raw):
                raise ValueError(f'ZIP entry with an absolute path: {info.filename!r}')
            parts = [p for p in raw.split('/') if p not in ('', '.')]
            if any(p == '..' for p in parts):
                raise ValueError(f'ZIP entry that points outside the archive: {info.filename!r}')
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f'ZIP entry that is a symbolic link: {info.filename!r}')
            if info.is_dir() or not parts:
                continue
            if parts[0] == '__MACOSX' or parts[-1].startswith('._') or parts[-1].startswith('.'):
                continue
            if Path(parts[-1]).suffix.lower() not in UPLOAD_EXTS - {'.zip'}:
                continue
            if len(parts) > 8:
                raise ValueError('ZIP nests folders too deeply')
            target = dest.joinpath(*[safe_filename(p) for p in parts])
            if not _within(target, dest):
                raise ValueError(f'bad ZIP entry {info.filename!r}')
            plan.append((info, target))
        for info, target in plan:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not _within(target.parent, dest):
                raise ValueError(f'bad ZIP entry {info.filename!r}')
            n = 0
            with z.open(info) as src, open(target, 'wb') as f:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    n += len(chunk)
                    total += len(chunk)
                    if n > LIMITS['file_bytes'] or total > LIMITS['zip_bytes']:
                        raise ValueError('ZIP contents are too large')
                    f.write(chunk)
            out.append(target)
    return out


def find_mesh(d):
    files = session_files(d)
    for ext in MESH_EXTS:
        c = [p for p in files if p.suffix.lower() == ext]
        if c:
            return max(c, key=lambda p: p.stat().st_size)
    return None


def unique_item_id(name):
    base = 'scan_u_' + (slug(name, 40) or 'item')
    aid, k = base, 2
    while (SCANS / f'{aid}.npz').exists() or aid in RESERVED_IDS or (ITEMS / f'{aid}.json').exists():
        aid = f'{base}_{k}'
        k += 1
    return aid


async def run_import(job):
    async with IMPORT_LOCK:
        job.state, job.message = 'importing', 'importing the mesh (collision shape + textures)'
        aid = job.item_id
        await asyncio.to_thread(purge_caches, aid)
        cmd = [sys.executable, '-W', 'ignore', '-m', 'stackgen.scans', 'add', str(job.mesh), '--name', aid[5:],
               '--up', job.up, '--base', job.base]
        if job.longest_m:
            cmd += ['--longest-m', f'{job.longest_m:.5f}']
        env = subprocess_env(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        try:
            proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(PROJECT_DIR), stdin=asyncio.subprocess.DEVNULL,
                                                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                                                        env=env, start_new_session=True)
            try:
                import resource
                resource.prlimit(proc.pid, resource.RLIMIT_AS, (16 * 2 ** 30, 16 * 2 ** 30))
            except (ImportError, OSError, ValueError):
                pass
            try:
                out, _ = await asyncio.wait_for(proc.communicate(), IMPORT_TIMEOUT_S)
            except TimeoutError:
                kill_group(proc.pid, signal.SIGKILL)
                await proc.wait()
                raise WorkerError(f'the import took longer than {IMPORT_TIMEOUT_S} s and was stopped '
                                  f'(mesh too large or malformed?)')
            job.log = out.decode(errors='replace').replace(str(UPLOADS / job.uid) + '/', '')
            if proc.returncode != 0 or not scan_exists(aid):
                lines = job.log.strip().splitlines()
                fail = [ln for ln in lines if 'FAILED' in ln or 'Error' in ln]
                raise WorkerError(fail[-1] if fail else lines[-1] if lines else f'import failed ({proc.returncode})')
            ext = item_extent(aid)
            warn = [size_warning(max(ext)) if ext else None]
            if 'appearance not imported' in job.log:
                warn.append('no textures/colours could be read; it will render grey')
            job.warning = '; '.join(w for w in warn if w) or None
            side = read_json_file(ITEMS / f'{aid}.json', {}) or {}
            side.update(id=aid, name=job.name, upload_id=job.uid,
                        mesh=str(Path(job.mesh).relative_to(UPLOADS / job.uid)),
                        source=Path(job.mesh).name, longest_m=job.longest_m, up=job.up, base=job.base,
                        created=side.get('created', time.time()), updated=time.time())
            write_json(ITEMS / f'{aid}.json', side)
            job.state, job.message = 'done', 'imported'
        except WorkerError as e:
            job.state, job.message = 'failed', str(e)
        except Exception as e:  # noqa: BLE001
            job.state, job.message = 'failed', f'{type(e).__name__}: {e}'
        finally:
            job.finished = time.time()
            RESERVED_IDS.discard(aid)
            try:
                sess = read_json_file(UPLOADS / job.uid / '.session.json', {})
                sess.update(state=job.state, item_id=aid if job.state == 'done' else None)
                write_json(UPLOADS / job.uid / '.session.json', sess)
            except OSError:
                pass
        try:
            await RENDER.request({'op': 'clear'}, priority=0, timeout=30)
        except WorkerError:
            pass


# ==============================================================================================================
# builds

class BuildJob:
    def __init__(self, name, argv, meta):
        self.name, self.argv, self.meta = name, argv, meta
        self.dir = BUILDS / name
        self.time_budget = meta['time_budget']
        self.proc = None
        self.state = 'starting'
        self.started = time.time()
        self.finished = None
        self.cancel_requested = False
        self.log = deque(maxlen=400)
        self.out = {}                      # parsed from stdout (fallback when there is no progress.json)
        self.progress = None
        self.source = 'stdout'
        self.live_version = 0
        self.live_n = 0
        self.live_error = None
        self.returncode = None
        self.result = None
        self.tasks = []
        self.logf = None

    @property
    def running(self):
        return self.state in ('starting', 'running')

    async def start(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        (LIVE / self.name).mkdir(parents=True, exist_ok=True)
        self.meta['command'] = self.argv[1:]
        self._write_meta()
        self.logf = open(self.dir / 'app_log.txt', 'w', buffering=1)
        self.proc = await asyncio.create_subprocess_exec(
            *self.argv, cwd=str(PROJECT_DIR), stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT, env=subprocess_env(), start_new_session=True, limit=1 << 22)
        self.state = 'running'
        loop = asyncio.get_running_loop()
        reader = loop.create_task(self._read_stdout())
        self.tasks = [reader, loop.create_task(self._live_loop()), loop.create_task(self._wait(reader))]

    def _write_meta(self):
        m = dict(self.meta, name=self.name, made_by='stackgen.app', state=self.state, started=self.started,
                 finished=self.finished, returncode=self.returncode, cancelled=self.cancel_requested)
        write_json(self.dir / 'app_build.json', m)

    # -- stdout ---------------------------------------------------------------------------------------------
    PHASES = [(re.compile(r'^\[(masonry|planner|arrange)\] views'), 'preparing'),
              (re.compile(r'^\[(masonry|arrange)\] \d+\.\d+\s|^\[planner\] step|^\[arrange\] improve'), 'searching'),
              (re.compile(r'^\[planner\] search done|^\[verify\]'), 'verifying'),
              (re.compile(r'^\[render\]'), 'rendering'),
              (re.compile(r'^\[planner\] cancelled'), 'failed')]

    def _parse(self, line):
        o = self.out
        for rx, ph in self.PHASES:
            if rx.search(line):
                o['phase'] = ph
        m = re.search(r'\bobjs=\s*(\d+)', line)
        if m:
            o['n_objects'] = int(m.group(1))
            for key, rx in (('iou', r'\biou=([0-9.]+)'), ('coverage', r'\bcov(?:erage)?=([0-9.]+)'),
                            ('keep_out_violation', r'\bkeep=([0-9.]+)')):
                mm = re.search(rx, line)
                if mm:
                    o[key] = float(mm.group(1))
            mt = re.search(r'\bt=(\d+)s', line)
            if mt:
                o['search_s'] = int(mt.group(1))
        m = re.search(r'^\[verify\] .*\biou_3d=([0-9.]+), views=([0-9.]+)', line)
        if m:
            o['iou_3d'], o['iou_mean_views'] = float(m.group(1)), float(m.group(2))
        m = re.search(rf'^\[planner\] {re.escape(self.name)}: (.*) -> ', line)
        if m:
            o['phase'] = 'done'
            for k, v in re.findall(r'(\w+)=([0-9.]+)', m.group(1)):
                o['final_' + k] = float(v)
            for k in ('iou', 'coverage', 'keep_out_violation', 'iou_3d', 'iou_mean_views'):  # the verified state
                if 'final_' + k in o:
                    o[k] = o['final_' + k]
            if 'final_n' in o:
                o['n_objects'] = int(o['final_n'])
        if line.startswith('[') and not line.startswith(('[masonry] run ', '[arrange] run ')):
            o['last_line'] = line[:200]

    async def _read_stdout(self):
        while True:
            try:
                raw = await self.proc.stdout.readline()
            except ValueError:                                  # an over-long line: skip it
                raw = await self.proc.stdout.read(1 << 16)
                continue
            if not raw:
                break
            line = raw.decode(errors='replace').rstrip('\n')
            self.log.append(line[:400])
            if self.logf:
                self.logf.write(line + '\n')
            self._parse(line)

    # -- live view -----------------------------------------------------------------------------------------
    async def _render_live(self, objs):
        req = dict(op='live', objects=objs, out_dir=str(LIVE / self.name), size=list(LIVE_SIZE),
                   target=dict(build_dir=str(self.dir), spec=self.meta['target_spec'], args=self.meta['target_args']))
        try:
            r = await RENDER.request(req, priority=0, timeout=90)
            self.live_version += 1
            self.live_n = len(objs)
            self.live_error = None
            return r
        except WorkerError as e:
            self.live_error = str(e)

    async def _live_loop(self):
        await self._render_live([])                       # the empty floor with the target outline
        last_mt, last_key = None, None
        while True:
            finished = self.proc.returncode is not None
            p = self.dir / 'progress.json'
            if not NO_PROGRESS_FILE:
                try:
                    mt = p.stat().st_mtime_ns
                    if mt != last_mt:
                        last_mt = mt
                        d = json.loads(p.read_text())
                        if isinstance(d, dict):
                            self.progress, self.source = d, 'progress.json'
                            objs = [o for o in (d.get('objects') or []) if isinstance(o, dict)]
                            key = hashlib.sha1(json.dumps(objs, sort_keys=True).encode()).hexdigest()
                            if objs and key != last_key:
                                last_key = key
                                await self._render_live(objs)
                except FileNotFoundError:
                    pass
                except (OSError, ValueError):
                    pass
            if finished:
                break
            await asyncio.sleep(LIVE_PERIOD_S)

    # -- end -----------------------------------------------------------------------------------------------
    async def _wait(self, reader):
        rc = await self.proc.wait()
        try:
            await asyncio.wait_for(reader, 10)
        except (TimeoutError, asyncio.CancelledError):
            pass
        kill_group(self.proc.pid, signal.SIGKILL)       # leftovers of the group (pool workers), if any
        self.returncode = rc
        for t in self.tasks[1:2]:
            try:
                await asyncio.wait_for(t, 120)          # one more live pass on the final progress.json
            except (TimeoutError, asyncio.CancelledError):
                pass
        bj = read_json_file(self.dir / 'build.json')
        if self.cancel_requested:
            self.state = 'cancelled'
        elif rc == 0 and bj is not None:
            self.state = 'done'
        else:
            self.state = 'failed'
        self.finished = time.time()
        self.result = build_summary(self.name) if bj is not None and not self.cancel_requested else None
        if self.logf:
            self.logf.close()
            self.logf = None
        self._write_meta()

    async def cancel(self):
        """SIGTERM to the planner's process group (the planner stops its pool, writes progress.json 'failed' /
        'cancelled' and exits 143); SIGKILL to the group if it is still running 8 s later (a backstop)."""
        if not self.running or self.proc is None:
            return False
        self.cancel_requested = True
        if not kill_group(self.proc.pid, signal.SIGTERM):
            return True

        async def escalate(grace=8.0):
            try:
                await asyncio.wait_for(asyncio.shield(self.proc.wait()), grace)
            except TimeoutError:
                self.log.append(f'[app] planner still running {grace:.0f} s after the cancel: SIGKILL to its process '
                                f'group')
                kill_group(self.proc.pid, signal.SIGKILL)
        asyncio.get_running_loop().create_task(escalate())
        return True

    def status(self):
        pr = self.progress if self.source == 'progress.json' else None
        o = self.out
        end = self.finished or time.time()

        def pick(k):
            if pr is not None and pr.get(k) is not None:
                return pr.get(k)
            return o.get(k)
        phase = (pr or {}).get('status') or o.get('phase') or 'starting'
        if self.state == 'cancelled':
            phase = 'cancelled'
        elif self.cancel_requested and self.running:
            phase = 'cancelling'
        d = dict(name=self.name, state=self.state, running=self.running, phase=phase,
                 message=(pr or {}).get('message') or o.get('last_line') or '',
                 elapsed_s=round(end - self.started, 1),
                 search_elapsed_s=(pr or {}).get('elapsed_s', o.get('search_s')),
                 time_budget=self.time_budget, n_objects=pick('n_objects'), iou=pick('iou'),
                 coverage=pick('coverage'), keep_out_violation=pick('keep_out_violation'),
                 volume=bool(self.meta.get('volume')), iou_3d=pick('iou_3d'), iou_mean_views=pick('iou_mean_views'),
                 credit=self.meta.get('credit'), gravity=self.meta.get('gravity') or (pr or {}).get('gravity') or 'on',
                 min_tilt_deg=(pr or {}).get('min_tilt_deg'), verified=(pr or {}).get('verified'),
                 source=self.source, pid=self.proc.pid if self.proc else None, returncode=self.returncode,
                 live=None, live_error=self.live_error, log_tail=list(self.log)[-10:],
                 pool=self.meta['ids'], shape=self.meta['shape_label'], target_size_m=self.meta['target_size_m'],
                 result=self.result)
        if self.live_version:
            v = self.live_version
            d['live'] = dict(version=v, n_objects=self.live_n, front=f'/files/live/{self.name}/front.jpg?v={v}',
                             persp=f'/files/live/{self.name}/persp.jpg?v={v}',
                             top=f'/files/live/{self.name}/top.jpg?v={v}' if self.meta.get('volume') else None)
        return d


CURRENT = {'job': None}


def build_summary(name):
    d = BUILDS / name
    bj = read_json_file(d / 'build.json')
    if bj is None:
        return None
    fin = bj.get('final') or {}
    srch = (bj.get('search') or {})
    app = read_json_file(d / 'app_build.json', {}) or {}
    files = {f: f'/files/builds/{name}/{f}' for f in BUILD_FILES if (d / f).is_file()}
    counts = {}
    for p in bj.get('placements') or []:
        counts[p.get('asset_id')] = counts.get(p.get('asset_id'), 0) + 1
    try:
        mtime = (d / 'build.json').stat().st_mtime
    except OSError:
        mtime = 0
    tgt = bj.get('target') or {}
    mesh = (tgt.get('params') or {}).get('mesh')
    views = fin.get('iou_views') if isinstance(fin.get('iou_views'), list) else None
    bb3 = (tgt.get('volume') or {}).get('bbox3')
    dims = [round(bb3[2 * k + 1] - bb3[2 * k], 3) for k in range(3)] if bb3 and len(bb3) == 6 else None
    gravity = bj.get('gravity') or (bj.get('config') or {}).get('gravity') or 'on'
    ver = bj.get('verify') or {}
    return dict(name=name, verified=bj.get('verified'), note=bj.get('note'), iou=fin.get('iou'), gravity=gravity,
                max_penetration_m=ver.get('max_penetration_m'), max_move_m=ver.get('max_move_m'),
                objects_removed=ver.get('objects_removed_by_rollback'),
                volume=bool(tgt.get('volume')) or fin.get('iou_3d') is not None, iou_3d=fin.get('iou_3d'),
                iou_mean_views=fin.get('iou_mean_views'), iou_top=fin.get('iou_top'),
                coverage_3d=fin.get('coverage_3d'), iou_views=views, target_dims_m=dims,
                credit=model_credit(mesh) if isinstance(mesh, str) else None,
                coverage=fin.get('coverage'), outside_frac=fin.get('outside_frac'),
                keep_out_violation=fin.get('keep_out_violation'),
                n_objects=fin.get('n_objects', srch.get('n_objects')), min_tilt_deg=fin.get('min_tilt_deg'),
                height_m=fin.get('height_m'), total_mass_kg=fin.get('total_mass_kg'),
                target=(bj.get('target') or {}).get('name'), shape=app.get('shape_label'),
                pool=(bj.get('pool') or {}).get('ids'), counts=counts,
                time_budget=(bj.get('config') or {}).get('time_budget'), search_s=srch.get('seconds'),
                wall_s=bj.get('wall_s'), by_app=bool(app), files=files, mtime=mtime,
                thumb=f'/files/gallery/{name}.jpg?v={int(mtime)}' if 'final.png' in files else None)


_GALLERY_CACHE = {}


def list_builds(limit=60):
    rows = []
    for d in BUILDS.iterdir() if BUILDS.is_dir() else []:
        if not d.name.startswith('scan_') or not BUILD_RE.match(d.name):
            continue
        p = d / 'build.json'
        try:
            mt = p.stat().st_mtime
        except OSError:
            continue
        rows.append((mt, d.name))
    rows.sort(reverse=True)
    out = []
    for mt, name in rows[:limit]:
        hit = _GALLERY_CACHE.get(name)
        if hit is None or hit[0] != mt:
            s = build_summary(name)
            if s is None:
                continue
            hit = (mt, {k: s[k] for k in ('name', 'verified', 'iou', 'coverage', 'n_objects', 'min_tilt_deg',
                                          'height_m', 'target', 'shape', 'by_app', 'thumb', 'mtime', 'note',
                                          'volume', 'iou_3d', 'iou_mean_views', 'gravity')})
            _GALLERY_CACHE[name] = hit
        out.append(hit[1])
    return out


def gallery_thumb(name):
    src = BUILDS / name / 'final.png'
    out = GALLERY / f'{name}.jpg'
    if not src.is_file():
        return None
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        from PIL import Image
        im = Image.open(src).convert('RGB')
        im.thumbnail((360, 270))
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f'.{out.name}.{secrets.token_hex(3)}.tmp.jpg')
        im.save(tmp, quality=82)
        os.replace(tmp, out)
    return out


# ==============================================================================================================
# HTTP layer

def _app():
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import FileResponse, JSONResponse, Response
    from starlette.routing import Mount, Route
    from starlette.staticfiles import StaticFiles

    def J(obj, status=200):
        return JSONResponse(obj, status_code=status, headers={'Cache-Control': 'no-store'})

    def api(fn):
        async def wrapped(request: Request):
            try:
                return await fn(request)
            except HTTPError as e:
                return J({'error': e.msg}, e.status)
        return wrapped

    async def read_body_json(request):
        cl = request.headers.get('content-length')
        if cl and cl.isdigit() and int(cl) > LIMITS['json_bytes']:
            raise HTTPError(413, 'request too large')
        body = b''
        async for chunk in request.stream():
            body += chunk
            if len(body) > LIMITS['json_bytes']:
                raise HTTPError(413, 'request too large')
        try:
            d = json.loads(body or b'{}')
        except ValueError:
            raise HTTPError(400, 'invalid JSON') from None
        if not isinstance(d, dict):
            raise HTTPError(400, 'expected a JSON object')
        return d

    async def stream_to_file(request, path, limit):
        cl = request.headers.get('content-length')
        if cl and cl.isdigit() and int(cl) > limit:
            raise HTTPError(413, f'file too large (limit {limit // 2 ** 20} MB)')
        tmp = path.with_name(f'.part_{secrets.token_hex(4)}')
        n = 0
        try:
            with open(tmp, 'wb') as f:
                async for chunk in request.stream():
                    n += len(chunk)
                    if n > limit:
                        raise HTTPError(413, f'file too large (limit {limit // 2 ** 20} MB)')
                    f.write(chunk)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        if n == 0:
            tmp.unlink(missing_ok=True)
            raise HTTPError(400, 'empty file')
        return tmp, n

    # -- pages ---------------------------------------------------------------------------------------------
    async def index(request):
        return FileResponse(STATIC / 'index.html', headers={'Cache-Control': 'no-cache'})

    @api
    async def state(request):
        job = CURRENT['job']
        return J(dict(build=job.status() if job else None, presets=preset_list(), time_budget=TIME_BUDGET,
                      limits=dict(file_mb=LIMITS['file_bytes'] // 2 ** 20, session_files=LIMITS['session_files'],
                                  pool_items=LIMITS['pool_items'], prompt_chars=LIMITS['prompt_chars']),
                      upload_exts=sorted(UPLOAD_EXTS), image_exts=sorted(IMAGE_EXTS),
                      prompt_worker=dict(running=PROMPT.running, busy=PROMPT.busy, message=PROMPT.message),
                      render_worker=dict(running=RENDER.running, busy=RENDER.busy),
                      settings={k: v for k, v in DEMO_SETTINGS.items()}, set_labels=SET_LABELS))

    # -- items ---------------------------------------------------------------------------------------------
    @api
    async def items(request):
        return J(await asyncio.to_thread(list_items))

    @api
    async def thumb(request):
        aid = request.path_params['aid']
        if not scan_exists(aid):
            raise HTTPError(404, 'no such item')
        out = THUMBS / f'{aid}.jpg'
        src = [SCANS / f'{aid}.npz', SCANS / 'visual' / f'{aid}.npz']
        newest = max(p.stat().st_mtime for p in src if p.exists())
        if not out.exists() or out.stat().st_mtime < newest:
            try:
                await RENDER.request({'op': 'thumb', 'asset_id': aid, 'out': str(out)}, priority=2, timeout=60)
            except WorkerError as e:
                raise HTTPError(500, f'thumbnail failed: {e}') from None
        return FileResponse(out, media_type='image/jpeg', headers={'Cache-Control': 'max-age=3600'})

    @api
    async def remove_item(request):
        aid = request.path_params['aid']
        if not APP_ID_RE.match(aid):
            raise HTTPError(403, 'only items you uploaded can be removed')
        job = CURRENT['job']
        if job and job.running and aid in job.meta['ids']:
            raise HTTPError(409, 'this item is used by the running build; cancel it first')
        if any(j.item_id == aid and j.state in ('queued', 'importing') for j in IMPORTS.values()):
            raise HTTPError(409, 'this item is still being imported')
        if not scan_exists(aid) and not (ITEMS / f'{aid}.json').exists():
            raise HTTPError(404, 'no such item')
        async with IMPORT_LOCK:
            side = read_json_file(ITEMS / f'{aid}.json', {}) or {}

            def rm():
                for p in (SCANS / f'{aid}.npz', SCANS / 'visual' / f'{aid}.npz', ITEMS / f'{aid}.json'):
                    p.unlink(missing_ok=True)
                purge_caches(aid)
                from . import scans
                scans._write_index([])                    # drops index rows whose npz is gone
                uid = side.get('upload_id', '')
                if TOKEN_RE.match(uid or '') and _within(UPLOADS / uid, UPLOADS):
                    shutil.rmtree(UPLOADS / uid, ignore_errors=True)
            await asyncio.to_thread(rm)
        try:
            await RENDER.request({'op': 'clear'}, priority=0, timeout=30)
        except WorkerError:
            pass
        return J({'removed': aid})

    @api
    async def resize_item(request):
        aid = request.path_params['aid']
        if not APP_ID_RE.match(aid) or not scan_exists(aid):
            raise HTTPError(404, 'no such item of yours')
        body = await read_body_json(request)
        size_cm = body.get('size_cm')
        if not isinstance(size_cm, (int, float)) or not 0.1 <= size_cm <= 1000:
            raise HTTPError(400, 'size must be a number of cm between 0.1 and 1000')
        job = CURRENT['job']
        if job and job.running and aid in job.meta['ids']:
            raise HTTPError(409, 'this item is used by the running build; cancel it first')
        side = read_json_file(ITEMS / f'{aid}.json', {}) or {}
        uid = side.get('upload_id', '')
        mesh = UPLOADS / uid / side.get('mesh', '') if TOKEN_RE.match(uid or '') else None
        if mesh is None or not mesh.is_file() or not _within(mesh, UPLOADS / uid):
            raise HTTPError(409, 'the original upload of this item is gone; upload it again')
        j = ImportJob(uid, aid, side.get('name') or aid[7:], str(mesh), size_cm / 100.0, side.get('up', 'auto'),
                      side.get('base', 'auto'), kind='resize')
        IMPORTS[uid] = j
        asyncio.get_running_loop().create_task(run_import(j))
        return J(j.to_dict())

    # -- uploads -------------------------------------------------------------------------------------------
    @api
    async def new_upload(request):
        uid = new_token()
        d = UPLOADS / uid
        d.mkdir(parents=True)
        write_json(d / '.session.json', dict(kind='item', created=time.time(), state='open',
                                              client=request.client.host if request.client else None))
        return J({'upload_id': uid})

    @api
    async def put_file(request):
        d = session_dir(request.path_params['uid'])
        sess = read_json_file(d / '.session.json', {})
        if sess.get('state') != 'open' or sess.get('kind') != 'item':
            raise HTTPError(409, 'this upload is closed; start a new one')
        raw = request.path_params['fname']
        try:
            fname = safe_filename(raw)
        except ValueError:
            raise HTTPError(400, f'bad file name {raw!r}') from None
        ext = Path(fname).suffix.lower()
        if ext in ('.usdz', '.usd', '.usda', '.usdc', '.reality'):
            raise HTTPError(400, f'{fname}: USD/USDZ files cannot be read here; export GLB (or OBJ) from the '
                                 f'scanning app instead')
        if ext not in UPLOAD_EXTS:
            raise HTTPError(400, f'{fname}: file type {ext or "(none)"} is not allowed; use '
                                 + ', '.join(sorted(UPLOAD_EXTS)))
        have = session_files(d)
        if len(have) >= LIMITS['session_files']:
            raise HTTPError(413, f'at most {LIMITS["session_files"]} files per item')
        used = sum(p.stat().st_size for p in have)
        limit = min(LIMITS['file_bytes'], LIMITS['session_bytes'] - used)
        if limit <= 0:
            raise HTTPError(413, 'this item is too large in total')
        tmp, n = await stream_to_file(request, d / fname, limit)
        if ext == '.zip':
            try:
                got = await asyncio.to_thread(safe_extract_zip, tmp, d / Path(fname).stem)
            except (ValueError, zipfile.BadZipFile, OSError) as e:
                shutil.rmtree(d / Path(fname).stem, ignore_errors=True)
                raise HTTPError(400, f'{fname}: rejected ZIP: {e}') from None
            finally:
                tmp.unlink(missing_ok=True)
            return J({'name': fname, 'bytes': n, 'extracted': [str(p.relative_to(d)) for p in got]})
        os.replace(tmp, d / fname)
        return J({'name': fname, 'bytes': n})

    @api
    async def start_import(request):
        uid = request.path_params['uid']
        d = session_dir(uid)
        sess = read_json_file(d / '.session.json', {})
        if sess.get('state') != 'open':
            raise HTTPError(409, 'this upload was already imported')
        body = await read_body_json(request)
        mesh = find_mesh(d)
        if mesh is None:
            raise HTTPError(400, 'no mesh file found: upload a GLB, glTF, OBJ (+ MTL + textures), PLY or STL, '
                                 'or a ZIP of those')
        if '=' in str(mesh):
            raise HTTPError(400, 'bad file name')
        name = str(body.get('name') or '').strip()[:60] or mesh.stem
        size_cm = body.get('size_cm')
        if size_cm in ('', None):
            longest = None
        elif isinstance(size_cm, (int, float)) and 0.1 <= size_cm <= 1000:
            longest = float(size_cm) / 100.0
        else:
            raise HTTPError(400, 'size must be a number of cm between 0.1 and 1000 (or empty)')
        up = body.get('up') or 'auto'
        base = body.get('base') or 'auto'
        if up not in ('auto', 'y', 'z') or base not in ('auto', 'keep', 'remove'):
            raise HTTPError(400, 'bad up/base option')
        aid = unique_item_id(name)
        RESERVED_IDS.add(aid)
        sess.update(state='importing', name=name)
        write_json(d / '.session.json', sess)
        job = ImportJob(uid, aid, name, str(mesh), longest, up, base)
        IMPORTS[uid] = job
        asyncio.get_running_loop().create_task(run_import(job))
        return J(job.to_dict())

    @api
    async def upload_status(request):
        uid = request.path_params['uid']
        job = IMPORTS.get(uid)
        if job is None:
            raise HTTPError(404, 'no such import')
        return J(job.to_dict())

    # -- shapes --------------------------------------------------------------------------------------------
    @api
    async def preview(request):
        body = await read_body_json(request)
        ids = [a for a in body.get('ids') or [] if isinstance(a, str) and scan_exists(a)][:LIMITS['pool_items']]
        try:
            return J(await asyncio.to_thread(shape_preview, body.get('shape'), body.get('size'), ids,
                                             body.get('tile') is True))
        except HTTPError:
            raise
        except ValueError as e:
            raise HTTPError(400, f'cannot use this shape: {e}') from None

    @api
    async def shape_upload(request):
        raw = request.path_params['fname']
        try:
            fname = safe_filename(raw)
        except ValueError:
            raise HTTPError(400, f'bad file name {raw!r}') from None
        if Path(fname).suffix.lower() not in IMAGE_EXTS:
            raise HTTPError(400, f'{fname}: use a PNG, JPEG, WebP, BMP or GIF image')
        uid = new_token()
        d = UPLOADS / uid
        d.mkdir(parents=True)
        write_json(d / '.session.json', dict(kind='shape', created=time.time(), state='shape'))
        try:
            tmp, n = await stream_to_file(request, d / 'upload', LIMITS['image_bytes'])
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise

        def convert():
            from PIL import Image
            Image.MAX_IMAGE_PIXELS = LIMITS['image_pixels']
            with Image.open(tmp) as im:
                im.seek(0)
                im = im.convert('RGBA')
                bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, im).convert('L')
                im.thumbnail((1024, 1024))
                im.save(d / 'shape.png')
            from .targets import from_image
            from_image(d / 'shape.png', 1.0)              # raises if there is no shape in it
        try:
            await asyncio.to_thread(convert)
        except Exception as e:  # noqa: BLE001 - any decoding problem is the upload's fault
            shutil.rmtree(d, ignore_errors=True)
            why = ('no dark shape found in it' if 'no material' in str(e) else
                   'too many pixels' if 'DecompressionBomb' in type(e).__name__ else 'could not read it as an image')
            raise HTTPError(400, f'{fname}: not a usable silhouette image ({why})') from None
        finally:
            tmp.unlink(missing_ok=True)
        return J({'shape': {'kind': 'image', 'id': uid}})

    @api
    async def prompt_start(request):
        body = await read_body_json(request)
        text = ' '.join(str(body.get('text') or '').split())[:LIMITS['prompt_chars']]
        if not text:
            raise HTTPError(400, 'type what the shape should be, e.g. "a sitting cat"')
        seed = body.get('seed') if isinstance(body.get('seed'), int) else secrets.randbelow(1000)
        tok = new_token()
        d = PROMPTS / tok
        d.mkdir(parents=True)
        meta = dict(job=tok, text=text, seed=seed, state='queued', message='waiting for the drawing worker',
                    created=time.time(), candidates=[])
        write_json(d / 'job.json', meta)
        PROMPT_JOBS[tok] = meta

        def on_event(ev):
            meta['state'] = 'working'
            meta['message'] = ev.get('msg', '')

        async def go():
            meta['state'], meta['message'] = 'working', ('loading the image models (first time: about a minute)'
                                                         if not PROMPT.running else 'drawing')
            try:
                r = await PROMPT.request(dict(op='generate', text=text, seed=seed, n=8, out_dir=str(d)),
                                         on_event=on_event, timeout=900)
                meta.update(state='done', message='pick one', subject=r.get('subject'),
                            candidates=[dict(c, image=f'/files/prompts/{tok}/image_{c["idx"]}.jpg',
                                             mask=f'/files/prompts/{tok}/mask_{c["idx"]}.png')
                                        for c in r.get('candidates', [])])
                if not meta['candidates']:
                    meta.update(state='failed', message='no usable silhouette came out; try other words')
            except WorkerError as e:
                meta.update(state='failed', message=str(e))
            meta['finished'] = time.time()
            write_json(d / 'job.json', meta)
        asyncio.get_running_loop().create_task(go())
        return J(meta)

    @api
    async def prompt_status(request):
        tok = request.path_params['job']
        meta = PROMPT_JOBS.get(tok) if TOKEN_RE.match(tok) else None
        if meta is None:
            raise HTTPError(404, 'no such drawing job')
        return J(dict(meta, worker=dict(running=PROMPT.running, message=PROMPT.message)))

    # -- builds --------------------------------------------------------------------------------------------
    @api
    async def build_start(request):
        job = CURRENT['job']
        if job is not None and job.running:
            raise HTTPError(409, f'A build is already running ({job.name}, started '
                                 f'{time.time() - job.started:.0f} s ago). Only one build runs at a time: wait for '
                                 f'it to finish or press Cancel.')
        body = await read_body_json(request)
        ids = body.get('ids')
        if not isinstance(ids, list) or not ids:
            raise HTTPError(400, 'pick at least one item for the pool')
        ids = list(dict.fromkeys(a for a in ids if isinstance(a, str)))
        if len(ids) > LIMITS['pool_items']:
            raise HTTPError(400, f'at most {LIMITS["pool_items"]} items in the pool')
        bad = [a for a in ids if not scan_exists(a)]
        if bad:
            raise HTTPError(400, f'unknown items: {", ".join(bad[:5])}')
        busy = [j.item_id for j in IMPORTS.values() if j.state in ('queued', 'importing') and j.item_id in ids]
        if busy:
            raise HTTPError(409, f'still importing: {", ".join(busy)}')
        tb = body.get('time_budget', TIME_BUDGET['default'])
        if not isinstance(tb, (int, float)):
            raise HTTPError(400, 'bad time budget')
        tb = int(min(max(tb, TIME_BUDGET['min']), TIME_BUDGET['max']))
        gravity = body.get('gravity', 'on')
        if gravity not in ('on', 'off'):
            raise HTTPError(400, 'gravity must be "on" or "off"')
        name = 'scan_app_' + time.strftime('%Y%m%d_%H%M%S')
        k = 2
        while (BUILDS / name).exists():
            name = f'scan_app_{time.strftime("%Y%m%d_%H%M%S")}_{k}'
            k += 1
        known = await asyncio.to_thread(planner_flags)
        try:
            argv, meta = await asyncio.to_thread(build_plan, body.get('shape'), body.get('size'), ids, tb, name,
                                                 APP_CONFIG['workers'], known, print, gravity)
        except ValueError as e:
            raise HTTPError(400, f'cannot use this shape: {e}') from None
        job = BuildJob(name, argv, meta)
        CURRENT['job'] = job
        try:
            await job.start()
        except Exception as e:  # noqa: BLE001
            job.state = 'failed'
            job.out['last_line'] = f'could not start the planner: {e}'
            raise HTTPError(500, f'could not start the planner: {e}') from None
        return J(job.status())

    @api
    async def build_cancel(request):
        job = CURRENT['job']
        if job is None or not job.running:
            raise HTTPError(409, 'no build is running')
        await job.cancel()
        return J(job.status())

    @api
    async def build_status(request):
        job = CURRENT['job']
        return J(job.status() if job else {'state': 'idle', 'running': False})

    @api
    async def builds(request):
        return J(await asyncio.to_thread(list_builds))

    @api
    async def build_detail(request):
        name = request.path_params['name']
        if not BUILD_RE.match(name) or not name.startswith('scan_'):
            raise HTTPError(404, 'no such build')
        s = await asyncio.to_thread(build_summary, name)
        if s is None:
            raise HTTPError(404, 'no such build')
        return J(s)

    # -- files ---------------------------------------------------------------------------------------------
    @api
    async def build_file(request):
        name, fname = request.path_params['name'], request.path_params['fname']
        if not BUILD_RE.match(name) or fname not in BUILD_FILES:
            raise HTTPError(404, 'not found')
        p = BUILDS / name / fname
        if not p.is_file() or not _within(p, BUILDS):
            raise HTTPError(404, 'not found')
        dl = request.query_params.get('download')
        return FileResponse(p, filename=f'{name}_{fname}' if dl else None,
                            headers={'Cache-Control': 'no-cache'})

    @api
    async def live_file(request):
        name, fname = request.path_params['name'], request.path_params['fname']
        if not BUILD_RE.match(name) or fname not in LIVE_FILES:
            raise HTTPError(404, 'not found')
        p = LIVE / name / fname
        if not p.is_file():
            raise HTTPError(404, 'not found')
        return FileResponse(p, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})

    @api
    async def prompt_file(request):
        tok, fname = request.path_params['job'], request.path_params['fname']
        if not TOKEN_RE.match(tok) or not re.match(r'^(image_\d{1,2}\.jpg|mask_\d{1,2}\.png)$', fname):
            raise HTTPError(404, 'not found')
        p = PROMPTS / tok / fname
        if not p.is_file():
            raise HTTPError(404, 'not found')
        return FileResponse(p, headers={'Cache-Control': 'max-age=3600'})

    @api
    async def preview_file(request):
        fname = request.path_params['fname']
        if not re.match(r'^[0-9a-f]{16}\.png$', fname) or not (PREVIEWS / fname).is_file():
            raise HTTPError(404, 'not found')
        return FileResponse(PREVIEWS / fname, headers={'Cache-Control': 'max-age=3600'})

    @api
    async def gallery_file(request):
        fname = request.path_params['fname']
        name = fname[:-4] if fname.endswith('.jpg') else ''
        if not BUILD_RE.match(name or '-') or not name.startswith('scan_'):
            raise HTTPError(404, 'not found')
        p = await asyncio.to_thread(gallery_thumb, name)
        if p is None:
            raise HTTPError(404, 'not found')
        return FileResponse(p, media_type='image/jpeg', headers={'Cache-Control': 'max-age=600'})

    @asynccontextmanager
    async def lifespan(app):
        global IMPORT_LOCK
        IMPORT_LOCK = asyncio.Lock()
        for d in (UPLOADS, APP_DATA, THUMBS, LIVE, PROMPTS, PREVIEWS, ITEMS, GALLERY, LOGS):
            d.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(housekeeping)
        warm = asyncio.get_running_loop().run_in_executor(None, planner_flags)     # read the planner's --help now
        try:
            yield
        finally:
            job = CURRENT['job']
            if job is not None and job.running:
                print(f'[app] stopping: cancelling build {job.name}', flush=True)
                await job.cancel()
                try:
                    await asyncio.wait_for(job.proc.wait(), 10)
                except TimeoutError:
                    kill_group(job.proc.pid, signal.SIGKILL)
            await RENDER.stop()
            await PROMPT.stop()

    routes = [
        Route('/', index),
        Route('/api/state', state),
        Route('/api/items', items),
        Route('/api/thumb/{aid}', thumb),
        Route('/api/items/{aid}', remove_item, methods=['DELETE']),
        Route('/api/items/{aid}/resize', resize_item, methods=['POST']),
        Route('/api/uploads', new_upload, methods=['POST']),
        Route('/api/uploads/{uid}/files/{fname}', put_file, methods=['PUT', 'POST']),
        Route('/api/uploads/{uid}/import', start_import, methods=['POST']),
        Route('/api/uploads/{uid}', upload_status),
        Route('/api/shape/preview', preview, methods=['POST']),
        Route('/api/shape/upload/{fname}', shape_upload, methods=['PUT', 'POST']),
        Route('/api/prompt', prompt_start, methods=['POST']),
        Route('/api/prompt/{job}', prompt_status),
        Route('/api/build', build_start, methods=['POST']),
        Route('/api/build/cancel', build_cancel, methods=['POST']),
        Route('/api/build/status', build_status),
        Route('/api/builds', builds),
        Route('/api/builds/{name}', build_detail),
        Route('/files/builds/{name}/{fname}', build_file),
        Route('/files/live/{name}/{fname}', live_file),
        Route('/files/prompts/{job}/{fname}', prompt_file),
        Route('/files/previews/{fname}', preview_file),
        Route('/files/gallery/{fname}', gallery_file),
        Mount('/static', app=StaticFiles(directory=str(STATIC)), name='static'),
    ]
    return Starlette(routes=routes, lifespan=lifespan)


PROMPT_JOBS = {}
APP_CONFIG = {'workers': DEMO_SETTINGS['workers']}


def housekeeping(max_age_s=24 * 3600):
    """Remove upload sessions that were never imported (older than a day) and stale preview images."""
    now = time.time()
    for d in UPLOADS.iterdir() if UPLOADS.is_dir() else []:
        s = read_json_file(d / '.session.json')
        if TOKEN_RE.match(d.name) and s and s.get('state') in ('open', 'failed') and now - s.get('created', now) > max_age_s:
            shutil.rmtree(d, ignore_errors=True)
    for p in PREVIEWS.glob('*.png'):
        if now - p.stat().st_mtime > 7 * max_age_s:
            p.unlink(missing_ok=True)


# ==============================================================================================================
# worker processes

def _worker_io():
    """Responses go to the real stdout; anything else printed (Python or C) goes to stderr."""
    out = os.fdopen(os.dup(1), 'w', buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def send(obj):
        out.write(json.dumps(obj) + '\n')
        out.flush()
    return send


def _read_lines(idle_s=None):
    buf = b''
    while True:
        if b'\n' in buf:
            line, buf = buf.split(b'\n', 1)
            yield line
            continue
        r, _, _ = select.select([0], [], [], idle_s)
        if not r:
            return                                   # idle: exit
        chunk = os.read(0, 1 << 16)
        if not chunk:
            return
        buf += chunk


def worker_main(kind):
    send = _worker_io()
    handlers = dict(render=_render_handlers, prompt=_prompt_handlers)[kind]()
    idle = PROMPT_IDLE_S if kind == 'prompt' else None
    for line in _read_lines(idle):
        try:
            req = json.loads(line)
        except ValueError:
            continue
        rid = req.get('id')

        def emit(msg, rid=rid):
            send({'id': rid, 'event': 'status', 'msg': msg})
        try:
            fn = handlers[req.get('op')]
            send({'id': rid, 'ok': True, 'result': fn(req, emit)})
        except Exception as e:  # noqa: BLE001 - reported to the server
            import traceback
            traceback.print_exc()
            send({'id': rid, 'ok': False, 'error': f'{type(e).__name__}: {e}'})
    print(f'[{kind} worker] exiting', file=sys.stderr, flush=True)


def _save_jpeg(img, path, quality=85):
    from PIL import Image
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp.jpg')
    Image.fromarray(img).save(tmp, quality=quality)
    os.replace(tmp, path)


def _render_handlers():
    import numpy as np
    import mujoco
    from scipy.ndimage import binary_dilation, binary_erosion
    from . import sim
    from .targets import Target, make_target
    tcache = {}

    def get_target(t):
        bd = Path(t.get('build_dir') or '')
        tj = bd / 'target.json'
        if t.get('build_dir') and tj.is_file():
            key = (str(tj), tj.stat().st_mtime_ns)
            if key not in tcache:
                tcache[key] = Target.load(bd / 'target')
            return tcache[key]
        key = (t['spec'], json.dumps(t['args'], sort_keys=True))
        if key not in tcache:
            tcache[key] = make_target(t['spec'], **t['args'])
        return tcache[key]

    def placements(objs):
        out = []
        for o in objs:
            p = [float(v) for v in o['pose']]
            out.append(sim.Placement(str(o['asset_id']), np.array(p[:3]), np.array(p[3:7]),
                                     float(o.get('scale', o.get('scale_mult', 1.0)))))
        return out

    def world_box(pl):
        """(lo, hi) world AABB of the placements' bbox corners."""
        pts = []
        for p in pl:
            a = sim.get_asset(p.asset_id)
            lo, hi = np.asarray(a.bbox_min) * p.scale_mult, np.asarray(a.bbox_max) * p.scale_mult
            c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            R = sim._qmat(p.quat)
            pts.append(c @ R.T + p.pos)
        P = np.concatenate(pts)
        return P.min(0), P.max(0)

    def overlay(img, mask, origin, pix, keep, cx, cv, ppm):
        """Tint and outline a target mask (mask[iv, ih], row 0 at the bottom; cell centre = origin + (i + .5) pix)
        on an orthographic image centred on (cx, cv) at ppm pixels per metre; keep-out outlined in magenta."""
        H, W = img.shape[:2]
        x = cx + (np.arange(W) + 0.5 - W / 2) / ppm
        z = cv - (np.arange(H) + 0.5 - H / 2) / ppm
        ix = np.floor((x - origin[0]) / pix).astype(int)
        iz = np.floor((z - origin[1]) / pix).astype(int)
        okx = (ix >= 0) & (ix < mask.shape[1])
        okz = (iz >= 0) & (iz < mask.shape[0])
        sub = np.ix_(np.clip(iz, 0, mask.shape[0] - 1), np.clip(ix, 0, mask.shape[1] - 1))
        inside = okz[:, None] & okx[None, :]
        M = mask[sub] & inside
        out = img.astype(np.float32)
        out[M] = 0.86 * out[M] + 0.14 * np.array([255, 40, 40])
        edge = binary_dilation(M) & ~binary_erosion(M)
        out[edge] = (225, 25, 25)
        if keep is not None:
            K = keep[sub] & inside
            ek = binary_dilation(K) & ~K
            out[ek] = (200, 0, 200)
        return out.clip(0, 255).astype(np.uint8)

    def ortho(sc, W, H, lookat, half_h, depth, azimuth, elevation):
        """Orthographic render showing 2 half_h metres vertically (visible height = 2 d tan(fovy / 2)); the camera
        backs off at least `depth` metres so nothing is clipped, and the scale is taken from that distance.
        -> (image, pixels per metre)."""
        tan = math.tan(math.radians(sc.model.vis.global_.fovy / 2))
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance = max(half_h / tan, depth)
        cam.azimuth, cam.elevation, cam.orthographic = azimuth, elevation, 1
        return sc.render(None, width=W, height=H, camera=cam), H / (2 * cam.distance * tan)

    def live(req, emit):
        t = get_target(req['target'])
        pl = placements(req.get('objects') or [])
        W, H = [int(v) for v in req.get('size', LIVE_SIZE)]
        vol = t.volume is not None
        if vol:
            x0, x1, y0, y1, _, z1 = t.bbox3()
        else:
            x0, x1, _, z1 = t.bbox('all')
            y0, y1 = -0.15 * z1, 0.15 * z1
        if pl:
            lo, hi = world_box(pl)
            x0, x1, z1 = min(x0, lo[0]), max(x1, hi[0]), max(z1, hi[2])
            y0, y1 = min(y0, lo[1]), max(y1, hi[1])
        out_dir = Path(req['out_dir'])
        sc = sim.Scene(pl)
        try:
            # front: orthographic along +y, the target's front projection outlined
            cx, cz, cy = (x0 + x1) / 2, z1 / 2 * 1.02, (y0 + y1) / 2
            half_h = max((x1 - x0) / 2 * H / W, z1 / 2) * 1.12
            front, ppm = ortho(sc, W, H, [cx, cy, cz], half_h, (y1 - y0) + 0.3, 90.0, 0.0)
            _save_jpeg(overlay(front, t.mask, t.origin, t.pixel_size, t.keep_out, cx, cz, ppm), out_dir / 'front.jpg')
            # 3/4 view framing the target (stable while the structure grows)
            ext = np.array([x1 - x0, y1 - y0, z1])
            r = max(float(np.linalg.norm(ext)) / 2, 0.05)
            persp = sc.render(None, width=W, height=H, camera=dict(
                lookat=[cx, cy, z1 * 0.4], distance=0.8 * r / math.sin(math.radians(22.5)), azimuth=60.0,
                elevation=-30.0 if vol else -22.0))
            _save_jpeg(persp, out_dir / 'persp.jpg')
            if vol:
                # from above: orthographic straight down (image right = +x, up = +y), the target's top outline
                cy = (y0 + y1) / 2
                half_h = max((x1 - x0) / 2 * H / W, (y1 - y0) / 2) * 1.12
                top, ppm = ortho(sc, W, H, [cx, cy, 0.0], half_h, z1 + 0.3, 90.0, -89.9)
                keep = t.keep_volume.any(2).T if t.keep_volume is not None and t.keep_volume.any() else None
                top = overlay(top, t.volume.any(2).T, t.vorigin[:2], t.voxel, keep, cx, cy, ppm)
                _save_jpeg(top, out_dir / 'top.jpg')
        finally:
            sc.close()
        return dict(n=len(pl), top=vol)

    def thumb(req, emit):
        aid = req['asset_id']
        if not ID_RE.match(aid):
            raise ValueError('bad id')
        a = sim.get_asset(aid)
        sc = sim.Scene([sim.Placement(aid, [0.0, 0.0, -float(a.bbox_min[2]) + 1e-4], [1.0, 0, 0, 0])])
        try:
            img = sc.render(None, width=256, height=256, camera=dict(azimuth=135.0, elevation=-25.0, margin=1.25))
        finally:
            sc.close()
        _save_jpeg(img, req['out'])
        return dict(ok=True)

    def clear(req, emit):
        sim.clear_cache()
        return dict(ok=True)

    return dict(live=live, thumb=thumb, clear=clear)


def _prompt_handlers():
    from . import prompt as P
    state = {'gen': None}

    def generate(req, emit):
        import torch
        if state['gen'] is None:
            emit('loading the image models (SDXL-Turbo + CLIP, about 9 GB of GPU memory)')
            t0 = time.time()
            state['gen'] = P.Generator()
            emit(f'models loaded in {time.time() - t0:.0f} s')
        text = req['text']
        m = P.MATERIAL_SPLIT.search(text.lower())
        shape_text = text[:m.start()].strip() if m and m.start() > 0 else text
        r, _ = P.parse_request(shape_text, None)
        subject = r.get('image_subject') or shape_text
        n = int(min(max(int(req.get('n', 8)), 1), 12))
        emit(f'drawing {n} silhouettes of "{subject}"')
        torch.manual_seed(int(req.get('seed', 0)))
        sil = P.make_silhouette(state['gen'], subject, seed=int(req.get('seed', 0)), n=n)
        out = Path(req['out_dir'])
        cands = []
        for i, (im, mask, score) in enumerate(zip(sil['images'], sil['masks'], sil['scores'])):
            if mask is None or not mask.any():
                continue
            try:
                simple = P.simplify(mask)
            except Exception:  # noqa: BLE001
                simple = mask
            if simple is None or not simple.any():
                continue
            im.convert('RGB').resize((256, 256)).save(out / f'image_{i}.jpg', quality=85)
            P.mask_image(simple).save(out / f'mask_{i}.png')
            cands.append(dict(idx=i, score=round(float(score), 1), best=i == sil['chosen']))
        cands.sort(key=lambda c: -c['score'])
        return dict(subject=subject, candidates=cands)

    return dict(generate=generate)


# ==============================================================================================================
# entry point

def _lan_addresses():
    out = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('10.255.255.255', 1))                 # no packet is sent; picks the outgoing interface
        out.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Stack your stuff: web app (see APP.md)')
    ap.add_argument('--host', default='127.0.0.1', help='bind address (0.0.0.0: reachable from your network)')
    ap.add_argument('--port', type=int, default=8180)
    ap.add_argument('--workers', type=int, default=DEMO_SETTINGS['workers'], help='planner worker processes')
    ap.add_argument('--no-progress-file', action='store_true',
                    help='ignore the planner\'s progress.json (tests the stdout-only fallback)')
    ap.add_argument('--worker', choices=['render', 'prompt'], default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.worker:
        worker_main(args.worker)
        return
    global NO_PROGRESS_FILE
    NO_PROGRESS_FILE = args.no_progress_file
    APP_CONFIG['workers'] = max(1, args.workers)
    import uvicorn
    print(f'[app] Stack your stuff: http://{"localhost" if args.host in ("127.0.0.1", "localhost") else args.host}'
          f':{args.port}/   (planner workers: {APP_CONFIG["workers"]})', flush=True)
    if args.host not in ('127.0.0.1', 'localhost', '::1'):
        lan = ', '.join(f'http://{a}:{args.port}/' for a in _lan_addresses()) or '(this machine\'s address)'
        print('[app] NOTE: listening on all interfaces. Anyone on your local network can open this page, upload '
              'files to this machine and start builds. Use it only on a network you trust, and stop the server '
              f'when the demo is over. Phones on the same Wi-Fi: {lan}', flush=True)
    uvicorn.run(_app(), host=args.host, port=args.port, log_level='warning', access_log=False)


if __name__ == '__main__':
    main()
