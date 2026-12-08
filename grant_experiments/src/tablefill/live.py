"""The live page: the phone's camera with the table outlined; type a theme and press Fill.

Run with `tablefill live SOURCE` and open http://localhost:8765. SOURCE is:
  test         made-up frames of a cluttered table (no phone needed)
  usb          the Record3D app over a USB cable (needs the `usb` extra: uv sync --extra usb)
  <address>    the Record3D app over Wi-Fi, at the address the app shows (for example 192.168.1.20)

The phone side, the Wi-Fi protocol and the depth decoding are Kevin's (kevin_experiments/07_table_plane/live_scan.py on
the kevin-experiments branch), after github.com/marek-simonik/record3d-simple-wifi-streaming-demo.
"""
import base64
import io
import json
import threading
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from . import draw, fill, model, render, scan, synthetic, theme

PORT = 8765
RECORD3D_WIFI_RANGE_M = 3.0      # Record3D colours depth as hue: 0 to 1 is 0 to 3 m
WIFI_PLANE_TOLERANCE = 0.02      # m; video compression makes Wi-Fi depth noisier than USB
MAX_DETECTION_POINTS = 8000
CAPTURES = Path(__file__).resolve().parents[2] / 'captures'


def hue_to_depth(depth_rgb):
    """Metres from Record3D's hue-coloured depth picture; black or grey pixels hold no depth."""
    rgb = depth_rgb.astype(np.float32) / 255
    red, green, blue = np.moveaxis(rgb, -1, 0)
    brightest, spread = rgb.max(-1), np.ptp(rgb, -1)
    with np.errstate(divide='ignore', invalid='ignore'):
        sextant = np.select([brightest == red, brightest == green],
                            [((green - blue) / spread) % 6, (blue - red) / spread + 2], (red - green) / spread + 4)
    return np.where(spread > 0.2, RECORD3D_WIFI_RANGE_M * sextant / 6, 0).astype(np.float32)


def wifi_intrinsics(metadata, picture_height):
    """Camera matrix scaled to the received picture; Record3D sends it column by column."""
    K = np.array(metadata['K'], float).reshape(3, 3)
    if K[0, 2] == 0:
        K = K.T
    original_height = metadata.get('originalSize', [0, 256 if K[1, 2] < 256 else 640])[1]
    K = K * picture_height / original_height
    K[2, 2] = 1
    return K


def data_url(picture, kind='JPEG'):
    buffer = io.BytesIO()
    (picture if isinstance(picture, Image.Image) else Image.fromarray(picture)).save(buffer, kind, quality=85)
    return f'data:image/{kind.lower()};base64,' + base64.b64encode(buffer.getvalue()).decode()


def outline_in_picture(frame, seed=0):
    """The table outline in picture pixels and its size, or the reason there is none. Fast: a sample of the points."""
    points = scan.backproject(frame.depth, frame.depth_K, frame.confidence)
    if len(points) > MAX_DETECTION_POINTS:
        points = points[np.random.default_rng(seed).choice(len(points), MAX_DETECTION_POINTS, replace=False)]
    try:
        table = scan.detect_table(points)
    except (scan.NoTable, ValueError) as problem:
        return {'problem': str(problem)}
    except Exception:
        return {'problem': 'No table found.'}
    to_pixels = lambda corners: ((corners @ frame.K.T)[:, :2] / corners[:, 2:]).round(1).tolist()
    return {'outline': to_pixels(table['polygon']), 'size_m': [float(s) for s in table['size']]}


class Phone:
    """The newest frame, from whichever source."""

    def __init__(self, source):
        self.source, self.lock, self.frame, self.metadata = source, threading.Lock(), None, None
        if source == 'usb':
            from record3d import Record3DStream
            phones = Record3DStream.get_connected_devices()
            if not phones:
                raise SystemExit('No iPhone found. Plug in USB, open Record3D, turn on USB streaming, press record.')
            self.stream, self.ready = Record3DStream(), threading.Event()
            self.stream.on_new_frame = self.ready.set
            self.stream.on_stream_stopped = lambda: print('The phone stopped streaming.')
            self.stream.connect(phones[0])

    def pull(self):
        """usb and test: fetch a new frame."""
        if self.source == 'test':
            t = time.monotonic()
            eye = (0.15 + 0.08 * np.sin(0.4 * t), -0.85, 0.62 + 0.03 * np.sin(0.7 * t))
            frame, _ = synthetic.make_frame(eye=eye, seed=int(t * 10))
        else:
            if not self.ready.wait(5):
                raise RuntimeError('No picture from the phone. Is Record3D recording?')
            self.ready.clear()
            depth, rgb = np.array(self.stream.get_depth_frame()), np.array(self.stream.get_rgb_frame())
            lens = self.stream.get_intrinsic_mat()
            K = np.array([[lens.fx, 0, lens.tx], [0, lens.fy, lens.ty], [0, 0, 1.0]])
            frame = scan.Frame(depth.astype(np.float32), rgb, K, np.array(self.stream.get_confidence_frame()))
        with self.lock:
            self.frame = frame
        return frame

    def take_wifi(self, frame_rgb):
        height, half = frame_rgb.shape[0], frame_rgb.shape[1] // 2
        K = wifi_intrinsics(self.metadata, height)
        frame = scan.Frame(hue_to_depth(frame_rgb[:, :half]), np.ascontiguousarray(frame_rgb[:, half:2 * half]), K)
        with self.lock:
            self.frame = frame
        return frame


class Filler:
    def __init__(self):
        self.loaded = model.load()
        self.library = render.library_if_drawable()
        self.lock = threading.Lock()

    def run(self, frame, theme_text, seed, strength):
        with self.lock:
            started = time.monotonic()
            chosen = theme.resolve(theme_text, self.loaded.class_names)
            table = scan.scan_table(frame)
            result = fill.fill(table, self.loaded, chosen, seed=seed, strength=strength, library=self.library)
            return {'overlay': data_url(render.picture(frame, table, result, self.library)), 'top': data_url(draw.top_view(table, result), 'PNG'),
                    'names': [draw.label(n) for n in result.names], 'stacked': int(sum(s >= 0 for s in result.supports)),
                    'already_there': len(table.real_objects), 'table_type': chosen.table_type.replace('_', ' '),
                    'theme_origin': chosen.origin, 'notes': result.notes, 'seconds': round(time.monotonic() - started, 1)}


PAGE = (Path(__file__).parent / 'live.html').read_text


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, content_type='application/json', status=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def ask_phone(self, path, body=None):
        request = urllib.request.Request(f'http://{self.server.address}/{path}', body, {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                return self.reply(response.read())
        except urllib.error.HTTPError as error:
            problem = 'Another device is already watching the phone.' if error.code == 403 else f'The phone answered with error {error.code}.'
        except OSError:
            problem = f'Cannot reach {self.server.address}. Same Wi-Fi? Is Record3D recording with Wi-Fi streaming on?'
        self.reply({'problem': problem}, status=502)

    def do_GET(self):
        phone = self.server.phone
        path = self.path.split('?')[0]
        if path == '/':
            mode = 'wifi' if phone.source not in ('usb', 'test') else 'server'
            themes = sorted(theme.saved_themes())
            self.reply(PAGE().replace('__MODE__', mode).replace('__THEMES__', json.dumps(themes)).encode(), 'text/html; charset=utf-8')
        elif path == '/phone/getOffer' and phone.source not in ('usb', 'test'):
            phone.metadata = None
            self.ask_phone('getOffer')
        elif path == '/frame' and phone.source in ('usb', 'test'):
            try:
                frame = phone.pull()
            except RuntimeError as problem:
                return self.reply({'problem': str(problem)})
            self.reply(outline_in_picture(frame) | {'picture': data_url(frame.rgb), 'picture_size': [frame.rgb.shape[1], frame.rgb.shape[0]]})
        else:
            self.reply({'problem': 'no such page'}, status=404)

    def do_POST(self):
        phone = self.server.phone
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        if self.path == '/phone/answer' and phone.source not in ('usb', 'test'):
            return self.ask_phone('answer', body)
        if self.path == '/wifi_frame':
            return self.wifi_frame(body)
        if self.path == '/save':
            with phone.lock:
                frame = phone.frame
            if frame is None:
                return self.reply({'problem': 'No frame yet.'})
            CAPTURES.mkdir(exist_ok=True)
            path = CAPTURES / f'table_{datetime.now():%Y%m%d_%H%M%S}.npz'
            frame.save(path)
            return self.reply({'saved': str(path.relative_to(CAPTURES.parent))})
        if self.path == '/fill':
            with phone.lock:
                frame = phone.frame
            if frame is None:
                return self.reply({'problem': 'No frame yet.'})
            request = json.loads(body or b'{}')
            try:
                return self.reply(self.server.filler.run(frame, request.get('theme', ''), int(request.get('seed', 0)), float(request.get('strength', 2.0))))
            except (scan.NoTable, LookupError) as problem:
                return self.reply({'problem': str(problem)})
            except Exception as problem:
                traceback.print_exc()
                return self.reply({'problem': f'{type(problem).__name__}: {problem}'})
        self.reply({'problem': 'no such page'}, status=404)

    def wifi_frame(self, body):
        phone = self.server.phone
        try:
            width, height = int(self.headers['X-Width']), int(self.headers['X-Height'])
            frame_rgb = np.frombuffer(body, np.uint8).reshape(height, width, 4)[..., :3]
        except (TypeError, ValueError):
            return self.reply({'problem': 'bad frame'}, status=400)
        if phone.metadata is None:
            try:
                with urllib.request.urlopen(f'http://{self.server.address}/metadata', timeout=8) as response:
                    phone.metadata = json.load(response)
            except (OSError, ValueError):
                return self.reply({'problem': 'The phone did not send its camera details.'})
        self.reply(outline_in_picture(phone.take_wifi(frame_rgb)))

    def log_message(self, *arguments):
        pass


def serve(source, port=PORT):
    try:
        server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    except OSError:
        raise SystemExit(f'Port {port} is busy. Is the live page already running?')
    if source not in ('usb', 'test'):
        scan.PLANE_TOLERANCE = WIFI_PLANE_TOLERANCE
    server.phone = Phone(source)
    server.address = source
    print('Loading the model...', flush=True)
    server.filler = Filler()
    print(f'Open http://localhost:{port}  (Ctrl-C stops)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
