"""Live iPhone table scan: draws the table outline and size on the camera picture, and can fill the largest flat surfaces with objects.

    python kevin_experiments/07_table_plane/live_scan.py 192.168.1.20   # Wi-Fi: the address Record3D shows
    python kevin_experiments/07_table_plane/live_scan.py usb            # USB cable
    python kevin_experiments/07_table_plane/live_scan.py test           # no phone: a made-up 1.0 x 0.6 m table

Then open http://localhost:8765 on this Mac. The table finder is the one in detect_table.ipynb.
Wi-Fi protocol and depth colours follow github.com/marek-simonik/record3d-simple-wifi-streaming-demo.
"""
import base64, io, json, re, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import QhullError

from surface_fill import ScannedScene, SurfaceFiller, find_surfaces

PORT = 8765
RECORD3D_WIFI_RANGE_M = 3.0  # Record3D colours depth as hue: 0 to 1 means 0 to 3 m
WIFI_DIST_THRESH = 0.02      # m; video compression makes Wi-Fi depth noisier than USB, so the plane is allowed to be thicker
MAX_DETECTION_POINTS = 8000  # more points are slower without changing the outline much

table_finder = {}
notebook_cells = json.loads((Path(__file__).parent / 'detect_table.ipynb').read_text())['cells']
for cell_source in (''.join(cell['source']) for cell in notebook_cells if cell['cell_type'] == 'code'):
    if cell_source.startswith('import numpy') or 'def detect_table' in cell_source:
        exec(cell_source, table_finder)


def hue_to_depth(depth_rgb):
    """Metres from Record3D's hue-coloured depth picture; black or grey pixels hold no depth."""
    rgb = depth_rgb.astype(np.float32) / 255
    red, green, blue = np.moveaxis(rgb, -1, 0)
    brightest, spread = rgb.max(-1), np.ptp(rgb, -1)
    with np.errstate(divide='ignore', invalid='ignore'):
        sextant = np.select([brightest == red, brightest == green],
                            [((green - blue) / spread) % 6, (blue - red) / spread + 2], (red - green) / spread + 4)
    return np.where(spread > 0.2, RECORD3D_WIFI_RANGE_M * sextant / 6, 0)


def wifi_intrinsics(metadata, picture_height):
    """Camera matrix scaled to the received picture; Record3D sends it column by column."""
    camera_matrix = np.array(metadata['K'], float).reshape(3, 3)
    if camera_matrix[0, 2] == 0:
        camera_matrix = camera_matrix.T
    original_height = metadata.get('originalSize', [0, 256 if camera_matrix[1, 2] < 256 else 640])[1]
    camera_matrix = camera_matrix * picture_height / original_height
    camera_matrix[2, 2] = 1
    return camera_matrix


class LiveScene:
    """The newest depth points, and the filled surfaces once Fill has been pressed."""

    def __init__(self):
        self.lock, self.depth_points, self.scene, self.filler = threading.Lock(), None, None, None
        self.message, self.filling = '', False

    def fill(self, surface_count):
        try:
            with self.lock:
                depth_points = self.depth_points
                surfaces = [] if depth_points is None else find_surfaces(table_finder['detect_table'], depth_points, surface_count)
            if not surfaces:
                self.message = 'No flat surface found. Point the phone at a table, less than 1.5 m away.'
                return
            self.filler = self.filler or SurfaceFiller()
            started = time.monotonic()
            scene = ScannedScene(self.filler, surfaces, seed=int(time.time()))
            with self.lock:
                self.scene = scene
            self.message = f'{len(surfaces)} surface(s), {len(scene.names)} objects in {time.monotonic() - started:.1f} s: ' + ', '.join(scene.names)
        finally:
            self.filling = False

    def start_filling(self, surface_count):
        with self.lock:
            if self.filling:
                return
            self.filling, self.message = True, 'Filling…'
        threading.Thread(target=self.fill, args=(surface_count,), daemon=True).start()

    def clear(self):
        with self.lock:
            self.scene, self.message = None, ''


live_scene = LiveScene()


def find_table(depth, picture_matrix, depth_matrix, confidence=None, dist_thresh=0.01):
    """Outline in picture pixels, size in metres and the objects to draw, or the reason there is no table."""
    started = time.monotonic()
    table_finder['DIST_THRESH'] = dist_thresh
    depth_points = table_finder['backproject'](depth, depth_matrix, confidence)
    if len(depth_points) > MAX_DETECTION_POINTS:
        depth_points = depth_points[np.random.default_rng(0).choice(len(depth_points), MAX_DETECTION_POINTS, replace=False)]
    live_scene.depth_points = depth_points
    try:
        table = table_finder['detect_table'](depth_points)
    except (SystemExit, QhullError, ValueError) as problem:
        return {'problem': str(problem).splitlines()[0]}
    scene, scene_reply = live_scene.scene, {'message': live_scene.message, 'filling': live_scene.filling}
    if scene is not None:
        scene_reply |= {'following': scene.follow(table), 'object_points': scene.draw_list(picture_matrix)}
    to_pixels = lambda corners: ((corners @ picture_matrix.T)[:, :2] / corners[:, 2:]).round(1).tolist()
    return scene_reply | {'outline': to_pixels(table['polygon']), 'rectangle': to_pixels(table['rect']), 'size_m': [float(side) for side in table['size']],
            'milliseconds': round(1000 * (time.monotonic() - started))}


def find_table_in_wifi_frame(frame_rgb, metadata):
    """The left half of a Wi-Fi frame is depth, the right half is the camera picture."""
    height, half_width = frame_rgb.shape[0], frame_rgb.shape[1] // 2
    camera_matrix = wifi_intrinsics(metadata, height)
    return find_table(hue_to_depth(frame_rgb[:, :half_width]), camera_matrix, camera_matrix, dist_thresh=WIFI_DIST_THRESH)


TEST_METADATA = {'K': [270, 0, 0, 0, 270, 0, 180, 240, 1], 'originalSize': [360, 480]}


def test_frame(seconds):
    """What Record3D would send for a 1.0 x 0.6 m table with a lower 0.45 x 0.22 m shelf beside it, seen by a camera that turns and tilts."""
    height, width, fx = 480, 360, 270
    turn, tilt = 0.5 * np.sin(0.5 * seconds), -(0.5 + 0.15 * np.sin(0.8 * seconds))
    table_axes = (np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
                  @ np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]]))
    pixel_y, pixel_x = np.mgrid[:height, :width]
    rays = np.stack([(pixel_x - width / 2) / fx, (pixel_y - height / 2) / fx, np.ones((height, width))], -1)
    table_centre, up = np.array([0, 0, 0.95]), table_axes[:, 2]

    def hit(plane_point):
        with np.errstate(divide='ignore'):
            return (plane_point @ up) / (rays @ up)

    depth, floor_depth = hit(table_centre), hit(table_centre + 0.75 * up)
    on_table_xy = (rays * depth[..., None] - table_centre) @ table_axes[:, :2]
    is_table = (np.abs(on_table_xy) <= [0.3, 0.5]).all(-1) & (depth > 0)
    shelf_depth = hit(table_centre + 0.12 * up)
    on_shelf_xy = (rays * shelf_depth[..., None] - table_centre - 0.12 * up) @ table_axes[:, :2]
    is_shelf = ~is_table & (np.abs(on_shelf_xy - [0.46, 0]) <= [0.11, 0.225]).all(-1)
    depth = np.where(is_shelf, shelf_depth, depth)
    is_table |= is_shelf
    depth = np.where(is_table, depth, np.where((floor_depth > 0) & (floor_depth < 2.8), floor_depth, 0))
    hue = np.where(depth > 0, 255 * 6 * depth / RECORD3D_WIFI_RANGE_M, 0)
    channel = lambda shift: np.clip(255 * 2 - np.abs((hue + shift) % (255 * 6) - 255 * 3), 0, 255)
    depth_rgb = np.stack([255 - channel(0), channel(255 * 1), channel(-255 * 1)], -1) * (depth > 0)[..., None]
    camera_rgb = np.where(is_table[..., None], [150, 105, 60], [90, 95, 100])
    return np.concatenate([depth_rgb, camera_rgb], 1).round().astype(np.uint8)


def jpeg_data_url(rgb):
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, 'JPEG', quality=80)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()


class UsbPhone:
    def __init__(self):
        from record3d import Record3DStream
        phones = Record3DStream.get_connected_devices()
        if not phones:
            raise SystemExit('No iPhone found. Plug in USB, open Record3D, turn on USB Streaming, press record.')
        self.stream, self.frame_ready = Record3DStream(), threading.Event()
        self.stream.on_new_frame = self.frame_ready.set
        self.stream.on_stream_stopped = lambda: print('The phone stopped streaming.')
        self.stream.connect(phones[0])

    def scan(self):
        if not self.frame_ready.wait(5):
            return {'problem': 'No picture from the phone. Is Record3D recording?'}
        self.frame_ready.clear()
        depth, rgb = np.array(self.stream.get_depth_frame()), np.array(self.stream.get_rgb_frame())
        lens = self.stream.get_intrinsic_mat()
        picture_matrix = np.array([[lens.fx, 0, lens.tx], [0, lens.fy, lens.ty], [0, 0, 1]])
        to_depth_pixels = np.diag([depth.shape[1] / rgb.shape[1], depth.shape[0] / rgb.shape[0], 1])
        table = find_table(depth, picture_matrix, to_depth_pixels @ picture_matrix, np.array(self.stream.get_confidence_frame()))
        return table | {'picture': jpeg_data_url(rgb), 'picture_size': [rgb.shape[1], rgb.shape[0]]}


PAGE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Live table scan</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body { margin: 0; padding: 24px; background: #14171a; color: #eef1f3; font: 17px/1.4 system-ui, sans-serif; text-align: center }
  #size { font-size: 44px; font-weight: 650; font-variant-numeric: tabular-nums; margin: 0 }
  #status { color: #a9b4bc; margin: 4px 0 16px; min-height: 1.4em }
  .controls { display: flex; gap: 10px; justify-content: center; align-items: center; margin-bottom: 14px; flex-wrap: wrap }
  button, select { font: inherit; padding: 8px 16px; border-radius: 8px; border: 1px solid #4a545c; background: #262d32; color: inherit }
  button:focus-visible, select:focus-visible { outline: 3px solid #6fb7ff }
  #objects { color: #a9b4bc; font-size: 15px; min-height: 1.4em; margin: 10px auto 0; max-width: 60ch }
  canvas { max-width: 100%; max-height: 74vh; border-radius: 8px; background: #22272b }
</style></head><body>
<p id="size" aria-live="polite">&ndash;</p><p id="status" role="status">Connecting&hellip;</p>
<div class="controls"><button id="fill">Fill the largest</button><label><select id="count" aria-label="How many surfaces"><option>1</option><option selected>2</option><option>3</option><option>4</option><option>5</option></select> surfaces</label><button id="clear">Clear</button></div>
<canvas id="view" width="360" height="480" aria-label="Camera picture with the table outline and placed objects"></canvas>
<p id="objects" role="status"></p>
<script>
const SOURCE = '__SOURCE__'
const view = document.getElementById('view'), draw = view.getContext('2d')
const say = text => document.getElementById('status').textContent = text
const recentSizes = []
const median = values => [...values].sort((a, b) => a - b)[values.length >> 1]

function outline(corners, colour, dash) {
  draw.beginPath(); corners.forEach(([x, y]) => draw.lineTo(x, y)); draw.closePath()
  draw.strokeStyle = colour; draw.setLineDash(dash); draw.lineWidth = Math.max(2, view.width / 160); draw.stroke()
}
function drawObjects(points) {
  for (const [x, y, radius, object] of points) {
    draw.fillStyle = `hsl(${object * 137 % 360} 70% ${48 + 10 * (object % 3)}%)`
    draw.beginPath(); draw.arc(x, y, Math.max(1, radius), 0, 7); draw.fill()
  }
}
document.getElementById('fill').onclick = () => fetch('/fill/' + document.getElementById('count').value, { method: 'POST' })
document.getElementById('clear').onclick = () => fetch('/clear', { method: 'POST' })
function show(table) {
  if (table.problem) { recentSizes.length = 0; document.getElementById('size').textContent = '–'; say(table.problem); return }
  drawObjects(table.object_points || [])
  document.getElementById('objects').textContent = table.message || ''
  document.getElementById('fill').disabled = table.filling
  outline(table.outline, '#4be07b', []); outline(table.rectangle, '#ffd34d', [10, 8])
  recentSizes.push(table.size_m); if (recentSizes.length > 10) recentSizes.shift()
  const [long, short] = [0, 1].map(i => median(recentSizes.map(size => size[i])))
  document.getElementById('size').textContent = `${long.toFixed(2)} × ${short.toFixed(2)} m`
  say(table.following === false ? 'Keep the whole table in view so the objects stay in place.' : `Table found (${table.milliseconds} ms). Green: edge. Yellow: best rectangle.`)
}
async function scanFrame(frame, width, height) {
  const half = width / 2, small = document.createElement('canvas')
  small.height = Math.min(height, 480); small.width = 2 * Math.round(half * small.height / height)
  const pen = small.getContext('2d', { willReadFrequently: true })
  pen.imageSmoothingEnabled = false  // blending two hues would invent a depth
  pen.drawImage(frame, 0, 0, small.width, small.height)
  const pixels = pen.getImageData(0, 0, small.width, small.height)
  const reply = await fetch('/wifi_frame', { method: 'POST', headers: { 'X-Width': small.width, 'X-Height': small.height }, body: pixels.data })
  const table = await reply.json()
  view.width = small.width / 2; view.height = small.height
  draw.drawImage(small, view.width, 0, view.width, view.height, 0, 0, view.width, view.height)
  show(table)
}
const pause = ms => new Promise(done => setTimeout(done, ms))
async function forever(step) {
  for (;;) {
    try { await step() } catch (error) { say('Lost the stream: ' + error.message); await pause(1000) }
    await pause(document.getElementById('fill').disabled ? 500 : 30)  // fewer frames while filling leaves the processor to the model
  }
}
function loadPicture(url) { return new Promise((done, fail) => { const picture = new Image(); picture.onload = () => done(picture); picture.onerror = () => fail(new Error('picture did not load')); picture.src = url }) }

async function startWifi() {
  const video = document.createElement('video'); video.muted = true; video.playsInline = true
  video.style.cssText = 'position:fixed;width:2px;height:2px;opacity:0.01'; document.body.append(video)  // Safari pauses a video that is not on the page
  const link = new RTCPeerConnection()
  link.ontrack = event => { video.srcObject = event.streams[0] || new MediaStream([event.track]); video.play() }
  link.onconnectionstatechange = () => { if (['failed', 'disconnected'].includes(link.connectionState)) say('Lost the phone. Press record in Record3D, then reload this page.') }
  link.onicecandidate = event => {
    if (event.candidate === null) fetch('/phone/answer', { method: 'POST', body: JSON.stringify({ type: 'answer', data: link.localDescription.sdp }) })
  }
  const reply = await fetch('/phone/getOffer'), offer = await reply.json()
  if (!reply.ok) { say(offer.problem); return }
  await link.setRemoteDescription(offer)
  await link.setLocalDescription(await link.createAnswer())
  say('Waiting for the first picture…')
  await forever(async () => { if (video.videoWidth) await scanFrame(video, video.videoWidth, video.videoHeight) })
}
if (SOURCE === 'wifi') startWifi().catch(error => say('Could not connect: ' + error.message))
if (SOURCE === 'test') forever(async () => { const frame = await loadPicture('/test_frame.png?' + Date.now()); await scanFrame(frame, frame.width, frame.height) })
if (SOURCE === 'usb') forever(async () => {
  const table = await (await fetch('/usb_frame')).json()
  if (table.picture) { const picture = await loadPicture(table.picture); [view.width, view.height] = table.picture_size; draw.drawImage(picture, 0, 0) }
  show(table)
})
</script></body></html>'''


class LiveScanHandler(BaseHTTPRequestHandler):
    def reply(self, body, content_type='application/json', status=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def ask_phone(self, path, body=None):
        request = urllib.request.Request(f'http://{self.server.phone_address}/{path}', body, {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                return self.reply(response.read())
        except urllib.error.HTTPError as error:
            problem = 'Another device is already watching the phone.' if error.code == 403 else f'The phone answered with error {error.code}.'
        except OSError:
            problem = f'Cannot reach {self.server.phone_address}. Same Wi-Fi? Is Record3D recording with Wi-Fi streaming on?'
        self.reply({'problem': problem}, status=502)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/':
            self.reply(PAGE.replace('__SOURCE__', self.server.source).encode(), 'text/html; charset=utf-8')
        elif path == '/phone/getOffer' and self.server.source == 'wifi':
            self.server.metadata = None
            self.ask_phone('getOffer')
        elif path == '/test_frame.png' and self.server.source == 'test':
            buffer = io.BytesIO()
            Image.fromarray(test_frame(time.monotonic())).save(buffer, 'PNG')
            self.reply(buffer.getvalue(), 'image/png')
        elif path == '/usb_frame' and self.server.source == 'usb':
            with live_scene.lock:
                table = self.server.usb_phone.scan()
            self.reply(table)
        else:
            self.reply({'problem': 'no such page'}, status=404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        if self.path == '/phone/answer' and self.server.source == 'wifi':
            return self.ask_phone('answer', body)
        if self.path == '/clear':
            live_scene.clear()
            return self.reply({})
        surface_count = re.fullmatch(r'/fill/([1-5])', self.path)
        if surface_count:
            live_scene.start_filling(int(surface_count[1]))
            return self.reply({})
        if self.path != '/wifi_frame':
            return self.reply({'problem': 'no such page'}, status=404)
        try:
            width, height = int(self.headers['X-Width']), int(self.headers['X-Height'])
            frame_rgb = np.frombuffer(body, np.uint8).reshape(height, width, 4)[..., :3]
        except (TypeError, ValueError):
            return self.reply({'problem': 'bad frame'}, status=400)
        if self.server.metadata is None:
            try:
                with urllib.request.urlopen(f'http://{self.server.phone_address}/metadata', timeout=8) as response:
                    self.server.metadata = json.load(response)
            except (OSError, ValueError):
                return self.reply({'problem': 'The phone did not send its camera details.'})
        with live_scene.lock:
            table = find_table_in_wifi_frame(frame_rgb, self.server.metadata)
        self.reply(table)

    def log_message(self, *arguments):
        pass


def check():
    """The made-up table must come back as 1.0 x 0.6 m through the same hue decoding the phone stream uses."""
    for seconds in (0, 1, 2, 3, 5):
        table = find_table_in_wifi_frame(test_frame(seconds), TEST_METADATA)
        assert 'size_m' in table and np.allclose(table['size_m'], [1.0, 0.6], atol=0.05), (seconds, table)
    assert 'problem' in find_table_in_wifi_frame(np.zeros((480, 720, 3), np.uint8), TEST_METADATA)
    row_by_row = {'K': [270, 0, 180, 0, 270, 240, 0, 0, 1], 'originalSize': [360, 480]}
    assert np.allclose(wifi_intrinsics(row_by_row, 240), wifi_intrinsics(TEST_METADATA, 240))


if __name__ == '__main__':
    if len(sys.argv) != 2 or not re.fullmatch(r'[A-Za-z0-9.:-]+', sys.argv[1]):
        raise SystemExit(__doc__)
    check()
    try:
        server = ThreadingHTTPServer(('127.0.0.1', PORT), LiveScanHandler)
    except OSError:
        raise SystemExit(f'Port {PORT} is busy. Is another live scan already running?')
    server.source = sys.argv[1] if sys.argv[1] in ('usb', 'test') else 'wifi'
    server.phone_address = sys.argv[1]
    server.metadata = TEST_METADATA if server.source == 'test' else None
    if server.source == 'usb':
        server.usb_phone = UsbPhone()
    print(f'Open http://localhost:{PORT} (Ctrl-C stops)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
