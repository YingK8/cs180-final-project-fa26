"""Webcam tabletop: photograph a real table, mark its corners, fill it with generated objects, restyle them by chat.

    .venv/bin/python yoko_experiments/post_edits/webcam_app.py [--port 8190] [--library <folder with meshes.zip, library.json>]

then open http://127.0.0.1:8190. The page takes a webcam photo (or an uploaded one); you click the table top's four
corners and type its width. table_camera.py recovers the camera and the table's depth from the corners,
scene_pipeline.py fills a table of that size (Kevin's phase 1, Tim's phase 2), and the objects are drawn into the
photo from the recovered camera. The chat box restyles them with Claude (style_chat.py), seeing the photo.

macOS lets only the main thread use OpenGL, so the web server runs in a background thread and hands every job
(generating, drawing, chatting) to the main thread through MainThreadJobs.
"""

import argparse, asyncio, concurrent.futures, io, json, queue, random, secrets, sys, threading, time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyrender
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scene_pipeline  # noqa: E402  (first: it picks MuJoCo's GL backend before anything imports mujoco)
import style_chat as S  # noqa: E402
import table_camera as C  # noqa: E402

STATIC = HERE / 'webcam_static'
RESULTS = HERE / 'results' / 'webcam'
MAX_SESSIONS = 8
MAX_PHOTO_SIDE = 1600          # bigger photos are shrunk (corners are scaled with them)
MAX_UPLOAD_BYTES = 25 * 2 ** 20

PHOTO_PROMPT = S.SYSTEM_PROMPT + """

The picture is the user's own photo of a real table, with the generated objects drawn onto it from the camera's point of view. "Left" and "right" mean as seen in that photo. Anything else in the photo is real and cannot be changed."""


def overlay_image(photo, camera, scene, meshes, styles, cache, numbered):
    """The photo with the scene's objects drawn on the table from the photo's camera, and the table's outline."""
    view = pyrender.Scene(ambient_light=[0.5] * 3, bg_color=[0.0, 0.0, 0.0, 0.0])
    poses = S.add_objects(view, scene, meshes, styles, cache)
    pose = C.gl_camera_pose(camera)
    view.add(pyrender.IntrinsicsCamera(fx=camera['focal'], fy=camera['focal'], cx=camera['cx'], cy=camera['cy'], znear=0.02, zfar=50),
             pose=pose)
    view.add(pyrender.DirectionalLight(intensity=3.0), pose=pose)
    rgba = S.render_view(view, camera['width'], camera['height'], flags=pyrender.RenderFlags.RGBA)[0]
    image = photo.convert('RGBA')
    outline = ImageDraw.Draw(image)
    corners = C.project(camera, np.column_stack([np.array(scene['outline_xy']), np.zeros(len(scene['outline_xy']))]))
    outline.line([tuple(p) for p in corners] + [tuple(corners[0])], fill=(255, 255, 255, 220), width=2)
    image = Image.alpha_composite(image, Image.fromarray(rgba, 'RGBA')).convert('RGB')
    if numbered:
        tops = np.array([pose[:3, 3] + [0, 0, box[5] / 2] for pose, box in zip(poses, scene['boxes'])]) if poses else np.zeros((0, 3))
        pixels = C.project(camera, tops) if len(tops) else []
        S.draw_numbers(image, [None if np.isnan(p).any() else tuple(p) for p in pixels], size=max(13, camera['width'] // 80))
    return image


class PhotoChat(S.StyleChat):
    """style_chat's conversation, but Claude sees the user's photo with the objects drawn on it."""
    system_prompt = PHOTO_PROMPT

    def __init__(self, scene, meshes, out_dir, photo, camera, client=None):
        self.photo, self.camera = photo, camera
        super().__init__(scene, meshes, out_dir, client=client)

    def draw(self):
        return overlay_image(self.photo, self.camera, self.scene, self.meshes, self.styles, self.mesh_cache, numbered=True)


class MainThreadJobs:
    """Functions run one at a time on the thread that calls run(): on macOS the only one that may use OpenGL."""

    def __init__(self):
        self.jobs = queue.Queue()
        self.stopped = threading.Event()

    def submit(self, fn, *args):
        future = concurrent.futures.Future()
        self.jobs.put((future, fn, args))
        return future

    def run(self, until=lambda: False):
        while not self.stopped.is_set() and not until():
            try:
                future, fn, args = self.jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(fn(*args))
                except BaseException as error:  # handed to the request that asked for it
                    future.set_exception(error)


class Session:
    def __init__(self, photo, camera, scene, chat, view_cache):
        self.photo, self.camera, self.scene, self.chat, self.view_cache = photo, camera, scene, chat, view_cache
        self.images = {}

    def redraw(self):
        """PNG bytes of the clean photo overlay, the numbered one Claude sees, and the numbered 3D view."""
        styles = self.chat.styles
        self.images['overlay'] = png(overlay_image(self.photo, self.camera, self.scene, self.chat.meshes, styles, self.chat.mesh_cache, numbered=False))
        self.images['numbered'] = png(self.chat.image)
        self.images['view'] = png(S.render_still(self.scene, self.chat.meshes, styles, cache=self.view_cache))

    def objects(self):
        return [dict(number=k, cls=c, colour=None if s is None else S.hex_from_colour(s['colour']),
                     fell=bool(p[2, 3] < S.OFF_TABLE_Z))
                for k, (c, s, p) in enumerate(zip(self.scene['classes'], self.chat.styles, S.final_poses(self.scene)))]


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


def read_photo(data):
    """The uploaded photo, upright (EXIF), RGB, at most MAX_PHOTO_SIDE; and the factor it was shrunk by."""
    photo = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    factor = min(1.0, MAX_PHOTO_SIDE / max(photo.size))
    if factor < 1:
        photo = photo.resize((round(photo.width * factor), round(photo.height * factor)), Image.LANCZOS)
    return photo, factor


class App:
    """The state behind the web page: the generator, the sessions and the Claude client."""

    def __init__(self, jobs, library=None, client=None):
        self.jobs, self.library, self.client = jobs, library, client
        self.generator = None
        self.sessions = OrderedDict()

    def table_types(self):
        return self.generator.table_types

    def make_scene(self, photo_bytes, corners, width_m, depth_m, table_type, seed):
        """Runs on the main thread: camera, scene, chat session and pictures."""
        photo, factor = read_photo(photo_bytes)
        camera = C.solve_camera(np.asarray(corners, float) * factor, photo.size, width_m, depth_m)
        scene = self.generator.generate(camera['width_m'], camera['depth_m'], table_type, seed)
        if not scene['classes']:
            raise ValueError('no object fitted on a table this size; try a bigger table or another arrangement')
        meshes = S.object_meshes(scene, self.library)
        session_id = secrets.token_urlsafe(8)
        chat = PhotoChat(scene, meshes, RESULTS / session_id, photo, camera, client=self.client or S.anthropic.Anthropic())
        session = Session(photo, camera, scene, chat, view_cache={})
        session.redraw()
        self.sessions[session_id] = session
        while len(self.sessions) > MAX_SESSIONS:
            self.sessions.popitem(last=False)
        return session_id, self.describe(session_id)

    def chat_turn(self, session_id, message):
        """Runs on the main thread: one chat request, then the pictures again."""
        session = self.session(session_id)
        try:
            reply = session.chat.turn(message)
        except TypeError as error:  # how the SDK reports missing credentials
            if 'authentication' not in str(error):
                raise
            reply = 'No Claude credentials on this machine: run `ant auth login` or set ANTHROPIC_API_KEY, then restart the app.'
        except S.anthropic.APIError as error:
            reply = f'(no edits: the Claude API failed: {error})'
        session.redraw()
        return dict(self.describe(session_id), reply=reply)

    def session(self, session_id):
        if session_id not in self.sessions:
            raise KeyError('this scene has expired; generate it again')
        return self.sessions[session_id]

    def describe(self, session_id):
        session = self.session(session_id)
        scene, camera = session.scene, session.camera
        stamp = int(time.time() * 1000)
        return dict(session=session_id, seed=scene['seed'], table_type=scene['table_type'], objects=session.objects(),
                    width_m=camera['width_m'], depth_m=round(camera['depth_m'], 3), depth_estimated=camera['depth_estimated'],
                    focal_px=round(camera['focal'], 1), focal_estimated=camera['focal_estimated'],
                    phase1_seconds=round(scene['phase1_seconds'], 1), phase2_seconds=round(scene['phase2_seconds'], 1),
                    fell_off_table=scene.get('fell_off_table', 0), grey_boxes=self.library is None,
                    images={kind: f'/api/session/{session_id}/{kind}.png?t={stamp}' for kind in ('overlay', 'numbered', 'view')})


def build_web_app(app):
    from starlette.applications import Starlette
    from starlette.responses import FileResponse, JSONResponse, Response
    from starlette.routing import Mount, Route
    from starlette.staticfiles import StaticFiles

    async def on_main_thread(fn, *args):
        return await asyncio.wrap_future(app.jobs.submit(fn, *args))

    def failure(error, status=400):
        return JSONResponse({'error': str(error).strip("'")}, status_code=status)

    async def index(request):
        return FileResponse(STATIC / 'index.html')

    async def table_types(request):
        return JSONResponse({'table_types': app.table_types(), 'grey_boxes': app.library is None})

    async def make_scene(request):
        form = await request.form(max_part_size=MAX_UPLOAD_BYTES)
        try:
            photo = await form['photo'].read()
            corners = json.loads(form['corners'])
            width_m = float(form['width_cm']) / 100
            depth_m = float(form['depth_cm']) / 100 if form.get('depth_cm', '').strip() else None
            table_type = form.get('table_type', 'dining_table')
            seed = int(form['seed']) if form.get('seed', '').strip() else random.randrange(10000)
        except (KeyError, ValueError, TypeError) as error:
            return failure(f'incomplete form: {error}')
        try:
            session_id, description = await on_main_thread(app.make_scene, photo, corners, width_m, depth_m, table_type, seed)
        except (ValueError, OSError) as error:   # bad corners or sizes, unreadable photo
            return failure(error)
        return JSONResponse(description)

    async def chat(request):
        body = await request.json()
        message = str(body.get('message', '')).strip()[:500]
        if not message:
            return failure('type a request')
        try:
            return JSONResponse(await on_main_thread(app.chat_turn, body.get('session', ''), message))
        except KeyError as error:
            return failure(error, 404)

    async def image(request):
        try:
            data = app.session(request.path_params['session']).images[request.path_params['kind']]
        except KeyError:
            return Response(status_code=404)
        return Response(data, media_type='image/png', headers={'Cache-Control': 'no-store'})

    return Starlette(routes=[
        Route('/', index), Route('/api/table_types', table_types), Route('/api/scene', make_scene, methods=['POST']),
        Route('/api/chat', chat, methods=['POST']), Route('/api/session/{session}/{kind}.png', image),
        Mount('/static', StaticFiles(directory=STATIC)),
    ])


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--host', default='127.0.0.1', help='keep 127.0.0.1: the browser allows the webcam only on localhost or https')
    parser.add_argument('--port', type=int, default=8190)
    parser.add_argument('--library', help='folder with meshes.zip and library.json (else every object is a grey box)')
    args = parser.parse_args()

    jobs = MainThreadJobs()
    app = App(jobs, library=args.library)
    app.generator = scene_pipeline.SceneGenerator()
    server = uvicorn.Server(uvicorn.Config(build_web_app(app), host=args.host, port=args.port, log_level='warning'))
    threading.Thread(target=server.run, daemon=True).start()
    print(f'open http://{args.host}:{args.port}  (Ctrl-C to stop)'
          + ('' if args.library else '\nno --library: objects are drawn as grey boxes'), flush=True)
    try:
        jobs.run(until=lambda: server.should_exit)
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True


if __name__ == '__main__':
    main()
