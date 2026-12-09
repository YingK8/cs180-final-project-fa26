"""Tests for table_camera.py, scene_pipeline.py and webcam_app.py, without network or the real mesh library.

    .venv/bin/python yoko_experiments/post_edits/test_webcam_app.py
"""

import io, json, sys, threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import webcam_app as W  # noqa: E402  (imports scene_pipeline first, as the app does)
import table_camera as C  # noqa: E402
from test_style_chat import StubClient  # noqa: E402

PHOTO_W, PHOTO_H, FOCAL = 1280, 720, 900.0
TABLE_W, TABLE_D = 1.2, 0.8


def look_at(eye, target=(0.0, 0.0, 0.0)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    return dict(focal=FOCAL, cx=PHOTO_W / 2, cy=PHOTO_H / 2, width=PHOTO_W, height=PHOTO_H, rotation=rotation, translation=-rotation @ eye)


def table_corners(camera):
    table = np.array([[-TABLE_W / 2, -TABLE_D / 2, 0], [TABLE_W / 2, -TABLE_D / 2, 0], [TABLE_W / 2, TABLE_D / 2, 0], [-TABLE_W / 2, TABLE_D / 2, 0]])
    return C.project(camera, table)


def synthetic_photo(camera):
    """A brown table top on a light floor, seen from `camera`, as JPEG bytes."""
    image = Image.new('RGB', (PHOTO_W, PHOTO_H), (215, 210, 200))
    ImageDraw.Draw(image).polygon([tuple(p) for p in table_corners(camera)], fill=(140, 95, 60))
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=92)
    return buffer.getvalue()


def test_camera_recovered_from_corners():
    for eye in ([0.3, -1.4, 0.9], [-0.5, -1.0, 1.5], [0.8, -1.2, 0.6]):
        truth = look_at(eye)
        for order in ([0, 1, 2, 3], [1, 0, 3, 2]):       # clicked going round either way
            solved = C.solve_camera(table_corners(truth)[order], (PHOTO_W, PHOTO_H), TABLE_W)
            assert solved['focal_estimated'] and abs(solved['focal'] - FOCAL) / FOCAL < 0.01, solved['focal']
            assert abs(solved['depth_m'] - TABLE_D) < 0.01 and solved['reprojection_px'] < 0.5
            assert abs(np.linalg.norm(C.gl_camera_pose(solved)[:3, 3]) - np.linalg.norm(eye)) < 0.02


def test_straight_down_photo_assumes_field_of_view():
    solved = C.solve_camera(table_corners(look_at([0.0, -0.01, 1.6])), (PHOTO_W, PHOTO_H), TABLE_W)
    assert not solved['focal_estimated'] and abs(solved['depth_m'] - TABLE_D) < 0.01
    typed = C.solve_camera(table_corners(look_at([0.3, -1.4, 0.9])), (PHOTO_W, PHOTO_H), TABLE_W, depth_m=0.75)
    assert typed['depth_m'] == 0.75 and not typed['depth_estimated']


def test_bad_corners_explained():
    corners = table_corners(look_at([0.3, -1.4, 0.9]))
    for bad, words in ((corners[:3], 'four'), (corners[[0, 2, 1, 3]], 'in order'), (corners + 5000, 'outside'),
                       (corners[0] + np.array([[0, 0], [2, 0], [2, 2], [0, 2]]), 'too small')):
        try:
            C.solve_camera(bad, (PHOTO_W, PHOTO_H), TABLE_W)
        except ValueError as error:
            assert words in str(error), (words, error)
        else:
            raise AssertionError(f'accepted corners that are {words}')


def test_overlay_lines_up_with_the_camera():
    """A box drawn into the photo lands where the camera model projects it."""
    camera = C.solve_camera(table_corners(look_at([0.3, -1.4, 0.9])), (PHOTO_W, PHOTO_H), TABLE_W)
    outline = [[-TABLE_W / 2, -TABLE_D / 2], [TABLE_W / 2, -TABLE_D / 2], [TABLE_W / 2, TABLE_D / 2], [-TABLE_W / 2, TABLE_D / 2]]
    box = [0.3, 0.15, 0.05, 0.1, 0.1, 0.1, 0, 0]
    scene = dict(outline_xy=outline, classes=['cup'], boxes=[box], supports=[-1])
    photo = Image.new('RGB', (PHOTO_W, PHOTO_H), (0, 0, 0))
    with_box = np.asarray(W.overlay_image(photo, camera, scene, W.S.object_meshes(scene, None), [None], {}, numbered=False)).astype(int)
    empty = np.asarray(W.overlay_image(photo, camera, dict(scene, classes=[], boxes=[]), [], [], {}, numbered=False)).astype(int)
    ys, xs = np.nonzero(np.abs(with_box - empty).sum(-1) > 30)
    centre = C.project(camera, np.array([box[:3]]))[0]
    assert len(xs) > 200 and xs.min() <= centre[0] <= xs.max() and ys.min() <= centre[1] <= ys.max(), (centre, xs.min(), xs.max(), ys.min(), ys.max())
    assert abs(xs.mean() - centre[0]) < 15 and abs(ys.mean() - centre[1]) < 15


def run_on_main_thread(jobs, requests):
    """Runs `requests` in a thread while this (main) thread does the app's OpenGL jobs, as webcam_app.main does."""
    outcome = {}

    def worker():
        try:
            outcome['value'] = requests()
        except BaseException as error:
            outcome['error'] = error
    thread = threading.Thread(target=worker)
    thread.start()
    jobs.run(until=lambda: not thread.is_alive())
    thread.join()
    if 'error' in outcome:
        raise outcome['error']
    return outcome['value']


def test_web_app_end_to_end():
    from starlette.testclient import TestClient
    camera = look_at([0.3, -1.4, 0.9])
    stub = StubClient([{'reply': 'Object 0 is pink now.', 'edits': [{'action': 'set_colour', 'objects': [0], 'colour': '#ff69b4', 'strength': 1.0}]}])
    jobs = W.MainThreadJobs()
    app = W.App(jobs, client=stub)
    app.generator = W.scene_pipeline.SceneGenerator()
    web = W.build_web_app(app)
    photo = synthetic_photo(camera)
    corners = json.dumps(table_corners(camera).tolist())

    def requests():
        with TestClient(web) as client:
            page = client.get('/')
            types = client.get('/api/table_types').json()
            bad = client.post('/api/scene', files={'photo': ('p.jpg', photo, 'image/jpeg')},
                              data={'corners': json.dumps(json.loads(corners)[:3]), 'width_cm': '120', 'depth_cm': '', 'table_type': 'dining_table', 'seed': '1'})
            made = client.post('/api/scene', files={'photo': ('p.jpg', photo, 'image/jpeg')},
                               data={'corners': corners, 'width_cm': '120', 'depth_cm': '', 'table_type': 'dining_table', 'seed': '1'})
            scene = made.json()
            pictures = {kind: client.get(url).content for kind, url in scene['images'].items()}
            chatted = client.post('/api/chat', json={'session': scene['session'], 'message': 'make the first one pink'}).json()
            after = client.get(chatted['images']['overlay']).content
            gone = client.post('/api/chat', json={'session': 'nope', 'message': 'hi'})
            return page, types, bad, made, scene, pictures, chatted, after, gone

    page, types, bad, made, scene, pictures, chatted, after, gone = run_on_main_thread(jobs, requests)
    assert page.status_code == 200 and 'Webcam tabletop' in page.text
    assert 'dining_table' in types['table_types'] and types['grey_boxes']
    assert bad.status_code == 400 and 'four' in bad.json()['error']
    assert made.status_code == 200, made.text
    assert scene['objects'] and abs(scene['depth_m'] - TABLE_D) < 0.03 and scene['depth_estimated'] and scene['focal_estimated']
    for kind, data in pictures.items():
        assert Image.open(io.BytesIO(data)).size == ((PHOTO_W, PHOTO_H) if kind != 'view' else (640, 480)), kind
    assert chatted['reply'] == 'Object 0 is pink now.' and chatted['objects'][0]['colour'] == '#ff69b4'
    assert after != pictures['overlay']
    sent = stub.requests[0]
    assert 'own photo of a real table' in sent['system']
    picture = Image.open(io.BytesIO(__import__('base64').b64decode(sent['messages'][0]['content'][0]['source']['data'])))
    assert picture.size == (PHOTO_W, PHOTO_H)               # Claude saw the photo, not the 3D view
    assert gone.status_code == 404


if __name__ == '__main__':
    tests = [(name, test) for name, test in sorted(globals().items()) if name.startswith('test_')]
    for name, test in tests:
        test()
        print('ok', name, flush=True)
    print(f'{len(tests)} tests passed')
