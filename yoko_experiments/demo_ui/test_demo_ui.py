"""Tests for the webcam demo, on Grant's made-up cluttered table: no webcam, no network, no 3D model library.

    uv run --project grant_experiments python yoko_experiments/demo_ui/test_demo_ui.py
"""
import base64
import io
import types
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import webcam_scan as W  # noqa: E402
import scene_edits as E  # noqa: E402
import chat as CH  # noqa: E402
import app as A  # noqa: E402
import detect_table as D  # noqa: E402
import edge_table as ET  # noqa: E402
import explain as X  # noqa: E402
import tag as Tg  # noqa: E402
from tablefill import fill, model, synthetic, theme  # noqa: E402
from tablefill.model import EULER_STEPS  # noqa: E402

TABLE = (1.2, 0.7)
_cache = {}


def made_up_photo():
    """Grant's made-up cluttered table from far enough back to see all four corners; the clicks and the drag boxes
    a user would make on it (from the true camera)."""
    if 'photo' not in _cache:
        frame, pose = synthetic.make_frame(eye=(0.2, -1.25, 0.85), rgb_size=(960, 720))
        to_camera = np.linalg.inv(pose)

        def pixels(points):
            points = np.asarray(points) @ to_camera[:3, :3].T + to_camera[:3, 3]
            return (points @ frame.K.T)[:, :2] / points[:, 2:]
        corners = pixels([[-TABLE[0] / 2, -TABLE[1] / 2, 0], [TABLE[0] / 2, -TABLE[1] / 2, 0], [TABLE[0] / 2, TABLE[1] / 2, 0], [-TABLE[0] / 2, TABLE[1] / 2, 0]])
        boxes = []
        for thing in synthetic.DEFAULT_CLUTTER:
            r = max(thing.size[:2]) / 2 + 0.01
            p = pixels([[thing.centre_xy[0] + dx, thing.centre_xy[1] + dy, z] for dx in (-r, r) for dy in (-r, r) for z in (0, thing.size[2])])
            boxes.append([*p.min(0), *p.max(0)])
        _cache['photo'] = frame, corners, boxes
    return _cache['photo']


def loaded():
    if 'model' not in _cache:
        _cache['model'] = model.load()
    return _cache['model']


def test_scan_from_photo_matches_the_real_camera():
    frame, corners, boxes = made_up_photo()
    fake, table, camera = W.scan_from_photo(frame.rgb, corners, TABLE[0], None, boxes)
    assert abs(camera['focal'] - frame.K[0, 0]) / frame.K[0, 0] < 0.01 and abs(camera['depth_m'] - TABLE[1]) < 0.01
    assert np.allclose(table.size, TABLE, atol=0.01)
    # the camera where synthetic.make_frame put it, in Grant's frame (x along the long side)
    assert np.allclose(table.to_table(np.zeros(3)), [0.2, -1.25, 0.85], atol=0.02), table.to_table(np.zeros(3))
    heights = sorted(round(o.height, 2) for o in table.real_objects)
    truth = sorted(t.size[2] for t in synthetic.DEFAULT_CLUTTER)
    assert len(heights) == 4 and all(abs(h - t) < 0.04 for h, t in zip(heights, truth)), (heights, truth)
    for thing in synthetic.DEFAULT_CLUTTER:                           # where each real thing stands is not free
        i, j = table.grid.cell_of(np.array(thing.centre_xy))
        assert table.occupied[i, j] and not table.free[i, j]
    assert 0.4 < table.free.sum() / table.inside.sum() < 0.9
    # depth: the table where the photo shows table, nearer (a wall) in front of each thing
    v, u = np.round(corners.mean(0) * [fake.depth.shape[1] / 960, fake.depth.shape[0] / 720]).astype(int)[::-1]
    assert 0.8 < fake.depth[v, u] < 2.0


def test_clicks_that_do_not_work_are_explained():
    frame, corners, _ = made_up_photo()
    for bad, words in ((corners[:3], 'four'), (corners[[0, 2, 1, 3]], 'in order'), (corners + 5000, 'outside')):
        try:
            W.scan_from_photo(frame.rgb, bad, 1.2)
        except ValueError as problem:
            assert words in str(problem)
        else:
            raise AssertionError(words)


def quad_mask(corners, size, legs=True, holes=True):
    """A table-top mask as a detector would give it: the quad, with legs below it and holes where things stand."""
    from PIL import ImageDraw
    picture = Image.new('L', size, 0)
    pen = ImageDraw.Draw(picture)
    pen.polygon([tuple(c) for c in corners], fill=255)
    if legs:
        for x in (corners[0][0] + 30, corners[1][0] - 30):
            pen.rectangle((x - 6, max(corners[0][1], corners[1][1]) - 5, x + 6, size[1]), fill=255)
    if holes:
        middle = np.mean(corners, 0)
        pen.ellipse((middle[0] - 40, middle[1] - 25, middle[0] + 40, middle[1] + 25), fill=0)
    return np.asarray(picture) > 0


def test_table_corners_from_a_mask():
    truth = np.array([[90.0, 400], [560, 430], [470, 170], [170, 160]])           # front left, front right, back right, back left
    found = D.corners_from_mask(quad_mask(truth, (640, 480)))
    assert np.abs(found - truth).max() < 6, found
    cut = np.array([[-60.0, 420], [700, 440], [520, 150], [130, 140]])              # the frame cuts off both front corners
    found = D.corners_from_mask(quad_mask(cut, (640, 480), holes=False))
    assert np.abs(found - cut).max() < 15, found
    assert found[0][0] < 0 and found[1][0] > 640                                     # placed outside the photo, where they are
    shuffled = D.in_table_order(truth[[2, 0, 3, 1]])
    assert np.allclose(shuffled, truth)
    assert D.corners_from_mask(np.zeros((480, 640), bool)) is None


def test_canny_finds_a_squares_outline():
    gray = np.zeros((120, 160))
    gray[30:90, 40:120] = 100.0
    edges, gx, gy = ET.canny(gray)
    ys, xs = np.nonzero(edges)
    assert len(xs) > 200
    on_outline = (np.abs(xs - 40) <= 2) | (np.abs(xs - 119) <= 2) | (np.abs(ys - 30) <= 2) | (np.abs(ys - 89) <= 2)
    assert on_outline.mean() > 0.95                                  # thin edges on the outline, nothing inside or out
    assert gx[60, 40] > 0 and gx[60, 119] < 0                        # Sobel: brighter to the right at the left side


def test_edges_find_the_table_and_the_things_on_it():
    frame, corners, boxes = made_up_photo()
    found = ET.find_table(frame.rgb)
    error = min(np.abs(np.roll(found['corners'][::s], k, 0) - corners).max() for k in range(4) for s in (1, -1))
    assert error < 6, (found['corners'], corners)
    for box in boxes:                                                  # every real thing's base is in a found box
        base = ((box[0] + box[2]) / 2, box[3] - 0.15 * (box[3] - box[1]))
        assert any(b[0] <= base[0] <= b[2] and b[1] <= base[1] <= b[3] for b in found['boxes']), (box, found['boxes'])
    marked = D.detect(frame.rgb)
    assert marked['problem'] is None and len(marked['corners']) == 4 and all(t['label'] == 'thing' for t in marked['things'])


def test_silhouettes_hug_the_real_things():
    """A thing's own outline, not its box, hides generated objects and marks the table as taken."""
    frame, corners, boxes = made_up_photo()
    colour = ET.table_colour(frame.rgb, corners, boxes)
    outlines = [ET.silhouette(frame.rgb, corners, box, colour) for box in boxes]
    for box, (mask, (x0, y0)) in zip(boxes, outlines):
        centre = (round((box[1] + box[3]) / 2) - y0, round((box[0] + box[2]) / 2) - x0)
        assert mask[centre], box                                          # the thing itself is inside
        assert mask.mean() < 0.9, (box, mask.mean())                      # but not the whole box
    _, by_box, _ = W.scan_from_photo(frame.rgb, corners, TABLE[0], None, boxes)
    fake, by_outline, _ = W.scan_from_photo(frame.rgb, corners, TABLE[0], None, boxes, outlines)
    for thing in synthetic.DEFAULT_CLUTTER:                           # still taken where each thing stands
        i, j = by_outline.grid.cell_of(np.array(thing.centre_xy))
        assert by_outline.occupied[i, j]
    assert by_outline.free.sum() >= by_box.free.sum()                 # and no more table lost than with boxes
    # a box corner the outline leaves out sees the table, not a wall in front of the thing
    scale = np.array([fake.depth.shape[1] / 960, fake.depth.shape[0] / 720])
    table_depth = fake.depth[tuple(np.round(corners.mean(0) * scale).astype(int)[::-1])]
    clear = 0
    for box, (mask, (x0, y0)) in zip(boxes, outlines):
        u, v = int(box[0]) + 1, int(box[3]) - 1                       # bottom left corner of the box
        if not mask[min(v - y0, mask.shape[0] - 1), min(max(u - x0, 0), mask.shape[1] - 1)]:
            d = fake.depth[tuple(np.round(np.array([u, v]) * scale).astype(int)[::-1])]
            clear += abs(d - table_depth) < 0.6
    assert clear >= 2, clear


def test_corners_outside_the_photo_are_allowed_up_to_a_limit():
    frame, corners, _ = made_up_photo()
    cut = corners.copy()
    cut[0, 0] = -200                                                                 # off the left edge
    try:
        W.C.check_corners(cut, (960, 720))
    except ValueError as problem:
        assert 'outside' in str(problem)
    else:
        raise AssertionError('clicks off the photo are refused by default')
    W.C.check_corners(cut, (960, 720), outside=W.MAX_OUTSIDE)
    try:
        W.C.check_corners(cut - [2000, 0], (960, 720), outside=W.MAX_OUTSIDE)
    except ValueError:
        pass
    else:
        raise AssertionError('corners far off the photo are refused')


def test_tinting_keeps_shading_and_makes_new_models():
    shades = np.array([[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]])
    pink = E.tinted(shades, E.colour_from_hex('#ff69b4'), 1.0)
    assert pink[1].sum() > pink[0].sum() and pink[1, 0] > pink[1, 1]
    library = E.StyledLibrary(E.BoxLibrary())
    plain = library.model('box:mug')
    styled_uid = E.styled_uid('box:mug', {'colour': '#ff69b4', 'strength': 1.0})
    tinted = library.model(styled_uid)
    assert tinted.uid == styled_uid and tinted is library.model(styled_uid)
    assert not np.allclose(tinted.parts[0].colours, plain.parts[0].colours)
    assert np.allclose(plain.parts[0].colours, library.model('box:mug').parts[0].colours)   # the original is left alone


def test_remove_takes_what_stood_on_it():
    result = fill.FillResult(np.zeros((4, 8), np.float32), [-1, 0, 1, -1], ['plate', 'bowl', 'spoon', 'cup'], np.zeros((0, 8)), None, [], ['a', 'b', 'c', 'd'])
    styles = [None, {'colour': '#ff0000', 'strength': 1}, None, None]
    kept, kept_styles, gone = E.remove(result, styles, [0])
    assert gone == [0, 1, 2] and kept.names == ['cup'] and kept.supports == [-1] and kept.models == ['d'] and kept_styles == [None]
    kept, kept_styles, gone = E.remove(result, styles, [2])
    assert kept.supports == [-1, 0, -1] and kept_styles[1]['colour'] == '#ff0000'


def test_add_more_keeps_what_is_there_and_does_not_overlap():
    frame, corners, boxes = made_up_photo()
    _, table, _ = W.scan_from_photo(frame.rgb, corners, TABLE[0], None, boxes)
    library = E.BoxLibrary()
    first = E.with_models(fill.fill(table, loaded(), theme.resolve('kitchen', loaded().class_names), seed=0, max_objects=4), library)
    joined, styles, added, _ = E.add_more(table, first, [None] * len(first.names), loaded(),
                                          theme.resolve('office', loaded().class_names), 3, 1, library)
    assert joined.names[:len(first.names)] == first.names and len(joined.names) == len(first.names) + added and added > 0
    assert np.allclose(joined.boxes[:len(first.names)], first.boxes) and len(styles) == len(joined.names)
    taken = E.taken_by(table, first)
    for box, support in zip(joined.boxes[len(first.names):], joined.supports[len(first.names):]):
        if support < 0:
            cells, _ = fill.footprint_cells(table.grid, box)
            assert not taken[cells[:, 0], cells[:, 1]].any()


TAG_SIDE = A.TAG_CM / 100


def tag_on_photo():
    """The board lying on the made-up table, turned, as the page would find it: each marker's id and the photo pixels
    of its corners, clockwise on the screen from its top left (the far side is the top), and the same corners on the
    table."""
    frame, corners, boxes = made_up_photo()
    _, table, _ = W.scan_from_photo(frame.rgb, corners, TABLE[0], TABLE[1], boxes)
    turn = np.array([[0.8, -0.6], [0.6, 0.8]]) @ np.diag([1, -1])          # the board's y runs toward the front
    markers = [{'id': k, 'corners': []} for k in range(Tg.COLS * Tg.ROWS)]
    on_board, _ = Tg.board_points([{'id': m['id'], 'corners': np.zeros((4, 2))} for m in markers], TAG_SIDE)
    on_table = np.array([0.1, -0.05]) + on_board @ turn.T
    pixels = W.project(table, frame.K, np.c_[on_table, np.zeros(len(on_table))])
    for k, m in enumerate(markers):
        m['corners'] = pixels[4 * k:4 * k + 4].tolist()
    return markers, on_table, table, frame.K


def test_the_tag_gives_the_scale_and_its_place_on_the_table():
    markers, on_table, table, K = tag_on_photo()
    _, corners, _ = made_up_photo()
    on_board, board_px = Tg.board_points(markers[:5], TAG_SIDE)            # some markers hidden
    width, depth = Tg.table_size(corners, on_board, board_px)
    assert abs(width - TABLE[0]) < 0.02 and abs(depth - TABLE[1]) < 0.02, (width, depth)
    M = Tg.tag_from_table(X.table_to_photo(table, K), on_board, board_px)
    in_tag = np.c_[on_table[:20], np.zeros(20), np.ones(20)] @ M.T
    assert np.allclose(in_tag[:, :2], on_board, atol=0.003) and np.allclose(in_tag[:, 2], 0, atol=1e-6)
    assert np.allclose(M[:3, :3] @ [0, 0, 1], [0, 0, -1], atol=1e-6)        # the table's up is the board's -z


def test_the_page_finds_the_camera_pose_from_the_tag():
    """The page's pose maths (index.html, between its "pose maths" lines), run with node: a tag seen from a known
    camera gives that camera back."""
    import shutil
    import subprocess
    if not shutil.which('node'):
        print('node is not installed: the pose maths in the page were not checked')
        return
    page = (Path(__file__).parent / 'index.html').read_text()
    maths = page.split('// ---- pose maths')[1].split('// ---- end pose maths')[0].split('\n', 1)[1]
    check = maths + """
const K = { f: 1100, cx: 650, cy: 350 }, side = 0.045, board = { cols: 4, rows: 3, pitch_m: 0.045 * 1.25 }, a = 0.7, b = -0.4
const R = [[Math.cos(b), 0, Math.sin(b)], [Math.sin(a) * Math.sin(b), Math.cos(a), -Math.sin(a) * Math.cos(b)], [-Math.cos(a) * Math.sin(b), Math.sin(a), Math.cos(a) * Math.cos(b)]]
const t = [0.06, -0.03, 0.9], see = ([x, y]) => {
  const p = [0, 1, 2].map(i => R[i][0] * x + R[i][1] * y + t[i]); return [K.f * p[0] / p[2] + K.cx, K.f * p[1] / p[2] + K.cy] }
const [onBoard] = boardPoints([1, 4, 6, 11].map(id => ({ id, corners: [[0, 0], [0, 0], [0, 0], [0, 0]] })), board, side)
const P = poseFromPoints(onBoard, onBoard.map(see), K), want = [...R[0], t[0], ...R[1], t[1], ...R[2], t[2], 0, 0, 0, 1]
const worst = Math.max(...P.map((v, i) => Math.abs(v - want[i])))
if (worst > 1e-6) { console.log(JSON.stringify(P)); process.exit(1) }
console.log('ok', worst)
"""
    run = subprocess.run(['node', '-e', check], capture_output=True, text=True)
    assert run.returncode == 0 and run.stdout.startswith('ok'), run.stdout + run.stderr


def test_the_traced_fill_decides_what_grants_fill_decides():
    frame, corners, boxes = made_up_photo()
    _, table, _ = W.scan_from_photo(frame.rgb, corners, TABLE[0], None, boxes)
    office = theme.resolve('office', loaded().class_names)
    grants = fill.fill(table, loaded(), office, seed=2, max_objects=4)
    seen = []
    traced, steps = X.traced_fill(table, loaded(), office, seed=2, max_objects=4, heat_samples=40, on_step=seen.append)
    assert traced.names == grants.names and np.allclose(traced.boxes, grants.boxes)    # the heatmap changes nothing
    assert seen == steps and [s['kind'] for s in steps].count('object') == len(grants.names)
    for step in steps:
        if step['kind'] != 'object':
            continue
        assert step['how'] and step['where']['how'] and len(step['where']['landings']) == 40
        flow = np.array(step['where']['flow'])                       # [frame][run] = x, y, z, turn: noise to landing
        assert flow.shape == (EULER_STEPS // X.FLOW_EVERY + 1, 40, 4)
        assert np.allclose(flow[-1, :, :2], step['where']['landings'], atol=2e-3)
        assert (np.abs(np.diff(flow[..., 3], axis=0)) <= np.pi / 2 + 1e-3).all()          # the turn never jumps
        assert len(step['where']['tries']) == fill.DRAWS and abs(sum(o['p'] for o in step['support_odds']) - 1) < 1e-3
        if step['odds']:
            assert sum(o['chosen'] for o in step['odds']) == 1 and all('model_p' in o for o in step['odds'])
        kept = step['where']['kept']
        assert kept is None or step['where']['tries'][kept][2]                 # a kept try was on free table
    page = X.for_page(steps[0], table, frame.K, frame.rgb, [], A.data_url)
    assert 'landings' not in page['where'] and page['images']['photo'].startswith('data:image/jpeg')


def test_claude_answers_are_read_safely():
    reply, actions = CH.parse_answer('Sure! {"reply": "Done.", "actions": [{"action": "set_colour", "objects": [1, 2], "colour": "#00ff00"},'
                                     ' {"action": "explode"}, {"action": "undo"}]} trailing')
    assert reply == 'Done.' and [a['action'] for a in actions] == ['set_colour', 'undo'] and actions[0]['objects'] == [1, 2]


def test_claude_code_brain_sends_the_conversation():
    asked = []

    def run(command, input, **options):
        asked.append((command, input, options))
        answer = {'reply': f'ok {len(asked)}', 'actions': [{'action': 'remove', 'objects': [0], 'theme': '', 'count': 0, 'colour': '', 'strength': 0}]}
        return SimpleNamespace(returncode=0, stdout=json.dumps({'result': json.dumps(answer)}), stderr='')
    brain = CH.ClaudeCodeBrain(claude='/bin/claude', run=run)
    assert brain.answer('remove the mug', '0: mug (left, near)') == ('ok 1', [{'action': 'remove', 'theme': '', 'count': 0, 'objects': [0], 'colour': '', 'strength': 0.0}])
    brain.answer('now the bowl', '0: bowl (middle, far)')
    command, second, options = asked[1]
    assert '--tools' in command and command[command.index('--tools') + 1] == '' and options['cwd'] != str(Path.cwd())
    assert 'remove the mug' in second and '0: bowl (middle, far)' in second and 'now the bowl' in second


class StubClient:
    """Stands in for anthropic.Anthropic(): answers each request with the next canned answer, and keeps the requests."""

    def __init__(self, answers):
        self.answers, self.requests = list(answers), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append({**request, 'messages': list(request['messages'])})
        return SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text=json.dumps(self.answers.pop(0)))])


def action(kind, **fields):
    return {'action': kind, 'theme': '', 'count': 0, 'objects': [], 'colour': '', 'strength': 0, **fields}


def test_web_app_end_to_end():
    frame, corners, boxes = made_up_photo()
    stub = StubClient([
        {'reply': 'Pink now.', 'actions': [action('set_colour', objects=[0], colour='#FF69B4', strength=1.0)]},
        {'reply': 'Removed.', 'actions': [action('remove', objects=[1])]},
        {'reply': 'Undone.', 'actions': [action('undo')]},
        {'reply': 'Office now.', 'actions': [action('fill', theme='office')]},
    ])
    app = A.App(client=stub, boxes=True)
    server = A.make_server(app, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{server.server_address[1]}'

    def post(path, body):
        request = urllib.request.Request(url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    try:
        page = urllib.request.urlopen(url + '/').read().decode()
        assert '<title>Fill this table</title>' in page and 'standalone' in urllib.request.urlopen(url + '/manifest.json').read().decode()
        buffer = io.BytesIO()
        Image.fromarray(frame.rgb).save(buffer, 'JPEG', quality=92)
        photo = 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()
        scene = dict(photo=photo, corners=corners.tolist(), things=boxes, theme='kitchen')                   # no width: 120 cm is assumed
        real_detect = D.detect
        D.detect = lambda rgb, **options: {'corners': corners.tolist(), 'things': [{'box': boxes[0], 'label': 'book', 'score': 0.9}], 'problem': None}
        try:
            status, marked = post('/api/detect', {'photo': photo})
        finally:
            D.detect = real_detect
        assert status == 200 and np.allclose(marked['corners'], corners, atol=0.2) and marked['things'][0]['label'] == 'book'
        x0, y0, x1, y1 = boxes[0]
        assert len(marked['things'][0]['hull']) >= 3 and all(x0 - 1 <= x <= x1 + 1 and y0 - 1 <= y <= y1 + 1 for x, y in marked['things'][0]['hull'])
        real_name = D.name_things
        D.name_things = lambda rgb, boxes: ['laptop'] + [None] * (len(boxes) - 1)
        try:
            status, named = post('/api/name', {'photo': photo, 'boxes': boxes})
        finally:
            D.name_things = real_name
        assert status == 200 and named['names'][0] == 'laptop' and len(named['names']) == len(boxes)
        status, bad = post('/api/scene', {**scene, 'corners': corners.tolist()[:3]})
        assert status == 400 and 'four' in bad['error']
        status, made = post('/api/scene', scene)
        assert status == 200, made
        assert made['objects'] and made['already_there'] == 4 and made['boxes_only'] and abs(made['table_m'][1] - 0.7) < 0.02
        assert made['models_placed'] is False and all(b['mesh'] is None for b in made['ar']['boxes'])   # boxes until OK
        status, placed = post('/api/models', {'session': made['session']})
        assert status == 200 and placed['models_placed'] is True, placed
        status, sided = post('/api/scene', {**scene, 'depth_cm': 70})                     # only a side typed: it sets the scale
        assert status == 200 and abs(sided['table_m'][0] - TABLE[0]) < 0.03, sided.get('table_m')
        pictures = {k: Image.open(io.BytesIO(base64.b64decode(v.split(',', 1)[1]))) for k, v in made['images'].items()}
        assert pictures['overlay'].size == (960, 720) and pictures['numbered'].size == (960, 720)
        assert np.abs(np.asarray(pictures['overlay'], int) - frame.rgb).mean() > 1      # objects were drawn in
        assert [s['kind'] for s in made['trace']['steps']].count('object') == len(made['objects'])

        status, started = post('/api/scene', {**scene, 'stream': True, 'explain': False})   # watched as it runs
        assert status == 200 and started['job']
        steps, state = [], {}
        for _ in range(600):
            with urllib.request.urlopen(f'{url}/api/job?id={started["job"]}&since={len(steps)}', timeout=30) as response:
                state = json.load(response)
            steps += state['steps']
            if state['done']:
                break
            threading.Event().wait(0.2)
        assert state['done'] and not state['error'] and state['theme']['text'] == 'kitchen'
        assert [s['kind'] for s in steps].count('object') == len(state['result']['objects']) and steps[-1]['kind'] == 'stop'
        assert all(s['images']['photo'].startswith('data:image/jpeg') for s in steps if s['kind'] == 'object')
        assert all(s['heat']['png'].startswith('data:image/png') and len(s['heat']['extent']) == 4 for s in steps if s['kind'] == 'object')
        assert any('boost' in row and 'model_p' in row for s in steps if s['kind'] == 'object' for row in s['odds'])

        markers, _, _, _ = tag_on_photo()
        status, tagged = post('/api/scene', {**scene, 'tag': markers})              # with a tag: real scale, live view
        assert status == 200 and tagged['scale_from'] == 'tag' and abs(tagged['table_m'][0] - TABLE[0]) < 0.03, tagged.get('table_m')
        assert len(tagged['ar']['boxes']) == len(tagged['objects']) and made['ar']['tag_from_table'] is None
        assert tagged['ar']['camera']['focal'] > 0 and np.asarray(tagged['ar']['tag_from_table']).shape == (4, 4)

        status, started = post('/api/scene', {**scene, 'stream': True})                     # stopped by the page
        assert post('/api/stop', {'job': started['job']})[0] == 200
        for _ in range(600):
            with urllib.request.urlopen(f'{url}/api/job?id={started["job"]}&since=0', timeout=30) as response:
                state = json.load(response)
            if state['done']:
                break
            threading.Event().wait(0.2)
        assert not state['error'] and state['steps'][-1]['how'] == 'you stopped it here'
        assert len(state['result']['objects']) == [s['kind'] for s in state['steps']].count('object')

        count = len(made['objects'])
        status, pink = post('/api/chat', {'session': made['session'], 'message': 'make the first one pink'})
        assert status == 200 and pink['reply'] == 'Pink now.' and pink['objects'][0]['colour'] == '#ff69b4'
        assert pink['images']['overlay'] != made['images']['overlay']
        sent = stub.requests[0]
        assert sent['messages'][0]['content'][0]['type'] == 'image' and '0: ' in sent['messages'][0]['content'][1]['text']
        status, removed = post('/api/chat', {'session': made['session'], 'message': 'remove 1'})
        assert len(removed['objects']) < count
        status, undone = post('/api/chat', {'session': made['session'], 'message': 'undo'})
        assert len(undone['objects']) == count and undone['objects'][0]['colour'] == '#ff69b4'
        status, office = post('/api/chat', {'session': made['session'], 'message': 'make it an office'})
        assert office['theme'] == 'office' and office['seed'] == made['seed'] + 1
        assert len(stub.requests[3]['messages']) == 7                  # the whole conversation goes along
        status, gone = post('/api/chat', {'session': 'nope', 'message': 'hi'})
        assert status == 404
    finally:
        server.shutdown()


if __name__ == '__main__':
    tests = [(name, test) for name, test in sorted(globals().items()) if name.startswith('test_')]
    for name, test in tests:
        test()
        print('ok', name, flush=True)
    print(f'{len(tests)} tests passed')


def test_a_round_table_from_four_rim_points_and_its_detection():
    frame, corners, _ = made_up_photo()
    _, table, _ = W.scan_from_photo(frame.rgb, corners, TABLE[0], TABLE[1])     # only to see the made-up table's plane
    r = 0.3
    rim = D.in_table_order(W.project(table, frame.K, np.array([[0, -r, 0], [r, 0, 0], [0, r, 0], [-r, 0, 0]])))
    _, round_table, camera = W.scan_from_photo(frame.rgb, rim, 2 * r, round_table=True)
    assert np.allclose(round_table.size, [2 * r, 2 * r]) and abs(camera['focal'] - frame.K[0, 0]) < 0.05 * frame.K[0, 0], camera['focal']
    assert np.allclose(np.hypot(*round_table.outline_xy.T), r)
    angle = np.linspace(0, 2 * np.pi, 72, endpoint=False)            # the page draws this circle through the rim points
    on_table = np.c_[r * np.cos(angle), r * np.sin(angle), np.zeros(72)]
    assert np.allclose(W.outline_px(rim, True), W.project(table, frame.K, on_table), atol=0.5)
    h, w = 300, 400                                                  # the detector: an ellipse is round, a box is not
    v, u = np.indices((h, w))
    ellipse = ((u - 200) / 150) ** 2 + ((v - 160) / 80) ** 2 <= 1
    box = (abs(u - 200) < 150) & (abs(v - 160) < 80)
    box_corners = np.array([[50, 240], [350, 240], [350, 80], [50, 80]], float)
    assert ET.round_rim(ellipse, box_corners) is not None and ET.round_rim(box, box_corners) is None


def test_tims_matching_gives_each_box_a_real_size_model():
    """The "Tim's" switch: his choose_real picks a model per box, fitted at the library's real size (the files are not
    in metres). Needs the 3D models and MuJoCo (uv run --with mujoco)."""
    import importlib.util
    app = A.App()
    if not app.models_found or importlib.util.find_spec('mujoco') is None:
        pytest.skip('needs the 3D models and MuJoCo')
    frame, corners, boxes = made_up_photo()
    _, table, _ = W.scan_from_photo(frame.rgb, corners, 1.6, None, boxes)
    result, _ = X.traced_fill(table, app.loaded, theme.resolve('cafe', app.loaded.class_names), seed=0,
                              library=app.fill_library(), heat_samples=0, max_objects=8)
    matches = app.match_scene(result, seed=0)
    assert len(matches) == len(result.boxes) and all(m.asset_id for m in matches)
    for m, box in zip(matches, result.boxes):
        fit = np.asarray(app.mesh_info(m.asset_id, box, m)['fit'])
        model = app.library.base.model(m.asset_id)
        height = (fit[:3, :3] @ (np.asarray(model.high) - np.asarray(model.low)))[2]   # the model's height after the fit
        assert np.isclose(abs(height), m.ext[2] * m.scale, rtol=0.02)


def test_the_models_start_in_place_then_settle_with_physics():
    """After the OK, gravity comes on in MuJoCo (App.settle) with every model at rest in its place (the page lowers it
    there first): each starts exactly at its box and ends still, on the table or on something, near its box.
    Needs the 3D models and MuJoCo."""
    import importlib.util
    from types import SimpleNamespace
    app = A.App()
    if not app.models_found or importlib.util.find_spec('mujoco') is None:
        pytest.skip('needs the 3D models and MuJoCo')
    frame, corners, boxes = made_up_photo()
    _, table, _ = W.scan_from_photo(frame.rgb, corners, 1.6, None, boxes)
    result, _ = X.traced_fill(table, app.loaded, theme.resolve('cafe', app.loaded.class_names), seed=0,
                              library=app.fill_library(), heat_samples=0, max_objects=8)
    session = SimpleNamespace(result=result, matches=[], seed=0)
    paths = app.settle(session)
    assert len(paths) == len(result.boxes) and all(p is not None for p in paths)
    for path, box in zip(paths, result.boxes):
        path = np.asarray(path)
        assert np.allclose(path[0, :3], [box[0], box[1], box[2] - box[5] / 2], atol=1e-4)   # it starts in its place, not above it
        assert len(path) == 1 or np.abs(path[-1] - path[-2]).max() < 1e-3              # and ends still
        assert path[-1, 2] > -0.005 and np.linalg.norm(path[-1, :2] - box[:2]) < 0.05    # on top, near its place


def test_a_recording_is_served_whole_or_in_the_part_asked_for(tmp_path, monkeypatch):
    monkeypatch.setattr(A, 'RECORDINGS_FOLDER', tmp_path)
    (tmp_path / 'fill.mp4').write_bytes(bytes(range(10)))
    (tmp_path / 'notes.txt').write_bytes(b'not a video')

    def get(name, asked=None):
        sent = types.SimpleNamespace(status=None, heads={}, headers={'Range': asked} if asked else {}, wfile=io.BytesIO())
        sent.send_response = lambda status: setattr(sent, 'status', status)
        sent.send_header = sent.heads.__setitem__
        sent.end_headers = lambda: None
        sent.recording_names = lambda: A.Handler.recording_names(sent)
        sent.reply = lambda body, status=200: setattr(sent, 'status', status)
        A.Handler.reply_recording(sent, name)
        return sent.status, sent.wfile.getvalue(), sent.heads.get('Content-Range')

    assert A.Handler.recording_names(None) == ['fill.mp4']
    assert get('fill.mp4') == (200, bytes(range(10)), None)
    assert get('fill.mp4', 'bytes=2-4') == (206, bytes([2, 3, 4]), 'bytes 2-4/10')
    assert get('fill.mp4', 'bytes=7-') == (206, bytes([7, 8, 9]), 'bytes 7-9/10')
    assert get('fill.mp4', 'bytes=-3') == (206, bytes([7, 8, 9]), 'bytes 7-9/10')
    assert get('fill.mp4', 'bytes=20-')[0] == 416
    assert get('notes.txt')[0] == 404 and get('../app.py')[0] == 404
