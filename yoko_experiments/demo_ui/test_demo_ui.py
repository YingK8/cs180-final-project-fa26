"""Tests for the webcam demo, on Grant's made-up cluttered table: no webcam, no network, no 3D model library.

    uv run --project grant_experiments python yoko_experiments/demo_ui/test_demo_ui.py
"""
import base64
import io
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import webcam_scan as W  # noqa: E402
import scene_edits as E  # noqa: E402
import chat as CH  # noqa: E402
import app as A  # noqa: E402
import detect_table as D  # noqa: E402
import edge_table as ET  # noqa: E402
import placement as P  # noqa: E402
from tablefill import fill, model, synthetic, theme  # noqa: E402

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


def test_sizes_copies_and_scale_follow_real_desks():
    uids, sizes = P.capped_sizes('mug', ['small', 'huge'], np.array([[0.11, 0.08, 0.10], [0.30, 0.25, 0.36]]))
    assert uids == ['small'] and len(sizes) == 1                      # a 36 cm mug is not used
    uids, _ = P.capped_sizes('lamp', ['a', 'b'], np.array([[0.4, 0.4, 0.8], [0.5, 0.5, 0.9]]))
    assert uids == ['a']                                              # none is real-sized: the closest one
    assert P.too_many('mouse', {'mouse': 1}) and not P.too_many('mug', {'cup': 1}) and P.too_many('mug', {'cup': 1, 'mug': 1})
    frame, corners, boxes = made_up_photo()
    _, table, _ = W.scan_from_photo(frame.rgb, corners, TABLE[0], None, boxes[:1], labels=['laptop'])
    measured = table.real_objects[0].front_width

    def check(typed):
        _, scaled, _ = W.scan_from_photo(frame.rgb, corners, typed, None, boxes[:1], labels=['laptop'])
        return P.scale_check(scaled, typed)
    assert check(TABLE[0] * 0.33 / measured) is None                  # the laptop comes out a usual width: no note
    note = check(TABLE[0] * 0.6 / measured)                            # typed too wide: the laptop comes out 60 cm
    assert note and 'laptop measures 60 cm' in note and f'about {TABLE[0] * 0.33 / measured * 100:.0f} cm' in note, note


def test_lamp_keyboard_and_mouse_go_where_people_put_them():
    frame, corners, _ = made_up_photo()
    _, table, _ = W.scan_from_photo(frame.rgb, corners, TABLE[0], None, ())    # an empty table: every corner is free
    laptop = P.Thing('laptop', np.array([[-0.15, 0.0], [0.15, 0.0], [0.15, 0.22], [-0.15, 0.22]]))
    mouse = P.Thing('mouse', np.array([[0.5, -0.2], [0.55, -0.2], [0.55, -0.1], [0.5, -0.1]]))
    wanted = theme.Theme('test', required=['lamp', 'keyboard', 'mouse'])
    desk = P.Desk(table, [laptop])
    assert np.allclose(desk.away, [0, 1])                             # the camera is on the -y side
    back = desk.corners[np.argsort(desk.corners @ desk.away)[-2:]]
    for seed in range(3):
        result = P.fill(table, loaded(), wanted, seed=seed, max_objects=3, known=[laptop, mouse])
        assert 'mouse' not in result.names and any('mouse was asked for but is there already' in n for n in result.notes)
        for name, box in zip(result.names, result.boxes):
            if name == 'lamp':
                assert np.linalg.norm(back - box[:2], axis=1).min() < 0.45, box
            if name == 'keyboard':
                assert box[1] < laptop.points[:, 1].mean(), box        # not behind the laptop


def test_a_slipped_depth_is_replaced_by_the_photos():
    frame, corners, _ = made_up_photo()
    size = (frame.rgb.shape[1], frame.rgb.shape[0])
    assert W.checked_depth(corners, size, TABLE[0], None) == (None, None)
    assert W.checked_depth(corners, size, TABLE[0], TABLE[1] * 1.2) == (TABLE[1] * 1.2, None)    # close enough: kept
    depth, note = W.checked_depth(corners, size, TABLE[0], 0.15)                                # the box's minimum
    assert depth is None and 'does not match the photo' in note, note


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
        assert 'Fill my table, from a webcam' in page and '"kitchen"' in page
        buffer = io.BytesIO()
        Image.fromarray(frame.rgb).save(buffer, 'JPEG', quality=92)
        photo = 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode()
        scene = dict(photo=photo, corners=corners.tolist(), things=boxes, width_cm='120', depth_cm='', theme='kitchen', seed='0')
        real_detect = D.detect
        D.detect = lambda rgb, **options: {'corners': corners.tolist(), 'things': [{'box': boxes[0], 'label': 'book', 'score': 0.9}], 'problem': None}
        try:
            status, marked = post('/api/detect', {'photo': photo})
        finally:
            D.detect = real_detect
        assert status == 200 and np.allclose(marked['corners'], corners, atol=0.2) and marked['things'][0]['label'] == 'book'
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
        pictures = {k: Image.open(io.BytesIO(base64.b64decode(v.split(',', 1)[1]))) for k, v in made['images'].items()}
        assert pictures['overlay'].size == (960, 720) and pictures['numbered'].size == (960, 720)
        assert np.abs(np.asarray(pictures['overlay'], int) - frame.rgb).mean() > 1      # objects were drawn in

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
