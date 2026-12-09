"""Tests for style_chat.py and render_scenes.restyle, without network or the real mesh library.

    python yoko_experiments/post_edits/test_style_chat.py
"""

import json, subprocess, sys, tempfile, types, zipfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import style_chat as S  # noqa: E402

R = S.R
ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / 'final_deliverables/baselines/scenes/all_data_two_phase/p16.json'


def textured_cup():
    """A cylinder with a white-and-blue striped PBR texture, like a MesaTask GLB."""
    mesh = trimesh.creation.cylinder(radius=0.04, height=0.09)
    stripes = np.full((32, 32, 3), 250, np.uint8)
    stripes[::4] = [40, 60, 200]
    uv = np.column_stack([np.arctan2(mesh.vertices[:, 1], mesh.vertices[:, 0]) / (2 * np.pi) + 0.5,
                          mesh.vertices[:, 2] / 0.09 + 0.5])
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(stripes))
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return mesh


def make_library(folder):
    folder = Path(folder)
    with zipfile.ZipFile(folder / 'meshes.zip', 'w') as meshes:
        meshes.writestr('cup_a.glb', trimesh.Scene(textured_cup()).export(file_type='glb'))
    (folder / 'library.json').write_text(json.dumps({'cup': [{'uid': 'cup_a', 'size': [0.08, 0.08, 0.09]}]}))
    return folder


class StubClient:
    """Answers each turn with the next queued answer, and records the requests."""

    def __init__(self, answers):
        self.answers, self.requests = list(answers), []
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append({**request, 'messages': list(request['messages'])})  # as sent, before the reply is appended
        text = json.dumps(self.answers.pop(0))
        return types.SimpleNamespace(stop_reason='end_turn', content=[types.SimpleNamespace(type='thinking', thinking=''),
                                                                        types.SimpleNamespace(type='text', text=text)])


def test_tinted_keeps_shading():
    white, grey = R.tinted([[250, 250, 250]], [255, 0, 0], 1.0)[0], R.tinted([[250, 250, 250], [100, 100, 100]], [255, 0, 0], 1.0)[1]
    assert tuple(white) == (255, 0, 0)
    assert grey[0] < 255 and grey[1] == 0, grey  # darker pixels stay darker
    assert tuple(R.tinted([[10, 20, 30]], [255, 0, 0], 0.0)[0]) == (10, 20, 30)


def test_restyle_leaves_shared_meshes_alone():
    with tempfile.TemporaryDirectory() as folder:
        R.INPUT_DIR = make_library(folder)
        load = R.model_meshes_loader()
        shared = load('cup_a')
        before = np.asarray(shared[0].visual.material.baseColorTexture).copy()
        pink = R.restyle(R.placed_meshes(shared, [0, 0, 0, 0.08, 0.08, 0.09, 0, 0]), {'colour': [255, 120, 190], 'strength': 1.0})
        after = np.asarray(pink[0].visual.material.baseColorTexture)
        assert np.array_equal(np.asarray(load('cup_a')[0].visual.material.baseColorTexture), before)
        assert after[1, 0, 1] < after[1, 0, 0] and after[0, 0, 2] < before[0, 0, 2]  # pink now, stripes still darker
        assert after[0].mean() < after[1].mean()


def test_restyle_face_colours():
    box = R.restyle(R.grey_box([0, 0, 0, 0.1, 0.1, 0.1, 0, 0]), {'colour': [0, 200, 0], 'strength': 1.0})[0]
    assert tuple(box.visual.face_colors[0]) == (0, 200, 0, 255)
    assert tuple(R.grey_box([0, 0, 0, 0.1, 0.1, 0.1, 0, 0])[0].visual.face_colors[0]) == tuple(R.MISSING_COLOUR)


def test_load_scene_formats():
    scene = S.load_scene(SCENE)
    assert scene['name'] == 'all_data_two_phase__p16' and len(scene['poses']) == len(scene['classes'])
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'scenes_to_render.json'
        path.write_text(json.dumps([{**scene, 'name': 'a'}, {**scene, 'name': 'b'}]))
        assert S.load_scene(path, 1)['name'] == 'b'


def test_chat_edits_undo_and_save():
    scene = S.load_scene(SCENE)
    cups = [k for k, c in enumerate(scene['classes']) if c == 'cup']
    client = StubClient([
        {'reply': 'The cups are pink now.', 'edits': [{'action': 'set_colour', 'objects': cups, 'colour': '#ff8fc7', 'strength': 0.85}]},
        {'reply': 'Bowl 1 is blue too.', 'edits': [{'action': 'set_colour', 'objects': [1, 99], 'colour': '#3355ff', 'strength': 0}]},
        {'reply': 'Undone.', 'edits': [{'action': 'undo', 'objects': [], 'colour': '', 'strength': 0}]},
        {'reply': 'Not a colour.', 'edits': [{'action': 'set_colour', 'objects': [0], 'colour': 'pinkish', 'strength': 1}]},
        {'reply': 'All original.', 'edits': [{'action': 'reset', 'objects': list(range(len(cups) + 50)), 'colour': '', 'strength': 0}]},
    ])
    with tempfile.TemporaryDirectory() as folder:
        chat = S.StyleChat(scene, S.object_meshes(scene, None), folder, client=client)
        plain = np.asarray(chat.image).copy()
        assert chat.turn('make the cups pink') == 'The cups are pink now.'
        assert [chat.styles[k]['colour'] for k in cups] == [[255, 143, 199]] * len(cups)
        assert not np.array_equal(np.asarray(chat.image), plain)
        assert 'no objects numbered [99]' in chat.turn('and the first bowl blue')
        assert chat.styles[1] == {'colour': [51, 85, 255], 'strength': S.DEFAULT_STRENGTH}
        chat.turn('undo')
        assert chat.styles[1] is None and chat.styles[cups[0]] is not None
        assert 'not a hex colour' in chat.turn('pinkish please') and chat.styles[0] is None
        chat.turn('reset everything')
        assert chat.styles == [None] * len(scene['classes'])
        last = client.requests[-1]
        assert [m['role'] for m in last['messages']] == ['user', 'assistant'] * 4 + ['user']
        assert last['messages'][-1]['content'][0]['type'] == 'image' and 'Request: reset everything' in last['messages'][-1]['content'][1]['text']
        assert last['model'] == 'claude-opus-5-5' and last['fallbacks'] == 'default'
        assert sorted(Path(folder).glob('turn_*.png'))[-1].name == 'turn_05.png'
        saved = json.loads(chat.save().read_text())[0]
        assert saved['name'] == 'all_data_two_phase__p16_styled' and saved['styles'] == chat.styles and 'poses' in saved


def test_render_main_applies_styles():
    """render_scenes.py, run as Kevin runs it, draws a scene's styles: the cup comes out magenta.
    One scene per run: on macOS pyglet cannot make the second renderer a second scene would need."""
    scene = S.load_scene(SCENE)
    cup = scene['classes'].index('cup')
    row = {'title': 'styled', 'outline_xy': scene['outline_xy'], 'classes': ['cup'], 'boxes': [scene['boxes'][cup]], 'supports': [-1]}
    magenta = lambda image: ((image[..., 0] > 150) & (image[..., 2] > 150) & (image[..., 1] < 120)).sum()
    counts = {}
    for name, styles in (('styled', [{'colour': [255, 0, 255], 'strength': 1.0}]), ('plain', None)):
        with tempfile.TemporaryDirectory() as folder:
            folder = make_library(folder)
            (folder / 'scenes_to_render.json').write_text(json.dumps([{**row, 'name': name, 'styles': styles}]))
            subprocess.run([sys.executable, str(R.__file__), str(folder), str(folder)], check=True, capture_output=True)
            counts[name] = magenta(np.asarray(Image.open(folder / f'{name}_perspective.png'))[..., :3].astype(int))
    assert counts['styled'] > 50 and counts['plain'] == 0, counts


if __name__ == '__main__':
    tests = [(name, test) for name, test in sorted(globals().items()) if name.startswith('test_')]
    for name, test in tests:
        test()
        print('ok', name)
    print(f'{len(tests)} tests passed')
