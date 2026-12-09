"""Restyle the objects of a finished table scene by chatting with Claude.

Load a scene (final_deliverables/baselines/scenes/<method>/<prompt id>.json, or one row of a
scenes_to_render.json), look at its picture, and type requests such as "make the cups pink",
"only the one on the left", "darker" or "undo". Claude reads the request, the numbered picture
and the object list, and answers with colour edits; the scene is drawn again after every turn.
Only colours change: the objects' classes, sizes and poses stay as generated and settled.

    python yoko_experiments/post_edits/style_chat.py final_deliverables/baselines/scenes/all_data_two_phase/p16.json \
        --library <folder with meshes.zip and library.json> [--out <folder>] [--open] [--say "make the cups pink" ...]

Without --library every object is a grey box, which can still be recoloured. With --say the turns
run without typing. Credentials: `ant auth login`, or ANTHROPIC_API_KEY.

Each turn writes <out>/turn_NN.png (numbered) and <out>/latest.png. On quit, <out>/<name>_styled.json
holds the scene with its styles in the scenes_to_render.json format, so
kevin_experiments/stacking/render_3d/render_scenes.py can draw its GIF in colour.
"""

import argparse, atexit, base64, copy, io, json, math, re, subprocess, sys
from pathlib import Path

import anthropic
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'kevin_experiments/stacking/render_3d'))
import render_scenes as R  # noqa: E402
import pyrender  # noqa: E402

MODEL, EFFORT = 'claude-opus-5-5', 'low'
DEFAULT_STRENGTH = 0.85
VIEW_AZIMUTH, VIEW_ELEVATION, YFOV = -60, 35, math.pi / 4.5  # as render_scenes.render_scene
OFF_TABLE_Z = -0.02  # a final pose this far below the table top has fallen off

EDITS_SCHEMA = {
    'type': 'object',
    'properties': {
        'reply': {'type': 'string'},
        'edits': {'type': 'array', 'items': {
            'type': 'object',
            'properties': {
                'action': {'type': 'string', 'enum': ['set_colour', 'reset', 'undo']},
                'objects': {'type': 'array', 'items': {'type': 'integer'}},
                'colour': {'type': 'string'},
                'strength': {'type': 'number'},
            },
            'required': ['action', 'objects', 'colour', 'strength'],
            'additionalProperties': False,
        }},
    },
    'required': ['reply', 'edits'],
    'additionalProperties': False,
}

SYSTEM_PROMPT = f"""You change the colours of objects in a rendered 3D tabletop scene for a user.

Every user turn holds a picture of the scene as it looks now, with each object's number drawn on it, the list of objects (number, class, position, current colour) and the user's request. Answer with the edits that do what the user asks and a short reply to the user.

Edits, applied in order:
- set_colour: give the listed objects `colour`, a hex colour such as "#ff8fc7". `strength` (0 to 1) is how far the object's own colours move to the new one; {DEFAULT_STRENGTH} keeps shading and detail visible and suits most requests, 1 replaces them fully. Lighter or darker versions of a colour are new hex colours.
- reset: back to the original colours for the listed objects.
- undo: take back the edits of the previous turn that changed anything (`objects` empty).
For reset and undo, `colour` is "" and `strength` is 0.

Resolve which objects the user means from the class names ("the cups"), from meaning ("everything you drink from" can cover cups, mugs and bottles), from the picture ("the bowl on the left" means left in the picture) and from the conversation ("make them darker" means the objects of the last edit). If the scene has no object that fits, or the request could mean very different sets of objects, make no edits and say so or ask in the reply. Only colours can change: if the user asks to move, add, remove or resize objects, say that this tool only changes colours."""


def colour_from_hex(text):
    match = re.fullmatch(r'#?([0-9a-fA-F]{6})', text.strip())
    return [int(match[1][i:i + 2], 16) for i in (0, 2, 4)] if match else None


def hex_from_colour(colour):
    return '#' + ''.join(f'{int(c):02x}' for c in colour)


def load_scene(path, index=0):
    """A scene in the scenes_to_render.json format, from a baselines scene file or a render file."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        return data[index]
    if 'outline_xy' in data:
        return data
    method = Path(path).parent.name
    scene = dict(name=f'{method}__{data["id"]}', title=f'{method.replace("_", " ")}: {data["id"]}', prompt=data.get('prompt', ''),
                 outline_xy=data['table_outline'], classes=data['classes'], boxes=data['boxes'], supports=data['supports'])
    if data.get('poses'):
        scene.update(poses=data['poses'], frame_seconds=data['frame_seconds'])
    return scene


def final_poses(scene):
    """4x4 pose of every object at the end: the last physics frame if there is one, else its box."""
    if scene.get('poses'):
        return [R.pose_matrix(path[-1]) for path in scene['poses']]
    return [R.box_pose(box) for box in scene['boxes']]


def object_meshes(scene, library_dir):
    """Uncoloured meshes of every object in its box frame, as render_scenes.main makes them."""
    if library_dir is None:
        return [R.grey_box(box) for box in scene['boxes']]
    R.INPUT_DIR = Path(library_dir)
    library = json.loads(next(R.INPUT_DIR.rglob('library.json')).read_text())
    load = R.model_meshes_loader()
    meshes = []
    for class_name, box in zip(scene['classes'], scene['boxes']):
        uid = R.pick_model(class_name, box[3:6], library)
        meshes.append(R.grey_box(box) if uid is None else R.placed_meshes(load(uid), box))
    return meshes


def project(point, camera_pose):
    """Pixel of a world point in a render with this camera, or None behind it."""
    x, y, z, _ = np.linalg.inv(camera_pose) @ [*point, 1.0]
    if z >= 0:
        return None
    focal = 1 / math.tan(YFOV / 2)
    return ((focal * R.HEIGHT / R.WIDTH * x / -z + 1) / 2 * R.WIDTH, (1 - focal * y / -z) / 2 * R.HEIGHT)


_renderer = None


def render_view(view, width=None, height=None, flags=0):
    """Colour (and depth) of a pyrender scene. One renderer serves the whole process and changes size as
    asked: on macOS pyglet cannot make a second one, and only the main thread may use it."""
    global _renderer
    if _renderer is None:
        _renderer = pyrender.OffscreenRenderer(R.WIDTH, R.HEIGHT)
        atexit.register(_renderer.delete)
    _renderer.viewport_width, _renderer.viewport_height = width or R.WIDTH, height or R.HEIGHT
    return _renderer.render(view, flags=flags)


def add_objects(view, scene, meshes, styles, cache):
    """Adds every object at its final pose, recoloured by `styles`; returns the poses. `cache` (a dict kept
    for one scene) holds pyrender meshes per object and colour, so their GPU buffers are reused turn after turn."""
    poses = final_poses(scene)
    for number, (object_meshes_, style, pose) in enumerate(zip(meshes, styles, poses)):
        key = (number, None if style is None else (*style['colour'], style['strength']))
        if key not in cache:
            cache[key] = [R.pyrender_mesh(mesh) for mesh in (R.restyle(object_meshes_, style) if style else object_meshes_)]
        for mesh in cache[key]:
            view.add(mesh, pose=pose)
    return poses


def draw_numbers(image, pixels, size=13):
    """Each object's number in a white tag at its pixel (None: not drawn)."""
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(size=size)
    for number, pixel in enumerate(pixels):
        if pixel is None:
            continue
        left, top, right, bottom = draw.textbbox(pixel, str(number), font=font, anchor='mm')
        draw.rounded_rectangle((left - 3, top - 2, right + 3, bottom + 2), 4, fill=(255, 255, 255), outline=(0, 0, 0))
        draw.text(pixel, str(number), fill=(0, 0, 0), font=font, anchor='mm')
    return image


def render_still(scene, meshes, styles, numbered=True, cache=None):
    """The final scene seen as in render_scenes' perspective still, objects recoloured by `styles`."""
    cache = {} if cache is None else cache
    outline_xy = np.array(scene['outline_xy'])
    view = pyrender.Scene(ambient_light=[0.45] * 3, bg_color=[1.0] * 4)
    if 'table' not in cache:
        cache['table'] = R.pyrender_mesh(R.table_mesh(outline_xy))
    view.add(cache['table'])
    poses = add_objects(view, scene, meshes, styles, cache)
    camera_pose = R.camera_pose(np.abs(outline_xy).max(), VIEW_AZIMUTH, VIEW_ELEVATION, (0, 0, 0.1))
    view.add(pyrender.PerspectiveCamera(yfov=YFOV, znear=0.02), pose=camera_pose)
    view.add(pyrender.DirectionalLight(intensity=3.0), pose=camera_pose)
    image = Image.fromarray(render_view(view)[0])
    if numbered:
        draw_numbers(image, [project(pose[:3, 3] + [0, 0, box[5] / 2], camera_pose) for pose, box in zip(poses, scene['boxes'])])
    return image


def object_list(scene, styles):
    lines = []
    for number, (class_name, pose, style) in enumerate(zip(scene['classes'], final_poses(scene), styles)):
        x, y, z = pose[:3, 3]
        place = 'fell off the table' if z < OFF_TABLE_Z else f'at x={x:+.2f} m, y={y:+.2f} m from the table centre'
        colour = 'original' if style is None else f'{hex_from_colour(style["colour"])} at strength {style["strength"]:g}'
        lines.append(f'{number}: {class_name}, {place}, colour {colour}')
    return '\n'.join(lines)


class StyleChat:
    """The conversation, the styles of the scene's objects and their undo history."""

    def __init__(self, scene, meshes, out_dir, client=None):
        self.scene, self.meshes, self.out_dir = scene, meshes, Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.client = client or anthropic.Anthropic()
        self.styles = [None] * len(scene['classes'])
        self.undo_stack, self.messages, self.turns, self.mesh_cache = [], [], 0, {}
        self.image = self.draw()
        self.image.save(self.out_dir / 'latest.png')

    system_prompt = SYSTEM_PROMPT

    def draw(self):
        """The numbered picture Claude and the user see."""
        return render_still(self.scene, self.meshes, self.styles, cache=self.mesh_cache)

    def apply(self, edits):
        """Applies Claude's edits; returns notes on edits that could not be applied."""
        notes, saved = [], False
        for edit in edits:
            if edit['action'] == 'undo':
                if self.undo_stack:
                    self.styles = self.undo_stack.pop()
                else:
                    notes.append('nothing to undo')
                continue
            objects = [k for k in edit['objects'] if 0 <= k < len(self.styles)]
            if len(objects) < len(edit['objects']):
                notes.append(f'no objects numbered {sorted(set(edit["objects"]) - set(objects))}')
            colour = colour_from_hex(edit['colour']) if edit['action'] == 'set_colour' else None
            if edit['action'] == 'set_colour' and colour is None:
                notes.append(f'not a hex colour: {edit["colour"]!r}')
                continue
            if not saved:
                self.undo_stack.append(copy.deepcopy(self.styles))
                saved = True
            for k in objects:
                strength = min(max(edit['strength'], 0.0), 1.0) or DEFAULT_STRENGTH
                self.styles[k] = None if colour is None else {'colour': colour, 'strength': strength}
        return notes

    def turn(self, request):
        """One user request: Claude's reply, after the edits are applied and the scene drawn again."""
        picture = io.BytesIO()
        self.image.save(picture, format='PNG')
        self.messages.append({'role': 'user', 'content': [
            {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png',
                                         'data': base64.standard_b64encode(picture.getvalue()).decode()}},
            {'type': 'text', 'text': f'Objects:\n{object_list(self.scene, self.styles)}\n\nRequest: {request}'},
        ]})
        try:
            response = self.client.beta.messages.create(
                model=MODEL, max_tokens=16000, system=self.system_prompt, messages=self.messages,
                betas=['server-side-fallback-2026-07-01'], fallbacks='default',
                output_config={'effort': EFFORT, 'format': {'type': 'json_schema', 'schema': EDITS_SCHEMA}})
        except BaseException:
            self.messages.pop()  # the conversation stays as it was, so the next request can go ahead
            raise
        if response.stop_reason in ('refusal', 'max_tokens'):
            self.messages.pop()  # a turn without a usable answer stays out of the conversation
            return f'(no edits: Claude stopped with {response.stop_reason})'
        self.messages.append({'role': 'assistant', 'content': response.content})
        answer = json.loads(next(block.text for block in response.content if block.type == 'text'))
        before = copy.deepcopy(self.styles)
        notes = self.apply(answer['edits'])
        self.turns += 1
        if self.styles != before:
            self.image = self.draw()
        self.image.save(self.out_dir / f'turn_{self.turns:02d}.png')
        self.image.save(self.out_dir / 'latest.png')
        return answer['reply'] + ''.join(f'\n  ({note})' for note in notes)

    def save(self):
        """The scene with its styles, in the scenes_to_render.json format; returns its path."""
        styled = {**self.scene, 'name': f'{self.scene["name"]}_styled', 'title': f'{self.scene["title"]} (restyled)',
                  'styles': self.styles}
        path = self.out_dir / f'{styled["name"]}.json'
        path.write_text(json.dumps([styled]))
        render_still(self.scene, self.meshes, self.styles, numbered=False, cache=self.mesh_cache).save(self.out_dir / f'{styled["name"]}.png')
        return path


def typed_requests():
    while True:
        try:
            request = input('> ').strip()
        except EOFError:
            return
        if request.lower() in ('quit', 'exit'):
            return
        yield request


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('scene', help='a baselines scene .json, or a scenes_to_render.json')
    parser.add_argument('--index', type=int, default=0, help='which scene of a scenes_to_render.json')
    parser.add_argument('--library', help='folder with meshes.zip and library.json (else grey boxes)')
    parser.add_argument('--out', help='output folder (default yoko_experiments/post_edits/results/<scene name>)')
    parser.add_argument('--say', nargs='+', help='requests to run in order instead of typing them')
    parser.add_argument('--open', action='store_true', help='open latest.png after every turn (macOS)')
    args = parser.parse_args()

    scene = load_scene(args.scene, args.index)
    out_dir = Path(args.out) if args.out else Path(__file__).parent / 'results' / scene['name']
    chat = StyleChat(scene, object_meshes(scene, args.library), out_dir)
    show = (lambda: subprocess.run(['open', str(out_dir / 'latest.png')])) if args.open else (lambda: None)
    print(f'{scene["title"]}: "{scene.get("prompt", "")}"\n{object_list(scene, chat.styles)}\n'
          f'picture: {out_dir / "latest.png"}\nType a request, or "quit".')
    show()
    for request in args.say or typed_requests():
        if not request:
            continue
        try:
            reply = chat.turn(request)
        except TypeError as error:  # how the SDK reports missing credentials
            if 'authentication' not in str(error):
                raise
            sys.exit('No Claude credentials: run `ant auth login` or set ANTHROPIC_API_KEY, then start again.')
        except anthropic.APIError as error:
            reply = f'(no edits: the Claude API failed: {error})'
        print(('> ' + request + '\n' if args.say else '') + reply)
        show()
    print('saved', chat.save())


if __name__ == '__main__':
    main()
