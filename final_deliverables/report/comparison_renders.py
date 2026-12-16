"""Results C's pictures: the 18 tables of the TabletopGen comparison, ours and theirs, drawn by the demo page in the
look of Fig. 4 (flat colours, crease lines, see-through grey boxes, clear background), then baked.

    DEMO_UI=<the demo_ui folder whose page has Fig. 4's look> uv run --project grant_experiments --with moderngl --with mujoco --with coacd \
        python final_deliverables/report/comparison_renders.py render <frames dir> [--method ours|tabletopgen] [--tables 3 9 10] [--dark]
    python final_deliverables/report/comparison_renders.py bake <frames dir> [<dark frames dir>]

render  writes <frames dir>/<method>__scene_<n>/{build,spin}/0000.png ... (with alpha) and the scene the page replayed,
        final_deliverables/baselines/tabletopgen_cartoon/scenes/<method>__scene_<n>.json (render it again from that).
bake    writes report/comparison/ (the figure: tables 3, 9, 10 one under the other as videos, per method, and their last frames) and
        baselines/renders_cartoon/ (every table: animated WebP and the last frame).

Ours (matched_phase1 on the branch two-phase-baselines: our model on TabletopGen's 18 table outlines): each box flies
in along the flow the model really took (the scene's own `trajectories`), becomes its mesh, and settles in MuJoCo, as
in Fig. 4.

TabletopGen: only its finished scenes were released (tabletopgen_cartoon/prepare_kernel cuts them into small meshes),
so there is no build of theirs to replay: its meshes pop into their released places within a second, what carries
before what it carries, larger before smaller. The prompts its code sends to its language models are kept in
tabletopgen_cartoon/prompts.json; they are not drawn.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPORT = Path(__file__).resolve().parent
REPO = REPORT.parents[1]
CARTOON = REPO / 'final_deliverables/baselines/tabletopgen_cartoon'
MATCHED = 'origin/two-phase-baselines:final_deliverables/baselines/scenes/matched_phase1/scene_{}.json'
FIGURE_TABLES = (3, 9, 10)
MARGIN_PX = 26                 # everything drawn stays this far inside the frame

# TabletopGen's build, in ms on the page's clock
BARE_MS, APPEAR_MS, POP_MS, HOLD_MS = 200, 600, 250, 300   # the bare table; all meshes start within APPEAR_MS; each pops up in POP_MS
TTG_FPS = 25                   # their build is drawn at the rate it plays at; ours comes at the page's 12.5 and plays at 2x, as Fig. 4

TTG_REPLAY = r'''<script>
;(async () => {
  const say = (path, body) => fetch(path, { method: 'POST', body })
  try {
    const scene = await (await fetch('/scene.json')).json(), dt = 1000 / scene.fps
    look = scene.look; $('look').value = look; stage.classList.toggle('drawn', drawn())
    photoW = scene.width; photoH = scene.height; photo = new Image(); photoUrl = scene.info.top.png
    trace = { steps: [] }; liveInfo = scene.info
    await startLive(scene.info)
    for (const o of scene.objects) loadModel(o.mesh.uid)
    await Promise.allSettled([...ar.models.values()])
    const W = scene.width, H = scene.height
    const sheet = document.createElement('canvas'); sheet.width = W; sheet.height = H
    const pen = sheet.getContext('2d'), count = { build: 0, spin: 0 }
    const settle = async () => {
      await new Promise(done => __realTimeout(done, 0)); await Promise.allSettled([...ar.models.values()]); await new Promise(done => __realTimeout(done, 0))
    }
    const unit = v => Math.min(1, Math.max(0, v))
    const overshoot = u => 1 + 2.4 * Math.pow(u - 1, 3) + 1.4 * Math.pow(u - 1, 2)       // 0 to 1, a little past 1 on the way
    const models = scene.objects.map(() => null)
    const place = t => scene.objects.forEach((o, k) => {       // each mesh pops up where it was released
      if (t < o.appear) return
      if (!models[k]) { models[k] = objectNode(o.box, '#888888', o.mesh); ar.objects.add(models[k]) }
      models[k].scale.setScalar(overshoot(unit((t - o.appear) / scene.pop_ms)))
    })
    const post = async (gif, i) => say(`/frame?gif=${gif}&i=${i}`, await new Promise(done => sheet.toBlob(done, 'image/png')))
    const frame = async gif => {
      __advance(dt); await settle()
      if (gif === 'build') place(__clock)
      track(__clock)
      pen.clearRect(0, 0, W, H); pen.drawImage($('live'), 0, 0, W, H)
      await post(gif, count[gif]++)
    }
    while (__clock < scene.end_ms) await frame('build')
    startSpin(scene.info.top); ar.spin.drag = {}
    for (let i = 0; i < scene.spin_frames; i++) { ar.spin.turn = 2 * Math.PI * i / scene.spin_frames; await frame('spin') }
    await say('/done', 'ok')
  } catch (problem) { await say('/done', 'ERROR ' + problem.message + '\n' + problem.stack) }
})()
</script>'''


def git_json(where):
    return json.loads(subprocess.run(['git', '-C', str(REPO), 'show', where], capture_output=True, text=True, check=True).stdout)


def released_scene(number):
    return json.loads((CARTOON / 'meshes' / f'scene_{number}.json').read_text())


def released_boxes(released):
    """Each released object's box as the page takes it: centre x y z, sizes x y z, type, turn (none: the corners are already turned)."""
    low, high = np.array([o['lowest'] for o in released['objects']]), np.array([o['highest'] for o in released['objects']])
    return np.c_[(low + high) / 2, high - low, np.zeros((len(low), 2))]


def page_info(G, table, K):
    """The table and camera, as the page's startLive takes them (as make_demo_gifs.scene_of writes them)."""
    grid = table.grid
    return {'tag_from_table': None, 'camera_from_table': table.pose.round(6).tolist(),
            'camera': {'focal': float(K[0, 0]), 'cx': float(K[0, 2]), 'cy': float(K[1, 2])},
            'outline': np.asarray(table.outline_xy).round(4).tolist(),
            'top': {'png': G.WHITE_PIXEL, 'extent': [grid.x0, grid.y0, grid.x0 + grid.shape[0] * G.S.CELL, grid.y0 + grid.shape[1] * G.S.CELL]}}


def box_corners(boxes):
    """Every box's eight corners in the table's frame (the turn left out: a turned box stays inside its own diagonal's reach,
    and the margin covers the rest)."""
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 2
    return (boxes[:, None, :3] + signs[None] * boxes[:, None, 3:6]).reshape(-1, 3)


def shared_camera(G, outline, points):
    """(table, K) for this outline with the page's usual camera, pulled back just far enough that all the points
    (table frame) are inside the frame. One camera per table, for both methods."""
    table, K = G.table_from_outline(outline)
    middle = (np.min(outline, 0) + np.max(outline, 0)) / 2
    away = table.pose[2, :3] @ [*middle, 0] + table.pose[2, 3]            # the page's drawn looks have no perspective: one scale
    seen = (points @ table.pose[:3, :3].T + table.pose[:3, 3])[:, :2] * K[0, 0] / away
    room = [K[0, 2] - MARGIN_PX, G.WIDTH - K[0, 2] - MARGIN_PX, K[1, 2] - MARGIN_PX, G.HEIGHT - K[1, 2] - MARGIN_PX]
    need = [-seen[:, 0].min(), seen[:, 0].max(), -seen[:, 1].min(), seen[:, 1].max()]
    K[0, 0] = K[1, 1] = K[0, 0] * min(1.0, *(r / n for r, n in zip(room, need) if n > 0))
    return table, K


def sharp_outline(outline):
    """TabletopGen's table tops have rounded corners. Fig. 4's tables do not: a top that nearly fills its bounding
    rectangle (a circle fills 79% of its own) is drawn as that rectangle, corners in order."""
    outline = np.asarray(outline, float)
    (x0, y0), (x1, y1) = outline.min(0), outline.max(0)
    x, y = outline[:, 0], outline[:, 1]
    area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) if area > 0.9 * (x1 - x0) * (y1 - y0) else outline


def placement_order(boxes):
    """TabletopGen's stated rule for the order of placement (modules/vlm_placement_order.py: larger objects before
    smaller, what lies on top after what carries it), worked out from the released boxes. Their own order was not released."""
    low, high = boxes[:, :3] - boxes[:, 3:6] / 2, boxes[:, :3] + boxes[:, 3:6] / 2
    level = np.zeros(len(boxes), int)
    for i in np.argsort(low[:, 2]):
        under = [j for j in range(len(boxes)) if j != i and low[i, 2] > 0.01 and abs(high[j, 2] - low[i, 2]) < 0.03
                 and (low[i, :2] < high[j, :2]).all() and (low[j, :2] < high[i, :2]).all()]
        level[i] = 1 + max(level[j] for j in under) if under else 0
    return sorted(range(len(boxes)), key=lambda i: (level[i], -boxes[i, 3] * boxes[i, 4]))


def tabletopgen_scene(G, number, table, K, dark):
    released = released_scene(number)
    boxes = released_boxes(released)
    order, objects = placement_order(boxes), []
    for k, (o, box) in enumerate(zip(released['objects'], boxes)):
        fit = np.eye(4)
        fit[:3, 3] = -box[0], -box[1], -(box[2] - box[5] / 2)              # the mesh is in the table's frame: into its box's own (bottom centre)
        objects.append(dict(name=o['name'], box=box.round(4).tolist(), mesh=dict(uid=o['file'][:-len('.glb')], fit=fit.round(4).tolist()),
                            appear=BARE_MS + round(APPEAR_MS * order.index(k) / max(1, len(order) - 1))))
    return dict(method='tabletopgen', table_number=number, look='flat', alpha=True, dark_table=dark, width=G.WIDTH, height=G.HEIGHT, fps=TTG_FPS,
                spin_frames=G.SPIN_FRAMES, pop_ms=POP_MS, end_ms=BARE_MS + APPEAR_MS + POP_MS + HOLD_MS, info=page_info(G, table, K), objects=objects)


def our_scene(G, app, number, table, K, dark):
    """Our fill of the same table: the boxes ride the flow the model took, then meshes (Tim's matching, as for Fig. 4) and physics, as the demo does."""
    ours = git_json(MATCHED.format(number))
    boxes = np.asarray(ours['boxes'], np.float32)
    result = G.F.FillResult(boxes, list(ours['supports']), list(ours['classes']), np.zeros((0, 8), np.float32), table.free)
    result = G.E.with_models(result, app.library)
    result, matches = G.tims_models(app, result, ours['seed'])
    steps = []
    for k, (box, name, path) in enumerate(zip(boxes, ours['classes'], ours['trajectories'])):
        flow = np.asarray(path, float)[:, [0, 1, 2, 7]]
        flow[:, 3] = np.unwrap(flow[:, 3], period=math.pi)                 # as explain.flow_path: the turn is known up to half a turn
        steps.append(dict(number=k, kind='object', name=G.X.label(name), type=G.X.label(name), box=[round(float(v), 4) for v in box],
                          colour=G.A.colour_hex(name), support=int(ours['supports'][k]), odds=[], support_odds=[], how='',
                          where=dict(flow=[[row] for row in flow.round(3).tolist()], kept=0, tries=[], how='')))
    return G.scene_of(app, table, K, steps, result, matches=matches, method='ours', table_number=number, look='flat', alpha=True, dark_table=dark,
                      tims=bool(matches))[0]


def themed_scene(G, app, number, outline, theirs, prompt):
    """Our fill of the same table from a text prompt, as the demo and Fig. 4 make theirs: Claude scores the types for the
    prompt (tablefill.theme), the model fills the table, then meshes and physics. Made once: kept in scenes/, and read back
    from there for the dark frames, so both pages show the same fill."""
    saved = CARTOON / 'scenes' / f'ours__scene_{number}.json'
    if saved.exists() and json.loads(saved.read_text()).get('theme') == prompt:
        return json.loads(saved.read_text())
    G.SHAPES['released'] = outline
    _, _, steps, result = G.fill(app, 'released', prompt, number)
    result, matches = G.tims_models(app, result, number)
    table, K = shared_camera(G, outline, box_corners(np.r_[theirs[:, :6], np.asarray(result.boxes)[:, :6]]))
    return G.scene_of(app, table, K, steps, result, matches=matches, method='ours', table_number=number, theme=prompt, seed=number,
                      look='flat', alpha=True, dark_table=False, tims=bool(matches))[0]


def render(arguments):
    assert os.environ.get('DEMO_UI'), 'DEMO_UI: the demo_ui folder whose page has the look of Fig. 4'
    sys.path.insert(0, str(REPO / 'yoko_experiments/demo_ui'))
    import make_demo_gifs as G
    app = G.A.App()
    (CARTOON / 'scenes').mkdir(exist_ok=True)
    themes = json.loads(arguments.themes.read_text()) if arguments.themes else {}
    for number in arguments.tables:
        released = released_scene(number)
        outline, theirs = sharp_outline(released['table_outline']), released_boxes(released)
        prompted = themed_scene(G, app, number, outline, theirs, themes[str(number)]) if str(number) in themes else None
        ours_boxes = [b['box'] for b in prompted['boxes']] if prompted else git_json(MATCHED.format(number))['boxes']
        table, K = shared_camera(G, outline, box_corners(np.r_[theirs[:, :6], np.asarray(ours_boxes)[:, :6]]))
        for method in arguments.method:
            name = f'{method}__scene_{number}'
            if method == 'tabletopgen':
                scene = tabletopgen_scene(G, number, table, K.copy(), arguments.dark)
                made = G.render_gifs(app, scene, None, name, replay=TTG_REPLAY, frames_dir=arguments.frames,
                                     mesh_bytes=lambda uid: (CARTOON / 'meshes' / f'{uid}.glb').read_bytes())
            else:
                scene = {**prompted, 'dark_table': arguments.dark} if prompted else our_scene(G, app, number, table, K.copy(), arguments.dark)
                made = G.render_gifs(app, scene, None, name, frames_dir=arguments.frames)
            if not arguments.dark:
                (CARTOON / 'scenes' / f'{name}.json').write_text(json.dumps(scene, default=G.plain))
            print(name, *(f'{kind.name} {count}' for kind, count in made), flush=True)


def bake(arguments):
    from PIL import Image
    import bake_native as B
    figure, every = REPORT / 'comparison', REPO / 'final_deliverables/baselines/renders_cartoon'
    every.mkdir(exist_ok=True)
    for frames, tail in ((arguments.frames, ''), (arguments.dark_frames, '_dark')):
        if frames is None:
            continue
        for method, short in (('ours', 'ours'), ('tabletopgen', 'tabletopgen')):
            folders = [frames / f'{method}__scene_{n}' for n in FIGURE_TABLES]
            if not all((f / 'build').is_dir() for f in folders):
                continue
            B.bake([f / 'build' for f in folders], 'build', figure / f'{short}_build{tail}', columns=1, speed=arguments.speed, fps=12.5 * arguments.speed, hold=0.4)   # the frames are 80 ms each
            for n, folder in zip(FIGURE_TABLES, folders):
                Image.open(sorted((folder / 'build').glob('*.png'))[-1]).save(figure / f'{short}_{n}{tail}.png', optimize=True)
    for folder in [] if arguments.figure_only else sorted(arguments.frames.glob('*__scene_*')):   # every table, light: animated WebP and the last frame
        name = folder.name.replace('ours__', 'matched_phase1__')
        for kind, hold in (('build', 1500), ('spin', 0)):
            pictures = [Image.open(p).convert('RGBA') for p in sorted((folder / kind).glob('*.png'))]
            durations = [80 if kind == 'spin' or name.startswith('matched') else 1000 // TTG_FPS] * len(pictures)
            durations[-1] += hold
            pictures[0].save(every / f'{name}_{kind}.webp', save_all=True, append_images=pictures[1:], duration=durations, loop=0, quality=80, alpha_quality=100, method=4)
        Image.open(sorted((folder / 'build').glob('*.png'))[-1]).save(every / f'{name}_final.png', optimize=True)
        print(name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    r = commands.add_parser('render')
    r.add_argument('frames', type=Path)
    r.add_argument('--method', nargs='+', choices=['ours', 'tabletopgen'], default=['ours', 'tabletopgen'])
    r.add_argument('--tables', nargs='+', type=int, default=list(range(1, 19)))
    r.add_argument('--themes', type=Path, help='JSON {table number: text prompt}: our fill of those tables is made from the prompt, as the demo makes its fills, in place of the matched_phase1 scene')
    r.add_argument('--dark', action='store_true', help='the dark page: a dark table and white ink (frames only, no scene JSON)')
    b = commands.add_parser('bake')
    b.add_argument('frames', type=Path)
    b.add_argument('dark_frames', type=Path, nargs='?')
    b.add_argument('--figure-only', action='store_true', help='only report/comparison/, not baselines/renders_cartoon/')
    b.add_argument('--speed', type=float, default=2.0, help='the build videos play this many times faster than they were drawn')
    arguments = parser.parse_args()
    render(arguments) if arguments.command == 'render' else bake(arguments)
