"""One set of physics scores for our table scenes and for TabletopGen's released scenes. See BENCHMARK.md.

  generate     Kevin's trained stack_table_model (runs/no_dataset_label) -> scene JSON, on this machine
  ours         score scene JSONs twice: the boxes as generated, and real objects put in their place (bridge.py)
  tabletopgen  import TabletopGen's released GLB scenes (one asset per object) and score them
  table        results/benchmark/benchmark.md and benchmark.json: our rows, their scenes, their published numbers
  gif          results/benchmark/*.gif: the 5 s of simulation behind DSS, side by side

Scores, as defined in the TabletopGen paper (arXiv 2512.01204v4, Sec. 4.1 and supplement 6.3):
  Col_O   share of object pairs that collide at the start pose
  Col_S   share of scenes with at least one colliding pair
  DSS     share of objects that move less than 3 cm and turn less than 30 deg in 5 s of simulation
The paper gives no depth for "collide" and does not name its collision checker. Here a pair collides when the
two collision shapes (convex pieces, as simulated) overlap by more than PEN_M. The table is not an object:
object-table overlap is reported apart (`table_sunk`). Their simulator is Isaac Sim, ours is MuJoCo (sim.py).

Run from tim_experiments/stack_datagen: python -m stackgen.benchmark <command>
"""
import argparse
import glob
import json
import os
import re
import tempfile
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np

from . import bridge as B
from . import geometry as G
from . import sim
from .paths import DATA, REPO

PEN_M = 0.005            # a pair collides if it overlaps by more than this (the overlap bridge.py accepts at the start)
PEN_SWEEP_M = (0.001, 0.002, 0.005, 0.010)   # Col_O / Col_S are also stored at these depths
SETTLE_S = 5.0           # DSS: seconds of simulation
MOVE_M = 0.03            # DSS: translation limit
TURN_DEG = 30.0          # DSS: rotation limit
RAW_GAP = 0.0005         # generated boxes start this far above their generated height (Kevin's simulate_scene)
TABLE_H = 0.70           # our table top is lifted to this height. bridge.py's table is a 2.5 cm slab on the floor:
                         # an object pushed off its edge would drop 2.5 cm and still count as settled
SUPPORT_PROBE_S = 0.15   # scenes without support labels: what an object rests on this long after release

RUN = REPO / 'kevin_experiments/stacking/runs/no_dataset_label'
NOTEBOOK = RUN / 'notebook.ipynb'                      # the exact notebook that trained the weights
SIZE_BANK = REPO / '.kaggle-outputs/table_ar_v5_scales/v5_scales.pt'   # v5 size bank and 8 held-out outlines
BENCH = DATA / 'benchmark'
SCENES = BENCH / 'scenes'
TTG = DATA / 'tabletopgen'
TTG_ASSETS = TTG / 'assets'
TTG_IMPORTED = TTG / 'imported'
RESULTS = Path(__file__).resolve().parents[1] / 'results' / 'benchmark'
PIC_W, PIC_H = 640, 480

# Numbers copied from the TabletopGen paper (arXiv 2512.01204v4). None = not reported there.
PUBLISHED = [
    dict(method='TabletopGen', inputs='image', scenes=78, col_o=0.42, col_s=7.69, dss=92.13, where='Tab. 1, Tab. 5'),
    dict(method='TabletopGen', inputs='text', scenes=30, col_o=0.20, col_s=6.67, dss=None, where='Tab. 2'),
    dict(method='MesaTask', inputs='text', scenes=30, col_o=4.95, col_s=63.33, dss=None, where='Tab. 2'),
    dict(method='Holodeck-table', inputs='text', scenes=30, col_o=0.00, col_s=0.00, dss=None, where='Tab. 2'),
    dict(method='MIDI', inputs='image', scenes=78, col_o=17.39, col_s=98.72, dss=3.96, where='Tab. 1, Tab. 5'),
    dict(method='Gen3DSR', inputs='image', scenes=78, col_o=16.88, col_s=85.90, dss=None, where='Tab. 1'),
    dict(method='ACDC', inputs='image', scenes=78, col_o=8.23, col_s=67.95, dss=None, where='Tab. 1'),
    dict(method='SceneGen', inputs='image', scenes=78, col_o=21.69, col_s=98.72, dss=0.67, where='Tab. 5'),
    dict(method='FlashSculptor', inputs='image', scenes=78, col_o=9.11, col_s=78.21, dss=6.42, where='Tab. 5'),
]


def _print(*a, **k):
    print(*a, **k, flush=True)


# =================================================================================================
# 1. the scores

def score(scene, objects, stacked=None, table=None):
    """Score a sim.Scene that stands at its start poses. The scene is simulated for SETTLE_S seconds.

    objects: placement indices of the objects (the table and anything else fixed are left out).
    stacked: bool per object (rests on another object), or None to find out from a short simulation.
    table: placement index of the table, for `table_sunk`."""
    t0 = time.time()
    objects = np.asarray(objects, int)
    n = len(objects)
    where = {int(p): k for k, p in enumerate(objects)}
    c = scene.contacts(include_inactive=True)
    pair_pen, table_pen = {}, np.zeros(n)
    for a, b, d in zip(c.a, c.b, c.dist):
        a, b, depth = int(a), int(b), -float(d)
        if a in where and b in where:
            pair_pen[(a, b)] = max(pair_pen.get((a, b), 0.0), depth)
        elif table is not None and table in (a, b) and (a in where or b in where):
            k = where[b if a == table else a]
            table_pen[k] = max(table_pen[k], depth)
    depths = np.array(sorted(pair_pen.values(), reverse=True))
    if stacked is None:
        stacked = _rests_on_object(scene, objects, table)
    stacked = np.asarray(stacked, bool)
    res = scene.settle(max_time=SETTLE_S, min_time=SETTLE_S)
    disp, rot = np.asarray(res.disp)[objects], np.asarray(res.rot_deg)[objects]
    ok = (disp < MOVE_M) & (rot < TURN_DEG)
    return dict(
        objects=n, pairs=n * (n - 1) // 2, stacked=int(stacked.sum()),
        colliding_pairs=int((depths > PEN_M).sum()),
        colliding_pairs_at={f'{1000 * p:g}mm': int((depths > p).sum()) for p in PEN_SWEEP_M},
        max_overlap_m=float(depths[0]) if len(depths) else 0.0,
        table_sunk=int((table_pen > PEN_M).sum()),
        settled=int(ok.sum()), stacked_settled=int(ok[stacked].sum()),
        blew_up=bool(res.blew_up), overflow=B._overflowed(scene), sim_time=float(res.sim_time),
        per_object=dict(stacked=stacked.tolist(), moved_m=np.round(disp, 4).tolist(),
                        turned_deg=np.round(rot, 2).tolist(), settled=ok.tolist()),
        wall=time.time() - t0)


def _rests_on_object(scene, objects, table):
    """bool per object: SUPPORT_PROBE_S after release it is carried by another object and not by the table or the
    floor. The scene is put back at its start state."""
    state = scene.get_state()
    scene.settle(max_time=SUPPORT_PROBE_S, min_time=SUPPORT_PROBE_S)
    S = scene.support_graph()
    scene.set_state(state)
    ground = S[:, -1].copy()
    if table is not None:
        ground |= S[:, table]
    return np.array([bool(S[i, objects].any() and not ground[i]) for i in objects])


def summarise(rows):
    """Pooled scores of a list of per-scene rows (percentages)."""
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    tot = lambda k: sum(r[k] for r in rows)
    pct = lambda a, b: 100.0 * a / b if b else None
    at = {k: dict(col_o=pct(sum(r['colliding_pairs_at'][k] for r in rows), tot('pairs')),
                  col_s=pct(sum(r['colliding_pairs_at'][k] > 0 for r in rows), len(rows)))
          for k in rows[0]['colliding_pairs_at']}
    return dict(
        scenes=len(rows), objects_per_scene=tot('objects') / len(rows), stacked_per_scene=tot('stacked') / len(rows),
        scenes_with_a_stack=sum(r['stacked'] > 0 for r in rows),
        col_o=pct(tot('colliding_pairs'), tot('pairs')), col_s=pct(sum(r['colliding_pairs'] > 0 for r in rows), len(rows)),
        dss=pct(tot('settled'), tot('objects')), dss_stacked=pct(tot('stacked_settled'), tot('stacked')),
        dss_scene_mean=float(np.mean([100.0 * r['settled'] / r['objects'] for r in rows if r['objects']])),
        table_sunk=tot('table_sunk'), blew_up=sum(r['blew_up'] for r in rows), overflow=sum(r['overflow'] for r in rows),
        at_depth=at)


def _pictures(scene, stem, camera, after=None):
    """<stem>_start.png now; call the returned function after scoring for <stem>_settled.png."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    scene.render(f'{stem}_start.png', PIC_W, PIC_H, camera=camera)
    return lambda: scene.render(f'{stem}_settled.png', PIC_W, PIC_H, camera=camera)


# =================================================================================================
# 2. scenes from Kevin's trained stack_table_model

def _one(cells, marker):
    hits = [c for c in cells if marker in c]
    if len(hits) != 1:
        raise ValueError(f'{NOTEBOOK}: expected one code cell with {marker!r}, found {len(hits)}')
    return hits[0]


def _between(src, start, end):
    i = src.index(start)
    j = src.find(end, i)
    return src[i:] if j < 0 else src[i:j]


def load_generator(device=None, source='MesaTask', table_type='unknown', weights=None):
    """(generate_table, model, namespace) from the code cells of the notebook that trained the weights. His code is
    run as written. What differs from his Kaggle run, because his training tables are not on this machine:
    the size bank and the table outlines come from v5_scales.pt (the v5 model's, TO-Scene held-out outlines),
    every outline gets the same source and table-type token."""
    import torch
    cells = [''.join(c['source']) for c in json.loads(NOTEBOOK.read_text())['cells'] if c['cell_type'] == 'code']
    setup, data, pose, net, gen = (_one(cells, m) for m in (
        'SOURCE_NAMES = ', 'def rotate_2d', 'def box_to_pose', 'class StackTableModel', 'def generate_table'))
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    g = {'device': device}
    exec('import math\nimport numpy as np\nimport torch\nfrom torch import nn\n'
         'from matplotlib.path import Path as PolygonPath\n', g)
    exec(setup[setup.index('SOURCE_NAMES = '):], g)                       # names and constants only
    exec(_between(data, 'def rotate_2d', '\n\n\n'), g)
    scales = torch.load(RUN / 'stack_table_scales.pt', map_location='cpu', weights_only=False)
    bank = torch.load(SIZE_BANK, map_location='cpu', weights_only=False)
    names = list(scales['class_names'])
    if list(bank['class_names']) != names or list(bank['source_names']) != g['SOURCE_NAMES']:
        raise ValueError('v5_scales.pt and stack_table_scales.pt disagree on class or source names')
    # Only classes with a real size from this source: otherwise real_size_of_class silently takes another dataset's
    # size (a TV on a MesaTask table), for a class the MesaTask model library cannot draw.
    from_source = bank['size_bank_sources'] == g['SOURCE_NAMES'].index(source)
    has_size_from_source = torch.bincount(bank['size_bank_boxes'][from_source, 6].long(), minlength=len(names)) > 0
    g.update(CLASS_NAMES=names, CLASS_COUNT=len(names), STOP=len(names),
             XY_SCALE=scales['XY_SCALE'], Z_MEAN=scales['Z_MEAN'], Z_STD=scales['Z_STD'],
             LOG_SIZE_MEAN=scales['LOG_SIZE_MEAN'].to(device), LOG_SIZE_STD=scales['LOG_SIZE_STD'].to(device),
             size_bank_boxes=bank['size_bank_boxes'].to(device), size_bank_sources=bank['size_bank_sources'].to(device),
             class_can_be_placed=(bank['class_can_be_placed'] & torch.cat([has_size_from_source, torch.ones(1, dtype=torch.bool)])).to(device))
    exec(_between(pose, 'def box_to_pose', 'size_bank_boxes = ') + _between(pose, 'def real_size_of_class', '\0'), g)
    exec(net, g)
    exec(gen, g)
    outlines = bank['validation_outlines'].float()
    k = len(outlines)
    g['tables'] = {'table_outlines': outlines}
    g['table_tensors'] = {
        'table_sources': torch.full((k,), g['SOURCE_NAMES'].index(source), device=device),
        'table_types': torch.full((k,), g['TABLE_TYPES'].index(table_type), device=device)}
    model = g['StackTableModel']().to(device)
    model.load_state_dict(torch.load(weights or RUN / 'stack_table_model.pt', map_location=device, weights_only=True))
    model.eval()
    return g['generate_table'], model, g


def generate(tables=None, seeds=(0, 1, 2), source='MesaTask', table_type='unknown', draws=None, out=SCENES,
             weights=None, prefix='stm',
             device=None, log=_print):
    """Scene JSONs in the format bridge.load_scene reads: <out>/stm_t<table>_s<seed>.json."""
    gen, model, g = load_generator(device, source, table_type, weights)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = range(len(g['tables']['table_outlines'])) if tables is None else tables
    draws = g['CANDIDATE_PLACEMENTS'] if draws is None else draws
    run = json.loads((RUN / 'run.json').read_text())
    paths = []
    for t in tables:
        for s in seeds:
            t0 = time.time()
            boxes, supports = gen(model, int(t), seed=int(s), draws=int(draws))
            boxes = boxes.numpy()
            d = dict(source='stack_table_model', run=run['kaggle'],
                     weights=str(weights) if weights else run['checkpoints_sha256']['stack_table_model.pt'],
                     table_index=int(t), seed=int(s), draws=int(draws), table_source=source, table_type=table_type,
                     size_bank=str(SIZE_BANK.relative_to(REPO)),
                     table_outline=g['tables']['table_outlines'][int(t)].numpy().round(5).tolist(),
                     boxes=boxes.round(5).tolist(), classes=[g['CLASS_NAMES'][int(c)] for c in boxes[:, 6]],
                     supports=[int(v) for v in supports], seconds=time.time() - t0)
            p = out / f'{prefix}_t{int(t)}_s{int(s)}.json'
            p.write_text(json.dumps(d))
            paths.append(p)
            if log:
                log(f'[generate] {p.name}: {len(boxes)} objects, {sum(v >= 0 for v in supports)} stacked, '
                    f'{d["seconds"]:.1f} s')
    return paths


# =================================================================================================
# 3. our scenes: boxes as generated, and real objects in their place

def raw_box_scene(sc):
    """The generated boxes exactly where the model put them (table top at z = bridge.TABLE_T), nothing adjusted."""
    tid, tpose = B._table(sc)
    pl = [sim.Placement(tid, tpose[:3], tpose[3:], 1.0, fixed=True)]
    for b in sc['boxes']:
        pl.append(sim.Placement(B.box_asset(b[3:6]), np.array([b[0], b[1], b[2] + B.TABLE_T + RAW_GAP]),
                                G.yaw_quat(float(b[7]))))
    scene = sim.Scene(pl)
    B._paint(scene, 0, B.TABLE_RGBA)
    for i, lv in enumerate(sc['levels']):
        B._paint(scene, i + 1, B.LEVEL_RGBA[min(int(lv), 3)])
    return lift_table(scene)


def lift_table(scene, height=None):
    """Move a bridge scene (table slab on the floor, placement 0) up so that the table top is at TABLE_H."""
    P = scene.poses()
    P[:, 2] += (TABLE_H if height is None else height) - B.TABLE_T
    scene.set_poses(P)
    return scene


def real_scene(path, pool='scans', seed=0, seat=False):
    """bridge.transfer (real objects lowered onto their supports), on a table of real height.
    seat: stacked objects go to the nearest spot on their support that the contact score likes (seat.py)."""
    if seat:
        from .seat import seated_scene
        return lift_table(seated_scene(path, pool, seed))
    scene = B.transfer(path, pool=pool, seed=seed)
    return lift_table(scene)


def _ours_task(args):
    path, pool, pics, seed, seat = args
    try:
        sc = B.load_scene(path)
        n = len(sc['boxes'])
        objects, stacked = np.arange(1, n + 1), sc['supports'] >= 0
        cam = B.table_camera(sc)
        cam['lookat'][2] += TABLE_H - B.TABLE_T
        stem = Path(path).stem
        out = dict(scene=stem, path=str(path), boxes=None, real=None)
        builds = [('boxes', lambda: raw_box_scene(sc))]
        if pool:
            builds.append(('real', lambda: real_scene(path, pool, seed, seat)))
        for kind, build in builds:
            scene = build()
            done = _pictures(scene, Path(pics) / f'{stem}_{kind}', cam) if pics else None
            out[kind] = score(scene, objects, stacked, table=0)
            if kind == 'real':
                lay = scene.layout
                out[kind].update(pool=pool, distinct_assets=len({c.asset_id for c in lay.choices}),
                                 nudged=int((lay.nudge > 0).sum()), squeezed=int(lay.squeezed.sum()),
                                 conflict=int(lay.conflict.sum()), lifted=int((lay.lift > 0).sum()))
                if seat:
                    out[kind]['seat'] = {k: np.asarray(v).tolist() for k, v in scene.seat.items()}
            if done:
                done()
            scene.close()
        return out
    except Exception as e:                                   # one bad scene must not lose the rest
        import traceback
        return dict(scene=Path(path).stem, path=str(path), error=f'{type(e).__name__}: {e}', trace=traceback.format_exc())


def _map(task, jobs, workers, log, label):
    out = []
    if workers <= 1 or len(jobs) <= 1:
        it = map(task, jobs)
    else:
        import multiprocessing as mp
        pool = mp.get_context('spawn').Pool(min(workers, len(jobs)))
        it = pool.imap(task, jobs)
    for k, r in enumerate(it):
        out.append(r)
        if log:
            log(f'[{label}] {k + 1}/{len(jobs)} {r.get("scene")}: ' + (r['error'] if 'error' in r else 'ok'))
    return out


def run_ours(pattern, name, pool='scans', workers=6, seed=0, pictures=True, log=_print, seat=False):
    """Score every scene JSON matching `pattern`. Writes <BENCH>/<name>.json."""
    paths = sorted(glob.glob(str(pattern)))
    if not paths:
        raise FileNotFoundError(f'no scene matches {pattern}')
    if pool:
        B.get_index(pool)                                    # build / load the shape index once, before the workers
    pics = BENCH / 'pictures' / name if pictures else None
    rows = _map(_ours_task, [(p, pool, pics, seed, seat) for p in paths], workers, log, name)
    good = [r for r in rows if 'error' not in r]
    res = dict(name=name, pattern=str(pattern), pool=pool, seat=seat, settings=_settings(), rows=rows,
               boxes=summarise([r['boxes'] for r in good]), real=summarise([r['real'] for r in good]))
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / f'{name}.json').write_text(json.dumps(res, default=B._json_default))
    return res


def _settings():
    return dict(pen_m=PEN_M, settle_s=SETTLE_S, move_m=MOVE_M, turn_deg=TURN_DEG, raw_gap_m=RAW_GAP, table_h=TABLE_H,
                timestep=sim.TIMESTEP, friction=0.6)


# =================================================================================================
# 4. TabletopGen's released scenes

def import_ttg(glb, force=False, log=None):
    """One GLB of TabletopGen's scene gallery -> one stackgen asset per node (scans.build_scan: weld, convex
    pieces, mass), kept at its pose in the file. Returns and caches <TTG_IMPORTED>/<scene>.json.
    The files are y up, in metres, one node per object named '<word>_<k>', the table included."""
    import trimesh
    from . import scans as S
    from .assets import save_asset
    glb = Path(glb)
    cache = TTG_IMPORTED / f'{glb.stem}.json'
    if cache.exists() and not force:
        return json.loads(cache.read_text())
    s = trimesh.load(str(glb), skip_materials=True, process=False)
    objs = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, node in enumerate(s.graph.nodes_geometry):
            T, gname = s.graph[node]
            m = s.geometry[gname]
            p = Path(tmp) / f'{k}.ply'
            trimesh.Trimesh(trimesh.transform_points(m.vertices, T), m.faces, process=False).export(str(p))
            word = re.sub(r'_\d+$', '', str(node)).strip().lower()
            asset, stats, _ = S.build_scan(p, name=f'ttg_{glb.stem}_{k}_{word}', up='y', base='keep', category=word,
                                           log=(lambda *a: None))
            save_asset(asset, TTG_ASSETS)
            ext = asset.bbox_max - asset.bbox_min
            objs.append(dict(node=str(node), word=word, asset=asset.anno_id, pos=np.asarray(asset.src_center).tolist(),
                             size=ext.tolist(), pieces=int(asset.n_pieces), mass=float(asset.mass),
                             faces_source=int(stats['n_faces_source']), faces=int(stats['n_faces'])))
    tables = [k for k, o in enumerate(objs) if o['word'].startswith('table')]
    if len(tables) != 1:                                     # fall back on the largest footprint
        tables = [int(np.argmax([o['size'][0] * o['size'][1] for o in objs]))]
    d = dict(scene=glb.stem, source=str(glb), table=tables[0], objects=objs)
    TTG_IMPORTED.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(d))
    if log:
        log(f'[tabletopgen] imported {glb.stem}: {len(objs) - 1} objects on {objs[tables[0]]["node"]}')
    return d


def ttg_scene(d):
    """sim.Scene of an imported scene: placement 0 is their table (fixed), then the objects in file order."""
    order = [d['table']] + [k for k in range(len(d['objects'])) if k != d['table']]
    q = np.array([1.0, 0, 0, 0])
    pl = [sim.Placement(d['objects'][k]['asset'], np.asarray(d['objects'][k]['pos'], float), q, 1.0, fixed=(k == d['table']))
          for k in order]
    scene = sim.Scene(pl, assets_root=TTG_ASSETS)
    B._paint(scene, 0, B.TABLE_RGBA)
    return scene, [d['objects'][k]['node'] for k in order[1:]]


def _ttg_task(args):
    glb, pics, force = args
    try:
        d = import_ttg(glb, force=force)
        scene, names = ttg_scene(d)
        cam = dict(azimuth=135.0, elevation=-35.0)
        done = _pictures(scene, Path(pics) / d['scene'], cam) if pics else None
        row = score(scene, np.arange(1, len(names) + 1), None, table=0)
        row['names'] = names
        if done:
            done()
        scene.close()
        return dict(scene=d['scene'], path=str(glb), real=row)
    except Exception as e:
        import traceback
        return dict(scene=Path(glb).stem, path=str(glb), error=f'{type(e).__name__}: {e}', trace=traceback.format_exc())


def run_ttg(pattern=None, name='tabletopgen', workers=6, pictures=True, force=False, log=_print):
    paths = sorted(glob.glob(str(pattern or TTG / 'scene_gallery' / '*.glb')),
                   key=lambda p: [int(v) if v.isdigit() else v for v in re.split(r'(\d+)', Path(p).stem)])
    if not paths:
        raise FileNotFoundError('no TabletopGen scene found; see BENCHMARK.md for the download')
    pics = BENCH / 'pictures' / name if pictures else None
    rows = _map(_ttg_task, [(p, pics, force) for p in paths], workers, log, name)
    res = dict(name=name, pattern=str(pattern), settings=_settings(), rows=rows,
               real=summarise([r['real'] for r in rows if 'error' not in r]))
    BENCH.mkdir(parents=True, exist_ok=True)
    (BENCH / f'{name}.json').write_text(json.dumps(res, default=B._json_default))
    return res


# =================================================================================================
# 5. the table

def _f(v, digits=1):
    return '–' if v is None else f'{v:.{digits}f}'


def write_table(sets, out=RESULTS, log=_print):
    """sets: [(label, result name, 'boxes' | 'real', note)]. Writes benchmark.md and benchmark.json in `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, missing = [], []
    for label, name, kind, note in sets:
        p = BENCH / f'{name}.json'
        if not p.exists():
            missing.append(name)
            continue
        res = json.loads(p.read_text())
        if res.get(kind):
            rows.append(dict(label=label, name=name, kind=kind, note=note, errors=sum('error' in r for r in res['rows']),
                             **res[kind]))
    head = ('| Scenes scored here (MuJoCo) | Scenes | Objects / scene | Stacked / scene | Col_O % | Col_S % | DSS % | '
            'DSS % of stacked |\n|---|---|---|---|---|---|---|---|\n')
    body = ''.join(
        f"| {r['label']} | {r['scenes']} | {_f(r['objects_per_scene'])} | {_f(r['stacked_per_scene'])} | "
        f"{_f(r['col_o'], 2)} | {_f(r['col_s'])} | {_f(r['dss'])} | {_f(r['dss_stacked'])} |\n" for r in rows)
    pub = ('| Reported in the TabletopGen paper (Isaac Sim) | Input | Scenes | Col_O % | Col_S % | DSS % | Table |\n'
           '|---|---|---|---|---|---|---|\n' + ''.join(
               f"| {p['method']} | {p['inputs']} | {p['scenes']} | {_f(p['col_o'], 2)} | {_f(p['col_s'], 2)} | "
               f"{_f(p['dss'], 2)} | {p['where']} |\n" for p in PUBLISHED))
    sweep = ''
    if rows:
        keys = list(rows[0]['at_depth'])
        sweep = ('| Col_O % / Col_S % when a pair collides beyond | ' + ' | '.join(keys) + ' |\n|---|' + '---|' * len(keys)
                 + '\n' + ''.join(f"| {r['label']} | " + ' | '.join(
                     f"{_f(r['at_depth'][k]['col_o'], 2)} / {_f(r['at_depth'][k]['col_s'])}" for k in keys) + ' |\n'
                     for r in rows))
    (out / 'benchmark.md').write_text(
        f'Written by `python -m stackgen.benchmark table`. Definitions and caveats: [BENCHMARK.md](../../BENCHMARK.md).\n\n'
        f'{head}{body}\n{sweep}\n{pub}')
    (out / 'benchmark.json').write_text(json.dumps(dict(settings=_settings(), scored=rows, published=PUBLISHED), indent=1))
    if log:
        log((out / 'benchmark.md').read_text())
        if missing:
            log(f'[table] not scored yet (row left out): {", ".join(sorted(set(missing)))}')
    return rows


# =================================================================================================
# 6. GIFs of the 5 s of simulation

GIF_W, GIF_H, GIF_FPS = 420, 315, 12


def _panel(scene, objects, camera, title):
    """Frames of SETTLE_S seconds of one scene, labelled with its title and, at the end, how many objects passed."""
    objects = np.asarray(objects, int)
    p0 = scene.poses()
    com0 = scene._world_com(p0)
    frames = scene.record(SETTLE_S, fps=GIF_FPS, path=None, width=GIF_W, height=GIF_H, camera=camera)
    p1 = scene.poses()
    moved = np.linalg.norm(scene._world_com(p1) - com0, axis=1)[objects]
    turned = np.degrees([sim._qangle(a, b) for a, b in zip(p0[objects, 3:], p1[objects, 3:])])
    ok = int(((moved < MOVE_M) & (turned < TURN_DEG)).sum())
    scene.close()
    out = [B._label(f, f'{title}   t = {k / GIF_FPS:.1f} s', 15) for k, f in enumerate(frames)]
    last = B._label(frames[-1], f'{title}   {ok} of {len(objects)} stayed put', 15)
    return out + [last] * (2 * GIF_FPS)                      # hold the verdict for 2 s


def _our_panels(path, pool='scans'):
    sc = B.load_scene(path)
    objects = np.arange(1, len(sc['boxes']) + 1)
    cam = B.table_camera(sc)
    cam['lookat'][2] += TABLE_H - B.TABLE_T
    return objects, cam, (lambda: raw_box_scene(sc)), (lambda: real_scene(path, pool))


def write_gifs(out=RESULTS, new_scene=None, v5_scene=None, ttg='scene_2', log=_print):
    """compare.gif: the new model's boxes | the same scene through the bridge | a TabletopGen scene.
    v5.gif: a v5 + nudge scene as boxes | through the bridge."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    new_scene = new_scene or SCENES / 'stm_t1_s0.json'
    v5_scene = v5_scene or B.SCENES / 'kevin_t5_s0_n60_nudge1.json'
    obj, cam, boxes, real = _our_panels(new_scene)
    d = import_ttg(TTG / 'scene_gallery' / f'{ttg}.glb')
    ts, names = ttg_scene(d)
    jobs = {'compare.gif': [_panel(boxes(), obj, cam, 'New model: boxes'),
                            _panel(real(), obj, cam, 'New model + bridge'),
                            _panel(ts, np.arange(1, len(names) + 1), dict(azimuth=135.0, elevation=-35.0), 'TabletopGen')]}
    obj, cam, boxes, real = _our_panels(v5_scene)
    jobs['v5.gif'] = [_panel(boxes(), obj, cam, 'v5 + nudge: boxes'), _panel(real(), obj, cam, 'v5 + nudge + bridge')]
    for name, panels in jobs.items():
        n = min(len(p) for p in panels)
        frames = np.stack([np.concatenate([p[k] for p in panels], 1) for k in range(n)])
        sim._save_gif(frames, out / name, GIF_FPS)
        if log:
            log(f'[gif] {out / name}: {n} frames, {(out / name).stat().st_size / 1e6:.1f} MB')


DEFAULT_SETS = [
    ('Ours: stack_table_model, boxes as generated', 'stm', 'boxes', 'best of 8 placements'),
    ('Ours: stack_table_model, real scanned objects', 'stm', 'real', 'bridge.py, pool scans'),
    ('Earlier: v5 + nudge, boxes as generated', 'v5', 'boxes', 'stack_up.ipynb, arm nudge1'),
    ('Earlier: v5 + nudge, real scanned objects', 'v5', 'real', 'bridge.py, pool scans'),
    ('TabletopGen: 18 released scenes', 'tabletopgen', 'real', 'their meshes'),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('generate')
    g.add_argument('--tables', type=int, nargs='*')
    g.add_argument('--seeds', type=int, nargs='*', default=[0, 1, 2])
    g.add_argument('--source', default='MesaTask')
    g.add_argument('--type', default='unknown')
    g.add_argument('--draws', type=int)
    g.add_argument('--out', default=str(SCENES))
    g.add_argument('--device')
    g.add_argument('--weights', help='other weights of the same model (default: the trained run)')
    g.add_argument('--prefix', default='stm', help='file name prefix of the scenes')
    o = sub.add_parser('ours')
    o.add_argument('--scenes', default=str(SCENES / 'stm_*.json'))
    o.add_argument('--name', default='stm')
    o.add_argument('--pool', default='scans')
    o.add_argument('--no-real', action='store_true')
    o.add_argument('--workers', type=int, default=6)
    o.add_argument('--seed', type=int, default=0)
    o.add_argument('--no-pictures', action='store_true')
    o.add_argument('--seat', action='store_true', help='seat stacked objects by contact score (seat.py)')
    t = sub.add_parser('tabletopgen')
    t.add_argument('--scenes')
    t.add_argument('--name', default='tabletopgen')
    t.add_argument('--workers', type=int, default=6)
    t.add_argument('--force', action='store_true')
    t.add_argument('--no-pictures', action='store_true')
    sub.add_parser('table')
    sub.add_parser('gif')
    a = ap.parse_args(argv)
    if a.cmd == 'generate':
        generate(a.tables, a.seeds, a.source, a.type, a.draws, a.out, weights=a.weights, prefix=a.prefix, device=a.device)
    elif a.cmd == 'ours':
        res = run_ours(a.scenes, a.name, None if a.no_real else a.pool, a.workers, a.seed, not a.no_pictures, seat=a.seat)
        _print(json.dumps({k: res[k] for k in ('boxes', 'real')}, indent=1))
    elif a.cmd == 'tabletopgen':
        res = run_ttg(a.scenes, a.name, a.workers, not a.no_pictures, a.force)
        _print(json.dumps(res['real'], indent=1))
    elif a.cmd == 'gif':
        write_gifs()
    else:
        write_table(DEFAULT_SETS)


if __name__ == '__main__':
    main()
