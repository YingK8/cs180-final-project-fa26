"""Bridge from Kevin's box scenes to real object shapes.

Kevin's table model (branch `origin/kevin-stacking`, `kevin_experiments/stack_up/stack_up.ipynb`) fills a table
with boxes `[x, y, z, sx, sy, sz, class, yaw]` (metres, z = box centre, class = index into CLASS_NAMES) and
stacks more boxes on flat-topped ones. This module puts a real object (scan, PartNet or synthetic asset) in
place of every box and checks in MuJoCo whether the scene still stands. See BRIDGE.md.

  extract    copy his notebook, weights and size bank into data/stackgen/kevin/ and write kevin_gen.py
  generate   run his generator (CPU) and write one scene JSON per (table, seed)
  index      build / refresh the shape index of a pool
  transfer   scene JSON -> matched real objects -> settle, support check, tilt test, box control, repair
  eval       table of the numbers over many transferred scenes
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np

from . import geometry as G
from . import sim
from .paths import ASSETS, DATA, GEOM, REPO, SCANS, SYNTH, asset_root, geom_root

KEVIN = DATA / 'kevin'
BRIDGE = DATA / 'bridge'
INDEX_DIR = BRIDGE / '_index'
GEOM_OWN = BRIDGE / '_geom'              # geometry cache for assets whose shared cache is missing or stale
KEVIN_BRANCH = 'origin/kevin-stacking'
KEVIN_FILES = {                          # file in data/stackgen/kevin/ <- path on his branch
    'stack_up.ipynb': 'kevin_experiments/stack_up/stack_up.ipynb',
    'stack_table_model.ipynb': 'kevin_experiments/stack_up/stack_table_model.ipynb',
    'stack_metrics.json': 'kevin_experiments/stack_up/results/stack_metrics.json',
    'stack_scene_rows.json': 'kevin_experiments/stack_up/results/stack_scene_rows.json',
    'table_model.pt': 'kevin_experiments/object_ar/runs/v5/table_model.pt',
    'run.json': 'kevin_experiments/object_ar/runs/v5/run.json',
    'v5_scales.pt': '.kaggle-outputs/table_ar_v5_scales/v5_scales.pt',
}
GEN_SCRIPT = KEVIN / 'kevin_gen.py'
SCENES = KEVIN / 'scenes'

# MuJoCo's default arena overflows with many contacts. planner.py / gen_towers.py raise it to 64 MB; a table of 60
# PartNet objects (1,800 convex pieces) peaks at ~2,300 contacts and needs ~110 MB, and an overflow silently drops
# constraints (objects sink through the table). Same wrap, sized by the number of pieces: 160 KB each, at least
# 64 MB, at most 1 GB (malloc'd lazily, per process). Applied on top of planner's wrap if that is loaded first.
_ARENA = 64 << 20
_ARENA_PER_PIECE = 160 << 10
if not getattr(sim.Scene._make_spec, '_bridge_arena', False):
    _orig_make_spec = sim.Scene._make_spec

    def _make_spec_arena(self, *a, **k):
        spec = _orig_make_spec(self, *a, **k)
        need = min(1 << 30, max(_ARENA, _ARENA_PER_PIECE * sum(g.n_pieces for g in self._geoms)))
        if spec.memory < need:
            spec.memory = need
        return spec
    _make_spec_arena._arena_patched = True          # planner.py then leaves it alone
    _make_spec_arena._bridge_arena = True
    sim.Scene._make_spec = _make_spec_arena


def _overflowed(scene):
    """True if MuJoCo ran out of room for contacts or constraints (it then drops some: results are not physical)."""
    import mujoco
    w = scene.data.warning
    return bool(w[mujoco.mjtWarning.mjWARN_CNSTRFULL].number or w[mujoco.mjtWarning.mjWARN_CONTACTFULL].number)


def _print(*a, **k):
    print(*a, **k, flush=True)


# =================================================================================================
# 1. Kevin's generator: extract, script, run

_GEN_CELLS = (2, 4, 5, 7, 9, 11)         # setup, geometry, model, surfaces, placing, his box simulation
_GEN_PATCHES = [
    ("Path('kevin_experiments/object_ar/runs/v5/table_model.pt')", "(KEVIN_DIR / 'table_model.pt')"),
    ("Path('.kaggle-outputs/table_ar_v5_scales/v5_scales.pt')", "(KEVIN_DIR / 'v5_scales.pt')"),
    ("Path('/kaggle/working' if ON_KAGGLE else 'kevin_experiments/stack_up/results')", "(KEVIN_DIR / 'results')"),
]
_GEN_HEAD = '''"""Kevin's stack_up generator (v5 table model + flat tops as new tables + nudge), as a script.

Written by `python -m stackgen.bridge extract` from code cells {cells} of
{branch}:kevin_experiments/stack_up/stack_up.ipynb. Only the file paths are changed; his code is unchanged.
Run: python kevin_gen.py --tables 4 5 7 --seeds 0 1 --objects 50 --out scenes/ [--workers 6]
"""
from pathlib import Path
KEVIN_DIR = Path(__file__).resolve().parent
'''
_GEN_MAIN = r'''

# ---------------------------------------------------------------------------------------------- added for the bridge
ARM_NAMES = {'random': arm_settings('random'), 'flow': arm_settings(), 'nudge1': arm_settings(nudge=1.0),
             'nudge2': arm_settings(nudge=2.0), 'nudge2_all': arm_settings(nudge=2.0, nearest_context=False)}


def scene_json(table, seed, target, arm_name):
    torch.set_num_threads(1)
    t0 = time.time()
    outline = held_out_table_outlines[table]
    scene = build_scene(outline, ARM_NAMES[arm_name], target, seed)
    boxes = scene['boxes']
    stayed = simulate_scene(outline, boxes)
    return {
        'source': f'kevin stack_up.ipynb build_scene, v5 table model, arm {arm_name}',
        'arm': arm_name, 'table_index': int(table), 'seed': int(seed), 'target_objects': int(target),
        'table_outline': outline.tolist(),
        'class_names': list(CLASS_NAMES),
        'flat_classes': sorted(CLASS_NAMES[c] for c in FLAT_CLASSES),
        'boxes': boxes.tolist(),
        'classes': [CLASS_NAMES[int(b[6])] for b in boxes.tolist()],
        'supports': [int(s) for s in scene['supports'].tolist()],
        'levels': [int(v) for v in scene['levels']],
        'attempts': scene['attempts'], 'surfaces_left': int(scene['surfaces_left']),
        'kevin_stayed_put': None if stayed is None else [bool(v) for v in stayed],
        'seconds': time.time() - t0,
    }


def _job(job):
    table, seed, target, arm_name, out = job
    path = Path(out) / f'kevin_t{table}_s{seed}_n{target}_{arm_name}.json'
    if path.exists():
        return str(path), 'exists'
    d = scene_json(table, seed, target, arm_name)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d))
    tmp.rename(path)
    return str(path), f"{len(d['boxes'])} objects, {sum(s >= 0 for s in d['supports'])} stacked, {d['seconds']:.0f} s"


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--tables', type=int, nargs='+', default=[4, 5, 7])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--objects', type=int, default=50)
    ap.add_argument('--arm', default='nudge1', choices=sorted(ARM_NAMES))
    ap.add_argument('--out', default=str(KEVIN_DIR / 'scenes'))
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(t, s, a.objects, a.arm, a.out) for s in a.seeds for t in a.tables]
    if a.workers > 1 and len(jobs) > 1:
        with multiprocessing.get_context('fork').Pool(min(a.workers, len(jobs))) as pool:
            for path, msg in pool.imap_unordered(_job, jobs):
                print(path, msg, flush=True)
    else:
        for j in jobs:
            print(*_job(j), flush=True)
'''


def extract_kevin(force=False, log=_print):
    """Copy Kevin's files from his branch (read-only `git show`) into data/stackgen/kevin/ and write kevin_gen.py."""
    KEVIN.mkdir(parents=True, exist_ok=True)
    for name, src in KEVIN_FILES.items():
        dst = KEVIN / name
        if dst.exists() and not force:
            continue
        data = subprocess.run(['git', 'show', f'{KEVIN_BRANCH}:{src}'], cwd=REPO, check=True,
                              capture_output=True).stdout
        dst.write_bytes(data)
        log(f'[extract] {dst} ({len(data)} bytes)')
    nb = json.loads((KEVIN / 'stack_up.ipynb').read_text())
    code = []
    for i in _GEN_CELLS:
        c = nb['cells'][i]
        if c['cell_type'] != 'code':
            raise ValueError(f'cell {i} of stack_up.ipynb is not code: the notebook changed, update _GEN_CELLS')
        code.append(''.join(c['source']))
    src = '\n\n'.join(code)
    for old, new in _GEN_PATCHES:
        if old not in src:
            raise ValueError(f'expected {old!r} in the notebook: it changed, update _GEN_PATCHES')
        src = src.replace(old, new)
    text = _GEN_HEAD.format(cells=list(_GEN_CELLS), branch=KEVIN_BRANCH) + src + _GEN_MAIN
    GEN_SCRIPT.write_text(text)
    log(f'[extract] wrote {GEN_SCRIPT}')
    return GEN_SCRIPT


def generate(tables, seeds, objects, arm='nudge1', workers=6, out=SCENES, log=_print):
    """Run Kevin's generator (CPU, one process per scene, at most `workers`). Returns the scene JSON paths."""
    if not GEN_SCRIPT.exists():
        extract_kevin(log=log)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-W', 'ignore', str(GEN_SCRIPT), '--tables', *map(str, tables), '--seeds',
           *map(str, seeds), '--objects', str(objects), '--arm', arm, '--out', str(out), '--workers', str(workers)]
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    log('[generate] ' + ' '.join(cmd))
    subprocess.run(cmd, check=True, env=env)
    return [out / f'kevin_t{t}_s{s}_n{objects}_{arm}.json' for s in seeds for t in tables]


# =================================================================================================
# 2. words: what each asset is, and which assets each of Kevin's classes may become

# Scans carry no category ('Scan'); one word each, by hand from the source names (SCANS.md, manifest.json).
SCAN_WORDS = {
    'scan_banana': 'fruit', 'scan_bleach_cleanser': 'bottle', 'scan_bowl': 'bowl', 'scan_cracker_box': 'box',
    'scan_foam_brick': 'block', 'scan_gso_2_of_jenga_classic': 'box', 'scan_gso_ace_coffee_mug_kristen': 'mug',
    'scan_gso_android_figure_panda': 'toy', 'scan_gso_balderdash_game': 'box',
    'scan_gso_black_decker_cm2035b_12cup': 'appliance', 'scan_gso_chef_style_round_cake': 'pan',
    'scan_gso_chefmate_8_frypan': 'pan', 'scan_gso_clue_board_game_classic': 'box',
    'scan_gso_cole_hardware_bowl_scirocco': 'bowl', 'scan_gso_cole_hardware_dishtowel_blue': 'towel',
    'scan_gso_cole_hardware_flower_pot': 'flowerpot', 'scan_gso_cole_hardware_mug_classic': 'mug',
    'scan_gso_crunch_girl_scouts_candy': 'box', 'scan_gso_dino_3': 'toy', 'scan_gso_dpc_handmade_hat_brown': 'hat',
    'scan_gso_eat_to_live_the': 'book', 'scan_gso_fisher_price_classic_toys': 'toy',
    'scan_gso_great_dinos_triceratops_toy': 'toy', 'scan_gso_hefty_waste_basket_decorative': 'basket',
    'scan_gso_kanex_multisync_wireless_keyboard': 'keyboard', 'scan_gso_lego_duplo_build_and': 'box',
    'scan_gso_lovable_huggable_cuddly_boutique': 'toy', 'scan_gso_mens_authentic_original_boat': 'shoe',
    'scan_gso_mens_striper_sneaker_in': 'shoe', 'scan_gso_olive_kids_dinosaur_land': 'box',
    'scan_gso_razer_blackwidow_ultimate_2014': 'keyboard', 'scan_gso_razer_naga_mmo_gaming': 'mouse',
    'scan_gso_room_essentials_mug_white': 'mug', 'scan_gso_room_essentials_salad_plate': 'plate',
    'scan_gso_stacking_bear': 'toy', 'scan_gso_threshold_bead_cereal_bowl': 'bowl',
    'scan_gso_threshold_bistro_ceramic_dinner': 'plate', 'scan_gso_threshold_porcelain_pitcher_white': 'pitcher',
    'scan_gso_threshold_porcelain_teapot_white': 'teapot', 'scan_gso_threshold_tray_rectangle_porcelain': 'tray',
    'scan_gso_timberland_mens_earthkeepers_newmarket': 'shoe', 'scan_gso_travel_mate_p_series': 'laptop',
    'scan_gso_ugg_bailey_button_triplet': 'shoe', 'scan_gso_vans_cereal_honey_nut': 'box',
    'scan_gso_victor_reversible_bookend': 'bookend', 'scan_gso_vtech_roll_learn_turtle': 'toy',
    'scan_gso_weisshai_great_white_shark': 'toy', 'scan_mug': 'mug', 'scan_mustard_bottle': 'bottle',
    'scan_pitcher_base': 'pitcher', 'scan_plate': 'plate', 'scan_potted_meat_can': 'can',
    'scan_power_drill': 'tool', 'scan_ps_apple': 'fruit', 'scan_ps_boot_can': 'can', 'scan_ps_bread': 'food',
    'scan_ps_cupcake': 'food', 'scan_ps_film_camera': 'camera', 'scan_ps_green_chair': 'chair',
    'scan_ps_hamburger': 'food', 'scan_ps_hat': 'hat', 'scan_ps_hulk_toy': 'toy', 'scan_ps_leather_boot': 'shoe',
    'scan_ps_mug_ce': 'mug', 'scan_ps_my_shoe': 'shoe', 'scan_ps_napa_cabbage': 'vegetable',
    'scan_ps_petroleum_lamp': 'lamp', 'scan_ps_plush_frog': 'toy', 'scan_ps_pot': 'flowerpot',
    'scan_ps_puma_sneakers': 'shoe', 'scan_pudding_box': 'box', 'scan_scissors': 'scissors',
    'scan_sugar_box': 'box', 'scan_tomato_soup_can': 'can', 'scan_wood_block': 'block',
}
# new scans (not in the table above) get a word from the first keyword found in their id
SCAN_KEYWORDS = [('mug', 'mug'), ('cup', 'mug'), ('bowl', 'bowl'), ('plate', 'plate'), ('tray', 'tray'),
                 ('book', 'book'), ('box', 'box'), ('bottle', 'bottle'), ('can', 'can'), ('shoe', 'shoe'),
                 ('sneaker', 'shoe'), ('boot', 'shoe'), ('toy', 'toy'), ('pan', 'pan'), ('pot', 'flowerpot'),
                 ('hat', 'hat'), ('keyboard', 'keyboard'), ('laptop', 'laptop'), ('pitcher', 'pitcher'),
                 ('teapot', 'teapot'), ('towel', 'towel'), ('apple', 'fruit'), ('banana', 'fruit')]
PARTNET_WORDS = {'Mug': 'mug', 'Bowl': 'bowl', 'Bottle': 'bottle', 'Vase': 'vase', 'Laptop': 'laptop',
                 'Keyboard': 'keyboard', 'Display': 'monitor', 'Lamp': 'lamp', 'Microwave': 'appliance',
                 'Clock': 'clock', 'Earphone': 'earphone', 'Scissors': 'scissors', 'Knife': 'knife', 'Hat': 'hat',
                 'Bag': 'bag', 'TrashCan': 'basket', 'StorageFurniture': 'box', 'Faucet': 'faucet',
                 'Chair': 'chair', 'Table': 'table', 'Bed': 'bed', 'Door': 'door', 'Refrigerator': 'fridge',
                 'Dishwasher': 'appliance'}
SYNTH_WORDS = {'synth_box': 'box', 'synth_slab': 'book', 'synth_bowl': 'bowl', 'synth_table': 'table',
               'synth_stick': '', 'synth_ball': 'toy'}

# Kevin's class names (v5_scales.pt, 197 classes) -> the asset words they may become. A match on the word gives a
# small bonus in `match`; classes not listed here are matched on size only.
CLASS_GROUPS = [
    (('book', 'books', 'book_stack', 'notebook', 'notepad', 'magazine', 'binder', 'folder', 'file_box', 'paper',
      'note', 'calendar', 'card', 'stationery'), ('book', 'box')),
    (('box', 'tissue_box', 'case', 'container', 'storage', 'desk_organizer', 'cosmetic_compact', 'calculator',
      'remote_control', 'phone', 'cellular_telephone', 'telephone', 'charger'), ('box', 'book')),
    (('plate', 'porcelain_plate', 'dish', 'dishes'), ('plate', 'tray')),
    (('tray', 'cutting_board', 'wooden_cutting_board', 'chessboard'), ('tray', 'plate', 'book')),
    (('place_mat', 'mouse_pad', 'coaster', 'kitchen_towel', 'towel', 'fabric', 'rolled_bath_towel', 'paper_towel'),
     ('towel', 'plate')),
    (('bowl',), ('bowl',)),
    (('basket', 'wicker_basket'), ('basket', 'bowl')),
    (('pan', 'frying_pan', 'saucepan', 'pot'), ('pan', 'bowl')),
    (('mug', 'cup', 'teacup', 'drinking_glass', 'glass', 'cocktail_glass', 'wineglass', 'pen_holder',
      'tooth_brush_holder_ceramic', 'candle_holder', 'candleholder', 'candle_and_candleholder'), ('mug', 'can')),
    (('bottle', 'liquid_soap_dispenser', 'soap_dispenser', 'pepper_mill', 'jar', 'canister', 'tube', 'lipstick'),
     ('bottle', 'can')),
    (('can', 'soup', 'cylinder', 'candle'), ('can', 'mug', 'bottle')),
    (('vase',), ('vase', 'bottle', 'flowerpot')),
    (('pitcher', 'jug', 'kettle', 'tea_pot', 'teapot', 'kitchen-appliance,_electric_kettle',
      'kitchen-appliance,_electric_tea_kettle'), ('pitcher', 'teapot')),
    (('plant', 'plant_pot', 'flowerpot', 'flower', 'bouquet', 'bouquet_of_pampas_grass', 'pottery'),
     ('flowerpot', 'vase')),
    (('apple', 'banana', 'lemon', 'tomato', 'fruit', 'fruitvegetable', 'fruitvegetable,_yelloworange', 'vegetable',
      'vegetables', 'lettuce', 'garlic', 'egg', 'nut', 'bread', 'cake', 'cookie', 'food', 'food-drink', 'sushi',
      'sweetsdessert'), ('fruit', 'vegetable', 'food')),
    (('keyboard', 'computer_keyboard'), ('keyboard',)),
    (('laptop', 'laptop_computer'), ('laptop', 'keyboard')),
    (('monitor', 'computer_monitor', 'display', 'screen', 'tv'), ('monitor',)),
    (('lamp', 'table_lamp'), ('lamp',)),
    (('microwave', 'toaster', 'printer', 'coffee_machine', 'coffee_maker', 'blender', 'mixer', 'kitchen-appliance',
      'radio', 'speaker'), ('appliance', 'box')),
    (('mouse',), ('mouse',)),
    (('toy', 'doll', 'figurine', 'decoration', 'decorative_object', 'art', 'globe', 'ball'), ('toy',)),
    (('hat', 'cap'), ('hat',)),
    (('scissors',), ('scissors',)),
    (('knife', 'fork', 'spoon', 'chopsticks', 'utensil', 'kitchen_utensil', 'spatula'), ('knife', 'scissors')),
    (('clock', 'alarm', 'alarm_clock'), ('clock',)),
    (('camera',), ('camera',)),
    (('earphone',), ('earphone',)),
    (('bag',), ('bag',)),
    (('block', 'eraser', 'rounded_soap_bar'), ('block', 'box')),
]
CLASS_WORDS = {c: set(words) for classes, words in CLASS_GROUPS for c in classes}


def asset_word(asset_id, category=''):
    """One word for what an asset is ('' if unknown)."""
    a = str(asset_id)
    if a in SCAN_WORDS:
        return SCAN_WORDS[a]
    if a.startswith('scan_'):
        return next((w for key, w in SCAN_KEYWORDS if key in a[5:]), '')
    if a.startswith('synth_'):
        return SYNTH_WORDS.get(a, '')
    return PARTNET_WORDS.get(str(category), '')


# =================================================================================================
# 3. shape index: one entry per (asset, stable rest pose)

INDEX_VERSION = 2
N_CLOUD = 1024
MAX_REST = 6                 # rest poses per asset: the upright one first, then by landing probability
MIN_REST_PROB = 0.02
TABLETOP_CATS = ('Mug', 'Bowl', 'Bottle', 'Vase', 'Laptop', 'Keyboard', 'Display', 'Lamp', 'Microwave', 'Clock',
                 'Earphone', 'Scissors', 'Knife', 'Hat', 'Bag', 'TrashCan', 'StorageFurniture')
TOP_TOL_REL, TOP_TOL_ABS = 0.35, 0.015   # a flat top must lie within max(35% of the height, 1.5 cm) of the top
SHALLOW_CAVITY = 0.015                   # cavity patches shallower than this (m, unscaled) still count (trays)


def _min_rect_yaw(xy):
    from .planner import _min_rect_yaw as f
    return f(xy)


def _geom(asset_id):
    """geometry.geom_cache, read from the shared cache when it is newer than the asset file; otherwise computed
    into data/stackgen/bridge/_geom/ (never rewrites the shared cache)."""
    npz = asset_root(asset_id) / f'{asset_id}.npz'
    mt = npz.stat().st_mtime if npz.exists() else 0.0
    shared = geom_root(asset_id) / f'{asset_id}.pkl.gz'
    if shared.exists() and shared.stat().st_mtime >= mt:
        return G.geom_cache(asset_id)
    own = GEOM_OWN / f'{asset_id}.pkl.gz'
    stale = own.exists() and own.stat().st_mtime < mt
    return G.geom_cache(asset_id, root=GEOM_OWN, recompute=stale)


def _top_patch(patches, top_z, height):
    """Largest reachable patch near the top of the posed object (cavities only if shallow), or None."""
    best = None
    for p in patches:
        if not p.reachable or (p.is_cavity and p.cavity_depth > SHALLOW_CAVITY):
            continue
        if p.height < top_z - max(TOP_TOL_REL * height, TOP_TOL_ABS):
            continue
        if best is None or p.area > best.area:
            best = p
    return best


def describe_asset(asset_id, n_cloud=N_CLOUD, max_rest=MAX_REST, geom=None):
    """Index entries of one asset: one dict per kept rest pose. The descriptor frame of an entry is the rest pose
    followed by the yaw that makes the footprint's minimum-area rectangle axis-aligned (long side on x)."""
    a = sim.get_asset(asset_id)
    g = geom if geom is not None else _geom(asset_id)
    rest, patches = g['rest_poses'], g['patches']
    order = sorted(range(len(rest)), key=lambda i: (not rest[i].is_upright, -rest[i].prob))
    keep = [i for i in order if rest[i].is_upright or rest[i].prob >= MIN_REST_PROB][:max_rest]
    V = np.asarray(a.hull_verts, float)
    P = np.asarray(a.points, float)
    sel = np.random.default_rng(0).choice(len(P), n_cloud, replace=len(P) < n_cloud)
    word = asset_word(asset_id, a.category)
    out = []
    for i in keep:
        r = rest[i]
        R = G.quat_to_mat(r.quat)
        psi = float(_min_rect_yaw((V @ R.T)[:, :2]))
        Rd = G.quat_to_mat(G.yaw_quat(psi)) @ R
        Vd = V @ Rd.T
        lo, hi = Vd.min(0), Vd.max(0)
        ext, ctr = hi - lo, (lo + hi) / 2
        tp = _top_patch(patches[i], (V @ R.T)[:, 2].max(), ext[2])
        if tp is not None:
            poly = tp.polygon @ G.rot2(psi).T - ctr[:2]
            top = dict(top_area=float(tp.area), top_inr=float(tp.inradius), top_h=float(tp.height - lo[2]),
                       top_slope=float(tp.slope_deg), top_poly=poly.astype(np.float32))
        else:
            top = dict(top_area=0.0, top_inr=0.0, top_h=float(ext[2]), top_slope=0.0,
                       top_poly=np.zeros((0, 2), np.float32))
        out.append(dict(asset_id=str(asset_id), rest_idx=int(i), quat=G.quat_mul(G.yaw_quat(psi), r.quat),
                        ext=ext, ctr=ctr, mass=float(a.mass), category=str(a.category), word=word,
                        prob=float(r.prob), upright=bool(r.is_upright), margin=float(r.min_margin_deg),
                        points=((P[sel] @ Rd.T - ctr) / np.maximum(ext, 1e-6)).astype(np.float32), **top))
    return out


@dataclass
class ShapeIndex:
    name: str
    ids: np.ndarray              # (E,) asset id per entry
    rest_idx: np.ndarray         # (E,) index into geom_cache(asset)['rest_poses']
    quat: np.ndarray             # (E,4) canonical -> descriptor frame
    ext: np.ndarray              # (E,3) bbox sizes in the descriptor frame, m (unscaled)
    ctr: np.ndarray              # (E,3) bbox centre in the descriptor frame (canonical origin at 0)
    top_area: np.ndarray         # (E,) area of the flat top (0: none), m^2 unscaled
    top_inr: np.ndarray          # (E,) radius of the largest disc on the flat top
    top_h: np.ndarray            # (E,) height of the flat top above the object's bottom
    top_slope: np.ndarray        # (E,) mean slope of the flat top's cells, deg (keyboards: 6-8, boxes: 0-2)
    top_poly: list               # (k,2) flat top outline, descriptor frame, centred on the bbox centre
    mass: np.ndarray
    word: np.ndarray
    category: np.ndarray
    prob: np.ndarray
    upright: np.ndarray
    margin: np.ndarray           # (E,) smallest analytic tipping margin of the rest pose, deg
    points: np.ndarray           # (E,N,3) surface samples, descriptor frame, scaled into the unit box
    _trees: dict = field(default_factory=dict, repr=False)

    def __len__(self):
        return len(self.ids)

    @property
    def has_top(self):
        return self.top_area > 0

    def tree(self, e):
        from scipy.spatial import cKDTree
        t = self._trees.get(e)
        if t is None:
            t = self._trees[e] = cKDTree(self.points[e])
        return t

    @classmethod
    def from_entries(cls, name, entries):
        def col(k, dt=None):
            return np.array([e[k] for e in entries], dtype=dt)
        if not entries:
            raise ValueError(f'pool {name!r} has no usable assets')
        return cls(name=name, ids=col('asset_id', object), rest_idx=col('rest_idx', int), quat=col('quat', float),
                   ext=col('ext', float), ctr=col('ctr', float), top_area=col('top_area', float),
                   top_inr=col('top_inr', float), top_h=col('top_h', float), top_slope=col('top_slope', float),
                   top_poly=[e['top_poly'] for e in entries],
                   mass=col('mass', float), word=col('word', object), category=col('category', object),
                   prob=col('prob', float), upright=col('upright', bool), margin=col('margin', float),
                   points=np.stack([e['points'] for e in entries]).astype(np.float32))


def _read_index_csv(path):
    import csv
    with open(path) as f:
        return list(csv.DictReader(f))


def pool_ids(pool='scans', n_per_cat=40, seed=0, categories=TABLETOP_CATS):
    """Asset ids of a named pool: scans (uploads `scan_u_*` are copies and left out), partnet (n_per_cat random
    built assets of each tabletop category), synth, all (the three together). A list is returned as is."""
    if not isinstance(pool, str):
        return [str(a) for a in pool]
    if pool == 'scans':
        return sorted(r['anno_id'] for r in _read_index_csv(SCANS / 'index.csv')
                      if not r['anno_id'].startswith('scan_u_') and (SCANS / f"{r['anno_id']}.npz").exists())
    if pool == 'partnet':
        rows = [r for r in _read_index_csv(ASSETS / 'index.csv') if r.get('status', 'ok') == 'ok']
        rng = np.random.default_rng(seed)
        out = []
        for c in categories:
            ids = sorted(r['anno_id'] for r in rows if r['category'] == c)
            out += [ids[k] for k in sorted(rng.choice(len(ids), min(n_per_cat, len(ids)), replace=False))] if ids else []
        return out
    if pool == 'synth':
        return sorted(p.stem for p in SYNTH.glob('synth_*.npz') if p.stem != 'synth_table')
    if pool == 'all':
        return pool_ids('scans') + pool_ids('partnet', n_per_cat, seed, categories) + pool_ids('synth')
    raise ValueError(f'unknown pool {pool!r} (scans, partnet, synth, all, or a list of ids)')


def _describe_task(asset_id):
    try:
        npz = asset_root(asset_id) / f'{asset_id}.npz'
        return asset_id, npz.stat().st_mtime, describe_asset(asset_id), ''
    except Exception as e:
        return asset_id, 0.0, [], f'{type(e).__name__}: {e}'


_INDEX_MEM = {}


def build_index(pool='scans', workers=8, refresh=False, cache=True, log=_print):
    """ShapeIndex of a pool, cached in data/stackgen/bridge/_index/<pool>.pkl.gz (per asset, keyed on the asset
    file's mtime, so rebuilt assets are re-described). `pool` may be a name (see pool_ids) or a list of ids."""
    ids = pool_ids(pool)
    name = pool if isinstance(pool, str) else 'ids_' + hashlib.sha1(' '.join(ids).encode()).hexdigest()[:12]
    key = (name, tuple(ids))
    if not refresh and key in _INDEX_MEM:
        return _INDEX_MEM[key]
    path = INDEX_DIR / f'{name}.pkl.gz'
    store = {}
    if cache and path.exists() and not refresh:
        try:
            with gzip.open(path, 'rb') as f:
                d = pickle.load(f)
            if d.get('version') == INDEX_VERSION:
                store = d['assets']
        except Exception:
            store = {}
    todo = []
    for a in ids:
        npz = asset_root(a) / f'{a}.npz'
        mt = npz.stat().st_mtime if npz.exists() else -1.0
        if a not in store or store[a][0] != mt:
            todo.append(a)
    if todo:
        t0 = time.time()
        if workers > 1 and len(todo) > 4:
            import multiprocessing as mp
            with mp.get_context('fork').Pool(min(workers, len(todo))) as p:
                res = p.map(_describe_task, todo, chunksize=4)
        else:
            res = [_describe_task(a) for a in todo]
        bad = [(a, err) for a, _, _, err in res if err]
        for a, mt, entries, err in res:
            if not err:
                store[a] = (mt, entries)
        if log:
            log(f'[index] {name}: described {len(todo) - len(bad)} assets in {time.time() - t0:.1f} s'
                + (f', {len(bad)} failed: {bad[:3]}' if bad else ''))
        if cache:
            INDEX_DIR.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f'.{os.getpid()}.tmp')
            with gzip.open(tmp, 'wb', compresslevel=3) as f:
                pickle.dump(dict(version=INDEX_VERSION, assets=store), f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
    entries = [e for a in ids if a in store for e in store[a][1]]
    ix = ShapeIndex.from_entries(name, entries)
    _INDEX_MEM[key] = ix
    return ix


def get_index(pool):
    return pool if isinstance(pool, ShapeIndex) else build_index(pool)


# =================================================================================================
# 4. nearest neighbours

W_FLAT = 1.0          # penalty when the object must carry something and the candidate's flat top is missing / small
TOP_DISC = 0.25       # the flat top must hold a disc of radius TOP_DISC x sqrt(needed area) (a bowl rim cannot)
TOP_SLOPE = 3.0       # deg; a flat top sloping (or as bumpy as keys) more than this on average is penalised /10 deg
CLASS_BONUS = 0.15    # subtracted when the class name maps to the asset's word (0.15 ~ a 16% size mismatch)
W_POSE = 0.1          # penalty for rest poses that tip within 5 deg (0 at >= 5 deg margin)
W_UPRIGHT = 0.1       # penalty for a non-upright rest pose (a mug on its side), except for words in ANY_POSE
ANY_POSE = {'book', 'box', 'block', 'fruit', 'vegetable', 'food', 'toy', 'towel', 'bookend', 'keyboard', 'tool'}
YAW_ALIGN = (0.0, math.pi / 2)    # 0 / 180 and 90 / 270 give the same box; transfer may flip by 180 for variety


@dataclass
class Candidate:
    asset_id: str
    rest_idx: int
    yaw_offset: float            # rad, added to the generated yaw (descriptor x along the box's x, or its y)
    scale: float                 # uniform scale_mult
    distance: float
    entry: int = -1              # row in the ShapeIndex
    size_term: float = 0.0       # RMS log-ratio of the three sides after scaling
    flat_pen: float = 0.0
    bonus: float = 0.0
    word: str = ''


def _need_area(box, needs_flat_top):
    if needs_flat_top is None or needs_flat_top is False:
        return 0.0
    if needs_flat_top is True:
        return 0.25 * float(box[0] * box[1])
    return float(needs_flat_top)


def match(box_size_xyz, class_name=None, needs_flat_top=False, pool='scans', scale_range=(0.5, 2.0), k=10,
          scale_mode='best', w_flat=W_FLAT, class_bonus=CLASS_BONUS, w_pose=W_POSE, w_upright=W_UPRIGHT):
    """Ranked candidates for one generated box.

    box_size_xyz: (sx, sy, sz) in the box's own frame (x along the generated yaw).
    needs_flat_top: False, True (it carries something: needs a flat top of 1/4 its footprint) or an area in m^2
      (e.g. the largest footprint among what it carries).
    scale_mode: 'best' = the uniform scale that minimises the log-ratio mismatch (clipped to scale_range);
      'inside' = the largest scale at which the object fits inside the box.
    distance = RMS(log(box side / (scale x object side))) over the 3 sides, best of the 90-deg yaw alignments
      + w_flat * min(1, relu(log(needed area / top area)) + relu(log(TOP_DISC sqrt(needed area) / top inradius))
                        + relu(top slope - 3 deg) / 10 deg)   (1 without a flat top)
      + w_pose * relu(1 - tipping margin / 5 deg)
      + w_upright * (rest pose not upright and the asset's word not in ANY_POSE) - class_bonus (word match).
    """
    ix = get_index(pool)
    b = np.log(np.maximum(np.asarray(box_size_xyz, float), 1e-4))
    E = np.log(np.maximum(ix.ext, 1e-5))
    lo_s, hi_s = math.log(scale_range[0]), math.log(scale_range[1])
    best_d = np.full(len(ix), np.inf)
    best_ls = np.zeros(len(ix))
    best_off = np.zeros(len(ix))
    for off in YAW_ALIGN:
        e = E[:, [1, 0, 2]] if off else E
        r = b[None] - e
        ls = r.mean(1) if scale_mode == 'best' else r.min(1)
        ls = np.clip(ls, lo_s, hi_s)
        d = np.sqrt(((r - ls[:, None]) ** 2).mean(1))
        better = d < best_d - 1e-12
        best_d = np.where(better, d, best_d)
        best_ls = np.where(better, ls, best_ls)
        best_off = np.where(better, off, best_off)
    s = np.exp(best_ls)
    need = _need_area(box_size_xyz, needs_flat_top)
    flat = np.zeros(len(ix))
    if need > 0:
        A = ix.top_area * s ** 2
        r = ix.top_inr * s
        short = np.maximum(0.0, np.log(need / np.maximum(A, 1e-12))) + \
            np.maximum(0.0, np.log(TOP_DISC * math.sqrt(need) / np.maximum(r, 1e-6))) + \
            np.maximum(0.0, ix.top_slope - TOP_SLOPE) / 10.0
        flat = np.where(A > 0, np.minimum(1.0, short), 1.0)
    pose = w_pose * np.maximum(0.0, 1.0 - ix.margin / 5.0)
    pose = pose + w_upright * (~ix.upright & np.array([w not in ANY_POSE for w in ix.word]))
    words = CLASS_WORDS.get(str(class_name), set()) if class_name is not None else set()
    bonus = np.array([class_bonus if w in words else 0.0 for w in ix.word]) if words else np.zeros(len(ix))
    dist = best_d + w_flat * flat + pose - bonus
    top = np.argsort(dist, kind='stable')[:k]
    return [Candidate(str(ix.ids[e]), int(ix.rest_idx[e]), float(best_off[e]), float(s[e]), float(dist[e]), int(e),
                      float(best_d[e]), float(flat[e]), float(bonus[e]), str(ix.word[e])) for e in top]


def _chamfer(tree_a, A, tree_b, B):
    return float(tree_b.query(A)[0].mean() + tree_a.query(B)[0].mean()) / 2


def match_points(points, pool='scans', k=10, coarse=64, w_aspect=0.5, n_query=1024, seed=0):
    """Rank the pool by Chamfer distance to a point cloud (N,3), z up, any position, yaw and size.

    The cloud is put in the same kind of frame as the index (yaw making its footprint's minimum-area rectangle
    axis-aligned, bbox centred) and scaled per axis into the unit box. The `coarse` entries with the closest
    aspect ratios are compared by symmetric mean nearest-neighbour distance at the 4 yaws 0/90/180/270
    (the frame is defined up to those); distance = Chamfer + w_aspect x RMS log-ratio of the sides after the best
    uniform scale. Returns Candidates (scale = the uniform scale that matches the cloud's size)."""
    from scipy.spatial import cKDTree
    ix = get_index(pool)
    P = np.asarray(points, float)
    if len(P) > n_query:
        P = P[np.random.default_rng(seed).choice(len(P), n_query, replace=False)]
    psi = float(_min_rect_yaw(P[:, :2]))
    P = P @ G.quat_to_mat(G.yaw_quat(psi)).T
    lo, hi = P.min(0), P.max(0)
    ext = np.maximum(hi - lo, 1e-6)
    U = (P - (lo + hi) / 2) / ext
    le = np.log(ext)
    E = np.log(np.maximum(ix.ext, 1e-5))
    asp = np.full(len(ix), np.inf)
    lsc = np.zeros(len(ix))
    offs = np.zeros(len(ix))
    for off in YAW_ALIGN:
        e = E[:, [1, 0, 2]] if off else E
        r = le[None] - e
        ls = r.mean(1)
        d = np.sqrt(((r - ls[:, None]) ** 2).mean(1))
        better = d < asp
        asp, lsc, offs = np.where(better, d, asp), np.where(better, ls, lsc), np.where(better, off, offs)
    cand = np.argsort(asp)[:coarse]
    out = []
    for e in cand:
        Te = ix.tree(int(e))
        best, best_yaw = np.inf, 0.0
        for kq in range(4):
            yaw = kq * math.pi / 2
            c, s_ = math.cos(yaw), math.sin(yaw)
            Q = U.copy()
            # the unit box is symmetric under 90-deg yaws, so rotating the normalised cloud equals normalising
            # the rotated one
            Q[:, :2] = U[:, :2] @ np.array([[c, -s_], [s_, c]]).T
            d = _chamfer(cKDTree(Q), Q, Te, ix.points[e])
            if d < best:
                best, best_yaw = d, yaw
        dist = best + w_aspect * asp[e]
        out.append(Candidate(str(ix.ids[e]), int(ix.rest_idx[e]), float(best_yaw), float(np.exp(lsc[e])), float(dist),
                             int(e), float(asp[e]), 0.0, 0.0, str(ix.word[e])))
    out.sort(key=lambda c: c.distance)
    return out[:k]


# =================================================================================================
# 5. scenes: real objects (or the generated boxes) at the generated poses

TABLE_T = 0.025          # the table is a fixed slab of the outline's bounding rectangle; its top is at z = TABLE_T
TABLE_RGBA = (0.80, 0.68, 0.52, 1.0)
LEVEL_RGBA = [(0.30, 0.47, 0.66, 1), (0.96, 0.52, 0.09, 1), (0.33, 0.64, 0.29, 1), (0.70, 0.47, 0.64, 1)]  # his GIF
BOX_DENSITY = 500.0      # Kevin's box simulation
DROP_GAP = 0.0015        # released this far above the support
HM_CELL = 0.004          # height-map cell for lowering objects (m)
CONFLICT_TOL = 0.001     # an object "lands on a neighbour" if that stops it more than 1 mm above its support
SQUEEZE_DEPTH = 0.005    # his generator accepts 5 mm of overlap between neighbours; we accept the same at the start
                         # (overlap area <= 5 mm x the object's longest side) and let the simulation push them apart
NUDGES = [(0.0, 0.0)] + [(r * math.cos(a), r * math.sin(a)) for r in (0.002, 0.004, 0.007, 0.010, 0.015)
                         for a in np.arange(16) * math.pi / 8]
VARIETY = 0.1            # distance added per earlier use of the same asset in the scene
VARIETY_WINDOW = 0.3     # only candidates within this distance of the best are considered for variety
STAY_M = 0.02            # Kevin's "stayed put": moved less than 2 cm

_REGISTERED = set()


def box_asset(size, density=BOX_DENSITY, prefix='kbox'):
    """Id of an in-memory box asset of the given sizes (registered in this process's sim cache)."""
    sx, sy, sz = [max(round(float(v) * 1e4) / 1e4, 0.002) for v in size]
    aid = f'{prefix}_{sx * 1e4:.0f}_{sy * 1e4:.0f}_{sz * 1e4:.0f}'
    if aid not in _REGISTERED:
        import trimesh
        from .assets import asset_from_pieces
        m = trimesh.creation.box(extents=(sx, sy, sz))
        sim.register_asset(asset_from_pieces(aid, 'Box', [(m.vertices, m.faces)], density=density, n_points=256))
        _REGISTERED.add(aid)
    return aid


def load_scene(src):
    """A generated scene (path or dict, format written by kevin_gen.py) with numpy arrays."""
    d = dict(src) if isinstance(src, dict) else json.loads(Path(src).read_text())
    boxes = np.asarray(d['boxes'], float).reshape(-1, 8)
    names = d.get('classes') or [d['class_names'][int(b[6])] for b in boxes]
    sup = np.asarray(d['supports'], int).reshape(-1)
    lev = d.get('levels')
    if lev is None:
        lev = [0] * len(sup)
        for i, s in enumerate(sup):
            lev[i] = 0 if s < 0 else lev[s] + 1
    for i, s in enumerate(sup):
        if s >= i:
            raise ValueError(f'object {i} rests on {s}, which is not placed before it')
    d.update(boxes=boxes, classes=list(names), supports=sup, levels=np.asarray(lev, int),
             outline=np.asarray(d['table_outline'], float).reshape(-1, 2), path=None if isinstance(src, dict) else str(src))
    return d


def _descendants(sup):
    kids = {i: [] for i in range(len(sup))}
    for i, s in enumerate(sup):
        if s >= 0:
            kids[int(s)].append(i)
    out = {}
    for i in reversed(range(len(sup))):
        out[i] = sorted(set(kids[i]) | {d for k in kids[i] for d in out[k]})
    return out


@dataclass
class Choice:
    asset_id: str
    quat_d: np.ndarray           # canonical -> descriptor frame (rest pose + footprint yaw)
    ctr: np.ndarray              # bbox centre in the descriptor frame (unscaled)
    yaw_offset: float            # added to the generated yaw
    scale: float
    entry: int = -1
    distance: float = float('nan')
    word: str = ''
    rest_idx: int = -1
    alternatives: list = field(default_factory=list)   # further Candidates (repair may swap to them)
    ext: np.ndarray = None       # (3,) bbox sizes in the descriptor frame (unscaled)
    flip: float = 0.0            # the 0 / 180 deg turn added for variety (part of yaw_offset)


def _choice_from(ix, c, flip=0.0):
    e = c.entry
    return Choice(c.asset_id, ix.quat[e].copy(), ix.ctr[e].copy(), c.yaw_offset + flip, c.scale, e, c.distance,
                  c.word, c.rest_idx, ext=ix.ext[e].copy(), flip=flip)


def choose_real(sc, pool='scans', seed=0, variety=VARIETY, scale_range=(0.5, 2.0), scale_mode='best', k=24):
    """One Choice per generated object: nearest neighbours with a variety penalty per earlier use of an asset,
    plus a random 0/180 deg flip (the box looks the same, the object does not)."""
    ix = get_index(pool)
    boxes, sup = sc['boxes'], sc['supports']
    rng = np.random.default_rng(seed)
    uses = {}
    out = [None] * len(boxes)
    for i in sorted(range(len(boxes)), key=lambda i: (sc['levels'][i], i)):
        kids = np.flatnonzero(sup == i)
        need = float((boxes[kids, 3] * boxes[kids, 4]).max()) if len(kids) else False
        cands = match(boxes[i, 3:6], sc['classes'][i], need, ix, scale_range, k=k, scale_mode=scale_mode)
        best = cands[0].distance
        near = [c for c in cands if c.distance <= best + VARIETY_WINDOW]
        noise = rng.random(len(near)) * 1e-3
        j = int(np.argmin([c.distance + variety * uses.get(c.asset_id, 0) + z for c, z in zip(near, noise)]))
        c = near[j]
        uses[c.asset_id] = uses.get(c.asset_id, 0) + 1
        ch = _choice_from(ix, c, math.pi if rng.random() < 0.5 else 0.0)
        ch.alternatives = [a for a in cands if a.asset_id != c.asset_id][:4]
        out[i] = ch
    return out


def choose_boxes(sc):
    return [Choice(box_asset(b[3:6]), np.array([1.0, 0, 0, 0]), np.zeros(3), 0.0, 1.0, word=sc['classes'][i],
                   ext=np.asarray(b[3:6], float)) for i, b in enumerate(sc['boxes'])]


@dataclass
class Layout:
    kind: str                    # 'real' or 'boxes'
    sc: dict                     # the generated scene (load_scene)
    choices: list                # Choice per object
    poses: np.ndarray            # (n,7) start poses of the objects
    table_id: str
    table_pose: np.ndarray       # (7,)
    nudge: np.ndarray            # (n,) m moved sideways to clear a neighbour
    conflict: np.ndarray         # (n,) bool: could not clear its neighbours; rests on them
    lift: np.ndarray             # (n,) m lifted out of penetration after placing
    squeezed: np.ndarray = None  # (n,) bool: starts overlapping a neighbour by a few mm (as his boxes may)
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.choices)

    def placements(self):
        out = [sim.Placement(self.table_id, self.table_pose[:3], self.table_pose[3:], 1.0, fixed=True)]
        for c, p in zip(self.choices, self.poses):
            out.append(sim.Placement(c.asset_id, p[:3], p[3:], c.scale))
        return out


def _table(sc):
    lo, hi = sc['outline'].min(0), sc['outline'].max(0)
    tid = box_asset((hi[0] - lo[0], hi[1] - lo[1], TABLE_T), density=1000.0, prefix='ktable')
    return tid, np.r_[(lo + hi) / 2, TABLE_T / 2, 1.0, 0, 0, 0]


def _hmap(lo, hi, margin):
    from .planner import HeightMap
    return HeightMap(lo[0] - margin, hi[0] + margin, lo[1] - margin, hi[1] + margin, HM_CELL)


def _object_pose(box, ch, dxy=(0.0, 0.0), dyaw=0.0):
    yaw = float(box[7]) + ch.yaw_offset + dyaw
    q = G.quat_mul(G.yaw_quat(yaw), ch.quat_d)
    xy = np.asarray(box[:2], float) + np.asarray(dxy, float) - G.rot2(yaw) @ (ch.scale * ch.ctr[:2])
    return xy, q


def _overlap_area(hm, asset_id, q, s, x, y, z, tol=CONFLICT_TOL):
    """m^2 of height-map columns in which the structure reaches above the object's underside (object at x, y, z)."""
    from .planner import world_planes, zrange
    cells = set()
    for A, b, V in world_planes(asset_id, np.r_[x, y, z, q], s):
        c = hm._cells(V.min(0), V.max(0))
        if c is None:
            continue
        I, J, X, Y = c
        zlo, _, ok = zrange(A, b, X, Y)
        hit = ok & (hm.top[I, J] > zlo + tol)
        cells.update(zip(I[hit].tolist(), J[hit].tolist()))
    return len(cells) * hm.cell ** 2


def _drop_one(asset_id, q, s, xy, hm_sup, hm_all, side):
    """(z, nudge, state) with state 0 = clear, 1 = squeezed (starts overlapping a neighbour by about <= 5 mm, as
    his generator allows), 2 = rests on a neighbour. Lowered onto the support's map; if a neighbour stops it
    first, sideways nudges up to 1.5 cm are tried; then the nudge with the least overlap if that is small."""
    best = (np.inf, None, None)
    for dx, dy in NUDGES:
        zs = hm_sup.exact_drop(asset_id, q, s, xy[0] + dx, xy[1] + dy)
        za = hm_all.exact_drop(asset_id, q, s, xy[0] + dx, xy[1] + dy)
        if za <= zs + CONFLICT_TOL:
            return zs, np.array([dx, dy]), 0
        a = _overlap_area(hm_all, asset_id, q, s, xy[0] + dx, xy[1] + dy, zs)
        if a < best[0]:
            best = (a, zs, np.array([dx, dy]))
    if best[0] <= SQUEEZE_DEPTH * side:
        return best[1], best[2], 1
    return hm_all.exact_drop(asset_id, q, s, xy[0], xy[1]), np.zeros(2), 2


def place(sc, choices, kind='real', dxy=None, dyaw=None, fixed_poses=None, only=None):
    """Lower every object onto its support, bottom-up (level, then generation order), at the generated xy and
    yaw: the real object's own height decides where the next level sits. An object that a neighbour (not its
    support) would stop first is nudged sideways by up to 1.5 cm; failing that it rests on the neighbour
    (`conflict`). dxy / dyaw: per-object offsets (repair). fixed_poses + only: re-place only the objects in `only`
    and keep the rest at fixed_poses."""
    boxes, sup = sc['boxes'], sc['supports']
    n = len(boxes)
    table_id, table_pose = _table(sc)
    lo = np.minimum(sc['outline'].min(0), boxes[:, :2].min(0)) if n else sc['outline'].min(0)
    hi = np.maximum(sc['outline'].max(0), boxes[:, :2].max(0)) if n else sc['outline'].max(0)
    margin = 0.4 + (float(np.max(boxes[:, 3:5])) if n else 0.0)
    hm_all = _hmap(lo, hi, margin)
    hm_all.add_object(table_id, table_pose, 1.0)
    hm_sup = {-1: hm_all.copy()}
    poses = np.zeros((n, 7)) if fixed_poses is None else np.array(fixed_poses, float)
    nudge = np.zeros(n)
    conflict = np.zeros(n, bool)
    squeezed = np.zeros(n, bool)
    dxy = np.zeros((n, 2)) if dxy is None else np.asarray(dxy, float)
    dyaw = np.zeros(n) if dyaw is None else np.asarray(dyaw, float)
    has_kids = set(int(s) for s in sup if s >= 0)
    order = sorted(range(n), key=lambda i: (sc['levels'][i], i))
    movable = set(range(n)) if only is None else set(only)

    def add(i):
        hm_all.add_object(choices[i].asset_id, poses[i], choices[i].scale)
        if i in has_kids:
            h = _hmap(lo, hi, margin)
            h.add_object(choices[i].asset_id, poses[i], choices[i].scale)
            hm_sup[i] = h

    for i in order:                             # objects kept where they are come first (repair)
        if i not in movable:
            add(i)
    for i in order:
        if i not in movable:
            continue
        ch = choices[i]
        xy, q = _object_pose(boxes[i], ch, dxy[i], dyaw[i])
        side = ch.scale * float(np.max(ch.ext[:2]))
        z, d, st = _drop_one(ch.asset_id, q, ch.scale, xy, hm_sup[int(sup[i])], hm_all, side)
        poses[i] = np.r_[xy + d, z + DROP_GAP, q]
        nudge[i], squeezed[i], conflict[i] = float(np.linalg.norm(d)), st == 1, st == 2
        add(i)
    return Layout(kind, sc, list(choices), poses, table_id, table_pose, nudge, conflict, np.zeros(n), squeezed)


def build_scene(layout, depenetrate=True, tol=0.002, max_iter=6):
    """sim.Scene of a layout (placement 0 is the table, object i is placement i + 1). An object still sinking into
    its own support by more than `tol` (height-map resolution) is lifted, with everything it carries; the lift is
    added to layout.lift. Overlaps with neighbours (squeezed objects) are left to the simulation, as in his drop."""
    scene = sim.Scene(layout.placements())
    _paint(scene, 0, TABLE_RGBA)
    if layout.kind == 'boxes':
        for i, lv in enumerate(layout.sc['levels']):
            _paint(scene, i + 1, LEVEL_RGBA[min(int(lv), 3)])
    if depenetrate:
        desc = _descendants(layout.sc['supports'])
        for _ in range(max_iter):
            c = scene.contacts()
            bad = c.dist < -tol
            if not bad.any():
                break
            lift = np.zeros(layout.n)
            for a, b, d, nrm in zip(c.a[bad], c.b[bad], c.dist[bad], c.normal_world[bad]):
                if abs(nrm[2]) < 0.5:           # side contact (a squeezed neighbour): the simulation resolves it
                    continue
                lo_, hi_ = int(a) - 1, int(b) - 1   # placement 0 (the table) -> -1
                for k, other in ((hi_, lo_), (lo_, hi_)):
                    if k >= 0 and int(layout.sc['supports'][k]) == other:
                        lift[k] = max(lift[k], -float(d) + 0.001)
            if not lift.any():
                break
            tot = lift.copy()
            for k in np.flatnonzero(lift):
                for ch in desc[k]:
                    tot[ch] = max(tot[ch], lift[k])
            layout.poses[:, 2] += tot
            layout.lift += tot
            P = scene.poses()
            P[1:] = layout.poses
            scene.set_poses(P)
    return scene


def _paint(scene, k, rgba):
    m = scene.model
    m.geom_rgba[m.geom_bodyid == m.body(f'obj{k}').id] = rgba


def transfer(scene_json, pool='scans', seed=0, variety=VARIETY, scale_range=(0.5, 2.0), scale_mode='best'):
    """Generated scene -> sim.Scene with the matched real objects lowered onto their supports. The Layout
    (choices, start poses, nudges) is attached as `scene.layout`."""
    sc = load_scene(scene_json)
    lay = place(sc, choose_real(sc, pool, seed, variety, scale_range, scale_mode), 'real')
    scene = build_scene(lay)
    scene.layout = lay
    return scene


def box_scene(scene_json):
    """The control: the generated boxes themselves (density 500 like his box simulation), placed by the same code."""
    sc = load_scene(scene_json)
    lay = place(sc, choose_boxes(sc), 'boxes')
    scene = build_scene(lay)
    scene.layout = lay
    return scene


# =================================================================================================
# 6. physics verdict

def _nanmean(x):
    x = np.asarray(x, float)
    return float(x.mean()) if x.size else float('nan')


def stack_subscene(layout, poses, objs):
    """Scene of the table and the given objects at `poses` (n,7), for a tilt test of the stacks alone."""
    pl = [sim.Placement(layout.table_id, layout.table_pose[:3], layout.table_pose[3:], 1.0, fixed=True)]
    pl += [sim.Placement(layout.choices[i].asset_id, poses[i, :3], poses[i, 3:], layout.choices[i].scale) for i in objs]
    sc = sim.Scene(pl)
    _paint(sc, 0, TABLE_RGBA)
    return sc


def verdict(scene, layout, tilt=True, stack_tilt=True, settle_max=4.0, settle_min=2.0, tilt_iters=4, log=None):
    """Settle the scene (at least 2 s, like his 2 s box drop) and score it.

    stayed_put: share of objects whose COM moved < 2 cm (his rule); stacked_stayed_put: the same over objects
    generated on another object; on_support: share still resting on the intended support (support_graph: >= 5%
    of its weight carried by it; the table for level 0); min_tilt: smallest critical tilt over 8 directions of the
    whole settled scene (sim.tilt_test, 2.8 deg brackets, capped at 45); stack_min_tilt: the same for a scene
    of only the stacked objects and what they rest on (settled poses)."""
    t0 = time.time()
    sup = np.asarray(layout.sc['supports'])
    n = layout.n
    P0 = scene.poses()
    res = scene.settle(max_time=settle_max, min_time=settle_min)
    P1 = scene.poses()
    disp = res.disp[1:] if np.isfinite(res.disp).all() else np.full(n, np.inf)
    stayed = disp < STAY_M
    S = scene.support_graph() if not res.blew_up else np.zeros((n + 1, n + 2), bool)
    col = np.where(sup >= 0, sup + 1, 0)
    on_sup = S[np.arange(1, n + 1), col]
    stacked = sup >= 0
    ok = stayed & on_sup
    m = dict(objects=int(n), stacked=int(stacked.sum()), stayed_put=_nanmean(stayed),
             stacked_stayed_put=_nanmean(stayed[stacked]), on_support=_nanmean(on_sup),
             stacked_on_support=_nanmean(on_sup[stacked]), ok=_nanmean(ok), rested=bool(res.rested),
             blew_up=bool(res.blew_up), blowup_reason=res.reason, settle_time=float(res.sim_time),
             overflow=_overflowed(scene),
             nudged=int((layout.nudge > 0).sum()), conflicts=int(layout.conflict.sum()),
             squeezed=int(layout.squeezed.sum()) if layout.squeezed is not None else 0,
             lifted=int((layout.lift > 1e-6).sum()), max_lift=float(layout.lift.max()) if n else 0.0)
    per = dict(disp=disp.tolist(), stayed=stayed.tolist(), on_support=on_sup.tolist(), ok=ok.tolist(),
               supports_after=[[int(j) - 1 for j in np.flatnonzero(S[i + 1])] for i in range(n)],
               start=P0[1:].tolist(), final=P1[1:].tolist())
    if tilt and not res.blew_up:
        tr = scene.tilt_test(n_dirs=8, max_deg=45.0, iters=tilt_iters)
        m.update(min_tilt=float(tr.crit_deg.min()), tilt_deg=tr.crit_deg.tolist(),
                 tilt_first_obj=[int(o) - 1 for o in tr.first_obj], tilt_mode=[str(x) for x in tr.mode])
        scene.set_poses(P1)
        m['overflow'] = m['overflow'] or _overflowed(scene)
    else:
        m.update(min_tilt=float('nan'))
    m['stack_min_tilt'] = float('nan')
    if stack_tilt and stacked.any() and not res.blew_up:
        objs = sorted(set(np.flatnonzero(stacked).tolist()) | {int(a) for i in np.flatnonzero(stacked)
                                                                for a in _ancestors(sup, i)})
        ss = stack_subscene(layout, P1[1:], objs)
        ss.settle(max_time=1.0)
        tr = ss.tilt_test(n_dirs=8, max_deg=45.0, iters=tilt_iters)
        m.update(stack_min_tilt=float(tr.crit_deg.min()), stack_tilt_deg=tr.crit_deg.tolist(), stack_objects=len(objs))
        ss.close()
    m['wall'] = time.time() - t0
    if log:
        log(f"[verdict] {layout.kind}: stayed {m['stayed_put']:.2f}, stacked stayed {m['stacked_stayed_put']:.2f}, "
            f"on support {m['on_support']:.2f}, min tilt {m['min_tilt']:.1f}, stacks {m['stack_min_tilt']:.1f} "
            f"({m['wall']:.0f} s)")
    return m, per


def _ancestors(sup, i):
    out = []
    s = int(sup[i])
    while s >= 0:
        out.append(s)
        s = int(sup[s])
    return out


# =================================================================================================
# 7. repair: local search for objects that fell or slid

def _world_box(asset_id, pose, s):
    from .planner import world_planes
    V = np.concatenate([v for _, _, v in world_planes(asset_id, pose, s)])
    return V.min(0), V.max(0)


def _pose_yaw(ch, pose):
    """Yaw about z of a pose relative to the choice's descriptor frame."""
    Rz = G.quat_to_mat(pose[3:]) @ G.quat_to_mat(ch.quat_d).T
    return math.atan2(Rz[1, 0], Rz[0, 0])


def _top_centre_world(layout, j, pose, ix=None):
    """World xy of the middle of object j's flat top (its bbox centre if it has none or no index is given)."""
    ch = layout.choices[j]
    c = ch.ctr[:2].copy()
    if ix is not None and ch.entry >= 0 and len(ix.top_poly[ch.entry]) >= 3:
        c = c + G.poly_centroid(ix.top_poly[ch.entry])
    return np.asarray(pose[:2]) + G.rot2(_pose_yaw(ch, pose)) @ (ch.scale * c)


def _repair_moves(layout, i, poses, ix=None, alternatives=2):
    """Candidate changes (dx, dy, dyaw, alternative Candidate or None) for object i, small first."""
    sup = int(layout.sc['supports'][i])
    xy = _top_centre_world(layout, i, poses[i])
    moves = []
    v = np.zeros(2)
    if sup >= 0:
        v = _top_centre_world(layout, sup, poses[sup], ix) - xy
        moves += [(f * v[0], f * v[1], 0.0, None) for f in (0.3, 0.6, 1.0) if np.linalg.norm(v) > 0.005]
    for r in (0.01, 0.02, 0.04):
        moves += [(r * math.cos(a), r * math.sin(a), 0.0, None) for a in np.arange(8) * math.pi / 4]
    moves += [(0.0, 0.0, math.radians(d), None) for d in (15, -15, 45, -45, 90)]
    if sup >= 0 and np.linalg.norm(v) > 0.005:
        moves.append((0.6 * v[0], 0.6 * v[1], math.pi / 2, None))
    for alt in (layout.choices[i].alternatives[:alternatives] if ix is not None else []):
        moves.append((0.0, 0.0, 0.0, alt))
        if sup >= 0 and np.linalg.norm(v) > 0.005:
            moves.append((0.6 * v[0], 0.6 * v[1], 0.0, alt))
    return moves


def _local_check(layout, lay2, i, group, good, settle_time=2.0):
    """Settle a small scene: the table, object i with what it carries and what it rests on, and its neighbours.
    Objects that already passed (or were repaired) are free, failed ones are fixed obstacles. Passes when no free
    object moves >= 2 cm and i and what it carries rest on their intended supports."""
    sup = lay2.sc['supports']
    lo, hi = None, None
    for k in group:
        a, b = _world_box(lay2.choices[k].asset_id, lay2.poses[k], lay2.choices[k].scale)
        lo = a if lo is None else np.minimum(lo, a)
        hi = b if hi is None else np.maximum(hi, b)
    lo, hi = lo - 0.03, hi + 0.03
    loc = set(group)
    for k in range(lay2.n):
        if k in loc:
            continue
        a, b = _world_box(lay2.choices[k].asset_id, lay2.poses[k], lay2.choices[k].scale)
        if (a <= hi).all() and (b >= lo).all():
            loc.add(k)
    for k in list(loc):
        loc.update(_ancestors(sup, k))
    loc = sorted(loc)
    free = [k for k in loc if k in group or k in good]
    pl = [sim.Placement(lay2.table_id, lay2.table_pose[:3], lay2.table_pose[3:], 1.0, fixed=True)]
    pl += [sim.Placement(lay2.choices[k].asset_id, lay2.poses[k, :3], lay2.poses[k, 3:], lay2.choices[k].scale,
                         fixed=k not in free) for k in loc]
    sc = sim.Scene(pl)
    res = sc.settle(max_time=settle_time + 0.5, min_time=settle_time)
    if res.blew_up:
        return False, np.inf
    pos = {k: j + 1 for j, k in enumerate(loc)}
    S = sc.support_graph()
    disp = res.disp
    ok = all(disp[pos[k]] < STAY_M for k in free)
    for k in group:
        s_ = int(sup[k])
        ok = ok and bool(S[pos[k], 0 if s_ < 0 else pos[s_]])
    return ok, float(disp[pos[i]])


def repair(layout, per, ix=None, max_objects=40, max_moves=40, log=None):
    """Re-place objects that fell or slid (moved >= 2 cm or left their intended support), lowest level first:
    pull toward the middle of the support's flat top, shift 1-4 cm in 8 directions, turn 15-90 deg, or swap to
    one of the next two matched objects (needs the ShapeIndex `ix`). Each change re-places the object and what it
    carries and is checked in a small local simulation; the first change that passes is kept.
    Returns (new Layout, log rows)."""
    sc = layout.sc
    n = layout.n
    sup = sc['supports']
    desc = _descendants(sup)
    order = sorted(range(n), key=lambda i: (sc['levels'][i], i))
    failed = [i for i in order if not per['ok'][i]]
    good = {i for i in range(n) if per['ok'][i]}
    cur = Layout(layout.kind, sc, list(layout.choices), layout.poses.copy(), layout.table_id, layout.table_pose,
                 layout.nudge.copy(), layout.conflict.copy(), layout.lift.copy(),
                 None if layout.squeezed is None else layout.squeezed.copy())
    dxy = np.zeros((n, 2))
    dyaw = np.zeros(n)
    rows = []
    for i in failed[:max_objects]:
        t0 = time.time()
        group = [i] + desc[i]
        found = None
        moves = _repair_moves(cur, i, cur.poses, ix)[:max_moves]
        for k, (dx, dy, dz_yaw, alt) in enumerate(moves):
            ch = list(cur.choices)
            if alt is not None:
                ch[i] = _choice_from(ix, alt, cur.choices[i].flip)
            d2, y2 = dxy.copy(), dyaw.copy()
            c0 = np.asarray(sc['boxes'][i, :2], float) + dxy[i]
            for g in group:                     # what it carries moves with it (rigidly about its box centre)
                p = np.asarray(sc['boxes'][g, :2], float) + dxy[g]
                p2 = c0 + G.rot2(dz_yaw) @ (p - c0) + np.array([dx, dy])
                d2[g] = p2 - np.asarray(sc['boxes'][g, :2], float)
                y2[g] += dz_yaw
            lay2 = place(sc, ch, cur.kind, dxy=d2, dyaw=y2, fixed_poses=cur.poses, only=set(group))
            if lay2.conflict[group].any():
                continue
            ok, d_i = _local_check(lay2, lay2, i, group, good)
            if ok:
                found = (k, dx, dy, dz_yaw, alt, lay2, d2, y2)
                break
        row = dict(obj=int(i), cls=sc['classes'][i], level=int(sc['levels'][i]), tried=len(moves),
                   wall=time.time() - t0)
        if found:
            k, dx, dy, dz_yaw, alt, lay2, d2, y2 = found
            cur.choices, cur.poses = lay2.choices, lay2.poses
            for g in group:
                cur.nudge[g], cur.conflict[g] = lay2.nudge[g], lay2.conflict[g]
                if cur.squeezed is not None:
                    cur.squeezed[g] = lay2.squeezed[g]
            dxy, dyaw = d2, y2
            good.update(group)
            row.update(fixed=True, move=k, dxy=[float(dx), float(dy)], dyaw_deg=math.degrees(dz_yaw),
                       swapped_to=alt.asset_id if alt is not None else '')
        else:
            row.update(fixed=False)
        rows.append(row)
        if log:
            log(f"[repair] obj {i} ({sc['classes'][i]}, level {sc['levels'][i]}): "
                + (f"move {row['move']} {row['dxy'][0]*100:+.1f},{row['dxy'][1]*100:+.1f} cm "
                   f"{row['dyaw_deg']:+.0f} deg {row['swapped_to']}" if row['fixed'] else 'no local fix')
                + f" ({row['wall']:.1f} s)")
    cur.lift = np.zeros(n)
    cur.meta = dict(dxy=dxy.tolist(), dyaw=dyaw.tolist())
    return cur, rows


# =================================================================================================
# 8. pictures

def table_camera(sc, azimuth=135.0, elevation=-40.0, zoom=1.0):
    lo, hi = sc['outline'].min(0), sc['outline'].max(0)
    c = (lo + hi) / 2
    r = 0.5 * float(np.hypot(*(hi - lo)))
    return dict(lookat=[float(c[0]), float(c[1]), TABLE_T + 0.05], distance=zoom * 0.85 * r / math.tan(math.radians(22.5)),
                azimuth=azimuth, elevation=elevation)


def _label(img, text, size=18):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:
        font = ImageFont.load_default()
    w = d.textlength(text, font=font)
    d.rectangle([0, 0, w + 12, size + 10], fill=(255, 255, 255))
    d.text((6, 4), text, fill=(0, 0, 0), font=font)
    return np.asarray(im)


def save_turntable(scene, sc, path, n_frames=36, size=(480, 360)):
    from PIL import Image
    frames = [scene.render(width=size[0], height=size[1], camera=table_camera(sc, 135.0 + k * 360.0 / n_frames))
              for k in range(n_frames)]
    pal = Image.fromarray(np.concatenate([frames[0], frames[len(frames) // 2]], 1)).quantize(
        colors=192, method=Image.Quantize.MEDIANCUT)
    ims = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=110, loop=0, optimize=False, disposal=1)


# =================================================================================================
# 9. one scene end to end, many scenes, summary table

RENDER_W, RENDER_H = 960, 720
DEFAULT_TABLES = (5, 7, 0, 1, 2, 3, 4, 6)     # held-out table outlines of v5_scales.pt; his GIFs used 5, 7, 0


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def _write_json(path, d):
    tmp = Path(path).with_suffix('.tmp')
    tmp.write_text(json.dumps(d, indent=1, default=_json_default, allow_nan=True))
    os.replace(tmp, path)


def _kevin_metrics(sc):
    k = sc.get('kevin_stayed_put')
    if k is None:
        return None
    k = np.asarray(k, bool)
    st = np.asarray(sc['supports']) >= 0
    return dict(objects=len(k), stacked=int(st.sum()), stayed_put=_nanmean(k), stacked_stayed_put=_nanmean(k[st]))


def _choice_row(ch):
    return dict(asset_id=ch.asset_id, word=ch.word, rest_idx=int(ch.rest_idx), scale=float(ch.scale),
                yaw_offset_deg=math.degrees(ch.yaw_offset), distance=float(ch.distance),
                size=(None if ch.ext is None else (np.asarray(ch.ext) * ch.scale).tolist()))


def run_transfer(scene_path, pool='scans', name=None, seed=0, variety=VARIETY, scale_mode='best',
                 scale_range=(0.5, 2.0), do_repair=True, tilt=True, render=True, out_root=BRIDGE, log=_print):
    """Boxes and real shapes for one generated scene: settle, support check, tilt test, repair, pictures.
    Writes <out_root>/<name>/{scene.json, result.json, boxes.png, real.png, side_by_side.png, turntable.gif}."""
    t_start = time.time()
    raw = json.loads(Path(scene_path).read_text())
    sc = load_scene(raw)
    name = name or f'{Path(scene_path).stem}_{pool if isinstance(pool, str) else "custom"}'
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / 'scene.json', raw)
    ix = get_index(pool)
    cam = table_camera(sc)
    W, H = RENDER_W, RENDER_H
    say = (lambda m: log(f'[{name}] {m}')) if log else None
    imgs = {}

    bl = place(sc, choose_boxes(sc), 'boxes')
    bs = build_scene(bl)
    if render:
        imgs['boxes'] = bs.render(out / 'boxes.png', W, H, camera=cam, geoms='collision')
    mb, pb = verdict(bs, bl, tilt=tilt, log=say)
    bs.close()

    rl = place(sc, choose_real(sc, ix, seed, variety, scale_range, scale_mode), 'real')
    rs = build_scene(rl)
    if render:
        imgs['placed'] = rs.render(None, W, H, camera=cam)
    mr, pr = verdict(rs, rl, tilt=tilt, log=say)
    if render:
        imgs['real'] = rs.render(out / 'real.png', W, H, camera=cam)
        save_turntable(rs, sc, out / 'turntable.gif')
    rs.close()

    mf, pf, rows, fl = None, None, [], None
    if do_repair:
        if all(pr['ok']):
            mf, pf, fl = dict(mr), pr, rl
        else:
            fl, rows = repair(rl, pr, ix, log=say)
            fs = build_scene(fl)
            mf, pf = verdict(fs, fl, tilt=tilt, log=say)
            if render:
                imgs['repaired'] = fs.render(out / 'repaired.png', W, H, camera=cam)
            fs.close()
        before, after = np.asarray(pr['ok']), np.asarray(pf['ok'])
        mf.update(rescued=int((~before & after).sum()), failed_before=int((~before).sum()),
                  broken=int((before & ~after).sum()), repair_tries=sum(r['tried'] for r in rows),
                  repair_wall=sum(r['wall'] for r in rows))
    if render:
        from PIL import Image
        texts = [(imgs['boxes'], f"generated boxes: {mb['stayed_put']:.0%} stayed put"),
                 (imgs['placed'], 'real shapes as placed'),
                 (imgs['real'], f"real shapes settled: {mr['stayed_put']:.0%} stayed put, "
                                f"{mr['on_support']:.0%} on support")]
        if 'repaired' in imgs:
            texts.append((imgs['repaired'], f"after repair: {mf['stayed_put']:.0%} stayed put, "
                                            f"{mf['on_support']:.0%} on support"))
        small = [_label(np.asarray(Image.fromarray(p).resize((W // 2, H // 2), Image.LANCZOS)), t, 16)
                 for p, t in texts]
        if len(small) == 4:
            grid = np.concatenate([np.concatenate(small[:2], 1), np.concatenate(small[2:], 1)], 0)
        else:
            grid = np.concatenate(small, 1)
        Image.fromarray(grid).save(out / 'side_by_side.png')

    objects = []
    kv = sc.get('kevin_stayed_put')
    for i in range(sc['boxes'].shape[0]):
        row = dict(i=i, cls=sc['classes'][i], support=int(sc['supports'][i]), level=int(sc['levels'][i]),
                   box=sc['boxes'][i].tolist(), kevin_stayed=None if kv is None else bool(kv[i]),
                   box_disp=pb['disp'][i], box_ok=pb['ok'][i],
                   real=_choice_row(rl.choices[i]), nudge=float(rl.nudge[i]), squeezed=bool(rl.squeezed[i]),
                   conflict=bool(rl.conflict[i]), lift=float(rl.lift[i]),
                   real_bottom_dz=float(rl.poses[i, 2] - TABLE_T - DROP_GAP - sc['boxes'][i, 2]),
                   real_disp=pr['disp'][i], real_stayed=pr['stayed'][i], real_on_support=pr['on_support'][i],
                   real_ok=pr['ok'][i], real_supports_after=pr['supports_after'][i],
                   real_start=pr['start'][i], real_final=pr['final'][i])
        if pf is not None:
            row.update(repaired=_choice_row(fl.choices[i]), repaired_disp=pf['disp'][i], repaired_ok=pf['ok'][i],
                       repaired_start=pf['start'][i])
        objects.append(row)
    res = dict(name=name, scene=str(scene_path), pool=pool if isinstance(pool, str) else ix.name, seed=seed,
               variety=variety, scale_mode=scale_mode, scale_range=list(scale_range), index_entries=len(ix),
               table_size=(sc['outline'].max(0) - sc['outline'].min(0)).tolist(), table_thickness=TABLE_T,
               kevin=_kevin_metrics(sc), boxes=mb, real=mr, repaired=mf, repair_log=rows,
               distinct_assets=len({c.asset_id for c in rl.choices}), objects=objects,
               wall=time.time() - t_start)
    _write_json(out / 'result.json', res)
    if log:
        log(f"[{name}] done in {res['wall']:.0f} s -> {out}")
    return res


def _transfer_task(args):
    path, kw = args
    try:
        r = run_transfer(path, **kw)
        return str(path), r['name'], ''
    except Exception:
        return str(path), '', traceback.format_exc()


def transfer_many(paths, pool='scans', name=None, workers=6, log=_print, **kw):
    """run_transfer over several scenes in up to `workers` processes (the index is built first and shared)."""
    paths = [Path(p) for p in paths]
    build_index(pool, workers=min(workers, 8), log=log)
    jobs = []
    for p in paths:
        nm = name if (name and len(paths) == 1) else (f'{name}_{p.stem}' if name else None)
        jobs.append((p, dict(kw, pool=pool, name=nm, log=log)))
    out = []
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(workers, len(jobs)), maxtasksperchild=1) as pl:
            for r in pl.imap_unordered(_transfer_task, jobs):
                out.append(r)
                if r[2]:
                    log(f'[transfer] {r[0]} FAILED\n{r[2]}')
    else:
        for j in jobs:
            r = _transfer_task(j)
            out.append(r)
            if r[2]:
                log(f'[transfer] {r[0]} FAILED\n{r[2]}')
    return out


EVAL_COLS = [('stayed_put', 'stayed put'), ('stacked_stayed_put', 'stacked stayed put'),
             ('on_support', 'on intended support'), ('stacked_on_support', 'stacked on support'),
             ('min_tilt', 'min tilt (deg)'), ('stack_min_tilt', 'stacks min tilt (deg)')]


def _fmt(v, pct):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '-'
    return f'{v:.0%}' if pct else f'{v:.1f}'


def eval_results(patterns, log=_print):
    """Markdown tables over result.json files (paths, directories or globs): one row per scene and condition, then
    totals (object-weighted shares; tilt angles as medians over scenes). Returns (markdown, summary dict)."""
    files = []
    for pat in patterns:
        hits = sorted(glob.glob(str(pat))) or [str(pat)]
        for h in hits:
            p = Path(h)
            p = p / 'result.json' if p.is_dir() else p
            if p.name == 'result.json' and p.exists():
                files.append(p)
    res = [json.loads(p.read_text()) for p in dict.fromkeys(files)]
    if not res:
        raise SystemExit(f'no result.json under {patterns}')
    conds = [('kevin', 'his box sim'), ('boxes', 'boxes (ours)'), ('real', 'real shapes'), ('repaired', 'after repair')]
    lines = ['| scene | pool | objects | stacked | condition | ' + ' | '.join(c for _, c in EVAL_COLS) + ' |',
             '|' + '---|' * (5 + len(EVAL_COLS))]
    tot = {c: dict(n=0, st=0, stayed=0.0, st_stayed=0.0, on=0.0, st_on=0.0, tilt=[], stilt=[]) for c, _ in conds}
    for r in res:
        for c, cname in conds:
            m = r.get(c)
            if not m:
                continue
            vals = [_fmt(m.get(k), 'tilt' not in k) for k, _ in EVAL_COLS]
            lines.append(f"| {r['name']} | {r['pool'] if isinstance(r['pool'], str) else 'ids'} | {m['objects']} | "
                         f"{m['stacked']} | {cname} | " + ' | '.join(vals) + ' |')
            t = tot[c]
            n, st = m['objects'], m['stacked']
            t['n'] += n
            t['st'] += st
            t['stayed'] += m['stayed_put'] * n
            if st:
                t['st_stayed'] += m['stacked_stayed_put'] * st
            if 'on_support' in m:
                t['on'] += m['on_support'] * n
                if st:
                    t['st_on'] += m['stacked_on_support'] * st
            if np.isfinite(m.get('min_tilt', float('nan'))):
                t['tilt'].append(m['min_tilt'])
            if np.isfinite(m.get('stack_min_tilt', float('nan'))):
                t['stilt'].append(m['stack_min_tilt'])
    summary = {}
    lines += ['', '| condition | scenes | objects | stacked | stayed put | stacked stayed put | on intended support | '
                  'stacked on support | median min tilt | median stacks min tilt |', '|' + '---|' * 10]
    for c, cname in conds:
        t = tot[c]
        if not t['n']:
            continue
        has_on = c != 'kevin'
        s = dict(objects=t['n'], stacked=t['st'], stayed_put=t['stayed'] / t['n'],
                 stacked_stayed_put=t['st_stayed'] / t['st'] if t['st'] else float('nan'),
                 on_support=t['on'] / t['n'] if has_on else float('nan'),
                 stacked_on_support=t['st_on'] / t['st'] if (has_on and t['st']) else float('nan'),
                 median_min_tilt=float(np.median(t['tilt'])) if t['tilt'] else float('nan'),
                 median_stack_min_tilt=float(np.median(t['stilt'])) if t['stilt'] else float('nan'))
        summary[c] = s
        nsc = sum(1 for r in res if r.get(c))
        lines.append(f"| {cname} | {nsc} | {s['objects']} | {s['stacked']} | {_fmt(s['stayed_put'], 1)} | "
                     f"{_fmt(s['stacked_stayed_put'], 1)} | {_fmt(s['on_support'], 1)} | "
                     f"{_fmt(s['stacked_on_support'], 1)} | {_fmt(s['median_min_tilt'], 0)} | "
                     f"{_fmt(s['median_stack_min_tilt'], 0)} |")
    rep = [r['repaired'] for r in res if r.get('repaired') and 'rescued' in r['repaired']]
    if rep:
        lines += ['', f"Repair: {sum(m['rescued'] for m in rep)} of {sum(m['failed_before'] for m in rep)} failed "
                      f"objects rescued, {sum(m['broken'] for m in rep)} that stood before now fail, "
                      f"{sum(m['repair_tries'] for m in rep)} local simulations."]
        summary['repair'] = dict(rescued=sum(m['rescued'] for m in rep), failed_before=sum(m['failed_before'] for m in rep),
                                 broken=sum(m['broken'] for m in rep))
    md = '\n'.join(lines)
    if log:
        log(md)
    return md, summary


# =================================================================================================
# 10. command line

def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m stackgen.bridge', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('extract', help="copy Kevin's files from his branch and write kevin_gen.py")
    a.add_argument('--force', action='store_true')
    a = sub.add_parser('generate', help="run Kevin's generator, one scene JSON per (table, seed)")
    a.add_argument('--tables', type=int, default=3, help='number of held-out tables (taken from 5, 7, 0, 1, ...)')
    a.add_argument('--table-ids', type=int, nargs='*', default=None, help='explicit table outline indices (0-7)')
    a.add_argument('--objects', type=int, default=50)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--seeds', type=int, nargs='*', default=None)
    a.add_argument('--arm', default='nudge1', choices=['random', 'flow', 'nudge1', 'nudge2', 'nudge2_all'])
    a.add_argument('--workers', type=int, default=6)
    a.add_argument('--out', default=str(SCENES))
    a = sub.add_parser('index', help='build / refresh the shape index of a pool')
    a.add_argument('--pool', default='scans')
    a.add_argument('--workers', type=int, default=8)
    a.add_argument('--refresh', action='store_true')
    a = sub.add_parser('transfer', help='scene JSON(s) -> real shapes -> physics verdict, repair, pictures')
    a.add_argument('--scene', nargs='+', required=True, help='scene JSON files or globs')
    a.add_argument('--pool', default='scans', help='scans | partnet | synth | all')
    a.add_argument('--name', default=None, help='output folder name (a prefix when several scenes are given)')
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--variety', type=float, default=VARIETY)
    a.add_argument('--scale-mode', default='best', choices=['best', 'inside'])
    a.add_argument('--scale-min', type=float, default=0.5)
    a.add_argument('--scale-max', type=float, default=2.0)
    a.add_argument('--no-repair', action='store_true')
    a.add_argument('--no-tilt', action='store_true')
    a.add_argument('--no-render', action='store_true')
    a.add_argument('--workers', type=int, default=6)
    a = sub.add_parser('eval', help='table of the numbers over transferred scenes')
    a.add_argument('--scenes', nargs='+', default=[str(BRIDGE / '*')], help='result.json files, folders or globs')
    a.add_argument('--out', default=None, help='also write the markdown here')
    args = ap.parse_args(argv)

    if args.cmd == 'extract':
        extract_kevin(force=args.force)
    elif args.cmd == 'generate':
        tables = args.table_ids if args.table_ids else list(DEFAULT_TABLES[:args.tables])
        seeds = args.seeds if args.seeds else [args.seed]
        for p in generate(tables, seeds, args.objects, args.arm, args.workers, args.out):
            print(p)
    elif args.cmd == 'index':
        ix = build_index(args.pool, workers=args.workers, refresh=args.refresh)
        print(f'{args.pool}: {len(set(ix.ids))} assets, {len(ix)} rest poses, {int(ix.has_top.sum())} with a flat top')
    elif args.cmd == 'transfer':
        paths = [p for pat in args.scene for p in (sorted(glob.glob(pat)) or [pat])]
        transfer_many(paths, pool=args.pool, name=args.name, workers=args.workers, seed=args.seed,
                      variety=args.variety, scale_mode=args.scale_mode, scale_range=(args.scale_min, args.scale_max),
                      do_repair=not args.no_repair, tilt=not args.no_tilt, render=not args.no_render)
    elif args.cmd == 'eval':
        md, _ = eval_results(args.scenes)
        if args.out:
            Path(args.out).write_text(md + '\n')


if __name__ == '__main__':
    main()
