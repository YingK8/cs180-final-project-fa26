"""Seat stacked objects with the analytic contact score (contact.py) instead of at the generated spot.

The layout model says "this object rests on that one, about here". The bridge puts the real object exactly there.
Here each stacked object is tried at a ring of offsets and two yaws over its support's real top surface, each try
is scored by contact.score_maps (drop to first contact, contact hull, tilt margin of the pair), and the object
goes to the nearest spot that scores well and where no neighbour stops it. Nothing is trained.

    lay, info = seat(sc, B.choose_real(sc, 'scans', 0))
"""
import math

import numpy as np

from . import bridge as B
from . import contact as C

GOOD_DEG = 15.0                              # a seat is good if the pair's tilt margin is at least this
RADII = (0.2, 0.4, 0.6, 0.8, 1.0)            # offsets, as fractions of the support's half extent
N_ANGLES = 8
YAWS = (0.0, math.pi / 2)
TABLE_STEP = 0.04                            # m: grid of spots tried over the whole table, nearest first
EDGE_SLACK = 0.01                            # m: a moved object may hang this far over the table edge
MAX_TRIES = 40                               # candidates checked against the neighbours, best first


def _candidates(box, sup_centre, radius):
    """(dxy, dyaw) offsets from the generated spot: the spot itself, the support's top centre, rings around it."""
    out = [np.zeros(2), sup_centre - box[:2]]
    for r in RADII:
        for a in np.arange(N_ANGLES) * 2 * math.pi / N_ANGLES:
            out.append(sup_centre + r * radius * np.array([math.cos(a), math.sin(a)]) - box[:2])
    return [(d, y) for y in YAWS for d in out]


def _score(sc, lay, i, cands):
    """Contact score of object i at every candidate, over its support as placed in `lay`."""
    j = int(sc['supports'][i])
    ci, cj = lay.choices[i], lay.choices[j]
    _, q0 = B._object_pose(sc['boxes'][i], ci)
    mA = C.maps_for(ci.asset_id, C.qmat(q0), ci.scale)
    RB, tB = C.pose_to_maps_frame(lay.poses[j])
    mB = C.maps_for(cj.asset_id, RB, cj.scale)
    z = lay.poses[j][2] + cj.scale * float(np.linalg.norm(cj.ext)) + ci.scale * float(np.linalg.norm(ci.ext))
    out = []
    for d, y in cands:
        xy, _ = B._object_pose(sc['boxes'][i], ci, d, y)
        out.append(C.score_maps(mA, y, np.r_[xy, z], mB, 0.0, tB, max_tips=0, tol_tilt=None))
    return out


def clear_table(sc, choices, lay, dxy, dyaw):
    """Table objects that the bridge left resting on a neighbour (the generated boxes overlapped) move to the
    nearest spot where nothing stops them before the table does. Updates dxy in place. -> (Layout, moved (n,) m)."""
    boxes, sup = sc['boxes'], sc['supports']
    n = len(sup)
    todo = [int(i) for i in np.where((sup < 0) & lay.conflict)[0]]
    moved = np.zeros(n)
    if not todo:
        return lay, moved
    lo, hi = sc['outline'].min(0), sc['outline'].max(0)
    blo, bhi = np.minimum(lo, boxes[:, :2].min(0)), np.maximum(hi, boxes[:, :2].max(0))
    margin = 0.4 + float(np.max(boxes[:, 3:5]))
    table = B._hmap(blo, bhi, margin)
    table.add_object(lay.table_id, lay.table_pose, 1.0)
    desc = B._descendants(sup)
    poses = lay.poses.copy()
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, TABLE_STEP), np.arange(lo[1], hi[1] + 1e-9, TABLE_STEP))
    grid = np.c_[gx.ravel(), gy.ravel()]
    for i in todo:
        half = 0.5 * float(np.min(boxes[i, 3:5]))                      # spots where it cannot fit on the table
        g = grid[((grid - lo) >= half - EDGE_SLACK).all(1) & ((hi - grid) >= half - EDGE_SLACK).all(1)]
        offs = sorted((g - boxes[i, :2]).tolist(), key=lambda d: d[0] ** 2 + d[1] ** 2)
        ch = choices[i]
        mine = {i, *map(int, desc[i])}
        others = table.copy()
        for k in range(n):
            if k not in mine:
                others.add_object(choices[k].asset_id, poses[k], choices[k].scale)
        for d in map(np.asarray, offs):
            xy, q = B._object_pose(boxes[i], ch, d, dyaw[i])
            z = table.exact_drop(ch.asset_id, q, ch.scale, xy[0], xy[1])
            if others.exact_drop(ch.asset_id, q, ch.scale, xy[0], xy[1]) > z + B.CONFLICT_TOL:
                continue
            wlo, whi = B._world_box(ch.asset_id, np.r_[xy, z, q], ch.scale)
            if max(lo[0] - wlo[0], lo[1] - wlo[1], whi[0] - hi[0], whi[1] - hi[1]) > EDGE_SLACK:
                continue
            shift = xy - poses[i, :2]
            for k in mine:                                  # what it carries rides along
                poses[k, :2] += shift
            dxy[i], moved[i] = d, float(np.linalg.norm(d))
            break
    return B.place(sc, choices, 'real', dxy=dxy, dyaw=dyaw), moved


def seat(sc, choices, good=GOOD_DEG, max_tries=MAX_TRIES, table=True):
    """Layout with every stacked object moved to a well-supported spot on its support. -> (Layout, info).
    info: per-object `moved_m`, `score_before`, `score_after`, `tries` (0 = left where it was generated)."""
    boxes, sup = sc['boxes'], sc['supports']
    n = len(boxes)
    dxy, dyaw = np.zeros((n, 2)), np.zeros(n)
    info = dict(moved_m=np.zeros(n), score_before=np.full(n, np.nan), score_after=np.full(n, np.nan),
                tries=np.zeros(n, int), clear=np.ones(n, bool))
    lay = B.place(sc, choices, 'real')
    info['table_conflict'] = lay.conflict & (sup < 0)
    if table:
        lay, info['table_moved_m'] = clear_table(sc, choices, lay, dxy, dyaw)
    desc = B._descendants(sup)
    for i in sorted(np.where(sup >= 0)[0], key=lambda i: (sc['levels'][i], i)):
        j = int(sup[i])
        cj = choices[j]
        centre = B._top_centre_world(lay, j, lay.poses[j])
        cands = _candidates(boxes[i], centre, 0.5 * cj.scale * float(np.max(cj.ext[:2])))
        scores = _score(sc, lay, i, cands)
        st = np.array([s['stands_score'] for s in scores])
        rk = np.array([C.rank_score(s) for s in scores])
        dist = np.array([np.linalg.norm(d - dxy[i]) + 0.02 * (y != 0) for d, y in cands])
        info['score_before'][i] = st[0]
        ok = st >= good
        order = list(np.where(ok)[0][np.argsort(dist[ok], kind='stable')]) + list(np.where(~ok)[0][np.argsort(-rk[~ok], kind='stable')])
        only = [i] + [int(k) for k in desc[i]]
        first = None
        for t, c in enumerate(order[:max_tries]):
            dxy[i], dyaw[i] = cands[c]
            trial = B.place(sc, choices, 'real', dxy=dxy, dyaw=dyaw, fixed_poses=lay.poses, only=only)
            if first is None:
                first = (c, trial)
            if not (trial.conflict[i] or trial.squeezed[i]):
                break
        else:
            c, trial = first
            dxy[i], dyaw[i] = cands[c]
            info['clear'][i] = False
        lay = trial
        info['tries'][i] = t + 1
        info['moved_m'][i] = float(np.linalg.norm(dxy[i]))
        info['score_after'][i] = st[c]
    lay = B.place(sc, choices, 'real', dxy=dxy, dyaw=dyaw)         # one clean bottom-up pass with the chosen offsets
    return lay, info


def seated_scene(path, pool='scans', seed=0):
    """bridge.transfer with the stacked objects seated by contact score. `scene.layout`, `scene.seat` attached."""
    sc = B.load_scene(path)
    lay, info = seat(sc, B.choose_real(sc, pool, seed))
    scene = B.build_scene(lay)
    scene.layout, scene.seat = lay, info
    return scene
