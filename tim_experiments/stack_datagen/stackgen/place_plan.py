"""Placement sequence for a planner build: in which order, from where and how one arm places the objects.

    python -m stackgen.place_plan <build name or build.json> [--out FILE] [--arm-base X Y] [--check-time 2]
           [--workspace-scale K --workspace-center X Y]

Input: data/stackgen/builds/<name>/build.json. Output: data/stackgen/ros/place_plans/<name>.json (default).
Arm-independent: nothing here knows the robot; the arm base only sets the far-to-near tie break.

Order: every object comes after the objects that support it (the build's `parents`; if a build has none, the
support graph of the final state from stackgen.sim). Among the objects that are ready, the lowest layer goes
first (bottom heights within 2 cm count as one layer), then the one farthest from the arm base, so the arm
does not reach over what it has already built.

Per step: object, scale, mass, pick pose (a staging spot on the table beside the build, same orientation as the
place pose, resting on the table), place pose (the build's final pose), approach (straight down from an
approach height that clears everything placed so far), whether the vertical descent is clear of placed objects
(bounding boxes), and a MuJoCo check: only the objects placed so far, from their final poses, settled for
`--check-time` s; the step passes if nothing blows up and no object moves more than 1.5 cm (bbox corners).
Whether everything also came to a full rest is recorded (`rested`); planner builds are often only quasi-static
(mm-scale creep), so it is not required.

Gravity-off builds (planner --gravity off, "arranged") are refused: their objects float and overlap nothing,
so no arm can place them one by one onto a table. make_plan raises GravityOffBuild; the command line prints
the reason and exits with status 2.

Frames and units as in SPEC.md: metres, z up, poses (x y z qw qx qy qz), floor/table top at z = 0.
`--workspace-scale K` shrinks (or grows) the whole build by K about its footprint centre and moves that centre
to `--workspace-center`: positions x K, scale_mult x K. Used to fit a build into a small arm's workspace; the
MuJoCo checks then run on the scaled build.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .paths import DATA

BUILDS = DATA / 'builds'
OUT = DATA / 'ros' / 'place_plans'
LAYER_TOL = 0.02            # m: bottoms within this count as one layer
MOVE_TOL = 0.015            # m: partial-structure check threshold (the planner's acceptance uses 1.5 cm)
APPROACH_CLEAR = 0.05       # m above the highest point under the descent path


def _qmat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class GravityOffBuild(ValueError):
    """The build was made with gravity off: there is no placement sequence for it."""


def is_gravity_off(b):
    return b.get('gravity') == 'off' or (b.get('config') or {}).get('gravity') == 'off'


def load_build(name):
    p = Path(name)
    path = p if p.suffix == '.json' else (p / 'build.json' if p.is_dir() else BUILDS / str(name) / 'build.json')
    with open(path) as f:
        return json.load(f), path


def world_aabbs(placements):
    """(n,2,3) world AABBs of the collision hulls (exact hull vertices, scaled and posed)."""
    from .sim import get_asset
    out = []
    for p in placements:
        a = get_asset(p['asset_id'])
        v = np.asarray(a.hull_verts, float) * p['scale_mult']
        w = v @ _qmat(p['pose'][3:]).T + np.asarray(p['pose'][:3])
        out.append([w.min(0), w.max(0)])
    return np.array(out)


def supports_from_build(b):
    """list of sets: parents (placement indices) of each object; None if the build has no `parents`."""
    out = []
    for q in b['placements']:
        if 'parents' not in q:
            return None
        out.append({int(x) for x in q['parents'] if x != 'floor' and x != -1})
    return out


def supports_from_sim(placements, friction=0.6):
    """Support graph of the final state (stackgen.sim, after a 0.05 s settle so contact forces exist)."""
    from .sim import Placement, Scene
    sc = Scene([Placement(p['asset_id'], np.asarray(p['pose'][:3]), np.asarray(p['pose'][3:]), p['scale_mult'])
                for p in placements], friction=friction)
    sc.step(25)
    g = sc.support_graph()
    return [set(np.flatnonzero(g[i, :-1]).tolist()) for i in range(len(placements))]


def order_steps(placements, parents, arm_base, aabbs):
    """Topological order: supporters first; ready objects by (layer of their bottom, -distance from arm base)."""
    n = len(placements)
    bottom = aabbs[:, 0, 2]
    layer = np.floor(bottom / LAYER_TOL + 1e-9).astype(int)
    dist = np.array([np.linalg.norm(np.asarray(p['pose'][:2]) - np.asarray(arm_base[:2])) for p in placements])
    placed, order = set(), []
    while len(order) < n:
        ready = [i for i in range(n) if i not in placed and parents[i] <= placed]
        if not ready:                                    # a support cycle (should not happen): break it bottom-up
            ready = [min((i for i in range(n) if i not in placed), key=lambda i: bottom[i])]
        i = min(ready, key=lambda i: (layer[i], -dist[i], i))
        order.append(i)
        placed.add(i)
    return order


def settle_check(placements, idx, seconds, friction=0.6):
    """Settle only placements[idx] (from their final poses). Returns dict(rested, max_move, worst)."""
    from .sim import Placement, Scene
    sc = Scene([Placement(placements[i]['asset_id'], np.asarray(placements[i]['pose'][:3]),
                          np.asarray(placements[i]['pose'][3:]), placements[i]['scale_mult']) for i in idx],
               friction=friction)
    r = sc.settle(max_time=seconds, min_time=seconds)
    worst = int(np.argmax(r.corner_disp)) if len(idx) else -1
    return dict(rested=bool(r.rested), blew_up=bool(r.blew_up), max_move=float(np.max(r.corner_disp)),
                max_rot_deg=float(np.max(r.rot_deg)), worst=int(idx[worst]) if worst >= 0 else -1,
                sim_time=float(r.sim_time))


def scale_build(placements, k, center_to):
    """Scale positions and scale_mult by k about the footprint centre, then move that centre to center_to."""
    xy = np.array([p['pose'][:2] for p in placements])
    c = (xy.min(0) + xy.max(0)) / 2
    out = []
    for p in placements:
        q = dict(p)
        pose = np.array(p['pose'], float)
        pose[:2] = (pose[:2] - c) * k + np.asarray(center_to, float)
        pose[2] *= k
        q['pose'] = pose.tolist()
        q['scale_mult'] = float(p['scale_mult']) * k
        out.append(q)
    return out


def make_plan(name, arm_base=None, check_time=2.0, staging=None, workspace_scale=None, workspace_center=(0.0, 0.0),
              recompute_support=False, friction=None, verbose=True):
    b, path = load_build(name)
    if is_gravity_off(b):
        raise GravityOffBuild(
            f'{b.get("name", name)} was built with gravity off (an arranged build: objects float in place and '
            'nothing has to stand), so there is no order in which an arm could place it. Use a build made with '
            'gravity on (planner --gravity on, the default).')
    friction = float(friction if friction is not None else b.get('config', {}).get('friction', 0.6))
    placements = [dict(asset_id=q['asset_id'], pose=list(map(float, q['pose'])), scale_mult=float(q['scale_mult']),
                       category=q.get('category', '')) for q in b['placements']]
    if workspace_scale:
        placements = scale_build(placements, float(workspace_scale), workspace_center)
    aabbs = world_aabbs(placements)
    lo, hi = aabbs[:, 0].min(0), aabbs[:, 1].max(0)
    if arm_base is None:                    # in front of the build (the -y side, where the planner's camera is)
        arm_base = [float((lo[0] + hi[0]) / 2), float(lo[1] - 0.35), 0.0]
    arm_base = [float(v) for v in arm_base] + [0.0] * (3 - len(arm_base))
    parents = None if recompute_support else supports_from_build(b)
    support_source = 'build.json parents'
    if parents is None:
        parents = supports_from_sim(placements, friction)
        support_source = 'stackgen.sim support_graph of the final state'
    order = order_steps(placements, parents, arm_base, aabbs)

    # staging spot: on the table beside the build (+x side), 10 cm clear of it plus half the largest object
    if staging is None:
        ext = max(float(np.max(aabbs[:, 1, :2] - aabbs[:, 0, :2])), 0.05)
        staging = [float(hi[0] + 0.10 + ext / 2), float((lo[1] + hi[1]) / 2)]
    from .sim import get_asset
    steps, placed = [], []
    t0 = time.time()
    for k, i in enumerate(order):
        p = placements[i]
        a = get_asset(p['asset_id'])
        R = _qmat(p['pose'][3:])
        v = np.asarray(a.hull_verts, float) * p['scale_mult'] @ R.T
        pick = list(p['pose'])
        pick[0], pick[1] = staging
        pick[2] = float(-v[:, 2].min()) + 0.001
        # approach: highest top among placed objects whose footprint overlaps this object's footprint, + clearance
        fp_lo, fp_hi = aabbs[i, 0, :2], aabbs[i, 1, :2]
        under = [j for j in placed if np.all(aabbs[j, 1, :2] > fp_lo) and np.all(aabbs[j, 0, :2] < fp_hi)]
        above_blockers = [j for j in under if aabbs[j, 0, 2] > aabbs[i, 0, 2] + 0.005]
        top_under = max([aabbs[j, 1, 2] for j in under] + [0.0])
        height = float(aabbs[i, 1, 2] - aabbs[i, 0, 2])
        approach_z = float(max(top_under, aabbs[i, 0, 2]) + height + APPROACH_CLEAR)
        placed.append(i)
        chk = settle_check(placements, placed, check_time, friction) if check_time > 0 else None
        ok = bool(chk and not chk['blew_up'] and chk['max_move'] <= MOVE_TOL)
        steps.append(dict(
            step=k, index=int(i), asset_id=p['asset_id'], category=p.get('category', ''),
            scale_mult=p['scale_mult'], mass=float(a.mass) * p['scale_mult'] ** 3,
            supported_by=sorted(int(j) for j in parents[i]) or ['floor'],
            pick_pose=pick, place_pose=list(p['pose']),
            approach=dict(direction=[0.0, 0.0, -1.0], from_pose=list(p['pose'][:2]) + [approach_z] + list(p['pose'][3:]),
                          height_above_place=float(approach_z - p['pose'][2]),
                          descent_clear=not above_blockers, blocked_by=[int(j) for j in above_blockers]),
            bbox_world=aabbs[i].tolist(),
            check=dict(passed=ok, **chk) if chk else None))
        if verbose:
            c = steps[-1]['check']
            print(f'step {k:2d}: obj {i:2d} {p["asset_id"]:34s} x{p["scale_mult"]:.2f} on {steps[-1]["supported_by"]} '
                  f'-> {"PASS" if c["passed"] else "FAIL"} (max move {1000 * c["max_move"]:.1f} mm, '
                  f'rested {c["rested"]})' if c else '')
    n_pass = sum(1 for s in steps if s['check'] and s['check']['passed'])
    plan = dict(build=b.get('name', str(name)), build_json=str(path), n_objects=len(placements),
                support_source=support_source, arm_base=arm_base, staging_spot=list(staging),
                workspace_scale=workspace_scale, workspace_center=list(workspace_center) if workspace_scale else None,
                order=[int(i) for i in order], friction=friction,
                check=dict(seconds=check_time, move_tol_m=MOVE_TOL, n_pass=n_pass, n_steps=len(steps),
                           first_fail=next((s['step'] for s in steps if s['check'] and not s['check']['passed']), None),
                           wall_s=time.time() - t0),
                rules=dict(order='supporters first; then lowest layer (2 cm bins); then farthest from arm_base',
                           pick='staging spot on the table, same orientation as the place pose, resting on the table',
                           approach='straight down (0,0,-1) from from_pose to place_pose'),
                steps=steps)
    return plan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('build')
    ap.add_argument('--out', default=None)
    ap.add_argument('--arm-base', type=float, nargs='+', default=None, metavar='XY', help='x y [z] of the arm base')
    ap.add_argument('--staging', type=float, nargs=2, default=None, metavar=('X', 'Y'))
    ap.add_argument('--check-time', type=float, default=2.0, help='simulated s per partial-structure check; 0 = skip')
    ap.add_argument('--workspace-scale', type=float, default=None)
    ap.add_argument('--workspace-center', type=float, nargs=2, default=(0.0, 0.0))
    ap.add_argument('--recompute-support', action='store_true', help='ignore build.json parents, use stackgen.sim')
    args = ap.parse_args(argv)
    try:
        plan = make_plan(args.build, args.arm_base, args.check_time, args.staging, args.workspace_scale,
                         args.workspace_center, args.recompute_support)
    except GravityOffBuild as e:
        import sys
        print(f'place_plan: {e}', file=sys.stderr)
        sys.exit(2)
    out = Path(args.out) if args.out else OUT / f'{Path(plan["build"]).name}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=1))
    c = plan['check']
    print(f'{out}: {c["n_steps"]} steps, {c["n_pass"]} pass the partial-structure check '
          f'(first failure at step {c["first_fail"]}); support from {plan["support_source"]}')


if __name__ == '__main__':
    main()
