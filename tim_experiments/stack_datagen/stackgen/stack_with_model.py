"""Can the learned placer build towers? Autoregressive stacking with the flow model vs the generator's guided proposals.

Episode e draws the same 8 held-out (test split) objects for every method: the first is dropped on the floor in a rest
pose and settled, the other 7 are offered in order. For each offered object: K proposals, ranked by the outcome
predictor (or not), simulated one at a time from the tower's current state with gen_towers' acceptance rule
(TowerGen.attempt: everything rests, no placed object moved, the new object is supported by the tower and not the
floor, load 0.5-1.5, no deep penetration). The first that passes is kept, failures are rolled back; an object that
fails all K is skipped; the episode stops after --max-fails consecutive skipped objects. Final tower: 8-direction
tilt test.

Methods
    model       Placer.sample(context=all placed objects, stability=25, guidance=2), ranked by Placer.score
    model_top   same, but context = only the placed object whose top is highest (the pair-trained fallback)
    guided      gen_towers' guided proposals (patch-weighted toward the top, compat-free: the object is fixed)
                for the same object, ranked by Placer.score (context = all)
    guided_raw  guided proposals in drawn order (no predictor)

    python -m stackgen.stack_with_model --run fm2 --episodes 100 --methods model,guided --workers 7
    python -m stackgen.stack_with_model --run fm2 --report               # tables + towers_model.png + build GIF
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('MUJOCO_GL', 'egl')

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DATA

RUNS = DATA / 'runs'
N_OBJ = 8
_W = dict(tg=None, placer=None, run=None)


# -- worker state ---------------------------------------------------------------------------------
def _tower_gen():
    if _W['tg'] is None:
        from .gen_towers import TowerGen, tower_args    # also patches Scene to the 64 MB arena
        from .gen_pairs import load_asset_table
        args = tower_args(['--no-tilt', '--no-lp', '--propose-tries', '1'])
        _W['tg'] = TowerGen(args, 0, table=load_asset_table())
    return _W['tg']


class LazyBank:
    """CloudBank that copies rows from the packed cache (memory-mapped) onto the GPU only when first used."""

    def __init__(self, device='cuda'):
        import torch
        from .dataset import CACHE, N_CACHE, CloudBank
        self._cb = CloudBank.__new__(CloudBank)
        cb = self._cb
        cb.torch, cb.device, cb.n = torch, device, N_CACHE
        self.arr = np.load(CACHE / 'clouds.npy', mmap_mode='r')
        meta = pd.read_parquet(CACHE / 'meta.parquet')
        self.src = {a: i for i, a in enumerate(meta.anno_id)}
        self.src_mass = meta.mass.values.astype(np.float32)
        self.src_cat = list(meta.category)
        cb.clouds = torch.zeros(0, N_CACHE, 6, dtype=torch.float32, device=device)
        cb.ids, cb.mass_np, cb.category, cb.row = [], np.zeros(0, np.float32), [], {}
        cb.mass = torch.as_tensor(cb.mass_np, device=device)
        self.torch = torch

    def __getattr__(self, k):
        return getattr(self._cb, k)

    def rows(self, ids, add_missing=True):
        cb, torch = self._cb, self.torch
        for a in map(str, ids):
            if a in cb.row:
                continue
            i = self.src.get(a)
            if i is None:
                cb.add(a)
                continue
            c = torch.as_tensor(np.asarray(self.arr[i, :cb.n], np.float32), device=cb.device)[None]
            cb.clouds = torch.cat([cb.clouds, c])
            cb.row[a] = len(cb.ids)
            cb.ids.append(a)
            cb.mass_np = np.r_[cb.mass_np, self.src_mass[i]]
            cb.category.append(self.src_cat[i])
            cb.mass = torch.as_tensor(cb.mass_np, device=cb.device)
        return np.array([cb.row[str(a)] for a in ids], np.int64)


def _placer(run):
    if _W['placer'] is None or _W['run'] != run:
        import torch
        torch.set_num_threads(1)
        from .model import Placer
        _W['placer'] = Placer(RUNS / run, 'cuda', bank=LazyBank('cuda'))
        _W['run'] = run
    return _W['placer']


# -- episode pieces -------------------------------------------------------------------------------
def draw_objects(tg, ep):
    """The episode's 8 test-split objects: [(anno, scale)], the first a base with diag <= max_base_diag."""
    from .gen_pairs import SCALE_GRID
    rng = np.random.default_rng(10_000 + ep)
    out = []
    while len(out) < N_OBJ:
        anno, _ = tg.samp.draw(rng, 'test', 'balanced')
        s = float(SCALE_GRID[int(rng.integers(len(SCALE_GRID)))])
        g = tg.geom.get(anno)
        if g is None or not g['rest_poses']:
            continue
        if not out and tg._obj_info(anno, s)['diag'] > tg.args.max_base_diag:
            continue
        out.append((str(anno), s))
    return out, rng


def start_base(tg, anno, s, rng):
    from .gen_pairs import choose_rest, qmul, qyaw, scale_rest
    from .sim import Placement, Scene
    g = tg.geom.get(anno)
    ri, _ = choose_rest(rng, g['rest_poses'])
    r = scale_rest(g['rest_poses'][ri], s)
    pose = np.r_[0.0, 0.0, r.z + 0.001, qmul(qyaw(float(rng.uniform(0, 2 * np.pi))), r.quat)]
    o = tg._obj_info(anno, s)
    o['ri'] = ri
    sc = Scene([Placement(anno, pose[:3], pose[3:], s)])
    res = sc.settle(max_time=3.0)
    return (o, sc) if res.rested else (None, None)


def guided_proposals(tg, rng, objs, poses, anno, s, k):
    """k guided proposals for a fixed object: TowerGen.propose's guided branch (patch weighted toward the top of the
    tower, random rest pose of the object, propose_on_patch, mapped to the object's actual pose), else its random
    drop above the tower."""
    from . import sim as S
    from .gen_pairs import G, choose_rest, pose_compose, pose_inv, qmat, qrandom, scale_rest, world_verts
    pats = tg.exposed_patches(objs, poses)
    g = tg.geom.get(anno)
    out, kinds = [], []
    for _ in range(k):
        pose = None
        if pats and G is not None:
            hs = np.array([p[4] for p in pats])
            w = np.array([np.sqrt(p[1].area) for p in pats]) * (0.05 + np.exp(-(hs.max() - hs) / 0.1))
            for _ in range(6):
                x = int(rng.choice(len(pats), p=w / w.sum()))
                i, pat, nominal, actual, hw, polyw = pats[x]
                ti, _ = choose_rest(rng, g['rest_poses'])
                tr = scale_rest(g['rest_poses'][ti], s)
                p = G.propose_on_patch(tr, nominal, pat, rng, gap=float(rng.uniform(0.002, 0.01)))
                if p is not None:
                    pose = pose_compose(pose_compose(actual, pose_inv(nominal)), p)
                    break
        kind = 'guided'
        if pose is None:
            kind = 'random'
            allV = np.concatenate([world_verts(o['asset'], p, o['s']) for o, p in zip(objs, poses)])
            lo, hi = allV[:, :2].min(0), allV[:, :2].max(0)
            ast = S.get_asset(anno)
            q = qrandom(rng)
            R = qmat(q)
            V = (np.asarray(ast.hull_verts, float) * s) @ R.T
            com = R @ (np.asarray(ast.com) * s)
            xy = (lo + hi) / 2 + rng.uniform(-0.5, 0.5, 2) * (hi - lo) - com[:2]
            pose = np.r_[xy, allV[:, 2].max() + float(rng.uniform(0.002, 0.02)) - V[:, 2].min(), q]
        out.append(np.asarray(pose, float))
        kinds.append(kind)
    return np.stack(out), kinds


def depenetrate(scene, anno, s, pose, max_iter=8):
    """Lift a proposal out of penetration with the tower and floor (same rule as eval_placement.drop_pose)."""
    from .sim import Placement
    top = np.array(pose, float)
    lift = 0.0
    P = scene.poses()
    new = scene.add(Placement(anno, top[:3], top[3:], s))
    n = new.n
    for _ in range(max_iter):
        c = new.contacts()
        m = (c.a == n - 1) | (c.b == n - 1)
        pen = float(max(0.0, -c.dist[m].min())) if m.any() else 0.0
        if pen < 0.001:
            break
        top[2] += pen + 0.003
        lift += pen + 0.003
        new.set_poses(np.vstack([P, top]))
    new.close()
    return top, lift


def context_of(objs, poses, mode):
    from .gen_pairs import world_verts
    ctx = [(o['anno'], o['s'], np.asarray(p, np.float32)) for o, p in zip(objs, poses)]
    if mode == 'top' and len(ctx) > 1:
        tops = [world_verts(o['asset'], p, o['s'])[:, 2].max() for o, p in zip(objs, poses)]
        ctx = [ctx[int(np.argmax(tops))]]
    return ctx


def tower_height(objs, poses):
    from .gen_pairs import world_verts
    return float(max(world_verts(o['asset'], p, o['s'])[:, 2].max() for o, p in zip(objs, poses)))


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout('timeout')


def run_episode(job):
    signal.signal(signal.SIGALRM, _alarm)
    ep, method, run, K = job['ep'], job['method'], job['run'], job['k']
    t0 = time.perf_counter()
    tg = _tower_gen()
    pl = _placer(run)
    objs_list, rng0 = draw_objects(tg, ep)
    o0, scene = start_base(tg, *objs_list[0], rng0)
    rec = dict(ep=ep, method=method, run=run, objects=[a for a, _ in objs_list], scales=[s for _, s in objs_list])
    if o0 is None:
        rec.update(status='base_unrested')
        return rec, []
    objs = [o0]
    base_h = tower_height(objs, scene.poses())
    rng = np.random.default_rng([ep, sum(map(ord, method)), 7])
    steps, fails = [], 0
    ctx_mode = 'top' if method == 'model_top' else 'all'
    rank = method != 'guided_raw'
    status = 'done'
    for j, (anno, s) in enumerate(objs_list[1:], 1):
        if fails >= job['max_fails']:
            status = 'max_fails'
            break
        if time.perf_counter() - t0 > job['ep_time']:
            status = 'ep_time'
            break
        poses = scene.poses()
        prev = poses.copy()
        ts = time.perf_counter()
        if method.startswith('model'):
            ctx = context_of(objs, poses, ctx_mode)
            props = pl.sample(ctx, anno, s, k=K, stability=(None if job['stability'] < 0 else job['stability']), guidance=job['w'], seed=ep * 100 + j)
            props[:, 2] += job['gap']
            kinds = ['model'] * K
        else:
            props, kinds = guided_proposals(tg, rng, objs, poses, anno, s, K)
        t_prop = time.perf_counter() - ts
        p_hat = np.full(K, np.nan)
        if rank:
            p_hat, _ = pl.score(context_of(objs, poses, ctx_mode), anno, s, props)
            order = np.argsort(-p_hat, kind='stable')
        else:
            order = np.arange(K)
        acc, outcomes, att = False, [], 0
        for kk in order:
            att += 1
            try:
                signal.alarm(60)
                pose0, lift = depenetrate(scene, anno, s, props[kk])
                cand = dict(anno=anno, s=s, pose=pose0, p_asset=np.nan, compat_w=np.nan)
                info = dict(mode=kinds[kk])
                tg.propose = lambda *a, **k_: (cand, info)
                row = {}
                res = tg.attempt(rng, kinds[kk], 'test', None, objs, scene, poses, None, None, row)
                signal.alarm(0)
            except _Timeout:
                outcomes.append('timeout')
                continue
            except Exception as e:
                signal.alarm(0)
                outcomes.append(f'error:{type(e).__name__}')
                continue
            if res is None:
                outcomes.append('none')
                continue
            row, con, new, o = res
            if row['accepted'] and job.get('margin', 0) > 0:
                try:
                    signal.alarm(120)
                    tmin = float(new.tilt_test(n_dirs=8, max_deg=45.0, iters=tg.args.tilt_iters).crit_deg.min())
                    signal.alarm(0)
                except Exception:
                    signal.alarm(0)
                    tmin = 0.0
                if tmin < job['margin']:
                    row.update(accepted=False, outcome='low_margin')
            outcomes.append(row['outcome'])
            if row['accepted']:
                objs.append(o)
                scene.close()
                scene = new
                acc = True
                steps.append(dict(ep=ep, method=method, j=j, anno=anno, s=s, accepted=True, attempts=att,
                                  kind=kinds[kk], p_hat=float(p_hat[kk]), lift=lift, pose0=pose0.tolist(),
                                  prev_poses=prev.ravel().tolist(), pose=row['pose'],
                                  height=float(row['tower_height']), outcomes=outcomes, t_prop=t_prop))
                break
            if new is not None:
                new.close()
        if not acc:
            steps.append(dict(ep=ep, method=method, j=j, anno=anno, s=s, accepted=False, attempts=att,
                              outcomes=outcomes, t_prop=t_prop, prev_poses=prev.ravel().tolist()))
        fails = 0 if acc else fails + 1
    P = scene.poses()
    h = tower_height(objs, P)
    try:
        signal.alarm(120)
        tt = scene.tilt_test(n_dirs=8, max_deg=45.0, iters=tg.args.tilt_iters)
        signal.alarm(0)
        tilt = float(tt.crit_deg.min())
    except Exception:
        signal.alarm(0)
        tilt = np.nan
    rec.update(status=status, n_acc=len(objs) - 1, n_offered=len(steps), attempts=int(sum(s_['attempts'] for s_ in steps)),
               height=h, base_height=base_h, gain=h - base_h, tilt_min=tilt, wall=time.perf_counter() - t0,
               tower_ids=[o['anno'] for o in objs], tower_scales=[float(o['s']) for o in objs],
               tower_poses=P.astype(np.float64).ravel().tolist())
    scene.close()
    return rec, steps


def _run_job(job):
    try:
        return run_episode(job)
    except Exception as e:
        return dict(ep=job['ep'], method=job['method'], run=job['run'], status=f'error:{type(e).__name__}: {e}'[:300]), []


# -- reporting ------------------------------------------------------------------------------------
def boot_ci(d, n=4000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(len(d), size=(n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(E, St):
    rows = []
    for m, e in E.groupby('method', sort=False):
        ok = e[e.status.isin(['done', 'max_fails', 'ep_time'])]
        st = St[St.method == m]
        n_acc = int(ok.n_acc.sum())
        att = int(st.attempts.sum())
        rows.append(dict(method=m, episodes=len(ok), placed=n_acc, offered=len(st),
                         placed_per_ep=ok.n_acc.mean(), median_placed=ok.n_acc.median(),
                         ep_ge3=int((ok.n_acc >= 3).sum()), ep_0=int((ok.n_acc == 0).sum()),
                         attempts=att, att_per_acc=att / max(n_acc, 1),
                         first_try=int((st.accepted & (st.attempts == 1)).sum()),
                         height=ok.height.mean(), gain=ok.gain.mean(), gain_med=ok.gain.median(),
                         tilt_mean=ok.tilt_min.mean(), tilt_med=ok.tilt_min.median(),
                         tilt_ge3=int((ok.tilt_min >= 3).sum()), wall_min=ok.wall.sum() / 60))
    return pd.DataFrame(rows)


def report(out, run):
    E = pd.read_parquet(out / 'episodes.parquet')
    St = pd.read_parquet(out / 'steps.parquet')
    S_ = summarize(E, St)
    lines = [f'# Towers built with {run} vs guided proposals ({E.ep.nunique()} episodes, {N_OBJ} test-split objects '
             f'each, K per object = {int(St.attempts.max())} max)\n',
             '| method | episodes | placed (of offered) | placed/episode (median) | episodes ≥3 placed | 0 placed | '
             'attempts per placement | first-try placements | final height m | gain m (median) | min tilt ° mean (median) '
             '| towers ≥3° |', '|' + '---|' * 12]
    for r in S_.itertuples():
        lines.append(f'| {r.method} | {r.episodes} | {r.placed} / {r.offered} | {r.placed_per_ep:.2f} ({r.median_placed:.0f}) | '
                     f'{r.ep_ge3} | {r.ep_0} | {r.att_per_acc:.2f} ({r.attempts}/{r.placed}) | {r.first_try} | '
                     f'{r.height:.3f} | {r.gain:.3f} ({r.gain_med:.3f}) | {r.tilt_mean:.1f} ({r.tilt_med:.1f}) | {r.tilt_ge3} |')
    ok = E[E.status.isin(['done', 'max_fails', 'ep_time'])]
    W = ok.pivot_table(index='ep', columns='method', values=['n_acc', 'gain', 'tilt_min'])
    lines.append('\nPaired over episodes both methods finished (bootstrap 95% CI of the mean difference):\n')
    ms = list(S_.method)
    pairs = [(a, b) for a, b in [('model', 'guided'), ('model', 'guided_raw'), ('model_top', 'guided'),
                                 ('model', 'model_top'), ('guided', 'guided_raw')] if a in ms and b in ms]
    for a, b in pairs:
        if True:
            for v in ('n_acc', 'gain', 'tilt_min'):
                d = (W[(v, a)] - W[(v, b)]).dropna()
                if len(d) < 5:
                    continue
                mu, lo, hi = boot_ci(d.values)
                extra = ''
                if v == 'n_acc':
                    extra = f'; {a} more on {(d > 0).sum()}, fewer on {(d < 0).sum()}, tied {(d == 0).sum()}'
                lines.append(f'- {a} − {b}, {v}: {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={len(d)}{extra})')
    outs = St.explode('outcomes').groupby(['method', 'outcomes']).size().unstack(fill_value=0)
    lines.append('\nAttempt outcomes (all simulated proposals):\n\n' + outs.to_string())
    T = ok.assign(placed=ok.n_acc.clip(upper=5)).groupby(['method', 'placed']).tilt_min.agg(['count', 'median', 'mean'])
    lines.append('\nFinal-tower min tilt (deg) by number placed on the base (5 = 5 or more):\n\n' + T.round(1).unstack(0).to_string())
    bad = E[~E.status.isin(['done', 'max_fails', 'ep_time'])]
    if len(bad):
        lines.append(f'\nNot finished: {bad.groupby(["method", "status"]).size().to_dict()}')
    txt = '\n'.join(lines)
    (out / 'report.md').write_text(txt + '\n')
    S_.to_json(out / 'summary.json', orient='records', indent=1)
    print(txt)
    return S_


def render_towers(out, run, method='model', n=8, min_tilt=3.0):
    from .gen_pairs import render_rows
    from .sim import Placement
    E = pd.read_parquet(out / 'episodes.parquet')
    e = E[(E.method == method) & (E.tilt_min >= min_tilt)].sort_values('height', ascending=False).head(n)

    def placements(r):
        P = np.asarray(r.tower_poses, float).reshape(-1, 7)
        return [Placement(a, p[:3], p[3:], s) for a, p, s in zip(r.tower_ids, P, r.tower_scales)]

    def cap(r):
        return f'ep {r.ep} {method}: {int(r.n_acc)} placed on base, h={r.height:.2f}m (+{r.gain:.2f})\ntilt min {r.tilt_min:.1f} deg'
    path = RUNS / run / ('towers_model.png' if method == 'model' else f'towers_{method}.png')
    render_rows(e, path, placements, cap, cols=4, size=(400, 400))
    return path, e


def build_gif(out, run, ep, method='model', path=None, size=(400, 400)):
    """Drop-by-drop replay of one model-built tower: each accepted proposal dropped from its initial pose."""
    from PIL import Image
    from .gen_pairs import world_verts  # noqa: F401
    from .sim import Placement, Scene
    import stackgen.gen_towers  # noqa: F401
    E = pd.read_parquet(out / 'episodes.parquet')
    St = pd.read_parquet(out / 'steps.parquet')
    r = E[(E.method == method) & (E.ep == ep)].iloc[0]
    st = St[(St.method == method) & (St.ep == ep) & St.accepted].sort_values('j')
    ids, scs = list(r.tower_ids), list(r.tower_scales)
    Pf = np.asarray(r.tower_poses, float).reshape(-1, 7)
    h = float(r.height)
    cam = dict(azimuth=135.0, elevation=-15.0, distance=max(1.0, 2.6 * h), lookat=[float(Pf[:, 0].mean()), float(Pf[:, 1].mean()), h / 2])
    frames = []
    for i, s_ in enumerate(st.itertuples(), 1):
        prev = np.asarray(s_.prev_poses, float).reshape(-1, 7)
        pl = [Placement(a, p[:3], p[3:], sc) for a, p, sc in zip(ids[:i], prev, scs[:i])]
        p0 = np.asarray(s_.pose0, float)
        pl.append(Placement(ids[i], p0[:3], p0[3:], scs[i]))
        sc = Scene(pl)
        fr = sc.record(2.0, fps=15, path=None, width=size[0], height=size[1], camera=cam, stop_when_rested=True)
        sc.close()
        frames += list(fr) + [fr[-1]] * 6
    path = path or RUNS / run / 'tower_build.gif'
    ims = [Image.fromarray(f) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=67, loop=0)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='fm2')
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--ep0', type=int, default=0)
    ap.add_argument('--methods', default='model,guided')
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--stability', type=float, default=25.0, help='min-tilt condition (deg); < 0: unconditional')
    ap.add_argument('--w', type=float, default=2.0)
    ap.add_argument('--gap', type=float, default=0.004)
    ap.add_argument('--max-fails', type=int, default=3)
    ap.add_argument('--ep-time', type=float, default=420.0, help='wall seconds per episode before stopping')
    ap.add_argument('--margin', type=float, default=0.0,
                    help='deg: also reject a step if the tower tilt test (8 dirs) after it is below this')
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--tag', default='towers')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--gif-ep', type=int, default=None)
    args = ap.parse_args(argv)
    out = RUNS / args.run / args.tag
    out.mkdir(parents=True, exist_ok=True)
    if args.report:
        report(out, args.run)
        path, e = render_towers(out, args.run)
        print('wrote', path)
        ep = args.gif_ep if args.gif_ep is not None else (int(e.ep.iloc[0]) if len(e) else None)
        if ep is not None:
            print('wrote', build_gif(out, args.run, ep))
        return
    import multiprocessing as mp
    methods = args.methods.split(',')
    jobs = [dict(ep=ep, method=m, run=args.run, k=args.k, stability=args.stability, w=args.w, gap=args.gap,
                 max_fails=args.max_fails, ep_time=args.ep_time, margin=args.margin)
            for ep in range(args.ep0, args.ep0 + args.episodes) for m in methods]
    E, St = [], []
    ep_f, st_f = out / 'episodes.parquet', out / 'steps.parquet'
    if ep_f.exists():
        E0, St0 = pd.read_parquet(ep_f), pd.read_parquet(st_f)
        done = set(zip(E0.ep, E0.method))
        jobs = [j for j in jobs if (j['ep'], j['method']) not in done]
        E, St = E0.to_dict('records'), St0.to_dict('records')
    t0 = time.time()
    print(f'{len(jobs)} episodes to run with {args.workers} workers -> {out}', flush=True)
    with mp.get_context('spawn').Pool(args.workers, maxtasksperchild=40) as pool:
        for i, (rec, steps) in enumerate(pool.imap_unordered(_run_job, jobs), 1):
            E.append(rec)
            St += steps
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()
                              if k in ('ep', 'method', 'status', 'n_acc', 'attempts', 'height', 'gain', 'tilt_min', 'wall')}),
                  f'[{i}/{len(jobs)} {time.time() - t0:.0f}s]', flush=True)
            if i % 10 == 0 or i == len(jobs):
                pd.DataFrame(E).to_parquet(ep_f)
                pd.DataFrame(St).to_parquet(st_f)
    report(out, args.run)


if __name__ == '__main__':
    main()
