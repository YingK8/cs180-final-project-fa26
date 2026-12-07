"""Physics-verified evaluation of the placement model against the generator's own proposals (see MODEL.md).

    python -m stackgen.eval_placement --baselines --n-pairs 300 --k 8          # guided + random only (no GPU needed)
    python -m stackgen.eval_placement --run fm1 --n-pairs 300 --k 8            # model samples, ranking, report

Held-out pairs: (base, rest pose, scale, top, scale, base yaw) taken from trials whose objects are both in the val or
test split, deduplicated, `--n-pairs` drawn with a fixed seed and frozen in runs/eval_pairs_n<N>_s<seed>/pairs.parquet.
On every pair, K proposals per method are dropped and simulated with exactly the generator's code
(PairGen.base_state / propose / simulate), so `stacked` and the tilt labels mean what they mean in the data:
  guided  : PairGen.propose(mode='guided')  (stable top pose over a support patch; falls back to random if none fits)
  random  : PairGen.propose(mode='random')
  fm      : flow model, unconditional (stability condition dropped)
  fm_hi   : flow model, stability condition --hi deg with CFG weight --w
  fm_lo   : flow model, stability condition --lo deg with CFG weight --w
Model samples are resting-pose guesses: they are lifted by --gap and out of any penetration before the drop.
The outcome predictor then scores every simulated proposal from its initial pose; best-of-K is reported as
"any of K stacked" (a planner that simulates all K) and "predictor's top-1" (a planner that simulates one).
"""
import os

os.environ.setdefault('MUJOCO_GL', 'egl')
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import json
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DATA

RUNS = DATA / 'runs'
METHODS_BASE = ('guided', 'random')
SAVE_COLS = ('pair_idx', 'method', 'k', 'mode', 'stacked', 'outcome', 'tilt_min_deg', 'tilt_crit_deg', 'base_pose0',
             'top_pose0', 'base_pose', 'top_pose', 'proposal', 'lift', 'wall_time', 'top_slide_xy', 'top_rot_deg',
             'base_id', 'top_id', 'base_scale', 'top_scale', 'error', 'top_min_z', 'height_gain', 'blowup_reason')
CLEAR_Z = 0.02          # "clear stack": stacked and the top's lowest point >= 2 cm above the floor (audit, 04:27)


# ================================================================================================
# pairs

def select_pairs(n, seed=0, dirs=None):
    from .dataset import load_trials
    from .gen_pairs import SCALE_GRID
    out = RUNS / f'eval_pairs_n{n}_s{seed}' / 'pairs.parquet'
    if out.exists():
        return pd.read_parquet(out), out.parent
    df = load_trials(dirs)
    d = df[df.split.isin(['val', 'test']) & df['mode'].isin(['guided', 'random', 'nest']) & df.base_pose0.notna()]
    d = d.assign(base_si=[int(np.argmin(np.abs(SCALE_GRID - s))) for s in d.base_scale])
    d = d.drop_duplicates(['base_id', 'base_rest_idx', 'base_si', 'top_id', 'top_scale']).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(d), size=min(n, len(d)), replace=False)
    d = d.iloc[np.sort(pick)].reset_index(drop=True)
    pairs = pd.DataFrame(dict(pair_idx=np.arange(len(d)), base_id=d.base_id.values, top_id=d.top_id.values,
                              base_cat=d.base_cat.values, top_cat=d.top_cat.values,
                              base_rest_idx=d.base_rest_idx.astype(int).values, base_si=d.base_si.values,
                              base_scale=d.base_scale.values, top_scale=d.top_scale.values, base_yaw=d.base_yaw.values,
                              split=d.split.values, src_trial=d.trial_id.values, src_mode=d['mode'].values,
                              src_stacked=d.stacked.values))
    out.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(out, index=False)
    return pairs, out.parent


# ================================================================================================
# simulation workers

_GEN = None


def _gen():
    global _GEN
    if _GEN is None:
        from . import gen_towers  # noqa: F401  (patches Scene to a 64 MB MuJoCo arena: 64-piece pairs overflow the default)
        from .gen_pairs import PairGen, load_asset_table, pair_args
        _GEN = PairGen(pair_args(['--no-lp']), 0, table=load_asset_table())
    return _GEN


def pair_setup(gen, p):
    """Base dict / top dict / settled base pose for one pair, mirroring PairGen.trial()."""
    from . import sim as S
    from .gen_pairs import SCALE_GRID, scale_patch, scale_rest, world_verts, yaw_about_z
    anno, ri, si = str(p['base_id']), int(p['base_rest_idx']), int(p['base_si'])
    g = gen._geom(anno)
    s_b = float(SCALE_GRID[si])
    pats = [scale_patch(q, s_b) for q in g['patches'][ri] if q.reachable]
    st = gen.base_state(anno, ri, si)
    psi = float(p['base_yaw'])
    base_pose0 = yaw_about_z(st['pose'], psi)
    ast_b = S.get_asset(anno)
    base = dict(anno=anno, ri=ri, si=si, s=s_b, g=g, st=st, patches=pats, cavities=[q for q in pats if q.is_cavity],
                rest=scale_rest(g['rest_poses'][ri], s_b), nominal_pose=yaw_about_z(st['nominal'], psi))
    Vb = world_verts(ast_b, base_pose0, s_b)
    base['xy_lo'], base['xy_hi'] = Vb[:, :2].min(0), Vb[:, :2].max(0)
    base['top_z'] = base['top_z_nominal'] = float(Vb[:, 2].max())
    tg = gen._geom(str(p['top_id']))
    ast_t = S.get_asset(str(p['top_id']))
    top = dict(anno=str(p['top_id']), s=float(p['top_scale']), g=tg, asset=ast_t)
    return base, top, base_pose0, st, ast_b, ast_t


def drop_pose(base_id, s_b, base_pose0, top_id, s_t, top_pose, gap=0.004, max_iter=8):
    """Lift a resting-pose guess by `gap` and then out of any penetration (base or floor). -> (pose7, total lift)."""
    from .sim import Placement, Scene
    top = np.array(top_pose, float)
    top[2] += gap
    lift = gap
    sc = Scene([Placement(base_id, base_pose0[:3], base_pose0[3:], s_b), Placement(top_id, top[:3], top[3:], s_t)])
    for _ in range(max_iter):
        c = sc.contacts()
        m = (c.a == 1) | (c.b == 1)
        pen = float(max(0.0, -c.dist[m].min())) if m.any() else 0.0
        if pen < 0.001:
            break
        top[2] += pen + 0.003
        lift += pen + 0.003
        sc.set_poses(np.stack([np.asarray(base_pose0, float), top]))
    sc.close()
    return top, lift


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout('timeout')


def run_job(job):
    """job: dict(pair=row dict, method, seed, proposals=None | (K,7) resting guesses, k=K, gap). -> list of row dicts."""
    signal.signal(signal.SIGALRM, _alarm)
    gen = _gen()
    p, method = job['pair'], job['method']
    out = []
    try:
        base, top, base_pose0, st, ast_b, ast_t = pair_setup(gen, p)
    except Exception as e:
        return [dict(pair_idx=p['pair_idx'], method=method, k=k, stacked=False, outcome='setup_error',
                     error=f'{type(e).__name__}: {e}'[:300]) for k in range(job['k'])]
    s_b, s_t = base['s'], top['s']
    for k in range(job['k']):
        row = dict(pair_idx=int(p['pair_idx']), method=method, k=k, base_id=base['anno'], top_id=top['anno'],
                   base_scale=s_b, top_scale=s_t)
        try:
            signal.alarm(120)
            if job.get('proposals') is None:
                rng = np.random.default_rng([job['seed'], int(p['pair_idx']), k, METHODS_BASE.index(method)])
                pose0, info = gen.propose(rng, method, base, top, base_pose0)
                row['mode'] = info['mode']
                row['lift'] = float(info.get('gap', np.nan))
                row['proposal'] = np.asarray(pose0, np.float32).tolist()
            else:
                prop = np.asarray(job['proposals'][k], float)
                pose0, lift = drop_pose(base['anno'], s_b, base_pose0, top['anno'], s_t, prop, gap=job.get('gap', 0.004))
                row['mode'] = method
                row['lift'] = lift
                row['proposal'] = prop.astype(np.float32).tolist()
            r, _, _ = gen.simulate(row, base['anno'], top['anno'], ast_b, ast_t, s_b, s_t, base_pose0, pose0, st)
            signal.alarm(0)
            out.append({c: r.get(c) for c in SAVE_COLS if c in r})
        except Exception as e:
            signal.alarm(0)
            row.update(stacked=False, outcome='error', error=f'{type(e).__name__}: {e}'[:300])
            row['traceback'] = traceback.format_exc()[-800:]
            out.append(row)
    return out


def run_jobs(jobs, workers, label=''):
    import multiprocessing as mp
    t0 = time.time()
    rows = []
    ctx = mp.get_context('spawn')
    with ctx.Pool(workers, maxtasksperchild=40) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, jobs)):
            rows += r
            if (i + 1) % max(1, len(jobs) // 10) == 0:
                n = len(rows)
                s = sum(bool(x.get('stacked')) for x in rows)
                print(f'[{label}] {i + 1}/{len(jobs)} jobs, {n} sims, stacked {s}, {time.time() - t0:.0f}s', flush=True)
    return pd.DataFrame(rows)


# ================================================================================================
# model sampling and scoring

def base_poses(pairs):
    """Settled world pose of each pair's base (same computation as the workers)."""
    gen = _gen()
    out = np.zeros((len(pairs), 7))
    for i, p in enumerate(pairs.to_dict('records')):
        from .gen_pairs import yaw_about_z
        st = gen.base_state(str(p['base_id']), int(p['base_rest_idx']), int(p['base_si']))
        out[i] = yaw_about_z(st['pose'], float(p['base_yaw']))
    return out


def model_inputs(bank, base_ids, base_scales, base_poses_, top_ids, top_scales, device='cuda', net=None):
    import torch
    from .model import build_scene, pose_points, scene_scalars
    br = torch.as_tensor(bank.rows(base_ids), device=device)
    tr = torch.as_tensor(bank.rows(top_ids), device=device)
    sub = net.point_subset(bank.clouds.shape[1], False, device) if net is not None else slice(None)
    bs = torch.as_tensor(np.asarray(base_scales, np.float32), device=device)
    ts = torch.as_tensor(np.asarray(top_scales, np.float32), device=device)
    bp = torch.as_tensor(np.asarray(base_poses_, np.float32), device=device)
    ctx = pose_points(bank.clouds[br][:, sub].float(), bs, bp)[:, None]
    B = len(br)
    sc = build_scene(ctx, torch.ones(B, 1, dtype=torch.bool, device=device), bank.clouds[tr][:, sub].float(), ts)
    scal = scene_scalars(sc, ts, bank.mass[tr] * ts ** 3, bank.mass[br] * bs ** 3)
    return sc, scal


def sample_model(flow, bank, pairs, bposes, k, cond, w, steps, seed, chunk=64):
    """-> (P, k, 7) world resting-pose guesses."""
    import torch
    from .model import frame_to_world, mat_to_quat_np, sample_flow
    g = torch.Generator(device='cuda').manual_seed(seed)
    out = []
    for s in range(0, len(pairs), chunk):
        p = pairs.iloc[s:s + chunk]
        sc, scal = model_inputs(bank, p.base_id, p.base_scale, bposes[s:s + chunk], p.top_id, p.top_scale, net=flow)
        c = None if cond is None else torch.full((len(p),), float(cond), device='cuda')
        x = sample_flow(flow, sc, scal, n=k, cond=c, guidance=w, steps=steps, generator=g)
        scr = {kk: (v.repeat_interleave(k, 0) if torch.is_tensor(v) else v) for kk, v in sc.items()}
        pos, R = frame_to_world(x, scr)
        q = mat_to_quat_np(R.cpu().numpy())
        out.append(np.c_[pos.cpu().numpy(), q].reshape(len(p), k, 7))
    return np.concatenate(out)


def score_rows(pred, bank, sims, chunk=1024):
    """Predictor p(stacked) and min tilt for each simulated row's initial state (base_pose0, top_pose0)."""
    import torch
    from .model import quat_to_mat, world_to_frame
    P = np.full(len(sims), np.nan)
    T = np.full(len(sims), np.nan)
    ok = sims.top_pose0.notna() & sims.base_pose0.notna()
    idx = np.flatnonzero(ok.values)
    for s in range(0, len(idx), chunk):
        j = idx[s:s + chunk]
        d = sims.iloc[j]
        bp = np.stack([np.asarray(v, np.float32) for v in d.base_pose0])
        tp = torch.as_tensor(np.stack([np.asarray(v, np.float32) for v in d.top_pose0]), device='cuda')
        sc, scal = model_inputs(bank, d.base_id, d.base_scale, bp, d.top_id, d.top_scale, net=pred)
        x = world_to_frame(tp[:, :3], quat_to_mat(tp[:, 3:]), sc)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            o = pred(pred.encode(sc), x, scal).float()
        P[j] = torch.sigmoid(o[:, 0]).cpu().numpy()
        T[j] = (o[:, 1] * 45).cpu().numpy()
    sims = sims.copy()
    sims['p_pred'] = P
    sims['tilt_pred'] = T
    return sims


# ================================================================================================
# metrics and report

def method_metrics(sims, n_pairs):
    rows = []
    for m, d in sims.groupby('method', sort=False):
        d = d.copy()
        d['stacked'] = d.stacked.fillna(False).astype(bool)
        succ = d[d.stacked]
        per = d.groupby('pair_idx')
        anyk = per.stacked.any()
        best_tilt = succ.groupby('pair_idx').tilt_min_deg.max()
        clear = d.stacked & (d.top_min_z.fillna(-1) >= CLEAR_Z) if 'top_min_z' in d else d.stacked & False
        r = dict(method=m, n_sims=len(d), n_stacked=int(d.stacked.sum()), rate=float(d.stacked.mean()),
                 n_clear=int(clear.sum()), pairs_any_clear=int(clear.groupby(d.pair_idx).any().sum()),
                 n_blew_up=int((d.outcome == 'blew_up').sum()),
                 n_pairs=int(d.pair_idx.nunique()), pairs_any=int(anyk.sum()),
                 tilt_mean=float(succ.tilt_min_deg.mean()) if len(succ) else np.nan,
                 tilt_median=float(succ.tilt_min_deg.median()) if len(succ) else np.nan,
                 tilt_best_of_k_mean=float(best_tilt.mean()) if len(best_tilt) else np.nan,
                 n_errors=int(d.outcome.isin(['error', 'setup_error']).sum()),
                 succ_slide_cm=float(succ.top_slide_xy.median() * 100) if len(succ) else np.nan,
                 succ_rot_deg=float(succ.top_rot_deg.median()) if len(succ) else np.nan,
                 n_fallback_random=int((d['mode'] == 'random').sum()) if m == 'guided' else 0,
                 mean_lift_mm=float(d.lift.mean() * 1000) if 'lift' in d else np.nan)
        if 'p_pred' in d and d.p_pred.notna().any():
            top1 = d.loc[d.groupby('pair_idx').p_pred.idxmax().dropna()]
            r.update(pred_top1=int(top1.stacked.sum()), pred_top1_n=len(top1),
                     pred_top1_tilt_mean=float(top1[top1.stacked].tilt_min_deg.mean()) if top1.stacked.any() else np.nan)
            sc = d.p_pred * np.clip(d.tilt_pred, 0, 45)
            top1s = d.loc[sc.groupby(d.pair_idx).idxmax().dropna()]
            r.update(predstab_top1=int(top1s.stacked.sum()),
                     predstab_top1_tilt_mean=float(top1s[top1s.stacked].tilt_min_deg.mean()) if top1s.stacked.any() else np.nan)
            from .train_placement import auc
            r['pred_auc'] = auc(d.p_pred.values, d.stacked.values)
        rows.append(r)
    return pd.DataFrame(rows)


def best_of_k_curves(sims, path, kmax=None):
    """Fraction of pairs with a stacked result among the first k proposals (a planner simulating all k) and the
    predictor's top-1 among the first k (a planner simulating one), per method, k = 1..K."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    out = {}
    for m, d in sims.groupby('method', sort=False):
        d = d.copy()
        d['stacked'] = d.stacked.fillna(False).astype(bool)
        K = int(d.k.max()) + 1 if kmax is None else kmax
        n = d.pair_idx.nunique()
        anyk, top1 = [], []
        for k in range(1, K + 1):
            dk = d[d.k < k]
            anyk.append(dk.groupby('pair_idx').stacked.any().sum() / n)
            if 'p_pred' in dk and dk.p_pred.notna().any():
                t = dk.loc[dk.groupby('pair_idx').p_pred.idxmax().dropna()]
                top1.append(t.stacked.sum() / n)
        out[m] = dict(any=anyk, top1=top1)
        l, = ax[0].plot(range(1, K + 1), anyk, 'o-', ms=3, label=m)
        if top1:
            ax[1].plot(range(1, K + 1), top1, 'o-', ms=3, label=m, color=l.get_color())
    ax[0].set_title('any of first k proposals stacked (simulate all k)')
    ax[1].set_title("predictor's top-1 of first k stacked (simulate one)")
    for a in ax:
        a.set_xlabel('k'); a.set_ylabel('fraction of pairs'); a.grid(alpha=0.3); a.legend(); a.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return out


def data_reference(dirs=None):
    from .dataset import load_trials
    df = load_trials(dirs, verbose=False)
    df['held_out'] = df.split.isin(['val', 'test'])
    df['subset'] = np.where(df.scheme == 'uniform', 'uniform scheme (unbiased)', 'all schemes')
    both = pd.concat([df.assign(subset='all schemes'), df[df.scheme == 'uniform']])
    g = both.groupby(['subset', 'held_out', 'mode']).agg(n=('stacked', 'size'), stacked=('stacked', 'sum'),
                                                          tilt_median=('tilt_min_deg', 'median')).reset_index()
    g['rate'] = (g.stacked / g.n).round(3)
    return g, len(df)


def render_sheet(sims, path, n=16, seed=0, init=False):
    """Contact sheet: n model placements after settling (half stacked, half not, when available)."""
    from .gen_pairs import render_rows
    from .sim import Placement
    rng = np.random.default_rng(seed)
    d = sims[sims.base_pose.notna() & sims.top_pose.notna()] if not init else sims[sims.top_pose0.notna()]
    ok, bad = d[d.stacked.astype(bool)], d[~d.stacked.astype(bool)]
    nb = min(len(bad), n // 2)
    no = min(len(ok), n - nb)
    pick = pd.concat([ok.iloc[rng.choice(len(ok), no, replace=False)] if no else ok.iloc[:0],
                      bad.iloc[rng.choice(len(bad), nb, replace=False)] if nb else bad.iloc[:0]])

    def placements(r):
        bp = np.asarray(r.base_pose0 if init else r.base_pose, float)
        tp = np.asarray(r.top_pose0 if init else r.top_pose, float)
        return [Placement(r.base_id, bp[:3], bp[3:], r.base_scale), Placement(r.top_id, tp[:3], tp[3:], r.top_scale)]

    def cap(r):
        t = f'{r.tilt_min_deg:.1f}deg' if r.stacked else ''
        pp = f' p={r.p_pred:.2f}' if 'p_pred' in r and np.isfinite(r.p_pred) else ''
        return (f'[{r.method}] pair {r.pair_idx} k{r.k}: {r.top_cat} on {r.base_cat}\n'
                f'{"STACKED " + t if r.stacked else r.outcome}{pp} lift {r.lift * 1000:.0f}mm')

    return render_rows(pick, path, placements, cap, cols=4)


def fmt_table(mm, n_pairs, K):
    lines = ['| method | single-sample stacked | best-of-K any stacked | predictor top-1 stacked | '
             'tilt of successes (mean / median deg) | mean best-of-K tilt | predictor top-1 tilt | AUC | '
             'settle drift of successes (median cm / deg) | clear stack (top >= 2 cm) single / any-of-K |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for r in mm.itertuples():
        p1 = f'{r.pred_top1}/{r.pred_top1_n} ({r.pred_top1 / max(r.pred_top1_n, 1):.1%})' if hasattr(r, 'pred_top1') and np.isfinite(getattr(r, 'pred_top1', np.nan)) else '-'
        lines.append(f'| {r.method} | {r.n_stacked}/{r.n_sims} ({r.rate:.1%}) | {r.pairs_any}/{r.n_pairs} '
                     f'({r.pairs_any / max(r.n_pairs, 1):.1%}) | {p1} | {r.tilt_mean:.1f} / {r.tilt_median:.1f} | '
                     f'{r.tilt_best_of_k_mean:.1f} | {getattr(r, "pred_top1_tilt_mean", np.nan):.1f} | '
                     f'{getattr(r, "pred_auc", np.nan):.3f} | {r.succ_slide_cm:.1f} / {r.succ_rot_deg:.1f} | '
                     f'{r.n_clear}/{r.n_sims} ({r.n_clear / max(r.n_sims, 1):.1%}) / {r.pairs_any_clear}/{r.n_pairs} |')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None)
    ap.add_argument('--baselines', action='store_true', help='simulate guided + random proposals only')
    ap.add_argument('--n-pairs', type=int, default=300)
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--k-base', type=int, default=None, help='K of the baseline sims to use (default: --k)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--hi', type=float, default=25.0)
    ap.add_argument('--lo', type=float, default=3.0)
    ap.add_argument('--w', type=float, default=2.0)
    ap.add_argument('--gap', type=float, default=0.004)
    ap.add_argument('--methods', default='fm,fm_hi,fm_lo')
    ap.add_argument('--tag', default='')
    ap.add_argument('--ckpt', default='best', choices=['best', 'last'],
                    help='EMA weights at best validation (<name>_best.pt) or at the end of training')
    ap.add_argument('--pred-ckpt', default=None, choices=['best', 'last'], help='predictor weights (default: --ckpt)')
    ap.add_argument('--dirs', nargs='*', default=None, help='shard dirs for pair selection / data reference '
                    '(default: production data/stackgen/pairs)')
    a = ap.parse_args(argv)

    pairs, pdir = select_pairs(a.n_pairs, a.seed, a.dirs)
    print(f'{len(pairs)} held-out pairs ({pairs.split.value_counts().to_dict()}) in {pdir}', flush=True)
    kb = a.k if a.k_base is None else a.k_base
    base_file = pdir / f'sims_baselines_k{kb}.parquet'
    jobs_meta = pairs.to_dict('records')
    if a.baselines or not base_file.exists():
        jobs = [dict(pair=p, method=m, seed=a.seed, k=kb) for p in jobs_meta for m in METHODS_BASE]
        t0 = time.time()
        sims = run_jobs(jobs, a.workers, 'baselines')
        sims.to_parquet(base_file, index=False)
        print(f'baselines: {len(sims)} sims in {time.time() - t0:.0f}s -> {base_file}', flush=True)
        if a.baselines:
            print(method_metrics(sims, len(pairs)).to_string())
            return
    base_sims = pd.read_parquet(base_file)

    import torch
    from .dataset import CloudBank
    from .model import load_net
    run_dir = RUNS / a.run
    out = run_dir / f'eval{a.tag}'
    out.mkdir(parents=True, exist_ok=True)
    flow, ckf = load_net(run_dir / 'flow.pt', best=a.ckpt == 'best')
    pc = a.ckpt if a.pred_ckpt is None else a.pred_ckpt
    pred, ckp = load_net(run_dir / 'pred.pt', best=pc == 'best') if (run_dir / 'pred.pt').exists() else (None, None)
    print(f'flow weights: {ckf["path"]} (step {ckf["step"]}); predictor: {ckp["path"] if ckp else None} '
          f'(step {ckp["step"] if ckp else None})', flush=True)
    bank = CloudBank(device='cuda', dtype=torch.float32)
    bposes = base_poses(pairs)
    cfgs = dict(fm=(None, 1.0), fm_hi=(a.hi, a.w), fm_lo=(a.lo, a.w), fm_hi1=(a.hi, 1.0))
    mfile = out / f'sims_model_k{a.k}.parquet'
    want = [m for m in a.methods.split(',') if m]
    for m in want:                                   # fm_c<deg>_w<w>: condition <deg>, CFG weight <w>
        if m.startswith('fm_c') and '_w' in m:
            c_, w_ = m[4:].split('_w')
            cfgs[m] = (float(c_), float(w_))
    done = pd.read_parquet(mfile) if mfile.exists() else pd.DataFrame()
    todo = [m for m in want if done.empty or m not in set(done.method)]
    if todo:
        jobs = []
        t0 = time.time()
        for i, m in enumerate(todo):
            cond, w = cfgs[m]
            props = sample_model(flow, bank, pairs, bposes, a.k, cond, w, a.steps, seed=a.seed + 1000 * (i + 1))
            jobs += [dict(pair=p, method=m, seed=a.seed, k=a.k, proposals=props[j], gap=a.gap)
                     for j, p in enumerate(jobs_meta)]
        print(f'sampled {len(todo)} x {len(pairs)} x {a.k} poses in {time.time() - t0:.1f}s', flush=True)
        new = run_jobs(jobs, a.workers, 'model')
        done = pd.concat([done, new], ignore_index=True) if not done.empty else new
        done.to_parquet(mfile, index=False)
    sims = pd.concat([base_sims, done[done.method.isin(want)]], ignore_index=True)
    sims = sims.merge(pairs[['pair_idx', 'base_cat', 'top_cat']], on='pair_idx', how='left')
    if pred is not None:
        sims = score_rows(pred, bank, sims)
    sims.to_parquet(out / 'sims_scored.parquet', index=False)
    if {'fm', 'guided'} <= set(sims.method):        # a planner pooling both proposal sources (2K candidates)
        f, g_ = sims[sims.method == 'fm'].copy(), sims[sims.method == 'guided'].copy()
        g_['k'] = g_.k + int(f.k.max()) + 1
        pool = pd.concat([f, g_]).assign(method='fm+guided')
        sims_m = pd.concat([sims, pool], ignore_index=True)
    else:
        sims_m = sims
    mm = method_metrics(sims_m, len(pairs))
    def _ord(m):
        base = ['fm', 'fm_hi', 'fm_hi1', 'fm_lo']
        if m in base:
            return base.index(m)
        if m.startswith('fm_c'):
            c_, w_ = m[4:].split('_w')
            return 10 + float(w_) * 100 + float(c_)
        return {'guided': 1000, 'random': 1001, 'fm+guided': 1002}.get(m, 999)
    mm = mm.sort_values('method', key=lambda s: s.map(_ord)).reset_index(drop=True)
    ref, n_ref = data_reference(a.dirs)

    # paired comparison of the stability condition: pairs where both fm_hi and fm_lo have successes
    cond_txt = ''
    if {'fm_hi', 'fm_lo'} <= set(sims.method):
        s = sims[sims.stacked.astype(bool)]
        a_ = s[s.method == 'fm_hi'].groupby('pair_idx').tilt_min_deg.mean()
        b_ = s[s.method == 'fm_lo'].groupby('pair_idx').tilt_min_deg.mean()
        c_ = s[s.method == 'fm'].groupby('pair_idx').tilt_min_deg.mean()
        both = a_.index.intersection(b_.index)
        diff = (a_[both] - b_[both])
        cond_txt = (f'Pairs with successes under both hi ({a.hi:g} deg) and lo ({a.lo:g} deg) conditions: {len(both)}; '
                    f'mean per-pair tilt hi - lo = {diff.mean():+.2f} deg (median {diff.median():+.2f}, '
                    f'hi higher on {(diff > 0).sum()}/{len(both)} pairs).')
        both2 = a_.index.intersection(c_.index)
        d2 = a_[both2] - c_[both2]
        cond_txt += f' hi - unconditional: {d2.mean():+.2f} deg over {len(both2)} pairs (hi higher on {(d2 > 0).sum()}).'
    feas = sims[sims.stacked.fillna(False).astype(bool)].pair_idx.nunique()
    cond_txt += (f'\n\nPairs where at least one of the {len(sims)} simulated proposals (any method) stacked: '
                 f'{feas}/{len(pairs)} (an empirical ceiling for the best-of-K columns).')
    rep = dict(run=a.run, ckpt=ckf['path'], pred_ckpt=ckp['path'] if ckp else None, step=int(ckf['step']),
               train_minutes=round(ckf['elapsed'] / 60, 1), data=ckf.get('data'),
               n_pairs=len(pairs), k=a.k, metrics=mm.to_dict('records'), cond=cond_txt,
               data_reference=ref.to_dict('records'), n_trials_reference=n_ref)
    try:
        rep['best_of_k'] = best_of_k_curves(sims, out / 'best_of_k.png')
    except Exception as e:
        print('best-of-k plot failed', e)
    (out / 'report.json').write_text(json.dumps(rep, indent=1, default=float))
    md = [f'# Placement model evaluation: run {a.run}', '',
          f'flow checkpoint {ckf["path"]} (step {ckf["step"]}, {ckf["elapsed"] / 60:.1f} min training); '
          f'predictor {ckp["path"] if ckp else None} (step {ckp["step"] if ckp else None}); '
          f'data at checkpoint {ckf.get("data")}', '',
          f'{len(pairs)} held-out pairs (both objects val/test), K={a.k} proposals per method per pair, '
          f'all dropped and simulated with PairGen.simulate.', '', fmt_table(mm, len(pairs), a.k), '', cond_txt, '',
          f'guided proposals that fell back to random (top fits no patch): '
          f'{int(mm.loc[mm.method == "guided", "n_fallback_random"].sum())}', '',
          f'## Data reference ({n_ref} trials in the shards)', '', ref.to_string(index=False)]
    (out / 'report.md').write_text('\n'.join(md))
    print('\n'.join(md), flush=True)
    for m in ('fm', 'fm_hi'):
        if m in set(sims.method):
            print(render_sheet(sims[sims.method == m], out / f'samples_{m}.png', seed=a.seed))
            print(render_sheet(sims[sims.method == m], out / f'samples_{m}_init.png', seed=a.seed, init=True))
    fm = sims[sims.method.isin(['fm', 'fm_hi'])]
    if len(fm):
        print(render_sheet(fm, run_dir / 'samples.png', seed=a.seed))


if __name__ == '__main__':
    main()
