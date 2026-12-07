"""Train the placement flow model and the outcome predictor on the pair shards (see MODEL.md).

    python -m stackgen.train_placement --minutes 55 --run fm1            # pilot + production shards present at start
    python -m stackgen.train_placement --minutes 3 --run smoke --overfit 64 --no-aug

Both networks train in the same loop (one step each), on the GPU, with batches gathered from device tensors (no
DataLoader). Checkpoints (model, EMA, optimiser, step, elapsed) go to data/stackgen/runs/<run>/{flow,pred}.pt every
few minutes; rerunning the same command resumes until --minutes of training have been done in total.
New shards are re-globbed every --reglob minutes (train split only is ever trained on).
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import CloudBank, TrialTensors, load_trials, SPLIT_ID
from .model import (PlacementNet, build_scene, ema_update, mirror_scene, pose_points, quat_to_mat, scene_scalars,
                    world_to_frame)
from .paths import DATA

RUNS = DATA / 'runs'


# ================================================================================================
# batches

def make_batch(tt, bank, idx, settled, aug, gen=None, net=None, mirror=False):
    """-> scene dict, scalars (B,4), x (B,9) top pose in F (raw), and labels. `net` picks the point subset."""
    B = len(idx)
    dev = idx.device
    br, tr = tt.base_row[idx], tt.top_row[idx]
    if net is not None:
        sub = net.point_subset(bank.clouds.shape[1], aug, dev, gen)
        cb, ct = bank.clouds[br][:, sub].float(), bank.clouds[tr][:, sub].float()
    else:
        cb, ct = bank.clouds[br].float(), bank.clouds[tr].float()
    bs, ts = tt.base_scale[idx], tt.top_scale[idx]
    bp = tt.base_pose[idx] if settled else tt.base_pose0[idx]
    tp = tt.top_pose[idx] if settled else tt.top_pose0[idx]
    ctx = pose_points(cb, bs, bp)[:, None]
    yaw = torch.rand(B, device=dev, generator=gen) * 2 * math.pi if aug else torch.zeros(B, device=dev)
    sc = build_scene(ctx, torch.ones(B, 1, dtype=torch.bool, device=dev), ct, ts, yaw)
    x = world_to_frame(tp[:, :3], quat_to_mat(tp[:, 3:]), sc)
    scal = scene_scalars(sc, ts, bank.mass[tr] * ts ** 3, bank.mass[br] * bs ** 3)
    if aug and mirror:
        sc, x = mirror_scene(sc, x, torch.rand(B, device=dev, generator=gen) < 0.5)
    return sc, scal, x, dict(stacked=tt.stacked[idx], tilt=tt.tilt_min[idx])


def flow_loss(net, sc, scal, x, tilt, p_drop=0.2, gen=None, t=None, x0=None):
    B = x.shape[0]
    dev = x.device
    x1 = net.to_std(x)
    x0 = torch.randn(x1.shape, device=dev, generator=gen) if x0 is None else x0
    t = torch.rand(B, device=dev, generator=gen) if t is None else t
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    drop = torch.rand(B, device=dev, generator=gen) < p_drop
    with torch.autocast('cuda', dtype=torch.bfloat16):
        enc = net.encode(sc)
        v = net(enc, xt, scal, t=t, cond=tilt, cond_drop=drop)
    err = (v.float() - (x1 - x0)).square()
    return err.mean(), err.mean(0).detach()


def pred_loss(net, sc, scal, x, lab):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        enc = net.encode(sc)
        out = net(enc, x, scal).float()
    y = lab['stacked'].float()
    bce = F.binary_cross_entropy_with_logits(out[:, 0], y)
    m = (lab['stacked'] & torch.isfinite(lab['tilt'])).float()
    target = torch.nan_to_num(lab['tilt'], nan=0.0) / 45.0
    tl = (F.smooth_l1_loss(out[:, 1], target, beta=0.05, reduction='none') * m).sum() / m.sum().clamp_min(1.0)
    return bce + tl, bce.detach(), tl.detach(), out.detach()


def auc(scores, y):
    scores, y = np.asarray(scores), np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        return float('nan')
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def val_indices(tt, ids):
    """Rows of tt whose trial_id is in the frozen validation id set (stable across re-globs)."""
    m = torch.as_tensor(tt.df.trial_id.isin(ids).values, device=tt.split.device)
    return torch.nonzero(m).view(-1)


@torch.no_grad()
def validate(flow, pred, tt, bank, n_flow=2048, n_pred=4096, val_ids=None):
    """val_ids: dict(flow=set, pred=set) of trial_ids frozen at the start of the run (else the first n rows)."""
    out = {}
    g = torch.Generator(device='cuda').manual_seed(123)
    idx = val_indices(tt, val_ids['flow']) if val_ids else tt.index('val', flow=True)
    if flow is not None and len(idx):
        idx = idx[:n_flow]
        tot, n = 0.0, 0
        for s in range(0, len(idx), 512):
            j = idx[s:s + 512]
            sc, scal, x, lab = make_batch(tt, bank, j, settled=True, aug=True, gen=g, net=flow)
            t = (torch.arange(len(j), device='cuda') + 0.5) / len(j)
            l, _ = flow_loss(flow, sc, scal, x, lab['tilt'], p_drop=0.0, gen=g, t=t)
            tot += float(l) * len(j)
            n += len(j)
        out['val_flow'] = tot / n
        out['n_val_flow'] = n
    idx = val_indices(tt, val_ids['pred']) if val_ids else tt.index('val', flow=False)
    if pred is not None and len(idx):
        idx = idx[:n_pred]
        P, Y, T, Tt = [], [], [], []
        for s in range(0, len(idx), 512):
            j = idx[s:s + 512]
            sc, scal, x, lab = make_batch(tt, bank, j, settled=False, aug=False, net=pred)
            _, _, _, o = pred_loss(pred, sc, scal, x, lab)
            P.append(torch.sigmoid(o[:, 0]).cpu()); T.append((o[:, 1] * 45).cpu())
            Y.append(lab['stacked'].cpu()); Tt.append(lab['tilt'].cpu())
        P, Y, T, Tt = torch.cat(P).numpy(), torch.cat(Y).numpy(), torch.cat(T).numpy(), torch.cat(Tt).numpy()
        eps = 1e-6
        out['val_bce'] = float(-np.mean(Y * np.log(P + eps) + (1 - Y) * np.log(1 - P + eps)))
        out['val_acc'] = float(np.mean((P > 0.5) == Y))
        out['val_auc'] = auc(P, Y)
        out['val_base_rate'] = float(Y.mean())
        m = Y & np.isfinite(Tt)
        out['val_tilt_mae'] = float(np.mean(np.abs(T[m] - Tt[m]))) if m.any() else float('nan')
        out['val_tilt_mae_const'] = float(np.mean(np.abs(np.median(Tt[m]) - Tt[m]))) if m.any() else float('nan')
        out['n_val_pred'] = int(len(Y))
    return out


# ================================================================================================
# training

def set_stats(nets, tt, bank, n=8192):
    """Translation mean/std in F over train successes (with yaw augmentation)."""
    idx = tt.index('train', flow=True)
    idx = idx[torch.randperm(len(idx), device=idx.device)[:n]]
    xs = []
    for s in range(0, len(idx), 1024):
        _, _, x, _ = make_batch(tt, bank, idx[s:s + 1024], settled=True, aug=True, net=nets[0])
        xs.append(x[:, :3])
    x = torch.cat(xs)
    mean, std = x.mean(0), x.std(0).clamp_min(0.05)
    mean[:2] = 0.0                                   # yaw-augmented: xy mean is 0 by symmetry
    std[:2] = x[:, :2].std().clamp_min(0.05)
    for net in nets:
        net.t_mean.copy_(mean)
        net.t_std.copy_(std)
    return mean.tolist(), std.tolist()


def save(path, net, ema, opt, step, elapsed, extra):
    tmp = Path(str(path) + '.tmp')
    torch.save(dict(cfg=net.cfg, model=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                    elapsed=elapsed, **extra), tmp)
    tmp.replace(path)


def plot_log(run_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [json.loads(l) for l in open(run_dir / 'log.jsonl')]
    tr = [r for r in rows if 'loss_flow' in r]
    va = [r for r in rows if 'val_flow' in r or 'val_bce' in r]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    if tr:
        st = np.array([r['step'] for r in tr])
        def smooth(v, k=20):
            v = np.asarray(v, float)
            return np.convolve(v, np.ones(k) / k, mode='valid') if len(v) > k else v
        lf = smooth([r['loss_flow'] for r in tr])
        ax[0].plot(st[len(st) - len(lf):], lf, label='train flow (smoothed)')
        if 'loss_bce' in tr[0]:
            lb = smooth([r['loss_bce'] for r in tr])
            ax[1].plot(st[len(st) - len(lb):], lb, label='train BCE')
            lt = smooth([r['loss_tilt'] for r in tr])
            ax[2].plot(st[len(st) - len(lt):], lt, label='train tilt huber')
    vf = [r for r in va if 'val_flow' in r]
    if vf:
        ax[0].plot([r['step'] for r in vf], [r['val_flow'] for r in vf], 'o-', label='val flow (EMA)')
    vb = [r for r in va if 'val_bce' in r]
    if vb:
        ax[1].plot([r['step'] for r in vb], [r['val_bce'] for r in vb], 'o-', label='val BCE (EMA)')
        a2 = ax[1].twinx()
        a2.plot([r['step'] for r in vb], [r['val_auc'] for r in vb], 's--', color='g', label='val AUC')
        a2.set_ylabel('AUC')
        ax[2].plot([r['step'] for r in vb], [r['val_tilt_mae'] / 45 for r in vb], 'o-', label='val tilt MAE / 45')
    for a, t in zip(ax, ('flow matching MSE', 'predictor: stacked BCE', 'predictor: min tilt')):
        a.set_title(t); a.set_xlabel('step'); a.legend(loc='upper right'); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / 'loss.png', dpi=90)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--minutes', type=float, default=55.0, help='total training wall time (over resumes)')
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--dim', type=int, default=256)
    ap.add_argument('--depth', type=int, default=6)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--centers', type=int, default=32)
    ap.add_argument('--k', type=int, default=24)
    ap.add_argument('--n-pool', type=int, default=544, help='points per object fed to the tokenizer')
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--dropout-pred', type=float, default=None, help='predictor dropout (default: --dropout)')
    ap.add_argument('--wd-pred', type=float, default=None, help='predictor weight decay (default: --wd)')
    ap.add_argument('--pred-every', type=int, default=1, help='one predictor step every N flow steps')
    ap.add_argument('--mirror', type=int, default=0, help='1: random x-mirroring of whole scenes (augmentation)')
    ap.add_argument('--min-top-z', type=float, default=None,
                    help='flow targets only: drop stacked trials whose top is less than this (m) above the floor')
    ap.add_argument('--p-drop', type=float, default=0.2, help='stability-condition dropout (for CFG)')
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--dirs', nargs='*', default=[str(DATA / 'pairs')],
                    help='shard dirs (default: production only; pilot shards used stale geometry / float32 poses)')
    ap.add_argument('--reglob', type=float, default=10.0, help='minutes between re-reading the shard dirs (0: never)')
    ap.add_argument('--val-every', type=float, default=4.0, help='minutes')
    ap.add_argument('--ckpt-every', type=float, default=5.0, help='minutes')
    ap.add_argument('--overfit', type=int, default=0, help='train on only this many train successes (smoke test)')
    ap.add_argument('--no-aug', action='store_true')
    ap.add_argument('--no-pred', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run_dir = RUNS / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'args.json').write_text(json.dumps(vars(a), indent=1))
    logf = open(run_dir / 'log.jsonl', 'a')

    def log(d):
        logf.write(json.dumps(d) + '\n')
        logf.flush()

    dev = 'cuda'
    bank = CloudBank(device=dev)
    files_seen = set()

    def load():
        df = load_trials(a.dirs)
        tt = TrialTensors(df, bank, device=dev, min_top_z=a.min_top_z)
        if a.min_top_z is not None:
            print(f'min-top-z {a.min_top_z}: dropped {getattr(tt, "n_low_top", 0)} low positives', flush=True)
        return df, tt

    df, tt = load()
    tr_flow, tr_pred = tt.index('train', flow=True), tt.index('train', flow=False)
    if a.overfit:
        tr_flow = tr_flow[:a.overfit]
        tr_pred = tr_pred[:a.overfit]
    rs = np.random.default_rng(0)
    vf, vp = tt.index('val', flow=True).cpu().numpy(), tt.index('val', flow=False).cpu().numpy()
    val_ids = dict(flow=set(df.trial_id.values[rs.permutation(vf)[:2048]]),
                   pred=set(df.trial_id.values[rs.permutation(vp)[:4096]]))
    print(f'frozen val set: {len(val_ids["flow"])} successes, {len(val_ids["pred"])} trials', flush=True)
    print(f'train: {len(tr_flow)} successes (flow), {len(tr_pred)} trials (predictor); '
          f'val: {len(tt.index("val", True))} / {len(tt.index("val", False))}', flush=True)

    kw = dict(dim=a.dim, depth=a.depth, heads=a.heads, n_centers=a.centers, k=a.k, n_pool=a.n_pool, dropout=a.dropout)
    flow = PlacementNet('flow', **kw).to(dev)
    kwp = dict(kw, dropout=a.dropout if a.dropout_pred is None else a.dropout_pred)
    pred = None if a.no_pred else PlacementNet('pred', **kwp).to(dev)
    nets = [n for n in (flow, pred) if n is not None]
    wds = [a.wd, a.wd if a.wd_pred is None else a.wd_pred]
    opts = [torch.optim.AdamW(n.parameters(), lr=a.lr, weight_decay=w, betas=(0.9, 0.99), fused=True)
            for n, w in zip(nets, wds)]
    step, elapsed0 = 0, 0.0
    if (run_dir / 'flow.pt').exists():
        ck = torch.load(run_dir / 'flow.pt', map_location=dev, weights_only=False)
        flow.load_state_dict(ck['model'])
        opts[0].load_state_dict(ck['opt'])
        step, elapsed0 = ck['step'], ck['elapsed']
        emas = [copy.deepcopy(flow)]
        emas[0].load_state_dict(ck['ema'])
        if pred is not None and (run_dir / 'pred.pt').exists():
            ckp = torch.load(run_dir / 'pred.pt', map_location=dev, weights_only=False)
            pred.load_state_dict(ckp['model'])
            opts[1].load_state_dict(ckp['opt'])
            emas.append(copy.deepcopy(pred))
            emas[1].load_state_dict(ckp['ema'])
        elif pred is not None:
            emas.append(copy.deepcopy(pred))
        print(f'resumed at step {step}, {elapsed0 / 60:.1f} min done', flush=True)
        stats = dict(t_mean=flow.t_mean.tolist(), t_std=flow.t_std.tolist())
    else:
        m, s = set_stats(nets, tt, bank)
        stats = dict(t_mean=m, t_std=s)
        emas = [copy.deepcopy(n) for n in nets]
    for e in emas:
        e.eval().requires_grad_(False)
    print('t stats', stats, flush=True)
    print('params:', {n.kind: sum(p.numel() for p in n.parameters()) / 1e6 for n in nets}, 'M', flush=True)
    data_info = dict(n_trials=int(tt.n), n_train_success=int(len(tr_flow)), n_train_trials=int(len(tr_pred)),
                     n_objects=int(len(set(df.base_id) | set(df.top_id))))
    log(dict(event='start', step=step, time=time.strftime('%H:%M:%S'), **data_info, **stats))

    budget = a.minutes * 60
    t_start = time.time() - elapsed0
    t_val = t_ckpt = t_reglob = time.time()
    warm = 500
    g = torch.Generator(device=dev).manual_seed(a.seed + step)
    zero = lambda: dict(lf=torch.zeros((), device=dev), lb=torch.zeros((), device=dev), lt=torch.zeros((), device=dev), n=0)
    acc = zero()
    per_dim = torch.zeros(9, device=dev)

    def checkpoint(final=False):
        el = time.time() - t_start
        extra = dict(stats=stats, data=data_info, args=vars(a))
        save(run_dir / 'flow.pt', flow, emas[0], opts[0], step, el, extra)
        if pred is not None:
            save(run_dir / 'pred.pt', pred, emas[1], opts[1], step, el, extra)

    best = dict(flow=float('inf'), pred=float('inf'))
    for nm in ('flow', 'pred'):
        bp = run_dir / f'{nm}_best.pt'
        if bp.exists():
            best[nm] = torch.load(bp, map_location='cpu', weights_only=False).get('val', float('inf'))

    def keep_best(v):
        """Save the EMA weights with the best validation loss so far (flow: val flow MSE; pred: val BCE)."""
        el = time.time() - t_start
        # flow: lowest val flow-matching MSE; predictor: highest val AUC (it is used for ranking; its BCE degrades
        # first through over-confidence)
        for nm, key, sgn, net, ema in (('flow', 'val_flow', 1.0, flow, emas[0]), ('pred', 'val_auc', -1.0, pred, emas[-1])):
            if net is None or key not in v or not np.isfinite(v[key]) or sgn * v[key] >= best[nm]:
                continue
            best[nm] = sgn * v[key]
            torch.save(dict(cfg=net.cfg, ema=ema.state_dict(), step=step, elapsed=el, val=sgn * v[key], val_metric=key,
                            stats=stats, data=data_info, args=vars(a)), run_dir / f'{nm}_best.pt')

    while True:
        el = time.time() - t_start
        if el >= budget:
            break
        frac = el / budget
        lr = a.lr * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for o in opts:
            for pg in o.param_groups:
                pg['lr'] = lr
        # flow step
        j = tr_flow[torch.randint(len(tr_flow), (a.batch,), device=dev, generator=g)]
        sc, scal, x, lab = make_batch(tt, bank, j, settled=True, aug=not a.no_aug, gen=g, net=flow, mirror=a.mirror)
        lf, pd_ = flow_loss(flow, sc, scal, x, lab['tilt'], p_drop=a.p_drop, gen=g)
        opts[0].zero_grad(set_to_none=True)
        lf.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
        opts[0].step()
        per_dim += pd_
        # predictor step
        if pred is not None and step % a.pred_every == 0:
            j = tr_pred[torch.randint(len(tr_pred), (a.batch,), device=dev, generator=g)]
            sc, scal, x, lab = make_batch(tt, bank, j, settled=False, aug=not a.no_aug, gen=g, net=pred, mirror=a.mirror)
            lp, lb, lt, _ = pred_loss(pred, sc, scal, x, lab)
            opts[1].zero_grad(set_to_none=True)
            lp.backward()
            torch.nn.utils.clip_grad_norm_(pred.parameters(), 1.0)
            opts[1].step()
            acc['lb'] += lb * a.pred_every
            acc['lt'] += lt * a.pred_every
        decay = min(a.ema, (1 + step) / (10 + step))
        for e, n in zip(emas, nets):
            ema_update(e, n, decay)
        acc['lf'] += lf.detach()
        acc['n'] += 1
        step += 1
        if step % 50 == 0:
            n = acc['n']
            rec = dict(step=step, elapsed_min=round((time.time() - t_start) / 60, 2), lr=lr, loss_flow=float(acc['lf']) / n)
            if pred is not None:
                rec.update(loss_bce=float(acc['lb']) / n, loss_tilt=float(acc['lt']) / n)
            log(rec)
            if step % 500 == 0:
                print(json.dumps(rec), 'per-dim', [round(v, 3) for v in (per_dim / n).tolist()], flush=True)
            per_dim.zero_()
            acc = zero()
        now = time.time()
        if now - t_val > a.val_every * 60:
            v = validate(emas[0], emas[1] if pred is not None else None, tt, bank, val_ids=val_ids)
            v.update(step=step, elapsed_min=round((now - t_start) / 60, 2))
            log(v)
            print('VAL', json.dumps(v), flush=True)
            keep_best(v)
            t_val = time.time()
        if now - t_ckpt > a.ckpt_every * 60:
            checkpoint()
            plot_log(run_dir)
            t_ckpt = time.time()
        if a.reglob and now - t_reglob > a.reglob * 60 and not a.overfit:
            try:
                df, tt = load()
                tr_flow, tr_pred = tt.index('train', flow=True), tt.index('train', flow=False)
                data_info = dict(n_trials=int(tt.n), n_train_success=int(len(tr_flow)),
                                 n_train_trials=int(len(tr_pred)), n_objects=int(len(set(df.base_id) | set(df.top_id))))
                log(dict(event='reglob', step=step, time=time.strftime('%H:%M:%S'), **data_info))
                print('reglob', data_info, flush=True)
            except Exception as e:
                print('reglob failed', e, flush=True)
            t_reglob = time.time()

    v = validate(emas[0], emas[1] if pred is not None else None, tt, bank, val_ids=val_ids)
    v.update(step=step, elapsed_min=round((time.time() - t_start) / 60, 2), final=True)
    log(v)
    print('VAL final', json.dumps(v), flush=True)
    keep_best(v)
    checkpoint(final=True)
    plot_log(run_dir)
    log(dict(event='done', step=step, time=time.strftime('%H:%M:%S'), **data_info))
    print('done', step, 'steps', flush=True)


if __name__ == '__main__':
    main()
