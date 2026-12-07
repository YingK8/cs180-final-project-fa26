"""Learned contact model on local height patches (object-agnostic). See GENERALIZE.md, step 3.

    python -m stackgen.contact_train --minutes 10          # trains on data/stackgen/contact/features.parquet + patches.npy
    python -m stackgen.contact_train --eval-only           # re-evaluate the saved weights

Input per placement (proposal pose, A dropped onto B): 4 height patches (B top / A bottom, 32 x 32 at 1 cm around
A's centre of mass, and the same over 1.25 x A's size) plus their two gaps, and 21 scalars (analytic score from
contact.py, masses, sizes). Output: P(stacked), min tilt / 45 deg. Trained on train-split PartNet trials with no
object from the held-out categories (contact_eval.HOLDOUT_CATS).
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from .contact_eval import FEAT_COLS, HOLDOUT_CATS, OUT

W_PATH = OUT / 'contact_net.pt'


def auroc(y, s):
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def make_x(P, F, stats=None):
    P = P.astype(np.float32)
    gap = np.stack([np.clip(P[:, 1] - P[:, 0], -2, 2), np.clip(P[:, 3] - P[:, 2], -1, 1)], 1)
    X = np.concatenate([P, gap], 1)
    S = F[FEAT_COLS].to_numpy(np.float32)
    S = np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)
    if stats is None:
        stats = dict(mu=S.mean(0).tolist(), sd=(S.std(0) + 1e-6).tolist())
    S = (S - np.array(stats['mu'], np.float32)) / np.array(stats['sd'], np.float32)
    return X, S, stats


def build_net(patches=True):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.patches = patches
            if patches:
                c = 32
                self.cnn = nn.Sequential(
                    nn.Conv2d(6, c, 3, padding=1), nn.GELU(),
                    nn.Conv2d(c, 2 * c, 3, stride=2, padding=1), nn.GroupNorm(8, 2 * c), nn.GELU(),
                    nn.Conv2d(2 * c, 2 * c, 3, stride=2, padding=1), nn.GroupNorm(8, 2 * c), nn.GELU(),
                    nn.Conv2d(2 * c, 4 * c, 3, stride=2, padding=1), nn.GroupNorm(8, 4 * c), nn.GELU(),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.mlp_s = nn.Sequential(nn.Linear(len(FEAT_COLS), 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
            self.head = nn.Sequential(nn.Linear(64 + (128 if patches else 0), 128), nn.GELU(), nn.Dropout(0.1),
                                      nn.Linear(128, 2))

        def forward(self, x, s):
            import torch
            h = self.mlp_s(s)
            if self.patches:
                h = torch.cat([h, self.cnn(x)], 1)
            return self.head(h)

    return Net()


def predict(net, X, S, device, bs=4096):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(S), bs):
            o = net(torch.as_tensor(X[i:i + bs], device=device), torch.as_tensor(S[i:i + bs], device=device))
            out.append(o.float().cpu().numpy())
    o = np.concatenate(out)
    return 1 / (1 + np.exp(-o[:, 0])), o[:, 1] * 45.0


def train(X, S, y, t, tm, Xv, Sv, yv, minutes, device, patches=True, seed=0, log=print):
    import torch
    import torch.nn.functional as Fn
    torch.manual_seed(seed)
    net = build_net(patches).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    Xg = torch.as_tensor(X, device=device)
    Sg = torch.as_tensor(S, device=device)
    yg = torch.as_tensor(y, dtype=torch.float32, device=device)
    tg = torch.as_tensor(t / 45.0, dtype=torch.float32, device=device)
    mg = torch.as_tensor(tm, dtype=torch.float32, device=device)
    n = len(S)
    best, best_sd, step, t0 = -1, None, 0, time.time()
    epochs = 0
    while time.time() - t0 < minutes * 60 and epochs < 60:
        net.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, 512):
            j = perm[i:i + 512]
            xb = Xg[j]
            if np.random.rand() < 0.5:                       # mirror augmentation (labels are mirror invariant)
                xb = xb.flip(-1)
            o = net(xb, Sg[j])
            loss = Fn.binary_cross_entropy_with_logits(o[:, 0], yg[j]) \
                + 2.0 * ((o[:, 1] - tg[j]) ** 2 * mg[j]).sum() / mg[j].sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        epochs += 1
        pv, _ = predict(net, Xv, Sv, device)
        a = auroc(yv, pv)
        if a > best:
            best = a
            best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
        log(f'epoch {epochs} step {step} loss {loss.item():.3f} val auroc {a:.4f} ({time.time() - t0:.0f}s)')
    net.load_state_dict(best_sd)
    return net, dict(epochs=epochs, steps=step, val_auroc=best, seconds=time.time() - t0)


def metrics(y, p, thr, tilt_true=None, tilt_pred=None, st=None):
    y = np.asarray(y, bool)
    d = dict(n=int(len(y)), pos=int(y.sum()), auroc=auroc(y, p), acc=float(((np.asarray(p) > thr) == y).mean()),
             correct=int(((np.asarray(p) > thr) == y).sum()))
    if tilt_true is not None and st is not None and st.sum() > 2:
        a, b = np.asarray(tilt_true)[st], np.asarray(tilt_pred)[st]
        d.update(tilt_r=float(np.corrcoef(a, b)[0, 1]), tilt_mae=float(np.median(np.abs(a - b))), n_tilt=int(st.sum()))
    return d


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=10)
    ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    F = pd.read_parquet(OUT / 'features.parquet')
    P = np.load(OUT / 'patches.npy', mmap_mode='r')
    ok = F.ok.fillna(False).values.astype(bool)
    hold = F.base_cat.isin(HOLDOUT_CATS).values | F.top_cat.isin(HOLDOUT_CATS).values
    y = F.stacked.values.astype(bool)
    tilt = np.where(F.tilt_static0.fillna(True).values.astype(bool), F.tilt_min_deg.fillna(0).values, 0.0)
    tr = ok & (F.split.values == 'train') & ~hold
    va = ok & (F.split.values == 'val') & ~hold
    te = ok & (F.split.values == 'test') & ~hold
    ho = ok & hold
    X, S, stats = make_x(np.asarray(P[tr]), F[tr])
    Xv, Sv, _ = make_x(np.asarray(P[va]), F[va], stats)
    print(f'train {tr.sum()} val {va.sum()} test {te.sum()} held-out-category {ho.sum()}', flush=True)
    res = dict(stats=stats, sizes=dict(train=int(tr.sum()), val=int(va.sum()), test=int(te.sum()), holdcat=int(ho.sum())))
    nets = {}
    for name, use_p in (('patch', True), ('scalar', False)):
        path = OUT / f'contact_net_{name}.pt'
        if a.eval_only and path.exists():
            net = build_net(use_p).to(a.device)
            ck = torch.load(path, map_location=a.device)
            net.load_state_dict(ck['model'])
            res[f'train_{name}'] = ck.get('info')
        else:
            net, info = train(X, S, y[tr], tilt[tr], y[tr], Xv, Sv, y[va], a.minutes / 2, a.device, use_p)
            torch.save(dict(model=net.state_dict(), stats=stats, patches=use_p, info=info), path)
            res[f'train_{name}'] = info
        nets[name] = net
    # thresholds fixed on the validation rows (learned) / training rows (analytic)
    an_thr_grid = np.linspace(-20, 20, 81)
    acc_tr = [((F.stands_score.values[tr] > t_) == y[tr]).mean() for t_ in an_thr_grid]
    an_thr = float(an_thr_grid[int(np.argmax(acc_tr))])
    res['analytic_threshold_deg'] = an_thr
    out = {}
    for split_name, m in (('test (held-out objects)', te), ('val', va), ('held-out categories', ho)):
        st = m & y
        row = dict(analytic=metrics(y[m], F.stands_score.values[m], an_thr, tilt[m], F.tilt_min.values[m], y[m]))
        Xm, Sm, _ = make_x(np.asarray(P[m]), F[m], stats)
        for name, net in nets.items():
            p, tp = predict(net, Xm, Sm, a.device)
            row[name] = metrics(y[m], p, 0.5, tilt[m], tp, y[m])
            F.loc[m, f'p_{name}'] = p
            F.loc[m, f'tilt_{name}'] = tp
        out[split_name] = row
    # zero-shot on the simulated scan proposals
    sf = OUT / 'sim_features_k8.parquet'
    if sf.exists():
        G_ = pd.read_parquet(sf)
        GP = np.load(OUT / 'sim_patches_k8.npy', mmap_mode='r')
        groups = pd.read_parquet(OUT / 'groups.parquet')[['pair_idx', 'group']]
        G_ = G_.merge(groups, on='pair_idx', how='left')
        okg = G_.ok.fillna(False).values.astype(bool)
        Xg, Sg, _ = make_x(np.asarray(GP)[okg], G_[okg], stats)
        yg = G_.stacked.values.astype(bool)[okg]
        tg = G_.tilt_min_deg.fillna(0).values[okg]
        pr = {n: predict(net, Xg, Sg, a.device) for n, net in nets.items()}
        sub = G_[okg].copy()
        for n in nets:
            sub[f'p_{n}'], sub[f'tilt_{n}'] = pr[n]
        sub.to_parquet(OUT / 'sim_scored_contact.parquet', index=False)
        for grp in ('ss', 'sp', 'ps', 'pp'):
            mm = (sub.group == grp).values
            row = dict(analytic=metrics(yg[mm], sub.stands_score.values[mm], an_thr, tg[mm], sub.tilt_min.values[mm], yg[mm]))
            for n in nets:
                row[n] = metrics(yg[mm], pr[n][0][mm], 0.5, tg[mm], pr[n][1][mm], yg[mm])
            out[f'scan group {grp}'] = row
    res['results'] = out
    F[[c for c in F.columns if c.startswith('p_') or c.startswith('tilt_patch') or c.startswith('tilt_scalar')]
      + ['trial_id']].to_parquet(OUT / 'features_scored.parquet', index=False)
    (OUT / 'contact_train_results.json').write_text(json.dumps(res, indent=1, default=float))
    for k, v in out.items():
        print(k)
        for n, d in v.items():
            print(f'   {n:9s} ' + ' '.join(f'{kk}={vv:.3f}' if isinstance(vv, float) else f'{kk}={vv}' for kk, vv in d.items()))


if __name__ == '__main__':
    main()
