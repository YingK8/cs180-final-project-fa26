"""Data for the learned placement model (see MODEL.md).

Two pieces:

1. A packed point-cloud cache of every asset, built once:
       python -m stackgen.dataset --build-cache            # ~2 min, 8 loader processes + GPU farthest-point sampling
   -> data/stackgen/model_cache/clouds.npy   (A, 1024, 6) float16: canonical-frame points (m, unscaled) + normals,
                                             in farthest-point-sampling order (any prefix is a well-spread subset)
      data/stackgen/model_cache/meta.parquet  one row per asset: anno_id, row, category, mass, bbox, com, mtime
   Assets missing from the cache (e.g. synth_ fixtures, or new builds) are computed on the fly by `CloudBank`.

2. Trial tables read from the pair shards (parquet), turned into GPU tensors so a training batch is a pure gather:
   `load_trials(dirs)` -> DataFrame, `TrialTensors(df, bank)` -> tensors on the device.
"""
import argparse
import glob
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import ASSETS, DATA, SYNTH

CACHE = DATA / 'model_cache'
N_CACHE = 1024
SPLIT_ID = {'train': 0, 'val': 1, 'test': 2}
MODE_ID = {'guided': 0, 'random': 1, 'nest': 2, 'perturb': 3}


# ================================================================================================
# point-cloud cache

def _load_one(args):
    anno_id, root = args
    p = Path(root) / f'{anno_id}.npz'
    try:
        with np.load(p, allow_pickle=False) as z:
            pts = z['points'].astype(np.float32)
            nrm = z['normals'].astype(np.float32)
            out = dict(anno_id=str(anno_id), category=str(z['category']), mass=float(z['mass']),
                       bbox_min=z['bbox_min'].astype(np.float32), bbox_max=z['bbox_max'].astype(np.float32),
                       com=z['com'].astype(np.float32), mtime=os.stat(p).st_mtime)
        nrm = np.where(np.isfinite(nrm), nrm, 0.0)
        if len(pts) < 4096:
            idx = np.resize(np.arange(len(pts)), 4096)
            pts, nrm = pts[idx], nrm[idx]
        out['pts'] = np.c_[pts[:4096], nrm[:4096]].astype(np.float32)
        return out
    except Exception as e:                         # pragma: no cover
        return dict(anno_id=str(anno_id), error=f'{type(e).__name__}: {e}')


def fps_order(pts, n, device=None):
    """Farthest-point-sampling order. pts (B, P, 3) float -> (B, n) indices. Starts at the point farthest from the
    centroid (deterministic). Runs on the GPU if available."""
    import torch
    dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    x = torch.as_tensor(pts, dtype=torch.float32, device=dev)
    B, P, _ = x.shape
    idx = torch.empty(B, n, dtype=torch.long, device=dev)
    cur = (x - x.mean(1, keepdim=True)).norm(dim=-1).argmax(1)
    dist = torch.full((B, P), float('inf'), device=dev)
    ar = torch.arange(B, device=dev)
    for i in range(n):
        idx[:, i] = cur
        d = (x - x[ar, cur][:, None]).square().sum(-1)
        dist = torch.minimum(dist, d)
        cur = dist.argmax(1)
    return idx.cpu().numpy()


def cloud_from_points(pts6, n=N_CACHE):
    """(P, 6) points+normals -> (n, 6) float32 in FPS order."""
    o = fps_order(pts6[None, :, :3], n)[0]
    return pts6[o].astype(np.float32)


def build_cache(out=CACHE, workers=8, batch=2048, n=N_CACHE, limit=None):
    from multiprocessing import Pool
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(ASSETS / 'index.csv', dtype={'anno_id': str})
    ids = sorted(set(idx.anno_id[idx.status == 'ok']))
    jobs = [(a, ASSETS) for a in ids if (ASSETS / f'{a}.npz').exists()]
    jobs += [(p.stem, SYNTH) for p in sorted(Path(SYNTH).glob('synth_*.npz'))]
    if limit:
        jobs = jobs[:limit]
    t0 = time.time()
    with Pool(workers) as pool:
        recs = pool.map(_load_one, jobs, chunksize=64)
    bad = [r for r in recs if 'error' in r]
    recs = [r for r in recs if 'error' not in r]
    print(f'loaded {len(recs)} assets ({len(bad)} failed) in {time.time() - t0:.0f}s', flush=True)
    A = len(recs)
    arr = np.lib.format.open_memmap(out / '.clouds.tmp.npy', mode='w+', dtype=np.float16, shape=(A, n, 6))
    for s in range(0, A, batch):
        P = np.stack([r['pts'] for r in recs[s:s + batch]])
        o = fps_order(P[..., :3], n)
        arr[s:s + batch] = np.take_along_axis(P, o[..., None], 1).astype(np.float16)
        print(f'fps {min(s + batch, A)}/{A} {time.time() - t0:.0f}s', flush=True)
    arr.flush()
    del arr
    os.replace(out / '.clouds.tmp.npy', out / 'clouds.npy')
    meta = pd.DataFrame(dict(anno_id=[r['anno_id'] for r in recs], row=np.arange(A),
                             category=[r['category'] for r in recs], mass=[r['mass'] for r in recs],
                             mtime=[r['mtime'] for r in recs]))
    for k in ('bbox_min', 'bbox_max', 'com'):
        v = np.stack([r[k] for r in recs])
        for j, ax in enumerate('xyz'):
            meta[f'{k}_{ax}'] = v[:, j]
    meta.to_parquet(out / 'meta.parquet', index=False)
    print(f'cache: {A} assets -> {out} ({time.time() - t0:.0f}s); failed: {[b["anno_id"] for b in bad[:10]]}')
    return out


class CloudBank:
    """Asset point clouds on the device. `rows(ids)` maps anno_ids to rows (computing missing assets on the fly and
    appending them), `clouds` is the (A, N, 6) float tensor, `mass` (A,) kg at scale 1."""

    def __init__(self, device='cuda', n=N_CACHE, cache=CACHE, dtype=None):
        import torch
        self.torch = torch
        self.device = device
        self.n = n
        cache = Path(cache)
        if (cache / 'clouds.npy').exists():
            arr = np.load(cache / 'clouds.npy', mmap_mode='r')
            meta = pd.read_parquet(cache / 'meta.parquet')
            self.clouds = torch.from_numpy(np.ascontiguousarray(arr[:, :n])).to(device)
            self.ids = list(meta.anno_id)
            self.mass_np = meta.mass.values.astype(np.float32)
            self.category = list(meta.category)
        else:
            self.clouds = torch.zeros(0, n, 6, dtype=torch.float16, device=device)
            self.ids, self.mass_np, self.category = [], np.zeros(0, np.float32), []
        if dtype is not None:
            self.clouds = self.clouds.to(dtype)
        self.row = {a: i for i, a in enumerate(self.ids)}
        self.mass = torch.as_tensor(self.mass_np, device=device)

    def add(self, anno_id, asset=None):
        """Compute and append one asset (from an Asset object or its npz)."""
        torch = self.torch
        if asset is None:
            from .assets import load_asset
            asset = load_asset(anno_id)
        pts = np.c_[np.asarray(asset.points, np.float32), np.nan_to_num(np.asarray(asset.normals, np.float32))]
        c = cloud_from_points(pts, self.n)
        self.clouds = torch.cat([self.clouds, torch.as_tensor(c, dtype=self.clouds.dtype, device=self.device)[None]])
        self.row[str(anno_id)] = len(self.ids)
        self.ids.append(str(anno_id))
        self.mass_np = np.r_[self.mass_np, np.float32(asset.mass)]
        self.category.append(str(asset.category))
        self.mass = torch.as_tensor(self.mass_np, device=self.device)
        return self.row[str(anno_id)]

    def rows(self, ids, add_missing=True):
        out = np.empty(len(ids), np.int64)
        for i, a in enumerate(ids):
            a = str(a)
            r = self.row.get(a)
            if r is None:
                r = self.add(a) if add_missing else -1
            out[i] = r
        return out


# ================================================================================================
# trials

TRIAL_COLS = ['trial_id', 'split', 'mode', 'base_id', 'top_id', 'base_cat', 'top_cat', 'base_scale', 'top_scale',
              'base_rest_idx', 'base_yaw', 'drop_gap', 'base_pose0', 'top_pose0', 'base_pose', 'top_pose', 'stacked',
              'outcome', 'tilt_min_deg', 'tilt_crit_deg', 'tilt_static0', 'blew_up', 'shard', 'scheme',
              'top_min_z', 'height_gain']


def shard_files(dirs):
    fs = []
    for d in dirs:
        fs += sorted(glob.glob(str(Path(d) / '*.parquet')))
    return fs


def load_trials(dirs=None, files=None, verbose=True):
    """All pair trials in the given shard directories (default: pilot + production), with the columns the model
    needs. Pose columns become (n,7) arrays via `pose_array`."""
    if files is None:
        dirs = dirs or [DATA / 'pairs']
        files = shard_files(dirs)
    import pyarrow.parquet as pq
    dfs = []
    for f in files:
        try:
            names = set(pq.read_schema(f).names)
            d = pd.read_parquet(f, columns=[c for c in TRIAL_COLS if c in names])
        except Exception as e:                    # partially written / corrupt: skip
            print(f'skip {f}: {e}')
            continue
        d = d.reindex(columns=TRIAL_COLS)
        d['src'] = Path(f).parent.name if 'pilot' not in str(f) else 'pilot'
        dfs.append(d)
    if not dfs:
        return pd.DataFrame(columns=TRIAL_COLS + ['src'])
    df = pd.concat(dfs, ignore_index=True)
    df['stacked'] = df.stacked.fillna(False).astype(bool)
    if verbose:
        print(f'trials: {len(df)} from {len(files)} shards; stacked {int(df.stacked.sum())}; '
              f'objects {len(set(df.base_id) | set(df.top_id))}')
    return df


def pose_array(col):
    """Series of length-7 lists/arrays (or None) -> (n, 7) float32 with NaN rows for missing."""
    out = np.full((len(col), 7), np.nan, np.float32)
    vals = col.values
    ok = np.array([v is not None and not isinstance(v, float) and len(v) == 7 for v in vals], bool)
    if ok.any():
        out[ok] = np.stack([np.asarray(v, np.float32) for v in vals[ok]])
    return out


class TrialTensors:
    """Trials as device tensors. Fields (all length n): base_row, top_row (CloudBank rows), base_scale, top_scale,
    base_pose0, top_pose0 (initial state), base_pose, top_pose (settled; NaN if blown up), stacked (bool),
    tilt_min (deg, NaN if not stacked), split (0/1/2), mode (0..3)."""

    def __init__(self, df, bank, device='cuda', min_top_z=None):
        import torch
        df = df.reset_index(drop=True)
        self.df = df
        self.n = len(df)
        t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
        self.base_row = t(bank.rows(df.base_id), torch.long)
        self.top_row = t(bank.rows(df.top_id), torch.long)
        self.base_scale = t(df.base_scale.values.astype(np.float32))
        self.top_scale = t(df.top_scale.values.astype(np.float32))
        self.base_pose0 = t(pose_array(df.base_pose0))
        self.top_pose0 = t(pose_array(df.top_pose0))
        self.base_pose = t(pose_array(df.base_pose))
        self.top_pose = t(pose_array(df.top_pose))
        self.stacked = t(df.stacked.values.astype(bool), torch.bool)
        tilt = df.tilt_min_deg.values.astype(np.float32)
        ts0 = df['tilt_static0'] if 'tilt_static0' in df else pd.Series([None] * len(df))
        rocking = (ts0.astype('object') == False).values                       # noqa: E712  (SPEC: treat tilt as ~0)
        tilt = np.where(rocking & np.isfinite(tilt), 0.0, tilt).astype(np.float32)
        self.n_rocking = int((rocking & df.stacked.values).sum())
        self.tilt_min = t(tilt)
        self.split = t(df.split.map(SPLIT_ID).fillna(-1).values.astype(np.int64), torch.long)
        self.mode = t(df['mode'].map(MODE_ID).fillna(-1).values.astype(np.int64), torch.long)
        ok0 = torch.isfinite(self.base_pose0).all(1) & torch.isfinite(self.top_pose0).all(1)
        ok1 = torch.isfinite(self.base_pose).all(1) & torch.isfinite(self.top_pose).all(1)
        self.valid_pred = ok0                                          # usable for the outcome predictor
        self.valid_flow = ok1 & self.stacked & torch.isfinite(self.tilt_min)   # usable for the flow model
        if min_top_z is not None and 'top_min_z' in df:          # drop positives whose top barely clears the floor
            tz = df.top_min_z.astype(float).fillna(-1.0).values
            low = t(tz < min_top_z, torch.bool)
            self.n_low_top = int((low & self.valid_flow).sum())
            self.valid_flow = self.valid_flow & ~low

    def index(self, split, flow):
        import torch
        m = (self.split == SPLIT_ID[split]) & (self.valid_flow if flow else self.valid_pred)
        return torch.nonzero(m).view(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build-cache', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--out', default=str(CACHE))
    a = ap.parse_args()
    if a.build_cache:
        build_cache(Path(a.out), workers=a.workers, limit=a.limit)
    else:
        df = load_trials()
        print(df.groupby(['split', 'mode']).stacked.agg(['sum', 'count']))


if __name__ == '__main__':
    main()
