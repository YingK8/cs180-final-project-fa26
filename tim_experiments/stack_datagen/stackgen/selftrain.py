"""Fine-tune Kevin's stack_table_model on scenes that passed the bridge's physics. See SELFTRAIN.md.

  data    the model generates scenes on random rectangular tables; bridge.py puts real objects in place of the
          boxes and simulates 5 s; the objects that stayed put are kept, at where they came to rest.
          With --repair, objects that fell or slid are first re-placed by bridge.repair (pulled toward the middle
          of their support, shifted 1-4 cm, or turned), so the kept scenes also show where they should have gone
  train   fine-tune the placement and support parts of the model on the kept scenes (class choice is frozen)

The fine-tuned weights are scored with benchmark.py on the 8 held-out table outlines, which `data` never uses.

Run from tim_experiments/stack_datagen: python -m stackgen.selftrain <command>
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np

from . import benchmark as M
from . import bridge as B
from . import geometry as G
from .paths import DATA

OUT = DATA / 'selftrain'
KEEP_MOVE_M, KEEP_TURN_DEG = M.MOVE_M, M.TURN_DEG      # an object is kept if it passes the DSS rule
REPAIR_MOVES = 20        # changes tried per failed object (pull to the support's middle, then 1 and 2 cm shifts)
TRAINED = ('support_query', 'support_key', 'table_support', 'support_input', 'noisy_placement_input',
           'flow_time_input', 'pose_decoder', 'velocity_head')   # everything after the scene encoder but class_head


def _print(*a, **k):
    print(*a, **k, flush=True)


# =================================================================================================
# 1. data

def random_outline(rng, points=64):
    """A rectangular table as Kevin's outlines are stored: `points` points evenly along the perimeter,
    counter-clockwise, centred. Half are axis-aligned, half turned by a random angle."""
    w = rng.uniform(0.5, 2.0)
    h = rng.uniform(0.45, min(w, 1.2))
    c = np.array([[w, h], [-w, h], [-w, -h], [w, -h]]) / 2
    c = np.roll(c, int(rng.integers(4)), 0)
    if rng.random() < 0.5:
        c = c @ G.rot2(rng.uniform(-math.pi / 2, math.pi / 2)).T
    edge = np.roll(c, -1, 0) - c
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(edge, axis=1))]
    d = np.arange(points) * cum[-1] / points
    k = np.clip(np.searchsorted(cum, d, side='right') - 1, 0, 3)
    return c[k] + edge[k] * ((d - cum[k]) / (cum[k + 1] - cum[k]))[:, None]


def _generate_chunk(args):
    """Scenes `ids` (one outline, table type and seed each) from the trained model, on the GPU if there is one."""
    ids, weights, seed0 = args
    import torch
    gen, model, g = M.load_generator(weights=weights)
    types = g['TABLE_TYPES']
    out = []
    for i in ids:
        rng = np.random.default_rng([seed0, i])
        outline = random_outline(rng)
        ttype = int(i) % len(types)
        g['tables'] = {'table_outlines': torch.tensor(outline, dtype=torch.float32)[None]}
        g['table_tensors'] = {'table_sources': torch.full((1,), g['SOURCE_NAMES'].index('MesaTask'), device=g['device']),
                              'table_types': torch.full((1,), ttype, device=g['device'])}
        boxes, supports = gen(model, 0, seed=int(seed0 * 1_000_003 + i))
        boxes = boxes.numpy()
        out.append(dict(id=int(i), table_type=types[ttype], table_outline=np.round(outline, 5).tolist(),
                        boxes=boxes.round(5).tolist(), classes=[g['CLASS_NAMES'][int(c)] for c in boxes[:, 6]],
                        supports=[int(v) for v in supports]))
    return out


def _inside_convex(outline, xy):
    e = np.roll(outline, -1, 0) - outline
    cross = e[:, 0] * (xy[1] - outline[:, 1]) - e[:, 1] * (xy[0] - outline[:, 0])
    return bool((cross >= -1e-9).all() or (cross <= 1e-9).all())


def settle_scene(d, pool='scans', seed=0, repair=False):
    """One generated scene -> the same scene after the bridge and 5 s of physics, as boxes again.

    Kept: objects that pass the DSS rule, whose box centre is still over their support (or the table), and whose
    support was kept. A kept box takes the xy shift and the turn about z of its real object; its size and class
    do not change and its height follows from its support, as in the model.
    repair: objects that fail the bridge's own verdict (moved >= 2 cm or left their support) are re-placed by
    bridge.repair before the 5 s. Only moves and turns are tried, not other objects, so every fix is a change
    of the layout. `repaired` marks the kept objects that repair moved."""
    sc = B.load_scene(d)
    n = len(sc['boxes'])
    row = dict(id=d['id'], table_type=d['table_type'], table_outline=d['table_outline'], objects=n,
               stacked=int((sc['supports'] >= 0).sum()), boxes=[], classes=[], supports=[], kept=0, kept_stacked=0,
               passed=0, blew_up=False, failed_first=0, repaired=[], kept_repaired=0)
    if n == 0:
        return row
    lay = B.place(sc, B.choose_real(sc, pool, seed), 'real')
    moved = np.zeros(n, bool)
    if repair:
        first = B.build_scene(lay)
        _, per = B.verdict(first, lay, tilt=False, stack_tilt=False)
        first.close()
        row['failed_first'] = int(n - sum(per['ok']))
        if row['failed_first']:
            lay, fixes = B.repair(lay, per, None, max_moves=REPAIR_MOVES)
            for f in fixes:
                if f['fixed']:
                    moved[[f['obj']] + B._descendants(sc['supports'])[f['obj']]] = True
    scene = M.lift_table(B.build_scene(lay))
    start = scene.poses()[1:].copy()
    res = scene.settle(max_time=M.SETTLE_S, min_time=M.SETTLE_S)
    blew = bool(res.blew_up) or B._overflowed(scene)
    final = res.poses[1:]
    ok = (np.asarray(res.disp)[1:] < KEEP_MOVE_M) & (np.asarray(res.rot_deg)[1:] < KEEP_TURN_DEG)
    scene.close()
    row['passed'] = int(ok.sum())
    row['blew_up'] = blew
    if blew:
        return row
    new, new_index = [], {}
    for i in range(n):                                       # supports come first in his scenes
        s = int(sc['supports'][i])
        if not ok[i] or (s >= 0 and s not in new_index):
            continue
        b, ch = sc['boxes'][i].copy(), lay.choices[i]
        R = G.quat_to_mat(final[i, 3:]) @ G.quat_to_mat(ch.quat_d).T       # the object's yaw now (bridge._object_pose)
        yaw = math.atan2(R[1, 0], R[0, 0])
        b[:2] = final[i, :2] + G.rot2(yaw) @ (ch.scale * ch.ctr[:2])
        b[7] = (yaw - ch.yaw_offset + math.pi / 2) % math.pi - math.pi / 2
        if s < 0:
            if not _inside_convex(sc['outline'], b[:2]):
                continue
            b[2] = b[5] / 2
        else:
            sb = new[new_index[s]]
            local = G.rot2(-sb[7]) @ (b[:2] - sb[:2])
            if (np.abs(local) > sb[3:5] / 2).any():
                continue
            b[2] = sb[2] + sb[5] / 2 + b[5] / 2
        new_index[i] = len(new)
        new.append(b)
        row['supports'].append(-1 if s < 0 else new_index[s])
        row['classes'].append(sc['classes'][i])
        row['repaired'].append(bool(moved[i]))
    row['boxes'] = [np.round(b, 5).tolist() for b in new]
    row['kept'] = len(new)
    row['kept_stacked'] = sum(v >= 0 for v in row['supports'])
    row['kept_repaired'] = int(sum(row['repaired']))
    return row


def _settle_task(args):
    d, pool, repair = args
    try:
        return settle_scene(d, pool, seed=d['id'], repair=repair)
    except Exception as e:
        return dict(id=d['id'], error=f'{type(e).__name__}: {e}')


def make_data(n=4000, name='bridge', pool='scans', gen_workers=4, workers=16, seed=0, weights=None, repair=False,
              scenes_from=None, log=_print):
    """<OUT>/<name>/generated.json and settled.json. scenes_from: reuse the generated scenes of another data set."""
    import multiprocessing as mp
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context('spawn')
    t0 = time.time()
    gen_path = out / 'generated.json'
    if scenes_from and not gen_path.exists():
        gen_path.write_text((OUT / scenes_from / 'generated.json').read_text())
    if gen_path.exists() and len(json.loads(gen_path.read_text())) == n:
        scenes = json.loads(gen_path.read_text())
    else:
        chunks = [list(c) for c in np.array_split(np.arange(n), max(1, n // 50))]
        scenes = []
        with ctx.Pool(gen_workers) as p:
            for k, part in enumerate(p.imap(_generate_chunk, [(c, weights, seed) for c in chunks])):
                scenes += part
                if log and (k + 1) % 10 == 0:
                    log(f'[data] generated {len(scenes)}/{n} scenes, {time.time() - t0:.0f} s')
        gen_path.write_text(json.dumps(scenes))
    if log:
        log(f'[data] {len(scenes)} scenes, {sum(len(s["boxes"]) for s in scenes)} objects, '
            f'{sum(v >= 0 for s in scenes for v in s["supports"])} stacked; {time.time() - t0:.0f} s')
    B.get_index(pool)
    rows, t1 = [], time.time()
    with ctx.Pool(workers) as p:
        for k, r in enumerate(p.imap_unordered(_settle_task, [(s, pool, repair) for s in scenes], chunksize=4)):
            rows.append(r)
            if log and (k + 1) % 250 == 0:
                log(f'[data] settled {k + 1}/{n} scenes, {time.time() - t1:.0f} s')
    rows.sort(key=lambda r: r['id'])
    good = [r for r in rows if 'error' not in r and not r.get('blew_up')]
    tot = lambda k: sum(r[k] for r in good)
    stats = dict(scenes=len(rows), errors=sum('error' in r for r in rows), blew_up=sum(bool(r.get('blew_up')) for r in rows),
                 objects=tot('objects'), stacked=tot('stacked'), passed=tot('passed'), kept=tot('kept'),
                 kept_stacked=tot('kept_stacked'), failed_first=tot('failed_first'), kept_repaired=tot('kept_repaired'),
                 kept_repaired_stacked=sum(a and v >= 0 for r in good for a, v in zip(r['repaired'], r['supports'])),
                 repair=repair, pool=pool, seed=seed, seconds=time.time() - t0)
    (out / 'settled.json').write_text(json.dumps(dict(stats=stats, rows=rows)))
    if log:
        log(f'[data] {json.dumps(stats)}')
    return stats


# =================================================================================================
# 2. fine-tuning

def train(name='bridge', steps=2000, lr=5e-5, batch=256, seed=0, device=None, log=_print):
    """Fine-tune from the trained weights with his training code (cell `make_training_batch`), on the kept scenes.
    Frozen: the scene encoder, its inputs and class_head, so which objects come next (and when to stop) is
    unchanged for a given table. Trained: what an object rests on and where the flow puts it (TRAINED).
    Writes <OUT>/<name>/stack_table_model.pt (the EMA weights with the best validation loss) and history.json."""
    import torch
    out = OUT / name
    rows = [r for r in json.loads((out / 'settled.json').read_text())['rows']
            if 'error' not in r and not r.get('blew_up') and r['kept'] > 0]
    gen, model, g = M.load_generator(device)
    dev, K = g['device'], g['MAX_TABLE_OBJECTS']
    T = len(rows)
    boxes, supports = torch.zeros(T, K, 8), torch.full((T, K), g['TABLE'])
    counts = torch.zeros(T, dtype=torch.long)
    cls = {c: i for i, c in enumerate(g['CLASS_NAMES'])}
    for t, r in enumerate(rows):
        k = min(r['kept'], K)                                # supports come first, so cutting the tail is safe
        b = torch.tensor(r['boxes'][:k], dtype=torch.float32)
        b[:, 6] = torch.tensor([cls[c] for c in r['classes'][:k]], dtype=torch.float32)
        boxes[t, :k], supports[t, :k], counts[t] = b, torch.tensor(r['supports'][:k]), k
    tables = {'table_outlines': torch.tensor([r['table_outline'] for r in rows], dtype=torch.float32),
              'object_boxes': boxes, 'objects_per_table': counts, 'supports': supports,
              'table_sources': torch.full((T,), g['SOURCE_NAMES'].index('MesaTask')),
              'table_types': torch.tensor([g['TABLE_TYPES'].index(r['table_type']) for r in rows])}
    perm = torch.randperm(T, generator=torch.Generator().manual_seed(seed))
    n_val = max(T // 20, 8)
    g.update(tables=tables, validation_by_source=[perm[:n_val]], training_tables=perm[n_val:], time=time, json=json,
             OUTPUT_DIR=out, WEIGHTS_PATH=None, CRASH_TEST=False, SEED=seed)
    cells = [''.join(c['source']) for c in json.loads(M.NOTEBOOK.read_text())['cells'] if c['cell_type'] == 'code']
    src = M._one(cells, 'def make_training_batch')
    exec(M._between(src, 'BATCH, LEARNING_RATE', 'def train_model'), g)      # his losses and batches, as written
    g['BATCH'] = batch
    for p_name, p in model.named_parameters():
        p.requires_grad = p_name.split('.')[0] in TRAINED
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.995))
    scaler = torch.amp.GradScaler(enabled=g['use_amp'] and g['amp_dtype'] == torch.float16)
    names = ('class', 'support', 'pose', 'overlap', 'boundary')
    score = lambda v: v['support'] + v['pose'] + v['overlap'] + v['boundary']   # class is frozen
    first = g['validation_losses'](model)
    history = [{'step': 0, **first}]
    best = score(first)
    torch.save(model.state_dict(), out / 'stack_table_model.pt')
    if log:
        log(f'[train] {T - n_val} training / {n_val} validation tables, {int(counts.sum())} objects, '
            f'{int((supports >= 0).sum())} stacked; {sum(p.numel() for p in params)} of '
            f'{sum(p.numel() for p in model.parameters())} weights trained')
        log(f'[train] {history[-1]}')
    train_ids, t0 = g['training_tables'].to(dev), time.time()
    torch.manual_seed(seed)
    for step in range(1, steps + 1):
        model.train()
        ids = train_ids[torch.randint(len(train_ids), (batch,), device=dev)]
        losses = g['training_losses'](model, g['make_training_batch'](ids))
        total = sum(losses[1:])                              # no class loss
        if not torch.isfinite(total):
            raise RuntimeError(f'non-finite loss at step {step}')
        opt.zero_grad()
        scaler.scale(total).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema.update_parameters(model)
        if step % 250 == 0 or step == steps:
            v = g['validation_losses'](ema.module)
            history.append({'step': step, 'train': float(total), **v})
            if log:
                log(f'[train] {history[-1]} {time.time() - t0:.0f} s')
            if score(v) < best:
                best = score(v)
                torch.save(ema.module.state_dict(), out / 'stack_table_model.pt')
    (out / 'history.json').write_text(json.dumps(dict(steps=steps, lr=lr, batch=batch, trained=TRAINED, tables=T,
                                                      validation_tables=n_val, history=history), indent=1))
    return history


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('data')
    d.add_argument('--n', type=int, default=4000)
    d.add_argument('--name', default='bridge')
    d.add_argument('--pool', default='scans')
    d.add_argument('--gen-workers', type=int, default=4)
    d.add_argument('--workers', type=int, default=16)
    d.add_argument('--seed', type=int, default=0)
    d.add_argument('--repair', action='store_true')
    d.add_argument('--scenes-from')
    t = sub.add_parser('train')
    t.add_argument('--name', default='bridge')
    t.add_argument('--steps', type=int, default=2000)
    t.add_argument('--lr', type=float, default=5e-5)
    t.add_argument('--batch', type=int, default=256)
    t.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == 'data':
        make_data(a.n, a.name, a.pool, a.gen_workers, a.workers, a.seed, repair=a.repair, scenes_from=a.scenes_from)
    else:
        train(a.name, a.steps, a.lr, a.batch, a.seed)


if __name__ == '__main__':
    main()
