"""Tests for the placement model: rotation representation, frames, yaw equivariance of the frame, and an end-to-end
flow-matching check that a box sampled onto a table lands on the tabletop.

    python tests/test_model.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stackgen.model import (PlacementNet, build_scene, frame_to_world, mat_to_6d, mat_to_quat_np, pose_points,  # noqa
                            quat_to_mat, sample_flow, scene_scalars, sixd_to_mat, world_to_frame, yaw_mat)

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def rand_rot(n, g=None):
    q = torch.randn(n, 4, generator=g)
    return quat_to_mat(q), q / q.norm(dim=-1, keepdim=True)


def test_rotation_roundtrip():
    g = torch.Generator().manual_seed(0)
    R, q = rand_rot(1000, g)
    # orthonormal, det +1
    I = torch.eye(3).expand(1000, 3, 3)
    assert torch.allclose(R @ R.transpose(1, 2), I, atol=1e-5)
    assert torch.allclose(torch.det(R), torch.ones(1000), atol=1e-5)
    # R -> 6D -> R exact
    assert torch.allclose(sixd_to_mat(mat_to_6d(R)), R, atol=1e-5)
    # quat -> R -> quat (up to sign)
    q2 = torch.as_tensor(mat_to_quat_np(R.numpy()), dtype=torch.float32)
    assert torch.allclose(torch.abs((q * q2).sum(-1)), torch.ones(1000), atol=1e-5)
    # projection of an arbitrary 6D vector is a proper rotation, and close to R for a small perturbation
    d = torch.randn(1000, 6, generator=g)
    P = sixd_to_mat(d)
    assert torch.allclose(P @ P.transpose(1, 2), I, atol=1e-5)
    assert torch.allclose(torch.det(P), torch.ones(1000), atol=1e-5)
    Pn = sixd_to_mat(mat_to_6d(R) + 0.01 * torch.randn(1000, 6, generator=g))
    ang = torch.arccos((((Pn.transpose(1, 2) @ R).diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1))
    assert float(ang.max()) < math.radians(3)


def _toy_scene(B=8, yaw=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    cloud_b = torch.cat([torch.rand(B, 256, 3, generator=g) - 0.5, torch.randn(B, 256, 3, generator=g)], -1)
    cloud_t = torch.cat([0.3 * (torch.rand(B, 256, 3, generator=g) - 0.5), torch.randn(B, 256, 3, generator=g)], -1)
    _, qb = rand_rot(B, g)
    pb = torch.cat([torch.randn(B, 3, generator=g), qb], -1)
    ctx = pose_points(cloud_b, torch.ones(B) * 0.9, pb)[:, None]
    sc = build_scene(ctx, torch.ones(B, 1, dtype=torch.bool), cloud_t, torch.ones(B) * 1.1, yaw)
    return sc, ctx, cloud_t


def test_frame_roundtrip():
    g = torch.Generator().manual_seed(1)
    sc, _, _ = _toy_scene(yaw=torch.rand(8, generator=g) * 6.28)
    R, _ = rand_rot(8, g)
    pos = torch.randn(8, 3, generator=g)
    x = world_to_frame(pos, R, sc)
    p2, R2 = frame_to_world(x, sc)
    assert torch.allclose(p2, pos, atol=1e-5) and torch.allclose(R2, R, atol=1e-5)


def test_frame_yaw_equivariance():
    """Yawing the whole world by phi and then building the frame with yaw=-phi gives the same network inputs."""
    g = torch.Generator().manual_seed(2)
    sc0, ctx, cloud_t = _toy_scene()
    B = ctx.shape[0]
    R, _ = rand_rot(B, g)
    pos = torch.randn(B, 3, generator=g)
    x0 = world_to_frame(pos, R, sc0)
    phi = torch.rand(B, generator=g) * 6.28
    Rz = yaw_mat(phi)
    ctx_r = torch.cat([torch.einsum('bij,bcnj->bcni', Rz, ctx[..., :3]), torch.einsum('bij,bcnj->bcni', Rz, ctx[..., 3:])], -1)
    sc1 = build_scene(ctx_r, torch.ones(B, 1, dtype=torch.bool), cloud_t, torch.ones(B) * 1.1, -phi)
    x1 = world_to_frame(torch.einsum('bij,bj->bi', Rz, pos), Rz @ R, sc1)
    assert torch.allclose(sc0['ctx'], sc1['ctx'], atol=1e-4)
    assert torch.allclose(sc0['L'], sc1['L'], atol=1e-5)
    assert torch.allclose(x0, x1, atol=1e-4)


def test_mirror_augmentation_consistent():
    """Mirrored pose applied to the mirrored top cloud = mirror of the posed top cloud; R' stays a rotation."""
    from stackgen.model import mirror_scene
    g = torch.Generator().manual_seed(3)
    sc, _, _ = _toy_scene()
    B = sc['top'].shape[0]
    R, _ = rand_rot(B, g)
    x = torch.cat([torch.randn(B, 3, generator=g), mat_to_6d(R)], -1)
    flip = torch.tensor([True, False] * (B // 2))
    sc2, x2 = mirror_scene(sc, x, flip)
    R2 = sixd_to_mat(x2[:, 3:])
    assert torch.allclose(torch.det(R2), torch.ones(B), atol=1e-5)
    posed = torch.einsum('bij,bnj->bni', R, sc['top'][..., :3]) + x[:, None, :3]
    posed2 = torch.einsum('bij,bnj->bni', R2, sc2['top'][..., :3]) + x2[:, None, :3]
    M = torch.where(flip, -1.0, 1.0)
    posed[..., 0] *= M[:, None]
    assert torch.allclose(posed, posed2, atol=1e-5)
    # normals rotate the same way
    n = torch.einsum('bij,bnj->bni', R, sc['top'][..., 3:]); n[..., 0] *= M[:, None]
    assert torch.allclose(n, torch.einsum('bij,bnj->bni', R2, sc2['top'][..., 3:]), atol=1e-5)


def _box_on_table_df(n, rng):
    """Analytic resting poses of synth_box (0.2 m cube) on synth_table (1.2 x 0.8 m top): random yaw of the table,
    the box anywhere on the tabletop (5 cm margin), random yaw."""
    from stackgen.assets import load_asset
    from stackgen.gen_pairs import qyaw, qmul, qmat
    tab = load_asset('synth_table')
    z_tab = -float(tab.bbox_min[2])                       # table canonical origin height when standing upright
    top_z = z_tab + float(tab.bbox_max[2])                # tabletop surface height
    rows = []
    for i in range(n):
        psi = rng.uniform(0, 2 * np.pi)
        tq = qyaw(psi)
        local = np.array([rng.uniform(-0.55, 0.55), rng.uniform(-0.35, 0.35)])
        xy = qmat(tq)[:2, :2] @ local
        bq = qmul(qyaw(rng.uniform(0, 2 * np.pi)), np.array([1.0, 0, 0, 0]))
        tp = np.r_[0.0, 0.0, z_tab, tq]
        bp = np.r_[xy, top_z + 0.1, bq]
        rows.append(dict(trial_id=f'syn{i}', split='train', mode='guided', base_id='synth_table', top_id='synth_box',
                         base_scale=1.0, top_scale=1.0, base_pose0=tp, top_pose0=bp, base_pose=tp, top_pose=bp,
                         stacked=True, tilt_min_deg=float(rng.uniform(5, 30))))
    return pd.DataFrame(rows), top_z


def test_box_on_table_lands_on_tabletop(seconds=75.0):
    """Train a small flow model on analytic box-on-table poses, then sample: boxes must land on the tabletop."""
    if DEV != 'cuda':
        print('skip (no GPU)')
        return
    from stackgen.dataset import CloudBank, TrialTensors
    from stackgen.train_placement import flow_loss, make_batch, set_stats
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    df, top_z = _box_on_table_df(512, rng)
    bank = CloudBank(device=DEV, cache='/nonexistent')     # empty bank: computes the two synth clouds on the fly
    tt = TrialTensors(df, bank, device=DEV)
    net = PlacementNet('flow', dim=128, depth=4, heads=4).to(DEV)
    set_stats([net], tt, bank)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4)
    idx_all = tt.index('train', flow=True)
    t0, step = time.time(), 0
    while time.time() - t0 < seconds and step < 3000:
        j = idx_all[torch.randint(len(idx_all), (128,), device=DEV)]
        sc, scal, x, lab = make_batch(tt, bank, j, settled=True, aug=True, net=net)
        loss, _ = flow_loss(net, sc, scal, x, lab['tilt'])
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
    net.eval()
    # sample 64 boxes onto a table at a new yaw
    j = idx_all[:1]
    sc, scal, _, _ = make_batch(tt, bank, j, settled=True, aug=False, net=net)
    x = sample_flow(net, sc, scal, n=64, steps=50, generator=torch.Generator(device=DEV).manual_seed(0))
    scr = {k: (v.repeat_interleave(64, 0) if torch.is_tensor(v) else v) for k, v in sc.items()}
    pos, R = frame_to_world(x, scr)
    pos, R = pos.cpu().numpy(), R.cpu().numpy()
    tq = df.base_pose.iloc[0][3:]
    from stackgen.gen_pairs import qmat
    local = (pos[:, :2] - df.base_pose.iloc[0][:2]) @ qmat(tq)[:2, :2]          # into the table's own frame
    on_xy = (np.abs(local[:, 0]) < 0.62) & (np.abs(local[:, 1]) < 0.42)
    dz = pos[:, 2] - (top_z + 0.1)
    upright = R[:, 2, 2] > np.cos(np.radians(15))       # the box's canonical z stays vertical (data: yaw only)
    ok = on_xy & (np.abs(dz) < 0.03) & upright
    print(f'box on table: {step} steps, loss {float(loss):.3f}; on tabletop {ok.sum()}/64, '
          f'|dz| median {np.median(np.abs(dz)) * 100:.1f} cm, xy inside {on_xy.sum()}/64, upright {upright.sum()}/64')
    assert ok.mean() >= 0.85, ok.mean()


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            t = time.time()
            fn()
            print(f'{name}: ok ({time.time() - t:.1f}s)')
