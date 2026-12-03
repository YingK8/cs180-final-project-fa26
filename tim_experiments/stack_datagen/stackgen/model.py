"""Learned placement: a flow-matching pose generator and an outcome predictor (see MODEL.md).

Frame ("context frame" F). Built from the context objects (the placed objects; for pair data, the base) as they
rest in the world: origin xy = mean of their surface points, origin z = middle of their vertical extent, axes =
world axes rotated by a yaw psi about z (psi is random during training, 0 at inference: the model is made
yaw-equivariant by augmentation), unit length L = max distance of a context surface point from the origin
(metres). Everything the networks see is in F / L: context clouds posed, the top's cloud in its own canonical frame
times scale_mult / L.

Pose of the top in F: x = [t (3), r6 (6)] where t = Ryaw (p - origin) / L, r6 = first two columns of Ryaw R
(Zhou et al. 6D), projected back with Gram-Schmidt. The flow model works on x standardised (t only, by dataset
mean/std stored as buffers).

Flow matching, house convention (kevin_experiments/stack_ar): x0 ~ N(0, I) at t=0, data x1 at t=1,
x_t = (1 - t) x0 + t x1, the network predicts x1 - x0, Euler sampling, EMA weights for sampling.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================================================
# rotations (torch, batched)

def quat_to_mat(q):
    """(..., 4) wxyz -> (..., 3, 3)."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    m = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)
    return m.reshape(q.shape[:-1] + (3, 3))


def mat_to_6d(R):
    """(..., 3, 3) -> (..., 6): first two columns."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], -1)


def sixd_to_mat(d, eps=1e-6):
    """(..., 6) -> (..., 3, 3) rotation by Gram-Schmidt on the two columns (always a proper rotation)."""
    a1, a2 = d[..., :3], d[..., 3:6]
    b1 = a1 / a1.norm(dim=-1, keepdim=True).clamp_min(eps)
    a2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = a2 / a2.norm(dim=-1, keepdim=True).clamp_min(eps)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], -1)


def yaw_mat(psi):
    c, s = torch.cos(psi), torch.sin(psi)
    z, o = torch.zeros_like(psi), torch.ones_like(psi)
    return torch.stack([c, -s, z, s, c, z, z, z, o], -1).reshape(psi.shape + (3, 3))


def mat_to_quat_np(R):
    """(..., 3, 3) numpy -> (..., 4) wxyz with w >= 0."""
    from scipy.spatial.transform import Rotation
    R = np.asarray(R, np.float64)
    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()       # xyzw
    q = np.c_[q[:, 3], q[:, :3]]
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)
    return q.reshape(R.shape[:-2] + (4,))


# ================================================================================================
# frames

def pose_points(cloud, scale, pose):
    """cloud (B, N, 6) canonical points+normals (unscaled m), scale (B,), pose (B, 7) -> (B, N, 6) world."""
    R = quat_to_mat(pose[:, 3:])
    p = torch.einsum('bij,bnj->bni', R, cloud[..., :3] * scale[:, None, None]) + pose[:, None, :3]
    n = torch.einsum('bij,bnj->bni', R, cloud[..., 3:6])
    return torch.cat([p, n], -1)


def build_scene(ctx_world, ctx_mask, top_cloud, top_scale, yaw=None):
    """ctx_world (B, C, N, 6) world-posed context clouds, ctx_mask (B, C) bool (True = object present),
    top_cloud (B, N, 6) canonical (unscaled), top_scale (B,), yaw (B,) augmentation or None.
    -> dict(ctx (B,C,N,6) in F/L, ctx_mask, top (B,N,6) in top-canonical/L, origin (B,3), L (B,), Ryaw (B,3,3))."""
    B, C, N, _ = ctx_world.shape
    p = ctx_world[..., :3]
    m = ctx_mask[:, :, None, None].expand(B, C, N, 1)
    cnt = m.float().sum((1, 2)).clamp_min(1)
    xy = (p[..., :2] * m).sum((1, 2)) / cnt
    zmax = p[..., 2:3].masked_fill(~m, -1e9).amax((1, 2))
    zmin = p[..., 2:3].masked_fill(~m, 1e9).amin((1, 2))
    origin = torch.cat([xy, (zmax + zmin) / 2], -1)
    L = (p - origin[:, None, None]).norm(dim=-1).masked_fill(~m[..., 0], 0).amax((1, 2)).clamp_min(1e-3)
    if yaw is None:
        yaw = torch.zeros(B, device=p.device)
    Ry = yaw_mat(yaw)
    cp = torch.einsum('bij,bcnj->bcni', Ry, (p - origin[:, None, None]) / L[:, None, None, None])
    cn = torch.einsum('bij,bcnj->bcni', Ry, ctx_world[..., 3:6])
    top = torch.cat([top_cloud[..., :3] * (top_scale / L)[:, None, None], top_cloud[..., 3:6]], -1)
    return dict(ctx=torch.cat([cp, cn], -1), ctx_mask=ctx_mask, top=top, origin=origin, L=L, Ryaw=Ry)


def world_to_frame(pos, R, sc):
    """World pose (pos (B,3), R (B,3,3)) of the top -> x (B, 9) in F."""
    t = torch.einsum('bij,bj->bi', sc['Ryaw'], pos - sc['origin']) / sc['L'][:, None]
    return torch.cat([t, mat_to_6d(sc['Ryaw'] @ R)], -1)


def frame_to_world(x, sc):
    """x (B, 9) in F -> world (pos (B,3), R (B,3,3))."""
    RyT = sc['Ryaw'].transpose(1, 2)
    pos = torch.einsum('bij,bj->bi', RyT, x[:, :3] * sc['L'][:, None]) + sc['origin']
    return pos, RyT @ sixd_to_mat(x[:, 3:9])


def mirror_scene(sc, x, flip):
    """Reflect whole scenes x -> -x in F (augmentation; physics and the min-tilt label are mirror invariant).
    flip (B,) bool. Context and top clouds (points and normals) are reflected; the top pose maps to
    R' = M R M, t' = M t with M = diag(-1, 1, 1), so R' (M p) + t' = M (R p + t) for every canonical point p."""
    s = torch.where(flip, -1.0, 1.0).to(x.dtype)
    sc = dict(sc)
    ctx = sc['ctx'].clone()
    ctx[..., 0] *= s[:, None, None]
    ctx[..., 3] *= s[:, None, None]
    top = sc['top'].clone()
    top[..., 0] *= s[:, None]
    top[..., 3] *= s[:, None]
    sc['ctx'], sc['top'] = ctx, top
    x = x.clone()
    x[:, 0] *= s                      # t_x
    x[:, 4] *= s                      # col0 -> (c0x, -c0y, -c0z)
    x[:, 5] *= s
    x[:, 6] *= s                      # col1 -> (-c1x, c1y, c1z)
    return sc, x


def scene_scalars(sc, top_scale, top_mass, ctx_mass):
    """(B, 4) global scalars: log L, log scale_mult of the top, log mass ratio top / context, log top radius / L."""
    r_top = sc['top'][..., :3].norm(dim=-1).amax(1).clamp_min(1e-4)
    return torch.stack([torch.log(sc['L']), torch.log(top_scale), torch.log(top_mass.clamp_min(1e-6) / ctx_mass.clamp_min(1e-6)) / 3,
                        torch.log(r_top)], -1)


# ================================================================================================
# network pieces

def embed_flow_time(t, dim=64):
    freqs = torch.exp(-math.log(1000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    ang = 1000 * t[:, None] * freqs
    return torch.cat([ang.sin(), ang.cos()], -1)


def fourier(x, bands=6):
    ang = x[..., None] * (0.5 * 2.0 ** torch.arange(bands, device=x.device))
    return torch.cat([x, ang.sin().flatten(-2), ang.cos().flatten(-2)], -1)


def fourier_dim(d, bands=6):
    return d + 2 * d * bands


def _identity_mod(linear, size):
    nn.init.zeros_(linear.weight)
    with torch.no_grad():
        linear.bias.zero_()


class AdaLNBlock(nn.Module):
    """Pre-norm transformer block with adaptive LayerNorm modulation (shift, scale, gate) from a condition vector."""

    def __init__(self, size, heads, mlp=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(size, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(size, heads, batch_first=True, dropout=dropout)
        self.ff = nn.Sequential(nn.Linear(size, mlp * size), nn.GELU(), nn.Dropout(dropout), nn.Linear(mlp * size, size))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(size, 6 * size))
        _identity_mod(self.mod[1], size)

    def forward(self, x, c, mask=None):
        s1, a1, g1, s2, a2, g2 = self.mod(c)[:, None].chunk(6, -1)
        h = self.norm1(x) * (1 + a1) + s1
        x = x + (1 + g1) * self.attn(h, h, h, key_padding_mask=mask, need_weights=False)[0]
        h = self.norm2(x) * (1 + a2) + s2
        return x + (1 + g2) * self.ff(h)


class PointTokenizer(nn.Module):
    """Mini PointNet over k-nearest-neighbour patches around given centres: (B, N, 6) -> (B, M, dim)."""

    def __init__(self, dim, k=24, hidden=128):
        super().__init__()
        self.k = k
        self.mlp = nn.Sequential(nn.Linear(7, 64), nn.GELU(), nn.Linear(64, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, dim))

    def forward(self, pts, centers):
        B, N, _ = pts.shape
        M = centers.shape[1]
        k = min(self.k, N)
        with torch.autocast('cuda', enabled=False):
            d = torch.cdist(centers.float(), pts[..., :3].float())
        idx = d.topk(k, dim=-1, largest=False).indices                           # (B, M, k)
        nb = torch.gather(pts.unsqueeze(1).expand(B, M, N, 6), 2, idx.unsqueeze(-1).expand(B, M, k, 6))
        rel = nb[..., :3] - centers.unsqueeze(2)
        rad = rel.norm(dim=-1, keepdim=True).amax(2, keepdim=True).clamp_min(1e-4)
        feat = torch.cat([rel / rad, nb[..., 3:6], torch.log(rad).expand(B, M, k, 1)], -1)
        return self.proj(self.mlp(feat).amax(2))


# ================================================================================================
# the model

class PlacementNet(nn.Module):
    """kind='flow': velocity field v(x_t, t | context, top, stability) for the top's pose x in F.
    kind='pred': outcome of dropping the top from a given initial pose x: (stacked logit, min tilt / 45 deg).

    Tokens: [pose token] + M top tokens + M tokens per context object; AdaLN conditioning on time, stability and
    global scalars. Top tokens carry their canonical patch feature plus an embedding of where the patch centre
    lands under the current pose x (so the network sees the top posed against the context)."""

    def __init__(self, kind='flow', dim=256, depth=6, heads=8, n_centers=32, k=24, n_scalars=4, n_pool=544, dropout=0.0):
        super().__init__()
        assert kind in ('flow', 'pred')
        self.kind = kind
        self.cfg = dict(kind=kind, dim=dim, depth=depth, heads=heads, n_centers=n_centers, k=k, n_scalars=n_scalars,
                        n_pool=n_pool, dropout=dropout)
        self.n_centers = n_centers
        self.n_pool = n_pool
        fd = fourier_dim(3)
        self.tok = PointTokenizer(dim, k=k)
        self.role = nn.Parameter(torch.randn(3, dim) * 0.02)
        self.pos_ctx = nn.Linear(fd, dim)
        self.pos_canon = nn.Linear(fd, dim)
        self.pos_posed = nn.Linear(fd, dim)
        self.pose_in = nn.Sequential(nn.Linear(9, dim), nn.GELU(), nn.Linear(dim, dim))
        self.scal = nn.Sequential(nn.Linear(n_scalars, dim), nn.GELU(), nn.Linear(dim, dim))
        if kind == 'flow':
            self.time = nn.Sequential(nn.Linear(64, dim), nn.GELU(), nn.Linear(dim, dim))
            self.cond = nn.Sequential(nn.Linear(fourier_dim(1, 4), dim), nn.GELU(), nn.Linear(dim, dim))
            self.null_cond = nn.Parameter(torch.zeros(dim))
        self.blocks = nn.ModuleList([AdaLNBlock(dim, heads, dropout=dropout) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 9 if kind == 'flow' else 2)
        if kind == 'flow':
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        # translation standardisation in F (set from data before training; saved with the weights)
        self.register_buffer('t_mean', torch.zeros(3))
        self.register_buffer('t_std', torch.ones(3))

    def point_subset(self, n_avail, aug, device, generator=None):
        """Indices into an FPS-ordered cloud: the first n_centers (patch centres) plus n_pool - n_centers more points:
        the next FPS points at inference, a random subset of the rest when training (augmentation)."""
        M, P = self.n_centers, min(self.n_pool, n_avail)
        if not aug:
            return torch.arange(P, device=device)
        rest = torch.randperm(n_avail - M, device=device, generator=generator)[:P - M] + M
        return torch.cat([torch.arange(M, device=device), rest])

    # -- standardisation ------------------------------------------------------------------------
    def to_std(self, x):
        return torch.cat([(x[:, :3] - self.t_mean) / self.t_std, x[:, 3:]], -1)

    def from_std(self, z):
        return torch.cat([z[:, :3] * self.t_std + self.t_mean, z[:, 3:]], -1)

    # -- encoding (independent of pose / time; cache it during sampling) --------------------------
    def encode(self, sc):
        M = self.n_centers
        top = sc['top']
        tc = top[:, :M, :3]                         # FPS prefix = patch centres
        ttok = self.tok(top, tc) + self.pos_canon(fourier(tc)) + self.role[1]
        B, C, N, _ = sc['ctx'].shape
        ctx = sc['ctx'].reshape(B * C, N, 6)
        cc = ctx[:, :M, :3]
        ctok = (self.tok(ctx, cc) + self.pos_ctx(fourier(cc))).reshape(B, C * M, -1) + self.role[2]
        cmask = (~sc['ctx_mask'])[:, :, None].expand(B, C, M).reshape(B, C * M)
        return dict(ttok=ttok, tc=tc, ctok=ctok, cmask=cmask)

    def repeat(self, enc, r):
        return {k: v.repeat_interleave(r, 0) for k, v in enc.items()}

    # -- forward ---------------------------------------------------------------------------------
    def forward(self, enc, x, scalars, t=None, cond=None, cond_drop=None):
        """enc from encode(); x (B, 9): flow: standardised noisy pose x_t; pred: the initial pose in F (raw).
        scalars (B, n_scalars). flow: t (B,), cond (B,) stability (deg) or None, cond_drop (B,) bool."""
        xs = self.from_std(x) if self.kind == 'flow' else x
        R = sixd_to_mat(xs[:, 3:9].float())
        posed = torch.einsum('bij,bmj->bmi', R, enc['tc']) + xs[:, None, :3]
        ttok = enc['ttok'] + self.pos_posed(fourier(posed))
        ptok = self.pose_in(x if self.kind == 'flow' else self.to_std(x))[:, None] + self.role[0]
        tokens = torch.cat([ptok, ttok, enc['ctok']], 1)
        B = tokens.shape[0]
        mask = torch.cat([torch.zeros(B, 1 + ttok.shape[1], dtype=torch.bool, device=x.device), enc['cmask']], 1)
        c = self.scal(scalars)
        if self.kind == 'flow':
            c = c + self.time(embed_flow_time(t))
            ce = self.null_cond.expand(B, -1)
            if cond is not None:
                ccond = self.cond(fourier((cond / 45.0)[:, None], 4))
                drop = cond_drop if cond_drop is not None else torch.zeros(B, dtype=torch.bool, device=x.device)
                ce = torch.where(drop[:, None], ce, ccond)
            c = c + ce
        for blk in self.blocks:
            tokens = blk(tokens, c, mask)
        return self.head(self.out_norm(tokens[:, 0]))


def ema_update(ema, model, decay):
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in model.parameters()], 1 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


# ================================================================================================
# sampling

@torch.no_grad()
def sample_flow(net, sc, scalars, n=1, cond=None, guidance=1.0, steps=50, generator=None, enc=None):
    """Draw n poses per scene. sc/scalars for B scenes -> x (B*n, 9) in F (raw, not standardised), rows grouped by
    scene (scene b's samples are rows b*n .. b*n+n-1). cond: None (unconditional) or (B,) stability in deg;
    guidance w: v = v_uncond + w (v_cond - v_uncond) (w=1: plain conditional)."""
    enc = net.encode(sc) if enc is None else enc
    if n > 1:
        enc = net.repeat(enc, n)
        scalars = scalars.repeat_interleave(n, 0)
        cond = None if cond is None else cond.repeat_interleave(n, 0)
    B = scalars.shape[0]
    dev = scalars.device
    x = torch.randn(B, 9, device=dev, generator=generator)
    for i in range(steps):
        t = torch.full((B,), i / steps, device=dev)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            if cond is None:
                v = net(enc, x, scalars, t=t, cond=None)
            elif guidance == 1.0:
                v = net(enc, x, scalars, t=t, cond=cond)
            else:
                v2 = net(torch_cat_enc(enc, enc), torch.cat([x, x]), torch.cat([scalars, scalars]), t=torch.cat([t, t]),
                         cond=torch.cat([cond, cond]),
                         cond_drop=torch.cat([torch.zeros(B, dtype=torch.bool, device=dev), torch.ones(B, dtype=torch.bool, device=dev)]))
                vc, vu = v2.float().chunk(2)
                v = vu + guidance * (vc - vu)
        x = x + v.float() / steps
    return net.from_std(x)


def torch_cat_enc(a, b):
    return {k: torch.cat([a[k], b[k]]) for k in a}


def load_net(path, device='cuda', ema=True, best=True):
    """EMA weights of a checkpoint; with best=True, <name>_best.pt (best validation loss) if it exists."""
    from pathlib import Path
    path = Path(path)
    bp = path.with_name(path.stem + '_best.pt')
    if best and bp.exists():
        path = bp
    ck = torch.load(path, map_location=device, weights_only=False)
    ck['path'] = str(path)
    net = PlacementNet(**ck['cfg']).to(device)
    sd = ck['ema'] if ema and 'ema' in ck else ck['model']
    sd = {k.replace('.ff.2.', '.ff.3.'): v for k, v in sd.items()}    # checkpoints from before the ff dropout
    net.load_state_dict(sd)
    net.eval()
    return net, ck


# ================================================================================================
# planner-facing API

class Placer:
    """Learned proposal source for a planner.

        pl = Placer('data/stackgen/runs/<run>')
        poses = pl.sample(context, top_id, top_scale, k=16, stability=25.0)   # (k, 7) world pose7, resting guesses
        p, tilt = pl.score(context, top_id, top_scale, poses0)                # predictor on initial (drop) poses

    context: list of (anno_id, scale_mult, world pose7) for the objects already placed (pair model: one base).
    Returned poses are where the model thinks the top comes to rest; lift by a few mm (and out of penetration)
    before dropping it in MuJoCo (see eval_placement.drop_pose)."""

    def __init__(self, run_dir, device='cuda', bank=None):
        from pathlib import Path
        from .dataset import CloudBank
        run_dir = Path(run_dir)
        self.device = device
        self.flow, _ = load_net(run_dir / 'flow.pt', device)
        self.pred = load_net(run_dir / 'pred.pt', device)[0] if (run_dir / 'pred.pt').exists() else None
        self.bank = bank if bank is not None else CloudBank(device=device, dtype=torch.float32)

    def _scene(self, context, top_id, top_scale, B=1):
        dev = self.device
        rows = self.bank.rows([c[0] for c in context] + [top_id])
        clouds = self.bank.clouds[torch.as_tensor(rows, device=dev)].float()
        clouds = clouds[:, self.flow.point_subset(clouds.shape[1], False, dev)]
        sc_ = torch.tensor([float(c[1]) for c in context], device=dev)
        poses = torch.tensor(np.array([np.asarray(c[2], np.float32) for c in context]), device=dev)
        ctx = pose_points(clouds[:-1], sc_, poses)[None]                        # (1, C, N, 6)
        ts = torch.tensor([float(top_scale)], device=dev)
        sc = build_scene(ctx, torch.ones(1, len(context), dtype=torch.bool, device=dev), clouds[-1:], ts)
        m_ctx = (self.bank.mass[torch.as_tensor(rows[:-1], device=dev)] * sc_ ** 3).sum()[None]
        m_top = self.bank.mass[int(rows[-1])][None] * ts ** 3
        scal = scene_scalars(sc, ts, m_top, m_ctx)
        if B > 1:
            sc = {k: (v.repeat_interleave(B, 0) if torch.is_tensor(v) else v) for k, v in sc.items()}
            scal = scal.repeat_interleave(B, 0)
        return sc, scal

    @torch.no_grad()
    def sample(self, context, top_id, top_scale, k=16, stability=None, guidance=2.0, steps=50, seed=0):
        sc, scal = self._scene(context, top_id, top_scale)
        g = torch.Generator(device=self.device).manual_seed(seed)
        cond = None if stability is None else torch.tensor([float(stability)], device=self.device)
        x = sample_flow(self.flow, sc, scal, n=k, cond=cond, guidance=guidance, steps=steps, generator=g)
        scr = {kk: (v.repeat_interleave(k, 0) if torch.is_tensor(v) else v) for kk, v in sc.items()}
        pos, R = frame_to_world(x, scr)
        return np.c_[pos.cpu().numpy(), mat_to_quat_np(R.cpu().numpy())]

    @torch.no_grad()
    def score(self, context, top_id, top_scale, poses0):
        """poses0 (k, 7) world initial poses of the top -> (p_stacked (k,), predicted min tilt deg (k,))."""
        poses0 = np.asarray(poses0, np.float32)
        k = len(poses0)
        sc, scal = self._scene(context, top_id, top_scale, B=k)
        P = torch.as_tensor(poses0, device=self.device)
        x = world_to_frame(P[:, :3], quat_to_mat(P[:, 3:]), sc)
        enc = self.pred.encode(sc)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.device != 'cpu'):
            out = self.pred(enc, x, scal).float()
        return torch.sigmoid(out[:, 0]).cpu().numpy(), (out[:, 1] * 45.0).cpu().numpy()
