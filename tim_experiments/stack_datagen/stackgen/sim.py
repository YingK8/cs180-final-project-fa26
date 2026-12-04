"""MuJoCo scenes of stacked assets: build, settle, contacts, support graph, multi-direction tilt test, render.

See SPEC.md (Sim API). Conventions: world z up, metres, kg, s; quaternions wxyz; the floor is the plane z=0.
A pose (7,) = (pos, quat) maps an asset's canonical frame to the world. Body frame == canonical frame
(scaled by scale_mult), so `pos` is where the canonical origin (bbox centre) sits.

Contact positions `pos_a` / `pos_b` are in CANONICAL ASSET COORDINATES (body frame divided by
scale_mult), so they index the asset's own geometry (hull_verts, points, bbox) directly.

Rendering (see SCANS.md): an asset with a visual mesh (`<asset root>/visual/<asset_id>.npz`, written by
scans.py) is drawn with that textured mesh instead of its convex collision pieces. The visual meshes live in a
separate render-only MuJoCo model, built lazily on the first render and posed from the physics state before
every frame; the physics model (`Scene.model`) never contains them, so simulation results are unaffected.
Render modes (`render(geoms=...)`, `record(geoms=...)`, `Scene(render_geoms=...)`, default from the
environment variable STACKGEN_RENDER_GEOMS, else 'visual'):
  'visual'     visual meshes where they exist, collision pieces for every other object (PartNet assets)
  'collision'  collision pieces only, exactly as before (renders the physics model itself)
  'overlay'    visual meshes plus semi-transparent collision pieces of the same objects (alignment check)
"""
import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import io
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .assets import load_asset
from .paths import asset_root

# MuJoCo's default warning handler appends to ./MUJOCO_LOG.TXT (a shared path when many workers run in one
# directory). Keep warnings in memory instead; blow-ups are detected explicitly by Scene._check_blowup.
WARNINGS = deque(maxlen=200)
mujoco.set_mju_user_warning(lambda msg: WARNINGS.append(msg))

# ----------------------------------------------------------------------------------------------
# simulation defaults (see report / module docstring for the reasoning)

TIMESTEP = 0.002
IMPRATIO = 10.0               # friction constraints 10x stiffer than normal ones: kills soft-friction creep
NOSLIP_ITERS = 3              # removes residual soft-friction creep (20 deg incline: 0.9 mm -> 3 um / 10 s), ~18% cost
SOLREF = (0.01, 1.0)          # stiff-ish: timeconst 5x the timestep, critically damped (None -> max(0.01, 5 dt))
SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)   # rest penetration ~0.01 mm; soft defaults made a 20:1 stick tip 0.5-2.7 deg early
TORSION = 0.005               # only used if condim >= 4 (we use condim 3)
CONDIM = 3
V_BLOWUP = 30.0               # m/s: any body faster than this is a blow-up
R_BLOWUP = 50.0               # m: any body further than this from the origin is a blow-up
Z_TUNNEL = -0.01              # m: a COM below this went through the floor (a resting COM is always above it)

TEX = 64                      # texture size: big procedural textures dominated compile time (512 px: 15 ms)

RENDER_MODES = ('visual', 'collision', 'overlay')
RENDER_GEOMS = os.environ.get('STACKGEN_RENDER_GEOMS', 'visual')
VIS_GROUP = 2                 # geom group of visual meshes in the render model (shown by default)
HIDDEN_GROUP = 3              # collision pieces of objects drawn with a visual mesh (hidden by default)
OVERLAY_ALPHA = 0.35          # alpha of those collision pieces in 'overlay' mode
VIS_SPECULAR = 0.2            # scans carry baked lighting in their texture: less gloss than the flat pieces
VIS_SHININESS = 0.3
NEUTRAL_RGBA = (0.72, 0.72, 0.72, 1.0)
SHARED_VIS_MESHES = True      # one visual mesh per asset for every scale_mult (scaled per instance in the drawn
                              # scene); False: one mesh asset per (asset, scale) via the mesh's own scale

PALETTE = np.array([
    (0.90, 0.38, 0.28), (0.27, 0.53, 0.82), (0.36, 0.72, 0.38), (0.95, 0.70, 0.22),
    (0.62, 0.42, 0.78), (0.25, 0.75, 0.75), (0.88, 0.45, 0.65), (0.60, 0.50, 0.38),
    (0.55, 0.62, 0.20), (0.40, 0.40, 0.45), (0.95, 0.55, 0.45), (0.45, 0.65, 0.95),
])


def object_color(i):
    return np.r_[PALETTE[i % len(PALETTE)], 1.0]


# ----------------------------------------------------------------------------------------------
# data classes

@dataclass
class Placement:
    asset_id: str
    pos: np.ndarray                  # (3,) world position of the canonical origin
    quat: np.ndarray                 # (4,) wxyz
    scale_mult: float = 1.0
    fixed: bool = False              # static body welded to the world (no joint)


@dataclass
class SettleResult:
    poses: np.ndarray                # (n,7) final poses
    rested: bool                     # every free body below its rest speed for `window` seconds
    sim_time: float                  # simulated seconds used by this call
    max_speed: float                 # m/s, max over bodies of (|v_com| + |w| * r_body) at the end
    disp: np.ndarray                 # (n,) m, COM translation since the call started
    corner_disp: np.ndarray          # (n,) m, max displacement of the 8 bbox corners (captures rotation)
    rot_deg: np.ndarray              # (n,) rotation angle since the call started
    blew_up: bool = False            # NaN / too fast / too far / through the floor
    reason: str = ''                 # '' or what blew up
    wall_time: float = 0.0
    steps: int = 0


@dataclass
class Contacts:
    a: np.ndarray                    # (m,) int, placement index, -1 for the floor; a < b always (floor first)
    b: np.ndarray                    # (m,) int
    pos_world: np.ndarray            # (m,3) contact point (MuJoCo: midway between the two surfaces)
    normal_world: np.ndarray         # (m,3) unit normal pointing from a to b (force on b is +force*normal)
    force: np.ndarray                # (m,) N, normal force (>= 0)
    force_t: np.ndarray              # (m,) N, magnitude of the friction force
    dist: np.ndarray                 # (m,) m, signed distance (negative = penetration)
    pos_a: np.ndarray                # (m,3) contact point in a's canonical asset frame (unscaled); world if a == -1
    pos_b: np.ndarray                # (m,3) contact point in b's canonical asset frame (unscaled)
    geom_piece_a: np.ndarray         # (m,) piece index within asset a (-1 for the floor)
    geom_piece_b: np.ndarray         # (m,) piece index within asset b

    def __len__(self):
        return len(self.a)


@dataclass
class TiltResult:
    crit_deg: np.ndarray             # (n_dirs,) critical tilt; == max_deg when nothing moved (capped)
    azimuth_deg: np.ndarray          # (n_dirs,) k*360/n_dirs; objects are pushed toward (cos az, sin az, 0)
    capped: np.ndarray               # (n_dirs,) bool, nothing moved even at max_deg
    mode: np.ndarray                 # (n_dirs,) str: 'slide', 'topple' or '' (capped)
    first_obj: np.ndarray            # (n_dirs,) int placement index that moved first, -1 if capped
    resolution_deg: float            # bracket width of the search (error ~ +-resolution/2 + detection bias)
    sim_time: float                  # total simulated seconds
    wall_time: float
    n_trials: int


# ----------------------------------------------------------------------------------------------
# per-process asset cache

class _AssetGeom:
    """Collision data of one asset, prepared once per process (shared by every scene using it)."""

    def __init__(self, asset):
        self.asset = asset
        self.mass = float(asset.mass)
        self.com = np.asarray(asset.com, float)
        self.inertia = np.asarray(asset.inertia, float)
        lo, hi = np.asarray(asset.bbox_min, float), np.asarray(asset.bbox_max, float)
        self.corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        self.diag = float(np.linalg.norm(hi - lo))
        self.n_pieces = asset.n_pieces
        self.pieces = []             # list of (verts (V,3) float64, faces flat int list or None)
        self.n_thickened = 0
        for i in range(asset.n_pieces):
            v, f = asset.piece(i)
            v = np.asarray(v, float)
            fixed = _thicken_if_degenerate(v)
            if fixed is not None:
                self.n_thickened += 1
                self.pieces.append((fixed, None))
            else:
                self.pieces.append((v, np.asarray(f, np.int32).ravel().tolist()))


def _thicken_if_degenerate(v, eps=5e-4, rel=1e-5):
    """Coplanar/colinear pieces make qhull fail: give them +-eps thickness along their thin directions."""
    if len(v) >= 4:
        c = v - v.mean(0)
        _, s, vt = np.linalg.svd(c, full_matrices=False)
        thin = [vt[j] for j in range(3) if j >= len(s) or s[j] / np.sqrt(len(v)) < max(rel * (s[0] / np.sqrt(len(v))), 1e-7)]
        if len(s) < 3:
            thin = list(np.eye(3))
    else:
        thin = list(np.eye(3))
    if not thin:
        return None
    out = v
    for d in thin:
        out = np.concatenate([out + eps * d, out - eps * d])
    return out


_CACHE = OrderedDict()
_CACHE_MAX = 4000


def get_asset(asset_id, root=None):
    """Load an asset through the per-process cache (Asset object)."""
    return _asset_geom(asset_id, root).asset


def _asset_geom(asset_id, root=None):
    key = (str(asset_id), None if root is None else str(root))
    g = _CACHE.get(key)
    if g is None:
        g = _AssetGeom(load_asset(asset_id, root))
        _CACHE[key] = g
        if len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    else:
        _CACHE.move_to_end(key)
    return g


def register_asset(asset, root=None):
    """Put an in-memory Asset into the per-process cache under (asset.anno_id, root), e.g. for tests."""
    key = (str(asset.anno_id), None if root is None else str(root))
    _CACHE[key] = _AssetGeom(asset)
    _CACHE.move_to_end(key)


def clear_cache():
    _CACHE.clear()
    _VCACHE.clear()


# ----------------------------------------------------------------------------------------------
# visual meshes (render only; see SCANS.md for the file format)

@dataclass
class VisualMesh:
    verts: np.ndarray                # (V,3) float64, canonical asset frame (same frame as the collision pieces)
    faces: np.ndarray                # (F,3) int32
    uv: np.ndarray = None            # (T,2) float32 texture coordinates, OBJ convention (v = 0 at the image bottom)
    face_uv: np.ndarray = None       # (F,3) int32 indices into uv per face corner
    texture: np.ndarray = None       # (H,W,3) uint8, row 0 = top of the image
    rgba: np.ndarray = None          # (4,) material colour (multiplies the texture)
    kind: str = ''
    path: str = ''


_VCACHE = OrderedDict()              # path -> (mtime_ns, VisualMesh or None)
_VCACHE_MAX = 256


def visual_path(asset_id, root=None):
    """Where the visual mesh of an asset would be: <asset root>/visual/<asset_id>.npz."""
    return Path(root if root is not None else asset_root(asset_id)) / 'visual' / f'{asset_id}.npz'


def load_visual(asset_id, root=None):
    """VisualMesh of an asset or None (no file, or unreadable: then a warning goes to sim.WARNINGS).
    Cached per process and re-read when the file's mtime changes."""
    p = visual_path(str(asset_id), root)
    try:
        mt = p.stat().st_mtime_ns
    except OSError:
        return None
    hit = _VCACHE.get(p)
    if hit is not None and hit[0] == mt:
        _VCACHE.move_to_end(p)
        return hit[1]
    try:
        vm = read_visual(p)
    except Exception as e:                       # a broken visual must never break a render: fall back
        WARNINGS.append(f'visual mesh {p} unreadable ({type(e).__name__}: {e}); drawing collision pieces')
        vm = None
    _VCACHE[p] = (mt, vm)
    if len(_VCACHE) > _VCACHE_MAX:
        _VCACHE.popitem(last=False)
    return vm


def read_visual(path):
    """Read a visual npz (format version 2, or the version-1 files of the first scans.py: verts, faces and
    optional per-vertex colours, which are baked to one texel per face here)."""
    from PIL import Image
    with np.load(path, allow_pickle=False) as z:
        V = np.asarray(z['verts'], np.float64)
        F = np.asarray(z['faces'], np.int32)
        rgba = np.asarray(z['rgba'], np.float64) if 'rgba' in z else np.array(NEUTRAL_RGBA)
        kind = str(z['kind']) if 'kind' in z else 'legacy'
        uv = fu = tex = None
        if 'texture_png' in z and 'uv' in z:
            tex = np.asarray(Image.open(io.BytesIO(z['texture_png'].tobytes())).convert('RGB'))
            uv = np.asarray(z['uv'], np.float32)
            fu = np.asarray(z['face_uv'], np.int32) if 'face_uv' in z else F.copy()
        elif 'colors' in z and len(z['colors']) == len(V):
            uv, fu, tex = face_color_texture(np.asarray(z['colors'], np.float64)[F].mean(1))
            rgba = np.ones(4)
            kind = 'legacy_vertex_colors'
    if len(F) == 0 or F.min() < 0 or F.max() >= len(V):
        raise ValueError('bad faces')
    if uv is not None and (fu.shape != F.shape or fu.min() < 0 or fu.max() >= len(uv)):
        raise ValueError('bad texture coordinates')
    return VisualMesh(V, F, uv, fu, tex, rgba, kind, str(path))


def face_color_texture(face_rgb, width=None):
    """One texel per face: (uv (F,2), face_uv (F,3), texture (H,W,3) uint8). All three corners of face f use
    the centre of texel f, so the face is drawn flat in its colour (constant UV across a face also means the
    lowest mip level is always used: no bleeding between neighbouring texels)."""
    c = np.clip(np.rint(np.asarray(face_rgb, np.float64)), 0, 255).astype(np.uint8).reshape(-1, 3)
    n = len(c)
    W = int(width or max(1, int(np.ceil(np.sqrt(n)))))
    H = max(1, int(np.ceil(n / W)))
    tex = np.zeros((H * W, 3), np.uint8)
    tex[:n] = c
    k = np.arange(n)
    uv = np.stack([(k % W + 0.5) / W, 1.0 - (k // W + 0.5) / H], 1).astype(np.float32)
    return uv, np.repeat(k[:, None], 3, 1).astype(np.int32), tex.reshape(H, W, 3)


# ----------------------------------------------------------------------------------------------
# small quaternion helpers (wxyz)

def _qnorm(q):
    q = np.asarray(q, float)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _qmat(q):
    m = np.empty(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def _qangle(q1, q2):
    """Rotation angle (rad) between two unit quaternions."""
    d = abs(float(np.dot(_qnorm(q1), _qnorm(q2))))
    return 2.0 * np.arccos(min(1.0, d))


def _rotvec_world(q1, q2):
    """Rotation vector (world frame) of the rotation taking orientation q1 to q2."""
    r = _qmat(q2) @ _qmat(q1).T
    ang = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if ang < 1e-9:
        return np.zeros(3)
    ax = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    n = np.linalg.norm(ax)
    if n < 1e-12:                    # ~180 deg
        w, v = np.linalg.eigh((r + r.T) / 2)
        ax = v[:, -1]
        n = 1.0
    return ax / n * ang


# ----------------------------------------------------------------------------------------------
# the scene

class Scene:
    """One MuJoCo model: a floor plane at z=0 and one rigid body per Placement.

    Each asset becomes one free body (or a static body if `fixed`) whose collision geoms are its convex
    pieces as MuJoCo meshes, with the asset's explicit mass / COM / inertia scaled by scale_mult.
    """

    def __init__(self, placements, friction=0.6, timestep=TIMESTEP, assets_root=None, *,
                 impratio=IMPRATIO, noslip_iterations=NOSLIP_ITERS, solref=None, solimp=SOLIMP,
                 condim=CONDIM, render_geoms=None, gravity=None):
        t0 = time.perf_counter()
        self.placements = [_as_placement(p) for p in placements]
        self.n = len(self.placements)
        self.friction = float(friction)
        self.timestep = float(timestep)
        self.assets_root = assets_root
        # gravity vector (m/s^2); None = the default (0, 0, -9.81). (0, 0, 0) is used for arranged builds.
        self._gravity = None if gravity is None else [float(g) for g in gravity]
        # default render mode (drawing only; validated when rendering so a bad env var cannot break physics)
        self.render_geoms = RENDER_GEOMS if render_geoms is None else render_geoms
        if solref is None:
            solref = (max(0.01, 5 * self.timestep), 1.0)
        self._kw = dict(friction=friction, timestep=timestep, assets_root=assets_root, impratio=impratio,
                        noslip_iterations=noslip_iterations, solref=solref, solimp=solimp, condim=condim,
                        render_geoms=render_geoms, gravity=gravity)
        self._spec_args = (impratio, noslip_iterations, solref, solimp, condim)
        self._geoms = [_asset_geom(p.asset_id, assets_root) for p in self.placements]
        self.scales = np.array([float(p.scale_mult) for p in self.placements])
        self.fixed = np.array([bool(p.fixed) for p in self.placements], bool)
        self.masses = np.array([g.mass * s ** 3 for g, s in zip(self._geoms, self.scales)])
        self.sizes = np.array([g.diag * s for g, s in zip(self._geoms, self.scales)])   # bbox diagonal, m
        self._corners = [g.corners * s for g, s in zip(self._geoms, self.scales)]         # body frame, m
        self._com_local = [g.com * s for g, s in zip(self._geoms, self.scales)]
        self._radius = np.array([np.linalg.norm(c - cm, axis=1).max() for c, cm in zip(self._corners, self._com_local)])

        spec = self._make_spec(impratio, noslip_iterations, solref, solimp, condim)
        t1 = time.perf_counter()
        self.model = spec.compile()
        t2 = time.perf_counter()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self._body = np.array([m.body(f'obj{i}').id for i in range(self.n)], int)
        self._qadr = np.array([m.jnt_qposadr[m.body_jntadr[b]] if not f else -1
                               for b, f in zip(self._body, self.fixed)], int)
        self._dadr = np.array([m.jnt_dofadr[m.body_jntadr[b]] if not f else -1
                               for b, f in zip(self._body, self.fixed)], int)
        self._free = np.flatnonzero(~self.fixed)
        body2obj = -np.ones(m.nbody, int)
        body2obj[self._body] = np.arange(self.n)
        self._geom_obj = body2obj[m.geom_bodyid]
        self._geom_piece = np.where(self._geom_obj >= 0, np.arange(m.ngeom) - m.body_geomadr[m.geom_bodyid], -1)
        mujoco.mj_forward(m, self.data)
        self._renderer = None
        self._render_size = None
        self._rmodel = None              # render-only model with visual meshes: None = not built, False = not needed
        self._rdata = None
        self._r_scaled = {}
        self.build_time = time.perf_counter() - t0       # seconds, incl. asset loading on cache miss
        self.compile_time = t2 - t1
        self.n_geoms = int(m.ngeom)

    # -- model construction ---------------------------------------------------------------------
    def _make_spec(self, impratio, noslip_iterations, solref, solimp, condim):
        spec = mujoco.MjSpec()
        spec.modelname = 'stackgen'
        o = spec.option
        o.timestep = self.timestep
        o.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        o.impratio = impratio
        o.noslip_iterations = int(noslip_iterations)
        o.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)   # we detect blow-ups ourselves
        o.gravity = [0.0, 0.0, -9.81] if getattr(self, '_gravity', None) is None else list(self._gravity)
        spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
        self._visual_setup(spec)
        fr = [self.friction, TORSION, 1e-4]
        ext = max(2.0, 3.0 * max([float(np.abs(p.pos).max()) + s for p, s in zip(self.placements, self.sizes)] or [1.0]))
        spec.worldbody.add_geom(name='floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[ext, ext, 0.05],
                                friction=fr, condim=condim, solref=solref, solimp=solimp, material='floor')
        meshes = {}
        for i, (p, g, s) in enumerate(zip(self.placements, self._geoms, self.scales)):
            body = spec.worldbody.add_body(name=f'obj{i}', pos=np.asarray(p.pos, float).tolist(),
                                           quat=_qnorm(p.quat).tolist())
            if not p.fixed:
                body.add_freejoint(name=f'obj{i}_free')
            body.explicitinertial = True
            body.mass = g.mass * s ** 3
            body.ipos = (g.com * s).tolist()
            I = g.inertia * s ** 5
            body.fullinertia = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
            rgba = object_color(i).tolist()
            for k, (v, f) in enumerate(g.pieces):
                key = (p.asset_id, s, k)
                name = meshes.get(key)
                if name is None:
                    name = f'm{len(meshes)}'
                    meshes[key] = name
                    kw = dict(name=name, uservert=(v * s).ravel().tolist())
                    if f is not None:
                        kw['userface'] = f
                    spec.add_mesh(**kw)
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, friction=fr, condim=condim,
                              solref=solref, solimp=solimp, rgba=rgba)
        return spec

    @staticmethod
    def _visual_setup(spec):
        vis = spec.visual
        vis.global_.offwidth = 1920
        vis.global_.offheight = 1440
        vis.quality.shadowsize = 4096
        vis.quality.offsamples = 8
        vis.headlight.ambient = [0.35, 0.35, 0.35]
        vis.headlight.diffuse = [0.45, 0.45, 0.45]
        vis.headlight.specular = [0.05, 0.05, 0.05]
        vis.map.znear = 0.005
        vis.map.shadowclip = 1.5
        vis.map.zfar = 200.0
        spec.add_texture(name='grid', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         width=TEX, height=TEX, rgb1=[0.82, 0.83, 0.85], rgb2=[0.70, 0.71, 0.74],
                         mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.55, 0.56, 0.6])
        spec.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         width=TEX, height=6 * TEX, rgb1=[0.93, 0.95, 0.98], rgb2=[0.75, 0.80, 0.88])
        mat = spec.add_material(name='floor', texrepeat=[5, 5], texuniform=True, reflectance=0.05)
        tex = [''] * int(mujoco.mjtTextureRole.mjNTEXROLE)
        tex[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = 'grid'
        mat.textures = tex
        spec.worldbody.add_light(name='sun', pos=[0, 0, 10], dir=[0.3, 0.2, -1.0], diffuse=[0.65, 0.65, 0.65],
                                 specular=[0.15, 0.15, 0.15], castshadow=True,
                                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)

    # -- state ----------------------------------------------------------------------------------
    def poses(self):
        """(n,7) current poses (pos, quat wxyz) of the canonical frames."""
        out = np.empty((self.n, 7))
        m, d = self.model, self.data
        for i in range(self.n):
            a = self._qadr[i]
            if a >= 0:
                out[i] = d.qpos[a:a + 7]
            else:
                b = self._body[i]
                out[i, :3] = m.body_pos[b]
                out[i, 3:] = m.body_quat[b]
        out[:, 3:] = _qnorm(out[:, 3:])
        return out

    def set_poses(self, poses, zero_velocity=True):
        """Set all n poses (fixed objects are moved too). Calls mj_forward."""
        poses = np.asarray(poses, float).reshape(self.n, 7)
        m, d = self.model, self.data
        for i in range(self.n):
            a = self._qadr[i]
            if a >= 0:
                d.qpos[a:a + 3] = poses[i, :3]
                d.qpos[a + 3:a + 7] = _qnorm(poses[i, 3:])
                if zero_velocity:
                    d.qvel[self._dadr[i]:self._dadr[i] + 6] = 0
            else:
                b = self._body[i]
                m.body_pos[b] = poses[i, :3]
                m.body_quat[b] = _qnorm(poses[i, 3:])
        mujoco.mj_forward(m, d)

    def velocities(self):
        """(n,6) linear (world, of the body origin) and angular (body frame) velocity; zeros for fixed."""
        out = np.zeros((self.n, 6))
        for i in self._free:
            out[i] = self.data.qvel[self._dadr[i]:self._dadr[i] + 6]
        return out

    def get_state(self):
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS | mujoco.mjtState.mjSTATE_WARMSTART
        st = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, st, spec)
        return st, self.model.opt.gravity.copy(), self.model.body_pos.copy(), self.model.body_quat.copy()

    def set_state(self, state):
        st, grav, bpos, bquat = state
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS | mujoco.mjtState.mjSTATE_WARMSTART
        mujoco.mj_setState(self.model, self.data, st, spec)
        self.model.opt.gravity[:] = grav
        self.model.body_pos[:] = bpos
        self.model.body_quat[:] = bquat
        mujoco.mj_forward(self.model, self.data)

    def add(self, placement, **kw):
        """New Scene with one more object; poses/velocities/time of the existing objects are kept."""
        args = dict(self._kw)
        args.update(kw)
        new = Scene(self.placements + [_as_placement(placement)], **args)
        p = self.poses()
        p_new = new.poses()
        p_new[:self.n] = p
        new.set_poses(p_new, zero_velocity=True)
        for i in self._free:
            new.data.qvel[new._dadr[i]:new._dadr[i] + 6] = self.data.qvel[self._dadr[i]:self._dadr[i] + 6]
        new.data.time = self.data.time
        mujoco.mj_forward(new.model, new.data)
        return new

    # -- kinematic summaries ----------------------------------------------------------------------
    def _world_corners(self, poses=None):
        """list of (8,3) world bbox corners per object."""
        poses = self.poses() if poses is None else poses
        return [poses[i, :3] + self._corners[i] @ _qmat(poses[i, 3:]).T for i in range(self.n)]

    def _world_com(self, poses):
        return np.array([poses[i, :3] + _qmat(poses[i, 3:]) @ self._com_local[i] for i in range(self.n)])

    def _point_speeds(self):
        """(n,) upper bound on the speed of any point of each body: |v_com| + |w| * r."""
        d = self.data
        sp = np.zeros(self.n)
        for i in self._free:
            b = self._body[i]
            # cvel is (ang, lin) at the subtree COM; use qvel: lin velocity of body origin, ang in body frame
            q = d.qvel[self._dadr[i]:self._dadr[i] + 6]
            w = np.linalg.norm(q[3:])
            sp[i] = np.linalg.norm(q[:3]) + w * (self._radius[i] + np.linalg.norm(self._com_local[i]))
        return sp

    def rest_speed(self, v_tol=None):
        """(n,) per-object rest speed threshold: 1% of the bbox diagonal per second, clipped to [2, 10] mm/s."""
        if v_tol is not None:
            return np.full(self.n, float(v_tol))
        return np.clip(0.01 * self.sizes, 0.002, 0.01)

    def _check_blowup(self):
        d = self.data
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            return 'nan'
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            return 'badqacc'
        if len(self._free):
            p = self.poses()
            com = self._world_com(p)[self._free]
            if np.abs(com).max() > R_BLOWUP:
                return f'flew off (obj {int(self._free[np.abs(com).max(1).argmax()])})'
            if com[:, 2].min() < Z_TUNNEL:
                return f'through floor (obj {int(self._free[com[:, 2].argmin()])})'
            sp = self._point_speeds()
            if sp.max() > V_BLOWUP:
                return f'too fast (obj {int(sp.argmax())}, {sp.max():.1f} m/s)'
        return ''

    # -- simulation -----------------------------------------------------------------------------
    def step(self, n=1):
        mujoco.mj_step(self.model, self.data, nstep=int(n))

    def settle(self, max_time=4.0, v_tol=None, window=0.25, min_time=0.0, check_dt=0.02):
        """Simulate until every free body's point speed stays below its rest speed for `window` s, or max_time.

        v_tol: None -> per-object `rest_speed()`; a float overrides it for all objects (m/s).
        """
        t0 = time.perf_counter()
        m, d = self.model, self.data
        p0 = self.poses()
        c0 = self._world_corners(p0)
        com0 = self._world_com(p0)
        tol = self.rest_speed(v_tol)
        chunk = max(1, int(round(check_dt / m.opt.timestep)))
        nmax = int(np.ceil(max_time / m.opt.timestep))
        steps, quiet, rested, reason = 0, 0.0, False, ''
        sp = np.zeros(self.n)
        if len(self._free) == 0:
            rested = True
        while steps < nmax and not rested:
            k = min(chunk, nmax - steps)
            mujoco.mj_step(m, d, nstep=k)
            steps += k
            reason = self._check_blowup()
            if reason:
                break
            sp = self._point_speeds()
            quiet = quiet + k * m.opt.timestep if np.all(sp <= tol) else 0.0
            if quiet >= window - 1e-9 and steps * m.opt.timestep >= min_time:
                rested = True
        p1 = self.poses()
        ok = np.isfinite(p1).all()
        c1 = self._world_corners(p1) if ok else c0
        return SettleResult(
            poses=p1, rested=bool(rested and not reason), sim_time=steps * m.opt.timestep,
            max_speed=float(sp.max()) if self.n and ok else 0.0,
            disp=np.linalg.norm(self._world_com(p1) - com0, axis=1) if ok else np.full(self.n, np.inf),
            corner_disp=np.array([np.linalg.norm(a - b, axis=1).max() for a, b in zip(c1, c0)]) if ok else np.full(self.n, np.inf),
            rot_deg=np.degrees([_qangle(a, b) for a, b in zip(p0[:, 3:], p1[:, 3:])]) if ok else np.full(self.n, np.inf),
            blew_up=bool(reason), reason=reason, wall_time=time.perf_counter() - t0, steps=steps)

    # -- contacts -------------------------------------------------------------------------------
    def contacts(self, include_inactive=False):
        """Current contact points (call after settle). See Contacts for fields and frames."""
        m, d = self.model, self.data
        nc = d.ncon
        con = d.contact
        g1 = np.array(con.geom1[:nc], int) if nc else np.zeros(0, int)
        g2 = np.array(con.geom2[:nc], int) if nc else np.zeros(0, int)
        efc = np.array(con.efc_address[:nc], int) if nc else np.zeros(0, int)
        keep = np.ones(nc, bool) if include_inactive else efc >= 0
        idx = np.flatnonzero(keep)
        mm = len(idx)
        a = self._geom_obj[g1[idx]]
        b = self._geom_obj[g2[idx]]
        pa = self._geom_piece[g1[idx]]
        pb = self._geom_piece[g2[idx]]
        pos = np.array(con.pos[:nc])[idx] if mm else np.zeros((0, 3))
        frame = np.array(con.frame[:nc])[idx] if mm else np.zeros((0, 9))
        normal = frame[:, :3].copy()
        dist = np.array(con.dist[:nc])[idx] if mm else np.zeros(0)
        fn = np.zeros(mm)
        ft = np.zeros(mm)
        f6 = np.zeros(6)
        for j, c in enumerate(idx):
            if efc[c] >= 0:
                mujoco.mj_contactForce(m, d, int(c), f6)
                fn[j] = f6[0]
                ft[j] = np.linalg.norm(f6[1:3])
        swap = a > b                                   # canonical order: floor (-1) first, then a < b
        a2 = np.where(swap, b, a)
        b2 = np.where(swap, a, b)
        pa2 = np.where(swap, pb, pa)
        pb2 = np.where(swap, pa, pb)
        normal[swap] *= -1
        poses = self.poses()
        pos_a = np.zeros((mm, 3))
        pos_b = np.zeros((mm, 3))
        for j in range(mm):
            pos_a[j] = self._to_canonical(a2[j], pos[j], poses)
            pos_b[j] = self._to_canonical(b2[j], pos[j], poses)
        return Contacts(a=a2.astype(int), b=b2.astype(int), pos_world=pos, normal_world=normal, force=fn, force_t=ft,
                        dist=dist, pos_a=pos_a, pos_b=pos_b, geom_piece_a=pa2.astype(int), geom_piece_b=pb2.astype(int))

    def _to_canonical(self, i, p, poses):
        if i < 0:
            return p
        return _qmat(poses[i, 3:]).T @ (p - poses[i, :3]) / self.scales[i]

    def support_loads(self, contacts=None):
        """(n, n+1) N: upward (against gravity) contact force on object i from object j (last column: floor)."""
        c = self.contacts() if contacts is None else contacts
        g = self.model.opt.gravity
        up = -g / np.linalg.norm(g)
        L = np.zeros((self.n, self.n + 1))
        for a, b, nrm, f in zip(c.a, c.b, c.normal_world, c.force):
            u = f * float(nrm @ up)          # force on b from a along `up`; on a it is -u
            if u > 0 and b >= 0:
                L[b, a if a >= 0 else self.n] += u
            elif u < 0 and a >= 0:
                L[a, b] += -u
        return L

    def support_graph(self, min_frac=0.05, contacts=None):
        """(n, n+1) bool: [i, j] object i rests on object j (last column: floor).

        An edge needs the summed upward contact force from j on i to exceed `min_frac` of i's weight,
        so grazing / zero-force contacts and side contacts do not count. Rows of fixed objects are False.
        """
        L = self.support_loads(contacts)
        w = self.masses * np.linalg.norm(self.model.opt.gravity)
        S = L > (min_frac * w)[:, None]
        S[self.fixed] = False
        return S

    # -- multi-direction tilt test ----------------------------------------------------------------
    def tilt_thresholds(self, thresh=None):
        """(n,) m: movement threshold per object = 2% of its bbox diagonal, clipped to [2, 10] mm."""
        if thresh is not None:
            return np.full(self.n, float(thresh))
        return np.clip(0.02 * self.sizes, 0.002, 0.01)

    def tilt_test(self, n_dirs=8, max_deg=45.0, iters=5, hold=0.2, thresh=None, quiet_after=0.06,
                  quiet_speed=0.002, warm=True):
        """Critical tilt angle per azimuth, by bisection over constant-tilt trials from the current state.

        Each trial restores the current (assumed settled) state, tilts gravity by `theta` toward azimuth
        az (objects are pushed toward world (cos az, sin az, 0); equivalent to tilting the floor), and
        simulates up to `hold` s. It FAILS as soon as any free object's bbox corners move more than
        `tilt_thresholds()` from the start pose, and PASSES early once every point speed has stayed
        below `quiet_speed` after `quiet_after` s. The crit angle is the midpoint of the final bracket.

        warm=True seeds each direction's bracket from the previous direction's answer (expanding search),
        which saves trials because neighbouring directions usually have similar critical angles.
        State and gravity are restored afterwards.
        """
        t0 = time.perf_counter()
        m, d = self.model, self.data
        state0 = self.get_state()
        g0 = m.opt.gravity.copy()
        gmag = float(np.linalg.norm(g0))
        p0 = self.poses()
        c0 = self._world_corners(p0)
        thr = self.tilt_thresholds(thresh)
        dt = m.opt.timestep
        chunk = max(1, int(round(0.01 / dt)))
        nhold = int(np.ceil(hold / dt))
        nquiet = int(np.ceil(quiet_after / dt))
        azs = np.arange(n_dirs) * 360.0 / n_dirs
        crit = np.full(n_dirs, float(max_deg))
        capped = np.zeros(n_dirs, bool)
        mode = np.array([''] * n_dirs, dtype=object)
        first = -np.ones(n_dirs, int)
        width = np.zeros(n_dirs)
        stats = dict(sim=0.0, n=0)
        free = self._free

        def corner_disp(p):
            cd = np.zeros(self.n)
            for i in free:
                c1 = p[i, :3] + self._corners[i] @ _qmat(p[i, 3:]).T
                cd[i] = np.linalg.norm(c1 - c0[i], axis=1).max()
            return cd

        def classify(obj, p, cd):
            tilt = np.linalg.norm(_rotvec_world(p0[obj, 3:], p[obj, 3:])[:2])
            return 'topple' if tilt * self._radius[obj] > 0.3 * max(cd[obj], 1e-9) else 'slide'

        def trial(az, th):
            """True if something moves: corners beyond threshold, or still moving after `hold` s."""
            self.set_state(state0)
            a, t = np.radians(az), np.radians(th)
            m.opt.gravity[:] = gmag * np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)])
            steps = 0
            moved, obj, kind, quiet = False, -1, '', False
            while steps < 2 * nhold:
                mujoco.mj_step(m, d, nstep=chunk)
                steps += chunk
                p = self.poses()
                if not np.isfinite(p).all():
                    moved, obj, kind = True, int(free[0]), 'blowup'
                    break
                cd = corner_disp(p)
                over = cd > thr
                if over.any():
                    obj = int(np.argmax(np.where(over, cd / thr, -1)))
                    moved, kind = True, classify(obj, p, cd)
                    break
                if steps >= nquiet:
                    sp = self._point_speeds()
                    if sp.max() < quiet_speed:
                        quiet = True
                        break
                    if steps >= nhold and not moved:
                        # still moving after `hold`: a failure. Keep going (up to another `hold`) only to
                        # see which way it goes; the fastest object is the one that moved first.
                        moved, obj = True, int(np.argmax(sp))
                if moved and steps >= 2 * nhold - chunk:
                    kind = classify(obj, p, cd)
            if moved and not kind:
                kind = classify(obj, p, corner_disp(p))
            stats['sim'] += steps * dt
            stats['n'] += 1
            return moved, obj, kind

        prev = None
        for k, az in enumerate(azs):
            if len(free) == 0:
                capped[k] = True
                continue
            fail_info = None
            if warm and prev is not None and prev < max_deg:
                # expanding bracket around the previous direction's answer
                step = 4.0
                lo_t, hi_t = max(0.0, prev - step / 2), min(float(max_deg), prev + step / 2)
                mv, o, kd = trial(az, hi_t)
                if mv:
                    hi, fail_info = hi_t, (o, kd)
                    lo = None
                    while lo is None:
                        mv2, o2, kd2 = trial(az, lo_t) if lo_t > 0 else (False, -1, '')
                        if mv2:
                            hi, fail_info = lo_t, (o2, kd2)
                            step *= 2
                            lo_t = max(0.0, lo_t - step)
                        else:
                            lo = lo_t
                else:
                    lo = hi_t
                    hi = None
                    while hi is None:
                        if lo >= max_deg:
                            break
                        nxt = min(float(max_deg), lo + step)
                        mv2, o2, kd2 = trial(az, nxt)
                        if mv2:
                            hi, fail_info = nxt, (o2, kd2)
                        else:
                            lo = nxt
                            step *= 2
                    if hi is None:
                        crit[k], capped[k] = max_deg, True
                        prev = float(max_deg)
                        continue
            else:
                mv, o, kd = trial(az, max_deg)
                if not mv:
                    crit[k], capped[k] = max_deg, True
                    prev = float(max_deg)
                    continue
                lo, hi, fail_info = 0.0, float(max_deg), (o, kd)
            res = max_deg / 2 ** iters
            while hi - lo > res + 1e-9:
                mid = 0.5 * (lo + hi)
                mv, o, kd = trial(az, mid)
                if mv:
                    hi, fail_info = mid, (o, kd)
                else:
                    lo = mid
            crit[k] = 0.5 * (lo + hi)
            width[k] = hi - lo
            first[k], mode[k] = fail_info
            prev = crit[k]
        self.set_state(state0)
        m.opt.gravity[:] = g0
        mujoco.mj_forward(m, d)
        return TiltResult(crit_deg=crit, azimuth_deg=azs, capped=capped, mode=mode.astype(str), first_obj=first,
                          resolution_deg=float(width.max()), sim_time=stats['sim'],
                          wall_time=time.perf_counter() - t0, n_trials=stats['n'])

    # -- rendering ------------------------------------------------------------------------------
    def _get_renderer(self, width, height, model=None):
        model = self.model if model is None else model
        key = (width, height, id(model))
        if self._renderer is None or self._render_size != key:
            if self._renderer is not None:
                self._renderer.close()
            # the directional light's shadow map covers model.stat.extent around stat.center: fit it to the
            # objects, not the (large) floor, or shadows come out blocky and speckled
            cs = np.concatenate(self._world_corners()) if self.n else np.zeros((1, 3))
            lo, hi = cs.min(0), cs.max(0)
            model.stat.center[:] = (lo + hi) / 2
            model.stat.extent = max(float(np.linalg.norm(hi - lo)), 0.1)
            # put the sun just outside the objects along its direction: a light 10 m away from a 20 cm scene
            # wastes the shadow map's depth precision (shadow acne)
            ld = model.light_dir[0] / np.linalg.norm(model.light_dir[0])
            model.light_pos[0] = model.stat.center - ld * 1.5 * model.stat.extent
            self._renderer = mujoco.Renderer(model, height=height, width=width)
            self._render_size = key
        return self._renderer

    def visuals(self):
        """list (n,) of VisualMesh or None per placement (what 'visual' rendering draws for each object)."""
        return [load_visual(p.asset_id, self.assets_root) for p in self.placements]

    def _render_model(self):
        """The render-only model (built once per Scene), or None when no object has a visual mesh.

        It is the physics spec (same floor, lights, bodies, joints and collision geoms, in the same order) plus,
        for every object with a visual mesh, one extra geom on its body: the visual mesh (contype = conaffinity
        = 0, group VIS_GROUP), while that body's collision geoms move to group HIDDEN_GROUP. Meshes are shared
        per (asset, scale_mult) and textures / materials per asset, so N copies of an object cost one texture.
        It is never stepped: before each frame its qpos (same layout) and static body poses are copied from the
        physics state and only kinematics run.
        """
        if self._rmodel is None:
            vis = self.visuals()
            self._rmodel = False
            if any(v is not None for v in vis):
                self._build_render_model(vis)
        return self._rmodel or None

    def _build_render_model(self, vis):
        spec = self._make_spec(*self._spec_args)
        rgb = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
        mats, meshes, ids = {}, {}, []
        for i, (p, v, s) in enumerate(zip(self.placements, vis, self.scales)):
            if v is None:
                continue
            mat = mats.get(p.asset_id)
            if mat is None:
                mat = f'vis_mat{len(mats)}'
                ms = spec.add_material(name=mat, rgba=[float(x) for x in v.rgba], specular=VIS_SPECULAR,
                                       shininess=VIS_SHININESS, texuniform=False, texrepeat=[1.0, 1.0])
                if v.texture is not None:
                    h, w = v.texture.shape[:2]
                    tex = spec.add_texture(name=f'vis_tex{len(mats)}', type=mujoco.mjtTexture.mjTEXTURE_2D,
                                           width=int(w), height=int(h), nchannel=3)
                    tex.data = np.ascontiguousarray(v.texture, np.uint8).tobytes()
                    names = [''] * int(mujoco.mjtTextureRole.mjNTEXROLE)
                    names[rgb] = f'vis_tex{len(mats)}'
                    ms.textures = names
                mats[p.asset_id] = mat
            key = p.asset_id if SHARED_VIS_MESHES else (p.asset_id, float(s))
            mesh = meshes.get(key)
            if mesh is None:
                mesh = f'vis_mesh{len(meshes)}'
                kw = dict(name=mesh, uservert=v.verts.ravel().tolist(), userface=v.faces.ravel().tolist(),
                          scale=[1.0 if SHARED_VIS_MESHES else float(s)] * 3)
                if v.uv is not None:
                    uv = np.asarray(v.uv, np.float64).copy()
                    uv[:, 1] = 1.0 - uv[:, 1]          # OBJ convention -> MuJoCo (texture row 0 at v = 0)
                    kw.update(usertexcoord=uv.ravel().tolist(), userfacetexcoord=v.face_uv.ravel().tolist())
                me = spec.add_mesh(**kw)
                me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL   # open scans have no volume
                meshes[key] = mesh
            body = spec.body(f'obj{i}')
            for g in body.geoms:
                g.group = HIDDEN_GROUP
            body.add_geom(name=f'vis{i}', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, material=mat,
                          contype=0, conaffinity=0, group=VIS_GROUP)
            ids.append(i)
        rm = spec.compile()
        m = self.model
        assert rm.nq == m.nq and rm.nbody == m.nbody, 'render model does not mirror the physics model'
        src = -np.ones(rm.ngeom, int)                  # render geom -> physics geom (same body, same order)
        src[:m.body_geomnum[0]] = np.arange(m.body_geomnum[0])
        for b in range(1, m.nbody):
            k = int(m.body_geomnum[b])
            src[rm.body_geomadr[b]:rm.body_geomadr[b] + k] = np.arange(m.body_geomadr[b], m.body_geomadr[b] + k)
        self._rmodel, self._rdata, self._r_src = rm, mujoco.MjData(rm), src
        self._r_hidden = np.flatnonzero(rm.geom_group == HIDDEN_GROUP)
        self._r_vis_objs = np.array(ids, int)
        self._r_scaled = {}
        if SHARED_VIS_MESHES and ids:
            # the shared mesh is at scale 1: put each instance's mesh frame (MuJoCo recentres meshes at their
            # centroid) at s x its offset; _update_scene then scales its drawn rotation matrix by s
            gid = np.array([rm.geom(f'vis{i}').id for i in ids], int)
            gs = self.scales[ids]
            rm.geom_pos[gid] *= gs[:, None]
            rm.geom_rbound[gid] *= gs
            rm.geom_aabb[gid] *= gs[:, None]
            self._r_scaled = {int(g): float(x) for g, x in zip(gid, gs) if x != 1.0}
        self.render_compile_info = dict(n_visual_objects=len(ids), n_meshes=len(meshes), n_textures=len(mats),
                                        nmeshvert=int(rm.nmeshvert), ntexdata=int(rm.ntexdata))

    def _sync_render(self, mode):
        """Pose the render model like the physics state (and copy geom colours, e.g. recoloured objects)."""
        rm, rd, m, d = self._rmodel, self._rdata, self.model, self.data
        rd.qpos[:] = d.qpos
        rd.time = d.time
        rm.body_pos[:] = m.body_pos
        rm.body_quat[:] = m.body_quat
        ok = self._r_src >= 0
        rm.geom_rgba[ok] = m.geom_rgba[self._r_src[ok]]
        if mode == 'overlay':
            rm.geom_rgba[self._r_hidden, 3] = OVERLAY_ALPHA
        mujoco.mj_kinematics(rm, rd)
        mujoco.mj_camlight(rm, rd)

    def _update_scene(self, r, data, camera, opt):
        """Renderer.update_scene, then per-instance scale_mult of shared visual meshes (render model only)."""
        r.update_scene(data, camera=camera, scene_option=opt)
        if data is self._rdata:
            # scans are often open or not consistently wound: draw them double-sided (as glTF doubleSided);
            # closed convex pieces look the same either way
            r.scene.flags[int(mujoco.mjtRndFlag.mjRND_CULL_FACE)] = 0
        if self._r_scaled and data is self._rdata:
            gtype = int(mujoco.mjtObj.mjOBJ_GEOM)
            scn = r.scene
            for k in range(scn.ngeom):
                g = scn.geoms[k]
                if g.objtype == gtype:
                    s = self._r_scaled.get(int(g.objid))
                    if s is not None:
                        g.mat = np.asarray(g.mat) * s

    def _render_source(self, geoms, width, height):
        """(renderer, model, data, scene_option, mode) for render mode `geoms` (None: the scene's default).
        Order matters: the renderer setup places the light, then forward / sync propagate it to light_xpos."""
        mode = _render_mode(geoms if geoms is not None else self.render_geoms)
        rm = self._render_model() if mode != 'collision' else None
        r = self._get_renderer(width, height, rm)
        mujoco.mj_forward(self.model, self.data)       # as before, in every mode (no effect on the trajectory)
        if rm is not None:
            self._sync_render(mode)
            opt = mujoco.MjvOption()
            if mode == 'overlay':
                opt.geomgroup[HIDDEN_GROUP] = 1
            return r, rm, self._rdata, opt, mode
        return r, self.model, self.data, None, mode

    def auto_camera(self, azimuth=135.0, elevation=-25.0, margin=1.15, poses=None):
        """mjvCamera framing every object (bbox corners) with the default 45 deg fovy."""
        cs = np.concatenate(self._world_corners(poses)) if self.n else np.zeros((1, 3))
        lo, hi = cs.min(0), cs.max(0)
        lo[2] = min(lo[2], 0.0)
        centre = (lo + hi) / 2
        radius = max(np.linalg.norm(hi - lo) / 2, 0.05)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = centre
        cam.distance = margin * radius / np.sin(np.radians(self.model.vis.global_.fovy / 2))
        cam.azimuth = azimuth
        cam.elevation = elevation
        return cam

    def _camera(self, camera):
        if camera is None:
            return self.auto_camera()
        if isinstance(camera, dict):
            cam = self.auto_camera(**{k: v for k, v in camera.items() if k in ('azimuth', 'elevation', 'margin')})
            for k in ('distance', 'azimuth', 'elevation'):
                if k in camera:
                    setattr(cam, k, camera[k])
            if 'lookat' in camera:
                cam.lookat[:] = camera['lookat']
            return cam
        return camera                  # MjvCamera, or a model camera name / id

    def render(self, path=None, width=640, height=480, camera=None, geoms=None):
        """(H,W,3) uint8 image. camera: None (auto-framed), dict(azimuth=, elevation=, distance=, lookat=,
        margin=), an mujoco.MjvCamera, or a model camera name/id. Saves a PNG if `path` is given.
        geoms: 'visual' | 'collision' | 'overlay' (None: self.render_geoms; see the module docstring)."""
        r, model, data, opt, _ = self._render_source(geoms, width, height)
        self._update_scene(r, data, self._camera(camera), opt)
        img = r.render().copy()
        if path is not None:
            _save_png(img, path)
        return img

    def record(self, seconds, fps=30, path='x.gif', width=480, height=360, camera=None, stop_when_rested=False,
               geoms=None):
        """Simulate `seconds` (advancing the scene's state) and write a GIF to `path` (None: no file).
        Camera is framed once, at the start, with extra margin. stop_when_rested ends early once every free
        body is below its rest speed. Returns the frames (k,H,W,3) uint8. geoms: as in render()."""
        cam = self._camera(camera if camera is not None else dict(margin=1.4))
        r, model, data, opt, mode = self._render_source(geoms, width, height)
        m, d = self.model, self.data
        per = max(1, int(round(1.0 / (fps * m.opt.timestep))))
        frames = []
        nframes = int(round(seconds * fps))

        def grab():
            if model is not m:
                self._sync_render(mode)
            self._update_scene(r, data, cam, opt)
            frames.append(r.render().copy())

        for _ in range(nframes + 1):
            grab()
            mujoco.mj_step(m, d, nstep=per)
            if self._check_blowup():
                break
            if stop_when_rested and np.all(self._point_speeds() <= self.rest_speed()):
                grab()
                break
        frames = np.stack(frames)
        if path is not None:
            _save_gif(frames, path, fps)
        return frames

    def close(self):
        """Free the renderer (GL context) and the render-only model; the physics state is kept."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._render_size = None
        self._rmodel = None
        self._rdata = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def _render_mode(geoms):
    mode = RENDER_GEOMS if geoms is None else str(geoms)
    if mode not in RENDER_MODES:
        raise ValueError(f'render geoms must be one of {RENDER_MODES}, got {mode!r}')
    return mode


def _as_placement(p):
    if isinstance(p, Placement):
        return Placement(str(p.asset_id), np.asarray(p.pos, float), _qnorm(p.quat), float(p.scale_mult), bool(p.fixed))
    if isinstance(p, dict):
        return _as_placement(Placement(**p))
    raise TypeError(f'expected Placement, got {type(p)}')


def _save_png(img, path):
    from PIL import Image
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)


def _save_gif(frames, path, fps):
    from PIL import Image
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ims = [Image.fromarray(f) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(round(1000 / fps)), loop=0, optimize=False)


def quat_from_axis_angle(axis, angle_rad):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.r_[np.cos(angle_rad / 2), np.sin(angle_rad / 2) * axis]
