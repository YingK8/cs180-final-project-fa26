"""Find the table plane in one iPhone LiDAR frame and return its outline.

Live (Record3D app, USB Streaming mode on, press record):
    python detect_table.py                 # detect + plot
    python detect_table.py --save f.npz    # also save the frame for offline use
Offline:
    python detect_table.py --file f.npz    # npz with depth, rgb, K (RGB intrinsics), optional conf
Self-check:
    python detect_table.py --selftest
"""
import argparse

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

MAX_DEPTH = 1.5     # m, drop points farther than this (tune for your scene)
DIST_THRESH = 0.01  # m, RANSAC inlier distance; LiDAR noise is ~5-10 mm
CELL = 0.02         # m, grid cell for picking the largest connected plane blob
ITERS = 500


def backproject(depth, K, conf=None):
    """Depth image (m) + intrinsics at depth resolution -> (N, 3) camera-frame points."""
    v, u = np.mgrid[:depth.shape[0], :depth.shape[1]]
    keep = np.isfinite(depth) & (depth > 0) & (depth < MAX_DEPTH)
    if conf is not None and conf.size:
        keep &= conf == 2  # Record3D confidence: 0 low, 1 medium, 2 high
    z = depth[keep]
    return np.stack([(u[keep] - K[0, 2]) * z / K[0, 0], (v[keep] - K[1, 2]) * z / K[1, 1], z], 1)


def fit_plane(pts, rng):
    """RANSAC + SVD refit. Returns unit normal n, offset d (n.p + d = 0), inlier mask."""
    best = np.zeros(len(pts), bool)
    for _ in range(ITERS):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        inl = np.abs((pts - a) @ (n / np.linalg.norm(n))) < DIST_THRESH
        if inl.sum() > best.sum():
            best = inl
    c = pts[best].mean(0)
    n = np.linalg.svd(pts[best] - c, full_matrices=False)[2][-1]
    n = n if n[2] < 0 else -n  # face the camera
    return n, -n @ c, np.abs((pts - c) @ n) < DIST_THRESH


def min_area_rect(poly):
    """Rotating calipers over convex-hull edges -> 4 corners (2D)."""
    best = None
    for i in range(len(poly)):
        e = poly[(i + 1) % len(poly)] - poly[i]
        e = e / np.linalg.norm(e)
        R = np.array([e, [-e[1], e[0]]])
        q = poly @ R.T
        lo, hi = q.min(0), q.max(0)
        if best is None or np.prod(hi - lo) < best[0]:
            best = (np.prod(hi - lo), R, lo, hi)
    _, R, lo, hi = best
    return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) @ R


def detect_table(pts, seed=0):
    """(N, 3) points -> dict(normal, d, polygon (M,3), rect (4,3), area m^2, size (w, h) m, inliers)."""
    if len(pts) < 100:
        raise SystemExit(f"Only {len(pts)} usable depth points. Move closer than MAX_DEPTH={MAX_DEPTH} m?")
    # ponytail: largest plane = table; crop with MAX_DEPTH or use Record3D pose gravity if it grabs a wall/floor
    n, d, inl = fit_plane(pts, np.random.default_rng(seed))
    P = pts[inl]
    c = P.mean(0) - (P.mean(0) @ n + d) * n
    e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    E = np.stack([e1, np.cross(n, e1)])          # (2, 3) in-plane basis
    uv = (P - c) @ E.T
    # keep the largest connected blob of plane points (drops coplanar junk away from the table)
    ij = np.floor((uv - uv.min(0)) / CELL).astype(int)
    grid = np.zeros(ij.max(0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    lab = ndimage.label(grid)[0][ij[:, 0], ij[:, 1]]
    blob = lab == np.bincount(lab).argmax()
    uv = uv[blob]
    inl[np.flatnonzero(inl)[~blob]] = False
    # ponytail: convex hull, so L-shaped/cluttered-edge tables get filled in; swap for an alpha shape if needed
    hull = ConvexHull(uv)
    poly = uv[hull.vertices]
    rect = min_area_rect(poly)
    size = sorted([np.linalg.norm(rect[1] - rect[0]), np.linalg.norm(rect[2] - rect[1])], reverse=True)
    return dict(normal=n, d=d, polygon=c + poly @ E, rect=c + rect @ E,
                area=hull.volume, size=size, inliers=inl)  # 2D hull .volume is area


def grab_record3d():
    """One frame from the Record3D app over USB."""
    from threading import Event
    from record3d import Record3DStream
    devs = Record3DStream.get_connected_devices()
    if not devs:
        raise SystemExit("No iPhone found. Plug in USB, open Record3D, enable USB Streaming, press record.")
    ev, s = Event(), Record3DStream()
    s.on_new_frame = ev.set
    s.on_stream_stopped = lambda: print("stream stopped")
    s.connect(devs[0])
    if not ev.wait(10):
        raise SystemExit("No frame within 10 s. Is Record3D recording?")
    k = s.get_intrinsic_mat()
    return dict(depth=np.array(s.get_depth_frame()), rgb=np.array(s.get_rgb_frame()),
                conf=np.array(s.get_confidence_frame()),
                K=np.array([[k.fx, 0, k.tx], [0, k.fy, k.ty], [0, 0, 1]]))


def run(frame):
    depth, rgb, K = frame["depth"], frame["rgb"], frame["K"]
    S = np.diag([depth.shape[1] / rgb.shape[1], depth.shape[0] / rgb.shape[0], 1])  # K is for RGB res
    res = detect_table(backproject(depth, S @ K, frame.get("conf")))
    print(f"normal {np.round(res['normal'], 3)}  d {res['d']:.3f} m")
    print(f"area {res['area']:.3f} m^2  rect {res['size'][0]:.3f} x {res['size'][1]:.3f} m  "
          f"({res['inliers'].sum()} inlier pts)")

    import matplotlib.pyplot as plt
    proj = lambda X: (X @ K.T)[:, :2] / X[:, 2:]
    plt.imshow(rgb)
    for X, kw in [(res["polygon"], dict(color="lime")), (res["rect"], dict(color="red", ls="--"))]:
        uv = proj(np.vstack([X, X[:1]]))
        plt.plot(uv[:, 0], uv[:, 1], **kw)
    plt.title(f"table {res['size'][0]:.2f} x {res['size'][1]:.2f} m")
    plt.axis("off")
    plt.show()
    return res


def selftest():
    rng = np.random.default_rng(1)
    W, H = 1.0, 0.6
    # table in its own frame, then rotate/translate in front of the camera
    tab = np.c_[rng.uniform(-W / 2, W / 2, (8000, 1)), rng.uniform(-H / 2, H / 2, (8000, 1)),
                rng.normal(0, 0.003, (8000, 1))]
    cube = rng.uniform(0, 0.1, (800, 3)) + [0.1, 0.05, 0.005]       # block sitting on the table
    clutter = rng.uniform([-1, -1, 0], [1, 1, 0.8], (1500, 3))        # random junk
    ang = np.deg2rad(50)
    R = np.array([[1, 0, 0], [0, np.cos(ang), -np.sin(ang)], [0, np.sin(ang), np.cos(ang)]])
    R = R @ np.array([[np.cos(0.3), -np.sin(0.3), 0], [np.sin(0.3), np.cos(0.3), 0], [0, 0, 1]])
    pts = np.vstack([tab, cube, clutter]) @ R.T + [0, 0.2, 1.0]
    res = detect_table(pts)
    true_n = R @ [0, 0, 1]
    err = np.degrees(np.arccos(abs(res["normal"] @ true_n)))
    assert err < 2, f"normal off by {err:.2f} deg"
    assert abs(res["area"] - W * H) / (W * H) < 0.05, res["area"]
    assert np.allclose(res["size"], [W, H], rtol=0.05), res["size"]
    assert np.abs(res["polygon"] @ res["normal"] + res["d"]).max() < 1e-6  # outline lies on plane

    # backproject: flat wall at 1 m with an identity-ish camera
    K = np.array([[100, 0, 50], [0, 100, 40], [0, 0, 1.0]])
    P = backproject(np.ones((80, 100)), K)
    assert P.shape == (8000, 3) and np.allclose(P[:, 2], 1) and np.isclose(P[:, 0].min(), -0.5)
    print(f"selftest ok: normal err {err:.2f} deg, area {res['area']:.3f}, size {np.round(res['size'], 3)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="saved .npz frame (depth, rgb, K, optional conf)")
    ap.add_argument("--save", help="save the live frame to this .npz")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        frame = dict(np.load(a.file)) if a.file else grab_record3d()
        if a.save:
            np.savez_compressed(a.save, **frame)
        run(frame)
