"""Read one frame of a Stray Scanner recording (the free iPhone app, github.com/strayrobots/scanner).

A recording is a folder (or a .zip of one) holding, per docs/format.md of that repository:
  rgb.mp4             the colour video (HEVC)
  depth/000000.png    16-bit depth in millimetres, 256 x 192, one per video frame
  confidence/000000.png   0, 1 or 2 per depth pixel (2 = most confident)
  camera_matrix.csv   3 x 3 lens matrix of the full-size colour image (1920 x 1440 on current iPhones)
  odometry.csv        per frame: timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, ...

Depth frame i goes with video frame i, as in the app authors' own reader (StrayVisualizer).
"""
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .scan import MAX_DEPTH, Frame

REFERENCE_WIDTH = 1920   # the colour resolution the lens values are given for, unless they fit the video as it is
SCORE_EVERY = 3          # frames between those scored when choosing one
NEARLY_AS_GOOD = 0.8     # frames seeing at least this share of the best frame's depth; of these, the stillest is used


def is_recording(path):
    path = Path(path)
    return (path.is_dir() and (path / 'rgb.mp4').exists()) or (path.suffix == '.zip' and zipfile.is_zipfile(path))


def open_recording(path):
    """The recording's folder; a .zip is unpacked to a temporary folder (kept until the program ends)."""
    path = Path(path)
    if path.is_dir():
        return path
    target = Path(tempfile.mkdtemp(prefix='stray_'))
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            destination = (target / member).resolve()
            if not destination.is_relative_to(target.resolve()):
                raise ValueError(f'{path} holds a file outside its own folder: {member}')
        archive.extractall(target)
    found = [p.parent for p in target.rglob('rgb.mp4')]
    if len(found) != 1:
        raise ValueError(f'{path} should hold one Stray Scanner recording (one rgb.mp4), found {len(found)}')
    return found[0]


def depth_files(folder):
    files = sorted((folder / 'depth').glob('*.png'))
    if not files:
        raise ValueError(f'{folder} has no depth/*.png files')
    return files


def read_depth(folder, index):
    """Depth in metres and confidence of one frame."""
    name = f'{index:06d}.png'
    depth = np.array(Image.open(folder / 'depth' / name)).astype(np.float32) / 1000.0
    confidence_file = folder / 'confidence' / name
    confidence = np.array(Image.open(confidence_file)) if confidence_file.exists() else None
    return depth, confidence


def odometry(folder):
    """Rows of odometry.csv as a dict of columns (empty if there is no file)."""
    file = folder / 'odometry.csv'
    if not file.exists():
        return {}
    lines = file.read_text().strip().splitlines()
    header = [name.strip() for name in lines[0].split(',')]
    rows = [[value.strip() for value in line.split(',')] for line in lines[1:]]
    columns = {}
    for k, name in enumerate(header):
        try:
            columns[name] = np.array([float(row[k]) if k < len(row) and row[k] else np.nan for row in rows])
        except ValueError:
            continue
    return columns


def choose_frame(folder):
    """The frame that sees the most confident, nearby depth, preferring one where the phone was still (sharper picture)."""
    files = depth_files(folder)
    indices = list(range(0, len(files), SCORE_EVERY))
    scores = []
    for i in indices:
        depth, confidence = read_depth(folder, i)
        good = (depth > 0) & (depth < MAX_DEPTH)
        if confidence is not None:
            good &= confidence == 2
        scores.append(good.sum())
    scores = np.array(scores, float)
    edge = len(files) // 20                     # the first and last 5%: the phone is often still settling there
    middle = [k for k, i in enumerate(indices) if edge <= i < len(files) - edge]
    if middle:
        scores[[k for k in range(len(indices)) if k not in set(middle)]] = -1
    best = np.flatnonzero(scores >= NEARLY_AS_GOOD * scores.max())
    columns = odometry(folder)
    if all(name in columns for name in ('x', 'y', 'z')) and len(columns['x']) == len(files) and len(files) > 1:
        position = np.stack([columns['x'], columns['y'], columns['z']], 1)
        steps = np.linalg.norm(np.diff(position, axis=0), axis=1)
        speed = np.r_[steps[0], steps]           # frame 0 moves as much as its first step, not 0
        # Around the frame, not just one step; repeating the end values, so the ends do not look stiller than they are.
        speed = np.convolve(np.pad(speed, 2, mode='edge'), np.ones(5) / 5, mode='valid')
        return indices[min(best, key=lambda k: speed[indices[k]])]
    return indices[int(best[np.argmax(scores[best])])]


def read_video_frame(folder, index):
    import av
    with av.open(str(folder / 'rgb.mp4')) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        for k, frame in enumerate(container.decode(stream)):
            if k == index:
                return frame.to_ndarray(format='rgb24')
    raise ValueError(f'rgb.mp4 has fewer than {index + 1} frames')


def lens_matrix(folder, index, video_width):
    """The colour camera's matrix at this frame, in the video's pixels."""
    columns = odometry(folder)
    if all(name in columns for name in ('fx', 'fy', 'cx', 'cy')) and index < len(columns['fx']) and np.isfinite(columns['fx'][index]):
        fx, fy, cx, cy = (float(columns[name][index]) for name in ('fx', 'fy', 'cx', 'cy'))
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    else:
        K = np.loadtxt(folder / 'camera_matrix.csv', delimiter=',').reshape(3, 3)
    given_for = video_width if abs(2 * K[0, 2] - video_width) < 0.1 * video_width else REFERENCE_WIDTH
    K[:2] *= video_width / given_for
    return K


def load_frame(path, index=None):
    """(Frame, frame number) from a Stray Scanner recording; the frame is chosen if not given."""
    folder = open_recording(path)
    index = choose_frame(folder) if index is None else index
    depth, confidence = read_depth(folder, index)
    rgb = read_video_frame(folder, index)
    return Frame(depth, rgb, lens_matrix(folder, index, rgb.shape[1]), confidence), index
