"""The Stray Scanner reader, on a made-up recording written in the app's format (docs/format.md of strayrobots/scanner)."""
import shutil

import av
import numpy as np
import pytest
from PIL import Image

from tablefill import scan, stray, synthetic

FRAMES = 30
VIDEO_SIZE = (640, 480)        # the app records 1920 x 1440; a smaller video checks that the lens values are rescaled
STILL = range(18, 25)          # the phone stops moving here


def camera_eye(k):
    if k < 10:
        return (0.15, -2.2, 1.4)           # too far: little depth within MAX_DEPTH
    return (0.05 + 0.01 * min(k, STILL.start) + 0.01 * max(0, k - STILL.stop), -0.85, 0.62)


def write_recording(folder):
    """A made-up recording in the app's format: the phone first too far away, then close, still for frames 18-24."""
    (folder / 'depth').mkdir(parents=True)
    (folder / 'confidence').mkdir()
    K = synthetic.camera_matrix(*VIDEO_SIZE)
    K_app = K.copy()
    K_app[:2] *= 1920 / VIDEO_SIZE[0]                  # the app gives lens values for 1920 x 1440
    np.savetxt(folder / 'camera_matrix.csv', K_app, delimiter=',')
    rows, depths = [], []
    with av.open(str(folder / 'rgb.mp4'), 'w') as container:
        stream = container.add_stream('libx265', rate=30)
        stream.width, stream.height, stream.pix_fmt = *VIDEO_SIZE, 'yuv420p'
        stream.options = {'x265-params': 'log-level=none'}
        for k in range(FRAMES):
            frame, pose = synthetic.make_frame(eye=camera_eye(k), rgb_size=VIDEO_SIZE, seed=k)
            millimetres = np.round(frame.depth * 1000).astype(np.uint16)
            Image.fromarray(millimetres).save(folder / 'depth' / f'{k:06d}.png')
            Image.fromarray(np.where(frame.depth > 0, 2, 0).astype(np.uint8)).save(folder / 'confidence' / f'{k:06d}.png')
            depths.append(millimetres)
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame.rgb, format='rgb24')):
                container.mux(packet)
            x, y, z = pose[:3, 3]
            rows.append(f'{k / 30:.4f}, {k:06d}, {x:.5f}, {y:.5f}, {z:.5f}, 0, 0, 0, 1, '
                        f'{K_app[0, 0]:.3f}, {K_app[1, 1]:.3f}, {K_app[0, 2]:.3f}, {K_app[1, 2]:.3f}, , ')
        for packet in stream.encode():
            container.mux(packet)
    (folder / 'odometry.csv').write_text('timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, distortion_center_y\n'
                                         + '\n'.join(rows) + '\n')
    return depths, K


@pytest.fixture(scope='module')
def recording(tmp_path_factory):
    folder = tmp_path_factory.mktemp('stray') / '71de12f9'
    depths, K = write_recording(folder)
    return folder, depths, K


def test_reads_one_frame(recording):
    folder, depths, K = recording
    frame, index = stray.load_frame(folder, 20)
    assert index == 20
    assert frame.rgb.shape == (VIDEO_SIZE[1], VIDEO_SIZE[0], 3)
    assert np.allclose(frame.depth, depths[20] / 1000.0, atol=1e-6)
    assert np.allclose(frame.K, K, atol=1e-3)          # back in the video's pixels
    assert set(np.unique(frame.confidence)) <= {0, 2}


def test_chooses_a_still_frame_that_sees_the_table(recording):
    folder, _, _ = recording
    assert stray.choose_frame(folder) in STILL


def test_reads_a_zip_and_finds_the_table(recording, tmp_path):
    folder, _, _ = recording
    archive = shutil.make_archive(str(tmp_path / 'recording'), 'zip', folder.parent, folder.name)
    assert stray.is_recording(archive)
    frame, index = stray.load_frame(archive)
    table = scan.scan_table(frame)
    assert np.allclose(table.size, (1.2, 0.7), atol=0.03)
    assert len(table.real_objects) == len(synthetic.DEFAULT_CLUTTER)
