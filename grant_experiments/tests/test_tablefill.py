"""End-to-end checks on made-up frames (no phone, no API key). Run: uv run pytest"""
import math

import numpy as np
import pytest

from tablefill import fill, live, model, scan, synthetic, theme
from tablefill.synthetic import DEFAULT_CLUTTER


@pytest.fixture(scope='module')
def loaded():
    return model.load()


@pytest.fixture(scope='module')
def frame_and_scan():
    frame, _ = synthetic.make_frame()
    return frame, scan.scan_table(frame)


def thing_cells(table_scan, thing):
    """Cells under a made-up object's true footprint."""
    centres = table_scan.grid.centres().reshape(-1, 2)
    cx, cy = thing.centre_xy
    if thing.radius is not None:
        under = (centres[:, 0] - cx) ** 2 + (centres[:, 1] - cy) ** 2 <= thing.radius ** 2
    else:
        c, s = math.cos(thing.yaw), math.sin(thing.yaw)
        local = (centres - [cx, cy]) @ np.array([[c, -s], [s, c]])
        under = (np.abs(local) <= np.array(thing.size[:2]) / 2).all(1)
    return under.reshape(table_scan.grid.shape)


def test_table_and_objects_are_found(frame_and_scan):
    _, table_scan = frame_and_scan
    assert np.allclose(table_scan.size, (1.2, 0.7), atol=0.03)
    assert len(table_scan.real_objects) == len(DEFAULT_CLUTTER)
    heights = sorted(o.height for o in table_scan.real_objects)
    assert np.allclose(heights, sorted(t.size[2] for t in DEFAULT_CLUTTER), atol=0.02)


def test_free_space_avoids_real_objects(frame_and_scan):
    _, table_scan = frame_and_scan
    for thing in DEFAULT_CLUTTER:
        under = thing_cells(table_scan, thing)
        assert not (table_scan.free & under).any(), thing
    assert table_scan.free.sum() > 0.5 * table_scan.inside.sum()


@pytest.mark.parametrize('theme_name', ['kitchen', 'office', 'random'])
def test_filled_objects_fit(frame_and_scan, loaded, theme_name):
    _, table_scan = frame_and_scan
    chosen = theme.resolve(theme_name, loaded.class_names)
    for seed in range(3):
        result = fill.fill(table_scan, loaded, chosen, seed=seed)
        assert len(result.names) >= 2
        on_table = [k for k, s in enumerate(result.supports) if s < 0]
        for k in on_table:                                    # every table object is on free, seen table
            cells, in_map = fill.footprint_cells(table_scan.grid, result.boxes[k])
            assert in_map and table_scan.free[cells[:, 0], cells[:, 1]].all(), result.names[k]
        for k, box in enumerate(result.boxes):                # no two new objects overlap
            others = np.delete(result.boxes, k, 0)
            assert not fill.boxes_overlap(box, others).any(), result.names[k]
        for k, s in enumerate(result.supports):               # stacked objects sit on their support
            if s >= 0:
                assert fill.on_top_of(result.boxes[k], result.boxes[s])
                assert abs(result.boxes[k, 2] - result.boxes[k, 5] / 2 - (result.boxes[s, 2] + result.boxes[s, 5] / 2)) < 1e-4


def test_theme_steers_the_choice(frame_and_scan, loaded):
    _, table_scan = frame_and_scan
    names = loaded.class_names
    kitchen = theme.resolve('kitchen', names)
    scores = kitchen.score_vector(names)
    chosen = [n for seed in range(4) for n in fill.fill(table_scan, loaded, kitchen, seed=seed).names]
    assert np.mean([scores[names.index(n)] >= 0.5 for n in chosen]) > 0.8


def test_themes_resolve(loaded, monkeypatch):
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    monkeypatch.setenv('TABLEFILL_NO_CLAUDE_CODE', '1')            # no Claude at all: saved themes only
    names = loaded.class_names
    assert (theme.resolve('', names).score_vector(names) == 1).all()
    assert theme.resolve('Kitchen', names).table_type == 'kitchen_counter'
    assert theme.resolve('a table with computer hardware', names).name == 'computer hardware'
    excluded = theme.Theme('x', scores={'mug': 1.0}, excluded=['mug'], origin='saved')
    assert excluded.score_vector(names)[names.index('mug')] == 0
    with pytest.raises(LookupError):
        theme.resolve('pirate treasure', names)


def test_window_fits():
    free = np.ones((10, 6), bool)
    free[4, :] = False                     # free rows 0-3 and 5-9
    assert fill.window_fits(free, 4, 6)[:, 0].tolist() == [True, False, False, False, False, True, True]
    assert fill.window_fits(free, 5, 6).any() and not fill.window_fits(free, 6, 6).any()
    assert fill.fits_on_table(free, (0.03, 0.05)) and not fill.fits_on_table(free, (0.2, 0.2))


def test_wifi_depth_round_trip():
    """Record3D's hue colouring (as in Kevin's test frame) decodes back to the depth."""
    depth = np.linspace(0.2, 2.8, 400).reshape(20, 20)
    hue = 255 * 6 * depth / live.RECORD3D_WIFI_RANGE_M
    channel = lambda shift: np.clip(255 * 2 - np.abs((hue + shift) % (255 * 6) - 255 * 3), 0, 255)
    coloured = np.stack([255 - channel(0), channel(255), channel(-255)], -1).round().astype(np.uint8)
    assert np.allclose(live.hue_to_depth(coloured), depth, atol=0.01)


def test_frame_save_and_load(tmp_path, frame_and_scan):
    frame, _ = frame_and_scan
    frame.save(tmp_path / 'f.npz')
    again = scan.Frame.load(tmp_path / 'f.npz')
    assert np.array_equal(again.depth, frame.depth) and np.array_equal(again.rgb, frame.rgb) and np.allclose(again.K, frame.K)
