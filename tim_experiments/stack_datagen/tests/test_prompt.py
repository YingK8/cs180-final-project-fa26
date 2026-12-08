"""Tests for stackgen.prompt. Run: python tests/test_prompt.py (from tim_experiments/stack_datagen).
CPU only by default; STACKGEN_GPU_TESTS=1 also runs the LLM parser and one full text -> silhouette run."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stackgen import prompt as P  # noqa: E402


def test_keyword_parse():
    r = P.keyword_parse('a stick bug made of chairs and lamps')
    assert r['subject'] == 'stick bug' and r['objective'] == 'silhouette', r
    assert r['categories'] == ['Chair', 'Lamp'] and r['counts'] == {} and r['height_m'] is None, r
    r = P.keyword_parse('the tallest tower you can make from kitchen stuff')
    assert r['subject'] == 'tower' and r['objective'] == 'height', r
    assert r['categories'] == ['Bowl', 'Mug', 'Bottle', 'Knife', 'Microwave', 'Dishwasher', 'Refrigerator'], r
    r = P.keyword_parse('a dog made of 3 chairs and two tables, 1.5 m tall')
    assert r['subject'] == 'dog' and r['counts'] == {'Chair': 3, 'Table': 2} and r['height_m'] == 1.5, r
    r = P.keyword_parse('a person standing with arms out')        # "with" is not a material split here
    assert r['subject'] == 'person standing with arms out' and r['categories'] == ['all'], r
    r = P.keyword_parse('an arch from furniture, 6 feet tall')
    assert r['categories'] == ['Chair', 'Table', 'Bed', 'StorageFurniture'] and abs(r['height_m'] - 1.8288) < 1e-6
    assert P.keyword_parse('a giraffe made of chiars')['categories'] == ['Chair']   # typo
    assert P.keyword_parse('a chair giraffe')['categories'] == ['Chair']
    assert P.keyword_parse('the Eiffel tower')['real_person'] is None


def test_person_policy():
    r = P.keyword_parse('Barack Obama waving')
    assert r['real_person'] == 'Barack Obama' and r['image_subject'] == 'person waving', r
    r = P.keyword_parse("Saddam Hussein's hiding spot")
    assert r['real_person'] == 'Saddam Hussein' and 'hussein' not in r['image_subject'], r
    assert P.keyword_parse('The Eiffel Tower')['real_person'] is None
    assert P.keyword_parse('A Stick Bug Made Of Lamps')['real_person'] is None     # title case is not a name


def test_validate_llm_json():
    raw = 'Sure!\n```json\n{"subject": "a stick bug made of chairs", "objective": "silhouette", ' \
          '"categories": ["Chair", "lamps", "Sofa", "Spaceship"], "counts": {"chairs": "3", "rocket": 2}, ' \
          '"height_m": "2", "real_person": null, "notes": ""}\n```'
    req, fixes = P.validate_request(P._extract_json(raw), 'a stick bug made of 3 chairs, lamps and a sofa')
    assert req['subject'] == 'stick bug', req
    assert req['categories'] == ['Chair', 'Lamp'], req                      # Sofa -> Chair, Spaceship dropped
    assert req['counts'] == {'Chair': 3} and req['height_m'] == 2.0, req
    assert any('Spaceship' in f for f in fixes), fixes
    # hallucinated categories for a sentence that names no materials -> all
    req, fixes = P.validate_request({'subject': 'stone arch', 'categories': ['StorageFurniture']}, 'a stone arch')
    assert req['categories'] == ['all'], (req, fixes)
    req, _ = P.validate_request({'subject': 'x', 'objective': 'tallness', 'height_m': 5000}, 'x')
    assert req['objective'] == 'silhouette' and req['height_m'] is None
    req, _ = P.validate_request({'subject': 'Taylor Swift', 'real_person': 'Taylor Swift'}, 'Taylor Swift')
    assert req['image_subject'] == P.GENERIC_PERSON
    for bad in ('no json here', '{"subject": ', '{"objective": "height"}'):
        try:
            P.validate_request(P._extract_json(bad), 'x')
        except (ValueError, json.JSONDecodeError):
            continue
        raise AssertionError(f'accepted {bad!r}')


def _synthetic_image(ground=True, invert=False):
    """Black giraffe-ish shape (two legs, body, neck) on white, optional ground band, 256x256 RGB uint8."""
    g = np.full((256, 256), 250, np.uint8)
    g[120:150, 60:190] = 10        # body
    g[150:220, 70:80] = 10         # leg
    g[150:220, 170:180] = 10       # leg
    g[40:120, 170:182] = 10        # neck
    g[30:45, 165:200] = 10         # head
    g[125:135, 100:110] = 250      # small hole -> filled
    g[5:9, 5:9] = 10               # speck -> dropped
    if ground:
        g[220:] = 20               # full-width ground band
    if invert:
        g = 255 - g
    return np.repeat(g[..., None], 3, -1)


def test_clean_mask():
    for inv in (False, True):
        m, info = P.clean_mask(_synthetic_image(invert=inv))
        assert info['ground_removed'], info
        assert info.get('inverted', False) == inv
        assert m[-1].any() and not m[0].any(), 'lowest point on the bottom edge, margin on top'
        rep = P.buildability(m)
        assert rep['ground_contacts'] == 2, rep
        assert rep['n_components'] == 1 and rep['n_holes'] == 0, rep
        assert rep['floating_frac'] == 0 and rep['com_over_base'], rep
        assert 8 <= rep['thinnest_feature_px'] <= 13, rep        # legs are 10 px wide
    # ground pad: a thin wide ellipse-like strip under the feet
    a = _synthetic_image(ground=False)
    a[220:224, 40:220] = 10
    m, info = P.clean_mask(a)
    assert info['ground_removed'], info
    assert P.buildability(m)['ground_contacts'] == 2


def test_buildability_and_simplify():
    H, W = 200, 200
    arch = np.zeros((H, W), bool)
    arch[20:60, 20:180] = True     # lintel
    arch[60:, 20:60] = True        # pillars
    arch[60:, 140:180] = True
    rep = P.buildability(arch, height_m=2.0)
    assert rep['ground_contacts'] == 2 and rep['floating_frac'] == 0
    assert abs(rep['overhang_frac'] - (40 * 80) / arch.sum()) < 1e-3, rep    # lintel over the opening
    assert abs(rep['m_per_px'] - 0.01) < 1e-9
    stick = np.zeros((H, W), bool)
    stick[10:, 100:102] = True     # 2 px wide pole
    stick[60:64, 60:100] = True    # thin arm
    rep = P.buildability(stick)
    assert rep['thinnest_feature_px'] <= 3
    s = P.simplify(stick, min_width_px=9)
    rs = P.buildability(s)
    assert rs['thinnest_feature_px'] >= 7, rs
    assert rs['ground_contacts'] == 1 and rs['floating_frac'] == 0
    fl = np.zeros((H, W), bool)
    fl[100:, 50:150] = True
    fl[20:50, 60:140] = True       # floating
    rf = P.buildability(fl)
    assert rf['floating_frac'] > 0.15, rf
    sf = P.simplify(fl)
    assert P.buildability(sf)['floating_frac'] == 0
    assert sf.shape[0] < fl.shape[0]          # re-cropped after dropping the floating block


def test_slug_and_images():
    assert P.slugify('The Eiffel tower!') == 'the-eiffel-tower'
    assert P.slugify('???') == 'target'
    m = np.zeros((10, 20), bool)
    m[5:, 5:15] = True
    im = np.asarray(P.mask_image(m))
    assert im.shape == (10, 20) and im[9, 10] == 0 and im[0, 0] == 255


def test_gpu_end_to_end():
    if os.environ.get('STACKGEN_GPU_TESTS') != '1':
        print('  (skipped: set STACKGEN_GPU_TESTS=1)')
        return
    with tempfile.TemporaryDirectory() as d:
        res = P.run(['a mushroom made of 2 bowls and a vase'], out_root=d, seed=3, n=4)
        out, rec = res[0]
        assert (out / 'target.png').exists() and (out / 'candidates.png').exists()
        r = json.loads((out / 'request.json').read_text())
        assert r['request']['categories'] == ['Bowl', 'Vase'] and r['parser']['method'] == 'llm', r['request']
        assert r['buildability']['floating_frac'] == 0
        res2 = P.run(['a mushroom made of 2 bowls and a vase'], out_root=d, seed=3, n=4, use_llm=False)
        assert json.loads((res2[0][0] / 'request.json').read_text())['image']['chosen_seed'] == \
            r['image']['chosen_seed'], 'same seed -> same choice'


if __name__ == '__main__':
    t0 = time.time()
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            t = time.time()
            fn()
            print(f'ok {name} ({time.time() - t:.1f}s)')
    print(f'all passed in {time.time() - t0:.1f}s')
