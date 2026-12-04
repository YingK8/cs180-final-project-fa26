"""Tests for stackgen.app (the web app). Run: python tests/test_app.py [test names]  (from tim_experiments/stack_datagen)

Starts the app on a free port (planner workers: $STACKGEN_APP_TEST_WORKERS, default 4) and talks HTTP to it:
  test_upload_rejections  bad extension, USDZ, ZIPs with '../' or an absolute path, a client path in the file name
                          (lands inside the upload folder), an oversize Content-Length, an upload without a mesh,
                          a malformed mesh (import fails, server keeps working), removing a pre-imported scan
  test_upload_import      a generated textured OBJ (OBJ + MTL + PNG) becomes scan_u_*, is listed and thumbnailed;
                          a 0.5 cm import gets the size warning and is removed again
  test_build              3-item pool, tower preset (automatic size), 15 s budget: a second start and removing a pool
                          item are refused (409) while it runs; live frames; finishes with final.png
  test_cancel             a 120 s build is cancelled after a few seconds: state 'cancelled', process group gone,
                          progress.json left 'failed' by the planner's own cancel path
  test_volume_build       3D presets and previews, --fit-target for the automatic size, and a 15 s build of a small
                          lying figure (0.8 m, 4 items): 3D metrics in status / result / progress.json, the live
                          top-down frame, top.png / turntable.gif / views.png served
  test_stdout_fallback    a second server with --no-progress-file: status from the planner's log lines only
Uses the real data root (data/stackgen); everything the test creates (items, uploads, builds, live frames) is
removed at the end. About 2-3 minutes.
"""
import http.client
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from stackgen.paths import DATA, SCANS  # noqa: E402

UPLOADS = DATA / 'uploads'
BUILDS = DATA / 'builds'
APP_DATA = DATA / 'app'
WORKERS = int(os.environ.get('STACKGEN_APP_TEST_WORKERS', '4'))
TMP = Path(tempfile.mkdtemp(prefix='stackgen_app_test_'))
TAG = os.urandom(3).hex()
S = dict(base=None, proc=None, port=None, cube=None, uploads=set(), builds=set(), items=set())


# ------------------------------------------------------------------------------------------------ helpers

def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def start_server(extra=()):
    if S['proc'] is not None and S.get('extra') == tuple(extra):
        return
    stop_server()
    S['extra'] = tuple(extra)
    S['port'] = free_port()
    S['base'] = f'http://127.0.0.1:{S["port"]}'
    log = open(TMP / 'server.log', 'ab')
    env = dict(os.environ, MUJOCO_GL=os.environ.get('MUJOCO_GL', 'egl'))
    S['proc'] = subprocess.Popen([sys.executable, '-W', 'ignore', '-m', 'stackgen.app', '--port', str(S['port']),
                                  '--workers', str(WORKERS), *extra], cwd=str(PROJECT), stdout=log,
                                 stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 40:
        try:
            st, _ = call('GET', '/api/state', timeout=2)
            if st == 200:
                return
        except OSError:
            pass
        if S['proc'].poll() is not None:
            break
        time.sleep(0.3)
    raise RuntimeError('server did not start:\n' + (TMP / 'server.log').read_text())


def stop_server():
    p = S['proc']
    if p is None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(20)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    S['proc'] = None


def call(method, path, body=None, raw=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else raw
    headers = {'Content-Type': 'application/json'} if body is not None else {}
    req = urllib.request.Request(S['base'] + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def jcall(method, path, body=None, raw=None, timeout=60):
    st, b = call(method, path, body, raw, timeout)
    try:
        return st, json.loads(b or b'{}')
    except ValueError:
        return st, {'_raw': b[:200]}


def new_session():
    st, d = jcall('POST', '/api/uploads', {})
    assert st == 200, d
    S['uploads'].add(d['upload_id'])
    return d['upload_id']


def put(uid, name, data):
    return jcall('PUT', f'/api/uploads/{uid}/files/{urllib.request.quote(name, safe="")}', raw=data)


def wait_import(uid, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st, d = jcall('GET', f'/api/uploads/{uid}')
        assert st == 200, d
        if d['state'] in ('done', 'failed'):
            return d
        time.sleep(0.5)
    raise AssertionError(f'import {uid} did not finish in {timeout} s')


def write_textured_box(d, ext=(0.06, 0.04, 0.03)):
    """OBJ + MTL + PNG of a box (metres), every side mapped to the whole (checker) texture."""
    from PIL import Image
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    img = Image.new('RGB', (32, 32), (230, 120, 30))
    for i in range(0, 32, 8):
        for j in range(0, 32, 8):
            if (i + j) // 8 % 2:
                img.paste((40, 90, 200), (i, j, i + 8, j + 8))
    img.save(d / 'cube_tex.png')
    (d / 'cube.mtl').write_text('newmtl mat\nKd 1 1 1\nmap_Kd cube_tex.png\n')
    hx, hy, hz = (e / 2 for e in ext)
    sides = [  # 4 corners each, counter-clockwise seen from outside
        [(-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz)],
        [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)],
        [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)],
        [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)],
        [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)],
        [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)],
    ]
    lines = ['mtllib cube.mtl', 'usemtl mat']
    for s in sides:
        lines += [f'v {x:.4f} {y:.4f} {z:.4f}' for x, y, z in s]
    lines += ['vt 0 0', 'vt 1 0', 'vt 1 1', 'vt 0 1']
    for k in range(6):
        a = 4 * k
        lines += [f'f {a + 1}/1 {a + 2}/2 {a + 3}/3', f'f {a + 1}/1 {a + 3}/3 {a + 4}/4']
    (d / 'cube.obj').write_text('\n'.join(lines) + '\n')
    return [d / 'cube.obj', d / 'cube.mtl', d / 'cube_tex.png']


def make_zip(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for name, data in entries:
            z.writestr(zipfile.ZipInfo(name), data)
    return buf.getvalue()


def import_cube(name, size_cm):
    uid = new_session()
    for p in write_textured_box(TMP / f'cube_{name.replace(" ", "_")}'):
        st, d = put(uid, p.name, p.read_bytes())
        assert st == 200, d
    st, d = jcall('POST', f'/api/uploads/{uid}/import', {'name': name, 'size_cm': size_cm})
    assert st == 200, d
    S['items'].add(d['item_id'])
    return wait_import(uid)


# ------------------------------------------------------------------------------------------------ tests

def test_upload_rejections():
    start_server()
    uid = new_session()
    st, d = put(uid, 'evil.exe', b'MZ')
    assert st == 400 and 'not allowed' in d['error'], (st, d)
    st, d = put(uid, 'scan.usdz', b'PK')
    assert st == 400 and 'USDZ' in d['error'], (st, d)
    st, d = put(uid, 'evil.zip', make_zip([('ok/mesh.obj', b'v 0 0 0\n'), ('../evil.obj', b'v 0 0 0\n')]))
    assert st == 400 and 'outside' in d['error'], (st, d)
    st, d = put(uid, 'abs.zip', make_zip([('/tmp/abs_evil.obj', b'v 0 0 0\n')]))
    assert st == 400 and 'absolute' in d['error'], (st, d)
    assert not (UPLOADS / 'evil.obj').exists() and not (UPLOADS / uid / 'evil').exists()
    # a client-side path in the name: only the base name is used, inside this upload's folder
    st, d = put(uid, '..\\..\\sneaky.obj', b'this is not a mesh\n')
    assert st == 200 and d['name'] == 'sneaky.obj', (st, d)
    assert (UPLOADS / uid / 'sneaky.obj').is_file() and not (UPLOADS / 'sneaky.obj').exists()
    st, _ = call('PUT', f'/api/uploads/{uid}/files/..%2F..%2Fescape.obj', raw=b'x')
    assert st in (400, 404), st
    assert not (UPLOADS / 'escape.obj').exists() and not (DATA / 'escape.obj').exists()
    # oversize: refused from the Content-Length header alone
    c = http.client.HTTPConnection('127.0.0.1', S['port'], timeout=20)
    c.putrequest('PUT', f'/api/uploads/{uid}/files/big.glb')
    c.putheader('Content-Length', str(300 * 2 ** 20))
    c.endheaders()
    r = c.getresponse()
    assert r.status == 413, r.status
    c.close()
    # the malformed "mesh" fails in the import subprocess; the server keeps answering
    st, d = jcall('POST', f'/api/uploads/{uid}/import', {'name': f'apptest bad {TAG}'})
    assert st == 200, d
    S['items'].add(d['item_id'])
    d = wait_import(uid)
    assert d['state'] == 'failed' and d['message'], d
    assert not (SCANS / f"{d['item_id']}.npz").exists()
    st, _ = jcall('GET', '/api/state')
    assert st == 200
    # no mesh at all
    uid2 = new_session()
    st, d = put(uid2, 'texture.png', b'\x89PNG\r\n\x1a\n')
    assert st == 200, d
    st, d = jcall('POST', f'/api/uploads/{uid2}/import', {})
    assert st == 400 and 'no mesh' in d['error'], (st, d)
    # unknown session, pre-imported scans
    st, _ = put('20990101_000000_deadbeef', 'a.obj', b'v 0 0 0\n')
    assert st == 404
    st, d = jcall('DELETE', '/api/items/scan_wood_block')
    assert st == 403, (st, d)
    assert (SCANS / 'scan_wood_block.npz').exists()


def test_upload_import():
    start_server()
    d = import_cube(f'apptest cube {TAG}', 6)
    assert d['state'] == 'done', d
    aid = d['item_id']
    assert aid.startswith('scan_u_apptest_cube_'), aid
    S['cube'] = aid
    ext = sorted(d['item']['extent_cm'])
    assert abs(ext[-1] - 6.0) < 0.6 and abs(ext[0] - 3.0) < 0.8, ext
    assert d['item']['textured'] and d['warning'] is None, d
    st, items = jcall('GET', '/api/items')
    assert st == 200 and any(it['id'] == aid for it in items['yours']), items['yours']
    assert {'phone', 'gso', 'ycb'} <= {k for k, v in items.items() if v}
    st, b = call('GET', f'/api/thumb/{aid}')
    assert st == 200 and b[:2] == b'\xff\xd8', st
    # a tiny one: warned, then removed (files and index row)
    d = import_cube(f'apptest tiny {TAG}', 0.5)
    assert d['state'] == 'done' and d['warning'] and 'cm long' in d['warning'], d
    tiny = d['item_id']
    st, r = jcall('DELETE', f'/api/items/{tiny}')
    assert st == 200, r
    assert not (SCANS / f'{tiny}.npz').exists() and not (SCANS / 'visual' / f'{tiny}.npz').exists()
    assert tiny not in (SCANS / 'index.csv').read_text()
    S['items'].discard(tiny)


def wait_build(timeout=420):
    t0 = time.time()
    seen = dict(live=0, progress=False, n_live=0)
    while time.time() - t0 < timeout:
        st, s = jcall('GET', '/api/build/status')
        assert st == 200, s
        if s.get('live'):
            seen['live'] = max(seen['live'], s['live']['version'])
            seen['n_live'] = max(seen['n_live'], s['live']['n_objects'])
        seen['progress'] |= s.get('source') == 'progress.json'
        if not s['running']:
            return s, seen
        time.sleep(1.0)
    raise AssertionError('build did not finish')


def pool():
    return [a for a in (S['cube'], 'scan_wood_block', 'scan_tomato_soup_can') if a]


def test_build():
    start_server()
    body = dict(ids=pool(), shape={'kind': 'preset', 'key': 'tower'}, size={'dim': 'auto'}, time_budget=15)
    st, s = jcall('POST', '/api/build', body)
    assert st == 200 and s['name'].startswith('scan_app_'), (st, s)
    name = s['name']
    S['builds'].add(name)
    st, d = jcall('POST', '/api/build', body)
    assert st == 409 and 'already running' in d['error'], (st, d)
    if S['cube']:
        st, d = jcall('DELETE', f"/api/items/{S['cube']}")
        assert st == 409, (st, d)
    s, seen = wait_build()
    assert s['state'] == 'done', s
    r = s['result']
    assert r and r['name'] == name and isinstance(r['verified'], bool), r
    assert 'final.png' in r['files'] and 'build.json' in r['files'], r['files']
    st, b = call('GET', r['files']['final.png'])
    assert st == 200 and b[:8] == b'\x89PNG\r\n\x1a\n', st
    st, b = call('GET', r['files']['build.json'] + '?download=1')
    assert st == 200 and json.loads(b)['name'] == name
    assert seen['live'] >= 1, seen                         # at least the target-only frame
    st, b = call('GET', s['live']['front'])
    assert st == 200 and b[:2] == b'\xff\xd8'
    if seen['progress'] and r['n_objects']:
        assert seen['n_live'] > 0, seen                    # the structure itself was drawn live
    app = json.loads((BUILDS / name / 'app_build.json').read_text())
    assert app['made_by'] == 'stackgen.app' and app['ids'] == pool() and app['state'] == 'done'
    st, rows = jcall('GET', '/api/builds')
    assert st == 200 and any(row['name'] == name for row in rows), rows[:3]
    print(f"  build {name}: {r['n_objects']} objects, IoU {r['iou']}, verified {r['verified']}, "
          f"live frames {seen['live']} (progress.json: {seen['progress']})")


def test_cancel():
    start_server()
    body = dict(ids=pool(), shape={'kind': 'preset', 'key': 'hiding_spot'}, size={'dim': 'auto'}, time_budget=120)
    st, s = jcall('POST', '/api/build', body)
    assert st == 200, (st, s)
    S['builds'].add(s['name'])
    pid = s['pid']
    t0 = time.time()
    while time.time() - t0 < 60:
        st, s = jcall('GET', '/api/build/status')
        if s['elapsed_s'] >= 5 and s['phase'] not in ('starting',):
            break
        time.sleep(0.5)
    assert s['running'], s
    t_cancel = time.time()
    st, s = jcall('POST', '/api/build/cancel', {})
    assert st == 200 and s['phase'] == 'cancelling', (st, s)
    while time.time() - t_cancel < 40:
        st, s = jcall('GET', '/api/build/status')
        if not s['running']:
            break
        time.sleep(0.3)
    assert s['state'] == 'cancelled', s
    dt = time.time() - t_cancel
    time.sleep(0.5)
    try:
        os.killpg(pid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive, f'planner process group {pid} still alive'
    st, d = jcall('POST', '/api/build/cancel', {})
    assert st == 409, (st, d)
    pr = BUILDS / s['name'] / 'progress.json'
    note = json.loads(pr.read_text()).get('status') if pr.exists() else 'no progress.json'
    print(f'  cancelled {s["name"]} in {dt:.1f} s (exit {s["returncode"]}); progress.json status: {note}')
    if dt > 5 or note not in ('failed', 'no progress.json'):
        print('  slow / unclean cancel; planner log tail:\n    ' + '\n    '.join(x[:160] for x in s['log_tail']))
    assert dt < 20, dt
    assert note in ('failed', 'no progress.json'), note     # the planner's own cancel path ran (contract)


POOL_3D = ['scan_wood_block', 'scan_sugar_box', 'scan_pudding_box', 'scan_cracker_box']


def test_volume_build():
    """3D presets (lying figure first, the model bug with its credit), the three-direction preview, the automatic
    size passed as --fit-target, and a short build of a small lying figure (0.8 m, 4 items, 15 s): status, live
    and result carry the 3D metrics and the top view; top.png, turntable.gif and views.png are served."""
    from stackgen import app as A
    start_server()
    st, cfg = jcall('GET', '/api/state')
    keys = [p['key'] for p in cfg['presets']]
    assert keys[0] == 'lying_figure' and cfg['presets'][0]['volume'], keys
    assert {'stick_bug_3d', 'stick_bug_model', 'hiding_spot', 'tower'} <= set(keys), keys
    model = next(p for p in cfg['presets'] if p['key'] == 'stick_bug_model')
    assert model['credit'] and 'merrittfx' in model['credit']['text'] and model['credit']['url'].startswith('https://')
    shape = {'kind': 'preset', 'key': 'lying_figure'}
    st, pv = jcall('POST', '/api/shape/preview', dict(shape=shape, size={'dim': 'auto'}, ids=POOL_3D))
    assert st == 200 and pv['volume'] and pv['fit'] == 7.0 and len(pv['dims_m']) == 3, (st, pv)
    med = A.pool_median_m(POOL_3D, A.VOLUME_SCALE_MID)
    assert abs(pv['longest_m'] - 7 * med) < 0.03, (pv['longest_m'], med)
    st, b = call('GET', pv['preview'])
    assert st == 200 and b[:8] == b'\x89PNG\r\n\x1a\n'
    st, pm = jcall('POST', '/api/shape/preview', dict(shape={'kind': 'preset', 'key': 'stick_bug_model'},
                                                     size={'dim': 'length', 'm': 1.0}, ids=POOL_3D))
    assert st == 200 and pm['volume'] and pm['credit'] and abs(pm['longest_m'] - 1.0) < 0.03, (st, pm)
    # automatic size: the planner applies its own fit rule; manual: it gets the scaled target as a file
    argv, meta = A.build_plan(shape, {'dim': 'auto'}, POOL_3D, 30, '_app_test_plan', 4, A.planner_flags())
    shutil.rmtree(BUILDS / '_app_test_plan', ignore_errors=True)
    assert argv[argv.index('--target') + 1] == 'lying_figure' and argv[argv.index('--fit-target') + 1] == '7.0', argv
    assert argv[argv.index('--scale-max') + 1] == '1.0' and meta['volume'], argv

    body = dict(ids=POOL_3D, shape=shape, size={'dim': 'length', 'm': 0.8}, time_budget=15)
    st, s = jcall('POST', '/api/build', body)
    assert st == 200 and s['volume'] and abs(s['target_size_m'][0] - 0.8) < 0.02, (st, s)
    name = s['name']
    S['builds'].add(name)
    s, seen = wait_build()
    assert s['state'] == 'done', s
    assert s['live'] and s['live']['top'], s['live']
    st, b = call('GET', s['live']['top'])
    assert st == 200 and b[:2] == b'\xff\xd8'
    r = s['result']
    assert r['volume'] and isinstance(r['iou_3d'], float) and isinstance(r['iou_mean_views'], float), r
    assert isinstance(r['iou_top'], float) and r['iou_views'] and len(r['iou_views']) == 8, r
    assert abs(r['target_dims_m'][0] - 0.8) < 0.03, r['target_dims_m']
    for f, magic in (('top.png', b'\x89PNG'), ('views.png', b'\x89PNG'), ('turntable.gif', b'GIF8'),
                     ('target.png', b'\x89PNG'), ('final.png', b'\x89PNG')):
        assert f in r['files'], (f, r['files'])
        st, b = call('GET', r['files'][f] + '?download=1')
        assert st == 200 and b[:4] == magic, (f, st)
    pr = json.loads((BUILDS / name / 'progress.json').read_text())
    assert pr['status'] == 'done' and pr.get('iou_3d') is not None and pr.get('iou_mean_views') is not None, pr
    assert s['iou_3d'] is not None and s['iou_mean_views'] is not None, s
    st, rows = jcall('GET', '/api/builds')
    row = next(x for x in rows if x['name'] == name)
    assert row['volume'] and row['iou_3d'] is not None, row
    print(f"  3D build {name}: {r['n_objects']} objects, 3D match {r['iou_3d']:.3f}, 9 directions "
          f"{r['iou_mean_views']:.3f}, front {r['iou']:.3f}, top {r['iou_top']:.3f}, verified {r['verified']}, "
          f"live frames {seen['live']} (structure drawn: {seen['n_live']} objects)")


def test_gravity_toggle():
    """The page's gravity choice: default on (the command line is unchanged), off adds --gravity off --strategy
    arrange; a short gravity-off build reports gravity 'off' in status, result, gallery and progress.json, has no
    tilt number and is checked; a bad value is refused; the page has the labelled radio buttons."""
    from stackgen import app as A
    start_server()
    st, b = call('GET', '/')
    page = b.decode()
    assert st == 200 and 'name="gravity" value="on" checked' in page and 'name="gravity" value="off"' in page
    assert 'really stacked, checked in physics' in page and 'arranged in the air, nothing has to stand' in page
    st, b = call('GET', '/static/app.js')
    assert st == 200 and b'gravity: gravityValue()' in b and b"'arranged'" in b and b"'stacked'" in b
    shape = {'kind': 'preset', 'key': 'tower'}
    flags = A.planner_flags()
    argv_on, meta_on = A.build_plan(shape, {'dim': 'auto'}, pool(), 30, '_app_test_plan_on', 4, flags)
    assert '--gravity' not in argv_on and argv_on[argv_on.index('--strategy') + 1] == 'masonry', argv_on
    assert meta_on['gravity'] == 'on'
    argv_off, meta_off = A.build_plan(shape, {'dim': 'auto'}, pool(), 30, '_app_test_plan_off', 4, flags,
                                      gravity='off')
    assert argv_off[argv_off.index('--gravity') + 1] == 'off' and argv_off[argv_off.index('--strategy') + 1] == 'arrange'
    assert meta_off['gravity'] == 'off' and meta_off['settings']['gravity'] == 'off'
    # the rest of the command line is the same (the seed is drawn per build; the names differ here)

    def flags_of(a):
        out, k = {}, None
        for x in a[4:]:
            if x.startswith('--'):
                k = x
                out[k] = []
            elif k is not None:
                out[k].append(x)
        return {f: v for f, v in out.items() if f not in ('--gravity', '--strategy', '--seed', '--name')}
    assert flags_of(argv_off) == flags_of(argv_on), (argv_off, argv_on)
    v3, m3 = A.build_plan({'kind': 'preset', 'key': 'lying_figure'}, {'dim': 'auto'}, POOL_3D, 30,
                          '_app_test_plan_3d', 4, flags, gravity='off')
    assert v3[v3.index('--gravity') + 1] == 'off' and v3[v3.index('--fit-target') + 1] == '7.0' and m3['volume']
    for n in ('_app_test_plan_on', '_app_test_plan_off', '_app_test_plan_3d'):
        shutil.rmtree(BUILDS / n, ignore_errors=True)
    st, d = jcall('POST', '/api/build', dict(ids=pool(), shape=shape, size={'dim': 'auto'}, time_budget=15,
                                             gravity='sideways'))
    assert st == 400 and 'gravity' in d['error'], (st, d)

    body = dict(ids=POOL_3D, shape={'kind': 'preset', 'key': 'stick_bug_3d'}, size={'dim': 'length', 'm': 0.8},
                time_budget=15, gravity='off')
    st, s = jcall('POST', '/api/build', body)
    assert st == 200 and s['gravity'] == 'off', (st, s)
    name = s['name']
    S['builds'].add(name)
    s, seen = wait_build()
    assert s['state'] == 'done' and s['gravity'] == 'off', s
    assert s['min_tilt_deg'] is None, s
    r = s['result']
    assert r['gravity'] == 'off' and r['verified'] is True and r['min_tilt_deg'] is None, r
    assert r['max_penetration_m'] is not None and r['max_penetration_m'] <= 0.002, r
    assert 'tilt.png' not in r['files'] and 'build.gif' in r['files'] and 'turntable.gif' in r['files'], r['files']
    pr = json.loads((BUILDS / name / 'progress.json').read_text())
    assert pr['gravity'] == 'off' and pr['min_tilt_deg'] is None and pr['verified'] is True, pr
    app = json.loads((BUILDS / name / 'app_build.json').read_text())
    assert app['gravity'] == 'off' and '--gravity' in app['command'], app
    st, rows = jcall('GET', '/api/builds')
    row = next(x for x in rows if x['name'] == name)
    assert row['gravity'] == 'off' and row['min_tilt_deg'] is None, row
    assert all(x['gravity'] in ('on', 'off') for x in rows), rows[:3]
    print(f"  gravity off build {name}: {r['n_objects']} objects, 3D match {r['iou_3d']:.3f}, 9 directions "
          f"{r['iou_mean_views']:.3f}, max penetration {r['max_penetration_m'] * 1000:.2f} mm, "
          f"live frames {seen['live']} (structure drawn: {seen['n_live']} objects)")


def test_stdout_fallback():
    """Without progress.json (--no-progress-file) the status comes from the planner's log lines and the live view
    shows only the target outline; the build still finishes with its images."""
    start_server(extra=('--no-progress-file',))
    body = dict(ids=pool(), shape={'kind': 'preset', 'key': 'tower'}, size={'dim': 'auto'}, time_budget=15)
    st, s = jcall('POST', '/api/build', body)
    assert st == 200, (st, s)
    S['builds'].add(s['name'])
    phases, counts = set(), []
    t0 = time.time()
    while time.time() - t0 < 300:
        st, s = jcall('GET', '/api/build/status')
        assert s['source'] == 'stdout', s['source']
        phases.add(s['phase'])
        if s.get('n_objects') is not None:
            counts.append(s['n_objects'])
        if not s['running']:
            break
        time.sleep(0.5)
    assert s['state'] == 'done' and s['result'] and 'final.png' in s['result']['files'], s
    assert s['live'] and s['live']['n_objects'] == 0, s['live']           # target-only frame
    assert counts and max(counts) > 0, counts
    assert 'searching' in phases, phases
    print(f'  {s["name"]}: phases {sorted(phases)}, objects from the log up to {max(counts)}, '
          f'final {s["result"]["n_objects"]}')


# ------------------------------------------------------------------------------------------------ main

def cleanup():
    for aid in list(S['items']):
        if (SCANS / f'{aid}.npz').exists() and S['proc'] is not None:
            jcall('DELETE', f'/api/items/{aid}')
    for uid in S['uploads']:
        if len(uid) > 10 and '/' not in uid:
            shutil.rmtree(UPLOADS / uid, ignore_errors=True)
    for name in S['builds']:
        if name.startswith('scan_app_'):
            shutil.rmtree(BUILDS / name, ignore_errors=True)
            shutil.rmtree(APP_DATA / 'live' / name, ignore_errors=True)
            (APP_DATA / 'gallery' / f'{name}.jpg').unlink(missing_ok=True)


if __name__ == '__main__':
    only = set(sys.argv[1:])
    tests = [test_upload_rejections, test_upload_import, test_build, test_cancel, test_volume_build,
             test_gravity_toggle, test_stdout_fallback]
    failed = 0
    try:
        for t in tests:
            if only and t.__name__ not in only:
                continue
            t0 = time.time()
            try:
                t()
                print(f'PASS {t.__name__} ({time.time() - t0:.1f}s)', flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                import traceback
                traceback.print_exc()
                print(f'FAIL {t.__name__}: {e!r}', flush=True)
    finally:
        try:
            cleanup()
        finally:
            stop_server()
            if failed:
                print(f'server log: {TMP / "server.log"}')
            else:
                shutil.rmtree(TMP, ignore_errors=True)
    print('all passed' if not failed else f'{failed} failed')
    sys.exit(1 if failed else 0)
