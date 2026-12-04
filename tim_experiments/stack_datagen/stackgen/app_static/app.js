'use strict';
// Stack your stuff: front end (no framework). Text from the server is always inserted as text, never as HTML.

const $ = (s, el = document) => el.querySelector(s);
function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'class') el.className = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) el.append(c instanceof Node ? c : String(c));
  return el;
}
async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  let d = {};
  try { d = await r.json(); } catch (e) { /* not json */ }
  if (!r.ok) throw new Error(d.error || `${r.status} ${r.statusText}`);
  return d;
}
const post = (url, body) => api(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
const pct = (x) => (x === null || x === undefined) ? '–' : `${Math.round(x * 100)}%`;
const num = (x, d = 1) => (x === null || x === undefined) ? '–' : Number(x).toFixed(d);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function setStatus(el, text, kind = '', spin = false) {
  el.className = 'status ' + kind;
  el.replaceChildren(...(spin ? [h('span', { class: 'spin' })] : []), text || '');
}

const S = {
  cfg: null,
  items: { yours: [], phone: [], gso: [], ycb: [], other: [] },
  pool: new Set(JSON.parse(localStorage.getItem('pool') || '[]')),
  shape: JSON.parse(localStorage.getItem('shape') || 'null') || { kind: 'preset', key: 'lying_figure' },
  tab: localStorage.getItem('tab') || 'phone',
  presetImg: {},
  preview: null,
  buildPoll: null,
  liveVersion: 0,
  shownResult: null,
};
function savePool() { localStorage.setItem('pool', JSON.stringify([...S.pool])); }
function itemById(id) {
  for (const k of Object.keys(S.items)) for (const it of S.items[k]) if (it.id === id) return it;
  return null;
}

// ---------------------------------------------------------------------------------------------- items
function tile(it) {
  const sel = S.pool.has(it.id);
  const cap = h('div', { class: 'cap' },
    h('b', { title: it.name }, it.name),
    h('span', { class: 'dim' }, it.longest_cm ? `${num(it.longest_cm, it.longest_cm < 10 ? 1 : 0)} cm` : ''),
    it.warning ? h('div', { class: 'warn' }, '⚠ ' + it.warning) : null);
  const el = h('div', { class: 'tile' + (sel ? ' sel' : ''), title: it.extent_cm ? `${it.extent_cm.join(' × ')} cm` : it.id },
    h('img', { src: it.thumb, loading: 'lazy', alt: it.name }), cap);
  el.addEventListener('click', (e) => {
    if (e.target.closest('button')) return;
    if (S.pool.has(it.id)) S.pool.delete(it.id); else S.pool.add(it.id);
    savePool(); el.classList.toggle('sel', S.pool.has(it.id)); renderPool(); schedulePreview();
  });
  if (it.removable) {
    el.append(h('button', { class: 'x small', title: 'remove this item', onclick: () => removeItem(it) }, '✕'));
    cap.append(h('button', { class: 'small fix', title: 'set the real size (re-imports it)', onclick: () => resizeItem(it) }, 'set size'));
  }
  return el;
}
function renderItems() {
  const yours = $('#yours');
  yours.replaceChildren(...S.items.yours.map(tile));
  if (!S.items.yours.length) yours.append(h('p', { class: 'hint' }, 'No items of yours yet. Upload a scan above, or use the sample items below.'));
  const sets = ['phone', 'gso', 'ycb', 'other'].filter((k) => (S.items[k] || []).length);
  if (!sets.includes(S.tab)) S.tab = sets[0];
  $('#sample-tabs').replaceChildren(...sets.map((k) => h('button', {
    type: 'button', class: k === S.tab ? 'on' : '',
    onclick: () => { S.tab = k; localStorage.setItem('tab', k); renderItems(); },
  }, `${S.cfg.set_labels[k] || k} (${S.items[k].length})`)));
  $('#sample-grid').replaceChildren(...(S.items[S.tab] || []).map(tile));
  // drop pool entries that no longer exist
  for (const id of [...S.pool]) if (!itemById(id)) S.pool.delete(id);
  savePool(); renderPool();
}
function renderPool() {
  const bar = $('#pool-bar');
  const ids = [...S.pool];
  bar.replaceChildren(h('b', {}, ids.length ? `Pool: ${ids.length} item${ids.length > 1 ? 's' : ''}` : 'Pool: empty — tap items to add them'));
  for (const id of ids) {
    const it = itemById(id);
    bar.append(h('span', { class: 'chip', title: 'remove from pool', onclick: () => { S.pool.delete(id); savePool(); renderItems(); schedulePreview(); } }, it ? it.name : id));
  }
  if (ids.length) bar.append(h('button', { class: 'small', onclick: () => { S.pool.clear(); savePool(); renderItems(); schedulePreview(); } }, 'clear'));
  updateBuildButton();
}
async function loadItems() {
  S.items = await api('/api/items');
  renderItems();
}
async function removeItem(it) {
  if (!confirm(`Remove "${it.name}"? Its imported files are deleted.`)) return;
  try { await api(`/api/items/${encodeURIComponent(it.id)}`, { method: 'DELETE' }); S.pool.delete(it.id); await loadItems(); schedulePreview(); }
  catch (e) { alert(e.message); }
}
async function resizeItem(it) {
  const v = prompt(`Real length of the longest side of "${it.name}" in cm (now ${num(it.longest_cm)} cm):`);
  if (!v) return;
  const size = parseFloat(v);
  if (!(size > 0)) { alert('Give a number of cm.'); return; }
  try {
    const job = await post(`/api/items/${encodeURIComponent(it.id)}/resize`, { size_cm: size });
    await followImport(job.upload_id);
  } catch (e) { alert(e.message); }
}

// ---------------------------------------------------------------------------------------------- upload
function putFile(url, file, onProgress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open('PUT', url);
    x.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    x.onload = () => {
      let d = {};
      try { d = JSON.parse(x.responseText); } catch (e) { /* ignore */ }
      if (x.status < 300) resolve(d); else reject(new Error(d.error || `upload failed (${x.status})`));
    };
    x.onerror = () => reject(new Error('network error while uploading'));
    x.send(file);
  });
}
$('#up-files').addEventListener('change', () => {
  const fs = [...$('#up-files').files];
  $('#up-files-list').textContent = fs.length ? 'Selected: ' + fs.map((f) => `${f.name} (${(f.size / 1048576).toFixed(1)} MB)`).join(', ') : '';
});
$('#upload-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const st = $('#up-status');
  const files = [...$('#up-files').files];
  if (!files.length) { setStatus(st, 'Choose the scan file(s) first.', 'err'); return; }
  const lim = S.cfg.limits.file_mb * 1048576;
  for (const f of files) {
    const ext = (f.name.match(/\.[^.]+$/) || [''])[0].toLowerCase();
    if (['.usdz', '.usd'].includes(ext)) { setStatus(st, `${f.name}: USDZ cannot be read here. Export GLB (or OBJ) from the scanning app.`, 'err'); return; }
    if (!S.cfg.upload_exts.includes(ext)) { setStatus(st, `${f.name}: file type ${ext || '(none)'} is not accepted.`, 'err'); return; }
    if (f.size > lim) { setStatus(st, `${f.name} is larger than ${S.cfg.limits.file_mb} MB.`, 'err'); return; }
  }
  const sizeRaw = $('#up-size').value.trim();
  const size = sizeRaw ? parseFloat(sizeRaw) : null;
  if (sizeRaw && !(size > 0)) { setStatus(st, 'The size must be a number of cm.', 'err'); return; }
  $('#up-go').disabled = true;
  try {
    const { upload_id } = await post('/api/uploads', {});
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      await putFile(`/api/uploads/${upload_id}/files/${encodeURIComponent(f.name)}`, f,
        (p) => setStatus(st, `Uploading ${f.name} (${i + 1}/${files.length}): ${Math.round(p * 100)}%`, '', true));
    }
    await post(`/api/uploads/${upload_id}/import`, { name: $('#up-name').value.trim(), size_cm: size });
    const job = await followImport(upload_id);
    if (job && job.state === 'done') { $('#upload-form').reset(); $('#up-files-list').textContent = ''; }
  } catch (err) {
    setStatus(st, err.message, 'err');
  } finally {
    $('#up-go').disabled = false;
  }
});
async function followImport(uid) {
  const st = $('#up-status');
  for (;;) {
    const job = await api(`/api/uploads/${uid}`);
    if (job.state === 'done') {
      S.pool.add(job.item_id); savePool();
      await loadItems(); schedulePreview();
      const sz = job.item && job.item.extent_cm ? ` (${job.item.extent_cm.join(' × ')} cm)` : '';
      setStatus(st, `Imported "${job.name}"${sz} and added it to the pool.` + (job.warning ? ` Warning: ${job.warning}` : ''), job.warning ? 'warn' : 'ok');
      return job;
    }
    if (job.state === 'failed') { setStatus(st, `Import failed: ${job.message}`, 'err'); return job; }
    setStatus(st, `${job.message} (${num(job.elapsed_s, 0)} s; large scans take a minute)`, '', true);
    await sleep(1000);
  }
}

// ---------------------------------------------------------------------------------------------- shape
const DEFAULT_SHAPE = { kind: 'preset', key: 'lying_figure' };
function shapeKey(s) { return s.kind === 'preset' ? 'preset:' + s.key : s.kind === 'image' ? 'image:' + s.id : `prompt:${s.job}:${s.idx}`; }
function presetOf(s) { return s && s.kind === 'preset' ? (S.cfg.presets.find((p) => p.key === s.key) || null) : null; }
function isVolumeShape(s) { const p = presetOf(s); return !!(p && p.volume); }
function setShape(s) {
  S.shape = s; localStorage.setItem('shape', JSON.stringify(s));
  syncSizeOptions(isVolumeShape(s));
  renderPresets(); renderCandidates(); schedulePreview(true);
}
function creditLink(c) { return c.url ? h('a', { href: c.url, target: '_blank', rel: 'noopener' }, c.text) : c.text; }
function creditLine(c) { return c ? h('p', { class: 'credit' }, creditLink(c)) : null; }
function renderPresets() {
  const box = $('#presets');
  const cur = shapeKey(S.shape);
  box.replaceChildren(...S.cfg.presets.map((p) => h('div', {
    class: 'tile preset' + (cur === 'preset:' + p.key ? ' sel' : ''), onclick: (e) => { if (!e.target.closest('a')) setShape({ kind: 'preset', key: p.key }); },
  }, h('img', { src: S.presetImg[p.key] || '', alt: p.label }),
  h('div', { class: 'cap' }, h('b', {}, p.label),
    p.volume ? h('span', { class: 'dim' }, h('span', { class: 'badge d3' }, '3D'), ' seen from above') : h('span', { class: 'dim' }, '2D outline'),
    p.credit ? h('div', { class: 'credit' }, 'model: ', h('a', { href: p.credit.url, target: '_blank', rel: 'noopener' }, `${p.credit.author}, ${p.credit.license}`)) : null))));
  if (S.shape.kind === 'image') box.append(h('div', { class: 'tile preset sel' }, h('img', { src: S.preview ? S.preview.preview : '' }), h('div', { class: 'cap' }, h('b', {}, 'Your silhouette'))));
}
async function loadPresetImages() {
  for (const p of S.cfg.presets) {
    try {
      const r = await post('/api/shape/preview', { shape: { kind: 'preset', key: p.key }, size: { dim: 'auto' }, ids: [...S.pool], tile: !!p.volume });
      S.presetImg[p.key] = r.preview;
    } catch (e) { /* skip */ }
  }
  renderPresets();
}
// size control: 2D shapes by width or height, 3D shapes by their longest side (length or width, seen from above)
function syncSizeOptions(volume) {
  const sel = $('#size-dim');
  const want = volume ? [['auto', 'automatic'], ['length', 'longest side']] : [['auto', 'automatic'], ['width', 'width'], ['height', 'height']];
  if ([...sel.options].map((o) => o.value).join() === want.map((w) => w[0]).join()) return;
  const was = sel.value;
  sel.replaceChildren(...want.map(([v, t]) => h('option', { value: v }, t)));
  sel.value = was === 'auto' ? 'auto' : (volume ? 'length' : 'width');
}
let previewTimer = null;
function schedulePreview(now = false) {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(updatePreview, now ? 0 : 350);
}
function sizeReq() {
  const dim = $('#size-dim').value;
  const m = parseFloat($('#size-m').value);
  return dim === 'auto' || !(m > 0) ? { dim: 'auto' } : { dim, m };
}
async function updatePreview() {
  const cap = $('#target-cap');
  try {
    const r = await post('/api/shape/preview', { shape: S.shape, size: sizeReq(), ids: [...S.pool] });
    S.preview = r;
    syncSizeOptions(!!r.volume);
    $('#target-img').src = r.preview;
    const dim = $('#size-dim').value;
    if (dim === 'auto') $('#size-m').value = (r.volume ? r.longest_m : r.width_m).toFixed(2);
    $('#size-m').disabled = dim === 'auto';
    if (r.volume) {
      const [x, y, z] = r.dims_m;
      cap.textContent = `${r.label}: ${x.toFixed(2)} m long × ${y.toFixed(2)} m wide × ${z.toFixed(2)} m tall, `
        + `${num(r.volume_l, 0)} litres. A 3D shape: the stack is scored from the front, the sides and above.`
        + (r.keep_out ? ' Pink: space that must stay empty.' : '');
    } else {
      cap.textContent = `${r.label}: ${r.width_m.toFixed(2)} m wide × ${r.height_m.toFixed(2)} m tall`
        + (r.keep_out ? '; pink: openings that must stay empty' : '');
    }
    const cr = $('#target-credit');
    cr.hidden = !r.credit;
    cr.replaceChildren(...(r.credit ? [creditLink(r.credit)] : []));
    $('#size-info').textContent = r.size_note || 'pick items to size the shape to them';
    if (S.shape.kind === 'image') renderPresets();
  } catch (e) {
    cap.textContent = e.message;
    if (/gone/.test(e.message)) setShape(DEFAULT_SHAPE);
  }
}
$('#size-dim').addEventListener('change', () => schedulePreview(true));
$('#size-m').addEventListener('input', () => schedulePreview());
$('#shape-file').addEventListener('change', async () => {
  const f = $('#shape-file').files[0];
  const st = $('#shape-up-status');
  if (!f) return;
  if (f.size > 25 * 1048576) { setStatus(st, 'That image is larger than 25 MB.', 'err'); return; }
  try {
    setStatus(st, 'Uploading…', '', true);
    const r = await putFile(`/api/shape/upload/${encodeURIComponent(f.name)}`, f, () => {});
    setStatus(st, 'Using your silhouette.', 'ok');
    setShape(r.shape);
  } catch (e) { setStatus(st, e.message, 'err'); }
  $('#shape-file').value = '';
});

// text prompt -> silhouettes
S.promptJob = null;
$('#prompt-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = $('#prompt-text').value.trim();
  const st = $('#prompt-status');
  if (!text) { setStatus(st, 'Type what the shape should be.', 'err'); return; }
  $('#prompt-go').disabled = true;
  try {
    let job = await post('/api/prompt', { text });
    const t0 = Date.now();
    while (job.state !== 'done' && job.state !== 'failed') {
      setStatus(st, `${job.message || 'working'} (${Math.round((Date.now() - t0) / 1000)} s)`, '', true);
      await sleep(1200);
      job = await api(`/api/prompt/${job.job}`);
    }
    if (job.state === 'failed') { setStatus(st, job.message, 'err'); return; }
    S.promptJob = job;
    setStatus(st, `Drew "${job.subject}". Pick the silhouette to build:`, 'ok');
    renderCandidates();
  } catch (err) { setStatus(st, err.message, 'err'); } finally { $('#prompt-go').disabled = false; }
});
function renderCandidates() {
  const box = $('#candidates');
  const job = S.promptJob;
  if (!job) { box.replaceChildren(); return; }
  const cur = shapeKey(S.shape);
  box.replaceChildren(...job.candidates.map((c) => h('div', {
    class: 'tile cand' + (cur === `prompt:${job.job}:${c.idx}` ? ' sel' : ''), title: `score ${c.score}`,
    onclick: () => setShape({ kind: 'prompt', job: job.job, idx: c.idx }),
  }, h('img', { src: c.mask, alt: 'silhouette' }), h('img', { class: 'raw', src: c.image, alt: 'drawing', loading: 'lazy' }),
  h('div', { class: 'cap' }, h('span', { class: 'dim' }, (c.best ? 'best · ' : '') + `score ${c.score}`)))));
}

// ---------------------------------------------------------------------------------------------- build
const budget = $('#budget');
// gravity: 'on' (stacked, checked in physics) or 'off' (arranged in the air); default on, remembered
const CHECKED = {
  on: 'Checked: rebuilt from the saved poses in MuJoCo and settled for 5 s with gravity; nothing may move.',
  off: 'Checked: no two items overlap by more than 2 mm, nothing goes below the floor, and nothing moves in 1 s of simulation without gravity.',
};
function gravityValue() { const r = document.querySelector('input[name=gravity]:checked'); return r ? r.value : 'on'; }
function gravityBadge(g) { return g === 'off' ? h('span', { class: 'badge arranged', title: 'gravity off' }, 'arranged') : h('span', { class: 'badge stacked', title: 'gravity on' }, 'stacked'); }
function syncGravityHint() { $('#gravity-hint').textContent = CHECKED[gravityValue()]; }
for (const r of document.querySelectorAll('input[name=gravity]')) {
  r.checked = r.value === (localStorage.getItem('gravity') === 'off' ? 'off' : 'on');
  r.addEventListener('change', () => { localStorage.setItem('gravity', gravityValue()); syncGravityHint(); });
}
syncGravityHint();
budget.addEventListener('input', () => { $('#budget-v').textContent = `${budget.value} s`; localStorage.setItem('budget', budget.value); });
function updateBuildButton(running) {
  if (running !== undefined) S.running = running;
  $('#build-go').disabled = !!S.running || S.pool.size === 0;
  $('#build-cancel').disabled = !S.running;
}
$('#build-go').addEventListener('click', async () => {
  const msg = $('#build-msg');
  if (!S.pool.size) { setStatus(msg, 'Pick at least one item first.', 'err'); return; }
  try {
    setStatus(msg, 'Starting…', '', true);
    const st = await post('/api/build', { ids: [...S.pool], shape: S.shape, size: sizeReq(), time_budget: parseInt(budget.value, 10), gravity: gravityValue() });
    $('#result').replaceChildren();
    S.liveVersion = 0;
    for (const id of ['#live-front', '#live-persp', '#live-top']) $(id).removeAttribute('src');
    showStatus(st);
    pollBuild();
  } catch (e) { setStatus(msg, e.message, 'err'); }
});
$('#build-cancel').addEventListener('click', async () => {
  try { showStatus(await post('/api/build/cancel', {})); } catch (e) { setStatus($('#build-msg'), e.message, 'err'); }
});
function swapImg(img, url) {
  const pre = new Image();
  pre.onload = () => { img.src = url; };
  pre.src = url;
}
const PHASE = { starting: 'Starting', preparing: 'Preparing views', searching: 'Searching', verifying: 'Verifying (settling the structure for 5 s)', rendering: 'Rendering images', done: 'Done', failed: 'Failed', cancelling: 'Cancelling', cancelled: 'Cancelled' };
const PHASE_OFF = { verifying: 'Checking (no overlaps, nothing moves without gravity)' };
function showStatus(st) {
  if (!st || st.state === 'idle') { updateBuildButton(false); return; }
  updateBuildButton(st.running);
  $('#progress-box').hidden = false;
  const prog = $('#build-prog');
  prog.max = st.time_budget; prog.value = Math.min(st.search_elapsed_s ?? st.elapsed_s, st.time_budget);
  const off = st.gravity === 'off';
  const parts = [`${(off && PHASE_OFF[st.phase]) || PHASE[st.phase] || st.phase}`, `${num(st.elapsed_s, 0)} s (search budget ${st.time_budget} s)`,
    off ? 'gravity off: arranged' : 'gravity on: stacked'];
  const has = (x) => x !== null && x !== undefined;
  if (has(st.n_objects)) parts.push(`${st.n_objects} objects placed`);
  if (st.volume) {
    if (has(st.iou_3d)) parts.push(`3D match ${pct(st.iou_3d)}`);
    if (has(st.iou_mean_views)) parts.push(`match averaged over 9 directions ${pct(st.iou_mean_views)}`);
    if (has(st.iou)) parts.push(`front view ${pct(st.iou)}`);
  } else {
    if (has(st.iou)) parts.push(`outline match ${pct(st.iou)}`);
    if (has(st.coverage)) parts.push(`coverage ${pct(st.coverage)}`);
  }
  if (has(st.min_tilt_deg) && !off) parts.push(`min tilt ${num(st.min_tilt_deg)}°`);
  $('#build-line').replaceChildren(...(st.running ? [h('span', { class: 'spin' })] : []), parts.join(' · '));
  const msg = $('#build-msg');
  const what = `${st.name}: ${st.shape}, ${st.target_size_m.map((v) => num(v, 2)).join(' × ')} m, ${st.pool.length} item${st.pool.length > 1 ? 's' : ''}`;
  if (st.running) setStatus(msg, what + (st.source === 'stdout' ? ' (no progress.json from the planner: live 3D view unavailable, numbers from its log)' : ''));
  else if (st.state === 'cancelled') setStatus(msg, `${what}: cancelled.`, 'warn');
  else if (st.state === 'failed') setStatus(msg, `${what}: the planner stopped with an error (see the log below).`, 'err');
  else setStatus(msg, `${what}: finished.`, 'ok');
  $('#live-top-fig').hidden = !st.volume;
  $('#live').classList.toggle('three', !!st.volume);
  if (st.live && st.live.version !== S.liveVersion) {
    S.liveVersion = st.live.version;
    swapImg($('#live-front'), st.live.front); swapImg($('#live-persp'), st.live.persp);
    if (st.live.top) swapImg($('#live-top'), st.live.top);
  }
  $('#build-log').textContent = (st.log_tail || []).join('\n');
  if (!st.running && st.result && S.shownResult !== st.name) { showResult(st.result); loadGallery(); }
  if (!st.running && !st.result && st.state === 'done') setStatus(msg, `${what}: finished without a result.`, 'warn');
}
async function pollBuild() {
  if (S.buildPoll) return;
  S.buildPoll = true;
  try {
    for (;;) {
      let st;
      try { st = await api('/api/build/status'); } catch (e) { await sleep(2000); continue; }
      showStatus(st);
      if (!st.running) break;
      await sleep(1000);
    }
  } finally { S.buildPoll = null; }
}
function metric(v, label) { return h('div', { class: 'metric' }, h('b', {}, v), h('span', {}, label)); }
function showResult(r) {
  S.shownResult = r.name;
  const box = $('#result');
  const f = r.files || {};
  const names = (r.counts ? Object.entries(r.counts) : []).sort((a, b) => b[1] - a[1])
    .map(([id, n]) => `${n}× ${(itemById(id) || {}).name || id.replace(/^scan_/, '')}`);
  const off = r.gravity === 'off';
  const common = [metric(r.n_objects ?? '–', 'objects'),
    off ? null : metric(r.min_tilt_deg != null ? `${num(r.min_tilt_deg)}°` : '–', 'min tilt margin'),
    metric(r.height_m != null ? `${num(r.height_m, 2)} m` : '–', 'height'),
    metric(r.total_mass_kg != null ? `${num(r.total_mass_kg, 1)} kg` : '–', 'total mass')];
  const metrics = r.volume
    ? [metric(pct(r.iou_3d), '3D match'), metric(pct(r.iou_mean_views), 'match averaged over 9 directions'),
      metric(pct(r.iou), 'front view'), metric(pct(r.iou_top), 'from above'), ...common]
    : [metric(pct(r.iou), 'outline match (IoU)'), metric(pct(r.coverage), 'target covered'), ...common];
  const checked = off ? 'checked' : 'verified';
  const imgs = r.volume
    ? [['final.png', `3/4 view of the ${checked} structure`], ['top.png', 'from above'], ['turntable.gif', 'all the way around'],
      ['front.png', 'front view'], ['views.png', 'silhouettes from 4 directions and from above against the target (green: matched, grey: missing, blue: outside)'],
      ['build.gif', off ? 'the items appear in the order they were placed' : 'how it was built']]
    : [['final.png', `3/4 view of the ${checked} structure`], ['front.png', 'front view (the scored projection)'],
      ['build.gif', 'how it was built'], ['silhouette.png', 'green: matched, grey: missing, blue: outside']];
  box.replaceChildren(...[
    h('h3', {}, `Result: ${r.name}`, ' ', r.verified ? h('span', { class: 'badge ok' }, checked) : h('span', { class: 'badge no' }, `not ${checked}`),
      ' ', gravityBadge(r.gravity), ' ', r.volume ? h('span', { class: 'badge d3' }, '3D') : null),
    r.note ? h('p', { class: 'hint' }, r.note) : null,
    h('div', { class: 'metrics' }, ...metrics.filter(Boolean)),
    h('p', { class: 'hint' }, (off ? 'Gravity off: arranged in the air, nothing has to stand. ' : 'Gravity on: really stacked. ') + CHECKED[off ? 'off' : 'on']),
    r.volume ? h('p', { class: 'hint' }, '3D match: the stack and the shape overlap in space (shared volume ÷ combined volume). '
      + 'The 9 directions are 8 around the shape and 1 from above, each comparing outlines.') : null,
    names.length ? h('p', { class: 'hint' }, 'Used: ' + names.join(', ')) : null,
    h('div', { class: 'res-imgs' },
      ...imgs.filter(([k]) => f[k]).map(([k, c]) => h('figure', { class: k === 'views.png' ? 'wide' : null }, h('a', { href: f[k], target: '_blank' }, h('img', { src: f[k], loading: 'lazy', alt: k })), h('figcaption', {}, c)))),
    creditLine(r.credit),
    h('p', { class: 'downloads' }, 'Download: ', ...Object.entries(f).filter(([k]) => !k.startsWith('app_') && k !== 'progress.json')
      .map(([k, u]) => h('a', { href: u + '?download=1' }, k)))].filter(Boolean));
}

// ---------------------------------------------------------------------------------------------- gallery
async function loadGallery() {
  let rows = [];
  try { rows = await api('/api/builds'); } catch (e) { return; }
  $('#gallery').replaceChildren(...rows.map((b) => h('div', {
    class: 'tile', onclick: async () => {
      try {
        showResult(await api(`/api/builds/${encodeURIComponent(b.name)}`));
        history.replaceState(null, '', `#build=${encodeURIComponent(b.name)}`);
        $('#result').scrollIntoView({ behavior: 'smooth' });
      } catch (e) { alert(e.message); }
    },
  }, b.thumb ? h('img', { src: b.thumb, loading: 'lazy', alt: b.name }) : h('img', { alt: '' }),
  h('div', { class: 'cap' }, h('b', { title: b.name }, b.shape || b.target || b.name),
    h('span', { class: 'dim' }, b.volume ? `3D ${pct(b.iou_3d)} · views ${pct(b.iou_mean_views)} · ${b.n_objects ?? '–'} obj` : `${pct(b.iou)} match · ${b.n_objects ?? '–'} obj`), ' ',
    b.verified ? h('span', { class: 'badge ok' }, '✓') : h('span', { class: 'badge no' }, '✗'), ' ',
    gravityBadge(b.gravity), ' ',
    b.volume ? h('span', { class: 'badge d3' }, '3D') : null, ' ',
    b.by_app ? h('span', { class: 'badge app' }, 'app') : null,
    h('div', { class: 'dim' }, new Date(b.mtime * 1000).toLocaleString())))));
  if (!rows.length) $('#gallery').append(h('p', { class: 'hint' }, 'No builds yet.'));
}

// ---------------------------------------------------------------------------------------------- start
$('#sample-all').addEventListener('click', () => { for (const it of S.items[S.tab] || []) S.pool.add(it.id); savePool(); renderItems(); schedulePreview(); });
$('#sample-none').addEventListener('click', () => { for (const it of S.items[S.tab] || []) S.pool.delete(it.id); savePool(); renderItems(); schedulePreview(); });
(async function init() {
  S.cfg = await api('/api/state');
  budget.min = S.cfg.time_budget.min; budget.max = S.cfg.time_budget.max;
  budget.value = localStorage.getItem('budget') || S.cfg.time_budget.default;
  $('#budget-v').textContent = `${budget.value} s`;
  $('#up-files').setAttribute('accept', S.cfg.upload_exts.join(','));
  if (S.shape.kind === 'preset' && !S.cfg.presets.some((p) => p.key === S.shape.key)) S.shape = DEFAULT_SHAPE;
  syncSizeOptions(isVolumeShape(S.shape));
  await loadItems();
  renderPresets();
  schedulePreview(true);
  loadPresetImages();
  loadGallery();
  if (S.cfg.build) { showStatus(S.cfg.build); if (S.cfg.build.running) pollBuild(); }
  const m = location.hash.match(/^#build=([A-Za-z0-9_.-]+)$/);
  if (m && !(S.cfg.build && S.cfg.build.running)) {
    try { showResult(await api(`/api/builds/${m[1]}`)); $('#result').scrollIntoView(); } catch (e) { /* gone */ }
  }
})();
