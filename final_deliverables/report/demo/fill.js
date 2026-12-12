// Fill a table in the browser: a port of tablefill's fill.fill and fill.place (branch demo-ui-yoko), with Kevin's
// stacking model run by ONNX Runtime Web (export.py writes the three graphs and data.json).
// Differences from the Python: one 3D model (so one size) per class, a seeded JS random stream (same distribution,
// other numbers than torch's), the scene padded to SLOTS objects, and no physics settling afterwards.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs'

const CELL = 0.01                 // m; free-space map resolution (scan.CELL)
const CLEARANCE = 0.01            // m kept clear around an obstacle (scan.CLEARANCE)
const ON_SUPPORT_TOLERANCE = 0.005
const GAP = 0.005                 // m kept between neighbours
const MAX_RETRIES = 6
const MAX_SUPPORT_HEIGHT = 0.15
const REPEAT_PENALTY = 0.7
const STRENGTH = 2.0              // theme scores enter as STRENGTH * log(score)
const OFF_THEME_SCORE = 0.02
const MESATASK = 3                // the dataset the model is told the table comes from
const TABLE = -1
const TOP = 8                     // types shown in a step's odds

let loaded = null
export function load(base, version = '') {      // the three graphs and data.json, once; version: ?v=, so a cached data.json never outlives its meshes
  return loaded ||= (async () => {
    ort.env.wasm.numThreads = 1   // threads need cross-origin isolation, which GitHub Pages does not give
    const [data, encode, support, velocity] = await Promise.all([
      fetch(base + 'data.json' + version).then(r => r.json()),
      ...['encode', 'support', 'velocity'].map(n => ort.InferenceSession.create(base + n + '.onnx', { executionProviders: ['wasm'] }))])
    return { data, encode, support, velocity }
  })()
}

// ---- random numbers: one seeded stream ----
function randomStream(seed) {
  let a = seed >>> 0
  const next = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
  const normal = () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next())
  return { next, normal }
}
const softmax = logits => { const top = Math.max(...logits), e = logits.map(l => Math.exp(l - top)), total = e.reduce((a, b) => a + b, 0); return e.map(v => v / total) }
function sample(logits, random) {  // index drawn from softmax(logits); -Infinity entries are never drawn
  const top = Math.max(...logits), weights = logits.map(l => Math.exp(l - top)), total = weights.reduce((a, b) => a + b, 0)
  let r = random.next() * total
  for (let i = 0; i < weights.length; i++) { r -= weights[i]; if (r < 0 && weights[i] > 0) return i }
  return weights.findLastIndex(w => w > 0)
}

// ---- the table: outline and free-space map (scan.Grid, scan.inside_polygon) ----
export function insidePolygon(x, y, polygon) {
  let inside = false
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const [x1, y1] = polygon[i], [x2, y2] = polygon[j]
    if ((y1 > y) !== (y2 > y) && x < x1 + (y - y1) * (x2 - x1) / (y2 - y1)) inside = !inside
  }
  return inside
}
function nearOutline(x, y, polygon, gap) {       // inside the polygon, or within gap of its edge
  if (insidePolygon(x, y, polygon)) return true
  return polygon.some(([ax, ay], i) => {
    const [bx, by] = polygon[(i + 1) % polygon.length], dx = bx - ax, dy = by - ay
    const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1)))
    return Math.hypot(x - ax - t * dx, y - ay - t * dy) < gap
  })
}
export function makeTable(polygon, obstacles) {   // polygon: [[x, y]] m; obstacles: [{ polygon: [[x, y]] }] m
  const xs = polygon.map(p => p[0]), ys = polygon.map(p => p[1])
  const x0 = Math.min(...xs), y0 = Math.min(...ys)
  const nx = Math.ceil((Math.max(...xs) - x0) / CELL) + 1, ny = Math.ceil((Math.max(...ys) - y0) / CELL) + 1
  const free = new Uint8Array(nx * ny)
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const x = x0 + (i + 0.5) * CELL, y = y0 + (j + 0.5) * CELL
    free[i * ny + j] = insidePolygon(x, y, polygon) && !obstacles.some(o => nearOutline(x, y, o.polygon, CLEARANCE))
  }
  return { polygon, x0, y0, nx, ny, free }
}
function outlinePoints(polygon, count) {           // model.outline_points: count points evenly along the perimeter
  const lengths = polygon.map((p, i) => Math.hypot(...[0, 1].map(k => polygon[(i + 1) % polygon.length][k] - p[k])))
  const total = lengths.reduce((a, b) => a + b, 0), out = []
  let edge = 0, start = 0
  for (let k = 0; k < count; k++) {
    const d = k * total / count
    while (edge < polygon.length - 1 && start + lengths[edge] <= d) start += lengths[edge++]
    const a = polygon[edge], b = polygon[(edge + 1) % polygon.length], t = (d - start) / Math.max(lengths[edge], 1e-9)
    out.push(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
  }
  return out
}

// ---- geometry (fill.py) ----  a box: [x, y, z (centre), size x, y, z, class, yaw], table frame, z up
function footprintCells(table, box, grow = 0) {    // cells under a box's footprint, and whether all are on the map
  const sx = box[3] + grow, sy = box[4] + grow, spacing = CELL / 2
  const nx = Math.ceil(sx / spacing) + 1, ny = Math.ceil(sy / spacing) + 1, c = Math.cos(box[7]), s = Math.sin(box[7])
  const cells = []
  let inMap = true
  for (let a = 0; a < nx; a++) for (let b = 0; b < ny; b++) {
    const lx = -sx / 2 + sx * a / Math.max(nx - 1, 1), ly = -sy / 2 + sy * b / Math.max(ny - 1, 1)
    const i = Math.floor((box[0] + lx * c - ly * s - table.x0) / CELL), j = Math.floor((box[1] + lx * s + ly * c - table.y0) / CELL)
    if (i < 0 || j < 0 || i >= table.nx || j >= table.ny) inMap = false
    else cells.push(i * table.ny + j)
  }
  return { cells, inMap }
}
function windows(table) {          // windows(w, h): lower-left cells (i, j) where a w x h block of cells is all free
  const { nx, ny, free } = table, S = new Int32Array((nx + 1) * (ny + 1)), at = (i, j) => i * (ny + 1) + j
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) S[at(i + 1, j + 1)] = !free[i * ny + j] + S[at(i, j + 1)] + S[at(i + 1, j)] - S[at(i, j)]
  const memo = new Map()
  return (w, h, all = false) => {
    const key = `${w},${h},${all}`
    if (memo.has(key)) return memo.get(key)
    const found = []
    outer: for (let i = 0; i + w <= nx; i++) for (let j = 0; j + h <= ny; j++)
      if (S[at(i + w, j + h)] - S[at(i, j + h)] - S[at(i + w, j)] + S[at(i, j)] === 0) { found.push([i, j]); if (!all) break outer }
    memo.set(key, found)
    return found
  }
}
const cellsFor = length => Math.max(1, Math.ceil(length / CELL) + 1)
const fitsOnTable = (win, size) => win(cellsFor(size[0]), cellsFor(size[1])).length > 0 || win(cellsFor(size[1]), cellsFor(size[0])).length > 0
function boxesOverlap(box, other, tolerance = 0.001) {   // separating axes on the footprints, then heights
  const axes = b => [[Math.cos(b[7]), Math.sin(b[7])], [-Math.sin(b[7]), Math.cos(b[7])]]
  const own = axes(box), theirs = axes(other)
  for (const a of [...own, ...theirs]) {
    const offset = Math.abs((other[0] - box[0]) * a[0] + (other[1] - box[1]) * a[1])
    const radius = own.reduce((r, u, k) => r + Math.abs(a[0] * u[0] + a[1] * u[1]) * box[3 + k] / 2, 0)
                 + theirs.reduce((r, u, k) => r + Math.abs(a[0] * u[0] + a[1] * u[1]) * other[3 + k] / 2, 0)
    if (radius - offset <= tolerance) return false
  }
  return Math.abs(box[2] - other[2]) < (box[5] + other[5]) / 2 - tolerance
}
function onTopOf(box, support) {
  const c = Math.cos(box[7]), s = Math.sin(box[7]), cs = Math.cos(-support[7]), ss = Math.sin(-support[7])
  return [[-1, -1], [1, -1], [1, 1], [-1, 1]].every(([u, v]) => {
    const lx = u * box[3] / 2, ly = v * box[4] / 2
    const dx = box[0] + lx * c - ly * s - support[0], dy = box[1] + lx * s + ly * c - support[1]
    return Math.abs(dx * cs - dy * ss) <= support[3] / 2 + ON_SUPPORT_TOLERANCE && Math.abs(dx * ss + dy * cs) <= support[4] / 2 + ON_SUPPORT_TOLERANCE
  })
}
const fitsOnObject = (size, support) => (size[0] <= support[3] && size[1] <= support[4]) || (size[1] <= support[3] && size[0] <= support[4])

// ---- the fill ----
export async function fill(model, table, themeName, seed, onObject = () => {}) {
  const { data } = model, names = data.class_names, slots = data.slots
  const random = randomStream(seed)
  const theme = data.themes[themeName] || { table_type: 'unknown', scores: null, required: [], excluded: [] }
  const scores = names.map(n => theme.scores ? (theme.scores[n] ?? OFF_THEME_SCORE) : 1).map((s, c) => theme.excluded.includes(names[c]) ? 0 : Math.min(1, Math.max(0, s)))
  const bias = scores.map(s => STRENGTH * Math.log(s))      // -Infinity: excluded
  const required = theme.required.map(n => names.indexOf(n)).filter(c => c >= 0)
  const typeIndex = data.table_types.indexOf(theme.table_type), tableType = typeIndex >= 0 ? typeIndex : data.table_types.indexOf('unknown')
  const outline = new ort.Tensor('float32', Float32Array.from(outlinePoints(table.polygon, data.outline_points)), [1, data.outline_points, 2])
  const fixed = { outline, source: new ort.Tensor('int64', BigInt64Array.from([BigInt(MESATASK)]), [1]),
                  table_type: new ort.Tensor('int64', BigInt64Array.from([BigInt(tableType)]), [1]) }
  const boxes = [], supports = [], notes = []
  const sizeOf = c => data.classes[c] && data.classes[c].size

  while (boxes.length < slots) {
    const win = windows(table)
    const flat = new Float32Array(slots * 8), padding = new Uint8Array(slots).fill(1)
    for (let k = 0; k < slots; k++) { flat.set(k < boxes.length ? boxes[k] : [0, 0, 0, 0.1, 0.1, 0.1, 0, 0], k * 8); padding[k] = k >= boxes.length }
    const paddingT = new ort.Tensor('bool', padding, [1, slots])
    const { scene, class_logits, support_tokens } = await model.encode.run({ ...fixed, boxes: new ort.Tensor('float32', flat, [1, slots, 8]), padding: paddingT })
    const logits = Array.from(class_logits.data)
    const sizeFits = size => [fitsOnTable(win, size),
                              boxes.map((b, j) => j).filter(j => boxes[j][5] <= MAX_SUPPORT_HEIGHT && fitsOnObject(size, boxes[j]))]
    const banned = new Set()
    let placed = false, stopped = false
    for (let retry = 0; retry < MAX_RETRIES && !placed && !stopped; retry++) {
      const fits = names.map((_, c) => !banned.has(c) && bias[c] > -Infinity && Boolean(sizeOf(c)) && (([t, o]) => t || o.length > 0)(sizeFits(sizeOf(c)))).concat([true])
      let next, chances
      const modelAlone = softmax(logits.map((l, c) => fits[c] ? l : -Infinity))      // the model's own odds, stop last
      if (required.length) {
        next = required.shift()
        if (!fits[next]) { notes.push(`${names[next]} was asked for but ${sizeOf(next) ? 'does not fit' : 'has no 3D model'}`); continue }
      } else {
        if (random.next() < modelAlone[names.length]) { stopped = true; break }            // the model says the table is done
        const copies = names.map(() => 0); boxes.forEach(b => copies[b[6]]++)
        const tilted = names.map((_, c) => fits[c] ? logits[c] + bias[c] - REPEAT_PENALTY * copies[c] : -Infinity)
        next = sample(tilted, random); chances = softmax(tilted)
      }
      chances ||= names.map((_, c) => c === next ? 1 : 0)                            // asked for by name
      const size = sizeOf(next), [onTable, onObjects] = sizeFits(size)
      if (!onTable && !onObjects.length) { banned.add(next); continue }
      const sizeT = new ort.Tensor('float32', Float32Array.from(size), [1, 3]), classT = new ort.Tensor('int64', BigInt64Array.from([BigInt(next)]), [1])
      const { support_logits } = await model.support.run({ scene, support_tokens, padding: paddingT, next_class: classT, size: sizeT })
      const allowed = Array.from(support_logits.data).map((l, k) => (k === 0 ? onTable : onObjects.includes(k - 1)) ? l : -Infinity)
      const support = sample(allowed, random) - 1
      const { box, landings } = await place(model, table, win, scene, support_tokens, padding, support, next, size, sizeT, classT, boxes, random)
      if (!box) { banned.add(next); notes.push(`no free spot for ${names[next]}`); continue }
      boxes.push(box); supports.push(support)
      if (support === TABLE) footprintCells(table, box, 2 * GAP).cells.forEach(k => { table.free[k] = 0 })
      // what the page shows for this step: the odds (after the theme, and the model's own), the support's odds, where the flow landed
      const shown = [...names.keys()].sort((a, b) => chances[b] - chances[a]).slice(0, TOP)
      if (!shown.includes(next)) shown[TOP - 1] = next
      const odds = shown.filter(c => chances[c] > 0).map(c => ({ name: names[c], p: chances[c], model: modelAlone[c], chosen: c === next }))
      const supportOdds = softmax(allowed).slice(0, boxes.length).map((p, k) => ({ name: k ? names[boxes[k - 1][6]] : 'table', p, chosen: k === support + 1 })).filter(r => r.p > 0.005)
      await onObject({ box, name: names[next], uid: data.classes[next].uid, support, odds, stop: modelAlone[names.length], supportOdds, landings })
      placed = true
    }
    if (!placed) break
  }
  return { boxes, supports, names: boxes.map(b => names[b[6]]), notes }
}

async function place(model, table, win, scene, supportTokens, padding, support, next, size, sizeT, classT, boxes, random) {
  // a free spot for one object: the flow's proposals that are free, else the free spot nearest to them
  const { data } = model, draws = data.draws, steps = data.euler_steps, width = supportTokens.dims[2]
  const anchor = support === TABLE ? [0, 0, 0] : [boxes[support][0], boxes[support][1], boxes[support][2] + boxes[support][5] / 2]
  const tokens = data.outline_points + 2 + data.slots + 1, scenePadding = new Uint8Array(tokens)
  scenePadding.set(padding, data.outline_points + 2)
  const feeds = { scene, scene_padding: new ort.Tensor('bool', scenePadding, [1, tokens]), next_class: classT, size: sizeT,
                  chosen_support: new ort.Tensor('float32', supportTokens.data.slice((support + 1) * width, (support + 2) * width), [1, width]) }
  let placements = Float32Array.from({ length: draws * 4 }, () => random.normal())
  for (let step = 0; step < steps; step++) {
    const { velocity } = await model.velocity.run({ ...feeds, placements: new ort.Tensor('float32', placements, [draws, 4]), t: new ort.Tensor('float32', Float32Array.of(step / steps), [1]) })
    placements = placements.map((p, k) => p + velocity.data[k] / steps)
  }
  const xy = data.scales.xy
  const candidates = Array.from({ length: draws }, (_, d) => {
    const p = placements.subarray(d * 4, d * 4 + 4)
    return [p[0] * xy + anchor[0], p[1] * xy + anchor[1], anchor[2] + size[2] / 2, ...size, next, Math.atan2(p[3], p[2]) / 2]
  })
  const valid = box => {
    if (support === TABLE) { const { cells, inMap } = footprintCells(table, box); return inMap && cells.every(k => table.free[k]) }
    return onTopOf(box, boxes[support]) && !boxes.some((other, j) => j !== support && boxesOverlap(box, other))
  }
  const landings = candidates.map(c => [c[0], c[1]])
  const good = candidates.find(valid)
  if (good) return { box: good, landings }
  const proposal = [0, 1].map(k => candidates.reduce((a, c) => a + c[k], 0) / draws)
  if (support !== TABLE) {
    const box = [...candidates[0]]; box[0] = boxes[support][0]; box[1] = boxes[support][1]; box[7] = boxes[support][7]
    return { box: valid(box) ? box : null, landings }
  }
  let best = null
  for (const [yaw, w, h] of [[0, cellsFor(size[0]), cellsFor(size[1])], [Math.PI / 2, cellsFor(size[1]), cellsFor(size[0])]]) {
    for (const [i, j] of win(w, h, true)) {
      const cx = table.x0 + (i + w / 2) * CELL, cy = table.y0 + (j + h / 2) * CELL, distance = (cx - proposal[0]) ** 2 + (cy - proposal[1]) ** 2
      if (!best || distance < best[0]) { const box = [...candidates[0]]; box[0] = cx; box[1] = cy; box[7] = yaw; best = [distance, box] }
    }
  }
  return { box: best && valid(best[1]) ? best[1] : null, landings }
}
