// The "Try it" section, one frame in three phases:
//   draw  the table and the obstacles are drawn the same way: pick the tool, click their corners, double click (or click
//         the first corner) to close; a click inside a finished obstacle takes it away;
//   fill  Kevin's model fills it in the browser (fill.js), one object at a time: its odds for the next type (the model
//         alone, then with the theme), its odds for what the object rests on, a heatmap of where the flow model's
//         samples land, then the object's box dropping in;
//   done  the table in 3D (three.js, the objects' real meshes), turning, in a polaroid that can be saved as a GIF.
const BASE = new URL('./', import.meta.url).href
const $ = id => document.getElementById(id)
const pad = $('try-pad'), view = $('try-3d'), frame = $('try-frame'), status = $('try-status'), go = $('try-go'), goPill = $('try-go-pill'), runButton = $('try-run')
const PAD_W = 2, PAD_H = 2                // m shown in the frame, which is square
const GRID = 0.1                          // m between grid lines
const CLOSE_PX = 12                       // a click this close to the first corner closes the shape
const OBSTACLE_H = 0.12                   // m, how tall a drawn obstacle stands
const INK = '#141414', ORANGE = '#D97757', OBSTACLE_RED = '#D9483B'   // red as .tools .dot.obstacle
const SPIN_RAD_S = 0.5                    // the finished table's turn
const ELEVATION = 0.65                    // rad above the table the camera looks from
const GIF = { width: 400, frames: 60, delayMs: 70, photoBg: '#CFCBC3' }   // one full turn in 4.2 s; photoBg as .polaroid .photo
const POLAROID = { border: 0.04, ratio: 0.88, photoRadius: 0.02, cardRadius: 0.06 }   // shares of the card's width, as .try .polaroid; the card's corners concentric with the photo's
const PACE = { odds: 350, heat: 450, drop: 250 }   // ms each step shows its odds, then its heatmap, then its box dropping in
// the heatmap, as the original demo's (demo_ui/explain.py): a blurred count of where the flow samples land, the blur widening
// as n^(-1/6) for fewer samples; worked out on a coarse grid and drawn scaled up with bilinear smoothing
const HEAT_CELL = 0.02, HEAT_BLUR_M = 0.03
const HEAT_STOPS = [0, 0.25, 0.5, 0.75, 1]
const HEAT_COLOURS = [[40, 60, 220, 0], [30, 170, 235, 130], [60, 215, 110, 170], [250, 225, 40, 200], [255, 140, 20, 225]]

let shape = { polygon: [], closed: false, obstacles: [], draft: [] }, hover = null   // obstacles: [{ polygon, h }]; draft: the obstacle being drawn
let phase = 'draw', run = null, fast = false, recording = false, tool = 'table', theme = 'none'
// while filling, the drawing zooms so the table sits left of the odds panel: px on the canvas = s * px drawn + (ox, oy)
const ODDS_SHARE = 0.48                   // of the frame's width the odds panel takes, its margin included
let zoom = { s: 1, ox: 0, oy: 0 }, zoomGoal = zoom

// ---- the frame: the drawing, then the fill seen from above ----
const toPx = ([x, y]) => [(x / PAD_W + 0.5) * pad.width, (0.5 - y / PAD_H) * pad.height]
const toM = (px, py) => [(px / pad.width - 0.5) * PAD_W, (0.5 - py / pad.height) * PAD_H]
function eventM(event) {
  const r = pad.getBoundingClientRect()
  return toM(((event.clientX - r.left) * pad.width / r.width - zoom.ox) / zoom.s, ((event.clientY - r.top) * pad.height / r.height - zoom.oy) / zoom.s)
}
function fitView() {                      // the table's box, fitted into the frame left of the odds panel
  const points = shape.polygon.map(toPx), xs = points.map(p => p[0]), ys = points.map(p => p[1]), margin = 0.06 * pad.height
  const w = Math.max(...xs) - Math.min(...xs), h = Math.max(...ys) - Math.min(...ys), room = pad.width * (1 - ODDS_SHARE) - 2 * margin
  const below = 44 * (devicePixelRatio || 1), tall = pad.height - 2 * margin - below   // the buttons along the bottom
  const s = Math.min(room / w, tall / h, 2)
  return { s, ox: margin + (room - s * w) / 2 - s * Math.min(...xs), oy: margin + (tall - s * h) / 2 - s * Math.min(...ys) }
}
function outlinePath(g) { shape.polygon.map(toPx).forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.closePath() }
function boxPath(g, [x, y, , sx, sy, , , yaw]) {
  const c = Math.cos(yaw), s = Math.sin(yaw)
  ;[[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(([u, v], i) => {
    const [px, py] = toPx([x + u * sx / 2 * c - v * sy / 2 * s, y + u * sx / 2 * s + v * sy / 2 * c]); i ? g.lineTo(px, py) : g.moveTo(px, py)
  })
  g.closePath()
}
function openPath(g, corners, colour, following, dpr) {   // a shape being drawn: its corners, the first one bigger, and a line to the pointer
  if (!corners.length) return
  const points = corners.map(toPx)
  g.beginPath(); points.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y))
  if (hover && following && phase === 'draw') g.lineTo(...toPx(hover))
  g.strokeStyle = colour; g.lineWidth = 2 * dpr; g.stroke()
  points.forEach(([x, y], i) => { g.beginPath(); g.arc(x, y, (i ? 3 : 5) * dpr, 0, 2 * Math.PI); g.fillStyle = colour; g.fill() })
}
function drawPad() {
  const dpr = devicePixelRatio || 1, r = pad.getBoundingClientRect()
  if (pad.width !== Math.round(r.width * dpr)) { pad.width = Math.round(r.width * dpr); pad.height = Math.round(r.width * dpr * PAD_H / PAD_W) }
  const g = pad.getContext('2d'), k = pad.width / PAD_W, now = performance.now()
  g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, pad.width, pad.height)
  for (const key of ['s', 'ox', 'oy']) zoom[key] += (zoomGoal[key] - zoom[key]) * 0.15   // ease towards the goal
  g.setTransform(zoom.s, 0, 0, zoom.s, zoom.ox, zoom.oy)
  const x0 = -zoom.ox / zoom.s, x1 = (pad.width - zoom.ox) / zoom.s, y0 = -zoom.oy / zoom.s, y1 = (pad.height - zoom.oy) / zoom.s, step = GRID * k
  // crisp lines: a line one device pixel wide sits on a pixel's centre (half a pixel in), or it blurs over two at half strength
  const crisp = zoom.s === 1 && Math.round(dpr) % 2 ? 0.5 : 0
  g.strokeStyle = 'rgba(20,20,20,0.28)'; g.lineWidth = dpr / zoom.s
  for (let x = Math.ceil(x0 / step) * step; x < x1; x += step) { g.beginPath(); g.moveTo(Math.round(x) + crisp, y0); g.lineTo(Math.round(x) + crisp, y1); g.stroke() }
  for (let y = Math.ceil(y0 / step) * step; y < y1; y += step) { g.beginPath(); g.moveTo(x0, Math.round(y) + crisp); g.lineTo(x1, Math.round(y) + crisp); g.stroke() }
  if (phase === 'done') return finishPad()           // done: the grid only, behind the polaroid
  const points = shape.polygon.map(toPx)
  if (points.length) {
    if (shape.closed) { g.beginPath(); outlinePath(g); g.fillStyle = 'rgba(20,20,20,0.07)'; g.fill(); g.strokeStyle = INK; g.lineWidth = 2 * dpr; g.stroke() }
    else openPath(g, shape.polygon, INK, tool === 'table', dpr)
  }
  for (const o of shape.obstacles) {                   // red outline, hatched inside, as the tool's dot
    const points = o.polygon.map(toPx), xs = points.map(p => p[0]), ys = points.map(p => p[1])
    const path = () => { g.beginPath(); points.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.closePath() }
    g.save(); path(); g.clip()
    g.strokeStyle = OBSTACLE_RED; g.lineWidth = dpr; g.beginPath()
    const left = Math.min(...xs), top = Math.min(...ys), w = Math.max(...xs) - left, h = Math.max(...ys) - top
    for (let t = -h; t < w; t += 5 * dpr) { g.moveTo(left + t, top + h); g.lineTo(left + t + h, top) }
    g.stroke(); g.restore()
    path(); g.strokeStyle = OBSTACLE_RED; g.lineWidth = 1.5 * dpr; g.stroke()
  }
  openPath(g, shape.draft, OBSTACLE_RED, tool === 'obstacle', dpr)
  if (run) {
    if (run.heat) {                                     // the heatmap, inside the table only
      const { canvas, x0, y1, w, h } = run.heat, fade = run.heat.out ? 1 - (now - run.heat.out) / PACE.drop : (now - run.heat.at) / 150
      g.save(); g.beginPath(); outlinePath(g); g.clip()
      g.globalAlpha = Math.max(0, Math.min(1, fade)); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'
      const [px, py] = toPx([x0, y1]); g.drawImage(canvas, px, py, w * k, h * k)
      g.restore()
    }
    run.placed.forEach((item, i) => {                  // the boxes so far, from above; the newest drops in and stays orange
      const t = Math.min(1, (now - item.at) / PACE.drop), grow = 1 + 0.4 * (1 - t) ** 2, [cx, cy] = toPx(item.box)
      g.save(); g.translate(cx, cy); g.scale(grow, grow); g.translate(-cx, -cy); g.globalAlpha = t
      g.beginPath(); boxPath(g, item.box)
      g.fillStyle = item.stacked ? 'rgba(20,20,20,0.3)' : 'rgba(20,20,20,0.14)'; g.fill()
      g.strokeStyle = i === run.placed.length - 1 ? ORANGE : INK; g.lineWidth = (i === run.placed.length - 1 ? 2 : 1.2) * dpr; g.stroke()
      g.restore()
    })
  }
  finishPad()
}
function finishPad() {                               // the buttons below follow the phase (CSS shows the right ones)
  $('try').dataset.phase = phase
  frame.classList.toggle('drawn', shape.polygon.length > 0)
  pad.style.cursor = phase === 'draw' ? brush(tool === 'table' ? INK : OBSTACLE_RED) : 'default'
  go.disabled = !shape.closed
  if (!shape.closed) openThemes(false)
  runButton.disabled = recording
  runButton.setAttribute('aria-label', phase === 'fill' ? 'Filling; click to skip the pauses' : 'Save the turning table as a GIF')
}
// the cursor while drawing: a paint brush in the current tool's colour, its tip (2, 21) the point clicked
function brush(colour) {
  const svg = `<svg xmlns='http://www.w3.org/2000/svg' width='24' height='24' viewBox='0 0 24 24'>`
    + `<g stroke='#fff' stroke-width='5' stroke-linecap='round' fill='#fff'><path d='M21 3 11 13'/><path d='M9.6 13.2c-2.6-.6-4.7 1-5.2 3.6-.3 1.6-1 2.6-2.4 3.2 3.2 1.5 7.6 1 8.9-2.4.8-2-.1-3.8-1.3-4.4z'/></g>`
    + `<path d='M21 3 11 13' stroke='#8a6a4a' stroke-width='2.5' stroke-linecap='round'/>`
    + `<path d='M9.6 13.2c-2.6-.6-4.7 1-5.2 3.6-.3 1.6-1 2.6-2.4 3.2 3.2 1.5 7.6 1 8.9-2.4.8-2-.1-3.8-1.3-4.4z' fill='${colour}'/></svg>`
  return `url("data:image/svg+xml,${encodeURIComponent(svg)}") 2 21, crosshair`
}
function openThemes(open) { goPill.classList.toggle('open', open); go.setAttribute('aria-expanded', String(open)) }
go.onclick = () => openThemes(!goPill.classList.contains('open'))
addEventListener('pointerdown', e => { if (!goPill.contains(e.target)) openThemes(false) })   // a click elsewhere closes the list
runButton.onclick = () => { if (phase === 'fill') fast = true; else if (phase === 'done') saveGif() }   // skip the pauses; export
$('try-again').onclick = () => { if (!recording) { toDraw(); closeStatus() } }   // the same drawing, ready for another theme
pad.addEventListener('pointermove', e => { hover = eventM(e); if (phase === 'draw') drawPad() })
pad.addEventListener('pointerleave', () => { hover = null; if (phase === 'draw') drawPad() })
const closeStatus = () => setStatus(shape.closed ? 'Add obstacles if you like, then go and pick a theme.' : '')
const pxApart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]) * zoom.s * pad.getBoundingClientRect().width / PAD_W
function closeShape() {                               // the shape being drawn with the current tool, closed
  if (tool === 'table') shape.closed = true
  else { shape.obstacles.push({ polygon: shape.draft, h: OBSTACLE_H }); shape.draft = [] }
}
pad.addEventListener('pointerdown', e => {
  if (phase !== 'draw' || e.button !== 0) return
  const point = eventM(e), corners = tool === 'table' ? shape.polygon : shape.draft
  if (tool === 'table' && shape.closed) return
  if (tool === 'obstacle' && !corners.length) {       // a click inside a finished obstacle takes it away
    const hit = shape.obstacles.findIndex(o => fillModule?.insidePolygon(...point, o.polygon) ?? false)
    if (hit >= 0) { shape.obstacles.splice(hit, 1); closeStatus(); return drawPad() }
  }
  if (corners.length >= 3 && pxApart(point, corners[0]) < CLOSE_PX) closeShape()
  else corners.push(point)
  closeStatus(); drawPad()
})
pad.addEventListener('dblclick', () => {              // double click closes the shape; its two clicks placed a corner each
  if (phase !== 'draw' || (tool === 'table' && shape.closed)) return
  const corners = tool === 'table' ? shape.polygon : shape.draft
  while (corners.length > 1 && pxApart(corners.at(-1), corners.at(-2)) < CLOSE_PX) corners.pop()
  if (corners.length >= 3) closeShape()
  closeStatus(); drawPad()
})
for (const button of $('try-tools').querySelectorAll('button')) button.onclick = () => {
  tool = button.dataset.tool
  for (const b of $('try-tools').querySelectorAll('button')) b.setAttribute('aria-checked', String(b === button))
  drawPad()
}
$('try-clear').onclick = () => {
  if (phase === 'fill' || recording) return
  shape = { polygon: [], closed: false, obstacles: [], draft: [] }; toDraw(); setStatus('Click to place the table’s corners.')
}
addEventListener('resize', drawPad)
// the scroll pause: the Discussion section (its text and this demo) is sticky, centred in the window (below the colour
// pill), inside a track taller than it by PAUSE of the window's height, as Fig. 4's
const PAUSE = 0.4
function holdStill() {
  const section = $('discuss-hold'), track = $('discuss-track')
  section.style.top = Math.max(56, (innerHeight - section.offsetHeight) / 2) + 'px'
  track.style.height = section.offsetHeight + PAUSE * innerHeight + 'px'
}
addEventListener('resize', holdStill); new ResizeObserver(holdStill).observe($('discuss-hold'))
function setStatus(text) { status.textContent = text }
function toDraw() { phase = 'draw'; run = null; zoom = zoomGoal = { s: 1, ox: 0, oy: 0 }; frame.classList.remove('filling', 'done'); $('try-odds').hidden = true; if (three) three.spinning = false; drawPad() }

// ---- loading: model, data and three.js once the section comes into view ----
let fillModule, model, three
const ready = () => (model ||= (async () => {
  fillModule = await import('./fill.js' + new URL(import.meta.url).search)   // same ?v= as this file: never a stale pair
  const loaded = await fillModule.load(BASE, new URL(import.meta.url).search)
  for (const name of ['none', ...Object.keys(loaded.data.themes)]) {   // the go pill's list: picking a theme starts the fill
    const b = document.createElement('button'); b.type = 'button'; b.setAttribute('role', 'option'); b.textContent = b.title = promptLabel(name)
    b.onclick = () => { theme = name; openThemes(false); startFill() }
    $('try-themes').append(b)
  }
  return loaded
})())
new IntersectionObserver((entries, observer) => {
  if (!entries.some(e => e.isIntersecting)) return
  observer.disconnect()
  setStatus('Loading the model (19 MB)…')
  Promise.all([ready(), startView()]).then(() => setStatus(shape.closed ? '' : 'Click to place the table’s corners.'))
    .catch(error => setStatus('Could not load the demo: ' + error.message))
}, { rootMargin: '400px' }).observe($('try'))

// ---- the 3D view ----
async function startView() {
  if (three) return three
  const T = await import('three')
  const [{ GLTFLoader }, { OrbitControls }, { RoomEnvironment }, { MeshoptDecoder }] = await Promise.all([
    import('three/addons/loaders/GLTFLoader.js'), import('three/addons/controls/OrbitControls.js'), import('three/addons/environments/RoomEnvironment.js'),
    import('three/addons/libs/meshopt_decoder.module.js')])
  const renderer = new T.WebGLRenderer({ canvas: view, alpha: true, antialias: true })
  renderer.setPixelRatio(devicePixelRatio); renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFSoftShadowMap
  renderer.toneMapping = T.ACESFilmicToneMapping
  const scene = new T.Scene(), camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.01, 20)   // orthographic, as the report's renders
  camera.up.set(0, 0, 1)
  scene.environment = new T.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture
  scene.environmentIntensity = 0.5
  const sun = new T.DirectionalLight(0xffffff, 2.2); sun.position.set(0.3, -0.5, 2.5); sun.castShadow = true
  sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0005; sun.shadow.normalBias = 0.01
  Object.assign(sun.shadow.camera, { left: -1.5, right: 1.5, top: 1.5, bottom: -1.5, near: 0.5, far: 5 })
  scene.add(sun, new T.HemisphereLight(0xffffff, 0x5a5550, 1.1))
  const world = new T.Group(); scene.add(world)
  const controls = new OrbitControls(camera, view); controls.enableDamping = true; controls.enablePan = false
  const resize = () => { const r = view.getBoundingClientRect(); renderer.setSize(r.width, r.height, false) }   // the photo is square: the frustum stays square
  addEventListener('resize', resize); resize()
  let last = 0
  renderer.setAnimationLoop(now => {
    if (three.spinning) world.rotation.z += SPIN_RAD_S * Math.min(0.1, (now - last) / 1000)   // the table turns, not the camera
    last = now
    for (const node of world.children) if (node.userData.drop) {         // a new object settles down onto its place
      const t = Math.min(1, (now - node.userData.drop) / 300)
      node.position.z = 0.08 * (1 - t) ** 2; if (t === 1) node.userData.drop = 0
    }
    controls.update(); renderer.render(scene, camera)
  })
  return three = { T, scene, camera, renderer, controls, world, resize, gltf: new GLTFLoader().setMeshoptDecoder(MeshoptDecoder), meshes: new Map(), spinning: false }
}

function showTable(polygon) {                        // the table alone: the obstacles are left out of the picture
  const { T, world, camera, controls } = three
  world.clear()
  const outline = new T.Shape(polygon.map(([x, y]) => new T.Vector2(x, y)))
  const top = new T.Mesh(new T.ExtrudeGeometry(outline, { depth: 0.03, bevelEnabled: false }), new T.MeshStandardMaterial({ color: 0xffffff, roughness: 0.8 }))
  top.position.z = -0.03; top.receiveShadow = true; world.add(top)
  // the frustum fits the table in every turn: its farthest corner, plus room for what stands on it
  const half = Math.max(...polygon.map(p => Math.hypot(...p))) + 0.03
  Object.assign(camera, { left: -half, right: half, top: half, bottom: -half, zoom: 1 }); camera.updateProjectionMatrix()
  camera.position.set(0, -5 * Math.cos(ELEVATION), 5 * Math.sin(ELEVATION) + 0.1); controls.target.set(0, 0, 0.1); controls.update()
  world.rotation.z = 0; three.spinning = false
}
function loadMesh(uid) {
  const { gltf, meshes } = three
  if (!meshes.has(uid)) meshes.set(uid, gltf.loadAsync(`${BASE}meshes/${uid}.glb`).then(g => g.scene))
  return meshes.get(uid)
}
async function showObject(box, uid) {
  // meshes.Model.to_box: the model scaled into the box (centred, bottom on its bottom, long side along the box's), turned by its yaw
  const { T, world } = three, model = (await loadMesh(uid)).clone(true)
  const bounds = new T.Box3().setFromObject(model), low = bounds.min, extents = bounds.getSize(new T.Vector3()).max(new T.Vector3(1e-9, 1e-9, 1e-9))
  const [x, y, z, sx, sy, sz, , yaw] = box, quarter = (extents.y > extents.x) !== (sy > sx)
  const [ex, ey] = quarter ? [extents.y, extents.x] : [extents.x, extents.y]
  const toOrigin = new T.Matrix4().makeTranslation(-(low.x + bounds.max.x) / 2, -(low.y + bounds.max.y) / 2, -low.z)
  const turn = quarter ? new T.Matrix4().makeRotationZ(Math.PI / 2) : new T.Matrix4()
  const fit = new T.Matrix4().makeScale(sx / ex, sy / ey, sz / extents.z).multiply(turn).multiply(toOrigin)
  model.traverse(o => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true } })
  const inner = new T.Group(); inner.add(model); model.matrixAutoUpdate = false; model.matrix.copy(fit)
  const node = new T.Group(); node.add(inner)
  inner.position.set(x, y, z - sz / 2); inner.rotation.set(0, 0, yaw)
  node.userData.drop = performance.now(); world.add(node)
}

// ---- fill ----
function tableFrame() {
  // the model's table frame: centred on the outline's box, x along its long side
  const xs = shape.polygon.map(p => p[0]), ys = shape.polygon.map(p => p[1])
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2
  const turn = Math.max(...ys) - Math.min(...ys) > Math.max(...xs) - Math.min(...xs)
  const map = ([x, y]) => turn ? [y - cy, -(x - cx)] : [x - cx, y - cy]
  const counterClockwise = corners => {               // so the extruded top faces up
    let area = 0; corners.forEach((p, i) => { const q = corners[(i + 1) % corners.length]; area += p[0] * q[1] - q[0] * p[1] })
    return area < 0 ? corners.reverse() : corners
  }
  const polygon = counterClockwise(shape.polygon.map(map))
  const obstacles = shape.obstacles.map(o => ({ polygon: counterClockwise(o.polygon.map(map)), h: o.h }))
  // and back: a point in the model's frame to the drawing's, and a box (its yaw turned back too)
  const back = ([u, v]) => turn ? [cx - v, cy + u] : [u + cx, v + cy]
  back.box = box => { const [x, y] = back(box); return [x, y, box[2], box[3], box[4], box[5], box[6], box[7] + (turn ? Math.PI / 2 : 0)] }
  return { polygon, obstacles, back }
}
// the heatmap for one step: landings (m, the frame's coordinates) counted on a coarse grid over the table, blurred, peak 1
function heatImage(landings) {
  const xs = shape.polygon.map(p => p[0]), ys = shape.polygon.map(p => p[1])
  const x0 = Math.min(...xs), y1 = Math.max(...ys), nx = Math.ceil((Math.max(...xs) - x0) / HEAT_CELL) + 1, ny = Math.ceil((y1 - Math.min(...ys)) / HEAT_CELL) + 1
  const blur = HEAT_BLUR_M * (128 / landings.length) ** (1 / 6), heat = new Float32Array(nx * ny)
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const x = x0 + i * HEAT_CELL, y = y1 - j * HEAT_CELL
    heat[j * nx + i] = landings.reduce((sum, [lx, ly]) => sum + Math.exp(-((x - lx) ** 2 + (y - ly) ** 2) / (2 * blur * blur)), 0)
  }
  const peak = Math.max(...heat), canvas = document.createElement('canvas'); canvas.width = nx; canvas.height = ny
  const g = canvas.getContext('2d'), image = g.createImageData(nx, ny)
  heat.forEach((v, n) => {
    const h = v / peak, s = Math.min(3, Math.floor(h * 4)), t = (h - HEAT_STOPS[s]) / (HEAT_STOPS[s + 1] - HEAT_STOPS[s])
    for (let c = 0; c < 4; c++) image.data[4 * n + c] = HEAT_COLOURS[s][c] + (HEAT_COLOURS[s + 1][c] - HEAT_COLOURS[s][c]) * t
  })
  g.putImageData(image, 0, 0)
  // each grid value is a pixel's centre: the picture reaches half a cell past the outermost values
  return { canvas, x0: x0 - HEAT_CELL / 2, y1: y1 + HEAT_CELL / 2, w: nx * HEAT_CELL, h: ny * HEAT_CELL, at: performance.now() }
}
const label = name => name.replaceAll('_', ' ')
const promptLabel = name => name === 'none' ? 'unconditioned' : `“${name}”`   // a theme as the visitor sees it: quoted, or no theme at all
const pct = p => p < 0.01 ? '<1%' : Math.round(100 * p) + '%'
function oddsRows(into, rows, withModel) {           // bars: grey the model alone, then black (orange if drawn) with the theme
  const top = Math.max(...rows.map(r => Math.max(r.p, withModel ? r.model : 0)), 1e-9), fills = []
  into.replaceChildren(...rows.map(r => {
    const row = document.createElement('div'); row.className = 'row' + (r.chosen ? ' chosen' : '')
    const name = document.createElement('span'), track = document.createElement('span'), num = document.createElement('span')
    name.textContent = label(r.name); num.textContent = pct(r.p)
    const model = document.createElement('i'), theme = document.createElement('i'); model.className = 'model'; theme.className = 'theme'
    model.style.width = withModel ? (100 * r.model / top) + '%' : '0'; theme.style.width = '0'
    track.className = 'track'; track.append(model, theme); row.append(name, track, num)
    fills.push(() => { theme.style.width = (100 * r.p / top) + '%' })
    return row
  }))
  return () => fills.forEach(f => f())
}
const wait = ms => new Promise(done => fast ? requestAnimationFrame(done) : setTimeout(done, ms))
function animate() { drawPad(); if (phase === 'fill' || (run && run.placed.some(item => performance.now() - item.at < PACE.drop))) requestAnimationFrame(animate) }

async function startFill() {
  if (recording || !shape.closed || phase === 'fill') return
  $('try-prompt').textContent = promptLabel(theme)
  shape.draft = []; phase = 'fill'; fast = false; run = { placed: [], heat: null }; zoomGoal = fitView()
  frame.classList.remove('done'); frame.classList.add('filling'); animate()
  try {
    setStatus('Loading the model…')
    const [loaded] = await Promise.all([ready(), startView()])
    const { polygon, obstacles, back } = tableFrame()
    const table = fillModule.makeTable(polygon, obstacles)
    showTable(polygon)
    const start = performance.now()
    const result = await fillModule.fill(loaded, table, theme, Math.floor(Math.random() * 2 ** 31),
      async ({ box, name, uid, support, odds, stop, supportOdds, landings }) => {
        showObject(box, uid)                               // the 3D scene builds up out of sight, ready for the end
        $('try-odds').hidden = false
        $('try-next').textContent = `${run.placed.length + 1}. ${label(name)}`
        $('try-stop').textContent = `stop ${pct(stop)}`
        const showTheme = oddsRows($('try-odds-rows'), odds, true), showSupport = oddsRows($('try-support'), supportOdds, false)
        setStatus(`Placing ${label(name)}…`)
        await wait(PACE.odds / 2); showTheme(); showSupport()
        await wait(PACE.odds / 2)
        run.heat = heatImage(landings.map(back))
        await wait(PACE.heat)
        run.heat.out = performance.now()
        run.placed.push({ box: back.box(box), stacked: support >= 0, at: performance.now() })
        await wait(PACE.drop)
      })
    run.heat = null; $('try-odds').hidden = true
    phase = 'done'; frame.classList.remove('filling'); frame.classList.add('done')
    three.resize(); three.spinning = true
    setStatus(`${theme} · ${result.boxes.length} objects in ${((performance.now() - start) / 1000).toFixed(1)} s. Drag to tilt.`)
  } catch (error) { setStatus('Something went wrong: ' + error.message); console.error(error); toDraw() }
  finally { drawPad() }
}

// the caption under the photo, as on the page: the theme in bold quotes (two lines at most), the hashtag below it in grey
function captionText(g, prompt, tag, W, top, H) {
  const font = '"Geist Mono", ui-monospace, monospace', size = 14, lineH = 18, room = W * 0.84
  g.font = `700 ${size}px ${font}`
  const lines = []
  for (const word of prompt.split(' ')) {
    const line = lines.length ? lines[lines.length - 1] + ' ' + word : word
    if (lines.length && g.measureText(line).width <= room) lines[lines.length - 1] = line; else lines.push(word)
  }
  if (lines.length > 2) { lines.length = 2; while (g.measureText(lines[1] + '…').width > room) lines[1] = lines[1].slice(0, -1); lines[1] += '…' }
  const block = lines.length * lineH + 8 + 16, y0 = top + (H - top - block) / 2
  g.textAlign = 'center'; g.textBaseline = 'top'; g.fillStyle = INK
  lines.forEach((line, i) => g.fillText(line, W / 2, y0 + i * lineH))
  g.font = `500 15px ${font}`; g.fillStyle = '#8A8A8A'; g.fillText(tag, W / 2, y0 + lines.length * lineH + 8)
}

// ---- save GIF: one full turn, in the polaroid (white card, square photo, caption below), encoded in the browser ----
async function saveGif() {
  if (recording || phase !== 'done') return
  recording = true; drawPad()
  try {
    const { GIFEncoder, quantize, applyPalette } = await import('https://cdn.jsdelivr.net/npm/gifenc@1.0.3/dist/gifenc.esm.js')
    const { world, renderer, scene, camera } = three, W = GIF.width, margin = Math.round(W * POLAROID.border), photo = W - 2 * margin, H = Math.round(W / POLAROID.ratio)
    const card = document.createElement('canvas'); card.width = W; card.height = H
    const g = card.getContext('2d', { willReadFrequently: true }), gif = GIFEncoder(), prompt = $('try-prompt').textContent, tag = $('try-caption').querySelector('.tag').textContent, start = world.rotation.z
    three.spinning = false
    for (let k = 0; k < GIF.frames; k++) {
      world.rotation.z = start + 2 * Math.PI * k / GIF.frames
      renderer.render(scene, camera)                  // read back at once, before the buffer is cleared
      g.clearRect(0, 0, W, H); g.fillStyle = '#fff'; g.beginPath(); g.roundRect(0, 0, W, H, W * POLAROID.cardRadius); g.fill()
      g.save(); g.beginPath(); g.roundRect(margin, margin, photo, photo, W * POLAROID.photoRadius); g.clip()
      g.fillStyle = GIF.photoBg; g.fillRect(margin, margin, photo, photo); g.drawImage(view, margin, margin, photo, photo); g.restore()
      captionText(g, prompt, tag, W, margin + photo, H)
      // 255 colours, plus one transparent entry for the rounded corners outside the card
      const { data } = g.getImageData(0, 0, W, H), palette = quantize(data, 255), index = applyPalette(data, palette), clear = palette.length
      for (let i = 0; i < index.length; i++) if (data[4 * i + 3] < 128) index[i] = clear
      palette.push([0, 0, 0])
      gif.writeFrame(index, W, H, { palette, delay: GIF.delayMs, transparent: true, transparentIndex: clear })
      setStatus(`Recording the GIF: ${k + 1} / ${GIF.frames}`)
      await new Promise(requestAnimationFrame)
    }
    gif.finish()
    const link = document.createElement('a')
    link.href = URL.createObjectURL(new Blob([gif.bytes()], { type: 'image/gif' }))
    link.download = `table-${theme.replaceAll(' ', '-')}.gif`; link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 10000)
    world.rotation.z = start; setStatus('Saved the GIF.')
  } catch (error) { setStatus('Could not make the GIF: ' + error.message); console.error(error) }
  finally { three.spinning = true; recording = false; drawPad() }
}
setStatus('Click to place the table’s corners.')
drawPad()
