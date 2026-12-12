// The "Try it" section: draw a table top (left click: corners, right click: obstacles), pick a theme, and fill it with
// Kevin's model running in the browser (fill.js); the result is drawn with three.js and the objects' real 3D models.
const BASE = new URL('./', import.meta.url).href
const $ = id => document.getElementById(id)
const pad = $('try-pad'), view = $('try-3d'), status = $('try-status'), go = $('try-go'), gifButton = $('try-gif'), themeSelect = $('try-theme')
const PAD_W = 2.4, PAD_H = 1.6            // m shown on the drawing pad
const GRID = 0.1                          // m between grid lines
const CLOSE_PX = 12                       // a click this close to the first corner closes the shape
const OBSTACLE = { w: 0.15, d: 0.15, h: 0.12 }   // what a right click drops
const INK = '#141414', ORANGE = '#D97757'
const SPIN_RAD_S = 0.5                    // the finished table's turn
const ELEVATION = 0.65                    // rad above the table the camera looks from
const GIF = { width: 400, frames: 60, delayMs: 70, photoBg: '#EFEEEA' }   // one full turn in 4.2 s; photoBg as .polaroid .photo
const POLAROID = { border: 0.04, ratio: 0.88, radius: 0.025 }   // shares of the card's width, as .try .polaroid

// ---- presets: three shapes and the two demo photos (their tables measured by eye through a homography) ----
const rounded = (w, d, r, n = 6) => [[1, 1], [-1, 1], [-1, -1], [1, -1]].flatMap(([sx, sy], k) =>
  Array.from({ length: n + 1 }, (_, i) => { const a = (k + i / n) * Math.PI / 2; return [sx * (w / 2 - r) + r * Math.cos(a), sy * (d / 2 - r) + r * Math.sin(a)] }))
const PRESETS = {
  rectangle: { polygon: [[-0.6, -0.4], [0.6, -0.4], [0.6, 0.4], [-0.6, 0.4]], obstacles: [] },
  round: { polygon: Array.from({ length: 32 }, (_, k) => [0.5 * Math.cos(k * Math.PI / 16), 0.5 * Math.sin(k * Math.PI / 16)]), obstacles: [] },
  'L-shape': { polygon: [[-0.8, -0.5], [0.8, -0.5], [0.8, 0.0], [-0.2, 0.0], [-0.2, 0.6], [-0.8, 0.6]], obstacles: [] },
  'photo 1': { photo: 'IMG_2793.jpg', polygon: [[-0.45, -0.45], [0.45, -0.45], [0.45, 0.45], [-0.45, 0.45]], obstacles: [] },
  'photo 2': { photo: 'IMG_2794.jpg', polygon: rounded(0.8, 0.8, 0.06), obstacles: [
    { x: -0.18, y: -0.1, w: 0.33, d: 0.24, h: 0.21 }, { x: -0.29, y: -0.27, w: 0.2, d: 0.2, h: 0.08 }, { x: 0.25, y: -0.09, w: 0.2, d: 0.1, h: 0.05 }] },
}

let shape = { polygon: [], closed: false, obstacles: [], photo: null }, hover = null, busy = false

// ---- the drawing pad ----
const toPx = ([x, y]) => [(x / PAD_W + 0.5) * pad.width, (0.5 - y / PAD_H) * pad.height]
const toM = (px, py) => [(px / pad.width - 0.5) * PAD_W, (0.5 - py / pad.height) * PAD_H]
function eventM(event) {
  const r = pad.getBoundingClientRect()
  return toM((event.clientX - r.left) * pad.width / r.width, (event.clientY - r.top) * pad.height / r.height)
}
function drawPad() {
  const dpr = devicePixelRatio || 1, r = pad.getBoundingClientRect()
  if (pad.width !== Math.round(r.width * dpr)) { pad.width = Math.round(r.width * dpr); pad.height = Math.round(r.width * dpr * PAD_H / PAD_W) }
  const g = pad.getContext('2d'), k = pad.width / PAD_W
  g.clearRect(0, 0, pad.width, pad.height)
  g.strokeStyle = 'rgba(20,20,20,0.12)'; g.lineWidth = dpr
  for (let x = GRID; x < PAD_W; x += GRID) { g.beginPath(); g.moveTo(x * k, 0); g.lineTo(x * k, pad.height); g.stroke() }
  for (let y = GRID; y < PAD_H; y += GRID) { g.beginPath(); g.moveTo(0, y * k); g.lineTo(pad.width, y * k); g.stroke() }
  const points = shape.polygon.map(toPx)
  if (points.length) {
    g.beginPath(); points.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y))
    if (shape.closed) { g.closePath(); g.fillStyle = 'rgba(20,20,20,0.07)'; g.fill() } else if (hover) g.lineTo(...toPx(hover))
    g.strokeStyle = INK; g.lineWidth = 2 * dpr; g.stroke()
    if (!shape.closed) points.forEach(([x, y], i) => { g.beginPath(); g.arc(x, y, (i ? 3 : 5) * dpr, 0, 2 * Math.PI); g.fillStyle = INK; g.fill() })
  }
  for (const o of shape.obstacles) {
    const [x, y] = toPx([o.x - o.w / 2, o.y + o.d / 2])
    g.fillStyle = 'rgba(217,119,87,0.35)'; g.strokeStyle = ORANGE; g.lineWidth = 1.5 * dpr
    g.fillRect(x, y, o.w * k, o.d * k); g.strokeRect(x, y, o.w * k, o.d * k)
  }
  $('try-photo').hidden = !shape.photo
  if (shape.photo) $('try-photo').src = BASE + 'photos/' + shape.photo
  go.disabled = busy || !shape.closed
}
pad.addEventListener('pointermove', e => { hover = eventM(e); if (!shape.closed) drawPad() })
pad.addEventListener('pointerleave', () => { hover = null; drawPad() })
pad.addEventListener('contextmenu', e => e.preventDefault())
pad.addEventListener('pointerdown', e => {
  if (busy) return
  const [x, y] = eventM(e)
  if (e.button === 2) {                               // right click: drop an obstacle, or take one away
    const hit = shape.obstacles.findIndex(o => Math.abs(x - o.x) < o.w / 2 && Math.abs(y - o.y) < o.d / 2)
    if (hit >= 0) shape.obstacles.splice(hit, 1); else shape.obstacles.push({ x, y, ...OBSTACLE })
  } else if (e.button === 0) {
    if (shape.closed) return
    const first = shape.polygon[0], k = pad.getBoundingClientRect().width / PAD_W
    if (shape.polygon.length >= 3 && Math.hypot(x - first[0], y - first[1]) * k < CLOSE_PX) shape.closed = true
    else { shape.polygon.push([x, y]); shape.photo = null }
  }
  setStatus(''); drawPad()
})
$('try-clear').onclick = () => { shape = { polygon: [], closed: false, obstacles: [], photo: null }; setStatus('Left click to place the table’s corners.'); drawPad() }
for (const [name, preset] of Object.entries(PRESETS)) {
  const b = document.createElement('button'); b.type = 'button'; b.textContent = name
  b.onclick = () => { if (busy) return; shape = { polygon: preset.polygon.map(p => [...p]), closed: true, obstacles: preset.obstacles.map(o => ({ ...o })), photo: preset.photo || null }; drawPad() }
  $('try-presets').append(b)
}
addEventListener('resize', drawPad)
function setStatus(text) { status.textContent = text }

// ---- loading: model, data and three.js once the section comes into view ----
let fillModule, model, three
const ready = () => (model ||= (async () => {
  fillModule = await import('./fill.js')
  const loaded = await fillModule.load(BASE)
  for (const name of ['none', ...Object.keys(loaded.data.themes)]) themeSelect.add(new Option(name, name))
  themeSelect.value = 'birthday' in loaded.data.themes ? 'birthday' : 'none'
  return loaded
})())
new IntersectionObserver((entries, observer) => {
  if (!entries.some(e => e.isIntersecting)) return
  observer.disconnect()
  setStatus('Loading the model (19 MB)…')
  Promise.all([ready(), startView()]).then(() => setStatus(shape.closed ? '' : 'Left click to place the table’s corners, or pick a preset.'))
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
  return three = { T, scene, camera, renderer, controls, world, gltf: new GLTFLoader().setMeshoptDecoder(MeshoptDecoder), meshes: new Map(), spinning: false }
}

function showTable(polygon, obstacles) {
  const { T, world, camera, controls } = three
  world.clear()
  const outline = new T.Shape(polygon.map(([x, y]) => new T.Vector2(x, y)))
  const top = new T.Mesh(new T.ExtrudeGeometry(outline, { depth: 0.03, bevelEnabled: false }), new T.MeshStandardMaterial({ color: 0xffffff, roughness: 0.8 }))
  top.position.z = -0.03; top.receiveShadow = true; world.add(top)
  for (const o of obstacles) {                        // what already stands there: plain orange blocks
    const block = new T.Mesh(new T.BoxGeometry(o.w, o.d, o.h), new T.MeshStandardMaterial({ color: ORANGE, roughness: 0.9 }))
    block.position.set(o.x, o.y, o.h / 2); block.castShadow = true; world.add(block)
  }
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
  let polygon = shape.polygon.map(map)
  let area = 0; polygon.forEach((p, i) => { const q = polygon[(i + 1) % polygon.length]; area += p[0] * q[1] - q[0] * p[1] })
  if (area < 0) polygon = polygon.reverse()          // counter-clockwise, so the extruded top faces up
  const obstacles = shape.obstacles.map(o => { const [x, y] = map([o.x, o.y]); return { ...o, x, y, w: turn ? o.d : o.w, d: turn ? o.w : o.d } })
  return { polygon, obstacles }
}
go.onclick = async () => {
  if (busy || !shape.closed) return
  busy = true; gifButton.disabled = true; drawPad()
  try {
    setStatus('Loading the model…')
    const [loaded] = await Promise.all([ready(), startView()])
    const { polygon, obstacles } = tableFrame()
    const table = fillModule.makeTable(polygon, obstacles)
    showTable(polygon, obstacles)
    const start = performance.now(), placed = []
    const result = await fillModule.fill(loaded, table, themeSelect.value, Math.floor(Math.random() * 2 ** 31), async ({ box, name, uid }) => {
      placed.push(name); setStatus(`${placed.length}. ${name.replaceAll('_', ' ')}`)
      showObject(box, uid)
      await new Promise(requestAnimationFrame)          // let the page draw between objects
    })
    three.spinning = true; gifButton.disabled = false
    setStatus(`${result.boxes.length} objects in ${((performance.now() - start) / 1000).toFixed(1)} s. Drag to tilt; Fill again for another.`)
  } catch (error) { setStatus('Something went wrong: ' + error.message); console.error(error) }
  finally { busy = false; drawPad() }
}

// ---- save GIF: one full turn, in the polaroid (white card, square photo, caption below), encoded in the browser ----
gifButton.onclick = async () => {
  if (busy || !three) return
  busy = true; gifButton.disabled = true; drawPad()
  try {
    const { GIFEncoder, quantize, applyPalette } = await import('https://cdn.jsdelivr.net/npm/gifenc@1.0.3/dist/gifenc.esm.js')
    const { world, renderer, scene, camera } = three, W = GIF.width, margin = Math.round(W * POLAROID.border), photo = W - 2 * margin, H = Math.round(W / POLAROID.ratio)
    const card = document.createElement('canvas'); card.width = W; card.height = H
    const g = card.getContext('2d', { willReadFrequently: true }), gif = GIFEncoder(), caption = $('try-caption').textContent, start = world.rotation.z
    three.spinning = false
    for (let k = 0; k < GIF.frames; k++) {
      world.rotation.z = start + 2 * Math.PI * k / GIF.frames
      renderer.render(scene, camera)                  // read back at once, before the buffer is cleared
      g.clearRect(0, 0, W, H); g.fillStyle = '#fff'; g.beginPath(); g.roundRect(0, 0, W, H, W * POLAROID.radius); g.fill()
      g.fillStyle = GIF.photoBg; g.fillRect(margin, margin, photo, photo)
      g.drawImage(view, margin, margin, photo, photo)
      g.fillStyle = INK; g.font = '600 16px "Geist Mono", ui-monospace, monospace'; g.textAlign = 'center'; g.textBaseline = 'middle'
      g.fillText(caption, W / 2, (margin + photo + H) / 2)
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
    link.download = `table-${themeSelect.value.replaceAll(' ', '-')}.gif`; link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 10000)
    world.rotation.z = start; setStatus('Saved the GIF.')
  } catch (error) { setStatus('Could not make the GIF: ' + error.message); console.error(error) }
  finally { three.spinning = true; busy = false; gifButton.disabled = false; drawPad() }
}
setStatus('Left click to place the table’s corners, or pick a preset.')
drawPad()
