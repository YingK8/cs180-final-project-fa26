"""Write the animated "training by removal" figure (Step 1) into index.html:  python make_removal_figure.py index.html

A real table drawn as the demo GIFs draw theirs: the same camera, see-through grey boxes, a dashed box for what is removed.
One loop: the objects are numbered in a random order (a support before what it carries), the last
two are removed one after the other, and each gets a noise point, the dashed path to its real place and a velocity arrow at a random point on that path."""
import math, re, sys
PAGE = sys.argv[1]
# The tray and two of the five things on it, from MesaTask table 36333 (kitchen counter), in semicircle_picnic_dataset.json on the demo-ui-yoko branch; metres
TABLE_HALF = (0.605, 0.329)
CAMERA_FROM_TABLE = [[1.0, 0.0, 0.0, 0.0], [0.0, -0.570202, -0.821504, 0.04929], [0.0, 0.821504, -0.570202, 2.465291]]
FOCAL, CENTRE = 1044.0, (360.0, 253.8)     # the GIFs' camera, for their 720 x 540 frame
OBJECTS = [  # name, centre x y z, size x y z, yaw (rad), number in the random order (a support before what it carries), support's number
    ('tray',  0.231, -0.003, 0.027, 0.622, 0.371, 0.054, -0.017, 1, None),
    ('food',  0.439, -0.088, 0.040, 0.146, 0.145, 0.016, -1.571, 2, 1),
    ('bread', 0.112,  0.019, 0.081, 0.272, 0.120, 0.098,  0.0,   3, 1),
]
NOISE = {3: (-0.40, -0.20, 0.04), 2: (-0.33, 0.20, 0.04)}   # the sampled start point for each removed object
TIME = {3: 0.42, 2: 0.3}                                     # the sampled time t: where on the path the velocity is asked for
ARROW_SHARE = 0.26                                           # the velocity arrow covers this much of the path
VIEW = (60, 158, 600, 306)                                   # the part of the 720 x 540 frame that is shown
T = 13                                                       # seconds per loop
ACCENT = '#B5532F'
css, svg = [], []

def project(x, y, z):
    X, Y, Z = (m[0] * x + m[1] * y + m[2] * z + m[3] for m in CAMERA_FROM_TABLE)
    return CENTRE[0] + FOCAL * X / Z, CENTRE[1] + FOCAL * Y / Z, Z

def points(corners):
    return ' '.join(f'{u:.1f},{v:.1f}' for u, v, _ in corners)

def box_corners(x, y, z, sx, sy, sz, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [project(x + c * dx * sx / 2 - s * dy * sy / 2, y + s * dx * sx / 2 + c * dy * sy / 2, z + dz * sz / 2)
            for dz in (-1, 1) for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]

def frames(name, stops):
    """stops: [(percent, 'prop: value; ...')], sorted."""
    css.append(f'@keyframes {name} {{ ' + ' '.join(f'{p:g}% {{ {v} }}' for p, v in stops) + ' }')
    return f'animation: {name} {T}s linear infinite;'

def shown(name, windows, fade=1.5, rest=0):
    """opacity 1 inside each (start, end) window in percent; `rest` after a window, 0 before the first."""
    stops, after = [(0, 'opacity: 0')], 0
    for a, b in windows:
        stops += [(a, f'opacity: {after}'), (a + fade, 'opacity: 1'), (b, 'opacity: 1'), (b + fade, f'opacity: {rest}')]
        after = rest
    return frames(name, stops + [(100, f'opacity: {rest}')])

# the timeline, in percent of the loop
POP0, POP_GAP = 5, 3                                   # numbers pop one at a time
PHASE = {3: 20, 2: 56}                                 # when each removal starts
END = 94                                               # everything fades out from here, and back in at 0
def phase(k):
    t = PHASE[k]
    return dict(remove=t, point=t + 6, path=(t + 11, t + 19), arrow=(t + 20, t + 26))

svg.append(f'<svg class="removal" viewBox="{" ".join(map(str, VIEW))}" role="img" aria-label="Training by removal, animated on a real table drawn in 3D. The objects are numbered in a random order, each support before what it carries; the last two are removed one after the other, and for each a noise point is sampled and the velocity towards the object\'s real place is the training target.">')
svg.append(f'<defs><marker id="arv" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="{ACCENT}"/></marker></defs>')
svg.append('<g class="all">')
svg.append(f'<text x="{VIEW[0] + 20}" y="{VIEW[1] + 14}" class="q sm">three objects from a real table (MesaTask 36333, kitchen counter)</text>')
hx, hy = TABLE_HALF
top = [project(sx * hx, sy * hy, 0) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
edge = [project(-hx, -hy, 0), project(hx, -hy, 0), project(hx, -hy, -0.03), project(-hx, -hy, -0.03)]
svg.append(f'<polygon points="{points(top)}" class="box" fill="#FAFAFA" stroke-width="0.8"/><polygon points="{points(edge)}" fill="var(--ink)"/>')   # the GIFs' table: an outline with a thick front edge
css.append('.removal .all { ' + frames('rm-all', [(0, 'opacity: 0'), (4, 'opacity: 1'), (END, 'opacity: 1'), (100, 'opacity: 0')]) + ' }')
css.append('.removal .face { fill: var(--ink); fill-opacity: 0.05; stroke: var(--quiet); stroke-width: 0.6; stroke-linejoin: round; }')   # the GIFs' see-through grey boxes

labels = []
for name, x, y, z, sx, sy, sz, yaw, num, sup in sorted(OBJECTS, key=lambda o: (o[9] is not None, -project(o[1], o[2], o[3])[2])):   # supports, then far to near
    corners = box_corners(x, y, z, sx, sy, sz, yaw)
    if num in PHASE:
        dashes = ' '.join(f'M{corners[a][0]:.1f},{corners[a][1]:.1f} L{corners[b][0]:.1f},{corners[b][1]:.1f}' for a, b in EDGES)
        t = phase(num)['remove']
        svg.append(f'<path d="{dashes}" class="ln dash g{num}" stroke-width="0.9"/>')     # what stays: the dashed box, which blinks twice as the object goes
        css.append(f'.removal .g{num} {{ ' + frames(f'rm-g{num}', [(0, 'opacity: 0'), (t, 'opacity: 0')] + [(t + 1 + k, f'opacity: {1 - 0.85 * (k % 2)}') for k in range(5)] + [(100, 'opacity: 1')]) + ' }')
        css.append(f'.removal .o{num} {{ opacity: 0; ' + frames(f'rm-o{num}', [(0, 'opacity: 1'), (t, 'opacity: 1'), (t + 4, 'opacity: 0'), (100, 'opacity: 0')]) + ' }')
    faces = sorted(FACES, key=lambda f: -sum(corners[i][2] for i in f))                    # far faces first
    svg.append(f'<g class="o{num}">' + ''.join(f'<polygon points="{points([corners[i] for i in f])}" class="face"/>' for f in faces) + '</g>')
    labels.append((name, x, y, z, sx, sy, sz, num, sup))

for name, x, y, z, sx, sy, sz, num, sup in labels:      # numbers above all boxes
    t = POP0 + POP_GAP * (num - 1)
    css.append(f'.removal .n{num} {{ ' + frames(f'rm-n{num}', [(0, 'opacity: 0'), (t, 'opacity: 0'), (t + 0.6, 'opacity: 1'), (100, 'opacity: 1')]) + ' }')
    if sup is None:                                                                       # on the table: its number in the far right corner of its top
        u, v, _ = project(x + sx / 2 - 0.05, y + sy / 2 - 0.05, z + sz / 2)
        svg.append(f'<g class="n{num}"><circle cx="{u:.1f}" cy="{v:.1f}" r="6.5" fill="#fff"/><text x="{u:.1f}" y="{v + 3.5:.1f}" text-anchor="middle" class="bold">{num}</text></g>')   # a white disc keeps the number readable on the grey
        continue
    u, v, _ = project(x, y, z + sz / 2)                                                   # the middle of its top
    u += 0.3 * sx * FOCAL / 2.4 if sx > 0.2 else 16 if sz < 0.03 else 0   # flat boxes too, whose top is at their centre
    #                                       # long boxes: to the right, clear of the centre where x₁ is marked
    svg.append(f'<g class="n{num}"><circle cx="{u:.1f}" cy="{v:.1f}" r="6.5" fill="#fff"/><text x="{u:.1f}" y="{v + 3.5:.1f}" text-anchor="middle" class="bold">{num}</text></g>')   # a white disc keeps the number readable on the grey

for num, start in NOISE.items():
    _, x, y, z, *_ = next(o for o in OBJECTS if o[8] == num)
    (px, py, _), (tx, ty, _), t = project(*start), project(x, y, z), phase(num)
    sx, sy = px + TIME[num] * (tx - px), py + TIME[num] * (ty - py)                       # x_t, a random point on the path
    ax, ay = sx + ARROW_SHARE * (tx - px), sy + ARROW_SHARE * (ty - py)
    still = 1                                                                             # the still frame (no animation) shows both
    css.append(f'.removal .p{num} {{ opacity: {still}; ' + shown(f'rm-p{num}', [(t["point"], END)]) + ' }')        # the point and its arrow stay to the end of the loop
    css.append(f'.removal .d{num} {{ opacity: {still}; ' + shown(f'rm-d{num}', [(t["path"][0], t["arrow"][1] + 4)], rest=0.3 if num == 3 else 1) + ' }')   # the first path dims when the second removal starts
    css.append(f'.removal .v{num} {{ opacity: {still}; ' + shown(f'rm-v{num}', [(t["arrow"][0], END)]) + ' }')   # the arrow appears whole and stays to the end of the loop
    svg.append(f'<g class="d{num}"><line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" class="ln dash"/><circle cx="{tx:.1f}" cy="{ty:.1f}" r="2.2" fill="var(--ink)"/><text x="{tx - 5:.1f}" y="{ty - 5:.1f}" text-anchor="end" class="sm">x₁</text></g>')
    svg.append(f'<g class="v{num}"><line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ax:.1f}" y2="{ay:.1f}" stroke="{ACCENT}" stroke-width="2.2" marker-end="url(#arv)"/><circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.6" fill="{ACCENT}"/><text x="{(sx + ax) / 2 + 4:.1f}" y="{(sy + ay) / 2 + 14:.1f}" class="sm bold" fill="{ACCENT}">u</text></g>')
    svg.append(f'<g class="p{num}"><circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="var(--ink)"/><text x="{px - 6:.1f}" y="{py - 7:.1f}" text-anchor="end" class="sm">x₀</text></g>')

a, b = phase(3), phase(2)
captions = [
    ('number the objects in a random order, supports first', [(POP0 - 1, PHASE[3] - 3)]),
    ('remove the last one; its dashed box stays', [(a['remove'], a['point'] - 2), (b['remove'], b['point'] - 2)]),
    ('sample a noise point x₀', [(a['point'], a['path'][0] - 2), (b['point'], b['path'][0] - 2)]),
    ('the dashed path runs to x₁, where the object really stood', [(a['path'][0], a['arrow'][0] - 2), (b['path'][0], b['arrow'][0] - 2)]),
    ('at a random point on that path, u<tspan dy="3" font-size="7">θ</tspan><tspan dy="-3"> learns the velocity u = x₁ − x₀</tspan>', [(a['arrow'][0], b['remove'] - 2), (b['arrow'][0], END - 2)]),
]
LINE0, LINE_GAP = 400, 13                              # the captions queue up under the table, one line each
for i, (text, windows) in enumerate(captions):        # a line appears with its stage and stays: ink while it is the current one, grey after
    stops = [(0, 'opacity: 0; fill: var(--ink)'), (windows[0][0], 'opacity: 0; fill: var(--ink)')]
    for a_, b_ in windows:
        stops += [(a_, stops[-1][1].replace('opacity: 0', 'opacity: 0') if a_ == windows[0][0] else 'opacity: 1; fill: var(--quiet)'),
                  (a_ + 1.5, 'opacity: 1; fill: var(--ink)'), (b_, 'opacity: 1; fill: var(--ink)'), (b_ + 1.5, 'opacity: 1; fill: var(--quiet)')]
    stops = [s_ for k, s_ in enumerate(stops) if k == 0 or s_[0] > stops[k - 1][0] or s_ != stops[k - 1]]
    stops = sorted({p_: v for p_, v in stops}.items())
    last = i == len(captions) - 1
    css.append(f'.removal .c{i} {{ fill: var(--{"ink" if last else "quiet"}); ' + frames(f'rm-c{i}', stops + [(100, stops[-1][1])]) + ' }')
    svg.append(f'<text x="{VIEW[0] + 20}" y="{LINE0 + LINE_GAP * i}" class="c{i}">{text}</text>')
svg.append('</g></svg>')
css.append('@media (prefers-reduced-motion: reduce) { .removal * { animation: none !important; } }   /* a still: both removed, with their points, paths and velocities */')
css.append('@media print { .removal * { animation: none !important; } }')

page = open(PAGE).read()
a0 = page.index('<!-- Step 1: training by removal -->'); s0 = page.index('<svg', a0); s1 = page.index('</svg>', s0) + 6
page = page[:s0] + '\n    '.join(svg) + page[s1:]
block = '/* Step 1 figure: one loop of numbering, two removals and their velocity targets (written by make_removal_figure.py) */\n' + '\n'.join(css) + '\n'
page = re.sub(r'/\* Step 1 figure:.*?\n(?=</style>)', '', page, count=1, flags=re.S)   # replace an earlier copy
i = page.index('</style>'); page = page[:i] + block + page[i:]
open(PAGE, 'w').write(page)
print('svg', sum(map(len, svg)), 'css', len(block))
