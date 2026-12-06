"""Write kevin_experiments/stack_up/results/model_report.html: block diagrams
of the v5 table model and the StackTableModel, Mingliang Tang's collision and
table-bounds costs, the sampling process, and the shuffle / removal figures.

Run from anywhere with .venv: python kevin_experiments/stack_up/make_model_report.py
Every number in the generated figures comes from the notebook code itself:
stack_up.ipynb cells 0-4 (the v5 model, placement costs, flow with nudge),
support_first_order from stack_table_model.ipynb, and Mingliang's functions
from commit 1d9ebff. Real tables come from .kaggle-outputs/knn_exemplars.
"""

import ast, html, json, math, os, pickle, subprocess
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
os.chdir(REPO)
RESULTS = HERE / 'results'
RED, BLUE, GREY = '#b3261e', '#2b5797', '#8a8f98'


def code_cells(path):
    cells = json.loads(Path(path).read_text())['cells']
    return [''.join(c['source']) if isinstance(c['source'], list) else c['source'] for c in cells if c['cell_type'] == 'code']


def function_source(sources, name):
    for source in sources:
        for node in ast.parse(source).body:
            if getattr(node, 'name', None) == name:
                return ast.get_source_segment(source, node)
    raise KeyError(name)


# ---------------------------------------------------------------- load code
stack_up_cells = code_cells(HERE / 'stack_up.ipynb')
g = {}
for source in stack_up_cells[:5]:  # setup + v5 model, geometry, surfaces, placement and build_scene
    exec(source, g)
torch = g['torch']
XY_SCALE = float(g['XY_SCALE'])

stack_model_cells = code_cells(HERE / 'stack_table_model.ipynb')
stm = {'torch': torch, 'MAX_TABLE_OBJECTS': 40, 'TABLE': -1}
exec(function_source(stack_model_cells, 'support_first_order'), stm)

mingliang_cells = [
    ''.join(c['source']) if isinstance(c['source'], list) else c['source']
    for c in json.loads(subprocess.run(['git', 'show', '1d9ebff:kevin_experiments/object_ar/object_ar.ipynb'],
                                       capture_output=True, check=True).stdout)['cells']
    if c['cell_type'] == 'code'
]
MINGLIANG_NAMES = ('footprint_axes', 'overlap_depth', 'boundary_distance', 'excess_penalty', 'geometry_losses')
mingliang_source = {name: function_source(mingliang_cells, name) for name in MINGLIANG_NAMES + ('training_losses',)}
stack_up_source = {name: function_source(stack_up_cells, name)
                   for name in ('overlap_depth', 'boundary_distance', 'placement_costs', 'flow_with_nudge', 'passing_candidates')}

exemplars = json.loads((REPO / '.kaggle-outputs/knn_exemplars/knn_exemplars.json').read_text())


def exemplar(table_id):
    for test_table in exemplars['test_tables']:
        for example in test_table['nearest_tables'] + test_table['nearest_stack_tables']:
            if example['table_id'] == table_id:
                return example
    raise KeyError(table_id)


# ---------------------------------------------------------------- SVG helpers
class View:
    """Maps metres (x right, y up) into a pixel rectangle."""

    def __init__(self, left, top, width, height, x_range, y_range, pad=6):
        self.scale = min((width - 2 * pad) / (x_range[1] - x_range[0]), (height - 2 * pad) / (y_range[1] - y_range[0]))
        self.cx, self.cy = left + width / 2, top + height / 2
        self.mx, self.my = sum(x_range) / 2, sum(y_range) / 2

    def p(self, x, y):
        return self.cx + (x - self.mx) * self.scale, self.cy - (y - self.my) * self.scale

    def points(self, xy):
        return ' '.join(f'{px:.1f},{py:.1f}' for px, py in (self.p(x, y) for x, y in xy))


def footprint(box):
    """box: x y z sx sy sz yaw (7) or the 8-number box with class at 6."""
    x, y, sx, sy = box[0], box[1], box[3], box[4]
    yaw = box[-1]
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in
            ((sx / 2, sy / 2), (-sx / 2, sy / 2), (-sx / 2, -sy / 2), (sx / 2, -sy / 2))]


def text(x, y, value, cls='', anchor='middle', extra=''):
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" {extra}>{html.escape(str(value))}</text>'


def svg(width, height, body, label):
    return (f'<div class="scroll"><svg class="d" viewBox="0 0 {width} {height}" style="min-width:{min(width, 1100)}px" '
            f'role="img" aria-label="{html.escape(label)}">{MARKERS}{body}</svg></div>')


MARKERS = (f'<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           f'<path d="M0 0 L8 4 L0 8 z" style="fill:#000;stroke:none"/></marker>'
           f'<marker id="ar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           f'<path d="M0 0 L8 4 L0 8 z" style="fill:{RED};stroke:none"/></marker>'
           f'<marker id="ab" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           f'<path d="M0 0 L8 4 L0 8 z" style="fill:{BLUE};stroke:none"/></marker></defs>')


# ---------------------------------------------------------------- figure: v5 shuffle and removal
def v5_shuffle_figure(table_id=12810, seed=4):
    example = exemplar(table_id)
    boxes = np.array(example['boxes'])
    classes = example['classes']
    n = len(boxes)
    low = np.array(example['outline_min_xy'])
    high = low + np.array(example['extent_xy'])
    outline = [(low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1])]
    generator = torch.Generator().manual_seed(seed)
    random = lambda *shape: torch.rand(*shape, generator=generator)
    # make_training_batch (v5): a uniform random order, then each cut k = 0..n
    order = random(n).argsort().tolist()
    col_w, panel_h, top = 168, 150, 70
    width, height = col_w * (n + 1) + 20, top + panel_h + 150
    parts = [text(10, 18, f'real TO-Scene table {table_id} ({high[0] - low[0]:.2f} m × {high[1] - low[1]:.2f} m), '
                  f'{n} objects. Shuffled order: ' + ', '.join(f'o_{i + 1} = {classes[j]}' for i, j in enumerate(order)), 't', 'start')]
    parts.append(text(10, 36, 'Each column is one possible training example from this table: cut at k, the first k shuffled '
                      'objects are the context, the rest are missing.', 's', 'start'))
    for k in range(n + 1):
        left = 10 + k * col_w
        view = View(left, top, col_w - 14, panel_h, (low[0], high[0]), (low[1], high[1]))
        parts.append(text(left + (col_w - 14) / 2, top - 8, f'k = {k}', 't'))
        parts.append(f'<polygon class="cond-shape" points="{view.points(outline)}"/>')
        is_missing = torch.tensor([position >= k for position in range(n)])
        pose_slot = int((random(n) * is_missing).argmax()) if k < n else None
        for position, j in enumerate(order):
            corners = view.points(footprint(boxes[j]))
            cx, cy = view.p(*boxes[j][:2])
            if position < k:
                parts.append(f'<polygon class="placed" points="{corners}"/>')
            elif position == pose_slot:
                parts.append(f'<polygon class="pose-target" points="{corners}"/>')
            else:
                parts.append(f'<polygon class="missing" points="{corners}"/>')
            parts.append(text(cx, cy + 4, f'o{position + 1}', 'bl' if position < k else 'bm'))
        assert sum(position < k for position in range(n)) == k
        missing_classes = [classes[order[p]] for p in range(k, n)]
        y = top + panel_h + 16
        if k == n:
            parts.append(text(left + 4, y, 'class target: STOP (one-hot)', 's', 'start'))
            parts.append(text(left + 4, y + 14, 'no pose target', 's', 'start'))
        else:
            parts.append(text(left + 4, y, 'class target (missing mix):', 's', 'start'))
            counts = {c: missing_classes.count(c) for c in dict.fromkeys(missing_classes)}
            for row, (name, count) in enumerate(counts.items()):
                share = count / len(missing_classes)
                yy = y + 8 + row * 15
                parts.append(f'<rect class="bar" x="{left + 4}" y="{yy}" width="{share * 70:.1f}" height="10"/>')
                parts.append(text(left + 80, yy + 9, f'{name} {count}/{len(missing_classes)}', 's', 'start'))
            yy = y + 14 + len(counts) * 15
            parts.append(text(left + 4, yy + 8, f'pose target x₁ = o{pose_slot + 1} ({classes[order[pose_slot]]})', 's', 'start'))
    return svg(width, height, ''.join(parts), 'Shuffle and cut of one real table')


# ---------------------------------------------------------------- figure: support-first order (StackTableModel)
def support_first_figure(table_id='coffee_table_0885', seed=0):
    example = exemplar(table_id)
    boxes = np.array(example['boxes'])
    classes = example['classes']
    supports = example['supports']
    n = len(boxes)
    generator = torch.Generator().manual_seed(seed)
    priority = torch.rand(1, n, generator=generator)
    order, new_supports = stm['support_first_order'](priority, torch.tensor([supports]), torch.ones(1, n, dtype=torch.bool))
    order, new_supports = order[0].tolist(), new_supports[0].tolist()
    plain_order = priority[0].argsort().tolist()
    for slot, support in enumerate(new_supports):  # every support comes before what rests on it
        assert support < slot and order[support] == supports[order[slot]] if support >= 0 else supports[order[slot]] == -1
    plain_position = {j: i for i, j in enumerate(plain_order)}
    broken = [(f'{classes[j]} {j}', plain_position[j] + 1, plain_position[supports[j]] + 1) for j in range(n)
              if supports[j] >= 0 and plain_position[supports[j]] > plain_position[j]]

    def level(j):
        return 0 if supports[j] < 0 else level(supports[j]) + 1

    HEIGHT_X = 3.0  # heights drawn 3 times taller, so the stack is readable
    x_low = min(b[0] - max(b[3], b[4]) / 2 for b in boxes) - 0.03
    x_high = max(b[0] + max(b[3], b[4]) / 2 for b in boxes) + 0.03
    z_top = max(b[2] + b[5] / 2 for b in boxes) * HEIGHT_X
    col_w, panel_h, top = 176, 150, 96
    width, height = col_w * (n + 1) + 20, top + panel_h + 140
    parts = [text(10, 18, f'real MesaTask table {table_id}, seen from the front (x across, height up). '
                  f'Supports: ' + ', '.join(f'{classes[j]} {j} on {classes[s]} {s}' for j, s in enumerate(supports) if s >= 0), 't', 'start')]
    parts.append(text(10, 36, 'A plain random order (sorting the random priorities) is: '
                      + ', '.join(f'{classes[j]} {j}' for j in plain_order)
                      + ('. It breaks: ' + '; '.join(f'{c} would be o_{a} but rests on o_{b}' for c, a, b in broken) if broken else '.'), 's', 'start'))
    parts.append(text(10, 52, 'support_first_order raises each priority above its support\'s, then sorts: '
                      + ', '.join(f'o_{i + 1} = {classes[j]} {j}' for i, j in enumerate(order)), 's', 'start'))
    for k in range(n + 1):
        left = 10 + k * col_w
        view = View(left, top, col_w - 14, panel_h, (x_low, x_high), (-0.02, z_top + 0.02))
        parts.append(text(left + (col_w - 14) / 2, top - 8, f'k = {k}', 't'))
        x0, y0 = view.p(x_low, 0)
        x1, _ = view.p(x_high, 0)
        parts.append(f'<line class="cond-line" x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y0:.1f}"/>')
        placed = set(order[:k])
        can_be_next = [j for j in order[k:] if supports[j] < 0 or supports[j] in placed]
        for slot, j in enumerate(order):
            b = boxes[j]
            half_x = (abs(math.cos(b[6])) * b[3] + abs(math.sin(b[6])) * b[4]) / 2
            (ax, ay), (bx, by) = view.p(b[0] - half_x, (b[2] + b[5] / 2) * HEIGHT_X), view.p(b[0] + half_x, (b[2] - b[5] / 2) * HEIGHT_X)
            cls = 'placed' if j in placed else 'missing' if j in can_be_next else 'blocked'
            parts.append(f'<rect class="{cls}" x="{ax:.1f}" y="{ay:.1f}" width="{bx - ax:.1f}" height="{by - ay:.1f}"/>')
            parts.append(text((ax + bx) / 2, (ay + by) / 2 + 4, f'o{slot + 1}', 'bl' if j in placed else 'bm'))
        y = top + panel_h + 16
        if k == n:
            parts.append(text(left + 4, y, 'class target: STOP', 's', 'start'))
        else:
            names = [classes[j] for j in can_be_next]
            parts.append(text(left + 4, y, 'can be next (support in C):', 's', 'start'))
            for row, name in enumerate(dict.fromkeys(names)):
                parts.append(text(left + 4, y + 15 + row * 14, f'{name} {names.count(name)}/{len(names)}', 's', 'start'))
            waiting = [f'o{order.index(j) + 1} {classes[j]} (on o{order.index(supports[j]) + 1})' for j in order[k:] if j not in can_be_next]
            for row, item in enumerate(waiting):
                parts.append(text(left + 4, y + 22 + (len(set(names)) + row) * 14, 'waits: ' + item, 's', 'start'))
    legend = text(10, height - 8, 'Heights drawn ×3. Solid = context (placed); dashed = can be the next target; dotted = waits for its support. '
                  'Level of each object: ' + ', '.join(f'{classes[j]} {j}: {level(j)}' for j in range(n)), 's', 'start')
    return svg(width, height, ''.join(parts) + legend, 'Support-first order on a stacked table')


# ---------------------------------------------------------------- figure: the two costs, computed
def overlap_figure():
    new = torch.tensor([[0.00, 0.00, 0.05, 0.30, 0.16, 0.10, 0.0, math.radians(20)]])
    context = torch.tensor([[[0.21, 0.10, 0.05, 0.24, 0.14, 0.10, 0.0, math.radians(-15)]]])
    depth_m = float(g['overlap_depth'](new, context).item() * XY_SCALE)
    assert abs(depth_m - float(g['placement_costs'](new, g['rectangle_outline'](torch.tensor([2.0, 2.0])), context[0])[1].item())) < 1e-6
    # the separating-axis numbers, written out as in overlap_depth
    a, b = new[0].numpy(), context[0, 0].numpy()
    axes_of = lambda box: [np.array([math.cos(box[7]), math.sin(box[7])]), np.array([-math.sin(box[7]), math.cos(box[7])])]
    axes = axes_of(a) + axes_of(b)
    rows = []
    for axis in axes:
        offset = abs(np.dot(b[:2] - a[:2], axis))
        radius = sum(abs(np.dot(axis, u)) * s / 2 for u, s in zip(axes_of(a), a[3:5])) + \
            sum(abs(np.dot(axis, u)) * s / 2 for u, s in zip(axes_of(b), b[3:5]))
        rows.append((axis, offset, radius, radius - offset))
    depth_by_hand = max(0.0, min(r[3] for r in rows))
    assert abs(depth_by_hand - depth_m) < 1e-5, (depth_by_hand, depth_m)
    best = int(np.argmin([r[3] for r in rows]))
    names = ['new box axis u₁', 'new box axis u₂', 'context axis w₁', 'context axis w₂']

    width, height = 1060, 340
    view = View(10, 30, 330, 290, (-0.25, 0.42), (-0.2, 0.32))
    parts = [text(175, 18, 'two footprints (top view)', 't')]
    parts.append(f'<polygon class="placed" points="{view.points(footprint(a))}"/>')
    parts.append(f'<polygon class="ctx" points="{view.points(footprint(b))}"/>')
    parts.append(text(*view.p(-0.05, -0.02), 'new box', 'bl'))
    parts.append(text(*view.p(0.27, 0.15), 'context', 'bl'))
    for i, (axis, *_rest) in enumerate(rows):
        p0, p1 = view.p(*(-0.22 * axis)), view.p(*(0.22 * axis))
        cls = 'axis best' if i == best else 'axis'
        parts.append(f'<line class="{cls}" x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p1[0]:.1f}" y2="{p1[1]:.1f}"/>')
    # projection intervals on each axis
    parts.append(text(700, 18, 'projections on the 4 face normals: overlap = radius − offset', 't'))
    scale = 560
    for i, (axis, offset, radius, gap) in enumerate(rows):
        y = 50 + i * 62
        ca, cb = np.dot(a[:2], axis), np.dot(b[:2], axis)
        ra = sum(abs(np.dot(axis, u)) * s / 2 for u, s in zip(axes_of(a), a[3:5]))
        rb = radius - ra
        x = lambda v: 500 + (v + 0.2) * scale
        parts.append(text(400, y + 4, names[i], 's' + (' red' if i == best else ''), 'start'))
        parts.append(f'<rect class="placed" x="{x(ca - ra):.1f}" y="{y - 10}" width="{2 * ra * scale:.1f}" height="8"/>')
        parts.append(f'<rect class="ctx" x="{x(cb - rb):.1f}" y="{y + 2}" width="{2 * rb * scale:.1f}" height="8"/>')
        lo, hi = max(ca - ra, cb - rb), min(ca + ra, cb + rb)
        if hi > lo:
            parts.append(f'<rect class="cost-fill" x="{x(lo):.1f}" y="{y - 12}" width="{(hi - lo) * scale:.1f}" height="24"/>')
        parts.append(text(x(max(ca + ra, cb + rb)) + 8, y + 4,
                          f'|Δc·a| {offset * 100:.1f}, r {radius * 100:.1f} → {gap * 100:+.1f} cm', 's' + (' red' if i == best else ''), 'start'))
    parts.append(text(400, 296, f'overlap_depth = relu(min over axes) = {depth_m * 100:.2f} cm, along {names[best]}:', 's red', 'start'))
    parts.append(text(400, 310, 'the smallest push that separates them; stack_up allows 0.5 cm.', 's red', 'start'))
    parts.append(text(400, 324, 'A negative number on any axis means that axis separates them: depth 0.', 's', 'start'))
    return svg(width, height, ''.join(parts), 'Separating-axis overlap depth'), depth_m


def boundary_figure():
    outline = g['rectangle_outline'](torch.tensor([0.8, 0.5]))
    box = torch.tensor([[0.34, 0.13, 0.05, 0.20, 0.12, 0.10, 0.0, math.radians(25)]])
    worst_m = float(g['boundary_distance'](box, outline[None]).item() * XY_SCALE)
    overhang_m = float(g['placement_costs'](box, outline, torch.zeros(0, 8))[0].item())
    assert abs(worst_m - overhang_m) < 1e-6
    corners = g['box_footprint_corners'](box)[0]
    ends = outline.roll(-1, 0)
    edges = ends - outline
    signed_area = (outline[:, 0] * ends[:, 1] - outline[:, 1] * ends[:, 0]).sum()
    normals = torch.stack([edges[:, 1], -edges[:, 0]], -1) * signed_area.sign() / edges.norm(dim=-1).clamp_min(1e-12)[:, None]
    per_corner = ((corners[:, None] - outline[None]) * normals[None]).sum(-1).amax(-1)  # signed distance of each corner
    assert abs(float(per_corner.max().clamp_min(0)) - worst_m) < 1e-6
    summed_m = float(per_corner.clamp_min(0).sum())  # Mingliang's reduction, in metres

    width, height = 1060, 300
    view = View(10, 20, 520, 270, (-0.45, 0.55), (-0.3, 0.32))
    parts = [f'<polygon class="cond-shape" points="{view.points(outline.tolist())}"/>',
             text(*view.p(-0.2, 0.0), 'table outline (64 points)', 's blue'),
             f'<polygon class="placed" points="{view.points(corners.tolist())}"/>']
    for corner, distance in zip(corners.tolist(), per_corner.tolist()):
        px, py = view.p(*corner)
        if distance > 0:
            ex, ey = view.p(0.4, corner[1]) if abs(corner[0]) - 0.4 >= abs(corner[1]) - 0.25 else view.p(corner[0], 0.25 * np.sign(corner[1]))
            parts.append(f'<line class="grad" x1="{px:.1f}" y1="{py:.1f}" x2="{ex:.1f}" y2="{ey:.1f}"/>')
        parts.append(f'<circle class="{"cost-dot" if distance > 0 else "dot"}" cx="{px:.1f}" cy="{py:.1f}" r="3.5"/>')
        parts.append(text(px + 8, py - 6, f'{distance * 100:+.1f} cm', 's red' if distance > 0 else 's', 'start'))
    x = 560
    lines = [
        ('For each corner k and outline edge i:', ''),
        ('  d_ki = (corner_k − p_i) · n_i     (n_i = outward unit normal)', ''),
        ('  d_k = max_i d_ki   (> 0: outside the table, < 0: inside)', ''),
        ('', ''),
        (f'stack_up (overhang)   = relu(max_k d_k)      = {worst_m * 100:.2f} cm', 'red'),
        ('  worst corner only; checked against 1 cm; the nudge pushes it', ''),
        (f'Mingliang (training)  = Σ_k relu(d_k)        = {summed_m * 100:.2f} cm', 'red'),
        ('  every corner outside counts; then / XY_SCALE', ''),
        ('  and hinged: relu(pred − real − 0.01)', ''),
        ('', ''),
        ('Only the worst corner and its worst edge get a gradient', ''),
        ('(max is a selection), so the push is along that edge normal.', ''),
    ]
    for row, (line, cls) in enumerate(lines):
        parts.append(text(x, 40 + row * 19, line, f'mono {cls}', 'start'))
    return svg(width, height, ''.join(parts), 'Table-bounds distance per corner'), worst_m, summed_m


# ---------------------------------------------------------------- figure: flow paths with and without the nudge
def nudge_figure(outline_index=5, context_count=24, seeds=range(20), shown_seed=0):
    scenes = pickle.load(open(HERE / 'baselines_3d/scenes.pkl', 'rb'))['scenes']
    ours = scenes[outline_index]['ours']
    table_rows = [i for i, s in enumerate(ours['supports']) if s < 0][:context_count]
    boxes = torch.tensor(ours['boxes'][table_rows], dtype=torch.float32)
    supports = torch.full((len(boxes),), -1)
    outline = g['held_out_table_outlines'][outline_index]
    surface = g['table_surface'](outline)
    class_counts = torch.bincount(boxes[:, 6].long(), minlength=g['CLASS_COUNT']).float()

    flow_source = function_source(stack_up_cells, 'flow_with_nudge')
    loop_line = '    for step in range(EULER_STEPS):\n'
    step_line = '        placements = placements + velocity / EULER_STEPS\n'
    assert flow_source.count(loop_line) == 1 and flow_source.count(step_line) == 1
    flow_source = flow_source.replace(loop_line, '    flow_steps.clear()\n    flow_steps.append(placements.clone())\n' + loop_line)
    flow_source = flow_source.replace(step_line, step_line + '        flow_steps.append(placements.detach().clone())\n')
    g['flow_steps'] = []
    exec(flow_source, g)

    def run(nudge, seed):
        g['flow_steps'].clear()
        g['place_object'](boxes, supports, surface, class_counts, g['arm_settings'](nudge=nudge), torch.Generator().manual_seed(seed))
        if not g['flow_steps']:
            return None
        steps = torch.stack(g['flow_steps'])  # 51 x 16 x 4, normalised
        final = steps[-1]
        size = g['last_size']
        candidates = g['placement_to_box'](final, size.expand(len(final), -1), g['last_class'].expand(len(final)))
        passes = g['passing_candidates'](candidates, surface, boxes, size)
        return steps, candidates, passes

    # remember the class and size the attempt drew (same for both nudges: they come before the flow)
    choose = g['choose_class_and_size']

    def remembering_choose(*args):
        object_class, size = choose(*args)
        g['last_class'], g['last_size'] = object_class, size
        return object_class, size

    g['choose_class_and_size'] = remembering_choose
    pass_counts = {0.0: [], 2.0: []}
    shown = {}
    for seed in seeds:
        for nudge in pass_counts:
            result = run(nudge, seed)
            if result is not None:
                pass_counts[nudge].append(int(result[2].sum()))
                if seed == shown_seed:
                    shown[nudge] = result
    g['choose_class_and_size'] = choose
    assert len(shown) == 2, 'pick another shown_seed: the class did not fit'

    width, height = 1100, 400
    every_xy = np.concatenate([(shown[n][0][:, :, :2] * XY_SCALE).reshape(-1, 2).numpy() for n in shown] + [outline.numpy()])
    low, high = every_xy.min(0).tolist(), every_xy.max(0).tolist()  # the noise starts can lie off the table
    parts = []
    for panel, nudge in enumerate((0.0, 2.0)):
        steps, candidates, passes = shown[nudge]
        left = 10 + panel * 545
        view = View(left, 40, 530, 350, (low[0] - 0.02, high[0] + 0.02), (low[1] - 0.02, high[1] + 0.02))
        parts.append(f'<polygon class="cond-shape" points="{view.points(outline.tolist())}"/>')
        for b in boxes.tolist():
            parts.append(f'<polygon class="ctx" points="{view.points(footprint(b))}"/>')
        xy = (steps[:, :, :2] * XY_SCALE).numpy()
        start_step = int(g['NUDGE_START'] * g['EULER_STEPS'])
        for c in range(xy.shape[1]):
            early = view.points(xy[:start_step + 1, c])
            late = view.points(xy[start_step:, c])
            parts.append(f'<polyline class="path" points="{early}"/>')
            parts.append(f'<polyline class="{"path nudged" if nudge else "path"}" points="{late}"/>')
            sx, sy = view.p(*xy[0, c])
            parts.append(f'<circle class="dot small" cx="{sx:.1f}" cy="{sy:.1f}" r="1.8"/>')
            parts.append(f'<polygon class="{"pass" if passes[c] else "fail"}" points="{view.points(footprint(candidates[c].tolist()))}"/>')
        title = 'nudge 0 (plain flow)' if not nudge else 'nudge 2 (gradient of the costs added to v for t ≥ 0.3)'
        parts.append(text(left + 265, 22, f'{title}: {int(passes.sum())} of 16 candidates pass', 't' + (' red' if nudge else '')))
    object_name = g['CLASS_NAMES'][int(g['last_class'])]
    caption = (f'Table {outline_index}, with {len(boxes)} objects already on it (grey). One attempt to add a {object_name}, '
               f'from the same 16 noise samples. Over {len(pass_counts[0.0])} seeds the passing candidates average '
               f'{np.mean(pass_counts[0.0]):.1f} of 16 without the nudge and {np.mean(pass_counts[2.0]):.1f} with it.')
    return svg(width, height, ''.join(parts), 'Flow paths with and without the nudge'), caption, pass_counts


# ---------------------------------------------------------------- hand-drawn block diagrams
TITLE_CHAR_PX, SMALL_CHAR_PX = 6.9, 5.9  # 11 px bold and 9.5 px monospace


def box_(x, y, w, h, title, *lines, cls=''):
    """A block with a title and small lines; fails if the text would not fit."""
    widest = max([len(title) * TITLE_CHAR_PX] + [len(line) * SMALL_CHAR_PX for line in lines]) + 12
    assert widest <= w and 22 + 13 * len(lines) <= h, (title, w, widest, h)
    tone = ' red' if 'cost' in cls else ' blue' if 'cond' in cls else ''
    out = [f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}"/>', text(x + w / 2, y + 16, title, 't' + tone)]
    out += [text(x + w / 2, y + 30 + 13 * i, line, 's') for i, line in enumerate(lines)]
    return ''.join(out)


def op(x, y, w, h, title, *lines, cls='op'):
    return box_(x, y, w, h, title, *lines, cls=cls)


def diamond(cx, cy, half_w, half_h, *lines, cls='decision'):
    assert max(len(line) for line in lines) * SMALL_CHAR_PX <= 1.3 * half_w, lines
    out = [f'<path class="{cls}" d="M{cx} {cy - half_h} L{cx + half_w} {cy} L{cx} {cy + half_h} L{cx - half_w} {cy} Z"/>']
    first = cy + 4 - 6.5 * (len(lines) - 1)
    out += [text(cx, first + 13 * i, line, 't red' if (i == 0 and 'cost' in cls) else 's') for i, line in enumerate(lines)]
    return ''.join(out)


def arrow(d, kind=''):
    marker = {'': 'a', 'cond': 'ab', 'grad': 'ar', 'cost': 'ar'}[kind]
    return f'<path class="{kind}" d="{d}" marker-end="url(#{marker})"/>'


def label(x, y, value, cls='l'):
    return text(x, y, value, cls)


FIG_FORWARD = svg(1250, 640, ''.join([
    text(20, 20, 'ENCODER: runs once per object', 't', 'start'),
    box_(20, 36, 170, 50, 'table outline', '(B, 64, 2) metres', cls='cond'),
    box_(20, 100, 170, 50, 'table source', '4 datasets', cls='cond'),
    box_(20, 164, 170, 64, 'placed objects', 'poses (B, N, 8)', 'classes (B, N), N ≤ 40', cls='cond'),
    box_(20, 242, 170, 50, 'next-object query', 'learned, zero init'),
    box_(220, 36, 250, 50, 'outline input', 'xy / XY_SCALE → Fourier 26', '→ Linear(26, 256)'),
    box_(220, 100, 250, 50, 'source embedding', 'Embedding(4, 256)'),
    box_(220, 164, 250, 64, 'object input', 'pose_features 44 → Linear 256', '+ class Embedding(197, 256)'),
    arrow('M190 61 H220', 'cond'), arrow('M190 125 H220', 'cond'), arrow('M190 196 H220', 'cond'),
    op(500, 70, 120, 170, 'concat', '64 + 1 + N + 1', '= 66 + N tokens', '', 'no position', 'encoding: order', 'of placed objects', 'does not matter'),
    arrow('M470 61 H560 V70'), arrow('M470 125 H500'), arrow('M470 196 H500'), arrow('M190 267 H560 V240'),
    box_(650, 86, 210, 120, 'Transformer encoder', '6 layers, d = 256', '8-head self-attention', 'FFN 1024, pre-norm',
         'padding masks empty slots', 'final LayerNorm'),
    text(866, 84, '× 6', 't', 'start'),
    arrow('M620 146 H650'),
    box_(890, 110, 150, 72, 'scene', '(B, 66 + N, 256)', 'memory for the', 'decoder'),
    arrow('M860 146 H890'),
    op(890, 24, 150, 50, 'take query', 'scene[:, −1]'),
    box_(1070, 20, 160, 66, 'class head', 'Linear(256, 198)', '197 classes', '+ STOP'),
    arrow('M965 110 V74'), arrow('M1040 49 H1070'),

    text(20, 340, 'FLOW DECODER: runs once per Euler step, t = 0, 0.02, …, 0.98', 't', 'start'),
    box_(20, 356, 170, 54, 'noisy placement x_t', '(B, 4): x, y / XY_SCALE,', 'cos 2ψ, sin 2ψ'),
    box_(20, 424, 170, 46, 'class c', 'from the class head', cls='cond'),
    box_(20, 484, 170, 46, 'size s', 'from the size bank', cls='cond'),
    box_(20, 544, 170, 46, 'flow time t', '0 → 1', cls='cond'),
    box_(220, 356, 250, 54, 'placement input', 'Fourier(xy) 26 + yaw 2', '→ Linear(28, 256)'),
    box_(220, 424, 250, 46, 'class embedding', 'shared with the encoder'),
    box_(220, 484, 250, 46, 'size input', 'log size → Linear(3, 256)'),
    box_(220, 544, 250, 46, 'time MLP', 'sin/cos 64 → Linear-GELU-Linear'),
    arrow('M190 383 H220'), arrow('M190 447 H220', 'cond'), arrow('M190 507 H220', 'cond'), arrow('M190 567 H220', 'cond'),
    op(500, 356, 120, 234, 'sum', '', '', '', '', 'query token', '(B, 1, 256)'),
    arrow('M470 383 H500'), arrow('M470 447 H500'), arrow('M470 507 H500'), arrow('M470 567 H500'),
    box_(650, 410, 210, 120, 'Transformer decoder', '4 layers, d = 256', 'self-attention (1 token)', 'cross-attention to scene',
         'FFN 1024, pre-norm', 'final LayerNorm'),
    text(866, 408, '× 4', 't', 'start'),
    arrow('M620 470 H650'),
    arrow('M965 182 V300 H755 V410', 'cond'), label(860, 296, 'keys and values: scene, padding mask', 'l blue'),
    box_(890, 436, 150, 68, 'velocity head', 'Linear(256, 4)', 'v̂ over x, y,', 'cos 2ψ, sin 2ψ'),
    arrow('M860 470 H890'),
    op(1070, 410, 165, 120, 'Euler step', 'x ← x + v̂ / 50', 't ← t + 1/50', 'at t = 1:', 'placement_to_box,', 'z = h / 2, size = s'),
    arrow('M1040 470 H1070'),
    arrow('M1152 530 V620 H8 V383 H20'), label(600, 616, 'repeat 50 times: x becomes the next x_t'),
]), 'v5 TableModel forward pass')

FIG_TRAINING = svg(1250, 660, ''.join([
    box_(20, 30, 170, 56, 'real table', 'outline + n objects', '37,386 tables, 1 pool', cls='cond'),
    box_(220, 30, 150, 56, 'augment', 'random x, y flips'),
    box_(400, 30, 160, 56, 'shuffle', 'uniform random order', 'o_1, o_2, …, o_n'),
    box_(590, 30, 170, 56, 'cut', 'k ~ U{0, …, n}', 'k = n → STOP'),
    arrow('M190 58 H220'), arrow('M370 58 H400'), arrow('M560 58 H590'),
    box_(590, 120, 170, 50, 'context C', 'o_1 … o_k, clean', cls='cond'),
    arrow('M675 86 V120'),
    box_(800, 24, 250, 82, 'missing o_k+1 … o_n', 'class target: mix of their', 'classes (STOP if none)', 'pose target x₁: one of them,', 'chosen at random'),
    arrow('M760 58 H800'),
    box_(1080, 120, 150, 46, 'noise ε ~ N(0, I₄)', ''),
    op(840, 200, 210, 56, 'x_t = (1 − t) ε + t x₁', 'straight-line path'),
    arrow('M925 106 V200'), label(937, 156, 'x₁', 'l'),
    arrow('M1155 166 V228 H1050'),
    box_(1080, 290, 150, 46, 't ~ U(0, 1)', '', cls='cond'),
    arrow('M1155 290 V256', 'cond'),
    f'<rect x="400" y="230" width="410" height="120" style="stroke-width:2"/>',
    text(605, 254, 'f_θ = v5 TableModel (figure 1)', 't'),
    text(605, 272, 'encoder → class head; decoder → velocity', 's'),
    text(605, 288, 'teacher forcing: the decoder gets the', 's'),
    text(605, 302, 'true class c* and size s* of x₁', 's'),
    arrow('M675 170 V230', 'cond'),
    arrow('M105 86 V290 H400', 'cond'), label(250, 284, 'outline, source', 'l blue'),
    arrow('M945 256 V300 H810'), label(880, 294, 'x_t'),
    arrow('M1080 320 H810', 'cond'), label(940, 330, 't, c*, s*', 'l blue'),
    box_(420, 390, 170, 46, 'class logits', '198 = 197 + STOP'),
    box_(620, 390, 170, 46, 'velocity v̂', '4 numbers'),
    arrow('M505 350 V390'), arrow('M705 350 V390'),
    box_(420, 470, 170, 70, 'soft cross-entropy', '− Σ_c mix_c log p_c', 'target: missing mix', 'all examples', cls='cost'),
    box_(620, 470, 170, 70, 'velocity MSE', '‖v̂ − (x₁ − ε)‖²', 'target: x₁ − ε', 'unfinished tables', cls='cost'),
    arrow('M505 436 V470', 'cost'), arrow('M705 436 V470', 'cost'),
    box_(505, 570, 200, 60, 'L = CE + MSE', 'weights 1 : 1', 'AdamW 2e−4, EMA 0.999', cls='cost'),
    arrow('M505 540 V555 H560 V570', 'cost'), arrow('M705 540 V555 H650 V570', 'cost'),
    arrow('M505 600 H360 V330 H400', 'grad'), label(330, 470, '∂L/∂θ', 'l red'), label(330, 484, 'backprop', 'l red'),
    f'<rect class="cost dashed" x="850" y="380" width="380" height="180"/>',
    text(1040, 400, 'Mingliang\'s geometry losses', 't red'),
    text(1040, 414, '(commit 1d9ebff; not used to train v5)', 's red'),
    text(1040, 434, 'x̂₁ = x_t + (1 − t) v̂ → box (true size, class)', 's'),
    text(1040, 450, 'overlap = Σ_j relu(d(x̂₁, o_j) − d(x₁, o_j) − 0.01)', 's'),
    text(1040, 466, 'bounds = relu(B(x̂₁) − B(x₁) − 0.01)', 's'),
    text(1040, 482, 'd = SAT depth / short side; B = Σ corners out', 's'),
    text(1040, 498, 'only unfinished tables with t ≥ 0.5', 's'),
    text(1040, 514, 'L += w₀ · overlap + w₁ · bounds', 's'),
    text(1040, 530, 'sweep: 4k fine-tune steps, t ≥ 0.75, w = 0.1 … 3', 's'),
    text(1040, 546, 'gradient flows back through v̂ into θ', 's'),
    arrow('M790 413 H850', 'cost'), label(820, 407, 'v̂', 'l red'),
    arrow('M1040 560 V600 H705', 'cost'), label(880, 594, 'w₀ · overlap + w₁ · bounds', 'l red'),
]), 'v5 training step')

FIG_SAMPLING = svg(1250, 800, ''.join([
    box_(20, 30, 150, 56, 'table outline', 'held-out table', cls='cond'),
    box_(200, 30, 170, 56, 'surfaces', 'start: [table]', 'flat tops added'),
    box_(400, 24, 230, 70, 'choose surface', 'open = < 12 failures in a row', 'table first, then the', 'largest open flat top'),
    box_(660, 24, 240, 70, 'context', 'objects on this surface, in', 'its frame; ≤ 10 nearest', 'the emptiest spot', cls='cond'),
    box_(930, 24, 140, 70, 'encoder', 'figure 1', 'source TO-Scene'),
    box_(1100, 24, 130, 70, 'class head', 'logits (198)'),
    arrow('M170 58 H200', 'cond'), arrow('M370 58 H400'), arrow('M630 58 H660'), arrow('M900 58 H930', 'cond'), arrow('M1070 58 H1100'),
    op(760, 124, 300, 70, 'adjust logits', 'STOP = −∞ (stop by count/failures)', '+ 3 · flat · min(cover / 0.3, 1)', '− 0.25 · copies already (not flat)'),
    arrow('M1165 94 V159 H1060'),
    box_(400, 124, 300, 70, 'class + size', 'c ~ softmax(logits); size = a', 'random real box of class c;', 'up to 12 tries until it fits', cls='cond'),
    arrow('M760 159 H700'),

    f'<rect x="20" y="230" width="1210" height="290" style="fill:none;stroke-width:2"/>',
    text(32, 250, 'INNER LOOP: 16 candidates in parallel, 50 Euler steps', 't', 'start'),
    box_(40, 270, 160, 56, 'x₀ ~ N(0, I₄)', '16 × 4 placements'),
    box_(240, 270, 200, 56, 'decoder', 'v̂ = v_θ(x, t; scene, c, s)'),
    arrow('M200 298 H240'), arrow('M550 194 V214 H340 V270', 'cond'), label(445, 210, 'scene, c, s, t', 'l blue'),
    diamond(540, 298, 62, 28, 't ≥ 0.3 ?'),
    arrow('M440 298 H478'),
    op(640, 262, 200, 72, 'one-step endpoint', 'x̂₁ = x + (1 − t) v̂', 'box: z = h/2, size s,', 'ψ = atan2(sin, cos)/2'),
    arrow('M602 298 H640'), label(621, 292, 'yes'),
    box_(870, 254, 345, 90, 'placement cost (Mingliang, adapted)', 'overhang = relu(max corner outside)',
         'overlap_j = relu(min_a r_a − |Δc·a|) · [z meet]', 'vs all boxes in this frame, +1 mm lift',
         'cost = (Σ overhang + Σ overlap) / XY_SCALE', cls='cost'),
    arrow('M840 298 H870', 'cost'),
    arrow('M1042 344 V390 H740 V420', 'grad'), label(890, 386, '∂cost / ∂x̂₁ (autograd; weights frozen)', 'l red'),
    op(640, 420, 200, 56, 'v ← v̂ − 2 ∂cost/∂x̂₁', 'nudge strength λ = 2'),
    op(240, 420, 200, 56, 'x ← x + v / 50', 't ← t + 1/50'),
    arrow('M640 448 H440'),
    arrow('M540 326 V380 H420 V420'), label(480, 374, 'no: v = v̂'),
    arrow('M300 420 V326'), label(300, 375, '50 ×', 'l'),
    box_(40, 420, 160, 56, '16 boxes', 'placement_to_box'),
    arrow('M240 448 H200'), label(220, 442, 'done'),

    diamond(400, 590, 200, 46, 'accept check', 'overhang ≤ 1 cm; on stacks', 'max(1 cm, 15% short side)', 'every overlap ≤ 0.5 cm', cls='decision cost'),
    arrow('M120 476 V590 H200', 'cost'), label(140, 584, 'same costs', 'l red'),
    box_(680, 556, 220, 70, 'add first passing', 'candidate (not the best)', 'support = surface owner', 'level = surface level'),
    arrow('M600 590 H680'), label(640, 584, 'some pass'),
    diamond(1060, 590, 110, 40, 'flat class and', 'sides ≥ 8 cm?'),
    arrow('M900 590 H950'),
    arrow('M1170 590 H1242 V10 H285 V30'), label(1180, 572, 'yes: top_surface', 'l'), label(1180, 612, '→ new surface,', 'l'), label(1180, 625, 'level + 1', 'l'),
    arrow('M1060 630 V690 H10 V108 H515 V94'), label(780, 686, 'no: next object (stop at 100 objects or when no surface is open)'),
    f'<path d="M400 636 V690"/>', label(400, 706, 'none pass or no size fits: this surface failures + 1'),
    box_(940, 720, 290, 60, 'after the loop: physics check', 'MuJoCo 2 s, density 500, friction', '0.6; stayed put = moved < 2 cm'),
]), 'Sampling one table with flow, nudge 2 and stacking')

FIG_STACK_MODEL = svg(1250, 520, ''.join([
    text(20, 18, 'Same blocks as v5 unless drawn with a thick outline (new in StackTableModel).', 's', 'start'),
    box_(20, 36, 170, 46, 'table outline', '(B, 64, 2)', cls='cond'),
    box_(20, 94, 170, 46, 'table source', '4 datasets', cls='cond'),
    box_(20, 152, 170, 58, 'table type', '6 MesaTask types', '+ unknown (10% hidden)', cls='cond thick'),
    box_(20, 222, 170, 58, 'placed objects', 'poses + classes, in', 'support-first order', cls='cond'),
    op(220, 40, 110, 240, 'embed,', 'concat', '', '64 + 1 + 1', '+ N + 1', 'tokens'),
    arrow('M190 59 H220', 'cond'), arrow('M190 117 H220', 'cond'), arrow('M190 181 H220', 'cond'), arrow('M190 251 H220', 'cond'),
    box_(360, 110, 150, 100, 'encoder', '6 layers, as v5'),
    arrow('M330 160 H360'),
    box_(560, 24, 150, 50, 'class head', '198 logits'),
    arrow('M510 130 H535 V49 H560'),
    box_(560, 110, 220, 66, 'support tokens', '[table_support (learned),', 'encoded placed tokens]', cls='thick'),
    arrow('M510 150 H560'),
    box_(560, 200, 220, 66, 'support query', 'MLP(query token', '+ class emb + size emb)', cls='thick'),
    arrow('M510 190 H535 V233 H560'),
    box_(820, 140, 200, 80, 'support pointer', 'key(tokens) · query / √256', '1 + N columns:', 'column 0 = the table', cls='thick'),
    arrow('M780 143 H820'), arrow('M780 233 H800 V200 H820'),
    box_(1050, 110, 180, 58, 'support CE (train)', 'vs the true support', 'unfinished tables', cls='cost'),
    box_(1050, 190, 180, 58, 'sample (generate)', 'support ~ softmax'),
    arrow('M1020 160 H1050', 'cost'), arrow('M1020 205 H1050'),
    box_(560, 330, 220, 96, 'decoder query', 'placement + size + time', '+ class embedding', '+ support_input(chosen', 'support token)', cls='thick'),
    arrow('M1140 248 V295 H670 V330'), label(900, 289, 'chosen support token'),
    box_(820, 340, 200, 80, 'decoder × 4 → v̂', 'placement = offset from', 'the support centre;', 'z = support top + h/2', cls='thick'),
    arrow('M780 378 H820'),
    box_(1050, 350, 180, 58, 'velocity MSE', 'as v5', cls='cost'),
    arrow('M1020 378 H1050', 'cost'),
    text(20, 470, 'Training: L = class CE (mix over missing objects whose support is placed) + support CE + velocity MSE. '
         'No geometry losses.', 's', 'start'),
    text(20, 488, 'Generation: STOP can be sampled; support sampled from the pointer; 8 candidates, plain flow (no nudge); '
         'keep the one with the least corners-off-support share + overlap fraction.', 's', 'start'),
]), 'StackTableModel additions')

# ---------------------------------------------------------------- build the page
shuffle_svg = v5_shuffle_figure()
support_svg = support_first_figure()
overlap_svg, overlap_cm = overlap_figure()
boundary_svg, worst_m, summed_m = boundary_figure()
nudge_svg, nudge_caption, pass_counts = nudge_figure()

sweep = [('baseline', 0.0, 0.112, 0.106, 0.185), ('both 0.1', 0.1, 0.110, 0.102, 0.175), ('both 0.3', 0.3, 0.107, 0.096, 0.181),
         ('both 1', 1.0, 0.104, 0.098, 0.176), ('both 3', 3.0, 0.090, 0.105, 0.180)]
sweep_rows = ''.join(f'<tr><td>{a}</td><td class="n">{w:g}</td><td class="n">{o:.3f}</td><td class="n">{b:.3f}</td><td class="n">{c:.3f}</td></tr>'
                     for a, w, o, b, c in sweep)


def code(source):
    return f'<pre>{html.escape(source)}</pre>'


constants = [('CANDIDATES', g['CANDIDATES'], 'flow samples per attempt'), ('EULER_STEPS', g['EULER_STEPS'], 'steps from t = 0 to 1'),
             ('NUDGE_START', g['NUDGE_START'], 'nudge only for t ≥ this'), ('nudge strength', 2.0, 'the "flow, nudge 2" arm'),
             ('OVERHANG_LIMIT_M', g['OVERHANG_LIMIT_M'], 'table; stacks allow max(this, 15% of the short side)'),
             ('OVERLAP_LIMIT_M', g['OVERLAP_LIMIT_M'], 'per pair'), ('NEAREST_CONTEXT', g['NEAREST_CONTEXT'], 'objects shown to the model'),
             ('MAX_FAILURES', g['MAX_FAILURES'], 'failures in a row that close a surface'), ('SIZE_TRIES', g['SIZE_TRIES'], 'class + size draws'),
             ('FLAT_BONUS', g['FLAT_BONUS'], 'logit bonus for flat classes, scaled by coverage / 0.3'),
             ('VARIETY_PENALTY', g['VARIETY_PENALTY'], 'logit drop per copy already placed'),
             ('MIN_SURFACE_SIDE', g['MIN_SURFACE_SIDE'], 'm, smallest flat top that becomes a surface'),
             ('XY_SCALE', round(XY_SCALE, 4), 'm, std of training object xy')]
constant_rows = ''.join(f'<tr><td><code>{n}</code></td><td class="n">{v}</td><td>{d}</td></tr>' for n, v, d in constants)

page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Table model: architecture, costs and sampling</title>
<script>window.MathJax = {{ tex: {{ inlineMath: [['\\\\(', '\\\\)']] }}, svg: {{ fontCache: 'global' }} }};</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js" async></script>
<style>
  :root {{ --fg:#000; --quiet:#555; --red:{RED}; --blue:{BLUE}; color-scheme: light; }}
  body {{ background:#fff; color:var(--fg); font:15px/1.6 -apple-system, "Helvetica Neue", Arial, sans-serif; padding:32px 16px 64px; }}
  main {{ max-width:1180px; margin:0 auto; display:grid; gap:26px; }}
  .prose {{ max-width:76ch; }}
  h1 {{ font-size:26px; margin:0; }}
  h2 {{ font-size:19px; margin:0 0 8px; border-bottom:1px solid #000; padding-bottom:4px; }}
  h3 {{ font-size:15px; margin:14px 0 4px; }}
  p {{ margin:0 0 10px; }}
  code, pre {{ font:12px ui-monospace, Menlo, monospace; }}
  pre {{ background:#f6f6f6; border:1px solid #ddd; padding:10px 12px; overflow-x:auto; line-height:1.45; margin:6px 0 12px; }}
  .note {{ color:var(--quiet); font-size:13px; }}
  .scroll {{ overflow-x:auto; border:1px solid #000; }}
  svg.d {{ display:block; width:100%; height:auto; }}
  svg.d text {{ font:11px ui-monospace, Menlo, monospace; fill:#000; }}
  svg.d text.s {{ font-size:9.5px; fill:#444; }}
  svg.d text.t {{ font-weight:600; }}
  svg.d text.l {{ font-size:9.5px; fill:#444; paint-order:stroke; stroke:#fff; stroke-width:3px; text-anchor:middle; }}
  svg.d text.mono {{ font-size:11.5px; }}
  svg.d text.red, svg.d text.l.red {{ fill:var(--red); }}
  svg.d text.blue, svg.d text.l.blue {{ fill:var(--blue); }}
  svg.d text.bl {{ font-size:9px; font-weight:600; fill:#000; text-anchor:middle; }}
  svg.d text.bm {{ font-size:9px; fill:#777; text-anchor:middle; }}
  svg.d rect, svg.d circle {{ fill:#fff; stroke:#000; stroke-width:1; }}
  svg.d rect.op {{ fill:#ececec; }}
  svg.d rect.cond {{ stroke:var(--blue); fill:#eef3fa; stroke-width:1.4; }}
  svg.d rect.cost {{ stroke:var(--red); fill:#fbeeed; stroke-width:1.4; }}
  svg.d rect.cost.dashed {{ fill:#fff; stroke-dasharray:6 4; }}
  svg.d rect.thick {{ stroke-width:2.6; }}
  svg.d path {{ fill:none; stroke:#000; stroke-width:1; }}
  svg.d path.cond {{ stroke:var(--blue); stroke-dasharray:2 3; }}
  svg.d path.cost {{ stroke:var(--red); }}
  svg.d path.grad {{ stroke:var(--red); stroke-dasharray:6 4; stroke-width:1.4; }}
  svg.d path.decision {{ fill:#fff; stroke:#000; }}
  svg.d path.decision.cost {{ stroke:var(--red); fill:#fbeeed; stroke-width:1.4; }}
  svg.d polygon.cond-shape {{ fill:#f5f8fc; stroke:var(--blue); stroke-width:1.4; }}
  svg.d line.cond-line {{ stroke:var(--blue); stroke-width:2; }}
  svg.d polygon.placed, svg.d rect.placed {{ fill:#d9d9d9; stroke:#000; stroke-width:1.2; }}
  svg.d polygon.missing, svg.d rect.missing {{ fill:#fff; stroke:#888; stroke-dasharray:4 3; }}
  svg.d rect.blocked {{ fill:#fff; stroke:#bbb; stroke-dasharray:1 3; }}
  svg.d polygon.pose-target {{ fill:#fff; stroke:#000; stroke-width:2.2; stroke-dasharray:5 3; }}
  svg.d polygon.ctx, svg.d rect.ctx {{ fill:#ececec; stroke:#999; }}
  svg.d rect.bar {{ fill:#000; stroke:none; }}
  svg.d rect.cost-fill {{ fill:rgba(179,38,30,.18); stroke:var(--red); stroke-width:1; }}
  svg.d line.axis {{ stroke:#999; stroke-dasharray:3 3; }}
  svg.d line.axis.best {{ stroke:var(--red); stroke-width:1.6; stroke-dasharray:none; }}
  svg.d line.grad {{ stroke:var(--red); stroke-width:1.6; }}
  svg.d circle.dot {{ fill:#000; stroke:none; }} svg.d circle.cost-dot {{ fill:var(--red); stroke:none; }}
  svg.d circle.small {{ fill:#777; }}
  svg.d polyline.path {{ fill:none; stroke:#000; stroke-width:.7; opacity:.55; }}
  svg.d polyline.path.nudged {{ stroke:var(--red); opacity:.8; }}
  svg.d polygon.pass {{ fill:none; stroke:#000; stroke-width:1.6; }}
  svg.d polygon.fail {{ fill:none; stroke:#999; stroke-dasharray:3 2; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:6px 22px; font-size:12px; color:var(--quiet); margin-top:6px; }}
  .k-red {{ color:var(--red); font-weight:600; }} .k-blue {{ color:var(--blue); font-weight:600; }}
  table {{ border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }}
  th, td {{ border-bottom:1px solid #ccc; padding:4px 14px 4px 0; text-align:left; vertical-align:top; }}
  td.n {{ text-align:right; }}
  .cols {{ display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:18px; }}
  figure {{ margin:0; }} figcaption {{ font-size:12px; color:var(--quiet); margin-top:4px; }}
  img {{ max-width:100%; border:1px solid #ccc; }}
  @media (max-width:760px) {{ .cols {{ grid-template-columns:1fr; }} }}
</style></head>
<body><main>

<header class="prose">
  <h1>Filling and stacking a table: the model, its costs and how it samples</h1>
  <p class="note"><code>kevin_experiments/stack_up/stack_up.ipynb</code> · v5 checkpoint <code>object_ar/runs/v5/table_model.pt</code> ·
  <code>stack_up/stack_table_model.ipynb</code> · collision and bounds costs from Mingliang Tang (commit <code>1d9ebff</code>, branch <code>mt_dev</code>)</p>
  <p>The model fills a table one object at a time. Each step it picks a class, takes a real size for it, and moves 16 random
  placements to their spots with flow matching. During that flow, the gradient of a collision and table-bounds cost pushes each
  placement away from other objects and the table edge. A flat object's top becomes a new small table, so the same model also
  stacks. All diagrams use one colour key:</p>
  <div class="legend"><span>black outline = forward blocks (network layers and operations); grey fill = an operation</span>
  <span class="k-red">red = cost functions, and gradient / backprop arrows (dashed)</span>
  <span class="k-blue">blue = conditioning (table, source, placed objects, class, size, time)</span></div>
</header>

<section class="prose">
  <h2>1. What one object is</h2>
  <p>A box is 8 numbers: centre \\(x, y, z\\), size \\(s_x, s_y, s_z\\) (long side along x), class, yaw \\(\\psi\\).
  The model reads placed objects as an 8-number <b>pose</b>, \\([x, y]/\\text{{XY\\_SCALE}},\\ (z-\\mu_z)/\\sigma_z\\), normalised log sizes, \\(\\cos 2\\psi, \\sin 2\\psi\\),
  and generates only a 4-number <b>placement</b> \\([x, y]/\\text{{XY\\_SCALE}}, \\cos 2\\psi, \\sin 2\\psi\\). Doubling the yaw makes a box turned by 180° the
  same box. The class comes from the class head, the size from a <b>size bank</b> of real training boxes of that class, and
  \\(z = s_z/2\\) above the surface the object stands on, so nothing floats.</p>
</section>

<section>
  <h2>2. v5 TableModel: forward pass</h2>
  <p class="prose">9.17 M parameters. The encoder turns the table and the placed objects into tokens and runs once per object. The
  class head reads the extra query token. The flow decoder takes the noisy placement plus the class, size and time and cross-attends to
  the encoded scene; it runs once per Euler step. Weights are frozen at sampling.</p>
  {FIG_FORWARD}
</section>

<section>
  <h2>3. Training: shuffle, cut, flow matching</h2>
  <p class="prose">One example per table per step, 256 tables per step, drawn uniformly from one pool of four datasets (TO-Scene,
  InternScenes scans and generated, MesaTask; stacked objects removed). The objects are put in a <b>uniform random order</b>
  \\(o_1,\\dots,o_n\\) and cut at a random \\(k\\): the first \\(k\\) are the context, the rest are "missing". The class head learns the
  <b>mix of all missing classes</b> (STOP when nothing is missing), and the decoder learns to move noise to <b>one missing object chosen at
  random</b>, not necessarily \\(o_{{k+1}}\\). So the model never learns an order, only "what else belongs here".</p>
  {FIG_TRAINING}
  <div class="prose" style="margin-top:10px">
  \\[ x_t=(1-t)\\,\\varepsilon+t\\,x_1,\\qquad \\mathcal L = -\\sum_c m_c \\log p_\\theta(c\\mid y, C) \\;+\\; \\big\\lVert v_\\theta(x_t,t;\\,y,C,c^*,s^*)-(x_1-\\varepsilon)\\big\\rVert^2 \\]
  <p>AdamW, learning rate 2·10⁻⁴, cosine to 10⁻⁵, EMA 0.999; the kept checkpoint is step 9,000 (lowest validation class + pose loss).</p>
  </div>
  <h3>The shuffle and removal on a real table</h3>
  {shuffle_svg}
  <p class="note">Solid = context \\(C\\) (placed); dashed grey = missing; bold dashed = the pose target \\(x_1\\) drawn for that
  example. With \\(n\\) objects one table gives \\(n!\\,(n+1)\\) different examples, and random flips double each axis.</p>
</section>

<section>
  <h2>4. The collision and table-bounds costs (Mingliang Tang)</h2>
  <div class="prose">
  <p>Both costs work on a box's footprint, the rectangle it covers seen from above, and are differentiable, so their gradient can move
  a placement. Mingliang wrote them as training losses; stack_up reuses the same geometry at sampling time.</p>
  <h3>Collision: separating-axis penetration depth</h3>
  <p>Two rectangles overlap unless some face normal separates them. For each of the 4 face normals \\(a\\) (2 per box), project both
  boxes: their centres are \\(|\\Delta c\\cdot a|\\) apart and their projected half-widths add up to
  \\(r_a=\\sum_i |a\\cdot u_i|\\,s_i/2+\\sum_i |a\\cdot w_i|\\,s'_i/2\\). Then</p>
  \\[ \\text{{depth}} = \\operatorname{{relu}}\\Big(\\min_a\\ (r_a-|\\Delta c\\cdot a|)\\Big)\\cdot \\mathbb 1\\big[\\,|z-z'|<(h+h')/2\\,\\big], \\]
  <p>the shortest push along a face normal that separates them. The height test means boxes on different levels never collide.</p>
  </div>
  {overlap_svg}
  <div class="prose" style="margin-top:14px">
  <h3>Table bounds: how far the worst corner sticks out</h3>
  <p>The table outline has 64 points \\(p_i\\) with outward unit normals \\(n_i\\) (the sign of the polygon's area fixes "outward" for
  either winding). A corner's distance past edge \\(i\\) is \\((\\text{{corner}}-p_i)\\cdot n_i\\); the maximum over edges is its signed
  distance to a convex outline, positive outside.</p>
  </div>
  {boundary_svg}
  <div class="prose" style="margin-top:14px">
  <h3>Mingliang's version, as training losses (<code>1d9ebff</code>)</h3>
  <p>The predicted box is the one-step estimate of where the flow ends, \\(\\hat x_1=x_t+(1-t)\\,\\hat v\\), with the true size and class.
  Overlap depth is divided by the shorter side of the pair (a fraction, not metres), bounds sum every corner outside. Both are
  <b>hinged against the real box</b>, \\(\\operatorname{{relu}}(\\text{{pred}}-\\text{{real}}-0.01)\\), so a real table that already overlaps is not punished,
  and both only count for unfinished tables with \\(t\\ge 0.5\\), where \\(\\hat x_1\\) is a usable guess. The total is
  \\(\\mathcal L_{{class}}+\\mathcal L_{{pose}}+w_0\\,\\mathcal L_{{overlap}}+w_1\\,\\mathcal L_{{bounds}}\\), and the gradient flows back through \\(\\hat v\\) into the weights.</p>
  </div>
  {code(chr(10).join(mingliang_source[n] for n in MINGLIANG_NAMES))}
  <p class="prose">Where it enters <code>training_losses</code>:</p>
  {code(mingliang_source['training_losses'])}
  <div class="prose">
  <p><b>Was it used?</b> Not in v5: v5 was trained the day before this commit with class + pose loss only. The later loss sweep
  (<code>table-loss-sweep-part1</code>) pre-trained 12k steps, then fine-tuned 4k steps with the losses from \\(t\\ge 0.75\\). On 512
  generated validation tables:</p>
  <table><tr><th>arm</th><th>w₀ = w₁</th><th>pair overlap</th><th>off table</th><th>class mix TV</th></tr>{sweep_rows}</table>
  <p class="note">Weight 3 cut pair overlap from 0.112 to 0.090 without hurting the class mix; off-table barely moved. The sampling-time
  version below is what the stacking results use.</p>
  <h3>stack_up's version, as sampling-time costs</h3>
  <p>The same two functions with two changes: overlap is in metres (times <code>XY_SCALE</code>), not a fraction, and bounds take the
  <b>worst corner</b> instead of the sum, so both read directly against the limits (1 cm overhang, 5 mm overlap). <code>placement_costs</code>
  lifts the candidate by 1 mm so resting on its support does not count as overlap. They are used twice: as the <b>nudge</b> inside the
  flow and as the <b>accept check</b> after it (section 5).</p>
  </div>
  {code(chr(10).join(stack_up_source[n] for n in ('overlap_depth', 'boundary_distance', 'placement_costs')))}
</section>

<section>
  <h2>5. Sampling a table</h2>
  {FIG_SAMPLING}
  <div class="prose" style="margin-top:12px">
  <p>The nudge is guidance, not training: the cost is evaluated at the predicted end point \\(\\hat x_1\\) and its gradient is added to the
  velocity, \\(v \\leftarrow \\hat v-\\lambda\\,\\nabla_{{\\hat x_1}}\\,\\text{{cost}}(\\hat x_1)\\), \\(\\lambda=2\\), for \\(t\\ge 0.3\\) only. Early on \\(\\hat x_1\\)
  is a poor guess, so the model alone decides the rough spot. Dividing the cost by <code>XY_SCALE</code> cancels the scale inside
  <code>placement_to_box</code>, so each active term pushes with about unit strength in placement units: at most 2/50 per step.
  Each candidate's cost depends only on itself, so one backward pass gives all 16 gradients.</p>
  </div>
  {code(stack_up_source['flow_with_nudge'])}
  {code(stack_up_source['passing_candidates'])}
  <h3>The nudge, run on a real table</h3>
  {nudge_svg}
  <p class="note">{html.escape(nudge_caption)} Black lines: the flow paths of the 16 candidates from their noise start (dots);
  <span class="k-red">red</span>: the part after \\(t = 0.3\\) where the nudge acts; it zigzags because each active cost term pushes by a fixed amount every step and flips once the box clears. Solid outlines pass the accept check, dashed fail it.</p>
  <h3>Constants</h3>
  <table><tr><th>name</th><th>value</th><th>meaning</th></tr>{constant_rows}</table>
  <h3 style="margin-top:18px">Result</h3>
  <figure><img src="baselines_3d_table_7.gif" alt="Our model, KNN and LayoutGPT on table 7"><figcaption>Table 7 filled by this
  process (left), next to the KNN and LayoutGPT baselines. More in <a href="baselines_report.html">baselines_report.html</a>.</figcaption></figure>
</section>

<section>
  <h2>6. StackTableModel: learning what rests on what</h2>
  <p class="prose">A newer model trained with MesaTask's stacked objects kept. Instead of turning flat tops into small tables at
  sampling, it learns the support: a pointer head picks the table or one placed object, and the placement is an offset from that
  support's centre, with \\(z\\) = support top + half the height. stack_up does not load it yet.</p>
  {FIG_STACK_MODEL}
  <h3>Support-first order</h3>
  <p class="prose">A plain random order can list a book before the book it rests on, so the context would hold an object with nothing
  under it. <code>support_first_order</code> keeps the order random but raises each object's priority above its support's
  (repeated until nothing changes), so every support comes first. The class target is then the mix over missing objects whose
  support is already placed.</p>
  {support_svg}
  {code(function_source(stack_model_cells, 'support_first_order'))}
</section>

<section class="prose">
  <h2>7. What is used where</h2>
  <table>
  <tr><th></th><th>v5 + stack_up (all results here)</th><th>StackTableModel</th></tr>
  <tr><td>training order</td><td>uniform shuffle, cut at k</td><td>support-first shuffle, cut at k</td></tr>
  <tr><td>training data</td><td>stacked objects removed</td><td>MesaTask stacks kept</td></tr>
  <tr><td>geometry losses in training</td><td>no (only the later sweep)</td><td>no</td></tr>
  <tr><td>costs at sampling</td><td>nudge (λ = 2, t ≥ 0.3) + accept check</td><td>pick the least-violating of 8</td></tr>
  <tr><td>stacking</td><td>flat tops become new surfaces</td><td>support pointer head</td></tr>
  <tr><td>stopping</td><td>STOP masked; 100 objects or all surfaces fail 12×</td><td>STOP sampled</td></tr>
  </table>
</section>

</main></body></html>
'''
out = RESULTS / 'model_report.html'
out.write_text(page)
print('wrote', out, f'({len(page) // 1024} KB); overlap {overlap_cm * 100:.2f} cm, worst corner {worst_m * 100:.2f} cm, '
      f'sum {summed_m * 100:.2f} cm; nudge passes {pass_counts}')
