"""Draw the model diagram (Fig. 2) and its parts (Steps 3, 4, 6) as inline SVG, with a hover tip per block.

    python final_deliverables/report/make_diagram.py   # rewrites the diagram SVGs inside index.html

Every block carries data-t (one sentence) and data-m (its math, LaTeX); index.html shows them on hover.
Sizes are those of grant_experiments/src/tablefill/model.py and the trained run: width 256, 8 heads of 32,
FFN 1024 (ReLU), 6 encoder and 4 decoder layers, 197 classes (+ stop), 64 outline points.
Routing: no two wires cross (encoder residuals on the right, decoder residuals on the left, K, V enter
cross-attention from the right, and the two head outputs reach the decoder's leftmost inputs from below).
"""
import html
import math
from math import exp
import re
from pathlib import Path

PAGE = Path(__file__).resolve().parent / 'index.html'


TEX = [('X̃', r'\tilde X'), ('ỹ', r'\tilde y'), ('σ²', r'\sigma^2'), ('₅₀', '_{50}'), ('⁽⁴⁾', '^{(4)}'), ('b̃', r'\tilde b'), ('μ', r'\mu '), ('σ', r'\sigma '),
       ('ε', r'\epsilon '), ('γ', r'\gamma '), ('β', r'\beta '), ('ℓ', r'\ell'), ('λ', r'\lambda '), ('ρ', r'\rho '),
       ('θ', r'\theta'), ('Δ', r'\Delta '), ('ω', r'\omega'), ('τ', r'\tau '), ('∈', r'\in '), ('⁰', '^{0}'),
       ('₀', '_0'), ('₁', '_1'), ('₂', '_2')]


def symbols(tip):
    """'W_Q, W_K: learned; ...' -> the part before each ':' as inline TeX ($...$), for KaTeX auto-render in the tip."""
    parts = []
    for part in tip.split('; '):
        sym, sep, rest = part.partition(': ')
        if sep:
            for a, b in TEX:
                sym = sym.replace(a, b)
            sym = '$' + re.sub(r'_([A-Za-z]{2,})', r'_{\\text{\1}}', sym) + '$'
        parts.append(sym + sep + rest)
    return '; '.join(parts)



# mini diagrams for the hover cards. They use the page's diagram classes (box, ffn, lift, q), so they follow the
# colour theme; sizes are inline styles because the page's `svg text` rule would override attributes.
LN_ = 'style="stroke:var(--ink);stroke-width:1.2;fill:none"'


def m_txt(x, y, t, anchor='middle', cls=''):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}" style="font-size:9px">{t}</text>'


def m_arrow(*pts, dim='', dim_at=None, anchor='start'):
    """A wire through pts, with an arrowhead on its last segment; dim: the vector's size, at dim_at."""
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    dx, dy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
    end = (x1 - 4 * dx, y1 - 4 * dy)
    path = 'M' + ' L'.join(f'{x},{y}' for x, y in [*pts[:-1], end])
    hx, hy = x1 - 5 * dx, y1 - 5 * dy
    head = f'M{hx - 3 * dy},{hy - 3 * dx} L{x1},{y1} L{hx + 3 * dy},{hy + 3 * dx} Z'
    out = f'<path d="{path}" {LN_}/><path d="{head}" style="fill:var(--ink)"/>'
    if dim:
        tx, ty = dim_at or (x1 + 5, (y0 + y1) / 2 + 3)
        out += m_txt(tx, ty, dim, anchor, 'q')
    return out


def m_up(x, y0, y1, dim=''):
    return m_arrow((x, y0), (x, y1), dim=dim)


def m_blk(x, y, label, w=78, glyph='', cls='ffn'):
    return (f'<rect x="{x - w / 2}" y="{y}" width="{w}" height="18" rx="4" class="box {cls}"/>'
            + m_txt(x, y + 12.5, label) + glyph)


def m_sum(x, y):
    return (f'<circle cx="{x}" cy="{y}" r="6" class="box lift"/>'
            f'<path d="M{x - 4},{y} H{x + 4} M{x},{y - 4} V{y + 4}" {LN_}/>')


def m_plus(x, y, b):
    """A sum node; the bias joins from the right."""
    return m_sum(x, y) + m_arrow((x + 30, y), (x + 6, y)) + m_txt(x + 33, y + 3, b, 'start')


def m_svg(x0, y0, w, h, parts, scale=0.85):
    return f'<svg viewBox="{x0} {y0} {w} {h}" style="width:{w * scale:.0f}px;height:{h * scale:.0f}px">{"".join(parts)}</svg>'


def relu_glyph(x, y, w=78):   # a small ReLU curve at the left of its block
    return f'<path d="M{x - w / 2 + 5},{y + 13} h6 l6,-7" {LN_}/>'


def gelu_glyph(x, y, w=78):
    return f'<path d="M{x - w / 2 + 5},{y + 13} c4,0 4,1 6,0 s4,-6 6,-7" {LN_}/>'


# feed-forward, bottom to top like its block: x, W1, + b1, ReLU, W2, + b2 (nn.Transformer*Layer, 256 -> 1024 -> 256)
FFN_PIC = m_svg(-20, 48, 170, 210, [
    m_txt(60, 252, 'x'), m_up(60, 242, 226, '256'),
    m_blk(60, 208, 'W₁ ·'), m_up(60, 208, 192, '1024'), m_plus(60, 186, 'b₁'), m_up(60, 180, 164, '1024'),
    m_blk(60, 146, 'ReLU', glyph=relu_glyph(60, 146)), m_up(60, 146, 130, '1024'),
    m_blk(60, 112, 'W₂ ·'), m_up(60, 112, 96, '256'), m_plus(60, 90, 'b₂'), m_up(60, 84, 66, '256'),
    m_txt(60, 58, 'FFN(x)')])

# class head, top to bottom: one linear layer on the query token's column (Linear(256, 198)), then softmax
CLASS_PIC = m_svg(-20, 0, 170, 164, [
    m_txt(60, 10, 'h_q'), m_up(60, 15, 31, '256'),
    m_blk(60, 31, 'W_c ·'), m_up(60, 49, 65, '198'), m_plus(60, 71, 'b_c'), m_up(60, 77, 93, '198 logits'),
    m_blk(60, 93, 'softmax'), m_up(60, 111, 145, '198'), m_txt(60, 157, 'p(c)')])

# support head, wired as in Fig. 2: the candidates' tokens h_j on the left, then h_q and c (with the box size) from the top;
# q = MLP(h_q + E(c) + W_b log b); keys W_k h_j + b_k; score k_j . q / sqrt(256); softmax over the n + 1; p(s) leaves right
SUPPORT_PIC = m_svg(-12, 0, 340, 214, [
    m_txt(50, 10, 'h_j: table, placed'), m_txt(170, 10, 'h_q'), m_txt(262, 10, 'c, size b̃'),
    m_arrow((50, 15), (50, 100), dim='n+1 tokens'), m_blk(50, 100, 'W_k · + b_k', w=80),
    m_arrow((50, 118), (50, 181), (120, 181), dim='k_j', dim_at=(85, 177), anchor='middle'),
    m_arrow((170, 15), (170, 38), dim='256'),
    m_arrow((262, 15), (262, 35)), m_blk(262, 35, 'E(c) + W_b log b̃', w=112),
    m_sum(170, 44), m_arrow((206, 44), (176, 44)),
    m_arrow((170, 50), (170, 66), dim='256'),
    m_blk(170, 66, 'W₁ · + b₁', w=68), m_arrow((170, 84), (170, 100), dim='256'),
    m_blk(170, 100, 'GELU', w=68, glyph=gelu_glyph(170, 100, 68)), m_arrow((170, 118), (170, 134), dim='256'),
    m_blk(170, 134, 'W₂ · + b₂', w=68), m_arrow((170, 152), (170, 172), dim='q'),
    m_blk(170, 172, 'k_j · q / 16', w=100),
    m_arrow((220, 181), (250, 181)), m_txt(268, 184, 'p(s)'),
    m_txt(170, 206, 'softmax over the n + 1', 'middle', 'q')])


def attn_pic(q_in, kv_in):
    """Multi-head attention, bottom to top: Q from q_in, K and V from kv_in; per head softmax(K^T Q / sqrt 32), applied
    to V; the 8 heads concatenated and mixed by W_O."""
    parts = []
    if q_in == kv_in:
        parts += [m_txt(100, 254, q_in), f'<path d="M100,246 V238 M40,238 H160" {LN_}/>',
                  m_up(40, 238, 230), m_up(100, 238, 230), m_up(160, 238, 230)]
    else:
        parts += [m_txt(40, 254, q_in), m_up(40, 246, 230), m_txt(130, 254, kv_in),
                  f'<path d="M130,246 V238 M100,238 H160" {LN_}/>', m_up(100, 238, 230), m_up(160, 238, 230)]
    parts += [m_blk(40, 212, 'W_Q ·', w=46), m_blk(100, 212, 'W_K ·', w=46), m_blk(160, 212, 'W_V ·', w=46),
              f'<rect x="10" y="118" width="190" height="76" rx="5" style="fill:none;stroke:var(--quiet);stroke-dasharray:3 2"/>',
              m_txt(14, 128, '×8 heads', 'start', 'q'),
              m_up(40, 212, 188, 'Q_h'), m_up(100, 212, 188, 'K_h'),
              m_blk(72, 170, 'softmax(KᵀQ/√32)', w=112), m_up(72, 170, 148, 'A_h'),
              m_up(160, 212, 148, 'V_h'), m_blk(115, 130, 'V_h · A_h', w=86),
              m_up(115, 130, 108), m_blk(115, 90, 'concat 8 × 32', w=84),
              m_up(115, 90, 72, '256'), m_blk(115, 54, 'W_O ·', w=50), m_up(115, 54, 38, '256'), m_txt(115, 32, 'out')]
    return m_svg(0, 22, 215, 238, parts)


SELF_PIC, CROSS_PIC, DSELF_PIC = attn_pic('X̃', 'X̃'), attn_pic('ỹ', 'H'), attn_pic('ỹ', 'ỹ')


def attr(tip, math, ex=None, pic=None):
    if tip:
        tip = symbols(tip).replace('$: ', '$ = ')  # the page uses no colons: "x = one token"; one formula per line where the source separates them with ';\quad'
        rows = []
        for part in re.split(r'[;,]\\quad\s*|,\\ \\ ', math):   # one formula per row, its shape note in a right column
            m = re.search(r'\\quad\s*(\(.*\))\s*$', part)
            rows.append((part[:m.start()] if m else part).strip() + r' & \quad ' + (m.group(1) if m else ''))
        math = r'\begin{array}{lr}' + r'\\'.join(rows) + r'\end{array}'
    x = f' data-x="{html.escape(example(ex), quote=True)}"' if ex else ''
    d = f' data-d="{html.escape(pic, quote=True)}"' if pic else ''
    return f' data-t="{html.escape(tip, quote=True)}" data-m="{html.escape(math, quote=True)}"{x}{d}' if tip else ''


def box(x, y, w, h, cls, lines, tip=None, math=None, extra='', ex=None, under='', group='', pic=None):
    n = len(lines)
    out = [f'<g class="blk{group}"{attr(tip, math, ex, pic)}>{under}<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" class="box {cls}"{extra}/>']
    for i, (text, tcls) in enumerate(lines):
        ty = y + h / 2 - (n - 1) * 6.5 + 4 + i * 13
        out.append(f'<text x="{x + w / 2}" y="{ty:.1f}" text-anchor="middle" class="{tcls}">{text}</text>')
    return ''.join(out) + '</g>'


def oplus(cx, cy, tip, math, r=8):
    return (f'<g class="blk"{attr(tip, math)}><circle cx="{cx}" cy="{cy}" r="{r}" class="box norm"/>'
            f'<path d="M{cx - r + 2},{cy}h{2 * r - 4}M{cx},{cy - r + 2}v{2 * r - 4}" class="ln"/></g>')


def heads_stack(x, y, w, h):
    """2 cards behind a multi-head block (3 in all, standing for its 8 parallel heads); they grow out while the pointer is
    inside the transformer layer (index.html)."""
    return ''.join(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" class="box attn card" style="--rx: {-i * 3}px; --ry: {i * 3}px"/>'
                   for i in (2, 1))


def wire(*pts, head=True, cls='ln'):
    d = 'M' + ' L'.join(f'{x},{y}' for x, y in pts)
    return f'<path d="{d}" class="{cls}"{" marker-end=\"url(#ar)\"" if head else ""}/>'


# ---- example values: step 4 of the "bathroom" rectangle run, from the trained model (scratchpad real_values.py) --
def dots(points, w=96, h=52):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    k = min(w / (max(xs) - min(xs)), h / (max(ys) - min(ys)))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return ''.join(f'<circle cx="{(x - cx) * k:.1f}" cy="{(cy - y) * k:.1f}" r="1.1"/>' for x, y in points)


def perimeter(corners, n=64):
    """n points evenly spaced along a closed polygon."""
    import math
    edges = list(zip(corners, corners[1:] + corners[:1]))
    lengths = [math.dist(a, b) for a, b in edges]
    total, out = sum(lengths), []
    for i in range(n):
        d = total * i / n
        for (a, b), l in zip(edges, lengths):
            if d <= l:
                out.append((a[0] + (b[0] - a[0]) * d / l, a[1] + (b[1] - a[1]) * d / l)); break
            d -= l
    return out


def _shapes():
    import math
    ring = lambda k, r=1, a0=0: [(r * math.cos(a0 + 2 * math.pi * i / k), r * math.sin(a0 + 2 * math.pi * i / k)) for i in range(k)]
    half = [(math.cos(math.pi * i / 40), math.sin(math.pi * i / 40)) for i in range(41)]
    return [('rectangle', perimeter([(-0.7, -0.4), (0.7, -0.4), (0.7, 0.4), (-0.7, 0.4)])), ('circle', ring(64)),
            ('hexagon', perimeter(ring(6))), ('semicircle', perimeter(half)), ('oval', [(1.4 * x, y) for x, y in ring(64)])]


def wireframe(w, d, h, px=1.25):  # px: pixels per cm
    """An isometric wire box of w x d x h cm."""
    import math
    c, s_ = math.cos(math.radians(30)), math.sin(math.radians(30))
    P = lambda x, y, z: ((x - y) * c * px, ((x + y) * s_ - z) * px)
    pts = {(i, j, k): P(i * w, j * d, k * h) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    oy = (min(p[1] for p in pts.values()) + max(p[1] for p in pts.values())) / 2
    segs = [(a, b) for a in pts for b in pts if a < b and sum(x != y for x, y in zip(a, b)) == 1]
    return ''.join(f'<line x1="{pts[a][0]:.1f}" y1="{pts[a][1] - oy:.1f}" x2="{pts[b][0]:.1f}" y2="{pts[b][1] - oy:.1f}"/>' for a, b in segs)


def _examples():
    """name -> slides (HTML): real values of each block at steps 2, 3 and 4 of the "bathroom" run (examples.json)."""
    import json
    steps = json.load(open(Path(__file__).with_name('examples.json')))
    pre = lambda lines: f'<pre>{html.escape(chr(10).join(lines))}</pre>'
    pic = lambda svg_, h: f'<svg viewBox="-50 {-h / 2:.0f} 100 {h}" class="pic">{svg_}</svg>'
    ex = {name: [pre(st[name]) for st in steps] for name in ('X', 'H', 'h_q', 'logits', 'tilted', 'c', 'support', 'h_s', 'x0', 'size', 'v')}
    ex['objects'] = [pre(['['] + ['  ' + o + ',' for o in st['objects']] + [']']) for st in steps]
    ex['placed'] = [pic(wireframe(*st['dims_cm'], px=38 / max(st["dims_cm"])), 64) + pre(st['placed']) for st in steps]
    ex['outline'] = [pic(dots(pts), 58) + pre([f"64 points, '{shape}'"]) for shape, pts in _shapes()]
    ex['source'] = [pre(["'MesaTask'"])]
    ex['type'] = [pre(["'bathroom_vanity'"])]
    ex['t'] = [pre([f't = {k / 50:.2f}  (Euler step {k} of 50)']) for k in (0, 25, 49)]
    return ex


EXAMPLES = _examples()


def example(name):
    """HTML for the tip: a carousel of this block's real values (examples.json, from the trained model)."""
    slides = EXAMPLES[name]
    return '<div class="car"><div class="track">' + ''.join(f'<div class="slide">{x}</div>' for x in slides) + '</div></div>'


def dot(x, y):
    return f'<circle cx="{x}" cy="{y}" r="2.6" fill="#141414"/>'


def text(x, y, s, anchor='middle', cls=''):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}">{s}</text>'


# ---- the math of each block, in this model's terms ----------------------------------------------------------
LN = ('x: one token (256 features); μ, σ²: its mean and variance; γ, β: learned scale and shift',
      r'\mu=\tfrac{1}{256}\textstyle\sum_i x_i,\ \ \sigma^2=\tfrac{1}{256}\sum_i(x_i-\mu)^2;\quad \mathrm{LN}(x)=\gamma\odot(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta')
FFN = ('x: one token; W₁, W₂, b₁, b₂: learned, shared by all tokens.',
       r'\mathrm{FFN}(x)=W_2\,\mathrm{ReLU}(W_1x+b_1)+b_2;\quad W_1:1024\times256,\ \ W_2:256\times1024')
SELF = ('X̃: normalised tokens, one per column; W_Q, W_K, W_V, W_O: learned, per layer; Q_h, K_h, V_h: head h’s 32 rows; A_h: head h’s attention weights',
        r'Q=W_Q\tilde X;\quad K=W_K\tilde X;\quad V=W_V\tilde X\quad(\text{each }256\times N);\quad A_h=\mathrm{softmax}(K_h^{\top}Q_h/\sqrt{32})\quad(N\times N,\ h=1..8);\quad \mathrm{out}=W_O\,[V_1A_1;\dots;V_8A_8]\quad(256\times N)')
RES_E1 = ('X: the 256×N scene tokens.', r'X\leftarrow X+\mathrm{MHA}(\mathrm{LN}(X))')
RES_E2 = ('X: the 256×N scene tokens.', r'X\leftarrow X+\mathrm{FFN}(\mathrm{LN}(X))')
H_TIP = ('H: encoder output, one column per token; h_q: its last column, read by both heads; H: all of it, read by cross-attention',
         r'H=\mathrm{LN}\big(X^{(6)}\big)\in\mathbb{R}^{256\times N};\quad H=[\,\underbrace{h_1\cdots h_{64}}_{\text{outline}}\ \ h_{65}\ \ h_{66}\ \ '
         r'\underbrace{h_{67}\cdots h_{66+n}}_{\text{objects}}\ \ \underbrace{h_N}_{h_q}\,]')
GAMMA = r'\gamma(u)=\big[u,\ \sin(2^{k-1}u),\ \cos(2^{k-1}u)\big]_{k=0}^{5}'


def encoder(standalone):
    s = [text(190, 44, 'Scene encoder', 'middle', 'ttl')]
    s.append('<rect x="70" y="318" width="240" height="254" rx="10" class="box stack"/>')   # the panel first: drawn later, its fill would hide the wire coming in
    ins = [(50, 'outline', 'B×64×2', ['Fourier', 'Linear'],
            'p_i: outline point i of 64; s_xy: the XY scale; γ: Fourier features.',
            r'e_i=W_o\,\gamma(p_i/s_{xy})\in\mathbb{R}^{256};\quad p_i\in\mathbb{R}^2;\quad ' + GAMMA + r'\in\mathbb{R}^{26}'),
           (120, 'source', 'B', ['Embed'], 'd: the dataset, one of 4.',
            r'e_{\text{src}}=E_{\text{src}}[d],\quad E_{\text{src}}\in\mathbb{R}^{4\times256}'),
           (190, 'type', 'B', ['Embed'], 'τ: the table type, one of 7.',
            r'e_{\text{type}}=E_{\text{type}}[\tau],\quad E_{\text{type}}\in\mathbb{R}^{7\times256}'),
           (260, 'objects', 'B×n×8', ['Fourier+', 'Lin+Emb'],
            'x_j, y_j, z_j: object j’s position; b̃_j: its size; θ_j: its yaw; c_j: its class.',
            r'e_j=W_p\big[\gamma(x_j,y_j,z_j),\,\log\tilde b_j,\,\cos2\theta_j,\,\sin2\theta_j\big]+E_{\text{cls}}[c_j];\quad W_p\in\mathbb{R}^{256\times44}'),
           (330, 'query', 'learned', ['learned', 'q₀'], 'q₀: a learned 256-vector, zero at the start, the same for every table. It stands for no object: it is a slot whose output $h_q$ the class and support losses train to say what comes next.',
            r'q_0\in\mathbb{R}^{256}\ \text{(a parameter, the same for every table)}')]
    for x, name, dims, label, tip, math in ins:
        s.append(text(x, 720, name) + text(x, 733, dims, cls='q sm'))
        s.append(wire((x, 707), (x, 671)))
        s.append(box(x - 31, 636, 62, 34, 'emb', [(l, 'sm') for l in label], tip, math, ex={50: 'outline', 120: 'source', 190: 'type', 260: 'objects'}.get(x)))
        s.append(wire((x, 636), (x, 612), head=False) + dot(x, 612))
    for x, d in [(50, '64'), (120, '1'), (190, '1'), (260, 'n'), (330, '1')]:
        s.append(text(x + 4, 628, f'{d}×256', 'start', 'q xs'))
    # the bus: wires join, one thick line carries all tokens up, the slash gives its width
    s.append(f'<g class="blk"{attr("X: all tokens, one per column; attention skips empty object slots.", r"X=[\,e_1\cdots e_{64}\ \ e_{\text{src}}\ \ e_{\text{type}}\ \ e_1\cdots e_n\ \ q_0\,];\quad 256\times N,\ \ N=64+2+n+1", ex="X")}>'
             '<rect x="40" y="574" width="300" height="50" fill="none" pointer-events="all"/><path d="M50,612 H330" class="bus"/><path d="M190,612 V573" class="bus"/>'
             + wire((190, 573), (190, 557))
             + '<path d="M183,598 L197,586" class="ln"/>'
             + text(204, 589, 'concat', 'start', 'sm') + text(204, 601, '(64+2+n+1) × 256', 'start', 'q sm') + '</g>')
    s.append(text(62, 445, '6×', 'end', 'bold') + text(62, 459, 'in series', 'end', 'q sm'))
    s.append(box(100, 534, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(box(100, 472, 180, 42, 'attn', [('Multi-Head (h = 8)', ''), ('Self-Attention', ''), ('W_Q X̃ · W_K X̃ · W_V X̃', 'xs')], *SELF, under=heads_stack(100, 472, 180, 42), group=' mha', pic=ENC_ATT_PIC))
    s.append(wire((190, 534), (190, 515)) + text(198, 532, 'X̃: 256×N', 'start', 'q xs'))
    s.append(text(182, 466, 'B×N×256', 'end', 'q xs') + wire((190, 472), (190, 467)) + oplus(190, 458, *RES_E1) + wire((190, 450), (190, 437)))
    s.append(box(100, 414, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((190, 414), (190, 395)))
    s.append(box(100, 358, 180, 36, 'ffn', [('Feed', ''), ('Forward', '')], *FFN, pic=FFN_PIC))
    s.append(wire((190, 358), (190, 347)) + oplus(190, 338, *RES_E2))
    s.append(wire((190, 566), (294, 566), (294, 458), (199, 458)) + dot(190, 566))
    s.append(wire((190, 446), (294, 446), (294, 338), (199, 338)) + dot(190, 446))
    s.append(wire((190, 330), (190, 289)))
    s.append(box(100, 266, 180, 22, 'norm', [('LayerNorm', '')], *H_TIP, ex='H'))
    s.append(f'<g class="blk"{attr(*H_TIP, ex="H")}>' + text(198, 256, 'H: B×N×256', 'start', 'q sm') + '</g>')
    if standalone:
        s.append(wire((190, 266), (190, 196)))
        s.append(text(190, 186, 'H, h_q = H[N], h_j = H[67…66+n]', cls='sm'))
    return ''.join(s)


def heads(standalone):
    s = [text(530, 44, 'Heads', 'middle', 'ttl')]
    s.append(box(430, 340, 200, 40, 'head', [('Class head', 'bold'), ('logits: B×198', 'q sm')],
                 'h_q: the query token’s output.',
                 r'\ell=W_c\,h_q+b_c\in\mathbb{R}^{B\times198},\quad 197\ \text{classes}+\text{stop}', ex='logits', pic=CLASS_PIC))
    s.append(wire((530, 381), (530, 409)))
    s.append(box(430, 410, 200, 70, 'claude',
                 [('', ''), ('prompt → score s_c', 'sm claudet'), ('ℓ_c + λ log s_c − ρ n_c', 'sm claudet')],
                 'ℓ_c: model logit for class c; s_c: Claude’s score for c; n_c: copies of c already placed',
                 r'\tilde\ell_c=\ell_c+\lambda\log s_c-\rho\,n_c,\quad c\sim\mathrm{softmax}(\tilde\ell),\quad \lambda=2,\ \rho=1.5',
                 extra=' stroke-dasharray="5 3"', ex='tilted'))
    s.append('<image href="claude_spark.gif" x="441" y="421" width="18" height="18" pointer-events="none"/>')   # the CLI spinner, baked as a GIF so it plays on phones
    s.append(text(466, 433, 'Claude (Haiku 5.5), optional', 'start', 'bold claudet'))
    s.append(wire((530, 481), (530, 500)) + text(530, 513, 'sample c ~ p′(c)') + wire((530, 520), (530, 539)))
    s.append(box(430, 540, 200, 40, 'head', [('Support head', 'bold'), ('p(s): B×(n+1)', 'q sm')],
                 'Picks what the new object rests on; q: query from its class c and size b̃; h_j: the table or placed object’s token',
                 r'q=\mathrm{MLP}\big(h_q+E(c)+W_b\log\tilde b\big),\quad p(s{=}j)=\mathrm{softmax}_j\!\Big(\tfrac{(W_kh_j)^{\top}q}{\sqrt{256}}\Big),\ j\in\{\text{table},1,\dots,n\}', ex='support', pic=SUPPORT_PIC))
    if standalone:
        s.append(wire((530, 312), (530, 339)) + text(530, 306, 'h_q: B×256', cls='sm'))
        s.append(wire((380, 570), (429, 570)) + text(376, 574, 'h_j', 'end', 'sm'))
        s.append(dot(530, 326) + wire((530, 326), (420, 326), (420, 550), (429, 550)))   # h_q also feeds the support head's query
        s.append(wire((590, 509), (660, 509)) + text(664, 513, 'c', 'start', 'sm'))
        s.append(wire((631, 560), (676, 560)) + text(680, 564, 'h_s', 'start', 'sm'))
    return ''.join(s)


RES_D = [('y: the placement token.', r'y\leftarrow y+\mathrm{SA}(\mathrm{LN}(y))'),
         ('y: the placement token; H: the encoder output.', r'y\leftarrow y+\mathrm{CA}(\mathrm{LN}(y),H)'),
         ('y: the placement token.', r'y\leftarrow y+\mathrm{FFN}(\mathrm{LN}(y))')]


def decoder(standalone):
    s = [text(870, 60, 'Pose decoder (flow matching)', 'middle', 'ttl')]  # 44 after the group's -16
    s.append('<rect x="750" y="262" width="240" height="326" rx="10" class="box stack"/>')   # the panel first: drawn later, its fill would hide the wire coming in
    ins = [(800, None, None, ['Linear'], 'h_s: the chosen support’s token.', r'W_s\,h_s,\quad h_s=H[s]\in\mathbb{R}^{B\times256}'),
           (730, None, None, ['Embed'], 'c: the sampled class; E_cls: the class table the encoder also uses.', r'E_{\text{cls}}[c]\in\mathbb{R}^{256}'),
           (870, 'noisy', 'x_t: B×4', ['Fourier', 'Linear'],
            'x_t: the placement partway from noise ε to the target x₁; Δx, Δy: offset from the support; θ: yaw, doubled so a 180° turn looks the same.',
            r'x_t=(1-t)\,\varepsilon+t\,x_1,\ \ \varepsilon\sim\mathcal{N}(0,I);\quad W_x\big[\gamma(\Delta x,\Delta y),\,\cos2\theta,\,\sin2\theta\big];\quad W_x\in\mathbb{R}^{256\times28}'),
           (940, 'size', 'log b: B×3', ['Linear'], 'b: the box size; μ, σ: mean and spread of log b in the data.',
            r'W_b\log\tilde b,\quad \log\tilde b=(\log b-\mu)/\sigma\in\mathbb{R}^3'),
           (1010, 'time', 't: B', ['sinus.', 'MLP'], 't: flow time, 0 to 1; ω_k: 32 frequencies.',
            r'\mathrm{MLP}\big([\sin(1000\,t\,\omega_k),\cos(1000\,t\,\omega_k)]_{k=0}^{31}\big),\quad \omega_k=1000^{-k/32}')]
    for x, name, dims, label, tip, math in ins:
        if name:
            s.append(text(x, 736, name) + text(x, 749, dims, cls='q sm'))
            s.append(wire((x, 723), (x, 687)))
        s.append(box(x - 31, 652, 62, 34, 'emb', [(l, 'sm') for l in label], tip, math, ex={800: 'h_s', 730: 'c', 870: 'x0', 940: 'size', 1010: 't'}.get(x)))
        s.append(wire((x, 652), (870 + (x - 870) * 0.07, 616 + 9), head=True))
    # under "noisy": the noise the Euler loop starts from (torch.randn: a standard normal on each of the 4 numbers)
    curve = ' L'.join('%.1f,%.1f' % (852 + 36 * k / 30, 772 - 13 * exp(-((k - 15) / 5) ** 2 / 2)) for k in range(31))
    s.append(f'<path d="M{curve}" class="ln" fill="none"/><path d="M850,772 H890" class="ln" stroke-opacity="0.4"/>'
             + text(870, 784, 'x₀ ~ 𝒩(0, I)', cls='q xs'))
    s.append(text(726, 736, 'class', 'end') + text(726, 749, 'c: B', 'end', 'q sm'))
    s.append(text(796, 736, 'support', 'end') + text(796, 749, 'h_s: B×256', 'end', 'q sm'))
    s.append(oplus(870, 616, 'y⁰: the decoder’s one input token.',
                   r'y^{0}=W_s h_s+E(c)+W_x\gamma(x_t)+W_b\log\tilde b+\mathrm{MLP}_t(t)\in\mathbb{R}^{B\times1\times256}', r=10))
    s.append(text(886, 612, 'y: B×1×256', 'start', 'q sm'))
    s.append(wire((870, 606), (870, 571)))
    s.append(text(742, 470, '4×', 'end', 'bold') + text(742, 484, 'in series', 'end', 'q sm'))
    s.append(box(780, 548, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((870, 548), (870, 538)) + text(878, 546, 'ỹ', 'start', 'q xs'))
    s.append(box(780, 503, 180, 34, 'attn', [('Self-Attention', ''), ('W_Q ỹ · W_K ỹ · W_V ỹ', 'xs')],
                 'ỹ: the normalised placement token, the only key, so softmax gives 1.',
                 r'Q=W_Q\tilde y;\quad K=W_K\tilde y;\quad V=W_V\tilde y\quad(\text{each }256\times1);\quad A=\mathrm{softmax}(K^{\top}Q/\sqrt{32})=1;\quad \mathrm{out}=W_OW_V\,\tilde y\quad(256\times1)', pic=DSELF_PIC))
    s.append(text(880, 498, 'B×1×256', 'start', 'q xs') + wire((870, 503), (870, 497)) + oplus(870, 488, *RES_D[0]) + wire((870, 480), (870, 473)))
    s.append(box(780, 450, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(box(780, 396, 180, 42, 'attn', [('Multi-Head (h = 8)', ''), ('Cross-Attention', ''), ('', 'xs')],
                 'ỹ: the normalised placement token; H: the encoder tokens, one per column; A_h: head h’s weights over them.',
                 r'Q=W_Q\tilde y\quad(256\times1);\quad K=W_KH;\quad V=W_VH\quad(\text{each }256\times N);\quad A_h=\mathrm{softmax}(K_h^{\top}Q_h/\sqrt{32})\quad(N\times1);\quad \mathrm{out}=W_O\,[V_1A_1;\dots;V_8A_8]\quad(256\times1)', under=heads_stack(780, 396, 180, 42), group=' mha', pic=DEC_ATT_PIC))
    s.append(wire((870, 450), (870, 439)) + text(878, 448, 'ỹ', 'start', 'q xs'))
    s.append(text(880, 391, 'B×1×256', 'start', 'q xs') + wire((870, 396), (870, 391)) + oplus(870, 382, *RES_D[1]) + wire((870, 374), (870, 367)))
    s.append(box(780, 344, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((870, 344), (870, 331)))
    s.append(box(780, 294, 180, 36, 'ffn', [('Feed', ''), ('Forward', '')], *FFN, pic=FFN_PIC))
    s.append(wire((870, 294), (870, 285)) + oplus(870, 276, *RES_D[2]))
    s.append(wire((870, 578), (974, 578), (974, 488), (879, 488)) + dot(870, 578))
    s.append(wire((870, 478), (974, 478), (974, 382), (879, 382)) + dot(870, 478))
    s.append(wire((870, 372), (974, 372), (974, 276), (879, 276)) + dot(870, 372))
    s.append(wire((870, 268), (870, 239)))
    s.append(box(780, 216, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((870, 216), (870, 201)))
    s.append(box(780, 172, 180, 28, 'head', [('Linear → u_θ: B×4', '')], 'y⁽⁴⁾: the token after 4 layers.',
                 r'u_\theta=W_v\,\mathrm{LN}(y^{(4)})+b_v\in\mathbb{R}^{B\times4}', ex='v'))
    s.append(wire((870, 172), (870, 152)))
    s.append(f'<g class="blk"{attr("x_k: the placement after step k; x₀: Gaussian noise.", r"x_{k+1}=x_k+\tfrac{1}{50}\,u_\theta\big(x_k,\tfrac{k}{50}\big),\quad x_0\sim\mathcal{N}(0,I)\in\mathbb{R}^{B\times4}", ex="placed")}>'
             + text(870, 144, 'Euler × 50: x ← x + u_θ/50', cls='bold') + text(870, 128, 'placement: B×4 (Δx, Δy, cos 2θ, sin 2θ)', cls='q sm') + '</g>')
    s.append(text(744, 412, 'H', 'end', 'q sm'))
    # inside the cross-attention block: W_K H, W_V H on the left, where the H bus comes in; W_Q ỹ above ỹ, which comes in at the bottom centre
    s.append(text(785, 421, 'W_K H', 'start', 'xs') + text(785, 434, 'W_V H', 'start', 'xs') + text(870, 434, 'W_Q ỹ', 'middle', 'xs'))
    if standalone:
        s.append(wire((690, 418), (779, 418)))
        s.append(wire((730, 723), (730, 687)) + wire((800, 723), (800, 687)))   # c and h_s, labelled below like the other inputs
    return '<g transform="translate(0,-16)">' + ''.join(s) + '</g>'   # bottoms line up with the encoder's


def connectors():
    """The wires between the three parts; laid out so that none crosses another."""
    return ''.join([
        # one bus carries H; nodes break off h_j (support head), h_q (class head) and all of H (cross-attention)
        '<path d="M190,266 V236 H690" class="bus"/>' + '<path d="M294,243 L306,229" class="ln"/>',   # width mark
        dot(408, 236) + wire((408, 236), (408, 570), (429, 570)) + text(414, 254, 'h_j = H[67…66+n]', 'start', 'q sm'),   # -> support head
        dot(530, 236) + wire((530, 236), (530, 339)) + text(536, 254, 'h_q = H[N]', 'start', 'q sm'),                    # -> class head
        dot(530, 300) + wire((530, 300), (420, 300), (420, 550), (429, 550)),   # h_q -> support head (its query is MLP(h_q + E(c) + size))
        '<path d="M690,236 V402 H770" class="bus"/><path d="M769,396.5 L779,402 L769,407.5 Z" fill="#141414"/>',   # bold feed, solid head as wide as the bus                                                                          # -> cross-attention K, V
        wire((590, 509), (676, 509), (676, 770), (730, 770), (730, 671)),             # c -> decoder class input
        wire((631, 560), (650, 560), (650, 784), (800, 784), (800, 671)),             # h_s -> decoder support input
    ])


def attention_figures():
    """Real per-head attention (attention.py, "bathroom" step 4): the last encoder layer's 70 x 70 self-attention as 8 heatmaps,
    and the last decoder layer's cross-attention (placement token at t = 0.5) drawn on the table, one panel per head."""
    import base64, io, json, math
    import numpy as np
    from PIL import Image
    a = json.load(open(Path(__file__).with_name('attention.json')))
    enc, dec, N, k = np.array(a['enc']), np.array(a['dec']), a['N'], a['k']
    groups = [(0, 64, 'outline'), (64, 66, 's t'), (66, 66 + k, 'obj'), (N - 1, N, 'q')]
    cell, gap = 104, 14
    out = []
    for h in range(8):
        x0, y0 = (h % 4) * (cell + gap), (h // 4) * (cell + 40)
        m = np.sqrt(enc[h] / enc[h].max())                       # sqrt so the weak weights stay visible
        png = io.BytesIO(); Image.fromarray(np.uint8(255 - 235 * m)).resize((N * 3, N * 3), Image.NEAREST).save(png, 'PNG')
        uri = 'data:image/png;base64,' + base64.b64encode(png.getvalue()).decode()
        out.append(f'<text x="{x0}" y="{y0 + 10}" class="sm">head {h + 1}</text>'
                   f'<image href="{uri}" x="{x0}" y="{y0 + 16}" width="{cell}" height="{cell}" style="image-rendering: pixelated"/>')
        for g0, g1, name in groups:                               # key groups under each map
            gx0, gx1 = x0 + cell * g0 / N, x0 + cell * g1 / N
            out.append(f'<path d="M{gx0:.1f},{y0 + cell + 19} H{gx1 - 0.6:.1f}" class="ln"/>')
    legend = ('<text x="0" y="296" class="q xs">rows = queries; columns = keys, in the order outline (64), source, type,</text>'
              f'<text x="0" y="308" class="q xs">objects ({k}), query; darker = more weight</text>')
    enc_svg = f'<svg viewBox="-4 -4 472 318" role="img" aria-label="Self-attention per head" style="width:401px;height:270px">{"".join(out)}{legend}</svg>'

    pts, objs = a['outline'], a['objects']
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    sc = 100 / (max(xs) - min(xs))
    P = lambda x, y: ((x - min(xs)) * sc, (max(ys) - y) * sc)
    W, H = 100, (max(ys) - min(ys)) * sc
    out = []
    for h in range(8):
        d = dec[h]; top = d.max()
        x0, y0 = (h % 4) * 118, (h // 4) * (H + 50)
        out.append(f'<g transform="translate({x0 + 4},{y0 + 16})"><text x="0" y="-6" class="sm">head {h + 1}</text>')
        out.append(f'<rect x="0" y="0" width="{W:.1f}" height="{H:.1f}" class="ln" fill="none" stroke-dasharray="1 2"/>')
        for i, (x, y) in enumerate(pts):
            px, py = P(x, y)
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.7" fill="#141414" fill-opacity="{0.06 + 0.94 * d[i] / top:.2f}"/>')
        for j, o in enumerate(objs):
            bx, by, _, sx, sy, _, _, yaw = o['box']
            cx, cy = P(bx, by)
            out.append(f'<rect x="{-sx * sc / 2:.1f}" y="{-sy * sc / 2:.1f}" width="{sx * sc:.1f}" height="{sy * sc:.1f}" '
                       f'transform="translate({cx:.1f},{cy:.1f}) rotate({-math.degrees(yaw):.0f})" stroke="#141414" stroke-width="0.8" '
                       f'style="fill: #141414; fill-opacity: {0.06 + 0.94 * d[66 + j] / top:.2f}"/>')
        px, py = P(*a['placed']['box'][:2])
        out.append(f'<path d="M{px - 3:.1f},{py - 3:.1f}l6,6m0,-6l-6,6" stroke="#D97757" stroke-width="1.4"/>')
        out.append(f'<text x="0" y="{H + 11:.1f}" class="q xs">source+type {d[64] + d[65]:.2f}</text>'
                   f'<text x="0" y="{H + 21:.1f}" class="q xs">query {d[N - 1]:.2f}</text></g>')
    y = 2 * (H + 50) + 6
    legend = (f'<text x="4" y="{y:.0f}" class="q xs">darker = more weight (scaled per head); boxes = the 3 placed objects;</text>'
              f'<text x="4" y="{y + 12:.0f}" class="q xs"><tspan fill="#B5532F">✕</tspan> = where this draw puts the soap dispenser</text>')
    dec_svg = f'<svg viewBox="0 0 472 {y + 18:.0f}" role="img" aria-label="Cross-attention per head" style="width:401px;height:{(y + 18) * 0.85:.0f}px">{"".join(out)}{legend}</svg>'
    return enc_svg, dec_svg


def noisy_figure():
    """The noisy placement x_t at five flow times (noisy.py): 300 Gaussian draws, carried by the trained decoder to placements
    of the "bathroom" run's soap dispenser on the table."""
    import json, math
    a = json.load(open(Path(__file__).with_name('noisy.json')))
    ys = [q[1] for q in a['outline']]
    X0, X1, Y0, Y1 = -1.05, 1.05, min(ys) - 0.35, max(ys) + 0.35
    w = 86; sc = w / (X1 - X0); h = (Y1 - Y0) * sc
    P = lambda x, y: ((x - X0) * sc, (Y1 - y) * sc)
    out = []
    for i, (t, pts) in enumerate(a['xy'].items()):
        g = [f'<g transform="translate({62 + i * (w + 6)},14)"><text x="{w / 2}" y="-5" text-anchor="middle" class="sm">t = {float(t):.2f}</text>',
             f'<rect width="{w}" height="{h:.1f}" fill="none" class="ln" stroke-opacity="0.25"/>',
             '<path d="M' + ' L'.join('%.1f,%.1f' % P(*q) for q in a['outline']) + ' Z" fill="none" class="ln" stroke-dasharray="1 2"/>']
        for bx, by, _, sx, sy, _, _, yaw in a['objects']:
            cx, cy = P(bx, by)
            g.append(f'<rect x="{-sx * sc / 2:.1f}" y="{-sy * sc / 2:.1f}" width="{sx * sc:.1f}" height="{sy * sc:.1f}" '
                     f'transform="translate({cx:.1f},{cy:.1f}) rotate({-math.degrees(yaw):.0f})" fill="#D8D8D8" class="ln"/>')
        g += [f'<circle cx="{P(x, y)[0]:.1f}" cy="{P(x, y)[1]:.1f}" r="0.9" fill="#141414" fill-opacity="0.45"/>'
              for x, y in pts if X0 < x < X1 and Y0 < y < Y1]
        out.append(''.join(g) + '</g>')
    # the noise every draw starts from: ε ~ N(0, I) on all 4 placement numbers (noisy.py: torch.randn)
    bell = ' L'.join('%.1f,%.1f' % (4 + 46 * k / 40, 14 + h * 0.75 - h * 0.6 * math.exp(-((k - 20) / 7) ** 2 / 2)) for k in range(41))
    out.append(f'<path d="M{bell}" class="ln" fill="none"/><path d="M4,{14 + h * 0.75:.1f} H50" class="ln" stroke-opacity="0.4"/>'
               f'<text x="27" y="{14 + h * 0.75 + 13:.1f}" text-anchor="middle" class="sm">ε ~ 𝒩(0, I)</text>'
               + wire((52, 14 + h * 0.45), (60, 14 + h * 0.45)))
    return f'<svg class="diagram" viewBox="-16 0 {76 + 5 * (w + 6)} {h + 20:.0f}" role="img" aria-label="Noisy placement over flow time">{"".join(out)}</svg>'


# the multi-head blocks' hover cards: the block's mini diagram beside its real per-head attention and a note
ENC_ATT, DEC_ATT = attention_figures()
ENC_ATT_PIC = (f'<div class="att">{SELF_PIC}<div>{ENC_ATT}<div class="note">Each square is one head’s A<sub>h</sub> in the last '
               'encoder layer, from real weights. Row i is a token asking, column j is a token being read, and each row sums to 1. '
               'Vertical stripes mean every token reads the same few tokens; a dark block on the diagonal means neighbouring outline '
               'points read each other.</div></div></div>')
DEC_ATT_PIC = (f'<div class="att">{CROSS_PIC}<div>{DEC_ATT}<div class="note">Where the placement token looks in the last decoder '
               'layer at t = 0.5, from real weights, one panel per head. Head 3 puts 0.30 on the toothbrush holder; the others mostly '
               'read the outline.</div></div></div>')


def svg(view, label, body):
    return f'<svg class="diagram" viewBox="{view}" role="img" aria-label="{label}">{body}</svg>'


FIG2 = svg('0 0 1070 800', 'Full architecture: scene encoder, heads with optional Claude (Haiku 5.5) guidance, flow-matching pose decoder',
           encoder(False) + heads(False) + decoder(False) + connectors())
ENC = svg('0 170 380 580', 'Scene encoder', encoder(True))
HEADS = svg('336 292 364 300', 'Class and support heads', heads(True))
DEC = svg('640 14 430 780', 'Pose decoder', decoder(True))

if __name__ == '__main__':
    page = PAGE.read_text()
    for name, new in [('Full architecture', FIG2), ('Scene encoder', ENC), ('Class and support heads', HEADS), ('Pose decoder', DEC)]:
        page, k = re.subn(rf'<svg class="diagram" viewBox="[^"]*" role="img" aria-label="{re.escape(name)}[^"]*">.*?</svg>',
                          lambda _: new, page, count=1, flags=re.S)
        assert k == 1, f'no diagram svg labelled {name!r} in index.html'
    PAGE.write_text(page)
    print('diagrams written into', PAGE)
