"""Draw the model diagram (Fig. 2) and its parts (Steps 3, 4, 6) as inline SVG, with a hover tip per block.

    python final_deliverables/report/make_diagram.py   # rewrites the diagram SVGs inside index.html

Every block carries data-t (one sentence) and data-m (its math, LaTeX); index.html shows them on hover.
Sizes are those of grant_experiments/src/tablefill/model.py and the trained run: width 256, 8 heads of 32,
FFN 1024 (ReLU), 6 encoder and 4 decoder layers, 197 classes (+ stop), 64 outline points.
Routing: no two wires cross (encoder residuals on the right, decoder residuals on the left, K, V enter
cross-attention from the right, and the two head outputs reach the decoder's leftmost inputs from below).
"""
import html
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


def attr(tip, math):
    if tip:
        tip = symbols(tip)  # one formula per line where the source separates them with ';\quad'
        math = r'\begin{gathered}' + r'\\'.join(part.strip() for part in re.split(r'[;,]\\quad\s*|,\\ \\ ', math)) + r'\end{gathered}'
    return f' data-t="{html.escape(tip, quote=True)}" data-m="{html.escape(math, quote=True)}"' if tip else ''


def box(x, y, w, h, cls, lines, tip=None, math=None, extra=''):
    n = len(lines)
    out = [f'<g class="blk"{attr(tip, math)}><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" class="box {cls}"{extra}/>']
    for i, (text, tcls) in enumerate(lines):
        ty = y + h / 2 - (n - 1) * 6.5 + 4 + i * 13
        out.append(f'<text x="{x + w / 2}" y="{ty:.1f}" text-anchor="middle" class="{tcls}">{text}</text>')
    return ''.join(out) + '</g>'


def oplus(cx, cy, tip, math, r=8):
    return (f'<g class="blk"{attr(tip, math)}><circle cx="{cx}" cy="{cy}" r="{r}" class="box norm"/>'
            f'<path d="M{cx - r + 2},{cy}h{2 * r - 4}M{cx},{cy - r + 2}v{2 * r - 4}" class="ln"/></g>')


def wire(*pts, head=True, cls='ln', flow=None):
    """flow=(chip name, start s): index.html sends that chip (an example value, see CHIPS) along this wire every cycle."""
    d = 'M' + ' L'.join(f'{x},{y}' for x, y in pts)
    f = f' data-flow="{flow[0]}" data-at="{flow[1]}"' if flow else ''
    return f'<path d="{d}" class="{cls}"{" marker-end=\"url(#ar)\"" if head else ""}{f}/>' + (chip(flow[0]) if flow else '')


def ghost(*pts, flow):
    """An invisible path that only carries a chip (for values that do not travel on a drawn wire)."""
    return wire(*pts, head=False, cls='ghost', flow=flow)


# ---- example values: step 4 of the "bathroom" rectangle run, from the trained model (scratchpad real_values.py) --
def dots(points, w=60, h=34):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    k = min(w / (max(xs) - min(xs)), h / (max(ys) - min(ys)))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    return ''.join(f'<circle cx="{(x - cx) * k:.1f}" cy="{(cy - y) * k:.1f}" r="0.9"/>' for x, y in points)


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


def wireframe(w, d, h, px=1.25):
    """An isometric wire box of w x d x h cm."""
    import math
    c, s_ = math.cos(math.radians(30)), math.sin(math.radians(30))
    P = lambda x, y, z: ((x - y) * c * px, ((x + y) * s_ - z) * px)
    pts = {(i, j, k): P(i * w, j * d, k * h) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    oy = (min(p[1] for p in pts.values()) + max(p[1] for p in pts.values())) / 2
    segs = [(a, b) for a in pts for b in pts if a < b and sum(x != y for x, y in zip(a, b)) == 1]
    return ''.join(f'<line x1="{pts[a][0]:.1f}" y1="{pts[a][1] - oy:.1f}" x2="{pts[b][0]:.1f}" y2="{pts[b][1] - oy:.1f}"/>' for a, b in segs)


CHIPS = {  # name: (lines of text, tone, drawing as (svg, height) or a list of variants)
    'outline': (['outline: 64×2'], '', [(dots(p), 40) for _, p in _shapes()]),
    'source': (["'MesaTask'"], '', None),
    'type': (["'bathroom_vanity'"], '', None),
    'objects': (["[{'name': 'tooth brush holder',", "  'xyz': (+0.46, +0.20, +0.10),", "  'size': (0.17, 0.07, 0.21), 'yaw': -1°},",
                 " {'name': 'bottle', 'xyz': (-0.57, -0.32, +0.10), …},", " {'name': 'rolled bath towel', 'xyz': (-0.45, +0.00, +0.04), …}]"], '', None),
    'X': (['X: 70×256', '[[+0.93, +0.39, +0.77, …],', '  …', ' [-0.00, -0.01, +0.01, …]]'], '', None),
    'H': (['H: 70×256', '[[+0.02, +0.08, +0.87, …], …]'], '', None),
    'h_q': (['h_q: [+0.67, -0.77, -0.37, …]'], '', None),
    'logits': (["softmax(ℓ): {'bottle': 0.31,", "  'plant': 0.10, 'soap_dispenser': 0.09, …}"], '', None),
    'tilted': (["p′(c): {'soap_dispenser': 0.35,", "  'towel': 0.18, 'plant': 0.10, …}"], 'claude', None),
    'c': (["c = 160  # 'soap_dispenser'"], '', None),
    'support': (["p(s): {'the table': 0.999,", "  'rolled bath towel': 0.001, …}"], '', None),
    'h_s': (['h_s = the table token'], '', None),
    'x0': (['x₀ ~ N(0, I): [+1.54, -0.29, -2.18, +0.57]'], '', None),
    'size': (['b = (0.082, 0.082, 0.307) m'], '', None),
    't': (['t = 0, 0.02, …, 0.98'], '', None),
    'v': (['v_θ(x₀, 0) = [-1.26, +0.32, +2.98, -0.57]'], '', None),
    'placed': (["{'name': 'soap_dispenser', 'xyz': (+0.59, -0.14, +0.15),", "  'yaw': 88°, 'mesh': 'a0dc1207….glb'}"], '', (wireframe(8.2, 8.2, 30.7), 56)),
}


def chip(name):
    lines, tone, drawing = CHIPS[name]
    variants = drawing if isinstance(drawing, list) else [drawing] if drawing else []
    dh = max((v[1] for v in variants), default=0)
    w = max(len(l) for l in lines) * 5.4 + 14
    if variants:
        w = max(w, 74)
    h = len(lines) * 11 + 8 + dh
    top = -h / 2
    out = [f'<g class="chip {tone}"><rect x="{-w / 2:.1f}" y="{top:.1f}" width="{w:.1f}" height="{h:.1f}" rx="5"/>']
    for k, (svg_, vh) in enumerate(variants):
        out.append(f'<g class="v{" on" if k == 0 else ""}" transform="translate(0,{top + 4 + dh / 2:.1f})">{svg_}</g>')
    x0 = -w / 2 + 7
    for i, line in enumerate(lines):
        out.append(f'<text x="{x0:.1f}" y="{top + dh + 13 + i * 11:.1f}" xml:space="preserve">{html.escape(line)}</text>')
    return ''.join(out) + '</g>'


def dot(x, y):
    return f'<circle cx="{x}" cy="{y}" r="2.6" fill="#141414"/>'


def text(x, y, s, anchor='middle', cls=''):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}">{s}</text>'


# ---- the math of each block, in this model's terms ----------------------------------------------------------
LN = ('x: one token’s 256 features; μ, σ²: their mean and variance; γ, β: learned scale and shift.',
      r'\mu=\tfrac{1}{256}\textstyle\sum_i x_i,\ \ \sigma^2=\tfrac{1}{256}\sum_i(x_i-\mu)^2;\quad \mathrm{LN}(x)=\gamma\odot(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta')
FFN = ('x: one token; W₁, W₂, b₁, b₂: learned, shared by all tokens.',
       r'\mathrm{FFN}(x)=W_2\,\mathrm{ReLU}(W_1x+b_1)+b_2;\quad W_1:1024\times256,\ \ W_2:256\times1024')
SELF = ('X̃: the normalised tokens, one per column; W_Q, W_K, W_V, W_O: this layer’s learned weights; Q_h, K_h, V_h: head h’s 32 rows; A_h: head h’s attention weights.',
        r'Q=W_Q\tilde X;\quad K=W_K\tilde X;\quad V=W_V\tilde X\quad(\text{each }256\times N);\quad A_h=\mathrm{softmax}(K_h^{\top}Q_h/\sqrt{32})\quad(N\times N,\ h=1..8);\quad \mathrm{out}=W_O\,[V_1A_1;\dots;V_8A_8]\quad(256\times N)')
RES_E1 = ('X: the 256×N scene tokens.', r'X\leftarrow X+\mathrm{MHA}(\mathrm{LN}(X))')
RES_E2 = ('X: the 256×N scene tokens.', r'X\leftarrow X+\mathrm{FFN}(\mathrm{LN}(X))')
H_TIP = ('H: the encoder’s output after 6 layers, one column per input token; the decoder’s cross-attention reads all of it, the heads read $h_q$ and the object columns.',
         r'H=\mathrm{LN}\big(X^{(6)}\big)\in\mathbb{R}^{256\times N};\quad H=[\,\underbrace{h_1\cdots h_{64}}_{\text{outline}}\ \ h_{65}\ \ h_{66}\ \ '
         r'\underbrace{h_{67}\cdots h_{66+n}}_{\text{objects}}\ \ \underbrace{h_N}_{h_q}\,]')
GAMMA = r'\gamma(u)=\big[u,\ \sin(2^{k-1}u),\ \cos(2^{k-1}u)\big]_{k=0}^{5}'


def encoder(standalone):
    s = [text(20, 44, 'Scene encoder', 'start', 'ttl')]
    ins = [(50, 'outline', 'B×64×2', ['Fourier', 'Linear'],
            'p_i: outline point i of 64; s_xy: the XY scale; γ: Fourier features.',
            r'e_i=W_o\,\gamma(p_i/s_{xy})\in\mathbb{R}^{256},\ p_i\in\mathbb{R}^2,\ ' + GAMMA + r'\in\mathbb{R}^{26}'),
           (120, 'source', 'B', ['Embed'], 'd: the dataset, one of 4.',
            r'e_{\text{src}}=E_{\text{src}}[d],\quad E_{\text{src}}\in\mathbb{R}^{4\times256}'),
           (190, 'type', 'B', ['Embed'], 'τ: the table type, one of 7.',
            r'e_{\text{type}}=E_{\text{type}}[\tau],\quad E_{\text{type}}\in\mathbb{R}^{7\times256}'),
           (260, 'objects', 'B×n×8', ['Fourier+', 'Lin+Emb'],
            'x_j, y_j, z_j: object j’s position; b̃_j: its size; θ_j: its yaw; c_j: its class.',
            r'e_j=W_p\big[\gamma(x_j,y_j,z_j),\,\log\tilde b_j,\,\cos2\theta_j,\,\sin2\theta_j\big]+E_{\text{cls}}[c_j],\ W_p\in\mathbb{R}^{256\times44}'),
           (330, 'query', 'learned', ['learned', 'q₀'], 'q₀: a learned token; its output $h_q$ picks the next object.',
            r'q_0\in\mathbb{R}^{256}\ \text{(a parameter, the same for every table)}')]
    for x, name, dims, label, tip, math in ins:
        s.append(text(x, 720, name) + text(x, 733, dims, cls='q sm'))
        s.append(wire((x, 707), (x, 671), flow={50: ('outline', 0), 120: ('source', 1.0), 190: ('type', 1.8), 260: ('objects', 2.6)}.get(x)))
        s.append(box(x - 31, 636, 62, 34, 'emb', [(l, 'sm') for l in label], tip, math))
        s.append(wire((x, 636), (x, 612), head=False) + dot(x, 612))
    for x, d in [(50, '64'), (120, '1'), (190, '1'), (260, 'n'), (330, '1')]:
        s.append(text(x + 4, 628, f'{d}×256', 'start', 'q xs'))
    # the bus: wires join, one thick line carries all tokens up, the slash gives its width
    s.append(f'<g class="blk"{attr("X: all tokens, one per column; attention skips empty object slots.", r"X=[\,e_1\cdots e_{64}\ \ e_{\text{src}}\ \ e_{\text{type}}\ \ e_1\cdots e_n\ \ q_0\,];\quad 256\times N,\ \ N=64+2+n+1")}>'
             '<rect x="40" y="574" width="300" height="50" fill="none" pointer-events="all"/><path d="M50,612 H330" class="bus"/><path d="M190,612 V573" class="bus"/>'
             + wire((190, 573), (190, 557), flow=('X', 4.8))
             + '<path d="M183,598 L197,586" class="ln"/>'
             + text(204, 589, 'concat', 'start', 'sm') + text(204, 601, '(64+2+n+1) × 256', 'start', 'q sm') + '</g>')
    s.append('<rect x="70" y="318" width="240" height="254" rx="10" class="box stack"/>')
    s.append(text(62, 445, '6×', 'end', 'bold') + text(62, 459, 'in series', 'end', 'q sm'))
    s.append(box(100, 534, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((190, 534), (190, 515)) + text(198, 529, 'X̃: 256×N', 'start', 'q xs'))
    s.append(box(100, 472, 180, 42, 'attn', [('Multi-Head', ''), ('Self-Attention', ''), ('W_Q X̃ · W_K X̃ · W_V X̃', 'xs')], *SELF))
    s.append(text(182, 466, 'B×N×256', 'end', 'q xs') + wire((190, 472), (190, 467)) + oplus(190, 458, *RES_E1) + wire((190, 450), (190, 437)))
    s.append(box(100, 414, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((190, 414), (190, 395)))
    s.append(box(100, 358, 180, 36, 'ffn', [('Feed', ''), ('Forward', '')], *FFN))
    s.append(wire((190, 358), (190, 347)) + oplus(190, 338, *RES_E2))
    s.append(wire((190, 566), (294, 566), (294, 458), (199, 458)) + dot(190, 566))
    s.append(wire((190, 446), (294, 446), (294, 338), (199, 338)) + dot(190, 446))
    s.append(wire((190, 330), (190, 289)))
    s.append(box(100, 266, 180, 22, 'norm', [('LayerNorm', '')], *H_TIP))
    s.append(f'<g class="blk"{attr(*H_TIP)}>' + text(198, 256, 'H: B×N×256', 'start', 'q sm') + '</g>')
    if standalone:
        s.append(wire((190, 266), (190, 196), flow=('H', 6.6)))
        s.append(text(190, 186, 'H, h_q = H[N], h_j = H[67…66+n]', cls='sm'))
    return ''.join(s)


def heads(standalone):
    s = [text(430, 44, 'Heads', 'start', 'ttl')]
    s.append(box(430, 340, 200, 40, 'head', [('Support head', 'bold'), ('p(s): B×(n+1)', 'q sm')],
                 'Picks the table or a placed object to rest the new object on; q: the query from the new object’s class $c$ and size $\tilde b$; h_j: the table or placed object’s token (the table’s is learned, the objects’ come from H).',
                 r'q=\mathrm{MLP}\big(h_q+E(c)+W_b\log\tilde b\big),\quad p(s{=}j)=\mathrm{softmax}_j\!\Big(\tfrac{(W_kh_j)^{\top}q}{\sqrt{256}}\Big),\ j\in\{\text{table},1,\dots,n\}'))
    s.append(wire((530, 412), (530, 381), flow=('c', 12.8)))
    s.append(text(530, 425, 'sample c ~ p′(c)'))
    s.append(wire((530, 450), (530, 432), flow=('tilted', 11.6)))
    s.append(box(430, 450, 200, 70, 'claude',
                 [('', ''), ('prompt → score s_c', 'sm claudet'), ('ℓ_c + λ log s_c − ρ n_c', 'sm claudet')],
                 'ℓ_c: the model’s logit for class c; s_c: Claude’s score for c (optional); n_c: copies of c on the table.',
                 r'\tilde\ell_c=\ell_c+\lambda\log s_c-\rho\,n_c,\quad c\sim\mathrm{softmax}(\tilde\ell),\quad \lambda=2,\ \rho=1.5',
                 extra=' stroke-dasharray="5 3"'))
    s.append('<text x="450" y="475" text-anchor="middle" class="cli-spark" pointer-events="none">✻</text>')
    s.append(text(466, 473, 'Claude Haiku (optional)', 'start', 'bold claudet'))
    s.append(wire((530, 560), (530, 521), flow=('logits', 8.6)))
    s.append(box(430, 560, 200, 40, 'head', [('Class head', 'bold'), ('logits: B×198', 'q sm')],
                 'h_q: the query token’s output.',
                 r'\ell=W_c\,h_q+b_c\in\mathbb{R}^{B\times198},\quad 197\ \text{classes}+\text{stop}'))
    if standalone:
        s.append(wire((530, 650), (530, 601), flow=('h_q', 6.8)) + text(530, 664, 'h_q: B×256', cls='sm'))
        s.append(wire((380, 360), (429, 360)) + text(376, 364, 'h_j', 'end', 'sm'))
        s.append(wire((590, 421), (660, 421), flow=('c', 12.8)) + text(664, 425, 'c', 'start', 'sm'))
        s.append(wire((631, 360), (676, 360), flow=('support', 14.0)) + text(680, 364, 'h_s', 'start', 'sm'))
    return ''.join(s)


RES_D = [('y: the placement token.', r'y\leftarrow y+\mathrm{SA}(\mathrm{LN}(y))'),
         ('y: the placement token; H: the encoder output.', r'y\leftarrow y+\mathrm{CA}(\mathrm{LN}(y),H)'),
         ('y: the placement token.', r'y\leftarrow y+\mathrm{FFN}(\mathrm{LN}(y))')]


def decoder(standalone):
    s = [text(700, 44, 'Pose decoder (flow matching)', 'start', 'ttl')]
    ins = [(730, None, None, ['Linear'], 'h_s: the chosen support’s token.', r'W_s\,h_s,\quad h_s=H[s]\in\mathbb{R}^{B\times256}'),
           (800, None, None, ['Embed'], 'c: the sampled class; E_cls: the class table the encoder also uses.', r'E_{\text{cls}}[c]\in\mathbb{R}^{256}'),
           (870, 'noisy', 'x_t: B×4', ['Fourier', 'Linear'],
            'Δx, Δy: offset from the support; θ: yaw, doubled so a 180° turn looks the same.',
            r'W_x\big[\gamma(\Delta x,\Delta y),\,\cos2\theta,\,\sin2\theta\big],\ W_x\in\mathbb{R}^{256\times28}'),
           (940, 'size', 'log b: B×3', ['Linear'], 'b: the box size; μ, σ: mean and spread of log b in the data.',
            r'W_b\log\tilde b,\quad \log\tilde b=(\log b-\mu)/\sigma\in\mathbb{R}^3'),
           (1010, 'time', 't: B', ['sinus.', 'MLP'], 't: flow time, 0 to 1; ω_k: 32 frequencies.',
            r'\mathrm{MLP}\big([\sin(1000\,t\,\omega_k),\cos(1000\,t\,\omega_k)]_{k=0}^{31}\big),\quad \omega_k=1000^{-k/32}')]
    for x, name, dims, label, tip, math in ins:
        if name:
            s.append(text(x, 720, name) + text(x, 733, dims, cls='q sm'))
            s.append(wire((x, 707), (x, 687), flow={870: ('x0', 15.8), 940: ('size', 16.4), 1010: ('t', 17.0)}.get(x)))
        s.append(box(x - 31, 652, 62, 34, 'emb', [(l, 'sm') for l in label], tip, math))
        s.append(wire((x, 652), (870 + (x - 870) * 0.07, 616 + 9), head=True))
    s.append(text(735, 720, 'support', 'start') + text(735, 733, 'h_s: B×256', 'start', 'q sm'))
    s.append(text(805, 720, 'class', 'start') + text(805, 733, 'c: B', 'start', 'q sm'))
    s.append(oplus(870, 616, 'y⁰: the decoder’s one input token.',
                   r'y^{0}=W_s h_s+E(c)+W_x\gamma(x_t)+W_b\log\tilde b+\mathrm{MLP}_t(t)\in\mathbb{R}^{B\times1\times256}', r=10))
    s.append(text(886, 612, 'y: B×1×256', 'start', 'q sm'))
    s.append(wire((870, 606), (870, 571)))
    s.append('<rect x="750" y="262" width="240" height="324" rx="10" class="box stack"/>')
    s.append(text(742, 426, '4×', 'end', 'bold') + text(742, 440, 'in series', 'end', 'q sm'))
    s.append(box(780, 548, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((870, 548), (870, 538)) + text(878, 546, 'ỹ', 'start', 'q xs'))
    s.append(box(780, 503, 180, 34, 'attn', [('Self-Attention', ''), ('W_Q ỹ · W_K ỹ · W_V ỹ', 'xs')],
                 'ỹ: the normalised placement token, the only key, so softmax gives 1.',
                 r'Q=W_Q\tilde y;\quad K=W_K\tilde y;\quad V=W_V\tilde y\quad(\text{each }256\times1);\quad A=\mathrm{softmax}(K^{\top}Q/\sqrt{32})=1;\quad \mathrm{out}=W_OW_V\,\tilde y\quad(256\times1)'))
    s.append(text(880, 498, 'B×1×256', 'start', 'q xs') + wire((870, 503), (870, 497)) + oplus(870, 488, *RES_D[0]) + wire((870, 480), (870, 473)))
    s.append(box(780, 450, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((870, 450), (870, 439)) + text(878, 447, 'ỹ', 'start', 'q xs'))
    s.append(box(780, 396, 180, 42, 'attn', [('Multi-Head', ''), ('Cross-Attention', ''), ('W_Q ỹ · W_K H · W_V H', 'xs')],
                 'ỹ: the normalised placement token; H: the encoder tokens, one per column; A_h: head h’s weights over them.',
                 r'Q=W_Q\tilde y\quad(256\times1);\quad K=W_KH;\quad V=W_VH\quad(\text{each }256\times N);\quad A_h=\mathrm{softmax}(K_h^{\top}Q_h/\sqrt{32})\quad(N\times1);\quad \mathrm{out}=W_O\,[V_1A_1;\dots;V_8A_8]\quad(256\times1)'))
    s.append(text(880, 391, 'B×1×256', 'start', 'q xs') + wire((870, 396), (870, 391)) + oplus(870, 382, *RES_D[1]) + wire((870, 374), (870, 367)))
    s.append(box(780, 344, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((870, 344), (870, 331)))
    s.append(box(780, 294, 180, 36, 'ffn', [('Feed', ''), ('Forward', '')], *FFN))
    s.append(wire((870, 294), (870, 285)) + oplus(870, 276, *RES_D[2]))
    s.append(wire((870, 578), (766, 578), (766, 488), (861, 488)) + dot(870, 578))
    s.append(wire((870, 478), (766, 478), (766, 382), (861, 382)) + dot(870, 478))
    s.append(wire((870, 372), (766, 372), (766, 276), (861, 276)) + dot(870, 372))
    s.append(wire((870, 268), (870, 239)))
    s.append(box(780, 216, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((870, 216), (870, 201)))
    s.append(box(780, 172, 180, 28, 'head', [('Linear → v_θ: B×4', '')], 'y⁽⁴⁾: the token after 4 layers.',
                 r'v_\theta=W_v\,\mathrm{LN}(y^{(4)})+b_v\in\mathbb{R}^{B\times4}'))
    s.append(wire((870, 172), (870, 152), flow=('v', 18.4)))
    s.append(f'<g class="blk"{attr("x_k: the placement after step k; x₀: Gaussian noise.", r"x_{k+1}=x_k+\tfrac{1}{50}\,v_\theta\big(x_k,\tfrac{k}{50}\big),\quad x_0\sim\mathcal{N}(0,I)\in\mathbb{R}^{B\times4}")}>'
             + text(870, 144, 'Euler × 50: x ← x + v_θ/50', cls='bold') + ghost((870, 96), (870, 70), flow=('placed', 20.0)) + text(870, 128, 'placement: B×4 (Δx, Δy, cos 2θ, sin 2θ)', cls='q sm') + '</g>')
    s.append(text(1000, 410, 'H', 'start', 'q sm'))
    if standalone:
        s.append(wire((1050, 418), (961, 418), flow=('H', 6.6)))
        s.append(wire((676, 770), (730, 770), (730, 687), head=True, flow=('h_s', 14.8)) + text(672, 774, 'h_s', 'end', 'sm'))
        s.append(wire((660, 784), (800, 784), (800, 687), head=True, flow=('c', 12.8)) + text(656, 788, 'c', 'end', 'sm'))
    return ''.join(s)


def connectors():
    """The wires between the three parts; laid out so that none crosses another."""
    return ''.join([
        wire((190, 266), (190, 18), (1050, 18), (1050, 418), (961, 418), flow=('H', 6.6)),            # H -> cross-attention K, V
        dot(190, 236) + wire((190, 236), (392, 236), (392, 640), (530, 640), (530, 601), flow=('h_q', 6.8)),   # h_q -> class head
        dot(190, 210) + wire((190, 210), (408, 210), (408, 360), (429, 360)),         # h_j -> support head
        text(300, 231, 'h_q: B×256', 'start', 'q sm') + text(230, 205, 'h_j: B×n×256', 'start', 'q sm'),
        wire((590, 421), (660, 421), (660, 784), (800, 784), (800, 687), flow=('c', 12.8)),             # c -> decoder class input
        wire((631, 360), (676, 360), (676, 770), (730, 770), (730, 687), flow=('h_s', 14.8)),             # h_s -> decoder support input
    ])


def svg(view, label, body):
    return f'<svg class="diagram" viewBox="{view}" role="img" aria-label="{label}">{body}</svg>'


FIG2 = svg('0 0 1070 800', 'Full architecture: scene encoder, heads with optional Claude Haiku guidance, flow-matching pose decoder',
           encoder(False) + heads(False) + decoder(False) + connectors())
ENC = svg('0 170 380 580', 'Scene encoder', encoder(True))
HEADS = svg('360 320 340 360', 'Class and support heads', heads(True))
DEC = svg('640 30 430 770', 'Pose decoder', decoder(True))

if __name__ == '__main__':
    page = PAGE.read_text()
    for name, new in [('Full architecture', FIG2), ('Scene encoder', ENC), ('Class and support heads', HEADS), ('Pose decoder', DEC)]:
        page, k = re.subn(rf'<svg class="diagram" viewBox="[^"]*" role="img" aria-label="{re.escape(name)}[^"]*">.*?</svg>',
                          lambda _: new, page, count=1, flags=re.S)
        assert k == 1, f'no diagram svg labelled {name!r} in index.html'
    PAGE.write_text(page)
    print('diagrams written into', PAGE)
