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
        math = r'\begin{gathered}' + r'\\'.join(part.strip() for part in math.split(r';\quad')) + r'\end{gathered}'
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


def wire(*pts, head=True, cls='ln'):
    d = 'M' + ' L'.join(f'{x},{y}' for x, y in pts)
    return f'<path d="{d}" class="{cls}"{" marker-end=\"url(#ar)\"" if head else ""}/>'


def dot(x, y):
    return f'<circle cx="{x}" cy="{y}" r="2.6" fill="#141414"/>'


def text(x, y, s, anchor='middle', cls=''):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}">{s}</text>'


# ---- the math of each block, in this model's terms ----------------------------------------------------------
LN = ('x: one token’s 256 features; μ, σ²: their mean and variance; ε = 10⁻⁵; γ, β: learned 256-d scale and shift.',
      r'\mu=\tfrac{1}{256}\textstyle\sum_i x_i,\ \ \sigma^2=\tfrac{1}{256}\sum_i(x_i-\mu)^2;\quad \mathrm{LN}(x)=\gamma\odot(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta')
FFN = ('x: one 256-d token; W₁, b₁, W₂, b₂: learned, shared by every token.',
       r'\mathrm{FFN}(x)=W_2\,\mathrm{ReLU}(W_1x+b_1)+b_2;\quad W_1:1024\times256,\ \ W_2:256\times1024')
SELF = ('X̃: the N scene tokens after LayerNorm, as columns; W_Q, W_K, W_V, W_O: this layer’s own, learned 256×256; Q_h, K_h, V_h: the 32 rows of head h; A_h: head h’s attention weights, each column sums to 1.',
        r'Q=W_Q\tilde X,\ \ K=W_K\tilde X,\ \ V=W_V\tilde X\quad(256\times N);\quad A_h=\mathrm{softmax}(K_h^{\top}Q_h/\sqrt{32})\quad(N\times N,\ h=1..8);\quad \mathrm{out}=W_O\,[V_1A_1;\dots;V_8A_8]')
RES_E1 = ('X: the 256×N scene tokens.', r'X\leftarrow X+\mathrm{MHA}(\mathrm{LN}(X))')
RES_E2 = ('X: the 256×N scene tokens.', r'X\leftarrow X+\mathrm{FFN}(\mathrm{LN}(X))')
GAMMA = r'\gamma(u)=\big[u,\ \sin(2^{k-1}u),\ \cos(2^{k-1}u)\big]_{k=0}^{5}'


def encoder(standalone):
    s = [text(20, 44, 'Scene encoder', 'start', 'ttl')]
    ins = [(50, 'outline', 'B×64×2', ['Fourier', 'Linear'],
            'p_i: point i of 64 on the outline (x, y); s_xy: the XY scale, 0.31 m; γ: Fourier features; W_o: learned 256×26.',
            r'e_i=W_o\,\gamma(p_i/s_{xy})\in\mathbb{R}^{256},\ p_i\in\mathbb{R}^2,\ ' + GAMMA + r'\in\mathbb{R}^{26}'),
           (120, 'source', 'B', ['Embed'], 'd: the dataset, one of 4; E_src: learned, one row per dataset.',
            r'e_{\text{src}}=E_{\text{src}}[d],\quad E_{\text{src}}\in\mathbb{R}^{4\times256}'),
           (190, 'type', 'B', ['Embed'], 'τ: the table type, one of 7; E_type: learned, one row per type.',
            r'e_{\text{type}}=E_{\text{type}}[\tau],\quad E_{\text{type}}\in\mathbb{R}^{7\times256}'),
           (260, 'objects', 'B×n×8', ['Fourier+', 'Lin+Emb'],
            'x_j, y_j, z_j: object j’s position; b̃_j: its normalised size; θ_j: its yaw; c_j: its class; W_p: learned 256×44.',
            r'e_j=W_p\big[\gamma(x_j,y_j,z_j),\,\log\tilde b_j,\,\cos2\theta_j,\,\sin2\theta_j\big]+E_{\text{cls}}[c_j],\ W_p\in\mathbb{R}^{256\times44}'),
           (330, 'query', 'learned', ['learned', 'q₀'], 'q₀: one learned 256-d token; its output $h_q$ chooses the next object.',
            r'q_0\in\mathbb{R}^{256}\ \text{(a parameter, the same for every table)}')]
    for x, name, dims, label, tip, math in ins:
        s.append(text(x, 720, name) + text(x, 733, dims, cls='q sm'))
        s.append(wire((x, 707), (x, 671)))
        s.append(box(x - 31, 636, 62, 34, 'emb', [(l, 'sm') for l in label], tip, math))
        s.append(wire((x, 636), (x, 612), head=False) + dot(x, 612))
    for x, d in [(50, '64'), (120, '1'), (190, '1'), (260, 'n'), (330, '1')]:
        s.append(text(x + 4, 628, f'{d}×256', 'start', 'q xs'))
    # the bus: wires join, one thick line carries all tokens up, the slash gives its width
    s.append(f'<g class="blk"{attr("The token rows are stacked into one sequence; empty object slots are masked out of attention.", r"X=[\,e_1\cdots e_{64}\ \ e_{\text{src}}\ \ e_{\text{type}}\ \ e_1\cdots e_n\ \ q_0\,];\quad 256\times N,\ \ N=64+2+n+1")}>'
             '<rect x="40" y="574" width="300" height="50" fill="none" pointer-events="all"/><path d="M50,612 H330" class="bus"/><path d="M190,612 V573" class="bus"/>'
             + wire((190, 573), (190, 557))
             + '<path d="M183,598 L197,586" class="ln"/>'
             + text(204, 589, 'concat', 'start', 'sm') + text(204, 601, '(64+2+n+1) × 256', 'start', 'q sm') + '</g>')
    s.append('<rect x="70" y="318" width="240" height="254" rx="10" class="box stack"/>')
    s.append(text(62, 445, '6×', 'end', 'bold') + text(62, 459, 'in series', 'end', 'q sm'))
    s.append(box(100, 534, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((190, 534), (190, 515)) + text(198, 529, 'X̃: 256×N', 'start', 'q xs'))
    s.append(box(100, 472, 180, 42, 'attn', [('Multi-Head', ''), ('Self-Attention', ''), ('W_Q X̃ · W_K X̃ · W_V X̃', 'xs')], *SELF))
    s.append(wire((190, 472), (190, 467)) + oplus(190, 458, *RES_E1) + wire((190, 450), (190, 437)))
    s.append(box(100, 414, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((190, 414), (190, 395)))
    s.append(box(100, 358, 180, 36, 'ffn', [('Feed', ''), ('Forward', '')], *FFN))
    s.append(wire((190, 358), (190, 347)) + oplus(190, 338, *RES_E2))
    s.append(wire((190, 566), (294, 566), (294, 458), (199, 458)) + dot(190, 566))
    s.append(wire((190, 446), (294, 446), (294, 338), (199, 338)) + dot(190, 446))
    s.append(wire((190, 330), (190, 289)))
    s.append(box(100, 266, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(text(198, 256, 'H: B×N×256', 'start', 'q sm'))
    if standalone:
        s.append(wire((190, 266), (190, 196)))
        s.append(text(190, 186, 'H, h_q = H[N], h_j = H[67…66+n]', cls='sm'))
    return ''.join(s)


def heads(standalone):
    s = [text(430, 44, 'Heads', 'start', 'ttl')]
    s.append(box(430, 340, 200, 40, 'head', [('Support head', 'bold'), ('p(s): B×(n+1)', 'q sm')],
                 'h_q: the query token’s output; c, b̃: the sampled class and size; h_j: the token of the table or placed object j; W_k, W_b: learned.',
                 r'q=\mathrm{MLP}\big(h_q+E(c)+W_b\log\tilde b\big),\quad p(s{=}j)=\mathrm{softmax}_j\!\Big(\tfrac{(W_kh_j)^{\top}q}{\sqrt{256}}\Big),\ j\in\{\text{table},1,\dots,n\}'))
    s.append(wire((530, 412), (530, 381)))
    s.append(text(530, 425, 'sample c ~ p′(c)'))
    s.append(wire((530, 450), (530, 432)))
    s.append(box(430, 450, 200, 70, 'claude',
                 [('', ''), ('prompt → score s_c', 'sm claudet'), ('ℓ_c + λ log s_c − ρ n_c', 'sm claudet')],
                 'ℓ_c: the model’s logit for class c; s_c: Claude Haiku’s score for c against the prompt (optional); n_c: copies of c on the table; λ, ρ: tilt and repeat weights.',
                 r'\tilde\ell_c=\ell_c+\lambda\log s_c-\rho\,n_c,\quad c\sim\mathrm{softmax}(\tilde\ell),\quad \lambda=2,\ \rho=1.5',
                 extra=' stroke-dasharray="5 3"'))
    s.append('<use href="#spark" x="440" y="458" width="20" height="20" pointer-events="none"/>')
    s.append(text(466, 473, 'Claude Haiku (optional)', 'start', 'bold claudet'))
    s.append(wire((530, 560), (530, 521)))
    s.append(box(430, 560, 200, 40, 'head', [('Class head', 'bold'), ('logits: B×198', 'q sm')],
                 'h_q: the query token’s output; W_c: learned 198×256.',
                 r'\ell=W_c\,h_q+b_c\in\mathbb{R}^{B\times198},\quad 197\ \text{classes}+\text{stop}'))
    if standalone:
        s.append(wire((530, 650), (530, 601)) + text(530, 664, 'h_q: B×256', cls='sm'))
        s.append(wire((380, 360), (429, 360)) + text(376, 364, 'h_j', 'end', 'sm'))
        s.append(wire((590, 421), (660, 421)) + text(664, 425, 'c', 'start', 'sm'))
        s.append(wire((631, 360), (676, 360)) + text(680, 364, 'h_s', 'start', 'sm'))
    return ''.join(s)


RES_D = [('y: the 256×1 placement token.', r'y\leftarrow y+\mathrm{SA}(\mathrm{LN}(y))'),
         ('y: the 256×1 placement token; H: the encoder output.', r'y\leftarrow y+\mathrm{CA}(\mathrm{LN}(y),H)'),
         ('y: the 256×1 placement token.', r'y\leftarrow y+\mathrm{FFN}(\mathrm{LN}(y))')]


def decoder(standalone):
    s = [text(700, 44, 'Pose decoder (flow matching)', 'start', 'ttl')]
    ins = [(730, None, None, ['Linear'], 's: the sampled support; h_s: its encoder token; W_s: learned 256×256.', r'W_s\,h_s,\quad h_s=H[s]\in\mathbb{R}^{B\times256}'),
           (800, None, None, ['Embed'], 'c: the sampled class; E_cls: the encoder’s class table, shared.', r'E_{\text{cls}}[c]\in\mathbb{R}^{256}'),
           (870, 'noisy', 'x_t: B×4', ['Fourier', 'Linear'],
            'Δx, Δy: offset from the support’s anchor; θ: yaw, doubled so a turn of 180° gives the same box; W_x: learned 256×28.',
            r'W_x\big[\gamma(\Delta x,\Delta y),\,\cos2\theta,\,\sin2\theta\big],\ W_x\in\mathbb{R}^{256\times28}'),
           (940, 'size', 'log b: B×3', ['Linear'], 'b: the box size (x, y, z); μ, σ: mean and spread of log b in the data; W_b: learned 256×3.',
            r'W_b\log\tilde b,\quad \log\tilde b=(\log b-\mu)/\sigma\in\mathbb{R}^3'),
           (1010, 'time', 't: B', ['sinus.', 'MLP'], 't ∈ [0, 1]: flow time; ω_k: 32 frequencies; MLP: two layers with GELU.',
            r'\mathrm{MLP}\big([\sin(1000\,t\,\omega_k),\cos(1000\,t\,\omega_k)]_{k=0}^{31}\big),\quad \omega_k=1000^{-k/32}')]
    for x, name, dims, label, tip, math in ins:
        if name:
            s.append(text(x, 720, name) + text(x, 733, dims, cls='q sm'))
            s.append(wire((x, 707), (x, 687)))
        s.append(box(x - 31, 652, 62, 34, 'emb', [(l, 'sm') for l in label], tip, math))
        s.append(wire((x, 652), (870 + (x - 870) * 0.07, 616 + 9), head=True))
    s.append(text(735, 720, 'support', 'start') + text(735, 733, 'h_s: B×256', 'start', 'q sm'))
    s.append(text(805, 720, 'class', 'start') + text(805, 733, 'c: B', 'start', 'q sm'))
    s.append(oplus(870, 616, 'y⁰: the decoder’s single input token.',
                   r'y^{0}=W_s h_s+E(c)+W_x\gamma(x_t)+W_b\log\tilde b+\mathrm{MLP}_t(t)\in\mathbb{R}^{B\times1\times256}', r=10))
    s.append(text(886, 612, 'y: B×1×256', 'start', 'q sm'))
    s.append(wire((870, 606), (870, 571)))
    s.append('<rect x="750" y="262" width="240" height="324" rx="10" class="box stack"/>')
    s.append(text(742, 426, '4×', 'end', 'bold') + text(742, 440, 'in series', 'end', 'q sm'))
    s.append(box(780, 548, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((870, 548), (870, 538)) + text(878, 546, 'ỹ', 'start', 'q xs'))
    s.append(box(780, 503, 180, 34, 'attn', [('Self-Attention', ''), ('W_Q ỹ · W_K ỹ · W_V ỹ', 'xs')],
                 'ỹ: the placement token after LayerNorm, the only key, so the softmax is 1; W_Q, W_K, W_V, W_O: this layer’s own, learned 256×256.',
                 r'Q=W_Q\tilde y,\ \ K=W_K\tilde y,\ \ V=W_V\tilde y\quad(256\times1);\quad A=\mathrm{softmax}(K^{\top}Q/\sqrt{32})=1;\quad \mathrm{out}=W_OW_V\,\tilde y'))
    s.append(wire((870, 503), (870, 497)) + oplus(870, 488, *RES_D[0]) + wire((870, 480), (870, 473)))
    s.append(box(780, 450, 180, 22, 'norm', [('LayerNorm', '')], *LN))
    s.append(wire((870, 450), (870, 439)) + text(878, 447, 'ỹ', 'start', 'q xs'))
    s.append(box(780, 396, 180, 42, 'attn', [('Multi-Head', ''), ('Cross-Attention', ''), ('W_Q ỹ · W_K H · W_V H', 'xs')],
                 'ỹ: the placement token after LayerNorm; H: the N encoder tokens as columns; W_Q, W_K, W_V, W_O: this layer’s own, learned 256×256; A_h: head h’s weights over the N tokens.',
                 r'Q=W_Q\tilde y\ (256\times1),\ \ K=W_KH,\ \ V=W_VH\ (256\times N);\quad A_h=\mathrm{softmax}(K_h^{\top}Q_h/\sqrt{32})\quad(N\times1);\quad \mathrm{out}=W_O\,[V_1A_1;\dots;V_8A_8]'))
    s.append(wire((870, 396), (870, 391)) + oplus(870, 382, *RES_D[1]) + wire((870, 374), (870, 367)))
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
    s.append(box(780, 172, 180, 28, 'head', [('Linear → v_θ: B×4', '')], 'y⁽⁴⁾: the token after 4 layers; W_v: learned 4×256.',
                 r'v_\theta=W_v\,\mathrm{LN}(y^{(4)})+b_v\in\mathbb{R}^{B\times4}'))
    s.append(wire((870, 172), (870, 152)))
    s.append(f'<g class="blk"{attr("x_k: the placement after k of 50 steps; x₀: Gaussian noise; x₅₀: the output.", r"x_{k+1}=x_k+\tfrac{1}{50}\,v_\theta\big(x_k,\tfrac{k}{50}\big),\quad x_0\sim\mathcal{N}(0,I)\in\mathbb{R}^{B\times4}")}>'
             + text(870, 144, 'Euler × 50: x ← x + v_θ/50', cls='bold') + text(870, 128, 'placement: B×4 (Δx, Δy, cos 2θ, sin 2θ)', cls='q sm') + '</g>')
    s.append(text(1000, 410, 'H', 'start', 'q sm'))
    if standalone:
        s.append(wire((1050, 418), (961, 418)))
        s.append(wire((676, 770), (730, 770), (730, 687), head=True) + text(672, 774, 'h_s', 'end', 'sm'))
        s.append(wire((660, 784), (800, 784), (800, 687), head=True) + text(656, 788, 'c', 'end', 'sm'))
    return ''.join(s)


def connectors():
    """The wires between the three parts; laid out so that none crosses another."""
    return ''.join([
        wire((190, 266), (190, 18), (1050, 18), (1050, 418), (961, 418)),            # H -> cross-attention K, V
        dot(190, 236) + wire((190, 236), (392, 236), (392, 640), (530, 640), (530, 601)),   # h_q -> class head
        dot(190, 210) + wire((190, 210), (408, 210), (408, 360), (429, 360)),         # h_j -> support head
        text(300, 231, 'h_q: B×256', 'start', 'q sm') + text(230, 205, 'h_j: B×(n+1)×256', 'start', 'q sm'),
        wire((590, 421), (660, 421), (660, 784), (800, 784), (800, 687)),             # c -> decoder class input
        wire((631, 360), (676, 360), (676, 770), (730, 770), (730, 687)),             # h_s -> decoder support input
    ])


def svg(view, label, body):
    return f'<svg class="diagram" viewBox="{view}" role="img" aria-label="{label}">{body}</svg>'


FIG2 = svg('0 0 1070 800', 'Full architecture: scene encoder, heads with optional Claude Haiku guidance, flow-matching pose decoder',
           encoder(False) + heads(False) + decoder(False) + connectors())
ENC = svg('0 170 380 580', 'Scene encoder', encoder(True))
HEADS = svg('360 320 340 360', 'Class and support heads', heads(True))
DEC = svg('640 110 430 690', 'Pose decoder', decoder(True))

if __name__ == '__main__':
    page = PAGE.read_text()
    for name, new in [('Full architecture', FIG2), ('Scene encoder', ENC), ('Class and support heads', HEADS), ('Pose decoder', DEC)]:
        page, k = re.subn(rf'<svg class="diagram" viewBox="[^"]*" role="img" aria-label="{re.escape(name)}[^"]*">.*?</svg>',
                          lambda _: new, page, count=1, flags=re.S)
        assert k == 1, f'no diagram svg labelled {name!r} in index.html'
    PAGE.write_text(page)
    print('diagrams written into', PAGE)
