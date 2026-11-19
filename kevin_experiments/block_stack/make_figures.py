"""Draws 3D data, noising, training and denoising figures from the trained block model.

Run from the repo root: python kevin_experiments/block_stack/make_figures.py
"""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
HERE = Path('kevin_experiments/block_stack')
FIGS = HERE / 'results/figures'
FIGS.mkdir(parents=True, exist_ok=True)
os.environ['BLOCK_OUT'] = str(HERE / 'results')

# Reuses the notebook's setup, model, data and sampler so the figures match the trained run.
code = [''.join(c['source']) for c in json.load(open(HERE / 'block_stack_gnn.ipynb'))['cells']
        if c['cell_type'] == 'code']
for cell in code[:5]:
    exec(cell)
exec(code[6][:code[6].index('directions = lambda')])

from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

device = torch.device('cpu')
model = BlockUNet(64)
model.load_state_dict(torch.load(HERE / 'results/block_unet.pt', map_location='cpu'))
model.eval()

PLACED, MOVING, TARGET, INK, MUTED = '#C9B79C', '#D9622B', '#2F6F73', '#2B2B2B', '#8A8A8A'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.titlesize': 10,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'savefig.facecolor': 'white', 'figure.facecolor': 'white'})
torch.manual_seed(7)
sample = towers[-1]

CORNERS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
FACES = (((1, 3, 7, 5), 1.0), ((0, 1, 5, 4), 0.86), ((2, 6, 7, 3), 0.72),
         ((0, 2, 3, 1), 0.78), ((4, 5, 7, 6), 0.66), ((0, 4, 6, 2), 0.5))
EDGES = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7))


# Converts box coordinates to drawing units, where one block is one unit wide.
def world(p):
    return torch.stack([p[..., 0] / 2, p[..., 1] / 2, (p[..., 2] + 1) * (BLOCKS - 1) / 2 + 0.5], -1)


# Draws solid blocks in one collection so their faces are depth-sorted together.
def draw_blocks(ax, points, colors):
    centres = world(points).reshape(-1, 3).numpy()
    colors = [colors] * len(centres) if isinstance(colors, str) else colors
    polygons, fills = [], []
    for centre, color in zip(centres, colors):
        for face, light in FACES:
            polygons.append((centre + CORNERS)[list(face)])
            fills.append(tuple(c * light for c in to_rgb(color)))
    if polygons:
        ax.add_collection3d(Poly3DCollection(polygons, facecolors=fills, edgecolors=INK, linewidths=0.4,
                                             zsort='average', zorder=3))


# Outlines the correct placement of the moving block.
def draw_target(ax, point):
    corners = world(point).numpy() + CORNERS
    ax.add_collection3d(Line3DCollection([corners[list(edge)] for edge in EDGES], colors=TARGET,
                                         linewidths=1.1, linestyles='--', zorder=6))


# Draws a path through space and its shadow on the table.
def draw_path(ax, points, style='-', width=1.2):
    path = world(points).numpy()
    ax.plot(path[:, 0], path[:, 1], path[:, 2], color=MOVING, ls=style, lw=width, zorder=5)
    ax.plot(path[:, 0], path[:, 1], np.zeros(len(path)), color=MOVING, ls=style, lw=0.8, alpha=0.3, zorder=1)


def draw_points(ax, points, color=MOVING, size=24, marker='o'):
    x, y, z = world(points).reshape(-1, 3).numpy().T
    edge = {'edgecolors': INK, 'linewidths': 0.4} if marker == 'o' else {'linewidths': 1.3}
    ax.scatter(x, y, z, s=size, c=color, marker=marker, depthshade=False, zorder=7, **edge)


def draw_ring(ax, height=0.0):
    angle = np.linspace(0, 2 * np.pi, 80)
    ax.plot(np.cos(angle) / 2, np.sin(angle) / 2, np.full(80, height), color=MUTED, ls=':', lw=0.8, zorder=2)


def add_scene(fig, spec, title=None, top=14.0, lim=2.4, elev=20, azim=-60):
    ax = fig.add_subplot(spec, projection='3d', computed_zorder=False)
    set_scene(ax, title, top, lim, elev, azim)
    return ax


def set_scene(ax, title=None, top=14.0, lim=2.4, elev=20, azim=-60):
    ax.view_init(elev, azim)
    ax.set_axis_off()
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(0, top))
    ax.set_box_aspect((2 * lim, 2 * lim, top), zoom=0.98)
    ground = [[(-lim, -lim, 0), (lim, -lim, 0), (lim, lim, 0), (-lim, lim, 0)]]
    ax.add_collection3d(Poly3DCollection(ground, facecolors='#EDF1F1', edgecolors='#C9D3D4', linewidths=0.6, zorder=0))
    draw_ring(ax)
    if title:
        ax.set_title(title, y=1.0)


def save(fig, name):
    fig.savefig(FIGS / name, dpi=150, bbox_inches='tight')
    plt.close(fig)


# Samples starting noise that stays inside the drawn scene.
def view_noise(n):
    noise = torch.randn(n, 1, 3)
    noise[..., :2] = noise[..., :2].clamp(-1.8, 1.8)
    noise[..., 2] = noise[..., 2].clamp(-1, 1.05)
    return noise


# Integrates one moving block and keeps every Euler state.
@torch.inference_mode()
def flow(placed, noise, num_ts=50):
    k, x, states = placed.shape[1], noise, [noise]
    flag = torch.zeros(len(x), k + 1, 1)
    flag[:, k] = 1
    for i in range(num_ts):
        t = torch.full((len(x),), i / num_ts)
        x = x + model(torch.cat([placed, x], 1), flag, t)[:, k:] / num_ts
        states.append(x)
    return torch.stack(states)


# 1. The input data: one (12, 3) array and both spiral directions.
def fig_data():
    fig = plt.figure(figsize=(13, 6))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.15])
    ax = fig.add_subplot(grid[0])
    ax.imshow(sample.numpy(), cmap='BrBG', vmin=-1.2, vmax=1.2, aspect='auto')
    for row, values in enumerate(sample.tolist()):
        for col, value in enumerate(values):
            ax.text(col, row, f'{value:.2f}', ha='center', va='center', fontsize=8, color=INK)
    ax.set(xticks=range(3), xticklabels=['x', 'y', 'z'], yticks=range(12), yticklabels=range(1, 13), ylabel='block')
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.set_title('One training example, shape (12, 3)', pad=22)

    for spec, tower, name in ((grid[1], towers[turn[:, 0] == 1][0], 'Counter-clockwise spiral'),
                              (grid[2], towers[turn[:, 0] == -1][0], 'Clockwise spiral')):
        ax = add_scene(fig, spec, name, lim=1.8, elev=26)
        draw_blocks(ax, tower, PLACED)
        x, y, z = world(tower).numpy().T
        along = np.linspace(0, BLOCKS - 1, 120)
        angle = np.interp(along, range(BLOCKS), np.unwrap(np.arctan2(y, x)))
        height = np.interp(along, range(BLOCKS), z)
        hx, hy = 1.3 * np.cos(angle), 1.3 * np.sin(angle)
        ax.plot(hx, hy, height, color=TARGET, lw=1.6, zorder=8)
        ax.quiver(hx[-4], hy[-4], height[-4], hx[-1] - hx[-4], hy[-1] - hy[-4], height[-1] - height[-4], color=TARGET,
                  length=2.2, arrow_length_ratio=0.9, linewidth=1.6, zorder=8)
        for i, end in ((0, 'block 1'), (-1, 'block 12')):
            ax.text(hx[i] * 1.12, hy[i] * 1.12, height[i], end, fontsize=8, color=TARGET, ha='center', zorder=9)
    fig.tight_layout()
    save(fig, 'data.png')


# 2. Noising: the placed blocks stay clean while only the next block moves towards noise.
def fig_noising():
    rows, times = (0, 3, 7, 11), (0.0, 0.25, 0.5, 0.75, 1.0)
    fig = plt.figure(figsize=(12.5, 13))
    grid = fig.add_gridspec(len(rows), len(times), wspace=0, hspace=0.02)
    for r, k in enumerate(rows):
        noise = view_noise(1)[0, 0]
        for c, t in enumerate(times):
            ax = add_scene(fig, grid[r, c], f't = {t:g}' if r == 0 else None)
            draw_blocks(ax, sample[:k], PLACED)
            draw_target(ax, sample[k])
            draw_path(ax, torch.stack([noise, sample[k]]), style=':')
            draw_blocks(ax, (1 - t) * noise + t * sample[k], MOVING)
            if c == 0:
                ax.text2D(0.02, 0.5, f'{k} placed', transform=ax.transAxes, rotation=90, ha='center', va='center')
    save(fig, 'noising.png')


# 3. One real training input, with the target velocity and the model's prediction.
@torch.inference_mode()
def fig_training_step():
    k, t = 5, 0.6
    torch.manual_seed(3)
    noise = view_noise(1)[0, 0]
    x_t = sample[:k + 1].clone()
    x_t[k] = (1 - t) * noise + t * sample[k]
    order = torch.randperm(k + 1)
    slot = order.argsort()[k].item()
    flag = torch.zeros(k + 1, 1)
    flag[slot] = 1
    shuffled = x_t[order]
    predicted = model(shuffled[None], flag[None], torch.tensor([t]))[0, slot]
    target = sample[k] - noise

    fig = plt.figure(figsize=(13, 5))
    grid = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.1, 1.1])
    ax = add_scene(fig, grid[0], f'Scene at t = {t}, {k} blocks placed', top=9, lim=2)
    draw_blocks(ax, sample[:k], PLACED)
    draw_target(ax, sample[k])
    draw_blocks(ax, x_t[k], MOVING)

    ax = fig.add_subplot(grid[1])
    matrix = torch.cat([shuffled, flag], 1).numpy()
    ax.imshow(matrix, cmap='BrBG', vmin=-2.2, vmax=2.2, aspect='auto')
    for row, values in enumerate(matrix.tolist()):
        for col, value in enumerate(values):
            ax.text(col, row, f'{value:.2f}' if col < 3 else f'{value:.0f}', ha='center', va='center',
                    color=INK, fontweight='bold' if row == slot else 'normal')
    ax.add_patch(plt.Rectangle((-0.5, slot - 0.5), 4, 1, fill=False, ec=MOVING, lw=2))
    ax.set(xticks=range(4), xticklabels=['x', 'y', 'z', 'moving'], yticks=[])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.set_title('Network input, shuffled', pad=22)

    ax = fig.add_subplot(grid[2])
    positions = np.arange(3)
    ax.bar(positions - 0.19, target.numpy(), 0.36, color=TARGET, label='Target: x₁ − x₀')
    ax.bar(positions + 0.19, predicted.numpy(), 0.36, color=MOVING, label='Model prediction')
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set(xticks=positions, xticklabels=['vx', 'vy', 'vz'], ylabel='Velocity')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title('Loss compares these, on the moving block only')
    fig.tight_layout()
    save(fig, 'training_step.png')


# 4. Denoising: Euler steps carry one block from noise to the top of the tower.
def fig_denoising():
    torch.manual_seed(11)
    k, shown = 6, (0, 10, 20, 30, 40, 50)
    placed = sample[None, :k]
    states = flow(placed, view_noise(1))[:, 0, 0]
    fig = plt.figure(figsize=(15, 4.6))
    grid = fig.add_gridspec(1, len(shown), wspace=0)
    for c, step in enumerate(shown):
        ax = add_scene(fig, grid[c], f'Step {step} of 50, t = {step / 50:.1f}', top=10, lim=2)
        draw_blocks(ax, placed[0], PLACED)
        draw_target(ax, sample[k])
        draw_path(ax, states[:step + 1])
        draw_blocks(ax, states[step], MOVING)
    save(fig, 'denoising.png')


# 5. The direction of the learned velocity around the tower at three flow times.
@torch.inference_mode()
def fig_field():
    k, times = 6, (0.1, 0.5, 0.9)
    axis = torch.linspace(-2, 2, 5)
    xs, ys, zs = torch.meshgrid(axis, axis, torch.linspace(1, 13, 7), indexing='ij')
    drawn = torch.stack([xs, ys, zs], -1).reshape(-1, 3)
    grid = torch.stack([drawn[:, 0] * 2, drawn[:, 1] * 2, (drawn[:, 2] - 0.5) * 2 / (BLOCKS - 1) - 1], -1)[:, None]
    placed = sample[None, :k].expand(len(grid), -1, -1)
    flag = torch.zeros(len(grid), k + 1, 1)
    flag[:, k] = 1
    fig = plt.figure(figsize=(13, 6))
    panels = fig.add_gridspec(1, 3, wspace=0)
    for c, t in enumerate(times):
        v = model(torch.cat([placed, grid], 1), flag, torch.full((len(grid),), t))[:, k]
        ax = add_scene(fig, panels[c], f't = {t}')
        draw_blocks(ax, sample[:k], PLACED)
        draw_target(ax, sample[k])
        ax.quiver(*drawn.T.numpy(), (v[:, 0] / 2).numpy(), (v[:, 1] / 2).numpy(),
                  (v[:, 2] * (BLOCKS - 1) / 2).numpy(), length=0.7, normalize=True, color=MOVING,
                  linewidth=0.7, arrow_length_ratio=0.35, zorder=6)
    save(fig, 'velocity_field.png')


# 6. Where 256 samples land: a ring, then two directions, then one.
def fig_modes():
    torch.manual_seed(5)
    fig = plt.figure(figsize=(12, 5))
    grid = fig.add_gridspec(1, 3, wspace=0)
    titles = ('Block 1: anywhere on the ring', 'Block 2: either direction', 'Block 3: direction is now fixed')
    for k, title in enumerate(titles):
        placed = sample[None, :k].expand(256, -1, -1)
        landed = flow(placed, torch.randn(256, 1, 3))[-1, :, 0]
        ax = add_scene(fig, grid[k], title, top=4, lim=1.5, elev=52)
        draw_blocks(ax, sample[:k], PLACED)
        draw_ring(ax, k + 0.5)
        draw_points(ax, landed.clamp(-2.8, 2.8), size=10)
    save(fig, 'modes.png')


# 7. A generated tower, one block per panel, plus an animation of every denoising step.
def fig_build():
    torch.manual_seed(21)
    placed, trails = torch.empty(1, 0, 3), []
    for k in range(BLOCKS):
        states = flow(placed, view_noise(1))[:, 0, 0]
        trails.append(states)
        placed = torch.cat([placed, states[-1][None, None]], 1)
    tower = placed[0]

    fig = plt.figure(figsize=(17, 4.6))
    grid = fig.add_gridspec(1, BLOCKS, wspace=-0.25)
    for k in range(BLOCKS):
        ax = add_scene(fig, grid[k], str(k + 1), lim=1.5)
        draw_blocks(ax, tower[:k + 1], [PLACED] * k + [MOVING])
    save(fig, 'build_strip.png')

    frames = [(k, step) for k in range(BLOCKS) for step in range(0, 51, 5)]
    fig = plt.figure(figsize=(6, 6.4))
    ax = fig.add_subplot(projection='3d', computed_zorder=False)

    def update(frame):
        k, step = frames[frame]
        ax.cla()
        set_scene(ax, f'Block {k + 1} of 12, t = {step / 50:.1f}', azim=-60 + frame * 1.2)
        draw_blocks(ax, tower[:k], PLACED)
        draw_path(ax, trails[k][:step + 1])
        draw_blocks(ax, trails[k][step], MOVING)

    FuncAnimation(fig, update, frames=len(frames)).save(FIGS / 'denoise.gif', writer=PillowWriter(fps=10), dpi=80)
    plt.close(fig)


# Samples blocks lying on the table, outside the tower's ring.
def table_starts(n):
    angle, radius = torch.rand(n) * 2 * math.pi, 1.6 + torch.rand(n)
    return torch.stack([radius * angle.cos(), radius * angle.sin(), torch.full((n,), -1.0)], -1)[:, None]


# Follows each block and the model's one-shot landing guess, x1_hat = x_t + (1 - t) v.
@torch.inference_mode()
def one_shot_flow(placed, start, num_ts=50):
    k, x, path, guesses = placed.shape[1], start, [start], []
    flag = torch.zeros(len(x), k + 1, 1)
    flag[:, k] = 1
    for i in range(num_ts):
        t = i / num_ts
        v = model(torch.cat([placed, x], 1), flag, torch.full((len(x),), t))[:, k:]
        guesses.append(x + (1 - t) * v)
        x = x + v / num_ts
        path.append(x)
    guesses.append(x)
    return torch.stack(path)[:, :, 0], torch.stack(guesses)[:, :, 0]  # (51, B, 3) each


# Draws the action chunks so far, the current positions and the one-shot guesses.
def draw_one_shot(ax, k, path, guess, step):
    draw_blocks(ax, sample[:k], PLACED)
    draw_target(ax, sample[k])
    for b in range(path.shape[1]):
        draw_path(ax, path[:step + 1, b])
    draw_points(ax, path[step])
    draw_points(ax, guess[step], color=TARGET, size=38, marker='x')


# Action chunks from random table positions, with the one-shot guess at five flow times.
def fig_one_shot():
    torch.manual_seed(4)
    k, starts, steps = 6, 6, (0, 12, 25, 38, 50)
    path, guess = one_shot_flow(sample[None, :k].expand(starts, -1, -1), table_starts(starts))

    fig = plt.figure(figsize=(15, 8.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.7, 1], hspace=0.08)
    scenes, charts = outer[0].subgridspec(1, 5, wspace=0), outer[1].subgridspec(1, 3, wspace=0.25)
    for c, step in enumerate(steps):
        draw_one_shot(add_scene(fig, scenes[c], f't = {step / 50:.2f}', top=10, lim=2), k, path, guess, step)

    times, shown = np.linspace(0, 1, 51), (path[0, :, 1] - sample[k, 1]).abs().argmax()
    for c, name in enumerate('xyz'):
        ax = fig.add_subplot(charts[c])
        ax.plot(times, path[:, shown, c].numpy(), color=MOVING, lw=1.8, label='Block position x_t')
        ax.plot(times, guess[:, shown, c].numpy(), color=TARGET, lw=1.8, ls='--', label='One-shot guess')
        ax.axhline(float(sample[k, c]), color=MUTED, lw=0.9, ls=':', label='Placement')
        ax.set(xlabel='Flow time t', ylabel=name, ylim=(-3.1, 3.1))
        ax.spines[['top', 'right']].set_visible(False)
        if c == 0:
            ax.legend(frameon=False, fontsize=8)
    save(fig, 'one_shot_trajectories.png')


# One-shot guesses for block 2, where the model must choose between two directions.
def fig_one_shot_modes():
    torch.manual_seed(9)
    steps, n = (0, 5, 15, 25, 35, 50), 64
    _, guess = one_shot_flow(sample[None, :1].expand(n, -1, -1), table_starts(n))
    fig = plt.figure(figsize=(15, 3.6))
    grid = fig.add_gridspec(1, len(steps), wspace=0)
    for c, step in enumerate(steps):
        ax = add_scene(fig, grid[c], f't = {step / 50:.1f}', top=3.2, lim=1.5, elev=52)
        draw_blocks(ax, sample[:1], PLACED)
        draw_ring(ax, 1.5)
        draw_points(ax, guess[step].clamp(-2.8, 2.8), color=TARGET, size=9)
    save(fig, 'one_shot_modes.png')


# Animates six blocks flowing from the table, then scores 256 starts.
def fig_one_shot_motion():
    torch.manual_seed(4)
    k, starts = 6, 6
    path, guess = one_shot_flow(sample[None, :k].expand(starts, -1, -1), table_starts(starts))
    fig = plt.figure(figsize=(6, 6.2))
    ax = fig.add_subplot(projection='3d', computed_zorder=False)

    def update(step):
        ax.cla()
        set_scene(ax, f't = {step / 50:.2f}', top=10, lim=2, azim=-60 + step * 1.5)
        draw_one_shot(ax, k, path, guess, step)

    FuncAnimation(fig, update, frames=51).save(FIGS / 'one_shot.gif', writer=PillowWriter(fps=10), dpi=80)
    plt.close(fig)

    n = 256
    path, _ = one_shot_flow(sample[None, :k].expand(n, -1, -1), table_starts(n))
    scale = torch.tensor([0.5, 0.5, (BLOCKS - 1) / 2])  # box coordinates to block widths
    miss = ((path[-1] - sample[k]) * scale).norm(dim=-1)
    inside = (((path[:, :, None] - sample[:k]) * scale).abs() < 0.9).all(-1).any(-1).any(0)
    stats = {'starts': n, 'placed_blocks': k, 'median_landing_error_blocks': miss.median().item(),
             'p90_landing_error_blocks': miss.quantile(0.9).item(), 'paths_passing_through_tower': inside.float().mean().item()}
    (FIGS / 'one_shot_stats.json').write_text(json.dumps(stats, indent=2))
    print(stats)


for draw in (fig_data, fig_noising, fig_training_step, fig_denoising, fig_field, fig_modes, fig_build,
             fig_one_shot, fig_one_shot_modes, fig_one_shot_motion):
    draw()
    print('drew', draw.__name__)
