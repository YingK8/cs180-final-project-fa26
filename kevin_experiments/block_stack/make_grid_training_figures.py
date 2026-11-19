"""Draws the input, noise, training and sampling-velocity figures for the 3x3x4 stack.

Run from the repo root: python kevin_experiments/block_stack/make_grid_training_figures.py
"""
import shutil
import sys

from make_one_shot_animations import (EDGES, CORNERS, FIGS, GUESS, INK, MOVING, PLACED, ROOT, Line2D, Line3DCollection,
                                      FuncAnimation, Patch, PillowWriter, Poly3DCollection, blocks, load_experiment,
                                      np, plt, torch)
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb

space, model = load_experiment('block_grid', 'block_grid_gnn.ipynb', 'block_grid_unet.pt', 128)
stacks, ground_starts = space['stacks'], space['ground_starts']
stack = stacks[-1]
BLOCKS, MUTED, GRID = 36, '#555555', '#E5E5E5'
ORDER = LinearSegmentedColormap.from_list('order', ['#F5F5F5', '#222222'])
SCALE = torch.tensor([1.0, 1.0, 1.5])  # box coordinates to block widths
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#777777', 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'savefig.facecolor': 'white', 'figure.facecolor': 'white'})


# Converts box coordinates to drawing units, where one block is one unit wide.
def world(p):
    return torch.stack([p[..., 0], p[..., 1], (p[..., 2] + 1) * 1.5 + 0.5], -1)


def scene(ax, title=None, lim=4.2, top=5.5):
    ax.set_axis_off()
    ax.view_init(22, -58)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(0, top))
    ax.set_box_aspect((2 * lim, 2 * lim, top), zoom=1.08)
    ground = [[(-lim, -lim, 0), (lim, -lim, 0), (lim, lim, 0), (-lim, lim, 0)]]
    ax.add_collection3d(Poly3DCollection(ground, facecolors='#F7F7F7', edgecolors='#BBBBBB', linewidths=0.6, zorder=0))
    if title:
        ax.set_title(title, fontsize=10, y=1.0)


def add_scene(fig, spec, title=None, lim=4.2, top=5.5):
    ax = fig.add_subplot(spec, projection='3d', computed_zorder=False)
    scene(ax, title, lim, top)
    return ax


def outline(ax, points):
    for centre in world(points).reshape(-1, 3).numpy():
        corners = centre + CORNERS
        ax.add_collection3d(Line3DCollection([corners[list(e)] for e in EDGES], colors=GUESS, linewidths=0.9,
                                             linestyles='--', zorder=5))


def draw_scene(ax, placed, moving):
    centres = [*world(placed).numpy(), world(moving).numpy()]
    blocks(ax, centres, [PLACED] * len(placed) + [MOVING])


def style_chart(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, loc='left')
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIGS / name, dpi=150, bbox_inches='tight')
    plt.close(fig)


# 1. Input data: the training array, its 3D stack and the random order inside each layer.
def fig_input():
    fig = plt.figure(figsize=(15, 7))
    outer = fig.add_gridspec(1, 3, width_ratios=[0.62, 1.25, 1.45], wspace=0.14)
    ax = fig.add_subplot(outer[0])
    ax.imshow(np.zeros(stack.shape[:2]), cmap='gray_r', vmin=0, vmax=1, aspect='auto')
    for row, values in enumerate(stack.tolist()):
        for col, value in enumerate(values):
            ax.text(col, row, f'{value:.2f}', ha='center', va='center', fontsize=5.8, color=INK)
    for line in (8.5, 17.5, 26.5):
        ax.axhline(line, color=INK, lw=1)
    ax.set(xticks=range(3), xticklabels=['x', 'y', 'z'], yticks=[4, 13, 22, 31],
           yticklabels=[f'Layer {i}' for i in range(1, 5)])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.set_title('One target stack as numbers:\n36 blocks × (x, y, z)', fontsize=11, pad=20)

    ax = add_scene(fig, outer[1], 'Target stack, shaded by placement order', lim=2.6, top=5)
    blocks(ax, world(stack).numpy(), [ORDER(i / 35) for i in range(BLOCKS)])
    bar = fig.colorbar(ScalarMappable(Normalize(1, BLOCKS), ORDER), ax=ax, shrink=0.5, pad=0.02, ticks=[1, 9, 18, 27, 36])
    bar.set_label('Placement order')

    layers = outer[2].subgridspec(2, 2, wspace=0.12, hspace=0.25)
    for layer in range(4):
        ax = fig.add_subplot(layers[layer])
        for i in range(layer * 9, (layer + 1) * 9):
            x, y = stack[i, :2].tolist()
            shade = i / 35
            ax.add_patch(plt.Rectangle((x - 0.47, y - 0.47), 0.94, 0.94, fc=ORDER(shade), ec=INK, lw=0.5))
            ax.text(x, y, str(i + 1), ha='center', va='center', fontsize=9, color='white' if shade > 0.45 else INK)
        ax.set(xlim=(-1.6, 1.6), ylim=(-1.6, 1.6), xticks=[], yticks=[])
        ax.set_aspect('equal')
        ax.spines[:].set_visible(False)
        ax.set_title(f'Layer {layer + 1}: blocks {layer * 9 + 1}–{(layer + 1) * 9}', fontsize=10)
    save(fig, 'grid_input.png')


# 2. Noise: random ground positions, and one block moving from its cell back to the ground.
def fig_noise():
    torch.manual_seed(6)
    rows, times = (0, 13, 30), (1.0, 0.75, 0.5, 0.25, 0.0)
    fig = plt.figure(figsize=(15.5, 8.6))
    grid = fig.add_gridspec(3, 6, width_ratios=[1.45, 1, 1, 1, 1, 1], wspace=0.02, hspace=0.04)
    ax = fig.add_subplot(grid[:, 0])
    starts = ground_starts(1500).numpy()
    ax.scatter(starts[:, 0], starts[:, 1], s=4, color=MOVING, alpha=0.5, linewidths=0)
    ax.add_patch(plt.Rectangle((-1.5, -1.5), 3, 3, fc=PLACED, ec=INK, lw=0.8))
    ax.text(0, 0, 'Stack\nfootprint', ha='center', va='center')
    ax.set(xlim=(-4.3, 4.3), ylim=(-4.3, 4.3), xlabel='x', ylabel='y')
    ax.set_aspect('equal')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('Noise source x₀:\nrandom ground positions', fontsize=11, loc='left')

    for r, k in enumerate(rows):
        noise = ground_starts(1)[0]
        for c, t in enumerate(times):
            ax = add_scene(fig, grid[r, c + 1], f't = {t:.2f}' if r == 0 else None)
            draw_scene(ax, stack[:k], (1 - t) * noise + t * stack[k])
            outline(ax, stack[k])
            if c == 0:
                ax.text2D(-0.03, 0.5, f'{k} blocks placed', transform=ax.transAxes, rotation=90, ha='center', va='center')
    save(fig, 'grid_noise.png')


# Measures flow-matching error on held-out stacks by flow time and by blocks already placed.
@torch.inference_mode()
def held_out_error(repeats=4, batch=64):
    held = stacks[-256:]
    by_k, by_t, counts = torch.zeros(BLOCKS), torch.zeros(10), torch.zeros(10)
    for _ in range(repeats):
        for k in range(BLOCKS):
            x_1 = held[torch.randint(len(held), (batch,))][:, :k + 1]
            x_0, t = ground_starts(batch), torch.rand(batch)
            x_t = x_1.clone()
            x_t[:, k] = (1 - t[:, None]) * x_0 + t[:, None] * x_1[:, k]
            order = torch.randperm(k + 1)
            slot = order.argsort()[k].item()
            flag = torch.zeros_like(x_t[..., :1])
            flag[:, slot] = 1
            error = ((model(x_t[:, order], flag, t)[:, slot] - (x_1[:, k] - x_0)) ** 2).mean(-1)
            by_k[k] += error.mean() / repeats
            bins = (t * 10).long().clamp(max=9)
            by_t += torch.zeros(10).scatter_add(0, bins, error)
            counts += torch.bincount(bins, minlength=10).float()
    return by_k, by_t / counts


# 3. Training: one real network input, its velocity target, and where the error remains.
@torch.inference_mode()
def fig_training():
    torch.manual_seed(2)
    k, t = 6, 0.6
    noise = ground_starts(1)[0]
    x_t = stack[:k + 1].clone()
    x_t[k] = (1 - t) * noise + t * stack[k]
    order = torch.randperm(k + 1)
    slot = order.argsort()[k].item()
    flag = torch.zeros(k + 1, 1)
    flag[slot] = 1
    shuffled = x_t[order]
    predicted = model(shuffled[None], flag[None], torch.tensor([t]))[0, slot]
    target = stack[k] - noise
    by_k, by_t = held_out_error()

    fig = plt.figure(figsize=(15, 9.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.12, 1], hspace=0.28)
    top, bottom = outer[0].subgridspec(1, 3, wspace=0.22), outer[1].subgridspec(1, 2, wspace=0.18)

    ax = add_scene(fig, top[0], f'Training scene: {k} blocks placed, t = {t}')
    draw_scene(ax, stack[:k], x_t[k])
    outline(ax, stack[k])

    ax = fig.add_subplot(top[1])
    matrix = torch.cat([shuffled, flag], 1).numpy()
    ax.imshow(np.zeros(matrix.shape), cmap='gray_r', vmin=0, vmax=1, aspect='auto')
    for row, values in enumerate(matrix.tolist()):
        for col, value in enumerate(values):
            ax.text(col, row, f'{value:.2f}' if col < 3 else f'{value:.0f}', ha='center', va='center', color=INK,
                    fontweight='bold' if row == slot else 'normal')
    ax.add_patch(plt.Rectangle((-0.5, slot - 0.5), 4, 1, fill=False, ec=MOVING, lw=2))
    ax.set(xticks=range(4), xticklabels=['x', 'y', 'z', 'moving'], yticks=[])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.set_title('Network input, shuffled', fontsize=11, pad=20)

    ax = fig.add_subplot(top[2])
    positions = np.arange(3)
    ax.bar(positions - 0.19, target.numpy(), 0.34, fc='white', ec='black', label='Target x₁ − x₀')
    ax.bar(positions + 0.19, predicted.numpy(), 0.34, color=MOVING, label='Model prediction')
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(positions, ['vx', 'vy', 'vz'])
    style_chart(ax, 'Loss compares these velocities', '', 'Velocity')
    ax.margins(y=0.3)
    ax.legend(frameon=False, loc='upper left', ncol=2)

    ax = fig.add_subplot(bottom[0])
    ax.plot((np.arange(10) + 0.5) / 10, by_t.numpy(), color=GUESS, lw=2, marker='o', ms=6)
    ax.set_ylim(bottom=0)
    style_chart(ax, 'Held-out error by flow time', 'Flow time t', 'Mean squared error')

    ax = fig.add_subplot(bottom[1])
    ax.plot(range(BLOCKS), by_k.numpy(), color=GUESS, lw=2)
    ax.set_ylim(0, by_k.max().item() * 1.18)
    for layer in range(4):
        if layer:
            ax.axvline(layer * 9 - 0.5, color='#777777', lw=0.9, ls=':')
        ax.text(layer * 9 + 4, by_k.max().item() * 1.1, f'Layer {layer + 1}', ha='center', color=MUTED)
    style_chart(ax, 'Held-out error by build step', 'Blocks already placed', 'Mean squared error')
    save(fig, 'grid_training.png')
    return by_k, by_t


# Traces one block through sampling and records its velocity in block widths per unit time.
@torch.inference_mode()
def trace_block(k, start):
    x, path, velocity = start[None, None], [start], []
    flag = torch.zeros(1, k + 1, 1)
    flag[:, k] = 1
    for i in range(50):
        v = model(torch.cat([stack[None, :k], x], 1), flag, torch.tensor([i / 50]))[:, k:]
        velocity.append(v[0, 0])
        x = x + v / 50
        path.append(x[0, 0])
    return torch.stack(path), torch.stack(velocity)


# Evaluates the velocity a block would have at each point of a plane at the block's height.
@torch.inference_mode()
def velocity_plane(k, height, t):
    axis = torch.linspace(-3.6, 3.6, 9)
    xs, ys = torch.meshgrid(axis, axis, indexing='ij')
    points = torch.stack([xs.flatten(), ys.flatten(), torch.full((81,), float(height))], -1)
    flag = torch.zeros(81, k + 1, 1)
    flag[:, k] = 1
    v = model(torch.cat([stack[None, :k].expand(81, -1, -1), points[:, None]], 1), flag, torch.full((81,), t))[:, k]
    return world(points).numpy(), (v * SCALE).numpy()


# 4. Sampling velocity: the learned field around each block as it flows to an empty cell.
def fig_sampling_velocity():
    torch.manual_seed(3)
    panels = []
    for k, title in ((0, 'Block 1: 9 empty cells'), (13, 'Block 14: 5 empty cells'), (17, 'Block 18: 1 empty cell')):
        path, velocity = trace_block(k, ground_starts(1)[0])
        panels.append({'k': k, 'title': title, 'path': path, 'velocity': velocity * SCALE,
                       'speed': (velocity * SCALE).norm(dim=-1).numpy(), 'empty': stack[k:(k // 9 + 1) * 9]})
    top_speed = max(p['speed'].max() for p in panels) * 1.12

    fig = plt.figure(figsize=(14, 8.2))
    grid = fig.add_gridspec(2, 3, height_ratios=[3, 1], left=0.05, right=0.98, top=0.86, bottom=0.17, hspace=0.12, wspace=0.2)
    scenes = [fig.add_subplot(grid[0, c], projection='3d', computed_zorder=False) for c in range(3)]
    charts = [fig.add_subplot(grid[1, c]) for c in range(3)]
    fig.legend(handles=[Patch(fc=PLACED, ec=INK, label='Placed block'), Patch(fc=MOVING, ec=INK, label='Current block'),
                        Line2D([], [], color=GUESS, lw=1.2, label='Velocity direction at this height'),
                        Line2D([], [], color=MOVING, lw=2.6, label='Block velocity'),
                        Line2D([], [], color=GUESS, lw=1, ls='--', label='Empty cell')],
               loc='lower center', ncol=5, frameon=False)
    frames = [*range(0, 50, 2), 49, *[49] * 6]

    def update(frame):
        step = frames[frame]
        t = step / 50
        fig.suptitle(f'Sampling velocity: step {step + 1} of 50, t = {t:.2f}', fontsize=14, fontweight='bold')
        for ax, chart, panel in zip(scenes, charts, panels):
            k, current, speed = panel['k'], panel['path'][step], panel['speed'][step]
            ax.cla()
            scene(ax, f"{panel['title']}\nBlock speed: {speed:.2f} block widths per unit t")
            draw_scene(ax, stack[:k], current)
            outline(ax, panel['empty'])
            points, field = velocity_plane(k, current[2], t)
            ax.quiver(*points.T, *field.T, length=0.62, normalize=True, color=GUESS, linewidth=0.6,
                      arrow_length_ratio=0.35, zorder=6)
            ax.quiver(*world(current).numpy(), *panel['velocity'][step].numpy(), length=1.6, normalize=True, color=MOVING,
                      linewidth=2.6, arrow_length_ratio=0.3, zorder=8)
            chart.cla()
            times = np.arange(50) / 50
            chart.plot(times, panel['speed'], color=MOVING, lw=2)
            chart.axvline(t, color=INK, lw=0.9)
            chart.scatter([t], [speed], s=38, color=MOVING, edgecolors='white', linewidths=1.2, zorder=4)
            chart.set(xlim=(0, 1), ylim=(0, top_speed), xlabel='Flow time t', ylabel='Block speed')
            chart.spines[['top', 'right']].set_visible(False)
            chart.grid(axis='y', color=GRID, lw=0.8)

    FuncAnimation(fig, update, frames=len(frames)).save(FIGS / 'grid_sampling_velocity.gif', writer=PillowWriter(fps=5), dpi=80)
    plt.close(fig)
    return panels


# Flows a batch of blocks from random ground positions and keeps every Euler state.
@torch.inference_mode()
def flow_batch(k, n):
    x, path = ground_starts(n)[:, None], []
    path.append(x[:, 0])
    flag = torch.zeros(n, k + 1, 1)
    flag[:, k] = 1
    placed = stack[None, :k].expand(n, -1, -1)
    for i in range(50):
        x = x + model(torch.cat([placed, x], 1), flag, torch.full((n,), i / 50))[:, k:] / 50
        path.append(x[:, 0])
    return torch.stack(path)


# 5. Denoising: one block flowing from the ground to an empty cell.
def fig_denoising():
    torch.manual_seed(3)
    k, steps = 13, (0, 10, 20, 30, 40, 50)
    path = flow_batch(k, 1)[:, 0]
    fig = plt.figure(figsize=(15.5, 4.3))
    grid = fig.add_gridspec(1, len(steps), wspace=0)
    for c, step in enumerate(steps):
        ax = add_scene(fig, grid[c], f'Step {step} of 50, t = {step / 50:.1f}')
        draw_scene(ax, stack[:k], path[step])
        outline(ax, stack[k:18])
        ax.plot(*world(path[:step + 1]).numpy().T, color=MOVING, lw=1.5, zorder=6)
    save(fig, 'grid_denoising.png')


# 6. Where 256 sampled blocks land in the current layer.
def fig_landing():
    torch.manual_seed(5)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9))
    for ax, k in zip(axes, (0, 13, 17)):
        first, last = k // 9 * 9, (k // 9 + 1) * 9
        empty, filled = stack[k:last], stack[first:k]
        landed = flow_batch(k, 256)[-1]
        gaps = ((landed[:, None] - empty) * SCALE).abs().amax(-1)
        hit = gaps.amin(1) < 0.25
        counts = torch.bincount(gaps.argmin(1)[hit], minlength=len(empty)).tolist()
        for x, y in filled[:, :2].tolist():
            ax.add_patch(plt.Rectangle((x - 0.47, y - 0.47), 0.94, 0.94, fc=PLACED, ec=INK, lw=0.6))
        for (x, y), count in zip(empty[:, :2].tolist(), counts):
            ax.add_patch(plt.Rectangle((x - 0.47, y - 0.47), 0.94, 0.94, fill=False, ec=GUESS, lw=1, ls='--'))
            ax.text(x, y + 0.31, str(count), ha='center', va='center', fontsize=10, color=INK)
        ax.scatter(*landed[:, :2].numpy().T, s=9, color=MOVING, alpha=0.6, linewidths=0, zorder=4)
        ax.set(xlim=(-1.7, 1.7), ylim=(-1.7, 1.7), xticks=[], yticks=[])
        ax.set_aspect('equal')
        ax.spines[:].set_visible(False)
        ax.set_title(f'Block {k + 1}: {len(empty)} empty, {hit.float().mean():.0%} landed on one', fontsize=11)
    fig.tight_layout()
    save(fig, 'grid_landing.png')


# Measures landing accuracy and collisions for paths from the ground.
def path_stats():
    torch.manual_seed(8)
    misses, through, hits = [], [], []
    for k in (13, 31):
        path = flow_batch(k, 256)
        empty = stack[k:(k // 9 + 1) * 9]
        gaps = (path[-1, :, None] - empty) * SCALE
        misses.append(gaps.norm(dim=-1).amin(1))
        hits.append(gaps.abs().amax(-1).amin(1) < 0.25)
        through.append((((path[:, :, None] - stack[:k]) * SCALE).abs() < 0.9).all(-1).any(-1).any(0))
    stats = {'paths': 512, 'median_landing_error_blocks': torch.cat(misses).median().item(),
             'landed_on_empty_cell': torch.cat(hits).float().mean().item(),
             'paths_passing_through_placed_blocks': torch.cat(through).float().mean().item()}
    (FIGS / 'grid_path_stats.json').write_text(__import__('json').dumps(stats, indent=2))
    print(stats)


# Fills a table with exactly what the network receives at one deconstruction step.
def draw_network_input(ax, k, moving):
    clean, noisy, hidden = to_rgb('#FFFFFF'), to_rgb('#CCCCCC'), to_rgb('#FFFFFF')
    colors = np.array([[clean if row < k else noisy if row == k else hidden] * 3 for row in range(BLOCKS)])
    values = stack.clone()
    values[k] = moving
    ax.cla()
    ax.imshow(colors, aspect='auto')
    for row in range(BLOCKS):
        for col in range(3):
            label = f'{values[row, col]:.2f}' if row <= k else '–'
            ax.text(col, row, label, ha='center', va='center', fontsize=5.8, color=INK if row <= k else MUTED,
                    fontweight='bold' if row == k else 'normal')
    for line in (8.5, 17.5, 26.5):
        ax.axhline(line, color=INK, lw=0.8)
    ax.set_xticks(range(3), ['x', 'y', 'z'])
    ax.set_yticks(range(BLOCKS), range(1, BLOCKS + 1), fontsize=5.8)
    ax.set_ylabel('Block number')
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    ax.set_title('What the network receives', fontsize=11, pad=18)


def draw_deconstruction(ax, k, t, starts, title):
    moving = (1 - t) * starts[k] + t * stack[k]
    ax.cla()
    scene(ax, title)
    if k:
        blocks(ax, world(stack[:k]).numpy(), [PLACED] * k)
    blocks(ax, world(moving[None]).numpy(), [MOVING])
    ax.collections[-1].set_zorder(7)  # keeps the moving block visible inside the stack
    outline(ax, stack[k])
    line = world(torch.stack([stack[k], moving])).numpy()
    ax.plot(*line.T, color=MOVING, lw=1.2, ls=':', zorder=6)
    removed = world(starts[k + 1:]).numpy()
    ax.scatter(removed[:, 0], removed[:, 1], np.full(len(removed), 0.03), s=16, c=MUTED, alpha=0.65, linewidths=0,
               depthshade=False, zorder=2)
    return moving


# 7. Deconstruction: each removed block becomes one training example, from the top block down.
def fig_deconstruct():
    torch.manual_seed(12)
    starts = ground_starts(BLOCKS)
    fig = plt.figure(figsize=(15.5, 4.2))
    grid = fig.add_gridspec(1, 6, wspace=0)
    for c, k in enumerate((35, 27, 18, 9, 3, 0)):
        ax = fig.add_subplot(grid[c], projection='3d', computed_zorder=False)
        draw_deconstruction(ax, k, 0.5, starts, f'Block {k + 1} moving\n{k} clean blocks below')
    save(fig, 'grid_deconstruct.png')

    steps = [(k, t) for k in range(BLOCKS - 1, -1, -1) for t in (1.0, 0.67, 0.33, 0.0)] + [(0, 0.0)] * 8
    fig = plt.figure(figsize=(13.5, 7.6))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], left=0.01, right=0.97, top=0.85, bottom=0.17, wspace=0.08)
    world_ax = fig.add_subplot(grid[0], projection='3d', computed_zorder=False)
    table = fig.add_subplot(grid[1])
    fig.legend(handles=[Patch(fc=PLACED, ec=INK, label='Clean block: network input'), Patch(fc=MOVING, ec=INK, label='Noisy block: network input'),
                        Line2D([], [], color=GUESS, lw=1, ls='--', label='Target cell x₁'),
                        Line2D([], [], marker='o', ls='', color=MUTED, label='Already removed: hidden from the network')],
               loc='lower center', ncol=4, frameon=False)

    def update(frame):
        k, t = steps[frame]
        moving = draw_deconstruction(world_ax, k, t, starts, f'Scene: {k} clean blocks, block {k + 1} moving')
        draw_network_input(table, k, moving)
        target = stack[k] - starts[k]
        table.set_xlabel(f'Input: {k} clean + 1 noisy block\nTarget velocity x₁ − x₀ = ({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f})', fontsize=10)
        fig.suptitle(f'Deconstructing one stack: training example {BLOCKS - k} of {BLOCKS}, t = {t:.2f}', fontsize=14, fontweight='bold')

    FuncAnimation(fig, update, frames=len(steps)).save(FIGS / 'grid_deconstruct.gif', writer=PillowWriter(fps=8), dpi=75)
    plt.close(fig)


if sys.argv[1:] == ['deconstruct']:
    fig_input()
    fig_deconstruct()
    raise SystemExit


fig_denoising()
fig_landing()
path_stats()
fig_input()
fig_deconstruct()
fig_noise()
by_k, by_t = fig_training()
panels = fig_sampling_velocity()
shutil.copy(ROOT / 'block_grid/results/blocks_loss.png', FIGS / 'grid_loss.png')
print('error by flow time', [round(v, 2) for v in by_t.tolist()])
print('error by layer', [round(by_k[i * 9:(i + 1) * 9].mean().item(), 2) for i in range(4)])
print('speed range', [(round(float(p['speed'].min()), 2), round(float(p['speed'].max()), 2)) for p in panels])
