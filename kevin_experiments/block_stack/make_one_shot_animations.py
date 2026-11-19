"""Animates one-shot denoising for the spiral tower and the 3x3x4 stack.

Run from the repo root: python kevin_experiments/block_stack/make_one_shot_animations.py
"""
import json
import math
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

ROOT = Path('kevin_experiments')
FIGS = ROOT / 'block_stack/results/figures'
PLACED, MOVING, GUESS, INK = '#D9D9D9', '#444444', '#000000', '#000000'
NUM_STEPS, HOLD_FRAMES = 50, 10
CORNERS = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
FACES = (((1, 3, 7, 5), 1.0), ((0, 1, 5, 4), 0.86), ((2, 6, 7, 3), 0.72),
         ((0, 2, 3, 1), 0.78), ((4, 5, 7, 6), 0.66), ((0, 4, 6, 2), 0.5))
EDGES = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7))


# Loads one experiment's notebook code and trained weights into its own namespace.
def load_experiment(folder, notebook, weights, hidden):
    os.environ['BLOCK_OUT'] = str(ROOT / folder / 'results')
    cells = [''.join(c['source']) for c in json.load(open(ROOT / folder / notebook))['cells'] if c['cell_type'] == 'code']
    space = {}
    for cell in cells[:5]:  # setup, layers, U-Net, conditioning, data
        exec(cell, space)
    model = space['BlockUNet'](hidden)
    model.load_state_dict(torch.load(ROOT / folder / 'results' / weights, map_location='cpu'))
    return space, model.eval()


# Follows one block and its one-shot landing guess, x1_hat = x_t + (1 - t) v.
@torch.inference_mode()
def one_shot(model, placed, start):
    k, x, path, guesses = len(placed), start[None, None], [start], []
    flag = torch.zeros(1, k + 1, 1)
    flag[:, k] = 1
    for i in range(NUM_STEPS):
        t = i / NUM_STEPS
        v = model(torch.cat([placed[None], x], 1), flag, torch.tensor([t]))[:, k:]
        guesses.append((x + (1 - t) * v)[0, 0])
        x = x + v / NUM_STEPS
        path.append(x[0, 0])
    guesses.append(x[0, 0])
    return torch.stack(path), torch.stack(guesses)


def make_panel(model, to_world, title, placed, valid, start):
    path, guess = one_shot(model, placed, start)
    targets = to_world(valid)
    error = (to_world(guess)[:, None] - targets[None]).norm(dim=-1).amin(1)
    return {'title': title, 'placed': to_world(placed).numpy(), 'valid': targets.numpy(), 'path': to_world(path).numpy(),
            'guess': to_world(guess).numpy(), 'error': error.numpy()}


def spiral_panels():
    space, model = load_experiment('block_stack', 'block_stack_gnn.ipynb', 'block_unet.pt', 64)
    tower = space['towers'][-1]
    to_world = lambda p: torch.stack([p[..., 0] / 2, p[..., 1] / 2, (p[..., 2] + 1) * 5.5 + 0.5], -1)
    angle = math.atan2(tower[0, 1], tower[0, 0])
    both_ways = torch.tensor([[math.cos(angle + s * math.pi / 6), math.sin(angle + s * math.pi / 6), float(tower[1, 2])]
                              for s in (-1, 1)])
    torch.manual_seed(3)
    panels = []
    for k, title, valid in ((1, 'Block 2: two valid directions', both_ways),
                            (6, 'Block 7: one valid placement', tower[6:7]),
                            (11, 'Block 12: one valid placement', tower[11:12])):
        turn, radius = torch.rand(1).item() * 2 * math.pi, 1.6 + torch.rand(1).item()
        start = torch.tensor([radius * math.cos(turn), radius * math.sin(turn), -1.0])
        panels.append(make_panel(model, to_world, title, tower[:k], valid, start))
    return panels


def grid_panels():
    space, model = load_experiment('block_grid', 'block_grid_gnn.ipynb', 'block_grid_unet.pt', 128)
    stack = space['stacks'][-1]
    to_world = lambda p: torch.stack([p[..., 0], p[..., 1], (p[..., 2] + 1) * 1.5 + 0.5], -1)
    torch.manual_seed(3)
    panels = []
    for k, title in ((0, 'Block 1: 9 empty cells'), (13, 'Block 14: 5 empty cells'), (17, 'Block 18: 1 empty cell')):
        valid = stack[k:(k // 9 + 1) * 9]
        panels.append(make_panel(model, to_world, title, stack[:k], valid, space['ground_starts'](1)[0]))
    return panels


def blocks(ax, centres, colors):
    polygons, fills = [], []
    for centre, color in zip(centres, colors):
        for face, light in FACES:
            polygons.append((centre + CORNERS)[list(face)])
            fills.append(tuple(c * light for c in to_rgb(color)))
    ax.add_collection3d(Poly3DCollection(polygons, facecolors=fills, edgecolors=INK, linewidths=0.4, zsort='average', zorder=3))


def draw_panel(ax, panel, step, lim, top):
    ax.cla()
    ax.set_axis_off()
    ax.view_init(22, -58)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(0, top))
    ax.set_box_aspect((2 * lim, 2 * lim, top), zoom=1.05)
    ground = [[(-lim, -lim, 0), (lim, -lim, 0), (lim, lim, 0), (-lim, lim, 0)]]
    ax.add_collection3d(Poly3DCollection(ground, facecolors='#F7F7F7', edgecolors='#BBBBBB', linewidths=0.6, zorder=0))

    current = panel['path'][step]
    blocks(ax, [*panel['placed'], current], [PLACED] * len(panel['placed']) + [MOVING])
    for centre in panel['valid']:
        corners = centre + CORNERS
        ax.add_collection3d(Line3DCollection([corners[list(e)] for e in EDGES], colors=GUESS, linewidths=0.8,
                                             linestyles='--', zorder=5))
    trail = panel['path'][:step + 1]
    ax.plot(*trail.T, color=MOVING, lw=1.5, zorder=6)
    guess = np.clip(panel['guess'][step], [-lim, -lim, 0], [lim, lim, top])
    ax.plot(*np.stack([current, guess]).T, color=GUESS, lw=1.1, ls=':', zorder=6)
    corners = guess + CORNERS
    ax.add_collection3d(Poly3DCollection([corners[list(f)] for f, _ in FACES], facecolors=(*to_rgb(GUESS), 0.42),
                                         edgecolors=GUESS, linewidths=1.2, zorder=7))
    ax.set_title(f"{panel['title']}\nGuess is {panel['error'][step]:.2f} block widths from a valid placement", fontsize=10, y=1.0)


def animate(panels, name, heading, lim, top):
    fig = plt.figure(figsize=(14, 6.2))
    axes = [fig.add_subplot(1, 3, i + 1, projection='3d', computed_zorder=False) for i in range(3)]
    handles = [Patch(fc=PLACED, ec=INK, label='Placed block'), Patch(fc=MOVING, ec=INK, label='Current block x_t'),
               Patch(fc=(*to_rgb(GUESS), 0.42), ec=GUESS, label='One-shot guess x̂₁'),
               Line2D([], [], color=GUESS, ls='--', lw=1, label='Valid placement')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.08, top=0.84, wspace=0)

    def update(frame):
        step = min(frame, NUM_STEPS)
        fig.suptitle(f'{heading}: step {step} of {NUM_STEPS}, t = {step / NUM_STEPS:.2f}', fontsize=14, fontweight='bold')
        for ax, panel in zip(axes, panels):
            draw_panel(ax, panel, step, lim, top)

    FuncAnimation(fig, update, frames=NUM_STEPS + 1 + HOLD_FRAMES).save(FIGS / name, writer=PillowWriter(fps=8), dpi=85)
    plt.close(fig)
    print(name, [round(float(p['error'][-1]), 3) for p in panels])


if __name__ == '__main__':
    animate(spiral_panels(), 'one_shot_steps.gif', 'Spiral tower one-shot denoising', 2.2, 13.5)
    animate(grid_panels(), 'grid_one_shot_steps.gif', '3×3×4 stack one-shot denoising', 4.2, 5.5)
