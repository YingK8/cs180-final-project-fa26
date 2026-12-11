"""Both Claude judges' scores after every object of the sweep, one panel per criterion, as a vector figure.

    python yoko_experiments/demo_ui/plot_judges.py   ->  object_sweep/sweep_judges.svg

Reads object_sweep/sweep.json: per n, `judge` (Opus) and `judge_haiku` (Haiku), each 1 to 7.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'object_sweep'
CRITERIA = {'CwT': 'CwT: matches the prompt', 'OQR': 'OQR: objects recognisable',
            'LCR': 'LCR: layout coherent', 'PP': 'PP: physically plausible'}
JUDGES = {'judge': ('Opus', '#14120E', 'o'), 'judge_haiku': ('Haiku', '#D97757', 's')}

sweep = json.loads((OUT / 'sweep.json').read_text())
rows = sweep['rows']
n = [r['n'] for r in rows]
plt.rcParams.update({'font.family': 'monospace', 'font.size': 9, 'svg.fonttype': 'none',
                     'axes.spines.top': False, 'axes.spines.right': False})
figure, axes = plt.subplots(2, 2, figsize=(8, 5.2), sharex=True, sharey=True)
for ax, (key, title) in zip(axes.flat, CRITERIA.items()):
    for judge, (name, colour, marker) in JUDGES.items():
        ax.plot(n, [r[judge][key] for r in rows], color=colour, marker=marker, markersize=3.2, linewidth=1.2, label=name)
    ax.set_title(title, loc='left', fontsize=9)
    ax.set_ylim(0.6, 7.4); ax.set_yticks(range(1, 8)); ax.grid(axis='y', color='#E6E1D4', linewidth=0.6)
for ax in axes[1]:
    ax.set_xlabel('objects on the table')
for ax in axes[:, 0]:
    ax.set_ylabel('score (1 to 7)')
axes[0, 0].legend(frameon=False, loc='lower right')
figure.tight_layout()
figure.savefig(OUT / 'sweep_judges.svg', transparent=True)
print('wrote', OUT / 'sweep_judges.svg')
