"""Draw the charts of results/report.html from saved run outputs. Run from anywhere:
python make_report_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STACKING = Path(__file__).parent
RUN = STACKING / 'runs' / 't_weighted_strong'
KAGGLE = STACKING.parent.parent / '.kaggle-outputs'
FIGURES = STACKING / 'results' / 'report'
DATASETS = ['MesaTask', 'TO-Scene', 'InternScenes scans', 'InternScenes generated']
BEST_OF_8, ONE_DRAW, REAL = 'generated, best of 8', 'generated, one draw (the model alone)', 'real table'
GREY = '0.6'

plt.rcParams.update({'font.family': 'serif', 'font.size': 12, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.bbox': 'tight'})

evaluation = json.loads((RUN / 'evaluation.json').read_text())
history = json.loads((RUN / 'history.json').read_text())
stack_counts = json.loads((STACKING / 'results' / 'mesatask_stack_counts.json').read_text())


def score(dataset, tables, metric):
    return evaluation[f'{dataset}: {tables}'][metric]['mean']


def save(figure, name):
    figure.savefig(FIGURES / name)
    plt.close(figure)


def stack_level_bars():
    counts = stack_counts['stack level counts']
    levels = ['1', '2', '3', '4']
    values = [counts[level] for level in levels] + [sum(v for k, v in counts.items() if int(k) >= 5)]
    figure, axes = plt.subplots(figsize=(5, 3.2))
    bars = axes.bar(levels + ['5+'], values, color='black', width=0.6)
    axes.bar_label(bars, [f'{value:,}' for value in values], padding=3)
    axes.set_xlabel('objects underneath (1 = sits on one object)')
    axes.set_ylabel('stacked objects in MesaTask')
    axes.set_yticks([])
    axes.spines['left'].set_visible(False)
    save(figure, 'stack_levels.svg')


def dot_rows(axes, rows, markers):
    """rows: (label, {series: value}). One horizontal line per row, one marker per series."""
    for y, (label, values) in enumerate(rows):
        axes.plot([min(values.values()), max(values.values())], [y, y], color=GREY, linewidth=1, zorder=1)
        for series, value in values.items():
            axes.scatter(value, y, label=series if y == 0 else None, zorder=2, s=60, **markers[series])
    axes.set_yticks(range(len(rows)), [label for label, _ in rows])
    axes.invert_yaxis()
    axes.set_ylim(len(rows) - 0.5, -0.5)
    axes.xaxis.set_major_formatter(lambda value, _: f'{value:.0%}')


MARKERS = {'one draw': dict(facecolor='white', edgecolor='black'),
           'best of 8': dict(facecolor='black', edgecolor='black'),
           'generated': dict(facecolor='black', edgecolor='black'),
           'real tables': dict(color='black', marker='|', linewidth=2)}


def best_of_8():
    metrics = {'pairs that overlap': 'pair overlap', 'a corner off its support': 'any corner off its support',
               'over the table edge': 'over the table edge (> 1 cm)'}
    rows = [(label, {'one draw': score('MesaTask', ONE_DRAW, metric), 'best of 8': score('MesaTask', BEST_OF_8, metric),
                     'real tables': score('MesaTask', REAL, metric)}) for label, metric in metrics.items()]
    figure, axes = plt.subplots(figsize=(5, 2.6))
    dot_rows(axes, rows, MARKERS)
    axes.set_xlim(0)
    axes.legend(frameon=False, loc='lower right')
    axes.set_xlabel('share of MesaTask objects or pairs (lower is better)')
    save(figure, 'best_of_8.svg')


def held_out_losses():
    terms = ['class', 'support', 'pose', 'overlap', 'boundary']
    titles = ['class', 'support', 'pose', '4 · t · overlap', '40 · t · boundary']
    steps = [entry['step'] for entry in history]
    best = min(history, key=lambda entry: sum(entry[term] for term in terms))['step']
    figure, grid = plt.subplots(2, 3, figsize=(7, 4.6))
    all_axes = grid.flatten()
    all_axes[5].axis('off')
    for axes, term, title in zip(all_axes, terms, titles):
        axes.plot(steps, [entry[term] for entry in history], color='black')
        axes.axvline(best, color=GREY, linestyle=':')
        axes.set_title(title)
        axes.set_ylim(0)
        axes.set_xticks([1000, 15000], ['1k', '15k'])
    all_axes[0].set_ylabel('held-out loss')
    all_axes[5].text(0, 0.5, f'x axis: training step\ndotted: step {best:,},\nthe checkpoint kept', va='center')
    figure.tight_layout()
    save(figure, 'losses.svg')


def changes():
    old = json.loads((KAGGLE / 'stack-tidy' / 'stacktable' / 'evaluation.json').read_text())
    before_t = old['MesaTask: generated, best of 8 by a hand-written check (old)']
    one_draw = old['MesaTask: generated, one draw']['pair overlap']['mean']
    tidied = old['MesaTask: generated, tidied (t0 0.5)']['pair overlap']['mean']
    # the first three rows are from runs/RUNS.md and results/loss_sweep_part1 on the kevin-experiments branch
    rows = [('real sizes, best of 8', 'TO-Scene pairs that overlap', 0.077, 0.015),
            ('shuffled order', 'MesaTask class mix difference', 0.260, 0.192),
            ('geometry losses', 'pairs that overlap', 0.112, 0.090),
            ('weighted by t, 4×', 'a corner off its support', before_t['any corner off its support']['mean'],
             score('MesaTask', BEST_OF_8, 'any corner off its support')),
            ('', 'over the table edge', before_t['over the table edge (> 1 cm)']['mean'],
             score('MesaTask', BEST_OF_8, 'over the table edge (> 1 cm)')),
            ('', 'stacked share (higher is better)', before_t['stacked share']['mean'], score('MesaTask', BEST_OF_8, 'stacked share')),
            ('tidying (dropped)', 'pairs that overlap', one_draw, tidied)]
    figure, axes = plt.subplots(figsize=(7, 8))
    for y, (change, metric, before, after) in enumerate(rows):
        axes.barh(y - 0.13, 1, height=0.22, color='white', edgecolor='black')
        axes.barh(y + 0.13, after / before, height=0.22, color='black')
        number = (lambda value: f'{value:.3f}') if 'class mix' in metric else (lambda value: f'{value:.1%}')
        axes.text(1.03, y - 0.13, number(before), va='center')
        axes.text(after / before + 0.03, y + 0.13, number(after), va='center')
        axes.text(-0.03, y, metric, va='center', ha='right', color='0.3', fontsize=10)
        axes.text(-1.3, y - 0.48, change, va='center', ha='left', weight='bold')
    axes.set_xlim(-1.3, 1.25)
    axes.set_ylim(len(rows) - 0.4, -1.2)
    axes.text(0, -1.0, '□ before   ■ after', va='center')
    axes.axis('off')
    save(figure, 'changes.svg')


def results():
    metrics = {'pairs that overlap': 'pair overlap', 'a corner off its support': 'any corner off its support',
               'stayed put in physics': 'stayed put in physics'}
    figure, all_axes = plt.subplots(3, 1, figsize=(6, 7.5))
    for axes, (title, metric) in zip(all_axes, metrics.items()):
        rows = [(dataset, {'generated': score(dataset, BEST_OF_8, metric), 'real tables': score(dataset, REAL, metric)})
                for dataset in DATASETS]
        dot_rows(axes, rows, MARKERS)
        axes.set_title(title, loc='left')
    all_axes[1].legend(frameon=False, loc='upper right')
    figure.tight_layout()
    save(figure, 'results.svg')


def dataset_split():
    # table counts printed by the Kaggle run (stack-table-t-weighted-strong log): training, held out
    counts = {'TO-Scene': (12471, 2813), 'MesaTask': (11163, 587), 'InternScenes generated': (7191, 378), 'InternScenes scans': (4512, 237)}
    figure, axes = plt.subplots(figsize=(6, 3))
    for y, (dataset, (training, held_out)) in enumerate(counts.items()):
        axes.barh(y, training, color='black', height=0.55, label='training' if y == 0 else None)
        axes.barh(y, held_out, left=training, color='white', edgecolor='black', height=0.55, label='held out' if y == 0 else None)
        axes.text(training + held_out + 250, y, f'{training:,} + {held_out:,}', va='center')
    axes.set_yticks(range(len(counts)), list(counts))
    axes.invert_yaxis()
    axes.set_xlim(0, 21000)
    axes.set_xticks([])
    axes.spines['bottom'].set_visible(False)
    axes.set_xlabel('tables')
    axes.legend(frameon=False, loc='lower right')
    save(figure, 'datasets.svg')


def limits():
    followed = json.loads((RUN / 'label_following.json').read_text())['closest to asked type']  # '8 of 12'
    followed_count, asked_count = int(followed.split()[0]), int(followed.split()[-1])
    figure, (stacked_axes, label_axes) = plt.subplots(2, 1, figsize=(5, 6))
    values = [score('MesaTask', REAL, 'stacked share'), score('MesaTask', BEST_OF_8, 'stacked share')]
    bars = stacked_axes.bar(['real tables', 'generated'], values, color=['white', 'black'], edgecolor='black', width=0.5)
    stacked_axes.bar_label(bars, [f'{value:.1%}' for value in values], padding=3)
    stacked_axes.set_title('MesaTask objects that are stacked', pad=18)
    stacked_axes.set_yticks([])
    stacked_axes.spines['left'].set_visible(False)
    for index in range(asked_count):
        label_axes.scatter(index % 6, index // 6, s=500, marker='s', edgecolor='black',
                           facecolor='black' if index < followed_count else 'white')
    label_axes.set_xlim(-0.7, 5.7)
    label_axes.set_ylim(1.8, -0.8)
    label_axes.set_title(f'table types followed: {followed}')
    label_axes.set_aspect('equal')
    figure.tight_layout()
    label_axes.axis('off')
    save(figure, 'limits.svg')


FIGURES.mkdir(exist_ok=True)
stack_level_bars()
dataset_split()
best_of_8()
held_out_losses()
changes()
results()
limits()
print(sorted(path.name for path in FIGURES.iterdir()))
