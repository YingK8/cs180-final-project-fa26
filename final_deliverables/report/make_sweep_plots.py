"""Fig. 6's two graphs of the "cafe" sweep, drawn as SVG with live text and written into index.html, so they are set
in the page's own typeface at the size of its captions.

    python final_deliverables/report/make_sweep_plots.py     (reads object_sweep/sweep.json)
"""
import io
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAGE = HERE / 'index.html'
rows = json.loads((HERE / 'object_sweep/sweep.json').read_text())['rows']
n = [r['n'] for r in rows]
# a figure is drawn 4.4 in (317 pt) wide and shown one text column wide, about 421 px: 9.75 pt text comes out at the body's 13 px
TEXT = 9.75
plt.rcParams.update({'font.family': 'monospace', 'font.size': TEXT, 'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'legend.fontsize': TEXT, 'legend.title_fontsize': TEXT, 'axes.titlesize': TEXT, 'axes.titlelocation': 'left',
                     'lines.linewidth': 1.2, 'figure.constrained_layout.use': True})
SIZE = (4.4, 5.0)


def key_above(axes, title):
    """The legend above the plot, under its title, so no label lies over a line."""
    axes.legend(title=title, alignment='left', loc='lower left', bbox_to_anchor=(0, 1.02), borderaxespad=0, borderpad=0, labelspacing=0.25)


def svg(figure, label):
    out = io.StringIO()
    figure.savefig(out, format='svg', transparent=True)
    plt.close(figure)
    text = out.getvalue()
    text = text[text.index('<svg'):]
    text = re.sub(r'<metadata>.*?</metadata>', '', text, flags=re.S)
    text = re.sub(r"font(-family)?: ?[^;\"]*monospace", lambda m: m.group(0).split(':')[0] + ': inherit', text)   # the page's typeface
    text = re.sub(r'<svg [^>]*viewBox="([^"]*)"[^>]*>', rf'<svg class="plot" viewBox="\1" role="img" aria-label="{label}">', text, count=1)
    return text


def fullness_and_physics():
    figure, (fullness, physics) = plt.subplots(2, 1, figsize=SIZE)
    fullness.plot(n, [r['covered_pct'] for r in rows], color='#333', label='coverage (%)')
    fullness.plot(n, [r['objects_per_m2'] for r in rows], color='#1f7ae0', label='density (objects / m²)')
    fullness.plot(n, [r['stacked'] for r in rows], color='#2f9e57', label='stacked objects')
    key_above(fullness, 'Occupancy')
    physics.plot(n, [r['dss_pct'] for r in rows], color='#333', label='dynamic stability (DSS, %) ↑')
    physics.plot(n, [r['ss_pct'] for r in rows], color='#2f9e57', label='static stability (SS, %) ↑')
    physics.plot(n, [r['col_o_pct'] for r in rows], color='#e5322d', label='collisions (Col_O, %) ↓')
    physics.set_xlabel('object count'); physics.set_ylim(-3, 103); key_above(physics, 'Physics')
    return svg(figure, 'Fullness and physics against number of objects')


def judges():
    criteria = {'CwT': 'consistency with text', 'OQR': 'object quality', 'LCR': 'layout coherence', 'PP': 'physical plausibility'}
    who = {'judge': ('Opus', '#14120E', 'o'), 'judge_haiku': ('Haiku', '#D97757', 's')}
    figure, axes = plt.subplots(2, 2, figsize=SIZE, sharex=True, sharey=True)
    for ax, (key, title) in zip(axes.flat, criteria.items()):
        for judge, (name, colour, marker) in who.items():
            ax.plot(n, [r[judge][key] for r in rows], color=colour, marker=marker, markersize=2.6, label=name)
        ax.set_title(title); ax.set_ylim(0.6, 7.4); ax.set_yticks(range(1, 8)); ax.grid(axis='y', color='#E6E1D4', linewidth=0.6)
    for ax in axes[1]:
        ax.set_xlabel('object count')
    for ax in axes[:, 0]:
        ax.set_ylabel('score (1 to 7)')
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc='outside upper left', ncols=2, title='Judge', alignment='left')
    return svg(figure, 'Opus and Haiku judge scores after every object, one panel per criterion')


page = PAGE.read_text()
for name, drawn in (('sweep', fullness_and_physics()), ('judges', judges())):
    page, k = re.subn(rf'<!--plot:{name}-->.*?<!--/plot:{name}-->', lambda m: f'<!--plot:{name}-->{drawn}<!--/plot:{name}-->', page, flags=re.S)
    assert k == 1, f'no <!--plot:{name}--> ... <!--/plot:{name}--> in index.html'
PAGE.write_text(page)
print('wrote both graphs into', PAGE)
