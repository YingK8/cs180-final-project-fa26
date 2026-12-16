"""Recomputes the numbers in Results C (comparison with TabletopGen) from the raw scores on the other branches.

Run in the repository, after `git fetch`:
    python3 final_deliverables/report/comparison.py             the numbers
    python3 final_deliverables/report/comparison.py pictures    comparison/*.png, the figure's renders without background (needs Pillow)

DSS here is the share of objects that move less than 3 cm and turn less than 30 degrees in 5 s of MuJoCo, starting
from each method's finished scene. The 100% in final_deliverables/baselines/results.md is not comparable: it starts
from our scenes after they had already settled for 5 s, and real MesaTask tables score 100% that way too.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

TWO_PHASE = 'origin/two-phase-baselines:final_deliverables/baselines'
TABLETOPGEN = 'origin/tabletopgen-benchmark:tim_experiments/stack_datagen/results/benchmark/per_scene/tabletopgen.json'


def load(where):
    return json.loads(subprocess.run(['git', 'show', where], capture_output=True, text=True, check=True).stdout)


def stays_put(start, end):
    """Poses are x y z qw qx qy qz."""
    cos = abs(sum(a * b for a, b in zip(start[3:], end[3:]))) / math.hypot(*start[3:]) / math.hypot(*end[3:])
    return math.dist(start[:3], end[:3]) < 0.03 and math.degrees(2 * math.acos(min(1, cos))) < 30


def area(outline):
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(outline, outline[1:] + outline[:1]))) / 2


def fullness(scenes):
    """Mean objects per table, and mean % of the table under the boxes that stand on it."""
    covered = [sum(b[3] * b[4] for b, s in zip(d['boxes'], d['supports']) if s < 0) / area(d['table_outline']) for d in scenes]
    return sum(len(d['boxes']) for d in scenes) / len(scenes), 100 * sum(covered) / len(scenes)


def pictures(scenes=(3, 9, 10)):
    from PIL import Image, ImageChops, ImageDraw, ImageFilter
    here = Path(__file__).resolve().parent
    (here / 'comparison').mkdir(exist_ok=True)
    for i in scenes:
        for method, name in (('matched_phase1', 'ours'), ('tabletopgen', 'tabletopgen')):
            im = Image.open(here.parent / f'baselines/renders/{method}__scene_{i}_perspective.png').convert('RGB')
            filled = im.copy()
            ImageDraw.floodfill(filled, (0, 0), (255, 0, 255), thresh=12)   # only the white joined to the corner, not white objects
            background = ImageChops.difference(filled, im).convert('L').point(lambda v: 255 if v else 0)
            edge = background.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(0.7))
            im.putalpha(ImageChops.invert(edge))
            im.crop((90, 20, 555, 450)).save(here / f'comparison/{name}_{i}.png', optimize=True)   # one crop for all: same scale


if sys.argv[1:] == ['pictures']:
    sys.exit(pictures())

matched = [load(f'{TWO_PHASE}/scenes/matched_phase1/scene_{i}.json') for i in range(1, 19)]
prompts = [load(f'{TWO_PHASE}/scenes/all_data_phase1/p{i:02d}.json') for i in range(30)]
settled = [load(f'{TWO_PHASE}/scenes/all_data_two_phase/p{i:02d}.json') for i in range(30)]
theirs = [row['real'] for row in load(TABLETOPGEN)['rows']]
covered_theirs = load(f'{TWO_PHASE}/packing_density.json')['summary']['TabletopGen, 18 released scenes']['covered_percent']

for name, scenes in ('ours, same 18 tables', matched), ('ours, 30 prompts', prompts):
    print(f'{name}: %.1f objects per table, %.1f%% covered' % fullness(scenes))
print(f'TabletopGen: {sum(r["objects"] for r in theirs) / len(theirs):.1f} objects per table, {covered_theirs:.1f}% covered')

ours_ok = [stays_put(pose[0], pose[-1]) for d in settled for pose in d['poses']]
for name, ok, n in (('ours', sum(ours_ok), len(ours_ok)),
                    ('TabletopGen', sum(r['settled'] for r in theirs), sum(r['objects'] for r in theirs))):
    print(f'DSS {name}: {ok} of {n} = {100 * ok / n:.1f}%')
seconds = [d['phase1_seconds'] + d['phase2_seconds'] for d in settled]
print(f'seconds per table, meshes and physics included: {sum(seconds) / len(seconds):.1f}')

judged = json.loads((Path(__file__).resolve().parent / 'comparison/judge_scores.json').read_text())
first, second = judged['first'], judged['second']
mean = {}
for method in 'matched_phase1', 'tabletopgen':
    rows = [first[f'{method}__scene_{i}'] for i in range(1, 19)]
    mean[method] = [(s['OQR'] + s['LCR'] + s['PP']) / 3 for s in rows]
    print(f'judge, {method}:', ', '.join(f'{k} {sum(s[k] for s in rows) / 18:.2f}' for k in ('OQR', 'LCR', 'PP')),
          f'mean {sum(mean[method]) / 18:.2f}')
print('tables where TabletopGen scores higher:', sum(a < b for a, b in zip(*mean.values())), 'of 18')
gaps = [abs(first[n][k] - second[n][k]) for n in second for k in ('OQR', 'LCR', 'PP')]
print(f'judged twice: {len(second)} scenes, mean difference {sum(gaps) / len(gaps):.2f}, largest {max(gaps)}')
