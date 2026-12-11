"""How a table changes as more objects go on it: one fill, looked at after every object.

    uv run --project grant_experiments --with mujoco --with coacd --with matplotlib python yoko_experiments/demo_ui/sweep_objects.py \
        --shape rectangle --theme cafe --max 100 --out yoko_experiments/demo_ui/object_sweep

One table is filled until max objects or until nothing more fits. For every n from 1 to the number placed, the first n
objects are taken as a scene of their own: simulated on their own (MuJoCo), scored, and drawn as a demo GIF package
(make_demo_gifs.py: n<###>.json, n<###>_build.gif, n<###>_spin.gif). The scores go to sweep.json, sweep.md and
sweep.png. They use the definitions of final_deliverables/baselines/results.md, computed here from this scene:

  objects / m2, table covered %   how full the table is
  Col_O                           % of object pairs whose boxes overlap by more than 5 mm
  SS                              % of objects whose centre, seen from above, lies inside what they rest on
  DSS                             % of objects that move less than 3 cm and turn less than 30 degrees when simulated
                                  (here until all are still, at most app.SETTLE_S seconds; the baselines use 5 s)

The judge's scores are not made here: they need a rendered front and perspective view per n and a Claude call each.
--no-gifs scores only; --every k draws a GIF package only for every k-th n (and the last).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import app as A  # noqa: E402
import make_demo_gifs as G  # noqa: E402
from tablefill import fill as F, scan as S  # noqa: E402

COLLIDE_M, MOVED_M, TURNED_DEG = 0.005, 0.03, 30.0


def scores(table, result, paths):
    boxes, n = np.asarray(result.boxes, float), len(result.boxes)
    outline = np.asarray(table.outline_xy)
    x, y = outline[:, 0], outline[:, 1]
    area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    covered = np.zeros(table.grid.shape, bool)
    for box in boxes:
        cells = F.footprint_cells(table.grid, box)[0]
        cells = cells[(cells >= 0).all(1) & (cells < table.grid.shape).all(1)]
        covered[cells[:, 0], cells[:, 1]] = True
    pairs = sum(int(F.boxes_overlap(boxes[k], boxes[:k], COLLIDE_M).sum()) for k in range(1, n))
    inside = 0
    for box, support in zip(boxes, result.supports):
        if support < 0:
            inside += bool(S.inside_polygon(box[None, :2], outline)[0])
        else:
            under = boxes[support]
            c, s = np.cos(under[7]), np.sin(under[7])
            dx, dy = box[:2] - under[:2]
            inside += abs(c * dx + s * dy) <= under[3] / 2 and abs(-s * dx + c * dy) <= under[4] / 2
    simulated = [np.asarray(p) for p in paths if p is not None]
    still = 0
    for path in simulated:
        moved = np.linalg.norm(path[-1, :3] - path[0, :3])
        turned = np.degrees(2 * np.arccos(min(1.0, abs(float(path[-1, 3:] @ path[0, 3:])))))
        still += moved < MOVED_M and turned < TURNED_DEG
    return {'n': n, 'objects_per_m2': round(float(n / area), 2), 'covered_pct': round(float(100 * (covered & table.inside).sum() / table.inside.sum()), 1),
            'col_o_pct': round(100 * pairs / (n * (n - 1) / 2), 2) if n > 1 else 0.0, 'ss_pct': round(float(100 * inside / n), 1),
            'dss_pct': round(float(100 * still / len(simulated)), 1) if simulated else None, 'stacked': int(sum(s >= 0 for s in result.supports))}


def chart(rows, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = [r['n'] for r in rows]
    figure, (fullness, physics) = plt.subplots(1, 2, figsize=(11, 4))
    fullness.plot(n, [r['covered_pct'] for r in rows], color='#333', label='table covered %')
    fullness.plot(n, [r['objects_per_m2'] for r in rows], color='#1f7ae0', label='objects / m²')
    fullness.plot(n, [r['stacked'] for r in rows], color='#2f9e57', label='objects resting on another')
    fullness.set_xlabel('objects on the table'); fullness.set_title('How full'); fullness.legend(frameon=False)
    physics.plot(n, [r['dss_pct'] for r in rows], color='#333', label='DSS: stay put when simulated % ↑')
    physics.plot(n, [r['ss_pct'] for r in rows], color='#2f9e57', label='SS: centre over its support % ↑')
    physics.plot(n, [r['col_o_pct'] for r in rows], color='#e5322d', label='Col_O: pairs that collide % ↓')
    physics.set_xlabel('objects on the table'); physics.set_ylim(-3, 103); physics.set_title('Physics'); physics.legend(frameon=False)
    for axes in (fullness, physics):
        axes.spines[['top', 'right']].set_visible(False)
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)


JUDGED = ['CwT', 'OQR', 'LCR', 'PP']       # final_deliverables/baselines/judge_prompt.md: each 1 to 7


def add_judge(out, work):
    """File the judge's scores (work/batch_*/scores.json, scene ids as in out/judge_key.json) into sweep.json and
    sweep.md, and draw them against n in sweep_judge.png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    key = json.loads((out / 'judge_key.json').read_text())
    sweep = json.loads((out / 'sweep.json').read_text())
    by_n = {row['n']: row for row in sweep['rows']}
    for path in sorted(Path(work).glob('batch_*/scores.json')):
        for score in json.loads(path.read_text()):
            assert all(score[k] in range(1, 8) for k in JUDGED), (path, score)
            by_n[int(key[score['scene']][1:])]['judge'] = {k: score[k] for k in JUDGED} | {'reasons': score.get('reasons')}
    rows = sweep['rows']
    assert all('judge' in row for row in rows), [row['n'] for row in rows if 'judge' not in row]
    (out / 'sweep.json').write_text(json.dumps(sweep, indent=1))
    keys = ['n', 'objects_per_m2', 'covered_pct', 'stacked', 'col_o_pct', 'ss_pct', 'dss_pct']
    lines = ['| ' + ' | '.join(keys + JUDGED) + ' |', '|' + ' --- |' * len(keys + JUDGED)]
    lines += ['| ' + ' | '.join([str(r[k]) for k in keys] + [str(r['judge'][k]) for k in JUDGED]) + ' |' for r in rows]
    (out / 'sweep.md').write_text(f'# {sweep["shape"]} table, theme "{sweep["theme"]}", seed {sweep["seed"]}: scores after every object\n\n'
                                  'CwT, OQR, LCR, PP: the Claude judge (final_deliverables/baselines/judge_prompt.md), 1 to 7.\n\n' + '\n'.join(lines) + '\n')
    figure, axes = plt.subplots(figsize=(6.5, 4))
    names = {'CwT': 'CwT: matches the prompt', 'OQR': 'OQR: objects recognisable', 'LCR': 'LCR: layout coherent', 'PP': 'PP: physically plausible'}
    for k, colour in zip(JUDGED, ['#1f7ae0', '#2f9e57', '#e5822d', '#333']):
        axes.plot([r['n'] for r in rows], [r['judge'][k] for r in rows], color=colour, label=names[k])
    axes.set_ylim(0.8, 7.2); axes.set_xlabel('objects on the table'); axes.set_ylabel('judge score (1 to 7)')
    axes.set_title(f'{sweep["shape"]} table, "{sweep["theme"]}": the judge, after every object'); axes.legend(frameon=False)
    axes.spines[['top', 'right']].set_visible(False)
    figure.tight_layout(); figure.savefig(out / 'sweep_judge.png', dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--shape', choices=sorted(G.SHAPES), default='rectangle')
    parser.add_argument('--theme', default='cafe')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max', type=int, default=100, help='stop the fill at this many objects')
    parser.add_argument('--look', choices=['plan', 'flat', 'textured'], default='flat')
    parser.add_argument('--every', type=int, default=1, help='draw a GIF package for every k-th n (and the last)')
    parser.add_argument('--no-gifs', action='store_true')
    parser.add_argument('--no-tims', action='store_true', help="keep each box's own model instead of Tim's matched one")
    parser.add_argument('--out', type=Path, default=HERE / 'object_sweep')
    parser.add_argument('--judge', type=Path, help="only file the judge's scores from this folder of batches into --out")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.judge:
        return add_judge(args.out, args.judge)
    app = A.App()
    table, K, steps, result = G.fill(app, args.shape, args.theme, args.seed, max_objects=args.max)
    result, matches = (result, []) if args.no_tims else G.tims_models(app, result, args.seed)     # once, for the whole table
    total = len(result.boxes)
    print(f'{total} objects placed (asked for up to {args.max})', flush=True)
    rows = []
    for n in range(1, total + 1):
        scene, part, paths = G.scene_of(app, table, K, steps, result, n, matches=matches, shape=args.shape, theme=args.theme, seed=args.seed, look=args.look)
        rows.append(scores(table, part, paths))
        print(rows[-1], flush=True)
        (args.out / 'sweep.json').write_text(json.dumps({'shape': args.shape, 'theme': args.theme, 'seed': args.seed, 'rows': rows}, indent=1))
        if not args.no_gifs and (n % args.every == 0 or n == total):
            name = f'n{n:03d}'
            (args.out / f'{name}.json').write_text(json.dumps(scene, default=G.plain))
            G.render_gifs(app, scene, args.out, name)
    keys = ['n', 'objects_per_m2', 'covered_pct', 'stacked', 'col_o_pct', 'ss_pct', 'dss_pct']
    lines = ['| ' + ' | '.join(keys) + ' |', '| ' + ' | '.join('---' for _ in keys) + ' |']
    lines += ['| ' + ' | '.join(str(r[k]) for k in keys) + ' |' for r in rows]
    (args.out / 'sweep.md').write_text(f'# {args.shape} table, theme "{args.theme}", seed {args.seed}: scores after every object\n\n' + '\n'.join(lines) + '\n')
    chart(rows, args.out / 'sweep.png', f'{args.shape} table, "{args.theme}": {total} objects, one at a time')
    print(f'{args.out}: sweep.json, sweep.md, sweep.png', flush=True)


if __name__ == '__main__':
    main()
