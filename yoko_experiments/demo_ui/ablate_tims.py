"""With and without Tim's model matching, for each tabletop: the same fill, simulated both ways.

    uv run --project grant_experiments --with mujoco --with coacd python yoko_experiments/demo_ui/ablate_tims.py

For every shape and theme the table is filled once (the same fill as make_demo_gifs.py: same seed, same boxes).
Then the boxes get their 3D models two ways and each is simulated (app.settle):
  own     each box keeps the model its size came from, stretched to the box
  tims    Tim's matching (app.match_scene): a model near the box in size, of its class, at its real proportions, with a
          flat top where something rests on it
Per table and way: DSS (% of objects that move less than 3 cm and turn less than 30 degrees), how many tip over
(turn 30 degrees or more), and how many end off the table. Written to tims_ablation.json and tims_ablation.md as it goes.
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
from sweep_objects import MOVED_M, TURNED_DEG  # noqa: E402
from tablefill import scan as S  # noqa: E402

THEMES = ['cafe', 'office', 'kitchen', 'dinner party', 'picnic', 'birthday', 'studying', 'toys', 'bathroom', 'none']
SHAPES = ['square', 'rectangle', 'circle', 'oval', 'hexagon', 'pentagon', 'semicircle', 'polygon']


def physics(table, paths):
    paths = [np.asarray(p) for p in paths if p is not None]
    moved = np.array([np.linalg.norm(p[-1, :3] - p[0, :3]) for p in paths])
    turned = np.array([np.degrees(2 * np.arccos(min(1.0, abs(float(p[-1, 3:] @ p[0, 3:]))))) for p in paths])
    off = ~S.inside_polygon(np.array([p[-1, :2] for p in paths]), np.asarray(table.outline_xy))
    return {'simulated': len(paths), 'dss_pct': round(float(100 * ((moved < MOVED_M) & (turned < TURNED_DEG)).mean()), 1),
            'tipped': int((turned >= TURNED_DEG).sum()), 'off_table': int(off.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--shapes', nargs='+', default=SHAPES)
    parser.add_argument('--themes', nargs='+', default=THEMES)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, default=HERE / 'demo_gifs')
    args = parser.parse_args()
    app, rows = A.App(), []
    for shape in args.shapes:
        for theme_text in args.themes:
            table, K, steps, result = G.fill(app, shape, theme_text, args.seed)
            with_tims, matches = G.tims_models(app, result, args.seed)
            row = {'shape': shape, 'theme': theme_text, 'objects': len(result.boxes), 'stacked': int(sum(s >= 0 for s in result.supports)),
                   'own': physics(table, G.scene_of(app, table, K, steps, result, seed=args.seed)[2]),
                   'tims': physics(table, G.scene_of(app, table, K, steps, with_tims, matches=matches, seed=args.seed)[2])}
            rows.append(row)
            print(row, flush=True)
            (args.out / 'tims_ablation.json').write_text(json.dumps(rows, indent=1))
            ways = [('own', "own models"), ('tims', "Tim's")]
            lines = ['| shape | theme | objects | stacked | ' + ' | '.join(f'DSS % {n} | tipped {n} | off table {n}' for _, n in ways) + ' |',
                     '|' + ' --- |' * (4 + 3 * len(ways))]
            lines += [f"| {r['shape']} | {r['theme']} | {r['objects']} | {r['stacked']} | " +
                      ' | '.join(f"{r[w]['dss_pct']} | {r[w]['tipped']} | {r[w]['off_table']}" for w, _ in ways) + ' |' for r in rows]
            total = {w: sum(r[w]['simulated'] for r in rows) for w, _ in ways}
            lines.append('| **all** | | ' + f"{sum(r['objects'] for r in rows)} | {sum(r['stacked'] for r in rows)} | " + ' | '.join(
                f"{sum(r[w]['dss_pct'] * r[w]['simulated'] for r in rows) / max(total[w], 1):.1f} | {sum(r[w]['tipped'] for r in rows)} | {sum(r[w]['off_table'] for r in rows)}"
                for w, _ in ways) + ' |')
            (args.out / 'tims_ablation.md').write_text("# With and without Tim's model matching: the same fill, simulated both ways\n\n" + '\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
