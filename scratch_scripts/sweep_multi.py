"""Judge-score sweep over several scenes. Ours: one fill per theme on the rectangle table, cut after n objects.
TabletopGen: its released scenes cut after their first n objects (its stated placement order). Frames only."""
import json, os, sys
from pathlib import Path
import numpy as np
REPO = Path('/Users/meli/Desktop/Kevin/UCB/cs180/final')
sys.path.insert(0, str(REPO / 'final_deliverables/report')); sys.path.insert(0, str(REPO / 'yoko_experiments/demo_ui'))
import comparison_renders as C
import make_demo_gifs as G
import sweep_objects as W
OUT = Path(__file__).parent / 'sweep_multi'; FRAMES = OUT / 'frames'; FRAMES.mkdir(parents=True, exist_ok=True)
THEMES, CUTS = ['cafe', 'office', 'bathroom', 'kitchen'], [2, 4, 6, 9, 12, 15, 18, 21, 24, 27]
TTG_SCENES, TTG_CUTS = [1, 2, 9, 12, 13, 14], [2, 4, 6]
app = G.A.App()
rows = json.loads((OUT / 'rows.json').read_text()) if (OUT / 'rows.json').exists() else {}
for theme in THEMES:
    table, K, steps, result = G.fill(app, 'rectangle', theme, 0, max_objects=27)
    result, matches = G.tims_models(app, result, 0)
    total = len(result.boxes); print(theme, total, 'objects', flush=True)
    for n in [c for c in CUTS if c <= total]:
        name = f'ours__{theme}__n{n:02d}'
        if name in rows: continue
        scene, part, paths = G.scene_of(app, table, K, steps, result, n, matches=matches, shape='rectangle', theme=theme, seed=0, look='flat')
        G.render_gifs(app, scene, None, name, frames_dir=FRAMES)
        rows[name] = dict(method='ours', scene=theme, total=total, **W.scores(table, part, paths))
        (OUT / 'rows.json').write_text(json.dumps(rows, indent=1)); print(name, flush=True)
for number in TTG_SCENES:
    released = C.released_scene(number)
    outline, theirs = C.sharp_outline(released['table_outline']), C.released_boxes(released)
    ours = [b['box'] for b in json.loads((C.CARTOON / 'scenes' / f'ours__scene_{number}.json').read_text())['boxes']]
    table, K = C.shared_camera(G, outline, C.box_corners(np.r_[theirs[:, :6], np.asarray(ours)[:, :6]]))
    order = C.placement_order(theirs)
    for n in TTG_CUTS:
        name = f'tabletopgen__scene{number}__n{n:02d}'
        if name in rows: continue
        scene = C.tabletopgen_scene(G, number, table, K.copy(), False)
        scene['objects'] = [scene['objects'][k] for k in order[:n]]
        G.render_gifs(app, scene, None, name, replay=C.TTG_REPLAY, frames_dir=FRAMES, mesh_bytes=lambda uid: (C.CARTOON / 'meshes' / f'{uid}.glb').read_bytes())
        rows[name] = dict(method='tabletopgen', scene=f'scene_{number}', total=len(theirs), n=n)
        (OUT / 'rows.json').write_text(json.dumps(rows, indent=1)); print(name, flush=True)
