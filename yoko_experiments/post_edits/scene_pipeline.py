"""The two-phase pipeline of final_deliverables/baselines/run_baselines.py for one table of any size.

    phase 1  Kevin's StackTableModel (weights: kevin_experiments/stacking/runs/no_dataset_label) fills the table:
             generate_table without the stop choice, then run_baselines.objects_that_fit keeps what fits.
    phase 2  the boxes are released in MuJoCo (Tim's stackgen) and settle for 5 s, as run_baselines.settle
             does without a pool.

The result is a scene in the scenes_to_render.json format (render_scenes.py, style_chat.py).
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Tim's modules default MuJoCo to EGL, which macOS lacks; phase 2 only simulates, so any GL backend that loads will do.
os.environ.setdefault('MUJOCO_GL', 'glfw' if sys.platform == 'darwin' else 'egl')
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'final_deliverables/baselines'))
import run_baselines as RB  # noqa: E402

TABLE_SIZE_RANGE_M = (0.3, 3.0)


class SceneGenerator:
    """Loads the generator once (about a second), then makes one scene per call."""

    def __init__(self):
        import torch
        from scipy.spatial import ConvexHull
        self.torch = torch
        self.generate_table, self.model, g = RB.M.load_generator('cpu', source='MesaTask')  # sizes from MesaTask objects
        g['class_can_be_placed'][g['STOP']] = False   # as run_baselines.generate: fill, then keep what fits
        cells = [''.join(c['source']) for c in json.loads(RB.M.NOTEBOOK.read_text())['cells'] if c['cell_type'] == 'code']
        g['ConvexHull'] = ConvexHull
        exec(RB.M._between(RB.M._one(cells, 'def table_outline_of'), 'def table_outline_of', '\n\n\n'), g)
        self.g = g
        self.table_types = [t for t in g['TABLE_TYPES'] if t != 'unknown'] + ['unknown']

    def generate(self, width_m, depth_m, table_type='dining_table', seed=0):
        torch, g = self.torch, self.g
        for size in (width_m, depth_m):
            if not TABLE_SIZE_RANGE_M[0] <= size <= TABLE_SIZE_RANGE_M[1]:
                raise ValueError(f'table sides must be {TABLE_SIZE_RANGE_M[0]} to {TABLE_SIZE_RANGE_M[1]} m, not {size:.2f} m')
        if table_type not in g['TABLE_TYPES']:
            raise ValueError(f'unknown table type {table_type!r}')
        corners = torch.tensor([[-1.0, -1.0, 0], [1.0, -1.0, 0], [1.0, 1.0, 0], [-1.0, 1.0, 0]])
        outline = g['table_outline_of'](corners * torch.tensor([width_m / 2, depth_m / 2, 1.0])).float()
        g['tables'] = {'table_outlines': outline[None]}
        g['table_tensors'] = {'table_sources': torch.tensor([g['SOURCE_NAMES'].index('MesaTask')]),
                              'table_types': torch.tensor([g['TABLE_TYPES'].index(table_type)])}

        t0 = time.perf_counter()                                              # phase 1
        trajectories = []
        boxes, supports = self.generate_table(self.model, 0, seed=int(seed), trajectories=trajectories)
        boxes, supports, _ = RB.objects_that_fit(g, boxes, supports, trajectories, outline)
        phase1_seconds = time.perf_counter() - t0
        boxes = boxes.numpy().round(5)
        classes = [g['CLASS_NAMES'][int(c)] for c in boxes[:, 6]]
        scene = dict(name=f'webcam_{table_type}_{width_m:.2f}x{depth_m:.2f}_s{int(seed)}', title=f'{table_type.replace("_", " ")}, seed {int(seed)}',
                     outline_xy=outline.numpy().round(5).tolist(), classes=classes, boxes=boxes.tolist(),
                     supports=[int(s) for s in supports], table_type=table_type, seed=int(seed), phase1_seconds=phase1_seconds)
        if len(boxes) == 0:
            return dict(scene, phase2_seconds=0.0)

        t0 = time.perf_counter()                                              # phase 2, as run_baselines.settle without a pool
        physics = RB.M.raw_box_scene(RB.B.load_scene(dict(id=scene['name'], table_outline=scene['outline_xy'], boxes=scene['boxes'],
                                                          classes=classes, supports=scene['supports'])))
        frames = [physics.poses()[1:]]
        for _ in range(RB.FRAMES):
            physics.step(round(RB.FRAME_S / physics.model.opt.timestep))
            frames.append(physics.poses()[1:])
        physics.close()
        frames = np.array(frames)                                             # [frame][object] -> x y z qw qx qy qz
        frames[:, :, 2] -= RB.M.TABLE_H                                       # heights above the table top, as in the boxes
        settled = boxes.copy()
        settled[:, :3] = frames[-1][:, :3]
        settled[:, 7] = 2 * np.arctan2(frames[-1][:, 6], frames[-1][:, 3])
        return dict(scene, boxes=settled.round(5).tolist(), poses=frames.transpose(1, 0, 2).round(4).tolist(),
                    frame_seconds=RB.FRAME_S, phase2_seconds=time.perf_counter() - t0,
                    fell_off_table=int((settled[:, 2] < -0.05).sum()))
