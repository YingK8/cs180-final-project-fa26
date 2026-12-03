# CS 180: 3D point clouds and table scenes with flow matching

Most of these models start from random noise and move it, step by step, into a 3D shape or an object's place on a table.
This branch, `kevin-experiments`, holds **every experiment except table stacking**.

## Stacking

The table stacking code is on the `kevin-stacking` branch.

## Experiments

| Folder in `kevin_experiments/` | What it does |
|---|---|
| [`01_pointcloud_fm`](kevin_experiments/01_pointcloud_fm) | Generates chair point clouds. |
| [`02_table_fill`](kevin_experiments/02_table_fill) | Fills a blank table with points. |
| [`03_procedural`](kevin_experiments/03_procedural) | Builds table scenes from hand-written rules. |
| [`04_object_ar`](kevin_experiments/04_object_ar) | Fills a table one object at a time. Scores for every training run are in [`runs/RUNS.md`](kevin_experiments/04_object_ar/runs/RUNS.md). |
| [`05_block_stack`](kevin_experiments/05_block_stack) | Stacks of blocks. |
| [`06_block_grid`](kevin_experiments/06_block_grid) | Grids of blocks. |
| [`07_table_plane`](kevin_experiments/07_table_plane) | Finds a table with an iPhone camera and can fill it with objects. |
| [`08_stack_ar`](kevin_experiments/08_stack_ar) | Learns stacking by taking piles apart. |
| [`09_room_ar`](kevin_experiments/09_room_ar) | Generates room layouts. |

`yoko_experiments/` holds a scene graph of stacked chairs.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

- Run notebooks from the top folder of this repo so their file paths work.
- Train on Kaggle: the datasets are large. Most experiment folders have a `kernel-metadata.json` for Kaggle.
- Some notebooks install extra packages themselves.
- The table model weights are in git, with the commit and branch that made each one: see [`runs/RUNS.md`](kevin_experiments/04_object_ar/runs/RUNS.md).
- Older model weights are in git too: see [`OLDER_MODELS.md`](kevin_experiments/OLDER_MODELS.md).
- Other weights (`*.pt`), datasets (`data/`) and almost all Kaggle downloads (`.kaggle-outputs/`) are not in git.
