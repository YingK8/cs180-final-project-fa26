# CS 180: 3D point clouds and table scenes with flow matching

Most of these models start from random noise and move it, step by step, into a 3D shape or an object's place on a table.
This branch, `kevin-stacking`, focuses on **objects stacked on other objects**.

## Stacking (current work)

| File in `kevin_experiments/stack_up/` | What it does |
|---|---|
| [`stack_up.ipynb`](kevin_experiments/stack_up/stack_up.ipynb) | Fills a table, then uses flat objects as new tables. Uses the trained v5 table model; trains nothing. |
| [`stack_table_model.ipynb`](kevin_experiments/stack_up/stack_table_model.ipynb) | A new model that also picks what each object rests on. Only a short test run so far, not fully trained. |
| [`count_mesatask_stacks.py`](kevin_experiments/stack_up/count_mesatask_stacks.py) | Counts the stacks in the MesaTask dataset. |

## Other experiments

| Folder in `kevin_experiments/` | What it does |
|---|---|
| [`object_ar`](kevin_experiments/object_ar) | Fills a table one object at a time. Scores for every training run are in [`runs/RUNS.md`](kevin_experiments/object_ar/runs/RUNS.md). |
| [`table_plane`](kevin_experiments/table_plane) | Finds a table with an iPhone camera and can fill it with objects. |
| [`procedural`](kevin_experiments/procedural) | Builds table scenes from hand-written rules. |
| [`stack_ar`](kevin_experiments/stack_ar) | Learns stacking by taking piles apart. |
| [`room_ar`](kevin_experiments/room_ar) | Generates room layouts. |
| [`table_fill`](kevin_experiments/table_fill) | Fills a blank table with points. |
| [`block_stack`](kevin_experiments/block_stack), [`block_grid`](kevin_experiments/block_grid) | Stacks of blocks. |
| [`pointcloud_fm`](kevin_experiments/pointcloud_fm) | Generates chair point clouds. |

`yoko_experiments/` holds a scene graph of stacked chairs.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

- Run notebooks from the top folder of this repo so their file paths work.
- Train on Kaggle: the datasets are large. Most experiment folders have a `kernel-metadata.json` for Kaggle.
- Some notebooks install extra packages themselves.
- The table model weights are in git, with the commit and branch that made each one: see [`runs/RUNS.md`](kevin_experiments/object_ar/runs/RUNS.md).
- Older model weights are in git too: see [`OLDER_MODELS.md`](kevin_experiments/OLDER_MODELS.md).
- Other weights (`*.pt`), datasets (`data/`) and almost all Kaggle downloads (`.kaggle-outputs/`) are not in git.
