# CS 180: 3D point clouds and table scenes with flow matching

Most of these models start from random noise and move it, step by step, into a 3D shape or an object's place on a table.
This branch, `kevin-stacking`, focuses on **objects stacked on other objects**.

## Stacking (current work)

| File in `kevin_experiments/stack_up/` | What it does |
|---|---|
| [`stack_up.ipynb`](kevin_experiments/stack_up/stack_up.ipynb) | Fills a table, then uses flat objects as new tables. Uses the trained v5 table model; trains nothing. |
| [`stack_table_model.ipynb`](kevin_experiments/stack_up/stack_table_model.ipynb) | A new model that also picks what each object rests on. Only a short test run so far, not fully trained. |
| [`count_mesatask_stacks.py`](kevin_experiments/stack_up/count_mesatask_stacks.py) | Counts the stacks in the MesaTask dataset. |

The v5 table model that `stack_up.ipynb` uses is in [`object_ar/runs/v5`](kevin_experiments/object_ar/runs/v5).

All other experiments are on the `kevin-experiments` branch, in folders numbered from oldest to newest.

## Tidying (branch `tidy-table`, runs on your own computer)

| Notebook | What it does |
|---|---|
| [`stack_up/tidy_table.ipynb`](kevin_experiments/stack_up/tidy_table.ipynb) | Scatters the objects of real tables, then trains a model to move them all back |
| [`block_stack/cube_rebuild.ipynb`](kevin_experiments/block_stack/cube_rebuild.ipynb) | Cuts cubes into boxes, scatters them, then trains a model to rebuild the cube |

- Collision is the only hand-written cost. The rest is learned.
- Each notebook trains for up to 60 minutes (`TRAIN_MINUTES`), then scores itself and makes GIFs. A GPU helps. **No trained weights are included.**
- `cube_rebuild.ipynb` makes its own data. `tidy_table.ipynb` needs `tables_cache_official.pt` and `mesatask_layouts.json.gz` in `data/`. They are outputs of the private Kaggle notebook `kevinseriousying/table-data-prep`, so ask Kevin for them.
- Set `QUICK=1` before starting Jupyter for a small test run. Quick results only show that the code runs.

## Cleaning test (`kevin_experiments/cleaning`)

Compares ways to fine-tune a copy of v5 on clean layouts. Results: `results/fine_tuning_results.json`, example layouts: `results/clean_layouts.png`.
One run of 1,000 steps per method, so small differences may be luck. The weights are not included.
To rerun from the top folder: `python kevin_experiments/cleaning/clean_data.py`, then `v5_scenes.py` with 0, 1, 2 and 3, then `pilot.py`.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt jupyter
```

- Run notebooks from the top folder of this repo so their file paths work.
- Train on Kaggle: the datasets are large. `stack_up` has a `kernel-metadata.json` for Kaggle.
- Some notebooks install extra packages themselves.
- Other weights (`*.pt`), datasets (`data/`) and almost all Kaggle downloads (`.kaggle-outputs/`) are not in git.
