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

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

- Run notebooks from the top folder of this repo so their file paths work.
- Train on Kaggle: the datasets are large. `stack_up` has a `kernel-metadata.json` for Kaggle.
- Some notebooks install extra packages themselves.
- Other weights (`*.pt`), datasets (`data/`) and almost all Kaggle downloads (`.kaggle-outputs/`) are not in git.
