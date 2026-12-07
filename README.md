# CS 180 — Final Project
[google drive](https://drive.google.com/drive/folders/1bNsRn3a6OSVzhzZIIkZG1gD99Xb135vb)

Most of these models start from random noise and move it, step by step, into a 3D shape or an object's place on a table.
This work focuses on **objects stacked on other objects**.

## Stacking (current work)

| File in `kevin_experiments/stacking/` | What it does |
|---|---|
| [`rule_stacker.ipynb`](kevin_experiments/stacking/rule_stacker.ipynb) | Fills a table, then uses flat objects as new tables. Uses the trained v5 table model; trains nothing. |
| [`stack_model.ipynb`](kevin_experiments/stacking/stack_model.ipynb) | A model that picks each object's class, real size and what it rests on (the table or an object), then places it on that support with a flow. Trained with Mingliang's overlap and table-boundary losses, weighted by flow time t, at 4 times his weights. Generation keeps the best of 8 placements by a hand-written overlap and overhang check. Weights, notebook and scores: [`stacking/runs/t_weighted_strong`](kevin_experiments/stacking/runs/t_weighted_strong). Report: [`results/report.html`](kevin_experiments/stacking/results/report.html) (charts drawn by `make_report_figures.py`). |
| [`render_3d/`](kevin_experiments/stacking/render_3d) | Draws saved scenes with coloured MesaTask 3D models (Kaggle kernel `table-scenes-render`). |
| [`count_mesatask_stacks.py`](kevin_experiments/stacking/count_mesatask_stacks.py) | Counts the stacks in the MesaTask dataset. |

The v5 table model that `rule_stacker.ipynb` uses is in [`object_ar/runs/v5`](kevin_experiments/object_ar/runs/v5).

All other experiments are on the `kevin-experiments` branch, in folders numbered from oldest to newest.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

- Run notebooks from the top folder of this repo so their file paths work.
- Train on Kaggle: the datasets are large. `stacking` has a `kernel-metadata.json` for Kaggle.
- Some notebooks install extra packages themselves.
- Other weights (`*.pt`), datasets (`data/`) and almost all Kaggle downloads (`.kaggle-outputs/`) are not in git.
