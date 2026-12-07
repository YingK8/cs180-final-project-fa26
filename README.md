# CS 180 — Final Project
[google drive](https://drive.google.com/drive/folders/1bNsRn3a6OSVzhzZIIkZG1gD99Xb135vb)

Most of these models start from random noise and move it, step by step, into a 3D shape or an object's place on a table.
This work focuses on **objects stacked on other objects**.

## One pipeline

| Step | What happens | Where |
|---|---|---|
| 1. Layout | A flow model fills a table with boxes: class, size, what each box rests on, and its place. | [`kevin_experiments/stack_up`](kevin_experiments/stack_up) |
| 2. Real objects | Each box is replaced by the nearest scanned or PartNet object and lowered onto its support. | [`stackgen/bridge.py`](tim_experiments/stack_datagen/stackgen/bridge.py), [BRIDGE.md](tim_experiments/stack_datagen/BRIDGE.md) |
| 3. Physics check | The scene is simulated in MuJoCo: what collides, what stays put. | [`stackgen/benchmark.py`](tim_experiments/stack_datagen/stackgen/benchmark.py), [BENCHMARK.md](tim_experiments/stack_datagen/BENCHMARK.md) |
| 4. Comparison | The same scores on TabletopGen's released scenes, next to the numbers in their paper. | [BENCHMARK.md](tim_experiments/stack_datagen/BENCHMARK.md) |

| Boxes from the layout model | Real objects in their place |
|---|---|
| ![boxes](tim_experiments/stack_datagen/results/benchmark/ours_boxes.png) | ![real](tim_experiments/stack_datagen/results/benchmark/ours_real.png) |

## Comparison with TabletopGen

![new model as boxes, the same scene through the bridge, and a TabletopGen scene, each simulated for 5 s](tim_experiments/stack_datagen/results/benchmark/compare.gif)

[TabletopGen](https://d-robotics-ai-lab.github.io/TabletopGen.project/) turns text or one image into a tabletop scene of generated meshes.
We score our scenes and their 18 released scenes with the same code.

- **Col_O**: share of object pairs that overlap by more than 5 mm at the start.
- **Col_S**: share of scenes with at least one such pair.
- **DSS**: share of objects that move less than 3 cm and turn less than 30 degrees in 5 s of simulation.

| Scenes | Count | Objects / scene | Col_O % | Col_S % | DSS % | DSS % of stacked |
|---|---|---|---|---|---|---|
| Ours: `stack_table_model`, boxes as generated | 24 | 10.9 | 7.96 | 66.7 | 73.2 | 52.4 |
| Ours: `stack_table_model`, real scanned objects | 24 | 10.9 | 0.32 | 20.8 | 86.2 | 57.1 |
| Earlier: v5 + nudge, real scanned objects | 6 | 57.2 | 0.08 | 83.3 | 95.0 | 87.5 |
| TabletopGen, 18 released scenes, scored here | 18 | 7.2 | 0.00 | 0.0 | 94.6 | 55.6 |
| TabletopGen, as reported in their paper | 78 | – | 0.42 | 7.69 | 92.13 | – |
| MesaTask, as reported in their paper | 30 | – | 4.95 | 63.33 | – | – |

Two things to know before quoting these:

- The 24 `stack_table_model` scenes were generated on TO-Scene table outlines, not the MesaTask test tables of the model report, and score lower than the report's scenes. Details are in [BENCHMARK.md](tim_experiments/stack_datagen/BENCHMARK.md).
- TabletopGen's 18 scenes are the ones they published, not their test set, and hold 9 stacked objects in total.

## Stacking model

| File in `kevin_experiments/stack_up/` | What it does |
|---|---|
| [`stack_up.ipynb`](kevin_experiments/stack_up/stack_up.ipynb) | Fills a table, then uses flat objects as new tables. Uses the trained v5 table model; trains nothing. |
| [`stack_table_model.ipynb`](kevin_experiments/stack_up/stack_table_model.ipynb) | A model that picks each object's class, real size and what it rests on (the table or an object), then places it on that support with a flow. Trained with Mingliang's overlap and table-boundary losses, weighted by flow time t, at 4 times his weights. Generation keeps the best of 8 placements by a hand-written overlap and overhang check. Weights, notebook and scores: [`stack_up/runs/t_weighted_strong`](kevin_experiments/stack_up/runs/t_weighted_strong). Report: `results/stack_report.html` (built by `make_stack_report.py`). |
| [`render_3d/`](kevin_experiments/stack_up/render_3d) | Draws saved scenes with coloured MesaTask 3D models (Kaggle kernel `table-scenes-render`). |
| [`count_mesatask_stacks.py`](kevin_experiments/stack_up/count_mesatask_stacks.py) | Counts the stacks in the MesaTask dataset. |

The v5 table model that `stack_up.ipynb` uses is in [`object_ar/runs/v5`](kevin_experiments/object_ar/runs/v5).

## Real objects and physics

Everything is in [`tim_experiments/stack_datagen`](tim_experiments/stack_datagen). Code is in `stackgen/`, tests in `tests/`.

| Doc | What it covers |
|---|---|
| [BRIDGE.md](tim_experiments/stack_datagen/BRIDGE.md) | Real objects in place of the layout model's boxes, with a physics verdict and repair. |
| [BENCHMARK.md](tim_experiments/stack_datagen/BENCHMARK.md) | The scores above: definitions, how to run, checks and caveats. |
| [DATASET.md](tim_experiments/stack_datagen/DATASET.md) | 965,643 simulated pair trials and 3,736 towers of PartNet objects. |
| [MODEL.md](tim_experiments/stack_datagen/MODEL.md) | A flow model that proposes where to put one object on another. |
| [PLANNER.md](tim_experiments/stack_datagen/PLANNER.md) | A search-based stacker that builds towers and target shapes without training. |
| [GENERALIZE.md](tim_experiments/stack_datagen/GENERALIZE.md) | Scoring stacks of objects that were never simulated together. |
| [SCANS.md](tim_experiments/stack_datagen/SCANS.md) | Importing scanned objects. |
| [APP.md](tim_experiments/stack_datagen/APP.md), [ROS.md](tim_experiments/stack_datagen/ROS.md) | The web page, and the ROS 2 + Gazebo setup with the AR4 arm. |
| [SPEC.md](tim_experiments/stack_datagen/SPEC.md), [NOTES.md](tim_experiments/stack_datagen/NOTES.md) | File formats and conventions; the working log. |

[`tim_experiments/partnet_fm`](tim_experiments/partnet_fm) is a point-cloud flow model on PartNet chairs and tables.

## Other branches

| Branch | What is there |
|---|---|
| `kevin-experiments` | All of Kevin's earlier experiments, in folders numbered from oldest to newest. |
| `yoko-experiments` | Yoko's scene-graph notebook for stacked chairs. |
| `tidy-table`, `tidy-table-training` | The tidying stage, dropped from `main` because it could not improve generated tables. |

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install -r tim_experiments/stack_datagen/requirements.txt   # MuJoCo, trimesh, CoACD: steps 2 to 4
```

- Run notebooks from the top folder of this repo so their file paths work.
- Run `stackgen` modules from `tim_experiments/stack_datagen/`, as `python -m stackgen.<module>`.
- Train on Kaggle: the datasets are large. `stack_up` has a `kernel-metadata.json` for Kaggle.
- Some notebooks install extra packages themselves.
- Other weights (`*.pt`), datasets (`data/`) and almost all Kaggle downloads (`.kaggle-outputs/`) are not in git.
