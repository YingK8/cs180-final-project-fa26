# CS 180 — Final Project
[google drive](https://drive.google.com/drive/folders/1bNsRn3a6OSVzhzZIIkZG1gD99Xb135vb)

Three flow-matching experiments. Same conventions throughout: noise at `t = 0`, data at `t = 1`,
the network predicts the velocity `x_1 - x_0`, and training happens in box coordinates.

| Experiment | Notebook |
|---|---|
| Point-cloud FM (ShapeNet chairs, GNN UNet) | [`pointcloud_fm.ipynb`](kevin_experiments/pointcloud_fm/pointcloud_fm.ipynb) |
| Growing point clouds (512 → 2048 points while denoising) | [`growing_pointcloud_fm.ipynb`](kevin_experiments/pointcloud_fm/growing_pointcloud_fm.ipynb) |
| Table filling (TO-Scene, table-conditioned transformer) | [`table_fill_fm.ipynb`](kevin_experiments/table_fill/table_fill_fm.ipynb) |

## Layout

```text
kevin_experiments/
  pointcloud_fm/   pointcloud_fm.ipynb, growing_pointcloud_fm.ipynb
  table_fill/      table_fill_fm.ipynb, sample_outline.py,
                   kernel-metadata.json, kaggle.yml, results/
```

Run notebooks from the repository root so their relative `results/` paths resolve.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

- Point-cloud notebooks download the ShapeNet chair mirror (needs `torch_geometric`).
- Table filling downloads TO-Scene (~3 GB). On Kaggle: GPU T4 x2, Internet on, attach the previous
  version's output to resume.
- Headless table filling, after a checkpoint exists in `kevin_experiments/table_fill/results/`:

  ```bash
  .venv/bin/python kevin_experiments/table_fill/sample_outline.py [checkpoint.pt]
  ```

Each notebook resumes from a checkpoint in its `results/` directory when present, otherwise it
trains. Weights (`*.pt`), datasets (`data/`) and `.kaggle-outputs/` are gitignored.

![Filling hand-drawn table shapes](kevin_experiments/table_fill/results/shapes_grid.png)
