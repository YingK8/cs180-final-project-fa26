# Procedural table scenes (pretrained models, no training)

`procedural_tables.py` fills a blank table outline with objects in three steps:

1. **Semantic tree:** a table type (desk, dining or coffee) expands into groups of objects, each with a size prior and a placement rule, such as `monitor(back)`, `keyboard(front)` or `plate + cup per seat`.
2. **Layout:** rejection sampling on any outline polygon keeps every object inside the table with no overlaps.
3. **Shapes:** [Point-E](https://github.com/openai/point-e) generates a point cloud per class from a text prompt, such as "a coffee mug" (2 per class, cached in `results/shapes/`). A [PointGPT-L](https://github.com/arthurdjn/pytorch-pointcloud) ModelNet40 classifier then checks that each placed object reads as its class (41 of 43 placed objects agree).

![demo](results/demo_grid.png)

Outputs in `results/`: `demo_grid.png`, `desk_build.gif` (objects added one at a time) and `trees.txt` (the sampled trees).

Run it from the repo root:

```bash
uv pip install torch-pointcloud torch-geometric "git+https://github.com/openai/point-e"
.venv/bin/python kevin_experiments/procedural/procedural_tables.py
```

The first run takes about 7 minutes per class on CPU while Point-E generates the shapes. After that a run takes seconds.
