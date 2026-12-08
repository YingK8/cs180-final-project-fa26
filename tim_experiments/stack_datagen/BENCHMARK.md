# Benchmark: our table scenes and TabletopGen's, scored the same way

[TabletopGen](https://d-robotics-ai-lab.github.io/TabletopGen.project/) (arXiv 2512.01204) turns a text prompt
or one image into a tabletop scene of generated meshes. It reports three physics scores.
`stackgen/benchmark.py` computes the same three on our scenes and on the 18 scenes TabletopGen released,
with one simulator and one set of thresholds.

## Scores

Definitions are from the paper (Sec. 4.1 and supplement 6.3).

| Score | Meaning | Better |
|---|---|---|
| Col_O | Share of object pairs that collide at the start pose | lower |
| Col_S | Share of scenes with at least one colliding pair | lower |
| DSS | Share of objects that move less than 3 cm and turn less than 30 degrees in 5 s of simulation | higher |

The paper does not say how deep an overlap must be to count as a collision.
Here a pair collides when the two collision shapes overlap by more than 5 mm.
The second table below gives 1, 2 and 10 mm as well.
The table is not counted as an object.

## Results

24 scenes from Kevin's trained `stack_table_model` (run `t_weighted_strong`, best of 8 placements),
6 scenes from the earlier v5 model with nudging, and TabletopGen's 18 released scenes.

| Scenes scored here (MuJoCo) | Scenes | Objects / scene | Stacked / scene | Col_O % | Col_S % | DSS % | DSS % of stacked |
|---|---|---|---|---|---|---|---|
| Ours: stack_table_model, boxes as generated | 24 | 10.9 | 0.9 | 7.96 | 66.7 | 73.2 | 52.4 |
| Ours: stack_table_model, real scanned objects | 24 | 10.9 | 0.9 | 0.32 | 20.8 | 86.2 | 57.1 |
| Earlier: v5 + nudge, boxes as generated | 6 | 57.2 | 17.3 | 0.00 | 0.0 | 100.0 | 100.0 |
| Earlier: v5 + nudge, real scanned objects | 6 | 57.2 | 17.3 | 0.08 | 83.3 | 95.0 | 87.5 |
| TabletopGen: 18 released scenes | 18 | 7.2 | 0.5 | 0.00 | 0.0 | 94.6 | 55.6 |

| Reported in the TabletopGen paper (Isaac Sim) | Input | Scenes | Col_O % | Col_S % | DSS % |
|---|---|---|---|---|---|
| TabletopGen | image | 78 | 0.42 | 7.69 | 92.13 |
| TabletopGen | text | 30 | 0.20 | 6.67 | – |
| MesaTask | text | 30 | 4.95 | 63.33 | – |
| Holodeck-table | text | 30 | 0.00 | 0.00 | – |
| MIDI | image | 78 | 17.39 | 98.72 | 3.96 |

The full tables, with four more published baselines and the other overlap depths, are in
[results/benchmark/benchmark.md](results/benchmark/benchmark.md).

| Boxes as generated | Real objects in their place | TabletopGen scene 2 |
|---|---|---|
| ![boxes](results/benchmark/ours_boxes.png) | ![real](results/benchmark/ours_real.png) | ![tabletopgen](results/benchmark/tabletopgen_scene_2.png) |

The 5 s of simulation behind DSS, one scene each (written by `python -m stackgen.benchmark gif`):

![new model as boxes, the same scene through the bridge, and a TabletopGen scene](results/benchmark/compare.gif)

![a v5 scene as boxes and through the bridge](results/benchmark/v5.gif)

What the numbers say:

- **The new model's boxes collide far more than TabletopGen's objects.** 8% of box pairs overlap by more than
  5 mm and two thirds of the tables have at least one such pair. TabletopGen's 18 scenes have none.
- **Putting real objects in place of the boxes removes most collisions** (7.96% to 0.32%) and raises DSS
  from 73% to 86%. The bridge lowers each object onto its support and nudges it up to 1.5 cm off a neighbour,
  so part of this gain comes from that placement step, not from the layout.
- **The earlier v5 model with nudging scores better than the new model** on every score here,
  with five times the objects per table. It has hand-written placement search; the new model does not.
- **Nobody is good at stacked objects.** About 55% of stacked objects stay put for TabletopGen and for the
  new model. Only the v5 scenes do better (87.5%). TabletopGen's figure rests on 9 stacked objects.

## Seating and clearing: placing by real shape, no training

`stackgen/seat.py` changes where the bridge puts an object when the generated spot will not hold.
Nothing is trained.

- **Stack seating.** Each stacked object is tried at 42 spots and 2 yaws on its support's real top surface.
  Each try is scored with the contact score of `contact.py` (how far the object could tilt before tipping).
  The object goes to the nearest spot with at least 15 degrees of margin where no neighbour stops it.
- **Table clearing.** A table object that the bridge left resting on a neighbour (the generated boxes overlapped)
  moves to the nearest spot on the table where it reaches the table first.

Tested on 320 new-model scenes (the 8 tables, seeds 0 to 39), same scenes and same real objects in every row:

| 320 scenes, real scanned objects | Col_O % | Col_S % | DSS % | DSS % of stacked |
|---|---|---|---|---|
| Bridge alone | 0.24 | 11.9 | 87.8 | 66.0 (159 of 241) |
| + stack seating | 0.24 | 11.9 | 88.8 | 77.6 (187 of 241) |
| + stack seating + table clearing | 0.24 | 11.9 | 95.3 | 86.3 (208 of 241) |

- **Why table clearing matters most.** With the bridge alone, 197 of the 269 table objects that fell were
  resting on a neighbour.
- **It changes the layout.** Clearing moved 184 objects, by 14 cm at the median and 47 cm or more for a tenth
  of them. 75 blocked objects found no clear spot and stayed where they were.
- **Collisions do not change.** Objects that start slightly overlapping a neighbour sideways are not moved.
- **What still fails** (134 of 2,879 objects): 58 table objects with no clear spot, 43 table objects that were
  never blocked, 33 stacked objects (12 of them because their support moved).
- **Time.** About 1 s per table on one core (worst case seen: 6 s), after 1 s for the layout and 0.3 s for the bridge.

```bash
$PY -m stackgen.benchmark generate --seeds $(seq 0 39) --prefix base --out ../../data/stackgen/benchmark/scenes_eval320
$PY -m stackgen.benchmark ours --scenes '../../data/stackgen/benchmark/scenes_eval320/base_*.json' --name big_base --no-pictures
$PY -m stackgen.benchmark ours --scenes '../../data/stackgen/benchmark/scenes_eval320/base_*.json' --name big_seat_table --seat --no-pictures
```

### Fine-tuning the layout model on physics-checked scenes did not help

`stackgen/selftrain.py` generates 4,000 scenes, passes them through the bridge and the 5 s settle, and fine-tunes
the model's support and placement parts on the objects that stayed put (2,000 steps).
A second version repairs failed scenes first. On the same 320-scene test, through the bridge alone:

| Weights | DSS % | DSS % of stacked | Stacked objects |
|---|---|---|---|
| Original | 87.8 | 66.0 | 241 |
| Trained on objects that stayed put | 88.6 | 72.1 | 172 |
| Trained on repaired scenes | 87.0 | 69.4 | 180 |

The differences are within noise (about 0.7 points on DSS, 3.5 on stacked). The models mainly learned to stack less.

## Checks on the scorer

- **Against Kevin's own physics check.** On the 24 new-model box scenes, his `simulate_scene` (2 s, 2 cm)
  says 75.9% of objects stay put, averaged over tables. This scorer gives 77.0% averaged the same way.
- **Against the paper.** TabletopGen reports DSS 92.13% on 78 scenes. This scorer gives 94.6% on their 18.
- `python tests/test_benchmark.py` covers the scores on hand-made box scenes (7 tests, a few seconds).

## Caveats

- **The new-model scenes are generated here, on different tables from the model report.** `generate` runs the
  training notebook's code and weights on the 8 held-out TO-Scene outlines of `v5_scales.pt`, with the MesaTask
  token, table type `unknown` and the v5 size bank. The report used 100 held-out MesaTask tables.
  On our tables the report's own scores come out lower: pair overlap 5.8% against 3.2%, stayed put 75.9%
  against 84.9%. The table type alone moves stayed put between 61% and 90%.
- **TabletopGen's 18 scenes are the ones they chose to publish**, not their 78-scene test set.
- **Different simulators.** Their numbers come from Isaac Sim, ours from MuJoCo. Both simulate convex pieces.
- **Col_S grows with the number of objects.** A v5 table has about 1,600 object pairs, a TabletopGen scene
  about 20. One colliding pair is enough to count the scene.
- **The inputs differ.** TabletopGen starts from text or an image and generates its meshes with paid models.
  We start from a table outline, generate boxes, and fetch scanned objects that fit them.
- **Only the physics scores are computed.** Their image scores (LPIPS, DINOv2, CLIP), the GPT ratings and the
  support score SS are not.
- **Our table is lifted to 0.70 m.** The bridge's table is a 2.5 cm slab on the floor, so an object pushed
  off its edge would drop 2.5 cm and still count as settled.

## How to run

From `tim_experiments/stack_datagen/`:

```bash
PY="../../.venv/bin/python -W ignore"

# 1. scenes from Kevin's trained model (GPU or CPU, about 1 s per scene): 8 tables x 3 seeds
$PY -m stackgen.benchmark generate --seeds 0 1 2

# 2. score them as boxes and as real objects (needs the scans pool, see BRIDGE.md)
$PY -m stackgen.benchmark ours
$PY -m stackgen.benchmark ours --scenes '../../data/stackgen/kevin/scenes/kevin_t*_n60_nudge1.json' --name v5

# 3. TabletopGen's released scenes (4.5 GB, Apache-2.0), then import and score (about 5 minutes)
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('xinjue1/TabletopGen-Assets', repo_type='dataset', allow_patterns=['scene_gallery/*'], local_dir='../../data/stackgen/tabletopgen')"
$PY -m stackgen.benchmark tabletopgen

# 4. the tables and the GIFs
$PY -m stackgen.benchmark table
$PY -m stackgen.benchmark gif
```

Per-scene numbers and start and settled pictures go to `data/stackgen/benchmark/` (not in git).
The per-scene numbers behind the tables above are copied to [results/benchmark/per_scene](results/benchmark/per_scene).
`generate` options: `--source` (dataset token), `--type` (table type), `--draws` (1 = the model alone).

## How TabletopGen's scenes are imported

Each GLB holds one mesh per object, the table included, in metres with y up.
Every mesh goes through `scans.build_scan` (weld, convex pieces, mass), the same importer as our scanned objects,
and keeps its pose from the file. The table is fixed; everything else is free.
An object counts as stacked if, 0.15 s after release, another object carries it and the table does not.
