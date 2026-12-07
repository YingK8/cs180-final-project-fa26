# Bridge: Kevin's box scenes with real shapes

Kevin's table model (branch `origin/kevin-stacking`) fills a table with boxes
`[x, y, z, sx, sy, sz, class, yaw]` (z = box centre) and stacks boxes on flat-topped boxes.
His own check drops the boxes in MuJoCo and asks whether they stay put.

`stackgen/bridge.py` asks the next question. Put a real object in place of every box.
Does the scene still stand?

For every generated box it finds the nearest real object (scan, PartNet or synthetic),
puts it at the generated x, y and yaw, and lowers it onto its support using the real object's height.
Then it settles the scene in MuJoCo and checks what moved.
It runs the same code with the boxes themselves as a control.
Objects that fall can be repaired by small local moves.

Short answer: with scanned objects, 95% of objects stay put and 89% of stacked objects stay put
(boxes: 100% and 100%). After repair: 99% and 96%.
The scenes look like cluttered kitchen or desk tables.
But the real scenes are fragile: tilting the table by about 1 degree moves something in every scene
(boxes take about 10 degrees).

## How to run

From `tim_experiments/stack_datagen/`:

```bash
PY="../../.venv/bin/python -W ignore"
export MUJOCO_GL=egl

# 1. copy Kevin's notebook, weights and size bank from his branch (git show, nothing is checked out)
$PY -m stackgen.bridge extract

# 2. run his generator on CPU: 3 held-out tables x 2 seeds, 60 objects each, 6 processes
$PY -m stackgen.bridge generate --tables 3 --seeds 0 1 --objects 60

# 3. shape index of a pool (cached; built on first use anyway)
$PY -m stackgen.bridge index --pool scans          # scans | partnet | synth | all

# 4. one scene, or many (a glob), with real shapes
$PY -m stackgen.bridge transfer --scene ../../data/stackgen/kevin/scenes/kevin_t5_s0_n60_nudge1.json \
    --pool scans --name demo
$PY -m stackgen.bridge transfer --scene '../../data/stackgen/kevin/scenes/kevin_t*_n60_nudge1.json' \
    --pool partnet --name partnet --workers 6

# 5. table of numbers
$PY -m stackgen.bridge eval --scenes '../../data/stackgen/bridge/scans_*' --out eval_scans.md

# tests (no Kevin weights needed, about 4 s)
$PY tests/test_bridge.py
```

Useful `transfer` flags: `--scale-mode inside` (real object fits inside its box),
`--scale-min / --scale-max` (default 0.5 and 2.0), `--variety` (default 0.1), `--seed`,
`--no-repair`, `--no-tilt`, `--no-render`.

`transfer` writes `data/stackgen/bridge/<NAME>/`:

| file | what |
|---|---|
| `scene.json` | the generated scene as read |
| `result.json` | all numbers, per object: class, matched asset, scale, distance, nudge, start and final pose, verdicts |
| `boxes.png` | the box control (blue level 0, orange level 1, green level 2) |
| `real.png` | real objects as placed |
| `repaired.png` | after repair |
| `side_by_side.png` | boxes / real as placed / real settled / repaired, with the numbers |
| `turntable.gif` | the settled real scene, turning |

With several scenes, `--name X` is a prefix: `X_<scene stem>/`.

## Kevin's generator

`extract` reads his files with `git show origin/kevin-stacking:...` into `data/stackgen/kevin/`:
`stack_up.ipynb`, `table_model.pt`, `v5_scales.pt`, `run.json`, metrics and scene rows.
It writes `kevin_gen.py` from the notebook's code cells (paths patched, nothing else changed)
plus a small `main` that calls his `build_scene` and his `simulate_scene` and saves JSON.
His branch is not checked out and his files are not edited.

What we ran: arm `nudge1` (flow model with nudging, his best arm), held-out tables 5, 7 and 0,
seeds 0 and 1, target 60 objects. One process per scene, one thread each, CPU only.
Each scene took 333 to 408 s. The six scenes have 60, 60, 56, 47, 60 and 60 objects;
104 of 343 objects are stacked (up to level 2). His box simulation says 100% stayed put in all six.

Scene JSON keys: `boxes`, `classes`, `supports` (index of the box below, -1 = table), `levels`,
`table_outline`, `class_names`, `flat_classes`, `kevin_stayed_put`, `attempts`, `seconds`.

`stack_table_model.ipynb` (his newer model, trained since) is run and scored by `stackgen/benchmark.py`: see [BENCHMARK.md](BENCHMARK.md).

## Shape index

For each asset of the pool and each of its stable rest poses (up to 6; poses under 2% probability
are dropped unless upright) the index keeps:

- bbox sizes in a fixed frame: the rest pose, turned so the footprint's minimum-area rectangle is axis-aligned;
- the flat top: the largest reachable flat patch near the top (from `geometry.geom_cache`), its area,
  the radius of the largest disc it holds, its height and its slope (a deep cavity, like a bowl's inside, is not a top);
- mass, category, a plain word (`mug`, `book`, `box`, `toy`, ...), the pose's probability and tipping margin;
- 1024 surface points in that frame, scaled into the unit box (for `match_points`).

It is cached per pool in `data/stackgen/bridge/_index/<pool>.pkl.gz` and refreshed per asset when its npz changes.

| pool | assets | rest poses | with a flat top |
|---|---|---|---|
| scans (all scans except `scan_u_*` uploads) | 75 | 365 | 257 |
| partnet (40 random assets of each of 17 tabletop categories) | 680 | 3227 | 2607 |
| all (scans + partnet + synth) | 759 | 3609 | 2881 |

## Matching

`match(box_size_xyz, class_name, needs_flat_top, pool, scale_range)` ranks rest poses by a distance:

1. Size. Log of each box side over the object's side. The best uniform scale removes the mean
   (`inside` mode: the smallest, so the object fits in the box), clipped to 0.5 to 2.0.
   The rest is the RMS of what is left. Both 90-degree yaws are tried.
2. Flat top, if the box carries something. The top must have the area of the largest thing on it
   and hold a disc of radius 0.25 times the square root of that area (a bowl rim fails this).
   Tops sloping more than 3 degrees on average are penalised (a keyboard's keys slope 6 to 8 degrees).
   No top at all: penalty 1.
3. Small penalties for rest poses with under 5 degrees of tipping margin and for lying poses of
   objects that should stand (a mug on its side).
4. Class bonus 0.15 when the class name maps to the object's word (about a 16% size mismatch).

It returns `(asset_id, rest_pose, yaw_offset, scale, distance)` candidates.
In a scene, the chosen candidate is the best one, except that each earlier use of an asset adds 0.1
(variety) among candidates within 0.3 of the best. A random 0 or 180 degree flip is added,
because a box looks the same both ways but a mug does not.

The slope penalty matters. Without it the Razer keyboard was often chosen as a support for books;
things slid off its keys. With it, stacked objects that stay put went from 82% to 89% (scans, 6 scenes,
same seed). Stacked objects on their intended support barely changed (91% without, 89% with).

`match_points(points, pool)` matches a point cloud by Chamfer distance instead
(same frame, unit box, 4 yaws, top 64 by aspect ratio, plus 0.5 times the size mismatch).
Test: new surface samples of 4 PartNet chairs, with noise, a random yaw, 1.3 times the size and a random
offset, against a pool of 10 chairs and 6 other objects. All 4 come back as their own chair, first,
with scale 1.33 to 1.41 (distance 0.04 to 0.06; the next chair is at 0.10 or more).

### Class-name map

Kevin has 197 class names. 158 map to object words; the rest are matched on size only.

| his classes | object words |
|---|---|
| book, notebook, notepad, magazine, binder, folder, paper, card, calendar, ... | book, box |
| box, tissue_box, case, container, calculator, phone, remote_control, charger, ... | box, book |
| plate, porcelain_plate, dish, dishes | plate, tray |
| tray, cutting_board, chessboard | tray, plate, book |
| place_mat, mouse_pad, coaster, towel, fabric, paper_towel, ... | towel, plate |
| bowl | bowl |
| basket, wicker_basket | basket, bowl |
| pan, frying_pan, saucepan, pot | pan, bowl |
| mug, cup, teacup, glass, wineglass, pen_holder, candle_holder, ... | mug, can |
| bottle, soap_dispenser, pepper_mill, jar, canister, tube, lipstick | bottle, can |
| can, soup, cylinder, candle | can, mug, bottle |
| vase | vase, bottle, flowerpot |
| pitcher, jug, kettle, teapot, ... | pitcher, teapot |
| plant, plant_pot, flowerpot, flower, bouquet, pottery | flowerpot, vase |
| apple, banana, fruit, vegetable, bread, cake, cookie, egg, food, sushi, ... | fruit, vegetable, food |
| keyboard, computer_keyboard | keyboard |
| laptop, laptop_computer | laptop, keyboard |
| monitor, display, screen, tv | monitor |
| lamp, table_lamp | lamp |
| microwave, toaster, printer, coffee_maker, blender, radio, speaker, ... | appliance, box |
| mouse | mouse |
| toy, doll, figurine, decoration, globe, ball, ... | toy |
| hat, cap | hat |
| scissors | scissors |
| knife, fork, spoon, chopsticks, utensil, spatula | knife, scissors |
| clock, alarm, alarm_clock | clock |
| camera / earphone / bag | camera / earphone / bag |
| block, eraser, rounded_soap_bar | block, box |

Not mapped (size only): pen, pencil, marker, ruler, stapler, eyeglasses, sunglasses, frame, mirror,
brush, comb, toothbrush, usb, clip, tape_dispenser, scale, shelf, sink, and a few vague ones (object, office, kitchen).
Words of the scans are an explicit table (`SCAN_WORDS`, e.g. `eat_to_live` is a book, `razer_blackwidow`
a keyboard, `travel_mate` a laptop); PartNet words come from the category (`Display` is a monitor,
`TrashCan` a basket, `StorageFurniture` a box).

## Transfer

- The table is a fixed slab, 2.5 cm thick, the size of the outline's bounding box.
- Objects are placed bottom-up: level 0, then level 1, then level 2.
- Each object keeps the generated x, y and yaw. It is lowered onto a height map of its own support
  (the table, or the real object below it). So the real height of the lower object sets where the upper one sits.
- If a neighbour (not its support) would stop it first, it is nudged sideways by up to 1.5 cm.
  If it still overlaps by about 5 mm or less, it is placed overlapping, as his generator allows ("squeezed").
  Otherwise it rests on the neighbour ("perched", counted as a conflict).
- Objects sunk into their own support (height-map rounding) are lifted, with what they carry.
- Scenes with many mesh objects need more MuJoCo arena memory. The module wraps `sim.Scene._make_spec`
  at import time (as `planner.py` does) and sizes the arena at 160 KB per collision piece,
  at least 64 MB. 64 MB was too small for a 60-object PartNet scene: contacts were dropped and objects fell
  through the table. The verdict now reports such overflows; there were none in the final runs.

Per pool over the 6 scenes (343 objects): 50 to 70 objects nudged, 13 or 14 squeezed, 1 to 4 perched.
For the 104 stacked objects, the real support's top is close to where the box top was:
median 3 to 7 mm off, 90% within 1.2 to 2.4 cm.

## Physics verdict

Settle for 2 to 4 s (until everything is still, or 4 s). Then, per object:

- stayed put: moved less than 2 cm (his rule);
- on intended support: its generated support (or the table) carries some of its weight after settling;
- ok: both.

Per scene:

- stayed put, stacked stayed put, on intended support: shares of objects;
- min tilt: tilt gravity toward 8 directions and find, by bisection, the angle at which anything
  moves (more than 2% of its size, 2 to 10 mm, or still moving after 0.2 s). Brackets are 2.8 degrees wide,
  capped at 45. The scene's value is the smallest of the 8;
- stacks min tilt: the same with only the stacks (supports and what they carry) on the table.

The control is the same pipeline with the boxes themselves (density 500, like his simulation).

## Repair

Objects that are not ok are re-placed one at a time, lowest level first. Moves tried, small first:
pull toward the middle of the support's flat top, shift 1, 2 or 4 cm in 8 directions,
turn 15 to 90 degrees, or swap to one of the next two matched objects. Each move re-places the object
and what it carries and is checked in a small local simulation (neighbours free, failed objects fixed).
The first move that passes is kept. Then the whole scene is checked again.

Most rescues are shifts of 1 to 5 cm; a few are swaps (scans) or turns.
Repair takes 4 to 11 s per scene (median).

## Results

6 generated scenes (tables 5, 7, 0; seeds 0, 1; 343 objects, 104 stacked), each pool run on all six.
Shares are over objects. Tilts are medians over scenes of the per-scene min tilt.
Per-scene tables: `data/stackgen/bridge/eval_<pool>.md`.

| condition | stayed put | stacked stayed put | on intended support | min tilt (deg) | stacks min tilt (deg) |
|---|---|---|---|---|---|
| his box sim | 100% | 100% | - | - | - |
| boxes, our pipeline | 100% | 100% | 99% | 10.6 | 11.9 |
| **real: scans** | 95% | 89% | 97% | 0.7 | 0.8 |
| scans after repair | 99% | 96% | 99% | 0.7 | 0.8 |
| **real: PartNet** | 94% | 83% | 97% | 0.7 | 1.1 |
| PartNet after repair | 99% | 98% | 99% | 0.7 | 0.7 |
| **real: all (scans + PartNet + synth)** | 96% | 88% | 96% | 0.7 | 1.5 |
| all after repair | 99% | 99% | 99% | 0.7 | 0.8 |
| **real: scans, `inside` scaling** | 94% | 86% | 95% | 0.7 | 0.8 |
| inside after repair | 100% | 99% | 99% | 0.7 | 0.9 |

Repair rescued 14 of 19 failed objects (scans), 18 of 21 (PartNet, 2 others broke),
13 of 16 (all), 23 of 25 (inside). The worst scene is table 5 seed 1 (scans: 87% stayed put,
69% of stacked objects stayed put; 98% and 94% after repair).

The box control agrees with his simulation: 100% stayed put. "On intended support" is 99% for boxes
because two 1 cm pencils end up wedged between neighbours, held above the table by friction.
His generator lets boxes overlap by up to 5 mm, which causes this.

### About min tilt

Boxes survive about 10 degrees of tilt. Real scenes move at about 1 degree, in every scene and every pool.
The value is the weakest object, and with 60 objects one weak object is always there.
What moves first: toy figures (Hulk, triceratops, android figure), a pitcher, a potted meat can,
small things on top of other objects, and in PartNet tall bottles and vases standing in for cans.
Checks:

- With a 1 cm movement threshold instead of 2 to 10 mm, boxes still need 5 to 13 degrees
  and real scenes still move at 0.4 to 0.8 degrees.
- Penalising rest poses with under 10 degrees of tipping margin (three times harder) left min tilt at 0.2 to 1.4.
- At zero tilt nothing jitters (two scenes checked: all point speeds under 1 mm/s),
  so it is not just unsettled contacts.
- Alone on a flat table, the same objects mostly survive 5 to 30 degrees. But three of the rest poses
  used in the scenes are weak even alone: Hulk on its 2-percent pose (0.7 degrees), the android figure
  on its 2-percent pose (1.5) and one potted meat can pose (1.4). The analytic tipping margin from
  `geometry` does not flag them (14 and 50 degrees for the last two), so the margin penalty cannot fix this.
  A short single-object tilt test per rest pose, stored in the index, would.

The number is also noisy: a re-run of one scene did not reproduce its 0.4 degree direction
(contacts make the bisection non-monotonic). Treat min tilt for real shapes as "under 1.5 degrees".
"Stayed put" and "on intended support" are the solid numbers.

## What the pictures show

From `side_by_side.png` and `real.png` of scans, PartNet, all and inside scenes.

Scans: yes, they look like cluttered kitchen or desk tables. Mugs, soup cans, mustard and bleach bottles,
plates, a keyboard, board-game boxes, cereal and sugar boxes, a lantern, a teapot, a drill, fruit, cupcakes.
Stacks read well: board games carry figures and cans, plates carry small things.
They look less packed than the boxes, because a mug fills less of its box than a box does.

What goes wrong in the scans scenes:

- Odd stand-ins where the class is missing from the scans: scissors for a notebook or phone,
  a power drill for eyeglasses, a banana for a calculator, a laptop for a cake, bread for a pen,
  a jenga block for a pencil, a book for a plant.
- Big boxes get whatever is big: a Hulk toy scaled up to fill a large box sits in the middle of table 5 seed 1;
  a tall wood block stands in for a vase or a can.
- Scale: scans are mostly shrunk (median scale 0.66; 108 of 343 at the 0.5 limit), because his objects
  are small and the scans have few small things. Everything shrinks alike, so pictures still look plausible,
  but sizes are not true to life.
- Few distinct objects: 35 to 43 different scans per 60-object scene; bread, pudding box, dish towel,
  scissors and a board game appear 13 to 19 times over the six scenes.

PartNet: they read as cluttered tables too, but less natural. Flat colours, no textures. Many mugs,
bottles, bowls, scissors, knives and earphones; some laptops, storage boxes, bags, hats, lamps.
Sizes are inconsistent (pink scissors as big as a plate). Matching is closer in size
(median scale 0.73, only 2% of objects more than 1.5 times their box on some side; scans: 19%),
but the words match less often (40% of mapped classes get an object of their word; scans 60%, all 65%).

All: textured scans and flat PartNet objects side by side. Best size matches (median distance 0.01).

Inside (scans, each object scaled to fit inside its box): mostly the same objects, smaller
(median scale 0.53; 162 of 343 at the 0.5 limit), so the tables look a little emptier.
Slightly worse before repair (94% stayed put), best after repair (100%).

## Limits

- Real scenes are fragile to tilt (see above). Stayed put and on support are fine; tilt is not.
- Matching is by bbox size first; the class is a small bonus. Classes the pool lacks get any object of the right size.
- Round or irregular objects (fruit, figures, bottles on their sides) roll or rock;
  the box they replace did not.
- Repair moves objects by up to 5 cm or swaps them; the result is no longer exactly the generated scene.
  In PartNet it broke 2 objects that stood before. Local checks can pass while the full scene still fails.
- The table is a flat slab from the outline's bounding box, not the outline itself.
- Squeezed objects start overlapping a neighbour by a few mm, as in his scenes; MuJoCo pushes them apart.
- Kevin's generator takes about 6 minutes per 60-object scene on one CPU thread.
- `--pool synth` works but the synth set is 5 simple shapes (box, slab, bowl, stick, ball);
  it is used by the tests and inside `all`, not on its own for results.

## Files

- `stackgen/bridge.py`: the module (extract, generate, index, match, match_points, transfer, verdict, repair, eval, CLI).
- `tests/test_bridge.py`: 8 tests on hand-written scenes and 4 synth shapes (plus 16 PartNet assets for `match_points`).
- `data/stackgen/kevin/`: his files, `kevin_gen.py`, `gen_log.txt`, `scenes/kevin_t{5,7,0}_s{0,1}_n60_nudge1.json`.
- `data/stackgen/bridge/`: `_index/` (shape index cache), `_geom/` (geometry cache for assets whose shared cache is stale),
  `{scans,partnet,all,inside_scans}_kevin_t*_s*_n60_nudge1/`, `eval_*.md`, `run_log.txt`.

Good pictures to start with:

- `data/stackgen/bridge/scans_kevin_t0_s0_n60_nudge1/real.png`
- `data/stackgen/bridge/scans_kevin_t7_s0_n60_nudge1/side_by_side.png`
- `data/stackgen/bridge/scans_kevin_t5_s1_n60_nudge1/side_by_side.png` (worst scene, the big Hulk)
- `data/stackgen/bridge/partnet_kevin_t7_s1_n60_nudge1/real.png`
- `data/stackgen/bridge/all_kevin_t5_s0_n60_nudge1/side_by_side.png`
