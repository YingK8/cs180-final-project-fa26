# Stacking dataset: working notes

Goal: data for a model that stacks PartNet objects (how high, into what shape). For each attempt we
want: which object went on which, the resting relative pose, the contact points (and which PartNet
part they touch), and how stable the result is when tilted in every direction.

Contract and file formats: [SPEC.md](SPEC.md). Code: `stackgen/`. Data: `data/stackgen/` (gitignored).

## Status

_Updated as work lands. Times are PST, night of 2026-12-03._

| time | what |
|---|---|
| 02:28 | Tim asleep until ~07:00. Overnight authority, disk free to use. |
| 02:29 | Extraction of PartNet meshes started (`PartNet/data_v0/`, part `.obj`s + JSON only, ~150 GB). |
| 02:31 | Shared asset format + synthetic fixtures written (`stackgen/assets.py`). |
| 02:33 | Four work streams started in parallel: assets, physics core, deterministic geometry, literature scan. |
| 02:49 | Extraction finished: all 32,537 shapes. Physics core finished: 13 tests pass, tilt test within 0.9 deg of analytic answers, all 480 real assets tried simulate cleanly. 4,151 assets built so far. |
| 02:51 | Data generation started (pair trials + towers with bridging). |
| 02:52 | Planner work started (search-based stacker, no training: tallest tower, arch, stick bug, hiding spot). |
| 02:53 | Literature scan finished: [RESEARCH.md](RESEARCH.md). Text front end started (text -> silhouette + build request, local models on the 4090). |
| 03:09 | Geometry module finished: 12 tests pass; stable poses, support surfaces, axis lines, silhouettes cached for the first 10,799 assets (rest filling in). 20,546 of 32,537 assets built, 0 failures. |
| 03:15 | Text front end finished ([PROMPT.md](PROMPT.md)): sentence -> silhouette (SDXL-Turbo, 8 candidates, CLIP picks one) + build request (Qwen2.5-3B, validated against PartNet categories). 7 of 8 test silhouettes good. ~14 GB of models in `data/stackgen/models/`. |
| 03:16 | Model work started: flow-matching placement model + outcome predictor + physics-verified evaluation, training on the 4090. |
| 03:25 | **All 32,537 assets built, 0 failures** (21.7 min on 18 workers). Hollow categories rebuilt: a dropped box ends inside 98% of bowls, 88% of mugs. Geometry cache being refreshed for the ~18.8k assets that changed (done ~03:40). |
| 03:34 | Datagen validated on a pilot (4,431 pair rows, 98 towers); I checked the contact sheet of 16 "stacked" pairs: all genuinely stacked. Production queued to start when the geometry cache refresh ends: 18 workers on pairs, 5 on towers, until ~06:45. Fixed a cache-format bug in `geometry.py` (files written by the CLI could not be read by other processes). |
| 03:36 | **Production started.** Measured at 03:40: 76 pair trials/s (~274k/hour). Stacked rate so far: guided 60%, random 7%, nest 53%, perturb 60%. Towers: 0.3/s. |
| 03:42 | Report work started: independent re-simulation audit of stored trials, statistics, galleries, dataset card. |
| 04:24 | 220k pair trials, 972 towers. **Independent audit passed** (180k rows): 0 invariant violations; 400/400 re-simulated stacked pairs still stacked after 4 s; 800/800 replays reproduce the outcome exactly; tilt label reproduces within 1 deg in 390/400. Report: `data/stackgen/report/report.md`, dataset card: [DATASET.md](DATASET.md). Placement model training has started on the GPU. |
| 05:09 | **Planner finished** ([PLANNER.md](PLANNER.md)). Every build below passed a 5 s final settle and an 8-direction tilt test. Hiding spot: IoU 0.93, shaft and chamber open. Real-size tower: 6.99 m (three fridges, an upside-down tripod lamp, an upturned table, a chair), all directions >= 5.3 deg. Cat from a text prompt: IoU 0.81. Stick bug: IoU 0.57, not convincing. Follow-up pass on the stick bug started (parts retrieval: tent laptops as legs, a beam as body). |
| 05:32 | Stick bug follow-up done: `stick_bug_parts_v18` (three laptops standing as tents for legs, a lamp tube with a pointed end as body and head, a chair frame as the antenna). From the side it reads as a stick insect; in a 3/4 view it reads as laptops with a lamp across them. 536k pair trials, 2,362 towers. |
| 05:48 | **Placement model evaluated** ([MODEL.md](MODEL.md)). On 300 held-out pairs, dropped in MuJoCo with the generator's own labelling: learned proposals stack 51.8% (57.6% when asked for high stability) vs 43.6% for geometric proposals and 11.1% for random drops. Follow-up started: a longer run on all data (fm3) and autoregressive towers built by the model. |
| 06:36 | **Model-built towers evaluated.** Stacking 8 random unseen objects one at a time with physics checks: the model places 3.14 objects per episode vs 1.90 for geometric proposals on the same objects (96 episodes), with 17 vs 29 simulations per placement. A longer run on more data (`fm3`) is not better than `fm2`. 827,761 pair trials, 3,532 towers; production ends 06:45. |
| 06:48 | **Production finished (06:45) and the final report ran clean.** 965,643 pair trials (357,941 stacked), 3,736 towers with 23,798 accepted placements, tallest 4.43 m. Audit of the final data: 0 failures in the pair invariants, 400/400 stacked pairs still stacked when re-simulated, 800/800 replays give the same outcome. Nothing is running. See "Final totals" below. |

## Final totals (06:48)

From `python -m stackgen.report` on the finished data (`data/stackgen/report/report.md`, curated copy in
`results/stackgen_report/`).

| | |
|---|---|
| Pair trials | 965,643 (train 869,249 / val 48,114 / test 48,280), all 32,537 assets, 24 categories |
| Stacked pairs | 357,941 (543 distinct base/top category pairs with at least one stack) |
| Stacked rate by mode | guided 60.1%, perturb 59.2%, nest 52.0%, random 7.3% |
| Stacked rate, asset-uniform (reweighted) | guided 56.5%, nest 31.8%, random 5.2% |
| Min tilt of stacked pairs | median 8.2 deg; stable past 5 / 10 / 20 deg in every direction: 62.3% / 43.6% / 22.4% |
| Towers | 3,736 (1,454 reached the 12-object limit), 23,798 accepted placements, tallest 4.43 m, median 0.48 m |
| Tower acceptance by mode | guided 38.1%, bridge 16.0%, random 2.4% |
| Size on disk | pairs 1.6 GB, towers 103 MB |

Audit of the final data:

- Pair invariants: 0 failures over all 965,643 rows.
- 400 stacked pairs rebuilt from stored poses: 400 satisfy the definition, 400 hold for 4 s more, 399
  reproduce the stored tilt (one perturb row: 20.5 deg stored, 7.0 deg re-run).
- 800 replays from stored start poses: 800 same outcome, final poses bit-identical.
- Towers: 36 of 27,534 accepted states have a stacked object with a floor support edge (40 with any
  floor contact); 65 of 66 re-simulated states pass.
- Blow-ups are 748 rows (0.08%). Of the 154 "through floor" ones, 65 of 150 re-run do not blow up with
  a 64 MB MuJoCo arena (38 would have been stacked): this is the `gen_pairs.py` memory limit listed
  under code debt, and it mislabels roughly 70 rows in the whole set. Rows that did not blow up are
  unaffected (0 of 820 checked change with the larger arena).
- Still true: 3.7% of stacked tops sit under 5 mm above the floor and 13.1% of stacked pairs have a
  min tilt under 1 deg. Both are filters to choose, not errors (see decisions).

## Scan-to-meme direction (started 2026-12-03 morning)

Tim's goal for the fun part: an interactive thing where people scan their own items and the system
stacks them into a meme shape. Decided by Tim: **copies of each scanned item are allowed, and the
output is virtual** (rendered, not a guide for stacking the real objects). PartNet data and the
placement model stay as the training side; scanned items are the building blocks.

| piece | state |
|---|---|
| Scan importer (`stackgen/scans.py`) | Works. `python -m stackgen.scans add name=path.glb ...` turns a mesh into a physics-ready object `scan_<name>` in `data/stackgen/scans/` (about 0.3 s each). Tested on 16 public scans of real household items (YCB set) as stand-ins; all settle on the floor in simulation. |
| Planner on scanned items | `--strategy masonry` with a cap on copies per item, a size limit, target sized to the pool and a selectable stability bar (`PLANNER.md`, round-2 table). Best verified hiding spot from the 74-scan pool: 69 objects, 14 different items, 73.8% outline match in 183 s at real size (`scan_r2_all_f5_rest`); 71.2% on the final code; 56% in 30 s. Visitor-sized pool (8 items, 60 s): 52.5%, 33 objects, every item used. All of these need `--accept rest` (stands at rest, about 0.7 deg of tilt margin); with a tilt bar they stall at 34-49%. Goal of 75% with 40+ objects not reached. "How tall" on scans still stops at 1-2 objects. |
| Textured rendering | Done. Scanned items render with their own textures or colours (`SCANS.md`); copies share one mesh and texture, 150 copies render in 15 ms a frame. Physics is bit-identical with visuals on or off. All 75 downloaded scans import (`python -m stackgen.scans add --manifest ...`). The table or base under a phone scan is detected and cut away on import (`--base auto`, the default; `keep` and `remove` override); it fired on exactly the 3 scans that had one and left the other 72 unchanged. USDZ files are not readable (export GLB or OBJ). |
| 3D reference shapes | Built (`PLANNER.md`, "3D targets"): a target can be a 3D volume (`stick_bug_3d`, `lying_figure`, `mesh:<file>`), the search fills the volume, and builds are scored from 8 directions plus the top; new outputs `top.png`, `turntable.gif`, `views.png`. Results at real size, 22-scan pool, all verified: lying figure 86% averaged over 9 directions (54% in 3D, 62 objects, 180 s) and it reads as a figure from above only loosely; stick bug 57% (35% in 3D, 18 objects) and does not read as a stick bug; from the reference model 52%. Cause: a raised body needs supports finished to the same height under both ends, which one-at-a-time greedy placement does not coordinate; antennae and other overhangs cannot be stacked at all. |
| Interactive front end | Built (`stackgen/app.py`, `APP.md`). Run `MUJOCO_GL=egl ../../.venv/bin/python -W ignore -m stackgen.app` and open http://127.0.0.1:8180. Upload GLB / OBJ+textures / ZIP, or pick sample scans; choose a preset shape, upload a silhouette, or type a prompt; watch a live textured view while it builds; cancel; gallery of past builds. One build at a time. `--host 0.0.0.0` lets phones on the same network upload (no login: anyone on that network can upload and start builds). Defaults set from the round-2 sweep (stands-at-rest acceptance, target 5x the median item); its 5 tests pass. Not tried on a real phone. |

Direction from Tim (13:40): larger search, perturbations of objects to see how they stack, multi-object
compositions. Plan: (1) a composition library per pool (`stackgen/compose.py`, in progress): wide pairwise
search, each placement re-run with jittered poses and nudges, robust ones grown into columns, bridges, rows
and nests; (2) once that and the 3D-target work land, the planner places those units and searches wider
(beam, restarts, more candidates). Also from Tim (13:20): 3D reference shapes so a build matches from every
direction, the stick bug in 3D, and the hiding-spot meme means the lying figure, not the hole (in progress).

Test scans downloaded to `data/stackgen/scan_src/` (875 MB, gitignored; list in `manifest.json`):

| set | what | count | licence |
|---|---|---|---|
| `ycb/` | YCB benchmark objects (cracker box, mug, drill, ...) | 16 | YCB terms; research use |
| `gso/` | Google Scanned Objects: shoes, mugs, board games, keyboards, toys | 42 | CC-BY 4.0 |
| `objaverse/` | Phone and photogrammetry scans uploaded by Sketchfab users (sneakers, mug, bread, hat, toy) | 17 | CC-BY / CC-BY-SA; authors and links in `objaverse/sources.json` |

The phone set is the realistic test: arbitrary units (a size must be given), up to 370k faces, several
textures per object, loose fragments. If any of these appear in a report or demo, credit the authors.

### Two requests from Tim (2026-12-03, 14:30) — in progress

1. **Fold in Kevin's stacking work.** His `kevin-stacking` branch has a table model (v5) that fills a table
   and then stacks on flat-topped objects. It outputs boxes (class, size, position, yaw), not shapes, and
   checks physics with boxes. Plan (`stackgen/bridge.py`, `BRIDGE.md`): for each generated box find the
   nearest real object (scans first; box sides after best uniform scale, flat-top need, class word;
   Chamfer distance when a point cloud is given), put it at the generated pose, and run our settle and
   tilt tests. Same scene as boxes is the control.
2. **Generalise to objects that are not in the data.** Pair data costs grow with the square of the object
   count and every new scan starts from zero. Plan (`stackgen/contact.py`, `GENERALIZE.md`): describe each
   object's top surface and bottom footprint once, score any pair from those (analytic tilt margin, then a
   small learned model on local height-map patches), and measure on held-out categories and on scans,
   against fm2, guided, random and a nearest-neighbour transfer.

### Page: 3D shapes (14:35)

- Presets now start with Lying figure (default), Stick bug (3D) and Stick bug (3D model, CC-BY credit shown).
  Results show 3D match, the 9-direction mean, front and top views, `top.png`, `turntable.gif`, `views.png`.
- Evidence build `scan_app_20261203_142916`: lying figure, 10 items, 60 s, 51 objects, verified, 3D match 56%,
  9-direction mean 84%, min tilt 0.6 deg. Screens in `data/stackgen/app/evidence/3d_lying_figure/`.
- Page tests: 6 tests. In my own runs `test_stdout_fallback` failed 1 time in 4: a 15 s tower build of 3 items
  fell over at the final check at every rollback depth (28 down to 24 objects), so the build ended with no
  picture. This is a planner problem, not a page problem: rollback must go deeper until something stands.

### Kevin's request: train the table-tidying model (14:40) — in progress

Code on his branch `tidy-table`, folder `kevin_experiments/cleaning/`. Checked out separately at
`/run/media/tim/New/Cs180-final/cs180-tidy-table` (git worktree, nothing of ours touched). Pipeline:
`clean_data.py` (6,000 clean layouts), `v5_scenes.py 0..3`, then `pilot.py` (fine-tune a copy of v5; his pilot
was 1,000 steps per method). Plan: repeat his 1,000-step pilot to check we get his numbers, then longer runs.

14:45: Tim asked to stop the local run and use a Vast.ai machine instead (this machine is overloaded and the GPU
is shared), and to push after the training is done. Local run stopped. Ready to send: a 40 MB bundle and a run
script in `cs180-tidy-table/logs_tim/remote/` (v5 scenes, then `pilot.py` at 1,000 steps for every method and
5,000 / 20,000 steps for six of them, weights kept per run). **Blocked:** I could not get at the Vast.ai key
(permission denied when looking for it), so no instance is running and nothing has been spent.

14:50: Tim supplied a new key. Rented one RTX 3090 on Vast.ai (Maryland, $0.167/h, instance 63966534, label
`tidy-train`). Training started there at 14:55 local: v5 scenes took 2 min 40 s, then `pilot.py` at 1,000 steps
(all nine methods), 5,000 and 20,000 steps (six methods). Results land in `/root/tidy/kevin_experiments/cleaning/
results/` on the machine; copy back, then destroy the instance. Push waits for this (Tim: "push after training is
done").

### Bridge to Kevin's table model: results (15:15)

`stackgen/bridge.py`, [BRIDGE.md](BRIDGE.md), tests 8/8. Six scenes from his v5 generator (47-60 objects each,
343 objects, 104 stacked), every box replaced by the nearest real object.

| condition | stayed put | stacked stayed put | on intended support | min tilt |
|---|---|---|---|---|
| boxes, our physics | 100% | 100% | 99% | 10.6 deg |
| scans | 95% | 89% | 97% | 0.7 deg |
| scans after repair | 99% | 96% | 99% | 0.7 deg |
| PartNet | 94% | 83% | 97% | 0.7 deg |
| PartNet after repair | 99% | 98% | 99% | 0.7 deg |

- Reading: his layouts mostly survive real shapes (95% vs 100% with boxes); a small local repair fixes most of
  the rest. Tilt does not survive: every real scene has one weak object that moves at about 1 deg.
- Scans scenes look like cluttered kitchen or desk tables. Odd stand-ins happen (39 of his 197 classes have no
  word mapping; matching is size first), and scans are mostly shrunk (median scale 0.66).
- Open points raised: arena memory should scale with the number of collision pieces (64 MB dropped contacts
  silently on a 60-object PartNet scene); some rest poses fail at about 1 deg alone on the table although the
  analytic margin says 14-50 deg; `tilt_test` may not restore solver state between trials. Not fixed yet.

### Generalising to unseen objects: results (15:25)

`stackgen/contact.py` (+ `contact_eval.py`, `contact_train.py`), [GENERALIZE.md](GENERALIZE.md), tests 5/5.
Each object is described once from its own surfaces (0.2 s, no pair data, no training); any pair is then scored
analytically. Share of single proposals that stand in simulation (K = 8, 150 pairs per group, 1,200 proposals):

| group | contact (new) | fm2, asked for stability | fm2 | nearest-neighbour transfer | guided | random |
|---|---|---|---|---|---|---|
| PartNet held-out | 69.1% | 56.3% | 50.6% | 42.9% | 41.2% | 11.0% |
| scan on scan | 64.2% | 53.2% | 45.8% | 39.1% | 29.4% | 7.4% |
| scan on PartNet | 73.8% | 66.8% | 57.8% | 52.2% | 54.8% | 15.8% |
| PartNet on scan | 54.0% | 43.6% | 42.0% | 32.8% | 30.7% | 5.8% |

- contact beats fm2 by 7 to 13 points in every group (paired 95% intervals exclude zero) with no training on
  the objects. As a yes/no predictor of "stands" it has AUROC 0.90 on held-out PartNet and 0.89-0.91 on scans.
- A small learned model on local height-map patches lifts AUROC to 0.93-0.95 on unseen categories and scans,
  but adds only 0-4 points as a proposer. Nearest-neighbour transfer loses to everything except random.
- Weak spots: tilt angle before the drop is poorly predicted (r 0.3-0.5); curved bottoms cause about half the
  false "stands"; nests 0.78 AUROC. The gain is precision per proposal, not coverage (any-of-8 equals fm2).
- Cost: score 1,000 placements in 1.6 s, against 35 s to simulate them.
- Not done: wiring `contact.propose` into the planner and the composition library; towers and bridges untested.

15:50: Kevin's training finished (54 min on the machine, about $0.17). Results and weights copied back and
checked by checksum (29/29 files) to `cs180-tidy-table/logs_tim/vast_run_2026-12-03/`; instance destroyed, none
left on the account. Result files and a summary are on branch `tidy-table-training` (one commit on top of his
`tidy-table`): `kevin_experiments/cleaning/results/TRAINING_RUN.md`. Short version: the 1,000-step run matches
his pilot; more steps keep improving angle, off-surface and compactness (all weights at 20,000 steps: angle
0.15 deg, compact 0.58 vs goal 0.587) but collisions rise (0.19 -> 0.23; v5 unchanged 0.13) and forgetting grows
unless the "remember v5" loss is used (class change 0.05 vs 1.65).

### Robot arm direction: ROS 2 + Gazebo + AR4 (Tim, 14:55; results 16:15)

Tim wants this to happen with a robot arm later: "it generates, then generates a way to place it", on an AR4
simulator. Now in place, all in Docker (`ros/`, [ROS.md](ROS.md)); nothing installed on the host.

- Image `stackgen-ros:jazzy` (6.67 GB): ROS 2 Jazzy, Gazebo Harmonic, ros_gz, ros2_control, MoveIt 2, and the
  Annin Robotics AR4 from `ycheng517/ar4_ros_driver` at a pinned commit. GPU rendering, private network,
  `ROS_DOMAIN_ID=87`. Run from this folder: `ros/run.sh build | up | shell | gui | test | down`.
- `stackgen/export_sdf.py`: an asset becomes a Gazebo model, a `build.json` becomes a world.
- `stackgen/place_plan.py`: a build becomes a placing sequence (supports first; pick pose, place pose, straight
  down approach; MuJoCo check that the partial structure stands after each step). Steps that pass: 33/33,
  20/20, 10/10 on three builds.

| check | result |
|---|---|
| clock through the bridge | pass |
| 5 scans at rest on a table vs MuJoCo | pass, 0.2-6.0 mm apart |
| 33-object wall held for 5 s | **fail**: 13/33 within 2 cm in Gazebo (MuJoCo 33/33) |
| camera frame, textured scans | pass |
| AR4: controllers, joint states, trajectory, gripper | pass |
| MoveIt plan and execute to a pose above the table | pass, 2.3 mm from the goal |
| AR4 moves above a pick pose and a place pose from a place plan | pass (motion only, nothing grasped) |

- Gazebo cannot judge our builds: the same wall MuJoCo holds slides apart there. MuJoCo stays the judge.
- AR4 against our builds: gripper opens 28.8 mm and the narrowest object in any scan build is 35 mm (median
  88 mm), so nothing fits without a wider gripper or suction; reach 629 mm, so 1-1.7 m walls cannot be built
  from one position; payload about 1.9 kg. Four small builds fit its workspace.
- Host-side tests `tests/test_export_sdf.py` pass (5/5, my run). The container checks are as reported by the
  job that built them; I did not re-run them.

### Composition library: results (16:40)

`stackgen/compose.py`, [COMPOSE.md](COMPOSE.md), tests 8/8 (my run). For a pool of objects it searches pairs,
columns, bridges, rows and nests, and keeps the ones that survive perturbation: 12 trials of jitter, kicks and
a 4 deg gravity tilt, robust = at least 75% survive. Libraries are under `data/stackgen/compose/`.

| pool | time | ordered pairs screened | robust pairs / columns / bridges / rows / nests |
|---|---|---|---|
| 8 page items | 600 s | 64/64 | 3190 / 2303 / 971 / 68 / 0 |
| 74 scans | 2400 s | 5476/5476 | 7117 / 701 / 1881 / 816 / 488 |
| 60 PartNet objects | 1800 s | 3600/3600 | 3201 / 584 / 1833 / 421 / 86 |

- The trained placer finds standing placements on scans about twice as often as the geometric proposals
  (74 scans: 48% per sample vs 21-23% guided/aligned, 14% random), the same factor as on PartNet.
- Perturbation testing removes a lot: 26% of stacked pair placements on the 74 scans are not robust, and
  45% of columns, 16% of bridges, 37% of rows that pass the plain "stacked" rule fail it.
- Units have real margin: medians on the 74 scans are 6.6 deg (pairs) to 14.8 deg (bridges), against about
  0.7 deg for today's whole builds. 84-93% of units have at least 2 deg.
- Size: tallest column with at least 2 deg and 3 objects is 0.46 m (74 scans); widest bridge with 10 cm
  clearance is 0.32 x 0.30 m (a board game across two waste baskets). Units are capped at 6 objects.
- Re-simulating 25 random units per kind at a new place reproduced all of them (567/567 over four libraries).
- Limits: slow creepers pass (filter on tilt margin too); round objects are excluded; some units are silly
  but legal (upside-down furniture piles, a mug in a plate's well counted as a nest).
- Not done: the planner does not use these units yet. That, with `contact.propose` as a proposal source, is
  the next planner round.

### Gravity as an option (Tim's decision, 16:15; results 17:35)

Asked whether builds must physically stand or may be arranged without gravity, Tim answered: "can you make
gravity an option". Planner: `--gravity on|off` (default on, unchanged). Off uses its own strategy `arrange`:
objects are placed in space at any orientation to match the shape; the only hard rule is no passing through
each other (checked in MuJoCo at zero gravity). Page: a Gravity choice in the build step; results carry a
"stacked" or "arranged" badge. Details and the table in [PLANNER.md](PLANNER.md), "Gravity off: arranged builds".

Same pool and time budget, one seed each (3D match / mean of 9 views, or front outline match for 2D):

| target, pool, time | gravity on | gravity off |
|---|---|---|
| lying figure, 8 items, 60 s | 0.500 / 0.819 | 0.596 / 0.880 |
| lying figure, 22 items, 180 s | 0.540 / 0.874 | 0.641 / 0.889 |
| stick bug (3D), 22 items, 180 s | 0.346 / 0.564 | 0.626 / 0.848 |
| stick bug model, 22 items, 180 s | 0.220 / 0.544 | 0.651 / 0.903 |
| hiding spot (2D), 8 items, 60 s | 0.525 | 0.965 |
| 2D stick bug, 200 PartNet tables, 180 s | 0.623 | 0.692 |

- The stick bug now reads as one with gravity off (`scan_grav_stickbug_sb22_off180`): a long raised body on
  three posts with two baguettes as antennae. Legs are short stubs; the pool has few long thin items.
- 2D arranged builds match the front outline almost exactly but items float at different depths, so the 3/4
  view looks loose. More time hardly helps; the improvement pass adds at most 0.007.
- Also fixed: a gravity-on build no longer ends with nothing when the final check fails at the first five
  rollback depths; it bisects to the longest prefix that stands (`verify.rollback` in `build.json`).
- Robot placing sequences refuse gravity-off builds.
- Tests, my runs: planner 13/13, page 7/7.

### What is reusable from Kevin's experiments (survey, 2026-12-03 afternoon)

Read-only survey of `kevin_experiments/` here and of the remote branches `kevin-stacking` and
`kevin-experiments` (his newer work and all his weights live there, not on this branch). None of his
datasets (TO-Scene, InternScenes, MesaTask) are on this machine; his training ran on Kaggle.

| rank | what | where | use for us | cost / catch |
|---|---|---|---|---|
| 1 | Guidance during flow sampling (`flow_with_nudge`): from t >= 0.3, push the velocity down the gradient of a placement cost evaluated at the predicted endpoint | `kevin-stacking`: `kevin_experiments/stack_up/stack_up.ipynb` cell 9 | The way to put our placement model into scan builds: costs for penetration, support and distance to the target outline. On his boxes it took objects placed from 27 to 50 and stacked objects from 7.7 to 20.5; without it his flow was worse than random | ~1 day; his costs are box-only, ours must work on point clouds |
| 2 | iPhone depth capture and table detection (Record3D over USB or Wi-Fi, RANSAC plane, tracked AR overlay) | `kevin-experiments`: `kevin_experiments/07_table_plane/live_scan.py`; notebook also here in `table_plane/` | Scanning straight from the phone, and overlaying a finished build on the live view of the table | It finds the table only: no object segmentation, single frames, no meshes. Segmenting objects ~1 day; closed meshes need multi-frame fusion, several days. Needs an iPhone/iPad with depth. Not run here |
| 3 | Real stack statistics from MesaTask (which class rests on which; 88% of stacks are one level) | `kevin-stacking`: `stack_up/count_mesatask_stacks.py`, `results/mesatask_stack_counts.json` | Priors for what goes on what, and numbers for the write-up | Only the top 40 pairs are in git |
| 4 | Bank of 23,191 real tabletop object sizes over 197 classes | `kevin-stacking`: `.kaggle-outputs/table_ar_v5_scales/v5_scales.pt` | Default size for a scan when the user names the item | a few hours |
| 5 | Cut-the-volume packing heuristic (`cut_volume`, `object_for_cell`, `lowest_stable_spot`) | `kevin-experiments`: `08_stack_ar/stack_ar.ipynb` | A dense coursed first guess for masonry builds (his piles: fill 0.58 vs 0.42 greedy) | 1-2 days; boxes, yaw 0/90 only |

Not worth reusing: `table_fill` shape results (convex outlines, top-down, unsegmented point cloud); the v5
table model as a placer (boxes, x/y/yaw on a plane, trained without stacks, does not beat nearest-neighbour);
`stack_table_model` (never trained); `StackAR` weights (boxes, barely beats its heuristic); block/room/procedural
notebooks. His physics checks are a 2 s box drop with a 2 cm threshold and no tilt test; ours are stricter.
The "3D colour models from MesaTask" commit holds rendered images only; the code is in no branch.

## Approach

1. **Assets.** Each PartNet shape becomes a set of convex collision pieces (physics engines need convex
   shapes), sized to a plausible real-world size, with surface points labelled by PartNet part.
2. **Deterministic geometry.** For every object: its stable resting poses, and its flat upward-facing
   surfaces that something could sit on. This is the non-random route: it says where to try.
3. **Physics trials (MuJoCo).** Put a base object on the floor, place or drop a top object, simulate to
   rest. Two proposal modes: *guided* (a stable pose over a support surface) and *random drop*
   (random orientation and offset), so the data has both likely stacks and honest failures.
4. **Multi-direction stability.** Every successful stack is tilted toward 8 compass directions until
   something moves; the critical angle per direction is stored. A stack that is good in all directions
   has a high minimum. An analytic estimate is stored alongside.
5. **Towers.** Keep adding objects on top until it falls; record the sequence.
6. **Axis lines (Tim, 02:36).** Each object gets a line segment through its centroid along its main
   axis, plus elongation and a stick/plate/blob class. For target shapes like a stick bug, the target is
   a skeleton of segments and objects are matched to segments. Every trial's final pose then gives the
   segment in world space for free.

7. **Silhouettes (Tim, 02:42).** Each object gets a 128x128 mask and outline polygon seen along each
   principal axis (view 0 = the largest face), built by projecting the convex collision pieces. The same
   function gives the union silhouette of a whole stack from any direction, to compare with a target
   outline. Target in mind: the Saddam Hussein hiding-spot diagram, a side-view cross-section with a
   hollow chamber. A hollow means objects must **bridge a gap** (rest on two supports), so tower
   generation should include bridging placements, not only one-on-one stacks.

## How the data gets used (architecture, 02:53)

Three layers, each useful without the next:

1. **Procedural planner, no training** (`stackgen/planner.py`). Search adds one object at a time: propose
   placements from the deterministic geometry, verify each in MuJoCo, keep the one that best fills the
   target silhouette while staying stable in all 8 tilt directions, roll back failures. This alone should
   produce the tallest-tower and target-shape builds.
2. **Learned placement model** (flow matching, same conventions as `stack_ar`: noise at t=0, data at t=1,
   velocity prediction, EMA). Input: the objects already placed (point-cloud embedding + pose each) and
   the next object's point cloud; output: the next object's pose (position + rotation). Trained on
   settled, stable pairs and tower steps only, conditioned on the minimum tilt angle so it can be asked
   for robust placements. A small second head predicts stacked/not and the 8-direction tilt profile, for
   ranking. It replaces the geometric proposals inside the same planner loop: sample N poses, rank,
   verify in physics, roll back. The measurable result: physics-verified success rate of learned
   proposals vs geometric proposals vs random drops on held-out objects.
3. **Text front end** (`stackgen/prompt.py`). A sentence -> a silhouette image (small local text-to-image
   model) and a build request (which object categories, which objective), fed to the planner.

Why this shape: the two closest prior works both get most of their stability from a check inside
sampling rather than from the generator alone. StackGen3D (flow matching, silhouette targets) went from
45% to 72% stable with best-of-10 sampling; BrickGPT went from 24% to 98.8% by rolling back to the last
stable brick. So the planner loop is the backbone and the model is a better proposal source.

## Decisions made overnight (change any of these)

- **Physics engine: MuJoCo 4.1.** It installs on Python 3.14; PyBullet (used in `stack_ar`) has no wheel for it.
- **Code lives in `tim_experiments/stack_datagen/`**, as scripts rather than a notebook, because the
  generator runs for hours across 32 processes.
- **Only part meshes and JSON were extracted** from the 100 GB archive (~150 GB on disk), into
  `PartNet/data_v0/`. Renders and point samples were skipped.
- **Contact settings.** Stiffer-than-default contacts, elliptic friction cones, no-slip
  iterations, no rolling friction. Result: a box on a slab drifts 0.0000 mm in 10 s. Side effect: round
  objects never stop rolling.
- **Tilt test definition.** For each of 8 directions, gravity is tilted in one step and the stack passes
  if nothing moves more than 2% of its size; the critical angle is found by bisection (about 0.5 deg
  resolution), capped at 45 deg. It also records whether the failure was a slide or a topple.
- **Object sizes and masses.** One real-world size per category (largest side, +-15%
  per-object jitter): e.g. Mug 0.12 m, Bowl 0.18, Chair 0.95, Table 1.2, Bed 2.0, Refrigerator 1.75,
  with overrides for subtypes (floor lamp 1.6, pendulum clock 1.8, watch 0.10). Densities are tuned so
  each category's median mass hits an estimate (Chair 7 kg, Table 20, Mug 0.35, Fridge 80). Both tables
  are at the top of `stackgen/build_assets.py`; `--remass` re-applies densities in ~1.5 min.
- **Concave decomposition without CoACD.** CoACD took 12-150 s per bowl; we wrote a faster
  surface-splitting method (0.1-1 s). 64 pieces max per object, 48 vertices per piece.
- **Liquid parts dropped** (170 shapes): a coffee surface inside a mug acted as a solid lid.
- **Compute: local only so far.** The job is CPU physics and fits the 32 local cores. The cloud budget
  is untouched unless local throughput becomes the limit.

## Pilot numbers (03:30, before production)

Pairs, 4,431 rows:

| proposal mode | stacked | trials |
|---|---|---|
| guided (stable pose on a support surface) | 58.6% | 2,036 |
| random drop | 7.9% | 1,866 |
| nest (into a container) | 45.9% | 98 |
| perturb (a success shifted 2-15 cm) | 58.9% | 431 |

- Minimum tilt angle over 8 directions, stacked pairs: median 8.3 deg, 25th-75th percentile 3.2-18.3 deg;
  19% are under 2 deg (often a furniture base that rocks).
- Simulated vs analytic tilt: correlation 0.73, analytic about 2 deg low on average.
- Towers: 98 built, median 6 objects, tallest 3.84 m (sitting on a fridge); accepted towers are
  precarious (median min tilt 1.4 deg). Bridging placements accepted 16.9% of the time.
- Schema, sampling bias and how to undo it: [SPEC.md](SPEC.md), section "Trial shards".

## Placement model (05:46, run `fm2`)

Flow matching in the house convention (noise at t=0, data at t=1, velocity, EMA), ~7.5M parameters,
50 minutes on the 4090, trained on 161.7k stacked training-split pairs (data grew 288k -> 504k trials
during the run). Evaluation: 300 held-out pairs (both objects unseen), 16 proposals per method on the
same pairs, every proposal dropped and labelled by the generator's own code.

| proposals | stacked, single sample | any of 16 | predictor picks 1 of 16 | median min tilt of successes |
|---|---|---|---|---|
| model, unconditional | 2487/4800 (51.8%) | 246/300 (82.0%) | 193/300 (64.3%) | 9.5 deg |
| model, asked for 25 deg stability | 2765/4800 (57.6%) | 251/300 (83.7%) | 185/300 (61.7%) | 11.1 deg |
| geometric (guided) | 2092/4800 (43.6%) | 214/300 (71.3%) | 163/300 (54.3%) | 8.0 deg |
| random drop | 535/4800 (11.1%) | 166/300 (55.3%) | 112/300 (37.3%) | 11.3 deg |

- Model minus guided, single sample: +8.2 points (95% CI +5.4 to +10.9, paired bootstrap over pairs).
- Where the gain comes from: when a flat support patch fits, model and guided are equal (68.5% vs 67.9%).
  On the 87 pairs where no patch ever fits, the model stacks 18.2% vs 1.9%: it finds placements the
  geometry rules cannot propose.
- The stability condition works modestly: asking for 25 deg instead of 3 deg raises the stacked rate by
  11.6 points and the tilt of successes by about 2 deg. It never reaches the requested 25-35 deg.
- Limits: 27% of samples start inside the base by >2 cm and need lifting; trained on pairs only, so
  multi-object context is untested; the first run (`fm1`) memorised and was not significantly better
  than guided.
- Use: `Placer('data/stackgen/runs/fm2').sample(ctx, top_id, top_scale, k=16, stability=25, guidance=2)`,
  then `drop_pose`, then `score`; details in [MODEL.md](MODEL.md).

### Towers built by the model (06:36)

`stackgen/stack_with_model.py`: 8 random test-split objects per episode, the first on the floor, the
other 7 offered in a fixed order; 16 proposals each, ranked by the predictor, simulated in rank order
under the tower generator's own acceptance rule, failures rolled back. Same objects for every method,
96 episodes.

| proposals | placed / offered | per episode | simulations per placement | height gained (mean) | towers with >= 3 deg margin |
|---|---|---|---|---|---|
| model (all placed objects as context) | 301/564 | 3.14 | 17.0 | 0.42 m | 35/96 |
| model (only the top object as context) | 287/571 | 2.99 | 18.2 | 0.43 m | 29/96 |
| geometric (guided), predictor-ranked | 182/486 | 1.90 | 29.2 | 0.28 m | 56/96 |
| geometric (guided), drawn order | 195/497 | 2.03 | 28.5 | 0.27 m | 55/96 |

- Model minus guided: +1.24 objects per episode (95% CI +0.91 to +1.60), +0.13 m of height.
- The model's towers are less stable (final min tilt 4.3 deg lower), mostly because they are bigger; at
  equal size both are marginal. When every step must keep >= 3 deg, the model still places more
  (2.30 vs 1.54 per episode, 56 episodes) and 51/56 vs 50/56 final towers keep the margin.
- The stability dial does not carry over to towers (no measurable effect), and 43.5% of accepted model
  placements needed more than 2 cm of lifting out of penetration: the cost of training on pairs only.
- Many model towers are piles on a big base rather than columns (184 of 301 placements raised the top).
- `fm3` (40 more minutes, 648k -> 792k trials, pairs only): 57.1% vs `fm2`'s 57.6% with the stability
  dial, 49.5% vs 51.8% without (significantly worse). **`fm2` stays the recommended checkpoint.** Tower
  steps were not added as training examples; that is the obvious next experiment.
- Pictures: `results/model/towers_model.png`, `towers_guided.png`, `tower_build.gif`.

## Planner builds (05:09, no training involved)

Builds are in `data/stackgen/builds/<name>/` (`final.png`, `front.png`, `silhouette.png`, `tilt.png`, `build.gif`, `build.json`).

| target | build | IoU | height | objects | min tilt | what it is |
|---|---|---|---|---|---|---|
| tower 5 m | `tower_s3` | 0.97 | 5.00 m | 3 | 9.5 deg | fridge, cabinet, upturned table (scaled 1.4-1.6x) |
| arch | `arch_v4` | 0.92 | 1.46 m | 5 | 7.2 deg | two fridge pillars, a cabinet bridging both |
| hiding spot | `hiding_spot_v6` | 0.93 | 2.30 m | 6 | 3.9 deg | fridge wall, cabinets, a bed frame as the lid; shaft and chamber stay open |
| "a cat sitting" (text) | `cat_sitting_v1` | 0.81 | 1.48 m | 7 | 11.2 deg | microwave body and head, two mugs as ears, chair + bag tail |
| "a stone arch" (text) | `stone_arch_v3` | 0.79 | 2.01 m | 8 | 4.9 deg | opening clear, but the top rests on one pillar only |
| "a giraffe" (text) | `giraffe_s1` | 0.68 | 2.21 m | 8 | 8.0 deg | no neck or head; a vague four-legged animal |
| stick bug | `stick_bug_v10` | 0.57 | 0.97 m | 12 | 9.1 deg | a row of tables; reads as "long body on legs", not a stick insect |

Stick bug, second pass (`stackgen/parts.py`): instead of greedy filling, split the skeleton into parts
(three leg pairs, body, antennae) and retrieve the object whose own silhouette best matches each part.
Best: `stick_bug_parts_v18`, 5 objects, 1.06 m, min tilt 3.2 deg. The target had to be adapted to what
exists (legs at 40 deg instead of 14, bug 3.4 m long instead of 2.4), so its IoU (0.58 against the
adapted target, 0.15 against the original) is not comparable with `stick_bug_v10`. Only one antenna
stays on; thin objects slide off the narrow head.

Tallest towers with >= 5 deg margin in all 8 directions: **6.99 m at real size** (`height_realsize_v1`:
three fridges, an upside-down tripod floor lamp, an upturned table, a chair) and **16.34 m with 0.5-2x
scaling allowed** (`height_v3`: a 2x table with four 2x bunk beds).

Limits: objects are only placed in their resting poses and lowered from above, so nothing leans and
nothing goes under an overhang; diagonal parts (bug legs, antennae, a giraffe neck) are out of reach.
The greedy search favours big boxy furniture. Results vary a lot with the random object pool.

## Audit and headline numbers (04:21, 180k pair rows, 790 towers)

- Stacked rate by mode: guided 60.3%, random 7.3%, nest 51.9%, perturb 59.7%. On the unbiased
  (uniform-sampling) rows: guided 56.5%, random 4.9%, nest 33.2%.
- Best bases: Dishwasher 80%, Microwave 77%, Bed 75%, Refrigerator 74%. Worst: Earphone 24%, Knife 30%,
  Faucet 33%. Best tops: Keyboard 88%, Microwave 83%. Worst: Chair 45%, Knife 50%.
- Stability of stacked pairs: median min tilt 8.1 deg; 62% survive 5 deg in every direction, 44% survive
  10 deg, 23% survive 20 deg; 13% are under 1 deg.
- Perturbed successes: 82% still stack after a 2-3 cm shift, 45% after 14-15 cm.
- Towers: tallest 4.12 m; tallest keeping a 3 deg margin 2.95 m (2.23 m gained above its base objects).
  Stability collapses with size: median min tilt 23 deg with 1 object, under 1 deg from 8 objects on.
- **Before training:** (1) 3.7% of "stacked" tops are under 5 mm above the floor (a bottle on scissors);
  filter on `top_min_z` or `height_gain`. (2) Condition on `tilt_min_deg`, not on `stacked` alone.
  (3) Use `mode`, not `mode_req`: 18.5k guided requests fell back to random drops. (4) Drop the 10 tower
  states with a stacked object touching the floor (ids in the report). (5) Val/test hold out objects,
  not categories.

## Known problems

- ~~Bowls and mugs are solid plugs~~ **fixed 03:25**: concave pieces are now split into several hulls
  that follow the surface, so cavities stay open.
- **Mixed categories have heavy outliers.** Density is one number per category, so grandfather clocks
  (213 kg at the 95th percentile), big beds and fridges come out heavy; earbuds weigh ~2 g.
- **10 pair trials "blew up" from MuJoCo running out of contact memory**, not physics (64-piece
  keyboards/earphones; 0.006% of rows). `gen_pairs.py` should raise the arena size the way
  `gen_towers.py` does; not changed during the run to avoid restarting production.
- **About 10% of objects dropped at a random orientation keep rocking** past 3 s (big objects on a
  curved rim). They are labelled not-rested rather than stacked.
- **Some furniture rocks.** Uneven legs in the original meshes (e.g. table 19051 has one leg 2 cm
  short) make the simulated tilt margin 1-2 deg where rigid geometry says 4-7 deg. Real mesh
  geometry, not a sim bug; those objects get low stability labels.
- **Round objects never stop rolling** (rolling friction is off so analytic checks stay exact), and a
  ball has no stable pose.

## Decisions waiting for Tim

0. **Scan-to-meme: physically stacked or just arranged?** With real physics a 60 s build from a handful of
   scanned items fills about half the outline (52%), and the best 3-minute build reaches 74%; the pile only
   stands at rest (0.7 deg margin). Options: (a) keep honest stacking and accept ragged shapes, with longer
   budgets and bigger pools for the showpiece; (b) add an "arranged" mode that packs items into the outline
   with no gravity (pinned), which would match the shape closely but is no longer stacking; (c) both, with
   a toggle on the page. Also to confirm: copies scaled 1-1.5x (my assumption) or real size only.
   **Answered 2026-12-03 16:15: (c), gravity is an option.** The scale question is still open.

1. **Sizes and masses.** Objects are at one real-world size per category (+-15%) and the pair data adds a
   scale jitter on top. For "fun" stacking you may prefer free scaling (the planner got 16 m with 0.5-2x
   scaling vs 7 m at real size). The tables are at the top of `stackgen/build_assets.py`; masses are
   estimates, not measured values.
2. **What counts as "stacked".** Today: top at rest, held up by the base, not touching the floor. That
   admits a bottle lying on scissors 3 mm off the floor (3.7% of positives are under 5 mm). The model
   run already drops those. Pick a minimum height (5 mm? 2 cm?) or keep them.
3. **How stable is "stable".** The planner accepts >= 2 deg in the worst of 8 directions; the tower
   galleries use >= 3 deg; 62% of stacked pairs pass 5 deg. Choose the bar the project should quote.
4. **Stick bug.** The best build reads as a stick insect from the side only, on an adapted target
   (40 deg legs, longer body), with one antenna. Options: accept side-view; allow leaning placements
   (not implemented); allow gluing/pinning (cheating, but it is a meme); or use more, smaller objects.
5. **Where the code lives and what to commit.** Nothing is committed. New: `tim_experiments/stack_datagen/`
   (code, docs, ~11 MB of result images) and, from earlier, `kevin_experiments/partnet_fm/` (which
   arguably belongs under `tim_experiments/` too) plus `h5py` in the root `requirements.txt`.
   `tim_experiments/stack_datagen/requirements.txt` lists what this project needs.
6. **Do not publish the derived assets.** `data/` is gitignored already; the collision pieces and point
   samples are derived from PartNet/ShapeNet meshes, whose terms forbid redistribution. Renders in a
   class report are fine.
7. **Disk.** 142 GB of extracted meshes in `PartNet/data_v0/` are only needed to rebuild assets (22 min).
   Also 25 GB generator cache, 14 GB text/image models, 10 GB geometry cache under `data/stackgen/`.
   Say if you want any of it removed; I deleted nothing.
8. **More data or better data?** The generator resumes with the same command (it never overwrites). Next
   data worth generating, in my order: leaning placements, more towers (only 3,736, and they are what
   teach multi-object context), tower deconstruction sequences. More plain pairs has diminishing value.
9. **Cloud budget: $0 spent.** Everything ran locally; Vast and RunPod were not touched.
10. **Team conventions.** This project is scripts plus Markdown, not one notebook per experiment like the
    rest of the repo. A thin notebook that loads the data, samples the model and shows builds is easy to
    add if the team wants the usual format.

## Known code debt (small, none blocks using the data)

- `gen_pairs.py` should raise MuJoCo's contact memory like `gen_towers.py` does (12 lost trials overnight).
  A `memory=` argument on `Scene` would replace three copies of the same patch.
- `Scene.tilt_test` returns about 0.7 deg, not 0, when the stack already moves with no tilt; two calls
  on the same state can differ by about 1 deg; tall stiff stacks vibrate enough that `settle` sometimes
  will not report rest.
- Geometry functions work in unscaled units; scaling helpers live in `gen_pairs.py`.
- Mass comes from one density per category (grandfather clocks weigh 213 kg).

## Log

