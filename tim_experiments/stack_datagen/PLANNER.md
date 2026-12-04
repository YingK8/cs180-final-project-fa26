# Procedural stacker (no training)

`stackgen/planner.py` grows a structure of PartNet objects one object at a time, bottom-up, so that its side-view
silhouette matches a 2D target (`stackgen/targets.py`), or so that it is as tall as possible. Every step is checked
in MuJoCo (`sim.py`). Every reported structure has been re-settled from its saved poses for at least 5 simulated
seconds, and all metrics come from that final state.

## Run

From `tim_experiments/stack_datagen/` with the project venv
(`PY=/run/media/tim/New/Cs180-final/cs180-final-project-fa26/.venv/bin/python`):

```bash
$PY -m stackgen.targets                                  # previews of the built-in targets -> data/stackgen/builds/targets/
$PY tests/test_planner.py                                # ~25 s, synthetic fixtures (4 workers)
# the commands behind the best builds (each build.json also records its command and pool ids):
$PY -m stackgen.planner --target tower --name tower_s3 --pool 400 --seed 3 --time-budget 600
$PY -m stackgen.planner --target arch --name arch_v4 --pool 300 --time-budget 900
$PY -m stackgen.planner --objective height --name height_v3 --prefer stable --pool 400 --seed 2 --beam 4 --k 32 \
    --tilt-top 16 --max-objects 25 --height-tilt-bonus 1.5 --height-flat-bonus 1.0 --time-budget 900
$PY -m stackgen.planner --objective height --name height_realsize_v1 --prefer stable --pool 400 --seed 3 --beam 4 \
    --k 32 --tilt-top 16 --max-objects 25 --scale-min 1.0 --scale-max 1.0 --n-scales 1 \
    --height-tilt-bonus 1.5 --height-flat-bonus 1.0 --time-budget 900
$PY -m stackgen.planner --target stick_bug --name stick_bug_v10 --categories Table --pool 800 --seed 4 \
    --max-objects 30 --assets-per-step 80 --k 64 --patience 5 --tilt-reserve 4 --y-layers 1 --time-budget 1200
# stick bug by part retrieval (stackgen/parts.py, ~40 s), adapted target: legs 40 deg, body at 0.56 m, 3.4 m long
$PY -m stackgen.parts --name stick_bug_parts_v18 --seed 2 --workers 8 --body-depth 1.5 --body-thick 0.25 \
    --target-args '{"leg_angle_deg": 40, "body_z": 0.56, "length": 3.4}'
$PY -m stackgen.planner --target hiding_spot --name hiding_spot_v6 --categories StorageFurniture Refrigerator \
    Dishwasher Microwave Table Bed Door Display Keyboard Laptop --pool 400 --seed 2 --max-objects 40 \
    --assets-per-step 60 --k 48 --patience 6 --tilt-reserve 4 --time-budget 1200
T=../../data/stackgen/targets
$PY -m stackgen.planner --target image:$T/a-stone-arch/target_simplified.png \
    --target-args '{"height_m": 2.0, "keep_out_under": true}' --name stone_arch_v3 --pool 300 --max-objects 30 \
    --patience 5 --time-budget 900
$PY -m stackgen.planner --target image:$T/a-cat-sitting/target_simplified.png \
    --target-args '{"height_m": 1.5, "keep_out_under": true}' --name cat_sitting_v1 --pool 400 --prefer stable \
    --max-objects 30 --patience 5 --tilt-reserve 4 --time-budget 900
$PY -m stackgen.planner --target image:$T/a-giraffe/target_simplified.png \
    --target-args '{"height_m": 3.0, "keep_out_under": true}' --name giraffe_s1 --categories Table Lamp --pool 600 \
    --seed 1 --max-objects 30 --assets-per-step 80 --k 64 --patience 5 --tilt-reserve 4 --y-layers 1 --time-budget 600
```

The random pool is drawn from `data/stackgen/assets/index.csv`; to rerun on exactly the same objects pass
`--ids` with `pool.ids` from the build's `build.json`. Searches are seeded, but MuJoCo results inside a
multiprocessing pool can differ slightly between machines, so a rerun may diverge after a few steps.

Useful options (all `Config` fields are flags): `--workers` (default 8), `--k` (physics candidates per step),
`--tilt-top`, `--assets-per-step`, `--beam`, `--max-objects`, `--patience`, `--time-budget` (s),
`--scale-min/--scale-max` (default 0.5-2.0), weights `--w-in --w-out --w-keep --w-tilt --w-block --w-band`,
`--max-keep` (hard cap on the keep-out fraction a structure may fill, default 0.03),
`--min-tilt` (deg, target mode, default 2) and `--tilt-reserve`, `--height-min-tilt` (default 5),
`--y-layers 1` (also propose objects just in front of / behind the in-plane core of the structure, e.g. bug legs
between table legs; only the silhouette counts, so these read as part of the shape from the side),
`--max-sil/--max-bot` (samples per view used in the pre-score; speed), pool
`--pool N --seed S --categories ... --ids ... --prefer stick plate blob stable`.
`--rerender NAME` re-draws the images and GIF of a finished build from its `build.json` (no search, no physics).

Per-asset views (rest poses x yaws, silhouette / underside samples) are cached in
`data/stackgen/builds/_cache/views/<id>.pkl`, keyed on `VIEW_VERSION` and the asset npz mtime, so a rebuilt asset
is recomputed automatically. Scenes get a 64 MB MuJoCo arena (same wrap as `gen_towers.py`).
`build.json` records the exact command and the pool ids.

`--target-args` takes JSON kwargs for the builder, e.g. `'{"height": 4.0, "width": 0.6}'` for the tower,
`'{"length": 3.0, "body_z": 0.9}'` for the bug, `'{"height_m": 3.0, "fill_holes": true}'` for images.
`from_image` reads black = material (auto-detects inverted images from the border), crops to the material,
scales to `height_m` and stands it on the floor centred on x = 0; strongly red pixels can become keep-out
(`red_keep_out=true`); `keep_out_under=true` turns enclosed openings (empty pixels with material above and on
both sides: arch openings, gaps between legs) into keep-out, leaving a `keep_margin` (3 %) tolerance band next to
the material. The text-generated targets in `data/stackgen/targets/<slug>/target_simplified.png` load directly:
`--target image:data/stackgen/targets/a-stone-arch/target_simplified.png --target-args '{"height_m": 2.0, "keep_out_under": true}'`.

## Outputs: `data/stackgen/builds/<name>/`

| file | content |
|---|---|
| `build.json` | config, target summary, ordered placements (asset id, category, final pose, intended pose, scale_mult, parents from the support graph, per-step scores and timings), per-step search log, final metrics (IoU, coverage, outside fraction, keep-out violation, height, per-direction tilt angles), search cost |
| `final.png` | 3/4 view render of the verified structure |
| `front.png` | the same, orthographic camera looking along +y (the projection the silhouette is scored in) |
| `silhouette.png` | left: per-object silhouette over the target; right: matched / missing / outside / keep-out pixels; red line = target outline |
| `build.gif` | objects appearing one by one (each dropped from its intended pose), orthographic camera facing the view plane; gravity off: they appear at their final poses, in placement order |
| `tilt.png` | polar plot of the critical tilt angle per direction (0 deg = +x, 90 deg = +y away from the camera); gravity on only |
| `target.png`, `target.json/.npz` | the target |
| `poses.npz` | final poses, scales, ids |

## How the search works

See the module docstring of `planner.py`. In short, per step: views (asset x stable rest pose x 3 yaws with the
broad face to the camera) -> proposals (scale on a log grid plus scales fitted to frontier runs, bridge spans and
skeleton segments; x positions on a grid plus run-aligned positions; resting height by dropping the object
onto an exact height map of the structure) -> pre-score (value map integrated over the scaled silhouette:
+inside target, -outside, --keep-out, minus material made unreachable by a narrow-topped object, minus
material placed in a bridge's support band by a non-bridging object) -> top K diverse proposals settled in
parallel (accept: everything rests, nothing placed moved > 1.5 cm or 1.5 % of its size, new object within
3 cm / 8 % / 12 deg of its intended pose) -> the best by geometry are tilt-tested in 8 directions -> best J with
min tilt >= min_tilt + tilt_reserve x (1 - coverage) is committed (beam keeps B).

Bridges: columns of the target whose material starts above the floor next to columns whose material starts
lower form "spans" (two-sided: a bridge; one-sided: a cantilever; a gradually curved underside such as a round
arch is one span if it is supported on both sides). While a span is unfilled (its bottom layer
< 60 % filled), objects that do not cover its gap may not put material above its underside in the support columns
or over the gap, so pillars stop level and a long object can be laid across. "Covers the gap" means the object's
own material lies in the bottom layer of the gap over >= 85 % (bridge) / 70 % (cantilever) of its width, checked
on the pre-score samples and again on the settled silhouette. Keep-out: besides the weighted penalty, a candidate
that would put more than `max_keep` of the keep-out area under material is discarded.

Small pools: each asset may contribute max(2, k / assets-this-step) physics candidates per step.

Final verification: the best state is rebuilt from its saved poses and settled for >= 5 simulated s (all objects
must come to rest and move < max(2 cm, 2 % of size)); if that fails, objects are dropped from the top of the
build order (<= 4). If all five of those fail, the number of objects kept is bisected (a prefix of the build
order that settles: keep more; one that does not: keep less), with at most 12 more checks and 90 s. So a build
ends with the longest prefix found that stands, unless not even its first object stands. The log says
`[verify] rollback: kept L of n objects`, and `build.json` has `verify.rollback` (`method: "bisect"`,
`lengths_tried`, `kept`, `removed`) and `verify.objects_removed_by_rollback`. Masonry builds verify several
candidate states in parallel with the short rollback, as before; the bisection runs once, only if none of them
verifies. Before this, a 15 s tower of 3 small items could end with no result (`final verification failed for
every rollback depth`, 28 down to 24 objects). The 8-direction tilt test is then re-run at finer resolution (1.4 deg brackets, the search
uses 2.8 deg); if it comes out below the bar (`--min-tilt`, or 5 deg in height mode), up to 4 more top objects
are dropped and the first prefix that meets the bar is reported (`verify.objects_removed_for_tilt`). All
reported metrics are computed from that final settled state.

Height mode: proposals on the tower axis, ranked by height gain plus a bonus for a wide flat top; states are
ranked by H + 0.6 x top plateau width + 0.3 x (tilt margin above 5 deg)/15 (a stackability look-ahead); the
reported tower is the tallest verified state with min tilt >= 5 deg in all 8 directions.

## Results (2026-12-03, assets as rebuilt at 03:35)

All built from scratch after the asset rebuild, verified (>= 5 simulated s settle from saved poses), metrics from
the settled state. `data/stackgen/builds/<name>/`; other `*_vN` directories are weaker attempts kept for reference.

| target | build | IoU | outside | keep-out | height | objects | min tilt |
|---|---|---|---|---|---|---|---|
| tower 5 x 0.8 m | `tower_s3` | 0.970 | 0.026 | - | 5.00 m | 3 | 9.5 deg |
| arch | `arch_v4` | 0.924 | 0.062 | 0.023 | 1.46 m | 5 | 7.2 deg |
| stick bug | `stick_bug_v10` | 0.565 | 0.233 | 0.009 | 0.97 m | 12 | 9.1 deg |
| stick bug, adapted (parts.py) | `stick_bug_parts_v18` | 0.582 | 0.362 | 0.001 | 1.06 m | 5 | 3.2 deg |
| stick bug, adapted (parts.py) | `stick_bug_parts_v19` | 0.608 | 0.103 | 0.001 | 0.69 m | 4 | 25.2 deg |
| hiding spot | `hiding_spot_v6` | 0.934 | 0.023 | 0.020 | 2.30 m | 6 | 3.9 deg |
| a-stone-arch (2 m) | `stone_arch_v3` | 0.790 | 0.144 | 0.000 | 2.01 m | 8 | 4.9 deg |
| a-cat-sitting (1.5 m) | `cat_sitting_v1` | 0.813 | 0.107 | 0.012 | 1.48 m | 7 | 11.2 deg |
| a-giraffe (3 m) | `giraffe_s1` | 0.677 | 0.166 | 0.023 | 2.21 m | 8 | 8.0 deg |
| tallest, scale 0.5-2 | `height_v3` | - | - | - | 16.34 m | 5 | 5.2 deg |
| tallest, real size | `height_realsize_v1` | - | - | - | 6.99 m | 6 | 5.3 deg |

(outside = fraction of the structure's silhouette outside the target; keep-out = fraction of the keep-out area
covered.) Typical search cost at 8 workers: 2-6 s per step for the simple targets, 15-20 s for the stick bug
(more views, y-layers); 20-60 physics candidates per step out of 30k-500k pre-scored proposals; 75-95 % of
settles accepted, 45-90 % of those pass the tilt bar.

What limits quality: objects are only placed in their stable rest poses, dropped from above (no leaning, no
sliding under an overhang), so diagonal parts (bug legs and antennae, the giraffe's neck and head) are out of
reach; the greedy search prefers big boxy furniture (fridges, cabinets) because they cover the most per step;
thin parts need thin objects at the right scale, which the pool rarely has; results vary a lot with the pool
(stick bug 0.26-0.57 IoU across seeds/category choices).

## Masonry mode: many small objects (`--strategy masonry`)

For a pool of a few small objects (scanned household items, copies allowed) and a target many times their
size (50-200 objects). `--strategy masonry` selects it, `--strategy auto` picks it when every pool id is a scan
(`scan_*`) or the pool's median object extent is <= 0.25 m and the target >= 4x that; the default stays
`greedy`, so furniture builds are unchanged. Target objective only (`--objective height` always runs greedy).

How it works (details in the comment above `MASONRY_VIEW_VERSION` in `planner.py`):

* Views: only rest poses whose tipping margin is >= `--masonry-min-margin` (10 deg) both geometrically and
  when the object is settled alone and tilt-tested (scans: the geometric margin of a mesh is not reliable), yawed
  so the min-area footprint rectangle is axis-aligned, 4 yaws, duplicates removed. Cached in
  `builds/_cache/views_masonry/`.
* The target is extruded into a slab `--masonry-depth` deep (default 0.3 x target height, 0.12-0.35 m), filled in
  3D. Pre-score per (view, scale, x, y): x-z silhouette gain as in greedy (+inside, -outside, --keep-out, hard
  keep-out cap) + target volume filled in the slab - target volume trapped under the object (not counted over
  an open chamber) - volume above a non-flat top, times a stability factor (rest margin, flat bed joint, object
  and column slenderness out of the view plane; COM >= max(1 cm, 10 %) inside its contact box). Proposals are
  ranked with a course term (`--w-low`: lowest first, relative to the lowest worthwhile proposal). Positions:
  x grid (random phase) and x / y positions flush with placed objects' faces, the slab faces and the target's
  edges.
* Variety and granularity: an asset may have at most max(2, `--masonry-max-share` (0.15) x objects placed) copies
  (the share is raised to 1.5 / number of assets for small pools: 0.25 with 6 assets), and the rank of a proposal
  is divided by 1 + `--w-repeat` (0.5) x copies already placed. Placements whose x-z extent exceeds
  `--masonry-max-size` (0.2) x target width are not proposed. `--fit-target R` scales the target so that its
  width is R x the pool's median longest object side (R = 5: ~40-70 objects).
* Batches of up to `--masonry-batch` (12) non-overlapping proposals of the same course are settled together, one
  batch per worker. Members that end > `--masonry-pose-tol` (5 cm) / `--masonry-rot-tol` (20 deg) off their
  intended pose or push placed objects are removed; then the whole
  structure must pass an 8-direction tilt check at `--masonry-bar` (3 deg) on the settled scene and again on a
  fresh scene rebuilt from the settled poses (a new object that moves is removed and the check repeated). The
  batch with the best actual gain is committed, together with other passing batches whose footprints do not
  overlap it once all of them pass the same checks settled together (`--masonry-merge`). Failed proposals are not
  re-simulated in the same state; an old
  object that every batch's check blames is removed (if nothing rests on it) or the last batch is undone.
* A run ends after `--patience` steps without a passing batch; fresh runs (other random draws) follow while
  `--time-budget` lasts (`--masonry-restarts`, default 50). Final verification (same as greedy: >= 5 s settle from
  saved poses, 8-direction tilt test, bar `--min-tilt` 2 deg) runs in parallel on the best runs' final states
  and the states after their last 5 batches; the best verified one that meets the bar is reported. If a
  structure is below the bar, the object that moves first is removed (if nothing rests on it) instead of the last
  one placed.
* Every committed step was simulated; nothing is pinned or glued. The GIF drops each batch together.
* Acceptance (`--accept`, overrides `--masonry-bar` / `--min-tilt`): `strict` = 3 deg check per step, 2 deg final
  (the defaults); `low` = 1 deg / 1 deg; `rest` = no tilt check: per step the structure rebuilt from its settled
  poses must stay put for 0.5 s, and the final >= 5 s settle must pass; the tilt angles are still measured and
  reported (`final.min_tilt_deg`). `--tilt-thresh-rel F` makes both tilt tests use a movement threshold of
  F x structure height for every object (via the existing `thresh` argument of `Scene.tilt_test`).
* Live progress: `<build dir>/progress.json` is rewritten atomically (temp file + `os.replace`) at the start, after
  every committed batch (greedy: every accepted step) and at each phase change:
  `{"name", "status": "searching"|"verifying"|"rendering"|"done"|"failed", "gravity": "on"|"off", "elapsed_s",
  "time_budget", "n_objects", "iou", "coverage", "keep_out_violation", "min_tilt_deg" (null until verified, always
  null with gravity off), "objects":
  [{"asset_id", "pose": [x,y,z,qw,qx,qy,qz], "scale"}], "message"}`; while searching the objects are the best state
  so far (all runs); at the end `status: "done"` with `"verified"` and the objects of `build.json`. SIGTERM stops a
  build cleanly: workers terminated, `progress.json` gets `status: "failed"`, `message: "cancelled"`, exit code 143.

New flags: `--strategy greedy|masonry|auto`, `--masonry-depth`, `--masonry-batch`, `--masonry-bar`,
`--masonry-min-margin`, `--masonry-max-objects`, `--masonry-dx`, `--masonry-restarts`, weights `--w-fill3d`,
`--w-void`, `--w-low`, `--w-top`; round 2: `--masonry-max-share`, `--w-repeat`, `--masonry-max-size`,
`--fit-target`, `--accept`, `--tilt-thresh-rel`, `--masonry-pose-tol`, `--masonry-rot-tol`, `--masonry-merge`.

```bash
IDS16="scan_banana scan_bleach_cleanser scan_bowl scan_cracker_box scan_foam_brick scan_mug scan_mustard_bottle \
scan_pitcher_base scan_plate scan_potted_meat_can scan_power_drill scan_pudding_box scan_scissors scan_sugar_box \
scan_tomato_soup_can scan_wood_block"
HS='{"width":1.0,"depth":0.55,"shaft_x":[-0.28,-0.14],"chamber_x1":0.1,"chamber_h":0.16,"lid_t":0.05,"lid_over":0.04}'
HS2='{"width":1.0,"depth":0.55,"shaft_x":[-0.28,-0.14],"chamber_x1":-0.03,"chamber_h":0.16,"lid_t":0.05,"lid_over":0.04}'
# best hiding spot (adapted target HS2, objects at 1-1.5x)
$PY -m stackgen.planner --strategy masonry --target hiding_spot --target-args "$HS2" --name scan_hs2_mix_s2 \
    --ids $IDS16 --seed 2 --workers 18 --scale-min 1 --scale-max 1.5 --n-scales 3 --time-budget 120 --patience 4 --gif false
# reference target, real size: --target-args "$HS" --scale-min 1 --scale-max 1 --n-scales 1
# cat: --target image:../../data/stackgen/targets/a-cat-sitting/target_simplified.png \
#      --target-args '{"height_m":0.8,"keep_out_under":true}'
```

Round-1 results (16-scan pool, of which 15 are used: `scan_pitcher_base` has no rest pose with a 10 deg margin;
18 workers on the 32-core machine; all verified exactly as above, min tilt >= 2 deg in all 8 directions). Built
before the round-2 defaults (variety cap, size limit, batch 12, pose tolerance, merging); to reproduce add
`--masonry-max-share 0 --w-repeat 0 --masonry-max-size 0 --masonry-batch 8 --masonry-pose-tol 0.02
--masonry-rot-tol 8 --masonry-merge false`:

| target | build | scale | IoU | coverage | outside | keep-out | objects | height | min tilt | search s |
|---|---|---|---|---|---|---|---|---|---|---|
| hiding spot (reference `HS`) | `scan_hs_mix_s1` | 1-1.5x | 0.730 | 0.740 | 0.017 | 0.020 | 17 | 0.59 m | 3.5 | 121 |
| hiding spot (reference), 30 s budget | `scan_hs_mix_30s` | 1-1.5x | 0.730 | 0.740 | 0.017 | 0.020 | 17 | 0.59 m | 3.5 | 31 |
| hiding spot (reference) | `scan_hs_real_s1` | 1x | 0.644 | 0.644 | 0.002 | 0.005 | 29 | 0.53 m | 3.9 | 121 |
| hiding spot, chamber roof 0.11 m (`HS2`) | `scan_hs2_mix_s2` | 1-1.5x | **0.826** | 0.842 | 0.023 | 0.000 | 20 | 0.58 m | 3.5 | 120 |
| hiding spot (`HS2`), 30 s budget | `scan_hs2_mix_30s` | 1-1.5x | 0.817 | 0.831 | 0.020 | 0.009 | 24 | 0.55 m | 3.0 | 30 |
| hiding spot (`HS2`) | `scan_hs2_real_s3` | 1x | 0.694 | 0.703 | 0.018 | 0.003 | 38 | 0.47 m | 2.4 | 122 |
| a-cat-sitting, 0.8 m | `scan_cat_mix` | 1-1.5x | 0.773 | 0.846 | 0.101 | 0.000 | 19 | 0.72 m | 3.2 | 121 |
| a-cat-sitting, 0.8 m | `scan_cat_real` | 1x | 0.625 | 0.659 | 0.077 | 0.000 | 23 | 0.48 m | 3.5 | 121 |
| tower 0.8 x 0.3 m | `scan_tower_mix` | 1-1.5x | 0.734 | 0.734 | 0.000 | 0.000 | 13 | 0.69 m | 3.0 | 118 |
| tower 0.8 x 0.3 m | `scan_tower_real` | 1x | 0.530 | 0.531 | 0.004 | 0.000 | 14 | 0.49 m | 3.5 | 120 |
| hiding spot (reference), 6-object pool | `scan_hs_pool6_mix` | 1-1.5x | 0.721 | 0.729 | 0.014 | 0.021 | 20 | 0.56 m | 2.1 | 121 |
| hiding spot (reference), 6-object pool | `scan_hs_pool6_real` | 1x | 0.618 | 0.624 | 0.013 | 0.004 | 29 | 0.55 m | 2.9 | 122 |

(6-object pool: cracker box, soup can, mug, banana, plate, wood block. The 30 s and 120 s reference runs coincide
because the best state came from the first run of the same seed. `--objective height` (greedy) on the scans
stops at 1-2 objects, 0.21-0.31 m (`scan_height_real*`): its look-ahead terms prefer a single tall box.)

Why `HS2`: in the reference target the chamber roof right of the shaft is a 0.24 m cantilever carrying 0.39 m of
material. Objects are dropped from above with their COM over their support, so an overhang can only grow by
corbelling, ~0.05-0.12 m per course with these objects; the builds reach the shaft wall only in the top courses
and leave a triangular void over the chamber (`scan_hs_mix_s1/silhouette.png`). With the chamber ending at
x = -0.03 (roof 0.11 m) two corbelled courses of 1.5x wood-block stretchers reach the shaft wall
(`scan_hs2_mix_s2/silhouette.png`), and shaft + chamber stay an open L.

Limits:

* Height. A tall wall of small objects sits near the 2 deg bar of `Scene.tilt_test`: an ideally bonded wall of
  real-size wood blocks measures 24-29 deg with 2 courses, 10.5 deg with 4 and 1.2 deg with 6 (0.55 m), where
  middle courses slide 2-6 mm at a 2 deg tilt (thresholds are 2 % of an object's size, ~4.7 mm here). Real-size
  builds stop at 0.45-0.55 m; 1-1.5x (fewer, taller courses) reaches 0.6-0.7 m. The per-step 3 deg check and the
  final verification (after a 5 s settle) disagree for the tallest states (search states at 0.77 IoU verified at
  1.1 deg), which is why several candidates are verified; the gap costs 0.03-0.1 IoU.
* Object count: these 1 m targets take 13-40 objects (a 1.5x wood block fills the most per object and dominates);
  50-200 objects needs larger (wider) targets, which was not tested.
* Rest poses only, dropped from above: no leaning, nothing slid under an overhang, so roofs over openings need
  objects long enough to span them or a corbel.

### Round-2 results (2026-12-03 afternoon; one seed each, all verified)

Hiding spot with the shorter chamber (`"chamber_x1": -0.03`), `--fit-target 5`. "74 scans" is every imported
scan except the chair, real size, 18 workers. "8 items" is a visitor-sized pool (shoe, cereal box, toy bear,
wood block, cracker box, sugar box, pudding box, can), 8 workers, copies scaled 1-1.5x unless noted.

| pool | budget | acceptance | IoU | objects | distinct | height | measured min tilt | build |
|---|---|---|---|---|---|---|---|---|
| 74 scans | 180 s | rest | 0.738 | 69 | 14 | 0.65 m | 0.67 deg | `scan_r2_all_f5_rest` (before the last fixes) |
| 74 scans | 180 s | rest | 0.712 | 59 | 16 | 0.63 m | 0.67 deg | `scan_r3_all_f5_rest` (final code) |
| 74 scans | 30 s | rest | 0.564 | 56 | 14 | 0.55 m | 0.67 deg | `scan_r2_all_f5_rest_30s` |
| 74 scans | 180 s | strict (3 / 2 deg) | 0.490 | 39 | 13 | 0.51 m | 3.02 deg | `scan_r2_all_f5_strict` |
| 74 scans | 180 s | low (1 / 1 deg) | 0.340 | 32 | 13 | 0.33 m | 1.35 deg | `scan_r2_all_f5_low` |
| 8 items | 60 s | rest | 0.525 | 33 | 8 | 0.67 m | 0.67 deg | `scan_r3_app8_f5_rest_mix` |
| 8 items, real size | 60 s | rest | 0.449 | 24 | 8 | 0.41 m | 0.44 deg | `scan_r3_app8_f5_rest_real` |
| 8 items, `--fit-target 4` | 60 s | rest | 0.536 | 22 | 7 | 0.52 m | 0.67 deg | `scan_r3_app8_f4_rest_mix` |
| 8 items, `--fit-target 8` | 60 s | rest | 0.380 | 58 | 7 | 0.86 m | 0.67 deg | `scan_r3_app8_f8_rest_mix` |
| 8 items | 60 s | strict | 0.395 | 23 | 6 | 0.42 m | 3.52 deg | `scan_r3_app8_f5_strict_mix` |
| 5 items (shoe, bear, mug, cracker box, soup can) | 60 s | rest | 0.517 | 29 | 5 | 0.64 m | 0.67 deg | `scan_r3_mix5_f5_rest_mix` |
| 16 phone scans, real size | 60 s | rest | 0.413 | 18 | 8 | 0.47 m | 0.67 deg | `scan_r2_ps_f5_rest_t60` |

- The round-2 goal (>= 40 objects and IoU >= 0.75 in 180 s) was not reached; 0.738 is the best.
- Any tilt bar stalls these builds at 0.35-0.5 m: walls of small loose items topple early. `rest` builds stand
  through the final settle but would move under a tilt of about 0.7 deg.
- Demo default (used by `stackgen/app.py`): `--accept rest`, target width = 5 x the pool's median item,
  copies scaled 1-1.5x. A 60 s build from a handful of items fills roughly the lower half of the outline.
- Not done: the height objective on scans (stops at 1-2 objects); more than one seed per row.

## 3D targets (volumes scored from every direction)

A target can be an occupancy volume instead of a side-view mask; the build is then scored and searched in 3D, so
it has to match the shape from the side, the front / back and above.

**Targets** (`stackgen/targets.py`). `Target.volume` is a bool array `[ix, iy, iz]` (z up), voxel centre =
`vorigin + (i + 0.5) x voxel`, `vorigin[2] = 0` (on the floor); `keep_volume` is an optional 3D keep-out. `mask` /
`keep_out` are derived by projection onto x-z (the front view, azimuth 0), so every 2D path (front IoU,
`silhouette.png`, `front.png`) still works. New: `is_volume`, `bbox3()`, `longest_horizontal`, `volume_m3`,
`from_volume(...)`; `scaled()` and save / load carry the volume. Builders (kwargs via `--target-args`):

| spec | what | default size |
|---|---|---|
| `stick_bug_3d` | capsule skeleton: body along x (`body_z` 0.28, `body_t` 0.12), head, 3 leg pairs (`leg_t` 0.10, feet at +-`leg_reach` 0.20 in y, fore / aft from `attach_x` to `feet_x`), 2 antennae forward and up (`antenna_len`, `antenna_t`, `antenna_deg`, `antenna_spread_deg`), `raised_front_legs`, `knees` (default: femur layer just under the body + vertical tibia column to the floor, so it can be built in courses; `false` = straight slanted legs) | 2.07 x 0.49 x 0.41 m, 37 L |
| `lying_figure` | a generic mannequin on its back (pictogram): head, torso, pelvis, arms slightly out (`arm_angle_deg`), legs slightly apart (`leg_angle_deg`), feet up, `bent_knees`; `length` 1.7, `limb_t` 0.12, `torso_w`, `torso_t` | 1.71 x 0.85 x 0.28 m, 82 L |
| `boxes_3d` | union of boxes (default an L-shaped block), optional keep-out boxes (test fixture) | 0.5 x 0.3 x 0.2 m |
| `mesh:<path>` | `volume_from_mesh(path, longest_m=1.6, thicken_m=0, up='y', yaw_deg=0, voxel=None)`: any trimesh-readable mesh / scene; `up` axis to z, then `yaw_deg` about z, scaled so the longest horizontal extent is `longest_m`, centred in x-y and dropped onto the floor; voxelised from dense surface samples, closed (dilate, fill holes, erode) and unioned with the surface, so open or non-watertight meshes still give a solid; `thicken_m` grows every surface by that distance (a thin limb ends up about 2 x `thicken_m` thick) | |

`--fit-target R` on a volume scales the whole volume so that its longest horizontal extent (x or y) =
R x the pool's median longest object side (the log line prints the factor and the new dimensions).

**Search** (volumes force `--strategy masonry`; everything else in masonry is unchanged). `planner.VoxelGrid`
pads the target voxels and turns a structure into voxels: a voxel is occupied when its centre is inside one of the
convex collision pieces of a placed object (a piece thinner than a voxel marks the voxel of its centroid).
Candidates are every rest pose x yaw of every asset, centred on a 3 cm grid (random phase per step) over the
target's footprint dilated by 6 cm, dropped onto the height map. Each is pre-scored per underside column of
the object against the true volume: target voxels it would fill (gain), its volume outside the target (charge
`--w-out3d` 0.5), target voxels trapped under it (`--w-void`), target above a non-flat top (`--w-top`), keep-out
(`--w-keep3d`), times the stability factor; low proposals first (courses bottom-up). Batches are settled in
MuJoCo as before and ranked by the change in J; restarts keep the best J. There is no size limit on a volume
(`--masonry-max-size-3d`, default off): long items are what make bodies and bridges.

**Metrics** (all from the verified final state, in `build.json` `final`): `iou_3d` (voxel IoU), `coverage_3d`,
`outside_3d`, `keep_out_3d`; `iou_views` = 8 azimuths (0, 45, ..., 315 deg around z, azimuth 0 = the front view,
camera along +y) each with its silhouette IoU, structure and target projected from the same voxels; `iou_top`
(straight down); `iou_mean_views` = mean of those 9. The front fields (`iou`, `coverage`, ...) are kept and are
azimuth 0 on the 2D grid. J = 0.5 `iou_3d` + 0.5 `iou_mean_views` - keep-out charge (`--w-views`).
`progress.json` gains `iou_3d` and `iou_mean_views` (extra keys only).

**Outputs** (in addition to the usual ones): `top.png` (orthographic, straight down), `turntable.gif` (36 frames,
480 x 360, textured, 10 deg apart, ~1 MB), `views.png` (azimuths 0 / 45 / 90 / 135 and top: structure silhouette
over target silhouette, the colours of `silhouette.png`), `target.png` (the volume from the front, the side and
above, depth-shaded).

**Colour preference** (masonry, 2D or 3D): `--prefer-color red` (or orange, yellow, green, cyan, blue, purple,
pink, or a hue in degrees) scores each item by the area fraction of its visual mesh (`scans/visual/<id>.npz`)
within 25 deg of that hue (saturation >= 0.35), and adds `--w-color` (1.0) x that fraction x target volume filled
to the proposal rank and to the batch value. It changes which items are chosen, not the geometry score.

```bash
SB22="scan_gso_clue_board_game_classic scan_gso_kanex_multisync_wireless_keyboard scan_gso_razer_blackwidow_ultimate_2014 \
 scan_gso_chefmate_8_frypan scan_ps_bread scan_gso_2_of_jenga_classic scan_gso_mens_striper_sneaker_in \
 scan_gso_mens_authentic_original_boat scan_gso_vans_cereal_honey_nut scan_gso_balderdash_game scan_gso_razer_naga_mmo_gaming \
 scan_wood_block scan_sugar_box scan_pudding_box scan_cracker_box scan_potted_meat_can scan_tomato_soup_can scan_foam_brick \
 scan_mustard_bottle scan_mug scan_ps_boot_can scan_ps_film_camera"
PS16="$(ls ../../data/stackgen/scans/*.npz | xargs -n1 basename | sed 's/.npz//' | grep scan_ps_ | grep -v chair)"
COMMON="--strategy masonry --accept rest --scale-min 1 --scale-max 1 --n-scales 1 --patience 4 --workers 16 --seed 1 --gif false"
$PY -m stackgen.planner --target stick_bug_3d --fit-target 7 --ids $SB22 $COMMON --time-budget 180 --name scan_3d_stickbug_sb22_rest180
$PY -m stackgen.planner --target mesh:../../data/stackgen/target_src/stick_bug_lowpoly_merrittfx.glb \
    --target-args '{"longest_m": 1.6, "thicken_m": 0.1, "up": "y", "yaw_deg": 90}' \
    --ids $SB22 $COMMON --time-budget 180 --name scan_3d_meshbug_sb22_rest180
$PY -m stackgen.planner --target lying_figure --fit-target 7 --ids $SB22 $COMMON --time-budget 180 --name scan_3d_lying_sb22_rest180
$PY -m stackgen.planner --target lying_figure --fit-target 7 --ids $PS16 $COMMON --time-budget 180 --name scan_3d_lying_ps16_rest180
$PY -m stackgen.planner --target lying_figure --fit-target 7 --ids $SB22 $COMMON --time-budget 60 --prefer-color red \
    --name scan_3d_lying_sb22_red_rest60
```

### 3D results (2026-12-03 evening; one seed each, all verified)

Pools, real size, 16 workers, seed 1, `--patience 4`:

- **SB22** (22 scans): 11 long or flat items for bodies and bridges (Clue board 0.50 m, Kanex keyboard 0.44, Razer
  keyboard 0.47, frying pan 0.36, bread, Jenga box, 2 shoes, cereal box, Balderdash box, Razer mouse) and 11 small
  ones for legs (wood block, sugar / pudding / cracker boxes, potted-meat and soup cans, foam brick, mustard,
  mug, boot can, film camera). The median longest side is 0.232 m.
- **PS16**: the 16 phone scans, median 0.184 m.

`--fit-target 7` sets the longest horizontal extent to 7 median items: 1.62 m for both targets on SB22, 1.29 m
for the lying figure on PS16.

The mesh bug is the CC-BY model "Low Poly Stick Bug" by merrittfx
(https://sketchfab.com/3d-models/045381e0227e4059bdc3678224e9334b), file
`data/stackgen/target_src/stick_bug_lowpoly_merrittfx.glb`. Attribution for every file in that folder is in
`target_src/sources.json`. It is built with `longest_m` 1.6, `up` y and `yaw_deg` 90 (body along x, head at +x).
`thicken_m` is 0.1, about half a median item, which gives 1.80 x 0.95 x 0.49 m and 200 L; at 0.06 it is 91 L.

Front is the 2D front IoU (azimuth 0). Side is azimuth 90. Opposite azimuths give mirror-image silhouettes, so
the 8 azimuths hold 4 distinct values.

| target | pool | budget | accept | iou_3d | mean views | front | side | top | objects | distinct | height | min tilt | build |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stick_bug_3d | SB22 | 60 s | rest | 0.347 | 0.574 | 0.476 | 0.621 | 0.419 | 18 | 9 | 0.28 m | 0.58 | `scan_3d_stickbug_sb22_rest60` |
| stick_bug_3d | SB22 | 180 s (142 s used) | rest | 0.347 | 0.574 | 0.476 | 0.621 | 0.419 | 18 | 9 | 0.28 m | 0.58 | `scan_3d_stickbug_sb22_rest180` |
| stick_bug_3d | SB22 | 60 s | strict | 0.305 | 0.520 | 0.439 | 0.524 | 0.407 | 17 | 9 | 0.29 m | 3.83 | `scan_3d_stickbug_sb22_strict60` |
| mesh: merrittfx bug | SB22 | 60 s | rest | 0.114 | 0.409 | 0.269 | 0.615 | 0.170 | 26 | 7 | 0.45 m | 0.52 | `scan_3d_meshbug_sb22_rest60` |
| mesh: merrittfx bug | SB22 | 180 s | rest | 0.186 | 0.520 | 0.378 | 0.695 | 0.295 | 38 | 11 | 0.49 m | 0.67 | `scan_3d_meshbug_sb22_rest180` |
| lying_figure | SB22 | 60 s | rest | 0.511 | 0.856 | 0.856 | 0.854 | 0.689 | 57 | 16 | 0.25 m | 0.67 | `scan_3d_lying_sb22_rest60` |
| lying_figure | SB22 | 180 s | rest | 0.544 | 0.860 | 0.867 | 0.878 | 0.709 | 62 | 15 | 0.24 m | 0.51 | `scan_3d_lying_sb22_rest180` |
| lying_figure | SB22 | 60 s | strict | 0.523 | 0.848 | 0.858 | 0.873 | 0.703 | 53 | 13 | 0.21 m | 3.42 | `scan_3d_lying_sb22_strict60` |
| lying_figure | PS16 | 60 s | rest | 0.400 | 0.791 | 0.776 | 0.835 | 0.629 | 15 | 7 | 0.18 m | 9.86 | `scan_3d_lying_ps16_rest60` |
| lying_figure | PS16 | 180 s (159 s used) | rest | 0.400 | 0.791 | 0.776 | 0.835 | 0.629 | 15 | 7 | 0.18 m | 9.86 | `scan_3d_lying_ps16_rest180` |
| lying_figure, `--prefer-color red` | SB22 | 60 s | rest | 0.533 | 0.852 | 0.877 | 0.869 | 0.709 | 59 | 12 | 0.26 m | 0.67 | `scan_3d_lying_sb22_red_rest60` |
| lying_figure, `--prefer-color red` | PS16 | 60 s | rest | 0.403 | 0.784 | 0.799 | 0.854 | 0.640 | 15 | 6 | 0.18 m | 9.86 | `scan_3d_lying_ps16_red_rest60` |

- The 60 s and 180 s rows are equal for the stick bug and for PS16: the best restart came in the first minute.
- Earlier stick-bug target variants, 60 s on SB22:
  - femurs at body height: 0.312 (`scan_3d_dev_sb_rest60_r7`);
  - the same at the native 2.07 m: 0.252 (`scan_3d_dev_sb_rest60c`);
  - `keep_under` true: 0.245 (`scan_3d_dev_sb_keep`, 4 workers).
- `--prefer-color red` raises the red share of the lying figure on SB22 from 0.14 to 0.19 (by box volume:
  10 foam bricks, 5 pudding boxes, 5 mugs, 4 cracker boxes). `--w-color 5` gives 0.19 too
  (`scan_3d_lying_sb22_red5_rest60`). The pool has few red items, all small, and the best restart is chosen on
  geometry, so the figure does not come out red.

What the pictures show (`front.png`, `top.png`, `views.png`, `turntable.gif`):

- **Lying figure, SB22.**
  - From above it reads as a person lying spread out: a head of two upright wood blocks and cans, a torso of
    board-game and cereal boxes, two legs as rows of boxes and cans, and two arms as wood blocks set out from the
    torso. The arms do not touch the shoulders.
  - From the feet end (turntable) the two legs are visible apart.
  - From the side it is a low, uneven wall 0.25 m high with a bump at each end (the raised feet and the head).
    The target itself is only 0.27 m high, so this view says little.
  - It stands under strict acceptance too (3.4 deg).
- **Lying figure, PS16.** One layer on the floor, nothing stacked.
  - From above or from the feet end it reads well: a plush frog for the head, two cabbages for the torso, boots
    and lamps for the arms, two sneakers for the legs, apples in the gaps.
  - From the side it is a row of objects.
- **stick_bug_3d.** From above it reads as a body line with six feet, faintly an insect.
  - The six feet are cans, foam bricks, mugs and mustard bottles.
  - The body is a broken line: Jenga boxes, a shoe and pudding boxes on three wood blocks standing on end under
    the body axis, which are posts that are not in the target.
  - From the side or the front it looks like posts with a beam, not legs.
  - Missing: the femurs (no item spans from a foot column to the body), tail, head and antennae.
  - The final best build uses no long item. In the variant with femurs at body height
    (`scan_3d_dev_sb_rest60_r7`), the Clue board and a keyboard made a table top over the hind legs.
- **Mesh bug.** It does not read as the bug from any side.
  - The hind half is a table of wood-block posts with a Clue / cereal / Balderdash top and boxes on it.
  - The front leg is a lone column; the front half (body, head, raised forelegs) is empty.
  - The model's body hangs 0.15-0.2 m above the floor on angled legs, so every course above the legs needs
    support that is not in the target, and runs stop at 20-38 objects.

Limits:

- **Bridges.** Stacking without a support lookahead cannot build a body that spans between legs. A body item
  needs the pair of columns under both of its ends finished to the same height first. The greedy courses build
  the columns one at a time, to different heights, and then prefer posts under the body (which fill target
  above them) to waiting for matched columns. A keep-out under the body (`keep_under`) removes the posts but
  leaves the body unbuilt.
- **Cantilevers.** Antennae, the tail and the raised forelegs are not built. Objects are dropped from above with
  their centre of mass over their support, so a cantilever grows at most by corbelling. With gravity off they
  can be built; see "Gravity off: arranged builds" below.
- **Low shapes.** The lying figure is low and on the floor, so it is a mosaic more than a stack. Its 3D IoU is
  limited by the gaps between items and by the rounded limb ends.
- **Metrics.** `iou_3d` counts a voxel as filled when its centre is inside a collision piece, so scanned items
  with rounded or hollow pieces count a little short. The 8 azimuths are 4 distinct silhouettes.
- **Mesh targets.** Use a model that stands on its own parts. A floating body needs scaffolding that the score
  charges as outside material.

## Gravity off: arranged builds

Gravity is an option. `--gravity on` is the default and is everything above: really stacked, checked in physics.
`--gravity off` arranges copies of the pool's items in space so that they match the shape. Nothing has to stand.

```bash
# the same command as a gravity-on build, plus --gravity off
python -m stackgen.planner --gravity off --target stick_bug_3d --fit-target 7 --ids $SB22 \
  --accept rest --scale-min 1 --scale-max 1 --n-scales 1 --patience 4 --seed 1 --workers 8 --time-budget 180
```

**What changes.** Objects keep exactly the pose they are given. There is no drop, no settling, no support and no
tilt test. They may float, overhang and bridge. Two rules stay hard: objects do not overlap, and nothing goes
below the floor.

**Its own strategy.** Masonry lays courses from the floor up and checks every batch under gravity, so it makes
no sense here. Gravity off is the strategy `arrange`. `--gravity off` selects it for every target and pool (a
`--strategy` given with it is ignored, with a note in the log). `--strategy arrange` turns gravity off.
`--objective height` with gravity off is refused: "as tall as possible" needs gravity.

**Orientations** (`compute_views_arrange`, cached in `builds/_cache/views_arrange/<id>@3d.pkl` or `@2d.pkl`):

- Every stable rest pose (up to 8) at several yaws. 3D targets: 8 yaws, 45 deg apart, starting from the
  min-area footprint rectangle. Outline targets: 4 yaws.
- Outline targets also turn each of those about the viewing axis (y), 12 steps of 15 deg, so a box can lie
  along a slanted leg.
- 3D targets also put the item's long principal axis along each of 25 directions (8 azimuths x elevations 0,
  30 and 60 deg, plus vertical), with 4 turns about that axis (0, 45, 90, 135 deg).
- Poses that look the same from the front, the side and above (symmetry) are kept once. The 22-item scan pool
  has 2638 orientations for 3D targets (2000 aligned, 638 rest poses x yaws).

**Search, per step.**

1. Anchors: 160 points in the target that is not yet covered. Half are uniform. Half are weighted by the squared
   distance to the edge of the uncovered region, so they sit in the middle of large empty parts. Each anchor gets
   the main direction of the uncovered target within 0.6 median items around it.
2. Each anchor also gets the run of uncovered target through it along x, y and z (it ends at the target's edge or
   at a placed item). Most proposals put the item's box edge on one end of that run, so items pack against the
   edge and against each other. The rest are centred on the anchor.
3. Pre-score in the worker pool, like masonry without the support terms. 3D: per item column, target volume
   filled minus volume outside the target minus keep-out (`--w-fill3d`, `--w-out3d`, `--w-keep3d`). Outline
   targets: the front-silhouette gain (+inside, -outside, --keep-out, the hard keep-out cap). A proposal whose
   columns overlap placed items by more than 3 % of its volume is dropped. A long item (long side >= 1.5 x the
   middle one) is only tried where the empty region is not long, or is long within 30 deg of the item's axis.
   2400 (orientation, scale) pairs per step, a random subset.
4. Up to 16 proposals are picked in rank order, each re-scored against the ones picked before it.
5. Exact check in MuJoCo, in a scene with zero gravity: each new item is pushed (translation only) away from
   the items already accepted and from the floor until every pair of collision pieces is at least 1 mm apart
   (`mujoco.mj_geomDistance`). It is dropped if that takes more than 2.5 cm.
6. Survivors are added one at a time while J rises. J is the same objective as gravity on: 2D silhouette score
   with keep-out, or 3D `0.5 x iou_3d + 0.5 x iou_mean_views - keep-out`.

The pool rules are the same: copy cap (raised when it stalls a run, as in masonry), size limit, `--fit-target`,
the scale range, colour preference. A run stops after `--patience` steps without an addition. Fresh runs follow
(at most `--masonry-restarts`) until 85 % of the time budget. The rest is an improvement pass on the best run:
objects whose removal raises J are removed, then the run is refilled. Then, until the budget ends: clear a region
(one random object and its neighbours within 1.5 median items, at most a quarter of the objects), refill it, and
keep the result if J rose. The log line says how many of these were kept. Measured on the lying figure with the
8-item pool at 60 s: J 0.738 with 15 % for the improvement pass, 0.743 with 50 % (one seed each; development runs, not kept). Steps with scans
are fast (0.2 to 0.6 s; nothing settles), so the time saved by not simulating goes into fresh runs (3 to 21 per
build in the results below) and the improvement pass.

**Checked.** `verify_arranged` builds the final poses in MuJoCo with zero gravity and requires:

- no contact deeper than 2 mm (`--arrange-pen-tol`; the search keeps 1 mm gaps, so there are normally none);
- no hull point below z = -2 mm;
- 1 s of simulation without gravity in which no object moves more than 1 mm.

Objects that fail are removed (the later one of an overlapping pair) and the rest is checked again.
`build.json` has `"gravity": "off"`, `verify.max_penetration_m`, `verify.min_z_m`, `verify.max_move_m`,
`verify.n_contacts`, and the number removed in `verify.objects_removed_by_rollback`. The tilt fields
(`final.min_tilt_deg`, `tilt_deg`, `tilt_mode`, `tilt_azimuth_deg`) are null, `parents` are empty and there is
no `tilt.png`. Every other output file is written. `progress.json` has `"gravity": "off"` and
`min_tilt_deg: null`. `build.gif` shows the items appearing in placement order at their final poses.
`stackgen.place_plan` refuses a gravity-off build with a clear message and exit status 2: no arm can place
floating items.

Flags: `--gravity on|off`, `--arrange-batch` (16), `--arrange-anchors` (160), `--arrange-views` (2400),
`--arrange-clearance` (0.001 m), `--arrange-pen-tol` (0.002 m), `--arrange-max-push` (0.025 m),
`--arrange-coll-tol` (0.03), `--arrange-improve` (0.15).

### Gravity off: results (2026-12-03; one seed each, 8 workers, same pool and budget for on and off)

Commands: `scan_grav_*` use the 3D settings above (`--accept rest --scale-min 1 --scale-max 1 --n-scales 1
--patience 4 --seed 1`, `--fit-target 7` for the built-in 3D shapes, the mesh arguments above for the model
bug) with `--workers 8 --gif true`, and `--gravity on --strategy masonry` or `--gravity off`. The 8 items are the
page's demo pool (`scan_u_my_shoe scan_u_cereal_box scan_u_stacking_bear scan_wood_block scan_cracker_box
scan_sugar_box scan_pudding_box scan_ps_boot_can`), the 22 items `$SB22` above. The hiding spot uses the HS2
command of the masonry section (`--fit-target 5`, scale 1 to 1.5, 60 s). The PartNet rows: `--target stick_bug
--categories Table --pool 200 --seed 7 --max-objects 30 --assets-per-step 80 --k 64 --patience 5
--tilt-reserve 4 --y-layers 1 --time-budget 180` (greedy with gravity on). The gravity-on rows were re-run with
8 workers, so they differ a little from the 16-worker rows in the 3D results. "checked" is the final check of
each mode (gravity on: >= 5 s settle; gravity off: the three rules above). Every build passed it with nothing
removed; every gravity-off build had no contact at all (max penetration 0.00 mm, nothing moved).

| target, pool | gravity | build | objects | 3D match | mean views | front IoU | checked | min tilt | search s | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| lying figure (3D), 8 items | on | `scan_grav_lying_app8_on60` | 34 | 0.500 | 0.819 | 0.823 | yes | 1.6 | 59 | 67 |
| lying figure (3D), 8 items | off | `scan_grav_lying_app8_off60` | 30 | 0.596 | 0.880 | 0.899 | yes | - | 60 | 62 |
| lying figure (3D), 8 items | on | `scan_grav_lying_app8_on180` | 39 | 0.523 | 0.835 | 0.869 | yes | 1.5 | 168 | 176 |
| lying figure (3D), 8 items | off | `scan_grav_lying_app8_off180` | 39 | 0.615 | 0.879 | 0.877 | yes | - | 180 | 182 |
| lying figure (3D), 22 items | on | `scan_grav_lying_sb22_on60` | 58 | 0.523 | 0.846 | 0.853 | yes | 0.0 | 60 | 70 |
| lying figure (3D), 22 items | off | `scan_grav_lying_sb22_off60` | 51 | 0.624 | 0.870 | 0.869 | yes | - | 60 | 64 |
| lying figure (3D), 22 items | on | `scan_grav_lying_sb22_on180` | 61 | 0.540 | 0.874 | 0.874 | yes | 0.7 | 181 | 193 |
| lying figure (3D), 22 items | off | `scan_grav_lying_sb22_off180` | 51 | 0.641 | 0.889 | 0.895 | yes | - | 181 | 184 |
| stick bug (3D skeleton), 22 items | on | `scan_grav_stickbug_sb22_on180` | 16 | 0.346 | 0.564 | 0.442 | yes | 0.4 | 129 | 136 |
| stick bug (3D skeleton), 22 items | off | `scan_grav_stickbug_sb22_off180` | 21 | 0.626 | 0.848 | 0.805 | yes | - | 180 | 183 |
| stick bug (3D model), 22 items | on | `scan_grav_meshbug_sb22_on180` | 35 | 0.220 | 0.544 | 0.397 | yes | 0.7 | 180 | 189 |
| stick bug (3D model), 22 items | off | `scan_grav_meshbug_sb22_off180` | 142 | 0.651 | 0.903 | 0.883 | yes | - | 180 | 186 |
| hiding spot (2D), 8 items | on | `scan_grav_hiding_app8_on60` | 33 | - | - | 0.525 | yes | 0.7 | 60 | 72 |
| hiding spot (2D), 8 items | off | `scan_grav_hiding_app8_off60` | 63 | - | - | 0.965 | yes | - | 60 | 66 |
| stick bug (2D), 200 PartNet tables | on | `grav_stickbug_tables_on180` | 12 | - | - | 0.623 | yes | 11.2 | 173 | 177 |
| stick bug (2D), 200 PartNet tables | off | `grav_stickbug_tables_off180` | 24 | - | - | 0.692 | yes | - | 182 | 268 |

Pictures (all under `data/stackgen/builds/`):

- `scan_grav_stickbug_sb22_off180/top.png`, `front.png`, `final.png`, `turntable.gif`: the best stick bug. From
  the side it is a long body (jenga sets and a wood block) held up at about 0.25 m on three posts (mustard
  bottles, a sugar box), with two baguettes as antennae pointing forward and up. From above it is a long body
  with legs out to both sides and two antennae: it reads as a stick bug. The turntable reads as a bug from the
  sides; end-on it is a compact bundle. The legs are short stubs, not long thin stick-bug legs, and one side's
  legs are a game box and jenga stacks lying flat.
- `scan_grav_stickbug_sb22_on180/top.png`: the same pool with gravity on: a jenga cross on the floor and
  items scattered where the legs are. It does not read as a bug.
- `scan_grav_meshbug_sb22_off180/top.png`, `front.png`: the model bug, 142 items. The highest numbers of the
  table, but the thickened model is itself a fat blob: from above it is a long body with leg stubs, from the
  side a floating slab. It reads as "bug-shaped pile" more than as a stick bug.
- `scan_grav_hiding_app8_off60/silhouette.png`, `final.png`: the hiding spot from the front is almost exact
  (0.965), with the shaft and the crawl space empty. From the 3/4 view the items float at different depths:
  only the front outline is scored.
- `grav_stickbug_tables_off180/silhouette.png`, `final.png`: PartNet furniture. The three A-frame legs are
  chairs and tables turned on their side, the body is a row of table tops in the air, the antennae are two
  tables tilted up.
- `scan_grav_lying_sb22_off180/views.png`: the lying figure; gravity off adds about 0.1 of 3D match. It is a low
  shape, so most of the gain is from free orientations and from items that do not have to rest on the floor.

Findings:

- Gravity off matches better everywhere, most for shapes that cannot stand: stick bug 0.35 -> 0.63 (3D match)
  and 0.56 -> 0.85 (mean views), model bug 0.22 -> 0.65, hiding spot 0.53 -> 0.97 (front). On the lying figure
  it adds 0.08 to 0.10 of 3D match. With PartNet tables it adds less (front 0.62 -> 0.69): the greedy gravity-on
  build is already good there, and each step of the arranged search is slower (1.5 to 3 s) with 35592
  orientations for 200 tables (84 s to compute once, cached after that, not counted in the budget).
- More time helps little: the stick bug at 60 s (a development run, not kept) already had 3D match 0.623 against 0.626
  at 180 s. A run takes 3 to 10 s, so 60 s already samples 7 to 10 runs.
- The improvement pass rarely helps: per build 2 to 14 region rebuilds, 0 or 1 kept, + 0.000 to + 0.007 of J.
- Gravity-off builds use fewer items than gravity-on ones on the lying figure (no support items are needed) but
  many more on the model bug (142: the search fills the whole fat volume, in the air).

Limits:

- The search places items one batch at a time and only removes them in the improvement pass, so an early poor
  item stays. Long thin target parts (stick-bug legs) get short items or stacks, because an item must fit the
  local part within 30 deg and the pool has few long thin items.
- Outline targets score only the front. Items float at any depth within the slab, so the 3/4 view looks loose.
- `--objective height` has no gravity-off version.
- Gravity-off builds cannot be built by an arm: `place_plan` refuses them.

## Part retrieval (`stackgen/parts.py`, stick bug)

The greedy planner fills the bug with a row of tables. `parts.py` instead splits the skeleton target into parts
(three inverted-V leg pairs, the body beam, the antennae V) and, for each part, scores every view (asset x stable
rest pose, *including low-probability ones* such as a laptop standing as a tent, x 3 yaws) of a pre-filtered
pool (`geom/summary.parquet`: Laptop/Lamp/Chair/Faucet/... for legs, long Door/Lamp/Bed/... for the body,
thin Lamp/Faucet/Earphone/... for the antennae) by the IoU of its side silhouette, scaled 0.3-3x and aligned to
the part's bbox (material on other parts of the target neutral, keep-out penalised). Filters: a leg may not
reach above the body line and must be >= 0.3 m deep (to carry the body); `--body-depth`/`--body-thick` cap the
body's depth/height (a thin slab around the view plane); antenna objects must be line-like (silhouette fill
<= 0.3 of their bbox). Assembly in physics, every object centred on y = 0: legs (the same object for all three
if it settles), then the body (must rest on >= 2 legs; candidates fitted to the body alone and to
body + antennae), then the antennae (on the head end, centre of mass over the body; optional floor-standing
candidates with `--floor-antennae`). Each placement settles the top 16-48 candidates in parallel, rejects any
that move earlier objects, and keeps the best realised part fit that passes the 2 deg tilt bar; the final
state is verified exactly like `planner.py` (>= 5 s settle, 8-direction tilt, rollback) and rendered with the
same outputs. Views with all rest poses are cached in `builds/_cache/views_allposes/`.

The target had to be adapted to the parts that exist: laptop tents are ~45 deg A-frames about 0.55 m high at
2.4-3x scale and ~1 m wide at the foot, so the legs are 40 deg from vertical (was 14), the body sits at 0.56 m
(was 0.70) and the bug is 3.4-3.6 m long (was 2.4) so the three tents do not collide. The IoUs above are against
that adapted target (`target.png` in each build); against the original 2.4 m target they are not comparable
(0.15 / 0.07). Best: `stick_bug_parts_v18` = three identical laptop tents (Laptop 11402 at 2.4x), a lamp tube with
a pointed end as body + head (Lamp 15922 at 1.33x), a chair frame resting on the head and angled up-forward as
a stand-in for the antennae; `stick_bug_parts_v19` = the same legs under a thin gooseneck lamp, no antennae.
Antennae are the weak part: no thin object found balances on a 4-15 cm body end and reaches forward-up (most
candidates slide off; `--floor-antennae` finds only floor lamps standing in front of the head). Other kept
attempts: `_v5` (door-plank body: a table from 3/4 view), `_v8` (pole body, 30 deg legs, no antennae), `_v13`
(v18 on the 30 deg target), `_v16` (arc lamp: a curled neck instead of antennae).
