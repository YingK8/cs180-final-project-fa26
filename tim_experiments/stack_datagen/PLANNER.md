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
$PY tests/test_planner.py                                # ~15 s, synthetic fixtures (4 workers)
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
| `build.gif` | objects appearing one by one (each dropped from its intended pose), orthographic camera facing the view plane |
| `tilt.png` | polar plot of the critical tilt angle per direction (0 deg = +x, 90 deg = +y away from the camera) |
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
build order (<= 4). The 8-direction tilt test is then re-run at finer resolution (1.4 deg brackets, the search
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
