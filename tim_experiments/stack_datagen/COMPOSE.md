# Composition library (`stackgen/compose.py`)

Offline search over how a pool of objects stacks. Placements are kept only if they survive perturbation, and they
are grown into multi-object units (columns, bridges, rows, nests). A planner can place these units whole.

```
cd tim_experiments/stack_datagen
MUJOCO_GL=egl ../../.venv/bin/python -W ignore -m stackgen.compose --ids scan_wood_block scan_cracker_box ... \
    --name app8 --budget 120 --workers 12                    # new library
... -m stackgen.compose --ids <same ids> --name app8 --budget 600 --resume    # extend the same library to 600 s
... -m stackgen.compose --report data/stackgen/compose/app8  # rebuild library files, tables and pictures only
python tests/test_compose.py                                 # 8 tests, ~1.5 min, 2 worker processes
```

Other flags:
- `--ids-file`, `--max-objects 6`, `--scales 1.0`;
- `--pair-frac` (budget share of the pairwise stage, default 0.45);
- `--sources guided aligned placer random nest`;
- `--kinds single pair column bridge row nest`;
- `--n-trials 12`, `--screen-rounds 3`, `--max-base-views 3`, `--max-tests-per-cell 4`, `--n-screen 2`;
- `--seed`, `--no-render`.

## API

```python
from stackgen import compose as C
lib = C.build_library(ids, budget_s=120, workers=8, max_objects=6, scales=(1.0,), out=None, log=print,
                      name=None, resume=True, render=True, **config_overrides)   # -> Library
lib = C.Library.load('data/stackgen/compose/app8')   # or a library.json path, or the ids list (default hash name)
lib.compositions                  # [Composition] (dicts with attribute access), see the record below
lib.by_kind('bridge'); lib.best('column', n=10); lib.get(comp_id)
lib.pair_matrix                   # dict of N x N arrays, [a, b] = item a placed ON item b (row = top, column = base)
C.instantiate(comp, world_pose7, scale=1.0)   # -> [(asset_id, pose7, scale_mult)] in support order
C.verify(comp, world_pose7=IDENT7, scale=1.0) # re-simulate: dict(ok, rested, max_disp_m, moved, relation_ok,
                                              #   relation, tilt_min_deg, tilt_dirs_deg)
C.test_placement([(asset, pose7, scale), ...], parents=None, **config)  # run any hand-made placement through the
                                              #   stacked rule + perturbation protocol (used by the tests)
```

### `instantiate`

- `world_pose7` maps the composition frame to the world. Use a yaw about z plus a translation, with z = 0 for the
  floor.
- `scale` scales all positions about the origin and multiplies every object's scale.
- **Poses are stored at scale 1.** Uniform scaling preserves static stability, because all masses scale together;
  `verify(comp, W, scale=1.5)` passes in the tests. The perturbation sizes and absolute tolerances do not scale, so
  `robustness` is only exact at the stored scale.
- To build at another scale with exact numbers, build a library with `--scales 0.8 1.0`. Items are keyed by
  `asset@scale`.

### Storage

Libraries are written to `data/stackgen/compose/<name or lib_<md5(ids, scales)>>/`. All files are written atomically
(tmp + `os.replace`).

| file | contents |
|---|---|
| `library.json` | `meta` (ids, config, protocol, stats, asset mtimes), `pair_matrix`, `compositions` |
| `library.npz` | packed silhouette masks, keyed `<comp id>/front`, `<comp id>/side` |
| `state.pkl` | the resumable search state |
| `progress.json` | updated every ~3 s: `status`, `elapsed_s`, `budget_s`, `n_pairs_total`, `n_pairs_screened`, `n_pairs_tested`, `n_robust_pairs`, `n_pair_trials`, `n_stacked`, `n_placements_tested`, `n_robust_placements`, `n_compositions` (by kind), `tallest_column_m`, `widest_opening_m`, `sims_per_s`, `message` |
| `trials.parquet` | one row per pairwise screening trial: top, base, base_view, round, source, top_view(_req), outcome, height, below_rim, cluster, tested, robust |
| `report.md` | the tables below |
| pictures | `pair_matrix.png`, `pair_matrix_thumbs.png` (N ≤ 20), `contact_<kind>.png`, `contact_tallest.png`, `contact_tallest_tilt2.png` (≥ 3 objects, tilt ≥ 2°), `contact_bridges.png` (largest opening w × h, tilt ≥ 2°). Each sheet takes one unit per object sequence before repeating a sequence. |

**Resume.**
- The cache key is the sorted item list (asset ids × scales). Each asset file's mtime is stored with it.
- On `--resume`, any asset whose file changed has its views, cells, trials, clusters and compositions dropped and
  redone. Everything else is kept.
- `budget_s` is the cumulative search time of the library. `--budget 600 --resume` after a 120 s run therefore
  searches about 480 s more.
- Geometry comes from `data/stackgen/geom` when that cache is newer than the asset (read only). Otherwise it is
  computed once into `data/stackgen/compose/_geom/`.

### Composition record

| field | contents |
|---|---|
| `id` | `<kind[:3]>-<md5[:10]>` (stable for the same arrangement) |
| `kind` | `single`, `pair`, `column`, `bridge`, `row` or `nest` |
| `objects` | `[{asset_id, scale, pose, parents, view, source}]` in support order. `pose` is a pose7 (x y z qw qx qy qz) in the **composition frame**: floor at z = 0, origin at the centre of the footprint AABB, long side of the min-area rectangle along x (bridges and rows: the span axis is x). `parents` are indices of the objects carrying at least 20% of this object's weight; -1 is the floor. `view` is the rest-view index of the item; `source` is the proposal source of that step. |
| `n`, `size`, `aabb`, `height` | number of objects, AABB extents, `[lo, hi]` and its top (m) |
| `footprint`, `support_polygon` | convex hull of everything in xy, and of the floor contacts |
| `mass` | kg |
| `top` | the highest flat reachable plateau `{height, area, inradius, polygon, lo, hi, obj}`, or None if the top is not flat. This is where the next unit can go. |
| `opening` (bridges) | `{width, height, x0, x1, axis:'x'}`: clear width between the supports and the height under the spanner |
| `silhouettes` | `{front: view (0,1,0), side: view (-1,0,0)}`, each `{mask (64×64 bool), origin, pixel_size, u, v}`, following the `geometry.silhouette` convention |
| `robustness` | `{survive_frac, n_trials, n_survive, robust, pose_spread_m, tilt_min_deg, tilt_dirs_deg[8], tolerance_m, tolerance_dirs_m, tolerance_obj, static0, verify_disp_m, n_jitter(_ok), n_kick(_ok), n_tilt(_ok), fail_reasons, parents, wall_s}` |
| `source` | per object |
| `meta` | cluster ids, sources, nest steps, recipe |
| `identical` | all objects are the same item |

## Pipeline

1. **Rest views.** Up to 6 stable rest poses per item, from `geometry.stable_poses`, with probability ≥ 2% or
   upright.
   - Each is put at its canonical yaw (min-area rectangle of the shadow, long side on x) and settled alone on the
     floor.
   - It is kept if it rests within 8° and max(1 cm, 5% of the diagonal) of the geometric pose.
   - Symmetric duplicates are dropped (same up vector, or the same extents and COM height).
   - Each kept view records its alone tilt margin and its top patch.
   - The 3 most probable views are also used as bases. ALL74 uses 2.
2. **Pairwise screening.** Every ordered pair, including A on A, is crossed with every base view. Each such
   (top, base view) is a "cell", and it is visited round by round, so that all pairs get round 1 before any get
   round 2.
   - Within a round the cells run in a fixed random order, so a round cut short by the budget is still a uniform
     sample of the pairs.
   - Each source proposes `n_screen = 2` samples per round.
   - Every cell gets 3 rounds (the source comparison uses these), then more while the pairwise budget lasts, up to
     10.
   - **guided**: gen_pairs' guided mode. A patch is drawn with weight sqrt(area) × (0.25 + fit), and the top is
     placed anywhere on it.
   - **aligned**: centred on a patch, edges aligned (yaw 0/90/180/270° relative to the base), ≥ 50% support.
   - **placer**: the learned `Placer` (`runs/fm2`, PartNet-trained flow matching). It is batched on the GPU with
     stability conditioning 25 and guidance 2, and dropped as in eval_placement (+4 mm, then de-penetrated).
   - **random**: a random rest view, random yaw, xy uniform over 1.15 × the base AABB.
   - **nest**: gen_pairs' nest mode, into a cavity patch. Only for bases with cavities.

   Each sample is simulated (settle ≤ 4 s, +2 s creep) and labelled with **gen_pairs' definition of stacked**:
   - the top is carried by the base (> 5% of its weight), with load fraction 0.5-1.5;
   - no floor contact, and the lowest point is > 1 mm;
   - the base moved ≤ clip(3% bbox diagonal, 5 mm, 3 cm) and ≤ 5°;
   - penetration ≤ 5 mm.

   Stacked results are clustered by pose relative to the base (1 cm / 12°). Each cluster is one distinct
   placement.
3. **Perturbation test** for the largest clusters of each cell: up to 4 per cell (2 in ALL74), round-robin over the
   cells. Once screening is complete (10 rounds), the per-cell cap grows by 2 while untested clusters remain. See the protocol below. A robust placement becomes a `pair`. It becomes a `nest` if the top sits over a
   cavity patch and its lowest point is > max(1 cm, 20% of its height) below the base's top.
4. **Compositions.** After `pair_frac` of the budget, or once the pairwise work is exhausted, three generators share
   the workers by deficit round-robin with weights chain 0.5, bridge 0.25, row 0.25. Every candidate is built in
   simulation from its start poses, must pass the n-object stacked rule (gen_towers' acceptance), and then gets the
   full perturbation protocol as a whole.
   - **Chains (columns and nests)**: best-first beam search.
     - The frontier is robust pairs and columns scored by robustness.
     - A unit is extended by stacking, on its top object, any robust relation (A on B) whose base is that object in
       the same rest view. The relative pose is reused, which gives repeated placements.
     - Beam 24 per level, branch 4. Identical-object chains (stacks of the same item) are tried first.
     - Units whose top carries nothing robust do not use a beam slot.
     - When the frontier runs dry the beam widens by 24, admitting the next best unexpanded units, so a bigger
       budget keeps growing columns.
     - This continues up to `max_objects`.
     - The kind is `nest` if any step was a nest step, otherwise `column`.
   - **Bridges.**
     - Supports: twin robust units of equal height, either two copies of a single (alone tilt ≥ 5°, top patch
       ≥ 9 cm²) or two copies of a pair/column with a flat top. Mixed pairs of different singles of equal height
       (± 4 mm) are also used.
     - The twin supports are mirrored about x = 0 at a gap of 0.2 / 0.35 / 0.5 / 0.65 × the spanner length.
     - The spanner is any robust single view ≥ 6 cm long and flat (height ≤ 0.6 × length) lying across both, with a bearing of ≥ max(1.5 cm, 12% of its
       length) on each side.
     - Accepted only if both supports carry ≥ 15% of the spanner's weight and the opening is ≥ 5 mm wide.
   - **Rows / running bond.**
     - Course 1 is 2-3 identical singles (robust alone, alone tilt ≥ 5°), or two different ones of equal height,
       abutting along x with 1.5 mm gaps.
     - Floor-only rows (patterns (2) and (3)) are the abutments.
     - Course 2 is caps centred over each joint, the masonry half-offset. Course 3 is caps over the course-2 joints.
     - Patterns are (2), (3), (2,1), (3,2) and (3,2,1). Caps are 0.6-2.2 × the brick length and must be carried by
       both bricks below (≥ 15% of their weight each).

## Perturbation protocol and thresholds (exact)

Every candidate (pair or composition) goes through these steps, all in MuJoCo through `stackgen.sim`.
The defaults are listed in `Config`.

**0. Verify.** Re-settle the stored state for 2 s.
- The candidate must rest, and every object must move ≤ clip(3% diagonal, 5 mm, 3 cm) and ≤ 5°.
- This defines the reference poses and the reference support relation: per object, the set of parents carrying
  ≥ 20% of its weight (-1 = floor) and its primary parent.

**1. Tilt test.** `Scene.tilt_test(n_dirs=8, max_deg=30, iters=5)`, a resolution of 0.94°.
- `tilt_min_deg` is the minimum over the 8 directions, and `tilt_dirs_deg[8]` gives each direction.
- 30 means ≥ 30°.
- A state that does not hold at 0° gets tilt 0.

**2. N = 12 perturbed re-runs.** Each starts from the reference poses: 8 jitter, 2 kick and 2 tilt trials,
interleaved. The jitter trials are applied to every object that does not rest on the floor, or to every object if
none qualifies.

| trial | perturbation |
|---|---|
| jitter: translation | xy noise of N(0, σ) per axis, with σ = max(5 mm, 3% of the object's bbox diagonal) |
| jitter: rotation | about the object's COM: yaw N(0, 10°), tilt N(0, 3°) about a random horizontal axis |
| jitter: drop | the object is lifted 3 mm + U(0, 7 mm). Lifts are cumulative up the support chain, so the top of a 6-column starts ~5 × 6.5 mm higher. Then everything is de-penetrated (lifted out of any overlap > 1 mm). |
| kick (base nudge) | every floor object gets a horizontal velocity of 0.05 m/s, all in the same random direction |
| tilt (base nudge) | gravity is tilted 4° toward a random azimuth for 0.25 s, then restored |

Each trial then settles (≤ 4 s + creep).

**3. Survive.** A trial survives if all of these hold:
- it rested;
- **the same major support relation** for every object (the same parent sets at 20% of weight);
- penetration ≤ 5 mm;
- every object's pose relative to its primary parent is within max(2 cm, 15% of its bbox diagonal), with the up
  vector within 10° and yaw within 30°.

Floor objects are measured relative to object 0, and object 0 by its up vector only. A unit may slide on the floor
as a whole.

**4. Robust.** survive_frac ≥ 0.75 over all 12 trials, i.e. at most 3 failures.
- The test stops at the 4th failure. Such a candidate is not robust, and its survive_frac counts only the trials
  run.
- `pose_spread_m` is the RMS over surviving trials of the largest relative position deviation.

**5. Basin.** Robust candidates only, for the last-placed object.
- In 6 horizontal directions with a random phase, the start of the object (and of everything it carries) is offset
  along a ladder: 5, 10, 20, 40, 80 and 160 mm, up to half the sum of its and its parent's diagonals.
- The object is lifted 3 mm, de-penetrated and settled. An offset succeeds if the object ends on the same parents
  and nothing else moved beyond the base-move threshold. The final pose may differ.
- After the first failure there are 2 bisection steps.
- `tolerance_m` is the minimum over directions: how far off a robot may put it and still get this support relation.
  `tolerance_dirs_m` gives each direction.

All randomness is seeded per task, so results are reproducible for the same config and order.

## Results (2026-12-03, local, 10 worker processes)

### Libraries

All are in `data/stackgen/compose/`.

| library | pool | budget |
|---|---|---|
| `app8_b120` | APP8 | 120 s |
| `app8_b600` | the same library resumed to 600 s | 600 s |
| `ps16_b600` | PS16 | 600 s |
| `all74` | ALL74 | 2400 s; pair stage 65% of the budget, 2 base views, 2 tested placements per cell |
| `partnet60_b600` | a 60-asset PartNet sample | 600 s |
| `partnet60_b1800` | the PartNet library resumed to 1800 s, pair stage 65% | 1800 s |

The pools:
- **APP8**: `scan_u_my_shoe scan_u_cereal_box scan_u_stacking_bear scan_wood_block scan_cracker_box scan_sugar_box
  scan_pudding_box scan_ps_boot_can`.
- **PS16**: the 17 `scan_ps_*` minus `scan_ps_green_chair`.
- **ALL74**: every scan except `scan_ps_green_chair` and the 3 `scan_u_*` uploads, which duplicate scans already in
  the pool.
- **PartNet60**: a uniform random sample (seed 2026) of `status == ok` assets with a geometry cache, at real size.
  It contains 17 tables, 15 chairs, 9 lamps, 6 storage units, 3 faucets, 2 vases, 2 displays, 2 clocks, a bottle,
  a door, a laptop and a bed; median extent 1.0 m.

`*_v0` are the first APP8 600 s and PS16 runs, before the chain-beam fix (see "What did not work"). They are kept only
for comparison.

Every library:
- has its own `report.md` (the same tables, per library) and pictures in its directory;
- passes `verify`. 25 random units per kind were re-simulated at a random world pose (random yaw, ±3 m):
  ALL74 150/150, PS16 150/150, APP8-600 125/125 and PartNet60 142/142 reproduce the stored arrangement.
  The tilt margin differs from the stored one by a median of 0.2-0.3° (90th percentile 0.8-2.0°).

### Runs and wall clock

| library | items | ordered pairs screened | search s (budget) | wall s: search runs + last finalize | screening trials (per s) | settles (per s) | stacked placements tested | robust | not robust | units: single/pair/column/bridge/row/nest |
|---|---|---|---|---|---|---|---|---|---|---|
| app8_b120 | 8 | 64 / 64 | 123 (120) | 123 + 16 | 13696 (111) | 76038 (617) | 623 | 491 | 21% | 33/491/362/276/68/0 |
| app8_b600 | 8 | 64 / 64 | 603 (600) | 603 + 29 | 14720 (24) | 366026 (607) | 3752 | 3196 | 15% | 33/3190/2303/971/68/0 |
| ps16_b600 | 16 | 256 / 256 | 605 (600) | 605 + 46 | 61120 (101) | 143749 (238) | 1875 | 1058 | 44% | 68/1014/289/238/115/60 |
| all74 | 74 | 5476 / 5476 | 2402 (2400) | 2402 + 151 | 257520 (107) | 796042 (331) | 9951 | 7412 | 26% | 273/7117/701/1881/816/488 |
| partnet60_b600 | 60 | 1912 / 3600 | 614 (600) | 614 + 50 | 19670 (32) | 102574 (167) | 781 | 589 | 25% | 263/576/234/583/68/17 |
| partnet60_b1800 | 60 | 3600 / 3600 | 1808 (1800) | 1808 + 120 | 114380 (63) | 427458 (236) | 4337 | 3277 | 24% | 263/3201/584/1833/421/86 |

### Proposal sources (pairwise stage)

stacked rate: one sample, gen_pairs' rule; best-of-k: share of (top, base view) cells where at least one of the source's first k samples stacked; robust | stacked: share of stacked samples whose placement (cluster) was perturbation-tested and robust; robust per trial = stacked rate x robust | stacked. 95% Wilson intervals.

| library | source | samples | stacked rate | best-of-2 (round 1) | best-of-6 (3 rounds) | robust given stacked (n tested) | robust per trial | distinct robust placements |
|---|---|---|---|---|---|---|---|---|
| app8_b120 | guided | 3424 | 31% [30-33] | 42% (n=184) | 56% (n=184) | 87% [80-91] (151) | 27% | 122 |
| app8_b120 | aligned | 3424 | 39% [37-41] | 48% (n=184) | 55% (n=184) | 90% [87-93] (378) | 35% | 149 |
| app8_b120 | placer | 3424 | 61% [59-62] | 70% (n=184) | 80% (n=184) | 73% [68-78] (311) | 44% | 204 |
| app8_b120 | random | 3424 | 22% [20-23] | 43% (n=184) | 65% (n=184) | 67% [53-78] (51) | 15% | 34 |
| app8_b600 | guided | 3680 | 31% [30-33] | 42% (n=184) | 56% (n=184) | 85% [82-87] (841) | 26% | 693 |
| app8_b600 | aligned | 3680 | 39% [37-40] | 48% (n=184) | 55% (n=184) | 89% [88-91] (1270) | 35% | 642 |
| app8_b600 | placer | 3680 | 61% [59-62] | 70% (n=184) | 80% (n=184) | 87% [85-88] (1834) | 53% | 1469 |
| app8_b600 | random | 3680 | 22% [20-23] | 43% (n=184) | 65% (n=184) | 79% [76-82] (600) | 17% | 474 |
| ps16_b600 | guided | 15040 | 8% [8-9] | 13% (n=752) | 21% (n=752) | 60% [54-65] (313) | 5% | 172 |
| ps16_b600 | aligned | 15040 | 8% [8-8] | 12% (n=752) | 20% (n=752) | 73% [69-76] (564) | 6% | 217 |
| ps16_b600 | placer | 15040 | 24% [23-24] | 31% (n=752) | 47% (n=752) | 56% [53-58] (1269) | 13% | 625 |
| ps16_b600 | random | 15040 | 3% [3-3] | 7% (n=752) | 15% (n=752) | 49% [41-58] (132) | 2% | 65 |
| ps16_b600 | nest | 960 | 11% [9-14] | 23% (n=48) | 25% (n=48) | 74% [54-87] (23) | 8% | 14 |
| all74 | guided | 63048 | 21% [20-21] | 28% (n=10508) | 36% (n=10508) | 84% [82-85] (2983) | 17% | 2467 |
| all74 | aligned | 63048 | 23% [23-24] | 29% (n=10508) | 35% (n=10508) | 90% [90-91] (4409) | 21% | 2097 |
| all74 | placer | 63048 | 48% [47-48] | 58% (n=10508) | 69% (n=10508) | 65% [63-66] (4541) | 31% | 2707 |
| all74 | random | 63048 | 14% [14-14] | 23% (n=10508) | 41% (n=10508) | 49% [44-54] (338) | 7% | 165 |
| all74 | nest | 5328 | 56% [55-57] | 65% (n=888) | 76% (n=888) | 78% [73-82] (338) | 43% | 165 |
| partnet60_b600 | guided | 4754 | 18% [17-19] | 24% (n=2377) | - | 79% [75-84] (297) | 15% | 235 |
| partnet60_b600 | aligned | 4754 | 20% [19-21] | 24% (n=2377) | - | 82% [74-88] (122) | 17% | 71 |
| partnet60_b600 | placer | 4754 | 43% [41-44] | 54% (n=2377) | - | 73% [68-78] (354) | 31% | 259 |
| partnet60_b600 | random | 4754 | 18% [17-19] | 29% (n=2377) | - | 54% [35-71] (26) | 10% | 14 |
| partnet60_b600 | nest | 654 | 47% [43-51] | 61% (n=327) | - | 77% [50-92] (13) | 36% | 10 |
| partnet60_b1800 | guided | 27652 | 19% [18-19] | 25% (n=10440) | - | 82% [80-84] (1729) | 16% | 1422 |
| partnet60_b1800 | aligned | 27652 | 20% [20-21] | 24% (n=10440) | - | 81% [77-83] (626) | 16% | 366 |
| partnet60_b1800 | placer | 27652 | 42% [41-43] | 53% (n=10440) | - | 72% [70-74] (1942) | 30% | 1390 |
| partnet60_b1800 | random | 27652 | 17% [17-17] | 28% (n=10440) | - | 49% [41-57] (145) | 8% | 71 |
| partnet60_b1800 | nest | 3772 | 45% [44-47] | 60% (n=1440) | - | 58% [44-70] (52) | 26% | 29 |

### Composition search: simulated -> accepted (stacked rule) -> robust

| library | chain (columns, nests) | bridge | row |
|---|---|---|---|
| app8_b120 | 615 -> 507 -> 362 (71% of accepted) | 436 -> 342 -> 281 (82% of accepted) | 242 -> 125 -> 68 (54% of accepted) |
| app8_b600 | 4785 -> 3244 -> 2303 (71% of accepted) | 2612 -> 1518 -> 977 (64% of accepted) | 242 -> 125 -> 68 (54% of accepted) |
| ps16_b600 | 1471 -> 1016 -> 305 (30% of accepted) | 3550 -> 794 -> 239 (30% of accepted) | 992 -> 221 -> 115 (52% of accepted) |
| all74 | 2000 -> 1623 -> 895 (55% of accepted) | 3525 -> 2238 -> 1890 (84% of accepted) | 4576 -> 1299 -> 816 (63% of accepted) |
| partnet60_b600 | 690 -> 543 -> 238 (44% of accepted) | 1159 -> 705 -> 583 (83% of accepted) | 1316 -> 260 -> 68 (26% of accepted) |
| partnet60_b1800 | 1777 -> 1400 -> 594 (42% of accepted) | 3451 -> 2169 -> 1838 (85% of accepted) | 4276 -> 1016 -> 421 (41% of accepted) |

### Records (robust units; objects listed top first)

| library | min tilt | tallest stack | tallest with >= 3 objects | widest bridge opening (w x h) | longest row |
|---|---|---|---|---|---|
| app8_b120 | 0 deg | 0.53 m, 6 obj, 2.1 deg (wood_block / wood_block / wood_block / wood_block / wood_block / wood_block) | 0.53 m, 6 obj, 2.1 deg (wood_block / wood_block / wood_block / wood_block / wood_block / wood_block) | 0.19 x 0.20 m, 3 obj, 5.5 deg (my_shoe / wood_block / wood_block) | 0.85 m, 6 obj, 13.3 deg |
| app8_b120 | 2 deg | 0.53 m, 6 obj, 2.1 deg (wood_block / wood_block / wood_block / wood_block / wood_block / wood_block) | 0.53 m, 6 obj, 2.1 deg (wood_block / wood_block / wood_block / wood_block / wood_block / wood_block) | 0.19 x 0.20 m, 3 obj, 5.5 deg (my_shoe / wood_block / wood_block) | 0.85 m, 6 obj, 13.3 deg |
| app8_b600 | 0 deg | 0.53 m, 6 obj, 2.1 deg (wood_block / wood_block / wood_block / wood_block / wood_block / wood_block) | 0.53 m, 6 obj, 2.1 deg (wood_block / wood_block / wood_block / wood_block / wood_block / wood_block) | 0.19 x 0.20 m, 3 obj, 5.5 deg (my_shoe / wood_block / wood_block) | 0.85 m, 6 obj, 13.3 deg |
| app8_b600 | 2 deg | 0.53 m, 6 obj, 2.1 deg (wood_block / wood_block / wood_block / wood_block / wood_block / wood_block) | 0.53 m, 6 obj, 2.1 deg (wood_block / wood_block / wood_block / wood_block / wood_block / wood_block) | 0.19 x 0.20 m, 3 obj, 5.5 deg (my_shoe / wood_block / wood_block) | 0.85 m, 6 obj, 13.3 deg |
| ps16_b600 | 0 deg | 0.61 m, 5 obj, 0.4 deg (cupcake / film_camera / mug_ce / boot_can / leather_boot) | 0.61 m, 5 obj, 0.4 deg (cupcake / film_camera / mug_ce / boot_can / leather_boot) | 0.18 x 0.20 m, 5 obj, 0.7 deg (hat / mug_ce / boot_can / mug_ce / boot_can) | 0.90 m, 3 obj, 12.7 deg |
| ps16_b600 | 2 deg | 0.43 m, 2 obj, 3.2 deg (plush_frog / leather_boot) | 0.42 m, 3 obj, 3.6 deg (plush_frog / napa_cabbage / puma_sneakers) | 0.18 x 0.08 m, 3 obj, 4.7 deg (puma_sneakers / mug_ce / mug_ce) | 0.90 m, 3 obj, 12.7 deg |
| all74 | 0 deg | 0.60 m, 2 obj, 1.1 deg (hefty_waste_basket_decorative / hefty_waste_basket_decorative) | 0.46 m, 6 obj, 1.9 deg (cracker_box / threshold_bead_cereal_bowl / pudding_box / clue_board_game_classic / threshold_bistro_ceramic_dinner / cole_hardware_flower_pot) | 0.32 x 0.03 m, 3 obj, 28.5 deg (clue_board_game_classic / threshold_tray_rectangle_porcelain / threshold_tray_rectangle_porcelain) | 1.49 m, 5 obj, 5.2 deg |
| all74 | 2 deg | 0.55 m, 2 obj, 2.8 deg (ugg_bailey_button_triplet / cole_hardware_flower_pot) | 0.46 m, 6 obj, 2.5 deg (weisshai_great_white_shark / cracker_box / cracker_box / cracker_box / cracker_box / cracker_box) | 0.32 x 0.03 m, 3 obj, 28.5 deg (clue_board_game_classic / threshold_tray_rectangle_porcelain / threshold_tray_rectangle_porcelain) | 1.49 m, 5 obj, 5.2 deg |
| partnet60_b600 | 0 deg | 4.01 m, 5 obj, 1.3 deg (26235 / 40839 / 27703 / 39413 / 21685) | 4.01 m, 5 obj, 1.3 deg (26235 / 40839 / 27703 / 39413 / 21685) | 1.32 x 0.46 m, 3 obj, 3.2 deg (13097 / 44443 / 44443) | 5.29 m, 6 obj, 1.2 deg |
| partnet60_b600 | 2 deg | 3.15 m, 5 obj, 2.3 deg (39024 / 40839 / 27703 / 39413 / 21685) | 3.15 m, 5 obj, 2.3 deg (39024 / 40839 / 27703 / 39413 / 21685) | 1.32 x 0.46 m, 3 obj, 3.2 deg (13097 / 44443 / 44443) | 5.29 m, 6 obj, 14.5 deg |
| partnet60_b1800 | 0 deg | 4.42 m, 6 obj, 0.3 deg (26235 / 39024 / 40839 / 27703 / 39413 / 21685) | 4.42 m, 6 obj, 0.3 deg (26235 / 39024 / 40839 / 27703 / 39413 / 21685) | 1.32 x 0.46 m, 3 obj, 3.2 deg (13097 / 44443 / 44443) | 5.29 m, 6 obj, 1.2 deg |
| partnet60_b1800 | 2 deg | 4.01 m, 6 obj, 2.2 deg (15640 / 26235 / 40839 / 27703 / 39413 / 21685) | 4.01 m, 6 obj, 2.2 deg (15640 / 26235 / 40839 / 27703 / 39413 / 21685) | 1.32 x 0.46 m, 3 obj, 3.2 deg (13097 / 44443 / 44443) | 5.29 m, 6 obj, 14.5 deg |

### Tilt margins of robust units (deg, 8-direction tilt test, capped at 30)

| library | kind | n | median | q25-q75 | >= 0.7 deg | >= 2 deg | >= 5 deg | tilt 0 (creeps) | mean survive | median tolerance (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| app8_b120 | single | 33 | 6.5 | 3.3-16.4 | 100% | 97% | 52% | 0 | 0.98 | - |
| app8_b120 | pair | 491 | 3.2 | 1.8-6.2 | 94% | 73% | 33% | 0 | 0.92 | 12 |
| app8_b120 | column | 362 | 5.8 | 2.9-10.6 | 98% | 85% | 57% | 0 | 0.89 | 20 |
| app8_b120 | bridge | 276 | 9.8 | 3.5-17.5 | 98% | 89% | 70% | 0 | 0.94 | 20 |
| app8_b120 | row | 68 | 11.3 | 7.3-16.5 | 100% | 100% | 87% | 0 | 0.90 | 10 |
| app8_b600 | single | 33 | 6.5 | 3.3-16.4 | 100% | 97% | 52% | 0 | 0.98 | - |
| app8_b600 | pair | 3190 | 4.0 | 2.1-8.1 | 96% | 78% | 41% | 0 | 0.93 | 15 |
| app8_b600 | column | 2303 | 7.6 | 4.1-12.7 | 98% | 90% | 70% | 0 | 0.90 | 18 |
| app8_b600 | bridge | 971 | 6.4 | 2.6-12.9 | 94% | 81% | 60% | 0 | 0.87 | 18 |
| app8_b600 | row | 68 | 11.3 | 7.3-16.5 | 100% | 100% | 87% | 0 | 0.90 | 10 |
| ps16_b600 | single | 68 | 9.2 | 3.8-13.5 | 100% | 91% | 65% | 0 | 0.98 | - |
| ps16_b600 | pair | 1014 | 4.3 | 2.3-7.7 | 95% | 78% | 43% | 1 | 0.89 | 10 |
| ps16_b600 | column | 289 | 1.3 | 0.4-2.5 | 70% | 33% | 10% | 0 | 0.84 | 10 |
| ps16_b600 | bridge | 238 | 3.1 | 1.3-5.9 | 82% | 64% | 32% | 0 | 0.85 | 12 |
| ps16_b600 | row | 115 | 7.0 | 4.9-12.7 | 97% | 90% | 73% | 0 | 0.88 | 15 |
| ps16_b600 | nest | 60 | 3.2 | 1.6-5.5 | 88% | 68% | 32% | 0 | 0.86 | 12 |
| all74 | single | 273 | 9.7 | 4.1-20.8 | 99% | 93% | 69% | 0 | 0.98 | - |
| all74 | pair | 7117 | 6.6 | 3.0-13.4 | 96% | 84% | 60% | 5 | 0.93 | 18 |
| all74 | column | 701 | 11.7 | 6.0-17.3 | 97% | 92% | 78% | 0 | 0.88 | 25 |
| all74 | bridge | 1881 | 14.8 | 6.4-24.8 | 98% | 92% | 79% | 6 | 0.94 | 25 |
| all74 | row | 816 | 10.6 | 5.0-20.5 | 98% | 93% | 75% | 3 | 0.91 | 18 |
| all74 | nest | 488 | 8.3 | 3.9-16.7 | 97% | 90% | 67% | 0 | 0.89 | 30 |
| partnet60_b600 | single | 263 | 15.1 | 6.6-29.5 | 98% | 95% | 83% | 0 | 0.97 | - |
| partnet60_b600 | pair | 576 | 8.7 | 3.8-16.4 | 96% | 88% | 68% | 4 | 0.93 | 80 |
| partnet60_b600 | column | 234 | 8.1 | 2.8-14.5 | 91% | 79% | 68% | 1 | 0.86 | 80 |
| partnet60_b600 | bridge | 583 | 20.6 | 10.1-27.7 | 96% | 91% | 85% | 6 | 0.96 | 140 |
| partnet60_b600 | row | 68 | 7.8 | 3.0-19.5 | 96% | 82% | 56% | 0 | 0.82 | 120 |
| partnet60_b600 | nest | 17 | 11.7 | 11.4-15.7 | 100% | 100% | 94% | 0 | 0.89 | 70 |
| partnet60_b1800 | single | 263 | 15.1 | 6.6-29.5 | 98% | 95% | 83% | 0 | 0.97 | - |
| partnet60_b1800 | pair | 3201 | 8.1 | 3.9-15.4 | 95% | 87% | 68% | 21 | 0.93 | 80 |
| partnet60_b1800 | column | 584 | 9.3 | 3.7-15.6 | 92% | 82% | 71% | 1 | 0.87 | 100 |
| partnet60_b1800 | bridge | 1833 | 19.9 | 10.0-26.7 | 96% | 91% | 85% | 17 | 0.96 | 140 |
| partnet60_b1800 | row | 421 | 12.3 | 4.8-21.3 | 96% | 91% | 74% | 1 | 0.90 | 80 |
| partnet60_b1800 | nest | 86 | 13.8 | 8.1-21.8 | 97% | 95% | 87% | 3 | 0.91 | 120 |

### Bridge openings with real clearance (opening height ≥ 10 cm)

The "widest opening" in the records table counts any gap, including a 3 cm sag under a spanner. Restricted to
openings at least 10 cm high:

| pool | widest | largest w × h |
|---|---|---|
| APP8 | 0.19 × 0.20 m, shoe on two upright wood blocks, tilt 5.5° | 0.19 × 0.29 m, shoe on two 2-block piers, 2.3° (600 s) |
| PS16 | 0.18 × 0.14 m, sneaker on mug-on-frog piers, 2.2° | 0.16 × 0.25 m, baguette across two boots, 2.9° |
| ALL74 | 0.32 × 0.21 m, Clue box across two upturned flower pots, 13.1° | 0.32 × 0.30 m, Clue box across two upturned waste baskets, 15.3° |
| PartNet60 | 1.32 × 0.46 m, tilt 3.2° | 1.32 × 2.01 m, a cabinet across two wardrobes, 8.5° |

### Looking at the contact sheets

**APP8.** Sensible:
- columns of 4-6 boxes (`contact_column.png`);
- bridges of the shoe or a cereal box over wood-block or box piers, including 5-object piers (`contact_bridges.png`);
- box courses with caps over the joints (`contact_row.png`).

Silly:
- the tallest *pairs* are two upright objects: a wood block on an upright cracker box, 0.42 m, tilt 0.4°;
- the 0.53 m six-wood-block tower rests its lower blocks in a slanted rest pose of the scan (tilt 2.1°);
- the `u_cereal_box` scan stands visibly tilted when upright;
- many "bridges" are the shoe sagging between two flat boxes, with an opening 3-8 cm high.

**PS16.** Sensible:
- pairs: toys on shoes, a cupcake on the hat;
- nests: food, a mug, the camera and the lamp inside the upturned hat;
- bridges: a baguette across two boots, the hat across mug-on-can piers.

Silly:
- the columns are mostly 4-5-high totems of inverted mugs, with 0.3-1.3° tilt: legal but fragile;
- many rows are just two shoes or two cabbages side by side.

**ALL74.** Sensible:
- plate and bowl stacks;
- a Clue box, keyboard, Jenga tower, hat or shoe across two upturned waste baskets or flower pots;
- box columns.

Borderline or silly:
- columns crowned with a toy shark;
- "nests" that are a mug sitting in a plate's shallow well;
- rows of round plates abutting with plates over the joints;
- the "widest" bridge is a game box over two flat trays.

**PartNet60.** Sensible:
- bridges: a cabinet across two wardrobes, a table top across two side tables;
- masonry pyramids of tables and cabinets (rows).

Silly:
- the tall columns are piles of upside-down chairs and tables on cabinets, 3-4.4 m with tilt 0.3-2°;
- a few nests are objects hidden inside a lamp shade or a cabinet.

### Answers

**(a) Does the PartNet-trained placer help on scans? Yes, by the same factor as on PartNet.**
- **Single-sample stacked rate**, placer vs the best geometric source:

  | pool | placer | best geometric source |
  |---|---|---|
  | ALL74 | 48% [47-48] | aligned 23% |
  | APP8 | 61% | aligned 39% |
  | PS16 | 24% | guided 8% |
  | PartNet60 (in-distribution) | 42% | aligned 20% |

  That is a 2.1× (ALL74), 3× (PS16) and 1.6× (APP8) gain on scans, against 2.1× on PartNet.
- **Best-of-6 per cell**: ALL74 69% vs 35-41%; PS16 47% vs 15-21%; APP8 80% vs 55-65%. Random reaches 65% on APP8
  only by sheer number of tries.
- **Its stacked placements are less often robust.**
  - ALL74: 65% vs 84% guided and 90% aligned.
  - PS16: 56% vs 60% and 73%.
  - PartNet: 72% vs 81-82%.
  - With exhaustive testing (APP8 at 600 s, 78% of clusters tested) the gap closes: 87% vs 85-89%.
- **Robust placements per sample** are still the highest for the placer:
  - ALL74: 31% vs 17-21%.
  - PS16: 13% vs 5-6%.
  - PartNet: 30% vs 16%.
- It also finds the most distinct robust placements: 2707 vs 2467 / 2097 in ALL74, and 625 vs 217 in PS16.
- GPU cost: 137 s for ALL74's 63k samples.
- The nest source, where it applies (cavity bases only), is the best of all: 56% stacked and 43% robust per sample in
  ALL74.

**(b) How much does the perturbation test prune?**

Pair level, share of tested stacked placements that are not robust:

| pool | not robust | trial-weighted |
|---|---|---|
| APP8 | 15-21% | |
| ALL74 | 26% | 22% |
| PartNet60 | 24-25% | |
| PS16 | 44% | 40% |

Composition level, share of units that pass the stacked rule but fail the protocol:

| pool | chains | bridges | rows |
|---|---|---|---|
| ALL74 | 45% | 16% | 37% |
| APP8 | 29% | 18-36% | 46% |
| PS16 | 70% | 70% | 48% |
| PartNet | 58% | 15% | 59% |

The stacked rule itself already rejects 18-78% of composition candidates (see "simulated → accepted").

The test does not prune slow creepers or marginal-but-repeatable stacks: 0.3° inverted-mug totems pass 10-11 of 12
trials. That is why the tilt margin is stored next to it.

**(c) How tall and how wide can these pools build robustly?** All units have at most 6 objects.

| pool | tallest | tallest with tilt ≥ 2° and ≥ 3 objects | widest bridge with ≥ 10 cm clearance |
|---|---|---|---|
| APP8 | 0.53 m (6 wood blocks, 2.1°) | same | 0.19 m wide × 0.20 m high, up to 0.29 m high on 2-block piers |
| PS16 | 0.61 m (5 objects, 0.4°) | 0.42 m (3 objects, 3.6°) | 0.18 m × 0.14 m |
| ALL74 | 0.60 m (two stacked waste baskets, 1.1°) | 0.46 m (6 objects, 2.5°) | 0.32 m × 0.30 m (board game on waste baskets, 15°) |
| PartNet60 | 4.4 m (6 pieces of furniture, 0.3°); 4.0 m at tilt ≥ 2° | | 1.32 m × 2.0 m |

Longest rows: APP8 0.85 m, PS16 0.90 m, ALL74 1.49 m, PartNet 5.3 m.

The 600 s APP8 run did not get taller than the 120 s one: max_objects caps it. What the extra time bought was
breadth:
- 491 → 3190 robust pair placements;
- 362 → 2303 columns;
- 276 → 971 bridges.

**(d) How do composition tilt margins compare with the current builds' ~0.7°?**

The planner's rest-mode builds report min tilt 0.67° for every pool (PLANNER.md). Every unit here has its own 8-way
tilt test.

| pool | median by kind | share ≥ 0.7° | share ≥ 2° |
|---|---|---|---|
| ALL74 | pairs 6.6°, nests 8.3°, rows 10.6°, columns 11.7°, bridges 14.8° | 96-98% | 84-93% |
| PartNet60 | 8-20° | | |
| APP8 | 3.2-11.3° | | |
| PS16 (weakest) | columns 1.3° (only 33% ≥ 2°); pairs 4.3°, bridges 3.1° | | |

So a planner that only places units with tilt ≥ 2° would start each unit 3-20× above the current builds' margin. The
whole structure's margin will still be below its weakest unit and the interfaces between units.

The like-for-like case is a column of 6 real-size wood blocks, 0.53 m: 2.1° here, against 1.2° for the planner's
6-course wood-block wall of 0.55 m.

### Wall-clock cost

Measured on the local 32-core machine with 10 worker processes and a small GPU share for the placer (the full
per-library numbers are in the "Runs and wall clock" table above).

| library | search | finalize | throughput |
|---|---|---|---|
| ALL74 | 40 min | 2.5 min | all 5476 ordered pairs screened in ~8 min; 258k screening samples at 107/s; 796k settles at 331/s |
| APP8 | 2 min (120 s budget), +8 min to reach 600 s | | ~610 settles/s |
| PS16 | 10 min | | |
| PartNet60 | 10 min (600 s), +20 min for 1800 s | | ~3× slower sims than scans |
| tests | | | `tests/test_compose.py` ~1.5 min, 2 workers |

Re-simulating a stored unit with `verify` takes 0.1-0.6 s.

### Key pictures

In `data/stackgen/compose/<library>/`:
- `pair_matrix.png`: survival and tilt heatmaps, A on B;
- `pair_matrix_thumbs.png`: the same with thumbnails, for pools of ≤ 20 items;
- `contact_column.png`, `contact_bridges.png`, `contact_row.png`, `contact_nest.png`, `contact_pair.png`;
- `contact_tallest.png` and `contact_tallest_tilt2.png`.

The most informative are:
- `all74/contact_bridges.png`, `all74/contact_column.png`, `all74/contact_nest.png`, `all74/pair_matrix.png`;
- `app8_b600/contact_column.png`, `app8_b600/contact_bridges.png`;
- `ps16_b600/contact_nest.png`, `ps16_b600/contact_column.png` (the inverted-mug totems);
- `partnet60_b1800/contact_bridges.png`, `partnet60_b1800/contact_row.png`.

### What did not work, and caveats

- **Robust is not the same as a tilt margin.**
  - The perturbation test and the tilt test measure different things. Two tall upright objects (a wood block on an
    upright cracker box, 0.42 m) survive 10-12 of 12 perturbations, yet tilt only 0.4-3°.
  - A few robust units even show tilt 0: they creep slowly at rest, within the 2 cm tolerance.
  - A planner should filter on both `robustness.survive_frac` and `tilt_min_deg`. The records tables report
    thresholds of 0 and 2°.
- **Rest views of round objects.** Objects with no settled rest view (a perfect sphere, `synth_ball`) are dropped at
  prep. They roll more than 8° or 1 cm, so a ball in a bowl is never found.
- **First version of the "nest" label.** It used only "the top's lowest point is below the base's top". Slightly
  tilted box stacks then counted as nests: 79 false nests in the first APP8 run. Nests now also need the top over a
  cavity patch of the base.
- **First version of the chain beam.**
  - The beam was a fixed 24 units per level and run. Units whose top carried nothing used up slots.
  - Result: APP8 at 600 s grew no more columns than at 120 s. The extra time went almost entirely into near-duplicate
    5-object bridges (2401 bridges).
  - PS16 got only 11 columns.
  - Fixed: empty units no longer use slots, and the beam widens whenever the frontier runs dry. APP8 120/600 and PS16
    were re-run with the fix. The old runs are kept as `*_v0` for comparison.
- **The pair stage of small pools saturates.** APP8 reaches 10 screening rounds and 4 tested placements per cell
  well inside 120 s. The test cap now grows once screening is complete.
- **PartNet at 600 s screens only part of the pairs.** 1912 of 3600 pairs: PartNet objects have many convex pieces,
  so sims are about 3× slower than scans. The 1800 s extension covers the rest.
- **Cell order.** Within a round, cells used to run in item order, so a cut-short round covered the first items
  only. They now run in a fixed random order.
- **Silly-but-legal units.**
  - "bridges" whose opening is only 3-8 cm high: a shoe sagging between two flat boxes.
  - Upside-down chairs piled on cabinets: PartNet columns of 3-4 m with 1-2° tilt.
  - Objects hidden inside a cabinet or a lamp shade, labelled nest.
  - Two hamburgers counted as a nest.
- **Scale.** Everything is searched at scale 1. Uniform scaling keeps static stability, but the absolute jitter and
  tolerances do not scale.
- **Selection bias in the source table.** Clusters are tested largest-first and a cluster pools all sources. "Robust
  given stacked" therefore mixes the sources that landed in the same cluster.
