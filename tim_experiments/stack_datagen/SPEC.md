# stackgen contract

Goal: a dataset of which PartNet objects stack on which, how (relative pose, contact points), and how
stable the result is in every direction. Used later to train a model that stacks objects.

## Environment

- Python: `/run/media/tim/New/Cs180-final/cs180-final-project-fa26/.venv/bin/python` (3.14). Installed:
  numpy, scipy, torch, trimesh, mujoco 4.1, coacd, pandas, pyarrow, matplotlib, h5py, tqdm. Install more with
  that venv's pip if needed and say so in your report.
- Run modules from `tim_experiments/stack_datagen/` as `python -m stackgen.<module>`.
- Offscreen MuJoCo rendering works with `MUJOCO_GL=egl`.
- 32 cores, 60 GB RAM, shared with other jobs: use at most 8 processes while developing.
- Paths live in `stackgen/paths.py` (`PARTNET`, `DATA`, `ASSETS`, `SYNTH`, `GEOM`, `PAIRS`, `TOWERS`, `LOGS`, `QA`).
  All generated data goes under `data/stackgen/` (gitignored). Never write into `PartNet/`.
- Do not `git add`/commit. Do not edit files owned by another module (ownership below); if you need a
  change in one, say so in your report.

## Conventions

- World: z up, metres, kilograms, seconds. Quaternions are `wxyz` (MuJoCo order).
- A pose is `(pos[3], quat[4])` mapping the asset's canonical frame to the world. A pose row is 7 floats.
- Canonical asset frame: PartNet's upright orientation rotated to z-up (`(x, y, z) -> (x, -z, y)`),
  origin at the centre of the axis-aligned bounding box, real-world metres.
- `scale_mult` is an extra uniform scale applied at scene-build time (mass x s^3, inertia x s^5).

## Asset (`stackgen/assets.py`, owner: orchestrator)

`load_asset(anno_id) -> Asset`, `save_asset(asset)`; ids starting `synth_` load from `SYNTH`.
`python -m stackgen.assets` writes fixtures `synth_box, synth_slab, synth_table, synth_bowl, synth_stick, synth_ball`.

| field | shape | meaning |
|---|---|---|
| `anno_id, category, model_id` | str | PartNet ids |
| `scale` | float | metres per PartNet unit |
| `src_center` | (3,) | PartNet-frame point mapped to the canonical origin: `canon = R_zup @ (p - src_center) * scale` |
| `hull_verts`, `hull_faces` | (V,3) f32, (F,3) i32 | convex collision pieces, concatenated; faces index into their own piece's vertex slice |
| `piece_vert_offsets`, `piece_face_offsets` | (P+1,) | slice bounds per piece; `asset.piece(i) -> (verts, faces)` |
| `piece_part` | (P,) | index into `part_ids`/`part_names` for each piece |
| `part_ids`, `part_names` | (K,) | PartNet leaf node id and its path, e.g. `table/regular_table/tabletop/tabletop_surface/board` |
| `points`, `normals`, `point_part` | (4096,3), (4096,3), (4096,) | samples of the visual surface, best-effort outward normals, part index |
| `mass`, `com`, `inertia` | float, (3,), (3,3) | from the collision pieces at the category density; inertia about the COM in the canonical frame |
| `bbox_min`, `bbox_max` | (3,) | canonical AABB of the collision pieces |

`data/stackgen/assets/index.csv`: one row per built asset (`anno_id, category, model_id, scale, n_pieces, mass, ex, ey, ez, status`).

## Modules and owners

| file | owner | provides |
|---|---|---|
| `stackgen/build_assets.py` | assets | PartNet anno -> Asset npz, parallel, resumable, plus QA images |
| `stackgen/sim.py` | sim | MuJoCo scene from placements, settle, contacts, multi-direction tilt test, render |
| `stackgen/geometry.py` | geometry | stable resting poses, support surfaces, analytic stability, placement proposals |
| `stackgen/gen_pairs.py`, `gen_towers.py` | datagen | proposals -> sim -> shards |
| `stackgen/viz.py`, `dataset.py` | QA | figures, GIFs, stats, PyTorch loader |

Each module has tests in `tests/test_<module>.py` runnable with plain `python tests/test_<module>.py`.

## Sim API (`stackgen/sim.py`)

```python
@dataclass
class Placement:
    asset_id: str
    pos: np.ndarray            # (3,)
    quat: np.ndarray           # (4,) wxyz
    scale_mult: float = 1.0
    fixed: bool = False        # welded to the world

scene = Scene(placements, friction=0.6, timestep=0.002, assets_root=None)   # floor is the plane z=0
scene.poses() -> (n,7)
scene.set_poses(poses, zero_velocity=True)
scene.add(placement) -> Scene            # new scene with one more object, existing state kept
res = scene.settle(max_time=4.0)         # SettleResult: poses (n,7), rested bool, sim_time, max_speed, disp (n,) metres moved
scene.contacts() -> Contacts             # arrays over contact points:
                                         # a, b: placement index or -1 for the floor
                                         # pos_world (m,3), normal_world (m,3) pointing a->b, force (m,) normal N
                                         # pos_a, pos_b (m,3) in each body's canonical frame (unscaled by scale_mult -> state which)
                                         # geom_piece_a, geom_piece_b (m,) piece index within the asset, -1 for floor
scene.support_graph() -> (n, n+1) bool   # [i, j] object i is supported by object j; last column is the floor
tilt = scene.tilt_test(n_dirs=8, max_deg=45.0)   # TiltResult: crit_deg (n_dirs,) angle at which anything first
                                         # moves more than a threshold when gravity is tilted toward azimuth k*360/n_dirs;
                                         # capped at max_deg; scene state is restored afterwards
scene.render(path=None, width=640, height=480, camera=None, geoms=None) -> uint8 image
scene.record(seconds, fps=30, path='x.gif', ..., geoms=None)      # optional convenience
```

Rendering of assets with a visual mesh (scans; see SCANS.md):
- An asset with `<asset root>/visual/<id>.npz` is drawn with that textured mesh instead of its collision pieces.
- The mesh lives in a separate render-only model. `Scene.model` and every simulation result are unchanged.
- `geoms` (or `Scene(..., render_geoms=)`, default `$STACKGEN_RENDER_GEOMS` else `'visual'`) takes one of:
  - `'visual'`
  - `'collision'`: the physics model, as before
  - `'overlay'`: visual plus semi-transparent collision pieces
- `sim.load_visual(id) -> VisualMesh | None`.

## Geometry API (`stackgen/geometry.py`)

```python
stable_poses(asset, max_poses=8) -> list[RestPose]
#   quat (4,), z (height of the canonical origin above the floor), prob (float, sums to <=1),
#   footprint (k,2) convex support polygon in world xy for an object at the origin, com_height,
#   tilt_margin_deg (n_dirs,) analytic critical tilt per azimuth
support_surfaces(asset, quat=(1,0,0,0), min_area=...) -> list[Patch]
#   height (z in the posed frame, origin at canonical origin), polygon (k,2), area, clearance above,
#   part (dominant part index), points (subset of asset points on the patch)
propose_on_patch(top: RestPose, base_pose7, patch, rng) -> pose7 for the top object (resting on the patch + small drop gap)
analytic_stack_stability(objects, n_dirs=8) -> crit_deg (n_dirs,)   # rigid, no-slip tipping estimate for a stack
geom_cache(anno_id) -> cached {rest poses, patches per rest pose} under GEOM
```

## Trial shards (`data/stackgen/pairs/`, `towers/`)

Code: (`stackgen/gen_pairs.py`, `stackgen/gen_towers.py`, tests in `tests/test_gen.py`).

### Files

- One shard per worker every `--shard-size` rows (pairs 2000, towers 400) or `--flush-minutes` (15), and on exit
  / SIGINT / SIGTERM: `<kind>_s<seed>_w<worker:03d>_<shard:05d>.npz`, then `.parquet` (both written to a temp name
  and renamed). **A shard is complete iff its parquet exists.** A re-run with the same seed continues the shard
  numbering (never overwrites); RNG streams are `default_rng([seed, worker, shard])`, each trial has its own
  `trial_seed`. Asset sampling depends on the asset index at start-up (it grows overnight), so reproduce a trial
  from its recorded start poses, not from the seed.
- `status_<kind>.json` (aggregate, every 10 s) and `status/<kind>_w<worker>.json` (per worker, every 20 s): trials
  done, trials/s, outcomes, success by mode, skips, errors, RSS. `status/<kind>_s<seed>_w<worker>.log`: tracebacks
  of the first 50 failed trials per worker. `run_<kind>_s<seed>_<time>.json`: the CLI arguments.
- Read all shards: `stackgen.gen_pairs.load_shards(dir)` (concatenated parquet). Note `mode` is a column: use
  `df['mode']`, not `df.mode` (a pandas method).

### Conventions used in the columns

- Poses are 7 floats `(x, y, z, qw, qx, qy, qz)` in metres, world frame, canonical asset frame -> world
  (SPEC conventions); `scale_mult` is applied about the canonical origin. Lists are parquet list columns. Poses
  are float64 from gen_version 1 shards written after 03:35 (the pilot stored float32, which is not enough to
  restart a rested state without a short re-settle).
- Placement index 0 = base, 1 = top (pairs); towers use the order objects were added. `-1` = floor.
- `split` is a deterministic 90/5/5 train/val/test hash of `anno_id` (`gen_pairs.split_of`). Pairs draw the split
  first and both objects from it, so `split_base == split_top == split` (kept separate for safety); towers likewise.
- Tilt angles are degrees, azimuth k = k*360/n_dirs (objects pushed toward world (cos, sin, 0)), capped at 45.
  `tilt_*` = MuJoCo `Scene.tilt_test(iters=4)` (bracket ~2.8 deg; friction 0.6 means sliding starts by ~31 deg);
  `analytic_*` = `geometry.analytic_stack_stability(mu=0.6, support=sim support graph, contacts=sim contact
  points)`; `lp_*` = rigid-block equilibrium LP (friction pyramid, `gen_pairs.max_tilt_tan`, RESEARCH.md) on the
  per-interface convex hull of the sim contact points.

### Pairs parquet (one row per trial)

| column | meaning |
|---|---|
| `trial_id` | `p<seed>-<worker>-<shard>-<i>`; a perturbed child is the parent's id + `p` |
| `seed, worker, shard_idx, trial_idx, trial_seed, gen_version, shard` | provenance |
| `split, split_base, split_top` | train / val / test (see above) |
| `scheme` | pair sampling: `uniform` (both objects uniform over assets of the split), `balanced` (category uniform, then asset uniform, for both), `compat` (balanced base; top = one of `--compat-m` balanced candidates drawn with prob. proportional to `top_compat_w`) |
| `mode` | proposal actually used: `guided`, `random`, `nest`, `perturb` |
| `mode_req, fallback` | mode requested by the mix; `fallback` = they differ (guided/nest found no placement -> random; nest without a cavity -> guided) |
| `base_id, top_id, base_cat, top_cat` | asset ids and categories |
| `base_scale, top_scale` | `scale_mult` (9-value log grid 0.8..1.25) |
| `base_mass, top_mass, mass_ratio` | kg after scaling; max/min |
| `base_ext, top_ext` | (3,) canonical bbox extents x scale, m |
| `base_n_pieces, top_n_pieces` | convex pieces |
| `base_p_asset, top_p_asset` | probability of drawing that asset under the row's scheme (before compat resampling, before rejections) |
| `base_p_uniform` | 1 / number of assets in the split (asset-uniform probability) |
| `base_tries, top_tries, top_resamples` | draws needed (bases are redrawn when geometry fails, there is no rest pose, the base does not settle alone, or a nest trial needs a cavity); guided redraws the top up to `--top-resample` times when it fits nowhere |
| `top_compat_w` | size-compatibility weight of the top with the base (all schemes): `0.02 + exp(-0.5 ((ln r - ln 0.7)/0.6)^2)`, r = sqrt(e1 e2) of the top's two largest extents / `base_surface`; x0.01 if mass ratio > 1000 (compat only) |
| `top_compat_wnorm` | compat rows: `top_compat_w` / mean weight of the candidates drawn (the importance ratio vs. balanced); 1 otherwise |
| `base_surface` | sqrt(area) of the base's largest reachable patch in its rest pose (m) |
| `base_rest_idx, base_rest_p, base_rest_prob, base_is_upright, base_n_rest` | index into `geom_cache(base)['rest_poses']`; probability it was selected (0.5 upright if it exists + 0.5 x geometry prob); geometry's rest probability; upright flag; number of rest poses |
| `top_rest_idx, top_rest_p, top_rest_prob, top_is_upright, top_n_rest` | same for the top (guided / nest; -1 / NaN for random) |
| `base_n_patches, base_has_cavity` | reachable patches / cavity patches of the base in its rest pose |
| `base_shape, top_shape, top_elongation` | `principal_axes` class stick/plate/blob and elongation |
| `base_yaw` | random yaw applied to the base's settled pose |
| `base_settle_disp, base_height` | base alone: corner displacement while settling from its rest pose; top of its hull above the floor (m) |
| `patch_idx, patch_part, patch_area, patch_height, patch_is_cavity, n_patch_cands` | guided / nest: index into the **reachable** patches of `geom_cache(base)['patches'][base_rest_idx]` (in order), PartNet part name, area (m^2, scaled), height above the floor, cavity flag, number of candidate patches |
| `fit_support_frac, fit_margin, fit_score` | `geometry.fit_score(top rest pose, patch)` (scaled) |
| `support_frac` | footprint fraction over the patch for the actual proposal (`propose_on_patch` info) |
| `drop_gap` | m between the top's lowest point and the support at release |
| `base_pose0, top_pose0` | start poses (base already settled alone); re-simulating these reproduces the trial |
| `init_pen` | max penetration at t=0 (m) |
| `rested, blew_up, blowup_reason, sim_time, settle_wall, final_speed, settle_extended` | `Scene.settle(max_time=4)`; a slowly creeping (< 5 cm/s) unrested pair gets 2 s more (`settle_extended`) |
| `base_pose, top_pose` | final poses (missing if blew up) |
| `rel_pose` | top pose in the base's body frame: `pos` in metres in the base frame (= canonical x base_scale), `quat` = q_base^-1 q_top |
| `base_corner_disp, base_rot_deg, top_corner_disp, top_rot_deg` | max bbox-corner displacement (m) / rotation (deg) start -> rest |
| `top_slide_xy, top_drop_z` | horizontal / vertical travel of the top's origin from the proposal |
| `top_min_z, base_min_z, pair_height, height_gain` | lowest hull point of each object; top of the pair; `pair_height - base_height` |
| `top_below_rim` | base top minus the top's lowest point (> 0: the top sits inside / below the base's top, e.g. nesting) |
| `n_contacts_tb, n_contacts_top_floor, n_contacts_base_floor` | active contacts per pair at rest |
| `max_pen` | max penetration over all contacts at rest (m) |
| `top_load_frac, top_floor_load_frac` | upward contact force on the top from the base / floor divided by its weight |
| `base_on_top, force_tb` | base supported by the top (> 5% weight); total normal force base-top (N) |
| `top_on_base` | support graph says the base carries the top (> 5% of its weight) AND no top-floor contact AND top's lowest point > 1 mm AND `top_load_frac >= 0.5` |
| `base_stayed, base_move_thr` | base corner displacement <= clip(3% of its bbox diagonal, 5 mm, 3 cm) AND rotation <= 5 deg AND still on the floor, not on the top |
| `stacked` | **`rested and top_on_base and base_stayed and max_pen <= 5 mm and top_load_frac <= 1.5`** |
| `outcome` | `stacked`, `blew_up`, `unrested`, `top_fell`, `base_moved`, `penetration` (first failing check in that order) |
| `wall_time` | seconds for the trial incl. sampling and labels |
| stacked rows only: | |
| `tilt_static0` | an untilted 0.2-0.4 s hold moves nothing beyond the tilt threshold; False = the "rested" state still rocks/creeps, so treat its `tilt_*` as ~0 |
| `tilt_crit_deg` (8), `tilt_min_deg, tilt_mean_deg, tilt_argmin_az` | simulated critical tilt per azimuth (whole pair: base tipping/sliding on the floor counts). Values ~0.7 deg mean "moved at the smallest angle tried" (bracket 0-1.4 deg) |
| `tilt_mode` (8), `tilt_first_obj` (8), `tilt_capped` (8), `tilt_min_mode, tilt_min_first_obj` | slide / topple, which object moved first (0 base, 1 top), capped at 45 |
| `tilt_resolution, tilt_n_sims, tilt_wall` | bracket width, constant-tilt sims run, seconds |
| `analytic_crit_deg` (8), `analytic_min_deg`, `analytic_error` | geometry module estimate (see conventions) |
| `lp_crit_deg` (8), `lp_min_deg, lp_disagree, lp_error` | LP estimate; `lp_disagree` = abs(LP min - sim min) > 10 deg |
| `base_alone_tilt_min` | min simulated tilt of the base alone in the same rest pose / scale |
| perturb rows only: `parent_trial_id, parent_mode, parent_tilt_min_deg, perturb_dxy, perturb_dir, perturb_dyaw_deg, perturb_lift` | a stacked parent's settled top shifted 2-15 cm toward `perturb_dir` (rad), half the time yawed up to +-45 deg about its COM, lifted by `perturb_lift` (+3 mm) until it does not penetrate; the base starts at the parent's settled pose. Sampling columns are copied from the parent |
| `contact_offset, n_contacts_stored` | slice of this trial's contacts in the npz |

### Contacts npz (pairs and towers)

Rows of the parquet map to `offsets[i]:offsets[i+1]` (also `contact_offset` / `n_contacts_stored`); `trial_id`
(N,) repeats the parquet order. All active MuJoCo contacts at rest (pairs: every trial that did not blow up; towers:
accepted steps and the base state), in `Scene.contacts()` convention: `a < b`, floor = -1 first.

| array | meaning |
|---|---|
| `a, b` (int16) | placement index (-1 floor) |
| `pos_a, pos_b` (m,3) | contact point in each object's canonical asset frame, unscaled (floor: world) |
| `pos_world, normal_world` (m,3) | world point; unit normal from a to b |
| `force, force_t, dist` | normal force (N), friction magnitude (N), signed distance (m, < 0 penetration) |
| `piece_a, piece_b` | convex piece index within the asset (-1 floor) |
| `part_a, part_b, part_name_a, part_name_b` | PartNet part index (`asset.piece_part[piece]`) and its name ('' / -1 for floor) |

### Towers parquet (one row per attempt)

Every attempt is a row, accepted or not. Tower-level columns are repeated on every row of the tower.

| column | meaning |
|---|---|
| `trial_id` | `<tower_id>-<step>-<attempt>` (the base row uses the tower id) |
| `tower_id, split, step, attempt` | step 0 = the floor objects (`mode = base`); each step makes up to `--k-cands` attempts and keeps the first acceptable one |
| `n_bases, twin_bases` | 1-3 floor objects; `twin_bases` = identical copies (equal heights: pillars for bridges) |
| `mode_req, mode` | `guided` (exposed reachable patch of a tower object, weighted sqrt(area) x (0.05 + exp(-(h_max - h)/0.1 m)), i.e. strongly toward the top), `bridge`, `random` (random orientation above the tower's xy box); guided falls back to random when nothing fits |
| `n_exposed_patches, n_bridge_pairs, height_before` | context at the step |
| `target_obj, patch_part, patch_area, patch_height, fit_score, top_rest_idx` | guided target (object index, part name, m^2, world height) |
| `bridge, bridge_a, bridge_b, bridge_span, bridge_both` | bridge attempt: two exposed patches on different objects within max(2 cm, 5%) height and 3-150 cm apart (centroid distance `bridge_span`); an object long enough is laid with its footprint's long axis across both; `bridge_both` = after settling it is supported by both |
| `obj_id, obj_cat, obj_scale, obj_mass, obj_split, obj_p_asset, obj_compat_w` | the new object |
| `pose0, pose` | proposed and final pose of the new object |
| `init_pen, propose_tries` | penetration at release; proposals starting > 2 mm inside the tower are redrawn up to `--propose-tries` |
| `rested, blew_up, sim_time, sim_error` | settle of the whole tower (4 s) |
| `prev_max_disp, n_prev_moved` | max corner displacement of previously placed objects; count beyond clip(3% diag, 5 mm, 3 cm) or 5 deg |
| `parents, new_floor_touch, new_load_frac, max_pen, obj_min_z` | support-graph parents of the new object; floor contact; load from tower / weight |
| `outcome, accepted` | `accepted`, `proposal_collides`, `blew_up`, `sim_error`, `unrested`, `tower_moved`, `new_fell` (no tower parent, floor contact, or load fraction outside [0.5, 1.5]), `penetration` |
| accepted rows and the base row: `n_after, tower_height, tower_ids, tower_cats, tower_scales, tower_poses` (n x 7 flattened) | full tower state |
| `support_edges` | flattened pairs (i, j): object i rests on j (-1 floor), from `support_graph()` |
| `tilt_static0, tilt_crit_deg, tilt_min_deg, tilt_mean_deg, tilt_mode, tilt_first_obj, tilt_min_first_obj, tilt_min_mode, tilt_wall, lp_crit_deg, lp_min_deg` | whole-tower stability (as pairs; with many small objects the min is usually ~0.7, i.e. something moves almost at once) |
| `tower_n_objects, tower_final_height, tower_base_height, tower_n_bridges, tower_steps, tower_wall` | tower summary (`tower_base_height` = height of the floor objects alone: stacking gain = final - base) |
| `wall_time` | seconds for the attempt |

### Sampling bias and how to undo it

- Mode mix (`--mix`, default guided 0.55 / random 0.35 / nest 0.1) and perturbed children (`--perturb-frac` 0.3 of
  stacked successes) are design choices: condition on `mode`, or drop `perturb` rows for an i.i.d. view.
- `scheme == 'uniform'` rows (15%) are unbiased over assets of the split (apart from the rejections in
  `base_tries`: bases need a geometry-module rest pose and must settle alone). Use them alone for unbiased rates.
- To reweight any row to asset-uniform pairs: `w = (base_p_uniform / base_p_asset) * (base_p_uniform / top_p_asset)
  / top_compat_wnorm` (`top_p_asset` uses the same split size). `balanced` rows only need the first two factors.
- Rest poses are drawn upright-favoured: divide by `base_rest_p` (and `top_rest_p`) and multiply by
  `base_rest_prob` to get geometry's landing distribution.
