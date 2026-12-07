# stackgen: stacked PartNet objects in MuJoCo (dataset card)

Physics trials of one PartNet object placed or dropped on another (**pairs**), and of towers built one object at a
time (**towers**), simulated to rest in MuJoCo 4.1. Every trial records the start and final poses, whether it
**stacked**, every contact point at rest (with the PartNet part on each side), and, for stacks, the **critical
tilt angle in 8 directions**. Generated overnight on 2026-12-03 (03:36-06:45) on one 32-core machine.

Numbers in this card come from `data/stackgen/report/report.md` (regenerate with `python -m stackgen.report`);
the exact schema is SPEC.md, section "Trial shards". Code: `stackgen/gen_pairs.py`, `gen_towers.py`, `sim.py`.

## At a glance

| | |
|---|---|
| pair trials | ~0.85 M by 06:45 (~37% stacked overall; guided ~60%, random drop ~7%, nest ~50%, perturbed ~60%) |
| tower sequences | ~3,000 by 06:45, every attempt recorded (~28 attempt rows per tower), up to 12 objects |
| assets | all 32,537 PartNet shapes, 24 categories, convex-decomposed, real-world size and mass |
| splits | 90 / 5 / 5 train / val / test **by asset** (md5 of `anno_id`), both objects of a trial from the same split |
| labels | stacked + outcome, final poses, relative pose, contacts with PartNet part names, 8-direction tilt (sim), two analytic tilt estimates, slide/topple, which object fails first |
| audit | 1,390 stored trials re-simulated: outcomes reproduce 800/800 bit-identically, rebuilt stacks hold 400/400, 0 invariant violations in 180k pair rows; see "Audit" |
| licence | PartNet / ShapeNet terms: non-commercial research and education only; meshes and derived assets are not redistributable |

## What one row is

**Pairs** (`data/stackgen/pairs/pairs_s<seed>_w<worker>_<shard>.parquet`, one row per trial). Object 0 is the
**base**, already settled alone on the floor (plane z = 0) and given a random yaw; object 1 is the **top**, placed or
dropped onto it. Both are simulated together until at rest (or 4 s, +2 s if still creeping slowly). The row holds:

- who: `base_id`, `top_id` (PartNet `anno_id`), `base_cat`, `top_cat`, `base_scale`, `top_scale` (extra uniform
  scale 0.8-1.25), masses, extents;
- how it was proposed: `mode` (below), `scheme` (how the two assets were sampled), `patch_part` (the PartNet part
  of the targeted support surface), `drop_gap`, start poses `base_pose0`, `top_pose0`;
- what happened: `outcome` (`stacked`, `top_fell`, `unrested`, `base_moved`, `penetration`, `blew_up`), `stacked`,
  final poses `base_pose`, `top_pose`, `rel_pose` (top in the base's frame), `top_min_z`, `height_gain`,
  `top_below_rim` (> 0: the top sits below the base's top, e.g. nested), contact counts, `top_load_frac`;
- stability (stacked rows): `tilt_crit_deg` (8 values), `tilt_min_deg`, `tilt_mode` (slide / topple per
  direction), `tilt_first_obj` (0 base, 1 top), `tilt_static0`, plus `analytic_crit_deg` and `lp_crit_deg`;
- `contact_offset`, `n_contacts_stored`: the trial's slice of the contact arrays in the matching `.npz`.

Poses are 7 floats `(x, y, z, qw, qx, qy, qz)`: the asset's canonical frame (PartNet upright rotated to z-up, origin
at the collision-bbox centre, metres) to world, float64. **Towers** (`towers/towers_*.parquet`) have one row per
attempt; accepted rows (and the step-0 row with the floor objects) carry the full tower state (`tower_ids`,
`tower_scales`, `tower_poses` flattened n x 7, `support_edges`, tilt labels). See SPEC.md for every column.

## How it was generated

**Assets** (`data/stackgen/assets/<anno_id>.npz`, `index.csv`). Every PartNet shape (32,537, 0 failures) is scaled
so its largest side matches a per-category real-world size (Mug 0.12 m, Bowl 0.18, Chair 0.95, Table 1.2, Bed 2.0,
Refrigerator 1.75, Door 2.0, with subtype overrides such as floor lamp 1.6 m, pendulum clock 1.8 m, earbud 4 cm;
+-15% deterministic jitter per object). Collision geometry is a set of convex pieces (at most 64 per object, 48
vertices each) from a fast hierarchical surface split, so bowls, mugs, bins and open boxes keep their cavities.
Liquid parts are dropped. Mass, COM and inertia come from the pieces at one effective density per category, tuned
so each category's median mass hits a plausible value (Mug 0.35 kg, Chair 7, Table 20, Refrigerator 80). 4096
surface points with normals and PartNet part labels are stored per asset.

**Deterministic geometry** (`stackgen/geometry.py`, cached under `data/stackgen/geom/`): stable resting poses
of each object with their probabilities and analytic tilt margins, and upward-facing support patches (with the
PartNet part they belong to; cavity patches for containers).

**Pair sampling.** A split is drawn (90/5/5), then a base and a top from that split by a `scheme`: `uniform`
(uniform over assets, 15% of trials), `balanced` (category uniform, then asset, 15%) or `compat` (balanced base;
the top is the best size match among 24 balanced candidates, drawn with a log-normal size-ratio weight, 70%). The
base is placed in a rest pose (upright with probability 0.5 when it has one, else by rest probability), settled
alone, and yawed at random. **Proposal modes**: `guided` (55%: a stable pose of the top over a support patch of
the base, released from 2-10 mm), `random` (35%: random orientation over the base's bounding box, dropped from 2-20
mm above the base's top), `nest` (10%: the top dropped into a cavity patch), and `perturb` (30% of successes are
re-run as a child with the settled top shifted 2-15 cm, half the time also yawed up to 45 deg: hard negatives near
the decision boundary). Guided falls back to random when the top fits nowhere after 3 redraws (`fallback`).

**Physics** (`stackgen/sim.py`): MuJoCo 4.1, timestep 2 ms, friction 0.6 (sliding only, condim 3, no rolling
friction), elliptic friction cones, impratio 10, 3 no-slip iterations, stiff contacts (solref 0.01 s critically
damped, solimp 0.95-0.99, rest penetration ~0.01 mm). A box on a slab drifts < 0.1 mm in 10 s. "Rested" = every
object's maximum point speed below clip(1% of its bbox diagonal per s, 2, 10 mm/s) for 0.25 s.

**Stacked definition** (`stacked == True`): rested; the support graph says the base carries the top (> 5% of its
weight); the top touches nothing but the base (no floor contact, its lowest hull point > 1 mm above the floor);
the base carries 50-150% of the top's weight; the base moved at most clip(3% of its diagonal, 5 mm, 3 cm) and 5 deg
and is still on the floor; penetration at rest <= 5 mm. Towers accept a step under the same rules for the new
object, plus "no previously placed object moved".

**Tilt test** (stacked rows and accepted tower states). Gravity is tilted by angle theta toward each of 8 world
azimuths (objects pushed toward `(cos k*45 deg, sin k*45 deg)`), held 0.2-0.4 s; the stack fails if any object's bbox
corner moves more than clip(2% of its diagonal, 2, 10 mm). The critical angle is found by bisection (4 iterations,
bracket ~2.8 deg, warm-started from the previous direction), capped at 45 deg. With friction 0.6 everything slides
by ~31 deg, so 30.3 is effectively "as stable as friction allows". A value near 0.7 deg means "moved at the
smallest angle tried". Two analytic labels sit alongside: `analytic_*` (geometry module, rigid tipping on the
simulated support polygon with a friction limit) and `lp_*` (rigid-block equilibrium LP with a friction pyramid on
the simulated contact patches).

**Towers.** 1-3 objects on the floor (60% of multi-object starts are identical twins, which make pillars for
bridges), then up to 12 objects: each step tries up to 4 candidates (60% guided onto an exposed patch weighted
strongly toward the top of the tower, 25% bridge: an elongated object laid across two patches at similar height
on different objects 3-150 cm apart, 15% random drop) and keeps the first acceptable one; a tower stops after 3
failed steps, 12 objects or 5 minutes.

## How to load it

```python
import glob, numpy as np, pandas as pd
from stackgen.sim import Scene, Placement        # run from tim_experiments/stack_datagen
D = '../../data/stackgen/pairs'
cols = ['trial_id', 'shard', 'mode', 'base_id', 'top_id', 'base_cat', 'top_cat', 'base_scale', 'top_scale',
        'base_pose', 'top_pose', 'stacked', 'tilt_min_deg', 'tilt_crit_deg', 'contact_offset', 'n_contacts_stored']
files = sorted(glob.glob(f'{D}/pairs_*.parquet'))  # complete shards only (in-flight files start with '.')
df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
r = df[df.stacked].iloc[0]
z = np.load(f'{D}/{r.shard}.npz')                 # contacts of that shard; rows map to offsets[i]:offsets[i+1]
sl = slice(r.contact_offset, r.contact_offset + r.n_contacts_stored)
tb = (z['a'][sl] == 0) & (z['b'][sl] == 1)        # base-top contacts (a=-1 is the floor)
print(list(zip(z['part_name_a'][sl][tb], z['part_name_b'][sl][tb], z['force'][sl][tb])))
scene = Scene([Placement(r.base_id, r.base_pose[:3], r.base_pose[3:], r.base_scale),
               Placement(r.top_id, r.top_pose[:3], r.top_pose[3:], r.top_scale)])
print(scene.tilt_test(n_dirs=8, iters=4).crit_deg, r.tilt_crit_deg)   # reproduces the stored label
scene.render('pair.png')
```

For ~10^6 rows read only the columns you need (list columns are the expensive part; `stackgen.report.read_pairs`
converts them straight to 2-D numpy arrays). `mode` is a column: use `df['mode']`, not `df.mode`. A tower state:
`Scene([Placement(a, p[:3], p[3:], s) for a, p, s in zip(r.tower_ids, np.reshape(r.tower_poses, (-1, 7)),
r.tower_scales)])`; import `stackgen.gen_towers` first if you simulate big towers (it enlarges MuJoCo's arena).
`stackgen/dataset.py` is the PyTorch loader.

## Labels: definitions in one place

| label | meaning |
|---|---|
| `stacked` | the definition above; `outcome` names the first failing check (`blew_up`, `unrested`, `top_fell`, `base_moved`, `penetration`) |
| `tilt_crit_deg[k]` | critical tilt (deg) toward world azimuth k x 45 deg, whole pair (the base tipping or sliding on the floor counts), capped at 45 |
| `tilt_min_deg` | min over the 8 directions: "stable to this angle in every direction" |
| `tilt_mode[k]`, `tilt_first_obj[k]` | slide or topple, and which object moved first (0 base, 1 top) |
| `tilt_static0` | an untilted hold moves nothing; False = the rested state still rocks or creeps, so read its tilt as ~0 |
| `analytic_*`, `lp_*` | analytic estimates (see Tilt test); `lp_disagree` = LP and sim min differ by > 10 deg |
| `rel_pose` | top pose in the base's body frame (metres, base scale included) |
| `top_below_rim` | base top height minus the top's lowest point; > 0 = the top sits inside / below the base's top |
| contacts (`.npz`) | every active contact at rest: `a < b` (-1 floor), world point and normal (a -> b), normal and friction force, penetration, points in each object's canonical frame (unscaled), convex piece, PartNet part index and path |

Tilt azimuths are in the world frame. To express them in the base object's own frame (e.g. "chairs tip backwards
more easily"), subtract the base's yaw (`report.local_azimuth`; meaningful for upright bases, `base_is_upright`).

## Sampling bias and how to undo it

The data is deliberately not i.i.d. over object pairs:

- **Mode mix** (55/35/10 guided/random/nest) and **perturbed children** are design choices: condition on `mode`,
  and drop `perturb` rows (`parent_trial_id` set) for an i.i.d. view of first attempts.
- **Asset sampling**: `scheme == 'uniform'` rows (15%) are uniform over the assets of the split, so the big PartNet
  categories dominate (Table 30%, Chair 25%, Lamp 10%, StorageFurniture 8%). `balanced` and `compat` rows
  over-represent small categories and, for `compat`, size-compatible tops (tops are mostly small objects: mugs,
  bottles, knives, scissors, earphones, bowls).
- **Reweight any row to asset-uniform pairs** with
  `w = (base_p_uniform / base_p_asset) * (base_p_uniform / top_p_asset) / top_compat_wnorm` (balanced rows need only
  the first two factors). The weights are heavy-tailed: check the effective sample size `(sum w)^2 / sum w^2`
  (the report prints it); for `nest` it is tiny, so use the uniform scheme or condition instead.
- **Rest poses** are upright-favoured: divide by `base_rest_p` (and `top_rest_p`) and multiply by
  `base_rest_prob` to recover the geometry module's landing distribution.
- Not corrected by any weight: bases are redrawn when geometry fails or they do not settle alone (`base_tries`),
  and guided tops are redrawn up to 3 times when they fit nowhere (`top_resamples`), so guided rows are
  conditional on "some placement was found".

## Splits

`split` is a deterministic 90/5/5 hash of `anno_id` (`gen_pairs.split_of`). Both objects of a pair, and every
object of a tower, come from the same split, so val/test pairs contain only unseen objects (not unseen
categories). The audit checks this on every row.

## Audit (what was verified, and how)

`python -m stackgen.report` re-simulates a stratified sample of stored trials in fresh scenes built only from the
stored ids, scales and poses: stacked pairs from their final poses (definition at t = 0, then 4 s more simulation,
then the tilt test again), stacked and non-stacked pairs re-run from their start poses with the generator's own
labelling code, and accepted tower states (support graph, floor contacts, 4 s hold, tilt test). It also checks
invariants on every row (finite values, unit quaternions, `rel_pose` against the two absolute poses, the stacked
label against its components, contact offsets against the npz, splits, duplicates, masses against `index.csv`),
and re-checks every object shown in its galleries. Results: `report.md` section 1, `audit_*.csv`,
`audit_disagreements.csv`.

Results of the 04:21 run: 180,002 pair rows and 790 towers, with 1,390 trials re-simulated in 196 s. The re-run
at the end of generation overwrites `report.md`, so check there for the latest counts.

- **Stacked pairs rebuilt from their stored final poses** (400, 100 per mode). All 400 satisfy the stacked
  definition at t = 0, stay at rest through 4 more seconds, and are still stacked afterwards. An earlier run on a
  different sample got 398/400; the two failures did not move, and their load ratio drifted just over 1.5.
  - The tilt test reproduces the stored minimum within max(3 deg, 15%) in 395/400 cases, and within 1 deg in
    390/400.
  - The outliers go both ways (p1-10-1-1728: 6.7 deg stored vs 0.8 deg rebuilt; p1-17-0-1789: 2.6 vs 13.5).
    Rebuilding from poses alone drops the velocities and the solver's warm start, and that can tip a marginal state
    either way.
- **Replays from the start poses with the generator's own code** (800: 400 stacked, 80 for each of the 5 failure
  outcomes). 800/800 give the same outcome, final poses are bit-identical in 720/720 (blow-ups store no final pose),
  and the tilt label is identical in 400/400. The generator is deterministic.
- **Blow-ups.** 10 of the 25 "through floor" blow-ups are MuJoCo arena-memory artifacts (see below). No silent arena
  overflow was found in trials that did not blow up: 0 warnings in 720 random replays, and 0 in 100 pairs where both
  objects have 50 or more convex pieces. Such pairs are 12% of rows.
- **Accepted tower states** (65). All 65 satisfy the acceptance rule, have exactly the stored support graph, stay at
  rest over 4 s, and reproduce their tilt label.
- **Invariants on every row.** Over 180,002 pair rows there are no violations of these checks:
  - poses: finite, unit quaternions, `rel_pose` consistent with the two absolute poses to 1e-6 m;
  - labels: `stacked` equal to its components, `outcome` consistent with `stacked`, `tilt_min` equal to the minimum
    of the 8 directions, contact counts;
  - bookkeeping: splits match the md5 rule, no duplicates, perturb parents present, masses match `index.csv`.

  Contacts npz: 143 shards, 0 problems. Towers: 10 of 5,906 accepted states, in towers t1-0-8-3, t1-3-9-15 and
  t1-4-4-2, contain a stacked object that touches the floor (see below).
- **Galleries.** All 88 pairs and towers shown in the galleries passed the same re-check. Looking at the renders, I
  saw no hovering, no interpenetration and no "stacked" top touching the floor.

## Known problems and caveats

Ordered by how much they matter for training. Numbers are from the 04:21 report (180k pair rows, 790 towers).

- **"Stacked" includes tops that are barely off the floor.** The definition only needs the top's lowest point to be
  more than 1 mm above the floor and to touch nothing but the base. Of the stacked (non-perturb) pairs, 3.7% of
  tops are under 5 mm off the floor, 8.6% under 1 cm and 16% under 2 cm, and 380 are within 2 mm.
  - Some of these are genuine stacks on a thin base: a mug on a flat tray at 3 mm (p1-17-4-1685).
  - Others are a big object lying over a small one, close to the floor: a bottle on scissors at 3 mm
    (p1-7-2-1325), a mug on a knife at 4 mm (p1-17-3-1117), a cabinet on a keyboard at 5 mm (p1-15-2-332).

  If you want stacks that look like stacks, filter on `top_min_z` (for example > 1 cm) or `height_gain`.
- **Many positives are marginal.** 13% of stacked pairs have a minimum tilt under 1 deg; a value near 0.7 deg
  means "moved at the smallest angle tried". Accepted tower states get steadily more precarious: the median minimum
  tilt is 23 deg with 1 object, 3 deg with 5 and under 1 deg from 8 objects on. Only 1,950 of the 5,116 accepted tower
  placements keep 3 deg or more. Low-margin stacks include knives balanced on their ends (p1-10-0-1146). Condition on `tilt_min_deg`, or threshold it, instead of training on `stacked` alone.
- **Tilt labels have coarse resolution and describe the whole pair.** Bisection uses 4 iterations, so the bracket
  is about 2.8 deg. Results cap at about 30.3 deg, where sliding at friction 0.6 takes over. In about 10% of
  stacks it is the base, not the top, that moves first in the weakest direction.
  - Rebuilding a stacked state from its stored poses gives a different minimum tilt (more than 1 deg off) in about
    2.5% of cases, in either direction, because velocities and the solver's warm start are not stored. Treat that
    as label noise if you predict tilt from poses. The analytic and LP estimates run
  about 2 deg lower than simulation (r = 0.76, MAE 3.6-3.7 deg), so use the simulated labels as ground truth.
- **The `stacked` label is sensitive to the load-ratio threshold for wedged or nested tops.** The base must carry
  50-150% of the top's weight. When a top is clamped (in a container or between parts), contact forces can
  redistribute without anything moving. In the 04:11 audit, 2 of 400 stacks crossed 1.5 during a 4 s hold even
  though neither object moved (p1-15-2-1717, p1-8-3-257). Treat `top_load_frac` near 1.5 as a soft boundary.
- **Some `blew_up` rows are a memory limit, not physics.** The pair generator uses MuJoCo's default arena. On
  pairs of 64-piece objects (Keyboard, Earphone) the arena can run out of constraint memory, and the objects then
  fall through the floor. 10 of the 25 "through floor" blow-ups end `stacked` or `top_fell` when re-run with the
  64 MB arena that `gen_towers` uses. Examples: p1-1-0-1687, p1-7-0-1681, p1-5-1-1147, p1-13-4-21. That is only
  about 0.006% of rows, and no silent overflow was found in trials that did not blow up. The fix belongs in
  `gen_pairs.py`: set `spec.memory` as `gen_towers.py` does.
- **Tower objects can settle onto the floor later.** An object accepted a few mm above the floor can be pressed
  onto it by later steps, without moving past its own "moved" threshold.
  - t1-4-4-2: object 2, accepted at 1.0 mm, has a floor support edge by step 11.
  - t1-0-8-3: object 6, accepted at 1.4 mm, has one by step 10.
  - t1-3-9-15: object 5, accepted at 4.3 mm, lightly touches the floor from step 7.

  That makes 10 of 5,906 accepted states. Another 18 accepted objects sit within 2 mm of the floor. Drop or truncate
  tower states with a support edge `(i, -1)` for `i >= n_bases`. Precarious tower states can also creep:
  t1-0-6-11-3-1 (min tilt 0.76 deg) moved 10 mm over a 4 s hold in the 04:11 audit.
- **The physics is rigid, with no strength limits.** Anything can carry anything: a refrigerator on a table lamp
  (p1-10-2-892), a bed on a floor lamp (p1-16-1-283). Mass uses one density per category, which gives heavy
  outliers (grandfather clocks at 213 kg at the 95th percentile, big beds, fridges) and earbuds of about 2 g.
- **Some objects never settle** (from NOTES.md). About 10% of random-orientation drops keep rocking past the time
  limit and are labelled `unrested`. Some furniture rocks on uneven legs in the original meshes, which gives low
  tilt labels by design. Round objects never stop rolling, because rolling friction is off.
- **Guided rows are conditional on a fit.** Guided tops are redrawn when they fit nowhere. If no fit is found the
  trial falls back to a random drop (`fallback`; `mode_req` guided -> `mode` random), which stacks only about 2% of
  the time.
- **Importance weights are heavy-tailed.** For guided rows the effective sample size is about 100 out of 75k, so
  reweighted guided rates are unreliable. Use `scheme == 'uniform'` rows for unbiased rates.
- **Replay limits.** Pairs replay bit-identically from their start poses with the generator's code. Rebuilding a
  stacked state from its stored final poses (velocities zero) reproduces the tilt label within 1 deg in about 97.5%
  of cases (see the tilt item above). A tower step cannot be replayed exactly,
  because the in-memory state before each step is not stored. Accepted tower states do reproduce from their stored
  poses.
- **Residual jitter.** A few rebuilt states finish a 4 s hold just above the strict rest speed while moving less
  than 1 mm. This is not a labelling problem.
- Renders (`Scene.render`) show the convex collision pieces, not the original PartNet meshes.
- The pilot shards in `data/stackgen/pilot/` (4,431 pairs, earlier code) are not part of the dataset or the report.

## Licence and attribution

The geometry comes from **PartNet** (Mo et al., CVPR 2019), which is built on **ShapeNet** (Chang et al., 2015).
Their terms allow non-commercial research and educational use only. The assets under `data/stackgen/assets/`
(convex pieces, surface points) are derived meshes: do not redistribute them or the PartNet meshes; anyone who
wants to use the data needs their own PartNet access. The trial shards contain asset ids, poses, contact points
and labels, no meshes; share them inside the course team, and cite PartNet and ShapeNet in any write-up. This
dataset is for the UC Berkeley CS180 final project; it is not for commercial use.
