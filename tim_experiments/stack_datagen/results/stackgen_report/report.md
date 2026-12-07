# stackgen dataset report

Generated 2026-12-03 06:48 by `python -m stackgen.report` (total 185 s: read 14, invariants+stats 7, workers (audit, contacts, renders; 5 processes) 160, figures 4 in parallel). Data: `/run/media/tim/New/Cs180-final/cs180-final-project-fa26/data/stackgen/pairs`, `/run/media/tim/New/Cs180-final/cs180-final-project-fa26/data/stackgen/towers` (486 pair shards). Machine-readable numbers: `report.json`. Dataset card: `tim_experiments/stack_datagen/DATASET.md`.

## 1. Integrity audit

Re-simulated 1516 stored trials in fresh MuJoCo scenes (same `Scene` code and settings).

**Stacked pairs rebuilt from their stored final poses** (n=400, errors 0):

- satisfy the stacked definition at t=0 (top on base, no floor contact, pen <= 5 mm, load in [0.5, 1.5], base still where it started): **400/400** (100.0%)
- at rest over 4 s more simulation (no object moves beyond clip(3% diag, 5 mm, 3 cm) or 5 deg): **400/400** (100.0%); of these, 6 end the hold slightly above the strict rest speed (residual jitter, sub-mm motion)
- still stacked after the hold: **400/400** (100.0%)
- tilt test re-run from the rebuilt state reproduces the stored min tilt within max(3 deg, 15%): **399/400** (99.8%); |diff| median 0.00 deg, 90th pct 0.00 deg, within 1 deg: 397/400; `tilt_static0` agrees 399/400

| mode | n | t0_ok | at_rest | still_stacked | tilt_ok |
|---|---|---|---|---|---|
| guided | 100 | 100 | 100 | 100 | 100 |
| nest | 100 | 100 | 100 | 100 | 100 |
| perturb | 100 | 100 | 100 | 100 | 99 |
| random | 100 | 100 | 100 | 100 | 100 |


**Replays from the stored start poses with the generator's own `PairGen.simulate`** (n=800, errors 0):

- stacked trials: same outcome **400/400**; identical tilt min 400/400
- non-stacked trials: same outcome **400/400**
- bit-identical final poses: 720 of the 720 replays that have a final pose (blow-ups store none); median final pose diff 0 m

- sampled blow-ups (all reasons) (n=80): reproduce as blow-ups 80/80; MuJoCo warned "Insufficient arena memory for the number of constraints" in 7; re-run with a 64 MB arena (as gen_towers uses) **7 of 80 do not blow up** (outcomes {'blew_up': 73, 'stacked': 7}): those are a memory limit of the pair generator, not physics.
- all "through floor" blow-ups (n=150): reproduce as blow-ups 150/150; MuJoCo warned "Insufficient arena memory for the number of constraints" in 65; re-run with a 64 MB arena (as gen_towers uses) **65 of 150 do not blow up** (outcomes {'blew_up': 85, 'stacked': 38, 'top_fell': 21, 'unrested': 6}): those are a memory limit of the pair generator, not physics.
- silent arena overflow, the random replays above that did not blow up (n=720): same outcome on replay 720/720; MuJoCo arena warning in **0**; outcome different with a 64 MB arena in **0**  
- silent arena overflow, pairs where both objects have >= 50 convex pieces (no blow-up stored; 11.6% of all rows) (n=100): same outcome on replay 100/100; MuJoCo arena warning in **0**; outcome different with a 64 MB arena in **0**  

Outcome confusion (rows stored, columns re-run):

| outcome_stored | base_moved | blew_up | penetration | stacked | top_fell | unrested |
|---|---|---|---|---|---|---|
| base_moved | 80 | 0 | 0 | 0 | 0 | 0 |
| blew_up | 0 | 80 | 0 | 0 | 0 | 0 |
| penetration | 0 | 0 | 80 | 0 | 0 | 0 |
| stacked | 0 | 0 | 0 | 400 | 0 | 0 |
| top_fell | 0 | 0 | 0 | 0 | 80 | 0 |
| unrested | 0 | 0 | 0 | 0 | 0 | 80 |


**Accepted tower states rebuilt from stored poses** (n=66, errors 0):

- state satisfies the acceptance rule (every stacked object supported by the tower, none touching the floor, pen <= 5 mm, new object load in [0.5, 1.5]): **65/66**; floor-touching stacked objects in 1, unsupported objects in 0
- support graph identical to stored `support_edges`: 65/66
- at rest over 4 s more (no object moves beyond its threshold): **66/66** (4 with residual sub-threshold jitter at the end)
- tilt min reproduced: **66/66** (|diff| median 0.00 deg)


**Every pair and tower shown in the galleries was re-checked the same way** (rebuilt, stacked/accepted definition at t=0, 4 s hold): **87/88** pass (verdict printed on each tile).


All disagreements (86) are listed in `audit_disagreements.csv`; first 40:

| kind | trial_id | mode | problem |
|---|---|---|---|
| pair hold | p1-15-7-1711 | guided | minor: still above the rest speed at the end of the hold, but moved only 0.1 mm |
| pair hold | p1-2-10-1759 | guided | minor: still above the rest speed at the end of the hold, but moved only 0.0 mm |
| pair hold | p1-4-1-1208 | nest | minor: still above the rest speed at the end of the hold, but moved only 1.5 mm |
| pair hold | p1-15-24-10 | nest | minor: still above the rest speed at the end of the hold, but moved only 0.1 mm |
| pair hold | p1-10-26-1274p | perturb | tilt min 20.53 stored vs 7.03 re-run |
| pair hold | p1-12-7-1668p | perturb | minor: still above the rest speed at the end of the hold, but moved only 0.2 mm |
| pair hold | p1-10-1-519p | perturb | minor: still above the rest speed at the end of the hold, but moved only 0.1 mm |
| pair replay | p1-15-10-1349 | guided | blow-up reproduces, but it is MuJoCo running out of arena memory (warning: True); with a 64 MB arena the trial ends stacked |
| pair replay | p1-17-25-1683 | guided | blow-up reproduces, but it is MuJoCo running out of arena memory (warning: True); with a 64 MB arena the trial ends stacked |
| pair replay | p1-8-26-1050 | guided | blow-up reproduces, but it is MuJoCo running out of arena memory (warning: True); with a 64 MB arena the trial ends stacked |
| pair replay | p1-13-14-198 | guided | blow-up reproduces, but it is MuJoCo running out of arena memory (warning: True); with a 64 MB arena the trial ends stacked |
| pair replay | p1-3-12-1503 | guided | blow-up reproduces, but it is MuJoCo running out of arena memory (warning: True); with a 64 MB arena the trial ends stacked |
| pair replay | p1-15-14-999 | guided | blow-up reproduces, but it is MuJoCo running out of arena memory (warning: True); with a 64 MB arena the trial ends stacked |
| pair replay | p1-14-5-460 | guided | blow-up reproduces, but it is MuJoCo running out of arena memory (warning: True); with a 64 MB arena the trial ends stacked |
| tower | t1-0-5-8-5-3 |  | minor: above the rest speed at the end of the hold, moved at most 0.0 mm |
| tower | t1-0-8-7-10-0 |  | support edges differ (missing [(3, 1)], extra []) |
| tower | t1-1-15-16-6-0 |  | minor: above the rest speed at the end of the hold, moved at most 0.1 mm |
| tower | t1-1-50-6-6-0 |  | minor: above the rest speed at the end of the hold, moved at most 0.2 mm |
| tower | t1-4-1-11-10-2 |  | minor: above the rest speed at the end of the hold, moved at most 0.1 mm |
| tower | t1-4-13-6-6-0 |  | objects [1] touch the floor |
| blow-up artifact | p1-5-1-1335 | random | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends top_fell |
| blow-up artifact | p1-10-17-1096 | random | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends unrested |
| blow-up artifact | p1-3-17-583 | guided | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends stacked |
| blow-up artifact | p1-0-10-131 | random | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends unrested |
| blow-up artifact | p1-11-23-286 | random | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends top_fell |
| blow-up artifact | p1-2-18-684p | perturb | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends stacked |
| blow-up artifact | p1-12-15-154 | guided | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends stacked |
| blow-up artifact | p1-13-9-168 | random | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends top_fell |
| blow-up artifact | p1-15-14-999 | guided | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends stacked |
| blow-up artifact | p1-13-4-21 | random | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends top_fell |
| blow-up artifact | p1-1-17-513 | random | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends top_fell |
| blow-up artifact | p1-0-20-739 | random | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends top_fell |
| blow-up artifact | p1-0-20-1609 | guided | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends unrested |
| blow-up artifact | p1-11-15-1382 | guided | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends stacked |
| blow-up artifact | p1-6-3-1529 | guided | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends stacked |
| blow-up artifact | p1-9-12-1795 | random | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends top_fell |
| blow-up artifact | p1-6-11-73 | guided | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends stacked |
| blow-up artifact | p1-1-0-1687 | guided | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends stacked |
| blow-up artifact | p1-5-12-814 | random | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends top_fell |
| blow-up artifact | p1-9-14-1783p | perturb | stored blew_up (through floor); MuJoCo arena memory ran out; with a 64 MB arena it ends unrested |


### Invariants over all rows

Pairs:

| check | n_checked | n_fail | examples | note |
|---|---|---|---|---|
| trial_id unique | 965643 | 0 |  |  |
| no duplicate trials (same ids and start poses) | 965643 | 0 |  |  |
| split == split_base == split_top | 965643 | 0 |  |  |
| split matches md5(anno_id) for base and top | 965643 | 0 |  |  |
| start poses finite (all rows) | 965643 | 0 |  |  |
| final poses finite (rows that did not blow up) | 964895 | 0 |  |  |
| final poses missing <=> blew_up | 965643 | 0 |  |  |
| mass / scale / init_pen finite and > 0 (masses) | 965643 | 0 |  |  |
| label inputs finite (rows that did not blow up) | 964895 | 0 |  |  |
| tilt_crit_deg (8) finite for stacked rows | 357941 | 0 |  |  |
| tilt labels only on stacked rows | 965643 | 0 |  |  |
| base_pose0 quaternion unit (|1-|q|| < 1e-6) | 965643 | 0 |  |  |
| top_pose0 quaternion unit (|1-|q|| < 1e-6) | 965643 | 0 |  |  |
| base_pose quaternion unit (|1-|q|| < 1e-6) | 964895 | 0 |  |  |
| top_pose quaternion unit (|1-|q|| < 1e-6) | 964895 | 0 |  |  |
| rel_pose quaternion unit (|1-|q|| < 1e-6) | 964895 | 0 |  |  |
| rel_pose == base_pose^-1 o top_pose (1e-6 m, 1e-3 deg) | 964895 | 0 |  |  |
| top_on_base => no top-floor contact, top above floor, load >= 0.5 | 402729 | 0 |  |  |
| base_stayed => base corner disp <= thr and rot <= 5 deg | 808409 | 0 |  |  |
| stacked == rested & top_on_base & base_stayed & pen <= 5 mm & load <= 1.5 | 965643 | 0 |  |  |
| outcome == "stacked" <=> stacked | 965643 | 0 |  |  |
| stacked => base-top contacts with force | 357941 | 0 |  |  |
| tilt_min_deg == min(tilt_crit_deg) | 357941 | 0 |  |  |
| 0 < tilt crit <= 45 | 357941 | 0 |  |  |
| n_contacts_stored == tb + top_floor + base_floor | 964895 | 0 |  |  |
| warning: stacked top within 1-2 mm of the floor (borderline FLOOR_GAP) | 357941 | 1889 | p1-0-0-337, p1-0-0-895, p1-0-0-1109, p1-0-0-1292, p1-0-0-1335, p1-0-1-4, p1-0-1-180, p1-0-1-888 | not a violation; such tops can settle onto the floor if disturbed |
| info: blow-ups that went "through floor" (see audit: arena memory) | 748 | 154 | p1-0-3-1245, p1-0-4-682, p1-0-9-370, p1-0-9-740, p1-0-10-131, p1-0-11-1550, p1-0-13-433, p1-0-16-1023 | count of blow-ups by this reason, not a violation |
| perturb child: parent row present | 91054 | 0 |  | a parent may sit in a shard not read when --max-rows is set |
| perturb child: parent stacked, same assets, base starts at parent final pose | 91054 | 0 |  |  |
| base_mass == index.csv mass x scale^3 (rel 1%; index.csv rounds to 4 digits) | 965643 | 0 |  |  |
| top_mass == index.csv mass x scale^3 (rel 1%; index.csv rounds to 4 digits) | 965643 | 0 |  |  |


Towers:

| check | n_checked | n_fail | examples | note |
|---|---|---|---|---|
| trial_id unique | 104743 | 0 |  |  |
| accepted: len(tower_poses) == 7 n_after, len(ids) == n_after | 27534 | 0 |  |  |
| accepted: tower poses finite | 27534 | 0 |  |  |
| accepted: quaternions unit (1e-6) | 27534 | 0 |  |  |
| accepted: row pose == last tower pose | 27534 | 0 |  |  |
| accepted: every object in the tower split (md5) | 27534 | 0 |  |  |
| attempt: obj_split == split | 101007 | 0 |  |  |
| accepted => rested, nothing moved, new object on the tower not the floor, load in [0.5,1.5], pen <= 5 mm | 23798 | 0 |  |  |
| accepted: no stacked object (index >= n_bases) has a floor support edge | 27534 | 36 | t1-0-8-3-10-0, t1-0-8-3-11-3, t1-0-8-3-13-1, t1-0-8-3-14-1, t1-0-42-3-5-2, t1-0-42-3-6-3, t1-0-42-3-8-1, t1-0-42-3-11-2 |  |
| warning: accepted object within 1-2 mm of the floor (borderline) | 23798 | 86 | t1-0-0-0-2-0, t1-0-3-13-11-2, t1-0-3-13-12-1, t1-0-7-0-2-2, t1-0-7-0-8-3, t1-0-8-3-6-0, t1-0-13-3-3-1, t1-0-19-7-8-3 | not a violation at acceptance; it can sink onto the floor in later steps |
| tower_final_height == max accepted tower_height | 3736 | 0 |  |  |
| tower_n_objects == max accepted n_after | 3736 | 0 |  |  |
| accepted states (contacts npz): no object above the floor objects touches the floor | 27534 | 40 | t1-0-8-3-10-0, t1-0-8-3-11-3, t1-0-8-3-13-1, t1-0-8-3-14-1, t1-0-42-3-5-2, t1-0-42-3-6-3, t1-0-42-3-8-1, t1-0-42-3-11-2 | any active floor contact, even one carrying < 5% of the weight |


Contacts npz: 739 shards checked (offsets, trial order, array lengths, a<b, unit normals, non-negative forces); problems in 0.


## 2. Numbers

Pairs: **965,643 trials**, 357,941 stacked, 32,537 distinct assets (24 categories), 543 distinct (base, top) category pairs with at least one stack. Splits: {'train': 869249, 'test': 48280, 'val': 48114}. Outcomes: {'top_fell': 463536, 'stacked': 357941, 'unrested': 129812, 'base_moved': 10759, 'penetration': 2847, 'blew_up': 748}; blow-up reasons: {'too fast': 594, 'through floor': 154}.

Towers: **3,736 towers**, 104,743 attempt rows, 23,798 accepted placements.

### Stacked rate by proposal mode

| mode | n | stacked | rate | ci_lo | ci_hi |
|---|---|---|---|---|---|
| guided | 400010 | 240561 | 0.601 | 0.600 | 0.603 |
| nest | 64239 | 33375 | 0.520 | 0.516 | 0.523 |
| perturb | 91054 | 53899 | 0.592 | 0.589 | 0.595 |
| random | 410340 | 30106 | 0.073 | 0.073 | 0.074 |


By requested mode -> mode used (fallbacks; perturb excluded):

| mode_req | mode | n | stacked | rate | ci_lo | ci_hi |
|---|---|---|---|---|---|---|
| guided | guided | 381654 | 229766 | 0.602 | 0.600 | 0.604 |
| guided | random | 99652 | 2174 | 0.022 | 0.021 | 0.023 |
| nest | guided | 18356 | 10795 | 0.588 | 0.581 | 0.595 |
| nest | nest | 64239 | 33375 | 0.520 | 0.516 | 0.523 |
| nest | random | 4700 | 75 | 0.016 | 0.013 | 0.020 |
| random | random | 305988 | 27857 | 0.091 | 0.090 | 0.092 |


By sampling scheme (perturb excluded) and scheme x mode:

| scheme | n | stacked | rate | ci_lo | ci_hi |
|---|---|---|---|---|---|
| balanced | 131256 | 41220 | 0.314 | 0.312 | 0.317 |
| compat | 612259 | 226999 | 0.371 | 0.370 | 0.372 |
| uniform | 131074 | 35823 | 0.273 | 0.271 | 0.276 |

| scheme | mode | n | stacked | rate | ci_lo | ci_hi |
|---|---|---|---|---|---|---|
| balanced | guided | 53258 | 32521 | 0.611 | 0.606 | 0.615 |
| balanced | nest | 9659 | 4608 | 0.477 | 0.467 | 0.487 |
| balanced | perturb | 12369 | 7833 | 0.633 | 0.625 | 0.642 |
| balanced | random | 68339 | 4091 | 0.060 | 0.058 | 0.062 |
| compat | guided | 295115 | 178916 | 0.606 | 0.604 | 0.608 |
| compat | nest | 44573 | 25424 | 0.570 | 0.566 | 0.575 |
| compat | perturb | 67910 | 38265 | 0.563 | 0.560 | 0.567 |
| compat | random | 272571 | 22659 | 0.083 | 0.082 | 0.084 |
| uniform | guided | 51637 | 29124 | 0.564 | 0.560 | 0.568 |
| uniform | nest | 10007 | 3343 | 0.334 | 0.325 | 0.343 |
| uniform | perturb | 10775 | 7801 | 0.724 | 0.715 | 0.732 |
| uniform | random | 69430 | 3356 | 0.048 | 0.047 | 0.050 |


### Bias-corrected rates (asset-uniform pairs)

Importance weights from SPEC: `w = (p_u/base_p_asset)(p_u/top_p_asset)/top_compat_wnorm`, perturb rows excluded. The `uniform`-scheme raw rate is an independent unbiased estimate (should agree within noise).

| mode | raw | reweighted | se | ESS | n | uniform_scheme | n_uniform |
|---|---|---|---|---|---|---|---|
| guided | 0.601 | 0.565 | 0.011 | 2023.369 | 400010 | 0.564 | 51637 |
| random | 0.073 | 0.052 | 0.003 | 6205.375 | 410340 | 0.048 | 69430 |
| nest | 0.520 | 0.318 | 0.014 | 1037.705 | 64239 | 0.334 | 10007 |
| all_modes_as_sampled | 0.348 | 0.270 | 0.005 | 8084.931 | 874589 | 0.273 | 131074 |


### Category matrix

![category matrix](fig_category_matrix.png)

Best and worst base categories (guided, all schemes; with the unbiased uniform-scheme rate):

| base_cat | n | stacked | rate | ci_lo | ci_hi | n_uniform | rate_uniform |
|---|---|---|---|---|---|---|---|
| Dishwasher | 18474 | 14563 | 0.788 | 0.782 | 0.794 | 591 | 0.638 |
| Microwave | 18427 | 14128 | 0.767 | 0.761 | 0.773 | 568 | 0.555 |
| Refrigerator | 17931 | 13448 | 0.750 | 0.744 | 0.756 | 568 | 0.611 |
| Bed | 18213 | 13618 | 0.748 | 0.741 | 0.754 | 533 | 0.666 |
| StorageFurniture | 23359 | 17285 | 0.740 | 0.734 | 0.746 | 5550 | 0.631 |
| Table | 38170 | 25941 | 0.680 | 0.675 | 0.684 | 20464 | 0.629 |
| TrashCan | 16982 | 11342 | 0.668 | 0.661 | 0.675 | 502 | 0.460 |
| Door | 17305 | 11075 | 0.640 | 0.633 | 0.647 | 579 | 0.553 |
| Clock | 17135 | 10881 | 0.635 | 0.628 | 0.642 | 964 | 0.496 |
| Keyboard | 18185 | 11517 | 0.633 | 0.626 | 0.640 | 337 | 0.409 |
| Laptop | 16160 | 10144 | 0.628 | 0.620 | 0.635 | 724 | 0.463 |
| Chair | 30464 | 18952 | 0.622 | 0.617 | 0.628 | 13974 | 0.541 |
| Vase | 13343 | 7358 | 0.551 | 0.543 | 0.560 | 788 | 0.435 |
| Bowl | 10836 | 5858 | 0.541 | 0.531 | 0.550 | 100 | 0.430 |
| Bag | 15097 | 7823 | 0.518 | 0.510 | 0.526 | 203 | 0.330 |
| Display | 17235 | 8718 | 0.506 | 0.498 | 0.513 | 1386 | 0.377 |
| Scissors | 15017 | 7545 | 0.502 | 0.494 | 0.510 | 71 | 0.507 |
| Mug | 8691 | 4088 | 0.470 | 0.460 | 0.481 | 58 | 0.379 |
| Lamp | 15202 | 7077 | 0.466 | 0.458 | 0.473 | 2611 | 0.376 |
| Hat | 14686 | 6238 | 0.425 | 0.417 | 0.433 | 270 | 0.333 |
| Bottle | 11385 | 4703 | 0.413 | 0.404 | 0.422 | 275 | 0.280 |
| Faucet | 8578 | 2880 | 0.336 | 0.326 | 0.346 | 244 | 0.225 |
| Knife | 12348 | 3751 | 0.304 | 0.296 | 0.312 | 239 | 0.234 |
| Earphone | 6787 | 1628 | 0.240 | 0.230 | 0.250 | 38 | 0.105 |


Top categories (guided):

| top_cat | n | stacked | rate | ci_lo | ci_hi | n_uniform | rate_uniform |
|---|---|---|---|---|---|---|---|
| Keyboard | 11408 | 9815 | 0.860 | 0.854 | 0.867 | 514 | 0.916 |
| Microwave | 9818 | 8112 | 0.826 | 0.819 | 0.834 | 459 | 0.810 |
| Dishwasher | 6915 | 5407 | 0.782 | 0.772 | 0.791 | 212 | 0.750 |
| Scissors | 19847 | 15242 | 0.768 | 0.762 | 0.774 | 435 | 0.876 |
| Bag | 13663 | 9959 | 0.729 | 0.721 | 0.736 | 547 | 0.706 |
| Display | 13172 | 9570 | 0.727 | 0.719 | 0.734 | 2369 | 0.669 |
| Laptop | 12124 | 8659 | 0.714 | 0.706 | 0.722 | 1085 | 0.755 |
| StorageFurniture | 8490 | 5811 | 0.684 | 0.674 | 0.694 | 2677 | 0.654 |
| Clock | 15080 | 10038 | 0.666 | 0.658 | 0.673 | 1588 | 0.700 |
| TrashCan | 11834 | 7876 | 0.666 | 0.657 | 0.674 | 879 | 0.643 |
| Bowl | 23064 | 15178 | 0.658 | 0.652 | 0.664 | 874 | 0.749 |
| Refrigerator | 4134 | 2607 | 0.631 | 0.616 | 0.645 | 148 | 0.568 |
| Hat | 16533 | 10393 | 0.629 | 0.621 | 0.636 | 847 | 0.662 |
| Vase | 19020 | 11371 | 0.598 | 0.591 | 0.605 | 3687 | 0.611 |
| Earphone | 35270 | 18886 | 0.535 | 0.530 | 0.541 | 1104 | 0.617 |
| Mug | 36365 | 19309 | 0.531 | 0.526 | 0.536 | 1025 | 0.731 |
| Lamp | 19960 | 10429 | 0.522 | 0.516 | 0.529 | 8592 | 0.501 |
| Bottle | 27647 | 14305 | 0.517 | 0.512 | 0.523 | 2111 | 0.607 |
| Faucet | 21256 | 10942 | 0.515 | 0.508 | 0.521 | 2892 | 0.607 |
| Door | 3644 | 1869 | 0.513 | 0.497 | 0.529 | 250 | 0.436 |
| Table | 11985 | 6076 | 0.507 | 0.498 | 0.516 | 7101 | 0.487 |
| Bed | 1840 | 929 | 0.505 | 0.482 | 0.528 | 70 | 0.571 |
| Knife | 40011 | 20178 | 0.504 | 0.499 | 0.509 | 2181 | 0.667 |
| Chair | 16930 | 7600 | 0.449 | 0.441 | 0.456 | 9990 | 0.414 |


### Stability (multi-direction tilt test)

Stacked, non-perturb pairs (n=304,042): min tilt median **8.2 deg** (25-75%: 2.9-18.3; 10-90%: 0.8-27.3). Fraction stable beyond 5 / 10 / 20 deg in every direction: **62.3% / 43.6% / 22.4%**; below 1 deg: 13.1%; `tilt_static0 == False` (still rocking when "rested"): 0.9%.

Where the top ends up (stacked, non-perturb): lowest point of the top above the floor median 29.8 cm; **3.7% under 5 mm, 8.5% under 1 cm, 16.1% under 2 cm** (stacked by definition, but a flat top lying over a thin base is barely off the floor); stack adds no height (gain <= 0, e.g. nested): 15.3%; median height gain 7 cm; top more than 2 cm below the base top (inside / nested): 46.1%.

![tilt](fig_tilt.png)

| mode | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| guided | 240561.000 | 10.845 | 9.554 | 0.016 | 2.668 | 7.469 | 18.281 | 30.344 |
| nest | 33375.000 | 11.533 | 9.202 | 0.016 | 3.384 | 9.469 | 18.344 | 30.344 |
| perturb | 53899.000 | 11.725 | 9.549 | 0.016 | 3.219 | 9.281 | 19.344 | 30.344 |
| random | 30106.000 | 13.242 | 9.680 | 0.065 | 4.219 | 11.531 | 21.531 | 30.344 |


By base category (sorted by median):

| base_cat | n | median | p25 | p75 | gt5 | gt10 |
|---|---|---|---|---|---|---|
| Bottle | 5082 | 4.219 | 1.406 | 8.262 | 0.436 | 0.177 |
| Lamp | 8758 | 4.988 | 1.406 | 10.531 | 0.499 | 0.262 |
| Refrigerator | 15835 | 5.176 | 1.406 | 12.719 | 0.508 | 0.330 |
| Faucet | 3293 | 6.344 | 2.531 | 13.531 | 0.560 | 0.337 |
| Vase | 10568 | 6.719 | 2.637 | 15.344 | 0.577 | 0.368 |
| Door | 13658 | 6.755 | 1.773 | 20.094 | 0.563 | 0.407 |
| Bag | 9266 | 7.031 | 2.773 | 15.719 | 0.596 | 0.392 |
| TrashCan | 17604 | 7.031 | 2.415 | 16.719 | 0.590 | 0.411 |
| StorageFurniture | 22515 | 7.281 | 2.535 | 16.344 | 0.601 | 0.407 |
| Knife | 3996 | 7.531 | 2.647 | 20.531 | 0.601 | 0.427 |
| Scissors | 8195 | 7.552 | 2.219 | 22.625 | 0.591 | 0.439 |
| Mug | 7845 | 7.736 | 2.829 | 19.531 | 0.613 | 0.437 |
| Clock | 12842 | 8.531 | 2.773 | 21.531 | 0.623 | 0.449 |
| Display | 9991 | 8.656 | 3.031 | 18.281 | 0.639 | 0.454 |
| Dishwasher | 16887 | 8.844 | 3.195 | 18.281 | 0.645 | 0.461 |
| Chair | 23952 | 8.844 | 3.615 | 16.719 | 0.667 | 0.447 |
| Earphone | 2009 | 8.959 | 3.207 | 17.531 | 0.654 | 0.462 |
| Table | 30773 | 9.281 | 3.229 | 19.719 | 0.662 | 0.468 |
| Bed | 19963 | 9.486 | 3.219 | 19.094 | 0.654 | 0.470 |
| Bowl | 12842 | 9.531 | 3.211 | 20.531 | 0.650 | 0.477 |
| Hat | 7860 | 9.531 | 3.316 | 20.906 | 0.661 | 0.476 |
| Microwave | 15896 | 9.656 | 3.219 | 22.344 | 0.661 | 0.484 |
| Laptop | 11400 | 12.094 | 3.906 | 26.344 | 0.703 | 0.540 |
| Keyboard | 13012 | 14.906 | 4.219 | 25.719 | 0.731 | 0.585 |


![polar](fig_tilt_polar.png)


Slide vs topple at the weakest direction: {'topple': 237249, 'slide': 66793}; object that moved first: {'top': 271921, 'base': 32121}; over all 8 directions: {'slide': 909004, 'topple': 1523332} ('' = capped at 45 deg).

| base_cat | slide | topple |
|---|---|---|
| Bag | 1851 | 7415 |
| Bed | 4094 | 15869 |
| Bottle | 845 | 4237 |
| Bowl | 1730 | 11112 |
| Chair | 3896 | 20056 |
| Clock | 3310 | 9532 |
| Dishwasher | 3853 | 13034 |
| Display | 2442 | 7549 |
| Door | 4813 | 8845 |
| Earphone | 479 | 1530 |
| Faucet | 375 | 2918 |
| Hat | 1681 | 6179 |
| Keyboard | 3680 | 9332 |
| Knife | 444 | 3552 |
| Lamp | 2343 | 6415 |
| Laptop | 2428 | 8972 |
| Microwave | 3366 | 12530 |
| Mug | 1070 | 6775 |
| Refrigerator | 5365 | 10470 |
| Scissors | 1110 | 7085 |
| StorageFurniture | 6418 | 16097 |
| Table | 5711 | 25062 |
| TrashCan | 3506 | 14098 |
| Vase | 1983 | 8585 |


### Simulated tilt vs analytic labels

| label | subset | n | pearson | spearman | bias | mae | frac_within_5 | frac_analytic_gt_sim_by_10 |
|---|---|---|---|---|---|---|---|---|
| analytic | all | 304042 | 0.761 | 0.754 | -2.066 | 3.726 | 0.772 | 0.014 |
| analytic | static0 | 301318 | 0.760 | 0.753 | -2.082 | 3.739 | 0.771 | 0.014 |
| analytic | per direction (8 values/pair) | 2432336 | 0.790 |  | -2.081 |  |  |  |
| lp | all | 301176 | 0.764 | 0.761 | -2.325 | 3.565 | 0.785 | 0.009 |
| lp | static0 | 298576 | 0.763 | 0.760 | -2.349 | 3.575 | 0.784 | 0.009 |
| lp | per direction (8 values/pair) | 2356065 | 0.821 |  | -2.420 |  |  |  |


`bias` = estimate - simulation (deg). `static0` = only pairs whose untilted hold moves nothing.

![sim vs analytic](fig_sim_vs_analytic.png)


### Contacts: what gets stood on

Per stacked pair, the base part and the top part carrying the most base-top normal force (357,941 stacked pairs from 486 contact shards). Part labels are the deepest non-generic component of the PartNet path (`coarse_part`).

Most stood-on base parts over all categories: body (61,505), tabletop (29,310), container (22,089), chair_seat (18,684), door_body (11,860), clock_body (10,157), key (9,573), mattress (9,527), handle (9,292), top_panel (9,040), bag_body (8,253), door (7,016), display_screen (6,740), cover_lid (5,809), bed_frame (5,777)

Base parts (category, part):

| base_cat | part | pairs |
|---|---|---|
| Table | tabletop | 29310 |
| Chair | chair_seat | 18684 |
| Dishwasher | body | 17068 |
| Microwave | body | 16979 |
| Refrigerator | body | 16493 |
| Bowl | container | 12748 |
| Door | door_body | 11860 |
| Clock | clock_body | 10157 |
| Keyboard | key | 9573 |
| Bed | mattress | 9527 |
| Vase | container | 9326 |
| StorageFurniture | top_panel | 8936 |
| Bag | bag_body | 8253 |
| Mug | body | 7771 |
| Display | display_screen | 6740 |
| Scissors | handle | 6060 |
| TrashCan | cover_lid | 5809 |
| Bed | bed_frame | 5777 |
| Keyboard | frame | 4973 |
| Laptop | keyboard | 4902 |
| Lamp | lamp_shade | 4770 |
| TrashCan | container_bottom | 4499 |
| Door | outside_frame | 4078 |
| Hat | crown | 3980 |
| Laptop | base_side | 3788 |


Parts of the top that touch the base (category, part):

| top_cat | part | pairs |
|---|---|---|
| Mug | body | 25289 |
| Bottle | body | 19576 |
| Scissors | handle | 17088 |
| Bowl | container | 15840 |
| Knife | handle | 15754 |
| Bag | bag_body | 13284 |
| Vase | container | 11381 |
| Laptop | base_side | 10554 |
| Microwave | body | 10534 |
| Clock | clock_body | 9823 |
| Keyboard | frame | 9616 |
| Earphone | earcup_pad | 7145 |
| Display | base | 6612 |
| Lamp | lamp_shade | 6490 |
| Earphone | cable | 6233 |
| Keyboard | key | 5766 |
| Knife | guard | 5763 |
| Bowl | bottom | 5364 |
| Display | display_screen | 4921 |
| Hat | panel | 4873 |
| Table | tabletop | 4658 |
| Knife | blade | 4514 |
| Dishwasher | body | 4495 |
| Lamp | lamp_base_part | 4343 |
| Faucet | vertical_support | 4303 |


Most common (base part, top part) combinations:

| base part | top part | pairs |
|---|---|---|
| body | body | 10341 |
| container | body | 6279 |
| body | container | 4483 |
| body | handle | 4294 |
| container | handle | 4231 |
| tabletop | body | 3104 |
| body | bag_body | 2945 |
| handle | body | 2927 |
| body | base | 2800 |
| body | base_side | 2402 |
| chair_seat | body | 2300 |
| clock_body | body | 2118 |
| body | frame | 2093 |
| door_body | body | 2020 |
| body | clock_body | 1917 |
| key | body | 1749 |
| handle | handle | 1717 |
| bag_body | body | 1693 |
| chair_seat | container | 1678 |
| container | container | 1603 |
| tabletop | container | 1595 |
| tabletop | leg | 1591 |
| bag_body | handle | 1574 |
| mattress | body | 1483 |
| key | handle | 1405 |


Full PartNet paths of the most stood-on base parts:

| base_cat | part path | pairs |
|---|---|---|
| Table | table/regular_table/tabletop/tabletop_surface/board | 22167 |
| Dishwasher | dishwasher/body/frame | 17062 |
| Microwave | microwave/body/frame | 16979 |
| Refrigerator | refrigerator/body/frame | 16477 |
| Bowl | bowl/container | 12748 |
| Door | door_set/door/door_body/surface_board | 10474 |
| Chair | chair/chair_seat/seat_surface/seat_soft_surface | 9982 |
| Keyboard | keyboard/key | 9573 |
| Vase | pot/body/container | 9326 |
| StorageFurniture | storage_furniture/cabinet/cabinet_frame/top_panel | 8936 |
| Chair | chair/chair_seat/seat_surface/seat_hard_surface | 7804 |
| Mug | mug/body | 7771 |
| Display | display/display_screen/frame | 6736 |
| Clock | clock/normal_clock/clock_body/frame | 6493 |
| Scissors | scissors/blade_handle_set/handle | 6060 |


Towers: part of the supporting object carrying the newest object (accepted steps):

| part path | steps |
|---|---|
| microwave/body/frame | 1022 |
| scissors/blade_handle_set/handle | 1008 |
| mug/body | 954 |
| bowl/container | 863 |
| dishwasher/body/frame | 822 |
| keyboard/key | 666 |
| pot/body/container | 664 |
| display/display_screen/frame | 620 |
| refrigerator/body/frame | 593 |
| table/regular_table/tabletop/tabletop_surface/board | 576 |
| cutting_instrument/knife/handle_side/handle | 567 |
| cutting_instrument/knife/blade_side/blade | 557 |


### Perturbation children

Outcomes: {'stacked': 53899, 'top_fell': 29613, 'unrested': 6336, 'base_moved': 820, 'penetration': 309, 'blew_up': 77}

| dbin | n | stacked | rate | ci_lo | ci_hi |
|---|---|---|---|---|---|
| (0.019, 0.03] | 6968 | 5660 | 0.812 | 0.803 | 0.821 |
| (0.03, 0.04] | 7064 | 5382 | 0.762 | 0.752 | 0.772 |
| (0.04, 0.05] | 6883 | 4904 | 0.712 | 0.702 | 0.723 |
| (0.05, 0.06] | 6954 | 4719 | 0.679 | 0.668 | 0.689 |
| (0.06, 0.07] | 7029 | 4470 | 0.636 | 0.625 | 0.647 |
| (0.07, 0.08] | 7201 | 4360 | 0.605 | 0.594 | 0.617 |
| (0.08, 0.09] | 6972 | 4049 | 0.581 | 0.569 | 0.592 |
| (0.09, 0.1] | 6840 | 3715 | 0.543 | 0.531 | 0.555 |
| (0.1, 0.11] | 7057 | 3652 | 0.518 | 0.506 | 0.529 |
| (0.11, 0.12] | 6981 | 3435 | 0.492 | 0.480 | 0.504 |
| (0.12, 0.13] | 7008 | 3304 | 0.471 | 0.460 | 0.483 |
| (0.13, 0.14] | 6892 | 3119 | 0.453 | 0.441 | 0.464 |
| (0.14, 0.15] | 7205 | 3130 | 0.434 | 0.423 | 0.446 |


By the parent's min tilt margin:

| parent_margin | n | stacked | rate | ci_lo | ci_hi |
|---|---|---|---|---|---|
| (-0.001, 3.0] | 23233 | 12060 | 0.519 | 0.513 | 0.526 |
| (3.0, 10.0] | 28098 | 15965 | 0.568 | 0.562 | 0.574 |
| (10.0, 46.0] | 39723 | 25874 | 0.651 | 0.647 | 0.656 |


![perturb](fig_perturb.png)


### Towers

3736 towers. Objects per tower (incl. floor objects): {1: 150, 2: 239, 3: 262, 4: 251, 5: 244, 6: 218, 7: 222, 8: 194, 9: 192, 10: 156, 11: 154, 12: 1454}. Floor objects: {1: 1547, 2: 1430, 3: 759}.

Final height quantiles (m): 0.1: 0.10, 0.25: 0.21, 0.5: 0.48, 0.75: 1.01, 0.9: 1.73, 1.0: 4.43

Height gain above the floor objects (m): 0.1: 0.00, 0.25: 0.02, 0.5: 0.15, 0.75: 0.41, 0.9: 0.76, 1.0: 3.33

Acceptance by mode (attempts at step >= 1):

| mode | size | sum | rate |
|---|---|---|---|
| bridge | 14992 | 2401 | 0.160 |
| guided | 54069 | 20616 | 0.381 |
| random | 31946 | 781 | 0.024 |


Attempt outcomes: {'accepted': 23798, 'tower_moved': 21175, 'new_fell': 19116, 'unrested': 18362, 'proposal_collides': 18104, 'blew_up': 437, 'sim_error': 15}. Bridges: {'attempts': 14992, 'accepted': 2401, 'accepted_supported_by_both': 1156, 'towers_with_bridge': 1532}.


Min tilt vs number of objects (accepted states; corr(height, min tilt) = -0.31):

| n_after | n | median_tilt_min | frac_ge_3 |
|---|---|---|---|
| 1 | 1547 | 24.72 | 0.89 |
| 2 | 2827 | 10.72 | 0.79 |
| 3 | 3347 | 6.06 | 0.69 |
| 4 | 3085 | 3.68 | 0.57 |
| 5 | 2834 | 2.71 | 0.47 |
| 6 | 2590 | 1.41 | 0.38 |
| 7 | 2372 | 1.33 | 0.32 |
| 8 | 2150 | 1.11 | 0.26 |
| 9 | 1956 | 0.85 | 0.20 |
| 10 | 1764 | 0.85 | 0.17 |
| 11 | 1608 | 0.80 | 0.14 |
| 12 | 1454 | 0.78 | 0.12 |


Towers keeping min tilt >= 3 deg (9210 accepted states qualify), best state per tower. By absolute height (often a tall floor object such as a fridge or door with something small on top):

| tower_id | trial_id | step | n_after | tower_height | gain | tilt_min_deg | tower_cats |
|---|---|---|---|---|---|---|---|
| t1-2-22-8 | t1-2-22-8-4-0 | 4 | 5 | 3.33 | 1.27 | 8.47 | Refrigerator, StorageFurniture, Hat, Table, Scissors |
| t1-4-5-6 | t1-4-5-6-2-0 | 2 | 4 | 3.15 | 1.17 | 3.77 | Refrigerator, Dishwasher, StorageFurniture, Earphone |
| t1-3-42-17 | t1-3-42-17-5-1 | 5 | 8 | 3.14 | 1.78 | 4.28 | Vase, Keyboard, Table, Refrigerator, Microwave, Bowl, Hat, Knife |
| t1-0-32-14 | t1-0-32-14-3-0 | 3 | 5 | 3.12 | 2.45 | 3.02 | Table, Table, Refrigerator, Bowl, Dishwasher |
| t1-3-16-14 | t1-3-16-14-3-0 | 3 | 5 | 3.08 | 1.80 | 4.37 | Table, Table, Bed, Vase, Microwave |
| t1-1-23-0 | t1-1-23-0-11-0 | 11 | 12 | 3.07 | 1.12 | 4.13 | Refrigerator, Refrigerator, Dishwasher, Keyboard, Table, Display, Clock, Knife, Hat, Lamp, Vase, Hat |
| t1-3-23-2 | t1-3-23-2-9-0 | 9 | 12 | 3.05 | 2.46 | 3.16 | Table, Table, Table, StorageFurniture, Faucet, TrashCan, Mug, Refrigerator, TrashCan, Door, Knife, Earphone |
| t1-2-0-5 | t1-2-0-5-10-0 | 10 | 12 | 3.02 | 1.90 | 3.91 | Faucet, Clock, Dishwasher, Display, Clock, Earphone, Scissors, Knife, Scissors, StorageFurniture, Dishwasher, Microwave |
| t1-1-0-2 | t1-1-0-2-3-3 | 3 | 5 | 3.01 | 1.18 | 7.44 | Bag, Refrigerator, StorageFurniture, Bag, Mug |
| t1-4-1-9 | t1-4-1-9-3-0 | 3 | 5 | 2.95 | 2.23 | 3.02 | Refrigerator, Microwave, Vase, Bottle, Lamp |
| t1-3-3-13 | t1-3-3-13-10-3 | 10 | 12 | 2.91 | 1.43 | 3.22 | Refrigerator, Refrigerator, Refrigerator, Microwave, Display, Faucet, Display, Keyboard, Table, Mug, Lamp, Table |
| t1-4-16-1 | t1-4-16-1-2-0 | 2 | 5 | 2.90 | 1.02 | 3.55 | Refrigerator, Refrigerator, Refrigerator, Chair, Laptop |


By height gained above the floor objects (used for the gallery):

| tower_id | trial_id | step | n_after | tower_height | gain | tilt_min_deg | tower_cats |
|---|---|---|---|---|---|---|---|
| t1-3-23-2 | t1-3-23-2-9-0 | 9 | 12 | 3.05 | 2.46 | 3.16 | Table, Table, Table, StorageFurniture, Faucet, TrashCan, Mug, Refrigerator, TrashCan, Door, Knife, Earphone |
| t1-0-32-14 | t1-0-32-14-3-0 | 3 | 5 | 3.12 | 2.45 | 3.02 | Table, Table, Refrigerator, Bowl, Dishwasher |
| t1-4-1-9 | t1-4-1-9-3-0 | 3 | 5 | 2.95 | 2.23 | 3.02 | Refrigerator, Microwave, Vase, Bottle, Lamp |
| t1-0-46-7 | t1-0-46-7-8-1 | 8 | 10 | 2.84 | 1.96 | 3.22 | Bottle, Dishwasher, Bed, Earphone, Refrigerator, Display, Knife, Keyboard, Microwave, Mug |
| t1-2-0-5 | t1-2-0-5-10-0 | 10 | 12 | 3.02 | 1.90 | 3.91 | Faucet, Clock, Dishwasher, Display, Clock, Earphone, Scissors, Knife, Scissors, StorageFurniture, Dishwasher, Microwave |
| t1-2-40-7 | t1-2-40-7-9-0 | 9 | 11 | 2.41 | 1.83 | 4.03 | Table, Table, Table, StorageFurniture, Dishwasher, StorageFurniture, Clock, Earphone, Scissors, Bowl, Mug |
| t1-3-16-14 | t1-3-16-14-3-0 | 3 | 5 | 3.08 | 1.80 | 4.37 | Table, Table, Bed, Vase, Microwave |
| t1-3-42-17 | t1-3-42-17-5-1 | 5 | 8 | 3.14 | 1.78 | 4.28 | Vase, Keyboard, Table, Refrigerator, Microwave, Bowl, Hat, Knife |
| t1-3-36-6 | t1-3-36-6-2-0 | 2 | 3 | 2.24 | 1.75 | 4.82 | Table, Refrigerator, Table |
| t1-1-28-4 | t1-1-28-4-8-1 | 8 | 11 | 2.28 | 1.72 | 3.22 | Table, Table, Table, Clock, Bag, Laptop, Table, Faucet, Table, Chair, Clock |
| t1-4-6-1 | t1-4-6-1-4-0 | 4 | 6 | 1.67 | 1.62 | 3.22 | Door, Door, Refrigerator, Refrigerator, Table, Keyboard |
| t1-2-33-16 | t1-2-33-16-10-1 | 10 | 12 | 2.50 | 1.50 | 3.16 | Refrigerator, Refrigerator, Chair, Clock, Faucet, Lamp, Knife, Clock, Bottle, Dishwasher, TrashCan, TrashCan |


![towers](fig_tower_hist.png)
![towers](fig_tower_height_vs_tilt.png)


## 3. Galleries

![gallery_bridges.png](gallery_bridges.png)

![gallery_nested.png](gallery_nested.png)

![gallery_precarious.png](gallery_precarious.png)

![gallery_robust.png](gallery_robust.png)

![gallery_towers_tallest.png](gallery_towers_tallest.png)

![gallery_weird.png](gallery_weird.png)

![tower_build_t1-0-5-15.gif](tower_build_t1-0-5-15.gif)

![tower_build_t1-3-14-12.gif](tower_build_t1-3-14-12.gif)

![tower_build_t1-4-1-9.gif](tower_build_t1-4-1-9.gif)


## Runtime

read: 13.9 s, invariants: 3.0 s, stats: 4.4 s, figures: 4.4 s, workers: 159.6 s, summaries: 0.1 s, total: 185.3 s
