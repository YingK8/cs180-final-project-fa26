# Stacking objects that were never simulated together

Code:
- `stackgen/contact.py`: surface description, analytic score, learned scorer, `propose`;
- `stackgen/contact_eval.py`: every measurement below;
- `stackgen/contact_train.py`: the learned contact model;
- `tests/test_contact.py`.

Data and weights are in `data/stackgen/contact/` (gitignored). Figures are in `results/generalize/`. All numbers are
from 2026-12-03, on the shared machine.

## The question

Tim: "Scaling doesn't work that well since there are so many objects. How can we generalise it so that more objects
stack on things that weren't in the data?"

Today there are two ways to know whether object A stacks on object B:
- **Simulate trials of that pair.** The cost grows with the square of the number of objects, and a newly scanned item
  starts from zero.
- **Ask the placement model `fm2`** (MODEL.md). It was trained and tested on PartNet furniture only.

The product is people scanning their own items, so nearly every object at use time is unseen.

**The hypothesis tested here.** Whether a placement stands depends mostly on the local surface geometry at the
contact, not on which objects they are. That means:
- the support's top surface;
- the placed object's bottom surface;
- where the centre of mass sits over the contact.

If that holds, each object needs a one-off description of its own surfaces, at a cost linear in the number of
objects. Any pair can then be scored without simulating that pair.

## Short answer

**Yes, mostly.** The analytic score uses no pair data, no training and no scan in any fit. Its placements stand
771/1200 (64.2%) on scan-on-scan pairs:

| proposals on scan-on-scan pairs | stood |
|---|---|
| analytic contact score | 771/1200 (64.2%) |
| fm2 asked for stability | 638/1200 (53.2%) |
| geometric `guided` | 353/1200 (29.4%) |
| random drops | 89/1200 (7.4%) |

Each new object costs about 0.2 s to describe. It also wins on scan-on-PartNet and PartNet-on-scan pairs, and on
held-out PartNet pairs.

It predicts "stands" with AUROC 0.90 on held-out PartNet objects and 0.89-0.91 on scans. It is a fast, good filter
and ranker, not a replacement for the final simulation. A small learned model on the same local height patches raises
the AUROC to 0.93-0.95 on unseen categories and scans, but adds only 0-4 points as a proposer.

## The method in plain language

**1. Describe each object once.** `contact.describe(id)` caches the result in `data/stackgen/contact/desc/<id>.pkl`.
It uses only the object's own collision geometry:
- its stable rest poses (from `geometry.geom_cache`);
- for each rest pose, two height maps, computed exactly from the convex pieces on a grid of about 96 cells across
  the object (cells of 1 mm to 2.5 cm):
  - a **top map**: the highest surface over every point;
  - a **bottom map**: the lowest surface under every point;
- its mass, its centre of mass and its floor footprint.

For a scan this takes 0.2 s from scratch (median of 25 scans, 0.5 s at most, on the loaded machine). Most of that is
finding the rest poses and support patches; the maps take 0.03 s.

**2. Score a placement** (`contact.score_maps`, or `score_poses` for two world poses). Put A over B at an offset and
yaw. Then:
1. **Drop.** Lower A straight down until it first touches B. If it reaches the floor first, it falls.
2. **Contact set.** Take the cells where the gap between A and B is under 1.5 mm plus a quarter of the larger cell.
3. **Tip.** If A's centre of mass is outside the convex hull of the contact set, tip A about the nearest hull edge
   until another point touches B. If it reaches the floor or turns 90 deg first, it falls. Repeat at most 3 times.
4. **Stands score** (degrees, signed). The smallest of three angles:
   - A on B: `atan(d / h)`. Here `d` is the distance from A's centre of mass (seen from above) to the edge of the contact
     hull, and `h` is how high the centre of mass is above the contact. The angle is negative when the centre of mass
     is outside the hull.
   - The pair on the floor: the same, with the combined centre of mass over B's floor footprint.
   - The friction limit `atan(0.6)`, which is 31 deg.

   **Predicted to stand** means a score above 5 deg. That threshold was fitted on PartNet training trials.
5. **Critical tilt per direction.** For each of the 8 world directions, use the same formula with `d` measured along
   that direction, capped at 31 deg. This uses a tight contact set (gap under 0.3 mm), settled by tipping in the same
   way.

Both gap tolerances were chosen from a 3 x 3 grid on 3,000 PartNet training trials. The wider gap ranks "stands" best.
The tight gap gives the best tilt.

**3. Propose** with `contact.propose(top, s_top, base, s_base, base_pose7, base_rest_quat, k)`:
1. Make about 680 candidates: A in its 3 most likely rest poses, at 6 yaws, with its centre of mass over 36 random
   points of B's top map and over the centres of B's support patches.
2. Score every candidate, without tipping.
3. Rank by the stands score plus half of A's own margin on B. The floor term is the same for most placements on one
   base, so A's own margin breaks the ties. A placement that only stands after tipping loses 5 deg.
4. Return the best k as resting poses, at least 15% of A's size apart.

Lift each pose by 4 mm before dropping it, as `eval_placement.drop_pose` does. One pair takes 1.1 s (median, one
core).

## Evaluation setup

Four groups of 150 pairs each (`data/stackgen/contact/groups.parquet`). Both objects of every pair are unseen by
fm2.

| group | base | top |
|---|---|---|
| **ss** | scan | scan |
| **sp** | PartNet object from the val/test split | scan |
| **ps** | scan | PartNet object from the val/test split |
| **pp** | the first 150 frozen held-out pairs of MODEL.md | |

How the ss, sp and ps pairs were drawn:
- **Scans:** the 75 manifest scans (`scan_*`, without the `scan_u_*` app uploads).
- **PartNet objects:** category first, then object.
- **Base:** scale 1, rest pose drawn as the generator does (upright with probability 0.5), random yaw. Bases that do
  not settle alone are redrawn.
- **Top:** one of 24 candidates, drawn with the generator's size-compatibility weight (`gen_pairs.compat_weight`).

Every method makes K = 8 proposals per pair. Every proposal is dropped and labelled with the generator's own code,
`eval_placement.run_job` → `PairGen.simulate`, so `stacked` and the tilt labels mean exactly what they mean in the
dataset. For the pp group, the guided, random, fm and fm_hi results are the first 8 of the 16 stored proposals of
MODEL.md's evaluation (`runs/fm2/eval/sims_scored.parquet`).

95% confidence intervals come from a bootstrap over pairs (2,000 resamples). Differences between methods are paired
on the same pairs.

## Step 1: how well does what we have transfer to unseen objects?

fm2 (unconditional, and `fm_hi` = 25 deg stability with CFG weight 2), `guided` and `random`, K = 8:

| pairs | method | stacked, single proposal [95% CI] | pairs with any of 8 stacked | median min tilt of successes (deg) |
|---|---|---|---|---|
| MODEL.md, 300 PartNet held-out pairs, K = 16 | fm | 2487/4800 (51.8%) | 246/300 (82.0%), any of 16 | 9.5 |
| | fm_hi | 2765/4800 (57.6%) | 251/300 (83.7%) | 11.1 |
| | guided | 2092/4800 (43.6%) | 214/300 (71.3%) | 8.0 |
| | random | 535/4800 (11.1%) | 166/300 (55.3%) | 11.3 |
| pp: first 150 of those pairs, K = 8 | fm | 607/1200 (50.6%) [44.5, 57.1] | 116/150 | 7.7 |
| | fm_hi | 676/1200 (56.3%) [49.8, 62.7] | 120/150 | 9.8 |
| | guided | 494/1200 (41.2%) [35.2, 47.5] | 99/150 | 6.5 |
| | random | 132/1200 (11.0%) [8.4, 13.8] | 62/150 | 10.1 |
| ss: scan on scan | fm | 550/1200 (45.8%) [40.2, 51.7] | 115/150 | 5.1 |
| | fm_hi | 638/1200 (53.2%) [47.1, 59.3] | 116/150 | 5.1 |
| | guided | 353/1200 (29.4%) [24.3, 34.7] | 84/150 | 5.1 |
| | random | 89/1200 (7.4%) [5.3, 9.8] | 52/150 | 6.9 |
| sp: scan on PartNet | fm | 694/1200 (57.8%) [52.2, 63.3] | 127/150 | 9.6 |
| | fm_hi | 801/1200 (66.8%) [60.9, 72.6] | 133/150 | 11.5 |
| | guided | 658/1200 (54.8%) [48.6, 61.0] | 112/150 | 9.6 |
| | random | 190/1200 (15.8%) [12.9, 18.9] | 84/150 | 11.7 |
| ps: PartNet on scan | fm | 504/1200 (42.0%) [36.3, 47.9] | 106/150 | 6.0 |
| | fm_hi | 523/1200 (43.6%) [37.7, 50.1] | 100/150 | 6.8 |
| | guided | 368/1200 (30.7%) [25.1, 37.4] | 78/150 | 5.5 |
| | random | 69/1200 (5.8%) [4.2, 7.7] | 44/150 | 7.9 |

**What this says:**
- **fm2 transfers better than expected.** Compared with its 56.3% on held-out PartNet pairs, fm_hi loses 3 points on
  scan on scan, gains 10 on scan on PartNet and loses 13 on PartNet on scan.
- **Scans as bases are the hard case for every method.** Scan bases are small, rounded, or have narrow tops: bowls,
  cans, shoes, a cabbage.
- **The geometric `guided` proposals collapse on scans:** 29% and 31% when a scan is the base. Guided needs a support
  patch that fits the top. When none fits, it falls back to a random drop. That happened for:
  - 495/1200 (41%) of guided proposals on scan on scan;
  - 634/1200 (53%) on PartNet on scan;
  - 279/1200 (23%) on scan on PartNet.
- **fm2 samples often start inside the base on scans.** 19-34% of fm_hi samples need more than 2 cm of lift out of
  penetration (25% on scan on scan), against 0.1-0.6% for the contact proposals. Those are placed at contact by
  construction.

## Step 2: the analytic contact score against simulation

### (a) 50,000 stored trials

The sample is uniform over all pair shards and all modes (guided, random, nest, perturb). Each placement is scored
from the stored start poses (`base_pose0`, `top_pose0`), with nothing re-simulated, and compared with the stored
labels. The 5 deg threshold was fitted on the training-split rows.

Tilt is compared on stacked rows. "Min tilt r / err" is the Pearson correlation and the median absolute error in
degrees. Three versions are reported:
- **proposal pose:** what a planner has before simulating;
- **settled pose:** the score applied to the stored final poses, i.e. if we knew where the top comes to rest;
- **sim contacts:** the dataset's own `analytic_min_deg`. It uses the simulated contact points, so it is a ceiling
  for any rigid tipping formula.

| rows | trials | stacked | AUROC | accuracy at 5 deg | fm2 predictor AUROC | min tilt r / err, proposal pose | settled pose | sim contacts |
|---|---|---|---|---|---|---|---|---|
| all rows | 50000 | 18605 | 0.905 | 42283/50000 (84.6%) | 0.944 | 0.49 / 4.2 | 0.71 / 3.7 | 0.76 / 1.0 |
| val + test (held-out objects) | 5071 | 2002 | 0.902 | 4287/5071 (84.5%) | 0.937 | 0.50 / 4.2 | 0.73 / 3.6 | 0.74 / 1.0 |
| held-out, mode guided | 2180 | 1372 | 0.822 | 1705/2180 (78.2%) | 0.869 | 0.58 / 3.9 | 0.75 / 3.6 | 0.76 / 1.0 |
| held-out, mode random | 2112 | 169 | 0.821 | 1948/2112 (92.2%) | 0.955 | 0.11 / 10.5 | 0.69 / 3.2 | 0.64 / 1.4 |
| held-out, mode nest | 298 | 174 | 0.840 | 229/298 (76.8%) | 0.840 | 0.38 / 5.6 | 0.68 / 3.9 | 0.74 / 1.4 |
| held-out, mode perturb | 481 | 287 | 0.887 | 405/481 (84.2%) | 0.894 | 0.56 / 3.6 | 0.72 / 3.6 | 0.69 / 0.9 |
| flat contact (>= 30% of A's bottom touches) | 6903 | 5762 | 0.747 | 5863/6903 (84.9%) | 0.828 | 0.69 / 3.4 | 0.79 / 3.4 | 0.76 / 1.1 |
| non-flat contact | 43097 | 12843 | 0.893 | 36420/43097 (84.5%) | 0.941 | 0.36 / 4.7 | 0.66 / 3.9 | 0.76 / 1.0 |
| curved bottom (< 5% of A's bottom touches) | 33244 | 6368 | 0.872 | 28886/33244 (86.9%) | 0.946 | 0.20 / 6.1 | 0.60 / 4.0 | 0.74 / 1.0 |
| A had to tip in the model | 28274 | 7018 | 0.853 | 23667/28274 (83.7%) | 0.932 | 0.22 / 7.3 | 0.57 / 4.8 | 0.72 / 1.1 |
| nest mode (dropped into a cavity) | 3326 | 1756 | 0.781 | 2415/3326 (72.6%) | 0.876 | 0.39 / 5.7 | 0.57 / 4.4 | 0.71 / 1.3 |
| cavity support patch | 4023 | 2299 | 0.784 | 2918/4023 (72.5%) | 0.882 | 0.39 / 5.7 | 0.57 / 4.4 | 0.71 / 1.2 |

**By category** (all 50,000 rows; full tables in `data/stackgen/contact/table_step2a_{topcat,basecat}.csv`):

| | AUROC 0.95 or more | AUROC below 0.88 |
|---|---|---|
| top object | Bed 0.969, Dishwasher 0.955, Microwave 0.955, Refrigerator 0.954 | Knife 0.837, Earphone 0.877, Scissors 0.878 |
| base object | Bottle 0.952 | Display 0.844, TrashCan 0.848, Bag 0.868, Chair 0.872, Bed 0.872 |

The bad tops are thin, flat or tangled objects. The bad bases are concave or have a ridged top.

### (b) Fresh simulations on scan pairs

All 28,800 proposals simulated in steps 1, 4 and 5 were scored the same way:
- all 7 methods on each scan group, 8,400 per group;
- contact, contact_learned and retrieval on pp, 3,600 in all. pp's other methods come from MODEL.md's stored runs.

The threshold is still the 5 deg fitted on PartNet; scans were never used to fit anything.

| rows | simulated proposals | stacked | AUROC | accuracy at 5 deg | fm2 predictor AUROC | min tilt r / err |
|---|---|---|---|---|---|---|
| pp (PartNet held-out) | 3600 | 2217 | 0.873 | 3039/3600 (84.4%) | 0.869 | 0.66 / 4.6 |
| ss: scan on scan | 8400 | 3642 | 0.891 | 6769/8400 (80.6%) | 0.912 | 0.28 / 5.1 |
| sp: scan on PartNet | 8400 | 4781 | 0.885 | 6823/8400 (81.2%) | 0.909 | 0.55 / 4.6 |
| ps: PartNet on scan | 8400 | 3181 | 0.910 | 7101/8400 (84.5%) | 0.910 | 0.42 / 6.2 |
| all scan groups | 25200 | 11604 | 0.898 | 20693/25200 (82.1%) | 0.913 | 0.46 / 5.2 |
| scan groups, flat contact | 2761 | 2434 | 0.705 | 2447/2761 (88.6%) | 0.696 | 0.57 / 5.4 |
| scan groups, non-flat contact | 22439 | 9170 | 0.892 | 18246/22439 (81.3%) | 0.910 | 0.40 / 5.1 |

`results/generalize/tilt_pred_vs_sim.png` shows predicted against simulated min tilt for held-out PartNet (from the
proposal pose and from the settled pose) and for the scan groups.

### Where it fails

- **The hypothesis holds for "stands".** On scans, which no part of the score was fitted to, the AUROC (0.89-0.91)
  is the same as on held-out PartNet objects (0.90).
- **It holds only partly for tilt.** From the proposal pose, r is 0.5 on PartNet and 0.3-0.55 on scans. From the
  settled pose it is 0.73, close to the 0.76 of the estimate that uses the simulated contacts. Most of the tilt error
  comes from not knowing exactly where the object comes to rest, not from the formula.
- **False "stands"** (3,978 of 50,000 PartNet rows): the top fell in 2,206 cases and never came to rest in 1,526. Of
  them, 47% have a curved bottom where fewer than 5% of the cells touch: lying bottles, cans, knives on their edge.
  The gap tolerance turns a rolling line contact into a thin strip of support.
  - The same holds on scans: 46% of 3,106 false "stands".
  - A typical scan case is the wood block on PartNet object 11775. Only about 4% of the block's bottom is within the
    wide tolerance. That thin strip makes the wide score say it stands (8.9 deg), while the tight tolerance gives 0
    deg of tilt; it falls in simulation. 15 of the wood block's 22 false "stands" have a tight tilt of 0.
  - Requiring both tolerances to agree made PartNet training accuracy worse (82.7% against 84.6%), so it was not
    adopted.
- **False "falls"** (3,739 rows): 65% went through the model's tipping step. Real objects slide, wedge between parts
  or come to rest against a wall, and vertical-drop tipping does not see that. Nest-mode drops are 16% of these.
- **Nests and concave supports are weakest:** AUROC 0.78, accuracy 73%. A top wedged in a bowl or between chair arms
  holds by side contact, which the model ignores.
- **Flat contacts** have a low AUROC (0.75 on PartNet, 0.70 on scans) but high accuracy (85-89%). Most of them stand
  (83% on PartNet, 88% on scans), so there is little to rank. Of the 647 flat PartNet contacts wrongly called stable,
  354 never came to rest within the time limit and 274 fell. The score cannot see slow sliding or rocking.
- **The worst scans** (wrong on 31-58% of their simulated proposals):
  - as bases: bread, boot can, banana, flower pot, soup can, napa cabbage, frying pan;
  - as tops: the wood block (58%), soup can (42%), boot can and leather boot.

## Step 3: a learned contact model on local height patches

**Input.** A is dropped onto B as in step 2. Four 32 x 32 height maps are taken around A's centre of mass, with
heights relative to the contact plane:
- B's top and A's bottom at 1 cm cells (a 32 cm window);
- the same two over 1.25 x A's size.

The model also gets the two gap maps and 21 scalars: the analytic score and its parts, masses and sizes. There is
no object identity and no point cloud.

**Output.** P(stacked) and min tilt.

**Network.** A 4-layer CNN plus an MLP, 162k parameters. It trained for 60 epochs (the epoch cap) in 14 s on the 4090.
The best validation AUROC was 0.956.

**Training data.** 22,348 train-split trials from step 2a, excluding every trial with an object from the held-out
categories: Bowl, Mug, Bottle, Hat, Faucet, Chair. Weights are saved in `contact_net_patch.pt`.

**Compared with.**
- the analytic score alone (threshold 3.5 deg, fitted on the same training rows);
- fm2's outcome predictor (`runs/fm2/pred.pt`, MODEL.md). It scores the same start poses. It was trained on all
  categories, so the "held-out categories" row is not a category hold-out for fm2;
- a scalar-only version of the learned model (no height maps).

AUROC for "stacked" (`results/generalize/auroc_by_testset.png`):

| test set | rows | analytic (no training) | learned, patches | learned, scalars only | fm2 predictor |
|---|---|---|---|---|---|
| PartNet test split, held-out objects, seen categories | 1259 | 0.885 | 0.941 | 0.934 | 0.925 |
| PartNet held-out categories, val + test objects | 2569 | 0.908 | 0.951 | - | 0.943 |
| PartNet held-out categories, all splits | 25150 | 0.904 | 0.947 | 0.936 | 0.946 |
| scan on scan, simulated proposals (zero-shot) | 8400 | 0.891 | 0.933 | 0.924 | 0.912 |
| scan on PartNet (zero-shot) | 8400 | 0.885 | 0.928 | 0.914 | 0.909 |
| PartNet on scan (zero-shot) | 8400 | 0.910 | 0.944 | 0.936 | 0.910 |

Accuracy and tilt:

| test set | model | accuracy | min tilt r / median abs err (deg) |
|---|---|---|---|
| PartNet test split | analytic | 1065/1259 (84.6%) | 0.53 / 4.2 |
| | learned | 1105/1259 (87.8%) | 0.77 / 3.9 |
| | fm2 predictor | - | 0.65 / 4.1 |
| held-out categories (all splits) | analytic | 21072/25150 (83.8%) | 0.47 / 4.4 |
| | learned | 22104/25150 (87.9%) | 0.70 / 3.9 |
| | fm2 predictor | - | 0.65 / 3.5 |
| scan on scan | analytic | 6628/8400 (78.9%) | 0.28 / 5.1 |
| | learned | 7199/8400 (85.7%) | 0.58 / 3.3 |
| scan on PartNet | analytic | 6813/8400 (81.1%) | 0.55 / 4.6 |
| | learned | 7241/8400 (86.2%) | 0.74 / 4.2 |
| PartNet on scan | analytic | 7007/8400 (83.4%) | 0.42 / 6.2 |
| | learned | 7298/8400 (86.9%) | 0.74 / 3.5 |

**What this says:**
- **The learned model generalises.** It loses nothing on whole held-out categories (0.947) and little on scans
  (0.93-0.94), and it beats fm2's predictor everywhere.
- **Most of the gain comes from calibrating the analytic features,** not from the height patches. The scalar-only
  model gets most of the way (0.91-0.94).
- **Tilt improves most on scans:** r from 0.28-0.55 to 0.58-0.74.

## Step 4: proposing with the contact score

`contact` is `contact.propose` with the analytic score. `contact_learned` takes the analytic top 48 and re-ranks them
with the learned model (`contact.learned_scorer`). Same pairs and K = 8 for every method. Height gain is how much
higher the top of the pair is than the base alone (`results/generalize/stacked_rate_by_method.png`):

| pairs | method | stacked, single proposal [95% CI] | any of 8 | clear stacks (top >= 2 cm off the floor) | median min tilt of successes (deg) | median height gain (cm) |
|---|---|---|---|---|---|---|
| pp: PartNet held-out | **contact** | **829/1200 (69.1%)** [62.4, 75.2] | 125/150 | 719/1200 (59.9%) | 8.5 | 10.4 |
| | contact_learned | 873/1200 (72.8%) [66.4, 78.8] | 127/150 | 751/1200 (62.6%) | 8.5 | 10.8 |
| | fm_hi | 676/1200 (56.3%) [49.8, 62.7] | 120/150 | 557/1200 (46.4%) | 9.8 | 8.7 |
| | guided | 494/1200 (41.2%) [35.2, 47.5] | 99/150 | 419/1200 (34.9%) | 6.5 | 8.8 |
| ss: scan on scan | **contact** | **771/1200 (64.2%)** [57.3, 70.8] | 119/150 | 626/1200 (52.2%) | 5.1 | 5.9 |
| | contact_learned | 772/1200 (64.3%) [57.7, 70.6] | 122/150 | 626/1200 (52.2%) | 5.9 | 6.0 |
| | fm_hi | 638/1200 (53.2%) [47.1, 59.3] | 116/150 | 472/1200 (39.3%) | 5.1 | 5.9 |
| | fm | 550/1200 (45.8%) [40.2, 51.7] | 115/150 | 390/1200 (32.5%) | 5.1 | 5.9 |
| | guided | 353/1200 (29.4%) [24.3, 34.7] | 84/150 | 253/1200 (21.1%) | 5.1 | 6.2 |
| | random | 89/1200 (7.4%) [5.3, 9.8] | 52/150 | 45/1200 (3.8%) | 6.9 | 4.2 |
| sp: scan on PartNet | **contact** | **885/1200 (73.8%)** [67.6, 79.8] | 128/150 | 756/1200 (63.0%) | 9.8 | 5.5 |
| | contact_learned | 926/1200 (77.2%) [71.2, 82.8] | 134/150 | 776/1200 (64.7%) | 10.9 | 5.8 |
| | fm_hi | 801/1200 (66.8%) [60.9, 72.6] | 133/150 | 667/1200 (55.6%) | 11.5 | 5.5 |
| | guided | 658/1200 (54.8%) [48.6, 61.0] | 112/150 | 572/1200 (47.7%) | 9.6 | 6.6 |
| ps: PartNet on scan | **contact** | **648/1200 (54.0%)** [47.6, 60.8] | 106/150 | 578/1200 (48.2%) | 5.8 | 2.2 |
| | contact_learned | 675/1200 (56.2%) [49.7, 63.2] | 109/150 | 595/1200 (49.6%) | 5.9 | 2.1 |
| | fm_hi | 523/1200 (43.6%) [37.7, 50.1] | 100/150 | 428/1200 (35.7%) | 6.8 | 1.9 |
| | guided | 368/1200 (30.7%) [25.1, 37.4] | 78/150 | 282/1200 (23.5%) | 5.5 | 1.5 |

The table leaves out fm and random for pp, sp and ps; they are in step 1.

Paired differences, contact minus the other method, in points [95% CI]:

| pairs | contact - fm_hi | contact - fm | contact - guided | contact - retrieval | contact - contact_learned |
|---|---|---|---|---|---|
| pp | +12.8 [+7.8, +17.9] | +18.5 [+13.4, +23.7] | +27.9 [+22.1, +34.1] | +26.2 [+21.0, +31.4] | -3.7 [-6.3, -0.9] |
| ss | +11.1 [+5.8, +16.8] | +18.4 [+13.0, +23.8] | +34.8 [+29.0, +40.9] | +25.2 [+19.6, +30.7] | -0.1 [-2.3, +2.2] |
| sp | +7.0 [+2.1, +11.8] | +15.9 [+10.7, +21.0] | +18.9 [+13.8, +24.2] | +21.5 [+16.2, +26.9] | -3.4 [-6.6, -0.7] |
| ps | +10.4 [+5.6, +15.2] | +12.0 [+6.6, +17.4] | +23.3 [+17.5, +29.2] | +21.2 [+16.2, +26.2] | -2.2 [-4.4, -0.1] |

**Is this a fair fight?** The contact proposer looks at about 680 candidates before choosing 8, while fm2 and guided
return 8 samples unranked. To check, each scorer picked its favourite among every method's 8 simulated proposals.
The table counts the pairs where that pick stacked (`table_rank_top1.csv`):

| pairs | proposals from | first proposal | any of 8 | best of 8 by analytic score | best by fm2 predictor | best by learned model |
|---|---|---|---|---|---|---|
| ss | contact | 108/150 | 119/150 | 104/150 | 100/150 | 105/150 |
| ss | fm_hi | 84/150 | 116/150 | 101/150 | 93/150 | 101/150 |
| ss | fm | 69/150 | 115/150 | 87/150 | 86/150 | 95/150 |
| ss | guided | 43/150 | 84/150 | 63/150 | 70/150 | 72/150 |
| sp | contact | 111/150 | 128/150 | 117/150 | 116/150 | 120/150 |
| sp | fm_hi | 101/150 | 133/150 | 115/150 | 109/150 | 113/150 |
| ps | contact | 84/150 | 106/150 | 85/150 | 89/150 | 92/150 |
| ps | fm_hi | 67/150 | 100/150 | 75/150 | 73/150 | 82/150 |

**What it says:**
- **Ranking narrows the gap.** fm_hi's 8 samples ranked by the analytic or learned score reach 101/150 on scan on
  scan, against 108/150 for contact's first proposal.
- **Coverage is equal.** On "any of 8", contact and fm_hi are within the noise (119 against 116 on ss, 128 against
  133 on sp). The contact proposer's gain is precision per proposal, not reach.
- **For a planner that simulates few proposals, the gain is real:**
  - The first contact proposal stands on 72% (ss), 74% (sp) and 56% (ps) of the pairs.
  - fm_hi's first sample stands on 56%, 67% and 45%.
- **Contact placements that stand are about as good as fm_hi's.** Their height gain is the same or higher (scan on
  scan: 5.9 cm for both; PartNet: 10.4 against 8.7 cm). Their median tilt of successes is the same on scan on scan
  (5.1 deg). It is 1-2 deg lower elsewhere, because fm_hi is asked for 25 deg and the contact score is not.

**The learned re-ranking adds 2-4 points** on three groups and nothing on scan on scan. It costs about twice the
proposal time (2.5 s against 1.1 s per pair).

**Examples.** `results/generalize/scan_placements.png` shows six stacked and two failed contact proposals on
scan-on-scan pairs, rendered with `Scene.render` and the scans' own textures:
- a toy dinosaur on an upturned bowl;
- a book on a book;
- a bowl on a lying sugar box;
- a pudding box on a mug;
- a plant pot on a keyboard;
- a stacking toy on a coffee maker;
- failures: a camera that pushed a frying pan away, and a mug that fell off another mug.

## Step 5: retrieval of nearest training objects

**Descriptor.** For each object in a pose: its sorted box sizes (log) and the height share of its centre of mass.

**Index.** 8,000 stacked, non-perturbed training trials of the 50k sample with the top at least 5 mm off the floor.
Each stores the descriptors of base and top in their final poses, and the placement in base-normalised coordinates:
- the top's centre-of-mass offset from the base's box centre, along and across the base's long axis, divided by the
  base's size;
- the yaw of the top's long axis relative to the base's.

**Proposing.** For a new pair, the 8 nearest trials are found by base descriptor plus top descriptor, over the top's
rest poses. Their placements are mapped onto the new base and top, rescaled, and dropped to contact
(`contact_eval.retrieval_propose`).

| pairs | retrieval | contact | guided | fm_hi |
|---|---|---|---|---|
| pp | 515/1200 (42.9%) | 829/1200 (69.1%) | 494/1200 (41.2%) | 676/1200 (56.3%) |
| ss | 469/1200 (39.1%) | 771/1200 (64.2%) | 353/1200 (29.4%) | 638/1200 (53.2%) |
| sp | 627/1200 (52.2%) | 885/1200 (73.8%) | 658/1200 (54.8%) | 801/1200 (66.8%) |
| ps | 394/1200 (32.8%) | 648/1200 (54.0%) | 368/1200 (30.7%) | 523/1200 (43.6%) |

**Retrieval loses to the contact score by 21-26 points** (paired, all CIs above +16). It also loses to fm2, by 6-9
points to fm and 11-15 to fm_hi. It is about as good as guided overall: better on scan on scan (+9.7), about equal on
PartNet on scan and on PartNet pairs, and worse on scan on PartNet (-2.6). Nearest neighbours by shape find "a similar placement", but a placement that worked
on another object's surface often misses this object's support. The local surface decides, not the global shape.

## Step 6: cost

Measured on the shared machine (load average 25-40 on 32 cores), so the times are pessimistic
(`data/stackgen/contact/cost.json`):

| work | time |
|---|---|
| describe a new scan from scratch (rest poses, support patches, height maps) | 0.2 s median, 0.5 s max (25 scans); the height maps alone 0.03 s |
| score 1,000 placements, ranking mode (no tipping, as `propose` uses it) | 1.6 s |
| score 1,000 placements, full (tipping and 8-direction tilt) | 12.4 s |
| `propose` for one pair, about 680 candidates | 1.1 s median (2.5 s with the learned re-ranking) |
| simulate 1,000 placements, settle only, simplest scan pair (two single-piece hulls) | 35 s |
| simulate 1,000 placements with labels and tilt test, as in the evaluation | 110-190 s (0.11-0.19 s each) |

**Scaling.** With N objects:
- **pair simulation** needs about N² x (trials per pair) simulations;
- **the contact score** needs N descriptions. Any of the N² pairs can then be proposed and ranked in about a second,
  with no simulation.

For the 75 scans that is about 15 s of description, and then all 5,550 ordered pairs of distinct scans can be
proposed. Simulation is still needed, but only
for the 1-3 proposals the planner actually tries.

## What this means for the planner

1. **For "where can A go on B", call `contact.propose`.**

   ```python
   contact.propose(top_id, s_top, base_id, s_base, base_pose7, base_rest_quat, k=8)
   ```

   Lift each returned pose by 4 mm, then simulate the proposals in the returned order. The first proposal stands on
   56-74% of unseen-object pairs.

   It replaces two proposal sources wherever the objects are scans:
   - `PairGen.propose(mode='guided')` / `geometry.propose_on_patch`, which fall back to random drops on scans;
   - `Placer.sample` (fm2) as the default source.

   fm2 is still worth keeping as a second source: it reaches about the same pairs (any of 8), at a lower per-proposal
   rate.
2. **To score a pose without simulating, call `contact.score_poses`.**

   ```python
   contact.score_poses(top_id, s_top, top_pose7, base_id, s_base, base_pose7)
   ```

   Use `stands_score > 5` as the pre-filter and `tilt` / `tilt_min` as a cheap 8-direction margin. For ranking many
   candidates, use `score_maps(..., max_tips=0, tol_tilt=None)`: 1.6 ms each.

   This should replace the planner's own support test. `planner._eval_view` and `planner._eval_view_masonry` keep a
   combo when the centre of mass is inside the **bounding box** of the contact samples, with an 8-10% margin. That
   box is wider than the real support for any non-rectangular contact, and the test has no tilt.

   The swap needs a small adapter, because there B is the whole structure's height map (`planner.HeightMap`), not one
   object. That means building a `contact.Maps` from it and the structure's floor footprint. This was not done here
   because `planner.py` belongs to others.
3. **`contact_learned` is optional.** It is worth 2-4 points for 1.4 s more per pair.
4. **Keep MuJoCo as the final check.** The score is right on 82-85% of proposals, and its tilt estimate before
   settling is rough (r of about 0.5).

## Limits

- **Static, rigid, vertical drop.** The model has:
  - no sliding;
  - no bouncing;
  - no wedging or side contacts;
  - no rolling friction;
  - no friction other than the global 31 deg limit.

  Nests and concave supports are its weakest cases (AUROC 0.78). Curved bottoms cause about half of its false
  "stands".
- **The proposer only uses rest poses.** It places objects only in their stable rest poses, lowered from above. It
  never leans an object, never bridges two supports and never puts anything under an overhang.
- **Tilt is predicted poorly before the drop.** r is 0.5 on PartNet and 0.3-0.55 on scans. It is 0.73 once the
  resting pose is known.
- **The scans are an optimistic stand-in for phone scans.** Many of the 75 are single convex hulls (YCB and GSO boxes,
  cans, books), so their collision shapes are smoother and flatter than a real object. The pairs follow the
  generator's size-compatibility sampling, at scale 1 only.
- **Some fitted numbers.** These were fitted on PartNet training trials and never on scans:
  - the two gap tolerances and the 5 deg threshold;
  - the ranking weights (0.5 x own margin, 5 deg tipping penalty). These were chosen by hand before any scan pair was
    simulated.
- **The learned model is small and lightly trained:** 22k trials, about a minute of training. More data and longer
  training were not tried.
- **The retrieval arm is simple.** It used a 4-number descriptor and 8,000 trials. A richer descriptor might do
  better, but it is still placing by analogy, not by surface.
- **Only pairs were tested.** Towers were not: the support for a third object is the top of a two-object stack.
- **One threshold differs.** The step-3 analytic threshold (3.5 deg) was fitted on the training rows without the
  held-out categories. The step-2 threshold (5 deg) used all training rows.
- **`stacked` includes low stacks.** That is why the tables have a clear-stack column (top at least 2 cm off the
  floor). The ranking of methods is the same with it.

## Reproduce

```bash
cd tim_experiments/stack_datagen
PY="env MUJOCO_GL=egl ../../.venv/bin/python -W ignore"
$PY tests/test_contact.py                                        # 5 tests, a few seconds, CPU only
$PY -m stackgen.contact_eval features --n 50000 --workers 8     # step 2a: analytic score + patches (~10 min)
$PY -m stackgen.contact_eval pairs --n 150                      # the 4 pair groups
$PY -m stackgen.contact_eval sims --workers 10 --k 8            # contact, retrieval, guided, random, fm, fm_hi (~8 min)
$PY -m stackgen.contact_train --minutes 8                       # step 3 (about a minute)
$PY -m stackgen.contact_eval sims --workers 10 --k 8 --methods contact_learned
$PY -m stackgen.contact_eval simfeatures --workers 10           # analytic score + patches of every simulated proposal
$PY -m stackgen.contact_eval predscore                          # fm2's outcome predictor on the same rows (GPU)
$PY -m stackgen.contact_train --eval-only                       # learned model on the scan proposals
$PY -m stackgen.contact_eval report                             # data/stackgen/contact/table_*.csv + figures
$PY -m stackgen.contact_eval render                             # results/generalize/scan_placements.png
$PY -m stackgen.contact_eval cost                               # data/stackgen/contact/cost.json
```

`retrieval_table.pkl` is built on the first `sims` run (8,000 trials, about 45 s).

Figures in `results/generalize/`:
- `tilt_pred_vs_sim.png`
- `stacked_rate_by_method.png`
- `auroc_by_testset.png`
- `scan_placements.png`
