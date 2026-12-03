# Learned placement model

A flow-matching model that proposes where to put an object on top of others, plus an outcome predictor that ranks
proposals before paying for simulation. Trained on the pair trials (`data/stackgen/pairs/`), evaluated by dropping its
proposals in MuJoCo with the generator's own code.

**Headline (run fm2, 50 min on the 4090, 300 held-out pairs, K = 16 proposals per method, same pairs for all):**
flow-model proposals stack 2,487/4,800 (51.8%) vs the generator's geometric `guided` proposals 2,092/4,800 (43.6%)
and `random` drops 535/4,800 (11.1%); conditioned on a 25 deg stability target with CFG, 2,765/4,800 (57.6%).
Pair-level bootstrap: fm - guided +8.2 pts [95% CI +5.4, +10.9]. Simulating only the predictor's top-1 of 16:
fm 193/300 pairs (64.3%) vs guided 163/300 (54.3%). Asking for higher stability raises both the stacked rate and the
measured min tilt of successes (+2.0 deg [+1.5, +2.7] for 25 vs 3 deg). On pairs where the geometry module finds a
support patch, fm and guided are about equal (68.5% vs 67.9%); the gain comes from pairs where it finds none
(18.2% vs 1.9%). Details in "Results"; per-run reports in `data/stackgen/runs/<run>/eval/report.md`.

**Towers (`stackgen/stack_with_model.py`, fm2, 96 episodes of 8 held-out objects each, gen_towers' acceptance rule).**
With all placed objects as context, the learned placer put 301 of 564 offered objects onto the tower (3.1 per episode)
vs 182/486 (1.9) for the generator's guided proposals on the same objects with the same ranking. That is +1.24 objects per
episode [+0.91, +1.60]: more on 54 episodes, fewer on 10. It needed 17.0 simulations per placement vs 29.2, and gained
+0.13 m more height [+0.04, +0.23]. The towers are fragile: the median min tilt of the final tower is 1.4 deg (guided
4.5 deg). At equal tower size, both methods are marginal once 3+ objects are on. See "Towers built with the learned
placer".

**fm3 (fm2's recipe on 648k → 792k trials, pairs only, 40 min) is not better; fm2 stays the recommended weights.**
On the same 300 pairs:
- fm3 fm_hi: 2,741/4,800 (57.1%), vs fm2's 57.6%; the paired difference is −0.5 pts [−1.5, +0.6].
- fm3 unconditional: 49.5%, vs fm2's 51.8%; −2.3 pts [−3.3, −1.3].

fm3 got only 33k steps (fm2 45k) because the tower demo shared the GPU.

Code: `stackgen/dataset.py` (cloud cache, trial tensors), `stackgen/model.py` (frames, network, sampler, `Placer`),
`stackgen/train_placement.py`, `stackgen/eval_placement.py`, `stackgen/stack_with_model.py` (tower demo), tests
`tests/test_model.py`.

## Inputs, outputs, frames

**Context frame F** (built from the objects already placed; for pair data, the base as it rests):
- origin: x, y = mean of the context surface points (posed), z = middle of their vertical extent;
- axes: world axes (z up). World yaw is handled by augmentation: during training the whole pair is rotated by a
  random yaw about the origin, so the model is yaw-equivariant; at inference the frame yaw is 0 (world);
- unit length L = largest distance of a context surface point from the origin (metres). All geometry the network
  sees is divided by L.

**Inputs**
- context objects (a set; pair data has one): each asset's 1024-point cloud (points + normals, farthest-point-sampling
  order, from the packed cache), scaled by `scale_mult`, posed by its world pose, expressed in F / L;
- the object to place: its cloud in its own canonical frame, times `scale_mult` / L;
- 4 scalars: log L, log scale_mult of the top, log(mass top / mass context) / 3, log(top radius / L);
- flow model only: the stability condition = minimum of the 8 critical tilt angles (deg, continuous, embedded with
  Fourier features); dropped (learned null embedding) with probability 0.2 so classifier-free guidance works.
  Stacks flagged `tilt_static0 == False` (rock with no tilt) are given 0 deg.

**Output (flow model)**: the top's resting pose in F: x = [t (3), r6 (6)], t = position of the top's canonical origin
in F / L, r6 = first two columns of its rotation matrix in F (6D representation; Gram-Schmidt projects any 6-vector
to SO(3)). `frame_to_world` maps it back to a world pose7. Translation is standardised with the training mean/std
(stored in the checkpoint).

**Output (predictor)**: for a proposed *initial* (pre-drop) pose of the top: logit of `stacked` and min tilt / 45 deg.

## Network (both models, ~7.5 M parameters each)

- Point tokenizer: 32 patch centres (the FPS prefix of the cloud), k = 24 nearest neighbours each among 544 points
  (training: the 32 centres + a random 512 of the other 992 points, inference: the first 544), mini PointNet
  (relative xyz / patch radius, normal, log radius -> 64 -> 128 -> 128, max-pool) -> 256-d token + Fourier embedding
  of the centre. Shared by context and top.
- Top tokens also get an embedding of where each patch centre lands under the current pose x (the noisy x_t for the
  flow model, the proposal for the predictor), so attention sees the top posed against the context.
- Transformer: [pose token] + 32 top tokens + 32 tokens per context object (key-padding mask for a variable set),
  6 AdaLN blocks (dim 256, 8 heads, dropout 0.1), conditioned on time + stability + scalars.
- Head on the pose token: velocity (9) for flow; (logit, tilt) for the predictor.

Flow matching in the house convention (`kevin_experiments/stack_ar`): noise at t = 0, data at t = 1,
x_t = (1 - t) x0 + t x1, the network predicts x1 - x0, Euler sampling (50 steps), EMA weights (0.999) for sampling.
CFG at sampling: v = v_uncond + w (v_cond - v_uncond).

## Training data

Flow model: `stacked` trials of the train split, all proposal modes, target = the **settled** top pose relative to
the settled base. Predictor: all trials of the train split (successes and failures, all modes incl. `perturb`),
input = the initial poses (`base_pose0`, `top_pose0`). Production shards only (`data/stackgen/pairs/`; the pilot used
stale geometry and float32 poses). The trainer re-globs the shard directory every 10 minutes, so the training set grows
during a run. Data loading is on the GPU: all clouds (32,543 assets x 1024 x 6, fp16, 400 MB) and all trial poses
live in device memory, a batch is a gather.

## Commands

```bash
cd tim_experiments/stack_datagen
PY=../../.venv/bin/python
$PY -m stackgen.dataset --build-cache                  # once (30 s): data/stackgen/model_cache/{clouds.npy,meta.parquet}
$PY tests/test_model.py                                # rotation round-trip, frames, yaw equivariance, box-on-table (~80 s)
# run 1 (as trained overnight)
$PY -m stackgen.train_placement --run fm1 --minutes 55 --batch 512 --reglob 8 --val-every 4
# run 2 (mirror augmentation, regularised predictor trained every 2nd step, frozen val set)
$PY -m stackgen.train_placement --run fm2 --minutes 50 --batch 512 --reglob 10 --val-every 4 --mirror 1 \
    --dropout 0.15 --dropout-pred 0.3 --wd-pred 0.1 --pred-every 2 --min-top-z 0.005
# both are resumable: rerun the same command to continue up to --minutes of training in total

$PY -m stackgen.eval_placement --baselines --n-pairs 300 --k 16   # guided + random on the frozen held-out pairs
$PY -m stackgen.eval_placement --run fm2 --n-pairs 300 --k 16 --methods fm,fm_hi,fm_lo,fm_hi1
$PY -m stackgen.eval_placement --run fm2 --n-pairs 300 --k 4 --k-base 16 --tag _dose \
    --methods fm,fm_c5_w2,fm_c15_w2,fm_c25_w2,fm_c35_w2,fm_c25_w4  # stability dose-response
# run 3: fm2's recipe on all pair data at launch (648k trials, re-globbed), 40 min; pairs only (no tower steps)
$PY -m stackgen.train_placement --run fm3 --minutes 40 --batch 512 --reglob 10 --val-every 4 --mirror 1 \
    --dropout 0.15 --dropout-pred 0.3 --wd-pred 0.1 --pred-every 2 --min-top-z 0.005
$PY -m stackgen.eval_placement --run fm3 --n-pairs 300 --k 16 --methods fm,fm_hi --workers 4

# towers: 100 episodes x 4 methods (~16 min with 7 workers), then tables + towers_model.png + tower_build.gif
$PY -m stackgen.stack_with_model --run fm2 --episodes 100 --methods model,guided,model_top,guided_raw --workers 7
$PY -m stackgen.stack_with_model --run fm2 --report
$PY -m stackgen.stack_with_model --run fm2 --episodes 100 --methods model --stability -1 --tag towers_uncond
$PY -m stackgen.stack_with_model --run fm2 --episodes 60 --methods model,guided --margin 3 --tag towers_margin3
$PY -m stackgen.stack_with_model --run fm3 --episodes 70 --methods model --workers 4
# reruns resume: finished (episode, method) pairs in <run>/<tag>/episodes.parquet are skipped
```

Eval method names: `fm` (unconditional), `fm_hi` / `fm_lo` (condition `--hi` / `--lo` deg, CFG weight `--w`),
`fm_hi1` (hi, w = 1), `fm_c<deg>_w<w>` (any condition / weight), `guided`, `random`, and the derived `fm+guided`
(both pools of K, predictor picks one). `--ckpt best|last` and `--pred-ckpt best|last` choose the weights.
The held-out pairs are frozen in `data/stackgen/runs/eval_pairs_n300_s0/pairs.parquet` (drawn from production
val/test trials at 03:45), the baseline sims in `sims_baselines_k16.parquet` next to it.

Outputs in `data/stackgen/runs/<run>/`: `flow.pt`, `pred.pt` (last: model, EMA, optimiser), `flow_best.pt`,
`pred_best.pt` (EMA at best validation loss; used by default), `log.jsonl`, `loss.png`, `train.log`,
`eval/report.md|json`, `eval/sims_*.parquet`, `eval/samples_*.png`, `samples.png`.

## Using it in a planner

```python
from stackgen.model import Placer
from stackgen.eval_placement import drop_pose
pl = Placer('data/stackgen/runs/fm2')                       # loads flow_best.pt / pred_best.pt and the cloud cache
context = [(base_id, base_scale, base_pose7_world)]          # objects already placed (pair model: the support)
poses = pl.sample(context, top_id, top_scale, k=16, stability=25.0, guidance=2.0)   # (16, 7) resting-pose guesses
drops = [drop_pose(base_id, base_scale, base_pose7_world, top_id, top_scale, p)[0] for p in poses]  # +4 mm, de-penetrated
p_stacked, tilt_deg = pl.score(context, top_id, top_scale, drops)                   # rank, then simulate best first
```

`stability=None` samples unconditionally. The predictor scores initial (pre-drop) poses, so score the lifted poses.
For towers, pass every placed object in `context`. The frame and token set handle any number of objects, although the
weights were trained on pairs only (one context object). `stackgen/stack_with_model.py` is a complete tower loop:
sample, rank, de-penetrate against the whole tower, then `TowerGen.attempt`. It shows that multi-object contexts work
about as well as passing only the topmost object.

## Results

### Evaluation protocol

300 held-out pairs (base id, rest pose, scale, top id, scale, base yaw) drawn with seed 0 from production trials whose
objects are both in val/test (160 test, 140 val; frozen in `runs/eval_pairs_n300_s0/pairs.parquet`). Every method gets
K = 16 proposals per pair; every proposal is dropped and simulated with `PairGen.simulate` (identical labels to the
data, `stacked` as in SPEC.md), with the 64 MB MuJoCo arena of `gen_towers.py` (re-running the baselines with and
without it gave identical labels). "single" = mean over all 4,800 proposals; "any-of-16" = pairs with at least one
stacked proposal (a planner that simulates all 16); "predictor top-1" = the proposal with the highest predicted
p(stacked) (a planner that simulates one). "Clear stack" = stacked with the top's lowest point >= 2 cm above the
floor (audit: 16% of stacked data rows are lower). 255/300 pairs have at least one stacked proposal across all
28,800 simulated proposals (empirical ceiling for best-of-K).

### Run fm1 (55 min, 37,311 steps, batch 512; flow = final EMA, predictor = EMA at step 2,782)

Data: production shards re-globbed every 8 min, 34k trials at the start -> 252k at the end (83.9k train-split
successes, 226.7k train-split trials, 31.9k objects). Loss: flow train MSE 1.07 -> 0.35, val minimum 0.74 at ~8k
steps rising to 1.24 at the end (memorisation: train loss jumps at every re-glob; the val set also shifted with
re-globs in this run). Predictor: train BCE -> 0.03, val BCE 0.55-0.95, val AUC flat 0.887-0.896 (overfits: the
step-2,782 weights rank best). Physics kept improving despite the val MSE: single-sample stacked 42.4% (8 min) ->
46.8% (30 min) -> 45.4% (55 min, K=16 eval below).

| method | single-sample stacked | any-of-16 | predictor top-1 | tilt of successes mean / median (deg) | clear stack single / any |
|---|---|---|---|---|---|
| fm (unconditional) | 2180/4800 (45.4%) | 234/300 (78.0%) | 144/300 (48.0%) | 12.0 / 9.7 | 1819/4800 (37.9%) / 196 |
| fm_hi (25 deg, CFG w=2) | 2266/4800 (47.2%) | 229/300 (76.3%) | 150/300 (50.0%) | 13.1 / 11.4 | 1916/4800 (39.9%) / 199 |
| fm_hi1 (25 deg, w=1) | 2260/4800 (47.1%) | 231/300 (77.0%) | 160/300 (53.3%) | 12.5 / 10.4 | 1884/4800 (39.2%) / 195 |
| fm_lo (3 deg, w=2) | 1989/4800 (41.4%) | 227/300 (75.7%) | 155/300 (51.7%) | 11.5 / 9.1 | 1696/4800 (35.3%) / 193 |
| guided (generator) | 2092/4800 (43.6%) | 214/300 (71.3%) | 160/300 (53.3%) | 11.1 / 8.0 | 1758/4800 (36.6%) / 182 |
| random (generator) | 535/4800 (11.1%) | 166/300 (55.3%) | 84/300 (28.0%) | 12.9 / 11.3 | 453/4800 (9.4%) / 138 |
| fm + guided pooled (32) | 4272/9600 (44.5%) | 246/300 (82.0%) | 163/300 (54.3%) | 11.6 / 8.8 | - / 207 |

Paired bootstrap over pairs (2,000 resamples): fm - guided single +1.8 pts, 95% CI [-1.6, +5.1] (not significant);
any-of-16 +6.7 pts [+2.3, +10.7]. fm_hi - guided single +3.6 [-0.0, +7.0]. fm_hi - fm_lo single +5.8 [+3.3, +8.2].
Guided proposals fell back to random drops 1,625/4,800 times (the top fits no support patch). Split by that: on the
179 pairs where a patch always fits, guided 67.9% vs fm 60.2% single (any-of-16 172 vs 165 pairs); on the 87 pairs
where none ever fits, guided ~1.9% vs fm 15.4% (fm finds a stack on 38/87). The model's advantage is coverage of pairs
the geometry module cannot handle; on pairs it can handle, the geometric proposals are more precise (settle drift of
successes: guided 0.2 cm / 1.6 deg median, fm 0.4 cm / 5.3 deg).

Stability condition: asking for 25 deg instead of 3 deg raises the stacked rate (47.2% vs 41.4%) and the measured
min tilt of successes a little: on the 210 pairs with successes under both, hi - lo = +1.41 deg mean (median +0.30),
hi higher on 124/210 pairs.

Data reference (production shards at 04:49, 348k trials; held-out rows): all schemes guided 61.6%, random 7.6%, nest
54.9%, perturb 58.9%; uniform scheme (unbiased) guided 57.5%, random 5.0%, nest 39.5%. The data's guided rate is
conditional on a patch fitting (the generator redraws the top otherwise); on fixed pairs guided is 43.6%.

Ablations on fm1: 100 Euler steps instead of 50 changes nothing (44.9% vs 45.4% single, 234/300 any-of-16), so
integration error is not the limit. Re-ranking fm1's proposals with fm2's regularised predictor (see below) raises
the predictor top-1 from 144/300 to 173/300 for fm and from 160 to 169 for guided: the fm1 predictor was the weak link.

### Run fm2 (50 min, 45,027 steps, batch 512; flow = EMA at best val = final, predictor = EMA at best val AUC, step 21,213)

Changes from fm1: mirror augmentation (whole scene reflected x -> -x, the top pose mapped to M R M; labels are
mirror invariant), flow dropout 0.15, predictor dropout 0.3 / weight decay 0.1 / one predictor step per 2 flow steps,
flow targets without the 3.7% of positives whose top is < 5 mm above the floor (audit), validation set frozen by
trial id at the start. Data: 288k trials at the start -> 504k at the end (161.7k train successes, 453.5k train
trials, 32.5k objects). Loss: flow train MSE 1.07 -> 0.70, val 0.748 -> 0.687, falling monotonically (no
memorisation). Predictor: train BCE 0.46 -> 0.23; val BCE minimum 0.302 and AUC maximum 0.940 at step ~21k, then
mild overfitting (final 0.343 / 0.933); val min-tilt MAE 5.7 deg (a constant predictor: 8.2 deg).

| method | single-sample stacked | any-of-16 | predictor top-1 | tilt of successes mean / median (deg) | clear stack single / any |
|---|---|---|---|---|---|
| fm (unconditional) | 2487/4800 (51.8%) | 246/300 (82.0%) | 193/300 (64.3%) | 11.6 / 9.5 | 2106/4800 (43.9%) / 211 |
| fm_hi (25 deg, CFG w=2) | 2765/4800 (57.6%) | 251/300 (83.7%) | 185/300 (61.7%) | 13.0 / 11.1 | 2330/4800 (48.5%) / 215 |
| fm_hi1 (25 deg, w=1) | 2591/4800 (54.0%) | 245/300 (81.7%) | 183/300 (61.0%) | 12.8 / 10.6 | 2169/4800 (45.2%) / 208 |
| fm_lo (3 deg, w=2) | 2207/4800 (46.0%) | 238/300 (79.3%) | 183/300 (61.0%) | 10.8 / 8.1 | 1864/4800 (38.8%) / 202 |
| guided (generator) | 2092/4800 (43.6%) | 214/300 (71.3%) | 163/300 (54.3%) | 11.1 / 8.0 | 1758/4800 (36.6%) / 182 |
| random (generator) | 535/4800 (11.1%) | 166/300 (55.3%) | 112/300 (37.3%) | 12.9 / 11.3 | 453/4800 (9.4%) / 138 |
| fm + guided pooled (32) | 4579/9600 (47.7%) | 250/300 (83.3%) | 195/300 (65.0%) | 11.4 / 8.7 | 3864/9600 (40.2%) / 214 |

(Predictor top-1 uses fm2's predictor for every row, including guided / random.) 263/300 pairs have a stacked
proposal from some method.

Paired bootstrap over pairs (2,000 resamples, 95% CI): fm - guided single +8.2 pts [+5.4, +10.9], any-of-16 +10.7
[+6.7, +14.7], predictor top-1 +10.0 [+4.3, +15.7], clear stacks +7.2 [+4.5, +10.1]; fm_hi - guided single +14.0
[+10.8, +17.2]; fm_hi - fm_lo single +11.6 [+9.3, +13.9]; per-pair tilt of successes fm_hi - fm_lo +2.04 deg
[+1.45, +2.65] (235 pairs with successes under both). By guided's patch fit (fixed by the pair): patch always fits
(179 pairs) fm 68.5%, fm_hi 73.5%, guided 67.9%; mixed (34) fm 50.2%, guided 21.9%; never fits (87) fm 18.2%
(41/87 pairs any-of-16), guided 1.9% (15/87, all from its random fallback). 27% of fm samples need > 2 cm of lift
out of penetration (fm1: 37%); median lift = the 4 mm gap.

Stability dose-response (fm2, K = 4, same pairs, CFG w = 2): condition 5 / 15 / 25 / 35 deg -> stacked
578 / 622 / 674 / 689 of 1,200 (48.2 / 51.8 / 56.2 / 57.4%), tilt of successes mean 10.8 / 12.3 / 12.9 / 13.7 deg
(median 7.7 / 9.9 / 10.8 / 12.1); unconditional 605/1,200 (50.4%), 11.8 / 9.3 deg; 25 deg with w = 4: 689/1,200
(57.4%), 13.1 / 11.5 deg. Report: `runs/fm2/eval_dose/report.md`.

Data reference (all production shards at 05:38, 612k trials; `runs/fm2/eval/report.md`), held-out rows of the
uniform pair scheme (unbiased): guided 1,864/3,265 (57.1%), random 211/4,376 (4.8%), nest 251/652 (38.5%). The data's
guided rate is conditional on a patch fitting (the generator redraws the top otherwise), so it is higher than the
43.6% guided gets on fixed pairs.

Samples: `runs/fm2/samples.png` (16 settled fm / fm_hi placements, half stacked, half not), `runs/fm2/eval/samples_*_init.png`
(the same proposals before the drop), `runs/fm2/eval/best_of_k.png` (success vs k, with and without ranking).

### Run fm3 (40 min, 33,254 steps; flow and predictor = final EMA = best on validation)

The recipe is fm2's, unchanged, trained on all pair data present at launch, re-globbed every 10 minutes: 648k
trials at the start, 792k at the end (254.5k train successes, 713.0k train trials, 32.5k objects). Its validation
set is its own frozen one, so the numbers are not comparable with fm2's: final val MSE 0.693, predictor AUC 0.942,
tilt MAE 5.6 deg.

Tower steps were **not** added as multi-object training examples. Doing it safely (a new context loader, a tower-level
tilt condition, validation) did not fit the 15 minutes allowed, so fm3 is pairs only. The GPU was shared with the
tower demo's inference workers for most of the run, hence 33k steps against fm2's 45k in a similar time.

| method | single-sample stacked | any-of-16 | predictor top-1 | tilt of successes mean / median (deg) | clear stack single / any |
|---|---|---|---|---|---|
| fm3 fm (unconditional) | 2375/4800 (49.5%) | 241/300 (80.3%) | 190/300 (63.3%) | 11.8 / 9.5 | 1990/4800 (41.5%) / 207 |
| fm3 fm_hi (25 deg, CFG w=2) | 2741/4800 (57.1%) | 248/300 (82.7%) | 196/300 (65.3%) | 13.0 / 11.3 | 2311/4800 (48.1%) / 210 |
| fm2 fm_hi (for reference) | 2765/4800 (57.6%) | 251/300 (83.7%) | 185/300 (61.7%) | 13.0 / 11.1 | 2330/4800 (48.5%) / 215 |
| guided (ranked by fm3's predictor) | 2092/4800 (43.6%) | 214/300 (71.3%) | 170/300 (56.7%) | 11.1 / 8.0 | 1758/4800 (36.6%) / 182 |

Paired bootstrap over the same 300 pairs (95% CI, points):

| comparison | single sample | any-of-16 | predictor top-1 | clear stack |
|---|---|---|---|---|
| fm3 fm_hi − fm2 fm_hi | −0.5 [−1.5, +0.6] | −1.0 [−3.7, +1.7] | +3.7 [−1.0, +8.7] | −0.4 [−1.4, +0.6] |
| fm3 fm − fm2 fm | −2.3 [−3.3, −1.3] | −1.7 [−4.0, +0.7] | −1.0 [−5.0, +3.3] | −2.4 [−3.4, −1.5] |
| fm3 fm_hi − guided | +13.5 [+10.2, +16.8] | +11.3 [+7.3, +15.3] | +8.7 [+3.3, +14.3] | +11.5 [+8.3, +14.6] |

Towers with fm3, same loop, `model` setting, first 70 episodes (66 usable):
- 220/404 objects placed, 3.33 per episode, 16.2 simulations per placement, final tilt median 0.8 deg.
- Paired against fm2 on the same 66 episodes: +0.17 placed [−0.08, +0.44], n.s.

Verdict: 30% more pair data and fewer steps gave the same conditioned model and a slightly worse unconditional one.
**Keep fm2.** The next gain needs something other than more pair data, e.g. tower steps as context sets, or
training the predictor on the model's own samples. Report: `runs/fm3/eval/report.md`, towers
`runs/fm3/towers/report.md`.

### Towers built with the learned placer (`stackgen/stack_with_model.py`, fm2)

**Protocol.** Episode e draws 8 test-split objects (seed 10000 + e, balanced sampler, random scale from the scale
grid), the same for every method. The first is dropped on the floor in a random rest pose and settled; the other 7
are offered in that fixed order. Order and object choice are random, not compat-weighted as in `gen_towers`, so many
offered objects cannot be placed at all.

For each offered object:
1. Make K = 16 proposals and rank them by fm2's predictor.
2. Simulate them one at a time in rank order from the tower's current state. Each proposal is first lifted out of
   penetration against the whole tower and the floor, the same rule as `eval_placement.drop_pose`.
3. Judge each drop with `TowerGen.attempt`, i.e. gen_towers' own acceptance rule: everything rests, no placed object
   moves, the new object has a support parent in the tower and does not touch the floor, its load is 0.5-1.5 of its
   weight, and there is no deep penetration.
4. Keep the first proposal that passes and roll back the failures. An object with no passing proposal among the 16
   is skipped.

The episode stops after 3 consecutive skipped objects. The final tower gets the 8-direction `tilt_test`
(45 deg max, 4 bisection steps).

Methods:
- `model`: `Placer.sample(context = every placed object, stability = 25, guidance = 2)`, poses +4 mm.
- `model_top`: the pair-model fallback; the context is only the placed object whose top is highest.
- `guided`: `TowerGen.propose`'s guided branch, re-implemented for a fixed object. It picks exposed support patches
  weighted toward the top, draws a random rest pose and calls `propose_on_patch`, falling back to its random drop
  above the tower when no patch fits. There are no bridges, and the object is never redrawn. Proposals are ranked by
  the same predictor.
- `guided_raw`: the same proposals in drawn order.

4 of 100 bases did not settle; those episodes are excluded for every method, leaving 96.

| method | placed / offered | placed per episode mean (median) | episodes with ≥3 / 0 / all 7 placed | simulations per placement | placed at the 1st attempt | final height m | height gain m mean (median) | final min tilt deg mean (median) | towers ≥3 deg |
|---|---|---|---|---|---|---|---|---|---|
| model (fm2, context = all placed) | 301/564 | 3.14 (3) | 55 / 10 / 5 | 17.0 (5,127/301) | 162 | 0.673 | 0.415 (0.261) | 4.9 (1.4) | 35/96 |
| model_top (context = top object) | 287/571 | 2.99 (3) | 56 / 10 / 4 | 18.2 (5,233/287) | 173 | 0.688 | 0.429 (0.247) | 4.2 (1.0) | 29/96 |
| guided (ranked by fm2 predictor) | 182/486 | 1.90 (1) | 29 / 29 / 3 | 29.2 (5,307/182) | 107 | 0.540 | 0.282 (0.086) | 9.2 (4.5) | 56/96 |
| guided_raw (drawn order) | 195/497 | 2.03 (1) | 34 / 28 / 1 | 28.5 (5,559/195) | 78 | 0.529 | 0.270 (0.089) | 8.4 (3.6) | 55/96 |

"Simulations per placement" counts every simulated drop, including the 16 spent on each skipped object. Objects
with no acceptable proposal among 16: model 263, model_top 284, guided 304, guided_raw 302.

Paired over the 96 episodes, with a bootstrap 95% CI of the mean difference:

| comparison | objects placed | height gain (m) | final min tilt (deg) | episodes more / fewer / tied |
|---|---|---|---|---|
| model − guided | +1.24 [+0.91, +1.60] | +0.133 [+0.037, +0.230] | −4.3 [−6.3, −2.5] | 54 / 10 / 32 |
| model − guided_raw | +1.10 [+0.77, +1.46] | +0.144 [+0.053, +0.233] | −3.5 [−5.6, −1.6] | |
| model − model_top | +0.15 [−0.06, +0.35] (n.s.) | −0.014 [−0.082, +0.042] | +0.7 [+0.0, +1.5] | |
| guided − guided_raw | −0.14 [−0.38, +0.08] | | | |

Ranking by the predictor does not raise the number placed for guided (n.s.). It does cut the attempts before the
accepted proposal: mean rank 2.4 vs 3.7, and 107 vs 78 placements at the first attempt.

Not every placement raises the tower: 184/301 model placements raised the tower top by > 1 cm, as did 110/182 for
guided. The rest sit on a lower part of the tower, e.g. beside other objects on a large base.

Final-tower min tilt by number of objects on the base (median deg; count in brackets):

| objects on the base | 0 | 1 | 2 | 3 | 4 | ≥5 |
|---|---|---|---|---|---|---|
| model | 10.8 (10) | 2.2 (21) | 1.5 (10) | 1.5 (12) | 0.8 (14) | 0.8 (29) |
| guided | 12.3 (29) | 2.9 (23) | 6.0 (15) | 2.2 (9) | 0.7 (8) | 0.7 (12) |

The model's lower overall tilt is mostly because it builds bigger towers. At equal size, both methods' towers are
marginal (median < 3 deg from one object on, < 1 deg from 4 on). The acceptance rule only asks that the tower stands
under gravity. The 25 deg stability condition, which raised the tilt of pair stacks by ~2 deg, does not make towers
robust. A planner that wants a margin has to ask for it (next paragraph).

Two variants on the same episodes:
- **Unconditional** (`--stability -1`): the stability condition does not matter for towers.
  - model: 295/565 placed, 3.07 per episode, 17.5 simulations per placement, final tilt median 1.0 deg.
  - Paired against the 25 deg run: −0.06 placed [−0.28, +0.15], tilt −0.8 deg [−1.9, +0.2], both n.s.
- **Margin 3 deg** (`--margin 3`, 60 episodes, 56 usable): a step is also rejected if the tower's 8-direction tilt
  test after it is below 3 deg.

| method (margin 3 deg) | placed / offered | placed per episode mean (median) | episodes with ≥3 / 0 placed | simulations per placement | final height m | height gain m mean (median) | final min tilt deg mean (median) | towers ≥3 deg |
|---|---|---|---|---|---|---|---|---|
| model | 129/301 | 2.30 (2) | 20 / 11 | 24.6 (3,170/129) | 0.489 | 0.292 (0.162) | 8.9 (5.8) | 51/56 |
| guided | 86/266 | 1.54 (1) | 13 / 21 | 36.3 (3,123/86) | 0.380 | 0.183 (0.026) | 11.0 (6.3) | 50/56 |

  - Paired, model − guided: placed +0.77 [+0.38, +1.18] (more on 24 episodes, fewer on 5); gain +0.108 m
    [+0.055, +0.170].
  - 261 model proposals and 90 guided proposals passed gen_towers' rule but were rejected for the margin.

The learned placer's lead survives a stability requirement. The cost is fewer placements: 2.30 per episode against
3.14 without the margin, though the first figure covers only the first 60 episodes.

Failure modes of the simulated drops:

| method | tower_moved | unrested | new_fell | proposal_collides |
|---|---|---|---|---|
| model | 1,990 | 1,620 | 743 | 469 |
| guided | 2,268 | 1,660 | 1,086 | 107 |

The model's samples land inside the tower more often. 43.5% of its accepted placements needed > 2 cm of lift out of
penetration, against 30% with the top-only context and 18% for guided. That is a symptom of the multi-object context
being out of distribution, yet it does not cost placements.

Figures:
- `runs/fm2/towers_model.png`: the 8 tallest model towers with min tilt ≥ 3 deg. They show real multi-object stacks:
  a 3.0 m column of a cabinet, box, box and small items; a table carrying an upside-down chair; a 7-object pile.
  Several are piles on a large base rather than columns.
- `runs/fm2/tower_build.gif`: episode 72 built drop by drop.

Copies are in `results/model/`. Episode and step tables: `runs/fm2/towers/{episodes,steps}.parquet`, report
`runs/fm2/towers/report.md`.

## What limits it

- **Pose precision.** 27% of fm2 samples (1,316/4,800; fm1 37%) interpenetrate the base enough to need > 2 cm of lift
  before the drop; those stack 30.1% of the time against 60.0% for the rest. Successes settle 0.3 cm / 3.4 deg from
  the sampled pose (guided: 0.2 cm / 1.6 deg). A cheap fix is a few gradient steps on a penetration / support penalty after
  sampling, or training the predictor on the model's own samples and resampling.
- **Memorisation.** fm1 (no mirror augmentation, 84k successes at the end) memorised: its validation MSE rose after
  ~10 minutes, though physics success kept improving. fm2 (mirror augmentation, more data from the start, more
  dropout) did not, and stacks 51.8% vs fm1's 45.4%. Its predictor still overfits after ~25 minutes (best weights kept).
  With ~32k objects in total, more shape variety (augmentation) matters more than more steps.
- **Predictor shift.** The predictor is trained on the generator's proposals (guided / random / nest / perturb) and is
  less accurate on model samples (within-method AUC 0.87-0.89 on fm vs 0.93 on guided for fm2). Ranking adds ~10 pts
  over a single sample, but stays ~18 pts below "any of 16" (64% vs 82%): training it on the model's own samples
  would be the next step.
- **Stability conditioning is modest on the measured angle.** Asking for a high min tilt raises the success rate by
  ~10 pts and the tilt of successes by ~2-3 deg (5 -> 35 deg target: 10.8 -> 13.7 deg mean); the model does not
  reach the requested 25-35 deg (tilt labels have ~2.8 deg bracket noise; 13% of positives are below 1 deg).
- **Pairs only.** The context is a set and the frame is built from all context objects, but the weights only saw one
  context object. In the tower loop, the all-objects context works as well as the top-object fallback (placed
  +0.15 [−0.06, +0.35], n.s.), but its samples land in penetration more often (43% of accepted placements needed
  > 2 cm of lift). Tower steps (`data/stackgen/towers/`) are the obvious next training data; they were not added in fm3
  for lack of time to do it safely.
- **Towers are fragile.** Accepted towers are only required to stand. Final towers with 3+ objects have a median min
  tilt below 3 deg for both the model and guided proposals. A planner that wants robust towers should reject steps
  whose tower tilt test drops below a margin, or rank by the predicted tilt; the pair predictor's tilt head is not
  trained on towers.
- **Evaluation pairs follow the generator's pair distribution** (compat-weighted), including impossible pairs: 37/300
  pairs had no stacked proposal from any method (fm2 eval). `stacked` includes low stacks on flat bases (mug on
  scissors), hence the clear-stack column (top >= 2 cm above the floor); the ranking of methods is the same with it.
