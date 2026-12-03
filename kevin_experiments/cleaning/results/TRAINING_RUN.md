# Longer training runs of the cleaning comparison

Run on 2026-12-03 on one rented RTX 3090 with `run_cleaning.sh` (in this folder). It runs `v5_scenes.py` 0-3, then `pilot.py` unchanged:
1,000 steps for all nine methods (the pilot as committed), then 5,000 and 20,000 steps for six of them.
One run per setting (seed 0), so small differences may be luck. `clean.pt` was built with `clean_data.py` as committed (6,000 layouts).

Files: `steps_1000.json`, `steps_5000.json`, `steps_20000.json`. Weights are not in git (three methods x three lengths, 37 MB each); ask Tim for them.

## Reference rows

| method | clean loss | angle (deg) | colliding pairs | off surface | compact | placement change on v5 scenes | class change on v5 scenes | minutes |
|---|---|---|---|---|---|---|---|---|
| clean layouts (the goal) | - | 0.000 | 0.000 | 0.000 | 0.587 | - | - | - |
| v5 unchanged | 0.837 | 6.294 | 0.133 | 0.210 | 0.340 | 0.000 | 0.000 | 0.006 |

## 1,000 steps

| method | clean loss | angle (deg) | colliding pairs | off surface | compact | placement change on v5 scenes | class change on v5 scenes | minutes |
|---|---|---|---|---|---|---|---|---|
| from scratch | 1.104 | 10.843 | 0.206 | 0.168 | 0.427 | 0.491 | 2.374 | 0.296 |
| all weights | 0.665 | 0.786 | 0.191 | 0.120 | 0.493 | 0.181 | 0.419 | 0.285 |
| all weights, 10x smaller steps | 0.700 | 1.411 | 0.171 | 0.145 | 0.431 | 0.101 | 0.163 | 0.286 |
| decoder only | 0.686 | 0.810 | 0.175 | 0.125 | 0.452 | 0.166 | 0.000 | 0.169 |
| last decoder layer | 0.725 | 1.851 | 0.158 | 0.155 | 0.409 | 0.117 | 0.000 | 0.148 |
| output layer only | 0.767 | 3.120 | 0.143 | 0.170 | 0.379 | 0.055 | 0.000 | 0.105 |
| small add-on (LoRA) | 0.682 | 1.177 | 0.184 | 0.135 | 0.458 | 0.152 | 0.519 | 0.288 |
| all weights + remember v5 | 0.668 | 1.289 | 0.180 | 0.129 | 0.449 | 0.031 | 0.012 | 0.640 |

## 5,000 steps

| method | clean loss | angle (deg) | colliding pairs | off surface | compact | placement change on v5 scenes | class change on v5 scenes | minutes |
|---|---|---|---|---|---|---|---|---|
| from scratch | 0.667 | 1.244 | 0.239 | 0.138 | 0.554 | 0.286 | 2.399 | 1.442 |
| all weights | 0.619 | 0.388 | 0.215 | 0.105 | 0.532 | 0.230 | 1.266 | 1.431 |
| all weights, 10x smaller steps | 0.666 | 0.807 | 0.175 | 0.126 | 0.461 | 0.150 | 0.245 | 1.471 |
| decoder only | 0.667 | 0.500 | 0.185 | 0.112 | 0.465 | 0.201 | 0.000 | 0.761 |
| small add-on (LoRA) | 0.656 | 0.590 | 0.187 | 0.109 | 0.477 | 0.202 | 0.760 | 1.384 |
| all weights + remember v5 | 0.622 | 0.556 | 0.211 | 0.094 | 0.527 | 0.036 | 0.032 | 3.002 |

## 20,000 steps

| method | clean loss | angle (deg) | colliding pairs | off surface | compact | placement change on v5 scenes | class change on v5 scenes | minutes |
|---|---|---|---|---|---|---|---|---|
| from scratch | 0.614 | 0.329 | 0.250 | 0.097 | 0.585 | 0.285 | 2.469 | 5.725 |
| all weights | 0.602 | 0.147 | 0.232 | 0.077 | 0.579 | 0.265 | 1.649 | 5.767 |
| all weights, 10x smaller steps | 0.624 | 0.438 | 0.215 | 0.102 | 0.530 | 0.212 | 0.326 | 5.775 |
| decoder only | 0.631 | 0.175 | 0.200 | 0.101 | 0.503 | 0.253 | 0.000 | 3.149 |
| small add-on (LoRA) | 0.619 | 0.312 | 0.229 | 0.092 | 0.556 | 0.265 | 0.996 | 5.553 |
| all weights + remember v5 | 0.605 | 0.238 | 0.219 | 0.080 | 0.547 | 0.029 | 0.053 | 12.230 |

## What the numbers say

- The 1,000-step run matches `fine_tuning_results.json`: the largest difference in clean loss, angle, colliding pairs, off surface and compact over all methods is 0.027.
- More steps keep helping the clean-layout scores. For "all weights": clean loss 0.665 -> 0.619 -> 0.602, angle 0.79 -> 0.39 -> 0.15 deg, off surface 0.120 -> 0.105 -> 0.078, compact 0.49 -> 0.53 -> 0.58 (goal 0.587).
- Colliding pairs get worse with more steps for every method: "all weights" 0.19 -> 0.21 -> 0.23, against 0.13 for v5 unchanged and 0 for the goal. Layouts get tighter and overlap more. `rebuild` uses no collision push, so this is the model alone.
- Forgetting grows with steps unless it is held back: class change on v5 scenes for "all weights" 0.42 -> 1.27 -> 1.65. "all weights + remember v5" stays at 0.05 (placement change 0.03) with almost the same clean scores at 20,000 steps (angle 0.24, off surface 0.080, compact 0.547), at about twice the training time.
- From scratch catches up on the clean scores by 20,000 steps (clean loss 0.615, compact 0.585) but has the most collisions (0.25) and keeps nothing of v5.
- "decoder only" keeps the class choice untouched by construction and has the fewest collisions among the trained methods at 20,000 steps (0.20), with angle 0.17 deg.
