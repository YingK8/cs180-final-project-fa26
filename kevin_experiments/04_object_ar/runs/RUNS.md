# The 7 table-model training runs

The model looks at an empty table. It picks an object, places it, and repeats until it decides to stop.

All runs are versions of the Kaggle notebook `kevinseriousying/table-ar`, from Nov 29–30, 2026 (UTC). Version 6 is left out because it trained nothing: it loaded the v5 model and drew more pictures. That leaves 7 training runs: v1, v2, v3, v4, v5, v7, v8.

## Summary

- **Best on TO-Scene tables: v5** (class mix 0.095, the lowest of any run).
- **MesaTask:** v5 and v7 are close. v5 has the better class mix, v7 the better object count.
- **The biggest improvement was fewer overlapping objects.** TO-Scene overlap fell from 0.077 (v3) to 0.015 (v5).
- **Still unsolved: overfitting.** The model starts memorizing the training tables early. Every checkpoint was saved between steps 3,000 and 9,000, but training ran past step 30,000.
- **The model has not clearly beaten KNN**, a simple method that copies a real table of similar size.

## Runs

| Run | What changed from the run before | What worked | What didn't |
|---|---|---|---|
| v1 | First run of this notebook. TO-Scene + InternScenes scans. 75 classes. | Trained and gave the first scores. | 7% of TO-Scene object pairs overlapped (real: 1%). Guidance 2 was worse than guidance 1 on all TO-Scene scores except off table. |
| v2 | Added InternScenes generated and MesaTask. Added the KNN comparison. Removed stacked objects. 197 classes. | All four datasets loaded. | Every loss was NaN (not a number). Cancelled. No checkpoint. Likely cause: the log of a zero-size object. |
| v3 | Minimum object size of 1 cm. Empty slots no longer go through a log. Training stops if a loss is not finite. | NaN gone. First scores on all four datasets. | Overlap still high: 7.7% on TO-Scene, 17.9% on MesaTask. KNN was better. |
| v4 | Size is copied from a real object of the same class. The model only picks position and angle. All tables are drawn from one pool; before, each dataset got an equal share. | Trained without NaN. | Cancelled before scoring, so there is no score to compare. |
| v5 | Removed guidance and the separate stop prediction. Tries 8 spots per object and keeps the one that overlaps least. | Overlap fell to 1.5% on TO-Scene and 3.7% on MesaTask. Off-table objects fell too. | Overfit. KNN is still better on TO-Scene class mix. |
| v7 | Dropped both InternScenes datasets. Training code is the same as v5. | MesaTask object count error: 0.059 (v5: 0.063). | Slightly worse class mix than v5 on both datasets. |
| v8 | Trained a second model that sees objects in a fixed order and learns only the next one (`table_model_ordered.pt`). Its "with invariance" rows are the v7 model, not a new one. | Showed that shuffling the order helps: on MesaTask, class mix is 0.192 with shuffling and 0.260 without. | The fixed-order model stops too soon on MesaTask (5.5 objects per table, real: 7.1) and overfits most. Shuffling does not win everywhere: on TO-Scene, neighbour distance is 0.093 without it and 0.102 with it. |

## Scores

200 held-out tables per dataset. Lower is better. "Other real" compares real tables with other real tables, so it is roughly the best score to expect.

| Run | TO-Scene overlap | TO-Scene class mix | TO-Scene count error | MesaTask overlap | MesaTask class mix | MesaTask count error |
|---|---|---|---|---|---|---|
| Other real | 0.010 | 0.067 | 0.031 | 0.060 | 0.162 | 0.053 |
| KNN | 0.005 | 0.079 | 0.051 | 0.050 | 0.192 | 0.050 |
| v1 (guidance 1) | 0.072 | 0.111 | 0.086 | – | – | – |
| v3 (guidance 1) | 0.077 | 0.117 | 0.088 | 0.179 | 0.233 | 0.064 |
| v5 | 0.015 | **0.095** | **0.047** | 0.037 | **0.179** | 0.063 |
| v7 | **0.014** | 0.101 | 0.050 | 0.055 | 0.192 | **0.059** |
| v8 fixed order | 0.021 | 0.113 | 0.059 | **0.028** | 0.260 | 0.104 |

- **Overlap:** share of object pairs that overlap by more than 10%.
- **Class mix:** how different the mix of object types is from real tables.
- **Count error:** how far the number of objects is from real tables.
- Bold marks the best of the runs listed (not the best overall; KNN and "other real" are comparisons).
- v2 and v4 have no scores. InternScenes is left out because its tables hold only about 2 objects; the scores are in each `table_metrics.json`.

## Checkpoints and commits

Each folder `v1` … `v8` holds the notebook Kaggle ran, the log, the checkpoint, the scores, and `run.json` (commit, SHA-256 of each file, saved step).

| Run | Checkpoint | Saved at step | Commit with the exact code | Branch with that commit | File in that commit |
|---|---|---|---|---|---|
| v1 | `v1/table_model.pt` | 3,000 | `a97f830` | `procedural-demo` | `runs/v1/notebook.ipynb` |
| v2 | none | – | `a97f830` | `procedural-demo` | `runs/v2/notebook.ipynb` |
| v3 | `v3/table_model.pt` | 6,000 | `a97f830` | `procedural-demo` | `runs/v3/notebook.ipynb` |
| v4 | `v4/table_model.pt` | 9,000 | `a97f830` | `procedural-demo` | `runs/v4/notebook.ipynb` |
| v5 | `v5/table_model.pt` | 9,000 | `355f1d2` | `procedural-demo`, `mt_dev` | `object_ar.ipynb` |
| v7 | `v7/table_model.pt` | 8,000 | `a97f830` | `procedural-demo` | `runs/v7/notebook.ipynb` |
| v8 | `v8/table_model_ordered.pt` | 7,000 | `ba825fe` | `procedural-demo` | `object_ar.ipynb` |

- "Exact" means the code cells match. All of these commits were made after the runs.
- v1–v4 and v7 had no matching commit when they ran. `a97f830` (Dec 2) stores the notebooks that were downloaded back from Kaggle.
- Saved steps are the lowest-loss step in each log. They come from the saving rule in the notebook.
- The checkpoints are in git on the `kevin-stacking` branch. Logs are not in git (`*.log` is ignored).
- Loading a model also needs `tables_cache.pt` (class names and size scales). It is on Kaggle, not here: `kaggle kernels output kevinseriousying/table-ar/5 --file-pattern tables_cache.pt`. Change the 5 to the run number.
