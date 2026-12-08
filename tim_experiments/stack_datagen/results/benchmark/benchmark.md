Written by `python -m stackgen.benchmark table`. Definitions and caveats: [BENCHMARK.md](../../BENCHMARK.md).

| Scenes scored here (MuJoCo) | Scenes | Objects / scene | Stacked / scene | Col_O % | Col_S % | DSS % | DSS % of stacked |
|---|---|---|---|---|---|---|---|
| Ours: stack_table_model, boxes as generated | 24 | 10.9 | 0.9 | 7.96 | 66.7 | 73.2 | 52.4 |
| Ours: stack_table_model, real scanned objects | 24 | 10.9 | 0.9 | 0.32 | 20.8 | 86.2 | 57.1 |
| Earlier: v5 + nudge, boxes as generated | 6 | 57.2 | 17.3 | 0.00 | 0.0 | 100.0 | 100.0 |
| Earlier: v5 + nudge, real scanned objects | 6 | 57.2 | 17.3 | 0.08 | 83.3 | 95.0 | 87.5 |
| TabletopGen: 18 released scenes | 18 | 7.2 | 0.5 | 0.00 | 0.0 | 94.6 | 55.6 |

| Col_O % / Col_S % when a pair collides beyond | 1mm | 2mm | 5mm | 10mm |
|---|---|---|---|---|
| Ours: stack_table_model, boxes as generated | 8.47 / 75.0 | 8.27 / 70.8 | 7.96 / 66.7 | 7.26 / 66.7 |
| Ours: stack_table_model, real scanned objects | 0.89 / 41.7 | 0.64 / 29.2 | 0.32 / 20.8 | 0.19 / 12.5 |
| Earlier: v5 + nudge, boxes as generated | 0.85 / 100.0 | 0.72 / 100.0 | 0.00 / 0.0 | 0.00 / 0.0 |
| Earlier: v5 + nudge, real scanned objects | 0.14 / 100.0 | 0.11 / 83.3 | 0.08 / 83.3 | 0.04 / 33.3 |
| TabletopGen: 18 released scenes | 0.00 / 0.0 | 0.00 / 0.0 | 0.00 / 0.0 | 0.00 / 0.0 |

| Reported in the TabletopGen paper (Isaac Sim) | Input | Scenes | Col_O % | Col_S % | DSS % | Table |
|---|---|---|---|---|---|---|
| TabletopGen | image | 78 | 0.42 | 7.69 | 92.13 | Tab. 1, Tab. 5 |
| TabletopGen | text | 30 | 0.20 | 6.67 | – | Tab. 2 |
| MesaTask | text | 30 | 4.95 | 63.33 | – | Tab. 2 |
| Holodeck-table | text | 30 | 0.00 | 0.00 | – | Tab. 2 |
| MIDI | image | 78 | 17.39 | 98.72 | 3.96 | Tab. 1, Tab. 5 |
| Gen3DSR | image | 78 | 16.88 | 85.90 | – | Tab. 1 |
| ACDC | image | 78 | 8.23 | 67.95 | – | Tab. 1 |
| SceneGen | image | 78 | 21.69 | 98.72 | 0.67 | Tab. 5 |
| FlashSculptor | image | 78 | 9.11 | 78.21 | 6.42 | Tab. 5 |
