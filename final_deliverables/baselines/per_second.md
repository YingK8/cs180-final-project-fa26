# Metrics for each second of generation

| Method | Objects per scene | Seconds per scene ↓ | Objects placed per second ↑ | Objects that stay put per second ↑ | Collision-free scenes per minute ↑ | Table covered, % per second ↑ | Average judge score per second ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ours, phase 1 only (trained on all 4 datasets, generation masked to MesaTask) | 18.5 | 12.28 | **1.51** | **1.50** | 4.56 | **2.70** | n/a |
| Ours, two-phase (trained on all 4 datasets, generation masked to MesaTask) | 18.5 | 18.21 | 1.02 | 1.02 | 3.30 | 1.82 | n/a |
| Ours, phase 1 only (retrained on MesaTask only) | 16.4 | **11.72** | 1.40 | 1.39 | **4.61** | 2.31 | n/a |
| Ours, two-phase (retrained on MesaTask only) | 16.4 | 15.21 | 1.08 | 1.08 | 3.94 | 1.78 | n/a |
| TabletopGen, 18 released gallery scenes | 7.2 | not stated: about 20 GPT calls and 7 Hunyuan3D meshes per scene | n/a | n/a | n/a | n/a | n/a |

Each value is the metric of the main table divided by the generation time of one scene. Times are phase 1 (PyTorch) plus, for two-phase rows, phase 2 (MuJoCo), on an Apple M1 Pro CPU: no GPU, no MLX. TabletopGen states no generation time and was not run here, so its row gives the model calls its pipeline.py makes for a scene of 7 objects instead: 20 GPT calls (6 for the scene plus 2 for each object: GPT-4.1 and GPT-5), 1 Gemini 2.5 Pro call, 1 Doubao call, 7 Hunyuan3D mesh jobs and at least 9 Seedream images. Retries add up to 16 more GPT calls.
