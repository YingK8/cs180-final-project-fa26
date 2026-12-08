# Metrics for each second of generation

| Method | Objects per scene | Seconds per scene ↓ | Objects placed per second ↑ | Objects that stay put per second ↑ | Collision-free scenes per minute ↑ | Table covered, % per second ↑ | Average judge score per second ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ours, phase 1 only (trained on all 4 datasets, generation masked to MesaTask) | 18.5 | 12.28 | **1.51** | **1.50** | 4.56 | **2.70** | n/a |
| Ours, two-phase (trained on all 4 datasets, generation masked to MesaTask) | 18.5 | 19.62 | 0.94 | 0.94 | 3.06 | 1.69 | n/a |
| Ours, phase 1 only (retrained on MesaTask only) | 16.4 | **11.72** | 1.40 | 1.39 | **4.61** | 2.31 | n/a |
| Ours, two-phase (retrained on MesaTask only) | 16.4 | 17.06 | 0.96 | 0.96 | 3.52 | 1.59 | n/a |
| TabletopGen, 18 released gallery scenes | 7.2 | not stated | n/a | n/a | n/a | n/a | n/a |

Each value is the metric of the main table divided by the generation time of one scene. Times are phase 1 (PyTorch) plus, for two-phase rows, phase 2 (MuJoCo), on an Apple M1 Pro CPU: no GPU, no MLX. TabletopGen has no values because neither its paper, its project page nor its code repository states a generation time, and it could not be run here: it needs paid Seedream, Hunyuan3D and OpenRouter keys, a CUDA machine and Isaac Sim.
