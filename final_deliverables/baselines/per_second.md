# Metrics for each second of generation

| Method | Objects per scene | Seconds per scene ↓ | Objects placed per second ↑ | Objects that stay put per second ↑ | Collision-free scenes per minute ↑ | Table covered, % per second ↑ | Average judge score per second ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ours, phase 1 only (trained on all 4 datasets, generation masked to MesaTask) | 18.5 | 12.28 | **1.51** | **1.50** | 4.56 | **2.70** | n/a |
| Ours, two-phase (trained on all 4 datasets, generation masked to MesaTask) | 18.5 | 19.62 | 0.94 | 0.94 | 3.06 | 1.69 | n/a |
| Ours, phase 1 only (retrained on MesaTask only) | 16.4 | **11.72** | 1.40 | 1.39 | **4.61** | 2.31 | n/a |
| Ours, two-phase (retrained on MesaTask only) | 16.4 | 17.06 | 0.96 | 0.96 | 3.52 | 1.59 | n/a |
| TabletopGen, 18 released gallery scenes (time estimated from its code, not measured) | 7.2 | about 1200 | 0.006 | 0.006 | 0.05 | 0.018 | 0.0047 |

Each value is the metric of the main table divided by the generation time of one scene. Times are phase 1 (PyTorch) plus, for two-phase rows, phase 2 (MuJoCo), on an Apple M1 Pro CPU: no GPU, no MLX. TabletopGen's time is an estimate, not a measurement: its paper, project page and code repository state no generation time, and it was not run here (it needs paid Seedream, Hunyuan3D and OpenRouter keys and a CUDA machine). The estimate is about 20 minutes for a scene of 7 objects, plausibly 10 to 30, from reading its pipeline.py: one Seedream redraw and one Hunyuan3D mesh job per object, three at a time, polled every 15 s (about 7 min at an assumed 2 min per mesh); a rotation search per object on the GPU, 72 rendered angles then 8 candidates of 140 optimiser steps each, plus one GPT-4.1 call (about 5 min); about 12 further calls to GPT-4.1, GPT-5, Gemini 2.5 Pro and Seedream for the scene image, segmentation, inpainting, sizes, top view and placement order (about 6 min); local segmentation and assembly (about 2 min). The service latencies are assumed typical values.
