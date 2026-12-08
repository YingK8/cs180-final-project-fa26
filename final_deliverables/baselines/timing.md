# Timing

| Model | Training data | Steps | Training time (Kaggle T4) |
|---|---|---|---|
| StackTableModel, all 4 datasets (runs/no_dataset_label) | TO-Scene + InternScenes scans + InternScenes generated + MesaTask: 35,337 training tables | 15000 | 35.6 min training (0.143 s / step); 61.4 min whole Kaggle run with evaluation |
| StackTableModel, MesaTask only (runs/mesatask_only) | MesaTask: 11,163 training tables | 15000 | 36.8 min training (0.147 s / step); 78.8 min whole Kaggle run with evaluation |
| TabletopGen | none: training-free (pretrained Seedream, GroundedSAM-2, Hunyuan3D, GPT) | n/a | n/a |

| Weights | Scenes | Objects | Phase 1 s / scene | Phase 1 s / object | Phase 2 s / scene | Phase 2 s / object | Both s / scene |
|---|---|---|---|---|---|---|---|
| all data | 30 | 555 | 12.28 | 0.664 | 5.929 | 0.3205 | 18.21 |
| mesatask only | 30 | 492 | 11.72 | 0.715 | 3.491 | 0.2129 | 15.21 |

Notes

- Training time is read from the Kaggle log of the run (time of step 15,000 minus time of step 1,000, scaled to 15,000 steps), on one Tesla T4.
- Generation time is measured with `time.perf_counter`, CPU only, one scene at a time. Phase 1 is the model (50 Euler steps per object, 8 candidate placements per object), on an Apple M1 Pro. Phase 2 is Tim's transfer (matching and placing a real model per box, a first settle, repair) and 5 s of simulated time in MuJoCo, on a Kaggle CPU session, so the two phases are not timed on the same machine.
- "Per object" is total time divided by total objects over the 30 prompts.
- TabletopGen: the paper (arXiv 2512.01204v4) states no generation time that we found, and we could not run it (it needs paid Seedream, Hunyuan3D and OpenRouter access and Isaac Sim). No timing is given for it.
