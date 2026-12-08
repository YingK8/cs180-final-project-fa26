Notes

- Training time is read from the Kaggle log of the run (time of step 15,000 minus time of step 1,000, scaled to 15,000 steps), on one Tesla T4.
- Generation time is measured here with `time.perf_counter` on an Apple M1 Pro, CPU only, one scene at a time. Phase 1 is the model (50 Euler steps per object, 8 candidate placements per object). Phase 2 is 5 s of simulated time in MuJoCo.
- "Per object" is total time divided by total objects over the 30 prompts.
- TabletopGen: the paper (arXiv 2512.01204v4) states no generation time that we found, and we could not run it (it needs paid Seedream, Hunyuan3D and OpenRouter access and Isaac Sim). No timing is given for it.
