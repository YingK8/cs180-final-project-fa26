## What each column is

- **CwT, OQR, LCR, PP, Avg**: LLM judge scores on a 1-7 scale (Consistency with Text, Object Quality and Recognizability, Layout Coherence and Realism, Physical Plausibility, and their mean). These are the four criteria of TabletopGen's text-driven comparison (Table 2).
- **Col_O**: share of object pairs that collide. **Col_S**: share of scenes with at least one colliding pair. A pair collides when its shapes overlap by more than 5 mm.
- **DSS**: share of objects that move less than 3 cm and turn less than 30 degrees in 5 s of simulation.
- **SS**: share of objects whose centre, seen from above, lies inside what they rest on (the table outline, or the box of the supporting object).
- **Training time**: on one Kaggle T4, training steps only (`timing.md`).
- **Runtime**: seconds to generate one scene, CPU only (`timing.md`). Phase 1 is measured on an Apple M1 Pro; the two-phase row adds phase 2 (matching and placing the models, repair, the 5 s settle), on the same machine. Phase 1 now always generates 40 objects and keeps those that fit, so it takes longer than before. The TabletopGen paper states no generation time for itself, MesaTask or Holodeck-table.

- **Objects / m²** and **Table covered %**: how full the tables are (`packing_density.md`). No better direction; the real MesaTask tables are the reference.

## Current state of our rows (2026-12-08)

- **No stop.** The model may not choose to stop: it fills all 40 object slots. Each object is kept, in the order generated, if its box touches no kept box, a table object lies wholly on the table, and a stacked object's support was kept. This gives 18.5 objects per table, up from 8.1.
- **MesaTask classes only.** The model may only pick classes MesaTask has a size for, so no object is drawn as a grey box.
- **Models.** Every MesaTask model is turned upright by the one fixed rotation MesaTask's own loader uses; 12 models per class.
- **Judge scores of our rows are empty.** Our scenes were regenerated and have not been judged again. The reference row and TabletopGen's row keep their earlier judge scores, given on the earlier pictures (beige table).
- **Everything in our rows ran on one Apple M1 Pro**, phase 2 included.

## The reference row

The reference row is real data, not a method. For each prompt it takes one held-out MesaTask table of the same table type: a different table size and different objects from the prompt. It shows what real tables score with this judge and this physics check. Its CwT is what a table gets when it was not made for the prompt.

## How this differs from the paper

The paper leaves several things unstated. Each choice made here is listed so the numbers are not read as a like-for-like copy.

1. **Prompts.** The paper's 30 text prompts are not published. `prompts.json` holds 30 prompts written for this test, in the paper's category mix (12 office/living room, 8 dining/kitchen, 5 workbench/utility, 5 crafting/hobby).
2. **Our model does not read text.** It takes a table outline and one of 7 table types. A front end (one Claude Opus 5.5 call, saved in `prompts.json`) turns each prompt into a table type and a rectangle size. The objects are then sampled by the model, so they are typical for that kind of table and are not the objects the prompt names. CwT measures exactly this gap.
3. **Judge.** The paper uses GPT-4o and does not publish its scoring prompt, the views shown or the number of repeats. Here the judge is Claude Opus 5.5, run as subagents of a Claude Code session, with the rubric in `judge_prompt.md`. It sees a front view and a perspective view of each final scene (the MesaTask paper's protocol) and the prompt, and never the method name. Scenes were judged in mixed batches of several methods. Raw scores and reasons are in `judge/`.
4. **Published rows are not comparable in absolute terms.** They come from another judge (GPT-4o), other prompts, another simulator (Isaac Sim) and mesh-level collision. They are copied from the paper for reference.
5. **TabletopGen could not be run.** It needs paid Seedream, Hunyuan3D and OpenRouter access and Isaac Sim. Its row "18 released gallery scenes" uses the GLB scenes its authors released: the physics numbers are Tim's (`tim_experiments/stack_datagen/results/benchmark`, their own meshes in MuJoCo), the judge scores are from the same judge on renders with the same camera. These scenes have no text prompt, so CwT is n/a and Avg is the mean of the other three. They are its authors' own showcase, not a random sample. They are drawn on the same slab and with the same camera as ours (their own table model is not shown), and were judged blind in batches mixed with our scenes on the same 18 tables: see matched.md.
6. **Collision shapes are boxes in the phase-1 rows.** For our phase-1 row and the MesaTask reference row, Col_O, Col_S, DSS and SS are computed on the generated boxes, not on the drawn meshes. Boxes overstate collisions: real MesaTask tables score 7.9 % Col_O as boxes. The paper's "MesaTask" row is the MesaTask model's output; our "MesaTask-10K held-out tables" row is real data from its training set's distribution.
7. **Two-phase rows.** Phase 2 is Tim's transfer (`stackgen/bridge.py`) followed by a 5 s MuJoCo settle. The transfer puts a real model in place of every box: a MesaTask model of the object's own class where one exists (328 models, imported by `stackgen/scans.py`; `transfer_kernel/`), scaled by 0.5 to 2 without stretching. It keeps the generated x, y and rotation, lowers the model onto the real surface of its support, moves it up to 1.5 cm clear of a neighbour, and re-places what falls in a first settle. Collision shapes are the convex pieces of those models, so this row is not on boxes like the phase-1 row. Col_O, Col_S, DSS and SS are measured on the settled scene (DSS by simulating it for 5 more seconds; SS with the generated box sizes). Objects that leave the table during the settle stay in the scene and count against SS.
8. **Not run:** LPIPS, DINOv2, CLIP and Overall Ranking (they need an input image; this pipeline is not image-driven), the user study, and the row with Tim's learned Placer and scanned objects (its weights and object pool, `data/stackgen/`, are not on this machine).
9. **Drawing.** In the phase-1 rows our objects are MesaTask models picked by class and stretched into the generated box, so OQR partly measures that stretch. The two-phase row draws the models its physics used, not stretched. TabletopGen's objects are its own generated meshes.
10. **One scene per prompt**, seed = prompt number, no picking.
11. **Judge repeatability.** 12 scenes (48 scores) were judged a second time by a fresh judge: mean absolute difference 0.35 points, 31 of 48 scores identical, none more than 1 point apart (`judge/repeat_check.json`). Differences between rows smaller than about 0.3 should not be read as real.
12. **Training data.** TabletopGen trains nothing; the paper's trained text-driven baseline is MesaTask, trained on MesaTask-10K. Our rows "masked to MesaTask" use the weights trained on all four datasets, with generation restricted to MesaTask: MesaTask table types and object sizes drawn from MesaTask objects only. The rows "retrained on MesaTask only" use the same notebook with one line changed, so that it trains on the 11,163 MesaTask training tables alone (Kaggle kernel `kevinseriousying/stack-model-mesatask-only`, weights in `kevin_experiments/stacking/runs/mesatask_only`).
