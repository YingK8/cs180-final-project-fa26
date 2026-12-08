## What each column is

- **CwT, OQR, LCR, PP, Avg**: LLM judge scores on a 1-7 scale (Consistency with Text, Object Quality and Recognizability, Layout Coherence and Realism, Physical Plausibility, and their mean). These are the four criteria of TabletopGen's text-driven comparison (Table 2).
- **Col_O**: share of object pairs that collide. **Col_S**: share of scenes with at least one colliding pair. A pair collides when its shapes overlap by more than 5 mm.
- **DSS**: share of objects that move less than 3 cm and turn less than 30 degrees in 5 s of simulation.
- **SS**: share of objects whose centre, seen from above, lies inside what they rest on (the table outline, or the box of the supporting object).

## How this differs from the paper

The paper leaves several things unstated. Each choice made here is listed so the numbers are not read as a like-for-like copy.

1. **Prompts.** The paper's 30 text prompts are not published. `prompts.json` holds 30 prompts written for this test, in the paper's category mix (12 office/living room, 8 dining/kitchen, 5 workbench/utility, 5 crafting/hobby).
2. **Our model does not read text.** It takes a table outline and one of 7 table types. A front end (one Claude Opus 5.5 call, saved in `prompts.json`) turns each prompt into a table type and a rectangle size. The objects are then sampled by the model, so they are typical for that kind of table and are not the objects the prompt names. CwT measures exactly this gap.
3. **Judge.** The paper uses GPT-4o and does not publish its scoring prompt, the views shown or the number of repeats. Here the judge is Claude Opus 5.5, run as subagents of a Claude Code session, with the rubric in `judge_prompt.md`. It sees a front view and a perspective view of each final scene (the MesaTask paper's protocol) and the prompt, and never the method name. Scenes were judged in mixed batches of several methods. Raw scores and reasons are in `judge/`.
4. **Published rows are not comparable in absolute terms.** They come from another judge (GPT-4o), other prompts, another simulator (Isaac Sim) and mesh-level collision. They are copied from the paper for reference.
5. **TabletopGen could not be run.** It needs paid Seedream, Hunyuan3D and OpenRouter access and Isaac Sim. Its row "18 released gallery scenes" uses the GLB scenes its authors released: the physics numbers are Tim's (`tim_experiments/stack_datagen/results/benchmark`, their own meshes in MuJoCo), the judge scores are from the same judge on renders with the same camera. These scenes have no text prompt, so CwT is n/a and Avg is the mean of the other three. They are its authors' own showcase, not a random sample, they were judged in batches of their own, and their table model with legs sets them apart from the other rows on sight.
6. **Collision shapes are boxes.** For our rows and the MesaTask reference row, Col_O, Col_S, DSS and SS are computed on the generated boxes, not on the drawn meshes. Boxes overstate collisions: real MesaTask tables score 7.9 % Col_O as boxes. The paper's "MesaTask" row is the MesaTask model's output; our "MesaTask-10K held-out tables" row is real data from its training set's distribution.
7. **Two-phase rows.** Phase 2 is the 5 s MuJoCo settle. Col_O, Col_S, DSS and SS of a two-phase row are measured on the settled scene (DSS by simulating it for 5 more seconds). Objects pushed off the table during the settle stay in the scene and count against SS.
8. **Not run:** LPIPS, DINOv2, CLIP and Overall Ranking (they need an input image; this pipeline is not image-driven), the user study, and the row with Tim's learned Placer and scanned objects (its weights and object pool, `data/stackgen/`, are not on this machine).
9. **Drawing.** Our objects are MesaTask models picked by class and stretched into the generated box, so OQR partly measures that stretch. TabletopGen's objects are its own generated meshes.
10. **One scene per prompt**, seed = prompt number, no picking.
11. **Judge repeatability.** 12 scenes (48 scores) were judged a second time by a fresh judge: mean absolute difference 0.35 points, 31 of 48 scores identical, none more than 1 point apart (`judge/repeat_check.json`). Differences between rows smaller than about 0.3 should not be read as real.
