# Two-phase tabletop pipeline and its baselines

One pipeline from the two pieces of this project, scored the way TabletopGen (arXiv 2512.01204v4) scores its
text-driven comparison.

- **Phase 1** (Kevin, `kevin_experiments/stacking/stack_model.ipynb`): the stacking model picks each object's class,
  real size and support (the table or an object already placed), then a flow places it.
- **Phase 2** (Tim, `tim_experiments/stack_datagen/stackgen`): `bridge.py` puts a real MesaTask model in place of every box, lowers it
  onto its support and repairs what falls; the scene then settles in MuJoCo for 5 s.

Open `report.html` for the pictures. Numbers: `results.md` (metrics, with every difference from the paper listed)
and `timing.md`.

| File | What it is |
|---|---|
| `prompts.json` | 30 text prompts and the table (type, size) the front end gave each |
| `run_baselines.py` | phase 1, phase 2 and the physics scores |
| `judge_prompt.md`, `judge_batches.py`, `judge/` | the LLM judge: rubric, anonymous batching, raw scores and reasons |
| `physics_and_density.py` | MuJoCo before/after views of phase 2 (`renders/mujoco/`), and packing density against TabletopGen (`packing_density.md`) |
| `make_report.py` | builds `results.json`, `results.md`, `timing.md`, `report.html` |
| `scenes/` | every scene as JSON (boxes, supports, flow steps or physics frames), ready to draw again |
| `scores/` | physics scores per prompt |
| `renders/` | per scene: a GIF, a captioned still, and front and perspective stills without caption |
| `transfer_kernel/` | phase 2 on Kaggle, where the MesaTask models are: `transfer_two_phase.py` (import the models, transfer, settle, draw) and `pool.json` (the models used) |
| `render_kernel/`, `tabletopgen_render_kernel/`, `mesatask_reference_kernel/` | the Kaggle kernels used |

## Run it again

```
MUJOCO_GL=glfw .venv/bin/python final_deliverables/baselines/run_baselines.py generate all_data
MUJOCO_GL=glfw .venv/bin/python final_deliverables/baselines/run_baselines.py settle all_data          # phase 2 on boxes
.venv/bin/python final_deliverables/baselines/transfer_kernel/transfer_two_phase.py pack <folder>      # phase 2 with real models:
kaggle kernels push -p <folder>                                                                        # copy its scenes/, scores.json (two_phase) and pictures back
MUJOCO_GL=glfw .venv/bin/python final_deliverables/baselines/run_baselines.py render_file
```

Upload `render_kernel/scenes_to_render.json` as the Kaggle dataset `baseline-scenes`, then push
`kevin_experiments/stacking/render_3d/render_scenes.py` with `render_kernel/kernel-metadata.json`. Put the kernel's
output in `renders/`, judge with `judge_batches.py`, then run `make_report.py`.
