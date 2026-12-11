# Final deliverables: visualisations

This branch holds only the finished pages and the pictures they show.

- `final_deliverables/index.html`: start here. Four scenes from start to finish (placement heatmap, phase 1, phase 2) and the phase-2 demo GIFs in `final_deliverables/demos/`.
- `final_deliverables/stacking/report.html`: the stacking model, the two-phase pipeline, and the comparison with TabletopGen.
- `final_deliverables/baselines/report.html`: every baseline scene side by side, the metric tables, the matched comparison on TabletopGen's 18 tables, packing density and the MuJoCo views. The tables are also in `results.md` and `matched.md`.
- `final_deliverables/stack_model_gifs/`: scenes being built object by object.
- `final_deliverables/demo_ui/`: the webcam demo ("fill this table" from one photo): its page `index.html` and its server `app.py`. A copy of `yoko_experiments/demo_ui` on the branch `demo-ui-yoko`; it does not run from this branch, because the model code it imports (`grant_experiments`, `tim_experiments`) is only there.

Open the pages from a checkout; they load their pictures by relative path.

Code, data, scores and work in progress are on the branch `two-phase-baselines`.
