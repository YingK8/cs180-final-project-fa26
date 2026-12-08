# Matched comparison: the same 18 tables

↑ higher is better, ↓ lower is better. Bold marks the better value.

| Method | Scenes | Objects / scene | Object quality and recognizability ↑ | Layout coherence and realism ↑ | Physical plausibility ↑ | Average judge score ↑ | Object pairs that collide % ↓ | Scenes with a collision % ↓ | Objects that stay put in 5 s of simulation % ↑ |
|---|---|---|---|---|---|---|---|---|---|
| Ours, phase 1, on the same 18 tables | 18 | 6.9 | 3.94 | 3.39 | 4.39 | 3.91 | 4.25 | 44.4 | 92.7 |
| TabletopGen, 18 released scenes | 18 | 7.2 | **6.00** | **4.94** | **6.11** | **5.69** | **0.00** | **0.0** | **94.6** |

- **Same tables.** Our model was given the outline of each of TabletopGen's 18 released tables and a table type chosen from the names of the objects in their scene (one Claude Opus 5.5 call). One scene per table, no picking.
- **Same pictures.** Both are drawn on the same beige slab with the same camera and light; TabletopGen's own table model is not shown.
- **Same judge, blind.** The 36 scenes were shuffled together and scored by Claude Opus 5.5 without method names. Per scene, the mean of the three scores is higher for ours in 0 of 18, equal in 0, higher for TabletopGen in 18.
- **No text score.** These scenes have no prompts. A caption written from TabletopGen's own objects would favour it by construction, so consistency with text is left out here.
- **What still differs.** The objects: TabletopGen generates a mesh per object; ours are MesaTask library models stretched into generated boxes, and our model chooses which objects to place. The released scenes are the authors' selection; ours are not selected.
- **Physics.** Ours is phase 1 only, measured on the generated boxes, which overstates collisions. TabletopGen's is measured on its meshes (Tim's MuJoCo run). The two-phase result for the 30 prompts is in the main table.
