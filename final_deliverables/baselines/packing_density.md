# Packing density

| Method | Scenes | Table area m2 | Objects / scene | Objects / m2 | Table covered %, mean | median | fullest scene |
|---|---|---|---|---|---|---|---|
| Real MesaTask-10K tables (reference, not a method) | 30 | 0.96 | 9.0 | 10.9 | 35.7 | 37.7 | 103.0 |
| Ours, phase 1 | 30 | 0.97 | 18.5 | 20.5 | 33.1 | 31.9 | 52.0 |
| Ours, two-phase | 30 | 0.97 | 18.5 | 20.5 | 33.1 | 31.9 | 52.0 |
| TabletopGen, 18 released scenes | 18 | 0.76 | 7.2 | 13.6 | 21.7 | 20.6 | 47.4 |

- Density has no better or worse direction: it says how full the tables are. The real MesaTask tables are the reference.
- **Objects / m2** is the mean over scenes of each scene's objects divided by its table area, so small tables weigh in fully.
- **Table covered** is the summed footprint of the objects that rest on the table, divided by the table area, averaged over scenes. An object's footprint is the smallest rectangle around it seen from above: our generated box, or that rectangle fitted to a TabletopGen mesh. Rectangles overstate round objects, in every row alike.
- Objects resting on other objects do not add to the covered area. For TabletopGen, which objects are stacked comes from Tim's MuJoCo run of its scenes. In our two-phase row, objects that fell off the table do not count.
- Table area: ours is the outline the scene was generated on; TabletopGen's is the convex outline of its table mesh seen from above.
- The tables differ: ours come from the 30 prompts (sizes chosen by the front end), TabletopGen's are the 18 scenes its authors released. This compares how full the scenes are, not the same tables.
