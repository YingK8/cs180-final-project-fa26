# Object by object: learning what goes on a table next

`object_ar_fm.ipynb` fills a table one object at a time. A flow-matching transformer sees the table outline and the objects already placed, and generates the **next** object: its box centre, size and class (or STOP). Nothing like a semantic tree is written by hand. The model learns from TO-Scene (TO_Crowd + TO_Vanilla, instance labels) what comes next and where.

- **Token per object:** box centre + log size (table frame), and the class as 6 analog bits over 52 classes + STOP.
- **Training:** shuffle a scene's objects and cut at a random k. The first k are context, and object k+1 (or STOP) is the target.
- **Sampling:** one token at a time, from an empty table or any partial scene. Use `allow_stop=False` to keep adding objects.
- **Shapes:** a real training instance of the same class and similar size, scaled into the generated box.

The notebook trains on Kaggle (T4, kernel `kevinseriousying/table-object-ar`). For local inference, put `objar_ema.pt` and `objects_cache.pt` from the run's output in `results/`, then run from the repo root:

```bash
.venv/bin/python kevin_experiments/object_ar/generate_scenes.py                  # validation tables, from empty
.venv/bin/python kevin_experiments/object_ar/generate_scenes.py --rect 1.4 0.7   # your own table (metres)
.venv/bin/python kevin_experiments/object_ar/generate_scenes.py --continue       # half a real scene given, model adds the rest
.venv/bin/python kevin_experiments/object_ar/generate_scenes.py --more 8         # keep going past STOP
```
