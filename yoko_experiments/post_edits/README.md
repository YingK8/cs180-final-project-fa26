# Post edits: restyle a finished table by chatting with Claude

After the two-phase pipeline has made and settled a table, `style_chat.py` lets you change the colours of
its objects in plain words: "make the cups pink", "only the one on the left", "a bit darker", "undo".
Claude sees a numbered picture of the scene and its object list, and answers with colour edits; the scene
is drawn again after every turn. Only colours change, so the layout and physics stay as generated.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r yoko_experiments/post_edits/requirements.txt
.venv/bin/pip install --no-deps PyOpenGL==3.1.7
ant auth login   # or set ANTHROPIC_API_KEY

.venv/bin/python yoko_experiments/post_edits/style_chat.py \
    final_deliverables/baselines/scenes/all_data_two_phase/p16.json \
    --library <folder with meshes.zip and library.json> --open
```

- `--library`: the output of Kevin's `mesatask-mesh-library` Kaggle kernel. Without it every object is a
  grey box (still recolourable).
- `--say "make the cups pink" "undo"`: run requests without typing. `--open` shows each picture (macOS).
- Output, by default in `results/<scene name>/`: `turn_NN.png` per turn, `latest.png`, and on quit
  `<name>_styled.json` + `.png`. The JSON is in the `scenes_to_render.json` format, so
  `kevin_experiments/stacking/render_3d/render_scenes.py` draws the GIF in colour.

## How it works

- `render_scenes.py` gained an optional per-object `styles` field and `restyle()`: each object's texture,
  base colour or face colours are mixed toward the new colour while keeping their brightness, so shading,
  patterns and labels stay visible. Scenes without `styles` render as before.
- `style_chat.py` sends Claude (`claude-opus-5-5`, structured output) the picture, the object list and the
  request; the answer is a list of `set_colour` / `reset` / `undo` edits plus a reply. The whole
  conversation goes along, so "them" and "the other one" work. Server-side fallback is on, so a declined
  request is retried on a fallback model.

## Test

```bash
.venv/bin/python yoko_experiments/post_edits/test_style_chat.py
```

Uses a synthetic textured model and a stub in place of Claude: no network, no mesh library.

On macOS one process can make only one offscreen renderer (pyglet), so `style_chat.py` reuses one, and
`render_scenes.py` run here draws one scene per run.

# Webcam tabletop: photograph a real table, fill it, restyle it

`webcam_app.py` is a local web page that puts a generated arrangement on a photo of your own table.

1. Take a photo with the webcam (or upload one).
2. Click the table top's four corners in order: front left, front right, back right, back left.
3. Type the table's width (the first edge) in cm. Depth is optional, because the photo gives it.
4. Generate. The two-phase pipeline fills a table of that size (phase 1, about 9 s on CPU) and settles it
   in MuJoCo (phase 2, under 1 s). The result is drawn into your photo, and also as a numbered picture
   and a 3D view.
5. Chat with Claude to recolour objects ("make the plates blue"). Claude sees the photo with the numbered
   objects, so "the one nearest me" works.

```bash
ant auth login   # or set ANTHROPIC_API_KEY
.venv/bin/python yoko_experiments/post_edits/webcam_app.py --library <meshes.zip + library.json folder>
# then open http://127.0.0.1:8190 (the browser asks for webcam access)
```

- `table_camera.py` gets the camera from the four corners. The corners give a homography, and the right
  angles between the table edges give the focal length. The width sets the scale. A photo taken straight
  down cannot show the focal length, so the camera falls back to a 65° field of view.
- `scene_pipeline.py` is `final_deliverables/baselines/run_baselines.py`'s generate + settle for one
  table of any size (0.3–3 m a side).
- Each session's pictures and scene are saved under `results/webcam/`.
- Limits:
  - Rectangular tables only.
  - The table top must be visible enough to click all four corners.
  - Things already on the real table are ignored.
  - Without `--library`, objects are grey boxes.
- On macOS, OpenGL must run on the main thread. The web server therefore runs in a background thread and
  hands drawing jobs to the main thread.

```bash
.venv/bin/python yoko_experiments/post_edits/test_webcam_app.py   # synthetic photo, stub Claude, no network
```
