# Fill my table

Point a phone at a real table, clutter and all, and type a theme ("kitchen", "office", "computer hardware"). The
system adds objects that fit in the space that is left, around what is already there.

![A made-up cluttered table: before, after the office theme, and from above](docs/office_demo.png)

*A made-up table (no phone): before, after "office", and from above. The new objects are real 3D models, with
shadows; the plain shapes were already there.*

## Setup

Everything runs from this folder. [uv](https://docs.astral.sh/uv/) keeps the environment in `.venv/` here.

```bash
uv sync
```

**3D models:** put Kevin's MesaTask model library in `assets/meshes/`: `meshes.zip` and `library.json` (about 180 MB,
made by `kevin_experiments/stack_up/render_3d/mesh_library/mesh_library.py` on Kaggle; ask Kevin). They are not in
git: they are large, and MesaTask's dataset is gated. Without them, the new objects are drawn as coloured boxes.
A few models that look wrong for their type (a wine bottle as "bottle", a broken jug as "pot") are listed in
`assets/hidden_models.json` and never used; add a model's uid there to hide it.

## Use

```bash
uv run tablefill demo --theme kitchen       # a made-up cluttered table, no phone needed
uv run tablefill live test                  # the live page with made-up frames, at http://localhost:8765
uv run tablefill live 192.168.1.20          # the live page with the Record3D app over Wi-Fi (the address it shows)
uv run tablefill fill captures/X.npz --theme office   # a frame saved from the live page
uv run tablefill fill path/to/recording --theme office   # a Stray Scanner recording (folder or .zip)
uv run tablefill themes                     # the saved themes
uv run pytest                               # tests (about 25 s)
```

Pictures go to `outputs/`: the camera picture with the new objects drawn in, and the table from above (turned so
the phone is at the bottom). `--boxes` draws coloured boxes instead of the 3D models; `--animate` also writes an
MP4 and a looping GIF of the new objects appearing one at a time.

**Phone:** an iPhone with LiDAR (iPhone 12 Pro or later), with either app:

- [Stray Scanner](https://github.com/strayrobots/scanner) (free, open source): record a few seconds of the table,
  copy the recording's folder (or a .zip of it) to this computer, and run `tablefill fill` on it. The frame that sees
  the most of the table while the phone is still is used; `--frame N` picks one, `--save-frame` keeps it in
  `captures/`. Full-quality depth.
- [Record3D](https://record3d.app) (paid for full use): the live page. It streams over Wi-Fi to this computer's
  browser, which compresses the depth. For USB streaming instead, `uv sync --extra usb` and `uv run tablefill live usb`.

**Themes:** six themes are saved in `themes.json` (written by hand). Any other theme ("art supplies", "kitchen but
no knives") is sent to Claude once, and the answer is saved to `themes.json`:

- with `ANTHROPIC_API_KEY` set, through the API;
- otherwise through [Claude Code](https://code.claude.com), if it is installed and signed in: the program runs
  `claude -p` in an empty folder, with no tools, and reads its answer (a few seconds; it counts against the plan
  Claude Code is signed in with). `TABLEFILL_NO_CLAUDE_CODE=1` turns this off.

With neither, only the saved themes work (a phrase that contains one, like "a table with office items", also works).

## How it works

1. **Find the table** (`scan.py`). The largest flat plane in the depth image, its outline, and the points that stick
   up above it: those are the objects already there.
2. **Map the free space** (`scan.py`). A 1 cm grid over the table. A cell is free only if the camera saw bare table
   there and nothing above it. Cells hidden behind an object were not seen, so they are not free.
3. **Fill, one object at a time** (`fill.py`), with Kevin's trained stacking model (`model.py`):
   - Cross out every object type that cannot fit anywhere any more, on the free table or on top of a new object.
   - The model decides whether the table is done. If not, it picks the next type from its own odds, tilted towards
     the theme (`theme.py`) and a little against types it has already placed.
   - Pick a size that fits: one of the type's 3D models, at its real size (only typical sizes: some MesaTask models
     are odd, like a 31 cm mug). Then what it rests on (the table or a new object).
   - The model's flow proposes spots; only free spots are kept. If none is free, the nearest free spot is used.
4. **Draw** (`render.py`) each new object as its MesaTask model, with OpenGL, into the camera picture: lit, with soft
   shadows on the table, and hidden wherever the phone measured something nearer (a real mug in front of it).

The geometry decides which objects are possible at each step, and the theme and the model choose among them. That
is the difference from systems that write the whole object list first and then try to make it fit.

## Files

| Path | What |
|---|---|
| `src/tablefill/scan.py` | Frames, the table finder, the free-space map |
| `src/tablefill/fill.py` | The fill loop and the fit checks |
| `src/tablefill/model.py` | Kevin's stacking model, ported from its training notebook |
| `src/tablefill/theme.py`, `themes.json` | Themes as scores per object type |
| `src/tablefill/render.py` | The 3D models drawn into the camera picture, with shadows (OpenGL, offscreen) |
| `src/tablefill/meshes.py` | Reads the 3D model library in `assets/meshes/` |
| `src/tablefill/draw.py` | The view from above, and the boxes when there are no 3D models |
| `src/tablefill/live.py`, `live.html` | The live page |
| `src/tablefill/stray.py` | Reads Stray Scanner recordings |
| `src/tablefill/synthetic.py` | Made-up frames of a cluttered table |
| `assets/` | The trained weights (`t_weighted_strong`), their scales, and the bank of real object sizes; `meshes/` (not in git) the 3D models |

## Known limits

- 17 of the 197 types have no 3D model (tv, teapot, glasses, ...), so they are never added when drawing models.
- Models face a random way: the model gives a direction but not which end is the front, so a laptop may face away.
- The light is fixed (from above, behind the table), not measured from the room, so shadows may not match real ones.
  Shadows fall only on bare table, not on the real objects.
- Where a real object hides a new one, the edge follows the phone's depth image (256 x 192), so it can be rough.
- Kevin's model rarely saw toys, so a toy theme gives few toys (mostly books and cups at their theme scores).
- Objects already on the table are only obstacles: the model is not told what they are. Telling it, as generic
  "object" boxes, makes it stop after 0 to 3 objects (`fill(..., tell_model=True)`).
- Only the side of an object facing the camera is seen. Space behind it counts as taken.
- Stray Scanner: one frame is used, not the whole recording. Pictures come out in the phone's sensor orientation
  (sideways if you held it upright). The reader follows the app's published format but has not met a real
  recording yet.
- No physics check yet. Stacked objects sit fully on their support, but stability is not simulated.

## Credits

The model and its weights are Kevin's (`kevin_experiments/stack_up`, run `t_weighted_strong`). The table finder,
the Record3D Wi-Fi protocol and depth decoding are from Kevin's scan demo (`07_table_plane` on the
`kevin-experiments` branch). The 3D models are from MesaTask-10K (InternRobotics), chosen and made upright by Kevin's
mesh library; picking a model by size follows his `render_3d.py`.
