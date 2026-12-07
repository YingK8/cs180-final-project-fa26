# Stack your stuff: the web app

Upload 3D scans of your own things, pick a shape, and watch the planner stack copies of them into it.
The page works on a laptop and on a phone.

## Run it

```bash
cd tim_experiments/stack_datagen
MUJOCO_GL=egl ../../.venv/bin/python -W ignore -m stackgen.app            # http://127.0.0.1:8180
MUJOCO_GL=egl ../../.venv/bin/python -W ignore -m stackgen.app --host 0.0.0.0 --port 8180 --workers 8
```

- `--host 0.0.0.0` makes the app reachable from every device on your network, for example a phone on the
  same Wi-Fi. At startup it prints the LAN addresses and a warning. There is no login: anyone who can
  reach the port can upload files and start builds. Only use it on a network you trust.
- `--workers N` sets the planner worker processes per build (default 16). Use fewer when the machine is busy.
- `--no-progress-file` ignores the planner's `progress.json` and uses only its log lines. This is for
  testing the fallback.
- Requirements: `starlette` and `uvicorn` (pinned in `requirements.txt`), plus what the planner already
  needs. Shape-from-text also loads SDXL-Turbo and CLIP, which uses about 9 GB of VRAM. Those models only
  load the first time someone presses Draw, and they are freed after 10 idle minutes.

## Scanning with a phone

1. Install Polycam or Scaniverse (both free on iOS and Android). Use object or photo mode, walk around the
   item, and capture it from all sides, including from low down.
2. Crop away the floor or table in the app, then export as **GLB**. GLB is one file with the texture
   inside, so it is the easiest format to upload. Do not use USDZ: it is not supported, so export GLB instead.
3. Upload the GLB on the page. Type the real longest side in cm if you know it. Phone scans are usually
   in metres already, but a typed size always wins.

The import (`stackgen.scans add`) converts GLB/glTF from y-up to z-up. It removes a scanned table or
sheet under the item when one clearly sticks out all around it, and it builds collision hulls, mass and
a textured visual mesh. The planner finds the stable ways to set the item down by itself. Check that the
thumbnail and the size look right. Use "set size" to fix the size.

## The page

**1. Your items**
- *Choose scan files*: pick one item's files. That is one GLB / glTF+bin / PLY / STL, an OBJ with its
  MTL and texture images, or a ZIP of any of those (folders inside the ZIP are fine). *Name* and
  *longest side (cm)* are optional. *Add item* uploads the files (with a progress bar) and then imports
  them (usually 2 to 30 s).
- Your items appear as tiles. Tap a tile to add it to the pool. *×* removes the item: this deletes its
  upload, mesh, index row and caches. It only works on items made in the app. *set size* rescales it.
  A size warning appears if the longest side is under 1 cm or over 3 m (usually a unit mistake).
- *Use sample items*: the pre-scanned sets (phone scans, Google Scanned Objects, YCB), with *select all*
  and *unselect all* buttons for the shown set.
- The sticky *Pool* bar lists the selected items (tap a chip to drop it). Each build uses the pool. Boxy
  items with flat faces stack best. Very round items (fruit, bottles on their side) are often skipped.

**2. Shape**
- *3D presets* come first. The stack has to match them from the front, the sides and above. Their tiles
  show them from above.
  - *Lying figure* (`lying_figure`) is the hiding-spot meme: a generic pictogram of a person lying on
    their back. It is the default shape.
  - *Stick bug (3D)* (`stick_bug_3d`) is a skeleton of capsules: body, six legs and antennae.
  - *Stick bug (3D model)* is the CC BY model "Low Poly Stick Bug" by merrittfx
    (https://sketchfab.com/3d-models/045381e0227e4059bdc3678224e9334b; credits for every model are in
    `data/stackgen/target_src/sources.json`). It uses the PLANNER.md settings: up y, yaw 90°, and every
    surface thickened by half a median pool item. The tile, the target preview and the result all show
    the credit line.
- *2D presets* are scored on the front outline only:
  - hiding spot (a wall with a door-shaped opening and a crawl space, shown in pink, that must stay empty)
  - tower
  - arch
  - cat (from the scan_cat_mix image)
  - stick bug
- *Your own silhouette*: upload an image with a dark shape on a light background. The bottom of the shape
  stands on the floor. The image is re-encoded and cleaned up the same way as `targets.from_image`.
- *Describe it*: type a prompt (for example "a giraffe"). This generates 8 candidate silhouettes with
  SDXL-Turbo. They are ranked by CLIP, and you tap the one you want. The first prompt takes about 30 s
  because the models load; later prompts take about 6 s.
- *Size*:
  - For a 2D shape, "automatic" scales it so that the pool's median item is about 1/5 of its width (and
    the shape is at most 5 median items tall). You can also set the width or the height in metres.
  - For a 3D shape, "automatic" is the planner's fit rule: the longest horizontal side is 7 median pool
    items. The planner gets this as `--fit-target 7`, so it scales the shape itself. You can also type the
    *longest side* in metres. The planner then gets the shape already scaled, as a saved target file.
  - The preview below shows the exact target the planner will get. For 3D shapes it shows three views:
    the front and the side on top, and from above underneath. Darker means more material along the view.

**3. Build**
- *Gravity*: two choices, default *on*.
  - *on: really stacked, checked in physics.* The planner builds from the floor up and checks every step with
    gravity. This is the build as it always was.
  - *off: arranged in the air, nothing has to stand.* The items keep the exact poses the planner gives them. They
    may float, overhang and bridge, so legs, antennae and overhangs can be made. They may not overlap and may not
    go below the floor. The planner gets `--gravity off --strategy arrange`.
  - The page remembers the choice. A line under it says what "checked" means for it.
- *Time budget*: 15 to 180 s (default 60). This is the planner's search budget. Verification and
  rendering add roughly 10 to 30 s.
- *Start build* runs the planner as a subprocess. Only one build runs at a time: a second start gets a
  clear message. *Cancel* stops it within about a second.
- *Live view*: a progress bar, plus a line with the phase, elapsed time, objects and the match. The
  renders update about once per second.
  - 2D builds have an orthographic front view with the target outline in red (keep-out areas in
    magenta) and a 3/4 view.
  - 3D builds add a third render, straight down, with the target's outline from above. It comes first,
    because a low shape such as the lying figure reads best from above. The line shows "3D match",
    "match averaged over 9 directions" and "front view".
  - The line also says "gravity on: stacked" or "gravity off: arranged". With gravity off there is no tilt
    number, and the last phase reads "Checking" instead of "Verifying".
- *Result*: the object count, min tilt margin, height, mass, the verified badge and a *stacked* or *arranged*
  badge. One line says what "checked" means for that build:
  - stacked: rebuilt from the saved poses in MuJoCo and settled for 5 s with gravity; nothing may move.
  - arranged: no two items overlap by more than 2 mm, nothing goes below the floor, and nothing moves in 1 s of
    simulation without gravity. The badge reads *checked*, and there is no tilt margin.

  The result also shows which items were used, and every output file can be downloaded. A result has a link of its own: `/#build=<name>`.
  - 2D: outline match (IoU) and coverage. Images: the final 3/4 render, the front view, the build GIF
    and the silhouette check.
  - 3D: *3D match* (voxel IoU: shared volume ÷ combined volume), *match averaged over 9 directions*
    (outline IoU from 8 directions around the shape and 1 from above), *front view* and *from above*.
    Images: `final.png`, `top.png`, `turntable.gif` (all the way around), `front.png`, `views.png`
    (outlines from 4 directions and from above against the target) and `build.gif`.

**Gallery**: every `scan_*` build in `data/stackgen/builds`, from the app and from the command line,
newest first, with a *stacked* or *arranged* badge. Tap one to open its result.

## How it works

- `stackgen/app.py` is a Starlette app on uvicorn: one asyncio loop, with no blocking work in requests.
  Heavy work runs in child processes, never with a shell:
  - **imports**: `python -m stackgen.scans add ...`, one at a time, with a 7 min timeout and a 16 GB
    address-space limit. The import is killed (with its process group) on timeout.
  - **builds**: `python -m stackgen.planner ...`, in its own process group.
  - **a render worker** (MuJoCo/EGL, `sim.Scene`) for live frames and thumbnails, and **a prompt worker**
    (SDXL-Turbo + CLIP) started on first use. Both speak JSON lines and are restarted if they die.
- **The planner command line** is set near the top of `stackgen/app.py`, and only there, in the marked
  "demo settings" block:
  - `DEMO_SETTINGS` are the flags for every build.
  - `VOLUME_SETTINGS` replaces some of them for 3D shapes: items at their real size, as in the
    planner's 3D results.
  - `VOLUME_FIT` (7) sets the automatic 3D size, and `MESH_THICKEN_MEDIANS` (0.5) sets the thickening of
    3D models.
  - `GRAVITY_OFF_SETTINGS` (`gravity off`, `strategy arrange`) replaces the matching keys when the page asks for
    gravity off. With gravity on nothing changes. If the installed planner has no `--gravity` option, a
    gravity-off build is refused instead of quietly running with gravity.
  - A flag that the installed planner does not list in `--help` is dropped, with a note in the log.
- **3D targets**: the app builds and scales the target itself (`targets.make_target`, `Target.scaled`)
  for the preview. It saves the result as `builds/<name>/app_target.{json,npz}`. That file draws the
  live outline until the planner writes its own `target.json`. It is also the planner's input when the
  size was typed.
- **Live view with `progress.json`**: the app reads `builds/<name>/progress.json` once per second. When
  the object list changes, it renders the poses with the textured meshes. The phase, metrics and object
  count come from that file. `elapsed_s`, `verified` and `message` are shown as given.
- **Live view without `progress.json`**: the app parses the planner's stdout lines for the progress line:
  - the phase;
  - `objs=`, `iou=`, `cov=`, `keep=` and `t=` from the search steps;
  - `iou_3d=` and `views=` from the verify lines;
  - the final summary line, which replaces the step values with the verified ones.

  The live images then show the target outline only, until the final images appear.
- **Cancel**: SIGTERM goes to the planner's process group. The planner stops its pool, writes
  `progress.json` with status `failed` and the message `cancelled`, and exits with 143, usually within
  a second. If the group is still running 8 s later, the app sends SIGKILL as a backstop. Leftover
  processes in the group are killed when the main process exits.
- Files: uploads go to `data/stackgen/uploads/<timestamp>_<random>/`, one new directory per item. The
  app's own state is in `data/stackgen/app/`, with sidecars for item names and sizes, live frames,
  prompt jobs, previews and thumbnails. Builds are `data/stackgen/builds/scan_app_<timestamp>/`, plus
  `app_build.json` (request and settings) and `app_log.txt` (the planner's output). App items are
  `scan_u_<slug>` in the normal scans index, so the CLI tools can use them too.

## Limits and security

- Uploads are untrusted:
  - The limit is 200 MB per file, and 600 MB and 64 files per item.
  - Extensions are allow-listed: `.glb .gltf .bin .obj .mtl .ply .stl .png .jpg .jpeg .webp .zip`.
  - File names are reduced to a safe basename. The server never uses a path sent by the client.
  - Every upload gets its own new directory.
- ZIP extraction checks every entry first. It rejects absolute paths, drive letters, `..`, symlinks
  and very deep nesting. It skips other file types and `__MACOSX` entries. It allows at most 600 entries
  and 1 GB uncompressed, and it counts bytes while writing.
- Mesh import runs in a subprocess with a timeout and a memory limit. A broken mesh gives an error
  message, and the server keeps running.
- Silhouette images are limited to 25 MB and 40 Mpx, and they are re-encoded with PIL. Prompts are at
  most 200 characters, and the pool holds at most 40 items.
- There is no `shell=True` and no `eval`. The front end builds the page from text nodes only (no
  `innerHTML`). Downloads only serve files on a fixed allow-list (the build outputs) from directories directly
  under `data/stackgen/builds/`, whose names are checked against a pattern.
- The server binds to 127.0.0.1 by default. There is no authentication, so do not expose it to the internet.
- Housekeeping at startup deletes unfinished upload directories older than a day, and preview images
  older than a week.

## Tests

```bash
MUJOCO_GL=egl ../../.venv/bin/python -W ignore tests/test_app.py   # about 1.5 min; STACKGEN_APP_TEST_WORKERS=4 by default
```

The tests start the server on a free port and do the following:
- Upload a generated textured OBJ.
- Run a short tower build with a 3-item pool, poll it to the end, and check that the live frames and
  final images exist.
- Check the 3D presets and the model credit.
- Check that the automatic 3D size is passed as `--fit-target 7`.
- Run a 15 s build of a small lying figure (0.8 m, 4 items). They check the 3D metrics in the status,
  the result and `progress.json`, the live top-down frame, and that `top.png`, `turntable.gif` and
  `views.png` are served.
- Check the gravity choice: the page has both labelled options with *on* checked; gravity on leaves the command
  line as it was; gravity off adds `--gravity off --strategy arrange` and changes nothing else; a bad value is
  refused. Then a 15 s gravity-off build of a small 3D stick bug (0.8 m, 4 items): status, result, gallery,
  `progress.json` and `app_build.json` say gravity off, there is no tilt number and no `tilt.png`, and the
  build is checked with no overlap above 2 mm.
- Cancel a build.
- Check the stdout-only fallback.
- Send bad uploads: a bad extension, USDZ, a ZIP with `../`, an absolute path, an oversize file and a
  malformed mesh. They also try to remove a pre-imported item.

The tests delete everything they create.
