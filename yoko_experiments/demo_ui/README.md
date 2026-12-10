# Fill this table

Grant's `tablefill` (`grant_experiments/`) fills a real table, scanned by an iPhone with LiDAR, with objects that fit
around what is already on it. This demo runs the same pipeline from one ordinary camera photo, on a computer or a
phone. One prompt both fills the table and then changes it through Claude: "breakfast for two", then "add two
mugs", "remove 3", "make the bowls pink", "undo".

## Run

```bash
cd grant_experiments && uv sync && cd ..
uv run --project grant_experiments --with torchvision python yoko_experiments/demo_ui/app.py
# open http://localhost:8766
```

`--with torchvision` lets the app name what it finds; the first start downloads about 170 MB of weights.

It is made to run on the computer and be shown on a projector: cards with black rounded edges float on a white
page (full screen: ⌃⌘F in Chrome on a Mac). The camera can be the computer's webcam, or an iPhone as a Continuity
Camera. On the computer itself, http://localhost needs no certificate.

**3D models in the live view.** Each object's model is served at `/mesh/<uid>.glb` from Kevin's library and fitted to
its box as Grant's renderer fits it. A box stands in until it has loaded.

The page is the camera:

1. **Connect camera:** the green pill, bottom right. It opens the first camera; with more than one, the pill widens
   into a list of them. The round button left of it uploads a saved photo instead.
2. **One button, on the bottom-right corner**, centred on the screen's rounded corner, does the rest:
   - solid white: take the photo;
   - ↺: retake;
   - red with a square, while it fills: stop, keeping what is placed so far;
   - green ✓ when done: take a new photo.
3. **The table and what is on it** are marked automatically from edges and colour, in about 2 s:
   - Green dots and outline: the table top. Drag a dot to fix it. If none were found, tap the four corners in any
     order. The two lowest on the screen are taken as the front edge, nearest the camera.
   - Red, hatched, dashed shapes: the convex hull of each thing already on the table. Drag one to move it (its
     outline is traced again), drag on an empty spot to add one, tap one and its red × (or Delete) to remove it.
4. **The prompt**, centred along the bottom. The first prompt is the theme and fills the table; empty fills it with
   no theme. Every prompt after that goes to Claude, which changes the table.
5. While it fills, each object's heatmap is shown on the photo, and the panel lists the odds for every item (see
   below). At the end the result is shown; "result" in the panel brings it back after looking at a step.

While it fills, the screen splits into two cards.

- **Left: the table, in 3D.** A pill in the top right says "Next object: bowl". On the table: what already stands
  there (red, hatched, dashed edge), the object's heatmap (blue through green and yellow to orange at the peak, see-through where no run lands), and its
  bounding box riding the one run that succeeded (the try the fill kept) from noise to its place, leaving a faint
  box every 5 steps; the other runs are not shown (the heatmap sums them up). The turn is unwrapped along the run
  (it is only known up to a half turn). Every object is placed by the model alone (`use_rule=False` in
  `explain.traced_fill`): all 32 runs are tries, the first that lands on free space is kept, and with none free the
  object is not placed and another item is drawn. Grant's fill would instead move it to the nearest free spot by a
  rule, which looked like a teleport. Only boxes
  are placed while it fills. The fill does not stop by itself: it goes on until 40 objects or until nothing more
  fits; the red button stops it, and the replay, keeping what is placed.
- **OK (the green ✓).** The boxes become their 3D models one by one: each the model its size was drawn from (as in
  Grant's fill), so it fits its box. With the "Tim's" switch on (top right, shown with the ✓), Tim's
  `bridge.choose_real` picks them instead, for the whole table at once: nearest in size after one scale, a bonus for
  the box's own class, a flat top under anything stacked, a penalty for reuse. That needs MuJoCo: start the app with
  `--with mujoco` added. Each model is first lowered into its place (an animation); only when all rest there does
  gravity come on (MuJoCo). With `--with coacd` too, a model collides as convex pieces that keep its hollows (a bowl
  stays a bowl; worked out once per model, about 20 s for a bowl, then kept in `.collision_pieces/`); without it, as
  its one convex hull.
- **Right: the model's card, in step with the animation.** It moves to the next object only when the left
  card's animation for it is done; the model runs ahead in the background. Pills: the item, its size, its
  chance. The odds show the model alone for a second, then each bar rescales by the prompt and the rows re-sort,
  under a red "conditioned on: …" pill. Then what it rests on, and the transformer's output for each object
  placed: class, position, size, turn.

## The table's size and shape

After the photo is marked, each edge has a label. Tap one to type that edge's length. Two lengths, the front (or
back) and a side, give the whole rectangle; two opposite ones are averaged; a side alone sets the scale and the
photo's own proportions give the front. With none, a 120 cm front edge is assumed.

A round top is found by the detector (`edge_table.round_rim`: the top's region fills its ellipse, by IoU of at least
`ROUND_FIT`, better than any four-sided shape). Its four marks then sit on the rim, as the ends of two diameters at
right angles; the label in the middle takes the diameter, and the switch under it turns a table round or back. The
four rim points are the corners of a square inside the circle, so the camera is solved exactly as for a rectangle
(`webcam_scan.scan_from_photo(round_table=True)`). The detector takes its ellipse's axes as those diameters, which is
exact from far away and a little off in a close, slanted photo: drag the marks onto the rim if the circle is off.

## The board and the live view (switched off)

The page no longer looks for the board: it was too unstable. The table's scale is estimated from the photo with a
120 cm front edge (`DEFAULT_WIDTH_CM`), and the 3D view is drawn on the photo. To bring the board back, call
`findBoard` again where the photo loads (`photo.onload` in `index.html`). As it was:

Open `<the app's address>/tag`: a board of 4 x 3 ArUco markers (ids 0 to 11, a quarter of a marker's side apart).
Print it at 100% scale, or show it on a tablet lying flat, and lay it on the table, in view. Measure one black
square; if it is not 3.6 cm, start the app with `--tag-cm` and what you measured. Any of the markers will do: the
ones hidden behind things are simply left out.

- **Scale.** The page finds the markers in the photo (js-aruco2, dictionary ARUCO_MIP_36h12) and `tag.py` measures
  the table's width and depth on the board's plane. Without a board, a 120 cm front edge is assumed (`DEFAULT_WIDTH_CM`).
- **Live view** (camera only, not an uploaded photo). After the photo the camera stays on. When the fill starts, the
  stage shows the camera with the objects drawn on the table by three.js, and you can walk around the table: each
  frame the page finds the markers again and works out the camera's pose from all their corners (a least-squares
  planar homography, with the lens worked out from the photo), smoothed over frames (`SMOOTH`). The board has to stay
  in view; the objects hide after about half a second without it.
- **The flow, replayed.** Each object arrives with its 50 flow steps (every second one kept, `FLOW_EVERY` in
  `explain.py`) for all 32 runs. The page replays the one that succeeded over 2 s, and it ends exactly where the box
  is placed.

A web page on an iPhone or iPad cannot use ARKit or the LiDAR, so tracking comes from the tag alone. The page loads
js-aruco2 and three.js from cdn.jsdelivr.net, so the device needs the internet as well as the app's Wi-Fi.

## On a phone

A phone browser opens the live camera only over HTTPS. Make a certificate once and serve on the Wi-Fi:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj /CN=tablefill \
  -keyout yoko_experiments/demo_ui/key.pem -out yoko_experiments/demo_ui/cert.pem
uv run --project grant_experiments --with torchvision python yoko_experiments/demo_ui/app.py \
  --host 0.0.0.0 --cert yoko_experiments/demo_ui/cert.pem --key yoko_experiments/demo_ui/key.pem
```

The app prints the address to open on the phone (same Wi-Fi). Accept the certificate warning once. Then Share → Add
to Home Screen installs it as an app: full screen, its own icon. Without `--cert`, the page still works over plain
HTTP, but Connect camera opens the phone's own camera app for one photo instead of a live view. `--host 0.0.0.0`
lets anyone on that Wi-Fi use the app; leave it out on a shared network.

**3D models.** Put Kevin's MesaTask library (`meshes.zip` and `library.json`) in `grant_experiments/assets/meshes/`,
as for Grant's tool. Without it, every object is a box coloured by its type. The boxes are still lit, shadowed and
recolourable. `--boxes` forces boxes.

**Claude.** Chat and new themes reach Claude the same way Grant's `theme.py` does:
- With `ANTHROPIC_API_KEY` set, through the API. Claude also sees the numbered photo. After `ant auth login`, run
  the app with `--brain api` instead.
- Otherwise, through the signed-in Claude Code (`claude -p`, no tools, in an empty folder). It is billed to that
  plan, and Claude reads the object list as text without the photo.

A theme that is not saved yet is looked up once and added to `grant_experiments/themes.json`, as Grant's tool does.

## How the photo is marked

`edge_table.py` uses classical image processing, with no learned model, in about 1–2 s:

1. **Edges (Canny).** Gaussian blur as two 1-D convolutions, Sobel gradients, non-maximum suppression, and
   hysteresis. The thresholds are shares of the photo's own gradient strength, so they adapt to its contrast.
2. **Candidate table regions.** Three kinds are tried:
   - **Colour clusters.** k-means on Lab colour gives clusters. The ones that are big, convex, low in the middle of
     the photo and away from its top edge are flood-filled into pixels of about the same colour, never across an
     edge. If the fill escapes to the photo's border, it is undone.
   - **Areas enclosed by edges ("cells").** Cells that a region mostly covers are added to it, so shadows and uneven
     light do not split the table. Cells are also candidates on their own: a table top outlined all round by its
     own edges is one cell, even when the wall behind it has the same colour.
   - **Mask R-CNN's table mask**, when asked for (`detect(use_net=True)`).
3. **Quad.** Each region becomes four corners:
   1. Legs are removed and the pieces combined into one convex shape, which is cut down to the four corners that
      keep the most area.
   2. Each side is snapped to the strongest straight edge near it, with a local Hough transform. Only edge pixels
      whose gradient points across the side vote, over up to 4 passes of at most 8° each.
   3. On the front side the inner of two parallel edges is kept: the top surface, not the bottom of the table's
      thickness.
   4. A final search tries the strong lines in a wide band around each side. It keeps the combination whose outline
      best lies on edges and best overlaps the table's colour.

   The corners are where the lines meet, so a corner cut off by the frame lands outside the photo, where it really
   is. Among the regions, the outline that is most on edges and biggest wins. On the photo's border nothing counts as
   an edge.
4. **Things on the table.** Inside the table top, a thing is any connected piece, after opening and closing, whose
   colour differs from the table's or that edges enclose. A colour that is only darker is a shadow and does not
   count.
5. **Each thing's outline** (`edge_table.silhouette`). Inside its box, the steps of 4 run again at higher
   resolution:
   - Pixels unlike the table's median colour, plus areas that Canny edges enclose. Above the table's back edge,
     only enclosed areas count, so the wall behind is left out.
   - A solid piece becomes its convex hull, which fills faint parts such as a silver keyboard on a white table.
   - If almost nothing is found, the whole box is used.
   - This takes 0.05–0.1 s a thing. The server traces it again whenever a box is moved or resized.

When torchvision is installed, Mask R-CNN (`detect_table.py`) names the boxes afterwards, such as "laptop" or
"book". The page asks for names after showing the marks, and a box keeps its name only if you haven't moved it.

**Measured on five made-up photos with known corners** (`edge_table` alone):
- The photos vary in table and floor colour, viewpoint and cut-off corners, with real 3D models on the tables plus
  noise, blur and uneven light.
- Median corner error: 1 px at 960 px wide. The worst case is 15 px, where it took the bottom edge of a dark table's
  thickness.
- Every object was found in all five.
- Mask R-CNN on its own missed the table in two photos and was 190–350 px off in the other three.

## How a webcam stands in for LiDAR

Grant's pipeline wants a depth image. `webcam_scan.py` makes one:

1. **The camera.** The four corners and the width (from the tag, or assumed) give the camera's focal length and position
   (`yoko_experiments/post_edits/table_camera.py`, a planar homography). A photo taken straight down cannot give
   the focal length, so a 65° field of view is assumed for those.
2. **Depth inside the clicked rectangle** is the table top, as a plane. Elsewhere it is a floor 75 cm lower.
3. **Each marked thing** becomes something already on the table:
   - Its height is read from the top of its outline.
   - Its depth is a wall shaped like its outline (not its box), at its front. New objects behind it are hidden only
     where the thing really is, as with real depth.
   - Its footprint is its outline projected onto the table plane, cut off at 1.5 times its width behind its front.
     Without an outline, it is a square from the box's bottom edge.
4. **The free-space map** is the clicked rectangle without those footprints. Grant's plane finder is not needed.

`scene_edits.py` handles the chat's changes without editing Grant's code:
- **Recolour.** A recoloured object's model uid gets the colour added, and a library wrapper makes the tinted copy.
- **Remove.** Anything stacked on a removed object goes too.
- **Add.** A second fill runs in the space that is left.

`chat.py` turns a message into those actions as structured JSON.

## Watching the model decide

During a fill, the panel next to the photo (below it on a phone) shows each object as soon as it is decided; tap
one to see it again. For each object it lists the items the model could pick:

- **Grey bar:** the model's own odds, without the prompt.
- **Green bar** (orange for the one drawn): the odds it was drawn from, after the prompt.
- **×N / ÷N:** what the prompt did to that item. The prompt gives each type a score from 0 to 1 (Claude, or a saved
  list), and the fill multiplies the type's odds by score², and by e^-0.7 for each copy already placed. The odds
  are then scaled back to add up to 100%, and types that no longer fit anywhere are left out.

The list holds the top picks after the prompt, plus the model's own top 3, so items the prompt pushed down show too.
Steps asked for by name, and the stop, say so instead. `explain.py` runs Grant's fill loop with the same model calls
in the same order and writes each decision down; a test checks that it places exactly what Grant's fill places for
the same seed.

The heatmap is where 32 runs of the flow model land the object's centre, blurred into a smooth map. Its 16 runs
beyond the fill's own 16 tries use random numbers of their own, so they do not change the table; they add about
0.1 s per object. The page polls `GET /api/job` for the steps of a fill started with `POST /api/scene` and
`stream: true`.

## Test

```bash
uv run --project grant_experiments python yoko_experiments/demo_ui/test_demo_ui.py
```

The tests use made-up table masks for the corner finder, and Grant's made-up cluttered table and a stand-in for Claude. They need no webcam, network or model
library. They check:
- the camera matches the true one;
- the four things on the table are found at close to their real heights;
- their outlines are smaller than their boxes, still cover where they stand, and leave the rest of the box showing
  the table;
- the edits work, including that added objects do not overlap the existing ones;
- the traced fill places what Grant's fill places, and records every step;
- the web page works end to end over HTTP, including a fill watched step by step.

## Limits

- Live view: real things do not hide the objects, and they jitter a little, more the further they are from the board.
  A recoloured object is tinted, not repainted as in the photo.
- Rectangular table tops only. Corners may be cut off by the frame, but not by much: at most 60% of the photo's width or height outside it.
- Things are found only inside the table outline. A tall thing at the back edge gets a box up to that edge; drag its
  top up. Things in the table's own colour with no clear outline can be missed. Clutter and strong patterns on the
  table can give extra boxes.
- Footprints of things already on the table are estimates: the projected outline of a tall thing also covers some
  table behind it.
- Two touching things of a colour unlike the table can be traced as one outline in one box. Draw separate boxes.
- A table whose edges barely show against what is behind it can get a side wrong; drag that corner.
- Occlusion follows each outline, which can take in a little table where a thing has a concave shape, such as next
  to a laptop's open screen.
- "add" places new objects on the free table, not on top of objects already placed.
- The light and shadows are Grant's fixed light, not the room's.

## Recorded demos

The page has two tabs, **Live** and **Demos**. Demos plays every `.mp4`, `.mov` or `.webm` file in `recordings/` (make the folder next to `app.py`); the caption is the file name.
