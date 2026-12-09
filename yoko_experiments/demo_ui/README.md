# Fill my table, from a webcam

Grant's `tablefill` (`grant_experiments/`) fills a real table, scanned by an iPhone with LiDAR, with objects that fit
around what is already on it. This demo runs the same pipeline from an ordinary webcam photo. It adds a chat in
which Claude changes the result: "make it an office desk", "add two mugs", "remove 3", "make the bowls pink",
"undo".

## Run

```bash
cd grant_experiments && uv sync && cd ..
uv run --project grant_experiments --with torchvision python yoko_experiments/demo_ui/app.py
# open http://localhost:8766 and allow the webcam
```

`--with torchvision` lets the app name what it finds ("laptop", "book"). The first start downloads its weights,
about 170 MB. Without it, everything still works, including finding the table and the things on it, but the boxes
are labelled "thing".

1. **Photo and table.** Take a photo with the webcam, or upload one, from the front and a little above. The table
   top and the things on it are marked automatically from edges and colour, in about 2 s. Fix the marks if they are off:
   - Drag the green corners. Corner 1 to 2 is the front edge, whose width you type. Corners may sit in the grey
     border around the photo when the frame cuts the table off.
   - Each thing gets a pink outline traced from its own edges. That outline, not its box, is what hides new objects
     and keeps them off the table.
   - Drag an orange box to move it, or drag its corner squares to resize it. The outline is traced again inside
     the new box.
   - Drag on an empty spot to box something that was missed.
   - Remove a box with its red ×, the Delete key, or the list below the photo.
   - "Click the corners myself" starts the corners over.
2. **Fill it.**
   - Type the width (the front edge). The depth is optional, because the photo gives it.
   - Choose a theme and press Fill. Grant's fill loop (Kevin's model) places the objects, and Grant's renderer
     draws them into the photo with shadows. This takes about 5 s.
3. **Chat.** The page shows the photo, a numbered version, and the view from above.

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

1. **The camera.** The four clicked corners and the width give the camera's focal length and position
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

During a fill, "Inside the model" (next to the result) shows each step as soon as it is decided, and any step can
be picked again afterwards. `explain.py` runs Grant's fill loop with the same model calls in the same order, and
writes down each decision. A test checks that it places exactly what Grant's fill places for the same seed. Each
step shows:

- **What comes next.** The odds the type was drawn from: the model's scores plus the theme's (2 × log score),
  minus 0.7 per copy already placed, among the types that still fit. The model's own odds are shown under them,
  so you can see what the theme changed. Also shown: the stop chance and the random draw that decided it, and
  any types tried first that did not fit.
- **Its size.** Which 3D-model sizes fitted, and that one was drawn at random. The model does not choose sizes.
- **What it rests on.** The model's odds for the table and each placed object.
- **Where.** The heatmap shows where 128 runs of the flow model land the object's centre, on the photo ("Where it
  could go") and from above. The dots are the fill's 16 tries: green on free table, red blocked. The steps where
  none was free, so Grant's fallback rule picked the nearest free spot, are marked "rule". On a cluttered table
  that is often half of them, because the model never sees the real things on the table.

The heatmap's extra 112 runs use random numbers of their own, so they do not change the table. They add about
2 s per object; untick "show heatmaps" to skip them. "How the model works, honestly" on the page sums this up.
The page polls `GET /api/job` for the steps of a fill started with `POST /api/scene` and `stream: true`.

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
