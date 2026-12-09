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
   - Type the width (the front edge). The depth is optional, because the photo gives it. A typed depth more than
     1.5 times off the photo's is taken as a slip: the photo's is used, and a note says so. A wrong depth squashes
     the table and makes every new object far too big.
   - Choose a theme and press Fill. Grant's fill loop (Kevin's model) places the objects, with a few desk rules
     added (see "Sizes and places" below). Grant's renderer draws them into the photo with shadows. This takes
     about 5 s.
   - A real laptop or keyboard (named by Mask R-CNN) is a ruler. If the typed width makes it come out far from its
     usual width, the table is rescaled to fit it, and a note says so. Tick "width is exact" to keep yours.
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

## Sizes and places

`placement.py` runs Grant's fill loop with three additions. Grant's files are not changed. Kevin's model does not
know where the person sits or what is already on the table, because the real things are hidden from it (shown to
it, they make it stop early).

1. **Real-world sizes.** A 3D model is used only if its size is real for its kind, for example a mug at most
   13 cm across and 12 cm tall, or a lamp at most 50 cm tall (`SIZE_LIMITS`). Sizes are in metres, scaled by the
   width you type, so a wrong width makes everything too big or too small. The laptop ruler above corrects that.
2. **How many of a kind.** At most one mouse, keyboard, lamp, laptop, monitor, phone, clock and so on, and two
   drinks (`MAX_COPIES`). The real things Mask R-CNN named count too: a real mouse means no new one.
3. **Where people put things.** The person sits at the front edge (corners 1 and 2). For kinds with a rule, the
   flow model's 16 proposals plus the free spots nearest the rule's targets are scored, and the best free one is
   kept:
   - a lamp in a back corner, the one away from the computer first;
   - a keyboard in front of the computer, or beside it at the front when there is no room, never behind it;
   - a mouse to the right of the keyboard, or of the computer;
   - a mug or glass within 45 cm of the front edge.

   Other kinds are placed as in Grant's fill. Each addition can be turned off: `placement.fill(..., sizes=False,
   copies=False, rules=False)` is Grant's fill.

On the photo of a real desk (20 fills each, theme "office"), compared with Grant's fill:
- Keyboards behind the laptop: from 13 of 16 to 1 of 14. The laptop sits near the front edge, so most keyboards go
  beside it at the front.
- Lamps within 35 cm of a back corner: from 0 of 10 to 7 of 14.
- The tallest mug: from 13 cm to 11 cm.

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
- sizes are capped, a second mouse is refused, a wrong table width is caught, and a lamp, keyboard and mouse go
  where people put them;
- the web page works end to end over HTTP.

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
- The rules only choose among free spots. On a full table a lamp can still end up away from the corners, and a
  keyboard far from the computer.
- The copy limits and rules know a real thing only when Mask R-CNN names it (torchvision installed); a box left as
  "thing" is only space that is taken.
- The light and shadows are Grant's fixed light, not the room's.
