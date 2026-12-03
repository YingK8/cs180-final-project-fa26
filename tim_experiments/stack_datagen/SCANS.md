# Scanned objects: import, appearance and rendering

`stackgen/scans.py` turns a mesh file (phone scan, YCB, Google Scanned Objects, Objaverse GLB) into a stackgen
asset `scan_<name>` that is used like any PartNet asset id. Since this change, it also keeps the
scan's appearance: textures, vertex colours or material colours. `sim.Scene` then draws that textured mesh
in renders instead of the convex collision pieces. Physics never sees it.

```
data/stackgen/scans/scan_<name>.npz          collision asset (Asset contract, SPEC.md); what physics uses
data/stackgen/scans/visual/scan_<name>.npz   visual mesh (this file's format below); render only
data/stackgen/scans/index.csv                one row per scan
data/stackgen/scans/sheet*.png               contact sheets (rendered appearance | collision pieces)
```

## Commands

Run all of these from `tim_experiments/stack_datagen`, prefixed with `MUJOCO_GL=egl ../../.venv/bin/python -W ignore`.

```
-m stackgen.scans add mug=~/scans/mug.glb shoe=~/scans/shoe.obj    # NAME=PATH or PATH; collision + appearance
-m stackgen.scans add can=nontextured.ply --visual textured.obj    # appearance from another file (same frame/units)
-m stackgen.scans add burger=burger.glb --base remove              # table/board/ground under it: auto | keep | remove
-m stackgen.scans visual mug=textured.obj [--up y] [--force]       # replace ONLY the appearance; collision untouched
-m stackgen.scans add --manifest data/stackgen/scan_src/manifest.json [--set phone gso ycb] [--workers 4] [--rebuild]
-m stackgen.scans list                                             # index + visual kind / faces / texture size per scan
-m stackgen.scans sheet [--match 'scan_ps_*'] [--out x.png] [--ncol 4] [--size 260] [--points]
```

Appearance options for `add` and `visual`:

- `--max-visual-faces`: default 40000.
- `--max-texture`: default 1024 px, the longest side of the stored texture.
- `--min-fragment`: default 0.02. It is the same debris filter the collision mesh uses.

Manifest:

- It is a JSON list (or `{"entries": [...]}`) of `{name, path, up, longest_m, set}`. `path` is relative to the manifest, `up` is `y`, `z` or `auto`, and `longest_m` is a number or null.
- An optional `base` (`auto`, `keep` or `remove`) overrides `--base` for that entry. None of the 75 current entries needs one.
- Each entry is imported as `scan_<name>`.
- An id that already exists gets its appearance only (its collision file is not rewritten) unless `--rebuild`.
- Failures are reported and skipped. A summary is printed at the end, and the exit status is 1 if anything failed.
- Builds run in up to `--workers` processes; only the parent writes files.

## Removing the base (`--base auto | keep | remove`, `scans.find_base`)

Phone scans usually include what the object stood on: a table, board, napkin, sheet of paper or patch of ground. The importer
can remove it before anything else is built.

**Fitting the plane.**
- This runs after the up conversion. All lengths below are fractions of the scan's longest side L.
- A plane within 25° of horizontal is fitted by RANSAC to the up-facing faces in the lowest 35% of the height:
  - 400 samples, seed 0.
  - Score: the projected area of faces within 0.006 L of the plane whose normal agrees.
- It is then refined by area-weighted PCA of its inliers.

**`auto` calls the plane a base only if all three tests pass.** The object's footprint is the convex hull, in the plane, of everything above 30% of the way from the cut to the top.

| test | requirement | why |
|---|---|---|
| rim | plane area outside the footprint (dilated by 0.02 L) ≥ 0.25 × the footprint's area | the plane sticks out from under the object |
| surround | in ≥ 75% of 24 directions around the object, the plane reaches ≥ 0.03 L beyond it | a base surrounds the object; a laptop's deck only extends in front of its screen |
| open | open mesh edges within 0.03 L of the plane and outside the footprint total ≥ 0.3 × the plane's perimeter | scanners crop the table, so a real base ends in open edges; a closed object's own flange or brim does not |

`remove` takes the best plane whatever the tests say, and fails if there is none. `keep` never cuts.

**What a removed base does.** The same plane `(n, d)` and cut height are applied to the collision mesh and to the visual mesh:
1. **Level:** rotate so that `n` points up. A scan taken at a slant stands upright; the pot's ground was tilted 15°.
2. **Cut:** remove every face whose centroid is at most `cut` above the plane. `cut` is the 95th percentile of the inliers' heights + 0.004 L.
3. **Keep the object:** drop the connected parts with less than 25% of the largest part's area (scraps of napkin or paper).
4. **Scale:** `--longest-m` / the manifest's `longest_m` now measures the object without its base.
5. **Treat it as open:** the object is now open where it stood, as the scanner saw it. It is handled like any open scan:
   - collision from hull pieces with walls of at least 3 mm, so extents can grow by up to 3 mm;
   - mass from the pieces;
   - no "nearly closed means solid" shortcut.

**Where it is recorded.** The plane is stored in `index.csv` (column `base`: `nx ny nz d cut` in the source units, after the up conversion) and in the visual npz (`base_plane`). Later appearance-only updates (`visual NAME=PATH`, manifest without `--rebuild`) apply the same cut. The collision `Asset` carries no extra field: its canonical frame is simply the levelled one.

**Checked on the 75 manifest scans.**
- `auto` finds exactly `ps_hamburger` (board + napkin), `ps_hat` (paper) and `ps_pot` (a patch of ground tilted 15°). Their measurements, as rim / surround / open:
  - hamburger: 10.3 / 1.00 / 1.28
  - hat: 1.67 / 1.00 / 1.18
  - pot: 0.43 / 0.92 / 0.57
- For the other 72, `auto` equals `keep` bit for bit, collision and visual.
- The closest non-bases each fail at least one test:
  - The GSO fedora's brim: rim 0.64, surround 0.96, but open 0.00.
  - The GSO laptop's deck: rim 2.28, surround 0.33, open 0.00.
  - No non-base has an open measure above 0.05.
- Plates, trays, keyboards, board games and the dish towel have no rim at all: their upper part covers the plane.

## How the visual mesh is made (`scans.build_visual`)

1. **Read the file again, without the collision weld**, so UV seams and per-corner colours survive.
   - With `--visual`, the other file is read instead.
   - Every mesh instance in the scene graph is placed with its node transform. Faces of mirrored instances are flipped.
   - Textures are found next to the file or in conventional places: `textures/`, `materials/textures/`, `../materials/textures/`, `../textures/`, `../materials/`, `..`. Lookup is case-insensitive. This handles GSO's `meshes/model.obj` + `materials/textures/texture.png`.
2. **Apply the collision asset's exact transform**: `canon = (R_base @ R_up @ p) * Asset.scale - Asset.src_center`, and cut the same base faces.
   - This covers the y-up conversion, the levelling and cut of a removed base, `--scale` / `--longest-m`, and both re-centrings (`c0 + cc` in `build_scan`).
   - The visual is therefore in the canonical frame of the collision pieces.
   - `check_alignment` compares the visual's bbox with the asset's surface samples.
     - With `--visual`, `visual` or a manifest appearance-only update, a mismatch over 2% of the size is an error ("does not line up"; `--force` on `visual` accepts it).
     - When the appearance comes from the geometry file itself, the mismatch is only measured.
     - If reading the appearance fails, a warning is printed and the scan is saved without a visual. Renders then show its collision pieces.
3. **Weld positions only**, at a tolerance of 1e-5 of the size; UVs stay per corner. Drop the same loose fragments the collision mesh drops.
   - A wholly inside-out mesh (negative signed volume) is flipped; `inverted` is recorded in the file.
4. **Decimate** meshes over `max_visual_faces` by vertex clustering.
   - Cells are split by the side their normals face, so thin walls stay two-sided.
   - Positions are shared, so no cracks open.
   - UVs are averaged per (position group, UV chart, UV cell), which keeps seams.
   - Colours are averaged per position group.
   - Example: 81920 → 5922 faces in about 1.5 s.
5. **Make one texture per mesh** (`_atlas`):
   - **One image:** it is used as is, downsized to `max_texture`.
   - **Several images** (multi-material GLBs): they are packed into a k×k grid with edge-padded gutters, and their UVs are clipped to [0,1].
   - **Vertex, face or material colours:** they are baked to one texel per face, in a band below the images. All three corners of the face sample the texel centre, so the face is flat-coloured and the lowest mip level is used.
   - **No appearance at all:** neutral grey `rgba`, no texture.

The YCB `textured.obj` files come with 16k-face meshes and 1024² textures. GSO and Objaverse inputs are capped by the limits above.

## Visual npz format (version 2)

| key | shape / type | meaning |
|---|---|---|
| `version` | int32 | 2 |
| `kind` | str | `texture`, `vertex`, `face`, `material`, `plain` or `mixed` |
| `verts` | (V,3) float32 | canonical asset frame, metres (same frame as `hull_verts`) |
| `faces` | (F,3) int32 | counter-clockwise seen from outside |
| `rgba` | (4,) float32 | material colour; multiplies the texture (1,1,1,1 when textured) |
| `uv` | (T,2) float32 | texture coordinates, OBJ convention (v = 0 at the image bottom) |
| `face_uv` | (F,3) int32 | per-corner index into `uv` |
| `texture_png` | (n,) uint8 | PNG bytes of the RGB texture (row 0 = image top) |
| `texture_size` | (2,) int32 | width, height |
| `up`, `scale`, `src_center` | str, float, (3,) | the transform used (equal to the asset's) |
| `source`, `n_faces_source`, `n_faces_welded`, `n_fragments_dropped`, `inverted` | | provenance |
| `base_plane` | (5,) float64 | only when a base was removed: `nx ny nz d cut` (source units, after the up conversion) |

`uv`, `face_uv`, `texture_png` and `texture_size` are absent for plain grey visuals.

The files are written atomically: a temp file in the same folder, then `os.replace`. `sim.read_visual` also reads the
version-1 files of the first `scans.py` (verts, faces, per-vertex `colors`) and bakes them on the fly.

Any asset id can have a visual: `sim.visual_path(id) = <asset root>/visual/<id>.npz`. Only scans write one, so
PartNet assets have none and render as before.

## Rendering (`stackgen/sim.py`)

**Two models.**
- `Scene.model` is the physics model. It is exactly what it was before: no visual geoms, no meshes, no textures.
- On the first render of a scene where some object has a visual, a **render-only model** is compiled lazily. It is the same bodies in the same order, plus:
  - one mesh geom per such object, with `contype=conaffinity=0` and no mass (`mjMESH_INERTIA_SHELL`, not used anyway), in geom group 2.
  - the collision pieces of those objects moved to group 3, which is hidden.
- Before every frame:
  - `qpos`, `time`, `body_pos/quat` and `geom_rgba` (through a geom map) are copied from the physics data.
  - `mj_kinematics` + `mj_camlight` run on the render model.
- The physics model is never stepped, changed or re-forwarded differently because of visuals.
- **Verified identical**, bit for bit, with renders in between and without, and against the HEAD `sim.py`:
  - model bytes
  - settle poses and step counts
  - tilt results
  - qpos/qvel trajectories

**Render modes** (`render(geoms=)`, `record(geoms=)`, `Scene(render_geoms=)`; the default comes from the environment variable `STACKGEN_RENDER_GEOMS`, else `visual`):
- `visual`: visual meshes where they exist, collision pieces for everything else.
- `collision`: the physics model itself, pixel-identical to the old renderer. Use it for debugging.
- `overlay`: visual meshes plus the same objects' collision pieces at alpha 0.35. Use it as an alignment check.

Scenes with no visual asset never build a render model.

**Sharing and scale.**
- With `SHARED_VIS_MESHES = True`, there is one mesh and one texture per asset id, whatever the number of copies.
- `Placement.scale_mult` is applied per instance:
  - `geom_pos/rbound/aabb` are scaled when the render model is built.
  - The drawn geom's matrix is scaled after `update_scene`.

**Double-sided.**
- Back-face culling is turned off for the render model only.
- Many scans are open (a hat on paper, a bowl without a bottom) or not consistently wound. glTF marks these `doubleSided`, and they would otherwise show holes.
- Collision mode keeps MuJoCo's defaults.

**Material.**
- Specular is 0.2 and shininess 0.3: scans have lighting baked into their textures.
- Colours are taken as sRGB, with no linear conversion. That includes glTF `COLOR_0`, whose values in these files are clearly sRGB-encoded.

**Cost at 1200×900, RTX 4090, EGL.** The worst case is 150 copies of the 15 heaviest scans (40k faces and a 1024² texture each, 6 scales):

| item | value |
|---|---|
| physics build | 0.18 s |
| first visual render (render-model compile + GL upload) | 1.2 s |
| each later frame | 15 ms |
| render model | 175 MB (BVH ~85 MB, texels 40 MB) |
| process RSS | +0.4 GB; peak 1.14 GB |
| GPU memory | 546 MiB |

- The render model is rebuilt per `Scene`, because `Scene.add` returns a new scene.
- `planner` renders only a handful of frames per build, so this cost is paid a few times per build.

## Limits

- **USD/USDZ**: there is no reader, so a clear error says to export OBJ/GLB/PLY instead.
- **Ignored material features**:
  - alpha, transparency and emissive (lamp glass draws opaque).
  - normal, roughness and metallic maps.
  - KTX2/Basis textures, which fall back to the material colour.
- **Atlas packing**: UVs are clipped when several images are packed, so tiling textures in multi-image files are not repeated. A single image keeps its UVs.
- **Vertex colours** become flat per face (the mean of the corners) and so lose their smooth gradients. At 40k faces this is hard to see.
- **Bases `auto` leaves alone**: a base that is a closed solid (a scanned board with a bottom) or does not extend around the object (the object stands at the base's edge) is kept. Use `--base remove` for those.
- **Bases `auto` likely cuts wrongly**: an open-bottomed phone scan of an object with a wide, flat, low flange or brim all around it, such as a fedora, a pot standing in its saucer, or a lamp with a thin round foot. The flange passes all three tests and would be cut. Use `--base keep` for those.
- **Objects that stand on a base are open where they stood**, so solid objects (the burger) get shell mass. The density (`--density`) is the knob for that.
- **Wrong `--visual` frame**: a `--visual` file in another frame is rejected instead of guessed. Re-export it in the geometry file's frame, or use `visual --force`.
