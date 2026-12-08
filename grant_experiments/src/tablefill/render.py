"""The new objects as real 3D models, drawn into the camera picture.

Each new object is drawn as its MesaTask model (meshes.py) with OpenGL, offscreen, in four passes:
  1. shadow map: how far the light sees, from a light above the table and a little behind it;
  2. from straight below: how low each object comes down, giving the soft dark patch where it meets the table;
  3. the objects from the phone's camera: textured, lit, shadowed by each other, with their distance;
  4. the table top (its outline) from the phone's camera: how much shadow falls on each spot.
Then, in the picture: a new object shows wherever it is nearer than what the phone measured there (so a real mug in
front of it hides it), and the shadows darken the picture only where the phone saw bare table.
Everything is drawn at twice the picture's size and shrunk, for smooth edges.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import scan as scanning

SUPERSAMPLE = 2
MAX_SIDE = 4096              # pixels; the largest drawing the supersampling may make
SHADOW_SIZE = 2048           # pixels of the shadow map
BELOW_CELL = 0.004           # m per pixel of the view from straight below
LIGHT_TILT = np.radians(28)  # the light's angle from straight up
LIGHT_TURN = np.radians(35)  # and how far round from straight behind the table (seen from the phone)
AMBIENT, DIRECT, SHINE = 0.55, 0.6, 0.06
SHADOW_DARKNESS = 0.35       # how much a full shadow darkens the table
CONTACT_DARKNESS = 0.45      # and the patch where an object meets it
CONTACT_HEIGHT = 0.01        # m; geometry this low over the table darkens it (by e^-height/this)
CONTACT_BLUR = 0.008         # m
OCCLUSION_MARGIN = 0.015     # m; a new object hides behind something measured this much nearer than it
TABLE_BAND = 0.02            # m; picture points this close to the table's plane are bare table (they take shadows)

OBJECT_VERTEX = """
#version 330
uniform mat4 model; uniform mat3 normal_matrix; uniform mat4 to_clip; uniform mat4 to_light; uniform mat4 to_camera;
in vec3 in_position; in vec3 in_normal; in vec2 in_uv; in vec4 in_colour;
out vec3 v_normal; out vec2 v_uv; out vec4 v_colour; out vec3 v_light; out float v_depth; out vec3 v_table;
void main() {
    vec4 p = model * vec4(in_position, 1.0);
    v_table = p.xyz;
    v_normal = normal_matrix * in_normal;
    v_uv = in_uv;
    v_colour = in_colour;
    v_light = (to_light * p).xyz * 0.5 + 0.5;
    v_depth = (to_camera * p).z;
    gl_Position = to_clip * p;
}
"""
SHADOW_FUNCTION = """
uniform sampler2DShadow shadow_map; uniform float shadow_step; uniform float shadow_bias;
float lit(vec3 at) {
    float sum = 0.0;
    for (int i = -2; i <= 2; i++)
        for (int j = -2; j <= 2; j++)
            sum += texture(shadow_map, vec3(at.xy + vec2(i, j) * shadow_step, at.z - shadow_bias));
    return sum / 25.0;
}
"""
OBJECT_FRAGMENT = """
#version 330
uniform sampler2D albedo; uniform bool textured; uniform vec3 light_dir; uniform vec3 eye;
uniform float ambient; uniform float direct; uniform float shine;
""" + SHADOW_FUNCTION + """
in vec3 v_normal; in vec2 v_uv; in vec4 v_colour; in vec3 v_light; in float v_depth; in vec3 v_table;
layout(location = 0) out vec4 out_colour;
layout(location = 1) out vec4 out_depth;
void main() {
    vec4 base = v_colour;
    if (textured) base *= texture(albedo, v_uv);
    if (base.a < 0.5) discard;
    vec3 n = normalize(v_normal);
    vec3 to_eye = normalize(eye - v_table);
    if (dot(n, to_eye) < 0.0) n = -n;                       // both sides of thin surfaces
    float shadow = lit(v_light);
    float sky = mix(0.6, 1.0, 0.5 + 0.5 * n.z);             // more light from above than from below
    float diffuse = max(dot(n, light_dir), 0.0);
    float glint = pow(max(dot(reflect(-light_dir, n), to_eye), 0.0), 24.0);
    vec3 linear = pow(base.rgb, vec3(2.2)) * (ambient * sky + direct * diffuse * shadow) + shine * glint * shadow;
    out_colour = vec4(pow(linear, vec3(1.0 / 2.2)), 1.0);
    out_depth = vec4(v_depth, 0.0, 0.0, 1.0);
}
"""
DEPTH_VERTEX = """
#version 330
uniform mat4 model; uniform mat4 to_light;
in vec3 in_position;
void main() { gl_Position = to_light * model * vec4(in_position, 1.0); }
"""
DEPTH_FRAGMENT = """
#version 330
void main() {}
"""
TABLE_VERTEX = """
#version 330
uniform mat4 to_clip; uniform mat4 to_light; uniform vec4 below_box;
in vec2 in_xy;
out vec3 v_light; out vec2 v_below;
void main() {
    vec4 p = vec4(in_xy, 0.0, 1.0);
    v_light = (to_light * p).xyz * 0.5 + 0.5;
    v_below = (in_xy - below_box.xy) / below_box.zw;
    gl_Position = to_clip * p;
}
"""
TABLE_FRAGMENT = """
#version 330
uniform sampler2D contact; uniform float shadow_darkness; uniform float contact_darkness;
""" + SHADOW_FUNCTION + """
in vec3 v_light; in vec2 v_below;
out vec4 out_darkness;
void main() {
    float shade = (1.0 - shadow_darkness * (1.0 - lit(v_light))) * (1.0 - contact_darkness * texture(contact, v_below).r);
    out_darkness = vec4(1.0 - shade, 0.0, 0.0, 1.0);
}
"""


class Unavailable(Exception):
    pass


_gl = None
_gl_thread = ThreadPoolExecutor(max_workers=1)   # OpenGL work stays on the one thread that made the context


class GL:
    """One offscreen OpenGL context with its programs, and the models already sent to it."""

    def __init__(self):
        import moderngl
        try:
            self.ctx = moderngl.create_standalone_context(require=330)
        except Exception:
            try:
                self.ctx = moderngl.create_standalone_context(require=330, backend='egl')   # Linux with no screen
            except Exception as problem:
                raise Unavailable(f'no OpenGL: {problem}') from problem
        self.objects = self.ctx.program(vertex_shader=OBJECT_VERTEX, fragment_shader=OBJECT_FRAGMENT)
        self.depth = self.ctx.program(vertex_shader=DEPTH_VERTEX, fragment_shader=DEPTH_FRAGMENT)
        self.table = self.ctx.program(vertex_shader=TABLE_VERTEX, fragment_shader=TABLE_FRAGMENT)
        self.parts = {}
        self.white = self.ctx.texture((1, 1), 4, bytes([255] * 4))   # bound when a part has no picture

    def model_parts(self, model):
        """(object vertex array, depth vertex array, texture or None) for each part, sent once and kept."""
        if model.uid not in self.parts:
            ctx, sent = self.ctx, []
            for part in model.parts:
                n = len(part.positions)
                position = ctx.buffer(part.positions.astype('f4').tobytes())
                buffers = [(position, '3f', 'in_position'),
                           (ctx.buffer(part.normals.astype('f4').tobytes()), '3f', 'in_normal'),
                           (ctx.buffer((part.uv if part.uv is not None else np.zeros((n, 2))).astype('f4').tobytes()), '2f', 'in_uv'),
                           (ctx.buffer(part.colours.astype('f4').tobytes()), '4f', 'in_colour')]
                texture = None
                if part.texture is not None:
                    texture = ctx.texture(part.texture.shape[1::-1], 4, part.texture.tobytes())
                    texture.build_mipmaps()
                    texture.filter = (ctx.LINEAR_MIPMAP_LINEAR, ctx.LINEAR)
                    texture.repeat_x = texture.repeat_y = True
                sent.append((ctx.vertex_array(self.objects, buffers), ctx.vertex_array(self.depth, [buffers[0]]), texture))
            self.parts[model.uid] = sent
        return self.parts[model.uid]


def gl():
    global _gl
    if _gl is None:
        _gl = GL()
    return _gl


def available():
    """Whether 3D drawing works here (OpenGL 3.3 offscreen)."""
    try:
        import moderngl  # noqa: F401
    except ImportError:
        return False
    try:
        _gl_thread.submit(gl).result()
        return True
    except Unavailable:
        return False


def column_major(matrix):
    return np.asarray(matrix, np.float32).T.copy().tobytes()


def clip_from_camera(K, width, height, near=0.02, far=20.0):
    """OpenGL's clip space from the camera frame (x right, y down, z forward, as the phone's): pixel (u, v) of
    the picture, row 0 at the top once the drawing is read back and flipped."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return np.array([[2 * fx / width, 0, 2 * (cx + 0.5) / width - 1, 0],
                     [0, -2 * fy / height, 1 - 2 * (cy + 0.5) / height, 0],
                     [0, 0, (far + near) / (far - near), -2 * far * near / (far - near)],
                     [0, 0, 1, 0]])


def light_view(direction, points, pad=0.02):
    """4x4 from the table frame to a box-shaped light's clip space around these points (nearest to the light at
    depth -1), and the side length of the box across."""
    w = direction / np.linalg.norm(direction)
    u = np.cross([0.0, 1.0, 0.0] if abs(w[1]) < 0.9 else [1.0, 0.0, 0.0], w)
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    basis = np.stack([u, v, w])
    local = points @ basis.T
    lo, hi = local.min(0) - pad, local.max(0) + pad
    scale = np.diag([2 / (hi[0] - lo[0]), 2 / (hi[1] - lo[1]), -2 / (hi[2] - lo[2]), 1.0])
    shift = np.eye(4)
    shift[:3, 3] = -(lo + hi) / 2
    rotate = np.eye(4)
    rotate[:3, :3] = basis
    return scale @ shift @ rotate, float(max(hi[0] - lo[0], hi[1] - lo[1])), float(hi[2] - lo[2])


def placed_models(result, library):
    out = []
    for k, box in enumerate(result.boxes):
        uid = result.models[k] if k < len(result.models) and result.models[k] else library.pick(result.names[k], box[3:6])
        if uid is not None:
            model = library.model(uid)
            out.append((model, model.to_box(box)))
    return out


def light_direction(scan):
    """Towards the light: up, tilted away from the phone and to one side, so shadows fall towards the phone."""
    eye = scan.to_table(np.zeros(3))
    back = -eye[:2] / max(np.linalg.norm(eye[:2]), 1e-6)       # from the phone across the table
    c, s = np.cos(LIGHT_TURN), np.sin(LIGHT_TURN)
    side = np.array([c * back[0] - s * back[1], s * back[0] + c * back[1]])
    return np.array([*(np.sin(LIGHT_TILT) * side), np.cos(LIGHT_TILT)])


def filled_depth(frame):
    """The phone's depth with holes (no reading, or low confidence) filled from the nearest good reading."""
    depth = frame.depth.astype(np.float32)
    good = np.isfinite(depth) & (depth > 0)
    if frame.confidence is not None and frame.confidence.size:
        good &= frame.confidence >= 1
    if not good.any():
        return np.zeros_like(depth)
    if not good.all():
        nearest = ndimage.distance_transform_edt(~good, return_distances=False, return_indices=True)
        depth = depth[tuple(nearest)]
    return depth


def resized(values, size, kind=Image.BILINEAR):
    return np.array(Image.fromarray(values.astype(np.float32)).resize(size, kind))


def shrink(values, factor):
    if factor == 1:
        return values
    h, w = values.shape[0] // factor, values.shape[1] // factor
    return values[:h * factor, :w * factor].reshape(h, factor, w, factor, *values.shape[2:]).mean((1, 3))


def render(frame, scan, result, library):
    """The camera picture with the new objects drawn in as 3D models (PIL image). Raises Unavailable without OpenGL."""
    return _gl_thread.submit(_render, frame, scan, result, library).result()


def picture(frame, scan, result, library):
    """The camera picture with the new objects: 3D models if there is a library and OpenGL, else coloured boxes."""
    if library is not None:
        try:
            return render(frame, scan, result, library)
        except Unavailable:
            pass
    from . import draw
    return draw.overlay(frame, scan, result)


def library_if_drawable(wanted=True):
    """The 3D model library when it is there and OpenGL works, else None (with the reason printed)."""
    if not wanted:
        return None
    from . import meshes
    library = meshes.load()
    if library is None:
        print(f'No 3D models in {meshes.MESH_DIR} (meshes.zip and library.json): drawing boxes.', flush=True)
    elif not available():
        print('OpenGL is not available here: drawing boxes.', flush=True)
        library = None
    return library


def _render(frame, scan, result, library):
    import moderngl
    graphics = gl()
    ctx = graphics.ctx
    placed = placed_models(result, library)
    height, width = frame.rgb.shape[:2]
    factor = max(1, min(SUPERSAMPLE, MAX_SIDE // max(width, height)))
    size = (width * factor, height * factor)
    K = frame.K.astype(np.float64).copy()
    K[:2, :2] *= factor
    K[:2, 2] = (K[:2, 2] + 0.5) * factor - 0.5
    camera = scan.pose
    eye = scan.to_table(np.zeros(3))
    light_dir = light_direction(scan)

    lo = np.array([scan.grid.x0, scan.grid.y0]) - 0.15
    hi = np.array([scan.grid.x0, scan.grid.y0]) + np.array(scan.grid.shape) * scanning.CELL + 0.15
    corners = []
    for model, transform in placed:
        box = np.array([[x, y, z] for x in (model.low[0], model.high[0]) for y in (model.low[1], model.high[1])
                        for z in (model.low[2], model.high[2])])
        corners.append(box @ transform[:3, :3].T + transform[:3, 3])
    table_corners = np.array([[x, y, 0.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
    top = max([0.05] + [float(c[:, 2].max()) for c in corners])
    everything = np.concatenate([table_corners, *corners]) if corners else table_corners
    to_light, light_across, light_deep = light_view(light_dir, everything)
    below_points = np.concatenate([table_corners, table_corners + [0, 0, top]])
    to_below, _, _ = light_view(np.array([0.0, 0.0, -1.0]), below_points, pad=0.0)   # its x runs along -x
    made = []                                                     # released at the end

    def keep(thing):
        made.append(thing)
        return thing

    def draw_depth(target, view):
        target.use()
        target.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        graphics.depth['to_light'].write(column_major(view))
        for model, transform in placed:
            graphics.depth['model'].write(column_major(transform))
            for _, depth_array, _ in graphics.model_parts(model):
                depth_array.render()

    # 1. the shadow map
    shadow_map = keep(ctx.depth_texture((SHADOW_SIZE, SHADOW_SIZE)))
    shadow_map.compare_func = '<='
    shadow_map.filter = (moderngl.LINEAR, moderngl.LINEAR)
    shadow_map.repeat_x = shadow_map.repeat_y = False
    draw_depth(keep(ctx.framebuffer(depth_attachment=shadow_map)), to_light)

    # 2. from straight below: the lowest point over each spot, and so how dark the spot is where objects meet it
    below_size = tuple(int(v) for v in np.maximum(np.ceil((hi - lo) / BELOW_CELL), 8))
    below_depth = keep(ctx.depth_texture(below_size))
    draw_depth(keep(ctx.framebuffer(depth_attachment=below_depth)), to_below)
    lowest = np.frombuffer(below_depth.read(), np.float32).reshape(below_size[1], below_size[0])[:, ::-1] * top
    patch = ndimage.gaussian_filter(np.exp(-np.maximum(lowest, 0) / CONTACT_HEIGHT), CONTACT_BLUR / BELOW_CELL)
    patch = np.clip(patch * 1.3, 0, 1).astype('f4')
    contact = keep(ctx.texture(below_size, 1, patch.tobytes(), dtype='f4'))
    contact.filter = (moderngl.LINEAR, moderngl.LINEAR)

    # 3. the objects from the phone's camera
    to_clip = clip_from_camera(K, *size) @ camera
    colour = keep(ctx.texture(size, 4))
    distance = keep(ctx.texture(size, 4, dtype='f4'))
    target = keep(ctx.framebuffer(color_attachments=[colour, distance], depth_attachment=keep(ctx.depth_renderbuffer(size))))
    target.use()
    target.clear(0, 0, 0, 0, depth=1.0)
    ctx.enable(moderngl.DEPTH_TEST)
    program = graphics.objects
    for name, value in (('to_clip', to_clip), ('to_light', to_light), ('to_camera', camera)):
        program[name].write(column_major(value))
    program['light_dir'].value = tuple(light_dir)
    program['eye'].value = tuple(eye)
    program['ambient'].value, program['direct'].value, program['shine'].value = AMBIENT, DIRECT, SHINE
    program['shadow_step'].value = 0.002 / light_across
    program['shadow_bias'].value = 0.003 / light_deep
    shadow_map.use(1)
    program['shadow_map'].value = 1
    program['albedo'].value = 0
    for model, transform in placed:
        program['model'].write(column_major(transform))
        program['normal_matrix'].write(column_major(np.linalg.inv(transform[:3, :3]).T))
        for object_array, _, texture in graphics.model_parts(model):
            program['textured'].value = texture is not None
            (texture or graphics.white).use(0)
            object_array.render()
    drawn = np.frombuffer(colour.read(), np.uint8).reshape(size[1], size[0], 4)[::-1].astype(np.float32) / 255
    depth = np.frombuffer(distance.read(), np.float32).reshape(size[1], size[0], 4)[::-1, :, 0]

    # 4. the table top from the phone's camera (only inside its outline: past the edge there is no table to shade)
    darkness = keep(ctx.texture(size, 4, dtype='f4'))
    target = keep(ctx.framebuffer(color_attachments=[darkness]))
    target.use()
    target.clear(0, 0, 0, 0)
    ctx.disable(moderngl.DEPTH_TEST)
    program = graphics.table
    program['to_clip'].write(column_major(to_clip))
    program['to_light'].write(column_major(to_light))
    program['below_box'].value = (*lo, *(hi - lo))
    program['shadow_step'].value = 0.007 / light_across
    program['shadow_bias'].value = 0.002 / light_deep
    program['shadow_darkness'].value, program['contact_darkness'].value = SHADOW_DARKNESS, CONTACT_DARKNESS
    shadow_map.use(1)
    contact.use(2)
    program['shadow_map'].value, program['contact'].value = 1, 2
    outline = scan.outline_xy                                          # convex, so a fan of triangles covers it
    fan = np.array([[outline[0], outline[i], outline[i + 1]] for i in range(1, len(outline) - 1)], 'f4')
    vertex_array = keep(ctx.vertex_array(program, [(keep(ctx.buffer(fan.tobytes())), '2f', 'in_xy')]))
    vertex_array.render(moderngl.TRIANGLES)
    dark = np.frombuffer(darkness.read(), np.float32).reshape(size[1], size[0], 4)[::-1, :, 0]
    for thing in made:
        thing.release()

    # Into the picture
    measured = filled_depth(frame)
    near = resized(measured, size)
    shows = (drawn[..., 3] > 0) & ((near <= 0) | (depth < near + OCCLUSION_MARGIN))
    cover = shrink(shows.astype(np.float32), factor)[..., None]
    paint = shrink(drawn[..., :3] * shows[..., None], factor)
    points = scanning.backproject(measured, frame.depth_K)          # every pixel has a reading after filling
    heights = np.zeros(measured.shape, np.float32)
    good = (measured > 0) & (measured < scanning.MAX_DEPTH)
    heights[good] = scan.to_table(points)[:, 2]
    bare = resized(((np.abs(heights) < TABLE_BAND) & good).astype(np.float32), (width, height))
    shade = 1 - shrink(dark, factor) * np.clip(bare, 0, 1)
    photo = frame.rgb.astype(np.float32) / 255 * shade[..., None]
    out = photo * (1 - cover) + paint
    return Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8))


def first(result, count):
    """The same fill with only its first `count` objects (each rests on the table or on an earlier object)."""
    from .fill import FillResult
    return FillResult(result.boxes[:count], result.supports[:count], result.names[:count], result.real_boxes,
                      result.free_after, result.notes, result.models[:count])


def growing_pictures(frame, scan, result, library, width):
    """The photo, then the photo with the first 1, 2, ... new objects, each as float RGB at this width."""
    pictures = [Image.fromarray(frame.rgb)] + [render(frame, scan, first(result, k), library) for k in range(1, len(result.boxes) + 1)]
    height = round(frame.rgb.shape[0] * width / frame.rgb.shape[1]) // 2 * 2
    return [np.asarray(p.resize((width, height), Image.LANCZOS), np.float32) for p in pictures]


def resized_pictures(pictures, width):
    height = round(pictures[0].shape[0] * width / pictures[0].shape[1]) // 2 * 2
    return [np.asarray(Image.fromarray(np.clip(p + 0.5, 0, 255).astype(np.uint8)).resize((width, height), Image.LANCZOS), np.float32)
            for p in pictures]


def write_growing_video(frame, scan, result, library, path, fps=30, width=1280, still=1.0, step=0.45, fade=0.2, hold=2.5, pictures=None):
    """An MP4 of the photo, then the new objects fading in one at a time, then the full table held."""
    import av
    pictures = pictures or growing_pictures(frame, scan, result, library, width)
    height, width = pictures[0].shape[:2]
    frames = [pictures[0]] * round(still * fps)
    for before, after in zip(pictures, pictures[1:]):
        fading = max(1, round(fade * fps))
        frames += [before + (after - before) * (i + 1) / fading for i in range(fading)]
        frames += [after] * max(0, round(step * fps) - fading)
    frames += [pictures[-1]] * round(hold * fps)
    with av.open(str(path), 'w') as video:
        stream = video.add_stream('libx264' if 'libx264' in av.codecs_available else 'h264', rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
        stream.options = {'crf': '20'}
        for picture in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.clip(picture + 0.5, 0, 255).astype(np.uint8), format='rgb24')):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
    return len(frames) / fps


def with_prompt(picture, typed, done, size):
    """The picture with a theme box across its top: the prompt typed so far, and a cursor while typing."""
    from . import draw
    image = Image.fromarray(picture).convert('RGBA')
    layer = Image.new('RGBA', image.size)
    pen = ImageDraw.Draw(layer)
    margin, height = round(size * 0.8), round(size * 2.0)
    pen.rounded_rectangle((margin, margin, image.width - margin, margin + height), radius=round(size * 0.45), fill=(18, 20, 24, 215))
    label, words = draw.font(round(size * 0.8)), draw.font(size)
    x, middle = margin + round(size * 0.7), margin + height / 2
    pen.text((x, middle), 'THEME', font=label, anchor='lm', fill=(232, 165, 75, 255))
    x += pen.textlength('THEME', font=label) + round(size * 0.8)
    pen.text((x, middle), typed + ('' if done else '|'), font=words, anchor='lm', fill=(242, 238, 230, 255))
    return np.asarray(Image.alpha_composite(image, layer).convert('RGB'))


def write_growing_gif(frame, scan, result, library, path, width=960, fade_frames=3, fade_ms=70, step_ms=260, before_ms=900,
                      hold_ms=3000, pictures=None, prompt=None, type_ms=55, chars_per_frame=2):
    """A looping GIF: the finished table first (so a still or a thumbnail shows the result), then the bare photo,
    then the new objects fading in one at a time, and the finished table held. With a prompt, a box across the top
    shows the theme being typed on the bare photo before anything appears.

    One palette for every frame, and only the pixels that changed are re-coloured, so the frames stay identical
    elsewhere and the GIF stores only the small changed patches (a few MB, not tens)."""
    pictures = pictures or growing_pictures(frame, scan, result, library, width)
    frames, durations, captions = [pictures[-1], pictures[0]], [hold_ms, before_ms], [(prompt, True), ('', False)]
    if prompt:
        for k in range(chars_per_frame, len(prompt) + chars_per_frame, chars_per_frame):
            frames.append(pictures[0]); durations.append(type_ms); captions.append((prompt[:k], False))
        frames.append(pictures[0]); durations.append(before_ms); captions.append((prompt, True))
    for before, after in zip(pictures, pictures[1:]):
        frames += [before + (after - before) * (i + 1) / fade_frames for i in range(fade_frames)]
        durations += [fade_ms] * (fade_frames - 1) + [fade_ms + step_ms]
        captions += [(prompt, True)] * fade_frames
    durations[-1] = hold_ms
    frames = [np.clip(f + 0.5, 0, 255).astype(np.uint8) for f in frames]
    if prompt:
        size = max(14, round(frames[0].shape[1] / 38))
        frames = [with_prompt(f, typed, done, size) for f, (typed, done) in zip(frames, captions)]
    both = Image.fromarray(np.concatenate([frames[0], frames[1]], axis=1))
    palette = both.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    coloured = [Image.fromarray(frames[0]).quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)]
    for previous, current in zip(frames, frames[1:]):
        changed = (np.abs(current.astype(np.int16) - previous.astype(np.int16)) > 2).any(-1)
        picture = coloured[-1].copy()
        if changed.any():
            rows, cols = np.flatnonzero(changed.any(1)), np.flatnonzero(changed.any(0))
            box = (max(0, cols[0] - 2), max(0, rows[0] - 2), min(current.shape[1], cols[-1] + 3), min(current.shape[0], rows[-1] + 3))
            patch = Image.fromarray(current).crop(box).quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
            picture.paste(patch, box[:2])
        coloured.append(picture)
    coloured[0].save(path, save_all=True, append_images=coloured[1:], duration=durations, loop=0, optimize=False, disposal=1)
    return sum(durations) / 1000
