"""Pictures of a filled table: the new objects drawn into the camera picture, and a view from above."""
import colorsys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .scan import CELL

FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]  # bottom, top, sides
OCCLUSION_MARGIN = 0.02   # m; a real surface this much nearer than a new object hides it


def colour_of(k):
    """Distinct colours for neighbouring object numbers (golden-ratio hues)."""
    r, g, b = colorsys.hsv_to_rgb((0.12 + 0.618034 * k) % 1.0, 0.6, 0.95)
    return int(255 * r), int(255 * g), int(255 * b)


def font(size):
    for name in ('Arial.ttf', 'Helvetica.ttc', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def label(name):
    return name.replace('_', ' ').replace('-', ' ').split(',')[0]


def box_corners(box):
    """8 corners in the table frame: bottom face counter-clockwise, then the top face."""
    x, y, z, sx, sy, sz, _, yaw = box
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]]) / 2
    xy = local @ np.array([[c, s], [-s, c]]) + [x, y]
    return np.concatenate([np.c_[xy, np.full(4, z - sz / 2)], np.c_[xy, np.full(4, z + sz / 2)]])


def overlay(frame, scan, result, show_outline=True):
    """The camera picture with the new objects drawn in, hidden where a real object is in front of them."""
    picture = Image.fromarray(frame.rgb).convert('RGBA')
    width, height = picture.size
    observed = np.array(Image.fromarray(frame.depth.astype(np.float32)).resize((width, height), Image.NEAREST))
    layer = np.zeros((height, width, 4), np.float32)
    faces = []
    for k, box in enumerate(result.boxes):
        corners = scan.to_camera(box_corners(box))
        if (corners[:, 2] <= 0.05).any():
            continue
        pixels = (corners @ frame.K.T)[:, :2] / corners[:, 2:]
        centre = corners.mean(0)
        for face in FACES:
            points = corners[list(face)]
            normal = np.cross(points[1] - points[0], points[2] - points[0])
            if normal @ (points.mean(0) - centre) < 0:
                normal = -normal               # outward
            if normal @ points.mean(0) >= 0:
                continue                       # faces away from the camera
            shade = 0.6 + 0.4 * abs(normal[2] / (np.linalg.norm(normal) + 1e-9)) if face == FACES[1] else 0.75
            faces.append((points[:, 2].mean(), pixels[list(face)], k, face == FACES[1], shade))
    for depth, polygon, k, is_top, shade in sorted(faces, key=lambda f: -f[0]):
        mask = Image.new('L', (width, height))
        ImageDraw.Draw(mask).polygon([tuple(p) for p in polygon], fill=255)
        visible = (np.array(mask) > 0) & ~((observed > 0) & (observed < depth - OCCLUSION_MARGIN))
        rgb = np.array(colour_of(k)) * (1.0 if is_top else shade)
        layer[visible, :3] = rgb
        layer[visible, 3] = 235
    picture = Image.alpha_composite(picture, Image.fromarray(layer.astype(np.uint8)))
    pen = ImageDraw.Draw(picture)
    if show_outline:
        outline = scan.to_camera(np.c_[scan.outline_xy, np.zeros(len(scan.outline_xy))])
        outline_px = (outline @ frame.K.T)[:, :2] / outline[:, 2:]
        pen.line([tuple(p) for p in np.vstack([outline_px, outline_px[:1]])], fill=(75, 224, 123, 255), width=2)
    small = font(max(11, width // 55))
    for k, box in enumerate(result.boxes):
        top = scan.to_camera(np.array([[box[0], box[1], box[2] + box[5] / 2]]))[0]
        if top[2] <= 0.05:
            continue
        x, y = (frame.K @ top)[:2] / top[2]
        text = label(result.names[k])
        left, upper, right, lower = pen.textbbox((x, y), text, font=small, anchor='mb')
        pen.rounded_rectangle((left - 4, upper - 2, right + 4, lower + 2), 4, fill=(20, 22, 26, 200))
        pen.text((x, y), text, font=small, anchor='mb', fill=(255, 255, 255, 255))
    return picture.convert('RGB')


def top_view(scan, result, pixels_per_m=500, margin=0.05):
    """The table from above, turned so the phone is at the bottom: free space, what was already there, and the new
    objects (stacked ones outlined white)."""
    lo = np.array([scan.grid.x0, scan.grid.y0]) - margin
    hi = lo + np.array(scan.grid.shape) * CELL + 2 * margin
    size = tuple(np.ceil((hi - lo) * pixels_per_m).astype(int))
    if scan.to_table(np.zeros(3))[1] < (lo[1] + hi[1]) / 2:    # the phone is on the -y side: y up the picture
        to_px = lambda xy: [((x - lo[0]) * pixels_per_m, (hi[1] - y) * pixels_per_m) for x, y in np.atleast_2d(xy)]
    else:                                                     # on the +y side: turned half round
        to_px = lambda xy: [((hi[0] - x) * pixels_per_m, (y - lo[1]) * pixels_per_m) for x, y in np.atleast_2d(xy)]
    picture = Image.new('RGB', size, (30, 33, 37))
    pen = ImageDraw.Draw(picture, 'RGBA')
    pen.polygon(to_px(scan.outline_xy), fill=(176, 140, 100))
    cell_px = CELL * pixels_per_m
    centres = scan.grid.centres()
    def paint(mask, rgba):
        for x, y in centres[mask]:
            (px, py), = to_px([x, y])
            pen.rectangle((px - cell_px / 2, py - cell_px / 2, px + cell_px / 2, py + cell_px / 2), fill=rgba)
    paint(scan.inside & ~scan.seen, (60, 60, 66, 170))           # not seen (behind something)
    paint(scan.occupied, (95, 95, 100, 255))                      # already there
    for thing in scan.real_objects:
        (px, py), = to_px(thing.centre_xy)
        pen.text((px, py), f'{100 * thing.height:.0f} cm', font=font(13), anchor='mm', fill=(230, 230, 230))
    order = sorted(range(len(result.boxes)), key=lambda k: result.boxes[k][2])
    for k in order:
        box = result.boxes[k]
        stacked = result.supports[k] >= 0
        pen.polygon(to_px(box_corners(box)[:4, :2]), fill=colour_of(k) + (255,), outline=(255, 255, 255) if stacked else (25, 25, 25), width=3 if stacked else 1)
    small = font(13)
    for k in order:
        (px, py), = to_px(result.boxes[k][:2])
        pen.text((px, py), label(result.names[k]), font=small, anchor='mm', fill=(10, 10, 10))
    return picture
