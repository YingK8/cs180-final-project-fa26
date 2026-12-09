"""Changes to a filled table that the chat can ask for, on Grant's FillResult, without changing Grant's code.

- Colours: Grant's renderer draws each object's 3D model by uid. A recoloured object gets the uid
  "<model uid>|<#rrggbb>|<strength>", and StyledLibrary makes that model as a tinted copy of the original (its
  texture or colours mixed toward the new colour, keeping their brightness, so labels and shading still show).
- Without Kevin's 3D model library, BoxLibrary gives every object a plain box model in a colour of its own, so the
  objects still go through Grant's renderer (lit, with shadows) and can still be recoloured.
- Removing objects (and whatever was stacked on them) and adding more into the space that is left.
"""
import colorsys
import copy
import hashlib
import threading
from dataclasses import replace

import numpy as np

import webcam_scan  # noqa: F401  (puts grant_experiments/src on the path)
from tablefill import fill as F
from tablefill import meshes as M

import placement as P

DEFAULT_STRENGTH = 0.85


def colour_from_hex(text):
    text = text.strip().lstrip('#')
    if len(text) != 6:
        raise ValueError(f'not a #rrggbb colour: {text!r}')
    return np.array([int(text[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


def hex_from_colour(rgb):
    return '#' + ''.join(f'{int(round(255 * float(np.clip(c, 0, 1)))):02x}' for c in rgb)


def tinted(rgb, colour, strength=DEFAULT_STRENGTH):
    """Colours (..., 3) in 0..1 mixed toward `colour`, each keeping its brightness relative to the brightest."""
    rgb = np.asarray(rgb, np.float32)
    brightness = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    top = float(np.percentile(brightness, 95)) if brightness.size else 1.0
    brightness = np.clip(brightness / max(top, 1e-3), 0, 1.2)[..., None]
    return np.clip((1 - strength) * rgb + strength * brightness * np.asarray(colour, np.float32), 0, 1)


def tinted_model(model, colour, strength, uid):
    parts = []
    for part in model.parts:
        if part.texture is not None:
            texture = part.texture.copy()
            texture[..., :3] = np.round(255 * tinted(texture[..., :3] / 255.0, colour, strength)).astype(np.uint8)
            parts.append(replace(part, texture=texture))
        else:
            colours = part.colours.copy()
            colours[:, :3] = tinted(colours[:, :3], colour, strength)
            parts.append(replace(part, colours=colours))
    return replace(model, uid=uid, parts=parts)


def styled_uid(uid, style):
    return uid if not style else f'{uid}|{style["colour"]}|{style.get("strength", DEFAULT_STRENGTH):.2f}'


class StyledLibrary:
    """A model library that also hands out recoloured copies, by the uids styled_uid makes."""

    def __init__(self, base):
        self.base, self.made, self.lock = base, {}, threading.Lock()

    def has(self, class_name):
        return self.base.has(class_name)

    def sizes(self, class_name):
        return self.base.sizes(class_name)

    def pick(self, class_name, box_size):
        return self.base.pick(class_name, box_size)

    def model(self, uid):
        if '|' not in uid:
            return self.base.model(uid)
        with self.lock:
            if uid not in self.made:
                original, colour, strength = uid.split('|')
                self.made[uid] = tinted_model(self.base.model(original), colour_from_hex(colour), float(strength), uid)
            return self.made[uid]


def class_colour(name):
    """A steady, fairly soft colour per object type."""
    hue = int(hashlib.sha1(name.encode()).hexdigest()[:6], 16) / 0xFFFFFF
    return np.array(colorsys.hsv_to_rgb(hue, 0.45, 0.9))


def box_model(uid, colour):
    """A unit cube (corners at -0.5..0.5 sideways, 0..1 up) in one colour, as a meshes.Model."""
    faces = [((0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]), ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
             ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]), ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
             ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]), ((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)])]
    positions, normals = [], []
    for normal, quad in faces:
        quad = np.array(quad, float) - [0.5, 0.5, 0.0]
        for i in (0, 1, 2, 0, 2, 3):
            positions.append(quad[i])
            normals.append(normal)
    positions = np.array(positions, np.float32)
    colours = np.tile([*colour, 1.0], (len(positions), 1)).astype(np.float32)
    part = M.Part(positions, np.array(normals, np.float32), colours, None, None)
    return M.Model(uid, np.ones(3), [part], np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 1.0]))


class BoxLibrary:
    """Stands in for the 3D model library when it is missing: every object is a box, coloured by its type."""

    def has(self, class_name):
        return True

    def pick(self, class_name, box_size):
        return f'box:{class_name}'

    def model(self, uid):
        return box_model(uid, class_colour(uid.split(':', 1)[1]))


def with_models(result, library):
    """The result with a model uid fixed for every object, so later drawings keep the same model per object."""
    models = [(result.models[k] if k < len(result.models) and result.models[k] else library.pick(name, result.boxes[k][3:6]))
              for k, name in enumerate(result.names)]
    return replace(result, models=models)


def styled(result, styles):
    """A copy of the result whose model uids carry each object's style (for drawing)."""
    return replace(result, models=[styled_uid(uid, styles[k]) if uid else uid for k, uid in enumerate(result.models)])


def keep_only(result, styles, keep):
    """Only the objects at indices `keep` (in order), with supports renumbered."""
    keep = list(keep)
    new_index = {old: new for new, old in enumerate(keep)}
    supports = [new_index.get(result.supports[k], F.TABLE) if result.supports[k] >= 0 else F.TABLE for k in keep]
    boxes = result.boxes[keep] if len(keep) else result.boxes[:0]
    return (replace(result, boxes=boxes, supports=supports, names=[result.names[k] for k in keep],
                    models=[result.models[k] for k in keep]), [styles[k] for k in keep])


def remove(result, styles, objects):
    """Without these objects, nor anything stacked on them (however high). Returns (result, styles, removed)."""
    gone = {k for k in objects if 0 <= k < len(result.names)}
    grew = True
    while grew:
        above = {k for k, s in enumerate(result.supports) if s in gone} - gone
        grew = bool(above)
        gone |= above
    result, styles = keep_only(result, styles, [k for k in range(len(result.names)) if k not in gone])
    return result, styles, sorted(gone)


def taken_by(table, result):
    """Cells under the objects that rest on the table, with a cell of gap around each."""
    taken = np.zeros(table.grid.shape, bool)
    for box, support in zip(result.boxes, result.supports):
        if support >= 0:
            continue
        cells, _ = F.footprint_cells(table.grid, box)
        cells = cells[((cells >= 0) & (cells < table.grid.shape)).all(1)]
        taken[cells[:, 0], cells[:, 1]] = True
    from scipy import ndimage
    return ndimage.binary_dilation(taken, np.ones((3, 3))) if taken.any() else taken


def add_more(table, result, styles, loaded, theme, count, seed, library, strength=2.0):
    """More objects in the space the current ones leave free (they are kept as they are). Returns (result, styles,
    how many were added, notes)."""
    space = copy.copy(table)
    space.free = table.free & ~taken_by(table, result)
    more = P.fill(space, loaded, theme, seed=seed, max_objects=max(1, int(count)), strength=strength,
                  library=None if isinstance(library, BoxLibrary) else library,
                  known=P.real_things(table) + P.placed_things(result))
    more = with_models(more, library)
    offset = len(result.names)
    joined = replace(result, boxes=np.concatenate([result.boxes, more.boxes]) if len(more.boxes) else result.boxes,
                     supports=list(result.supports) + [s + offset if s >= 0 else s for s in more.supports],
                     names=list(result.names) + list(more.names), models=list(result.models) + list(more.models))
    return joined, list(styles) + [None] * len(more.names), len(more.names), list(more.notes)
