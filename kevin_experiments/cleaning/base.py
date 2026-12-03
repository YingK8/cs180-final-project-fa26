import hashlib, json, math, os, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from matplotlib.path import Path as PolygonPath
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull
from PIL import Image

while not Path('kevin_experiments').is_dir():  # run from the top folder of the repo
    if Path.cwd() == Path.cwd().parent:
        raise FileNotFoundError('open this notebook from inside the repo')
    os.chdir('..')
sys.path.insert(0, 'kevin_experiments/stack_up')
import box_physics

QUICK = os.environ.get('QUICK') == '1'  # one small table, to check that everything runs
SEED = 180
torch.manual_seed(SEED)
device = torch.device('cpu')  # the scenes are small, so a CPU is enough
OUTLINE_POINTS, EULER_STEPS = 64, 50
MODEL_PATH = Path('kevin_experiments/object_ar/runs/v5/table_model.pt')
SCALES_PATH = Path('.kaggle-outputs/table_ar_v5_scales/v5_scales.pt')
V5_SHA256 = 'e1be57111d476e5814d9e870f3a26ef6d0aab88807768786b27bf0376f0ee5c9'
if hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() != V5_SHA256:
    raise ValueError(f'{MODEL_PATH} is not the v5 checkpoint')
OUTPUT_DIR = Path('kevin_experiments/stack_up/results')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

scales = torch.load(SCALES_PATH, map_location=device, weights_only=True)
CLASS_NAMES, SOURCE_NAMES = scales['class_names'], scales['source_names']
CLASS_COUNT, STOP = len(CLASS_NAMES), len(CLASS_NAMES)
XY_SCALE, Z_MEAN, Z_STD = scales['XY_SCALE'], scales['Z_MEAN'], scales['Z_STD']
LOG_SIZE_MEAN, LOG_SIZE_STD = scales['LOG_SIZE_MEAN'], scales['LOG_SIZE_STD']
size_bank_boxes, size_bank_sources, class_can_be_placed = scales['size_bank_boxes'], scales['size_bank_sources'], scales['class_can_be_placed']
held_out_table_outlines = scales['validation_outlines']  # TO-Scene tables the v5 model did not train on
TABLE_SOURCE = torch.tensor([SOURCE_NAMES.index('MesaTask')])

def rotate_2d(vectors_xy, angles):
    cos, sin = angles.cos(), angles.sin()
    return torch.stack([cos * vectors_xy[..., 0] - sin * vectors_xy[..., 1], sin * vectors_xy[..., 0] + cos * vectors_xy[..., 1]], -1)


def table_outline_of(tabletop_pts):
    convex_hull_xy = tabletop_pts[ConvexHull(tabletop_pts[:, :2].numpy()).vertices, :2]
    hull_edge_vectors = convex_hull_xy.roll(-1, 0) - convex_hull_xy
    perimeter_distance_of_corner = torch.cat([torch.zeros(1), hull_edge_vectors.norm(dim=1).cumsum(0)])
    perimeter_distance_of_outline_point = torch.arange(OUTLINE_POINTS) * (perimeter_distance_of_corner[-1] / OUTLINE_POINTS)
    edge_of_outline_point = (torch.searchsorted(perimeter_distance_of_corner, perimeter_distance_of_outline_point, right=True) - 1).clamp(max=len(convex_hull_xy) - 1)
    edge_length = perimeter_distance_of_corner[edge_of_outline_point + 1] - perimeter_distance_of_corner[edge_of_outline_point]
    fraction_along_edge = (perimeter_distance_of_outline_point - perimeter_distance_of_corner[edge_of_outline_point]) / edge_length
    return convex_hull_xy[edge_of_outline_point] + hull_edge_vectors[edge_of_outline_point] * fraction_along_edge[:, None]


def box_to_pose(boxes):
    normalised_centre_xy = boxes[..., :2] / XY_SCALE
    normalised_centre_z = (boxes[..., 2:3] - Z_MEAN) / Z_STD
    double_yaw = 2 * boxes[..., 7:8]
    return torch.cat([normalised_centre_xy, normalised_centre_z, normalised_log_size(boxes[..., 3:6]), double_yaw.cos(), double_yaw.sin()], -1)


def normalised_log_size(box_sizes):
    return (box_sizes.log() - LOG_SIZE_MEAN) / LOG_SIZE_STD


def placement_to_box(placements, box_sizes, classes):
    box_yaw = torch.atan2(placements[..., 3:4], placements[..., 2:3]) / 2
    return torch.cat([placements[..., :2] * XY_SCALE, box_sizes[..., 2:3] / 2, box_sizes, classes[..., None].float(), box_yaw], -1)


def real_size_of_class(object_class, table_source, generator):
    is_same_class = size_bank_boxes[:, 6].long() == object_class
    is_same_class_and_source = is_same_class & (size_bank_sources == table_source)
    candidate_rows = (is_same_class_and_source if is_same_class_and_source.any() else is_same_class).nonzero().view(-1)
    return size_bank_boxes[candidate_rows[torch.randint(len(candidate_rows), (1,), generator=generator, device=device)], 3:6]


def box_footprint_corners(boxes):
    unit_square_corners = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], device=boxes.device) / 2
    return boxes[:, None, :2] + rotate_2d(unit_square_corners[None] * boxes[:, None, 3:5], boxes[:, 7:8].expand(-1, 4))


def footprint_axes(boxes):
    cos, sin = boxes[..., 7].cos(), boxes[..., 7].sin()
    return torch.stack([torch.stack([cos, sin], -1), torch.stack([-sin, cos], -1)], -2)


def overlap_depth(boxes, context):
    # How far the next box must slide to clear each placed box, in XY_SCALE units: the smallest of the four face-normal translations.
    next_box = boxes[:, None, :].expand_as(context)
    next_axes, context_axes = footprint_axes(next_box), footprint_axes(context)
    axes = torch.cat([next_axes, context_axes], -2)
    offset = ((context[..., None, :2] - next_box[..., None, :2]) * axes).sum(-1).abs()
    radius = ((axes @ next_axes.transpose(-1, -2)).abs() * next_box[..., None, 3:5]).sum(-1) / 2
    radius = radius + ((axes @ context_axes.transpose(-1, -2)).abs() * context[..., None, 3:5]).sum(-1) / 2
    depth = (radius - offset).amin(-1).relu()
    z_intersects = (next_box[..., 2] - context[..., 2]).abs() < (next_box[..., 5] + context[..., 5]) / 2
    return depth / XY_SCALE * z_intersects


def boundary_distance(boxes, outline):
    # How far the worst corner is past a convex table outline, in XY_SCALE units.
    ends = outline.roll(-1, dims=1)
    edges = ends - outline
    lengths = edges.norm(dim=-1)
    signed_area = (outline[..., 0] * ends[..., 1] - outline[..., 1] * ends[..., 0]).sum(1)
    normals = torch.stack([edges[..., 1], -edges[..., 0]], -1)
    normals = normals * signed_area.sign()[:, None, None] / lengths.clamp_min(1e-12)[..., None]
    corners = box_footprint_corners(boxes)
    edge_distance = ((corners[:, :, None] - outline[:, None]) * normals[:, None]).sum(-1)
    edge_distance = edge_distance.masked_fill(lengths[:, None] <= 1e-12, 0)
    return edge_distance.amax(-1).amax(-1).relu() / XY_SCALE

def fourier_features(x, bands=6):
    angles = x[..., None] * (0.5 * 2.0 ** torch.arange(bands, device=x.device))
    return torch.cat([x, angles.sin().flatten(-2), angles.cos().flatten(-2)], -1)


def pose_features(poses):
    return torch.cat([fourier_features(poses[..., :3]), poses[..., 3:]], -1)


def flow_time_features(t, size=64):
    frequencies = torch.exp(-math.log(1000) * torch.arange(size // 2, device=t.device) / (size // 2))
    angles = 1000 * t[:, None] * frequencies
    return torch.cat([angles.sin(), angles.cos()], -1)


OUTLINE_POINT_FEATURES, POSE_FEATURES, PLACEMENT_FEATURES = 2 * 13, 3 * 13 + 5, 2 * 13 + 2


class TableModel(nn.Module):
    def __init__(self, width=256, heads=8, encoder_layers=6, decoder_layers=4):
        super().__init__()
        self.outline_point_input = nn.Linear(OUTLINE_POINT_FEATURES, width)
        self.source_embedding = nn.Embedding(len(SOURCE_NAMES), width)
        self.placed_object_input = nn.Linear(POSE_FEATURES, width)
        self.class_embedding = nn.Embedding(CLASS_COUNT, width)
        self.next_object_query = nn.Parameter(torch.zeros(width))
        encoder_layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.scene_encoder = nn.TransformerEncoder(encoder_layer, encoder_layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.class_head = nn.Linear(width, CLASS_COUNT + 1)
        self.noisy_placement_input = nn.Linear(PLACEMENT_FEATURES, width)
        self.box_size_input = nn.Linear(3, width)
        self.flow_time_input = nn.Sequential(nn.Linear(64, width), nn.GELU(), nn.Linear(width, width))
        decoder_layer = nn.TransformerDecoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.pose_decoder = nn.TransformerDecoder(decoder_layer, decoder_layers, norm=nn.LayerNorm(width))
        self.velocity_head = nn.Linear(width, 4)

    def encode_scene(self, table_outlines, table_sources, placed_poses, placed_classes, placed_padding):
        outline_tokens = self.outline_point_input(fourier_features(table_outlines / XY_SCALE))
        source_token = self.source_embedding(table_sources)[:, None].to(outline_tokens.dtype)
        placed_object_tokens = self.placed_object_input(pose_features(placed_poses)) + self.class_embedding(placed_classes)
        query_token = self.next_object_query.expand(len(outline_tokens), 1, -1).to(outline_tokens.dtype)
        scene_tokens = torch.cat([outline_tokens, source_token, placed_object_tokens, query_token], 1)
        never_padded = torch.zeros(len(scene_tokens), outline_tokens.shape[1] + 1, dtype=torch.bool, device=scene_tokens.device)
        scene_padding = torch.cat([never_padded, placed_padding, never_padded[:, :1]], 1)
        return self.scene_encoder(scene_tokens, src_key_padding_mask=scene_padding), scene_padding

    def class_logits(self, scene):
        return self.class_head(scene[:, -1])

    def placement_velocity(self, scene, scene_padding, noisy_placements, t, classes, box_sizes):
        noisy_placement_features = torch.cat([fourier_features(noisy_placements[..., :2]), noisy_placements[..., 2:]], -1)
        query_token = (self.noisy_placement_input(noisy_placement_features) + self.box_size_input(normalised_log_size(box_sizes))
                       + self.flow_time_input(flow_time_features(t)) + self.class_embedding(classes))
        return self.velocity_head(self.pose_decoder(query_token[:, None], scene, memory_key_padding_mask=scene_padding)[:, 0])


model = TableModel().to(device).eval()
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
for parameter in model.parameters():
    parameter.requires_grad_(False)

MEASURED_FLAT_CLASSES = ('book', 'notebook', 'cutting_board', 'plate', 'dishes', 'microwave')
NAMED_FLAT_CLASSES = ('books', 'book_stack', 'box', 'tray', 'magazine', 'binder', 'folder', 'notepad', 'wooden_cutting_board', 'porcelain_plate', 'place_mat')
FLAT_CLASSES = {CLASS_NAMES.index(name) for name in (*MEASURED_FLAT_CLASSES, *NAMED_FLAT_CLASSES)}
MIN_SURFACE_SIDE = 0.08


def rectangle_outline(size_xy):
    corner_signs = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    return table_outline_of(corner_signs * size_xy[None] / 2)


def table_surface(outline_xy):
    return {'outline_xy': outline_xy, 'centre_xy': torch.zeros(2), 'yaw': torch.tensor(0.0), 'height': 0.0, 'owner': -1, 'level': 0, 'failures': 0}


def top_surface(box, owner, level):
    return {'outline_xy': rectangle_outline(box[3:5]), 'centre_xy': box[:2], 'yaw': box[7], 'height': (box[2] + box[5] / 2).item(),
            'owner': owner, 'level': level, 'failures': 0}


def to_surface_frame(boxes, surface):
    xy = rotate_2d(boxes[:, :2] - surface['centre_xy'], -surface['yaw'].expand(len(boxes)))
    return torch.cat([xy, boxes[:, 2:3] - surface['height'], boxes[:, 3:7], boxes[:, 7:8] - surface['yaw']], 1)


def to_table_frame(boxes, surface):
    xy = rotate_2d(boxes[:, :2], surface['yaw'].expand(len(boxes))) + surface['centre_xy']
    return torch.cat([xy, boxes[:, 2:3] + surface['height'], boxes[:, 3:7], boxes[:, 7:8] + surface['yaw']], 1)


def surface_area(surface):
    outline_xy, next_xy = surface['outline_xy'], surface['outline_xy'].roll(-1, 0)
    return (outline_xy[:, 0] * next_xy[:, 1] - outline_xy[:, 1] * next_xy[:, 0]).sum().abs().item() / 2


def check_surfaces():
    box = torch.tensor([[0.3, -0.2, 0.5, 0.4, 0.2, 0.1, 0.0, 0.7]])
    surface = top_surface(box[0], 0, 1)
    torch.testing.assert_close(to_table_frame(to_surface_frame(box, surface), surface), box)
    assert abs(surface['height'] - 0.55) < 1e-6 and abs(surface_area(surface) - 0.08) < 1e-3
    flat_on_top = to_table_frame(torch.tensor([[0.1, 0.0, 0.05, 0.1, 0.1, 0.1, 0.0, 0.0]]), surface)
    expected_xy = box[0, :2] + 0.1 * torch.tensor([math.cos(0.7), math.sin(0.7)])
    torch.testing.assert_close(flat_on_top[0, :2], expected_xy)
    assert abs(flat_on_top[0, 2].item() - 0.6) < 1e-6


check_surfaces()

CANDIDATES, NEAREST_CONTEXT, MAX_FAILURES, SIZE_TRIES = 16, 10, 12, 12
OVERHANG_LIMIT_M, OVERLAP_LIMIT_M, NUDGE_START = 0.01, 0.005, 0.3
VARIETY_PENALTY = 0.25  # how much the score of a class drops for each time it is already in the scene
STACK_OVERHANG_SHARE = 0.15  # a stacked object may hang over by this share of its shorter side, if that is more than the limit
FLAT_BONUS, CROWDED_SHARE = 3.0, 0.3  # added to the score of flat-topped classes: grows until 30% of the table is covered, full on stacks
IS_FLAT_CLASS = torch.zeros(CLASS_COUNT)
IS_FLAT_CLASS[list(FLAT_CLASSES)] = 1.0
COMMON = 'book books bottle bowl box computer_monitor cup drinking_glass glasses keyboard lamp laptop laptop_computer monitor mouse mug notebook paper pen pencil phone cellular_telephone plate plant remote_control table_lamp tissue_box'.split()
RARE = 'bouquet_of_pampas_grass cabinet can chessboard cylinder doll figurine globe hourglass kitchen office pottery radio scale shelf sink tape_dispenser tube window'.split()
COMMONNESS = torch.tensor([float(name in COMMON) - float(name in RARE) for name in CLASS_NAMES])


def placement_costs(surface_boxes, outline_xy, nearby_boxes):
    """Metres past the surface edge (worst corner), and metres of overlap with each nearby object."""
    overhang = boundary_distance(surface_boxes, outline_xy[None].expand(len(surface_boxes), -1, -1)) * XY_SCALE
    if not len(nearby_boxes):
        return overhang, overhang.new_zeros(len(surface_boxes), 1)
    # Lift by 1 mm so that touching the support underneath does not count as overlapping it.
    surface_boxes = torch.cat([surface_boxes[:, :2], surface_boxes[:, 2:3] + 0.001, surface_boxes[:, 3:]], 1)
    return overhang, overlap_depth(surface_boxes, nearby_boxes[None].expand(len(surface_boxes), -1, -1)) * XY_SCALE


def check_costs():
    outline_xy = rectangle_outline(torch.tensor([1.0, 1.0]))
    on_support = torch.tensor([[0.0, 0.0, 0.05, 0.2, 0.2, 0.1, 0.0, 0.3]])
    support = torch.tensor([[0.0, 0.0, -0.05, 1.0, 1.0, 0.1, 0.0, 0.0]])
    overhang, overlaps = placement_costs(on_support, outline_xy, support)
    assert overhang.item() == 0 and overlaps.item() == 0
    beside = on_support + torch.tensor([[0.1, 0, 0, 0, 0, 0, 0, 0]])
    assert placement_costs(on_support, outline_xy, beside)[1].item() > 0.05
    over_edge = torch.tensor([[0.48, 0.0, 0.05, 0.2, 0.2, 0.1, 0.0, 0.0]])
    assert abs(placement_costs(over_edge, outline_xy, support)[0].item() - 0.08) < 1e-3


def flow_with_nudge(scene, scene_padding, object_class, box_size, outline_xy, nearby_boxes, nudge_strength, generator):
    classes, box_sizes = object_class.expand(CANDIDATES), box_size.expand(CANDIDATES, -1)
    placements = torch.randn(CANDIDATES, 4, generator=generator)
    for step in range(EULER_STEPS):
        t = step / EULER_STEPS
        velocity = model.placement_velocity(scene.expand(CANDIDATES, -1, -1), scene_padding.expand(CANDIDATES, -1), placements,
                                            torch.full((CANDIDATES,), t), classes, box_sizes)
        if nudge_strength and t >= NUDGE_START:
            endpoint = (placements + (1 - t) * velocity).requires_grad_()
            overhang, overlaps = placement_costs(placement_to_box(endpoint, box_sizes, classes), outline_xy, nearby_boxes)
            cost = (overhang.sum() + overlaps.sum()) / XY_SCALE
            velocity = velocity - nudge_strength * torch.autograd.grad(cost, endpoint)[0] if cost.requires_grad else velocity
        placements = placements + velocity / EULER_STEPS
    return placement_to_box(placements.detach(), box_sizes, classes)


def random_placements(object_class, box_size, outline_xy, generator):
    low, high = outline_xy.amin(0), outline_xy.amax(0)
    xy = low + torch.rand(CANDIDATES, 2, generator=generator) * (high - low)
    double_yaw = 2 * math.pi * torch.rand(CANDIDATES, 1, generator=generator)
    return placement_to_box(torch.cat([xy / XY_SCALE, double_yaw.cos(), double_yaw.sin()], 1), box_size.expand(CANDIDATES, -1), object_class.expand(CANDIDATES))


def emptiest_spot(outline_xy, boxes_on_surface, generator):
    low, high = outline_xy.amin(0), outline_xy.amax(0)
    spots_xy = low + torch.rand(256, 2, generator=generator) * (high - low)
    spots_xy = spots_xy[torch.from_numpy(PolygonPath(outline_xy.numpy()).contains_points(spots_xy.numpy()))]
    if not len(spots_xy) or not len(boxes_on_surface):
        return outline_xy.mean(0)
    free_distance = (torch.cdist(spots_xy, boxes_on_surface[:, :2]) - boxes_on_surface[:, 3:5].amin(1) / 2).amin(1)
    return spots_xy[free_distance.argmax()]


def choose_class_and_size(class_logits, surface, generator):
    surface_sides = (surface['outline_xy'].amax(0) - surface['outline_xy'].amin(0)).sort().values
    for _ in range(SIZE_TRIES):
        object_class = torch.multinomial(class_logits.softmax(-1), 1, generator=generator)
        box_size = real_size_of_class(object_class, TABLE_SOURCE[0], generator)
        if (box_size[0, :2].sort().values <= surface_sides).all():
            return object_class, box_size
    return None, None


def place_object(boxes, supports, surface, class_counts, arm, generator):
    """One attempt. Returns the new box in the table frame, or None."""
    boxes_in_surface_frame = to_surface_frame(boxes, surface)
    boxes_on_surface = boxes_in_surface_frame[supports == surface['owner']]
    covered_share = boxes_on_surface[:, 3:5].prod(1).sum().item() / surface_area(surface)
    space_is_low = 1.0 if surface['owner'] >= 0 else min(covered_share / CROWDED_SHARE, 1.0)
    if arm['nearest_context'] and len(boxes_on_surface) > NEAREST_CONTEXT:
        spot_xy = emptiest_spot(surface['outline_xy'], boxes_on_surface, generator)
        shown = (boxes_on_surface[:, :2] - spot_xy).norm(dim=1).topk(NEAREST_CONTEXT, largest=False).indices
        boxes_on_surface = boxes_on_surface[shown]
    scene, scene_padding = model.encode_scene(surface['outline_xy'][None], TABLE_SOURCE, box_to_pose(boxes_on_surface)[None],
                                              boxes_on_surface[None, :, 6].long(), torch.zeros(1, len(boxes_on_surface), dtype=torch.bool))
    class_logits = model.class_logits(scene)[0].masked_fill(~class_can_be_placed, -float('inf'))
    class_logits[STOP] = -float('inf')
    class_logits[:CLASS_COUNT] += arm['flat_bonus'] * space_is_low * IS_FLAT_CLASS - arm['variety'] * class_counts * (1 - IS_FLAT_CLASS) + arm['commonness'] * COMMONNESS
    object_class, box_size = choose_class_and_size(class_logits, surface, generator)
    if object_class is None:
        return None
    if arm['placement'] == 'random':
        candidate_boxes = random_placements(object_class, box_size, surface['outline_xy'], generator)
    else:
        candidate_boxes = flow_with_nudge(scene, scene_padding, object_class, box_size, surface['outline_xy'], boxes_in_surface_frame, arm['nudge'], generator)
    overhang, overlaps = placement_costs(candidate_boxes, surface['outline_xy'], boxes_in_surface_frame)
    worst_overlap = overlaps.amax(1)
    overhang_limit = OVERHANG_LIMIT_M if surface['owner'] < 0 else max(OVERHANG_LIMIT_M, STACK_OVERHANG_SHARE * box_size[0, :2].amin().item())
    passes = (overhang <= overhang_limit) & (worst_overlap <= OVERLAP_LIMIT_M)
    if not passes.any():
        return None
    # The first passing candidate, not the best one, so the choice follows the placement method rather than the rules.
    return to_table_frame(candidate_boxes[passes.nonzero()[0]], surface)[0]


def build_scene(outline_xy, arm, target_objects, seed):
    generator = torch.Generator().manual_seed(seed)
    boxes, supports, levels = torch.zeros(0, 8), torch.zeros(0, dtype=torch.long), []
    surfaces, class_counts, attempts = [table_surface(outline_xy)], torch.zeros(CLASS_COUNT), {'table': [0, 0], 'stack': [0, 0]}
    while len(boxes) < target_objects:
        open_surfaces = [surface for surface in surfaces if surface['failures'] < MAX_FAILURES]
        if not open_surfaces:
            break
        surface = max(open_surfaces, key=lambda s: (s['owner'] < 0, surface_area(s)))  # the table first, then the largest flat top
        new_box = place_object(boxes, supports, surface, class_counts, arm, generator)
        kind = 'table' if surface['owner'] < 0 else 'stack'
        attempts[kind][1] += 1
        if new_box is None:
            surface['failures'] += 1
            continue
        attempts[kind][0] += 1
        surface['failures'] = 0
        boxes, supports = torch.cat([boxes, new_box[None]]), torch.cat([supports, torch.tensor([surface['owner']])])
        levels.append(surface['level'])
        class_counts[new_box[6].long()] += 1
        if int(new_box[6]) in FLAT_CLASSES and new_box[3:5].amin() >= MIN_SURFACE_SIDE:
            surfaces.append(top_surface(new_box, len(boxes) - 1, surface['level'] + 1))
    return {'boxes': boxes, 'supports': supports, 'levels': levels, 'attempts': attempts, 'surfaces_left': sum(s['failures'] < MAX_FAILURES for s in surfaces)}


check_costs()


def arm_settings(placement='flow', nudge=0.0, nearest_context=True, variety=VARIETY_PENALTY, flat_bonus=FLAT_BONUS, commonness=0.0):
    return {'placement': placement, 'nudge': nudge, 'nearest_context': nearest_context, 'variety': variety, 'flat_bonus': flat_bonus, 'commonness': commonness}
