"""Kevin's trained stacking model (kevin_experiments/stack_up, run t_weighted_strong), ported from its training notebook.

The network and the box conventions are copied from runs/t_weighted_strong/notebook.ipynb so the saved weights load as they
are. Boxes are rows of 8 numbers in the table's frame (x along the table's long side, z up, the table top at z = 0, metres):

    x, y, z (centre), size_x, size_y, size_z, class, yaw

The model has three learned parts used here: the type picker (`class_logits`), the support picker (`support_logits`) and
the flow-matching placement (`placement_velocity`). Sizes come from a bank of real objects (assets/size_bank.pt).
"""
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

ASSETS = Path(__file__).resolve().parents[2] / 'assets'

SOURCE_NAMES = ['TO-Scene', 'InternScenes scans', 'InternScenes generated', 'MesaTask']
TABLE_TYPES = ['bathroom_vanity', 'coffee_table', 'dining_table', 'dressing_table', 'kitchen_counter', 'office_table', 'unknown']
OUTLINE_POINTS = 64
EULER_STEPS = 50
TABLE = -1  # support index of an object that rests on the table
OUTLINE_POINT_FEATURES, POSE_FEATURES, PLACEMENT_FEATURES = 2 * 13, 3 * 13 + 5, 2 * 13 + 2


def rotate_2d(vectors_xy, angles):
    cos, sin = angles.cos(), angles.sin()
    return torch.stack([cos * vectors_xy[..., 0] - sin * vectors_xy[..., 1], sin * vectors_xy[..., 0] + cos * vectors_xy[..., 1]], -1)


def fourier_features(x, bands=6):
    angles = x[..., None] * (0.5 * 2.0 ** torch.arange(bands, device=x.device))
    return torch.cat([x, angles.sin().flatten(-2), angles.cos().flatten(-2)], -1)


def pose_features(poses):
    return torch.cat([fourier_features(poses[..., :3]), poses[..., 3:]], -1)


def flow_time_features(t, size=64):
    frequencies = torch.exp(-math.log(1000) * torch.arange(size // 2, device=t.device) / (size // 2))
    angles = 1000 * t[:, None] * frequencies
    return torch.cat([angles.sin(), angles.cos()], -1)


def box_footprint_corners(boxes):
    unit_square_corners = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], device=boxes.device) / 2
    return boxes[..., None, :2] + rotate_2d(unit_square_corners * boxes[..., None, 3:5], boxes[..., 7:8].expand(*boxes.shape[:-1], 4))


def outline_points(polygon_xy):
    """OUTLINE_POINTS points evenly spaced along a closed polygon's perimeter (the model's table input)."""
    polygon = torch.as_tensor(polygon_xy, dtype=torch.float32)
    edges = polygon.roll(-1, 0) - polygon
    corner_distance = torch.cat([torch.zeros(1), edges.norm(dim=1).cumsum(0)])
    point_distance = torch.arange(OUTLINE_POINTS) * (corner_distance[-1] / OUTLINE_POINTS)
    edge = (torch.searchsorted(corner_distance, point_distance, right=True) - 1).clamp(max=len(polygon) - 1)
    along = (point_distance - corner_distance[edge]) / (corner_distance[edge + 1] - corner_distance[edge]).clamp_min(1e-9)
    return polygon[edge] + edges[edge] * along[:, None]


@dataclass
class Scales:
    """Normalisation constants of the trained run."""
    XY_SCALE: float
    Z_MEAN: float
    Z_STD: float
    LOG_SIZE_MEAN: torch.Tensor
    LOG_SIZE_STD: torch.Tensor

    def box_to_pose(self, boxes):
        double_yaw = 2 * boxes[..., 7:8]
        return torch.cat([boxes[..., :2] / self.XY_SCALE, (boxes[..., 2:3] - self.Z_MEAN) / self.Z_STD,
                          self.normalised_log_size(boxes[..., 3:6]), double_yaw.cos(), double_yaw.sin()], -1)

    def normalised_log_size(self, box_sizes):
        return (box_sizes.log() - self.LOG_SIZE_MEAN) / self.LOG_SIZE_STD

    def placement_to_box(self, placements, box_sizes, classes, anchors):
        box_yaw = torch.atan2(placements[..., 3:4], placements[..., 2:3]) / 2
        return torch.cat([placements[..., :2] * self.XY_SCALE + anchors[..., :2], anchors[..., 2:3] + box_sizes[..., 2:3] / 2,
                          box_sizes, classes[..., None].float(), box_yaw], -1)


class StackTableModel(nn.Module):
    def __init__(self, scales, class_count, width=256, heads=8, encoder_layers=6, decoder_layers=4):
        super().__init__()
        self.scales = scales
        self.outline_point_input = nn.Linear(OUTLINE_POINT_FEATURES, width)
        self.source_embedding = nn.Embedding(len(SOURCE_NAMES), width)
        self.table_type_embedding = nn.Embedding(len(TABLE_TYPES), width)
        self.placed_object_input = nn.Linear(POSE_FEATURES, width)
        self.class_embedding = nn.Embedding(class_count, width)
        self.next_object_query = nn.Parameter(torch.zeros(width))
        encoder_layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.scene_encoder = nn.TransformerEncoder(encoder_layer, encoder_layers, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.class_head = nn.Linear(width, class_count + 1)
        self.support_query = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.support_key = nn.Linear(width, width)
        self.table_support = nn.Parameter(torch.zeros(width))
        self.support_input = nn.Linear(width, width)
        self.noisy_placement_input = nn.Linear(PLACEMENT_FEATURES, width)
        self.box_size_input = nn.Linear(3, width)
        self.flow_time_input = nn.Sequential(nn.Linear(64, width), nn.GELU(), nn.Linear(width, width))
        decoder_layer = nn.TransformerDecoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.pose_decoder = nn.TransformerDecoder(decoder_layer, decoder_layers, norm=nn.LayerNorm(width))
        self.velocity_head = nn.Linear(width, 4)

    def encode_scene(self, table_outlines, table_sources, table_types, placed_poses, placed_classes, placed_padding):
        outline_tokens = self.outline_point_input(fourier_features(table_outlines / self.scales.XY_SCALE))
        source_token = self.source_embedding(table_sources)[:, None]
        type_token = self.table_type_embedding(table_types)[:, None]
        placed_tokens = self.placed_object_input(pose_features(placed_poses)) + self.class_embedding(placed_classes)
        query_token = self.next_object_query.expand(len(outline_tokens), 1, -1)
        scene_tokens = torch.cat([outline_tokens, source_token, type_token, placed_tokens, query_token], 1)
        never_padded = torch.zeros(len(scene_tokens), outline_tokens.shape[1] + 2, dtype=torch.bool, device=scene_tokens.device)
        scene_padding = torch.cat([never_padded, placed_padding, never_padded[:, :1]], 1)
        scene = self.scene_encoder(scene_tokens, src_key_padding_mask=scene_padding)
        first_placed = outline_tokens.shape[1] + 2
        return scene, scene_padding, torch.cat([self.table_support.to(scene.dtype).expand(len(scene), 1, -1), scene[:, first_placed:-1]], 1)

    def class_logits(self, scene):
        return self.class_head(scene[:, -1])

    def support_logits(self, scene, support_tokens, placed_padding, classes, box_sizes):
        """Column 0 is the table, column i + 1 is placed object i."""
        query = self.support_query(scene[:, -1] + self.class_embedding(classes) + self.box_size_input(self.scales.normalised_log_size(box_sizes)))
        logits = (self.support_key(support_tokens) * query[:, None]).sum(-1).float() / math.sqrt(query.shape[-1])
        never_padded = torch.zeros(len(logits), 1, dtype=torch.bool, device=logits.device)
        return logits.masked_fill(torch.cat([never_padded, placed_padding], 1), -1e9)

    def placement_velocity(self, scene, scene_padding, chosen_support_tokens, noisy_placements, t, classes, box_sizes):
        noisy_placement_features = torch.cat([fourier_features(noisy_placements[..., :2]), noisy_placements[..., 2:]], -1)
        query_token = (self.noisy_placement_input(noisy_placement_features) + self.box_size_input(self.scales.normalised_log_size(box_sizes))
                       + self.flow_time_input(flow_time_features(t)) + self.class_embedding(classes) + self.support_input(chosen_support_tokens))
        return self.velocity_head(self.pose_decoder(query_token[:, None], scene, memory_key_padding_mask=scene_padding)[:, 0])


@dataclass
class SizeBank:
    """Sizes of real objects, per class (from v5_scales.pt, the bank Kevin's generation draws from)."""
    boxes: torch.Tensor     # (n, 8) real boxes; columns 3:6 are sizes, 6 is the class
    sources: torch.Tensor   # (n,) dataset of each row

    def sizes_of(self, class_index, source):
        rows = self.boxes[:, 6].long() == class_index
        same_source = rows & (self.sources == source)
        return self.boxes[same_source if same_source.any() else rows, 3:6]


@dataclass
class Loaded:
    model: StackTableModel
    class_names: list
    bank: SizeBank


def load(device='cpu'):
    scales_file = torch.load(ASSETS / 'stack_table_scales.pt', map_location='cpu', weights_only=False)
    bank_file = torch.load(ASSETS / 'size_bank.pt', map_location='cpu', weights_only=False)
    class_names = list(scales_file['class_names'])
    if list(bank_file['class_names']) != class_names or list(bank_file['source_names']) != SOURCE_NAMES:
        raise ValueError('size_bank.pt and stack_table_scales.pt disagree on class or dataset names')
    scales = Scales(scales_file['XY_SCALE'], scales_file['Z_MEAN'], scales_file['Z_STD'],
                    scales_file['LOG_SIZE_MEAN'].to(device), scales_file['LOG_SIZE_STD'].to(device))
    model = StackTableModel(scales, len(class_names)).to(device)
    model.load_state_dict(torch.load(ASSETS / 'stack_table_model.pt', map_location=device, weights_only=True))
    model.eval()
    return Loaded(model, class_names, SizeBank(bank_file['size_bank_boxes'].float(), bank_file['size_bank_sources'].long()))
