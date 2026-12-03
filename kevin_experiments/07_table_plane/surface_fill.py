"""Fill scanned flat surfaces with objects from the v5 table model and draw them into the camera picture.

    python kevin_experiments/07_table_plane/surface_fill.py v5_scales.pt   # once: build live_assets.pt

v5_scales.pt is the small output of the private Kaggle kernel table-ar-v5-scales: class names, scales and a sample of real object sizes.
"""
import ast, json, math, sys
from pathlib import Path

import numpy as np
import torch
from matplotlib.path import Path as PolygonPath
from scipy.spatial import ConvexHull, QhullError

HERE = Path(__file__).parent
OBJECT_AR = HERE.parent / 'object_ar'
ASSETS_PATH = HERE / 'live_assets.pt'
CLOUDS_PER_CLASS, CLOUD_POINTS = 8, 256
MAX_OBJECTS_PER_SURFACE = 10
MIN_SURFACE_AREA = 0.08       # m2
MIN_COVERAGE = 0.5            # share of the outline that has depth points; floor seen around a table leaves a big hole
COVERAGE_CELL = 0.04          # m
MAX_DROP = 0.4                # m; anything further below the clearest surface is taken to be the floor
MIN_UPWARD = 0.1              # how far a surface must face up; walls face sideways
SAME_TABLE_SIZE_CHANGE = 0.15  # tracking ignores frames where the table's size is off by more than this
POSE_SMOOTHING = 0.5          # share of each new pose that is used; lower is steadier but slower

MODEL_NAMES = ('rotate_2d long_side_along_x fit_boxes_to_pointclouds table_outline_of box_to_pose normalised_log_size box_to_placement '
               'placement_to_box real_size_of_class box_footprint_corners fourier_features pose_features flow_time_features TableModel '
               'footprint_overlap_area overlap_fraction placement_violation placement_density pick_candidate integrate_placement generate_table '
               'OUTLINE_POINT_FEATURES').split()


def load_from_object_ar(namespace):
    """Run only the named functions of object_ar.ipynb, so the demo always uses the notebook's own model code."""
    found = set()
    for cell in json.loads((OBJECT_AR / 'object_ar.ipynb').read_text())['cells']:
        if cell['cell_type'] != 'code':
            continue
        for statement in ast.parse(''.join(cell['source'])).body:
            names = {getattr(statement, 'name', None)}
            if isinstance(statement, ast.Assign):
                names = {name.id for target in statement.targets for name in ast.walk(target) if isinstance(name, ast.Name)}
            if names & set(MODEL_NAMES):
                found |= names
                exec(compile(ast.Module([statement], []), 'object_ar.ipynb', 'exec'), namespace)
    missing = set(MODEL_NAMES) - found
    if missing:
        raise RuntimeError(f'object_ar.ipynb no longer defines {sorted(missing)}')


def build_assets(scales_path):
    assets = torch.load(scales_path, weights_only=True)
    tools = {'torch': torch, 'math': math, 'np': np, 'nn': torch.nn, 'YAW_STEPS': 90, 'CANDIDATE_PLACEMENTS': 8}
    load_from_object_ar(tools)
    parsed_scans = torch.load(OBJECT_AR / 'results/objects_full_cache.pt', weights_only=True)
    to_scene_names = ('bag bottle bowl camera can cap clock keyboard display earphone jar knife lamp laptop microphone microwave '
                      'mug printer remote_control phone alarm book cake calculator candle charger chessboard coffee_machine comb '
                      'cutting_board dishes doll eraser eye_glasses file_box fork fruit globe hat mirror notebook pencil plant '
                      'plate radio ruler saucepan spoon tea_pot toaster vase vegetables').split()
    scan_classes = parsed_scans['bank_obj'][:, 6].long()
    torch.manual_seed(0)
    assets['object_clouds'] = {}
    for class_index, class_name in enumerate(to_scene_names):
        rows = (scan_classes == class_index).nonzero().view(-1)
        rows = rows[torch.randperm(len(rows))[:CLOUDS_PER_CLASS]]
        if class_name not in assets['class_names'] or not len(rows):
            continue
        scan_boxes = parsed_scans['bank_obj'][rows]
        clouds = parsed_scans['bank'][rows].float() * scan_boxes[:, None, 3:6] + scan_boxes[:, None, :3]
        boxes, yaws = tools['fit_boxes_to_pointclouds'](clouds)
        upright_xy = tools['rotate_2d'](clouds[..., :2] - boxes[:, None, :2], -yaws[:, None].expand(clouds.shape[:2]))
        in_unit_box = torch.cat([upright_xy, clouds[..., 2:] - boxes[:, None, 2:3]], -1) / boxes[:, None, 3:6].clamp_min(0.01)
        assets['object_clouds'][assets['class_names'].index(class_name)] = in_unit_box.half()
    torch.save(assets, ASSETS_PATH)
    print(f'wrote {ASSETS_PATH} ({ASSETS_PATH.stat().st_size / 1e6:.1f} MB), point clouds for {len(assets["object_clouds"])} classes')


def surface_frame(rectangle, normal):
    """Surface coordinates: x along the long side, z out of the surface, origin at the rectangle's centre. Columns are axes in camera coordinates."""
    sides = rectangle[1] - rectangle[0], rectangle[2] - rectangle[1]
    long_side = max(sides, key=np.linalg.norm)
    x_axis = long_side / np.linalg.norm(long_side)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = np.stack([x_axis, np.cross(normal, x_axis), normal], 1), rectangle.mean(0)
    return pose


def find_surfaces(detect_table, depth_points, surface_count, up_in_camera=(0.0, -1.0, 0.0)):
    """The largest upward-facing flat surfaces, biggest first. Walls are removed from the points but not returned."""
    surfaces, remaining_points = [], depth_points
    for found_order in range(2 * surface_count + 2):
        if len(remaining_points) < 400:
            break
        try:
            table = detect_table(remaining_points)
        except (SystemExit, QhullError, ValueError):
            break
        pose = surface_frame(table['rect'], table['normal'])
        on_surface_xy = (remaining_points[table['inliers']] - pose[:3, 3]) @ pose[:3, :2]
        coverage = len(np.unique(np.floor(on_surface_xy / COVERAGE_CELL), axis=0)) * COVERAGE_CELL ** 2 / table['area']
        if table['area'] >= MIN_SURFACE_AREA and coverage >= MIN_COVERAGE and table['normal'] @ np.asarray(up_in_camera) >= MIN_UPWARD:
            outline_xy = ((table['polygon'] - pose[:3, 3]) @ pose[:3, :2]).astype(np.float32)
            surfaces.append({'found_order': found_order, 'pose': pose, 'outline_xy': outline_xy, 'area': float(table['area']), 'size_m': [float(s) for s in table['size']]})
        remaining_points = remaining_points[~table['inliers']]
    if surfaces:
        clearest = surfaces[0]['pose']
        surfaces = [surface for surface in surfaces if (clearest[:3, 3] - surface['pose'][:3, 3]) @ clearest[:3, 2] <= MAX_DROP]
    return sorted(surfaces, key=lambda surface: -surface['area'])[:surface_count]


class SurfaceFiller:
    def __init__(self):
        if not ASSETS_PATH.exists():
            raise SystemExit(f'{ASSETS_PATH} is missing. Build it with: python {Path(__file__).name} v5_scales.pt')
        assets = torch.load(ASSETS_PATH, weights_only=True)
        self.class_names, self.object_clouds = assets['class_names'], assets['object_clouds']
        names = self.model_names = {'torch': torch, 'nn': torch.nn, 'math': math, 'np': np, 'ConvexHull': ConvexHull, 'PolygonPath': PolygonPath,
                                    'device': torch.device('cpu'), 'OUTLINE_POINTS': 64, 'MAX_TABLE_OBJECTS': MAX_OBJECTS_PER_SURFACE, 'YAW_STEPS': 90,
                                    'EULER_STEPS': 50, 'CANDIDATE_PLACEMENTS': 8, 'SOURCE_NAMES': assets['source_names'],
                                    'CLASS_COUNT': len(self.class_names), 'STOP': len(self.class_names)}
        names.update({name: assets[name] for name in ('XY_SCALE', 'Z_MEAN', 'Z_STD', 'LOG_SIZE_MEAN', 'LOG_SIZE_STD', 'size_bank_boxes',
                                                      'size_bank_sources', 'class_can_be_placed')})
        load_from_object_ar(names)
        # Only classes with a saved point cloud, plus STOP, so everything placed can be drawn.
        drawable = torch.tensor([i in self.object_clouds for i in range(len(self.class_names))] + [True])
        names['class_can_be_placed'] = names['class_can_be_placed'] & drawable
        self.model = names['TableModel']()
        self.model.load_state_dict(torch.load(OBJECT_AR / 'runs/v5/table_model.pt', map_location='cpu', weights_only=True))
        self.model.eval()

    def fill(self, surface, seed):
        """Objects for one surface: their coloured points in surface coordinates, and their names."""
        names = self.model_names
        corners = torch.tensor(surface['outline_xy'])
        outline = names['table_outline_of'](torch.cat([corners, torch.zeros(len(corners), 1)], 1))
        names['tables'] = {'table_outlines': outline[None]}
        names['table_tensors'] = {'table_outlines': outline[None], 'table_sources': torch.zeros(1, dtype=torch.long)}
        boxes = names['generate_table'](self.model, 0, seed=seed)
        cloud_picker = torch.Generator().manual_seed(seed)
        object_points = []
        for box in boxes:
            clouds = self.object_clouds[int(box[6])]
            cloud = clouds[torch.randint(len(clouds), (1,), generator=cloud_picker).item()].float() * box[3:6]
            xy = names['rotate_2d'](cloud[:, :2], box[7].expand(len(cloud))) + box[:2]
            object_points.append(torch.cat([xy, cloud[:, 2:] + box[5] / 2], 1).numpy())  # standing on the surface
        return object_points, [self.class_names[int(box[6])] for box in boxes]


class ScannedScene:
    """Filled surfaces from one scan, drawn into later frames by following the clearest one."""

    def __init__(self, filler, surfaces, seed=0):
        self.anchor = min(surfaces, key=lambda surface: surface['found_order'])  # the live view finds planes in the same order
        self.anchor_in_scan = self.anchor_now = self.anchor['pose']
        self.points, self.object_ids, self.names = [], [], []
        for surface_index, surface in enumerate(surfaces):
            object_points, names = filler.fill(surface, seed + surface_index)
            for points in object_points:
                self.object_ids.append(np.full(len(points), len(self.object_ids)))
                self.points.append(points @ surface['pose'][:3, :3].T + surface['pose'][:3, 3])
            self.names += names
        self.points = np.concatenate(self.points) if self.points else np.zeros((0, 3))
        self.object_ids = np.concatenate(self.object_ids) if self.object_ids else np.zeros(0, int)

    def follow(self, table):
        """Update the anchor from this frame's clearest plane. Returns whether the frame was trusted."""
        if 'rect' not in table or any(abs(now / scanned - 1) > SAME_TABLE_SIZE_CHANGE
                                      for now, scanned in zip(table['size'], self.anchor['size_m'])):
            return False
        pose = surface_frame(table['rect'], table['normal'])
        quarter_turns = [pose.copy() for _ in range(4)]  # a rectangle looks the same after a half turn, a square after a quarter turn
        nearly_square = self.anchor['size_m'][1] / self.anchor['size_m'][0] > 0.85
        for turns, candidate in enumerate(quarter_turns):
            cos, sin = [(1, 0), (0, 1), (-1, 0), (0, -1)][turns]
            candidate[:3, :3] = pose[:3, :3] @ np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
        choices = quarter_turns if nearly_square else quarter_turns[::2]
        nearest = max(choices, key=lambda candidate: np.trace(candidate[:3, :3].T @ self.anchor_now[:3, :3]))
        blended = (1 - POSE_SMOOTHING) * self.anchor_now + POSE_SMOOTHING * nearest
        left, _, right = np.linalg.svd(blended[:3, :3])
        blended[:3, :3] = left @ np.diag([1, 1, np.linalg.det(left @ right)]) @ right
        self.anchor_now = blended
        return True

    def points_now(self):
        motion = self.anchor_now @ np.linalg.inv(self.anchor_in_scan)
        return self.points @ motion[:3, :3].T + motion[:3, 3]

    def draw_list(self, camera_matrix):
        """Far points first: [pixel x, pixel y, radius in pixels, object number] per point."""
        points = self.points_now()
        in_front = points[:, 2] > 0.1
        points, object_ids = points[in_front], self.object_ids[in_front]
        far_first = np.argsort(-points[:, 2])
        points, object_ids = points[far_first], object_ids[far_first]
        pixels = (points @ camera_matrix.T)[:, :2] / points[:, 2:]
        radius = 0.006 * camera_matrix[0, 0] / points[:, 2]  # points cover about 12 mm
        return np.column_stack([pixels, radius, object_ids]).round(1).tolist()


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    build_assets(sys.argv[1])
