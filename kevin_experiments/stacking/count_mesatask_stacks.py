"""Count objects resting on, or nested in, other objects in every MesaTask layout. Runs on Kaggle (the data stays there)."""
import json, math
from collections import Counter
from pathlib import Path
import numpy as np

MESATASK_DIR = Path('/tmp/mesatask')
RESTING_TOLERANCE, UPRIGHT_TOLERANCE, MIN_CLASS_COUNT = 0.03, 0.15, 30   # same filters as object_ar.ipynb
MIN_LIFT, TOP_TOLERANCE, MIN_BASE_SHARE, MIN_NESTED_SHARE = 0.015, 0.03, 0.3, 0.7
BASE_GRID = 12


def base_share_over(upper_box, lower_boxes):
    """Share of the upper object's base that is over each lower object, seen from above."""
    cell_centres = (np.arange(BASE_GRID) + 0.5) / BASE_GRID - 0.5
    base_xy = np.stack(np.meshgrid(cell_centres, cell_centres), -1).reshape(-1, 2) * upper_box[3:5]
    cos, sin = math.cos(upper_box[6]), math.sin(upper_box[6])
    base_xy = upper_box[:2] + base_xy @ np.array([[cos, sin], [-sin, cos]])
    offsets = base_xy[None] - lower_boxes[:, None, :2]
    cos, sin = np.cos(lower_boxes[:, 6])[:, None], np.sin(lower_boxes[:, 6])[:, None]
    in_lower_frame = np.stack([cos * offsets[..., 0] + sin * offsets[..., 1], -sin * offsets[..., 0] + cos * offsets[..., 1]], -1)
    return (np.abs(in_lower_frame) <= lower_boxes[:, None, 3:5] / 2).all(-1).mean(1)


def check_base_share():
    unit = np.array([0, 0, .5, 1, 1, 1, 0.])
    others = np.array([[0.5, 0, .5, 1, 1, 1, 0.], [0, 0, .5, 4, 4, 1, .7], [9, 0, .5, 1, 1, 1, 0.]])
    assert np.allclose(base_share_over(unit, others), [0.5, 1, 0])
    turned = np.array([0, 0, .5, 2, .1, 1, math.pi / 4])   # long side along +x+y
    diagonal = base_share_over(turned, np.array([[.5, .5, .5, .3, .3, 1, 0.], [.5, -.5, .5, .3, .3, 1, 0.]]))
    assert diagonal[0] > 0 and diagonal[1] == 0


def count_stacks():
    asset_categories = {uid: entry['category'].lower().replace(' ', '_') for uid, entry in json.load(open(MESATASK_DIR / 'Asset_annotation.json')).items()}
    funnel, pairs, nested_pairs, by_type, levels, tables_with_stacks = Counter(), Counter(), Counter(), Counter(), Counter(), []
    category_counts_when_resting = Counter()
    for layout_path in sorted(MESATASK_DIR.glob('Layout_info/*/*/layout.json')):
        table_type = layout_path.parent.parent.name
        funnel['layouts'] += 1
        layout = json.load(open(layout_path))
        layout_objects = layout['objects']
        funnel['objects'] += len(layout_objects)
        layout_objects = [o for o in layout_objects if o['retrieved_uid'] in asset_categories]
        funnel['objects with a category'] += len(layout_objects)
        if not layout_objects:
            continue
        categories = [asset_categories[o['retrieved_uid']] for o in layout_objects]
        quaternions = np.array([o['rotation'] for o in layout_objects], float)
        upright = (np.abs(quaternions[:, :2]) < math.sin(UPRIGHT_TOLERANCE / 2)).all(1)
        yaw = 2 * np.arctan2(quaternions[:, 2], quaternions[:, 3])
        boxes = np.concatenate([np.array([o['position'] for o in layout_objects], float) / 100,
                                np.maximum(np.array([o['size'] for o in layout_objects], float) / 100, 0.01), yaw[:, None]], 1)
        if not np.isfinite(boxes).all():
            funnel['layouts skipped: non-finite'] += 1
            continue
        bottoms, tops = boxes[:, 2] - boxes[:, 5] / 2, boxes[:, 2] + boxes[:, 5] / 2
        resting = np.abs(bottoms) <= RESTING_TOLERANCE
        funnel['upright'] += int(upright.sum())
        funnel['upright and resting on the table (what object_ar keeps, before rare classes are removed)'] += int((upright & resting).sum())
        funnel['upright, raised over 3 cm'] += int((upright & (bottoms > RESTING_TOLERANCE)).sum())
        funnel['upright, sunk over 3 cm'] += int((upright & (bottoms < -RESTING_TOLERANCE)).sum())
        funnel['tilted'] += int((~upright).sum())
        category_counts_when_resting.update(c for c, keep in zip(categories, upright & resting) if keep)
        supports = [None] * len(boxes)
        for i in range(len(boxes)):
            if bottoms[i] <= MIN_LIFT:
                continue
            shares = base_share_over(boxes[i], boxes)
            shares[i] = 0
            resting_on = (shares >= MIN_BASE_SHARE) & (np.abs(bottoms[i] - tops) < TOP_TOLERANCE) & (boxes[:, 2] < boxes[i, 2])
            inside = (shares >= MIN_NESTED_SHARE) & (bottoms[i] < tops - 0.02) & (bottoms < bottoms[i]) & ~resting_on
            kind = 'upright' if upright[i] else 'tilted'
            if resting_on.any():
                j = int(np.where(resting_on, shares, -1).argmax())
                supports[i] = (j, 'on')
                funnel[f'stacked ({kind})'] += 1
                funnel['stacked, but object_ar keeps it as if it were on the table'] += int(upright[i] and resting[i])
                pairs[(categories[i], categories[j])] += 1
                by_type[table_type] += 1
            elif inside.any():
                j = int(np.where(inside, shares, -1).argmax())
                supports[i] = (j, 'in')
                funnel[f'nested ({kind})'] += 1
                nested_pairs[(categories[i], categories[j])] += 1
            elif bottoms[i] > RESTING_TOLERANCE:
                funnel['raised with nothing under it'] += 1
        stacked = [i for i, s in enumerate(supports) if s and s[1] == 'on']
        for i in stacked:
            level, j = 1, supports[i][0]
            while supports[j] and level < 9:
                level, j = level + 1, supports[j][0]
            levels[level] += 1
        if any(supports):
            tables_with_stacks.append({'table': layout_path.parent.name, 'table_type': table_type, 'categories': categories, 'upright': upright.tolist(),
                                       'boxes': boxes.round(4).tolist(), 'supports': supports,
                                       'table_zone_xxyy': (np.array(layout['item_placement_zone'], float) / 100).round(4).tolist()})
    funnel['tables with a stacked object'] = sum(any(s and s[1] == 'on' for s in t['supports']) for t in tables_with_stacks)
    funnel['rare-class objects object_ar also drops'] = sum(n for n in category_counts_when_resting.values() if n < MIN_CLASS_COUNT)
    named = lambda counter: [[*key, count] for key, count in counter.most_common(40)]
    return {'funnel': dict(funnel), 'stacked by table type': dict(by_type), 'stack level counts': dict(levels),
            'top (object, support) pairs': named(pairs), 'top (object, container) pairs': named(nested_pairs), 'distinct stacked pairs': len(pairs)}, tables_with_stacks


if __name__ == '__main__':
    check_base_share()
    from huggingface_hub import snapshot_download
    token = next(Path('/kaggle/input').rglob('hf_token.txt')).read_text().strip()
    snapshot_download('InternRobotics/MesaTask-10K', repo_type='dataset', token=token, local_dir=MESATASK_DIR,
                      allow_patterns=['Asset_annotation.json', 'Layout_info/*/*/layout.json'])
    summary, tables_with_stacks = count_stacks()
    print(json.dumps(summary, indent=1))
    Path('/kaggle/working/mesatask_stack_counts.json').write_text(json.dumps(summary, indent=1))
    Path('/kaggle/working/mesatask_tables_with_stacks.json').write_text(json.dumps(tables_with_stacks))
