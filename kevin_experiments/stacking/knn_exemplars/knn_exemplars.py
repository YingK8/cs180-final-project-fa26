"""For each rule_stacker test table, save the nearest training tables (KNN by
table size) as examples for the LLM baseline and the KNN baseline.

Runs on Kaggle (the data stays there). Output:
/kaggle/working/knn_exemplars.json, a few hundred KB.
- 8 nearest TO-Scene training tables: the pool `nearest_training_table` in
  object_ar v5 copies from (stacked objects were removed there).
- 2 nearest MesaTask tables that have stacks, from count_mesatask_stacks.py,
  with what each object rests on.
"""

import json, math, re
from pathlib import Path
import numpy as np
import torch

SEED = 180  # the v5 split
TEST_OUTLINE_INDEXES = [4, 5, 7]  # the tables rule_stacker.ipynb compares on
NEAREST_TABLES, NEAREST_STACK_TABLES = 8, 2
RESTING_TOLERANCE = 0.03  # same as object_ar.ipynb
INPUT_DIR = Path('/kaggle/input')

tables = torch.load(next(INPUT_DIR.rglob('tables_cache.pt')))
scales = torch.load(next(INPUT_DIR.rglob('v5_scales.pt')), weights_only=True)
mesatask_tables_with_stacks = json.load(
    open(next(INPUT_DIR.rglob('mesatask_tables_with_stacks.json')))
)
CLASS_NAMES, SOURCE_NAMES = tables['class_names'], scales['source_names']
assert CLASS_NAMES == scales['class_names']

# Copied from object_ar v5 cell 10: the same training / validation split.
training_tables_by_source, validation_tables_by_source = [], []
for source, source_name in enumerate(SOURCE_NAMES):
    source_tables = (tables['table_sources'] == source).nonzero().view(-1)
    source_tables = source_tables[
        torch.randperm(
            len(source_tables), generator=torch.Generator().manual_seed(SEED)
        )
    ]
    validation_count = max(len(source_tables) // 20, 4)
    validation_tables_by_source.append(source_tables[:validation_count])
    training_tables_by_source.append(source_tables[validation_count:])

to_scene = SOURCE_NAMES.index('TO-Scene')
test_table_outlines = scales['validation_outlines'][TEST_OUTLINE_INDEXES]
test_table_ids = validation_tables_by_source[to_scene][TEST_OUTLINE_INDEXES]
assert torch.allclose(
    test_table_outlines, tables['table_outlines'][test_table_ids]
)


def table_extents(table_outlines):
    return table_outlines.amax(-2) - table_outlines.amin(-2)


def nearest_indexes(table_extents_xy, extent_xy, count):
    return (
        (table_extents_xy - extent_xy)
        .norm(dim=1)
        .topk(count, largest=False)
        .indices
    )


def to_scene_example(table_id):
    boxes = tables['object_boxes'][
        table_id, : tables['objects_per_table'][table_id]
    ]
    outline = tables['table_outlines'][table_id]
    return {
        'table_id': int(table_id),
        'outline_min_xy': outline.amin(0).tolist(),
        'extent_xy': table_extents(outline).tolist(),
        'boxes': boxes[:, [0, 1, 2, 3, 4, 5, 7]].round(decimals=4).tolist(),
        'classes': [CLASS_NAMES[int(c)] for c in boxes[:, 6]],
        'supports': [-1] * len(boxes),
    }


def category_name(stack_counter_category):
    """object_ar's category_name, applied to the stack counter's
    lower-case, underscored category."""
    return re.sub(r'\(\d+\)$', '', stack_counter_category).removesuffix(
        'factory'
    )


def stack_table_example(table):
    """A MesaTask table with stacks, centred on its placement zone, long
    side along x.

    Only objects whose support is kept, listed bottom to top, so each
    support is on an earlier line (as the LLM prompt says)."""
    boxes = np.array(table['boxes'])  # x y z size_x size_y size_z yaw
    zone_x_min, zone_x_max, zone_y_min, zone_y_max = table['table_zone_xxyy']
    boxes[:, :2] -= [
        (zone_x_min + zone_x_max) / 2,
        (zone_y_min + zone_y_max) / 2,
    ]
    extent_xy = np.array([zone_x_max - zone_x_min, zone_y_max - zone_y_min])
    if (
        extent_xy[1] > extent_xy[0]
    ):  # turn by -90 degrees, as object_ar puts the long side along x
        boxes[:, :2] = np.stack([boxes[:, 1], -boxes[:, 0]], 1)
        boxes[:, 6] -= math.pi / 2
        extent_xy = extent_xy[::-1]

    classes = [category_name(c) for c in table['categories']]
    is_kept, kept_bottom_to_top = np.zeros(len(boxes), bool), []
    for i in np.argsort(
        boxes[:, 2], kind='stable'
    ):  # supports are always lower, so they are decided first
        support = table['supports'][i]
        on_table = (
            support is None
            and abs(boxes[i, 2] - boxes[i, 5] / 2) <= RESTING_TOLERANCE
        )
        on_kept_object = (
            support is not None and support[1] == 'on' and is_kept[support[0]]
        )
        is_kept[i] = (
            table['upright'][i]
            and classes[i] in CLASS_NAMES
            and (on_table or on_kept_object)
        )
        if is_kept[i]:
            kept_bottom_to_top.append(int(i))

    line_of_object = {i: line for line, i in enumerate(kept_bottom_to_top)}
    supports = [
        line_of_object[table['supports'][i][0]] if table['supports'][i] else -1
        for i in kept_bottom_to_top
    ]
    assert all(support < line for line, support in enumerate(supports)), (
        table['table'],
        supports,
    )
    return {
        'table_id': table['table'],
        'outline_min_xy': (-extent_xy / 2).tolist(),
        'extent_xy': extent_xy.tolist(),
        'boxes': boxes[kept_bottom_to_top].round(4).tolist(),
        'classes': [classes[i] for i in kept_bottom_to_top],
        'supports': supports,
    }


stack_examples = [
    example
    for example in map(stack_table_example, mesatask_tables_with_stacks)
    if max(example['supports'], default=-1) >= 0
]
stack_example_extents = torch.tensor(
    [example['extent_xy'] for example in stack_examples]
)
print(
    f'{len(stack_examples)} of {len(mesatask_tables_with_stacks)} '
    'MesaTask stack tables keep at least one stacked object'
)

training_table_ids = training_tables_by_source[to_scene]
training_table_extents = table_extents(
    tables['table_outlines'][training_table_ids]
)
test_tables = []
for outline_index, outline in zip(TEST_OUTLINE_INDEXES, test_table_outlines):
    extent = table_extents(outline)
    nearest_ids = training_table_ids[
        nearest_indexes(training_table_extents, extent, NEAREST_TABLES)
    ]
    nearest_stack = nearest_indexes(
        stack_example_extents, extent, NEAREST_STACK_TABLES
    )
    test_tables.append(
        {
            'outline_index': outline_index,
            'outline_xy': outline.tolist(),
            'extent_xy': extent.tolist(),
            'nearest_tables': [to_scene_example(i) for i in nearest_ids],
            'nearest_stack_tables': [stack_examples[i] for i in nearest_stack],
        }
    )

    nearest_sizes = [
        [round(x, 2) for x in table['extent_xy']]
        for table in test_tables[-1]['nearest_tables']
    ]
    print(
        outline_index,
        [round(x, 2) for x in extent.tolist()],
        'nearest sizes:',
        nearest_sizes,
    )

exemplars = {'class_names': CLASS_NAMES, 'test_tables': test_tables}
Path('/kaggle/working/knn_exemplars.json').write_text(json.dumps(exemplars))
