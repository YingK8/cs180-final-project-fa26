"""LayoutGPT baseline: fill and stack a table, with DeepSeek as the LLM.

LayoutGPT: Feng et al. 2023, arXiv 2305.15393, code
github.com/UCSB-AI/LayoutGPT (MIT). As in its run_layoutgpt_3d.py: the
nearest training tables are shown as example chat turns, one CSS-like line
per object, and the reply is parsed line by line.
Changes: tabletop instead of room, sizes in metres, an `on:` field for
stacking (z then comes from the support), openai>=1 SDK.

    cd kevin_experiments/stack_up
    python layoutgpt_baseline.py --dry-run  # print the prompt, no API call
    DEEPSEEK_API_KEY=... python layoutgpt_baseline.py --tables 4 --seeds 0
    OPENCODE_API_KEY=... python layoutgpt_baseline.py --model big-pickle \
        --base-url https://opencode.ai/zen/v1 --api-key-env OPENCODE_API_KEY

Any OpenAI-compatible API works (DeepSeek, OpenCode Zen, OpenRouter).
On Kaggle (CPU) it runs Qwen2.5-3B-Instruct with transformers instead:
    cp layoutgpt_baseline.py layoutgpt_kaggle/ && \
        kaggle kernels push -p layoutgpt_kaggle
"""

import argparse, json, math, os, re, sys, time
from pathlib import Path

ON_KAGGLE = Path('/kaggle/working').is_dir()
REPO_DIR = Path(__file__).resolve().parents[2]
# kaggle kernels output kevinseriousying/table-knn-exemplars
EXEMPLARS_PATH = (
    next(Path('/kaggle/input').rglob('knn_exemplars.json'))
    if ON_KAGGLE
    else REPO_DIR / '.kaggle-outputs/knn_exemplars/knn_exemplars.json'
)
SCENES_PATH = (
    Path('/kaggle/working/layoutgpt_scenes.json')
    if ON_KAGGLE
    else Path(__file__).parent / 'results/layoutgpt_scenes.json'
)
LOCAL_MODEL = 'Qwen/Qwen2.5-3B-Instruct'  # fits Kaggle's CPU RAM in float32
DEEPSEEK_URL = 'https://api.deepseek.com'
# LayoutGPT's temperature and stop; longer replies, as tables hold more objects
TEMPERATURE, MAX_REPLY_TOKENS, STOP_TEXT = 0.7, 4096, 'Table size:'

LINE_FORMAT = (
    'CLASS {length: ?m; width: ?m; height: ?m; left: ?m; top: ?m; '
    'orientation: ? degrees; on: ?;}'
)
LAYOUT_LINE = re.compile(
    r'^\s*(\w+)\s*\{\s*length:\s*([\d.]+)\s*m;'
    r'\s*width:\s*([\d.]+)\s*m;\s*height:\s*([\d.]+)\s*m;'
    r'\s*left:\s*(-?[\d.]+)\s*m;\s*top:\s*(-?[\d.]+)\s*m;'
    r'\s*orientation:\s*(-?[\d.]+)\s*degrees;'
    r'\s*on:\s*(table|\d+)\s*;?\s*\}'
)


def system_text(class_names):
    return (
        'You are a tabletop scene designer. Given the size of a table, '
        'write a layout of the objects on it, one object per line:\n'
        f'{LINE_FORMAT}\n'
        'length, width and height are the object size along x, y and z in '
        'metres. left and top are the object centre, measured from the left '
        '(x) and top (y) edges of the table. orientation is the turn about '
        'the vertical axis. on is "table", or the number of an earlier line '
        '(counting from 0) whose flat top the object stands on. Objects must '
        'stay on their support and must not overlap.\n'
        f'Use only these classes: {", ".join(class_names)}.'
    )


def table_size_text(extent_xy):
    return (
        f'{STOP_TEXT} length {extent_xy[0]:.2f}m, '
        f'width {extent_xy[1]:.2f}m\nLayout:'
    )


def format_layout_line(class_name, box_xyz_size_yaw, support, outline_min_xy):
    x, y, _, size_x, size_y, size_z, yaw = box_xyz_size_yaw
    return (
        f'{class_name} {{length: {size_x:.2f}m; width: {size_y:.2f}m; '
        f'height: {size_z:.2f}m; left: {x - outline_min_xy[0]:.2f}m; '
        f'top: {y - outline_min_xy[1]:.2f}m; '
        f'orientation: {round(math.degrees(yaw))} degrees; '
        f'on: {"table" if support < 0 else support};}}'
    )


def parse_layout(reply_text, outline_min_xy, class_names):
    """Boxes [x, y, z, size_x, size_y, size_z, class, yaw] in the table
    frame, the support of each (-1 = table), and lines skipped.

    `on:` counts object lines in the reply, so a skipped line also skips
    every object resting on it."""
    boxes, supports, skipped_lines, kept_index_of_line = [], [], [], {}
    object_lines = [line for line in reply_text.splitlines() if '{' in line]
    for line_number, line in enumerate(object_lines):
        match = LAYOUT_LINE.match(line)
        support_is_unknown = (
            match
            and match[8] != 'table'
            and int(match[8]) not in kept_index_of_line
        )
        if not match or match[1] not in class_names or support_is_unknown:
            skipped_lines.append(line)
            continue

        size_x, size_y, size_z, left, top = map(
            float, match.group(2, 3, 4, 5, 6)
        )
        support = (
            -1 if match[8] == 'table' else kept_index_of_line[int(match[8])]
        )
        support_top = (
            0.0 if support < 0 else boxes[support][2] + boxes[support][5] / 2
        )
        kept_index_of_line[line_number] = len(boxes)
        boxes.append(
            [
                left + outline_min_xy[0],
                top + outline_min_xy[1],
                support_top + size_z / 2,
                size_x,
                size_y,
                size_z,
                class_names.index(match[1]),
                math.radians(float(match[7])),
            ]
        )
        supports.append(support)
    return boxes, supports, skipped_lines


def build_messages(test_table, class_names):
    """LayoutGPT's chat prompt: the system text, then one user/assistant
    pair per example, farthest first, then the test table."""
    messages = [{'role': 'system', 'content': system_text(class_names)}]
    for example in (
        test_table['nearest_stack_tables'][::-1]
        + test_table['nearest_tables'][::-1]
    ):
        layout_lines = [
            format_layout_line(
                class_name, box, support, example['outline_min_xy']
            )
            for class_name, box, support in zip(
                example['classes'], example['boxes'], example['supports']
            )
        ]
        messages += [
            {'role': 'user', 'content': table_size_text(example['extent_xy'])},
            {'role': 'assistant', 'content': '\n'.join(layout_lines)},
        ]
    return messages + [
        {'role': 'user', 'content': table_size_text(test_table['extent_xy'])}
    ]


def check_round_trip():
    class_names, outline_min_xy = ['plate', 'mug'], [-0.6, -0.4]
    lines = [
        format_layout_line(
            'plate',
            [0.1, -0.2, 0.01, 0.25, 0.25, 0.02, 0.0],
            -1,
            outline_min_xy,
        ),
        format_layout_line(
            'mug',
            [0.1, -0.2, 0.07, 0.09, 0.09, 0.1, math.pi / 2],
            0,
            outline_min_xy,
        ),
        'not a layout line {',
        format_layout_line(
            'mug', [0.3, 0.0, 0.05, 0.09, 0.09, 0.1, 0.0], 2, outline_min_xy
        ),
    ]
    boxes, supports, skipped_lines = parse_layout(
        '\n'.join(lines), outline_min_xy, class_names
    )
    # the last mug rests on the unreadable line
    assert supports == [-1, 0] and len(skipped_lines) == 2, (
        supports,
        skipped_lines,
    )
    expected_mug = [0.1, -0.2, 0.07, 0.09, 0.09, 0.1, 1, math.pi / 2]
    assert all(abs(a - b) < 0.006 for a, b in zip(boxes[1], expected_mug)), (
        boxes[1]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument(
        '--tables',
        type=int,
        nargs='+',
        help='outline indexes to run (default: all in the exemplars file)',
    )
    parser.add_argument(
        '--seeds',
        type=int,
        nargs='+',
        default=[0, 1],
        help=(
            'one LLM reply per seed (the API has no seed; '
            'this is a sample number)'
        ),
    )
    parser.add_argument(
        '--backend',
        choices=['api', 'transformers'],
        default='transformers' if ON_KAGGLE else 'api',
        help='an OpenAI-compatible API, or a Hugging Face model run here',
    )
    parser.add_argument(
        '--model',
        help=f'default: deepseek-chat (api), {LOCAL_MODEL} (transformers)',
    )
    parser.add_argument('--base-url', default=DEEPSEEK_URL)
    parser.add_argument('--api-key-env', default='DEEPSEEK_API_KEY')
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='print the first prompt and stop',
    )
    args = parser.parse_args()
    check_round_trip()

    exemplars = json.loads(EXEMPLARS_PATH.read_text())
    class_names = exemplars['class_names']
    test_tables = [
        t
        for t in exemplars['test_tables']
        if args.tables is None or t['outline_index'] in args.tables
    ]
    if args.dry_run:
        for message in build_messages(test_tables[0], class_names):
            print(f'--- {message["role"]}\n{message["content"]}')
        return

    model = args.model or (
        LOCAL_MODEL if args.backend == 'transformers' else 'deepseek-chat'
    )
    if args.backend == 'transformers':
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model)
        # float32: CPUs without bfloat16 matrix units run it faster
        local_llm = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.float32
        )

        def reply_text_for(messages, seed):
            torch.manual_seed(seed)
            prompt = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors='pt',
                return_dict=True,
            )
            prompt_ids = prompt['input_ids']
            reply_ids = local_llm.generate(
                **prompt,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=1.0,
                max_new_tokens=MAX_REPLY_TOKENS,
                stop_strings=[STOP_TEXT],
                tokenizer=tokenizer,
            )
            reply_text = tokenizer.decode(
                reply_ids[0, prompt_ids.shape[1]:], skip_special_tokens=True
            )
            return reply_text.split(STOP_TEXT)[0]
    else:
        from openai import OpenAI

        client = OpenAI(
            api_key=os.environ[args.api_key_env], base_url=args.base_url
        )

        def reply_text_for(messages, seed):
            reply = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=MAX_REPLY_TOKENS,
                stop=[STOP_TEXT],
            )
            return reply.choices[0].message.content

    scenes = (
        json.loads(SCENES_PATH.read_text()) if SCENES_PATH.exists() else []
    )
    done = {(s['outline_index'], s['seed'], s['model']) for s in scenes}
    for test_table in test_tables:
        outline_index = test_table['outline_index']
        outline_min_xy = [
            min(p[i] for p in test_table['outline_xy']) for i in (0, 1)
        ]
        for seed in args.seeds:
            if (outline_index, seed, model) in done:
                print(
                    f'table {outline_index} seed {seed}: '
                    f'already in {SCENES_PATH.name}'
                )
                continue

            started = time.time()
            reply_text = reply_text_for(
                build_messages(test_table, class_names), seed
            )
            boxes, supports, skipped_lines = parse_layout(
                reply_text, outline_min_xy, class_names
            )
            scenes.append(
                {
                    'outline_index': outline_index,
                    'seed': seed,
                    'model': model,
                    'boxes': boxes,
                    'supports': supports,
                    'skipped_lines': skipped_lines,
                    'reply': reply_text,
                    'seconds': time.time() - started,
                }
            )
            SCENES_PATH.write_text(json.dumps(scenes, indent=1))
            print(
                f'table {outline_index} seed {seed}: {len(boxes)} objects, '
                f'{sum(s >= 0 for s in supports)} stacked, '
                f'{len(skipped_lines)} lines skipped, '
                f'{time.time() - started:.0f} s',
                flush=True,
            )


if __name__ == '__main__':
    sys.exit(main())
