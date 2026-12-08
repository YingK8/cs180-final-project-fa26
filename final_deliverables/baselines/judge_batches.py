"""Hand rendered scenes to the LLM judge without telling it the method, and file its scores.

  pack <work_dir> <round>   every rendered scene not yet in judge/ -> <work_dir>/<round>_batch_<k>/ with
                            s<number>_front.png, s<number>_perspective.png and scenes.json (scene, prompt).
                            Scenes of all methods are shuffled together; judge/key_<round>.json keeps the mapping.
  unpack <work_dir> <round> each batch's scores.json (written by the judge) -> judge/<method>__<prompt id>.json

The judge is a Claude Opus 5.5 subagent per batch, given judge_prompt.md and the batch folder.
"""
import json
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = {p['id']: p['prompt'] for p in json.loads((HERE / 'prompts.json').read_text())}
BATCH = 6


def pack(work_dir, round_name):
    work_dir = Path(work_dir)
    (HERE / 'judge').mkdir(exist_ok=True)
    names = sorted(p.name.removesuffix('_front.png') for p in (HERE / 'renders').glob('*_front.png'))
    names = [n for n in names if not (HERE / 'judge' / f'{n}.json').exists()]
    random.Random(round_name).shuffle(names)
    key = {f'{round_name}{i:03d}': name for i, name in enumerate(names)}
    (HERE / 'judge' / f'key_{round_name}.json').write_text(json.dumps(key, indent=1))
    ids = list(key)
    for k in range(0, len(ids), BATCH):
        folder = work_dir / f'{round_name}_batch_{k // BATCH:02d}'
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for scene in ids[k:k + BATCH]:
            method, prompt_id = key[scene].split('__')
            for view in ('front', 'perspective'):
                shutil.copy(HERE / 'renders' / f'{key[scene]}_{view}.png', folder / f'{scene}_{view}.png')
            rows.append(dict(scene=scene, prompt=None if method == 'tabletopgen' else PROMPTS[prompt_id]))
        (folder / 'scenes.json').write_text(json.dumps(rows, indent=1))
    print(len(ids), 'scenes in', -(-len(ids) // BATCH), 'batches')


def unpack(work_dir, round_name):
    key = json.loads((HERE / 'judge' / f'key_{round_name}.json').read_text())
    filed = 0
    for path in sorted(Path(work_dir).glob(f'{round_name}_batch_*/scores.json')):
        for row in json.loads(path.read_text()):
            for k in ('OQR', 'LCR', 'PP'):
                assert row[k] in range(1, 8), (path, row)
            assert row['CwT'] is None or row['CwT'] in range(1, 8), (path, row)
            (HERE / 'judge' / f'{key[row["scene"]]}.json').write_text(json.dumps(dict(row, judge='claude-opus-5-5', round=round_name), indent=1))
            filed += 1
    print(filed, 'of', len(key), 'scenes filed')


if __name__ == '__main__':
    {'pack': pack, 'unpack': unpack}[sys.argv[1]](*sys.argv[2:])
