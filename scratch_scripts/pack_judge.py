"""36 scenes (18 tables x 2 methods) -> 6 shuffled batches of two views each for the blind judge, and key.json."""
import json, random
from pathlib import Path
from PIL import Image
S = Path(__file__).parent
frames, out = S / 'frames18', S / 'judge18'
names = [f'{m}__scene_{n}' for m in ('ours', 'tabletopgen') for n in range(1, 19)]
random.Random('regenerated').shuffle(names)
key = {f's{i:02d}': name for i, name in enumerate(names)}
def flat(path, to):
    picture = Image.open(path).convert('RGBA')
    white = Image.new('RGBA', picture.size, 'white'); white.alpha_composite(picture); white.convert('RGB').save(to)
for i, (scene, name) in enumerate(key.items()):
    folder = out / f'batch_{i // 6}'; folder.mkdir(parents=True, exist_ok=True)
    build, spin = sorted((frames / name / 'build').glob('*.png')), sorted((frames / name / 'spin').glob('*.png'))
    flat(build[-1], folder / f'{scene}_view1.png'); flat(spin[len(spin) // 4], folder / f'{scene}_view2.png')
(out / 'key.json').write_text(json.dumps(key, indent=1)); print(len(key))
