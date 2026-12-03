from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PARTNET = REPO.parent / 'PartNet' / 'data_v0'
DATA = REPO / 'data' / 'stackgen'
ASSETS = DATA / 'assets'
SYNTH = DATA / 'assets_synth'
GEOM = DATA / 'geom'
PAIRS = DATA / 'pairs'
TOWERS = DATA / 'towers'
LOGS = DATA / 'logs'
QA = DATA / 'qa'
