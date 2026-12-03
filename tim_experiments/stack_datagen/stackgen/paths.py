from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PARTNET = REPO.parent / 'PartNet' / 'data_v0'
DATA = REPO / 'data' / 'stackgen'
ASSETS = DATA / 'assets'
SYNTH = DATA / 'assets_synth'
SCANS = DATA / 'scans'            # user-scanned objects, ids start with 'scan_'
GEOM = DATA / 'geom'
PAIRS = DATA / 'pairs'
TOWERS = DATA / 'towers'
LOGS = DATA / 'logs'
QA = DATA / 'qa'


def asset_root(anno_id):
    """Directory holding <anno_id>.npz: synthetic fixtures, scanned objects or PartNet assets."""
    a = str(anno_id)
    return SYNTH if a.startswith('synth_') else SCANS if a.startswith('scan_') else ASSETS


def geom_root(anno_id):
    a = str(anno_id)
    return GEOM / 'synth' if a.startswith('synth_') else GEOM / 'scan' if a.startswith('scan_') else GEOM
