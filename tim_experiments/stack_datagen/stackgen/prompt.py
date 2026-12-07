"""Natural-language front end: a sentence -> target silhouette (side view) + structured build request.

    python -m stackgen.prompt "a stick bug made of chairs and lamps" [--seed 0] [--simplify] [--no-llm]

Writes <out>/<slug>/target.png (mask, black material on white, ground = bottom edge), candidates.png
(contact sheet, chosen one boxed in red) and request.json (build request, buildability, models, seeds).
Relative --out paths are resolved against the repository root (default: data/stackgen/targets).

Pipeline
  1. parse:    sentence -> {subject, objective, categories, counts, height_m, notes}. Local instruct LLM
               (Qwen2.5-3B-Instruct, greedy) with a strict JSON prompt, validated against the PartNet
               category list; deterministic keyword parser as fallback (and for --no-llm).
  2. generate: SDXL-Turbo, n candidates, seeds seed*1000+i, fixed silhouette prompt template.
  3. clean:    threshold -> drop ground band / ground pad -> keep main component -> fill small holes ->
               snap near-ground feet -> crop with the lowest point on the bottom edge.
  4. choose:   score = 100*CLIP(mask, "a black silhouette of <subject>") - penalties (see score_candidate).
  5. report:   buildability (support, thinnest feature, ground contacts, centre of mass over base);
               simplify() thickens thin features and drops floating bits.

Mask convention everywhere in this module: bool array (H, W), row 0 = top, last row = ground.
"""
from __future__ import annotations

import argparse
import difflib
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .paths import DATA, REPO

MODELS_DIR = DATA / 'models'
os.environ['HF_HOME'] = str(MODELS_DIR)          # keep every download out of the home directory
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
TARGETS_DIR = DATA / 'targets'

T2I_MODEL = 'stabilityai/sdxl-turbo'
CLIP_MODEL = 'openai/clip-vit-large-patch14'   # the only OpenAI CLIP repo that ships safetensors
LLM_MODEL = 'Qwen/Qwen2.5-3B-Instruct'

CATEGORIES = ['Bag', 'Bed', 'Bottle', 'Bowl', 'Chair', 'Clock', 'Dishwasher', 'Display', 'Door', 'Earphone',
              'Faucet', 'Hat', 'Keyboard', 'Knife', 'Lamp', 'Laptop', 'Microwave', 'Mug', 'Refrigerator',
              'Scissors', 'StorageFurniture', 'Table', 'TrashCan', 'Vase']

SILHOUETTE_TEMPLATE = ('a solid black silhouette of {subject}, side view, full body, standing, centered, '
                       'black shape on plain white background, flat vector icon, no shadow, high contrast')
GENERIC_PERSON = 'a person standing'

# ---------------------------------------------------------------------------------------------------
# 1. request parsing

# single words (lower case, singular) -> category
WORD2CAT = {
    'bag': 'Bag', 'handbag': 'Bag', 'purse': 'Bag', 'backpack': 'Bag', 'suitcase': 'Bag', 'luggage': 'Bag',
    'tote': 'Bag', 'satchel': 'Bag',
    'bed': 'Bed', 'mattress': 'Bed', 'bunk': 'Bed', 'crib': 'Bed', 'cot': 'Bed',
    'bottle': 'Bottle', 'flask': 'Bottle', 'jug': 'Bottle',
    'bowl': 'Bowl', 'basin': 'Bowl',
    'chair': 'Chair', 'stool': 'Chair', 'armchair': 'Chair', 'seat': 'Chair', 'sofa': 'Chair', 'couch': 'Chair',
    'bench': 'Chair', 'recliner': 'Chair',
    'clock': 'Clock', 'watch': 'Clock',
    'dishwasher': 'Dishwasher',
    'display': 'Display', 'monitor': 'Display', 'screen': 'Display', 'tv': 'Display', 'television': 'Display',
    'door': 'Door', 'gate': 'Door',
    'earphone': 'Earphone', 'headphone': 'Earphone', 'headset': 'Earphone', 'earbud': 'Earphone',
    'faucet': 'Faucet', 'tap': 'Faucet', 'spigot': 'Faucet',
    'hat': 'Hat', 'cap': 'Hat', 'helmet': 'Hat', 'beanie': 'Hat',
    'keyboard': 'Keyboard',
    'knife': 'Knife', 'knive': 'Knife', 'blade': 'Knife', 'dagger': 'Knife', 'cleaver': 'Knife',
    'lamp': 'Lamp', 'light': 'Lamp', 'lantern': 'Lamp', 'lampshade': 'Lamp',
    'laptop': 'Laptop', 'notebook': 'Laptop', 'computer': 'Laptop',
    'microwave': 'Microwave', 'oven': 'Microwave',
    'mug': 'Mug', 'cup': 'Mug', 'teacup': 'Mug',
    'refrigerator': 'Refrigerator', 'fridge': 'Refrigerator', 'freezer': 'Refrigerator',
    'scissor': 'Scissors', 'scissors': 'Scissors', 'shear': 'Scissors',
    'cabinet': 'StorageFurniture', 'drawer': 'StorageFurniture', 'dresser': 'StorageFurniture',
    'shelf': 'StorageFurniture', 'shelve': 'StorageFurniture', 'bookshelf': 'StorageFurniture',
    'bookcase': 'StorageFurniture', 'wardrobe': 'StorageFurniture', 'cupboard': 'StorageFurniture',
    'storage': 'StorageFurniture', 'closet': 'StorageFurniture', 'nightstand': 'StorageFurniture',
    'table': 'Table', 'desk': 'Table',
    'trashcan': 'TrashCan', 'trash': 'TrashCan', 'bin': 'TrashCan', 'garbage': 'TrashCan',
    'wastebasket': 'TrashCan', 'dustbin': 'TrashCan',
    'vase': 'Vase', 'pot': 'Vase', 'urn': 'Vase', 'planter': 'Vase',
}
# category names themselves (StorageFurniture -> 'storagefurniture', TrashCan -> 'trashcan')
WORD2CAT.update({c.lower(): c for c in CATEGORIES})

GROUPS = {
    'kitchen': ['Bowl', 'Mug', 'Bottle', 'Knife', 'Microwave', 'Dishwasher', 'Refrigerator'],
    'furniture': ['Chair', 'Table', 'Bed', 'StorageFurniture'],
    'appliance': ['Microwave', 'Dishwasher', 'Refrigerator'],
    'electronic': ['Display', 'Keyboard', 'Laptop', 'Earphone', 'Clock', 'Microwave'],
    'tech': ['Display', 'Keyboard', 'Laptop', 'Earphone'],
    'office': ['Chair', 'Table', 'Display', 'Keyboard', 'Laptop', 'Lamp', 'Clock', 'TrashCan', 'Scissors',
               'StorageFurniture'],
    'bedroom': ['Bed', 'Lamp', 'StorageFurniture', 'Clock', 'Chair'],
    'bathroom': ['Faucet', 'TrashCan', 'Bottle', 'Vase'],
    'living': ['Chair', 'Table', 'Lamp', 'Display', 'StorageFurniture', 'Vase', 'Clock'],
    'dining': ['Chair', 'Table', 'Bowl', 'Mug', 'Bottle', 'Knife', 'Vase'],
    'container': ['Bowl', 'Mug', 'Bottle', 'Vase', 'TrashCan', 'Bag'],
    'dish': ['Bowl', 'Mug'], 'dishes': ['Bowl', 'Mug'], 'tableware': ['Bowl', 'Mug', 'Knife'],
    'utensil': ['Knife', 'Scissors'], 'tool': ['Knife', 'Scissors'], 'sharp': ['Knife', 'Scissors'],
    'clothing': ['Hat', 'Bag'], 'clothes': ['Hat', 'Bag'], 'accessory': ['Hat', 'Bag', 'Earphone', 'Clock'],
    'household': ['Chair', 'Table', 'Lamp', 'Bowl', 'Mug', 'Bottle', 'Vase', 'TrashCan', 'Clock',
                  'StorageFurniture'],
    'house': ['Chair', 'Table', 'Lamp', 'Bowl', 'Mug', 'Bottle', 'Vase', 'TrashCan', 'Clock',
              'StorageFurniture'],
    'home': ['Chair', 'Table', 'Lamp', 'Bowl', 'Mug', 'Bottle', 'Vase', 'TrashCan', 'Clock',
             'StorageFurniture'],
    'big': ['Bed', 'Refrigerator', 'StorageFurniture', 'Table', 'Door', 'Dishwasher'],
    'small': ['Mug', 'Bowl', 'Bottle', 'Knife', 'Scissors', 'Earphone', 'Hat', 'Clock'],
}
ALL_WORDS = {'anything', 'everything', 'whatever', 'all', 'random', 'any', 'stuff', 'objects', 'things',
             'junk', 'items'}

NUMBER_WORDS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8,
                'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12, 'dozen': 12, 'twenty': 20, 'single': 1,
                'pair': 2, 'couple': 2}
UNITS = {'m': 1.0, 'meter': 1.0, 'meters': 1.0, 'metre': 1.0, 'metres': 1.0, 'cm': 0.01,
         'centimeters': 0.01, 'centimetres': 0.01, 'mm': 0.001, 'ft': 0.3048, 'foot': 0.3048,
         'feet': 0.3048, 'in': 0.0254, 'inch': 0.0254, 'inches': 0.0254}
HEIGHT_WORDS = re.compile(r'\b(tallest|highest|as (tall|high) as (possible|you can)|max(imum|imal)? height|'
                          r'tall as possible|high as possible|biggest tower|highest tower|reach the ceiling)\b')
MATERIAL_SPLIT = re.compile(r'\b(made (out )?of|made from|built (out )?of|built from|built with|constructed '
                            r'(out )?of|out of|from|using|with|consisting of|composed of)\b')
FILLER = re.compile(r'^(please |can you |could you |i want |i\'d like |make me |build me |make |build |'
                    r'stack |create |draw |give me )+')
LANDMARK_WORDS = {'tower', 'bridge', 'building', 'statue', 'liberty', 'castle', 'palace', 'temple',
                  'cathedral', 'church', 'arch', 'gate', 'pyramid', 'pyramids', 'sphinx', 'mahal', 'ben',
                  'needle', 'wall', 'house', 'hall', 'mount', 'mountain', 'monument', 'stadium', 'center',
                  'centre', 'station', 'dam', 'opera', 'colosseum', 'titanic', 'state', 'empire', 'eiffel',
                  'pisa', 'tree', 'park', 'street', 'river', 'lake', 'island', 'city', 'museum', 'square'}
STOP = {'a', 'an', 'the', 'and', 'or', 'of', 'some', 'my', 'your', 'only', 'just', 'lots', 'lot', 'bunch',
        'few', 'many', 'several', 'various', 'assorted', 'different', 'other', 'kind', 'kinds', 'type', 'types'}


def _singular(w):
    if w in WORD2CAT or w in GROUPS:
        return w
    for suf, rep in (('ives', 'ife'), ('ves', 'f'), ('ies', 'y'), ('ses', 's'), ('es', ''), ('s', '')):
        if w.endswith(suf) and len(w) > len(suf) + 1:
            cand = w[:-len(suf)] + rep
            if cand in WORD2CAT or cand in GROUPS:
                return cand
    return w[:-1] if w.endswith('s') and len(w) > 3 else w


def _word_to_cats(w, fuzzy=True):
    """One lower-case token -> (list of categories, how). Exact/plural first, then a fuzzy match for typos."""
    s = _singular(w)
    if s in WORD2CAT:
        return [WORD2CAT[s]], 'word'
    if s in GROUPS:
        return list(GROUPS[s]), 'group'
    if w in ALL_WORDS:
        return ['all'], 'all'
    if fuzzy and len(s) >= 5:
        m = difflib.get_close_matches(s, list(WORD2CAT) + list(GROUPS), n=1, cutoff=0.8)
        if m:
            return _word_to_cats(m[0])[0], f'fuzzy:{m[0]}'
    return [], None


def map_categories(words):
    """Free-form category names (from the user or the LLM) -> (valid PartNet categories or ['all'], notes)."""
    out, notes = [], []
    for w in words:
        if not isinstance(w, str):
            continue
        key = w.strip()
        if key in CATEGORIES:
            cats = [key]
        elif key.lower() in ('all', 'any', 'anything', 'everything'):
            return ['all'], notes
        else:
            toks = re.findall(r'[a-z]+', key.lower())
            cats = []
            joined = ''.join(toks)
            if joined in WORD2CAT:
                cats = [WORD2CAT[joined]]
            else:
                for t in toks:
                    cats += [c for c in _word_to_cats(t)[0] if c != 'all']
            if cats:
                notes.append(f'mapped {key!r} -> {cats}')
            else:
                notes.append(f'dropped unknown category {key!r}')
        out += [c for c in cats if c not in out]
    return out, notes


def slugify(text, maxlen=48):
    s = re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')
    return (s[:maxlen].rstrip('-') or 'target')


def _parse_height(text):
    m = re.search(r'(\d+(?:\.\d+)?)\s*(m|meters?|metres?|cm|centimet(?:er|re)s|mm|ft|foot|feet|in|inch(?:es)?)\b'
                  r'(?!\w)', text)
    if not m:
        return None
    return round(float(m.group(1)) * UNITS.get(m.group(2), 1.0), 4)


def _find_person_names(text):
    """Heuristic (no LLM): runs of 2-3 capitalised words that are not landmarks -> probably a person's name."""
    names = []
    words = re.findall(r'[A-Za-z]+', text)
    if len(words) >= 4 and sum(w[0].isupper() for w in words) >= 0.75 * len(words):
        return names                                  # Title Cased Input: capitals carry no information
    for m in re.finditer(r"\b([A-Z][a-z]+(?:[ -][A-Z][a-z]+){1,2})('s)?\b", text):
        toks = re.split(r'[ -]', m.group(1))
        if toks[0] in ('The', 'A', 'An', 'Make', 'Build', 'Stack', 'Please', 'Draw', 'I', 'My'):
            toks = toks[1:]
        if len(toks) < 2 or any(t.lower() in LANDMARK_WORDS for t in toks):
            continue
        names.append(' '.join(toks))
    return names


def _split_materials(low):
    """'<subject> made of <materials>' -> (subject part, material part, n category words). A split word only
    counts if category words follow it ('a person standing with arms out' is not split). Without a split
    word, category words inside the subject are materials if something is left ('a chair giraffe')."""
    for m in MATERIAL_SPLIT.finditer(low):
        rest = low[m.end():]
        n = sum(bool(_word_to_cats(t)[0]) for t in re.findall(r'[a-z]+', rest))
        if n:
            return low[:m.start()], rest, n
    toks = re.findall(r"[a-z']+|\d+(?:\.\d+)?", low)
    is_mat = [bool(_word_to_cats(t, False)[0]) and _word_to_cats(t, False)[0] != ['all'] for t in toks]
    if any(is_mat):
        drop = set()
        for i, f in enumerate(is_mat):
            if f:
                drop.add(i)
                if i and (toks[i - 1].isdigit() or toks[i - 1] in NUMBER_WORDS):
                    drop.add(i - 1)
        kept = ' '.join(t for i, t in enumerate(toks) if i not in drop)
        mats = ' '.join(toks[i] for i in sorted(drop))
        if clean_subject(kept) or HEIGHT_WORDS.search(low):
            return kept, mats, sum(is_mat)
    return low, '', 0


def _mentions_materials(text):
    """True if the text names any object/material: a known category word, or a split word ('made of ...')."""
    low = text.lower()
    if _split_materials(low)[2]:
        return True
    return bool(re.search(r'\b(made|built|constructed|composed|consisting|out of|using)\b', low))


def clean_subject(s):
    s = FILLER.sub('', s.lower().strip())
    s = re.sub(r'\b(the )?(tallest|highest|biggest|largest)\b', '', s)
    s = re.sub(r'\b(you|i|we) (can|could) (make|build|stack|do)\b', '', s)
    s = re.sub(r'\b(that is |that\'s |which is )?\d+(\.\d+)?\s*(m|meters?|metres?|cm|ft|feet|foot|in|inch(es)?)'
               r'\b\s*(tall|high)?', '', s)
    s = re.sub(r'\b(as tall as possible|as high as possible|possible|stack|pile)\b', '', s)
    s = re.sub(r'\s+', ' ', s).strip(' ,.!?')
    s = re.sub(r'^((a|an|the|of)\s+)+', '', s)
    s = re.sub(r'\s+(of|and|with|from)$', '', s)
    return s.strip()


def keyword_parse(text):
    """Deterministic parser. Never fails; returns the request dict (schema of parse_request)."""
    raw = text.strip()
    low = raw.lower()
    notes = []
    objective = 'height' if HEIGHT_WORDS.search(low) else 'silhouette'
    height_m = _parse_height(low)

    subj_part, mat_part, mat_words = _split_materials(low)
    cats, counts = [], {}
    toks = re.findall(r"[a-z]+|\d+", mat_part)
    for i, t in enumerate(toks):
        cs, how = _word_to_cats(t)
        if not cs:
            continue
        if cs == ['all']:
            if 'all' not in cats:
                cats.append('all')
            continue
        cats += [c for c in cs if c not in cats]
        if how == 'word' or (how or '').startswith('fuzzy'):
            for back in (1, 2):                      # "3 chairs", "three tall lamps"
                if i - back < 0:
                    break
                p = toks[i - back]
                n = int(p) if p.isdigit() else NUMBER_WORDS.get(p)
                if n:
                    counts[cs[0]] = counts.get(cs[0], 0) + n
                    break
        if how and how.startswith('fuzzy'):
            notes.append(f'read {t!r} as {how[6:]!r}')
    if not cats or 'all' in cats and len(cats) == 1:
        cats = ['all']
    elif 'all' in cats:
        cats.remove('all')

    s = clean_subject(subj_part)
    if not s:
        s = 'tower'
        notes.append('no subject found; using "tower"')
    if objective == 'height':
        notes.append('maximise height; the silhouette is only a loose guide')
    req = dict(subject=s, objective=objective, categories=cats, counts=counts, height_m=height_m,
               notes='; '.join(notes))
    names = _find_person_names(raw)
    return _apply_person_policy(req, names[0] if names else None)


def _apply_person_policy(req, person):
    """No likenesses of real people: drop the name from what gets drawn; a person subject becomes generic."""
    req = dict(req)
    req['image_subject'] = req['subject']
    req['real_person'] = None
    if not person:
        return req
    req['real_person'] = person
    name = re.escape(person.lower())
    subj = req['subject']
    # "X's hiding spot" -> "hiding spot"; "X waving" -> "person waving"; "statue of X" -> "statue of a person"
    s = re.sub(name + r"['’]s\b", '', subj, flags=re.I)
    s = re.sub(name, 'a person', s, flags=re.I)
    s = re.sub(r'\s+', ' ', s).strip(" ,.'")
    s = re.sub(r'^(a|an|the)\s+', '', s)
    if s in ('', 'person', 'a person') or s == subj:
        req['image_subject'] = GENERIC_PERSON
        msg = f'names a real person ({person}); drawing a generic standing human figure instead of a likeness'
    else:
        req['image_subject'] = s
        msg = f'mentions a real person ({person}); drawing {s!r}, no likeness, the name is not in the image prompt'
    req['notes'] = (req['notes'] + '; ' if req.get('notes') else '') + msg
    return req


LLM_SYSTEM = """You turn a request for a sculpture built by stacking household objects into one JSON object.
Output JSON only, no prose, exactly these keys:
{"subject": string, "objective": "silhouette" or "height", "categories": [string], "counts": {string: int},
 "height_m": number or null, "real_person": string or null, "notes": string}
Rules:
- subject: the shape to build as a short noun phrase WITHOUT the materials, e.g. "stick bug", "giraffe",
  "person standing with arms out". Keep pose words. Drop words like "tallest", "build me".
- objective: "height" only if the user wants maximum height (tallest, highest, as tall as possible);
  otherwise "silhouette".
- categories: which object categories to build with, chosen ONLY from this list (exact spelling):
  %s
  Map the user's words: "kitchen stuff" -> ["Bowl","Mug","Bottle","Knife","Microwave","Dishwasher","Refrigerator"],
  "furniture" -> ["Chair","Table","Bed","StorageFurniture"], "cups" -> ["Mug"], "shelves" -> ["StorageFurniture"].
  Use ["all"] when the user does not restrict the materials.
- counts: only numbers the user states explicitly, e.g. "three chairs" -> {"Chair": 3}; otherwise {}.
- height_m: the target height in metres if stated (convert cm/feet), else null.
- real_person: the name of a real, identifiable person if the request mentions one, else null.
- notes: one short sentence with anything else relevant, or "".""" % ', '.join(CATEGORIES)

LLM_SHOTS = [
    ('a giraffe made of 3 lamps and some chairs, 2 m tall',
     {"subject": "giraffe", "objective": "silhouette", "categories": ["Lamp", "Chair"], "counts": {"Lamp": 3},
      "height_m": 2.0, "real_person": None, "notes": ""}),
    ('the highest stack you can make out of furniture and mugs',
     {"subject": "tower", "objective": "height", "categories": ["Chair", "Table", "Bed", "StorageFurniture", "Mug"],
      "counts": {}, "height_m": None, "real_person": None, "notes": "maximise height"}),
    ('a cat sitting',
     {"subject": "cat sitting", "objective": "silhouette", "categories": ["all"], "counts": {},
      "height_m": None, "real_person": None, "notes": ""}),
]


def _extract_json(s):
    s = s.strip()
    s = re.sub(r'^```(json)?', '', s).strip().rstrip('`').strip()
    i = s.find('{')
    if i < 0:
        raise ValueError('no JSON object in LLM output')
    depth = 0
    for j in range(i, len(s)):
        if s[j] == '{':
            depth += 1
        elif s[j] == '}':
            depth -= 1
            if depth == 0:
                return json.loads(s[i:j + 1])
    raise ValueError('unterminated JSON object in LLM output')


def validate_request(obj, text=''):
    """Validate and normalise an LLM JSON object. Returns (request, list of fixes). Raises ValueError if unusable."""
    if not isinstance(obj, dict):
        raise ValueError('not a JSON object')
    fixes = []
    subject = obj.get('subject')
    if not isinstance(subject, str) or not subject.strip():
        raise ValueError('missing subject')
    subject = subject.strip().lower()
    sp, mp, nmat = _split_materials(subject)
    if nmat and mp and clean_subject(sp):
        fixes.append(f'subject {subject!r} -> {clean_subject(sp)!r} (materials removed)')
        subject = sp
    subject = clean_subject(subject) or subject
    objective = str(obj.get('objective', 'silhouette')).lower().strip()
    if objective not in ('silhouette', 'height'):
        fixes.append(f'objective {objective!r} -> silhouette')
        objective = 'silhouette'
    cats_in = obj.get('categories') or ['all']
    if isinstance(cats_in, str):
        cats_in = [cats_in]
    cats, notes = map_categories(list(cats_in))
    fixes += notes
    if text and cats != ['all'] and not _mentions_materials(text):
        fixes.append(f'categories {cats} -> all (the text names no materials)')
        cats = ['all']
    if not cats:
        cats = ['all']
        fixes.append('no valid categories -> all')
    # when the keyword parser understood every material word, it is authoritative (the LLM tends to add
    # plausible extras); the LLM only adds value for words outside the keyword dictionary
    kw = keyword_parse(text) if text else None
    if kw and kw['categories'] != ['all'] and cats != kw['categories']:
        mat = _split_materials(text.lower())[1]
        unknown = [t for t in re.findall(r'[a-z]+', mat) if t not in STOP and t not in NUMBER_WORDS
                   and t not in UNITS and t not in ('tall', 'high', 'wide', 'long') and not _word_to_cats(t)[0]]
        if not unknown:
            fixes.append(f'categories {cats} -> {kw["categories"]} (keyword parse of the text)')
            cats = list(kw['categories'])
    nums_in_text = {int(x) for x in re.findall(r'(?<![\d.])\d+(?![\d.])', text or '')} | \
                   {v for k, v in NUMBER_WORDS.items() if re.search(rf'\b{k}\b', (text or '').lower())}
    counts = {}
    for k, v in (obj.get('counts') or {}).items() if isinstance(obj.get('counts'), dict) else []:
        cs, _ = map_categories([k])
        try:
            n = int(round(float(v)))
        except (TypeError, ValueError):
            fixes.append(f'dropped count {k}={v!r}')
            continue
        if text and n not in nums_in_text:
            fixes.append(f'dropped count {k}={n} (number not in the text)')
            continue
        if cs and cs != ['all'] and 0 < n <= 200:
            counts[cs[0]] = counts.get(cs[0], 0) + n
            if cs[0] not in cats and cats != ['all']:
                cats.append(cs[0])
        else:
            fixes.append(f'dropped count {k}={v!r}')
    h = obj.get('height_m')
    try:
        h = float(h) if h is not None else None
        if h is not None and not (0.05 <= h <= 100):
            fixes.append(f'height_m {h} out of range -> null')
            h = None
    except (TypeError, ValueError):
        fixes.append(f'height_m {h!r} not a number -> null')
        h = None
    # trust explicit numbers in the text over the LLM's arithmetic
    h_kw = _parse_height(text.lower()) if text else None
    if h_kw is not None and (h is None or abs(h - h_kw) > 1e-6):
        fixes.append(f'height_m {h} -> {h_kw} (from the text)')
        h = h_kw
    notes_s = obj.get('notes') or ''
    req = dict(subject=subject, objective=objective, categories=cats, counts=counts,
               height_m=h, notes=str(notes_s)[:300])
    person = obj.get('real_person')
    person = person.strip() if isinstance(person, str) and person.strip() and person.lower() != 'null' else None
    if person and text and person.lower() not in text.lower():
        fixes.append(f'ignored real_person {person!r} (not in the text)')
        person = None
    if not person and text:
        names = _find_person_names(text)
        person = names[0] if names else None
    return _apply_person_policy(req, person), fixes


class LLMParser:
    def __init__(self, model_id=LLM_MODEL, device='cuda'):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = _snapshot(model_id, ['*.json', '*.txt', '*.safetensors'])
        self.model_id, self.revision, self.device = model_id, Path(path).name, device
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()

    def __call__(self, text):
        import torch
        msgs = [{'role': 'system', 'content': LLM_SYSTEM}]
        for q, a in LLM_SHOTS:
            msgs += [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': json.dumps(a)}]
        msgs.append({'role': 'user', 'content': text})
        s = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        x = self.tok(s, return_tensors='pt').to(self.device)
        with torch.no_grad():
            y = self.model.generate(**x, max_new_tokens=200, do_sample=False,
                                    pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(y[0, x['input_ids'].shape[1]:], skip_special_tokens=True)

    def close(self):
        del self.model, self.tok
        _free_gpu()


def parse_request(text, llm=None):
    """Sentence -> (request dict, parser info). `llm` is an LLMParser or None (keyword parser only)."""
    info = {'method': 'keywords', 'model': None}
    if llm is not None:
        raw = None
        try:
            raw = llm(text)
            req, fixes = validate_request(_extract_json(raw), text)
            info = {'method': 'llm', 'model': llm.model_id, 'revision': llm.revision, 'raw': raw,
                    'fixes': fixes}
            return req, info
        except Exception as e:  # noqa: BLE001 - any LLM failure falls back to keywords
            info = {'method': 'keywords', 'model': None, 'llm_error': f'{type(e).__name__}: {e}', 'raw': raw}
    return keyword_parse(text), info


# ---------------------------------------------------------------------------------------------------
# 2. models (lazy, GPU, unloaded explicitly)

def _snapshot(repo, patterns):
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo, allow_patterns=patterns, cache_dir=MODELS_DIR / 'hub', local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached yet
        return snapshot_download(repo, allow_patterns=patterns, cache_dir=MODELS_DIR / 'hub')


def _free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


SDXL_FILES = ['model_index.json', 'scheduler/*', 'tokenizer/*', 'tokenizer_2/*',
              'text_encoder/config.json', 'text_encoder/model.fp16.safetensors',
              'text_encoder_2/config.json', 'text_encoder_2/model.fp16.safetensors',
              'unet/config.json', 'unet/diffusion_pytorch_model.fp16.safetensors',
              'vae/config.json', 'vae/diffusion_pytorch_model.fp16.safetensors']


class Generator:
    """SDXL-Turbo text-to-image + CLIP scorer, both on the GPU."""

    def __init__(self, device='cuda', steps=4, size=512):
        import torch
        from diffusers import AutoPipelineForText2Image
        from transformers import CLIPModel, CLIPProcessor
        p = _snapshot(T2I_MODEL, SDXL_FILES)
        self.t2i_revision = Path(p).name
        self.pipe = AutoPipelineForText2Image.from_pretrained(p, torch_dtype=torch.float16, variant='fp16')
        self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.vae.enable_slicing() if hasattr(self.pipe.vae, 'enable_slicing') else None
        cp = _snapshot(CLIP_MODEL, ['*.json', '*.txt', 'model.safetensors'])
        self.clip_revision = Path(cp).name
        self.clip = CLIPModel.from_pretrained(cp, dtype=torch.float16).to(device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(cp)
        self.device, self.steps, self.size = device, steps, size

    def images(self, prompt, seeds):
        import torch
        out = []
        for i in range(0, len(seeds), 4):
            gens = [torch.Generator(self.device).manual_seed(int(s)) for s in seeds[i:i + 4]]
            out += self.pipe(prompt=[prompt] * len(gens), num_inference_steps=self.steps, guidance_scale=0.0,
                             height=self.size, width=self.size, generator=gens).images
        return out

    def clip_scores(self, images, texts):
        """(n_images, n_texts) cosine similarity x 100."""
        import torch
        with torch.no_grad():
            x = self.clip_proc(text=texts, images=images, return_tensors='pt', padding=True).to(self.device)
            out = self.clip(**{k: (v.half() if v.dtype == torch.float32 else v) for k, v in x.items()})
            a = torch.nn.functional.normalize(out.image_embeds.float(), dim=-1)
            b = torch.nn.functional.normalize(out.text_embeds.float(), dim=-1)
        return (100 * a @ b.T).cpu().numpy()

    def close(self):
        del self.pipe, self.clip, self.clip_proc
        _free_gpu()


# ---------------------------------------------------------------------------------------------------
# 3. image -> clean mask

def _otsu(g):
    hist, edges = np.histogram(g, bins=256, range=(0, 1))
    p = hist / max(hist.sum(), 1)
    w = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        sb = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return float(edges[np.nanargmax(sb) + 1])


EIGHT = np.ones((3, 3), bool)


def _disk(r):
    r = int(max(r, 0))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r + 0.5


def _crop(mask, margin_frac=0.03):
    """Tight crop; margin on top/left/right; lowest material row becomes the bottom row."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return mask
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    m = int(round(margin_frac * max(h, w)))
    out = np.zeros((h + m, w + 2 * m), bool)
    out[m:, m:m + w] = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return out


def snap_to_ground(mask, tol_frac=0.025, tol_min=2):
    """Columns whose lowest material is within tol of the bottom row get extended down to it (feet drawn
    slightly above the ground line by perspective)."""
    m = mask.copy()
    H = m.shape[0]
    tol = max(tol_min, int(round(tol_frac * H)))
    any_col = m.any(0)
    low = np.where(any_col, H - 1 - np.argmax(m[::-1], axis=0), -1)
    for c in np.nonzero(any_col & (low >= H - 1 - tol))[0]:
        m[low[c]:, c] = True
    return m


def _remove_ground(mask):
    """Remove a full-width ground band and a thin 'ground pad' (ellipse/strip) under the subject.
    Returns (mask, what was removed)."""
    m = mask.copy()
    H, W = m.shape
    removed = []
    # full-width band touching both sides, in the bottom 45% of the image
    rows = np.nonzero((m.mean(1) > 0.7) & m[:, :3].any(1) & m[:, -3:].any(1))[0]
    rows = rows[rows > 0.55 * H]
    if len(rows):
        top = rows.min()
        m[top:] = False
        removed.append(f'ground band rows {top}..{H - 1}')
    # thin pad: bottom rows much wider than the rows just above them
    ys = np.nonzero(m.any(1))[0]
    if len(ys) < 10:
        return m, removed
    y0, y1 = ys.min(), ys.max()
    hgt = y1 - y0 + 1
    width = m.sum(1).astype(float)
    band = max(3, int(0.06 * hgt))
    above = width[max(y0, y1 - 3 * band):y1 - band + 1]
    ref = np.median(above[above > 0]) if (above > 0).any() else 0
    if ref > 0:
        wide = width[y1 - band + 1:y1 + 1] > 1.6 * ref + 4
        if wide.any():
            top = y1 - band + 1 + int(np.argmax(wide))
            # the pad must be thin and genuinely wide
            if width[top:y1 + 1].max() > 2.0 * ref and (y1 - top + 1) <= band:
                m[top:] = False
                removed.append(f'ground pad rows {top}..{y1}')
    # ground-hugging strip: thin bottom runs with nothing right above them (a floor line under an arch,
    # the edges of a ground ellipse). Under legs the strip stays and just widens the foot.
    ys = np.nonzero(m.any(1))[0]
    if len(ys) < 10:
        return m, removed
    y0, y1 = ys.min(), ys.max()
    thick = max(3, int(round(0.025 * (y1 - y0 + 1))))
    n_strip = 0
    for c in np.nonzero(m[y1 - thick:y1 + 1].any(0))[0]:
        col = m[:y1 + 1, c]
        low = y1 - int(np.argmax(col[::-1]))
        top = low
        while top > 0 and col[top - 1]:
            top -= 1
        if low - top + 1 > thick:
            continue
        above = col[max(0, top - 2 * thick):top]
        if not above.any():
            m[top:low + 1, c] = False
            n_strip += 1
    if n_strip:
        removed.append(f'ground strip in {n_strip} columns')
    return m, removed


def clean_mask(img, hole_keep_frac=0.02, keep_comp_frac=0.02):
    """RGB/gray image (PIL or array) -> (cropped bool mask, info dict)."""
    a = np.asarray(img).astype(np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    if a.ndim == 3:
        sat = a.max(-1) - a.min(-1)
        g = a[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    else:
        sat, g = np.zeros_like(a), a
    H, W = g.shape
    info = {}
    bg = np.median(np.concatenate([g[:4].ravel(), g[:, :4].ravel(), g[:, -4:].ravel()]))
    if bg < 0.5:
        g = 1 - g
        info['inverted'] = True
    info['midtone_frac'] = float(((g > 0.2) & (g < 0.8)).mean())
    info['color_frac'] = float((sat > 0.25).mean())
    t = float(np.clip(_otsu(g), 0.25, 0.75))
    m = g < t
    m = ndi.binary_closing(m, EIGHT) | m
    m, removed = _remove_ground(m)
    info['ground_removed'] = removed
    lab, n = ndi.label(m, EIGHT)
    if n == 0:
        info.update(empty=True, main_share=0.0, n_components=0, clipped=False)
        return np.zeros((8, 8), bool), info
    areas = ndi.sum(m, lab, index=np.arange(1, n + 1))
    main = int(np.argmax(areas)) + 1
    sl = ndi.find_objects(lab)
    ms = sl[main - 1]
    keep = np.zeros(n + 1, bool)
    keep[main] = True
    for i in range(1, n + 1):          # small detached bits inside the main bounding box (antenna tips, ...)
        if i == main or areas[i - 1] < keep_comp_frac * areas[main - 1]:
            continue
        s = sl[i - 1]
        inside = (s[0].start >= ms[0].start and s[0].stop <= ms[0].stop and
                  s[1].start >= ms[1].start and s[1].stop <= ms[1].stop)
        keep[i] = inside
    info['main_share'] = float(areas[main - 1] / areas.sum())
    info['n_components'] = int(keep.sum())
    m = keep[lab]
    # holes: fill small ones, keep big ones (intended openings)
    filled = ndi.binary_fill_holes(m)
    holes, nh = ndi.label(filled & ~m)
    if nh:
        ha = ndi.sum(np.ones_like(m), holes, index=np.arange(1, nh + 1))
        big = np.zeros(nh + 1, bool)
        big[1:] = ha >= hole_keep_frac * m.sum()
        m = filled & ~big[holes]
        info['holes_kept'] = int(big.sum())
    else:
        info['holes_kept'] = 0
    ys, xs = np.nonzero(m)
    info['clipped'] = bool(ys.min() <= 1 or xs.min() <= 1 or xs.max() >= W - 2)
    m = snap_to_ground(_crop(m))
    return m, info


# ---------------------------------------------------------------------------------------------------
# 4. buildability

def local_thickness(mask, r_max=60):
    """Per-pixel width in px of the largest disk inside the mask that covers the pixel (diameter 2r+1)."""
    edt = ndi.distance_transform_edt(mask)
    th = np.where(mask, 1.0, 0.0)
    for r in range(1, int(min(edt.max(), r_max)) + 1):
        centres = edt > r
        if not centres.any():
            break
        covered = ndi.distance_transform_edt(~centres) <= r
        th[covered & mask] = 2 * r + 1
    return th


def buildability(mask, height_m=None, thickness=True):
    """Numbers that say how hard the mask is to build from stacked rigid objects (side view, gravity down)."""
    m = np.asarray(mask, bool)
    H, W = m.shape
    area = int(m.sum())
    if area == 0:
        return {'area_px': 0}
    below = np.zeros_like(m)
    below[:-1] = m[1:]
    below[-1] = True                                     # ground under the bottom row
    direct = m & below
    col = np.zeros_like(m)                               # solid material column all the way to the ground
    col[-1] = m[-1]
    for r in range(H - 2, -1, -1):
        col[r] = m[r] & col[r + 1]
    lab, n = ndi.label(m, EIGHT)
    grounded = np.zeros(n + 1, bool)
    grounded[np.unique(lab[-1][lab[-1] > 0])] = True
    floating = m & ~grounded[lab]
    # ground contacts: runs in the bottom row, gaps <= 2 px merged
    bottom = ndi.binary_closing(np.pad(m[-1], 3), np.ones(3, bool))[3:-3] | m[-1]
    runs, n_runs = ndi.label(bottom)
    run_sl = ndi.find_objects(runs)
    contact_spans = [[int(s[0].start), int(s[0].stop - 1)] for s in run_sl]
    ys, xs = np.nonzero(m)
    com_x = float(xs.mean())
    lo, hi = (min(s[0] for s in contact_spans), max(s[1] for s in contact_spans)) if contact_spans else (0, -1)
    rep = {
        'size_hw_px': [H, W],
        'area_px': area,
        'fill_frac_bbox': round(area / (H * W), 4),
        'direct_support_frac': round(float(direct.sum() / area), 4),
        'column_support_frac': round(float(col.sum() / area), 4),
        'overhang_frac': round(1 - float(col.sum() / area), 4),
        'floating_frac': round(float(floating.sum() / area), 4),
        'n_components': int(n),
        'n_holes': int(ndi.label(ndi.binary_fill_holes(m) & ~m)[1]),
        'ground_contacts': int(n_runs),
        'ground_contact_spans_px': contact_spans,
        'com_x_px': round(com_x, 1),
        'com_over_base': bool(lo <= com_x <= hi),
        'com_margin_px': round(float(min(com_x - lo, hi - com_x)), 1),
    }
    if thickness:
        tv = local_thickness(m)[m]
        rep['thinnest_feature_px'] = float(np.percentile(tv, 5))
        rep['min_feature_px'] = float(tv.min())
        rep['median_feature_px'] = float(np.median(tv))
        rep['thin_frac_lt_4pct_height'] = round(float((tv < 0.04 * H).mean()), 4)
        rep['thinnest_feature_frac_of_height'] = round(rep['thinnest_feature_px'] / H, 4)
    if height_m and thickness:
        mpp = height_m / H
        rep['m_per_px'] = round(mpp, 6)
        rep['thinnest_feature_m'] = round(rep['thinnest_feature_px'] * mpp, 4)
        rep['width_m'] = round(W * mpp, 4)
    return rep


def simplify(mask, min_width_px=None, min_width_frac=0.04):
    """Make a mask buildable-ish: thicken features thinner than min_width (default 4% of the height),
    drop components that do not touch the ground, fill small holes, re-crop, re-snap feet."""
    m = np.asarray(mask, bool)
    H = m.shape[0]
    w = int(min_width_px or max(3, round(min_width_frac * H)))
    r = (w + 1) // 2
    m = np.pad(m, ((r + 2, 0), (r + 2, r + 2)))          # room to grow up/sideways, ground stays the bottom
    # 1. drop short thin spurs (whiskers, fur, fingers, grass): what a small opening removes, in small pieces
    s = max(1, int(round(0.01 * H)))
    spur = m & ~ndi.binary_opening(m, _disk(s))
    lab, n = ndi.label(spur, EIGHT)
    if n:
        sz = ndi.sum(spur, lab, index=np.arange(1, n + 1))
        small = np.zeros(n + 1, bool)
        small[1:] = sz < 0.002 * H * H
        m &= ~small[lab]
    # 2. thicken what is still thinner than w: grow the medial ridge of thin parts to a band of width ~w
    th = local_thickness(m, r_max=r + 1)
    edt = ndi.distance_transform_edt(m)
    ridge = m & (th < w) & (edt >= ndi.maximum_filter(edt, size=3))
    if ridge.any():
        m = m | ndi.binary_dilation(ridge, _disk(r))
    # 2b. close slits and gaps narrower than ~w/2 (pad first so the closing does not eat the ground row)
    k = max(1, r // 2)
    m = ndi.binary_closing(np.pad(m, k + 1), _disk(k))[k + 1:-(k + 1), k + 1:-(k + 1)] | m
    # 3. stacked objects cannot float
    lab, n = ndi.label(m, EIGHT)
    grounded = np.zeros(n + 1, bool)
    grounded[np.unique(lab[-1][lab[-1] > 0])] = True
    m = grounded[lab]
    # 4. fill holes that are small or thinner than w (slits); keep big openings
    filled = ndi.binary_fill_holes(m)
    holes, nh = ndi.label(filled & ~m)
    if nh:
        ha = ndi.sum(np.ones_like(m), holes, index=np.arange(1, nh + 1))
        sl = ndi.find_objects(holes)
        keep = np.zeros(nh + 1, bool)
        for i in range(nh):
            if ha[i] < max(w * w * 4, 0.02 * m.sum()):
                continue
            hole = holes[sl[i]] == i + 1
            keep[i + 1] = local_thickness(hole, r_max=r + 1).max() >= w
        m = filled & ~keep[holes]
    return snap_to_ground(_crop(m))


# ---------------------------------------------------------------------------------------------------
# 5. candidates -> choice

def mask_image(mask, size=None, pad_frac=0.0):
    """bool mask -> PIL 'L' image, black material on white. Optionally padded to a centred square of `size`."""
    from PIL import Image
    im = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8), 'L')
    if size is None:
        return im
    H, W = mask.shape
    s = int(max(H, W) * (1 + pad_frac))
    canvas = Image.new('L', (s, s), 255)
    canvas.paste(im, ((s - W) // 2, (s - H) // 2))
    return canvas.resize((size, size), Image.NEAREST)


CLIP_TEXTS = ['a black silhouette of a {s}', 'a silhouette of a {s}', 'a {s}']
SCORE_DOC = ('score = mean over CLIP_TEXTS of 100*cos(CLIP(cleaned mask), text) '
             '- 30*midtone_frac - 20*color_frac - 15*(1-main_share) - 5*clipped - 10*floating_frac '
             '- 10*[mask fill of its bbox outside 0.05..0.9] - 3*[ground contacts == 0] '
             '- 3*[centre of mass not over the ground-contact span]')


def score_candidate(clip, info, rep):
    pen = (30 * info['midtone_frac'] + 20 * info['color_frac'] + 15 * (1 - info['main_share'])
           + 5 * info['clipped'] + 10 * rep.get('floating_frac', 1.0)
           + 10 * (not 0.05 <= rep.get('fill_frac_bbox', 0) <= 0.9)
           + 3 * (rep.get('ground_contacts', 0) == 0) + 3 * (not rep.get('com_over_base', False)))
    return float(clip - pen), float(pen)


def contact_sheet(images, masks, scores, chosen, path, tile=256):
    from PIL import Image, ImageDraw
    n = len(images)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    sheet = Image.new('RGB', (cols * tile, rows * (2 * tile + 18)), 'white')
    d = ImageDraw.Draw(sheet)
    for i in range(n):
        x, y = (i % cols) * tile, (i // cols) * (2 * tile + 18)
        sheet.paste(images[i].convert('RGB').resize((tile, tile)), (x, y))
        sheet.paste(mask_image(masks[i], tile - 8, 0.05).convert('RGB'), (x + 4, y + tile + 4))
        d.text((x + 4, y + 2 * tile + 4), f'#{i} score {scores[i]:.1f}', fill=(0, 0, 0))
        if i == chosen:
            d.rectangle([x + 1, y + 1, x + tile - 2, y + 2 * tile + 16], outline=(230, 0, 0), width=5)
    sheet.save(path)


def make_silhouette(gen, subject, seed=0, n=8, template=SILHOUETTE_TEMPLATE):
    """Generate n candidates for `subject`, clean and score them. Returns a dict with everything."""
    prompt = template.format(subject=subject)
    seeds = [seed * 1000 + i for i in range(n)]
    t = time.time()
    images = gen.images(prompt, seeds)
    t_gen = time.time() - t
    masks, infos, reps = [], [], []
    for im in images:
        m, info = clean_mask(im)
        masks.append(m)
        infos.append(info)
        reps.append(buildability(m, thickness=False))
    texts = [t.format(s=subject) for t in CLIP_TEXTS]
    clip = gen.clip_scores([mask_image(m, 224, 0.05).convert('RGB') for m in masks], texts).mean(1)
    scores, pens = zip(*[score_candidate(c, i, r) for c, i, r in zip(clip, infos, reps)])
    chosen = int(np.argmax(scores))
    return dict(prompt=prompt, seeds=seeds, images=images, masks=masks, infos=infos, reports=reps,
                clip=[float(c) for c in clip], penalties=list(pens), scores=list(scores), chosen=chosen,
                t_generate=t_gen, t_total=time.time() - t)


# ---------------------------------------------------------------------------------------------------
# 6. end to end

def _versions():
    out = {'python': sys.version.split()[0]}
    for mod in ('torch', 'diffusers', 'transformers', 'numpy', 'scipy'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    return out


def write_outputs(text, req, pinfo, sil, out_root, seed, simplify_target=False, steps=None, timing=None):
    out = Path(out_root) / slugify(text)
    out.mkdir(parents=True, exist_ok=True)
    i = sil['chosen']
    raw = sil['masks'][i]
    simple = simplify(raw)
    target = simple if simplify_target else raw
    mask_image(raw).save(out / 'target_raw.png')
    mask_image(simple).save(out / 'target_simplified.png')
    mask_image(target).save(out / 'target.png')
    contact_sheet(sil['images'], sil['masks'], sil['scores'], i, out / 'candidates.png')
    sil['images'][i].save(out / 'chosen_raw.png')
    H, W = target.shape
    record = {
        'prompt': text,
        'request': {k: req[k] for k in ('subject', 'objective', 'categories', 'counts', 'height_m', 'notes')},
        'real_person': req.get('real_person'),
        'parser': pinfo,
        'target': {
            'png': 'target.png', 'simplified': bool(simplify_target),
            'also': ['target_raw.png', 'target_simplified.png', 'chosen_raw.png', 'candidates.png'],
            'convention': 'side view; black (0) = material, white (255) = empty; bottom row = ground; '
                          'x to the right; one pixel is square',
            'size_hw_px': [H, W], 'aspect_w_over_h': round(W / H, 4),
            'height_m': req['height_m'],
            'role': 'guide' if req['objective'] == 'height' else 'target',
        },
        'buildability': buildability(target, req['height_m']),
        'buildability_raw': buildability(raw, req['height_m']) if simplify_target else None,
        'buildability_simplified': buildability(simple, req['height_m']) if not simplify_target else None,
        'image': {
            'subject_drawn': req['image_subject'], 'prompt': sil['prompt'], 'template': SILHOUETTE_TEMPLATE,
            'model': T2I_MODEL, 'revision': sil.get('t2i_revision'), 'steps': steps, 'guidance_scale': 0.0,
            'size_px': 512, 'seed': seed, 'seeds': sil['seeds'], 'chosen_index': i,
            'chosen_seed': sil['seeds'][i],
            'clip_model': CLIP_MODEL, 'clip_revision': sil.get('clip_revision'), 'clip_texts': CLIP_TEXTS,
            'selection': SCORE_DOC,
            'candidates': [{'seed': s, 'score': round(sc, 2), 'clip': round(c, 2), 'penalty': round(p, 2),
                            'midtone_frac': round(inf['midtone_frac'], 4), 'main_share': round(inf['main_share'], 3),
                            'clipped': inf['clipped'], 'ground_removed': inf['ground_removed'],
                            'ground_contacts': r.get('ground_contacts'), 'overhang_frac': r.get('overhang_frac'),
                            'thinnest_feature_px': r.get('thinnest_feature_px')}
                           for s, sc, c, p, inf, r in zip(sil['seeds'], sil['scores'], sil['clip'],
                                                          sil['penalties'], sil['infos'], sil['reports'])],
        },
        'timing_s': timing or {},
        'versions': _versions(),
    }
    record = {k: v for k, v in record.items() if v is not None}
    (out / 'request.json').write_text(json.dumps(record, indent=2))
    return out, record


def run(texts, out_root=TARGETS_DIR, seed=0, n=8, steps=4, use_llm=True, simplify_target=False,
        height_m=None, device='cuda', log=print):
    """Parse all texts (LLM loaded once, then unloaded), then generate all silhouettes (T2I loaded once)."""
    import torch
    timing = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    parsed = []
    t = time.time()
    llm = None
    if use_llm:
        try:
            llm = LLMParser(device=device)
        except Exception as e:  # noqa: BLE001
            log(f'LLM unavailable ({type(e).__name__}: {e}); using the keyword parser')
    timing['llm_load'] = round(time.time() - t, 2)
    vram = {}
    try:
        for text in texts:
            t = time.time()
            req, info = parse_request(text, llm)
            if height_m is not None:
                req['height_m'] = float(height_m)
            info['seconds'] = round(time.time() - t, 2)
            parsed.append((text, req, info))
            log(f'[parse {info["method"]} {info["seconds"]}s] {text!r} -> {json.dumps({k: req[k] for k in ("subject", "objective", "categories", "counts", "height_m")})}')
    finally:
        if llm is not None:
            vram['llm_peak_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            llm.close()
            torch.cuda.reset_peak_memory_stats()
    t = time.time()
    gen = Generator(device=device, steps=steps)
    timing['t2i_load'] = round(time.time() - t, 2)
    results = []
    try:
        for text, req, info in parsed:
            torch.manual_seed(seed)
            sil = make_silhouette(gen, req['image_subject'], seed=seed, n=n)
            sil['t2i_revision'], sil['clip_revision'] = gen.t2i_revision, gen.clip_revision
            tm = dict(timing, parse=info['seconds'], generate=round(sil['t_generate'], 2),
                      generate_clean_score=round(sil['t_total'], 2))
            t = time.time()
            out, rec = write_outputs(text, req, info, sil, out_root, seed, simplify_target, steps, tm)
            rec['timing_s']['write'] = round(time.time() - t, 2)
            vram['t2i_peak_gb'] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            rec['vram_gb'] = dict(vram)
            (out / 'request.json').write_text(json.dumps(rec, indent=2))
            b = rec['buildability']
            log(f'[silhouette {sil["t_total"]:.1f}s] {out}/target.png  chosen #{sil["chosen"]} '
                f'score {sil["scores"][sil["chosen"]]:.1f}  overhang {b["overhang_frac"]:.2f} '
                f'floating {b["floating_frac"]:.2f} thinnest {b["thinnest_feature_px"]:.0f}px '
                f'contacts {b["ground_contacts"]} com_over_base {b["com_over_base"]}')
            results.append((out, rec))
    finally:
        gen.close()
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('prompts', nargs='+', help='one or more sentences (models are loaded once for all)')
    ap.add_argument('--out', default=str(TARGETS_DIR),
                    help='output root; relative paths are resolved against the repository root')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=8, help='candidates per prompt')
    ap.add_argument('--steps', type=int, default=4, help='SDXL-Turbo denoising steps')
    ap.add_argument('--no-llm', action='store_true', help='keyword parser only')
    ap.add_argument('--simplify', action='store_true',
                    help='target.png = simplified mask (thin features thickened, floating bits dropped)')
    ap.add_argument('--height-m', type=float, default=None, help='override the target height in metres')
    ap.add_argument('--parse-only', action='store_true', help='print the build request JSON and stop')
    args = ap.parse_args(argv)
    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    if args.parse_only:
        llm = None if args.no_llm else LLMParser()
        try:
            for t in args.prompts:
                req, info = parse_request(t, llm)
                print(json.dumps({'prompt': t, 'request': req, 'parser': info}, indent=2))
        finally:
            if llm is not None:
                llm.close()
        return
    run(args.prompts, out, seed=args.seed, n=args.n, steps=args.steps, use_llm=not args.no_llm,
        simplify_target=args.simplify, height_m=args.height_m)


if __name__ == '__main__':
    main()
