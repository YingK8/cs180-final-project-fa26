"""A theme ("kitchen items") as a score per object type, a table type, must-have items and excluded items.

The theme never picks objects. It tilts the type picker's odds: the next object's log-odds get
`strength * log(score)` added, so on-theme types become more likely and off-theme types rarer.

Themes are looked up in themes.json first. A theme that is not there is sent to Claude, and the answer is saved to
themes.json so the same theme gives the same scores next time. Claude is asked through the API if ANTHROPIC_API_KEY
is set, else through Claude Code if it is installed and signed in (`claude -p`, on the plan it is signed in with).
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .model import TABLE_TYPES

THEMES_FILE = Path(__file__).resolve().parents[2] / 'themes.json'
DEFAULT_MODEL = 'claude-sonnet-5-5'
OFF_THEME_SCORE = 0.02   # score of a type the theme does not mention
NO_THEME = {'', 'random', 'anything', 'random items', 'none'}
CLAUDE_CODE_TIMEOUT = 240  # s


@dataclass
class Theme:
    name: str
    table_type: str = 'unknown'
    scores: dict = field(default_factory=dict)      # type -> 0..1; types not listed get OFF_THEME_SCORE
    required: list = field(default_factory=list)    # types the prompt asks for by name, placed first
    excluded: list = field(default_factory=list)    # types that must not appear
    origin: str = 'none'                            # none, saved, claude (the API) or claude code

    def score_vector(self, class_names):
        """Score per class; 1 everywhere for no theme, 0 for excluded types."""
        if self.origin == 'none':
            scores = np.ones(len(class_names))
        else:
            scores = np.array([float(self.scores.get(name, OFF_THEME_SCORE)) for name in class_names])
        scores[[class_names.index(name) for name in self.excluded if name in class_names]] = 0.0
        return np.clip(scores, 0.0, 1.0)


def normalise(text):
    return re.sub(r'\s+', ' ', text.strip().lower())


def saved_themes():
    return json.loads(THEMES_FILE.read_text()) if THEMES_FILE.exists() else {}


def _from_saved(name, entry):
    return Theme(name, entry.get('table_type', 'unknown'), dict(entry.get('scores', {})), list(entry.get('required', [])),
                 list(entry.get('excluded', [])), 'saved')


def resolve(text, class_names, model=None, use_claude=True):
    """The theme for this text: no theme, a saved one, or a new one from Claude (saved for next time)."""
    key = normalise(text)
    if key in NO_THEME:
        return Theme(key or 'none')
    saved = saved_themes()
    if key in saved:
        return _from_saved(key, saved[key])
    model = model or os.environ.get('TABLEFILL_MODEL', DEFAULT_MODEL)
    theme = None
    if use_claude and os.environ.get('ANTHROPIC_API_KEY'):
        theme = ask_claude(key, class_names, model)
    elif use_claude and claude_code():
        print(f'Asking Claude Code about the theme {key!r} (once; the answer is saved)...', flush=True)
        theme = ask_claude_code(key, class_names, model)
    if theme is not None:
        saved[key] = {'table_type': theme.table_type, 'scores': theme.scores, 'required': theme.required,
                      'excluded': theme.excluded, 'origin': theme.origin}
        THEMES_FILE.write_text(json.dumps(saved, indent=1, sort_keys=True))
        return theme
    words = set(re.findall(r'[a-z]+', key))
    matches = [name for name in saved if set(name.split()) <= words]
    if len(matches) == 1:
        return _from_saved(matches[0], saved[matches[0]])
    raise LookupError(f'No saved theme matches {text!r}, and there is no way to ask Claude (no ANTHROPIC_API_KEY, '
                      f'and no Claude Code). Saved themes: {", ".join(sorted(saved))}.')


PROMPT = """You help a program decide which objects to put on a table. The user asked for this theme:

<theme>{theme}</theme>

The program can only place these object types (some are near-duplicates from different datasets):

{classes}

It also needs one table type from: {table_types}.

Reply with JSON only, no other text, in this form:
{{"table_type": "...", "scores": {{"type": score, ...}}, "required": [...], "excluded": [...]}}

- scores: how well each type fits the theme, from 0 to 1. 1 = what the theme is about; 0.3 to 0.6 = things that
  naturally go with it on such a table; leave out types that do not belong. Give near-duplicates the same score.
- required: types the user explicitly asked for by name (empty if none).
- excluded: types the user explicitly said they do not want (empty if none).
- If the theme asks for random or any items, return an empty scores object.
Use the type names exactly as listed."""


def question(theme_text, class_names):
    return PROMPT.format(theme=theme_text, classes=', '.join(class_names), table_types=', '.join(TABLE_TYPES))


def ask_claude(theme_text, class_names, model=DEFAULT_MODEL):
    """Through the API (ANTHROPIC_API_KEY)."""
    import anthropic
    client = anthropic.Anthropic()
    message = client.messages.create(model=model, max_tokens=4000, messages=[{'role': 'user', 'content': question(theme_text, class_names)}])
    text = ''.join(block.text for block in message.content if block.type == 'text')
    return theme_from_answer(theme_text, text, class_names, 'claude')


class ClaudeCodeFailed(LookupError):
    pass


def claude_code():
    """The `claude` program, or None (also None when TABLEFILL_NO_CLAUDE_CODE is set)."""
    return None if os.environ.get('TABLEFILL_NO_CLAUDE_CODE') else shutil.which('claude')


def fresh_environment():
    """This program's environment without the variables that tie a Claude Code to the session that started this
    program (if one did): the `claude` run here is a separate, one-question Claude Code. Its sign-in settings stay."""
    keep = {'CLAUDE_CONFIG_DIR', 'CLAUDE_CODE_OAUTH_TOKEN'}
    return {name: value for name, value in os.environ.items()
            if not name.startswith('CLAUDE') or name in keep or name.startswith('CLAUDE_CODE_USE_')}


def ask_claude_code(theme_text, class_names, model=DEFAULT_MODEL, claude=None):
    """Through the Claude Code signed in on this computer (`claude -p`), on the plan it is signed in with: no API key.
    It runs in an empty folder with no tools and no customisations (no CLAUDE.md, hooks or MCP servers), and keeps no
    session, so it only answers the question. The question goes in on stdin; no shell is involved."""
    claude = claude or claude_code()
    command = [claude, '-p', '--output-format', 'json', '--no-session-persistence', '--model', model,
               '--tools', '', '--safe-mode']
    with tempfile.TemporaryDirectory() as empty:
        try:
            done = subprocess.run(command, input=question(theme_text, class_names), capture_output=True, text=True,
                                  timeout=CLAUDE_CODE_TIMEOUT, cwd=empty, env=fresh_environment())
        except subprocess.TimeoutExpired:
            raise ClaudeCodeFailed(f'Claude Code did not answer within {CLAUDE_CODE_TIMEOUT} s.') from None
    try:
        reply = json.loads(done.stdout)
    except json.JSONDecodeError:
        reply = None
    if done.returncode != 0 or not isinstance(reply, dict) or reply.get('is_error'):
        said = (reply.get('result') if isinstance(reply, dict) else None) or done.stderr.strip() or done.stdout.strip()
        raise ClaudeCodeFailed(f'Claude Code could not answer (is it signed in? run `claude` once to check): {said[:300]}')
    return theme_from_answer(theme_text, str(reply.get('result', '')), class_names, 'claude code')


def theme_from_answer(theme_text, text, class_names, origin):
    """The theme in Claude's reply: the JSON object in it, keeping only known types and table types."""
    found = re.search(r'\{.*\}', text, re.S)
    if not found:
        raise ValueError(f'Claude did not answer with JSON: {text[:200]!r}')
    answer = json.loads(found.group(0))
    known = set(class_names)
    scores = {name: float(score) for name, score in answer.get('scores', {}).items() if name in known}
    table_type = answer.get('table_type') if answer.get('table_type') in TABLE_TYPES else 'unknown'
    if not scores:
        return Theme(theme_text, table_type, origin='none')
    return Theme(theme_text, table_type, scores, [n for n in answer.get('required', []) if n in known],
                 [n for n in answer.get('excluded', []) if n in known], origin)
