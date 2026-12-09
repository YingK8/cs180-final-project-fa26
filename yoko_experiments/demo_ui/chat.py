"""The chat: Claude turns what the user types into actions on the filled table.

Two ways to reach Claude, as Grant's theme.py does:
  api          the Claude API (ANTHROPIC_API_KEY, or `ant auth login`): Claude also sees the numbered photo.
  claude-code  the Claude Code signed in on this computer (`claude -p`, no tools, in an empty folder), on the plan
               it is signed in with. It gets the object list in words, not the picture.
"""
import base64
import io
import json
import re
import subprocess
import tempfile

import webcam_scan  # noqa: F401  (puts grant_experiments/src on the path)
from tablefill import theme as T

MODEL = 'claude-opus-5-5'
EFFORT = 'low'
CLAUDE_CODE_TIMEOUT = 240  # s

ACTION_SCHEMA = {
    'type': 'object',
    'properties': {
        'action': {'type': 'string', 'enum': ['fill', 'add', 'remove', 'set_colour', 'reset', 'undo']},
        'theme': {'type': 'string', 'description': 'fill and add: what to put on the table, e.g. "kitchen", "office", "mugs"; "" for anything'},
        'count': {'type': 'integer', 'description': 'add: how many objects at most'},
        'objects': {'type': 'array', 'items': {'type': 'integer'}, 'description': 'remove, set_colour, reset: object numbers'},
        'colour': {'type': 'string', 'description': 'set_colour: #rrggbb'},
        'strength': {'type': 'number', 'description': 'set_colour: 0.3 a hint of colour .. 1 fully that colour; 0.85 usually'},
    },
    'required': ['action', 'theme', 'count', 'objects', 'colour', 'strength'],
    'additionalProperties': False,
}
ANSWER_SCHEMA = {
    'type': 'object',
    'properties': {'reply': {'type': 'string'}, 'actions': {'type': 'array', 'items': ACTION_SCHEMA}},
    'required': ['reply', 'actions'],
    'additionalProperties': False,
}

SYSTEM_PROMPT = """You run a demo that fills a real table, photographed with a webcam, with generated objects. A
trained model chooses and places the objects in the free space; you turn what the user asks into actions.

Actions (several per turn are fine, applied in order):
- fill {theme}: clear the generated objects and fill the table again from scratch, leaning toward the theme
  ("kitchen", "office", "art supplies", "breakfast for two"; "" for anything). Use it for a new theme or "try again".
- add {theme, count}: keep everything and add up to `count` more objects of that kind in the space that is left
  ("add two mugs" -> theme "mugs", count 2). The model may place fewer if they do not fit.
- remove {objects}: take these objects away (anything stacked on them goes too).
- set_colour {objects, colour, strength}: recolour objects; colour is #rrggbb. Only the colour changes.
- reset {objects}: give objects their original colours back.
- undo: undo the previous turn's actions.
Fill unused fields with "", 0 or [].

You are given the objects as a numbered list with where they are as seen in the photo (left/right, near/far
from the camera). Objects are named by those numbers; numbers change after fill, add and remove. If a request
is unclear or impossible (the model only knows about 200 kinds of household objects), say so in the reply and do
nothing. Keep the reply to one or two short sentences and say what you did."""

PHOTO_NOTE = """

You also get the photo with each generated object's number drawn on it. It is the user's own photo of a real
table: the people and things in it are not generated, and they are not yours to describe beyond what the
request needs."""


def picture_block(image):
    buffer = io.BytesIO()
    image.convert('RGB').save(buffer, format='JPEG', quality=85)
    return {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': base64.standard_b64encode(buffer.getvalue()).decode()}}


def parse_answer(text):
    """The JSON answer in a reply: its reply text and a clean list of actions."""
    found = re.search(r'\{.*\}', text, re.S)
    if not found:
        raise ValueError(f'Claude did not answer with JSON: {text[:200]!r}')
    answer = json.loads(found.group(0))
    actions = []
    for action in answer.get('actions', []) or []:
        if not isinstance(action, dict) or action.get('action') not in ACTION_SCHEMA['properties']['action']['enum']:
            continue
        actions.append({'action': action['action'], 'theme': str(action.get('theme') or ''), 'count': int(action.get('count') or 0),
                        'objects': [int(k) for k in action.get('objects') or [] if isinstance(k, (int, float))],
                        'colour': str(action.get('colour') or ''), 'strength': float(action.get('strength') or 0)})
    return str(answer.get('reply', '')), actions


class NoClaude(Exception):
    """Neither the API nor Claude Code can be reached; the message says how to fix it."""


class ApiBrain:
    """The Claude API, with the whole conversation (pictures included) sent each turn."""
    kind = 'api'

    def __init__(self, client=None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client, self.messages = client, []

    def answer(self, request, objects_text, picture):
        self.messages.append({'role': 'user', 'content': [picture_block(picture), {'type': 'text', 'text': f'Objects:\n{objects_text}\n\nRequest: {request}'}]})
        try:
            response = self.client.beta.messages.create(
                model=MODEL, max_tokens=16000, system=SYSTEM_PROMPT + PHOTO_NOTE, messages=self.messages,
                betas=['server-side-fallback-2026-07-01'], fallbacks='default',
                output_config={'effort': EFFORT, 'format': {'type': 'json_schema', 'schema': ANSWER_SCHEMA}})
        except TypeError as problem:                     # the SDK found no credentials
            self.messages.pop()
            raise NoClaude('No Claude credentials: run `ant auth login` or set ANTHROPIC_API_KEY, then restart the app.') from problem
        except BaseException:
            self.messages.pop()
            raise
        if response.stop_reason in ('refusal', 'max_tokens'):
            self.messages.pop()
            return f'(nothing done: Claude stopped with {response.stop_reason})', []
        self.messages.append({'role': 'assistant', 'content': response.content})
        return parse_answer(next(block.text for block in response.content if block.type == 'text'))


class ClaudeCodeBrain:
    """Claude Code (`claude -p`), one question per turn with the conversation so far written into it."""
    kind = 'claude-code'

    def __init__(self, claude=None, run=subprocess.run):
        self.claude, self.run, self.turns = claude or T.claude_code(), run, []
        if not self.claude:
            raise NoClaude('Claude Code is not installed (or TABLEFILL_NO_CLAUDE_CODE is set).')

    def question(self, request, objects_text):
        past = ''.join(f'\nUser: {said}\nYou: {json.dumps(answered)}\n' for said, answered in self.turns[-12:])
        return (SYSTEM_PROMPT + ('\n\nThe conversation so far:\n' + past if past else '')
                + f'\n\nObjects now:\n{objects_text}\n\nRequest: {request}\n\n'
                + 'Reply with JSON only, no other text: {"reply": "...", "actions": [{"action": "...", "theme": "", "count": 0, '
                  '"objects": [], "colour": "", "strength": 0}]}')

    def answer(self, request, objects_text, picture=None):
        command = [self.claude, '-p', '--output-format', 'json', '--no-session-persistence', '--model', MODEL, '--tools', '', '--safe-mode']
        with tempfile.TemporaryDirectory() as empty:
            try:
                done = self.run(command, input=self.question(request, objects_text), capture_output=True, text=True,
                                timeout=CLAUDE_CODE_TIMEOUT, cwd=empty, env=T.fresh_environment())
            except subprocess.TimeoutExpired:
                raise NoClaude(f'Claude Code did not answer within {CLAUDE_CODE_TIMEOUT} s.') from None
        try:
            reply = json.loads(done.stdout)
        except json.JSONDecodeError:
            reply = None
        if done.returncode != 0 or not isinstance(reply, dict) or reply.get('is_error'):
            said = (reply.get('result') if isinstance(reply, dict) else None) or done.stderr.strip() or done.stdout.strip()
            raise NoClaude(f'Claude Code could not answer (is it signed in? run `claude` once to check): {str(said)[:300]}')
        text, actions = parse_answer(str(reply.get('result', '')))
        self.turns.append((request, {'reply': text, 'actions': actions}))
        return text, actions


def make_brain(kind='auto', client=None):
    """api if asked or if ANTHROPIC_API_KEY is set, else Claude Code if it is installed; raises NoClaude otherwise."""
    import os
    if kind == 'api' or client is not None or (kind == 'auto' and os.environ.get('ANTHROPIC_API_KEY')):
        return ApiBrain(client)
    if kind in ('auto', 'claude-code'):
        return ClaudeCodeBrain()
    raise NoClaude(f'unknown brain {kind!r}')
