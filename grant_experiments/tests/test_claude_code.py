"""Asking Claude Code about a new theme, with a stand-in `claude` program (no real Claude Code, nothing billed)."""
import json
import os
import shutil
import stat
import sys

import pytest

from tablefill import model, theme

STAND_IN = '''#!{python}
import json, os, sys
question = sys.stdin.read()
record = {{'argv': sys.argv[1:], 'folder': os.listdir('.'), 'question_length': len(question),
           'tied_to_a_session': any(k in os.environ for k in ('CLAUDECODE', 'CLAUDE_CODE_SESSION_ID')),
           'kept_sign_in': os.environ.get('CLAUDE_CONFIG_DIR')}}
open({record_path!r}, 'w').write(json.dumps(record))
print(json.dumps({reply}))
sys.exit({exit_code})
'''


@pytest.fixture(scope='module')
def names():
    return model.load().class_names


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """Writes a stand-in `claude` that answers with this reply, puts it first on PATH, and keeps themes.json apart."""
    themes_file = tmp_path / 'themes.json'
    shutil.copy(theme.THEMES_FILE, themes_file)
    monkeypatch.setattr(theme, 'THEMES_FILE', themes_file)
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    monkeypatch.delenv('TABLEFILL_NO_CLAUDE_CODE', raising=False)
    monkeypatch.setenv('CLAUDECODE', '1')                    # as if run from inside a Claude Code session
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', '/somewhere')
    monkeypatch.setenv('PATH', f'{tmp_path / "bin"}{os.pathsep}{os.environ["PATH"]}')
    record_path = tmp_path / 'record.json'

    def make(reply, exit_code=0):
        program = tmp_path / 'bin' / 'claude'
        program.parent.mkdir(exist_ok=True)
        program.write_text(STAND_IN.format(python=sys.executable, record_path=str(record_path), reply=repr(reply), exit_code=exit_code))
        program.chmod(program.stat().st_mode | stat.S_IEXEC)
        return lambda: json.loads(record_path.read_text())
    return make


def test_claude_code_answers_a_new_theme_once(stand_in, names):
    answer = {'table_type': 'office_table', 'scores': {'pen': 1.0, 'notebook': 0.5, 'not_a_type': 1.0},
              'required': ['pen'], 'excluded': ['knife']}
    record = stand_in({'type': 'result', 'is_error': False, 'result': 'Here it is:\n' + json.dumps(answer)})
    chosen = theme.resolve('a test-only theme', names)
    assert chosen.origin == 'claude code' and chosen.table_type == 'office_table'
    assert chosen.scores == {'pen': 1.0, 'notebook': 0.5}                  # unknown types dropped
    assert chosen.required == ['pen'] and chosen.excluded == ['knife']
    asked = record()
    assert asked['argv'][:1] == ['-p'] and asked['argv'][asked['argv'].index('--tools') + 1] == ''
    assert asked['folder'] == [] and asked['question_length'] > 1000      # an empty folder; the question on stdin
    assert not asked['tied_to_a_session'] and asked['kept_sign_in'] == '/somewhere'
    assert theme.saved_themes()['a test-only theme']['origin'] == 'claude code'
    stand_in({'type': 'result', 'is_error': True, 'result': 'should not be asked again'}, exit_code=1)
    assert theme.resolve('a test-only theme', names).origin == 'saved'


def test_claude_code_problem_is_reported(stand_in, names):
    stand_in({'type': 'result', 'is_error': True, 'result': 'Not logged in'}, exit_code=1)
    with pytest.raises(LookupError, match='Not logged in'):
        theme.resolve('another test-only theme', names)
    assert 'another test-only theme' not in theme.saved_themes()
