"""Verify controller selection using a fake launcher; never start a robot."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize('selection,expected', [(None, 'ik_direct'), ('differential', 'differential'),
                                             ('legacy', 'legacy')])
def test_launcher_default_and_explicit_rollback_are_forwarded(tmp_path, selection, expected):
    source = Path(__file__).resolve().parents[1]/'robots/dual_agilex_nero/start_nero_servo.sh'
    script = tmp_path/source.name
    shutil.copy2(source, script)
    (tmp_path/'start_nero_server.sh').write_text(
        '#!/usr/bin/env bash\nprintf "%s %s" "$NERO_CARTESIAN_SERVO" "$1"\n')
    env = dict(os.environ)
    env.pop('SUDO_USER', None)
    env.pop('NERO_CARTESIAN_SERVO', None)
    if selection is not None:
        env['NERO_CARTESIAN_SERVO'] = selection
    result = subprocess.run(['bash', str(script), '--check'], env=env,
                            check=True, text=True, capture_output=True)
    assert result.stdout == expected+' --check'


def test_invalid_controller_does_not_reach_launcher(tmp_path):
    source = Path(__file__).resolve().parents[1]/'robots/dual_agilex_nero/start_nero_servo.sh'
    script = tmp_path/source.name
    shutil.copy2(source, script)
    sentinel = tmp_path/'started'
    (tmp_path/'start_nero_server.sh').write_text(f'#!/usr/bin/env bash\ntouch {sentinel}\n')
    result = subprocess.run(['bash', str(script), '--check'],
        env={**os.environ, 'NERO_CARTESIAN_SERVO':'typo'}, text=True, capture_output=True)
    assert result.returncode == 2
    assert not sentinel.exists()
