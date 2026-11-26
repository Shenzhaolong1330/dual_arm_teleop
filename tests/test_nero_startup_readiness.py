"""A listening RPC port must not imply that disabled Nero motors are ready."""
from types import SimpleNamespace
from unittest.mock import Mock
import time

import pytest

from robots.dual_agilex_nero.startup_readiness import require_arm_ready, prepare_arm_for_startup
from robots.dual_agilex_nero.install_startup_readiness import patch_source


@pytest.mark.parametrize("code,enabled", [
    (6, [False] * 7), (0, [True] * 6), (0, [True] * 6 + [False]),
    (7, [True] * 7), (None, [True] * 7),
])
def test_not_ready_never_passes_or_sends_commands(code, enabled):
    robot = Mock()
    robot.get_arm_status.return_value = (
        None if code is None else SimpleNamespace(msg=SimpleNamespace(arm_status=code))
    )
    robot.get_joints_enable_status_list.return_value = enabled
    with pytest.raises(RuntimeError, match="No home target sent"):
        require_arm_ready(robot, "left", timeout=0)
    robot.enable.assert_not_called()
    robot.reset.assert_not_called()
    robot.move_j.assert_not_called()
    robot.disable.assert_not_called()


def test_normal_and_all_seven_enabled_is_ready():
    robot = Mock()
    robot.get_arm_status.return_value = SimpleNamespace(msg=SimpleNamespace(arm_status=0))
    robot.get_joints_enable_status_list.return_value = [True] * 7
    require_arm_ready(robot, "right", timeout=0)
    robot.enable.assert_not_called()
    robot.move_j.assert_not_called()


def startup_robot(code):
    robot = Mock()
    robot.code = code
    robot.get_arm_status.side_effect = lambda: SimpleNamespace(
        timestamp=time.time(), msg=SimpleNamespace(arm_status=robot.code))
    return robot


@pytest.mark.parametrize("code", [0, 6])
def test_normal_startup_does_not_reset_even_with_recovery_opted_in(code):
    robot = startup_robot(code)
    prepare_arm_for_startup(robot, "left", recover_software_estop=True, timeout=0)
    assert all(call[0] == "get_arm_status" for call in robot.method_calls)


def test_estop_recovery_requires_operator_startup_opt_in(monkeypatch):
    monkeypatch.delenv("NERO_RECOVER_SOFTWARE_ESTOP", raising=False)
    robot = startup_robot(1)
    with pytest.raises(RuntimeError, match="E-stop remains latched"):
        prepare_arm_for_startup(robot, "left", timeout=0)
    robot.reset.assert_not_called()
    robot.enable.assert_not_called()


def test_estop_recovery_resets_once_and_waits_for_new_normal_feedback(monkeypatch):
    monkeypatch.setenv("NERO_RECOVER_SOFTWARE_ESTOP", "1")
    robot = startup_robot(1)
    robot.reset.side_effect = lambda: setattr(robot, "code", 0)
    prepare_arm_for_startup(robot, "left", timeout=.05)
    robot.reset.assert_called_once_with()
    assert [call[0] for call in robot.method_calls] == ["get_arm_status", "reset", "get_arm_status"]


def test_persistent_stop_is_not_retried_or_enabled():
    robot = startup_robot(1)
    with pytest.raises(RuntimeError, match="E-stop remains latched after one reset"):
        prepare_arm_for_startup(robot, "right", recover_software_estop=True, timeout=0)
    robot.reset.assert_called_once_with()
    robot.enable.assert_not_called()
    robot.move_j.assert_not_called()
    robot.move_js.assert_not_called()


@pytest.mark.parametrize("code", [2, 4, 5, 7, 9, 14])
def test_other_faults_are_not_cleared_on_startup(code):
    robot = startup_robot(code)
    with pytest.raises(RuntimeError, match="no reset sent"):
        prepare_arm_for_startup(robot, "left", recover_software_estop=True, timeout=0)
    robot.reset.assert_not_called()
    robot.enable.assert_not_called()


def test_stale_status_cannot_authorize_estop_reset():
    robot = startup_robot(1)
    robot.get_arm_status.side_effect = None
    robot.get_arm_status.return_value = SimpleNamespace(
        timestamp=time.time()-1, msg=SimpleNamespace(arm_status=1))
    with pytest.raises(RuntimeError, match="no fresh arm status"):
        prepare_arm_for_startup(robot, "left", recover_software_estop=True, timeout=0)
    robot.reset.assert_not_called()


def test_startup_patch_is_idempotent_and_recovers_before_mode_and_enable():
    source = '''from startup_readiness import require_arm_ready
class NeroDualArmServer:
    def __init__(self):
            _set_nero_control_mode(self.left_robot, self.left_nero_fw)
            self.left_robot.enable(255)
            require_arm_ready(self.left_robot, "left")
            _set_nero_control_mode(self.right_robot, self.right_nero_fw)
            self.right_robot.enable(255)
            require_arm_ready(self.right_robot, "right")
'''
    patched = patch_source(source)
    assert patch_source(patched) == patched
    for side in ("left", "right"):
        assert patched.index(f'prepare_arm_for_startup(self.{side}_robot') < patched.index(
            f'_set_nero_control_mode(self.{side}_robot') < patched.index(f'self.{side}_robot.enable')
