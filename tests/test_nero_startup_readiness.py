"""A listening RPC port must not imply that disabled Nero motors are ready."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robots.dual_agilex_nero.startup_readiness import require_arm_ready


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
