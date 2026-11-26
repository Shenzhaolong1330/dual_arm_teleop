from types import SimpleNamespace
from unittest.mock import Mock
import time

import pytest

from robots.dual_agilex_nero.calibrate_gripper_zero import (
    ERROR_FLAGS, calibrate_confirmed_closed, read_state,
)


def gripper(enabled=False, width=-.005):
    flags = SimpleNamespace(**dict.fromkeys(ERROR_FLAGS, False),
                            driver_enable_status=enabled, homing_status=False)
    status = SimpleNamespace(msg=SimpleNamespace(value=width, force=0., mode="width", foc_status=flags),
                             timestamp=time.time())
    device = Mock()
    device.get_gripper_status.return_value = status
    def zero(timeout):
        status.msg.value=0.
        return True
    device.calibrate_gripper.side_effect=zero
    return device, status


def test_zero_requires_manual_physical_confirmation():
    device,_=gripper()
    with pytest.raises(RuntimeError,match="Manual"):
        calibrate_confirmed_closed(device,physically_closed_confirmed=False)
    device.calibrate_gripper.assert_not_called()


def test_zero_refuses_enabled_driver():
    device,_=gripper(enabled=True)
    with pytest.raises(RuntimeError,match="disabled"):
        calibrate_confirmed_closed(device,physically_closed_confirmed=True)
    device.calibrate_gripper.assert_not_called()


def test_zero_accepts_negative_old_encoder_value_but_requires_ack_and_readback():
    device,_=gripper()
    result=calibrate_confirmed_closed(device,physically_closed_confirmed=True)
    assert result["before"]["width"] == -.005
    assert result["after"]["width"] == 0.
    device.calibrate_gripper.assert_called_once_with(timeout=2.)
    device.move_gripper_m.assert_not_called()


def test_missing_ack_is_not_retried_or_reported_success():
    device,status=gripper(width=0.)
    device.calibrate_gripper.side_effect=None
    device.calibrate_gripper.return_value=False
    with pytest.raises(RuntimeError,match="ACK missing"):
        calibrate_confirmed_closed(device,physically_closed_confirmed=True)
    assert device.calibrate_gripper.call_count == 1


def test_explicit_bridge_diagnostic_needs_physical_endpoint_verification():
    device,status=gripper(width=0.)
    device.calibrate_gripper.side_effect=None
    device.calibrate_gripper.return_value=False
    result=calibrate_confirmed_closed(device,physically_closed_confirmed=True,allow_missing_ack=True)
    assert not result["acknowledged"]
    assert result["verification"] == "physical_endpoint_check_required"
    assert device.calibrate_gripper.call_count == 1
    device.move_gripper_m.assert_not_called()


@pytest.mark.parametrize("fault",["stale","driver_error_status","mode"])
def test_invalid_feedback_prevents_zero(fault):
    device,status=gripper()
    if fault == "stale":status.timestamp-=10
    elif fault == "mode":status.msg.mode="angle"
    else:setattr(status.msg.foc_status,fault,True)
    with pytest.raises(RuntimeError):
        calibrate_confirmed_closed(device,physically_closed_confirmed=True)
    device.calibrate_gripper.assert_not_called()
