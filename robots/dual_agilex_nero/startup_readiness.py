"""Read-only readiness gate and explicitly opted-in startup E-stop recovery."""
import logging
import math
import os
import time

log = logging.getLogger(__name__)


def _fresh_status(robot, side, timeout, *, newer_than=None):
    deadline = time.monotonic()+timeout
    while True:
        status = robot.get_arm_status()
        if status is not None:
            stamp = float(status.timestamp)
            clock = time.time() if stamp > 1e8 else time.monotonic()
            age = clock-stamp
            if (math.isfinite(age) and -.05 <= age <= .15
                    and (newer_than is None or stamp > newer_than)):
                return status
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{side}: no fresh arm status; startup aborted before enable")
        time.sleep(.02)


def prepare_arm_for_startup(robot, side, *, recover_software_estop=None, timeout=1.5):
    """Before enable: reset an E-stop once, only for an opted-in operator start.

    Never sends a position target, enables/disables joints, or operates a
    gripper. Other faults are not cleared. A persistent stop aborts startup.
    """
    if recover_software_estop is None:
        recover_software_estop = os.getenv("NERO_RECOVER_SOFTWARE_ESTOP", "0") == "1"
    status = _fresh_status(robot, side, timeout)
    code = int(status.msg.arm_status)
    if code in (0, 6):
        return
    if code != 1:
        raise RuntimeError(f"{side}: arm fault {code}; startup aborted before enable; no reset sent")
    if not recover_software_estop:
        raise RuntimeError(
            f"{side}: electronic E-stop remains latched; restart with "
            "bash ~/szl_ws/start_nero_servo.sh after checking the scene. No reset or enable sent."
        )
    before = float(status.timestamp)
    log.warning("[STARTUP] %s: electronic E-stop latched; sending one motion-state reset", side)
    robot.reset()
    deadline = time.monotonic()+timeout
    while True:
        status = _fresh_status(robot, side, max(0., deadline-time.monotonic()), newer_than=before)
        code = int(status.msg.arm_status)
        if code in (0, 6):
            log.info("[STARTUP] %s: motion-state reset confirmed (arm_status=%s)", side, code)
            return
        if code != 1:
            raise RuntimeError(f"{side}: reset reported fault {code}; no enable or home target sent")
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"{side}: E-stop remains latched after one reset; check the controller and stop condition. "
                "No automatic retry, enable or home target sent."
            )
        time.sleep(.02)


def require_arm_ready(robot, side, timeout=0.5):
    """Verify feedback after enable; never enable, reset, stop or move an arm."""
    deadline = time.monotonic() + timeout
    while True:
        status = robot.get_arm_status()
        enabled = list(robot.get_joints_enable_status_list())
        code = None if status is None else int(status.msg.arm_status)
        if code == 0 and len(enabled) == 7 and all(enabled):
            return
        if time.monotonic() >= deadline:
            label = "JOINT_BRAKE_NOT_RELEASED" if code == 6 else str(code)
            raise RuntimeError(
                f"{side}: arm not ready: arm_status={code} ({label}), "
                f"joint_enabled={enabled}. No home target sent. "
                "Check CAN transmission and controller state; RPC startup aborted."
            )
        time.sleep(0.02)
