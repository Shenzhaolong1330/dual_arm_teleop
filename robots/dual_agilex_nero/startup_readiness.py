"""Read-only readiness verification for the separately deployed Nero server."""
import time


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
