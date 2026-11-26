"""Nero/Pika zero calibration with an explicit manual closed-position barrier.

Run in the NUC nero-server conda environment. Preview is the default. --apply
requires the RPC server to be stopped, holds its startup lock, disables ONLY
the grippers, and waits for manual closure and hands-clear confirmation.
No arm enable, disable, stop, joint or Cartesian motion commands are issued.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import socket
import sys
import time

ERROR_FLAGS = ("voltage_too_low", "motor_overheating", "driver_overcurrent",
               "driver_overheating", "sensor_status", "driver_error_status")


def read_state(gripper):
    status = gripper.get_gripper_status()
    if status is None or not 0 <= time.time() - status.timestamp < .5:
        raise RuntimeError("Missing/stale gripper feedback")
    if status.msg.mode != "width":
        raise RuntimeError("Expected width-mode gripper")
    flags = {key: bool(getattr(status.msg.foc_status, key)) for key in
             ERROR_FLAGS + ("driver_enable_status", "homing_status")}
    if any(flags[key] for key in ERROR_FLAGS):
        raise RuntimeError(f"Gripper driver fault: {flags}")
    width, force = float(status.msg.value), float(status.msg.force)
    import math
    if not math.isfinite(width) or not math.isfinite(force):
        raise RuntimeError("Nonfinite gripper feedback")
    return dict(width=width, force=force, flags=flags,
                feedback_timestamp=float(status.timestamp))


def calibrate_confirmed_closed(gripper, *, physically_closed_confirmed, allow_missing_ack=False):
    """Never infer physical closure from the encoder's existing zero."""
    if physically_closed_confirmed is not True:
        raise RuntimeError("Manual physical closure and hands-clear confirmation required")
    before = read_state(gripper)
    if before["flags"]["driver_enable_status"]:
        raise RuntimeError("Gripper must be verified disabled before setting zero")
    # Write only once. A missing ACK does not prove that a persistent write failed.
    acknowledged = gripper.calibrate_gripper(timeout=2.)
    deadline = time.monotonic() + 1.
    while True:
        after = read_state(gripper)
        if abs(after["width"]) < .0003:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Zero readback not reached; ACK={acknowledged}, feedback={after}")
        time.sleep(.02)
    if acknowledged is not True and not allow_missing_ack:
        raise RuntimeError("Zero appears changed but ACK missing; no retry or movement sent")
    return dict(before=before, after=after, acknowledged=acknowledged is True,
                verification="ack_and_encoder" if acknowledged is True else "physical_endpoint_check_required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--zero-sides", nargs="+", choices=("left", "right"), default=["left", "right"],
                        help="Explicit continuation: do not rewrite an already attempted side")
    parser.add_argument("--allow-missing-ack", action="store_true",
                        help="Nero bridge diagnosis: one write only, then physical endpoint verification required")
    args = parser.parse_args()
    if not args.apply:
        print("Preview: stop RPC; lock startup; disable grippers only; wait for CLOSED confirmation;")
        print("then set each zero once, verify, open to 95mm and close at 2N; no arm commands")
        return
    config = json.loads((args.runtime / "config/server.json").read_text())
    sys.path.insert(0, str(args.runtime / "src/agilex_teleop"))
    from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel
    readers = {}
    report = dict(arm_motion_commands=0, calibration={}, phases=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (args.runtime / ".start-nero.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with socket.socket() as connection:
            connection.settimeout(.5)
            if connection.connect_ex((config["bind_ip"], int(config["port"]))) == 0:
                raise RuntimeError("Stop the RPC server before manual gripper calibration")
        try:
            for side in ("left", "right"):
                cfg = create_agx_arm_config(robot=ArmModel.NERO,
                    firmeware_version=config[side+"_firmware"], comm="can", channel="can_"+side)
                robot = AgxArmFactory.create_arm(cfg)
                gripper = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
                readers[side] = robot, gripper
                robot.connect()
            time.sleep(.3)
            report["initial"] = {side: read_state(g) for side, (_, g) in readers.items()}
            for _, gripper in readers.values():
                gripper.disable_gripper()
            deadline = time.monotonic()+2.
            while True:
                states = {side: read_state(g) for side, (_, g) in readers.items()}
                if all(not state["flags"]["driver_enable_status"] for state in states.values()):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("Gripper disable not verified; do not touch grippers")
                time.sleep(.02)
            report["disabled"] = states
            print("GRIPPERS_DISABLED_VERIFIED " + json.dumps(states), flush=True)
            print("Manually close both grippers gently; remove hands. Type CLOSED only after physical confirmation.", flush=True)
            if input().strip() != "CLOSED":
                raise RuntimeError("Calibration aborted; no zero write or re-enable sent")
            # Check no one re-enabled either driver during the manual step.
            stable = {side: read_state(g) for side, (_, g) in readers.items()}
            time.sleep(.3)
            for side, (_, gripper) in readers.items():
                state = read_state(gripper)
                if state["flags"]["driver_enable_status"] or abs(state["width"]-stable[side]["width"]) > .0002:
                    raise RuntimeError("Gripper enabled or moving; no calibration")
            for side, (_, gripper) in readers.items():
                if side not in args.zero_sides:
                    report["calibration"][side] = {"skipped": True, "verification": "previous_write_not_repeated"}
                    continue
                report["calibration"][side] = {"requested_once": True, "before": read_state(gripper)}
                report["calibration"][side] = calibrate_confirmed_closed(
                    gripper, physically_closed_confirmed=True, allow_missing_ack=args.allow_missing_ack)
                print("ZERO_RESULT " + side + " " + json.dumps(report["calibration"][side]), flush=True)
            for width, duration in ((0.,1.), (.095,3.), (0.,3.)):
                for _, gripper in readers.values():
                    gripper.move_gripper_m(value=width, force=2.)
                phase = dict(target_width=width, force=2., samples=[])
                report["phases"].append(phase)
                deadline = time.monotonic()+duration
                while time.monotonic() < deadline:
                    phase["samples"].append({side: read_state(g) for side, (_,g) in readers.items()})
                    time.sleep(.05)
                print("TEST_TARGET " + json.dumps(dict(target=width, last=phase["samples"][-1])), flush=True)
        finally:
            args.output.write_text(json.dumps(report, indent=2)+"\n")
            for robot, gripper in readers.values():
                robot.disconnect()  # no arm Stop/disable or gripper commands on abort


if __name__ == "__main__":
    main()
