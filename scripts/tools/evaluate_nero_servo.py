"""Reviewable single-arm Nero servo acceptance check; importing never opens hardware.

Without --host this prints/saves an offline plan. With --host it reads protocol
and status only. Motion requires --execute --side left|right, clear workspace,
and an operator ready to release control. This tool never Homes, enables joints,
opens cameras, or commands grippers. TCP measurements are SDK estimates, not
external metrology. Deltas use the selected ARM BASE, not the shared world frame.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

# Load only the pure geometry/receipt helper, avoiding package __init__ imports
# of robot adapters and camera dependencies. No SDK or server is constructed.
_spec = importlib.util.spec_from_file_location(
    "_nero_evaluation_physical_protocol",
    Path(__file__).resolve().parents[2] / "robots/dual_agilex_nero/physical_protocol.py",
)
_geometry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_geometry)
PROTOCOL = _geometry.PROTOCOL
TCP_IN_NATIVE = [0.201, 0.0, -0.0235, 1.0, 0.0, 0.0, 0.0]
MAX_TRANSLATION_M = 0.002
MAX_ROTATION_DEG = 0.5
DEFAULT_TRANSLATION_M = 0.001
DEFAULT_ROTATION_DEG = 0.3
REANCHOR_TRANSLATION_ALLOWANCE_M = 0.001
REANCHOR_ROTATION_ALLOWANCE_DEG = 0.2
HOLD_SECONDS = 2.0
RATE_HZ = 30.0


def plan(translation_m=DEFAULT_TRANSLATION_M, rotation_deg=DEFAULT_ROTATION_DEG):
    for value, maximum, name in (
        (translation_m, MAX_TRANSLATION_M, "translation_m"),
        (rotation_deg, MAX_ROTATION_DEG, "rotation_deg"),
    ):
        if not np.isfinite(value) or not 0 < value <= maximum:
            raise ValueError(f"{name} must be finite and within (0, {maximum}]")
    r = float(np.deg2rad(rotation_deg))
    return [
        dict(name="initial_hold", delta=[0.0] * 6),
        dict(name="base_x_positive", delta=[translation_m, 0, 0, 0, 0, 0]),
        dict(name="base_x_return", delta=[-translation_m, 0, 0, 0, 0, 0]),
        dict(name="tcp_base_z_rotation_positive", delta=[0, 0, 0, 0, 0, r]),
        dict(name="tcp_base_z_rotation_return", delta=[0, 0, 0, 0, 0, -r]),
    ]


def validate_protocol(protocol):
    expected = dict(
        protocol=PROTOCOL,
        clutch_gate="explicit_hold_v1",
        pose_frame="arm_base", orientation="rotvec", rotation_delta="spatial_left_multiply",
        position_unit="m", rotation_unit="rad",
        receipt_semantics="accepted_bounded_cartesian_target",
    )
    if not isinstance(protocol, dict) or any(protocol.get(k) != v for k, v in expected.items()):
        raise RuntimeError("Required explicit Grip gate / bounded settling / v2 geometry protocol is missing")
    if protocol.get("controller") == "direct_pose_ik":
        if (protocol.get("controller_revision") != "bounded_direct_pose_ik_v19"
                or protocol.get("command_delivery") != "one_target_one_js_v1"
                or protocol.get("reference_tracking") != "accepted_command_fk_v1"
                or protocol.get("ik_bounds") != "original_output_box_v1"
                or protocol.get("partial_target") != "command_fk_receipt_v1"):
            raise RuntimeError("Expected reviewed per-command direct IK protocol")
    elif protocol.get("controller") != "differential_servo":
        raise RuntimeError("Unknown Nero control path")
    elif protocol.get("bounded_settling") not in (
            "task_only_finite_window_v1", "disabled_teleop_joint_hold_v1"):
        raise RuntimeError("Required bounded settling or explicit joint hold policy is missing")
    if not np.allclose(_geometry.vector6(protocol.get("tcp_offset_rpy")), 0, atol=1e-12, rtol=0):
        raise RuntimeError("Native SDK TCP offset must be zero for the reviewed Nero tool transform")


def healthy(status, side, *, require_idle=True):
    joints = status.get("joint_enabled") if isinstance(status, dict) else None
    if not (isinstance(status, dict) and status.get("arm_status") == 0
            and status.get("all_joints_enabled") is True
            and isinstance(joints, (list, tuple)) and len(joints) == 7
            and all(value is True for value in joints)
            and (not require_idle or status.get("motion_status") == 0)):
        raise RuntimeError(f"{side} arm health/idle state is not confirmed: {status}")


def validate_workers(statuses, executing_side=None):
    if not isinstance(statuses, dict):
        raise RuntimeError("Missing servo worker status")
    for side in ("left", "right"):
        # get_cartesian_servo_status returns ONLY instantiated workers. Absence
        # means no worker exists; an existing worker must report explicit state.
        worker = statuses.get(side + "_robot")
        if worker is None:
            continue
        if not isinstance(worker, dict) or worker.get("fault") is not None:
            raise RuntimeError(f"{side} servo state is unknown or faulted")
        if side != executing_side:
            if any(worker.get(k) is not False for k in ("active", "enabled", "stopping")):
                raise RuntimeError(f"{side} servo is already active/enabled/stopping; do not share control")
        elif worker.get("enabled") is not True or worker.get("stopping") is not False:
            raise RuntimeError(f"{side} evaluation gate unexpectedly disabled or stopping")


def pose_error(target, measured):
    error = _geometry.pose_delta(target, measured)
    return dict(position_error_m=float(np.linalg.norm(error[:3])),
                orientation_error_rad=float(np.linalg.norm(error[3:])),
                measured_minus_target_delta=error.tolist())


def save_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def evaluate(rpc, output, *, execute=False, side=None, translation_m=DEFAULT_TRANSLATION_M,
             rotation_deg=DEFAULT_ROTATION_DEG, clock=time.monotonic, sleep=time.sleep):
    """Run against an injected RPC object; fake RPC/clock support offline tests."""
    stages = plan(translation_m, rotation_deg)
    if execute and side not in ("left", "right"):
        raise ValueError("--execute requires one explicit --side left|right")
    report = dict(schema="nero.servo-evaluation.v1", execute=bool(execute), side=side,
                  mode="execute" if execute else "read_only", delta_frame="selected_arm_base",
                  tcp_in_native=TCP_IN_NATIVE, tcp_position_unit="m", orientation="rotvec_rad",
                  feedback_source="SDK native TCP transformed by reviewed tool offset; not external metrology",
                  hold_seconds=HOLD_SECONDS, requested_rate_hz=RATE_HZ, plan=stages,
                  accepted_target_envelope=dict(translation_m=MAX_TRANSLATION_M, rotation_deg=MAX_ROTATION_DEG),
                  reanchor_allowance=dict(translation_m=REANCHOR_TRANSLATION_ALLOWANCE_M,
                                          rotation_deg=REANCHOR_ROTATION_ALLOWANCE_DEG),
                  sdk_excursion_abort_limits=dict(translation_m=0.003, rotation_deg=1.0),
                  writes=[], stages=[], outcome="incomplete")
    gate_attempted = False
    try:
        report["protocol"] = rpc.get_teleop_protocol()
        report["initial_servo_status"] = rpc.get_cartesian_servo_status()
        report["initial_arm_health"] = {
            arm: getattr(rpc, arm + "_robot_get_arm_status")() for arm in ("left", "right")
        }
        if not execute:
            report["outcome"] = "read_only_complete"
            return report
        validate_protocol(report["protocol"])
        validate_workers(report["initial_servo_status"])
        for arm, status in report["initial_arm_health"].items():
            healthy(status, arm)
        started = clock()
        seen_timestamp, timestamp_changed_at = None, started

        def measure(target=None):
            nonlocal seen_timestamp, timestamp_changed_at
            reply = rpc.get_ee_pose_v2(side)
            if not isinstance(reply, dict) or reply.get("protocol") != PROTOCOL:
                raise RuntimeError("Invalid SDK native TCP feedback protocol")
            native = _geometry.vector6(reply.get("pose"))
            stamp = reply.get("feedback_timestamp")
            if not isinstance(stamp, (int, float)) or not np.isfinite(stamp) or stamp <= 0:
                raise RuntimeError("Missing valid SDK feedback timestamp")
            now = clock()
            if seen_timestamp is not None and stamp < seen_timestamp:
                raise RuntimeError("SDK feedback timestamp regressed")
            if stamp != seen_timestamp:
                seen_timestamp, timestamp_changed_at = stamp, now
            elif now - timestamp_changed_at > 0.1:
                raise RuntimeError("SDK TCP feedback timestamp did not advance for 0.1 s")
            tool = _geometry.tool_pose(native, TCP_IN_NATIVE)
            result = dict(elapsed_s=now-started, feedback=reply, measured_tcp=tool.tolist())
            if target is not None:
                result.update(pose_error(target, tool))
            return result

        report["initial_measurement"] = measure()
        # Recheck immediately before acquiring our gate. The server has no
        # ownership token, so another controlling client must remain stopped.
        validate_workers(rpc.get_cartesian_servo_status())
        gate_attempted = True  # also release if the enable reply is lost
        report["writes"].append(dict(method="set_cartesian_servo_enabled", arm=side, enabled=True))
        report["gate_enable_reply"] = rpc.set_cartesian_servo_enabled(side + "_robot", True)
        baseline_target = None
        previous_target = None
        for stage_plan in stages:
            stage = dict(**stage_plan, samples=[], receipts=[], receipt_checks=[])
            report["stages"].append(stage)
            stage["initial_measurement"] = measure()
            phase_start = clock()
            tick = 0
            last_target = None
            while tick == 0 or clock() - phase_start < HOLD_SECONDS:
                validate_workers(rpc.get_cartesian_servo_status(), executing_side=side)
                for arm in ("left", "right"):
                    status = getattr(rpc, arm + "_robot_get_arm_status")()
                    # The selected arm is allowed to move while this tool owns
                    # its gate; health/enabled checks still apply every cycle.
                    healthy(status, arm, require_idle=arm != side)
                delta = stage_plan["delta"] if tick == 0 else [0.0] * 6
                report["writes"].append(dict(method="servo_p_OL_v2", arm=side, delta=delta))
                receipt = rpc.servo_p_OL_v2(side + "_robot", delta, list(TCP_IN_NATIVE))
                stage["receipts"].append(receipt)
                effective = _geometry.validate_receipt(receipt)
                if receipt.get("robot_arm") != side + "_robot" or receipt.get("accepted") is not True:
                    raise RuntimeError("Motion target rejected or belongs to another arm")
                reference = _geometry.vector6(receipt["reference_pose"])
                if previous_target is not None and np.linalg.norm(
                    _geometry.pose_delta(previous_target, reference)
                ) > 1e-8:
                    raise RuntimeError("Server reference no longer matches the previous accepted target")
                last_target = _geometry.vector6(receipt["target_pose"])
                if baseline_target is None:
                    baseline_target = _geometry.vector6(receipt["reference_pose"])
                    report["baseline_accepted_reference"] = baseline_target.tolist()
                excursion = _geometry.pose_delta(baseline_target, last_target)
                if (np.linalg.norm(excursion[:3]) > MAX_TRANSLATION_M + 1e-8
                        or np.linalg.norm(excursion[3:]) > np.deg2rad(MAX_ROTATION_DEG) + 1e-8):
                    raise RuntimeError("Accepted target exceeds the reviewed small-motion envelope")
                # A legitimate hold->resume anchors the goal to the held joint
                # command FK before adding delta. Its receipt still references
                # the old unfinished goal. Record and strictly bound that extra
                # displacement instead of insisting effective == requested.
                implied_anchor = _geometry.integrate_pose(last_target, -np.asarray(delta))
                reanchor = _geometry.pose_delta(reference, implied_anchor)
                stage["receipt_checks"].append(dict(implied_anchor_pose=implied_anchor.tolist(),
                    reference_to_implied_anchor=reanchor.tolist(), effective_delta=effective.tolist()))
                allowance_p = REANCHOR_TRANSLATION_ALLOWANCE_M if np.any(delta) else 1e-8
                allowance_r = np.deg2rad(REANCHOR_ROTATION_ALLOWANCE_DEG) if np.any(delta) else 1e-8
                if (np.linalg.norm(reanchor[:3]) > allowance_p + 1e-8
                        or np.linalg.norm(reanchor[3:]) > allowance_r + 1e-8):
                    raise RuntimeError("Receipt exceeds the bounded hold-to-resume reanchor allowance")
                previous_target = last_target.copy()
                sample = measure(last_target)
                sample["target_tcp"] = last_target.tolist()
                stage["samples"].append(sample)
                observed = _geometry.pose_delta(report["initial_measurement"]["measured_tcp"],
                                                 sample["measured_tcp"])
                sample["sdk_excursion_from_initial"] = observed.tolist()
                if (np.linalg.norm(observed[:3]) > 0.003
                        or np.linalg.norm(observed[3:]) > np.deg2rad(1.0)):
                    raise RuntimeError("SDK-measured motion exceeded the small-excursion abort limit")
                tick += 1
                sleep(max(0.0, phase_start + tick / RATE_HZ - clock()))
            stage["final_error"] = pose_error(last_target, stage["samples"][-1]["measured_tcp"])
            stage["elapsed_s"] = clock() - phase_start
        report["outcome"] = "completed_sdk_measurement_only"
    except (Exception, KeyboardInterrupt) as exc:
        report["outcome"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
    finally:
        if gate_attempted:
            try:
                report["writes"].append(dict(method="set_cartesian_servo_enabled", arm=side, enabled=False))
                report["gate_release_reply"] = rpc.set_cartesian_servo_enabled(side + "_robot", False)
            except (Exception, KeyboardInterrupt) as exc:
                report["gate_release_error"] = str(exc)
                report["outcome"] = "error_releasing_gate"
        save_report(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="Omit for offline plan; supplying a host defaults to read-only RPC")
    parser.add_argument("--port", type=int, default=4242)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--side", choices=("left", "right"))
    parser.add_argument("--translation-m", type=float, default=DEFAULT_TRANSLATION_M)
    parser.add_argument("--rotation-deg", type=float, default=DEFAULT_ROTATION_DEG)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser.add_argument("--output", type=Path, default=Path("reports") / f"nero_servo_evaluation_{stamp}.json")
    args = parser.parse_args(argv)
    try:
        stages = plan(args.translation_m, args.rotation_deg)
    except ValueError as exc:
        parser.error(str(exc))
    if args.execute and (not args.host or not args.side):
        parser.error("--execute requires --host and one explicit --side left|right")
    if not args.host:
        report = dict(mode="offline_plan", execute=False, hardware_writes=0, delta_frame="selected_arm_base",
                      tcp_in_native=TCP_IN_NATIVE, hold_seconds=HOLD_SECONDS, plan=stages)
        save_report(args.output, report)
    else:
        import zerorpc  # lazy transport import; never imports a robot SDK
        rpc = zerorpc.Client(timeout=2, heartbeat=5)
        report = None
        try:
            rpc.connect(f"tcp://{args.host}:{args.port}")
            report = evaluate(rpc, args.output, execute=args.execute, side=args.side,
                              translation_m=args.translation_m, rotation_deg=args.rotation_deg)
        except (Exception, KeyboardInterrupt) as exc:
            report = dict(mode="connection_error", execute=args.execute, side=args.side,
                          outcome="error", error=dict(type=type(exc).__name__, message=str(exc)))
            save_report(args.output, report)
        finally:
            try:
                rpc.close()
            except (Exception, KeyboardInterrupt) as exc:
                if report is not None:
                    report["transport_close_error"] = str(exc)
                    save_report(args.output, report)
    print(json.dumps(dict(outcome=report.get("outcome", report["mode"]), output=str(args.output)), ensure_ascii=False))
    return 0 if report.get("outcome", "offline_plan") in {
        "offline_plan", "read_only_complete", "completed_sdk_measurement_only"
    } else 1


if __name__ == "__main__":
    raise SystemExit(main())
