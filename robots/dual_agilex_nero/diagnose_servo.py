"""Read-only Nero servo snapshot: never enables, resets or sends targets.

Run in the telelop conda environment, during or just after a reported issue.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import zerorpc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", default="192.168.2.103")
    parser.add_argument("--port", type=int, default=4242)
    parser.add_argument("--seconds", type=float, default=2.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seconds <= 10:
        parser.error("--seconds must be 0..10")
    report = dict(hardware_writes=0, samples=[])
    rpc = zerorpc.Client(timeout=5, heartbeat=5)
    rpc.connect(f"tcp://{args.ip}:{args.port}")
    try:
        report["protocol"] = rpc.get_teleop_protocol()
        report["status"] = rpc.get_cartesian_servo_status()
        if (report["protocol"].get("redundancy_control") == "projected_clutch_posture_v1"
                or report["protocol"].get("controller") == "direct_pose_ik"):
            report["trace"] = rpc.get_cartesian_servo_trace()
        else:
            report["trace_unavailable"] = "Old Server: projected posture diagnostics not installed"
        started = time.monotonic()
        while time.monotonic()-started < args.seconds:
            sample = dict(local_monotonic=time.monotonic(), arms={})
            for side in ("left", "right"):
                sample["arms"][side] = dict(
                    joints=getattr(rpc, side+"_robot_get_joint_positions")(),
                    status=getattr(rpc, side+"_robot_get_arm_status")(),
                    tcp=rpc.get_ee_pose_v2(side))
            report["samples"].append(sample)
            time.sleep(.1)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        rpc.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2)+"\n")
        print(f"Read-only servo snapshot saved to {args.output}")


if __name__ == "__main__":
    main()
