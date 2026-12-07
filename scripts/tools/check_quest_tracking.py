"""Observe Quest Touch tracking for a bounded interval, using only the headset."""

import argparse
import json
import math
import time

from teleoperators.oculus_teleoperator.oculus.tracking_reader import TrackingSpaceOculusReader


def observe(reader, seconds):
    sides = {
        side: {"touch_frames": 0, "wrist_frames": 0, "overlap_frames": 0, "calibrated_frames": 0,
               "source_frames": {"touch": 0, "optical": 0, "hold": 0}, "last_frame": None}
        for side in ("l", "r")
    }
    seen = set()
    native_frames = both_touch = 0
    first_native = last_native = None
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        status = reader.get_tracking_status()
        frame_id = status["frame_id"]
        received = status["received_at"]
        key = frame_id if frame_id is not None else received
        if key is not None and key not in seen:
            seen.add(key)
            if frame_id is not None:
                native_frames += 1
                if first_native is None:
                    first_native = frame_id
                last_native = frame_id
            if all(status[side]["touch_tracked"] for side in sides):
                both_touch += 1
            for side, counts in sides.items():
                hand = status[side]
                counts["touch_frames"] += hand["touch_tracked"]
                counts["wrist_frames"] += hand["wrist_tracked"]
                counts["overlap_frames"] += hand["touch_tracked"] and hand["wrist_tracked"]
                counts["calibrated_frames"] += hand["calibrated"]
                counts["source_frames"][hand["source"]] += 1
                counts["last_frame"] = hand
        time.sleep(min(0.003, max(0.0, deadline - time.monotonic())))

    # One status snapshot covers both sides and the producer timestamp atomically.
    latest = reader.get_tracking_status()
    return {
        "status": "BOTH_CONTROLLERS_OK" if both_touch else (
            "NO_SIMULTANEOUS_TOUCH" if seen else "NO_FRESH_FRAMES"),
        "observed_frames": len(seen),
        "multimodal_frames": native_frames,
        "both_touch_same_frame": both_touch,
        "native_frame_fields": ["session", "recenter", "frame_time_us"],
        "first_native_frame": first_native,
        "last_native_frame": last_native,
        "sides": sides,
        "latest": latest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=10.0, help="Observation time in seconds (default 10)")
    parser.add_argument("--optical", action="store_true", help="Inspect the optional multimodal reader")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and greater than zero")
    reader = TrackingSpaceOculusReader(ip_address=None, optical_fallback=args.optical)
    try:
        report = observe(reader, args.seconds)
    finally:
        reader.stop()
    print(json.dumps(report, indent=2))
    return 0 if report["both_touch_same_frame"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
