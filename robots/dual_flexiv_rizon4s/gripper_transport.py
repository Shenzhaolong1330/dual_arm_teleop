"""Bound GN01 device writes and serialize them with the arm's RDK stream.

RDK 1.9 Stop forwards measured width without the Move endpoint clamp. GN01
feedback can exceed its nominal stroke slightly, including after force control.
Use the same targetWidth/targetVel hold command with an explicitly bounded
target; do not change force, initialize the device, or retry rejected writes.
"""
from collections import deque
import logging
import math

logger = logging.getLogger(__name__)
GN01_WIDTH_MARGIN_M = 0.0001
SDK_ENDPOINT_MARGIN = 0.0001


def command_width_limits(params, minimum, maximum, *, gn01=False):
    hardware_min = params["min_width"] if isinstance(params, dict) else params.min_width
    hardware_max = params["max_width"] if isinstance(params, dict) else params.max_width
    values = [float(v) for v in (minimum, maximum, hardware_min, hardware_max)]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Non-finite gripper width limits")
    lower = max(values[0], values[2])
    upper = min(values[1], values[3]-(GN01_WIDTH_MARGIN_M if gn01 else 0.0))
    if lower >= upper:
        raise ValueError("Configured and hardware gripper width ranges do not overlap")
    return lower, upper


class GuardedGripper:
    """Share the arm's lock; all SDK gripper calls enter through this wrapper."""

    def __init__(self, gripper, device, name, lock, robot, *, minimum, maximum, side):
        self._gripper, self._device, self._name = gripper, device, name
        self._lock, self._robot = lock, robot
        self._minimum, self._maximum, self._side = minimum, maximum, side
        self._gn01 = name == "Flexiv-GN01"
        self._failure = None
        self._stop_failure = None
        self._stop_clip_count = 0
        self._recent = deque(maxlen=8)

    def _ready(self):
        if self._failure is not None:
            raise RuntimeError(f"{self._side} gripper command failed; reconnect required: {self._failure}") from self._failure
        if self._robot.fault() is True:
            self._failure = RuntimeError(f"{self._side} Flexiv arm faulted; gripper command not sent")
            logger.error("[FLEXIV] %s arm fault; recent gripper commands=%s",
                         self._side, list(self._recent))
            raise self._failure

    def _send(self, label, method, *args):
        self._ready()
        self._recent.append((label, args))
        try:
            result = method(*args)
            if self._robot.fault() is True:
                raise RuntimeError(f"{self._side} arm faulted after gripper {label}")
            return result
        except Exception as exc:
            self._failure = exc
            logger.error("[FLEXIV] %s gripper delivery failed; recent SDK commands=%s",
                         self._side, list(self._recent))
            raise

    def Move(self, width, velocity, force):
        with self._lock:
            self._ready()
            lower, upper = command_width_limits(self._gripper.params(), self._minimum,
                                                 self._maximum, gn01=self._gn01)
            if not all(math.isfinite(float(v)) for v in (width, velocity, force)):
                raise ValueError("Non-finite gripper command")
            target = max(lower, min(upper, float(width)))
            return self._send("Move", self._gripper.Move, target, velocity, force)

    def Grasp(self, force):
        with self._lock:
            if not math.isfinite(float(force)):
                raise ValueError("Non-finite gripper force")
            return self._send("Grasp", self._gripper.Grasp, force)

    def settled_width_tolerance(self):
        """Use the GN01's reported arrival tolerance, capped at 2 mm.

        This only affects stopped-state arrival checks, never command bounds.
        A failed/invalid parameter read retains the adapter's stricter default.
        """
        with self._lock:
            if not self._gn01:
                return 0.0
            try:
                tolerance = float(self._device.params(self._name)["widthTolerance"])
            except (KeyError, TypeError, ValueError, RuntimeError):
                return 0.0
            return min(0.002, tolerance) if math.isfinite(tolerance) and tolerance > 0 else 0.0

    def Stop(self):
        with self._lock:
            # A failed move must not be retried by the input watchdog/cleanup.
            # A healthy stop can still replace an earlier failed command.
            if self._robot.fault() is True:
                self._failure = RuntimeError(f"{self._side} Flexiv arm faulted; skip gripper stop write")
                raise self._failure
            if self._stop_failure is not None:
                raise RuntimeError(f"{self._side} previous gripper stop failed; no automatic retry") from self._stop_failure
            if not self._gn01:
                return self._gripper.Stop()
            params = self._gripper.params()
            # Hold where it is, even outside a narrower configured task range.
            # Stopping must not pull a valid physical width back into that range.
            lower, upper = command_width_limits(params, params.min_width, params.max_width, gn01=True)
            width = float(self._gripper.states().width)
            # Allow only the same small feedback tolerance as the aperture
            # controller; never turn corrupt feedback into a large correction.
            if not math.isfinite(width) or not float(params.min_width)-.002 <= width <= float(params.max_width)+.002:
                raise RuntimeError(f"{self._side} GN01 cannot hold invalid width feedback: {width}")
            low_vel, high_vel = float(params.min_vel), float(params.max_vel)
            if not (math.isfinite(low_vel) and math.isfinite(high_vel)
                    and 0 < low_vel <= high_vel):
                raise ValueError("Invalid GN01 velocity limits")
            target = max(lower, min(upper, width))
            if abs(target-width) > 1e-8:
                self._stop_clip_count += 1
                if self._stop_clip_count <= 3 or self._stop_clip_count % 100 == 0:
                    logger.warning(
                        "[FLEXIV] %s GN01 Stop width %.8f -> bounded targetWidth %.8f m "
                        "(hardware=[%.8f, %.8f])", self._side, width, target,
                        params.min_width, params.max_width,
                    )
            velocity = min(high_vel, low_vel+SDK_ENDPOINT_MARGIN)
            command = {"targetWidth": target, "targetVel": velocity}
            self._recent.append(("bounded Stop", command))
            try:
                # Exactly the two parameters used by RDK Stop. Preserve the
                # existing force setting rather than substituting a new Move.
                return self._device.Command(self._name, command)
            except Exception as exc:
                self._failure = exc
                self._stop_failure = exc
                logger.error("[FLEXIV] %s bounded gripper stop failed; recent commands=%s",
                             self._side, list(self._recent))
                raise

    def __getattr__(self, name):
        method = getattr(self._gripper, name)
        if not callable(method):
            return method

        def call(*args, **kwargs):
            with self._lock:
                if name == "Init":
                    self._ready()
                return method(*args, **kwargs)
        return call
