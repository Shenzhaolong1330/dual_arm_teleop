"""Official Wuji Hand 2 adapter with SDK-ordered position feedback and commands."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections.abc import Generator, Sequence
from dataclasses import dataclass

import numpy as np


logger = logging.getLogger(__name__)
JOINT_COUNT = 20
# Preserve the SDK's flat firmware order in datasets and replay. The node IDs
# contain reserved tactile slots and are not suitable as array indices.
WUJI_JOINT_NAMES = tuple(f"joint_{index:02d}" for index in range(JOINT_COUNT))
MIN_POSITION_FIRMWARE = (3, 0, 0)
MIN_MIT_V2_FIRMWARE = (3, 1, 1)
# Wuji Hand 2.2 MIT_V2 Initial Power-On and Debugging profile in firmware order.
# https://docs.wuji.tech/docs/en/wuji-hand/latest/best-practices#initial-power-on-and-debugging-configuration
# Kp is N·m/rad, Kd is N·m·s/rad, and effort ceilings are N·m.
MIT_V2_DEBUG_GAINS = (
    (4.103175, 0.082063), (3.516865, 0.070337), (2.198413, 0.043968), (1.318452, 0.026369),
    (4.103175, 0.082063), (1.659722, 0.033194), (1.659722, 0.033194), (1.659722, 0.033194),
    (4.103175, 0.082063), (1.659722, 0.033194), (1.659722, 0.033194), (1.659722, 0.033194),
    (4.103175, 0.082063), (1.659722, 0.033194), (1.659722, 0.033194), (1.659722, 0.033194),
    (4.425595, 0.088512), (1.106151, 0.022123), (1.106151, 0.022123), (1.106151, 0.022123),
)
MIT_V2_DEBUG_EFFORT_NM = (
    0.33088, 0.2836, 0.17728, 0.10632,
    0.33088, 0.13384, 0.13384, 0.13384,
    0.33088, 0.13384, 0.13384, 0.13384,
    0.33088, 0.13384, 0.13384, 0.13384,
    0.35688, 0.0892, 0.0892, 0.0892,
)


def checked_joint_positions(positions: Sequence[float]) -> np.ndarray:
    """Validate one complete vector in radians, without changing the joint order."""
    values = np.asarray(positions, dtype=np.float64)
    if values.shape != (JOINT_COUNT,) or not np.isfinite(values).all():
        raise ValueError("Wuji requires 20 finite joint positions in firmware order")
    if (np.abs(values) > np.finfo(np.float32).max).any():
        raise ValueError("Wuji joint positions must be finite on the float32 wire")
    return values


@dataclass
class _PositionTransition:
    goal: np.ndarray
    remaining: int
    smooth_steps: int = 0

    def next_position(self, previous: np.ndarray) -> np.ndarray:
        if self.remaining <= 1:
            return self.goal
        if not self.smooth_steps:
            return previous + (self.goal - previous) / self.remaining
        start = 1.0 - self.remaining / self.smooth_steps
        end = start + 1.0 / self.smooth_steps
        ease_start = start * start * (3.0 - 2.0 * start)
        ease_end = end * end * (3.0 - 2.0 * end)
        # Apply only this tick's remaining fraction. Updating the goal does not
        # replace the last command or restart the transition for small changes.
        fraction = (ease_end - ease_start) / (1.0 - ease_start)
        return previous + fraction * (self.goal - previous)


class WujiHand2Adapter:
    """Connect read-only; acquire motor control only on an explicit arm() call."""

    def __init__(
        self,
        side: str,
        address: str,
        *,
        serial: str | None = None,
        dry_run: bool = False,
        command_fps: float = 30.0,
        publish_fps: float | None = None,
        control_mode: str = "position",
        jump_threshold_rad: float | None = None,
        jump_duration_sec: float = 0.20,
    ):
        if side not in ("left", "right"):
            raise ValueError("Wuji side must be left or right")
        if not address:
            raise ValueError("A Wuji Hand 2 network address is required")
        if not math.isfinite(command_fps) or command_fps <= 0:
            raise ValueError("command_fps must be positive")
        if publish_fps is not None and (not math.isfinite(publish_fps) or publish_fps <= 0):
            raise ValueError("publish_fps must be positive and finite")
        if control_mode not in ("position", "mit_v2"):
            raise ValueError("control_mode must be 'position' or 'mit_v2'")
        if jump_threshold_rad is not None and (not math.isfinite(jump_threshold_rad) or jump_threshold_rad <= 0):
            raise ValueError("jump_threshold_rad must be positive and finite")
        if not math.isfinite(jump_duration_sec) or jump_duration_sec <= 0:
            raise ValueError("jump_duration_sec must be positive and finite")
        self.side = side
        self._control_mode = control_mode
        self.address = address
        self.serial = serial
        self.dry_run = dry_run
        self._command_period_s = 1.0 / command_fps
        self._publish_period_s = 1.0 / publish_fps if publish_fps is not None else self._command_period_s
        self._interpolation_steps = 0
        if publish_fps is not None and publish_fps > command_fps:
            # Fit whole publisher ticks into one input frame (six ticks at 30 -> 200 Hz).
            self._interpolation_steps = int(publish_fps / command_fps)
        self._jump_threshold_rad = jump_threshold_rad
        self._jump_steps = math.ceil(jump_duration_sec / self._publish_period_s) if jump_threshold_rad is not None else 0
        self._io_lock = threading.RLock()
        self._pending_target: _PositionTransition | None = None
        self._publisher_stop = threading.Event()
        self._target_published = threading.Event()
        self._target_published.set()
        self._publisher_worker: threading.Thread | None = None
        self._publisher_error: BaseException | None = None
        self._manager = None
        self._hand = None
        self._publisher = None
        self._subscription = None
        self._motion_diagnostics = None
        self._original_effort: np.ndarray | None = None
        self._sdk = None
        self._positions = np.zeros(JOINT_COUNT)
        self._target = self._positions.copy()
        self._last_feedback = 0.0
        self._connected = False
        self._armed = False
        self._name = f"flexiv_wuji_{side}"

    def connect(self) -> None:
        if self._connected:
            return
        if self.dry_run:
            self._connected = True
            return
        try:
            import wuji_sdk
        except ImportError as exc:
            raise RuntimeError("Install the official wuji-sdk package (validated API: 2026.11.23)") from exc

        self._sdk = wuji_sdk
        self._manager = wuji_sdk.SdkManager.instance()
        try:
            addresses = (self.address,) if ":" in self.address else (
                f"{self.address}:50001", f"{self.address}:7447",
            )
            for address in addresses:
                try:
                    self._hand = self._manager.connect(address=address, device_name=self._name)
                    break
                except wuji_sdk.WujiException as exc:
                    connection_error = exc
            if self._hand is None:
                raise ConnectionError(f"Could not connect to {self.address} on {addresses}") from connection_error
            if not isinstance(self._hand, wuji_sdk.WujiHand2):
                raise RuntimeError(f"{self.address} is not a Wuji Hand 2")
            if self.serial and self._hand.serial_number != self.serial:
                raise RuntimeError(f"{self.address} did not report configured serial {self.serial}")
            observed_side = str(self._hand.handedness().get()).lower()
            if observed_side != self.side:
                raise RuntimeError(f"{self.address} reports {observed_side}, expected {self.side} Wuji hand")
            self._subscription = self._hand.joint_states().subscribe()
            feedback_rate = self._subscription.set_rate(100)
            logger.info("[WUJI] %s joint feedback at %d Hz", self.side, feedback_rate)
            self._connected = True
            self._target = self._read_positions(timeout_s=2.0)
        except BaseException:
            self.disconnect()
            raise

    def _read_positions(self, timeout_s: float = 0.0, *, require_new: bool = False) -> np.ndarray:
        deadline = time.monotonic() + timeout_s
        while True:
            latest = None
            for _ in range(128):
                frame = self._subscription.recv()
                if frame is None:
                    break
                latest = frame
            if latest is not None:
                values = np.full(JOINT_COUNT, np.nan)
                seen = set()
                for joint in latest.joints:
                    index = self._sdk.WujiHand2.nid_to_joint_index(joint.nid)
                    if not 0 <= index < JOINT_COUNT or index in seen:
                        raise RuntimeError(f"Invalid joint index in feedback from {self._name}: {index}")
                    seen.add(index)
                    values[index] = joint.position
                if np.isfinite(values).all():
                    self._positions = values
                    self._last_feedback = time.monotonic()
                    require_new = False
                elif timeout_s == 0:
                    raise RuntimeError(f"Incomplete joint state from {self._name}")
            now = time.monotonic()
            if not require_new and now - self._last_feedback <= 0.2:
                return self._positions.copy()
            if now >= deadline:
                raise TimeoutError(f"No fresh, complete 20-joint feedback from {self._name}")
            time.sleep(0.005)

    def get_positions(self) -> list[float]:
        with self._io_lock:
            if not self._connected:
                raise RuntimeError(f"{self._name} is disconnected")
            if self.dry_run:
                return self._positions.tolist()
            self.check_motion_health()
            return self._read_positions().tolist()

    def check_control_ready(self) -> None:
        if not self._connected:
            raise RuntimeError(f"{self._name} is disconnected")
        if self.dry_run:
            return
        version = str(self._hand.firmware_version().get())
        match = re.search(r"(\d+)\.(\d+)\.(\d+)", version)
        minimum = MIN_MIT_V2_FIRMWARE if self._control_mode == "mit_v2" else MIN_POSITION_FIRMWARE
        if match is None or tuple(map(int, match.groups())) < minimum:
            required = ".".join(map(str, minimum))
            raise RuntimeError(
                f"{self._name} firmware {version} does not support {self._control_mode} control; "
                f"requires {required}+"
            )
        if self._control_mode == "mit_v2" and not hasattr(self._sdk.ControlMode, "MitV2"):
            raise RuntimeError(f"{self._name} MIT_V2 control requires Wuji SDK 2026.11.23+")
        if self._hand.online_joints_count().get() != JOINT_COUNT:
            raise RuntimeError(f"{self._name} must report all 20 joints online")
        self.get_positions()
        self._wait_for_joint_diagnostics()

    def _diagnostics_ready(self, frame, *, enabled: bool) -> bool:
        joints = {}
        for joint in frame.joints:
            index = self._sdk.WujiHand2.nid_to_joint_index(joint.nid)
            if code := joint.error_code_current:
                details = self._hand.describe_error(code)
                if not isinstance(details, dict) or details.get("severity") != "Warning":
                    raise RuntimeError(
                        f"{self._name} joint {index:02d} has active fault 0x{code:04X}: {details}"
                    )
            joints[index] = joint
        return (
            len(frame.joints) == JOINT_COUNT
            and joints.keys() == set(range(JOINT_COUNT))
            and (not enabled or all(joint.status_word.ext_state == 2 for joint in joints.values()))
        )

    def _wait_for_joint_diagnostics(self, *, enabled: bool = False) -> None:
        diagnostics = self._hand.joint_diagnostics().subscribe()
        try:
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                frame = diagnostics.recv()
                if frame is not None and self._diagnostics_ready(frame, enabled=enabled):
                    return
                time.sleep(0.01)
        finally:
            diagnostics.close()
        raise TimeoutError(f"{self._name} did not report all 20 joints ready for control")

    def _sdk_control_mode(self):
        modes = self._sdk.ControlMode
        return modes.MitV2 if self._control_mode == "mit_v2" else modes.Position

    def _read_effort_limits(self) -> np.ndarray:
        limits = np.asarray(self._hand.effort_limit().get(), dtype=float)
        if limits.shape != (JOINT_COUNT,) or not np.isfinite(limits).all() or np.any(limits <= 0.0):
            raise RuntimeError(f"{self._name} did not report 20 positive finite effort limits in N·m")
        return limits

    def _write_effort_limits(self, limits: np.ndarray) -> None:
        self._hand.effort_limit().set(limits.tolist())
        readback = self._read_effort_limits()
        if not np.allclose(readback, limits, rtol=1e-5, atol=1e-6):
            raise RuntimeError(f"{self._name} {self._control_mode} effort limit read-back mismatch")

    def _apply_effort_cap(self, cap: np.ndarray) -> None:
        original = self._read_effort_limits()
        capped = np.minimum(original, cap)
        if np.array_equal(capped, original):
            return
        self._original_effort = original
        self._write_effort_limits(capped)

    def _configure_mit_v2(self) -> None:
        hand = self._hand
        if hand.control_mode().get() != self._sdk.ControlMode.MitV2:
            raise RuntimeError(f"{self._name} MIT_V2 mode read-back mismatch")
        # MIT_V2 gains are runtime parameters. Both Kp and Kd must be set
        # in the session before motor enable, including after each reboot.
        self._apply_effort_cap(np.asarray(MIT_V2_DEBUG_EFFORT_NM))
        gains = hand.mit_params()
        gains.set(list(MIT_V2_DEBUG_GAINS))
        readback = gains.get()
        if (
            len(readback) != JOINT_COUNT or any(entry is None for entry in readback)
            or not np.allclose(
                [(entry.kp, entry.kd) for entry in readback], MIT_V2_DEBUG_GAINS, rtol=1e-5, atol=1e-6,
            )
        ):
            raise RuntimeError(f"{self._name} MIT_V2 gain read-back mismatch")
        logger.info("[WUJI] %s MIT_V2 debugging gains and torque limits verified", self.side)

    def _restore_effort_limits(self) -> None:
        if self._original_effort is None:
            return
        if (self._hand.online_joints_count().get() != JOINT_COUNT
                or self._hand.control_mode().get() != self._sdk_control_mode()):
            raise RuntimeError(f"{self._name} {self._control_mode} effort limits could not be safely restored")
        self._write_effort_limits(self._original_effort)
        self._original_effort = None

    def check_motion_health(self) -> None:
        """Stop on active faults. The SDK logs firmware warnings."""
        with self._io_lock:
            self._check_publisher_error()
            diagnostics = self._motion_diagnostics
            if diagnostics is None:
                return
            while (frame := diagnostics.recv()) is not None:
                for component in frame.components:
                    for code in component.codes:
                        if code.active and code.display_level == "red":
                            raise RuntimeError(
                                f"{self._name} {component.name}: active fault {code.full_code}. {component.action}"
                            )

    def arm(self) -> None:
        if self._armed:
            return
        self.check_control_ready()
        if self.dry_run:
            self._target = self._positions.copy()
            self._armed = True
            return
        hand = self._hand
        # Both SDK control modes require the joints disabled during mode changes.
        mit_v2 = self._control_mode == "mit_v2"
        hand.disable()
        hand.control_mode().set(self._sdk_control_mode())
        try:
            if mit_v2:
                self._configure_mit_v2()
            self._armed = True
            hand.enable()
            self._wait_for_joint_diagnostics(enabled=True)
            self._target = self._read_positions(timeout_s=1.0, require_new=mit_v2)
            self._publisher = hand.joint_command().publish()
            self._motion_diagnostics = hand.diagnostics().subscribe()
            if mit_v2:
                # First command is the enabled hand's measured position with
                # zero desired velocity and zero feedforward torque.
                self.send_action(self._target, interpolate=False)
        except BaseException:
            try:
                self.disarm()
            except Exception:
                logger.exception("Could not disable %s after arming failure", self._name)
            raise

    def prepare_action(self, target: Sequence[float]) -> list[float]:
        """Check the hand feedback and validate the requested joint positions."""
        if not self._armed:
            raise RuntimeError(f"{self._name} is not armed")
        self.get_positions()
        return checked_joint_positions(target).tolist()

    def send_action(self, target: Sequence[float], *, interpolate: bool = True) -> list[float]:
        """Accept a logical target and return its float32 endpoint for recording."""
        with self._io_lock:
            if not self._armed:
                raise RuntimeError(f"{self._name} is not armed")
            self._check_publisher_error()
            values = checked_joint_positions(target).astype(np.float32).astype(np.float64)
            if not interpolate or self.dry_run or not (self._interpolation_steps or self._jump_steps):
                self.cancel_pending_actions()
                self._publish_positions(values)
            elif self._pending_target is None or not np.array_equal(values, self._pending_target.goal):
                self._queue_position(values)
                self._target_published.clear()
                if self._publisher_worker is None:
                    self._publisher_stop.clear()
                    self._publisher_worker = threading.Thread(
                        target=self._run_position_publisher, args=(self._publish_period_s,),
                        name=f"{self._name}_positions", daemon=True,
                    )
                    self._publisher_worker.start()
            return values.tolist()

    def _queue_position(self, values: np.ndarray) -> None:
        pending = self._pending_target
        if self._jump_threshold_rad is not None:
            if pending is None:
                # After arming or pausing, use the hand's current encoder pose.
                self._target = checked_joint_positions(self.get_positions())
            reference = self._target if pending is None else pending.goal
            if np.max(np.abs(values - reference)) > self._jump_threshold_rad:
                self._pending_target = _PositionTransition(values, self._jump_steps, self._jump_steps)
                return
            if pending is not None and pending.smooth_steps and pending.remaining:
                pending.goal = values
                return
        self._pending_target = _PositionTransition(values, max(1, self._interpolation_steps))

    def _publish_positions(self, values: np.ndarray) -> None:
        values = values.astype(np.float32).astype(np.float64)
        if self.dry_run:
            self._positions = values.copy()
        else:
            self._publisher.send([self._sdk.JointCommand(float(pos), 0.0, 0.0) for pos in values])
        self._target = values

    def _check_publisher_error(self) -> None:
        if self._publisher_error is not None:
            raise RuntimeError(
                f"{self._name} interpolated command failed: {self._publisher_error}"
            ) from self._publisher_error

    def _run_position_publisher(self, period_s: float) -> None:
        next_tick = time.monotonic() + period_s
        while not self._publisher_stop.wait(max(0.0, next_tick - time.monotonic())):
            with self._io_lock:
                if self._publisher_stop.is_set():
                    return
                # A delayed tick sends one sample and reschedules from the current time.
                next_tick = time.monotonic() + period_s
                if self._pending_target is None:
                    continue
                pending = self._pending_target
                try:
                    self.get_positions()
                    self._publish_positions(pending.next_position(self._target))
                except BaseException as exc:
                    self._publisher_error = exc
                    self._pending_target = None
                    self._target_published.set()
                    return
                pending.remaining = max(0, pending.remaining - 1)
                if not pending.remaining:
                    self._target_published.set()

    def cancel_pending_actions(self) -> None:
        with self._io_lock:
            self._pending_target = None
            self._target_published.set()

    def wait_for_target(self) -> None:
        timeout = max(0.2, 2.0 * self._command_period_s) + self._jump_steps * self._publish_period_s
        if not self._target_published.wait(timeout=timeout):
            raise TimeoutError(f"{self._name} did not publish its final position target")
        self.check_motion_health()

    def hold(self) -> None:
        """Rebase replay or a new episode to the stationary hand feedback."""
        with self._io_lock:
            values = checked_joint_positions(self.get_positions())
            if self._armed:
                self.send_action(values, interpolate=False)
            else:
                self._target = values.copy()

    def go_home(
        self,
        target: Sequence[float],
        *,
        speed_rad_s: float,
        timeout_s: float,
        tolerance_rad: float,
    ) -> None:
        """Return one hand to Home; disarm it if the movement fails."""
        steps = self.home_steps(
            target, speed_rad_s=speed_rad_s, timeout_s=timeout_s, tolerance_rad=tolerance_rad,
        )
        try:
            for wake_at in steps:
                time.sleep(max(0.0, wake_at - time.monotonic()))
        except BaseException:
            try:
                self.disarm()
            except Exception:
                logger.exception("Could not disable %s after home failure", self._name)
            raise
        finally:
            steps.close()

    def home_steps(
        self,
        target: Sequence[float],
        *,
        speed_rad_s: float,
        timeout_s: float,
        tolerance_rad: float,
    ) -> Generator[float, None, None]:
        """Validate the target and return Home steps yielding their next poll time."""
        target = checked_joint_positions(target)
        for name, value in (
            ("speed_rad_s", speed_rad_s), ("timeout_s", timeout_s), ("tolerance_rad", tolerance_rad)
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        return self._move_home_steps(target, speed_rad_s, timeout_s, tolerance_rad)

    def _move_home_steps(
        self, target: np.ndarray, speed_rad_s: float, timeout_s: float, tolerance_rad: float,
    ) -> Generator[float, None, None]:
        wire_target = target.astype(np.float32).astype(np.float64)
        period_s = self._publish_period_s
        max_step = speed_rad_s * period_s
        diagnostics = None
        try:
            self.arm()
            self.cancel_pending_actions()
            if not self.dry_run:
                diagnostics = self._hand.joint_diagnostics().subscribe()
            start = time.monotonic()
            deadline = start + timeout_s
            last_diagnostics = start
            next_tick = start + period_s
            goal_sent = None
            while (now := time.monotonic()) < deadline:
                if now < next_tick:
                    yield min(next_tick, deadline)
                    continue
                if diagnostics is not None:
                    for _ in range(32):
                        frame = diagnostics.recv()
                        if frame is None:
                            break
                        if not self._diagnostics_ready(frame, enabled=True):
                            raise RuntimeError(f"{self._name} did not remain fully enabled during home")
                        last_diagnostics = time.monotonic()
                    if time.monotonic() - last_diagnostics > 0.5:
                        raise TimeoutError(f"{self._name} lost joint diagnostics during home")

                if goal_sent is not None:
                    measured = checked_joint_positions(self.get_positions())
                    fresh = self.dry_run or self._last_feedback > goal_sent
                    if fresh and (np.abs(measured - target) <= tolerance_rad).all():
                        return

                offset = np.clip(target - self._target, -max_step, max_step)
                command = self.prepare_action(self._target + offset)
                if time.monotonic() >= deadline:
                    break
                sent = self.send_action(command, interpolate=False)
                if goal_sent is None and np.array_equal(sent, wire_target):
                    goal_sent = time.monotonic()
                # Missing a tick never causes a burst or a larger next step.
                next_tick = time.monotonic() + period_s
            raise TimeoutError(f"{self._name} did not reach home within {timeout_s:g} s")
        finally:
            if diagnostics is not None:
                try:
                    diagnostics.close()
                except Exception:
                    logger.exception("Could not close home diagnostics for %s", self._name)

    def disarm(self) -> None:
        self._publisher_stop.set()
        try:
            with self._io_lock:
                self.cancel_pending_actions()
                self._publisher_error = None
                if self._armed and not self.dry_run:
                    self._hand.disable()
                self._armed = False
                try:
                    self._restore_effort_limits()
                finally:
                    diagnostics, self._motion_diagnostics = self._motion_diagnostics, None
                    try:
                        if diagnostics is not None:
                            diagnostics.close()
                    finally:
                        if self._publisher is not None:
                            self._publisher.close()
                            self._publisher = None
        finally:
            if self._publisher_worker is not None:
                self._publisher_worker.join()
                self._publisher_worker = None

    def disconnect(self) -> None:
        try:
            self.disarm()
        except Exception:
            logger.exception("Could not disable %s", self._name)
        for resource in (self._publisher, self._subscription, self._motion_diagnostics):
            if resource is not None:
                try:
                    resource.close()
                except Exception:
                    logger.exception("Could not close a stream for %s", self._name)
        if self._hand is not None:
            try:
                self._manager.disconnect(self._name)
            except Exception:
                logger.exception("Could not disconnect %s", self._name)
        self._connected = self._armed = False
        self._publisher = self._subscription = self._hand = None
        self._motion_diagnostics = self._original_effort = None
        self._last_feedback = 0.0
