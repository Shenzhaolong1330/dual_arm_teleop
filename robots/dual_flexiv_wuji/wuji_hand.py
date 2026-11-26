"""Official Wuji Hand 2 adapter with SDK-ordered position feedback and commands."""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Sequence

import numpy as np


logger = logging.getLogger(__name__)
JOINT_COUNT = 20
# Preserve the SDK's flat firmware order in datasets and replay. The node IDs
# contain reserved tactile slots and are not suitable as array indices.
WUJI_JOINT_NAMES = tuple(f"joint_{index:02d}" for index in range(JOINT_COUNT))
MIN_POSITION_FIRMWARE = (3, 0, 0)


def checked_joint_positions(positions: Sequence[float]) -> np.ndarray:
    """Validate one complete vector in radians, without changing the joint order."""
    values = np.asarray(positions, dtype=np.float64)
    if values.shape != (JOINT_COUNT,) or not np.isfinite(values).all():
        raise ValueError("Wuji requires 20 finite joint positions in firmware order")
    if (np.abs(values) > math.pi).any():
        raise ValueError("Wuji joint positions must be within [-pi, pi] radians")
    return values


class WujiHand2Adapter:
    """Connect read-only; acquire motor control only on an explicit arm() call."""

    def __init__(
        self,
        side: str,
        address: str,
        *,
        serial: str | None = None,
        dry_run: bool = False,
        max_joint_speed_rad_s: float = 1.0,
        command_fps: float = 30.0,
    ):
        if side not in ("left", "right"):
            raise ValueError("Wuji side must be left or right")
        if not address:
            raise ValueError("A Wuji Hand 2 network address is required")
        if not math.isfinite(max_joint_speed_rad_s) or max_joint_speed_rad_s <= 0:
            raise ValueError("max_joint_speed_rad_s must be positive")
        if not math.isfinite(command_fps) or command_fps <= 0:
            raise ValueError("command_fps must be positive")
        self.side = side
        self.address = address
        self.serial = serial
        self.dry_run = dry_run
        self._step_limit = max_joint_speed_rad_s / command_fps
        self._manager = None
        self._hand = None
        self._publisher = None
        self._subscription = None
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
            self._connected = True
            self._target = self._read_positions(timeout_s=2.0)
        except BaseException:
            self.disconnect()
            raise

    def _read_positions(self, timeout_s: float = 0.0) -> np.ndarray:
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
                elif timeout_s == 0:
                    raise RuntimeError(f"Incomplete joint state from {self._name}")
            now = time.monotonic()
            if now - self._last_feedback <= 0.2:
                return self._positions.copy()
            if now >= deadline:
                raise TimeoutError(f"No fresh, complete 20-joint feedback from {self._name}")
            time.sleep(0.005)

    def get_positions(self) -> list[float]:
        if not self._connected:
            raise RuntimeError(f"{self._name} is disconnected")
        if self.dry_run:
            return self._positions.tolist()
        return self._read_positions().tolist()

    def check_control_ready(self) -> None:
        if not self._connected:
            raise RuntimeError(f"{self._name} is disconnected")
        if self.dry_run:
            return
        version = str(self._hand.firmware_version().get())
        match = re.search(r"(\d+)\.(\d+)\.(\d+)", version)
        if match is None or tuple(map(int, match.groups())) < MIN_POSITION_FIRMWARE:
            raise RuntimeError(f"{self._name} firmware {version} does not support position control; requires 3.0.0+")
        if self._hand.online_joints_count().get() != JOINT_COUNT:
            raise RuntimeError(f"{self._name} must report all 20 joints online")
        self.get_positions()
        self._wait_for_joint_diagnostics()

    def _wait_for_joint_diagnostics(self, *, enabled: bool = False) -> None:
        diagnostics = self._hand.joint_diagnostics().subscribe()
        try:
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                frame = diagnostics.recv()
                if frame is not None:
                    joints = {
                        self._sdk.WujiHand2.nid_to_joint_index(joint.nid): joint
                        for joint in frame.joints
                    }
                    if len(frame.joints) == JOINT_COUNT and joints.keys() == set(range(JOINT_COUNT)):
                        for index, joint in joints.items():
                            if joint.error_code_current:
                                code = joint.error_code_current
                                raise RuntimeError(
                                    f"{self._name} joint {index:02d} has active fault 0x{code:04X}: "
                                    f"{self._hand.describe_error(code)}"
                                )
                        if not enabled or all(joint.status_word.ext_state == 2 for joint in joints.values()):
                            return
                time.sleep(0.01)
        finally:
            diagnostics.close()
        raise TimeoutError(f"{self._name} did not report all 20 joints ready for control")

    def arm(self) -> None:
        if self._armed:
            return
        self.check_control_ready()
        if self.dry_run:
            self._armed = True
            return
        hand = self._hand
        # The official Position example disables joints before mode selection.
        hand.disable()
        hand.control_mode().set(self._sdk.ControlMode.Position)
        try:
            self._armed = True
            hand.enable()
            self._wait_for_joint_diagnostics(enabled=True)
            self._target = self._read_positions(timeout_s=1.0)
            self._publisher = hand.joint_command().publish()
        except BaseException:
            try:
                self.disarm()
            except Exception:
                logger.exception("Could not disable %s after arming failure", self._name)
            raise

    def prepare_action(self, target: Sequence[float]) -> list[float]:
        """Validate and apply deterministic per-frame speed limits for replay."""
        if not self._armed:
            raise RuntimeError(f"{self._name} is not armed")
        self.get_positions()
        target = checked_joint_positions(target)
        change = np.clip(target - self._target, -self._step_limit, self._step_limit)
        return (self._target + change).tolist()

    def send_action(self, target: Sequence[float]) -> list[float]:
        """Send a prepared target and return the position vector actually sent."""
        if not self._armed:
            raise RuntimeError(f"{self._name} is not armed")
        # Record the same float32 position carried on the SDK wire.
        values = checked_joint_positions(target).astype(np.float32).astype(np.float64)
        if (np.abs(values - self._target) > self._step_limit + 1e-6).any():
            raise ValueError(f"{self._name} target exceeds the configured per-frame joint step")
        self._send_positions(values)
        return values.tolist()

    def _send_positions(self, values: np.ndarray) -> None:
        if self.dry_run:
            self._positions = values.copy()
        else:
            self._publisher.send([self._sdk.JointCommand(float(pos), 0.0, 0.0) for pos in values])
        self._target = values.copy()

    def hold(self) -> None:
        """Rebase replay or a new episode to the stationary hand feedback."""
        values = checked_joint_positions(self.get_positions())
        if self._armed:
            self._send_positions(values)
        else:
            self._target = values.copy()

    def disarm(self) -> None:
        if self._armed and not self.dry_run:
            self._hand.disable()
        self._armed = False
        if self._publisher is not None:
            self._publisher.close()
            self._publisher = None

    def disconnect(self) -> None:
        try:
            self.disarm()
        except Exception:
            logger.exception("Could not disable %s", self._name)
        for resource in (self._publisher, self._subscription):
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
        self._last_feedback = 0.0
