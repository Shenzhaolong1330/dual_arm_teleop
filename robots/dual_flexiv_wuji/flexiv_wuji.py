"""A common command and feedback boundary for Flexiv arms and Wuji Hand 2."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from robots.dual_arm_schema import AXES, SIDES
from robots.dual_flexiv_rizon4s.flexiv_dual_arm import FlexivDualArm, _pose7_to_pose6
from .config_flexiv_wuji import FlexivWujiDualArmConfig
from .wuji_hand import WUJI_JOINT_NAMES, WujiHand2Adapter

logger = logging.getLogger(__name__)


def _joint_keys(side: str) -> tuple[str, ...]:
    return tuple(f"{side}_hand_{name}" for name in WUJI_JOINT_NAMES)


def _finite_vector(values, size: int, label: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{label} must contain exactly {size} finite numbers")
    return result


class FlexivWujiDualArm(FlexivDualArm):
    """Dispatch world-frame EE deltas and absolute Hand 2 angles for every source."""

    config_class = FlexivWujiDualArmConfig
    name = "flexiv_wuji_dual_arm"

    def __init__(self, config: FlexivWujiDualArmConfig) -> None:
        super().__init__(config)
        self._command_lock = threading.RLock()
        self._hands = {
            side: WujiHand2Adapter(
                side,
                getattr(config, f"{side}_hand_address"),
                serial=getattr(config, f"{side}_hand_serial") or None,
                dry_run=config.debug,
                max_joint_speed_rad_s=config.hand_max_joint_speed_rad_s,
                command_fps=config.hand_command_fps,
            )
            for side in SIDES
        }

    @property
    def action_features(self) -> dict[str, type]:
        return {**super().action_features, **self._hand_features()}

    @property
    def observation_features(self) -> dict[str, Any]:
        return {**super().observation_features, **self._hand_features()}

    @staticmethod
    def _hand_features() -> dict[str, type]:
        return {key: float for side in SIDES for key in _joint_keys(side)}

    def connect(self) -> None:
        with self._command_lock:
            if self.is_connected:
                raise DeviceAlreadyConnectedError(f"{self.name} is already connected.")
            if self.config.debug and self.cameras:
                raise ValueError("The Flexiv+Wuji offline dry run requires an empty camera configuration.")
            if not self.config.debug and not all(
                getattr(self.config, f"{side}_tool_name").strip() for side in SIDES
            ):
                raise ValueError("Configure the verified Flexiv Elements tool name for both arms before live use.")
            try:
                # Verify both hand connections before any arm/hand motion mode is selected.
                for hand in self._hands.values():
                    hand.connect()
                for hand in self._hands.values():
                    hand.check_control_ready()
                if self.config.debug:
                    self.is_connected = True
                else:
                    super().connect()
                for hand in self._hands.values():
                    hand.arm()
            except BaseException:
                self._disconnect_after_failure()
                raise

    def _prepare_robot(self, side: str, robot: Any) -> None:
        status = self._connection_status(robot)
        required = {"connected": True, "estop_released": True, "fault": False,
                    "recovery": False, "reduced": False}
        if any(status.get(name) is not value for name, value in required.items()):
            raise RuntimeError(f"{side} Flexiv arm cannot start: {status}")
        if robot.mode() != self._flexivrdk.Mode.IDLE or robot.busy() or not robot.stopped():
            raise RuntimeError(f"{side} Flexiv arm must be stopped in IDLE before Flexiv+Wuji connect.")
        tool = self._flexivrdk.Tool(robot)
        expected = getattr(self.config, f"{side}_tool_name").strip()
        if tool.name() != expected:
            if self.config.switch_tool_on_connect:
                tool.Switch(expected)
            if tool.name() != expected:
                raise RuntimeError(f"{side} Flexiv active tool is {tool.name()!r}, expected {expected!r}.")
        super()._prepare_robot(side, robot)
        if not robot.operational():
            raise RuntimeError(f"{side} Flexiv arm is not operational: {self._connection_status(robot)}")

    def _zero_ft_sensor(self, side: str, robot: Any) -> None:
        logger.info("Zeroing %s Flexiv force-torque sensor after tool verification", side)
        robot.SwitchMode(self._flexivrdk.Mode.NRT_PRIMITIVE_EXECUTION)
        robot.ExecutePrimitive("ZeroFTSensor", {})
        deadline = time.monotonic() + self.config.ft_zero_timeout_sec
        while not robot.primitive_states().get("terminated"):
            if not robot.operational() or time.monotonic() >= deadline:
                raise RuntimeError(f"{side} Flexiv force-torque zeroing did not complete.")
            time.sleep(0.1)

    def _refresh_cached_poses(self) -> None:
        # Rebase only from checked feedback. Never seed a zero/quaternion fallback.
        if not self.config.debug:
            for side in SIDES:
                robot = getattr(self, f"_{side}_robot")
                lock = getattr(self, f"_{side}_robot_lock")
                with lock:
                    measured = _finite_vector(robot.states().tcp_pose, 7, f"{side} Flexiv TCP")
                if np.linalg.norm(measured[3:]) < 1e-12:
                    raise RuntimeError(f"{side} Flexiv TCP feedback has an invalid quaternion")
                setattr(self, f"_cached_{side}_pose7", measured.copy())
        self._reset_servo_targets_from_cached()

    def _connect_cameras(self) -> None:
        try:
            super()._connect_cameras()
        except BaseException:
            # The parent only starts camera threads once all devices warm up.
            self._stop_cameras()
            raise

    def _stop_cameras(self) -> None:
        self._camera_stop_event.set()
        self._camera_frames.close()
        for name, thread in self._camera_threads.items():
            thread.join(timeout=2.0)
            if thread.is_alive():
                logger.warning("Camera %s did not stop cleanly", name)
        self._camera_threads.clear()
        for name, camera in self.cameras.items():
            try:
                if camera.is_connected:
                    camera.disconnect()
            except Exception:
                logger.exception("Failed to disconnect camera %s", name)

    def disconnect(self) -> None:
        with self._command_lock:
            try:
                super().disconnect()
            finally:
                errors = []
                for side, hand in self._hands.items():
                    try:
                        hand.disconnect()
                    except Exception as exc:
                        errors.append((side, exc))
                        logger.exception("Failed to disconnect %s Wuji hand", side)
                if errors:
                    side, cause = errors[0]
                    raise RuntimeError(f"Wuji hand disconnect failed ({side})") from cause

    def _disconnect_after_failure(self) -> None:
        try:
            self.disconnect()
        except Exception:
            logger.exception("Failed to cleanly disconnect Flexiv+Wuji after an error")

    def rebase_action_origin(self) -> None:
        """Seed action integration from measured arm and hand positions."""
        with self._command_lock:
            self._require_connected()
            try:
                self._check_cartesian_servo_error()
                self._stop_cartesian_servo_thread()
                if self._servo_thread is not None:
                    raise RuntimeError("Flexiv Cartesian servo did not stop for rebasing")
                self._refresh_cached_poses()
                if not self.config.debug:
                    self._send_cartesian_pose_targets(self._cached_left_pose7, self._cached_right_pose7)
                for hand in self._hands.values():
                    hand.hold()
                self._prev_observation = None
                self._start_cartesian_servo_thread()
            except BaseException:
                self._disconnect_after_failure()
                raise

    def reset(self) -> None:
        self.rebase_action_origin()

    def _require_connected(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self.name} is not connected.")

    def _send_cartesian_pose_targets(
        self, target_left: np.ndarray, target_right: np.ndarray, *,
        target_velocities: tuple[list[float], list[float]] | None = None,
    ) -> None:
        if self.config.debug:
            return
        for side, robot in (("left", self._left_robot), ("right", self._right_robot)):
            if not robot.connected() or not robot.operational():
                raise RuntimeError(f"{side} Flexiv arm stopped accepting Cartesian commands")
        super()._send_cartesian_pose_targets(
            target_left, target_right, target_velocities=target_velocities
        )

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        with self._command_lock:
            self._require_connected()
            # Materialize and validate all 52 values before either subsystem receives a command.
            keys = tuple(self.action_features)
            try:
                values = _finite_vector([action[key] for key in keys], len(keys), "Flexiv+Wuji action")
            except KeyError as exc:
                raise ValueError(f"Missing Flexiv+Wuji action channel {exc.args[0]}") from exc
            sent = dict(zip(keys, map(float, values)))
            try:
                self._check_cartesian_servo_error()
                prepared = {
                    side: self._hands[side].prepare_action([sent[key] for key in _joint_keys(side)])
                    for side in SIDES
                }
                if self.config.debug:
                    self._send_cartesian_delta(sent)
                else:
                    sent = super().send_action(sent)
                for side in SIDES:
                    result = self._hands[side].send_action(prepared[side])
                    positions = _finite_vector(result, len(WUJI_JOINT_NAMES), f"{side} Wuji accepted target")
                    sent.update(zip(_joint_keys(side), map(float, positions)))
            except BaseException:
                self._disconnect_after_failure()
                raise
            return sent

    def get_observation(self) -> dict[str, Any]:
        with self._command_lock:
            self._require_connected()
            try:
                if self.config.debug:
                    observation = {}
                    for side in SIDES:
                        measured = getattr(self, f"_cached_{side}_pose7")
                        pose = _pose7_to_pose6(self._observation_transforms[side].apply(measured))
                        observation.update(
                            (f"{side}_ee_pose.{axis}", float(value)) for axis, value in zip(AXES, pose)
                        )
                else:
                    observation = super().get_observation()
                for side, hand in self._hands.items():
                    positions = _finite_vector(hand.get_positions(), len(WUJI_JOINT_NAMES), f"{side} Wuji q")
                    observation.update(zip(_joint_keys(side), map(float, positions)))
                return observation
            except BaseException:
                self._disconnect_after_failure()
                raise
