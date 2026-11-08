"""LeRobot Robot implementation for ROS2 dual-Franka + Robotiq."""

from __future__ import annotations

import logging
import json
import threading
import time
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from lerobot.cameras import make_cameras_from_configs
from robots.camera_health import CameraFrameBuffer
from lerobot.robots.robot import Robot
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from robots.dual_arm_schema import (
    AXES,
    action_features as x_embodiment_action_features,
    clip_gripper_width,
    feedback_gripper_width,
    finite_gripper_value,
    observation_features as x_embodiment_observation_features,
    width_from_normalized_command,
)
from .config_franka import FrankaDualArmConfig
from .dual_franka_robotiq_rpc_client import FrankaDualArmClient

logger = logging.getLogger(__name__)

SCHEMA_MODE_NERO_COMPATIBLE = "nero_compatible"
SCHEMA_MODE_FRANKA_NATIVE = "franka_native"
SCHEMA_MODE_X_EMBODIMENT = "x_embodiment"
VALID_SCHEMA_MODES = {
    SCHEMA_MODE_X_EMBODIMENT,
    SCHEMA_MODE_NERO_COMPATIBLE,
    SCHEMA_MODE_FRANKA_NATIVE,
}
NERO_COMPAT_ACTION_KEYS = tuple(
    [f"left_delta_ee_pose.{axis}" for axis in AXES]
    + [f"right_delta_ee_pose.{axis}" for axis in AXES]
    + ["left_gripper_cmd", "right_gripper_cmd"]
)
_FLAT_AXIS_ALIASES = {"x": "x", "y": "y", "z": "z", "rx": "roll", "ry": "pitch", "rz": "yaw"}
_MISSING = object()


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _as_np(values: Any, length: int) -> np.ndarray:
    out = np.zeros(length, dtype=float)
    if values is None:
        return out
    arr = np.asarray(values, dtype=float).reshape(-1)
    n = min(length, arr.size)
    if n:
        out[:n] = arr[:n]
    return out


def _safe_float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _ordered_float_features(keys: tuple[str, ...] | list[str]) -> dict[str, type]:
    return {key: float for key in keys}


def _unique(keys: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for key in keys:
        if key not in seen:
            seen.add(key)
            result.append(key)
    return result


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return repr(value)


def _robot_state_from_side(side_state: Mapping[str, Any]) -> Mapping[str, Any]:
    robot_state = side_state.get("robot_state")
    return _as_mapping(robot_state) if robot_state is not None else side_state


def _ee_pose_from_side(side_state: Mapping[str, Any]) -> np.ndarray:
    robot_state = _robot_state_from_side(side_state)
    if "end_pose" in side_state:
        pose = np.asarray(side_state["end_pose"], dtype=float)
        if pose.shape != (6,) or not np.all(np.isfinite(pose)):
            raise ValueError("Invalid Franka end_pose feedback")
        return pose
    if "end_pose" in robot_state:
        return _ee_pose_from_side({"end_pose": robot_state["end_pose"]})

    eef_pose = _as_mapping(robot_state.get("eef_pose"))
    if not eef_pose:
        raise ValueError("Franka TCP feedback is missing")
    position = np.asarray(eef_pose.get("position"), dtype=float)
    quat = np.asarray(eef_pose.get("orientation_xyzw"), dtype=float)
    if (position.shape != (3,) or quat.shape != (4,) or not np.all(np.isfinite(position))
            or not np.all(np.isfinite(quat)) or np.linalg.norm(quat) < 1e-12):
        raise ValueError("Invalid Franka TCP feedback")
    rotvec = R.from_quat(quat).as_rotvec()
    return np.concatenate([position, rotvec])


def _gripper_open_fraction(gripper_state: Any, fallback: float) -> float:
    if isinstance(gripper_state, Mapping):
        if "open_fraction" in gripper_state:
            return _clamp(_safe_float(gripper_state.get("open_fraction"), fallback), 0.0, 1.0)
        if "position" in gripper_state:
            position = _safe_float(gripper_state.get("position"), fallback)
            open_position = _safe_float(gripper_state.get("open_position"), 0.0)
            closed_position = _safe_float(gripper_state.get("closed_position"), 1.0)
            span = closed_position - open_position
            if abs(span) > 1e-9:
                closed_fraction = (position - open_position) / span
                return _clamp(1.0 - closed_fraction, 0.0, 1.0)
            return _clamp(position, 0.0, 1.0)
        return fallback
    return _clamp(_safe_float(gripper_state, fallback), 0.0, 1.0)


def _gripper_open_fraction_from_side(side_state: Mapping[str, Any], fallback: float) -> float:
    if "gripper" in side_state:
        return _gripper_open_fraction(side_state.get("gripper"), fallback)
    sensors = _as_mapping(side_state.get("sensors"))
    if "robotiq" in sensors:
        return _gripper_open_fraction(sensors.get("robotiq"), fallback)
    return fallback


def _gripper_width_from_side(side_state: Mapping[str, Any], config: FrankaDualArmConfig) -> float:
    """Return total aperture in metres; scaled ROS joint positions are not metres.

    Prefer an explicitly measured metric width. The current Robotiq bridge has
    measured_width_m=None, so its configured native endpoints give a nominal
    linear aperture estimate. Never substitute the command or a previous frame.
    """
    grip = side_state.get("gripper", _as_mapping(side_state.get("sensors")).get("robotiq"))
    if grip is None:
        raise RuntimeError("Franka gripper feedback missing")
    if isinstance(grip, Mapping):
        status = _as_mapping(grip.get("driver_status"))
        if status.get("sample_fresh") is False or status.get("sample_valid") is False:
            raise RuntimeError("Franka gripper feedback is stale/invalid")
        if grip.get("measured_width_m") is not None:
            width = finite_gripper_value(grip["measured_width_m"])
        else:
            if grip.get("open_fraction") is not None:
                fraction = finite_gripper_value(grip["open_fraction"])
            elif grip.get("position") is not None:
                # Both native endpoints are required: neither 0.7929 nor a raw
                # 0..255 register value is a metric aperture by itself.
                opened = finite_gripper_value(grip.get("open_position"))
                closed = finite_gripper_value(grip.get("closed_position"))
                if abs(closed - opened) <= 1e-9:
                    raise ValueError("Franka gripper feedback endpoints coincide")
                fraction = 1.0 - (finite_gripper_value(grip["position"]) - opened) / (closed - opened)
            else:
                raise RuntimeError("Franka gripper feedback has no aperture or valid position")
            width = config.gripper_min_width + fraction * (config.gripper_max_open - config.gripper_min_width)
    else:
        # Input-only compatibility with older RPCs that publish an open fraction.
        width = config.gripper_min_width + finite_gripper_value(grip) * (config.gripper_max_open - config.gripper_min_width)
    return feedback_gripper_width(
        width, config.gripper_min_width, config.gripper_max_open,
        tolerance_m=config.gripper_feedback_width_tolerance_m,
    )


class FrankaDualArm(Robot):
    """Dual Franka robot controlled through a ROS2 ZeroRPC bridge."""

    config_class = FrankaDualArmConfig
    name = "franka_dual_arm"

    def __init__(self, config: FrankaDualArmConfig):
        super().__init__(config)
        self.config = config
        self._schema_mode = self._resolve_schema_mode(config.schema_mode)
        self.cameras = make_cameras_from_configs(config.cameras)
        self._is_connected = False
        self._robot: Optional[FrankaDualArmClient] = None
        self._observation_robot: Optional[FrankaDualArmClient] = None
        self._prev_observation: Optional[dict[str, Any]] = None
        self._cached_rpc_state: Optional[dict[str, Any]] = None
        self._num_joints_per_arm = int(config.num_joints_per_arm)

        self._last_left_gripper_open: Optional[float] = None
        self._last_right_gripper_open: Optional[float] = None
        self._left_gripper_state = 1.0
        self._right_gripper_state = 1.0
        self._warned_joint_control = False
        self._delta_clip_warn_count = 0
        self._nonfinite_action_warn_count = 0
        self._action_debug_enabled = False
        self._action_debug_every_n = 30
        self._action_debug_count = 0
        self._action_state_log_file: Optional[Any] = None
        self._action_state_log_path: Optional[Path] = None
        self._action_state_log_count = 0
        self._camera_stop_event = threading.Event()
        self._camera_threads: dict[str, threading.Thread] = {}
        self._camera_frames = CameraFrameBuffer(config.camera_frame_timeout_sec)

    @staticmethod
    def _resolve_schema_mode(schema_mode: str | None) -> str:
        mode = str(schema_mode or SCHEMA_MODE_X_EMBODIMENT).strip().lower()
        if mode not in VALID_SCHEMA_MODES:
            raise ValueError(
                f"FrankaDualArmConfig.schema_mode must be one of {sorted(VALID_SCHEMA_MODES)}; "
                f"got {schema_mode!r}."
            )
        return mode

    @property
    def schema_mode(self) -> str:
        return self._schema_mode

    # ==================== Connection ====================

    def connect(self) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self.name} is already connected.")

        logger.info("[FRANKA] Connecting to dual-arm server %s:%s", self.config.robot_ip, self.config.robot_port)
        self._observation_robot = FrankaDualArmClient(
            ip=self.config.robot_ip,
            port=self.config.robot_port,
            timeout=self.config.rpc_timeout_sec,
        )
        self._robot = FrankaDualArmClient(
            ip=self.config.robot_ip,
            port=self.config.robot_port,
            timeout=self.config.rpc_timeout_sec,
        )
        logger.info("[FRANKA] Server ping: %s", self._robot.ping())

        if self.config.use_gripper:
            try:
                self._robot.gripper_initialize()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[FRANKA] Gripper initialize failed: %s", exc)
            if self.config.open_grippers_on_connect:
                self._open_both_grippers(blocking=True)

        try:
            self._camera_stop_event = threading.Event()
            self._camera_frames = CameraFrameBuffer(self.config.camera_frame_timeout_sec)
            for cam_name, cam in self.cameras.items():
                cam.connect()
                logger.info("[CAM] %s connected", cam_name)

            for cam_name, cam in self.cameras.items():
                self._start_camera_thread(cam_name, cam)

            self._is_connected = True
            self._open_action_state_log()
            logger.info("[FRANKA] %s connected", self.name)
        except Exception:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        has_camera_threads = bool(self._camera_threads)
        has_connected_cameras = any(
            getattr(cam, "is_connected", getattr(cam, "connected", False))
            for cam in self.cameras.values()
        )
        has_rpc_client = self._robot is not None or self._observation_robot is not None
        if not (self.is_connected or has_camera_threads or has_connected_cameras or has_rpc_client):
            return

        self._close_action_state_log()
        self._stop_camera_threads()
        for cam in self.cameras.values():
            try:
                if getattr(cam, "is_connected", getattr(cam, "connected", False)):
                    cam.disconnect()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[CAM] Failed to disconnect camera cleanly: %s", exc)
        if self._robot is not None:
            try:
                self._robot.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[FRANKA] Failed to close RPC client cleanly: %s", exc)
            self._robot = None
        if self._observation_robot is not None:
            try:
                self._observation_robot.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[FRANKA] Failed to close observation RPC client cleanly: %s", exc)
            self._observation_robot = None
        self._is_connected = False
        self._cached_rpc_state = None
        self._prev_observation = None
        logger.info("[FRANKA] %s disconnected", self.name)

    # ==================== Reset ====================

    def reset(self) -> None:
        if not self.is_connected or self._robot is None:
            raise DeviceNotConnectedError(f"{self.name} is not connected.")

        if self.config.reset_go_home:
            self.go_home()
        else:
            logger.info("[FRANKA] Resetting target poses to current poses")
            self._robot.reset()
            self._cached_rpc_state = None
        if self.config.use_gripper and self.config.reset_opens_grippers:
            self._open_both_grippers(blocking=True)

    def go_home(self) -> None:
        if not self.is_connected or self._robot is None:
            raise DeviceNotConnectedError(f"{self.name} is not connected.")

        logger.info("[FRANKA] Moving both arms to server home pose")
        self._robot.go_home(
            "both",
            self.config.go_home_duration_sec,
            self.config.go_home_rate_hz,
        )
        self._cached_rpc_state = None

    def send_action_for_recorded_reset(self, action: dict[str, Any]) -> dict[str, Any]:
        """Run a reset action from a worker thread without reusing main-thread ZeroRPC clients."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self.name} is not connected.")

        sent_action = dict(action)
        if not sent_action.get("reset_requested", False):
            return self.send_action(sent_action)

        client = FrankaDualArmClient(
            ip=self.config.robot_ip,
            port=self.config.robot_port,
            timeout=self.config.rpc_timeout_sec,
        )
        try:
            if self.config.reset_go_home:
                logger.info("[FRANKA] Moving both arms to server home pose")
                client.go_home(
                    "both",
                    self.config.go_home_duration_sec,
                    self.config.go_home_rate_hz,
                )
            else:
                logger.info("[FRANKA] Resetting target poses to current poses")
                client.reset()

            if self.config.use_gripper and self.config.reset_opens_grippers:
                client.left_gripper_goto(
                    width=self.config.gripper_max_open,
                    speed=self.config.gripper_speed,
                    force=self.config.gripper_force,
                    blocking=True,
                )
                client.right_gripper_goto(
                    width=self.config.gripper_max_open,
                    speed=self.config.gripper_speed,
                    force=self.config.gripper_force,
                    blocking=True,
                )
                self._last_left_gripper_open = 1.0
                self._last_right_gripper_open = 1.0
        finally:
            client.close()

        self._cached_rpc_state = None
        return sent_action

    def _open_both_grippers(self, blocking: bool = True) -> None:
        if self._robot is None:
            return
        self._robot.left_gripper_goto(
            width=self.config.gripper_max_open,
            speed=self.config.gripper_speed,
            force=self.config.gripper_force,
            blocking=blocking,
        )
        self._robot.right_gripper_goto(
            width=self.config.gripper_max_open,
            speed=self.config.gripper_speed,
            force=self.config.gripper_force,
            blocking=blocking,
        )
        self._last_left_gripper_open = 1.0
        self._last_right_gripper_open = 1.0
        self._cached_rpc_state = None

    # ==================== Actions ====================

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.is_connected or self._robot is None:
            raise DeviceNotConnectedError(f"{self.name} is not connected.")

        sent_action = dict(action)

        if action.get("reset_requested", False):
            self.reset()
            return sent_action

        server_action: dict[str, Any] = {}
        gripper_updates: list[tuple[str, float]] = []
        rpc_steps: list[dict[str, Any]] = []
        state_before = self._compact_rpc_state(self._cached_rpc_state)

        has_cartesian_action = self._has_cartesian_action(action)
        if not self.config.debug:
            if has_cartesian_action:
                self._add_cartesian_step_action(server_action, sent_action, action)
            elif all(f"left_joint_{i + 1}.pos" in action for i in range(self._num_joints_per_arm)):
                self._send_action_joint(action)
        elif has_cartesian_action:
            zero_delta = np.zeros(6, dtype=float)
            self._update_sent_cartesian_action(sent_action, zero_delta, zero_delta, action)

        if self.config.use_gripper:
            for side in ("left", "right"):
                gripper_value, source_key = self._gripper_value_from_action(action, side)
                if gripper_value is _MISSING:
                    continue
                public_key = self._public_gripper_action_key(side)
                sent_value = self._add_gripper_step_action(
                    server_action,
                    side,
                    float(gripper_value),
                    gripper_updates,
                    source_key=source_key,
                )
                sent_action[public_key] = sent_value
                if source_key is not None:
                    sent_action[source_key] = sent_value

        if has_cartesian_action and not self._server_action_has_motion(server_action):
            rpc_action: dict[str, Any] = {}
            step_result = self._robot.step(rpc_action)
            rpc_steps.append({"action": rpc_action, "result": self._summarize_step_result(step_result)})
            self._update_cached_rpc_state_from_step(step_result)

        if server_action:
            step_result = self._robot.step(server_action)
            if isinstance(step_result, Mapping) and step_result.get("ok") is False:
                raise RuntimeError(f"Franka rejected action: {step_result}")
            rpc_steps.append({"action": dict(server_action), "result": self._summarize_step_result(step_result)})
            self._update_cached_rpc_state_from_step(step_result)
            for side, open_fraction in gripper_updates:
                if side == "left":
                    self._last_left_gripper_open = open_fraction
                else:
                    self._last_right_gripper_open = open_fraction

        self._log_action_debug(sent_action)
        self._log_action_state(action, sent_action, server_action, rpc_steps, state_before, has_cartesian_action)
        return sent_action

    def set_action_debug(self, enabled: bool, every_n: int = 30) -> None:
        self._action_debug_enabled = bool(enabled)
        self._action_debug_every_n = max(1, int(every_n))
        self._action_debug_count = 0

    def _open_action_state_log(self) -> None:
        if not self.config.action_state_log_enabled or self._action_state_log_file is not None:
            return

        log_dir = Path(self.config.action_state_log_dir).expanduser()
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._action_state_log_path = log_dir / f"franka_action_state_{timestamp}.jsonl"
        self._action_state_log_file = self._action_state_log_path.open("a", encoding="utf-8", buffering=1)
        self._action_state_log_count = 0
        logger.info("[FRANKA LOG] action/state JSONL: %s", self._action_state_log_path)

    def _close_action_state_log(self) -> None:
        if self._action_state_log_file is None:
            return
        try:
            self._action_state_log_file.flush()
            self._action_state_log_file.close()
        finally:
            self._action_state_log_file = None

    def _summarize_step_result(self, step_result: Any) -> Any:
        if not isinstance(step_result, Mapping):
            return _jsonable(step_result)

        summary: dict[str, Any] = {"keys": list(step_result.keys())}
        if "observation" in step_result:
            summary["observation"] = self._compact_rpc_state(step_result.get("observation"))
        for key in ("reward", "done", "info", "ok", "status"):
            if key in step_result:
                summary[key] = _jsonable(step_result.get(key))
        if self.config.action_state_log_raw_rpc:
            summary["raw"] = _jsonable(step_result)
        return summary

    def _compact_rpc_state(self, state: Any) -> dict[str, Any] | None:
        if not isinstance(state, Mapping):
            return None

        compact: dict[str, Any] = {}
        for side in ("left", "right"):
            side_key = f"{side}_arm"
            side_state = _as_mapping(state.get(side_key, {}))
            robot_state = _robot_state_from_side(side_state)
            if not side_state and not robot_state:
                compact[side] = None
                continue

            compact_side: dict[str, Any] = {
                "ee_pose": _ee_pose_from_side(side_state).tolist(),
                "joint_positions": _as_np(
                    robot_state.get("joint_positions"),
                    self._num_joints_per_arm,
                ).tolist(),
                "keys": list(side_state.keys()),
            }
            if self.config.use_gripper:
                compact_side["gripper_open_fraction"] = _gripper_open_fraction_from_side(
                    side_state,
                    self._left_gripper_state if side == "left" else self._right_gripper_state,
                )
            compact[side] = compact_side
        return compact

    def _action_state_summary(
        self,
        sent_action: dict[str, Any],
        server_action: dict[str, Any],
        has_cartesian_action: bool,
    ) -> dict[str, Any]:
        left_delta, right_delta = self._cartesian_deltas_from_action(sent_action)
        summary: dict[str, Any] = {"has_cartesian_action": has_cartesian_action}
        for side, delta in (("left", left_delta), ("right", right_delta)):
            side_action = _as_mapping(server_action.get(f"{side}_arm", {}))
            summary[side] = {
                "translation_norm": float(np.linalg.norm(delta[:3])),
                "rotation_norm": float(np.linalg.norm(delta[3:])),
                "delta": delta.tolist(),
                "motion_sent": "motion" in side_action,
                "gripper_sent": "gripper" in side_action,
            }
        return summary

    def _log_action_state(
        self,
        raw_action: dict[str, Any],
        sent_action: dict[str, Any],
        server_action: dict[str, Any],
        rpc_steps: list[dict[str, Any]],
        state_before: dict[str, Any] | None,
        has_cartesian_action: bool,
    ) -> None:
        if self._action_state_log_file is None:
            return

        self._action_state_log_count += 1
        every_n = max(1, int(self.config.action_state_log_every_n))
        if self._action_state_log_count > 5 and self._action_state_log_count % every_n != 0:
            return

        record = {
            "index": self._action_state_log_count,
            "time_wall": datetime.now().isoformat(timespec="milliseconds"),
            "time_monotonic": time.monotonic(),
            "raw_action": raw_action,
            "sent_action": sent_action,
            "server_action": server_action,
            "rpc_steps": rpc_steps,
            "summary": self._action_state_summary(sent_action, server_action, has_cartesian_action),
            "state_before": state_before,
            "state_after": self._compact_rpc_state(self._cached_rpc_state),
        }

        try:
            self._action_state_log_file.write(json.dumps(_jsonable(record), separators=(",", ":")) + "\n")
        except Exception as exc:  # noqa: BLE001
            logger.warning("[FRANKA LOG] Failed to write action/state log: %s", exc)

    def _log_action_debug(self, action: dict[str, Any]) -> None:
        if not self._action_debug_enabled:
            return

        self._action_debug_count += 1
        if self._action_debug_count > 5 and self._action_debug_count % self._action_debug_every_n != 0:
            return

        left_delta, right_delta = self._cartesian_deltas_from_action(action)
        left_grip, _ = self._gripper_value_from_action(action, "left")
        right_grip, _ = self._gripper_value_from_action(action, "right")
        logger.info(
            "[FRANKA ACTION] step=%d left_xyz=%.6f right_xyz=%.6f left_rot=%.6f right_rot=%.6f "
            "left_grip=%s right_grip=%s",
            self._action_debug_count,
            float(np.linalg.norm(left_delta[:3])),
            float(np.linalg.norm(right_delta[:3])),
            float(np.linalg.norm(left_delta[3:])),
            float(np.linalg.norm(right_delta[3:])),
            None if left_grip is _MISSING else left_grip,
            None if right_grip is _MISSING else right_grip,
        )

    def _add_cartesian_step_action(
        self,
        server_action: dict[str, Any],
        sent_action: dict[str, Any],
        action: dict[str, Any],
    ) -> None:
        left_delta, right_delta = self._cartesian_deltas_from_action(action)
        # A packet suppressed by the same threshold used below is a no-op,
        # including in the returned action that becomes the training label.
        for delta in (left_delta, right_delta):
            if np.linalg.norm(delta) < 1e-9:
                delta[:] = 0.0
        self._update_sent_cartesian_action(sent_action, left_delta, right_delta, action)
        if np.linalg.norm(left_delta) >= 1e-9:
            server_action.setdefault("left_arm", {})["motion"] = {
                "translation": left_delta[:3].tolist(),
                "rotation_rotvec": left_delta[3:].tolist(),
            }
        if np.linalg.norm(right_delta) >= 1e-9:
            server_action.setdefault("right_arm", {})["motion"] = {
                "translation": right_delta[:3].tolist(),
                "rotation_rotvec": right_delta[3:].tolist(),
            }

    def _cartesian_deltas_from_action(self, action: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        left_delta = np.array(
            [
                self._first_action_value(action, self._cartesian_action_keys("left", axis), 0.0)
                for axis in AXES
            ],
            dtype=float,
        )
        right_delta = np.array(
            [
                self._first_action_value(action, self._cartesian_action_keys("right", axis), 0.0)
                for axis in AXES
            ],
            dtype=float,
        )

        if not np.all(np.isfinite(left_delta)) or not np.all(np.isfinite(right_delta)):
            self._nonfinite_action_warn_count += 1
            if self._nonfinite_action_warn_count <= 5 or self._nonfinite_action_warn_count % 100 == 0:
                logger.warning(
                    "[FRANKA] Non-finite cartesian action received; replacing NaN/Inf with 0 "
                    "(left=%s right=%s)",
                    left_delta.tolist(),
                    right_delta.tolist(),
                )
            left_delta = np.nan_to_num(left_delta, nan=0.0, posinf=0.0, neginf=0.0)
            right_delta = np.nan_to_num(right_delta, nan=0.0, posinf=0.0, neginf=0.0)

        if self.config.max_cartesian_delta is None and self.config.max_rotation_delta is None:
            return left_delta, right_delta

        raw_left = left_delta.copy()
        raw_right = right_delta.copy()
        if self.config.max_cartesian_delta is not None:
            max_translation = float(self.config.max_cartesian_delta)
            if max_translation > 0.0:
                left_delta[:3] = np.clip(left_delta[:3], -max_translation, max_translation)
                right_delta[:3] = np.clip(right_delta[:3], -max_translation, max_translation)

        if self.config.max_rotation_delta is not None:
            max_rotation = float(self.config.max_rotation_delta)
            if max_rotation > 0.0:
                left_delta[3:] = np.clip(left_delta[3:], -max_rotation, max_rotation)
                right_delta[3:] = np.clip(right_delta[3:], -max_rotation, max_rotation)

        if not np.allclose(raw_left, left_delta) or not np.allclose(raw_right, right_delta):
            self._delta_clip_warn_count += 1
            if self._delta_clip_warn_count <= 5 or self._delta_clip_warn_count % 100 == 0:
                logger.warning(
                    "[FRANKA] Cartesian action clipped to per-step limits "
                    "(max_translation=%s max_rotation=%s); raw_left=%s raw_right=%s",
                    self.config.max_cartesian_delta,
                    self.config.max_rotation_delta,
                    raw_left.tolist(),
                    raw_right.tolist(),
                )
        return left_delta, right_delta

    def _update_sent_cartesian_action(
        self,
        sent_action: dict[str, Any],
        left_delta: np.ndarray,
        right_delta: np.ndarray,
        source_action: dict[str, Any],
    ) -> None:
        for index, axis in enumerate(AXES):
            if self.schema_mode == SCHEMA_MODE_X_EMBODIMENT:
                sent_action[f"left_delta_ee_pose.{axis}"] = float(left_delta[index])
                sent_action[f"right_delta_ee_pose.{axis}"] = float(right_delta[index])
            for left_key in self._cartesian_action_keys("left", axis):
                if left_key in source_action:
                    sent_action[left_key] = float(left_delta[index])

            for right_key in self._cartesian_action_keys("right", axis):
                if right_key in source_action:
                    sent_action[right_key] = float(right_delta[index])

    @staticmethod
    def _server_action_has_motion(server_action: dict[str, Any]) -> bool:
        for side_action in server_action.values():
            if isinstance(side_action, Mapping) and "motion" in side_action:
                return True
        return False

    def _has_cartesian_action(self, action: dict[str, Any]) -> bool:
        for side in ("left", "right"):
            for axis in AXES:
                if any(key in action for key in self._cartesian_action_keys(side, axis)):
                    return True
        return False

    @staticmethod
    def _cartesian_action_keys(side: str, axis: str) -> list[str]:
        # Dotted keys are the Nero schema used by this repository. Flat
        # left_delta_roll/pitch/yaw aliases are accepted only as input aliases.
        return _unique(
            [
                f"{side}_delta_ee_pose.{axis}",
                f"{side}_delta_{_FLAT_AXIS_ALIASES[axis]}",
            ]
        )

    @staticmethod
    def _first_action_value(
        action: dict[str, Any],
        keys: list[str],
        default: float,
    ) -> float:
        for key in keys:
            if key in action:
                return float(action[key])
        return float(default)

    def _public_gripper_action_key(self, side: str) -> str:
        if self.schema_mode == SCHEMA_MODE_X_EMBODIMENT:
            return f"{side}_gripper_width"
        if self.schema_mode == SCHEMA_MODE_NERO_COMPATIBLE:
            return f"{side}_gripper_cmd"
        return f"{side}_gripper_cmd_bin"

    def _gripper_action_keys(self, side: str) -> list[str]:
        public_key = self._public_gripper_action_key(side)
        return _unique(
            [public_key, f"{side}_gripper_width", f"{side}_gripper_cmd", f"{side}_gripper_cmd_bin"]
        )

    def _gripper_value_from_action(self, action: dict[str, Any], side: str) -> tuple[Any, str | None]:
        for key in self._gripper_action_keys(side):
            if key in action:
                return action[key], key
        return _MISSING, None

    def _send_action_cartesian(self, action: dict[str, Any]) -> None:
        left_delta, right_delta = self._cartesian_deltas_from_action(action)

        if np.linalg.norm(left_delta) < 1e-9 and np.linalg.norm(right_delta) < 1e-9:
            return

        self._robot.dual_robot_move_to_ee_pose(left_delta, right_delta, delta=True, wait=False)

    def _send_action_joint(self, action: dict[str, Any]) -> None:
        if not self._warned_joint_control:
            logger.warning(
                "[FRANKA] Joint actions were provided, but this server controls "
                "cartesian equilibrium_pose topics. Joint command is ignored."
            )
            self._warned_joint_control = True

    def _handle_gripper(self, side: str, value: float) -> None:
        if self._robot is None:
            return
        server_action: dict[str, Any] = {}
        gripper_updates: list[tuple[str, float]] = []
        self._add_gripper_step_action(server_action, side, value, gripper_updates)
        if server_action:
            step_result = self._robot.step(server_action)
            self._update_cached_rpc_state_from_step(step_result)
            for update_side, open_fraction in gripper_updates:
                if update_side == "left":
                    self._last_left_gripper_open = open_fraction
                else:
                    self._last_right_gripper_open = open_fraction

    def _add_gripper_step_action(
        self,
        server_action: dict[str, Any],
        side: str,
        value: float,
        gripper_updates: list[tuple[str, float]],
        *,
        source_key: str | None = None,
    ) -> float:
        if self.schema_mode == SCHEMA_MODE_X_EMBODIMENT:
            if source_key == f"{side}_gripper_width":
                width = clip_gripper_width(value, self.config.gripper_min_width, self.config.gripper_max_open)
            else:
                # Input-only migration path for old normalized action keys.
                width = width_from_normalized_command(
                    value,
                    self.config.gripper_min_width,
                    self.config.gripper_max_open,
                    reverse=self.config.gripper_reverse,
                )
            open_fraction = (
                width / self.config.gripper_max_open
                if self.config.gripper_max_open > 1e-12
                else 0.0
            )

            if side == "left":
                if self._last_left_gripper_open is not None and abs(open_fraction - self._last_left_gripper_open) < 1e-4:
                    return self._last_left_gripper_open * self.config.gripper_max_open
                side_key = "left_arm"
            else:
                if self._last_right_gripper_open is not None and abs(open_fraction - self._last_right_gripper_open) < 1e-4:
                    return self._last_right_gripper_open * self.config.gripper_max_open
                side_key = "right_arm"

            server_action.setdefault(side_key, {})["gripper"] = {
                "width": width,
                "max_velocity": self.config.gripper_speed,
                "max_effort": self.config.gripper_force,
            }
            gripper_updates.append((side, open_fraction))
            return width

        commanded_open_fraction = _clamp(value, 0.0, 1.0)
        open_fraction = commanded_open_fraction
        if self.config.gripper_reverse:
            open_fraction = 1.0 - open_fraction
        width = open_fraction * self.config.gripper_max_open

        if side == "left":
            if self._last_left_gripper_open is not None and abs(open_fraction - self._last_left_gripper_open) < 1e-4:
                return commanded_open_fraction
            side_key = "left_arm"
        else:
            if self._last_right_gripper_open is not None and abs(open_fraction - self._last_right_gripper_open) < 1e-4:
                return commanded_open_fraction
            side_key = "right_arm"

        server_action.setdefault(side_key, {})["gripper"] = {
            "width": width,
            "max_velocity": self.config.gripper_speed,
            "max_effort": self.config.gripper_force,
        }
        gripper_updates.append((side, open_fraction))
        return commanded_open_fraction

    # ==================== Observations ====================

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected or self._robot is None:
            raise DeviceNotConnectedError(f"{self.name} is not connected.")

        try:
            state = self._get_cached_or_live_state()
        except Exception as exc:  # noqa: BLE001
            logger.warning("[FRANKA] get_full_state failed: %s", exc)
            raise

        left_side = _as_mapping(state.get("left_arm", {}))
        right_side = _as_mapping(state.get("right_arm", {}))
        left_robot_state = _robot_state_from_side(left_side)
        right_robot_state = _robot_state_from_side(right_side)

        left_joints = _as_np(left_robot_state.get("joint_positions"), self._num_joints_per_arm)
        right_joints = _as_np(right_robot_state.get("joint_positions"), self._num_joints_per_arm)

        left_pose = _ee_pose_from_side(left_side)
        right_pose = _ee_pose_from_side(right_side)

        left_cmd = None
        right_cmd = None
        if self.config.use_gripper:
            left_width = _gripper_width_from_side(left_side, self.config)
            right_width = _gripper_width_from_side(right_side, self.config)
            span = self.config.gripper_max_open - self.config.gripper_min_width
            left_grip = (left_width - self.config.gripper_min_width) / span
            right_grip = (right_width - self.config.gripper_min_width) / span
            if self.schema_mode == SCHEMA_MODE_X_EMBODIMENT:
                # The canonical observation is a physical aperture in metres,
                # independent of any legacy command-direction setting.
                self._left_gripper_state = _clamp(left_grip, 0.0, 1.0)
                self._right_gripper_state = _clamp(right_grip, 0.0, 1.0)
                left_cmd, right_cmd = left_width, right_width
            else:
                if self.config.gripper_reverse:
                    left_grip = 1.0 - left_grip
                    right_grip = 1.0 - right_grip
                self._left_gripper_state = _clamp(left_grip, 0.0, 1.0)
                self._right_gripper_state = _clamp(right_grip, 0.0, 1.0)
                left_cmd = (
                    self._last_left_gripper_open
                    if self._last_left_gripper_open is not None
                    else self._left_gripper_state
                )
                right_cmd = (
                    self._last_right_gripper_open
                    if self._last_right_gripper_open is not None
                    else self._right_gripper_state
                )

        obs = self._format_observation(
            left_joints=left_joints,
            right_joints=right_joints,
            left_pose=left_pose,
            right_pose=right_pose,
            left_gripper_cmd=left_cmd,
            right_gripper_cmd=right_cmd,
        )

        obs.update(self._snapshot_latest_frames())

        self._prev_observation = obs
        return obs

    def _format_observation(
        self,
        *,
        left_joints: np.ndarray,
        right_joints: np.ndarray,
        left_pose: np.ndarray,
        right_pose: np.ndarray,
        left_gripper_cmd: float | None,
        right_gripper_cmd: float | None,
    ) -> dict[str, Any]:
        obs: dict[str, Any] = {}
        if self.schema_mode == SCHEMA_MODE_X_EMBODIMENT:
            for i, axis in enumerate(AXES):
                obs[f"left_ee_pose.{axis}"] = float(left_pose[i])
            for i, axis in enumerate(AXES):
                obs[f"right_ee_pose.{axis}"] = float(right_pose[i])
            if self.config.use_gripper:
                obs["left_gripper_width"] = float(left_gripper_cmd)
                obs["right_gripper_width"] = float(right_gripper_cmd)
            return obs

        if self.schema_mode == SCHEMA_MODE_NERO_COMPATIBLE:
            for i in range(self._num_joints_per_arm):
                obs[f"left_joint_{i + 1}.pos"] = float(left_joints[i])
            for i in range(self._num_joints_per_arm):
                obs[f"right_joint_{i + 1}.pos"] = float(right_joints[i])
            for i, axis in enumerate(AXES):
                obs[f"left_ee_pose.{axis}"] = float(left_pose[i])
            for i, axis in enumerate(AXES):
                obs[f"right_ee_pose.{axis}"] = float(right_pose[i])
            if self.config.use_gripper:
                obs["left_gripper_cmd"] = float(left_gripper_cmd)
                obs["right_gripper_cmd"] = float(right_gripper_cmd)
            return obs

        for i in range(self._num_joints_per_arm):
            obs[f"left_joint_{i + 1}.pos"] = float(left_joints[i])
            obs[f"right_joint_{i + 1}.pos"] = float(right_joints[i])
        for i, axis in enumerate(AXES):
            obs[f"left_ee_pose.{axis}"] = float(left_pose[i])
            obs[f"right_ee_pose.{axis}"] = float(right_pose[i])
        if self.config.use_gripper:
            obs["left_gripper_state_norm"] = self._left_gripper_state
            obs["right_gripper_state_norm"] = self._right_gripper_state
            obs["left_gripper_cmd_bin"] = float(left_gripper_cmd)
            obs["right_gripper_cmd_bin"] = float(right_gripper_cmd)
        return obs

    def _update_cached_rpc_state_from_step(self, step_result: Any) -> None:
        if not isinstance(step_result, Mapping):
            return
        if step_result.get("ok") is False:
            raise RuntimeError(f"Franka rejected action: {step_result}")
        def check_info(value):
            if isinstance(value, Mapping):
                if value.get("error"):
                    raise RuntimeError(f"Franka command failed: {value['error']}")
                for item in value.values():
                    check_info(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    check_info(item)
        check_info(step_result.get("info"))
        observation = step_result.get("observation")
        if isinstance(observation, Mapping):
            self._cached_rpc_state = dict(observation)

    def _get_cached_or_live_state(self) -> dict[str, Any]:
        if self._cached_rpc_state is not None:
            return self._cached_rpc_state
        state_client = self._observation_robot or self._robot
        state = state_client.get_full_state()
        if not isinstance(state, Mapping):
            raise RuntimeError(f"Unexpected state payload from RPC server: {type(state)!r}")
        self._cached_rpc_state = dict(state)
        return self._cached_rpc_state

    def clear_observation_cache(self) -> None:
        self._cached_rpc_state = None

    def _start_camera_thread(self, cam_name: str, cam: Any) -> None:
        thread = threading.Thread(
            target=self._camera_read_loop,
            args=(cam_name, cam),
            name=f"{self.name}_{cam_name}_reader",
            daemon=True,
        )
        self._camera_threads[cam_name] = thread
        thread.start()

    def _stop_camera_threads(self) -> None:
        self._camera_stop_event.set()
        self._camera_frames.close()
        for thread in self._camera_threads.values():
            thread.join(timeout=1.0)
        self._camera_threads.clear()

    def _camera_read_loop(self, cam_name: str, cam: Any) -> None:
        stop_event, frames = self._camera_stop_event, self._camera_frames
        while not stop_event.is_set():
            try:
                frame = cam.read()
                if stop_event.is_set():
                    break
                frames.publish(cam_name, frame)
                frames.check([cam_name])
            except Exception as exc:  # noqa: BLE001
                if not stop_event.is_set():
                    frames.fail(cam_name, exc)
                    logger.error("[CAM] %s read failed; recording must stop: %s", cam_name, exc)
                break

            # RealSense reads block naturally. This tiny wait keeps synthetic test cameras
            # from spinning a tight CPU loop while remaining effectively free in practice.
            stop_event.wait(timeout=0.001)

    def _snapshot_latest_frames(self) -> dict[str, Any]:
        if not self.cameras:
            return {}
        if self._camera_threads:
            return self._camera_frames.take(self.cameras)
        return self._camera_frames.capture(self.cameras)

    def check_camera_health(self) -> None:
        if self.cameras:
            self._camera_frames.check(self.cameras)

    # ==================== Features ====================

    @property
    def action_features(self) -> dict[str, type]:
        if self.schema_mode == SCHEMA_MODE_X_EMBODIMENT:
            return x_embodiment_action_features(use_gripper=self.config.use_gripper)

        if self.schema_mode == SCHEMA_MODE_NERO_COMPATIBLE:
            keys = list(NERO_COMPAT_ACTION_KEYS[:12])
            if self.config.use_gripper:
                keys.extend(NERO_COMPAT_ACTION_KEYS[12:])
            return _ordered_float_features(keys)

        features: dict[str, type] = {}
        if self.config.control_mode in {"oculus", "spacemouse"}:
            for axis in AXES:
                features[f"left_delta_ee_pose.{axis}"] = float
                features[f"right_delta_ee_pose.{axis}"] = float
        else:
            for i in range(self._num_joints_per_arm):
                features[f"left_joint_{i + 1}.pos"] = float
                features[f"right_joint_{i + 1}.pos"] = float
        if self.config.use_gripper:
            features["left_gripper_cmd_bin"] = float
            features["right_gripper_cmd_bin"] = float
        return features

    @property
    def observation_features(self) -> dict[str, Any]:
        if self.schema_mode == SCHEMA_MODE_X_EMBODIMENT:
            return x_embodiment_observation_features(
                self.cameras,
                use_gripper=self.config.use_gripper,
            )

        motor_features = (
            self._nero_compatible_motors_ft
            if self.schema_mode == SCHEMA_MODE_NERO_COMPATIBLE
            else self._franka_native_motors_ft
        )
        return {**motor_features, **self._cameras_ft}

    @property
    def _nero_compatible_motors_ft(self) -> dict[str, type]:
        features: dict[str, type] = {}
        for i in range(self._num_joints_per_arm):
            features[f"left_joint_{i + 1}.pos"] = float
        for i in range(self._num_joints_per_arm):
            features[f"right_joint_{i + 1}.pos"] = float
        for axis in AXES:
            features[f"left_ee_pose.{axis}"] = float
        for axis in AXES:
            features[f"right_ee_pose.{axis}"] = float
        if self.config.use_gripper:
            features["left_gripper_cmd"] = float
            features["right_gripper_cmd"] = float
        return features

    @property
    def _franka_native_motors_ft(self) -> dict[str, type]:
        features: dict[str, type] = {}
        for i in range(self._num_joints_per_arm):
            features[f"left_joint_{i + 1}.pos"] = float
            features[f"right_joint_{i + 1}.pos"] = float
        for axis in AXES:
            features[f"left_ee_pose.{axis}"] = float
            features[f"right_ee_pose.{axis}"] = float
        if self.config.use_gripper:
            features["left_gripper_state_norm"] = float
            features["right_gripper_state_norm"] = float
            features["left_gripper_cmd_bin"] = float
            features["right_gripper_cmd_bin"] = float
        return features

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam_name: (cam.height, cam.width, 3)
            for cam_name, cam in self.cameras.items()
        }

    # ==================== Robot Interface ====================

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @is_connected.setter
    def is_connected(self, value: bool) -> None:
        self._is_connected = value

    def calibrate(self) -> None:
        pass

    def is_calibrated(self) -> bool:
        return self.is_connected

    def configure(self) -> None:
        pass


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = FrankaDualArmConfig(debug=True)
    robot = FrankaDualArm(cfg)
    robot.connect()
    print(robot.get_observation().keys())
    robot.disconnect()
