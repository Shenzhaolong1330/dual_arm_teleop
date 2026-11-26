"""
Nero dual-arm robot implementation.
Each arm has 7 DOF with agx_gripper as end effector.
Uses Oculus Quest for teleoperation control.
"""

import logging
import threading
import time
from typing import Any, Optional
import numpy as np

from lerobot.cameras import make_cameras_from_configs
from lerobot.utils.errors import DeviceNotConnectedError, DeviceAlreadyConnectedError
from lerobot.robots.robot import Robot

from robots.camera_health import CameraFrameBuffer

from robots.dual_arm_schema import (
    AXES,
    action_features as x_embodiment_action_features,
    clip_gripper_width,
    feedback_gripper_width,
    observation_features as x_embodiment_observation_features,
    width_from_normalized_command,
)
from robots.pose_frames import BaseToWorldTransform
from .config_nero import NeroDualArmConfig
from .nero_interface_client import NeroDualArmClient
from .physical_protocol import (
    PROTOCOL, rpy_pose_to_rotvec, rotvec_pose_to_rpy, tool_pose, validate_receipt, vector6,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class NeroDualArm(Robot):
    """
    Dual-arm Nero robot
    Each arm has 7 DOF, total 14 DOF.
    """
    
    config_class = NeroDualArmConfig
    name = "nero_dual_arm"
    
    def __init__(self, config: NeroDualArmConfig):
        super().__init__(config)
        self.cameras = make_cameras_from_configs(config.cameras)

        self.config = config
        self._camera_stop_event = threading.Event()
        self._camera_threads: dict[str, threading.Thread] = {}
        self._connected_cameras: dict[str, Any] = {}
        self._camera_frames = CameraFrameBuffer(config.camera_frame_timeout_sec)
        if config.cartesian_protocol not in {"v2", "legacy_rpy"}:
            raise ValueError("cartesian_protocol must be v2 or legacy_rpy")
        for side in ("left", "right"):
            tool_pose(np.zeros(6), getattr(config, f"{side}_tcp_in_native"))
            if (config.cartesian_protocol == "legacy_rpy"
                    and not np.allclose(getattr(config, f"{side}_tcp_in_native"), [0, 0, 0, 1, 0, 0, 0])):
                raise ValueError("A custom Nero TCP requires the v2 protocol")
        vector6(config.expected_server_tcp_offset_rpy)
        self._last_command_receipts = {}
        self._supports_servo_gate = False
        self._servo_gate_enabled = {"left": False, "right": False}
        if config.observation_pose_frame not in {"base", "world"}:
            raise ValueError("observation_pose_frame must be 'base' or 'world'.")
        self._pose_transforms = {}
        if config.observation_pose_frame == "world":
            for side in ("left", "right"):
                name = f"{side}_base_pose_in_world"
                extrinsic = getattr(config, name)
                if extrinsic is None:
                    raise ValueError(f"{name} is required for observation_pose_frame='world'.")
                self._pose_transforms[side] = BaseToWorldTransform(extrinsic, name=name)
        self._is_connected = False
        self._robot: Optional[NeroDualArmClient] = None
        self._prev_observation = None
        self._num_joints_per_arm = 7
        self._cartesian_rejections = {"left": 0, "right": 0}
        
        # Gripper settings
        self._gripper_force = config.gripper_force
        self._left_gripper_target_width = None
        self._right_gripper_target_width = None
        self._left_gripper_width = float(config.gripper_max_open)
        self._right_gripper_width = float(config.gripper_max_open)

        # Action smoothing
        # self._smoothing_alpha = 0.4
        # self._left_smoothed_delta = None
        # self._right_smoothed_delta = None

        # 发送频率控制
        self.action_send_freq = 100.0  # 50Hz
        self.action_send_dt = 1.0 / self.action_send_freq
        self.last_action_send_time = 0.0

    def _should_send_action(self) -> bool:
        """检查是否应该发送action（频率限制）"""
        current_time = time.monotonic()
        if current_time - self.last_action_send_time >= self.action_send_dt:
            self.last_action_send_time = current_time
            return True
        return False

    def connect(self, calibrate: bool = True) -> None:
        """Connect to the robot.
        
        Args:
            calibrate: Whether to calibrate the robot after connecting.
        """
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self.name} is already connected.")
        
        logger.info("\n" + "=" * 60)
        logger.info("[ROBOT] Connecting to Nero Dual-Arm System")
        logger.info("=" * 60)
        
        # Connect to dual-arm server (single port)
        self._robot = self.check_nero_connection()
        # print("Nero dual-arm connected successfully.")
        
        # Connect to gripper server
        if self.config.use_gripper:
            self.initialize_grippers()
        
        logger.info("\n===== [CAM] Initializing Cameras =====")
        try:
            self._connect_cameras()
        except Exception:
            self.disconnect()
            raise
        logger.info("===== [CAM] Cameras Initialized Successfully =====\n")
        
        self.is_connected = True
        logger.info(f"[INFO] {self.name} initialization completed successfully.\n")
    
    def check_nero_connection(self) -> NeroDualArmClient:
        """Connect to Nero dual-arm server via zerorpc (single port)."""
        try:
            logger.info("\n===== [ROBOT] Connecting to Nero dual-arm =====")
            
            robot = NeroDualArmClient(
                ip=self.config.robot_ip,
                port=self.config.robot_port
            )
            if self.config.cartesian_protocol == "v2":
                protocol = robot.get_teleop_protocol()
                if not isinstance(protocol, dict) or protocol.get("protocol") != PROTOCOL:
                    robot.close()
                    raise RuntimeError("Nero NUC requires nero.cartesian-target.v2 before recording")
                self._supports_servo_gate = protocol.get("clutch_gate") == "explicit_hold_v1"
                if protocol.get("controller") == "direct_pose_ik" and (
                        protocol.get("controller_revision") != "bounded_direct_pose_ik_v19"
                        or protocol.get("command_delivery") != "one_target_one_js_v1"
                        or protocol.get("reference_tracking") != "accepted_command_fk_v1"
                        or protocol.get("ik_bounds") != "original_output_box_v1"
                        or protocol.get("partial_target") != "command_fk_receipt_v1"
                        or not self._supports_servo_gate):
                    robot.close()
                    raise RuntimeError(
                        "Nero direct IK protocol is incompatible; v19 SDK-boundary fix is required. "
                        "Stop record, then restart "
                        "bash ~/szl_ws/start_nero_servo.sh on the NUC."
                    )
                if protocol.get("controller") == "differential_servo" and not self._supports_servo_gate:
                    robot.close()
                    raise RuntimeError("Update the NUC servo: explicit Grip hold gate is required")
                if (protocol.get("controller") == "differential_servo"
                        and protocol.get("redundancy_control") != "projected_clutch_posture_v1"):
                    robot.close()
                    raise RuntimeError(
                        "NUC is still running an old servo without projected posture control. "
                        "Stop the old Server, then run bash ~/szl_ws/start_nero_servo.sh on the NUC; "
                        "expected revision projected_posture_v9 or compatible redundancy_control."
                    )
                if (protocol.get("controller") == "differential_servo" and (
                        protocol.get("grip_reengage") != "brake_then_reanchor_v1"
                        or protocol.get("stationary_redundancy") != "zero_posture_drive_bounded_braking_v1")):
                    robot.close()
                    raise RuntimeError(
                        "NUC Server has not loaded the stationary IK / fast Grip fix (v13). "
                        "With record stopped and the workspace clear, stop the old Server "
                        "then run bash ~/szl_ws/start_nero_servo.sh on the NUC. "
                        "Copying the file alone does not update a running Server."
                    )
                if (protocol.get("controller") == "differential_servo"
                        and (protocol.get("same_grip_target") != "preserve_bounded_goal_v1"
                             or protocol.get("posture_drive") != "task_velocity_capped_v1")):
                    robot.close()
                    raise RuntimeError(
                        "NUC Server has not loaded the incremental hold fix (v14). "
                        "Stop the old Server with record stopped, then run "
                        "bash ~/szl_ws/start_nero_servo.sh on the NUC."
                    )
                if (protocol.get("controller") == "differential_servo" and (
                        protocol.get("reference_tracking") != "internal_joint_reference_v1"
                        or protocol.get("reference_velocity") != "finite_input_horizon_v1"
                        or protocol.get("measured_feedback") is not False)):
                    robot.close()
                    raise RuntimeError(
                        "NUC Server has not loaded the reference tracking fix (v15). "
                        "With record stopped and the workspace clear, restart "
                        "bash ~/szl_ws/start_nero_servo.sh on the NUC. "
                        "Copying the file alone does not update a running Server."
                    )
                logger.info("[NERO] controller=%s revision=%s clutch_gate=%s",
                            protocol.get("controller", "legacy"), protocol.get("controller_revision"),
                            protocol.get("clutch_gate"))
                config_offset = vector6(self.config.expected_server_tcp_offset_rpy)
                if not np.allclose(vector6(protocol.get("tcp_offset_rpy")), config_offset, atol=1e-9, rtol=0):
                    robot.close()
                    raise RuntimeError(f"Nero server TCP changed; expected {config_offset.tolist()}; recalibrate before recording")
            # print(robot)
            # Get end-effector poses for both arms
            left_ee_pose = robot.left_robot_get_ee_pose()
            right_ee_pose = robot.right_robot_get_ee_pose()
            left_joint_pos = robot.left_robot_get_joint_positions()
            right_joint_pos = robot.right_robot_get_joint_positions()
            # print(left_ee_pose)
            # print(right_ee_pose)
            # print(left_joint_pos)
            # print(right_joint_pos)

            if left_ee_pose is not None and len(left_ee_pose) == 6:
                logger.info(f"[LEFT ARM] End-effector pose: {[round(j, 4) for j in left_ee_pose]}")
            if right_ee_pose is not None and len(right_ee_pose) == 6:
                logger.info(f"[RIGHT ARM] End-effector pose: {[round(j, 4) for j in right_ee_pose]}")
            if left_joint_pos is not None and len(left_joint_pos) == self._num_joints_per_arm:
                logger.info(f"[LEFT ARM] Joint positions: {[round(j, 4) for j in left_joint_pos]}")
            if right_joint_pos is not None and len(right_joint_pos) == self._num_joints_per_arm:
                logger.info(f"[RIGHT ARM] Joint positions: {[round(j, 4) for j in right_joint_pos]}")

            logger.info("===== [ROBOT] Nero dual-arm connected successfully =====\n")
            return robot
            
        except Exception as e:
            logger.error("===== [ERROR] Failed to connect to Nero dual-arm =====")
            logger.error(f"Exception: {e}\n")
            raise
    
    def initialize_grippers(self) -> None:
        """Initialize both grippers."""
        try:
            logger.info("\n===== [GRIPPER] Initializing grippers =====")
            # self._robot.left_gripper_initialize()
            self._robot.left_gripper_goto(
                width=self.config.gripper_max_open,
                force=self._gripper_force
            )
            logger.info("[LEFT GRIPPER] Initialized successfully")
            # self._robot.right_gripper_initialize()
            self._robot.right_gripper_goto(
                width=self.config.gripper_max_open,
                force=self._gripper_force
                )
            self._left_gripper_target_width = float(self.config.gripper_max_open)
            self._right_gripper_target_width = float(self.config.gripper_max_open)
            self._left_gripper_width = float(self.config.gripper_max_open)
            self._right_gripper_width = float(self.config.gripper_max_open)
            logger.info("[RIGHT GRIPPER] Initialized successfully")
            logger.info("===== [GRIPPER] Grippers initialized successfully =====\n")
        except Exception as e:
            logger.error("===== [ERROR] Failed to initialize grippers =====")
            logger.error(f"Exception: {e}\n")
            raise


    def reset(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self.name} is not connected.")
        
        logger.info("[ROBOT] Resetting dual-arm system...")
        self._servo_gate_enabled = {"left": False, "right": False}
        self._robot.robot_go_home()
        
        if self.config.use_gripper:
            self._robot.left_gripper_goto(
                width=self.config.gripper_min_width,
                force=self._gripper_force,
            )
            self._robot.right_gripper_goto(
                width=self.config.gripper_min_width,
                force=self._gripper_force,
            )
            self._wait_reset_grippers(opening=False)
            self._robot.left_gripper_goto(
                width=self.config.gripper_max_open,
                force=self._gripper_force
            )
            self._robot.right_gripper_goto(
                width=self.config.gripper_max_open,
                force=self._gripper_force
            )
            widths = self._wait_reset_grippers(opening=True)
            self._left_gripper_target_width = float(self.config.gripper_max_open)
            self._right_gripper_target_width = float(self.config.gripper_max_open)
            self._left_gripper_width = widths["left"]
            self._right_gripper_width = widths["right"]
        
        logger.info("===== [ROBOT] Dual-arm system reset successfully =====\n")

    def _wait_reset_grippers(self, *, opening: bool, timeout: float = 5.0) -> dict[str, float]:
        """Wait for a closed grip, or a settled open grip at its physical stroke limit."""
        started = time.monotonic()
        previous: dict[str, float] = {}
        stable_width: dict[str, float] = {}
        stable_since: dict[str, float] = {}
        while time.monotonic() - started < timeout:
            now = time.monotonic()
            widths = {}
            for side in ("left", "right"):
                state = getattr(self._robot, f"{side}_gripper_get_state")()
                if "width" not in state or not np.isfinite(state["width"]):
                    raise RuntimeError(f"{side} gripper has no valid width feedback during reset")
                width = float(state["width"])
                widths[side] = width
                if side not in stable_width or abs(width - stable_width[side]) > 0.0005:
                    stable_since[side] = now
                    stable_width[side] = width
                previous[side] = width
            if not opening and all(
                # Physical closure and the encoder zero can differ slightly.
                widths[side] <= self.config.gripper_min_width + 0.003
                and now - stable_since[side] >= 0.15
                for side in ("left", "right")
            ):
                logger.info("[GRIPPER] Reset closed widths: %s", widths)
                return widths
            if opening and now - started >= 0.5 and all(
                widths[side] > self.config.gripper_min_width + 0.005
                and now - stable_since[side] >= 0.3
                for side in ("left", "right")
            ):
                logger.info("[GRIPPER] Reset open widths: %s", widths)
                return widths
            time.sleep(0.05)
        phase = "open" if opening else "close"
        raise RuntimeError(f"Gripper reset {phase} timed out; last widths: {previous}")
    
    @property
    def motor_features(self) -> dict[str, type]:
        """Canonical task-space state: EE poses and physical gripper widths."""
        return {
            name: feature
            for name, feature in x_embodiment_observation_features(
                {}, use_gripper=self.config.use_gripper
            ).items()
        }
    
    @property
    def action_features(self) -> dict[str, type]:
        """Canonical action: EE delta and commanded target gripper width in metres."""
        return x_embodiment_action_features(use_gripper=self.config.use_gripper)

    def _clip_gripper_width(self, width: float) -> float:
        return clip_gripper_width(
            width,
            self.config.gripper_min_width,
            self.config.gripper_max_open,
        )

    def _gripper_width_from_action(self, action: dict[str, Any], arm_side: str) -> float | None:
        width_key = f"{arm_side}_gripper_width"
        if width_key in action and action[width_key] is not None:
            return self._clip_gripper_width(float(action[width_key]))

        # Legacy normalized commands remain accepted as input only. They are
        # converted before reaching the hardware, while the public schema and
        # recorded datasets stay in metres.
        for key in (f"{arm_side}_gripper_cmd", f"{arm_side}_gripper_cmd_bin"):
            if key in action and action[key] is not None:
                return width_from_normalized_command(
                    float(action[key]),
                    self.config.gripper_min_width,
                    self.config.gripper_max_open,
                    reverse=self.config.gripper_reverse,
                )
        return None

    def handle_gripper(self, arm_side: str, width: float) -> float:
        if not self.config.use_gripper:
            return float(width)

        width = self._clip_gripper_width(width)
        width_attr = f"_{arm_side}_gripper_width"
        last_width = getattr(self, f"_{arm_side}_gripper_target_width", None)

        # Skip redundant command writes to reduce RPC blocking and gripper bus load.
        # Always deliver an exact endpoint after a nearby analog target. A
        # 0.5 mm deadband must not swallow the final fully-closed command.
        endpoint = width in (self.config.gripper_min_width, self.config.gripper_max_open)
        if (last_width is not None and abs(width - last_width) < self.config.gripper_command_epsilon
                and not (endpoint and width != last_width)):
            return float(last_width)
        
        try:
            if arm_side == "left":
                accepted = self._robot.left_gripper_goto(
                    width=width,
                    force=self._gripper_force
                )
            else:
                accepted = self._robot.right_gripper_goto(
                    width=width,
                    force=self._gripper_force
                )
            if accepted is False:
                raise RuntimeError(f"Nero {arm_side} gripper rejected width target")
            setattr(self, width_attr, width)
            setattr(self, f"_{arm_side}_gripper_target_width", width)
        except Exception as e:
            logger.warning(f"[{arm_side.upper()} GRIPPER] zerorpc error: {e}")
            raise
        return width
    
    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        sent_action = dict(action)

        # Check for reset request
        if action.get("reset_requested", False):
            logger.info("[ROBOT] Reset requested for dual-arm system...")
            self._robot.robot_go_home()
            if self.config.use_gripper:
                self._robot.left_gripper_goto(
                    width=self.config.gripper_max_open,
                    force=self._gripper_force
                )
                self._robot.right_gripper_goto(
                    width=self.config.gripper_max_open,
                    force=self._gripper_force
                )
            self.reset()
            return sent_action

        sent_action.update(self.send_action_cartesian(action))
        
        # Public actions are physical target widths. Return the clipped values
        # so replay and recorded labels exactly match the executable command.
        for side in ("left", "right"):
            width = self._gripper_width_from_action(action, side)
            if width is not None:
                sent_action[f"{side}_gripper_width"] = self.handle_gripper(side, width)

        # t_send_end = time.perf_counter()
        # logger.info(f"[TIMING] send_action total: {(t_send_end-t_send_start)*1000:.2f}ms")

        return sent_action

    def send_action_cartesian(self, action: dict[str, Any]) -> dict[str, float]:
        """Return only increments accepted by the RPC, in the public frame."""
        deltas = {
            side: np.array([action.get(f"{side}_delta_ee_pose.{axis}", 0.0) for axis in AXES], dtype=float)
            for side in ("left", "right")
        }
        if any(not np.all(np.isfinite(delta)) for delta in deltas.values()):
            raise ValueError("Nero Cartesian actions must be finite")
        effective = {f"{side}_delta_ee_pose.{axis}": 0.0 for side in deltas for axis in AXES}
        if self._supports_servo_gate and not self.config.debug:
            for side in ("left", "right"):
                # Teleop carries authoritative Grip flags through the default
                # processors. Policy actions omit them and use their own stream.
                enabled = bool(action.get(f"{side}_grip_pressed", True))
                if enabled != self._servo_gate_enabled[side]:
                    self._robot.set_cartesian_servo_enabled(f"{side}_robot", enabled)
                    self._servo_gate_enabled[side] = enabled
        if self.config.debug or not self._should_send_action():
            return effective
        for side, public_delta in deltas.items():
            if self._supports_servo_gate and not self._servo_gate_enabled[side]:
                continue
            transform = self._pose_transforms.get(side)
            base_delta = transform.delta_to_base(public_delta) if transform is not None else public_delta
            # Metres and radians must not share a 1e-3 deadband: it discards
            # slow hand motion (e.g. 0.3 mm/frame) rather than smoothing it.
            if not self._supports_servo_gate and np.max(np.abs(base_delta)) < 1e-10:
                continue
            if self.config.cartesian_protocol == "v2":
                receipt = self._robot.servo_p_OL_v2(
                    f"{side}_robot", base_delta, getattr(self.config, f"{side}_tcp_in_native"),
                )
                sent_base_delta = validate_receipt(receipt)
                if receipt.get("robot_arm") != f"{side}_robot":
                    raise RuntimeError("Nero returned an effective target for the wrong arm")
                self._last_command_receipts[side] = receipt
                accepted = receipt["accepted"]
            else:
                # Explicit legacy diagnostics still use the audited RPY wire
                # format, but cannot report server-side effective targets.
                wire = rotvec_pose_to_rpy(base_delta)
                accepted = self._robot.servo_p_OL(f"{side}_robot", wire, delta=True)
                sent_base_delta = base_delta
            if accepted is False:
                self._handle_cartesian_rejection(side)
                # The server did not send this target. Keep its recorded delta
                # at zero, discard it, and still process the other arm.
                continue
            self._cartesian_rejections[side] = 0
            sent_delta = transform.delta_to_world(sent_base_delta) if transform is not None else sent_base_delta
            effective.update({f"{side}_delta_ee_pose.{axis}": float(sent_delta[i]) for i, axis in enumerate(AXES)})
        return effective

    def _handle_cartesian_rejection(self, side: str) -> None:
        """A rejected IK/workspace frame may be skipped only on a healthy arm."""
        # Never suppress RPC failures or infer health from a False response.
        status = getattr(self._robot, f"{side}_robot_get_arm_status")()
        enabled = status.get("joint_enabled") if isinstance(status, dict) else None
        healthy = (
            isinstance(status, dict)
            and status.get("arm_status") == 0
            and status.get("all_joints_enabled") is True
            and isinstance(enabled, (list, tuple))
            and len(enabled) == 7
            and all(enabled)
        )
        if not healthy:
            raise RuntimeError(f"Nero rejected {side} Cartesian action; arm not confirmed healthy: {status}")
        self._cartesian_rejections[side] += 1
        count = self._cartesian_rejections[side]
        if count == 1 or count % 100 == 0:
            receipt = self._last_command_receipts.get(side, {})
            reason = receipt.get("rejection_reason", "legacy_unknown")
            logger.warning(
                "[NERO] Skipped %s Cartesian frame: server rejected target "
                "(reason=%s); arm is normal and enabled. "
                "Rejected delta discarded; consecutive rejected frames=%d.",
                side, reason, count,
            )


    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        
        # t_total_start = time.perf_counter()
        
        try:
            # t_query_start = time.perf_counter()
            if self.config.cartesian_protocol == "v2":
                poses = {}
                for side in ("left", "right"):
                    reply = self._robot.get_ee_pose_v2(side)
                    if not isinstance(reply, dict) or reply.get("protocol") != PROTOCOL:
                        raise RuntimeError("Nero pose reply has an incompatible protocol")
                    poses[side] = reply["pose"]
                left_ee_pose, right_ee_pose = poses["left"], poses["right"]
            else:
                left_ee_pose = self._robot.left_robot_get_ee_pose()
            # t_query_end = time.perf_counter()
            # logger.info(f"[TIMING] left robot query: {(t_query_end-t_query_start)*1000:.2f}ms")
            
            # t_query_start = time.perf_counter()
            if self.config.cartesian_protocol != "v2":
                right_ee_pose = self._robot.right_robot_get_ee_pose()
            # t_query_end = time.perf_counter()
            # logger.info(f"[TIMING] right robot query: {(t_query_end-t_query_start)*1000:.2f}ms")
            
        except Exception as e:
            logger.warning(f"[ROBOT] zerorpc error in get_observation: {e}")
            raise
        
        obs_dict = {}
        
        # The live pyAgxArm SDK returns fixed XYZ RPY, without axis reversal.
        for side, raw_pose in (("left", left_ee_pose), ("right", right_ee_pose)):
            pose = (np.asarray(raw_pose, dtype=float) if self.config.cartesian_protocol == "v2"
                    else rpy_pose_to_rotvec(raw_pose))
            pose = tool_pose(pose, getattr(self.config, f"{side}_tcp_in_native"))
            transform = self._pose_transforms.get(side)
            if transform is not None:
                pose = transform.apply_pose6(pose)
            for i, axis in enumerate(AXES):
                obs_dict[f"{side}_ee_pose.{axis}"] = float(pose[i])
        
        # Feedback is total aperture in metres. Never replace an invalid sample
        # with the last command or hide a unit mismatch by saturating it.
        if self.config.use_gripper:
            for side in ("left", "right"):
                try:
                    state = getattr(self._robot, f"{side}_gripper_get_state")()
                    if not isinstance(state, dict) or "width" not in state or not np.isfinite(state["width"]):
                        raise RuntimeError(f"{side} gripper has no valid measured aperture")
                    width = state["width"]
                    width = feedback_gripper_width(
                        width, self.config.gripper_min_width, self.config.gripper_max_open,
                        tolerance_m=self.config.gripper_feedback_width_tolerance_m,
                    )
                    setattr(self, f"_{side}_gripper_width", width)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[%s GRIPPER] state read failed: %s", side.upper(), exc)
                    raise RuntimeError(f"{side} gripper feedback unavailable") from exc
                obs_dict[f"{side}_gripper_width"] = float(width)

        obs_dict.update(self._snapshot_camera_frames())
        
        self._prev_observation = obs_dict
        # t_total_end = time.perf_counter()
        # logger.info(f"[TIMING] get_observation total: {(t_total_end-t_total_start)*1000:.2f}ms")
        return obs_dict
    
    def check_camera_health(self) -> None:
        if self.cameras:
            self._camera_frames.check(self.cameras)

    def _connect_cameras(self) -> None:
        if self._camera_threads or self._connected_cameras:
            raise RuntimeError("Stop the existing Nero camera connection before reconnecting")
        self._camera_stop_event = threading.Event()
        self._camera_frames = CameraFrameBuffer(self.config.camera_frame_timeout_sec)
        stop_event, frames = self._camera_stop_event, self._camera_frames
        try:
            for name, camera in self.cameras.items():
                self._connected_cameras[name] = camera
                camera.connect()
                logger.info("[CAM] %s connected successfully.", name)
            for name, camera in self._connected_cameras.items():
                thread = threading.Thread(
                    target=self._camera_read_loop,
                    args=(name, camera, stop_event, frames),
                    name=f"nero_cam_{name}",
                    daemon=True,
                )
                self._camera_threads[name] = thread
                thread.start()
        except Exception:
            self._stop_cameras()
            raise

    def _camera_read_loop(
        self, name: str, camera: Any,
        stop_event: threading.Event, frames: CameraFrameBuffer,
    ) -> None:
        # Bind the session when the thread is created. A delayed SDK read from
        # an old connection must never publish/fail a newly connected buffer.
        while not stop_event.is_set():
            try:
                frame = camera.read()
                if stop_event.is_set():
                    break
                frames.publish(name, frame)
                frames.check([name])
            except Exception as exc:  # noqa: BLE001
                if not stop_event.is_set():
                    frames.fail(name, exc)
                    logger.error("[CAM] %s read failed; recording must stop: %s", name, exc)
                break
            stop_event.wait(timeout=0.001)

    def _snapshot_camera_frames(self) -> dict[str, Any]:
        if self._camera_threads:
            return self._camera_frames.take(self.cameras)
        # Preserve support for injected cameras without opening a connection.
        # A failed reader remains in _camera_threads, so it cannot hide its
        # latched fault by switching to this synchronous path.
        return self._camera_frames.capture(self.cameras)

    def _stop_cameras(self) -> None:
        self._camera_stop_event.set()
        self._camera_frames.close()
        # Disconnect first to release any SDK read waiting for the next frame.
        connected = self._connected_cameras
        self._connected_cameras = {}
        for name, camera in connected.items():
            try:
                camera.disconnect()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[CAM] %s disconnect failed: %s", name, exc)
        for name, thread in self._camera_threads.items():
            if thread.ident is not None:
                thread.join(timeout=1.0)
            if thread.is_alive():
                logger.warning("[CAM] %s thread did not stop cleanly", name)
        self._camera_threads.clear()

    def disconnect(self) -> None:
        self._camera_stop_event.set()
        self._camera_frames.close()
        if self._supports_servo_gate and self._robot is not None:
            for side in ("left", "right"):
                try:
                    self._robot.set_cartesian_servo_enabled(f"{side}_robot", False)
                except Exception as exc:
                    logger.warning("[NERO] Failed to release %s servo gate: %s", side, exc)
            self._servo_gate_enabled = {"left": False, "right": False}
        
        self._stop_cameras()
        try:
            if self._robot is not None:
                self._robot.close()
        finally:
            self._robot = None
            self.is_connected = False
        logger.info(f"[INFO] ===== {self.name} disconnected =====")
    
    def calibrate(self) -> None:
        pass
    
    def is_calibrated(self) -> bool:
        return self.is_connected
    
    def configure(self) -> None:
        pass
    
    @property
    def is_connected(self) -> bool:
        return self._is_connected
    
    @is_connected.setter
    def is_connected(self, value: bool) -> None:
        self._is_connected = value
    
    @property
    def cameras_features(self) -> dict[str, tuple]:
        return {
            cam: (self.cameras[cam].height, self.cameras[cam].width, 3) 
            for cam in self.cameras
        }
    
    @property
    def observation_features(self) -> dict[str, Any]:
        return x_embodiment_observation_features(
            self.cameras,
            use_gripper=self.config.use_gripper,
        )
