"""A common command and feedback boundary for Flexiv arms and Wuji Hand 2."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Generator
from functools import partial
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from robots.dual_arm_schema import AXES, SIDES
from robots.dual_flexiv_rizon4s.flexiv_dual_arm import (
    FlexivDualArm,
    _apply_delta_to_pose7,
    _clip_norm,
    _pose7_to_pose6,
)
from .config_flexiv_wuji import (
    HOME_LIFT_HEIGHT_M,
    HOME_LIFT_SPEED_M_S,
    TELEOP_MAX_JOINT_ACCELERATION_RAD_S2,
    TELEOP_MAX_JOINT_STEP_RAD,
    TELEOP_MAX_JOINT_VELOCITY_RAD_S,
    TELEOP_MAX_TARGET_LEAD_RAD,
    FlexivWujiDualArmConfig,
)
from .constrained_ik import (
    ConstrainedIK,
    FlexivRDKKinematics,
    JointLimitError,
    validate_rdk_joint_feedback,
    validate_rdk_joint_limits,
)
from .wuji_hand import WUJI_JOINT_NAMES, WujiHand2Adapter

logger = logging.getLogger(__name__)
_EE_DELTA_KEYS = {side: tuple(f"{side}_delta_ee_pose.{axis}" for axis in AXES) for side in SIDES}
_HOME_LIFT_CHECK_STEPS = 10
_HOME_LIFT_ACCEL_M_S2 = 0.30


def _joint_keys(side: str) -> tuple[str, ...]:
    return tuple(f"{side}_hand_{name}" for name in WUJI_JOINT_NAMES)


def _finite_vector(values, size: int, label: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{label} must contain exactly {size} finite numbers")
    return result


def _compose_world_deltas(newer: np.ndarray, older: np.ndarray) -> np.ndarray:
    # TCP translations and spatial rotations are both expressed in station world axes.
    rotation = Rotation.from_rotvec(newer[3:]) * Rotation.from_rotvec(older[3:])
    return np.concatenate((newer[:3] + older[:3], rotation.as_rotvec()))


def _synchronized_home_limits(
    distances: np.ndarray, velocity_caps: np.ndarray, acceleration_cap: float, tolerance: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Give moving joints the same normalized velocity and acceleration."""
    velocity = velocity_caps.copy()
    acceleration = np.full_like(distances, acceleration_cap)
    # Joints already inside the arrival tolerance retain positive command caps.
    moving = distances > tolerance
    if np.any(moving):
        fraction = distances[moving] / np.max(distances)
        path_velocity = np.min(velocity_caps[moving] / fraction)
        velocity[moving] = np.minimum(velocity_caps[moving], fraction * path_velocity)
        acceleration[moving] = fraction * acceleration_cap

    # Use the triangular profile for short moves that never reach the speed cap.
    peak = np.minimum(velocity, np.sqrt(distances * acceleration))
    travel = np.divide(distances, peak, out=np.zeros_like(distances), where=peak > 0) + peak / acceleration
    return velocity, acceleration, float(np.max(travel))


class FlexivWujiDualArm(FlexivDualArm):
    """Dispatch world-frame EE deltas and absolute Hand 2 angles for every source."""

    config_class = FlexivWujiDualArmConfig
    name = "flexiv_wuji_dual_arm"

    def __init__(self, config: FlexivWujiDualArmConfig) -> None:
        super().__init__(config)
        self._command_lock = threading.RLock()
        self._arms_only = False
        self._ik: dict[str, ConstrainedIK] = {}
        self._ik_reference_joints: dict[str, np.ndarray] = {}
        self._active_joint_targets: dict[str, np.ndarray] = {}
        self._joint_velocity_limits: dict[str, np.ndarray] = {}
        self._unaccepted_teleop_deltas: dict[str, tuple[int, np.ndarray]] = {}
        self._hands = {
            side: WujiHand2Adapter(
                side,
                getattr(config, f"{side}_hand_address"),
                serial=getattr(config, f"{side}_hand_serial") or None,
                dry_run=config.debug,
                command_fps=config.hand_command_fps,
                publish_fps=config.hand_publish_fps,
                control_mode=config.hand_control_mode,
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

    def _check_connection_request(self) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self.name} is already connected.")
        if self.config.debug and self.cameras:
            raise ValueError("The Flexiv+Wuji offline dry run requires an empty camera configuration.")
        if not self.config.debug and not all(
            getattr(self.config, f"{side}_tool_name").strip() for side in SIDES
        ):
            raise ValueError("Configure the verified Flexiv Elements tool name for both arms before live use.")

    def _connect_arms(self) -> None:
        if not self.config.debug:
            super().connect()
            return
        for side in SIDES:
            q = np.asarray(self._home_joints_for_side(side) or [0.0] * 7, dtype=float)
            reference = self._configured_ik_reference(side)
            self._active_joint_targets[side] = q
            self._ik_reference_joints[side] = q.copy() if reference is None else np.asarray(reference, dtype=float)
        self.is_connected = True

    def _configured_ik_reference(self, side: str) -> list[float] | None:
        reference = getattr(self.config, f"{side}_ik_reference_joints")
        if reference is None and self.config.arm_control_version >= 4:
            return self._home_joints_for_side(side) or None
        return reference

    def _connect_hands(self) -> None:
        for hand in self._hands.values():
            hand.connect()
        for hand in self._hands.values():
            hand.check_control_ready()

    def connect(self) -> None:
        with self._command_lock:
            self._check_connection_request()
            try:
                # Verify hand connections before selecting any arm/hand motion mode.
                self._connect_hands()
                self._connect_arms()
                for hand in self._hands.values():
                    hand.arm()
            except BaseException:
                self._disconnect_after_failure()
                raise

    def connect_arms_only(self) -> None:
        """Prepare the Flexiv arms for an explicit Home request without arming the hands."""
        with self._command_lock:
            self._check_connection_request()
            self._arms_only = True
            try:
                self._connect_arms()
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
        active = tool.name()
        if active != expected:
            if not tool.exist(expected):
                raise RuntimeError(f"{side} Flexiv has no tool named {expected!r} in Elements.")
            if self.config.switch_tool_on_connect:
                tool.Switch(expected)
                active = tool.name()
            if active != expected:
                raise RuntimeError(f"{side} Flexiv active tool is {active!r}. Select {expected!r} in Elements.")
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

    def _finish_prepare_robot(self, side: str, robot: Any) -> None:
        config = self.config
        if config.zero_ft_sensor_on_connect:
            self._zero_ft_sensor(side, robot)

        info = robot.info()
        lower_q = _finite_vector(info.q_min, 7, f"{side} Flexiv q_min")
        upper_q = _finite_vector(info.q_max, 7, f"{side} Flexiv q_max")
        if np.any(lower_q >= upper_q):
            raise ValueError(f"{side} Flexiv RDK joint limits must have q_min < q_max for every joint")
        reference = self._configured_ik_reference(side)
        if reference is not None:
            reference = validate_rdk_joint_limits(
                reference, lower_q, upper_q, label=f"{side} Flexiv configured IK reference",
            )

        # An invalid startup sample can be transient. Wait for valid encoder feedback
        # before switching mode. The IK seed is projected into the RDK command bounds.
        deadline = time.monotonic() + 0.2
        first_limit_violation = None
        while True:
            state = robot.states()
            try:
                measured_q = validate_rdk_joint_feedback(
                    state.q, lower_q, upper_q, label=f"{side} Flexiv startup feedback",
                )
                break
            except JointLimitError as error:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not robot.operational() or robot.fault() or robot.recovery():
                    raise
                if first_limit_violation is None:
                    first_limit_violation = str(error)
                time.sleep(min(0.02, remaining))
        if first_limit_violation is not None:
            logger.warning("%s. A subsequent read was within the feedback tolerance.", first_limit_violation)
        q = np.clip(measured_q, lower_q, upper_q)
        if not np.array_equal(q, measured_q):
            if not robot.operational() or robot.fault() or robot.recovery():
                raise RuntimeError(f"{side} Flexiv arm lost readiness at the joint limit")
            logger.warning(
                "[FLEXIV] %s startup feedback exceeded an RDK command limit by %.3g rad. "
                "Projected the IK seed into the command limits.",
                side, np.max(np.abs(q - measured_q)),
            )
        if reference is None:
            reference = q

        tool = self._flexivrdk.Tool(robot)
        kinematics = FlexivRDKKinematics(
            self._flexivrdk.Model(robot), tcp_in_flange=tool.params().tcp_location,
        )
        kinematics.validate_against_rdk(state.q, state.flange_pose, state.tcp_pose)
        legacy_limits = config.arm_control_version < 3
        joint_step = config.ik_max_joint_step_rad if legacy_limits else None
        if config.arm_control_version >= 5:
            joint_step = TELEOP_MAX_JOINT_STEP_RAD
        ik = ConstrainedIK(
            kinematics, reference, lower_q, upper_q,
            joint_window_rad=config.ik_joint_window_rad if legacy_limits else None,
            max_joint_step_rad=joint_step,
            previous_weight=config.ik_previous_weight,
            reference_weight=config.ik_reference_weight,
            position_tolerance_m=config.ik_position_tolerance_m,
            orientation_tolerance_rad=config.ik_orientation_tolerance_rad,
            home_nullspace_max_step_rad=(
                config.ik_home_nullspace_max_step_rad if config.arm_control_version >= 4 else None
            ),
        )
        q = ik.validate_seed(q, label=f"{side} Flexiv startup feedback")

        maximum_velocity = _finite_vector(info.dq_max, 7, f"{side} Flexiv joint maximum velocity")
        if np.any(maximum_velocity <= 0.0):
            raise RuntimeError(f"Invalid joint speed limits for {side} Flexiv")
        self._enable_joint_impedance(side, robot, info.K_q_nom)
        self._ik[side] = ik
        self._ik_reference_joints[side] = reference.copy()
        self._active_joint_targets[side] = q.copy()
        self._joint_velocity_limits[side] = maximum_velocity
        logger.info(
            "[FLEXIV] %s joint impedance enabled with %.2f nominal stiffness and damping %.2f",
            side, config.joint_impedance_stiffness_scale, config.joint_impedance_damping_ratio,
        )

    def _enable_joint_impedance(self, side: str, robot: Any, nominal_stiffness) -> None:
        nominal = _finite_vector(nominal_stiffness, 7, f"{side} Flexiv nominal joint stiffness")
        if np.any(nominal <= 0.0):
            raise RuntimeError(f"Invalid nominal joint stiffness for {side} Flexiv")
        robot.SwitchMode(self._flexivrdk.Mode.NRT_JOINT_IMPEDANCE)
        robot.SetJointImpedance(
            (self.config.joint_impedance_stiffness_scale * nominal).tolist(),
            [self.config.joint_impedance_damping_ratio] * 7,
        )

    def _arm_state(self, side: str, *, mode_name: str = "NRT_JOINT_IMPEDANCE") -> Any:
        robot = getattr(self, f"_{side}_robot")
        lock = getattr(self, f"_{side}_robot_lock")
        with lock:
            if (not robot.connected() or not robot.operational()
                    or robot.mode() != getattr(self._flexivrdk.Mode, mode_name)):
                raise RuntimeError(f"{side} Flexiv arm is not ready in {mode_name}")
            return robot.states()

    def _refresh_cached_poses(self) -> None:
        # Rebase the integration frame to measured joint feedback.
        self._unaccepted_teleop_deltas.clear()
        if not self.config.debug:
            for side in SIDES:
                label = f"{side} Flexiv feedback"
                ik = self._ik[side]
                q = ik.validate_seed(ik.project_joint_feedback(self._arm_state(side).q, label=label), label=label)
                self._active_joint_targets[side] = q.copy()
                setattr(self, f"_cached_{side}_pose7", ik.pose(q))
        self._reset_servo_targets_from_cached()

    def check_hand_motion_health(self) -> None:
        with self._command_lock:
            for hand in self._hands.values():
                hand.get_positions()

    def wait_for_hand_targets(self) -> None:
        """Publish the final finger targets before a successfully completed replay ends."""
        with self._command_lock:
            for hand in self._hands.values():
                hand.wait_for_target()

    def get_arm_joint_positions(self) -> dict[str, list[float]]:
        with self._command_lock:
            self._require_connected()
            if self.config.debug:
                return {side: self._active_joint_targets[side].tolist() for side in SIDES}
            return {
                side: _finite_vector(self._arm_state(side).q, 7, f"{side} Flexiv q").tolist()
                for side in SIDES
            }

    def get_ik_reference_joints(self) -> dict[str, list[float]]:
        with self._command_lock:
            self._require_connected()
            return {side: self._ik_reference_joints[side].tolist() for side in SIDES}

    def _connect_cameras(self) -> None:
        if self._arms_only:
            return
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
                for hand in self._hands.values():
                    hand.cancel_pending_actions()
                super().disconnect()
            finally:
                self._arms_only = False
                self._ik.clear()
                self._ik_reference_joints.clear()
                self._active_joint_targets.clear()
                self._joint_velocity_limits.clear()
                self._unaccepted_teleop_deltas.clear()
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

    def _disconnect_after_home_failure(self) -> None:
        if self._camera_threads:
            # Stop motion before disconnect waits for camera threads.
            for side in SIDES:
                try:
                    self._stop_arms_for_sides((side,), when="after Home failure")
                except Exception:
                    logger.exception("Could not stop %s Flexiv arm after Home failure", side)
            for side, hand in self._hands.items():
                try:
                    hand.disarm()
                except Exception:
                    logger.exception("Could not disable %s Wuji hand after Home failure", side)
        self._disconnect_after_failure()

    def rebase_action_origin(self) -> dict[str, list[float]]:
        """Rebase target integration to feedback without replacing the initial joint reference."""
        with self._command_lock:
            self._require_connected()
            try:
                self._refresh_cached_poses()
                if not self.config.debug:
                    for side in SIDES:
                        if not self._send_joint_impedance_target(side, self._active_joint_targets[side]):
                            raise RuntimeError(f"{side} Flexiv moved away from its measured hold target during rebase")
                if not self._arms_only:
                    for hand in self._hands.values():
                        hand.hold()
                self._prev_observation = None
                return {side: self._active_joint_targets[side].tolist() for side in SIDES}
            except BaseException:
                self._disconnect_after_failure()
                raise

    def reset(self) -> None:
        """Return the arms and hands to Home at the recording reset boundary."""
        with self._command_lock:
            if not self.config.reset_go_home:
                self.rebase_action_origin()
                return
            self.go_home()

    def _hand_home_moves(self) -> list[Generator[float, None, None]]:
        moves = [
            hand.home_steps(
                getattr(self.config, f"{side}_hand_home_joints"),
                speed_rad_s=self.config.hand_home_speed_rad_s,
                timeout_s=self.config.hand_home_timeout_sec,
                tolerance_rad=self.config.hand_home_tolerance_rad,
            )
            for side, hand in self._hands.items()
        ]
        for hand in self._hands.values():
            hand.arm()
            hand.hold()
        return moves

    @staticmethod
    def _run_home_moves(moves: list[Generator[float, None, None]]) -> None:
        """Advance all due limbs before waiting for the next feedback or command tick."""
        pending = dict.fromkeys(moves, time.monotonic())
        try:
            while pending:
                for move, wake_at in tuple(pending.items()):
                    if time.monotonic() < wake_at:
                        continue
                    next_tick = next(move, None)
                    if next_tick is None:
                        del pending[move]
                    else:
                        pending[move] = next_tick
                if pending:
                    time.sleep(max(0.0, min(pending.values()) - time.monotonic()))
        finally:
            for move in pending:
                move.close()

    def _verify_hands_home(self) -> None:
        for side, hand in self._hands.items():
            target = getattr(self.config, f"{side}_hand_home_joints")
            measured = _finite_vector(hand.get_positions(), len(WUJI_JOINT_NAMES), f"{side} Wuji Home feedback")
            if np.max(np.abs(measured - target)) > self.config.hand_home_tolerance_rad:
                raise RuntimeError(f"{side} Wuji hand did not stay at Home")
            logger.info("[WUJI] %s hand reached Home", side)

    def go_hands_home(self) -> None:
        """Return both Wuji hands to their configured Home concurrently."""
        with self._command_lock:
            if self.is_connected:
                raise DeviceAlreadyConnectedError("End the current control session before homing the hands.")
            try:
                self._connect_hands()
                self._run_home_moves(self._hand_home_moves())
                self._verify_hands_home()
            finally:
                for hand in self._hands.values():
                    hand.disconnect()

    def _plan_home_lift(
        self, side: str, measured_q: np.ndarray, measured_tcp: np.ndarray,
    ) -> tuple[Any, np.ndarray]:
        label = f"{side} Flexiv pre-Home lift"
        if np.linalg.norm(measured_tcp[3:]) < 1e-8:
            raise ValueError(f"{label} start TCP has an invalid quaternion")
        ik = self._ik[side]
        q = ik.project_joint_feedback(measured_q, label=label)
        ik = ik.with_reference(q, use_teleop_limits=False)
        model_tcp = ik.pose(q)
        lift = self._public_delta_to_base(side, np.array([0., 0., HOME_LIFT_HEIGHT_M, 0., 0., 0.]))[:3]
        # Check that the whole lift is reachable before sending either arm a MoveL.
        for step in range(1, _HOME_LIFT_CHECK_STEPS + 1):
            fraction = step / _HOME_LIFT_CHECK_STEPS
            target = model_tcp.copy()
            target[:3] += lift * fraction
            q = ik.solve(target, q, try_linear_step=True)
            if q is None:
                height_cm = HOME_LIFT_HEIGHT_M * fraction * 100
                raise RuntimeError(f"{label} is unreachable at {height_cm:g} cm")

        # TRAJ START uses the initial TCP axes. A zero relative rotation preserves orientation.
        start_rotation = Rotation.from_quat(measured_tcp[[4, 5, 6, 3]])
        move_target = self._flexivrdk.Coord(
            start_rotation.inv().apply(lift).tolist(),
            [0.0] * 3,
            ["TRAJ", "START"],
            np.rad2deg(q).tolist(),
        )
        target_tcp = measured_tcp.copy()
        target_tcp[:3] += lift
        return move_target, target_tcp

    def _at_home_lift_tcp(self, side: str, state: Any, target: np.ndarray) -> bool:
        tcp = _finite_vector(state.tcp_pose, 7, f"{side} Flexiv lift TCP feedback")
        position_error = np.linalg.norm(tcp[:3] - target[:3])
        orientation_error = (
            Rotation.from_quat(tcp[[4, 5, 6, 3]]) * Rotation.from_quat(target[[4, 5, 6, 3]]).inv()
        ).magnitude()
        return bool(
            position_error <= 2 * self.config.ik_position_tolerance_m
            and orientation_error <= 2 * self.config.ik_orientation_tolerance_rad
        )

    def _lift_arms_before_home(self) -> None:
        mode_name = "NRT_PRIMITIVE_EXECUTION"
        mode = self._flexivrdk.Mode.NRT_PRIMITIVE_EXECUTION
        arms = {side: getattr(self, f"_{side}_robot") for side in SIDES}
        locks = {side: getattr(self, f"_{side}_robot_lock") for side in SIDES}
        for side, arm in arms.items():
            with locks[side]:
                arm.SwitchMode(mode)

        lifts = {}
        for side in SIDES:
            state = self._arm_state(side, mode_name=mode_name)
            tcp = _finite_vector(state.tcp_pose, 7, f"{side} Flexiv lift start TCP")
            lifts[side] = self._plan_home_lift(side, state.q, tcp)

        logger.info("[FLEXIV] Lifting both TCPs %.0f cm before Home", HOME_LIFT_HEIGHT_M * 100)

        def start_lift(side: str) -> None:
            with locks[side]:
                arms[side].ExecutePrimitive("MoveL", {
                    "target": lifts[side][0],
                    "vel": HOME_LIFT_SPEED_M_S,
                    "acc": _HOME_LIFT_ACCEL_M_S2,
                    "zoneRadius": "ZFine",
                }, False)

        self._run_parallel_robot_calls(tuple((side, partial(start_lift, side)) for side in SIDES))
        travel_sec = HOME_LIFT_HEIGHT_M / HOME_LIFT_SPEED_M_S + HOME_LIFT_SPEED_M_S / _HOME_LIFT_ACCEL_M_S2
        deadline = time.monotonic() + travel_sec + self.config.home_joint_timeout_sec
        while True:
            pending = []
            for side, arm in arms.items():
                state = self._arm_state(side, mode_name=mode_name)
                self._ik[side].validate_joint_feedback(state.q, label=f"{side} Flexiv lift feedback")
                dq = _finite_vector(state.dq, 7, f"{side} Flexiv lift dq")
                with locks[side]:
                    reached = arm.primitive_states().get("reachedTarget")
                if not (
                    reached and np.max(np.abs(dq)) <= 0.02
                    and self._at_home_lift_tcp(side, state, lifts[side][1])
                ):
                    pending.append(side)
            if not pending:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{', '.join(pending)} Flexiv arm did not reach its pre-Home lift target")
            time.sleep(min(0.05, remaining))

        for side, arm in arms.items():
            with locks[side]:
                self._enable_joint_impedance(side, arm, arm.info().K_q_nom)

    def go_home(self) -> None:
        """Lift both arm TCPs before returning the connected arms and hands to Home."""
        with self._command_lock:
            self._require_connected()
            config = self.config
            targets = {
                side: _finite_vector(self._home_joints_for_side(side), 7, f"{side}_home_joints")
                for side in SIDES
            }
            use_measured_reference = {
                side: self._configured_ik_reference(side) is None for side in SIDES
            }
            if config.debug:
                try:
                    self._active_joint_targets.update(targets)
                    for side, target in targets.items():
                        if use_measured_reference[side]:
                            self._ik_reference_joints[side] = target.copy()
                        setattr(self, f"_cached_{side}_pose7", np.array([0., 0., 0., 1., 0., 0., 0.]))
                    if not self._arms_only:
                        self._run_home_moves(self._hand_home_moves())
                        self._verify_hands_home()
                    self.rebase_action_origin()
                except BaseException:
                    if self.is_connected:
                        self._disconnect_after_home_failure()
                    raise
                return

            def feedback(side: str) -> tuple[np.ndarray, np.ndarray]:
                state = self._arm_state(side)
                q = self._ik[side].validate_joint_feedback(state.q, label=f"{side} Flexiv Home feedback")
                dq = _finite_vector(state.dq, 7, f"{side} Flexiv dq")
                return q, dq

            def at_joints(q: np.ndarray, dq: np.ndarray, target: np.ndarray) -> bool:
                return bool(
                    np.max(np.abs(q - target)) <= config.home_joint_tolerance
                    and np.max(np.abs(dq)) <= 0.02
                )

            def wait_for_arms(deadline: float) -> Generator[float, None, None]:
                while True:
                    pending = [side for side, target in targets.items() if not at_joints(*feedback(side), target)]
                    if not pending:
                        return
                    now = time.monotonic()
                    if now >= deadline:
                        raise TimeoutError(f"{', '.join(pending)} Flexiv arm(s) did not reach Home")
                    yield min(deadline, now + 0.05)

            try:
                for side, target in targets.items():
                    label = f"{side} Flexiv configured Home target"
                    self._ik[side].validate_joint_limits(target, label=label)
                    if not use_measured_reference[side]:
                        self._ik[side].validate_seed(target, label=label)

                hand_moves = [] if self._arms_only else self._hand_home_moves()
                # Use stable, measured start poses after the last teleop commands.
                deadline = time.monotonic() + config.home_joint_timeout_sec
                while any(np.max(np.abs(feedback(side)[1])) > 0.02 for side in SIDES):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Flexiv arms did not settle before Home")
                    time.sleep(0.05)

                self._lift_arms_before_home()
                distances = np.stack([np.abs(targets[side] - feedback(side)[0]) for side in SIDES])
                velocity_caps = np.minimum(
                    config.home_joint_max_vel, np.stack([self._joint_velocity_limits[side] for side in SIDES]),
                )
                velocity, acceleration, travel_sec = _synchronized_home_limits(
                    distances, velocity_caps, config.home_joint_max_acc, config.home_joint_tolerance,
                )
                logger.info("[FLEXIV] Returning both arms to Home with a shared %.2f s profile", travel_sec)
                self._run_parallel_robot_calls(tuple(
                    (side, partial(self._send_joint_impedance_target, side, targets[side],
                                   home=True, home_limits=(vel, acc)))
                    for side, vel, acc in zip(SIDES, velocity, acceleration, strict=True)
                ))
                deadline = time.monotonic() + travel_sec + config.home_joint_timeout_sec
                self._run_home_moves([wait_for_arms(deadline)] + hand_moves)
                if not self._arms_only:
                    self._verify_hands_home()

                settled = {}
                solvers = {}
                poses = {}
                for side in SIDES:
                    q, dq = feedback(side)
                    if not at_joints(q, dq, targets[side]):
                        raise RuntimeError(f"{side} Flexiv arm did not stay at Home")
                    ik = self._ik[side]
                    label = f"{side} Flexiv settled Home feedback"
                    q = ik.project_joint_feedback(q, label=label)
                    if use_measured_reference[side]:
                        ik = ik.with_reference(q)
                    settled[side] = ik.validate_seed(q, label=label)
                    solvers[side] = ik
                    poses[side] = ik.pose(settled[side])

                self._ik.update(solvers)
                self._active_joint_targets.update(settled)
                for side, ik in solvers.items():
                    self._ik_reference_joints[side] = ik.reference_q.copy()
                    setattr(self, f"_cached_{side}_pose7", poses[side])
                self._reset_servo_targets_from_cached()
                self._prev_observation = None
            except BaseException:
                if self.is_connected:
                    self._disconnect_after_home_failure()
                raise

    def _require_connected(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self.name} is not connected.")

    def _send_cartesian_pose_targets(
        self, target_left: np.ndarray, target_right: np.ndarray, *,
        target_velocities: tuple[list[float], list[float]] | None = None,
    ) -> None:
        if not self.config.debug:
            raise RuntimeError("Flexiv+Wuji hardware only accepts constrained joint impedance targets")

    def _send_joint_impedance_target(
        self, side: str, q: np.ndarray, *, home: bool = False,
        home_limits: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> bool:
        """Send an admissible joint target, or leave the last target active."""
        robot = getattr(self, f"_{side}_robot")
        lock = getattr(self, f"_{side}_robot_lock")
        config = self.config
        ik = self._ik[side]
        max_velocity = self._joint_velocity_limits[side]
        if home:
            q = ik.validate_joint_limits(q, label=f"{side} Flexiv Home target")
            max_velocity = np.minimum(max_velocity, config.home_joint_max_vel)
            max_acceleration = [config.home_joint_max_acc] * 7
            if home_limits is not None:
                max_velocity, planned_acceleration = home_limits
                max_acceleration = planned_acceleration.tolist()
        else:
            q = ik.validate_seed(q, label=f"{side} Flexiv joint target")
            previous = self._active_joint_targets[side]
            if np.any(np.abs(q - previous) > TELEOP_MAX_JOINT_STEP_RAD + 1e-9):
                logger.debug("[FLEXIV] %s joint target exceeds the per-command step", side)
                return False
            max_velocity = np.minimum(max_velocity, TELEOP_MAX_JOINT_VELOCITY_RAD_S)
            if config.arm_control_version < 3 and config.joint_max_velocity_rad_s is not None:
                max_velocity = np.minimum(max_velocity, config.joint_max_velocity_rad_s)
            max_acceleration = [min(config.joint_max_acceleration_rad_s2, TELEOP_MAX_JOINT_ACCELERATION_RAD_S2)] * 7
        with lock:
            if (not robot.connected() or not robot.operational()
                    or robot.mode() != self._flexivrdk.Mode.NRT_JOINT_IMPEDANCE):
                raise RuntimeError(f"{side} Flexiv arm stopped accepting joint impedance targets")
            if not home:
                feedback = ik.validate_joint_feedback(robot.states().q, label=f"{side} Flexiv command feedback")
                if np.any(np.abs(q - feedback) > TELEOP_MAX_TARGET_LEAD_RAD):
                    logger.debug("[FLEXIV] %s joint target is too far ahead of encoder feedback", side)
                    return False
            robot.SendJointPosition(
                q.tolist(), [0.0] * 7,
                max_velocity.tolist(),
                max_acceleration,
            )
        return True

    def _send_impedance_deltas(self, action: dict[str, Any]) -> None:
        # Record the accepted solver input. Replaying the FK-achieved increment
        # would apply the joint regularization again to a different target.
        updates = {}
        track_cartesian_target = self.config.arm_control_version >= 2
        legacy_limits = self.config.arm_control_version < 3
        bounded_ik = self.config.arm_control_version >= 5
        for side in SIDES:
            self._arm_state(side)
            keys = _EE_DELTA_KEYS[side]
            delta = self._public_delta_to_base(side, np.array([action[key] for key in keys], dtype=float))
            if legacy_limits or bounded_ik:
                delta[:3] = _clip_norm(delta[:3], self.config.max_cartesian_delta)
                delta[3:] = _clip_norm(delta[3:], self.config.max_rotation_delta)
            current_pose = getattr(self, f"_cached_{side}_pose7")
            previous_q = self._active_joint_targets[side]
            next_q = None
            if np.any(delta):
                target_pose = _apply_delta_to_pose7(current_pose, delta)
                next_q = self._ik[side].solve(target_pose, previous_q, try_linear_step=track_cartesian_target)
                # Solve a shorter TCP motion inside the same joint bounds.
                for _ in range(2 if bounded_ik else int(legacy_limits)):
                    if next_q is not None:
                        break
                    delta *= 0.5
                    target_pose = _apply_delta_to_pose7(current_pose, delta)
                    next_q = self._ik[side].solve(target_pose, previous_q, try_linear_step=track_cartesian_target)
            if next_q is None or np.array_equal(next_q, previous_q):
                delta.fill(0.0)
            else:
                # Integrate accepted TCP inputs. Starting each tick from the
                # approximate FK result accumulated IK residual along the path.
                updates[side] = next_q, target_pose if track_cartesian_target else self._ik[side].pose(next_q)
            world_delta = self._observation_transforms[side].delta_to_world(delta)
            action.update(zip(keys, map(float, world_delta), strict=True))

        for side, (next_q, next_pose) in updates.items():
            if not self._send_joint_impedance_target(side, next_q):
                action.update(dict.fromkeys(_EE_DELTA_KEYS[side], 0.0))
                continue
            self._active_joint_targets[side] = next_q
            setattr(self, f"_cached_{side}_pose7", next_pose)

    def send_teleop_action(
        self, action: dict[str, Any], reference_ids: dict[str, int | None],
    ) -> dict[str, Any]:
        """Keep the TCP paired with the tracked controller across rejected IK targets."""
        with self._command_lock:
            pending = self._unaccepted_teleop_deltas
            requested = dict(action)
            next_pending = {}
            for side, keys in _EE_DELTA_KEYS.items():
                epoch = reference_ids[side]
                delta = _finite_vector([action[k] for k in keys], len(keys), f"{side} Quest delta")
                if epoch is None:
                    requested.update(dict.fromkeys(keys, 0.0))
                    continue
                if side in pending and pending[side][0] == epoch:
                    if not np.any(delta):
                        # A stationary controller should hold, including at an unreachable pose.
                        next_pending[side] = pending[side]
                        continue
                    delta = _compose_world_deltas(delta, pending[side][1])
                    requested.update(zip(keys, map(float, delta), strict=True))

            sent = self.send_action(requested)
            for side, keys in _EE_DELTA_KEYS.items():
                epoch = reference_ids[side]
                if epoch is None or side in next_pending:
                    continue
                wanted = np.array([requested[k] for k in keys])
                accepted = np.array([sent[k] for k in keys])
                if not np.allclose(wanted, accepted, rtol=0., atol=1e-12):
                    # Keep only the difference between the absolute hand-controller goal
                    # and the accepted TCP. A return to the starting pose cancels it.
                    next_pending[side] = (epoch, _compose_world_deltas(wanted, -accepted))
            self._unaccepted_teleop_deltas = next_pending
            return sent

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        with self._command_lock:
            self._unaccepted_teleop_deltas.clear()
            self._require_connected()
            if self._arms_only:
                raise RuntimeError("Connect both hands before sending a teleoperation action")
            # Materialize and validate all 52 values before either subsystem receives a command.
            keys = tuple(self.action_features)
            try:
                values = _finite_vector([action[key] for key in keys], len(keys), "Flexiv+Wuji action")
            except KeyError as exc:
                raise ValueError(f"Missing Flexiv+Wuji action channel {exc.args[0]}") from exc
            sent = dict(zip(keys, map(float, values)))
            try:
                prepared = {
                    side: self._hands[side].prepare_action([sent[key] for key in _joint_keys(side)])
                    for side in SIDES
                }
                if self.config.debug:
                    self._send_cartesian_delta(sent)
                else:
                    self._send_impedance_deltas(sent)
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
            if self._arms_only:
                raise RuntimeError("Connect both hands before reading a teleoperation observation")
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
