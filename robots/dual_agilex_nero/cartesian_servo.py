"""Nero differential Cartesian servo; importing this module never opens CAN.

Uses the bounded differential-IK formulation described by Pink, implemented
with the existing Pinocchio model and SciPy BVLS (no additional dependency).
The accepted v2 receipt describes the bounded Cartesian *target*, not measured
motion. A subsequent asynchronous failure is exposed by both commands and reads.

Automatic tracking-bias compensation is disabled by default. Fresh SDK feedback
cannot identify physical execution delay; explicit opt-in is for offline studies
or subsequently validated hardware conditions. Holding-offset continuity remains
independent of this experimental observer.

Stationary input cancels posture restoration and motion feedback. The same
bounded least-squares velocity solve is used for motion and neutral input; idle
then decelerates to a frozen joint command. No stationary SLSQP/equality solve
is used in the default teleoperation path. Fast clutch re-engagement waits
for this bounded stop and re-anchors, rather than raising a recording-ending RPC
error. See docs/nero_cartesian_servo.md for upstream design references and evidence.

Default motion uses the internal joint reference and a finite input interval.
Delayed measured feedback is used for readiness/tracking guards, not a second
Cartesian correction loop. Legacy measured correction is an explicit experiment.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import logging
import math
import threading
import time

import numpy as np
from scipy.optimize import lsq_linear, minimize
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.transform import Rotation

try:  # standalone NUC deployment
    from physical_protocol import (
        PROTOCOL, integrate_pose, pose_delta, rpy_pose_to_rotvec,
        serialized_cartesian, tool_pose, vector6,
    )
except ImportError:
    from .physical_protocol import (
        PROTOCOL, integrate_pose, pose_delta, rpy_pose_to_rotvec,
        serialized_cartesian, tool_pose, vector6,
    )

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ServoConfig:
    rate_hz: float = 100.0
    joint_velocity: float = 0.8  # rad/s
    joint_acceleration: float = 2.0  # rad/s²
    linear_velocity: float = 0.20  # m/s
    angular_velocity: float = 0.8  # rad/s
    gain: float = 24.0
    feedback_gain: float = 18.0
    damping: float = 0.015
    velocity_regularization: float = 0.02
    posture_regularization: float = 0.002
    nullspace_weight: float = 1.0
    nullspace_gain: float = 6.0
    nullspace_speed: float = 0.08
    nullspace_task_ratio: float = 0.1
    joint_margin: float = 0.003
    max_target_translation: float = 0.015
    max_target_rotation: float = 0.10
    command_timeout: float = 0.15
    feedback_timeout: float = 0.15
    tracking_error: float = 0.08  # maximum |q_command - q_measured|
    deadline_timeout: float = 0.05
    bias_maximum: float = 0.01
    bias_rate: float = 0.01
    bias_time_constant: float = 0.25
    bias_settle_time: float = 0.15
    stationary_joint_velocity: float = 0.01
    start_translation: float = 0.0001
    start_rotation: float = 0.001
    idle_timeout: float = 0.12
    idle_translation: float = 0.0001
    idle_rotation: float = 0.001
    # Finite task-only settling while an enabled Grip sends fresh heartbeats.
    # No gain/velocity/acceleration/tracking/feedback guards are relaxed.
    automatic_bias_compensation: bool = False
    # Delayed encoder error must not become a second high-gain Cartesian loop
    # around the JS joint-position controller. Retained only for experiments.
    measured_feedback: bool = False
    # Teleoperation stops at the last joint command. Finite Cartesian settling
    # remains available only for explicitly selected offline experiments.
    idle_settling: bool = False
    settle_timeout: float = 1.2
    settle_observation_time: float = 0.40
    settle_translation: float = 0.0005
    settle_rotation: float = 0.005
    settle_stable_time: float = 0.08
    settle_stationary_joint_velocity: float = 0.001
    settle_max_joint_correction: float = 0.01
    settle_joint_velocity: float = 0.02
    settle_max_translation: float = 0.015
    settle_max_rotation: float = 0.10

    def __post_init__(self):
        boolean_parameters = ("automatic_bias_compensation", "measured_feedback", "idle_settling")
        for name in boolean_parameters:
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be an explicit boolean")
        parameters = (value for name, value in vars(self).items()
                      if name not in boolean_parameters)
        if any(not math.isfinite(value) or value <= 0 for value in parameters):
            raise ValueError("Servo parameters must be finite and positive")
        if not 20 <= self.rate_hz <= 200:
            raise ValueError("Nero servo rate must be 20..200 Hz")
        if self.feedback_gain >= self.gain:
            raise ValueError("Reference restoring gain must dominate measured feedback gain")


def cap_norm(value, maximum):
    value = np.asarray(value, dtype=float)
    return value * min(1.0, maximum / max(float(np.linalg.norm(value)), 1e-15))


class PinocchioBackend:
    """Own model/data per arm, independent of the legacy RPC solver's cache."""

    def __init__(self, adapter):
        old = adapter.kinematics
        self.kinematics = type(old)(
            urdf_path=old.urdf_path, end_effector_frame=old.end_effector_frame,
            active_joint_names=old.active_joint_names,
            joint_limits=old.get_joint_limits(),
        )
        k = self.kinematics
        ids = k._active_q_idx
        # Keep the complete SDK/config range separately. The direct IK uses
        # it as the command range; rounded URDF ranges are model metadata.
        # Preserve historical differential-mode intersection semantics.
        self.command_limits = k.get_joint_limits().copy()
        self.urdf_limits = np.column_stack((k.model.lowerPositionLimit[ids],
                                           k.model.upperPositionLimit[ids]))
        self.limits = np.column_stack((
            np.maximum(k.get_joint_limits()[:, 0], k.model.lowerPositionLimit[ids]),
            np.minimum(k.get_joint_limits()[:, 1], k.model.upperPositionLimit[ids]),
        ))
        self.native_offset = np.asarray(adapter._T_ee_tcp, dtype=float).copy()

    def _pose_from_link(self, link, tcp):
        native = link @ self.native_offset
        native_pose = np.r_[native[:3, 3], Rotation.from_matrix(native[:3, :3]).as_rotvec()]
        return tool_pose(native_pose, tcp)

    def pose(self, q, tcp):
        return self._pose_from_link(self.kinematics.forward_kinematics(q), tcp)

    def pose_jacobian(self, q, tcp):
        k = self.kinematics
        link = k.forward_kinematics(q)
        public = self._pose_from_link(link, tcp)
        jacobian = k.jacobian(q)
        # LWA Jacobian at link7 -> actual tracked jaw point, including native offset.
        lever = public[:3] - link[:3, 3]
        jacobian[:3] += np.cross(jacobian[3:].T, lever).T
        return public, jacobian


class DifferentialServo:
    """One bounded least-squares velocity solve per tick; no full-pose IK retry."""

    def __init__(self, backend, config=None):
        self.backend = backend
        self.config = config or ServoConfig()
        limits = np.asarray(backend.limits, dtype=float)
        if limits.shape != (7, 2) or not np.all(np.isfinite(limits)):
            raise ValueError("Expected seven finite joint limits")
        self.lower = limits[:, 0] + self.config.joint_margin
        self.upper = limits[:, 1] - self.config.joint_margin
        if np.any(self.lower >= self.upper):
            raise ValueError("Invalid joint limits")
        self.q = self.velocity = self.target = self.posture = None
        self.tcp = None
        self.ticks = 0
        self.last_solve_ms = 0.0
        self.bias = np.zeros(7)
        self.holding_offset = np.zeros(7)
        self.quiet_time = 0.0
        self.feedback_quiet_time = np.zeros(7)
        self.previous_feedback = None
        self.feedforward = np.zeros(6)
        self.feedforward_remaining = 0.0
        self.feedforward_period = 0.02
        self.reference_horizon = 0.0
        self.task_velocity = np.zeros(6)
        self.reference_pose_before = None
        self.feedback_streaming = False
        self.settle_reference = None
        self.settle_bias_target = None
        self.settle_velocity_nullspace = 0.0
        self.motion_started = False
        self.motion_intent = False
        self.nullspace_error = self.nullspace_velocity = 0.0
        self.minimum_singular_value = 0.0
        self.bounded_solve = False

    def pose(self, q):
        if hasattr(self.backend, "pose"):
            return self.backend.pose(q, self.tcp)
        return self.backend.pose_jacobian(q, self.tcp)[0]


    def reset(self, q, tcp):
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError("Invalid joint feedback")
        if np.any(q < self.lower) or np.any(q > self.upper):
            raise RuntimeError("Measured joints outside conservative model limits; check URDF/controller agreement")
        tool_pose(np.zeros(6), tcp)
        self.tcp = np.asarray(tcp, dtype=float).copy()
        self.q = q.copy()
        self.velocity = np.zeros(7)
        self.posture = q.copy()
        self.target = self.pose(q)
        self.bias = np.zeros(7)
        self.holding_offset = np.zeros(7)
        self.quiet_time = 0.0
        self.feedback_quiet_time = np.zeros(7)
        self.previous_feedback = q.copy()
        self.feedback_streaming = False
        self.settle_reference = None
        self.settle_bias_target = None
        self.settle_velocity_nullspace = 0.0
        self.motion_started = False
        self.motion_intent = False
        self.nullspace_error = self.nullspace_velocity = 0.0
        self.task_velocity = np.zeros(6)
        self.reference_pose_before = self.target.copy()
        self.cancel_feedforward()

    def cancel_feedforward(self):
        self.feedforward = np.zeros(6)
        self.feedforward_remaining = 0.0
        self.reference_horizon = 0.0

    def accept_delta(self, delta, limit_z=None, *, input_dt=None):
        before = self.target.copy()
        delta = vector6(delta)
        # Heartbeats must not reproject the target or refresh the motion timer
        # through floating point error. In particular, they are not evidence
        # of operator intent for the measured-feedback term.
        if np.max(np.abs(delta)) <= 1e-12:
            self.cancel_feedforward()
            self.motion_intent = False
            self.feedback_streaming = False
            return before, before.copy()
        requested = integrate_pose(before, delta)
        current = self.pose(self.q-self.bias-self.holding_offset)
        lag = pose_delta(current, requested)
        bounded = np.r_[
            cap_norm(lag[:3], self.config.max_target_translation),
            cap_norm(lag[3:], self.config.max_target_rotation),
        ]
        after = integrate_pose(current, bounded)
        if limit_z is not None:
            native = tool_pose(after, self.tcp, inverse=True)
            if native[2] < limit_z:
                return None
        self.target = after
        accepted = pose_delta(before, after)
        if np.max(np.abs(accepted)) > 1e-10:
            self.motion_started = True
            self.motion_intent = True
            self.quiet_time = 0.0
            # A lone position target carries no velocity/timing evidence.
            # Apply the fast measured term only to a timed motion stream.
            self.feedback_streaming = input_dt is not None and .005 <= input_dt <= .08
        self.cancel_feedforward()
        if input_dt is not None and .005 <= input_dt <= .08:
            c = self.config
            self.feedforward = np.r_[cap_norm(accepted[:3] / input_dt, c.linear_velocity),
                                    cap_norm(accepted[3:] / input_dt, c.angular_velocity)]
            self.feedforward_period = min(input_dt, .04) if self.config.measured_feedback else input_dt
            self.feedforward_remaining = self.feedforward_period
        return before, after.copy()

    def step(self, dt, *, braking=False, measured_q=None, settling=False, reference_remaining=None):
        started = time.perf_counter()
        c = self.config
        if not 0 < dt <= c.deadline_timeout:
            raise RuntimeError("Servo timestep outside deadline")
        # Fast IK follows a continuous model reference, not delayed measured
        # pose error integrated indefinitely. Estimate only bounded, slowly
        # varying stationary tracking bias; never interpret motion lag as bias.
        feedback = self.q if measured_q is None else np.asarray(measured_q, dtype=float)
        if feedback.shape != (7,) or not np.all(np.isfinite(feedback)):
            raise ValueError("Invalid joint feedback in servo step")
        self.quiet_time += dt
        # One noisy encoder must not starve bias correction on every other
        # joint. Keep the original instantaneous motion guard per joint;
        # averaging it in time would mistake delayed motion for static bias.
        stationary = (np.abs(feedback-self.previous_feedback)/dt < c.stationary_joint_velocity
                      if self.previous_feedback is not None else np.zeros(7, dtype=bool))
        self.feedback_quiet_time = np.where(stationary, self.feedback_quiet_time+dt, 0.)
        self.previous_feedback = feedback.copy()
        if (c.automatic_bias_compensation and measured_q is not None and not braking
                and self.quiet_time >= c.bias_settle_time
                and np.max(np.abs(self.velocity)) < c.stationary_joint_velocity):
            wanted_bias = np.clip(self.q-self.holding_offset-feedback, -c.bias_maximum, c.bias_maximum)
            if settling:
                if self.settle_bias_target is None:
                    raise RuntimeError("Missing frozen settling bias observation")
                wanted_bias=np.where(np.isfinite(self.settle_bias_target),self.settle_bias_target,self.bias)
            adjustment = (1-np.exp(-dt/c.bias_time_constant))*(wanted_bias-self.bias)
            self.bias += np.where(self.feedback_quiet_time >= c.bias_settle_time,
                                  np.clip(adjustment, -c.bias_rate*dt, c.bias_rate*dt), 0.)
        current, jacobian = self.backend.pose_jacobian(self.q-self.bias-self.holding_offset, self.tcp)
        self.reference_pose_before = current.copy()
        error = pose_delta(current, self.target)
        # The default controller corrects only its continuous command reference.
        # Encoder feedback still drives tracking/readiness guards in the worker.
        # Delayed Cartesian correction is retained for explicit experiments;
        # even reference gain > feedback gain did not prevent real stop/reversal
        # amplification when tiny input kept that correction active.
        feedback_gain = (c.feedback_gain * max(0., 1.-self.quiet_time/c.bias_settle_time)
                         if c.measured_feedback and self.feedback_streaming and self.motion_intent else 0.)
        measured_error = pose_delta(self.pose(feedback), self.target) if feedback_gain else np.zeros(6)
        remaining = self.feedforward_remaining
        if reference_remaining is not None:
            if not math.isfinite(reference_remaining) or reference_remaining < 0.:
                raise ValueError("Invalid input-reference clock")
            remaining = min(remaining, reference_remaining)
        ff = self.feedforward * min(1., remaining/dt) if remaining > 1e-10 else np.zeros(6)
        self.feedforward_remaining = max(0., remaining-dt)
        self.reference_horizon = max(dt, remaining) if remaining > 1e-10 else 0.0
        parts = []
        for axis, maximum in ((slice(0, 3), c.linear_velocity), (slice(3, 6), c.angular_velocity)):
            error_part = error[axis]
            if c.measured_feedback:
                # Explicit legacy experiment; never selected by the launcher.
                velocity = c.gain*error_part + feedback_gain*measured_error[axis] + ff[axis]
            elif remaining > 1e-10 and np.dot(error_part, ff[axis]) > 0.:
                # The position target already includes this sample's delta.
                # Consume its remaining interval once, instead of adding a full
                # delta/dt on top of the endpoint's proportional correction.
                # No extrapolated pose or future input is queued.
                velocity = error_part / self.reference_horizon
            else:
                velocity = c.gain*error_part
            parts.append(cap_norm(velocity, maximum))
        twist = np.concatenate(parts)
        self.task_velocity = twist.copy()
        a = c.joint_acceleration
        # Velocity damper leaves braking room and is viable under varying dt:
        # v <= k*d/(1+k*dt) implies v <= k*d_next, and k*vmax <= a
        # ensures the next acceleration interval always intersects these bounds.
        # A sqrt(2*a*d) envelope can instead become infeasible with timer jitter.
        lower_position, upper_position = self.lower, self.upper
        velocity_limit = c.joint_velocity
        if settling:
            if self.settle_reference is None:
                raise RuntimeError("Missing bounded settling reference")
            lower_position = np.maximum(self.lower, self.settle_reference-c.settle_max_joint_correction)
            upper_position = np.minimum(self.upper, self.settle_reference+c.settle_max_joint_correction)
            velocity_limit = min(c.joint_velocity, c.settle_joint_velocity)
        distance_lo = np.maximum(self.q - lower_position, 0)
        distance_hi = np.maximum(upper_position - self.q, 0)
        damper_gain = a / velocity_limit
        brake_lo = damper_gain * distance_lo / (1 + damper_gain * dt)
        brake_hi = damper_gain * distance_hi / (1 + damper_gain * dt)
        lower = np.maximum.reduce((
            np.full(7, -velocity_limit), -brake_lo,
            self.velocity - a * dt, (lower_position - self.q) / dt,
        ))
        upper = np.minimum.reduce((
            np.full(7, velocity_limit), brake_hi,
            self.velocity + a * dt, (upper_position - self.q) / dt,
        ))
        if np.any(lower > upper + 1e-9):
            raise RuntimeError("Infeasible velocity/acceleration bounds; servo halted")
        lower = np.minimum(lower, upper)
        weights = np.array([1., 1., 1., .25, .25, .25])
        weighted_jacobian = weights[:, None]*jacobian
        task_u, singular, vh = np.linalg.svd(weighted_jacobian, full_matrices=True)
        rank = int(np.sum(singular > max(1e-9,singular[0]*1e-6)))
        nullspace=vh[rank:]
        self.minimum_singular_value=float(singular[-1])
        displacement=nullspace@(self.q-self.posture)
        self.nullspace_error=float(np.linalg.norm(displacement))
        if braking:
            velocity = np.clip(np.zeros(7), lower, upper)
        else:
            # A tiny timed task must not wake an independent 0.08 rad/s elbow
            # restoration. Bound posture drive by the task's damped minimum
            # joint speed, using input velocity (not delayed tracking error).
            # Keep projected velocity damping and posture anchoring for long
            # paths: removing them entirely caused closed-path joint drift.
            intent_velocity = self.feedforward if c.measured_feedback else ff
            task_velocity = (vh[:len(singular)].T @ (
                singular/(singular**2+c.damping**2)
                * (task_u.T @ (weights*intent_velocity))))
            posture_speed = min(c.nullspace_speed,
                                c.nullspace_task_ratio*float(np.linalg.norm(task_velocity)))
            nominal_null_velocity=(cap_norm(-c.nullspace_gain*displacement,posture_speed)
                                   if self.motion_started and self.motion_intent and not settling
                                   else np.zeros(len(nullspace)))
            # Unit cost in orthonormal null coordinates damps redundant
            # velocity, including acceleration-limited finite-step endings.
            # The restoration gain and input-relative speed cap are unchanged;
            # this remains a soft cost, not a feasibility-breaking equality.
            nullspace_weight = c.nullspace_weight
            matrix = np.vstack((weighted_jacobian,
                                nullspace_weight*nullspace,
                                c.damping * np.eye(7),
                                c.velocity_regularization * np.eye(7),
                                c.posture_regularization * np.eye(7)))
            rhs = np.r_[weights * twist,nullspace_weight*nominal_null_velocity,np.zeros(7),
                        c.velocity_regularization * self.velocity,
                        np.zeros(7)]
            # Equal bounds represent fixed variables. Eliminate instead of nudging them.
            fixed = upper - lower < 1e-12
            velocity = lower.copy()
            free = ~fixed
            if np.any(free):
                matrix_free = matrix[:, free]
                rhs_free = rhs - matrix[:, fixed] @ velocity[fixed]
                self.bounded_solve=True
                if settling:
                    # Equality prevents pure redundant posture motion. The
                    # existing box bounds still contain all actuator limits.
                    _, singular, vh = np.linalg.svd(weights[:, None]*jacobian, full_matrices=True)
                    rank = int(np.sum(singular > max(1e-9, singular[0]*1e-6)))
                    nullspace = vh[rank:]
                    constraint = nullspace[:, free]
                    desired = -nullspace[:, fixed] @ velocity[fixed]
                    hessian = matrix_free.T @ matrix_free
                    linear = matrix_free.T @ rhs_free
                    result = minimize(lambda v: .5*float(v@hessian@v)-float(v@linear),
                        np.clip(np.zeros(np.count_nonzero(free)),lower[free],upper[free]),
                        jac=lambda v: hessian@v-linear,
                        bounds=list(zip(lower[free],upper[free])),
                        constraints=[dict(type="eq",fun=lambda v: constraint@v-desired,
                                          jac=lambda v: constraint)],
                        method="SLSQP",options=dict(ftol=1e-12,maxiter=60))
                    if (not result.success or not np.all(np.isfinite(result.x))
                            or np.max(np.abs(constraint@result.x-desired),initial=0.)>1e-8):
                        raise RuntimeError("Bounded task-only settling failed")
                    velocity[free] = result.x
                    self.settle_velocity_nullspace=float(np.linalg.norm(nullspace@velocity))
                else:
                    unconstrained=cho_solve(cho_factor(matrix_free.T@matrix_free),matrix_free.T@rhs_free)
                    if np.all(unconstrained>=lower[free]) and np.all(unconstrained<=upper[free]):
                        self.bounded_solve=False
                        velocity[free]=unconstrained
                    else:
                        result = lsq_linear(matrix_free, rhs_free,
                                            bounds=(lower[free], upper[free]), method="bvls",
                                            tol=1e-9, max_iter=30)
                        if not result.success or not np.all(np.isfinite(result.x)):
                            raise RuntimeError("Bounded differential IK failed")
                        velocity[free] = result.x
                    self.settle_velocity_nullspace=0.0
        self.nullspace_velocity=float(np.linalg.norm(nullspace@velocity))
        self.q = self.q + velocity * dt
        self.velocity = velocity
        self.ticks += 1
        self.last_solve_ms = (time.perf_counter() - started) * 1000
        return self.q.copy()


def feedback_age(message):
    stamp = float(message.timestamp)
    now = time.time() if stamp > 1e8 else time.monotonic()
    age = now - stamp
    if not math.isfinite(age) or age < -0.05:
        raise RuntimeError("Invalid SDK feedback clock")
    return age


class ArmServoWorker:
    """Native thread per arm: fixed cadence, no queue of obsolete joint targets."""

    def __init__(self, robot, backend, config=None):
        self.robot = robot
        self.core = DifferentialServo(backend, config)
        self.config = self.core.config
        self.lock = threading.RLock()
        self.active = False
        self.fault = None
        self.last_input = 0.0
        self.reference_deadline = None
        self.last_tick = 0.0
        self.sequence = 0
        self.max_cycle_ms = 0.0
        self.thread = None
        self.enabled = False
        self.initialized = False
        self.pending_delta = np.zeros(6)
        self.stopping = False
        self.reengage_pending = False
        self.last_feedback = None
        self.last_sent_q = None
        self.last_sent_tcp = None
        self.holding = False
        self.neutral_input = True
        self.last_motion_input = 0.0
        self.motion_delta = np.zeros(6)
        self.settle_started = None
        self.settle_stable_since = None
        self.settle_state = "inactive"
        self.settle_residual = None
        self.settle_feedback_quiet_time=np.zeros(7)
        self.trace=deque(maxlen=1000)
        self.last_delta=np.zeros(6)
        self.auto_mode_before = None

    def write_js(self, q):
        # Repeated 0x151 mode messages are unnecessary while this worker owns
        # the arm. Select the same JS mode once, then stream joint targets.
        # Restore SDK auto-selection before any other writer takes ownership.
        if self.auto_mode_before is None:
            get_auto = getattr(self.robot, "get_auto_set_motion_mode_enabled", None)
            set_auto = getattr(self.robot, "set_auto_set_motion_mode_enabled", None)
            set_mode = getattr(self.robot, "set_motion_mode", None)
            if callable(get_auto) and callable(set_auto) and callable(set_mode):
                before = get_auto()
                if type(before) is not bool:
                    raise RuntimeError("Invalid SDK auto-mode state")
                set_mode("js")
                self.auto_mode_before = before
                set_auto(False)
        self.robot.move_js(q.tolist())


    def restore_auto_mode(self):
        if self.auto_mode_before is not None:
            self.robot.set_auto_set_motion_mode_enabled(self.auto_mode_before)
            self.auto_mode_before = None


    def clear_settling(self):
        self.settle_started = None
        self.settle_stable_since = None
        self.settle_state = "moving"
        self.settle_residual = None
        self.settle_feedback_quiet_time=np.zeros(7)
        self.core.settle_reference = None
        self.core.settle_bias_target = None

    def read_feedback(self):
        angles = self.robot.get_joint_angles()
        status = self.robot.get_arm_status()
        if angles is None or status is None:
            raise RuntimeError("Missing Nero feedback")
        if max(feedback_age(angles), feedback_age(status)) > self.config.feedback_timeout:
            raise RuntimeError("Stale Nero joint/status feedback")
        enabled = list(self.robot.get_joints_enable_status_list())
        if int(status.msg.arm_status) != 0 or len(enabled) != 7 or not all(enabled):
            raise RuntimeError("Nero arm is not ready")
        if int(getattr(status.msg, "ctrl_mode", -1)) != 1:
            raise RuntimeError("Nero must be in CAN control mode (ctrl_mode=1); no servo target sent")
        q = np.asarray(angles.msg, dtype=float)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise RuntimeError("Invalid Nero joint feedback")
        self.last_feedback = q.copy()
        return q

    def set_enabled(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("Servo enable must be boolean")
        with self.lock:
            was_enabled=self.enabled
            if enabled:
                self.raise_if_faulted()
                self.read_feedback()  # never force a teaching/drag arm into motion
                if not self.enabled:
                    if self.active:
                        # A normal fast release/press is not a controller fault.
                        # Finish the acceleration-limited stop; discard deltas
                        # received meanwhile and anchor anew on the next sample.
                        self.enabled = True
                        self.reengage_pending = True
                        self.last_input = time.monotonic()
                        self.trace.append(dict(event="grip_pending", time=self.last_input))
                        return self.status()
                    self.initialized = False
                    self.pending_delta = np.zeros(6)
                    self.holding = False
                    self.neutral_input = True
                    self.motion_delta = np.zeros(6)
                    self.clear_settling()
                    self.last_input = time.monotonic()
                self.enabled = True
                if not self.reengage_pending:
                    self.stopping = False
            else:
                self.enabled = False
                self.reengage_pending = False
                self.stopping = self.active
                self.initialized = False
                self.pending_delta = np.zeros(6)
                self.holding = False
                self.neutral_input = True
                self.motion_delta = np.zeros(6)
                self.core.cancel_feedforward()
                self.reference_deadline = None
                self.clear_settling()
                self.settle_state = "released"
            if was_enabled!=self.enabled:
                self.trace.append(dict(event="grip",time=time.monotonic(),enabled=self.enabled))
            return self.status()

    def submit(self, delta, tcp, limit_z):
        with self.lock:
            self.raise_if_faulted()
            delta = vector6(delta)
            if np.max(np.abs(delta)) <= 1e-12:
                delta = np.zeros(6)
            now = time.monotonic()
            if self.enabled and self.last_input and now-self.last_input > self.config.command_timeout:
                self.set_enabled(False)
            if not self.enabled:
                return None
            if self.stopping:
                # A receipt for an unchanged target records zero action. This
                # does not queue intent, skip readiness guards, or send a target.
                self.read_feedback()
                self.last_input = now
                return self.core.target.copy(), self.core.target.copy()
            if not self.initialized:
                self.core.reset(self.read_feedback(), tcp)
                # A clutch re-anchors the *physical goal*, not the actuator
                # holding effort. Dropping an already-applied command offset
                # makes a compliant JS arm sag again on every re-engagement.
                # Reuse only our last setpoint, bounded around fresh feedback;
                # Home/other writers and faults explicitly invalidate it.
                if (self.last_sent_q is not None
                        and np.allclose(self.last_sent_tcp, tcp, atol=1e-12, rtol=0)):
                    actual = self.core.q.copy()
                    if np.max(np.abs(self.last_sent_q-actual)) > self.config.tracking_error:
                        raise RuntimeError("Held command no longer matches feedback; reset before re-engaging")
                    # This is a known, already-sent command, not an estimated
                    # bias. Clipping it to the observer's 10 mrad bound used
                    # to jump the command on the first tick after reclutch.
                    if (np.any(self.last_sent_q < self.core.lower)
                            or np.any(self.last_sent_q > self.core.upper)):
                        raise RuntimeError("Held command outside joint limits; reset before re-engaging")
                    self.core.q = self.last_sent_q.copy()
                    self.core.holding_offset = self.core.q-actual
                    self.core.posture=self.core.q.copy()
                # Validate that SDK feedback and the URDF refer to the same native frame.
                measured = self.robot.get_tcp_pose()
                if measured is None or feedback_age(measured) > self.config.feedback_timeout:
                    raise RuntimeError("Missing/stale native TCP feedback")
                model_pose = tool_pose(self.core.target, tcp, inverse=True)
                discrepancy = pose_delta(model_pose, rpy_pose_to_rotvec(measured.msg))
                if np.linalg.norm(discrepancy[:3]) > .02 or np.linalg.norm(discrepancy[3:]) > .15:
                    raise RuntimeError("SDK native TCP and URDF link frame disagree; servo not started")
                self.last_tick = now
                self.initialized = True
            elif not np.allclose(self.core.tcp, tcp, atol=1e-12, rtol=0):
                raise RuntimeError("Cannot change tracked TCP during active servo")
            input_dt = now-self.last_input if self.last_input else None
            self.last_input = now  # zero input is a heartbeat, not a motion target
            stationary = not np.any(vector6(delta))
            self.neutral_input = stationary
            if not self.active:
                accumulated = integrate_pose(self.pending_delta, delta)
                self.pending_delta = accumulated
                if (np.linalg.norm(accumulated[:3]) < self.config.start_translation
                        and np.linalg.norm(accumulated[3:]) < self.config.start_rotation):
                    return (self.core.target.copy(), self.core.target.copy())
                if self.holding:
                    measured = self.read_feedback()
                    if np.max(np.abs(measured-self.core.q)) > self.config.tracking_error:
                        raise RuntimeError("Joint tracking error exceeds servo guard")
                delta = accumulated.copy()
                self.pending_delta = np.zeros(6)
                self.last_tick = now
                # A preceding stationary heartbeat gives a valid input period
                # on the first intentional sample too. Invalid/new connection
                # intervals are rejected by accept_delta's existing 5..80 ms guard.
                if self.holding:
                    # This is a pause within the SAME Grip, not a new clutch.
                    # Preserve the accepted bounded goal: replacing it with FK
                    # here silently lost part of the accumulated EE deltas at
                    # every slow segment (observed on the circle transitions).
                    # q and velocity stay at the held command; acceleration and
                    # target-lag bounds still apply on intentional resumption.
                    # Explicit release/re-grip continues to re-anchor above.
                    self.core.posture = self.core.q.copy()
                was_holding = self.holding
                self.holding = False
                self.motion_delta = np.zeros(6)
                self.last_motion_input = now
            else:
                was_holding = False
            accepted = self.core.accept_delta(delta, limit_z, input_dt=input_dt)
            if accepted is None:
                if was_holding:
                    self.holding = True
                return None
            self.reference_deadline = (now+self.core.feedforward_period
                                       if self.core.feedforward_remaining > 1e-10 else None)
            self.active = True
            self.motion_delta = integrate_pose(self.motion_delta, vector6(delta))
            if (np.linalg.norm(self.motion_delta[:3]) >= self.config.idle_translation
                    or np.linalg.norm(self.motion_delta[3:]) >= self.config.idle_rotation):
                self.clear_settling()
                self.last_motion_input = now
                self.motion_delta = np.zeros(6)
            self.sequence += 1
            self.last_delta=vector6(delta).copy()
            if self.thread is None:
                self.thread = threading.Thread(target=self.run, name="nero-cartesian-servo", daemon=True)
                self.thread.start()
            return accepted

    def raise_if_faulted(self):
        if self.fault is not None:
            raise RuntimeError(f"Nero Cartesian servo fault: {self.fault}; reset/restart required")

    def pause(self):
        # Returning from this lock is a write barrier: no later servo write can
        # race a Home/MoveJ/stop. Do not disable joints or release brakes here.
        with self.lock:
            self.active = False
            self.enabled = False
            self.initialized = False
            self.stopping = False
            self.reengage_pending = False
            self.pending_delta = np.zeros(6)
            self.core.cancel_feedforward()
            self.reference_deadline = None
            self.fault = None
            self.last_sent_q = self.last_sent_tcp = None
            self.restore_auto_mode()
            self.holding = False
            self.neutral_input = True
            self.motion_delta = np.zeros(6)
            self.clear_settling()
            self.settle_state = "paused"
            self.trace.append(dict(event="writer_barrier",time=time.monotonic()))

    def tick(self, now=None):
        with self.lock:
            now = time.monotonic() if now is None else now
            if not self.active:
                if self.enabled and self.last_input and now-self.last_input > self.config.command_timeout:
                    self.set_enabled(False)
                return
            elapsed = now - self.last_tick
            if elapsed > self.config.deadline_timeout:
                raise RuntimeError(f"Servo scheduling deadline missed: {elapsed:.3f}s")
            measured = self.read_feedback()
            if np.max(np.abs(measured - self.core.q)) > self.config.tracking_error:
                raise RuntimeError("Joint tracking error exceeds servo guard")
            # Short late cycles never cause catch-up steps/bursts. dt is actual
            # elapsed time, capped at one nominal period, including acceleration.
            dt = min(elapsed, 1 / self.config.rate_hz)
            expired = now-self.last_input > self.config.command_timeout
            braking = self.stopping or not self.enabled or expired
            idle = not braking and now-self.last_motion_input >= self.config.idle_timeout
            if braking:
                if expired or not self.reengage_pending:
                    self.enabled = False
                    self.reengage_pending = False
                self.stopping = True
                self.initialized = False
                self.core.cancel_feedforward()
            # Brake first, then allow a finite, bounded task-only settling
            # window while fresh enabled heartbeats continue. A released Grip
            # or missing heartbeat always bypasses settling and brakes.
            settling = False
            idle_braking = False
            stop_for_idle = idle
            if idle and not braking and self.config.idle_settling:
                self.core.cancel_feedforward()
                residual = pose_delta(self.core.backend.pose_jacobian(measured,self.core.tcp)[0],self.core.target)
                self.settle_residual = residual.tolist()
                feedback_velocity=(np.abs(measured-self.core.previous_feedback)/dt
                                   if self.core.previous_feedback is not None else np.full(7,np.inf))
                if self.settle_started is None and np.max(np.abs(self.core.velocity)) >= 1e-8:
                    idle_braking=True
                    stop_for_idle=False
                if self.settle_started is None and np.max(np.abs(self.core.velocity)) < 1e-8:
                    self.settle_started = now
                    self.settle_feedback_quiet_time=np.zeros(7)
                    self.core.settle_reference = self.core.q.copy()
                    self.core.settle_bias_target = (np.full(7, np.nan)
                                                   if self.config.automatic_bias_compensation else None)
                    self.settle_state = "settling"
                if self.settle_started is not None:
                    elapsed_settling = now-self.settle_started
                    strictly_stationary=feedback_velocity<self.config.settle_stationary_joint_velocity
                    self.settle_feedback_quiet_time=np.where(strictly_stationary,
                        self.settle_feedback_quiet_time+dt,0.)
                    in_tolerance = (np.linalg.norm(residual[:3])<=self.config.settle_translation
                                    and np.linalg.norm(residual[3:])<=self.config.settle_rotation
                                    and np.max(np.abs(self.core.velocity))<self.config.settle_stationary_joint_velocity
                                    and np.max(feedback_velocity)<self.config.settle_stationary_joint_velocity)
                    if in_tolerance:
                        if self.settle_stable_since is None:
                            self.settle_stable_since=now
                    else:
                        self.settle_stable_since=None
                    too_large=(np.linalg.norm(residual[:3])>self.config.settle_max_translation
                               or np.linalg.norm(residual[3:])>self.config.settle_max_rotation)
                    done=(elapsed_settling>=self.config.settle_observation_time
                          and self.settle_stable_since is not None
                          and now-self.settle_stable_since>=self.config.settle_stable_time)
                    timed_out=elapsed_settling>=self.config.settle_timeout
                    if too_large or done or timed_out:
                        self.settle_state=("outside_settle_envelope" if too_large else
                                           "settled" if done else "settle_timeout")
                    elif elapsed_settling<self.config.settle_observation_time:
                        # Observe a bounded delayed plant before estimating a
                        # static offset; transient transport lag is not bias.
                        self.settle_state="settle_observing"
                        idle_braking=True
                        stop_for_idle=False
                    else:
                        if self.config.automatic_bias_compensation:
                            # Experimental observer: a stationary receive stream
                            # does not prove an unknown execution delay is over.
                            # Observe once; never chase corrective transport lag.
                            ready = self.settle_feedback_quiet_time >= self.config.bias_settle_time
                            ready &= strictly_stationary
                            ready &= np.abs(self.core.velocity) < self.config.settle_stationary_joint_velocity
                            ready &= ~np.isfinite(self.core.settle_bias_target)
                            observed = np.clip(self.core.q-self.core.holding_offset-measured,
                                               -self.config.bias_maximum, self.config.bias_maximum)
                            self.core.settle_bias_target = np.where(
                                ready, observed, self.core.settle_bias_target)
                        self.settle_state="settling"
                        settling=True
                        stop_for_idle=False
            elif braking:
                self.settle_state="released_or_watchdog"
            elif idle:
                self.core.cancel_feedforward()
                self.settle_state="joint_hold_braking"
            # A late tick still integrates at most one nominal step, but its
            # input interval expires on monotonic wall time. Do not stretch an
            # 80 ms goal into 160 ms when the worker is scheduled every 20 ms.
            remaining = (max(0., self.reference_deadline-(now-dt))
                         if self.reference_deadline is not None else 0.)
            q = self.core.step(dt, braking=braking or stop_for_idle or idle_braking,
                               measured_q=measured,settling=settling,reference_remaining=remaining)
            if time.monotonic() - now > self.config.deadline_timeout:
                raise RuntimeError("Servo solve deadline missed; target not sent")
            self.write_js(q)
            self.last_sent_q = q.copy()
            self.last_sent_tcp = self.core.tcp.copy()
            self.trace.append(dict(event="step",time=now,sequence=self.sequence,
                input_delta=self.last_delta.tolist(),input_age=now-self.last_input,
                target=self.core.target.tolist(),command=q.tolist(),measured=measured.tolist(),
                nullspace_error=self.core.nullspace_error,
                nullspace_velocity=self.core.nullspace_velocity,
                minimum_singular_value=self.core.minimum_singular_value,
                command_velocity=self.core.velocity.tolist(),
                task_velocity=self.core.task_velocity.tolist(),
                reference_horizon=self.core.reference_horizon,
                reference_deadline=self.reference_deadline,
                measured_feedback_correction=self.config.measured_feedback,
                dt=dt, solve_ms=self.core.last_solve_ms,
                reference_pose_before=self.core.reference_pose_before.tolist(),
                holding_offset=self.core.holding_offset.tolist(),
                tracking_bias=self.core.bias.tolist(),
                neutral_input=self.neutral_input,
                reengage_pending=self.reengage_pending,
                braking=braking,idle=idle,settling=settling,settle_state=self.settle_state))
            self.last_tick = now
            self.max_cycle_ms = max(self.max_cycle_ms, (time.monotonic() - now) * 1000)
            if (braking or stop_for_idle) and np.max(np.abs(self.core.velocity)) < 1e-8:
                self.active = False
                self.stopping = False
                self.reengage_pending = False
                self.holding = idle
                self.pending_delta = np.zeros(6)
                self.restore_auto_mode()

    def run(self):
        period = 1 / self.config.rate_hz
        deadline = time.monotonic() + period
        while True:
            time.sleep(max(0, deadline - time.monotonic()))
            try:
                self.tick()
            except Exception as exc:
                with self.lock:
                    self.fault = str(exc)
                    self.active = False
                    self.enabled = False
                    self.initialized = False
                    self.reengage_pending = False
                    self.last_sent_q = self.last_sent_tcp = None
                    self.holding = False
                    self.restore_auto_mode()
                log.exception("[CARTESIAN SERVO] halted; holding last sent joint target")
            deadline = max(deadline + period, time.monotonic() + .0001)

    def status(self):
        with self.lock:
            return dict(active=self.active, enabled=self.enabled, stopping=self.stopping,
                        reengage_pending=self.reengage_pending,
                        holding=self.holding,
                        neutral_input=self.neutral_input,
                        fault=self.fault, sequence=self.sequence,
                        ticks=self.core.ticks, solve_ms=self.core.last_solve_ms,
                        max_cycle_ms=self.max_cycle_ms,
                        joint_reference=None if self.core.q is None else self.core.q.tolist(),
                        joint_feedback=None if self.last_feedback is None else self.last_feedback.tolist(),
                        automatic_bias_compensation=self.config.automatic_bias_compensation,
                        idle_settling=self.config.idle_settling,
                        measured_feedback=self.config.measured_feedback,
                        reference_tracking="internal_joint_reference_v1",
                        reference_velocity=("legacy_additive_feedback_experiment" if self.config.measured_feedback
                                            else "finite_input_horizon_v1"),
                        reference_horizon=self.core.reference_horizon,
                        hardware_execution_delay_identified=False,
                        bias_compensation_scope=("explicit_unvalidated_experiment"
                            if self.config.automatic_bias_compensation else
                            "disabled_hardware_execution_delay_unidentified"),
                        settling_scope="model_reference_with_joint_encoder_fk_residual",
                        settle_state=self.settle_state,
                        settle_elapsed=None if self.settle_started is None else time.monotonic()-self.settle_started,
                        settle_residual=self.settle_residual,
                        settle_feedback_quiet_time=self.settle_feedback_quiet_time.tolist(),
                        settle_bias_observed=(None if self.core.settle_bias_target is None else
                            [None if not np.isfinite(v) else float(v) for v in self.core.settle_bias_target]),
                        settle_velocity_nullspace=self.core.settle_velocity_nullspace,
                        tracking_bias=self.core.bias.tolist(),
                        holding_offset=self.core.holding_offset.tolist(),
                        nullspace_error=self.core.nullspace_error,
                        nullspace_velocity=self.core.nullspace_velocity,
                        minimum_singular_value=self.core.minimum_singular_value,
                        bounded_solve=self.core.bounded_solve,
                        posture_reference=None if self.core.posture is None else self.core.posture.tolist(),
                        feedback_is_cached=not self.active,
                        joint_limit_margin_rad=(None if self.core.q is None else float(min(
                            np.min(self.core.q-self.core.lower),np.min(self.core.upper-self.core.q)))),
                        input_age=time.monotonic() - self.last_input if self.last_input else None)


def install_server(cls):
    """Install only the versioned teleop path; no CAN access until first command.

    The legacy implementation remains selectable using NERO_CARTESIAN_SERVO=legacy.
    The installer also guards all public arm writers against concurrent servo.
    """
    import os
    from functools import wraps

    selection = os.getenv("NERO_CARTESIAN_SERVO", "legacy")
    if selection == "ik_direct":
        try:
            from ik_direct import install_server as install_direct
        except ImportError:
            from .ik_direct import install_server as install_direct
        install_direct(cls)
        return
    if selection != "differential":
        return
    if getattr(cls, "_differential_servo_installed", False):
        return
    original_get_pose = cls.get_ee_pose_v2
    original_protocol = cls.get_teleop_protocol
    original_homes = {side: getattr(cls, side + "_robot_go_home", None)
                      for side in ("left", "right")}

    def workers(self):
        if not hasattr(self, "_cartesian_workers"):
            self._cartesian_workers = {}
        return self._cartesian_workers

    def worker_for(self, robot_arm):
        if robot_arm not in ("left_robot", "right_robot"):
            raise ValueError("Unknown Nero arm")
        pool = workers(self)
        if robot_arm not in pool:
            side = robot_arm.split("_")[0]
            pool[robot_arm] = ArmServoWorker(getattr(self, robot_arm),
                PinocchioBackend(getattr(self, side+"_ik_solver")))
        return pool[robot_arm]

    @serialized_cartesian
    def set_enabled(self, robot_arm, enabled):
        return worker_for(self, robot_arm).set_enabled(enabled)

    @serialized_cartesian
    def submit(self, robot_arm, pose, tcp_in_native=None):
        if robot_arm not in ("left_robot", "right_robot"):
            raise ValueError("Unknown Nero arm")
        delta = vector6(pose)
        tcp = [0, 0, 0, 1, 0, 0, 0] if tcp_in_native is None else tcp_in_native
        tool_pose(np.zeros(6), tcp)
        worker = worker_for(self, robot_arm)
        result = worker.submit(delta, tcp, self.limit_z)
        base = dict(protocol=PROTOCOL, accepted=result is not None, robot_arm=robot_arm,
                    controller="differential_servo", sequence=worker.sequence,
                    server_monotonic_ns=time.monotonic_ns(), clock_domain="nero-nuc-monotonic")
        if result is None:
            return dict(base, reason="rejected")
        before, after = result
        return dict(base, reference_pose=before.tolist(), target_pose=after.tolist(),
                    effective_delta=pose_delta(before, after).tolist())

    def get_pose(self, side):
        worker = workers(self).get(side + "_robot")
        if worker is not None:
            worker.raise_if_faulted()
        return original_get_pose(self, side)

    def get_protocol(self):
        return dict(original_protocol(self), controller="differential_servo",
                    servo_rate_hz=ServoConfig().rate_hz,
                    controller_revision="reference_horizon_v15",
                    reference_tracking="internal_joint_reference_v1",
                    reference_velocity="finite_input_horizon_v1",
                    same_grip_target="preserve_bounded_goal_v1",
                    posture_drive="task_velocity_capped_v1",
                    nullspace_task_ratio=ServoConfig().nullspace_task_ratio,
                    mode_selection="js_once_per_stream_v1",
                    automatic_bias_compensation=ServoConfig().automatic_bias_compensation,
                    hardware_execution_delay_identified=False,
                    bias_compensation_scope="disabled_hardware_execution_delay_unidentified",
                    settling_scope="model_reference_with_joint_encoder_fk_residual",
                    redundancy_control="projected_clutch_posture_v1",
                    bounded_settling="disabled_teleop_joint_hold_v1",
                    stationary_redundancy="zero_posture_drive_bounded_braking_v1",
                    measured_feedback=ServoConfig().measured_feedback,
                    measured_feedback_scope="disabled_delay_unidentified",
                    idle_settling=ServoConfig().idle_settling,
                    grip_reengage="brake_then_reanchor_v1",
                    settle_timeout=ServoConfig().settle_timeout,
                    settle_max_joint_correction=ServoConfig().settle_max_joint_correction,
                    idle_hold="joint_reference_hold_v1",
                    clutch_gate="explicit_hold_v1",
                    receipt_semantics="accepted_bounded_cartesian_target")

    def status(self):
        return {arm: worker.status() for arm, worker in workers(self).items()}

    def trace(self):
        result={}
        for arm,worker in workers(self).items():
            with worker.lock:
                result[arm]=list(worker.trace)
        return result

    def guard(method, arms):
        @serialized_cartesian
        @wraps(method)
        def call(self, *args, **kwargs):
            selected = arms if arms else [args[0] if args else kwargs.get("robot_arm")]
            for arm in selected:
                worker = workers(self).get(arm)
                if worker is not None:
                    worker.pause()
            return method(self, *args, **kwargs)
        return call

    @serialized_cartesian
    def home_both(self):
        # Keep one RPC gate in the calling greenlet. The legacy parallel Home
        # dispatches through self.left/right_robot_go_home; their new wrappers
        # must not acquire that same gevent lock from executor OS threads.
        from concurrent.futures import ThreadPoolExecutor
        if getattr(self, "left_robot", None) is None or getattr(self, "right_robot", None) is None:
            raise RuntimeError("Both arms must be initialized before reset")
        for worker in workers(self).values():
            worker.pause()
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {side: executor.submit(method, self)
                       for side, method in original_homes.items()}
            # Native Future.result() blocks the ZeroRPC hub and its heartbeats
            # on longer recovery moves. Yield while both SDK workers execute.
            import gevent
            while not all(future.done() for future in futures.values()):
                gevent.sleep(.01)
            failed = [side for side, future in futures.items() if future.result() is not True]
        if failed:
            raise RuntimeError("Reset target was not reached: " + ", ".join(failed))
        return True

    # Explicitly guard each public motor writer; nested calls use a gevent RLock.
    for name, arms in {
        "left_robot_go_home": ["left_robot"], "right_robot_go_home": ["right_robot"],
        "left_robot_move_to_joint_positions": ["left_robot"],
        "right_robot_move_to_joint_positions": ["right_robot"],
        "left_robot_move_to_ee_pose": ["left_robot"],
        "right_robot_move_to_ee_pose": ["right_robot"],
        "dual_robot_move_to_ee_pose": ["left_robot", "right_robot"],
        "servo_j": None, "servo_p": None, "servo_p_OL": None, "robot_stop": None,
    }.items():
        if hasattr(cls, name):
            setattr(cls, name, guard(getattr(cls, name), arms))
    cls.servo_p_OL_v2 = submit
    cls.get_cartesian_servo_trace = trace
    cls.get_ee_pose_v2 = get_pose
    cls.get_teleop_protocol = get_protocol
    cls.get_cartesian_servo_status = status
    cls.set_cartesian_servo_enabled = set_enabled
    if all(original_homes.values()):
        cls.robot_go_home = home_both
    cls._differential_servo_installed = True
