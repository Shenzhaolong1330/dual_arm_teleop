"""Synchronous pose IK with the original one-RPC/one-``move_js`` delivery.

Importing this module opens neither CAN nor an RPC connection. There is no
physical Cartesian feedback controller, command queue, periodic integrator,
posture restoration, trajectory resampling or new motor-speed setting here.
Newton iterations solve geometry inside one call; they are not motion ticks.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
import os
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import linprog, lsq_linear

try:  # NUC deployment: siblings are standalone modules.
    from physical_protocol import (
        PROTOCOL, integrate_pose, pose_delta, rpy_pose_to_rotvec,
        serialized_cartesian, tool_pose, vector6,
    )
except ImportError:
    from .physical_protocol import (
        PROTOCOL, integrate_pose, pose_delta, rpy_pose_to_rotvec,
        serialized_cartesian, tool_pose, vector6,
    )


@dataclass(frozen=True)
class DirectIKConfig:
    max_iterations: int = 12
    position_tolerance: float = 1e-5
    rotation_tolerance: float = 1e-4
    damping: float = 1e-4  # Original DLS normal-matrix damping.
    trust_step: float = .15  # Numerical search radius, not a motion velocity.
    line_search_steps: int = 6
    max_preference_iterations: int = 2
    projection_iterations: int = 6
    max_solve_ms: float = 8.
    preference_tolerance: float = 1e-4
    # Original adapter: max(max_joint_vel * .02, .03) radians per RPC.
    output_step: tuple = (.044, .040, .044, .044, .052, .052, .060)
    hard_jump: float = .90
    feedback_timeout: float = .15
    feedback_limit_tolerance: float = .002  # Diagnostic threshold, not a recording-ending limit.
    idle_resync_sec: float = .5  # Original OL's idle re-sync convention.
    cartesian_step_m: float = .03  # Original OL per-axis delta limits.
    rotation_step_rad: float = .35

    def __post_init__(self):
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if type(self.line_search_steps) is not int or self.line_search_steps < 1:
            raise ValueError("line_search_steps must be a positive integer")
        if type(self.max_preference_iterations) is not int or self.max_preference_iterations < 1:
            raise ValueError("max_preference_iterations must be a positive integer")
        if type(self.projection_iterations) is not int or self.projection_iterations < 1:
            raise ValueError("projection_iterations must be a positive integer")
        values = [self.position_tolerance, self.rotation_tolerance, self.damping,
                  self.trust_step, self.hard_jump, self.feedback_timeout, self.idle_resync_sec,
                  self.cartesian_step_m, self.rotation_step_rad, self.preference_tolerance,
                  self.max_solve_ms, self.feedback_limit_tolerance]
        if any(not math.isfinite(x) or x <= 0 for x in values):
            raise ValueError("Direct IK parameters must be finite and positive")
        steps = np.asarray(self.output_step, dtype=float)
        if steps.shape != (7,) or not np.all(np.isfinite(steps)) or np.any(steps <= 0):
            raise ValueError("Expected seven positive output step limits")


def _right_log_jacobian_inverse(rotation_error):
    """Derivative of Log(E exp(-omega)) for the spatial rotation error."""
    x, y, z = np.asarray(rotation_error, dtype=float)
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle2 = x*x+y*y+z*z
    if angle2 < 1e-8:
        coefficient = 1./12.+angle2/720.
    else:
        angle = math.sqrt(angle2)
        coefficient = (1.-.5*angle/math.tan(.5*angle))/angle2
    return np.eye(3)+.5*skew+coefficient*(skew@skew)


class DirectPoseIK:
    """Warm-started, bounded damped pose solve, with no mutable motion state.

    ``backend.pose_jacobian(q, tcp)`` returns a spatial position/angular
    Jacobian. The caller commits a new seed only after a successful SDK send.
    Every geometric iterate stays inside the *original* per-command output
    box. If a full pose step is infeasible, only a converged point on that
    same Cartesian step may be delivered; arbitrary off-direction progress
    is never substituted for the requested motion.
    """

    def __init__(self, backend, config=None):
        self.backend = backend
        self.config = config or DirectIKConfig()
        limits = np.asarray(getattr(backend, "command_limits", backend.limits), dtype=float)
        if (limits.shape != (7, 2) or not np.all(np.isfinite(limits))
                or np.any(limits[:, 0] >= limits[:, 1])):
            raise ValueError("Expected seven finite joint bounds")
        # Runtime SDK/config limits, without rounded URDF narrowing or margins.
        self.lower, self.upper = limits[:, 0].copy(), limits[:, 1].copy()

    def validate_joints(self, value):
        q = np.asarray(value, dtype=float)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError("Expected seven finite joints")
        if np.any(q < self.lower) or np.any(q > self.upper):
            raise RuntimeError("IK seed outside SDK/configured command joint bounds")
        return q.copy()

    def feedback_bounds(self, value):
        """Keep measured angles raw; tolerate small physical tracking overshoot.

        A small state overshoot is diagnostic, not a Cartesian command failure.
        Commands remain in the SDK range. Gross overruns larger than one
        existing command step are implausible for this boundary recovery path.
        """
        q = np.asarray(value, dtype=float)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ValueError("Expected seven finite measured joints")
        excess = np.maximum(np.maximum(self.lower-q, q-self.upper), 0.)
        guard = np.minimum(np.asarray(self.config.output_step), self.config.hard_jump)
        diagnostic = dict(raw_joints=q.tolist(), lower=self.lower.tolist(), upper=self.upper.tolist(),
                          excess_rad=excess.tolist(), tolerance_rad=self.config.feedback_limit_tolerance,
                          outside_command_bounds=bool(np.any(excess > 0.)),
                          exceeds_diagnostic_tolerance=bool(np.any(excess > self.config.feedback_limit_tolerance)),
                          gross_overrun_guard_rad=guard.tolist())
        if np.any(excess > guard+1e-12):
            indices = np.flatnonzero(excess > guard+1e-12)
            details = "; ".join(f"J{i+1}={q[i]:.8f} bounds=[{self.lower[i]:.8f},"
                                f"{self.upper[i]:.8f}] excess={excess[i]:.8f}rad" for i in indices)
            raise RuntimeError("Measured joints exceed SDK range by more than an original command step: "+details)
        return q.copy(), diagnostic

    def _linear_task_scale(self, error, seed, tcp, lower, upper, budget):
        """Drake-style task scaling: max alpha, J*dq=alpha*delta, 0<=alpha<=1.

        The LP estimates a feasible fraction, not a motor target. The same
        nonlinear pose validation below must still succeed before any send.
        No time integration, measured-P loop or new joint-speed cap is added.
        """
        remaining = budget["deadline"]-time.perf_counter()
        if remaining <= .001:
            return None, "budget"
        _, jacobian = self.backend.pose_jacobian(seed, tcp)
        budget["pose_evaluations"] += 1
        matrix = np.asarray(jacobian, dtype=float).copy()
        matrix[3:] = _right_log_jacobian_inverse(error[3:])@matrix[3:]
        row_scale = np.maximum(np.linalg.norm(matrix, axis=1), 1e-8)
        result = linprog(np.r_[np.zeros(7), -1.],
                         A_eq=np.c_[matrix, -error]/row_scale[:, None],
                         b_eq=np.zeros(6), bounds=list(zip(lower-seed, upper-seed))+[(0., 1.)],
                         method="highs-ds", options={"time_limit": max(remaining, 1e-4)})
        if not result.success or result.x is None or not np.all(np.isfinite(result.x)):
            return None, f"lp_status_{result.status}"
        return float(np.clip(result.x[-1], 0., 1.)), "linear_program"

    def pose(self, q, tcp):
        if hasattr(self.backend, "pose"):
            return vector6(self.backend.pose(q, tcp))
        return vector6(self.backend.pose_jacobian(q, tcp)[0])

    def _bounded_newton(self, target, start, tcp, lower, upper, maximum, budget):
        """Finite local geometry work; every iterate is already deliverable."""
        q = np.asarray(start, dtype=float).copy()
        damping = self.config.damping
        reason = "iteration_budget"
        updates = 0
        stalls = 0
        for _ in range(maximum+1):
            if time.perf_counter() >= budget["deadline"]:
                reason = "wall_clock_budget"
                break
            current, jacobian = self.backend.pose_jacobian(q, tcp)
            budget["pose_evaluations"] += 1
            current = vector6(current)
            jacobian = np.asarray(jacobian, dtype=float)
            if jacobian.shape != (6, 7) or not np.all(np.isfinite(jacobian)):
                raise ValueError("Expected a finite 6x7 pose Jacobian")
            error = pose_delta(current, target)
            # Accuracy of the numerical solve is stricter than acceptance of
            # a physical target. Each receipt commits FK(q), so stopping every
            # incremental call at the acceptance tolerance would integrate a
            # systematic DLS residual into the next call's origin. This is
            # numerical precision only: budgets, physical guards and the
            # original acceptance tolerances remain unchanged.
            if (np.linalg.norm(error[:3]) <= self.config.position_tolerance*1e-3
                    and np.linalg.norm(error[3:]) <= self.config.rotation_tolerance*1e-3):
                reason = "converged"
                break
            if updates >= maximum or budget["remaining"] <= 0:
                break
            budget["remaining"] -= 1
            budget["iterations"] += 1
            updates += 1
            matrix = jacobian.copy()
            matrix[3:] = _right_log_jacobian_inverse(error[3:]) @ matrix[3:]
            lo = np.maximum(lower-q, -self.config.trust_step)
            hi = np.minimum(upper-q, self.config.trust_step)
            fixed = hi-lo <= 1e-12
            free = ~fixed
            if not np.any(free):
                reason = "joint_bounds"
                break
            step = lo.copy()
            augmented = np.vstack((matrix, math.sqrt(damping)*np.eye(7)))
            rhs = np.r_[error, np.zeros(7)]
            a = augmented[:, free]
            b = rhs-augmented[:, fixed]@step[fixed]
            candidate = cho_solve(cho_factor(a.T@a), a.T@b)
            if np.all(candidate >= lo[free]) and np.all(candidate <= hi[free]):
                step[free] = candidate
            else:
                result = lsq_linear(a, b, bounds=(lo[free], hi[free]),
                                    method="bvls", tol=1e-10, max_iter=25)
                if not result.success or not np.all(np.isfinite(result.x)):
                    reason = "bounded_solve_failed"
                    break
                step[free] = result.x
            if np.max(np.abs(step)) <= 1e-12:
                reason = "joint_bounds"
                break
            score = float(error@error)
            advanced = False
            for backtrack in range(self.config.line_search_steps):
                if time.perf_counter() >= budget["deadline"]:
                    reason = "wall_clock_budget"
                    break
                scale = .5**backtrack
                trial = np.clip(q+scale*step, lower, upper)
                trial_error = pose_delta(self.pose(trial, tcp), target)
                budget["pose_evaluations"] += 1
                reduction = score-float(trial_error@trial_error)
                if reduction > 1e-18:
                    predicted = score-float(np.sum((error-matrix@(scale*step))**2))
                    ratio = reduction/max(predicted, 1e-18)
                    damping = max(1e-8, damping*(.25 if ratio > .75 else .75))
                    q = trial
                    advanced = True
                    stalls = 0
                    break
            if not advanced:
                if reason == "wall_clock_budget":
                    break
                damping *= 10.
                stalls += 1
                if stalls >= 2:
                    reason = "no_local_progress"
                    break
        return q, reason

    def solve(self, target, seed, tcp, *, preferred_q=None, output_reference=None):
        """Solve a direction-preserving step inside the original RPC box.

        Convergence describes precision, not whether a bounded physical command
        exists. A blocked task holds its current command. The caller receives
        FK(q_sent) separately from its unachievable/unexecuted requested target.
        """
        started = time.perf_counter()
        target = vector6(target).copy()
        seed = self.validate_joints(seed)
        preference = None if preferred_q is None else self.validate_joints(preferred_q)
        tool_pose(np.zeros(6), tcp)
        c = self.config
        steps = np.minimum(np.asarray(c.output_step, dtype=float), c.hard_jump)
        reference = seed if output_reference is None else np.asarray(output_reference, dtype=float)
        if reference.shape != (7,) or not np.all(np.isfinite(reference)):
            raise ValueError("Expected seven finite output reference joints")
        lower, upper = np.maximum(self.lower, reference-steps), np.minimum(self.upper, reference+steps)
        if np.any(seed < lower-1e-12) or np.any(seed > upper+1e-12):
            raise RuntimeError("No admissible SDK command near the initial feedback reference")
        budget = dict(deadline=started+c.max_solve_ms/1000., remaining=c.max_iterations+2*c.projection_iterations,
                      iterations=0, pose_evaluations=0)
        origin = self.pose(seed, tcp)
        budget["pose_evaluations"] += 1
        initial_error = pose_delta(origin, target)
        # Reserve work for smaller points on the SAME Cartesian segment. A
        # closest-pose residual alone can turn a yaw request into translation
        # near a limit. Such an off-ray iterate is only a numerical seed.
        primary_updates = min(c.max_iterations, 4)
        q, primary_reason = self._bounded_newton(target, seed, tcp, lower, upper,
                                                 primary_updates, budget)
        task_attempts = 1
        primary_pose = self.pose(q, tcp)
        budget["pose_evaluations"] += 1
        error = pose_delta(primary_pose, target)
        reached = (np.linalg.norm(error[:3]) <= c.position_tolerance
                   and np.linalg.norm(error[3:]) <= c.rotation_tolerance)
        task_target = target.copy()
        progress_alpha = 1. if reached else 0.
        linear_scale, scaling_method = None, "full_target"
        if not reached:
            # Estimate useful scale from the bounded full-step candidate, then
            # conservatively halve it on failure. Normalizing by the existing
            # task tolerances avoids mixing metres with radians in this
            # scalar estimate; acceptance still tests BOTH norms separately.
            delivered = pose_delta(origin, primary_pose)
            weights = np.r_[np.full(3, 1./c.position_tolerance),
                            np.full(3, 1./c.rotation_tolerance)]
            request_scaled = weights*initial_error
            estimate = float((weights*delivered)@request_scaled)/max(float(request_scaled@request_scaled), 1e-30)
            alpha = min(1., .95*max(estimate, 0.))
            if alpha <= 1e-6:
                alpha = .5
            linear_scale, scaling_method = self._linear_task_scale(
                initial_error, seed, tcp, lower, upper, budget)
            if linear_scale is not None and linear_scale > 1e-6:
                alpha = 1. if linear_scale >= 1.-1e-8 else .98*linear_scale
            numerical_seed = q.copy()
            for _ in range(3):
                if budget["remaining"] <= 0 or time.perf_counter() >= budget["deadline"]:
                    break
                ray_target = integrate_pose(origin, alpha*initial_error)
                # Reuse the bounded numerical iterate only when closer to the
                # next goal; it is never itself accepted without convergence.
                previous_error = pose_delta(self.pose(numerical_seed, tcp), ray_target)
                budget["pose_evaluations"] += 1
                ray_start = (numerical_seed if float(previous_error@previous_error)
                             < float((alpha*initial_error)@(alpha*initial_error)) else seed)
                candidate, primary_reason = self._bounded_newton(
                    ray_target, ray_start, tcp, lower, upper, primary_updates, budget)
                task_attempts += 1
                candidate_pose = self.pose(candidate, tcp)
                budget["pose_evaluations"] += 1
                ray_error = pose_delta(candidate_pose, ray_target)
                if (np.linalg.norm(ray_error[:3]) <= c.position_tolerance
                        and np.linalg.norm(ray_error[3:]) <= c.rotation_tolerance):
                    q, primary_pose = candidate, candidate_pose
                    task_target, progress_alpha = ray_target, alpha
                    reached = True
                    break
                numerical_seed = candidate
                alpha *= .5
            if not reached:
                q, primary_pose, task_target = seed.copy(), origin.copy(), origin.copy()
        primary_error = pose_delta(primary_pose, target)
        primary_position = float(np.linalg.norm(primary_error[:3]))
        primary_rotation = float(np.linalg.norm(primary_error[3:]))
        refinements = 0
        preferred_stationary = None
        preferred_gradient = None
        projection_attempts = 0
        if preference is not None and reached:
            for _ in range(c.max_preference_iterations):
                if budget["remaining"] <= 0 or time.perf_counter() >= budget["deadline"]:
                    break
                _, jacobian = self.backend.pose_jacobian(q, tcp)
                budget["pose_evaluations"] += 1
                _, singular, vh = np.linalg.svd(jacobian, full_matrices=True)
                rank = int(np.sum(singular > max(1e-9, singular[0]*1e-6)))
                nullspace = vh[rank:]
                change = nullspace.T@(nullspace@(preference-q))
                preferred_gradient = float(np.linalg.norm(change))
                preferred_stationary = preferred_gradient <= c.preference_tolerance
                if preferred_stationary:
                    break
                alpha = min(1., c.trust_step/max(float(np.max(np.abs(change))), 1e-15))
                # Keep a nullspace direction intact. Independently clipping
                # its joints destroys J*dq=0 and forces repeated task repairs,
                # particularly when J6 is already on its lower bound.
                positive, negative = change > 1e-12, change < -1e-12
                if np.any(positive):
                    alpha = min(alpha, float(np.min((upper[positive]-q[positive])/change[positive])))
                if np.any(negative):
                    alpha = min(alpha, float(np.min((lower[negative]-q[negative])/change[negative])))
                if alpha <= 1e-8:
                    break
                old_cost = float(np.sum((q-preference)**2))
                improved = False
                for backtrack in range(3):
                    if budget["remaining"] <= 0 or time.perf_counter() >= budget["deadline"]:
                        break
                    trial = np.clip(q+alpha*(.5**backtrack)*change, lower, upper)
                    if np.max(np.abs(trial-q)) <= 1e-12:
                        continue
                    # Retract to the achieved primary pose, not to a distant
                    # infeasible requested goal. All nested work shares the
                    # same update AND wall-clock budget as the primary solve.
                    projection_attempts += 1
                    candidate, _ = self._bounded_newton(task_target, trial, tcp, lower, upper,
                                                         c.projection_iterations, budget)
                    candidate_pose = self.pose(candidate, tcp)
                    budget["pose_evaluations"] += 1
                    same_task = pose_delta(candidate_pose, task_target)
                    error = pose_delta(candidate_pose, target)
                    if (np.linalg.norm(same_task[:3]) > c.position_tolerance*1e-3
                            or np.linalg.norm(same_task[3:]) > c.rotation_tolerance*1e-3
                            or np.linalg.norm(error[:3]) > max(primary_position, c.position_tolerance*1e-3)+1e-12
                            or np.linalg.norm(error[3:]) > max(primary_rotation, c.rotation_tolerance*1e-3)+1e-12):
                        continue
                    if float(np.sum((candidate-preference)**2)) < old_cost-1e-12:
                        q = candidate
                        refinements += 1
                        improved = True
                        break
                if not improved:
                    break
        commanded_pose = self.pose(q, tcp)
        budget["pose_evaluations"] += 1
        residual = pose_delta(commanded_pose, target)
        position_error = float(np.linalg.norm(residual[:3]))
        rotation_error = float(np.linalg.norm(residual[3:]))
        converged = position_error <= c.position_tolerance and rotation_error <= c.rotation_tolerance
        changed = np.max(np.abs(q-seed)) > 1e-12
        # Secondary posture choice must preserve the selected Cartesian line
        # goal too. Numerical seeds from failed tasks are never motor targets.
        line_residual = pose_delta(commanded_pose, task_target)
        if (np.linalg.norm(line_residual[:3]) > c.position_tolerance
                or np.linalg.norm(line_residual[3:]) > c.rotation_tolerance):
            q = seed.copy()
            commanded_pose = origin.copy()
            residual = initial_error.copy()
            position_error = float(np.linalg.norm(residual[:3]))
            rotation_error = float(np.linalg.norm(residual[3:]))
            converged = position_error <= c.position_tolerance and rotation_error <= c.rotation_tolerance
            changed = False
            progress_alpha = 0.
            task_target = origin.copy()
            line_residual = np.zeros(6)
        delivered_delta = pose_delta(origin, commanded_pose)
        reason = "converged" if converged else "partial_progress" if changed else "bounded_hold"
        return dict(accepted=True, converged=converged, reason=reason, solver_reason=primary_reason,
                    q=q, iterations=budget["iterations"], pose_evaluations=budget["pose_evaluations"],
                    projection_attempts=projection_attempts, solve_ms=(time.perf_counter()-started)*1000.,
                    numerical_position_precision_m=c.position_tolerance*1e-3,
                    numerical_rotation_precision_rad=c.rotation_tolerance*1e-3,
                    solve_budget_ms=c.max_solve_ms, budget_exhausted=time.perf_counter() >= budget["deadline"],
                    solved_joints=q.tolist(), solved_pose=commanded_pose.tolist(),
                    commanded_pose=commanded_pose.tolist(), accepted_pose=commanded_pose.tolist(),
                    requested_pose=target.tolist(), position_error_m=position_error,
                    rotation_error_rad=rotation_error, command_residual=residual.tolist(),
                    command_reached_target=converged, partial=not converged,
                    progress_alpha=progress_alpha, task_attempts=task_attempts,
                    linear_scale=linear_scale, scaling_method=scaling_method,
                    active_physical_lower=np.flatnonzero(q <= self.lower+1e-9).tolist(),
                    active_physical_upper=np.flatnonzero(q >= self.upper-1e-9).tolist(),
                    active_output_lower=np.flatnonzero(q <= lower+1e-9).tolist(),
                    active_output_upper=np.flatnonzero(q >= upper-1e-9).tolist(),
                    requested_delta=initial_error.tolist(), delivered_delta=delivered_delta.tolist(),
                    line_target=task_target.tolist(), line_residual=line_residual.tolist(),
                    line_position_error_m=float(np.linalg.norm(line_residual[:3])),
                    line_rotation_error_rad=float(np.linalg.norm(line_residual[3:])),
                    output_reference_joints=reference.tolist(),
                    output_step_limited=bool(np.any(np.abs(q-reference) >= steps-1e-9)),
                    preference_iterations=refinements, preference_stationary=preferred_stationary,
                    preference_gradient_rad=preferred_gradient,
                    preference_skipped_output_guard=False)


def _feedback_age(message):
    stamp = float(message.timestamp)
    now = time.time() if stamp > 1e8 else time.monotonic()
    age = now-stamp
    if not math.isfinite(age) or age < -.05:
        raise RuntimeError("Invalid SDK feedback clock")
    return age


class DirectArmController:
    """A synchronous Grip gate and last-successful-solution seed."""

    def __init__(self, robot, backend, config=None):
        self.robot = robot
        self.ik = DirectPoseIK(backend, config)
        self.config = self.ik.config
        self.enabled = False
        self.fault = None
        self.q = self.feedback = self.target = self.tcp = self.preferred_q = None
        self.sequence = 0
        self.last_result = None
        self.last_input = None
        self.feedback_ages = None
        self.feedback_raw = None
        self.feedback_boundary = None
        self.initial_output_reference = None
        self.last_rejection = None
        self.trace = deque(maxlen=1000)

    def read_feedback(self):
        joints, status = self.robot.get_joint_angles(), self.robot.get_arm_status()
        if joints is None or status is None:
            raise RuntimeError("Missing Nero joint/status feedback")
        self.feedback_ages = dict(joint_sec=_feedback_age(joints), status_sec=_feedback_age(status))
        if max(self.feedback_ages.values()) > self.config.feedback_timeout:
            raise RuntimeError("Stale Nero joint/status feedback")
        enabled = list(self.robot.get_joints_enable_status_list())
        if int(status.msg.arm_status) != 0 or len(enabled) != 7 or not all(enabled):
            raise RuntimeError("Nero arm is not ready")
        if int(getattr(status.msg, "ctrl_mode", -1)) != 1:
            raise RuntimeError("Nero must be in CAN control mode (ctrl_mode=1); no JS target sent")
        self.feedback_raw = np.asarray(joints.msg, dtype=float).copy()
        self.feedback, self.feedback_boundary = self.ik.feedback_bounds(self.feedback_raw)
        return self.feedback.copy()

    def raise_if_faulted(self):
        if self.fault is not None:
            raise RuntimeError("Nero direct IK delivery fault: "+self.fault)

    def set_enabled(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("Grip enable must be boolean")
        if enabled:
            self.raise_if_faulted()
            measured = self.read_feedback()
            now = time.monotonic()
            idle = self.last_input is not None and now-self.last_input > self.config.idle_resync_sec
            if not self.enabled or idle:
                # A near-bound encoder sample is retained raw for diagnostics.
                # Only the numerical IK seed is projected; Grip sends no JS.
                self.q = np.clip(measured, self.ik.lower, self.ik.upper)
                # First delivery must also respect the original step from the
                # REAL clutch sample, rather than from its projected IK seed.
                self.initial_output_reference = measured.copy()
                self.preferred_q = self.q.copy()
                self.target = self.tcp = None
                self.last_result = None
                self.last_input = now
            self.enabled = True
        else:
            self.enabled = False
        self.trace.append(dict(event="grip", time=time.monotonic(), enabled=enabled))
        return self.status()

    def pause(self):
        self.enabled = False
        self.q = self.target = self.tcp = self.preferred_q = None
        self.last_result = None
        self.fault = None
        self.last_input = None
        self.initial_output_reference = None
        self.trace.append(dict(event="writer_barrier", time=time.monotonic()))

    def submit(self, delta, tcp, limit_z=None):
        started = time.perf_counter()
        record = dict(event="call", time=time.monotonic(), stage="input",
                      requested_delta=repr(delta), tcp=repr(tcp), wrote_js=False,
                      seed=None if self.q is None else self.q.tolist(),
                      reference_target=None if self.target is None else self.target.tolist(),
                      initial_output_reference=(None if self.initial_output_reference is None
                                                else self.initial_output_reference.tolist()),
                      preferred_q=None if self.preferred_q is None else self.preferred_q.tolist())
        try:
            record["requested_delta"] = vector6(delta).tolist()
            record["tcp"] = np.asarray(tcp, dtype=float).tolist()
            result = self._submit(delta, tcp, limit_z, record)
            if result is None:
                record.update(event="rejected", rejection_reason=self.last_rejection)
            else:
                before, after, numerical = result
                record.update(event="heartbeat" if numerical is None else "command",
                              sequence=self.sequence, accepted_target=after.tolist(),
                              reference_target=before.tolist(),
                              command=None if self.q is None else self.q.tolist(),
                              measured=None if self.feedback is None else self.feedback.tolist())
            return result
        except BaseException as exc:
            record.update(event="error", error_type=type(exc).__name__, error=str(exc),
                          feedback_ages=self.feedback_ages,
                          raw_joint_feedback=None if self.feedback_raw is None else self.feedback_raw.tolist(),
                          joint_lower=self.ik.lower.tolist(), joint_upper=self.ik.upper.tolist())
            raise
        finally:
            record["elapsed_ms"] = (time.perf_counter()-started)*1000.
            self.trace.append(record)

    def _submit(self, delta, tcp, limit_z, record):
        self.raise_if_faulted()
        delta = vector6(delta)
        tool_pose(np.zeros(6), tcp)
        self.last_rejection = None
        if not self.enabled:
            self.last_rejection = "grip_disabled"
            return None
        now = time.monotonic()
        if self.last_input is not None and now-self.last_input > self.config.idle_resync_sec:
            # No background watchdog or motion is needed: stale client state is
            # discarded at its next call. Re-grip explicitly anchors afresh.
            self.enabled = False
            self.last_rejection = "idle_expired"
            return None
        record["stage"] = "feedback_before"
        self.read_feedback()
        record["feedback_ages_before"] = self.feedback_ages.copy()
        record["feedback_boundary_before"] = self.feedback_boundary
        tcp = np.asarray(tcp, dtype=float)
        if self.tcp is None:
            self.tcp = tcp.copy()
            self.target = self.ik.pose(self.q, self.tcp)
        elif not np.allclose(self.tcp, tcp, atol=1e-12, rtol=0):
            raise RuntimeError("Cannot change tracked TCP during an enabled Grip")
        self.last_input = now
        before = self.target.copy()
        if np.max(np.abs(delta)) <= 1e-12:
            # A heartbeat neither finishes an old clipped goal nor wakes a
            # redundant solve. The JS controller holds its last setpoint.
            record["stage"] = "heartbeat"
            return before, before.copy(), None
        delta = np.r_[np.clip(delta[:3], -self.config.cartesian_step_m, self.config.cartesian_step_m),
                      np.clip(delta[3:], -self.config.rotation_step_rad, self.config.rotation_step_rad)]
        requested = integrate_pose(before, delta)
        record.update(stage="requested_target", delta=delta.tolist(),
                      requested_target=requested.tolist(), seed=self.q.tolist())
        if limit_z is not None and tool_pose(requested, tcp, inverse=True)[2] < limit_z:
            self.last_rejection = "requested_limit_z"
            return None
        record["stage"] = "solve"
        result = self.ik.solve(requested, self.q, self.tcp, preferred_q=self.preferred_q,
                               output_reference=self.initial_output_reference)
        self.last_result = {key: value for key, value in result.items() if key != "q"}
        record["result"] = self.last_result
        if not result["accepted"]:
            self.last_rejection = result["reason"]
            return None
        commanded = result["q"]
        accepted_target = np.asarray(result["accepted_pose"], dtype=float)
        if limit_z is not None and tool_pose(accepted_target, tcp, inverse=True)[2] < limit_z:
            self.last_rejection = "command_limit_z"
            return None
        # Recheck safety after the numerical solve, immediately before writing.
        record["stage"] = "feedback_after"
        self.read_feedback()
        record["feedback_ages_after"] = self.feedback_ages.copy()
        record["feedback_boundary_after"] = self.feedback_boundary
        if not np.allclose(commanded, self.q, atol=1e-12, rtol=0):
            record["stage"] = "move_js"
            try:
                self.robot.move_js(commanded.tolist())
                record["wrote_js"] = True
                self.initial_output_reference = None
            except Exception as exc:
                # An exception can follow an already-delivered command. Do not
                # silently retry or advance a supposedly confirmed IK seed.
                self.fault = "JS send outcome unknown: "+str(exc)
                self.enabled = False
                raise RuntimeError(self.fault) from exc
        self.q = commanded.copy()
        # Retain only the target actually delivered by this RPC. Partial or
        # bounded commands never queue the unexecuted requested component.
        self.target = accepted_target.copy()
        self.sequence += 1
        record.update(stage="committed", target=self.target.tolist())
        return before, self.target.copy(), self.last_result

    def status(self):
        return dict(controller="direct_pose_ik", active=False, enabled=self.enabled,
                    stopping=False, fault=self.fault, sequence=self.sequence,
                    joint_reference=None if self.q is None else self.q.tolist(),
                    joint_feedback=None if self.feedback is None else self.feedback.tolist(),
                    target_pose=None if self.target is None else self.target.tolist(),
                    ik_preferred_joints=None if self.preferred_q is None else self.preferred_q.tolist(),
                    solve_ms=None if self.last_result is None else self.last_result["solve_ms"],
                    command_residual=None if self.last_result is None else self.last_result.get("command_residual"),
                    command_reached_target=None if self.last_result is None else self.last_result.get("command_reached_target"),
                    joint_lead_rad=(None if self.q is None or self.feedback is None
                                    else (self.q-self.feedback).tolist()),
                    input_age=None if self.last_input is None else time.monotonic()-self.last_input,
                    feedback_ages=self.feedback_ages, rejection_reason=self.last_rejection,
                    feedback_boundary=self.feedback_boundary,
                    command_joint_limits=np.column_stack((self.ik.lower, self.ik.upper)).tolist(),
                    background_worker=False, output_step_rad=list(self.config.output_step))


def install_server(cls):
    """Install the explicit ``ik_direct`` path without creating hardware objects."""
    if os.getenv("NERO_CARTESIAN_SERVO", "legacy") != "ik_direct":
        return
    if getattr(cls, "_direct_pose_ik_installed", False):
        return
    from functools import wraps
    try:
        from cartesian_servo import PinocchioBackend
    except ImportError:
        from .cartesian_servo import PinocchioBackend
    original_protocol = cls.get_teleop_protocol
    original_pose = cls.get_ee_pose_v2
    homes = {side: getattr(cls, side+"_robot_go_home", None) for side in ("left", "right")}

    def pool(self):
        if not hasattr(self, "_direct_ik_controllers"):
            self._direct_ik_controllers = {}
        return self._direct_ik_controllers

    def controller(self, arm):
        if arm not in ("left_robot", "right_robot"):
            raise ValueError("Unknown Nero arm")
        controllers = pool(self)
        if arm not in controllers:
            side = arm.split("_")[0]
            adapter = getattr(self, side+"_ik_solver")
            config = DirectIKConfig()
            original_step_limit = getattr(adapter, "_compute_step_limit", None)
            if callable(original_step_limit):
                config = replace(config, output_step=tuple(original_step_limit()))
            config = replace(config, cartesian_step_m=float(self.max_cart_step_m),
                             rotation_step_rad=float(self.max_rot_step_rad))
            controllers[arm] = DirectArmController(
                getattr(self, arm), PinocchioBackend(adapter), config)
        return controllers[arm]

    @serialized_cartesian
    def gate(self, robot_arm, enabled):
        return controller(self, robot_arm).set_enabled(enabled)

    @serialized_cartesian
    def submit(self, robot_arm, pose, tcp_in_native=None):
        tcp = [0, 0, 0, 1, 0, 0, 0] if tcp_in_native is None else tcp_in_native
        control = controller(self, robot_arm)
        result = control.submit(pose, tcp, self.limit_z)
        receipt = dict(protocol=PROTOCOL, accepted=result is not None, robot_arm=robot_arm,
                       controller="direct_pose_ik", sequence=control.sequence,
                       server_monotonic_ns=time.monotonic_ns(), clock_domain="nero-nuc-monotonic")
        if result is None:
            return dict(receipt, reason="rejected", rejection_reason=control.last_rejection)
        before, after, numerical = result
        receipt.update(reference_pose=before.tolist(), target_pose=after.tolist(),
                       effective_delta=pose_delta(before, after).tolist(), target="delivered_pose")
        if numerical is not None:
            receipt.update(commanded_pose=numerical["commanded_pose"],
                           requested_target=numerical["requested_pose"],
                           command_residual=numerical["command_residual"],
                           command_reached_target=numerical["command_reached_target"],
                           converged=numerical["converged"], partial=numerical["partial"],
                           ik_outcome=numerical["reason"], solver_reason=numerical["solver_reason"],
                           progress_alpha=numerical["progress_alpha"],
                           requested_delta=numerical["requested_delta"],
                           delivered_delta=numerical["delivered_delta"],
                           line_position_error_m=numerical["line_position_error_m"],
                           line_rotation_error_rad=numerical["line_rotation_error_rad"],
                           output_step_limited=numerical["output_step_limited"])
        return receipt

    def protocol(self):
        return dict(original_protocol(self), controller="direct_pose_ik",
                    controller_revision="bounded_direct_pose_ik_v19", command_delivery="one_target_one_js_v1",
                    reference_tracking="accepted_command_fk_v1", clutch_gate="explicit_hold_v1",
                    target="delivered_pose", ik_bounds="original_output_box_v1",
                    partial_target="command_fk_receipt_v1", receipt_semantics="accepted_bounded_cartesian_target",
                    feedback_validation="diagnostic_soft_overrun_v2", joint_limit_source="sdk_configuration_v1",
                    task_scaling="bounded_linear_program_v1",
                    native_command="move_js", background_worker=False, measured_feedback=False,
                    automatic_bias_compensation=False, idle_settling=False)

    def pose(self, side):
        existing = pool(self).get(side+"_robot")
        if existing is not None:
            existing.raise_if_faulted()
        return original_pose(self, side)

    def status(self):
        return {arm: existing.status() for arm, existing in pool(self).items()}

    def trace(self):
        return {arm: list(existing.trace) for arm, existing in pool(self).items()}

    def guard(method, selected):
        @serialized_cartesian
        @wraps(method)
        def call(self, *args, **kwargs):
            arms = selected
            if arms is None:
                arm = args[0] if args else kwargs.get("robot_arm")
                arms = [arm] if arm in ("left_robot", "right_robot") else list(pool(self))
            for arm in arms:
                existing = pool(self).get(arm)
                if existing is not None:
                    existing.pause()
            return method(self, *args, **kwargs)
        return call

    @serialized_cartesian
    def home_both(self):
        # Avoid acquiring a greenlet RLock inside the original Home's executor
        # threads. These are existing Home writers, with no new target values.
        from concurrent.futures import ThreadPoolExecutor
        import gevent
        if any(getattr(self, side+"_robot", None) is None or homes[side] is None
               for side in ("left", "right")):
            raise RuntimeError("Both arms must be initialized before reset")
        for existing in pool(self).values():
            existing.pause()
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {side: executor.submit(method, self) for side, method in homes.items()}
            while not all(future.done() for future in futures.values()):
                gevent.sleep(.01)
            failed = [side for side, future in futures.items() if future.result() is not True]
        if failed:
            raise RuntimeError("Reset target was not reached: "+", ".join(failed))
        return True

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
    cls.set_cartesian_servo_enabled = gate
    cls.get_cartesian_servo_status = serialized_cartesian(status)
    cls.get_cartesian_servo_trace = serialized_cartesian(trace)
    cls.get_teleop_protocol = protocol
    cls.get_ee_pose_v2 = pose
    if hasattr(cls, "robot_go_home"):
        cls.robot_go_home = home_both
    cls._direct_pose_ik_installed = True
