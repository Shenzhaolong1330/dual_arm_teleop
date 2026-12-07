"""Bounded, warm-started IK for Rizon4s joint-impedance control."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import yaml


DOF = 7
# The link-side encoder can read just past an RDK software command limit at rest.
_RDK_FEEDBACK_LIMIT_TOL_RAD = 2e-5
# Rizon4s nominal kinematic YAML keys and origins. RDK replaces the
# nominal parameters with model-specific calibration before first use.
# https://github.com/flexivrobotics/flexiv_description/tree/main/config/Rizon4s
_ORIGINS = (
    (0, 0, .155, 0, 0, np.pi),
    (0, .03, .21, 0, 0, 0),
    (0, .035, .205, 0, 0, 0),
    (-.02, -.03, .19, 0, 0, np.pi),
    (-.02, .025, .195, 0, 0, np.pi),
    (0, .03, .19, 0, 0, 0),
    (-.015, .073, .11, 0, -np.pi / 2, 0),
    (0, 0, .124, 0, 0, np.pi),
)
_NAMES = tuple(f"joint{i}" for i in range(1, DOF + 1)) + ("link7_to_flange",)
_POSE_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw")


def _vector(value, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must have {size} finite entries")
    return array


class JointLimitError(ValueError):
    """A joint position exceeds a checked position bound."""


def _check_joint_bounds(q, lower_q, upper_q, label: str, bounds: str, *, tolerance_rad: float = 1e-9) -> None:
    excess = np.maximum(lower_q - q, q - upper_q)
    outside = np.flatnonzero(excess > tolerance_rad)
    if outside.size:
        details = ", ".join(
            f"J{i + 1}={q[i]:.6f} rad, range [{lower_q[i]:.6f}, {upper_q[i]:.6f}], "
            f"excess {excess[i]:.6g} rad"
            for i in outside
        )
        raise JointLimitError(f"{label} is outside {bounds}: {details}")


def validate_rdk_joint_limits(joints, lower_q, upper_q, *, label: str) -> np.ndarray:
    q = _vector(joints, DOF, label)
    _check_joint_bounds(q, lower_q, upper_q, label, "the RDK joint limits")
    return np.clip(q, lower_q, upper_q)


def validate_rdk_joint_feedback(joints, lower_q, upper_q, *, label: str) -> np.ndarray:
    """Validate encoder feedback while retaining the raw measured position."""
    q = _vector(joints, DOF, label)
    _check_joint_bounds(
        q, lower_q, upper_q, label, "the RDK joint limits", tolerance_rad=_RDK_FEEDBACK_LIMIT_TOL_RAD,
    )
    return q


class RDKJointLimits:
    """Controller joint bounds for native motion, independent of Python IK."""

    def __init__(self, lower_q: np.ndarray, upper_q: np.ndarray):
        self._rdk_lower_q = _vector(lower_q, DOF, "RDK q_min").copy()
        self._rdk_upper_q = _vector(upper_q, DOF, "RDK q_max").copy()
        if np.any(self._rdk_lower_q >= self._rdk_upper_q):
            raise ValueError("RDK joint limits must have q_min < q_max for every joint")

    def validate_joint_limits(self, joints, *, label: str = "Joint position") -> np.ndarray:
        return validate_rdk_joint_limits(joints, self._rdk_lower_q, self._rdk_upper_q, label=label)

    def validate_joint_feedback(self, joints, *, label: str) -> np.ndarray:
        return validate_rdk_joint_feedback(joints, self._rdk_lower_q, self._rdk_upper_q, label=label)

    def project_joint_feedback(self, joints, *, label: str) -> np.ndarray:
        """Form an in-bounds reference from validated encoder feedback."""
        q = self.validate_joint_feedback(joints, label=label)
        return np.clip(q, self._rdk_lower_q, self._rdk_upper_q)


def _positive_bound(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = np.full(DOF, float(array))
    array = _vector(array, DOF, name)
    if (array <= 0).any():
        raise ValueError(f"{name} must be positive")
    return array


def _rotation(pose: np.ndarray) -> Rotation:
    quat = pose[[4, 5, 6, 3]]  # RDK WXYZ to scipy XYZW
    if np.linalg.norm(quat) < 1e-8:
        raise ValueError("Invalid RDK pose quaternion")
    return Rotation.from_quat(quat)


def _pose(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    quat = Rotation.from_matrix(rotation).as_quat()
    return np.concatenate((position, quat[[3, 0, 1, 2]]))


def _kinematics_template() -> dict:
    joints = {
        name: {key: float(value) for key, value in zip(_POSE_FIELDS, origin, strict=True)}
        for name, origin in zip(_NAMES, _ORIGINS, strict=True)
    }
    for name in ("joint2", "joint4", "joint6"):
        joints[name]["axis"] = "0 1 0"
    return {"kinematics": joints}


class FlexivRDKKinematics:
    """Use RDK-synced mechanical geometry and return poses in the controller's frame."""

    def __init__(self, model, link: str = "flange", *, tcp_in_flange=None,
                 base_to_rdk_rotation: Rotation | None = None):
        if link != "flange":
            raise ValueError("Calibrated Rizon4s chain must end at flange; pass the active TCP transform separately")
        self._model = model
        self._base_to_rdk = None if base_to_rdk_rotation is None else base_to_rdk_rotation.as_matrix()
        pose = _vector(
            [0, 0, 0, 1, 0, 0, 0] if tcp_in_flange is None else tcp_in_flange,
            7, "flange-to-TCP pose",
        )
        self._tcp_position = pose[:3].copy()
        self._tcp_rotation = _rotation(pose).as_matrix()
        with TemporaryDirectory(prefix="rizon4s_ik_") as tmp:
            path = Path(tmp) / "kinematics.yaml"
            path.write_text(yaml.safe_dump(_kinematics_template(), sort_keys=False))
            count = model.SyncKinematicsYAML(str(path))
            if not DOF <= count <= len(_NAMES):
                raise RuntimeError(f"RDK synchronized {count} kinematic entries, expected 7 or 8")
            joints = yaml.safe_load(path.read_text())["kinematics"]

        values = np.stack([
            _vector([joints[name][field] for field in _POSE_FIELDS], 6, f"{name} calibration")
            for name in _NAMES
        ])
        self._offsets = values[:, :3]
        self._rotations = Rotation.from_euler("xyz", values[:, 3:]).as_matrix()
        joint_axes = []
        for index, name in enumerate(_NAMES[:DOF]):
            axis = joints[name].get("axis", [0, 1, 0] if index % 2 else [0, 0, 1])
            joint_axes.append(_vector(axis.split() if isinstance(axis, str) else axis, 3, f"{name} axis"))
        axes = np.stack(joint_axes)
        if (np.linalg.norm(axes, axis=1) < 1e-8).any():
            raise ValueError("RDK kinematics contains a zero-length joint axis")
        self._axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)

    def _evaluate(self, joints, *, at_tcp: bool) -> tuple[np.ndarray, np.ndarray]:
        q = _vector(joints, DOF, "joint position")
        origins = np.zeros((DOF, 3))
        axes = np.zeros((DOF, 3))
        position = np.zeros(3)
        rotation = np.eye(3)
        joint_rotations = Rotation.from_rotvec(self._axes * q[:, None]).as_matrix()
        for index, (offset, origin_rotation) in enumerate(zip(self._offsets, self._rotations, strict=True)):
            position = position + rotation @ offset
            rotation = rotation @ origin_rotation
            if index < DOF:
                origins[index] = position
                axes[index] = rotation @ self._axes[index]
                rotation = rotation @ joint_rotations[index]
        if at_tcp:
            position = position + rotation @ self._tcp_position
            rotation = rotation @ self._tcp_rotation
        linear = np.cross(axes, position - origins)
        if self._base_to_rdk is not None:
            position = self._base_to_rdk @ position
            rotation = self._base_to_rdk @ rotation
            linear = linear @ self._base_to_rdk.T
            axes = axes @ self._base_to_rdk.T
        return _pose(position, rotation), np.vstack((linear.T, axes.T))

    def evaluate(self, joints) -> tuple[np.ndarray, np.ndarray]:
        """TCP pose in controller coordinates and Jacobian ordered linear, angular."""
        return self._evaluate(joints, at_tcp=True)

    def validate_against_rdk(self, joints, flange_pose, tcp_pose) -> None:
        """Reject calibration or frame mismatches before using the model for motion."""
        flange, jacobian = self._evaluate(joints, at_tcp=False)
        tcp, _ = self.evaluate(joints)
        for name, model_pose, measured_pose in (
            ("flange", flange, flange_pose), ("TCP", tcp, tcp_pose),
        ):
            measured = _vector(measured_pose, 7, f"RDK {name} feedback")
            translation = np.linalg.norm(model_pose[:3] - measured[:3])
            rotation = (_rotation(model_pose) * _rotation(measured).inv()).magnitude()
            if translation > 0.003 or rotation > 0.03:
                raise RuntimeError(
                    f"Calibrated IK {name} disagrees with RDK feedback ({translation:.4f} m, {rotation:.4f} rad)"
                )

        self._model.Update(_vector(joints, DOF, "joint position").tolist(), [0.0] * DOF)
        native = np.asarray(self._model.J("flange"), dtype=float)
        if native.shape != (6, DOF) or not np.isfinite(native).all():
            raise RuntimeError("RDK flange Jacobian has an unexpected shape or nonfinite entries")
        # Native spatial vectors can use either block order. A twist about the
        # world origin and a geometric twist about the flange have identical
        # angular blocks and linear blocks differing by omega cross p_flange.
        for linear, angular in ((native[:3], native[3:]), (native[3:], native[:3])):
            at_flange = linear + np.cross(angular.T, flange[:3]).T
            if any(np.allclose(jacobian, np.vstack((v, angular)), atol=0.01, rtol=0.03)
                   for v in (linear, at_flange)):
                return
        raise RuntimeError("Calibrated IK flange Jacobian disagrees with RDK Model.J")


def _orientation_derivative(rotvec: np.ndarray) -> np.ndarray:
    """Inverse left Jacobian of SO(3) for a spatial orientation residual."""
    x, y, z = rotvec
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    theta = np.linalg.norm(rotvec)
    coefficient = 1 / 12 if theta < 1e-4 else (1 - (theta / 2) / np.tan(theta / 2)) / theta**2
    return np.eye(3) - 0.5 * skew + coefficient * (skew @ skew)


class ConstrainedIK(RDKJointLimits):
    """Warm-start bounded TCP IK with an optional secondary posture task."""

    def __init__(
        self, kinematics, reference_q, lower_q, upper_q, *,
        joint_window_rad=None, max_joint_step_rad=None,
        previous_weight: float = 0.02, reference_weight: float = 0.002,
        position_tolerance_m: float = 0.001, orientation_tolerance_rad: float = 0.015,
        home_nullspace_max_step_rad: float | None = None,
    ):
        super().__init__(lower_q, upper_q)
        self._kinematics = kinematics
        self._step = None if max_joint_step_rad is None else _positive_bound(
            max_joint_step_rad, "per-action joint step",
        )
        self._window = None if joint_window_rad is None else _positive_bound(
            joint_window_rad, "initial joint window",
        ).copy()
        self.reference_q = self.validate_joint_limits(reference_q, label="IK reference q")
        self.lower_q = self._rdk_lower_q.copy()
        self.upper_q = self._rdk_upper_q.copy()
        if self._window is not None:
            self.lower_q = np.maximum(self.lower_q, self.reference_q - self._window)
            self.upper_q = np.minimum(self.upper_q, self.reference_q + self._window)
        if (self.lower_q >= self.upper_q).any():
            raise ValueError("Initial joint window and RDK joint limits have an empty intersection")
        weights = _vector([previous_weight, reference_weight], 2, "IK joint regularization")
        tolerances = _vector([position_tolerance_m, orientation_tolerance_rad], 2, "IK pose tolerance")
        if (weights < 0).any() or (tolerances <= 0).any():
            raise ValueError("IK weights must be nonnegative and pose tolerances must be positive")
        if home_nullspace_max_step_rad is not None and (
            not np.isfinite(home_nullspace_max_step_rad) or home_nullspace_max_step_rad < 0
        ):
            raise ValueError("IK Home null-space step must be finite and nonnegative")
        self._previous_weight, self._reference_weight = weights
        self._position_tol, self._orientation_tol = tolerances
        self._home_nullspace_step = home_nullspace_max_step_rad

    def with_reference(self, reference_q) -> ConstrainedIK:
        """Copy the solver with a new reference posture."""
        return ConstrainedIK(
            self._kinematics, reference_q, self._rdk_lower_q, self._rdk_upper_q,
            joint_window_rad=self._window, max_joint_step_rad=self._step,
            previous_weight=self._previous_weight, reference_weight=self._reference_weight,
            position_tolerance_m=self._position_tol, orientation_tolerance_rad=self._orientation_tol,
            home_nullspace_max_step_rad=self._home_nullspace_step,
        )

    def validate_seed(self, joints, *, label: str = "IK seed") -> np.ndarray:
        if self._window is None:
            return self.validate_joint_limits(joints, label=label)
        q = _vector(joints, DOF, label)
        _check_joint_bounds(
            q, self.lower_q, self.upper_q, label, "the initial posture window or RDK joint limits",
        )
        return np.clip(q, self.lower_q, self.upper_q)

    def pose(self, joints) -> np.ndarray:
        pose, _ = self._kinematics.evaluate(_vector(joints, DOF, "joint position"))
        return _vector(pose, 7, "IK model pose")

    def solve(self, target_pose, previous_q, *, try_linear_step: bool = False) -> np.ndarray | None:
        """Return a bounded IK solution only if the Cartesian target is achieved."""
        target = _vector(target_pose, 7, "desired RDK TCP pose")
        target_inv = _rotation(target).inv()
        previous = self.validate_seed(previous_q)
        lower, upper = self.lower_q, self.upper_q
        if self._step is not None:
            lower = np.maximum(lower, previous - self._step)
            upper = np.minimum(upper, previous + self._step)

        # Scale an angular residual by an effective lever arm to express it in meters.
        orientation_scale = 0.18
        # Legacy recordings used a mixed objective. The new solver applies the
        # Home preference only after the primary TCP solve.
        reference_weight = self._reference_weight if self._home_nullspace_step is None else 0.0
        regularization_jacobian = np.vstack((
            self._previous_weight * np.eye(DOF),
            reference_weight * np.eye(DOF),
        ))
        last_q = last_residual = last_jacobian = None

        def evaluate(q):
            nonlocal last_q, last_residual, last_jacobian
            if last_q is None or not np.array_equal(last_q, q):
                pose, jacobian = self._kinematics.evaluate(q)
                pose = _vector(pose, 7, "IK model pose")
                jacobian = np.asarray(jacobian, dtype=float)
                if jacobian.shape != (6, DOF) or not np.isfinite(jacobian).all():
                    raise ValueError("IK model requires a finite 6-by-7 spatial Jacobian")
                rotvec = (_rotation(pose) * target_inv).as_rotvec()
                last_residual = np.concatenate((
                    pose[:3] - target[:3],
                    orientation_scale * rotvec,
                    self._previous_weight * (q - previous),
                    reference_weight * (q - self.reference_q),
                ))
                last_jacobian = np.vstack((
                    jacobian[:3],
                    orientation_scale * (_orientation_derivative(rotvec) @ jacobian[3:]),
                    regularization_jacobian,
                ))
                last_q = q.copy()
            return last_residual, last_jacobian

        # An exact hold should not move redundant joints towards the reference.
        initial_error, initial_jacobian = evaluate(previous)
        if np.linalg.norm(initial_error[:6]) < 1e-10:
            return previous.copy()

        def within_pose_tolerance(error):
            return (np.linalg.norm(error[:3]) <= self._position_tol
                    and np.linalg.norm(error[3:6]) <= orientation_scale * self._orientation_tol)

        def prefer_home(candidate):
            if not self._home_nullspace_step:
                return candidate
            _, jacobian = evaluate(candidate)
            # A well-conditioned full TCP task has one redundant direction.
            _, singular_values, right_vectors = np.linalg.svd(jacobian[:6], full_matrices=True)
            if singular_values[-1] <= 1e-4 * singular_values[0]:
                return candidate
            axis = right_vectors[-1]
            projection = float(axis @ (self.reference_q - candidate))
            direction = np.copysign(1.0, projection) * axis
            moving = np.abs(direction) > 1e-12
            room = np.where(direction > 0, upper - candidate, candidate - lower)
            limit_step = float(np.min(room[moving] / np.abs(direction[moving])))
            step = min(abs(projection), self._home_nullspace_step, limit_step)
            if step <= 1e-9:
                return candidate
            # The null space is local. Recheck nonlinear FK after a finite step.
            for fraction in (1.0, 0.5, 0.25):
                trial = np.clip(candidate + fraction * step * direction, lower, upper)
                if within_pose_tolerance(evaluate(trial)[0]):
                    return trial
            return candidate

        if try_linear_step:
            # For small TCP increments, one regularized Jacobian step often
            # suffices. Verify the nonlinear FK and every bound before accepting.
            joint_step, *_ = np.linalg.lstsq(initial_jacobian, -initial_error, rcond=None)
            candidate = previous + joint_step
            if np.all((lower <= candidate) & (candidate <= upper)):
                error, _ = evaluate(candidate)
                if within_pose_tolerance(error) and np.linalg.norm(error[:6]) < np.linalg.norm(initial_error[:6]):
                    return prefer_home(candidate)

        def fit(seed, *, pose_only=False):
            rows = slice(6) if pose_only else slice(None)
            result = least_squares(
                lambda q: evaluate(q)[0][rows], seed, jac=lambda q: evaluate(q)[1][rows],
                bounds=(lower, upper), max_nfev=20, ftol=1e-8, xtol=1e-8, gtol=1e-9,
                tr_solver="lsmr" if pose_only else "exact",
            )
            return np.clip(result.x, lower, upper)

        candidate = fit(previous)
        if within_pose_tolerance(evaluate(candidate)[0]):
            return prefer_home(candidate)
        if self._window is None and self._step is None:
            # Posture regularization can trade away TCP accuracy even at a reachable goal.
            # Refine that nearby solution against the same TCP goal and physical joint bounds.
            candidate = fit(candidate, pose_only=True)
            if within_pose_tolerance(evaluate(candidate)[0]):
                return prefer_home(candidate)
        return None
