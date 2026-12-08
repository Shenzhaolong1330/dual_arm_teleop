"""Validate commanded and measured Flexiv RDK joint positions."""

import numpy as np


DOF = 7
# The link-side encoder can read just past an RDK software command limit at rest.
_RDK_FEEDBACK_LIMIT_TOL_RAD = 2e-5


def _vector(value, size: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must have {size} finite entries")
    return array


class JointLimitError(ValueError):
    """A joint position exceeds a checked position bound."""


def _check_joint_bounds(q, lower_q, upper_q, label: str, *, tolerance_rad: float) -> None:
    excess = np.maximum(lower_q - q, q - upper_q)
    outside = np.flatnonzero(excess > tolerance_rad)
    if outside.size:
        details = ", ".join(
            f"J{i + 1}={q[i]:.6f} rad, range [{lower_q[i]:.6f}, {upper_q[i]:.6f}], "
            f"excess {excess[i]:.6g} rad"
            for i in outside
        )
        raise JointLimitError(f"{label} is outside the RDK joint limits: {details}")


class RDKJointLimits:
    """Controller joint bounds for native motion."""

    def __init__(self, lower_q: np.ndarray, upper_q: np.ndarray):
        self._rdk_lower_q = _vector(lower_q, DOF, "RDK q_min").copy()
        self._rdk_upper_q = _vector(upper_q, DOF, "RDK q_max").copy()
        if np.any(self._rdk_lower_q >= self._rdk_upper_q):
            raise ValueError("RDK joint limits must have q_min < q_max for every joint")

    def validate_joint_limits(self, joints, *, label: str = "Joint position") -> np.ndarray:
        q = _vector(joints, DOF, label)
        _check_joint_bounds(q, self._rdk_lower_q, self._rdk_upper_q, label, tolerance_rad=1e-9)
        return np.clip(q, self._rdk_lower_q, self._rdk_upper_q)

    def validate_joint_feedback(self, joints, *, label: str) -> np.ndarray:
        q = _vector(joints, DOF, label)
        _check_joint_bounds(q, self._rdk_lower_q, self._rdk_upper_q, label, tolerance_rad=_RDK_FEEDBACK_LIMIT_TOL_RAD)
        return q

    def project_joint_feedback(self, joints, *, label: str) -> np.ndarray:
        """Form an in-bounds reference from validated encoder feedback."""
        q = self.validate_joint_feedback(joints, label=label)
        return np.clip(q, self._rdk_lower_q, self._rdk_upper_q)
