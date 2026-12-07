"""Reconstruct a missing Touch grip from a recently observed, co-moving optical wrist."""

import numpy as np
from scipy.spatial.transform import Rotation


def _relative_pose(reference, pose):
    relative = np.eye(4)
    rotation = reference[:3, :3].T
    relative[:3, :3] = rotation @ pose[:3, :3]
    relative[:3, 3] = rotation @ (pose[:3, 3] - reference[:3, 3])
    return relative


def _angle_between(left, right):
    return Rotation.from_matrix(left[:3, :3].T @ right[:3, :3]).magnitude()


def _pose_agrees(left, right):
    # This tolerance tests the agreement of *two independently measured* grip
    # poses. It is never applied to individual hand movements or commands.
    return (np.linalg.norm(left[:3, 3] - right[:3, 3]) <= 0.006
            and _angle_between(left, right) <= np.deg2rad(5.0))


def _pose_offset(source, aligned):
    return (aligned[:3, 3] - source[:3, 3],
            Rotation.from_matrix(source[:3, :3].T @ aligned[:3, :3]).as_rotvec())


def _apply_offset(pose, offset, fraction=1.0):
    result = pose.copy()
    result[:3, 3] += fraction * offset[0]
    result[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(fraction * offset[1]).as_matrix()
    return result


class WristGripTracker:
    """One side only; inputs are trusted, synchronous poses in the same room frame."""

    # Require distinct samples, real co-motion and a stable relative pose before
    # trusting an optical wrist. These checks do not delay physical Touch input.
    max_pair_gap_s = 0.10
    min_pair_count = 8
    min_pair_duration_s = 0.18
    min_pair_translation_m = 0.015
    min_pair_rotation_rad = np.deg2rad(10.0)

    def __init__(self):
        self.source = "hold"
        self.touch_tracked = False
        self.wrist_tracked = False
        self.calibrated = False
        self._wrist_from_grip = None  # T_wrist_grip, applied as T_room_wrist @ T_wrist_grip.
        self._pair_count = 0
        self._first_pair = None
        self._last_pair_time = None
        self._detached = None
        self._bridge_transform = None
        self._last_output = None

    def _forget_registration(self):
        self._wrist_from_grip = None
        self.calibrated = False
        self._pair_count = 0
        self._first_pair = None
        self._last_pair_time = None
        self._bridge_transform = None

    def _observe_pair(self, wrist, grip, now):
        relative = _relative_pose(wrist, grip)
        stable = (self._wrist_from_grip is not None and _pose_agrees(self._wrist_from_grip, relative))
        if stable and not self.calibrated:
            stable = (now - self._last_pair_time <= self.max_pair_gap_s
                      and _pose_agrees(self._first_pair[3], relative))
        if not stable:
            self._forget_registration()
            self._first_pair = (now, wrist.copy(), grip.copy(), relative)
            self._wrist_from_grip = relative
            self._pair_count = 1
        elif not self.calibrated:
            self._pair_count += 1
            self._wrist_from_grip = _apply_offset(
                self._wrist_from_grip, _pose_offset(self._wrist_from_grip, relative), 1.0 / self._pair_count,
            )
            start, wrist0, grip0, _ = self._first_pair
            if self._pair_count >= self.min_pair_count and now - start >= self.min_pair_duration_s:
                translation = min(np.linalg.norm(wrist[:3, 3] - wrist0[:3, 3]),
                                  np.linalg.norm(grip[:3, 3] - grip0[:3, 3]))
                rotation = min(_angle_between(wrist, wrist0), _angle_between(grip, grip0))
                self.calibrated = (translation >= self.min_pair_translation_m
                                   or rotation >= self.min_pair_rotation_rad)
        self._last_pair_time = now

    def update(self, grip, wrist, now, detached=None):
        """Return (published pose, discontinuity that needs a new motion reference)."""
        self.touch_tracked = grip is not None
        self.wrist_tracked = wrist is not None
        reset_reference = False
        if detached is not None:
            if (self._detached is not None and self._detached != detached) or (detached and self.source == "optical"):
                self._forget_registration()
                reset_reference = True
            self._detached = detached
        if self._detached is True:
            # A detached controller is still valid as a physical grip, but the
            # runtime no longer associates it with this optical hand.
            self._forget_registration()
            wrist = None

        if grip is not None:
            if self.source == "optical" and self._bridge_transform is not None:
                continued = self._last_output if wrist is None else wrist @ self._bridge_transform
                # Use a fresh motion reference for any difference between sources.
                if not np.allclose(continued, grip, rtol=0.0, atol=1e-7):
                    reset_reference = True
                if not _pose_agrees(continued, grip):
                    self._forget_registration()

            if wrist is not None:
                self._observe_pair(wrist, grip, now)
            output = grip
            if wrist is not None and self.calibrated:
                # Keep the last published grip rigidly attached to the wrist estimate.
                self._bridge_transform = _relative_pose(wrist, grip)
            else:
                # Touch may already have published motion since the last wrist sample.
                # Switching to optical requires alignment with the last driven frame.
                self._bridge_transform = None
            self.source = "touch"
        elif (wrist is not None and self._bridge_transform is not None and self.calibrated
              and (self.source == "optical" or now - self._last_pair_time <= self.max_pair_gap_s)):
            if self.source == "touch":
                # The first wrist-only sample establishes the optical motion reference.
                output = self._last_output
                self._bridge_transform = _relative_pose(wrist, output)
                reset_reference = True
            else:
                output = wrist @ self._bridge_transform
            self.source = "optical"
        else:
            self._forget_registration()
            self.source = "hold"
            output = None

        self._last_output = output
        return output, reset_reference
