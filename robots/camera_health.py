"""Fail closed on camera read errors or missing fresh frames during recording.

Freshness uses successful SDK reads, not pixel differences: a stationary scene
is valid. A latched fault is cleared only by constructing a new connection.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


class CameraStreamError(RuntimeError):
    """A required camera cannot supply valid fresh observations."""


class CameraFrameBuffer:
    def __init__(self, timeout_sec: float = 0.5):
        if not np.isfinite(timeout_sec) or timeout_sec <= 0:
            raise ValueError("camera_frame_timeout_sec must be finite and positive")
        self.timeout_sec = float(timeout_sec)
        self._condition = threading.Condition()
        self._frames: dict[str, tuple[np.ndarray, float, int]] = {}
        self._consumed: dict[str, int] = {}
        self._error: CameraStreamError | None = None
        self._closed = False

    def fail(self, name: str, cause: Exception | str) -> None:
        with self._condition:
            if self._error is None:
                self._error = CameraStreamError(
                    f"Camera {name}: {cause}. Recording stopped; discard the current "
                    "unsaved episode. Check the camera/USB connection and restart recording."
                )
            self._condition.notify_all()

    def publish(self, name: str, frame: Any) -> None:
        try:
            frame = np.asarray(frame)
            if frame.size == 0 or frame.ndim != 3:
                raise ValueError("empty or invalid image returned by camera")
            # Some SDKs reuse their receive buffers after the next read.
            frame = frame.copy()
        except Exception as exc:
            self.fail(name, exc)
            return
        with self._condition:
            if self._error is not None or self._closed:
                return
            previous = self._frames.get(name)
            self._frames[name] = (frame, time.monotonic(), previous[2] + 1 if previous else 1)
            self._condition.notify_all()

    def _raise_fault(self) -> None:
        if self._error is not None:
            raise self._error
        if self._closed:
            raise CameraStreamError("Camera connection closed; recording stopped")

    def check(self, names: Iterable[str]) -> None:
        """Check the live connection before sending an action or saving an episode."""
        with self._condition:
            self._raise_fault()
            now = time.monotonic()
            for name in names:
                current = self._frames.get(name)
                if current is None or now - current[1] > self.timeout_sec:
                    self.fail(name, f"no fresh frame within {self.timeout_sec:g} s")
                    self._raise_fault()

    def take(self, names: Iterable[str]) -> dict[str, np.ndarray]:
        """Wait for a new read from EVERY camera; never reuse a consumed frame."""
        names = tuple(names)
        if not names:
            return {}
        deadline = time.monotonic() + self.timeout_sec
        with self._condition:
            while True:
                self._raise_fault()
                now = time.monotonic()
                waiting, stale = [], []
                for name in names:
                    current = self._frames.get(name)
                    if current is not None and now - current[1] > self.timeout_sec:
                        stale.append(name)
                    if current is None or current[2] <= self._consumed.get(name, 0):
                        waiting.append(name)
                if stale:
                    self.fail(", ".join(waiting or stale),
                              f"no fresh frame within {self.timeout_sec:g} s")
                    self._raise_fault()
                if not waiting:
                    self._consumed.update({name: self._frames[name][2] for name in names})
                    return {name: self._frames[name][0] for name in names}
                remaining = deadline - now
                if remaining <= 0:
                    self.fail(", ".join(waiting), f"no new frame within {self.timeout_sec:g} s")
                    self._raise_fault()
                self._condition.wait(remaining)

    def capture(self, cameras: Mapping[str, Any], **read_kwargs: Any) -> dict[str, np.ndarray]:
        """Synchronous adapters use the same latched failure policy."""
        with self._condition:
            self._raise_fault()
        for name, camera in cameras.items():
            try:
                self.publish(name, camera.read(**read_kwargs))
            except Exception as exc:
                self.fail(name, exc)
            with self._condition:
                self._raise_fault()
        return self.take(cameras)

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


def check_camera_health(robot: Any) -> None:
    """Optional hook for third-party adapters without local cameras."""
    check = getattr(robot, "check_camera_health", None)
    if check is not None:
        check()
