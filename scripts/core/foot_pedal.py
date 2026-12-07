"""Dedicated Linux input-event reader for the recording foot pedal."""

from __future__ import annotations

import os
import struct
import sys
from typing import Literal, NoReturn


DEFAULT_FOOT_PEDAL_PATH = "/dev/input/by-id/usb-PCsensor_FootSwitch-event-kbd"
_EVENT = struct.Struct("@llHHi")  # struct input_event: timeval, type, code, value
_EV_SYN, _EV_KEY, _SYN_DROPPED = 0, 1, 3
_KEY_SPACE, _KEY_LEFT, _KEY_RIGHT = 57, 105, 106
_PEDAL_KEYS = (_KEY_SPACE, _KEY_LEFT, _KEY_RIGHT)
_KEY_BYTES = max(_PEDAL_KEYS) // 8 + 1
_EVIOCGKEY = (2 << 30) | (_KEY_BYTES << 16) | (ord("E") << 8) | 0x18


class FootPedal:
    """Hold Space to enable motion, press Right to save or Left to discard."""

    def __init__(self, path: str | os.PathLike[str] = DEFAULT_FOOT_PEDAL_PATH):
        self.path = os.fspath(path)
        self._fd: int | None = None
        self._pressed: set[int] = set()
        self._generation = 0
        self._space_release_required = True

    @property
    def enabled(self) -> bool:
        return (
            self._fd is not None
            and not self._space_release_required
            and _KEY_SPACE in self._pressed
        )

    @property
    def generation(self) -> int:
        """Advance on each fresh Space press that enables motion."""
        return self._generation

    def __enter__(self) -> FootPedal:
        if sys.platform != "linux":
            raise RuntimeError("The recording foot pedal requires a Linux input-event device")
        if self._fd is not None:
            raise RuntimeError("The recording foot pedal is already open")
        try:
            self._fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError as exc:
            self._fail(f"could not open input device: {exc}", exc)
        try:
            self.require_release()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        fd, self._fd = self._fd, None
        self._pressed.clear()
        self._space_release_required = True
        if fd is not None:
            os.close(fd)

    def _fail(self, reason: str, cause: OSError | None = None) -> NoReturn:
        self.close()
        raise RuntimeError(f"Foot pedal {self.path}: {reason}") from cause

    def _events(self, *, resync: bool = False):
        fd = self._fd
        if fd is None:
            raise RuntimeError("The recording foot pedal is closed")
        while True:
            try:
                data = os.read(fd, _EVENT.size * 32)
            except BlockingIOError:
                return
            except OSError as exc:
                self._fail(f"input read failed: {exc}", exc)
            if not data:
                self._fail("input device disconnected")
            if len(data) % _EVENT.size:
                self._fail("received an incomplete input event")
            for _, _, event_type, code, value in _EVENT.iter_unpack(data):
                if event_type == _EV_SYN and code == _SYN_DROPPED and not resync:
                    self._fail("lost input events (SYN_DROPPED)")
                if event_type == _EV_KEY and code in _PEDAL_KEYS:
                    yield code, value

    def require_release(self) -> None:
        """Drop queued actions and require a fresh Space press after this boundary."""
        import fcntl

        self._pressed.clear()
        self._space_release_required = True
        # Home can outlast the input queue when a pedal is held down.
        # Ignore its old edges here and recover the kernel's current key state.
        for _ in self._events(resync=True):
            pass

        keys = bytearray(_KEY_BYTES)
        try:
            fcntl.ioctl(self._fd, _EVIOCGKEY, keys)
        except OSError as exc:
            self._fail(f"could not read current key state: {exc}", exc)
        self._pressed.update(code for code in _PEDAL_KEYS if keys[code // 8] & (1 << (code % 8)))
        self._space_release_required = _KEY_SPACE in self._pressed

    def poll(self) -> Literal["save", "discard"] | None:
        """Drain pending input, coalescing button edges with discard priority."""
        action = None
        for code, value in self._events():
            if value == 0:
                self._pressed.discard(code)
                if code == _KEY_SPACE:
                    self._space_release_required = False
            elif value == 1 and code not in self._pressed:
                self._pressed.add(code)
                if code == _KEY_SPACE and not self._space_release_required:
                    self._generation += 1
                elif code == _KEY_LEFT:
                    action = "discard"
                elif code == _KEY_RIGHT and action is None:
                    action = "save"
        return action
