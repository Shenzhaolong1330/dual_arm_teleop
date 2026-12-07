"""Read tracking-space grip poses without reusing stale Quest packets."""

import logging
import socket
import threading
from time import monotonic

import numpy as np

from .grip_fusion import WristGripTracker
from .oculus_reader.oculus_reader import OculusReader


logger = logging.getLogger(__name__)


def valid_controller_pose(transform) -> bool:
    if (not isinstance(transform, np.ndarray) or transform.shape != (4, 4)
            or transform.dtype.kind not in "fiu" or not np.isfinite(transform).all()):
        return False
    rotation = transform[:3, :3]
    return bool(
        np.allclose(transform[3], (0., 0., 0., 1.), atol=1e-3, rtol=0.)
        and np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3, rtol=0.)
        and np.linalg.det(rotation) > 0.
    )


def _native_frame_id(buttons):
    values = []
    for key in ("trackingSession", "recenterCount", "frameTimeUs"):
        field = buttons.get(key)
        if not isinstance(field, tuple) or len(field) != 1:
            return None
        value = field[0]
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0 or not float(value).is_integer():
            return None
        values.append(int(value))
    return tuple(values)


class TrackingSpaceOculusReader(OculusReader):
    """Read grip poses from the station producer with tracking validity checks."""

    max_packet_age_s = 0.25

    def __init__(self, ip_address, *, optical_fallback=False):
        self._received_at = None
        self._epochs = {"l": 0, "r": 0}
        self._touch_tracking = {"l": None, "r": None}
        self._ready = threading.Event()
        self._compatible_source = None
        self._recenter_count = None
        self._connection = None
        self._stop_stream = threading.Event()
        self._optical_fallback = optical_fallback
        self._trackers = {side: WristGripTracker() for side in ("l", "r")}
        self._frame_id = None
        self._published_frame_id = None
        self._clock_offset = None
        self._optical_supported = False
        package = "com.rail.oculus.teleop.multimodal" if optical_fallback else "com.rail.oculus.teleop"
        super().__init__(ip_address=ip_address, APK_name=package, run=False)
        if optical_fallback:
            self.tag = "QuestTouchOptical"
        self.run()

    def install(self, *args, **kwargs):
        # The upstream auto-installer ships the head-relative APK.
        if not self.device.is_installed(self.APK_name):
            raise RuntimeError(f"Install the station Quest reader package {self.APK_name} before recording.")

    def run(self):
        self._stop_stream.clear()
        self.running = True
        activity = "android.app.NativeActivity" if self._optical_fallback else "com.rail.oculus.teleop.MainActivity"
        component = f"{self.APK_name}/{activity}"
        self.device.shell(f"am start -n {component} -a android.intent.action.MAIN -c android.intent.category.LAUNCHER",
                          timeout=8.0)
        self.thread = threading.Thread(
            target=self._read_tracking_stream,
            name="quest-tracking-reader", daemon=True,
        )
        self.thread.start()

    def _read_tracking_stream(self):
        command = f"logcat -T 1 -s {self.tag}:I"
        while not self._stop_stream.is_set():
            try:
                self.device.shell(command, self.read_logcat_by_line, timeout=8.0)
            except (OSError, RuntimeError):
                logger.debug("Quest tracking stream unavailable", exc_info=True)
            self._stop_stream.wait(0.25)

    def wait_for_tracking(self, timeout_s=8.0):
        if self._ready.wait(timeout_s):
            status = self.get_tracking_status()
            if any(status[side]["touch_tracked"] for side in ("l", "r")):
                return
        if self._optical_fallback:
            raise RuntimeError(self._multimodal_startup_message())
        if self._compatible_source is False:
            raise RuntimeError("Quest reader protocol mismatch. Install the station tracking-space APK "
                               "that reports trackingGripProtocol 2 and valid lg/rg grip poses.")
        if self._compatible_source is True and self._received_at is not None:
            if monotonic() - self._received_at <= self.max_packet_age_s:
                _, buttons, _ = self.get_tracking_frame()
                devices = [name for key, name in (("lRemote", "left"), ("rRemote", "right")) if key in buttons]
                detail = ("Detected Touch devices on the " + " and ".join(devices) + "."
                          if devices else "No Touch device reported by the headset.")
                raise RuntimeError("Quest tracking stream is live, but no tracked Touch controller grip is "
                                   f"ready. {detail} Wake the controllers and keep them in view of the headset.")
        raise RuntimeError("No fresh Quest Touch poses received. Wake both controllers, confirm "
                           "Switch to Controllers if shown in the headset, and check the USB/ADB connection.")

    def _multimodal_startup_message(self):
        with self._lock:
            if self._compatible_source is False:
                return (f"Quest reader protocol mismatch. Install {self.APK_name}, which sends "
                        "trackingGripProtocol 2, opticalFallbackProtocol and timestamped grip samples.")
            if (self._published_frame_id is None or self._received_at is None
                    or monotonic() - self._received_at > self.max_packet_age_s):
                return ("No fresh Quest multimodal frames received. Check the headset app, "
                        "headset wake state and USB/ADB connection.")
            if self.last_buttons.get("focused") == (0.0,):
                return ("Quest multimodal stream is live. Bring the Quest Touch + Optical reader "
                        "to the foreground in the headset to resume tracking.")
            if any(tracker.touch_tracked for tracker in self._trackers.values()):
                return "Quest multimodal stream is live. Waiting for consecutive fresh physical Touch grip samples."
            detached = [name for side, name in (("l", "left"), ("r", "right"))
                        if self.last_buttons.get(side + "Detached") == (1.0,)]
            detail = (" The runtime reports detached controllers on the " + " and ".join(detached) + "."
                      if detached else "")
            if self._optical_supported:
                return ("Quest multimodal stream is live, but no tracked physical Touch grip is ready."
                        + detail + " Wrist registration needs both sources together. Wake and hold the "
                        "controllers and keep each controller and its wrist in view of the headset.")
            return ("Quest multimodal stream is live in Touch-only mode, but no physical grip is tracked."
                    + detail + " Wake and hold the controllers and keep them in view of the headset.")

    def _report_touch_tracking(self, grips, buttons):
        for side, name in (("l", "left"), ("r", "right")):
            tracked = side in grips
            previous = self._touch_tracking[side]
            remote = buttons.get(side + "Remote")
            if tracked == previous or (previous is None and not tracked and remote is None):
                continue
            self._touch_tracking[side] = tracked
            if tracked:
                if previous is not None:
                    logger.info("Quest %s Touch grip tracking recovered.", name)
                continue
            detail = (f" (trackingStatus={remote[2]:g}, inputReady={remote[3]:g})"
                      if isinstance(remote, tuple) and len(remote) == 5 else "")
            logger.warning("Quest %s Touch grip unavailable%s. Holding that arm target.", name, detail)

    def _store_packet(self, transforms, buttons, now):
        transforms = transforms or {}
        buttons = buttons or {}
        compatible = buttons.get("trackingGripProtocol") == (2.0,)
        frame_id = None
        if self._optical_fallback:
            frame_id = _native_frame_id(buttons)
            compatible = compatible and frame_id is not None and buttons.get("opticalFallbackProtocol") in (
                (0.0,), (1.0,),
            )
        identifiable = bool(transforms or buttons)
        if not compatible:
            # Earlier senders can emit both valid-looking grip matrices and runtime
            # placeholder poses on tracking loss. Neither may control this station.
            transforms, buttons = {}, {}
        elif self._optical_fallback and buttons.get("focused") == (0.0,):
            transforms = {}
        grips = {side: transforms[side + "g"] for side in ("l", "r")
                 if valid_controller_pose(transforms.get(side + "g"))}
        optical_supported = self._optical_fallback and buttons.get("opticalFallbackProtocol") == (1.0,)
        wrists = {side: transforms[side + "w"] for side in ("l", "r")
                  if optical_supported and valid_controller_pose(transforms.get(side + "w"))}
        with self._lock:
            if identifiable:
                if not compatible and self._compatible_source is True:
                    logger.warning("Quest reader protocol changed. Holding both arm targets.")
                self._compatible_source = compatible
            fresh = self._received_at is not None and now - self._received_at <= self.max_packet_age_s
            if self._optical_fallback and compatible:
                last = self._frame_id
                device_time = frame_id[2] * 1e-6
                if last is None or frame_id[0] != last[0]:
                    if last is not None and fresh and frame_id[0] < last[0]:
                        return  # Tail of an older session.
                    fresh = False
                    self._clock_offset = now - device_time
                else:
                    elapsed = (frame_id[2] - last[2]) * 1e-6
                    if elapsed <= 0:
                        return  # Repeated or out-of-order native frames do not refresh feedback.
                    fresh = fresh and elapsed <= self.max_packet_age_s
                    # Track the lowest observed transport latency, allowing for clock skew.
                    self._clock_offset = min(now - device_time, self._clock_offset + 0.001 * elapsed)
                self._frame_id = frame_id
                if now - device_time - self._clock_offset > self.max_packet_age_s:
                    self.last_transforms = {}
                    self.last_buttons = {}
                    self._ready.clear()
                    self._received_at = None
                    self._published_frame_id = None
                    return
            recenter = buttons.get("recenterCount")
            if recenter is not None:
                if self._recenter_count is not None and recenter != self._recenter_count:
                    fresh = False
                self._recenter_count = recenter
            if compatible and not self._optical_fallback:
                self._report_touch_tracking(grips, buttons)
            poses = {}
            for side in ("l", "r"):
                pose = grips.get(side)
                reset = False
                if self._optical_fallback:
                    if not fresh or not compatible or (self._optical_supported and not optical_supported):
                        reset = self._trackers[side].source == "optical"
                        self._trackers[side] = WristGripTracker()
                    detached = buttons.get(side + "Detached")
                    detached = bool(detached[0]) if detached in ((0.0,), (1.0,)) else None
                    pose, reference_changed = self._trackers[side].update(
                        pose, wrists.get(side), frame_id[2] * 1e-6 if compatible else now, detached,
                    )
                    reset = reset or reference_changed
                if pose is None:
                    continue
                poses[side] = pose
                if not fresh or reset or side not in self.last_transforms:
                    self._epochs[side] += 1
            # Startup requires consecutive packets with valid physical tracking.
            if grips and self.last_transforms and fresh:
                self._ready.set()
            else:
                self._ready.clear()
            self.last_transforms = poses
            self.last_buttons = buttons
            self._received_at = now
            self._published_frame_id = frame_id if compatible else None
            self._optical_supported = optical_supported

    def read_logcat_by_line(self, connection):
        with self._lock:
            if self._stop_stream.is_set():
                connection.close()
                return
            self._connection = connection
        first_packet = True
        receiving = False
        try:
            with connection.socket.makefile("rb") as lines:
                while self.running:
                    line = lines.readline()
                    if not line:
                        break
                    _, separator, data = line.decode("utf-8", errors="replace").strip().partition(f"{self.tag}: ")
                    if separator:
                        if first_packet:
                            # logcat -T 1 can replay the prior stream's last pose.
                            first_packet = False
                            continue
                        try:
                            poses, buttons = self.process_data(data)
                        except (ValueError, IndexError):
                            poses, buttons = {}, {}
                        self._store_packet(poses, buttons, monotonic())
                        receiving = receiving or bool(poses or buttons)
        finally:
            with self._lock:
                self._connection = None
                self.last_transforms = {}
                self.last_buttons = {}
                self._ready.clear()
                self._received_at = None
                self._frame_id = None
                self._published_frame_id = None
            connection.close()
            if receiving and not self._stop_stream.is_set():
                logger.warning("Quest tracking stream interrupted. Reconnecting.")

    def get_tracking_frame(self):
        with self._lock:
            if self._received_at is None or monotonic() - self._received_at > self.max_packet_age_s:
                return {}, {}, dict(self._epochs)
            return self.last_transforms, self.last_buttons, dict(self._epochs)

    def get_tracking_status(self):
        """Report source validity separately from the pose routed to each arm."""
        with self._lock:
            fresh = (bool(self.last_buttons) and self._received_at is not None
                     and monotonic() - self._received_at <= self.max_packet_age_s)
            status = {"received_at": self._received_at if fresh else None,
                      "frame_id": self._published_frame_id if fresh else None,
                      "optical_supported": fresh and self._optical_supported}
            for side, tracker in self._trackers.items():
                active = fresh and side in self.last_transforms
                status[side] = {
                    "source": (tracker.source if self._optical_fallback else "touch") if active else "hold",
                    "touch_tracked": fresh and (tracker.touch_tracked if self._optical_fallback else active),
                    "wrist_tracked": fresh and self._optical_fallback and tracker.wrist_tracked,
                    "calibrated": fresh and self._optical_fallback and tracker.calibrated,
                }
            return status

    def stop(self):
        self.running = False
        self._stop_stream.set()
        if getattr(self, "_connection", None) is not None:
            with self._lock:
                if self._connection is not None:
                    try:
                        self._connection.socket.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
        thread = getattr(self, "thread", None)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
