"""Exercise sensor registration and source handoffs in the actual Quest packet reader."""

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from teleoperators.oculus_teleoperator.oculus import tracking_reader


def pose(x=0.0, angle=0.0):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("z", angle).as_matrix()
    matrix[0, 3] = x
    return matrix


WRIST_FROM_GRIP = pose(0.073, 0.41)


@pytest.fixture
def stream(monkeypatch):
    time = [100.0]
    monkeypatch.setattr(tracking_reader, "monotonic", lambda: time[0])
    cls = tracking_reader.TrackingSpaceOculusReader
    with patch.object(cls, "get_device"), patch.object(cls, "run"):
        reader = cls(None, optical_fallback=True)

    def packet(poses, *, dt=1/72, session=1, recenter=0, optical=1, device_time=None, **buttons):
        time[0] += dt
        fields = dict(trackingGripProtocol=(2.0,), opticalFallbackProtocol=(float(optical),),
                      trackingSession=(session,), recenterCount=(recenter,),
                      frameTimeUs=(round(time[0] * 1e6) if device_time is None else device_time,))
        reader._store_packet(poses, {**fields, **buttons}, time[0])
        return reader.get_tracking_frame()[0]

    return reader, packet, time


def calibrate(stream, side="l", detached=None):
    reader, packet, _ = stream
    flags = {} if detached is None else {side + "Detached": (float(detached),)}
    for i in range(22):
        wrist = pose(i * 0.0012, i * 0.004)
        grip = wrist @ WRIST_FROM_GRIP
        output = packet({side + "w": wrist, side + "g": grip}, **flags)
        np.testing.assert_equal(output[side], grip)
    assert reader.get_tracking_status()[side]["calibrated"]
    return wrist


def test_fallback_registers_same_side_and_preserves_micromotions(stream):
    reader, packet, _ = stream
    wrist = calibrate(stream)
    before = reader.get_tracking_frame()
    np.testing.assert_array_equal(packet({"lw": wrist})["l"], before[0]["l"])
    optical_epochs = {**before[2], "l": before[2]["l"] + 1}
    assert reader.get_tracking_frame()[2] == optical_epochs
    moved = wrist.copy()
    moved[0, 3] += 0.00025
    moved[:3, :3] = Rotation.from_rotvec([0.001, -0.002, 0.001]).as_matrix() @ wrist[:3, :3]
    for _ in range(24):
        poses = packet({"lw": moved, "rw": moved, "l": pose(0.5), "r": pose(-0.5)})
        np.testing.assert_allclose(poses["l"], moved @ WRIST_FROM_GRIP, atol=1e-12)
        assert "r" not in poses
    assert reader.get_tracking_frame()[2] == optical_epochs
    status = reader.get_tracking_status()
    assert status["l"] == {"source": "optical", "calibrated": True, "touch_tracked": False, "wrist_tracked": True}
    assert status["r"]["source"] == "hold"
    # A cross-sensor error changes the pose origin, even within the agreement tolerance.
    touch = moved @ WRIST_FROM_GRIP
    touch[1, 3] += 0.003
    np.testing.assert_array_equal(packet({"lw": moved, "lg": touch})["l"], touch)
    epochs = reader.get_tracking_frame()[2]
    assert epochs == {**optical_epochs, "l": optical_epochs["l"] + 1}
    for _ in range(12):
        np.testing.assert_array_equal(packet({"lg": touch, "lw": moved})["l"], touch)
    assert reader.get_tracking_frame()[2] == epochs
    assert reader.get_tracking_status()["l"]["source"] == "touch"


def test_placed_controller_or_an_uncalibrated_wrist_never_takes_over(stream):
    reader, packet, _ = stream
    for i in range(35):
        packet({"lw": pose(0.3), "lg": pose(0.1)})
    assert not reader.get_tracking_status()["l"]["calibrated"]
    assert not packet({"lw": pose(0.31)})
    for i in range(35):
        packet({"lw": pose(0.3 + i * 0.002), "lg": pose(0.1)})
    assert not packet({"lw": pose(0.4)})
    assert not reader.get_tracking_status()["l"]["calibrated"]


def test_mount_alignment_residual_rotates_with_the_wrist(stream):
    _, packet, _ = stream
    wrist = calibrate(stream)
    relative_at_handoff = WRIST_FROM_GRIP.copy()
    relative_at_handoff[1, 3] += 0.003
    packet({"lg": wrist @ relative_at_handoff, "lw": wrist})
    packet({"lw": wrist})
    rotated = pose(0.3, np.pi / 2)
    np.testing.assert_allclose(packet({"lw": rotated})["l"], rotated @ relative_at_handoff, atol=1e-12)


def test_mount_change_and_loss_require_new_calibration(stream):
    reader, packet, _ = stream
    wrist = calibrate(stream, detached=False)
    packet({"lw": wrist}, lDetached=(1.0,))
    assert reader.get_tracking_status()["l"]["source"] == "hold"
    assert not reader.get_tracking_status()["l"]["calibrated"]
    for i in range(22):
        wrist = pose(i * 0.0012)
        grip = wrist @ WRIST_FROM_GRIP
        np.testing.assert_equal(packet({"lg": grip, "lw": wrist}, lDetached=(1.0,))["l"], grip)
    assert not reader.get_tracking_status()["l"]["calibrated"]
    assert not packet({"lw": wrist})

    wrist = calibrate(stream, detached=False)
    packet({"lw": wrist})
    epoch = reader.get_tracking_frame()[2]["l"]
    new_grip = pose(0.61, 0.22)
    packet({"lw": wrist, "lg": new_grip}, lDetached=(0.0,))
    assert reader.get_tracking_frame()[2]["l"] != epoch
    assert not reader.get_tracking_status()["l"]["calibrated"]
    assert not packet({"lw": wrist})


def test_require_last_driven_touch_to_have_matching_optical_wrist(stream):
    reader, packet, _ = stream
    wrist = calibrate(stream)
    grip = wrist @ WRIST_FROM_GRIP
    # A valid physical-only update after the last overlap consumes this motion.
    grip[0, 3] += 0.015
    np.testing.assert_equal(packet({"lg": grip})["l"], grip)
    assert not packet({"lw": wrist})
    assert reader.get_tracking_status()["l"]["source"] == "hold"


def test_optical_capability_loss_keeps_physical_primary_but_discards_calibration(stream):
    reader, packet, _ = stream
    wrist = calibrate(stream)
    grip = wrist @ WRIST_FROM_GRIP
    epoch = reader.get_tracking_frame()[2]["l"]
    np.testing.assert_equal(packet({"lg": grip, "lw": wrist}, optical=0)["l"], grip)
    assert reader.get_tracking_frame()[2]["l"] == epoch
    assert not reader.get_tracking_status()["l"]["calibrated"]
    assert not packet({"lw": wrist})


@pytest.mark.parametrize("reset", ["both_lost", "stale", "session", "recenter", "protocol", "focus_lost"])
def test_fusion_resets_calibration_across_discontinuities(stream, reset):
    reader, packet, _ = stream
    wrist = calibrate(stream)
    if reset == "both_lost":
        packet({})
    kwargs = {"session": 2} if reset == "session" else {"recenter": 1} if reset == "recenter" else {}
    if reset == "stale":
        kwargs["dt"] = reader.max_packet_age_s + 0.01
    if reset == "protocol":
        kwargs["optical"] = 0
    if reset == "focus_lost":
        kwargs["focused"] = (0.0,)
    assert not packet({"lw": wrist}, **kwargs)
    assert not reader.get_tracking_status()["l"]["calibrated"]


def test_duplicate_and_stale_native_packets_cannot_drive_or_refresh(stream):
    reader, packet, time = stream
    frame_us = round(time[0] * 1e6)
    packet({"lg": pose(0.01)}, device_time=frame_us)
    initial = reader.get_tracking_status()
    packet({"lg": pose(0.5)}, device_time=frame_us, dt=0.1)
    packet({"lg": pose(0.4)}, device_time=frame_us-1, dt=0.1)
    assert reader.get_tracking_status()["received_at"] == initial["received_at"]
    np.testing.assert_array_equal(reader.get_tracking_frame()[0]["l"], pose(0.01))
    assert not packet({"lg": pose(0.4)}, device_time=frame_us+100, dt=0.2)
    assert reader.get_tracking_status()["frame_id"] is None
    assert not reader.get_tracking_status()["l"]["touch_tracked"]
    # Native capability zero can always pass verified physical Touch on this app.
    np.testing.assert_equal(packet({"lg": pose(0.02), "lw": pose(0.6)}, optical=0)["l"], pose(0.02))
    assert not reader.get_tracking_status()["optical_supported"]


def test_markers_required_and_single_source_diagnostic_ignores_wrists(stream):
    reader, packet, time = stream
    packet({"lg": pose(0.3)})
    for metadata in ({"trackingGripProtocol": (2.0,)},
                     {"trackingGripProtocol": (2.0,), "opticalFallbackProtocol": (1.0,),
                      "trackingSession": (1.0,), "recenterCount": (0.0,), "frameTimeUs": (float("nan"),)}):
        reader._store_packet({"lg": pose(0.3), "lw": pose(0.4)}, metadata, time[0])
        assert not reader.get_tracking_frame()[0]
        assert reader.get_tracking_status()["frame_id"] is None
        assert reader.get_tracking_status()["received_at"] is None


def test_multimodal_startup_explains_wrist_only_and_detached_state(stream):
    reader, packet, _ = stream
    for _ in range(3):
        packet({"lw": pose(), "rw": pose()}, focused=(1.0,), lDetached=(1.0,), rDetached=(1.0,))
    with pytest.raises(RuntimeError, match="no tracked physical Touch grip.*detached.*left and right.*Wrist registration"):
        reader.wait_for_tracking(timeout_s=0)
    for _ in range(2):
        packet({"lg": pose()}, lDetached=(0.0,))
    reader.wait_for_tracking(timeout_s=0)


def test_touch_stream_recovers_after_adb_disconnect_without_replaying_old_motion(monkeypatch):
    cls = tracking_reader.TrackingSpaceOculusReader
    with patch.object(cls, "get_device"), patch.object(cls, "run"):
        reader = cls(None)
    recorded = []
    original_store = reader._store_packet

    def store(poses, buttons, now):
        original_store(poses, buttons, now)
        transforms, _, epochs = reader.get_tracking_frame()
        recorded.append((transforms["l"][0, 3], epochs["l"]))

    def connection(*positions):
        lines = []
        for position in positions:
            transform = " ".join(map(str, pose(position).ravel()))
            lines.append(f"I {reader.tag}: lg:{transform}&trackingGripProtocol 2,recenterCount 0\n")
        socket = SimpleNamespace(makefile=lambda _: BytesIO("".join(lines).encode()))
        return SimpleNamespace(socket=socket, close=Mock())

    initial = connection(9., 0.1, 0.2)
    recovered = connection(8., 0.3, 0.4)
    attempts = iter((initial, RuntimeError("device offline"), recovered))

    def shell(command, receive, *, timeout):
        assert "logcat -T 1" in command
        stream_or_error = next(attempts)
        if isinstance(stream_or_error, RuntimeError):
            raise stream_or_error
        receive(stream_or_error)
        assert reader.get_tracking_frame()[0] == {}
        if stream_or_error is recovered:
            reader.stop()

    monkeypatch.setattr(reader, "_store_packet", store)
    monkeypatch.setattr(reader.device, "shell", shell)
    monkeypatch.setattr(reader._stop_stream, "wait", lambda _: None)
    reader.running = True
    reader._read_tracking_stream()

    assert recorded == [(0.1, 1), (0.2, 1), (0.3, 2), (0.4, 2)]
    initial.close.assert_called_once_with()
    recovered.close.assert_called_once_with()


def test_touch_only_reports_the_missing_right_position_from_vrapi(caplog):
    cls = tracking_reader.TrackingSpaceOculusReader
    with patch.object(cls, "get_device"), patch.object(cls, "run"):
        reader = cls(None)
    buttons = {"trackingGripProtocol": (2.,), "rRemote": (15., 3., 141., 1., 42.)}
    for _ in range(2):
        reader._store_packet({"lg": pose(0.1), "r": pose(0.2)}, buttons, tracking_reader.monotonic())
    assert set(reader.get_tracking_frame()[0]) == {"l"}
    assert caplog.text.count("right Touch grip unavailable (trackingStatus=141, inputReady=1)") == 1
