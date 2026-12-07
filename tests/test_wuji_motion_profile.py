from collections import deque
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from robots.dual_flexiv_wuji.wuji_hand import WujiHand2Adapter


class MockHand:
    def __init__(self):
        self.events = []
        self.frames = deque()
        self.commands = []
        self.health_closed = False

    def disable(self):
        self.events.append("disable")

    def enable(self):
        self.events.append("enable")

    def control_mode(self):
        return SimpleNamespace(set=self.events.append)

    def joint_command(self):
        return SimpleNamespace(publish=lambda: SimpleNamespace(send=self.commands.append, close=lambda: None))

    def diagnostics(self):
        def close():
            self.health_closed = True

        return SimpleNamespace(subscribe=lambda: SimpleNamespace(
            recv=lambda: self.frames.popleft() if self.frames else None,
            close=close,
        ))


def make_adapter(monkeypatch, **options):
    hand = MockHand()
    adapter = WujiHand2Adapter("left", "192.168.2.211", **options)
    adapter._connected = True
    adapter._hand = hand
    adapter._sdk = SimpleNamespace(ControlMode=SimpleNamespace(Position="position"), JointCommand=lambda *args: args)
    monkeypatch.setattr(adapter, "check_control_ready", lambda: None)
    monkeypatch.setattr(adapter, "_wait_for_joint_diagnostics", lambda **kwargs: None)
    monkeypatch.setattr(adapter, "_read_positions", lambda **kwargs: np.zeros(20))
    return adapter, hand


def test_position_mode_uses_device_profile_and_sends_full_target_on_reversal(monkeypatch):
    adapter, hand = make_adapter(monkeypatch)
    adapter.arm()
    assert hand.events == ["disable", "position", "enable"]
    requested = np.linspace(-3.4, 3.4, 20)
    for target in (requested, -requested):
        prepared = adapter.prepare_action(target)
        np.testing.assert_array_equal(prepared, target)
        sent = adapter.send_action(prepared)
        wire = target.astype(np.float32)
        np.testing.assert_array_equal(sent, wire)
        assert hand.commands[-1] == [(float(value), 0.0, 0.0) for value in wire]

    adapter.disarm()
    assert hand.events == ["disable", "position", "enable", "disable"]
    assert hand.health_closed


@pytest.mark.parametrize("publish_fps,steps", [(100, 3), (200, 6)])
def test_position_publication_interpolates_targets_at_the_configured_rate(monkeypatch, publish_fps, steps):
    adapter, hand = make_adapter(monkeypatch, command_fps=30, publish_fps=publish_fps)
    adapter.arm()
    try:
        accepted = adapter.send_action(adapter.prepare_action([0.75] * 20))
        assert accepted == [0.75] * 20
        adapter.wait_for_target()
        expected = [(0.75 * index / steps, 0.0, 0.0) for index in range(1, steps + 1)]
        assert hand.commands[:steps] == [[command] * 20 for command in expected]
        assert adapter.get_positions() == [0.0] * 20
    finally:
        adapter.disarm()


def test_hold_cancels_the_interpolation_before_publishing_measured_position(monkeypatch):
    adapter, hand = make_adapter(monkeypatch, publish_fps=100)
    adapter.arm()
    try:
        adapter.send_action([0.75] * 20)
        adapter.hold()
        commands_after_hold = len(hand.commands)
        Event().wait(0.04)
        assert hand.commands[-1] == [(0.0, 0.0, 0.0)] * 20
        assert len(hand.commands) == commands_after_hold
    finally:
        adapter.disarm()


def test_interpolation_publish_failure_propagates_to_the_control_loop(monkeypatch):
    adapter, hand = make_adapter(monkeypatch, publish_fps=100)
    adapter.arm()

    def fail(_):
        raise OSError("SDK publisher unavailable")

    monkeypatch.setattr(adapter._publisher, "send", fail)
    try:
        adapter.send_action([0.75] * 20)
        with pytest.raises(RuntimeError, match="interpolated command failed.*SDK publisher unavailable"):
            adapter.wait_for_target()
        with pytest.raises(RuntimeError, match="interpolated command failed"):
            adapter.prepare_action([0.0] * 20)
        assert not hand.commands
    finally:
        adapter.disarm()


@pytest.mark.parametrize("target", [[0.0] * 19, [float("nan")] * 20, [float("inf")] * 20, [1e100] * 20])
def test_invalid_position_cannot_reach_wire(monkeypatch, target):
    adapter, hand = make_adapter(monkeypatch)
    adapter.arm()
    with pytest.raises(ValueError):
        adapter.prepare_action(target)
    with pytest.raises(ValueError):
        adapter.send_action(target)
    assert not hand.commands


def diagnostics_frame(seq, *entries):
    components = []
    for number, code, active, color in entries:
        fault = SimpleNamespace(active=active, code=code, display_level=color, full_code=f"0x{code:04x}")
        components.append(SimpleNamespace(
            id=number, name=f"joint {number}", kind="joint", codes=[fault], action="check the device",
        ))
    header = SimpleNamespace(seq=seq, timestamp_us=seq * 1_000_000)
    return SimpleNamespace(header=header, serial_number="LEFT-HAND", components=components)


def test_runtime_health_continues_sending_targets_with_repeated_warnings(monkeypatch):
    adapter, hand = make_adapter(monkeypatch)
    adapter.arm()
    hand.frames.extend([
        diagnostics_frame(55, (6, 0x0003, True, "yellow"), (11, 0x0007, True, "yellow")),
        diagnostics_frame(56, (6, 0x0003, True, "yellow"), (11, 0x0007, True, "yellow")),
    ])
    target = adapter.prepare_action([0.25] * 20)
    assert adapter.send_action(target) == [0.25] * 20
    assert hand.commands[-1] == [(0.25, 0.0, 0.0)] * 20


@pytest.mark.parametrize("fault_code", [0x2102, 0xFFFF])
def test_runtime_health_aborts_on_active_red_fault_alongside_warnings(monkeypatch, fault_code):
    adapter, hand = make_adapter(monkeypatch)
    adapter.arm()
    warning = (6, 0x0003, True, "yellow")
    hand.frames.append(diagnostics_frame(1, warning, (12, fault_code, False, "red")))
    assert adapter.get_positions() == [0.0] * 20

    hand.frames.append(diagnostics_frame(2, warning, (12, fault_code, True, "red")))
    with pytest.raises(RuntimeError, match=f"joint 12.*0x{fault_code:04x}"):
        adapter.get_positions()
