from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from robots.dual_flexiv_wuji.wuji_hand import (
    MIT_V2_DEBUG_EFFORT_NM,
    MIT_V2_DEBUG_GAINS,
    WujiHand2Adapter,
)


class FakeHand:
    def __init__(self):
        self.events = []
        self.mode = "position"
        self.mode_write_succeeds = True
        self.limits = [0.5] * 20
        self.limits[0] = 0.1
        self.gains = [(0.0, 0.0)] * 20
        self.gain_mismatch = False
        self.hand_enabled = False
        self.frames = deque()
        self.diagnostics_closed = False

    def control_mode(self):
        def set_mode(mode):
            assert not self.hand_enabled
            self.events.append(("mode", mode))
            if self.mode_write_succeeds:
                self.mode = mode

        return SimpleNamespace(set=set_mode, get=lambda: self.mode)

    def effort_limit(self):
        def set_limits(limits):
            assert not self.hand_enabled
            self.events.append("effort")
            self.limits = limits

        return SimpleNamespace(set=set_limits, get=lambda: self.limits)

    def mit_params(self):
        def set_gains(pairs):
            assert not self.hand_enabled
            self.events.append("gains")
            self.gains = pairs

        def get_gains():
            gains = [SimpleNamespace(kp=kp, kd=kd) for kp, kd in self.gains]
            if self.gain_mismatch:
                gains[-1].kd = float("nan")
            return gains

        return SimpleNamespace(set=set_gains, get=get_gains)

    def online_joints_count(self):
        return SimpleNamespace(get=lambda: 20)

    def enable(self):
        self.hand_enabled = True
        self.events.append("enable")

    def disable(self):
        self.hand_enabled = False
        self.events.append("disable")

    def joint_command(self):
        def send(commands):
            assert self.hand_enabled
            self.events.append(("send", commands))

        return SimpleNamespace(publish=lambda: SimpleNamespace(send=send, close=lambda: None))

    def diagnostics(self):
        def close():
            self.diagnostics_closed = True

        return SimpleNamespace(subscribe=lambda: SimpleNamespace(
            recv=lambda: self.frames.popleft() if self.frames else None,
            close=close,
        ))


def make_adapter(monkeypatch):
    fake_hand = FakeHand()
    adapter = WujiHand2Adapter("left", "192.168.2.211", control_mode="mit_v2")
    adapter._connected = True
    adapter._hand = fake_hand
    adapter._sdk = SimpleNamespace(
        ControlMode=SimpleNamespace(Position="position", MitV2="mit_v2"),
        JointCommand=lambda *command: command,
    )
    measured = np.linspace(0.07, 0.6, 20)

    def read_positions(*, timeout_s, require_new):
        assert fake_hand.hand_enabled
        assert require_new
        return measured

    def wait_for_joint_diagnostics(*, enabled):
        assert enabled and fake_hand.hand_enabled

    monkeypatch.setattr(adapter, "check_control_ready", lambda: None)
    monkeypatch.setattr(adapter, "_wait_for_joint_diagnostics", wait_for_joint_diagnostics)
    monkeypatch.setattr(adapter, "_read_positions", read_positions)
    return adapter, fake_hand, measured


def test_mit_v2_sets_official_profile_and_sends_measured_start(monkeypatch):
    adapter, hand, measured = make_adapter(monkeypatch)
    original = hand.limits.copy()

    adapter.arm()

    np.testing.assert_allclose(hand.limits, np.minimum(original, MIT_V2_DEBUG_EFFORT_NM))
    assert hand.gains == list(MIT_V2_DEBUG_GAINS)
    assert hand.events[:-1] == ["disable", ("mode", "mit_v2"), "effort", "gains", "enable"]
    assert hand.events[-1][0] == "send"
    assert hand.events[-1][1] == [(float(q), 0.0, 0.0) for q in measured.astype(np.float32)]

    adapter.disarm()

    assert hand.events[-2:] == ["disable", "effort"]
    assert hand.limits == original
    assert hand.diagnostics_closed


def test_mit_v2_restores_caps_on_invalid_gain_readback(monkeypatch):
    adapter, hand, _ = make_adapter(monkeypatch)
    original = hand.limits.copy()
    hand.gain_mismatch = True

    with pytest.raises(RuntimeError, match="MIT_V2 gain read-back mismatch"):
        adapter.arm()

    assert not hand.hand_enabled
    assert hand.limits == original
    assert hand.events == ["disable", ("mode", "mit_v2"), "effort", "gains", "effort"]


def test_mit_v2_mode_mismatch_does_not_write_limits_or_enable(monkeypatch):
    adapter, hand, _ = make_adapter(monkeypatch)
    hand.mode_write_succeeds = False

    with pytest.raises(RuntimeError, match="MIT_V2 mode read-back mismatch"):
        adapter.arm()

    assert hand.events == ["disable", ("mode", "mit_v2")]


def test_mit_v2_stays_enabled_with_repeated_encoder_warning(monkeypatch):
    adapter, hand, _ = make_adapter(monkeypatch)
    adapter.arm()
    code = SimpleNamespace(active=True, display_level="yellow", code=0x0003)
    component = SimpleNamespace(id=6, name="index_mcp_flex", kind="joint", codes=[code])
    hand.frames.append(SimpleNamespace(
        header=SimpleNamespace(seq=1, timestamp_us=1_000_000), serial_number="LEFT-HAND", components=[component],
    ))
    adapter.check_motion_health()
    hand.frames.append(SimpleNamespace(
        header=SimpleNamespace(seq=2, timestamp_us=2_000_000), serial_number="LEFT-HAND", components=[component],
    ))
    adapter.check_motion_health()
    assert hand.hand_enabled
    adapter.disarm()


def test_mit_v2_requires_firmware_compatible_with_diagnostics():
    adapter = WujiHand2Adapter("left", "192.168.2.211", control_mode="mit_v2")
    adapter._connected = True
    adapter._hand = SimpleNamespace(firmware_version=lambda: SimpleNamespace(get=lambda: "3.1.0"))

    with pytest.raises(RuntimeError, match=r"requires 3\.1\.1\+"):
        adapter.check_control_ready()


def test_control_mode_rejects_legacy_mit():
    with pytest.raises(ValueError, match="control_mode"):
        WujiHand2Adapter("left", "192.168.2.211", control_mode="mit")
