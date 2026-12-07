from types import SimpleNamespace

import numpy as np
import pytest

from robots.dual_flexiv_wuji import wuji_hand
from robots.dual_flexiv_wuji.wuji_hand import WujiHand2Adapter


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        assert seconds >= 0.0
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(wuji_hand, "time", clock)
    return clock


def make_hand(*, publish_fps=None):
    hand = WujiHand2Adapter("left", "192.168.2.211", dry_run=True, command_fps=20.0, publish_fps=publish_fps)
    hand.connect()
    hand._positions[:] = 0.06
    return hand


@pytest.mark.parametrize("publish_fps,period_s", [(None, 0.05), (200.0, 0.005)])
def test_home_ramps_at_actual_command_ticks_and_settles(clock, monkeypatch, publish_fps, period_s):
    hand = make_hand(publish_fps=publish_fps)
    send = hand.send_action
    commands = []

    def record(target, **options):
        assert options == {"interpolate": False}
        sent = send(target, **options)
        commands.append((clock.now, sent))
        # Simulate one dropped timing interval. The next command must not catch up.
        if len(commands) == 1:
            clock.now += 0.12
        return sent

    monkeypatch.setattr(hand, "send_action", record)
    hand.go_home([0.0] * 20, speed_rad_s=0.4, timeout_s=1.0, tolerance_rad=1e-5)

    times, positions = zip(*commands)
    assert times[0] == pytest.approx(period_s)
    assert np.all(np.diff((0.0, *times)) >= period_s - 1e-9)
    assert np.max(np.abs(np.diff([([0.06] * 20), *positions], axis=0))) <= 0.4 * period_s + 1e-8
    np.testing.assert_allclose(hand.get_positions(), np.zeros(20), atol=1e-8)
    assert hand._armed


@pytest.mark.parametrize("argument,value", [
    ("speed_rad_s", 0.0), ("timeout_s", float("inf")), ("tolerance_rad", -1.0),
])
def test_invalid_home_setting_does_not_arm(clock, argument, value):
    hand = make_hand()
    settings = {"speed_rad_s": 0.4, "timeout_s": 1.0, "tolerance_rad": 0.01}
    settings[argument] = value
    with pytest.raises(ValueError, match=argument):
        hand.go_home([0.0] * 20, **settings)
    assert not hand._armed


def test_home_times_out_and_disarms_if_feedback_does_not_follow(clock, monkeypatch):
    hand = make_hand()
    monkeypatch.setattr(hand, "get_positions", lambda: [0.06] * 20)
    with pytest.raises(TimeoutError, match="did not reach home"):
        hand.go_home([0.0] * 20, speed_rad_s=0.4, timeout_s=0.35, tolerance_rad=0.001)
    assert not hand._armed


def test_cancelled_home_steps_close_diagnostics_before_any_later_command(clock, monkeypatch):
    hand = make_hand()
    hand.dry_run = False
    closed = []
    commands = []
    diagnostics = SimpleNamespace(close=lambda: closed.append(True))
    hand._hand = SimpleNamespace(joint_diagnostics=lambda: SimpleNamespace(subscribe=lambda: diagnostics))
    monkeypatch.setattr(hand, "arm", lambda: None)
    monkeypatch.setattr(hand, "send_action", commands.append)

    steps = hand.home_steps([0.0] * 20, speed_rad_s=0.4, timeout_s=1.0, tolerance_rad=0.001)
    assert next(steps) == pytest.approx(0.05)
    steps.close()

    assert closed == [True]
    assert list(steps) == []
    assert commands == []


@pytest.mark.parametrize("code", [0x0003, 0x0017])
def test_joint_readiness_allows_warnings_and_requires_complete_enabled_feedback(code):
    hand = make_hand()
    hand._sdk = SimpleNamespace(WujiHand2=SimpleNamespace(nid_to_joint_index=lambda nid: nid))
    hand._hand = SimpleNamespace(describe_error=lambda code: {"severity": "Warning"})
    joints = [
        SimpleNamespace(nid=index, error_code_current=code if index == 9 else 0,
                        status_word=SimpleNamespace(ext_state=1))
        for index in range(20)
    ]
    frame = SimpleNamespace(joints=joints)
    assert hand._diagnostics_ready(frame, enabled=False)
    assert not hand._diagnostics_ready(frame, enabled=True)

    for joint in joints:
        joint.status_word.ext_state = 2
    assert hand._diagnostics_ready(frame, enabled=True)
    assert not hand._diagnostics_ready(SimpleNamespace(joints=joints[:-1]), enabled=True)


@pytest.mark.parametrize("code,severity", [(0x2102, "ImmediateStop"), (0x1081, "DeferredStop"), (0xFFFF, None)])
def test_home_diagnostics_detects_fault_even_in_incomplete_frame(code, severity):
    hand = make_hand()
    hand._sdk = SimpleNamespace(WujiHand2=SimpleNamespace(nid_to_joint_index=lambda nid: nid))
    details = {"severity": severity} if severity is not None else None
    hand._hand = SimpleNamespace(describe_error=lambda code: details)
    joint = SimpleNamespace(nid=9, error_code_current=code)
    with pytest.raises(RuntimeError, match=f"joint 09 has active fault 0x{code:04X}"):
        hand._diagnostics_ready(SimpleNamespace(joints=[joint]), enabled=True)
