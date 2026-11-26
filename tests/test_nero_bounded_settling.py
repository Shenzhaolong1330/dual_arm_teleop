"""Finite idle settling with fake actuators; no SDK, URDF or hardware access.

Automatic bias compensation is an explicit offline experiment in selected cases.
These fixtures do not identify a physical robot's execution delay or accuracy.
"""
from collections import deque
from dataclasses import replace
from types import SimpleNamespace
import time

import numpy as np
import pytest

from robots.dual_agilex_nero import cartesian_servo as servo
from robots.dual_agilex_nero.physical_protocol import PhysicalProtocolMixin, pose_delta


TCP = [0, 0, 0, 1, 0, 0, 0]


class AffineBackend:
    limits = np.tile([-1., 1.], (7, 1))

    def pose(self, q, tcp):
        return np.asarray(q[:6]).copy()

    def pose_jacobian(self, q, tcp):
        return self.pose(q, tcp), np.eye(6, 7)


class DelayedFakeSDK:
    def __init__(self, clock, delay, time_constant, offset):
        self.clock = clock
        self.delay = delay
        self.time_constant = time_constant
        self.offset = offset
        self.q = np.zeros(7)
        self.ready = self.q.copy()
        self.queue = deque()
        self.writes = []

    def get_joint_angles(self):
        return SimpleNamespace(msg=self.q.copy(), timestamp=self.clock.now)

    def get_arm_status(self):
        return SimpleNamespace(msg=SimpleNamespace(arm_status=0, ctrl_mode=1),
                               timestamp=self.clock.now)

    def get_joints_enable_status_list(self):
        return [True] * 7

    def get_tcp_pose(self):
        return SimpleNamespace(msg=self.q[:6].copy(), timestamp=self.clock.now)

    def move_js(self, q):
        command = np.asarray(q).copy()
        physical_goal = command.copy()
        physical_goal[0] -= self.offset
        self.queue.append((self.clock.now + self.delay, physical_goal))
        self.writes.append((self.clock.now, command))

    def evolve(self, dt):
        while self.queue and self.queue[0][0] <= self.clock.now + 1e-8:
            self.ready = self.queue.popleft()[1]
        self.q += (1 - np.exp(-dt / self.time_constant)) * (self.ready - self.q)


def simulate(monkeypatch, *, automatic_bias=False, delay=0., time_constant=.04,
             offset=0., mode="normal", mode_selection=False):
    clock = SimpleNamespace(now=100.)
    monkeypatch.setattr(servo, "time", SimpleNamespace(
        monotonic=lambda: clock.now, time=lambda: clock.now,
        perf_counter=time.perf_counter, sleep=time.sleep))
    config = replace(servo.ServoConfig(), automatic_bias_compensation=automatic_bias, idle_settling=True)
    robot = DelayedFakeSDK(clock, delay, time_constant, offset)
    if mode_selection:
        add_mode_capabilities(robot)
    worker = servo.ArmServoWorker(robot, AffineBackend(), config)
    worker.thread = object()  # Deterministic tick only; no background thread.
    worker.set_enabled(True)
    delta = np.zeros(6) if mode == "zero" else np.array([.005, 0, 0, 0, 0, 0])
    worker.submit(delta, TCP, None)
    goal = worker.core.target.copy()
    states = []
    hold_time = None
    max_correction = 0.
    max_null_velocity = 0.
    max_bias = 0.
    for tick in range(1, 351):
        clock.now = 100. + tick * .01
        if tick == 30 and mode == "release":
            worker.set_enabled(False)
        if tick % 2 == 0 and mode != "timeout" and not (mode == "release" and tick >= 30):
            worker.submit(np.zeros(6), TCP, None)
        previous_velocity = worker.core.velocity.copy()
        worker.tick(clock.now)
        robot.evolve(.01)
        assert np.max(np.abs(worker.core.velocity)) <= config.joint_velocity + 1e-8
        assert np.max(np.abs(worker.core.velocity-previous_velocity)) <= config.joint_acceleration*.01 + 1e-8
        assert np.all(worker.core.q >= worker.core.lower-1e-8)
        assert np.all(worker.core.q <= worker.core.upper+1e-8)
        if worker.core.settle_reference is not None:
            correction = float(np.max(np.abs(worker.core.q-worker.core.settle_reference)))
            max_correction = max(max_correction, correction)
            assert correction <= config.settle_max_joint_correction + 1e-8
        if worker.settle_state == "settling":
            max_null_velocity = max(max_null_velocity, worker.core.settle_velocity_nullspace)
            assert worker.core.settle_velocity_nullspace < 1e-8
        max_bias = max(max_bias, float(np.max(np.abs(worker.core.bias))))
        if not states or states[-1] != worker.settle_state:
            states.append(worker.settle_state)
        if worker.holding and hold_time is None:
            hold_time = tick * .01
    assert not worker.active
    return SimpleNamespace(
        worker=worker, robot=robot, states=states, hold_time=hold_time,
        max_correction=max_correction, max_null_velocity=max_null_velocity,
        max_bias=max_bias, error_mm=float(np.linalg.norm(pose_delta(robot.q[:6], goal)[:3])*1000),
    )


@pytest.mark.parametrize("delay", [0., .18, .35])
def test_static_offset_compensation_requires_explicit_experimental_opt_in(monkeypatch, delay):
    default = simulate(monkeypatch, delay=delay, offset=.002)
    experiment = simulate(monkeypatch, automatic_bias=True, delay=delay, offset=.002)
    assert default.max_bias == 0
    assert default.worker.status()["settle_bias_observed"] is None
    assert experiment.error_mm < default.error_mm
    assert experiment.max_bias <= experiment.worker.config.bias_maximum
    assert experiment.hold_time <= 1.5
    assert experiment.states[-1] in ("settled", "settle_timeout")


@pytest.mark.parametrize("delay", [0., .35, .8])
@pytest.mark.parametrize("time_constant", [.04, .2, .5])
def test_opt_in_settling_with_default_observer_does_not_infer_unknown_delay_as_bias(monkeypatch, delay, time_constant):
    result = simulate(monkeypatch, delay=delay, time_constant=time_constant)
    assert result.max_bias == 0
    assert result.worker.core.settle_bias_target is None
    assert result.error_mm <= servo.ServoConfig().settle_translation*1000 + 1e-6
    assert result.hold_time <= 1.5
    status = result.worker.status()
    assert status["automatic_bias_compensation"] is False
    assert status["hardware_execution_delay_identified"] is False
    assert status["bias_compensation_scope"] == "disabled_hardware_execution_delay_unidentified"


@pytest.mark.parametrize("time_constant", [.2, .5])
def test_experimental_observation_requires_strict_sustained_feedback_stillness(monkeypatch, time_constant):
    result = simulate(monkeypatch, automatic_bias=True, delay=.35, time_constant=time_constant)
    assert result.max_bias < .00025
    assert result.error_mm < .3
    if time_constant == .5:
        assert result.states[-1] == "settle_timeout"


@pytest.mark.parametrize("mode", ["zero", "release", "timeout"])
def test_zero_input_release_and_watchdog_do_not_leave_settling_active(monkeypatch, mode):
    result = simulate(monkeypatch, delay=.18, mode=mode)
    assert result.max_bias == 0
    if mode == "zero":
        assert result.robot.writes == []
    else:
        assert result.states[-1] == "released_or_watchdog"
        assert not result.worker.enabled
        assert result.robot.writes[-1][0]-100 < (.4 if mode == "release" else .3)


@pytest.mark.parametrize("invalid", [0, 1, "false", None, np.bool_(False)])
def test_automatic_compensation_requires_boolean_configuration(invalid):
    with pytest.raises(ValueError, match="explicit boolean"):
        servo.ServoConfig(automatic_bias_compensation=invalid)


def test_default_disables_bias_updates_in_the_core_as_well_as_the_worker():
    core = servo.DifferentialServo(AffineBackend())
    core.reset(np.zeros(7), TCP)
    core.accept_delta([.001, 0, 0, 0, 0, 0])
    for _ in range(300):
        measured = core.q.copy()
        measured[0] -= .003
        core.step(.01, measured_q=measured)
        np.testing.assert_array_equal(core.bias, 0)


def test_protocol_reports_disabled_observer_and_unidentified_physical_delay(monkeypatch):
    monkeypatch.setenv("NERO_CARTESIAN_SERVO", "differential")

    class Server(PhysicalProtocolMixin):
        tcp_offset = [0.] * 6

    servo.install_server(Server)
    protocol = Server().get_teleop_protocol()
    assert protocol["controller_revision"] == "reference_horizon_v15"
    assert protocol['reference_tracking'] == 'internal_joint_reference_v1'
    assert protocol['reference_velocity'] == 'finite_input_horizon_v1'
    assert protocol['measured_feedback'] is False
    assert protocol["same_grip_target"] == "preserve_bounded_goal_v1"
    assert protocol["redundancy_control"] == "projected_clutch_posture_v1"
    assert protocol["mode_selection"] == "js_once_per_stream_v1"
    assert protocol["automatic_bias_compensation"] is False
    assert protocol["hardware_execution_delay_identified"] is False
    assert protocol["bias_compensation_scope"] == "disabled_hardware_execution_delay_unidentified"
    assert protocol["settling_scope"] == "model_reference_with_joint_encoder_fk_residual"


def add_mode_capabilities(robot, initial=True):
    """Pure fake of the user's SDK mode-selection API."""
    robot.auto_mode = initial
    robot.mode_requests = []
    robot.auto_updates = []
    robot.get_auto_set_motion_mode_enabled = lambda: robot.auto_mode

    def set_auto(enabled):
        robot.auto_updates.append(enabled)
        robot.auto_mode = enabled

    robot.set_auto_set_motion_mode_enabled = set_auto
    robot.set_motion_mode = robot.mode_requests.append
    return robot


@pytest.mark.parametrize("initial", [True, False])
def test_js_mode_is_selected_once_per_stream_and_original_auto_state_is_restored(initial):
    robot = add_mode_capabilities(DelayedFakeSDK(SimpleNamespace(now=100.), 0., .04, 0.), initial)
    worker = servo.ArmServoWorker(robot, AffineBackend())
    for _ in range(3):
        worker.write_js(np.zeros(7))
    assert robot.mode_requests == ["js"]
    assert robot.auto_updates == [False]
    assert len(robot.writes) == 3
    worker.pause()
    assert robot.auto_mode is initial
    assert robot.auto_updates == [False, initial]
    assert worker.auto_mode_before is None
    worker.write_js(np.zeros(7))
    assert robot.mode_requests == ["js", "js"]
    worker.pause()
    assert robot.auto_mode is initial


def test_js_stream_falls_back_to_sdk_default_when_mode_capability_is_unavailable():
    robot = DelayedFakeSDK(SimpleNamespace(now=100.), 0., .04, 0.)
    worker = servo.ArmServoWorker(robot, AffineBackend())
    worker.write_js(np.zeros(7))
    assert len(robot.writes) == 1
    assert worker.auto_mode_before is None
    worker.pause()


def test_invalid_auto_selection_feedback_prevents_joint_write():
    robot = add_mode_capabilities(DelayedFakeSDK(SimpleNamespace(now=100.), 0., .04, 0.))
    robot.get_auto_set_motion_mode_enabled = lambda: 1
    worker = servo.ArmServoWorker(robot, AffineBackend())
    with pytest.raises(RuntimeError, match="Invalid SDK auto-mode state"):
        worker.write_js(np.zeros(7))
    assert not robot.writes
    assert not robot.mode_requests
    assert not robot.auto_updates


def test_final_idle_hold_restores_auto_selection_after_bounded_settling(monkeypatch):
    result = simulate(monkeypatch, mode_selection=True)
    assert result.worker.holding
    assert result.robot.mode_requests == ["js"]
    assert result.robot.auto_updates == [False, True]
    assert result.robot.auto_mode is True
    assert result.worker.auto_mode_before is None


def test_worker_fault_restores_auto_selection_without_another_joint_write(monkeypatch):
    robot = add_mode_capabilities(DelayedFakeSDK(SimpleNamespace(now=100.), 0., .04, 0.))
    worker = servo.ArmServoWorker(robot, AffineBackend())
    worker.write_js(np.zeros(7))

    def fail_tick():
        raise RuntimeError("injected test feedback fault")

    sleeps = []

    def stop_after_fault(_):
        sleeps.append(True)
        if len(sleeps) > 1:
            raise StopIteration("end deterministic worker loop")

    worker.tick = fail_tick
    monkeypatch.setattr(servo, "time", SimpleNamespace(monotonic=lambda: 100., sleep=stop_after_fault))
    with pytest.raises(StopIteration, match="deterministic worker loop"):
        worker.run()
    assert worker.fault == "injected test feedback fault"
    assert not worker.active and not worker.enabled
    assert robot.auto_mode is True
    assert robot.auto_updates == [False, True]
    assert len(robot.writes) == 1
    assert worker.auto_mode_before is None
