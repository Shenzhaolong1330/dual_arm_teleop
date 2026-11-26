"""Regression tests for reference tracking above the delayed JS inner loop.

No SDK objects or real threads are created. The local Cartesian Jacobian is a
declared fixture; these tests establish controller invariants, not robot latency.
"""
from types import SimpleNamespace
import time

import numpy as np
import pytest

from robots.dual_agilex_nero import cartesian_servo as servo


TCP = [0, 0, 0, 1, 0, 0, 0]


class LocalBackend:
    limits = np.tile([-1.0, 1.0], (7, 1))
    jacobian = np.c_[np.diag([0.25, 0.25, 0.25, 1.0, 1.0, 1.0]), np.zeros(6)]

    def pose(self, q, tcp):
        return self.jacobian @ q

    def pose_jacobian(self, q, tcp):
        return self.pose(q, tcp), self.jacobian


def make_core():
    core = servo.DifferentialServo(LocalBackend())
    core.reset(np.zeros(7), TCP)
    return core


def assert_joint_guards(core, before, dt):
    assert np.max(np.abs(core.velocity)) <= core.config.joint_velocity + 1e-9
    assert np.max(np.abs(core.velocity - before)) <= core.config.joint_acceleration * dt + 1e-9
    assert np.all(core.q >= core.lower - 1e-9)
    assert np.all(core.q <= core.upper + 1e-9)


def test_default_reference_is_independent_of_delayed_or_oscillating_encoder_error():
    direct, delayed = make_core(), make_core()
    assert not direct.config.measured_feedback
    assert not direct.config.automatic_bias_compensation
    history = [np.zeros(7) for _ in range(31)]
    previous = np.zeros(6)
    for tick in range(600):
        if tick % 2 == 0:
            t = tick * 0.01
            goal = np.array([0.003 * np.sin(t * 2), 0.001 * np.sin(t), 0, 0, 0, 0.01 * np.sin(t)])
            delta = goal - previous
            for core in (direct, delayed):
                core.accept_delta(delta, input_dt=0.02)
            previous = goal
        old = delayed.velocity.copy()
        direct.step(0.01, measured_q=direct.q)
        feedback = history[-31] + 0.025 * np.sin(tick * 0.12 + np.arange(7))
        delayed.step(0.01, measured_q=feedback)
        history.append(delayed.q.copy())
        np.testing.assert_allclose(delayed.q, direct.q, atol=1e-13, rtol=0)
        np.testing.assert_allclose(delayed.velocity, direct.velocity, atol=1e-13, rtol=0)
        assert_joint_guards(delayed, old, 0.01)


@pytest.mark.parametrize("input_period", [0.02, 0.03, 0.04])
def test_small_endpoint_step_remains_fast_without_adding_the_same_delta_twice(input_period):
    core = make_core()
    distance = 10e-6
    core.accept_delta([distance, 0, 0, 0, 0, 0], input_dt=input_period)
    positions = []
    for _ in range(100):
        old = core.velocity.copy()
        core.step(0.01, measured_q=core.q)
        positions.append(core.pose(core.q)[0])
        assert_joint_guards(core, old, 0.01)
    # The old endpoint P + full delta/period exceeded the goal by about 30%.
    # Tiny residual overshoot remains possible with velocity regularization.
    assert max(positions) <= distance * 1.01
    first_ninety = next(i for i, x in enumerate(positions, start=1) if x >= distance * 0.9)
    assert first_ninety * 0.01 <= input_period + 0.01
    assert positions[-1] == pytest.approx(distance, abs=1e-9)


def test_eighty_millisecond_sample_is_not_consumed_as_a_forty_millisecond_step():
    core = make_core()
    distance = 10e-6
    core.accept_delta([distance, 0, 0, 0, 0, 0], input_dt=0.08)
    positions = []
    for _ in range(8):
        core.step(0.01, measured_q=core.q)
        positions.append(core.pose(core.q)[0])
    assert 0.40 * distance < positions[3] < 0.60 * distance
    assert 0.95 * distance < positions[7] < 1.01 * distance


def test_fractional_final_interval_does_not_integrate_an_extra_full_tick():
    core = make_core()
    distance = 10e-6
    core.accept_delta([distance, 0, 0, 0, 0, 0], input_dt=0.025)
    positions = []
    for dt in [0.01, 0.01, 0.01] + [0.01] * 30:
        old = core.velocity.copy()
        core.step(dt, measured_q=core.q)
        positions.append(core.pose(core.q)[0])
        assert_joint_guards(core, old, dt)
    assert max(positions) <= distance * 1.01
    assert positions[2] >= distance * 0.99


def test_roundoff_only_input_is_a_heartbeat_and_cannot_refresh_motion_intent():
    core = make_core()
    core.accept_delta([0.001, 0, 0, 0, 0, 0], input_dt=0.02)
    core.step(0.01, measured_q=core.q)
    original_target = core.target.copy()
    quiet_before = core.quiet_time
    before, after = core.accept_delta(np.array([0, 0, 0, 1e-27, -1e-28, 1e-27]), input_dt=0.02)
    np.testing.assert_array_equal(before, original_target)
    np.testing.assert_array_equal(after, original_target)
    np.testing.assert_array_equal(core.target, original_target)
    assert not core.motion_intent
    core.step(0.01, measured_q=core.q)
    assert core.quiet_time > quiet_before


@pytest.mark.parametrize("input_period", [0.02, 0.03, 0.08])
def test_finite_steps_and_reversals_preserve_joint_acceleration_and_limits(input_period):
    core = make_core()
    core.reset(np.array([0.95, -0.95, 0, 0, 0, 0, 0.2]), TCP)
    rng = np.random.default_rng(15)
    for tick in range(700):
        if tick % 3 == 0:
            direction = 1 if (tick // 21) % 2 == 0 else -1
            delta = direction * np.array([0.01, -0.01, 0.005, 0.01, 0, -0.01])
            core.accept_delta(delta, input_dt=input_period)
        dt = float(rng.uniform(0.005, 0.01))
        old = core.velocity.copy()
        core.step(dt, measured_q=core.q)
        assert_joint_guards(core, old, dt)
    for _ in range(100):
        old = core.velocity.copy()
        core.step(0.01, measured_q=core.q, braking=True)
        assert_joint_guards(core, old, 0.01)
    np.testing.assert_allclose(core.velocity, 0, atol=1e-12)


@pytest.fixture
def stationary_worker(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(servo, "time", SimpleNamespace(
        monotonic=lambda: clock.now, time=lambda: clock.now,
        perf_counter=time.perf_counter, sleep=time.sleep,
    ))
    robot = SimpleNamespace(q=np.zeros(7), writes=[], age=0.0)
    robot.get_joint_angles = lambda: SimpleNamespace(msg=robot.q.copy(), timestamp=clock.now - robot.age)
    robot.get_arm_status = lambda: SimpleNamespace(
        msg=SimpleNamespace(arm_status=0, ctrl_mode=1), timestamp=clock.now - robot.age)
    robot.get_joints_enable_status_list = lambda: [True] * 7
    robot.get_tcp_pose = lambda: SimpleNamespace(msg=LocalBackend().pose(robot.q, TCP), timestamp=clock.now)

    def write(q):
        robot.q = np.asarray(q).copy()
        robot.writes.append((clock.now, robot.q.copy()))

    robot.move_js = write
    worker = servo.ArmServoWorker(robot, LocalBackend())
    worker.thread = object()
    worker.set_enabled(True)
    worker.submit([0.001, 0, 0, 0, 0, 0], TCP, None)
    return clock, robot, worker


def test_roundoff_heartbeats_allow_idle_hold_without_endless_joint_updates(stationary_worker):
    clock, robot, worker = stationary_worker
    for _ in range(60):
        clock.now += 0.01
        worker.submit([0, 0, 0, 1e-27, -1e-28, 1e-27], TCP, None)
        worker.tick(clock.now)
    assert not worker.active
    assert worker.enabled and worker.holding
    sent = len(robot.writes)
    held = worker.core.q.copy()
    for _ in range(60):
        clock.now += 0.01
        worker.submit([0, 0, 0, 1e-27, -1e-28, 1e-27], TCP, None)
        worker.tick(clock.now)
    assert len(robot.writes) == sent
    np.testing.assert_array_equal(worker.core.q, held)


@pytest.mark.parametrize("fault", ["stale", "tracking"])
def test_disabling_measured_task_feedback_does_not_disable_encoder_safety(stationary_worker, fault):
    clock, robot, worker = stationary_worker
    if fault == "stale":
        robot.age = 0.2
    else:
        robot.q[0] = worker.config.tracking_error + 0.01
    clock.now += 0.01
    sent = len(robot.writes)
    with pytest.raises(RuntimeError, match="Stale|tracking error"):
        worker.tick(clock.now)
    assert len(robot.writes) == sent
