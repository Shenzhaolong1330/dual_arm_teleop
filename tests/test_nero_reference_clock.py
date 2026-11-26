"""Wall-clock reference budgets must not extend on late servo cycles.

The fake robot follows commands immediately. These tests verify timing and
command bounds only; they do not model the physical JS controller's latency.
"""
from types import SimpleNamespace
import time

import numpy as np
import pytest

from robots.dual_agilex_nero import cartesian_servo as servo


TCP = [0, 0, 0, 1, 0, 0, 0]


class ClockBackend:
    limits = np.tile([-1.0, 1.0], (7, 1))
    jacobian = np.c_[np.diag([0.25, 0.25, 0.25, 1.0, 1.0, 1.0]), np.zeros(6)]

    def pose(self, q, tcp):
        return self.jacobian @ q

    def pose_jacobian(self, q, tcp):
        return self.pose(q, tcp), self.jacobian


@pytest.fixture
def timed_worker(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(servo, "time", SimpleNamespace(
        monotonic=lambda: clock.now, time=lambda: clock.now,
        perf_counter=time.perf_counter, sleep=time.sleep,
    ))
    backend = ClockBackend()
    robot = SimpleNamespace(q=np.zeros(7), writes=[])
    robot.get_joint_angles = lambda: SimpleNamespace(msg=robot.q.copy(), timestamp=clock.now)
    robot.get_arm_status = lambda: SimpleNamespace(
        msg=SimpleNamespace(arm_status=0, ctrl_mode=1), timestamp=clock.now)
    robot.get_joints_enable_status_list = lambda: [True] * 7
    robot.get_tcp_pose = lambda: SimpleNamespace(msg=backend.pose(robot.q, TCP), timestamp=clock.now)

    def write(q):
        robot.q = np.asarray(q).copy()
        robot.writes.append((clock.now, robot.q.copy()))

    robot.move_js = write
    worker = servo.ArmServoWorker(robot, backend)
    worker.thread = object()  # No OS control thread or hardware in these tests.
    worker.set_enabled(True)
    worker.submit(np.zeros(6), TCP, None)
    # Slightly below 80 ms avoids platform-dependent 0.08 boundary roundoff.
    clock.now += 0.079999
    worker.submit([0.0002, 0, 0, 0, 0, 0], TCP, None)
    assert worker.core.feedforward_period == pytest.approx(0.079999)
    return clock, robot, worker


def assert_bounds(worker, previous_q, previous_velocity, elapsed):
    dt = min(elapsed, 1.0 / worker.config.rate_hz)
    assert np.max(np.abs(worker.core.velocity)) <= worker.config.joint_velocity + 1e-9
    assert np.max(np.abs(worker.core.velocity - previous_velocity)) <= (
        worker.config.joint_acceleration * dt + 1e-9)
    np.testing.assert_allclose(
        worker.core.q - previous_q, worker.core.velocity * dt, atol=1e-13, rtol=0)
    assert np.all(worker.core.q >= worker.core.lower - 1e-9)
    assert np.all(worker.core.q <= worker.core.upper + 1e-9)


@pytest.mark.parametrize("late_period", [0.015, 0.020, 0.040])
def test_late_cycles_consume_the_input_budget_in_wall_time_without_catchup(
    timed_worker, late_period,
):
    clock, _, worker = timed_worker
    started = clock.now
    deadline = worker.reference_deadline
    for _ in range(int(np.ceil(0.08 / late_period))):
        old_q, old_velocity = worker.core.q.copy(), worker.core.velocity.copy()
        clock.now += late_period
        worker.tick(clock.now)
        assert_bounds(worker, old_q, old_velocity, late_period)
        assert worker.core.feedforward_remaining <= max(0.0, deadline - clock.now) + 1e-9
    assert clock.now - started >= 0.079999
    assert worker.core.feedforward_remaining == pytest.approx(0.0, abs=1e-9)
    assert worker.fault is None


def test_late_cycle_deadline_is_not_relaxed_by_wall_clock_reference_tracking(timed_worker):
    clock, robot, worker = timed_worker
    clock.now += worker.config.deadline_timeout + 0.001
    old_q = worker.core.q.copy()
    writes = len(robot.writes)
    with pytest.raises(RuntimeError, match="scheduling deadline missed"):
        worker.tick(clock.now)
    assert len(robot.writes) == writes
    np.testing.assert_array_equal(worker.core.q, old_q)


def test_expired_sample_cannot_keep_driving_posture_with_its_old_velocity():
    cores = []
    for _ in range(2):
        core = servo.DifferentialServo(ClockBackend())
        initial = np.zeros(7)
        initial[6] = 0.05  # A pure redundant coordinate for this local model.
        core.reset(initial, TCP)
        core.posture = np.zeros(7)
        core.accept_delta([10e-6, 0, 0, 0, 0, 0], input_dt=0.02)
        for _ in range(2):
            core.step(0.01, measured_q=core.q)
        assert core.feedforward_remaining == pytest.approx(0.0, abs=1e-12)
        assert core.motion_intent  # No zero heartbeat is needed to expire a sample.
        cores.append(core)
    actual, expected = cores
    assert np.linalg.norm(actual.feedforward) > 0
    expected.cancel_feedforward()
    for _ in range(3):
        actual.step(0.01, measured_q=actual.q)
        expected.step(0.01, measured_q=expected.q)
        np.testing.assert_allclose(actual.velocity, expected.velocity, atol=1e-13, rtol=0)
        np.testing.assert_allclose(actual.q, expected.q, atol=1e-13, rtol=0)
    assert actual.nullspace_velocity < 1e-9


def test_zero_heartbeat_cancels_unconsumed_wall_clock_budget(timed_worker):
    clock, _, worker = timed_worker
    clock.now += 0.015
    worker.tick(clock.now)
    assert worker.core.feedforward_remaining > 0
    worker.submit(np.zeros(6), TCP, None)
    assert worker.core.feedforward_remaining == 0
    assert worker.reference_deadline is None
    clock.now += 0.015
    worker.tick(clock.now)
    assert worker.core.reference_horizon == 0
    assert not worker.core.motion_intent
