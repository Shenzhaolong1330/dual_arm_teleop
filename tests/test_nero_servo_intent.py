"""Reproduce rapid clutch edges and stationary redundancy without hardware."""
from types import SimpleNamespace
import time

import numpy as np
import pytest

from robots.dual_agilex_nero import cartesian_servo as servo

TCP = [0, 0, 0, 1, 0, 0, 0]


class Backend:
    limits = np.tile([-1., 1.], (7, 1))

    def pose(self, q, tcp):
        return np.asarray(q[:6]).copy()

    def pose_jacobian(self, q, tcp):
        return self.pose(q, tcp), np.eye(6, 7)


@pytest.fixture
def rig(monkeypatch):
    clock = SimpleNamespace(now=100.)
    monkeypatch.setattr(servo, 'time', SimpleNamespace(
        monotonic=lambda: clock.now, time=lambda: clock.now,
        perf_counter=time.perf_counter, sleep=time.sleep))
    robot = SimpleNamespace(q=np.zeros(7), writes=[], code=0, age=0.)
    robot.get_joint_angles = lambda: SimpleNamespace(msg=robot.q.copy(), timestamp=clock.now-robot.age)
    robot.get_arm_status = lambda: SimpleNamespace(
        msg=SimpleNamespace(arm_status=robot.code, ctrl_mode=1), timestamp=clock.now-robot.age)
    robot.get_joints_enable_status_list = lambda: [True]*7
    robot.get_tcp_pose = lambda: SimpleNamespace(msg=robot.q[:6].copy(), timestamp=clock.now)

    def write(q):
        robot.q = np.asarray(q).copy()
        robot.writes.append((clock.now, robot.q.copy()))

    robot.move_js = write
    worker = servo.ArmServoWorker(robot, Backend())
    worker.thread = object()  # ticks are deterministic, never start a real thread
    worker.set_enabled(True)
    worker.submit(np.array([.01, 0, 0, 0, 0, 0]), TCP, None)
    worker.core.velocity[0] = .12
    return clock, robot, worker


def advance(clock, worker, heartbeat=True):
    clock.now += .01
    if heartbeat:
        worker.submit(np.zeros(6), TCP, None)
    before = worker.core.velocity.copy()
    worker.tick(clock.now)
    assert np.max(np.abs(worker.core.velocity-before)) <= .02000001
    assert np.all(worker.core.q >= worker.core.lower-1e-10)
    assert np.all(worker.core.q <= worker.core.upper+1e-10)


@pytest.mark.parametrize('release_ticks', [0, 1, 3, 5])
def test_fast_regrip_brakes_then_anchors_without_replaying_deltas(rig, release_ticks):
    clock, robot, worker = rig
    worker.set_enabled(False)
    for _ in range(release_ticks):
        advance(clock, worker, heartbeat=False)
    status = worker.set_enabled(True)  # old implementation raises here
    assert status['reengage_pending']
    count = len(robot.writes)
    for _ in range(10):
        if not worker.active:
            break
        before, after = worker.submit(np.array([.01, 0, 0, 0, 0, 0]), TCP, None)
        np.testing.assert_array_equal(before, after)
        advance(clock, worker)
    assert worker.enabled and not worker.active and not worker.stopping
    assert not worker.reengage_pending and worker.fault is None
    stopped_q = robot.q.copy()
    assert robot.writes[-1][1][0] < .005  # old 10 mm goal was cancelled
    before, after = worker.submit(np.zeros(6), TCP, None)
    np.testing.assert_allclose(before, stopped_q[:6])
    np.testing.assert_array_equal(before, after)
    assert not worker.active
    count = len(robot.writes)
    for _ in range(20):
        advance(clock, worker)
    assert len(robot.writes) == count
    worker.submit(np.array([.0002, 0, 0, 0, 0, 0]), TCP, None)
    advance(clock, worker)
    assert worker.active
    assert np.max(np.abs(robot.q-stopped_q)) <= .000200001


@pytest.mark.parametrize('cancel', ['release', 'watchdog', 'writer'])
def test_pending_regrip_cannot_survive_release_timeout_or_another_writer(rig, cancel):
    clock, robot, worker = rig
    worker.set_enabled(False)
    worker.set_enabled(True)
    if cancel == 'writer':
        worker.pause()
    elif cancel == 'release':
        worker.set_enabled(False)
    else:
        worker.last_input -= .2
    for _ in range(10):
        advance(clock, worker, heartbeat=False)
    assert not worker.enabled and not worker.active and not worker.reengage_pending
    count = len(robot.writes)
    assert worker.submit(np.ones(6)*.001, TCP, None) is None
    assert len(robot.writes) == count


@pytest.mark.parametrize('fault', ['status', 'stale'])
def test_pending_regrip_still_checks_readiness_before_receipt(rig, fault):
    clock, robot, worker = rig
    worker.set_enabled(False)
    worker.set_enabled(True)
    if fault == 'status':
        robot.code = 1
    else:
        robot.age = 1.
    count = len(robot.writes)
    with pytest.raises(RuntimeError):
        worker.submit(np.zeros(6), TCP, None)
    assert len(robot.writes) == count


def test_zero_input_does_not_restore_old_redundant_posture():
    core = servo.DifferentialServo(Backend())
    core.reset(np.zeros(7), TCP)
    core.accept_delta([.001, 0, 0, 0, 0, 0], input_dt=.02)
    core.q[6] = .05  # redundancy accumulated during earlier operator motion
    core.accept_delta(np.zeros(6), input_dt=.02)
    before = core.q.copy()
    for _ in range(100):
        core.step(.01, measured_q=core.q)
        assert core.nullspace_velocity < 1e-9
    assert core.q[6] == before[6]
    assert abs(core.q[0]-.001) < 1e-8  # task can finish without elbow restoration


def test_tiny_task_cannot_wake_full_speed_posture_restoration():
    core=servo.DifferentialServo(Backend())
    core.reset(np.zeros(7),TCP)
    core.q[6]=.05
    max_null=0.
    for tick in range(200):
        if tick%3==0:
            core.accept_delta([.0002*(-1 if tick%6 else 1),0,0,0,0,0],input_dt=.03)
        core.step(.01,measured_q=core.q)
        max_null=max(max_null,core.nullspace_velocity)
    assert max_null<.0007  # old independent restoration could request 0.08 rad/s
    assert abs(core.q[6]-.05)<.0015
    core.accept_delta(np.zeros(6),input_dt=.03)
    for _ in range(100):core.step(.01,measured_q=core.q)
    assert core.nullspace_velocity<1e-9


def test_existing_null_velocity_stops_with_acceleration_continuity():
    core = servo.DifferentialServo(Backend())
    core.reset(np.zeros(7), TCP)
    core.velocity[6] = .12
    for _ in range(12):
        before = core.velocity.copy()
        core.step(.01)
        assert np.max(np.abs(core.velocity-before)) <= .02000001
    assert abs(core.velocity[6]) < 1e-9


def test_stationary_reference_is_independent_of_delayed_encoder_error():
    cores = [servo.DifferentialServo(Backend()) for _ in range(2)]
    for c in cores:
        c.reset(np.zeros(7), TCP)
    for tick in range(200):
        if tick % 3 == 0:
            for c in cores:
                c.accept_delta([.0002, 0, 0, 0, 0, 0], input_dt=.03)
                c.accept_delta(np.zeros(6), input_dt=.03)
        cores[0].step(.01, measured_q=cores[0].q)
        cores[1].step(.01, measured_q=np.zeros(7))
        np.testing.assert_allclose(cores[0].q, cores[1].q, atol=1e-12)


def test_idle_default_stops_writes_without_long_cartesian_settling(rig):
    clock, robot, worker = rig
    for _ in range(50):
        advance(clock, worker)
    assert worker.holding and worker.enabled and not worker.active
    assert worker.settle_started is None
    assert worker.status()['idle_settling'] is False
    assert robot.writes[-1][0]-100 < .25
    count = len(robot.writes)
    for _ in range(100):
        advance(clock, worker)
    assert len(robot.writes) == count


def test_same_grip_pause_preserves_unfinished_goal_and_adds_only_new_delta(rig):
    clock,robot,worker=rig
    # Freeze after bounded braking before the original 10 mm goal is reached.
    goal=worker.core.target.copy()
    for _ in range(50):
        advance(clock,worker)
    assert worker.holding and not worker.active
    assert abs(worker.core.q[0]-goal[0])>.0005
    held=worker.core.q.copy();writes=len(robot.writes)
    for _ in range(20):
        advance(clock,worker)
    assert len(robot.writes)==writes
    clock.now+=.01
    delta=np.array([.0002,0,0,0,0,0])
    before,after=worker.submit(delta,TCP,None)
    np.testing.assert_allclose(before,goal,atol=1e-12)
    np.testing.assert_allclose(after,servo.integrate_pose(goal,delta),atol=1e-12)
    np.testing.assert_array_equal(worker.core.q,held)
    np.testing.assert_array_equal(worker.core.velocity,0)
    np.testing.assert_array_equal(worker.core.posture,held)
    advance(clock,worker)
    assert np.max(np.abs(worker.core.q-held))<=.000200001


def test_first_teleop_sized_frame_has_no_second_start_deadband(rig):
    clock, robot, worker = rig
    worker.pause()
    worker.set_enabled(True)
    worker.submit(np.array([.0002, 0, 0, 0, 0, 0]), TCP, None)
    assert worker.active  # previously required a second 0.2 mm frame
    advance(clock, worker)
    assert len(robot.writes) == 1
    assert robot.q[0] > 0


def test_coupled_null_constraint_with_acceleration_limits_and_changing_task():
    class Coupled(Backend):
        def pose_jacobian(self, q, tcp):
            j = np.c_[np.eye(6), np.array([1., -.3, .2, -.5, .4, .1])]
            return j@q, j

    core = servo.DifferentialServo(Coupled())
    core.reset(np.zeros(7), TCP)
    rng = np.random.default_rng(71)
    for tick in range(600):
        if tick % 5 == 0:
            core.accept_delta(rng.uniform(-.0005, .0005, 6), input_dt=.02)
        elif tick % 5 == 2:
            core.accept_delta(np.zeros(6), input_dt=.02)
        previous = core.velocity.copy()
        core.step(.01, measured_q=core.q)
        assert np.max(np.abs(core.velocity-previous)) <= .02000001
        assert np.max(np.abs(core.velocity)) <= core.config.joint_velocity+1e-9
        assert np.all(core.q >= core.lower-1e-9)
        assert np.all(core.q <= core.upper+1e-9)
    core.accept_delta(np.zeros(6), input_dt=.02)
    for _ in range(100):
        core.step(.01, measured_q=core.q)
    assert core.nullspace_velocity < 1e-8


def test_known_heartbeat_period_is_used_on_first_motion_frame(rig):
    clock, robot, worker = rig
    worker.pause()
    worker.set_enabled(True)
    worker.submit(np.zeros(6), TCP, None)
    clock.now += 1/30
    worker.submit(np.array([.0002, 0, 0, 0, 0, 0]), TCP, None)
    clock.now += .01
    worker.tick(clock.now)
    assert len(robot.writes) == 1
    # One 0.2 mm sample starts now, instead of waiting another input frame;
    # The first 10 ms consumes 10/33.3 of this sample once, without adding
    # a second proportional push towards its already-integrated endpoint.
    assert .00005 < robot.q[0] < .00007
    assert abs(worker.core.velocity[0]) <= .02000001


def test_rank_deficient_stationary_task_preserves_feasible_limits():
    class Singular(Backend):
        def pose_jacobian(self, q, tcp):
            j = np.c_[np.eye(6), np.array([1., -.3, .2, -.5, .4, .1])]
            j[2] = 0
            return j@q, j

    core = servo.DifferentialServo(Singular())
    core.reset(np.zeros(7), TCP)
    for tick in range(500):
        if tick<300:
            core.accept_delta([.01,0,.01,0,0,0], input_dt=.02)
        else:
            core.accept_delta(np.zeros(6), input_dt=.02)
        previous=core.velocity.copy()
        core.step(.01)
        assert np.max(np.abs(core.velocity-previous)) <= .02000001
        assert np.all(core.q>=core.lower-1e-9) and np.all(core.q<=core.upper+1e-9)
    assert core.nullspace_velocity < 1e-8
