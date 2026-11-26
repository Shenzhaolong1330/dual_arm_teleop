"""Hardware-free control invariants, lifecycle barriers and wire receipts."""
import ast
from types import SimpleNamespace
from dataclasses import replace
import time

import numpy as np
import pytest

from robots.dual_agilex_nero.cartesian_servo import (
    ArmServoWorker, DifferentialServo, ServoConfig, install_server,
)
from robots.dual_agilex_nero.install_cartesian_servo import patch_source
from robots.dual_agilex_nero.physical_protocol import PhysicalProtocolMixin, validate_receipt


TCP = [0, 0, 0, 1, 0, 0, 0]


class LinearBackend:
    limits = np.tile([-1., 1.], (7, 1))

    def pose_jacobian(self, q, tcp):
        return q[:6].copy(), np.c_[np.eye(6), np.zeros(6)]


def test_reachable_tracking_velocity_acceleration_and_settling():
    core = DifferentialServo(LinearBackend())
    core.reset(np.zeros(7), TCP)
    core.accept_delta([.025, -.015, .01, 0, 0, .1])
    old_v = core.velocity.copy()
    for _ in range(500):
        core.step(.01)
        assert np.max(np.abs(core.velocity)) <= .8 + 1e-10
        assert np.max(np.abs(core.velocity - old_v)) <= .02 + 1e-10
        old_v = core.velocity.copy()
    np.testing.assert_allclose(core.q[:6], core.target, atol=2e-5)


def test_unreachable_singular_target_does_not_wind_up_or_leave_limits():
    class Singular(LinearBackend):
        def pose_jacobian(self, q, tcp):
            pose, jac = super().pose_jacobian(q, tcp)
            jac[2] = 0
            pose[2] = 0
            return pose, jac
    core = DifferentialServo(Singular())
    core.reset(np.zeros(7), TCP)
    for _ in range(1200):
        core.accept_delta([.01, 0, .01, 0, 0, 0])
        core.step(.01)
        assert np.all(core.q >= core.lower - 1e-10)
        assert np.all(core.q <= core.upper + 1e-10)
        now, _ = core.backend.pose_jacobian(core.q, TCP)
        assert np.linalg.norm(core.target[:3] - now[:3]) <= .041
    assert core.target[2] < .041
    assert core.q[0] > .8


def test_reverse_command_and_watchdog_braking_are_acceleration_limited():
    core = DifferentialServo(LinearBackend())
    core.reset(np.zeros(7), TCP)
    for i in range(200):
        old = core.velocity.copy()
        core.accept_delta([.01 if i < 100 else -.01, 0, 0, 0, 0, 0])
        core.step(.01)
        assert np.max(np.abs(core.velocity - old)) <= .02000001
    for _ in range(50):
        old = core.velocity.copy()
        core.step(.01, braking=True)
        assert np.max(np.abs(core.velocity - old)) <= .02000001
    np.testing.assert_allclose(core.velocity, 0, atol=1e-10)


def test_joint_limit_damper_remains_feasible_with_scheduler_jitter():
    core = DifferentialServo(LinearBackend())
    core.reset(np.zeros(7), TCP)
    rng = np.random.default_rng(8)
    for _ in range(3000):
        dt = float(rng.uniform(.005, .01))
        before = core.velocity.copy()
        core.accept_delta([.01, 0, 0, 0, 0, 0])
        core.step(dt)
        assert np.max(np.abs(core.velocity-before)) <= 2*dt + 1e-9
        assert np.all(core.q <= core.upper+1e-9)
    assert core.q[0] > .99


def test_measured_task_feedback_corrects_actuator_bias_and_lag():
    core = DifferentialServo(LinearBackend(), ServoConfig(automatic_bias_compensation=True))
    core.reset(np.zeros(7), TCP)
    core.accept_delta([.002, 0, 0, 0, 0, 0])
    measured = np.zeros(7)
    bias = np.array([.003, 0, 0, 0, 0, 0, 0])
    for _ in range(700):
        old_velocity = core.velocity.copy()
        q = core.step(.01, measured_q=measured)
        measured += .1 * (q-bias-measured)
        assert np.max(np.abs(core.velocity-old_velocity)) <= .02000001
    assert abs(measured[0]-.002) < 1e-5
    assert abs(core.q[0]-.005) < 1e-5


@pytest.mark.parametrize("delay", [0, 5, 10, 18, 25, 35])
def test_delayed_actuator_does_not_oscillate_on_stationary_target(delay):
    core = DifferentialServo(LinearBackend(), ServoConfig(automatic_bias_compensation=True))
    core.reset(np.zeros(7), TCP)
    core.accept_delta([.001, 0, 0, 0, 0, 0])
    history = [np.zeros(7)]*(delay+1)
    for i in range(1500):
        measured = history[-delay-1].copy()
        measured[0] -= .003
        measured[0] += .00005*np.sin(i*.02)
        command = core.step(.01, measured_q=measured)
        history.append(command)
        assert np.max(np.abs(core.bias)) <= core.config.bias_maximum+1e-10
        assert abs(command[0]) < .008
    assert np.ptp(np.array(history[-400:])[:, 0]) < .0003
    assert abs(history[-1][0]-.004) < .0003


def test_redundant_joints_are_not_pulled_back_to_old_clutch_posture():
    class Redundant(LinearBackend):
        def pose_jacobian(self, q, tcp):
            jacobian=np.c_[np.eye(6), np.array([1,0,0,0,0,0])]
            return jacobian @ q, jacobian
    core=DifferentialServo(Redundant())
    q=np.zeros(7); q[0]=.1; q[6]=-.1
    core.reset(q,TCP)
    core.posture=np.zeros(7)
    for _ in range(300):core.step(.01,measured_q=q)
    np.testing.assert_allclose(core.q,q,atol=1e-10)


def test_closed_cartesian_loops_do_not_accumulate_redundant_posture_drift():
    class CurvedRedundancy(LinearBackend):
        def pose_jacobian(self, q, tcp):
            co, si = np.cos(q[6]), np.sin(q[6])
            pose = np.r_[q[0]*co, q[1]+q[0]*si, q[2:6]]
            jac = np.zeros((6, 7))
            jac[0, 0], jac[0, 6] = co, -q[0]*si
            jac[1, 0], jac[1, 1], jac[1, 6] = si, 1., q[0]*co
            jac[2:6, 2:6] = np.eye(4)
            return pose, jac
    backend = CurvedRedundancy()
    core = DifferentialServo(backend)
    initial = np.array([.25, 0, 0, 0, 0, 0, .2])
    core.reset(initial, TCP)
    before = core.target.copy()
    null = np.linalg.svd(backend.pose_jacobian(initial, TCP)[1], full_matrices=True)[2][-1]
    previous = np.zeros(6)
    for tick in range(2000):  # 10 closed loops; a changing Jacobian, not a constant fake
        if tick % 2 == 0:
            theta = np.pi*tick*.01
            wanted = np.array([.05*(np.cos(theta)-1), .05*np.sin(theta), 0, 0, 0, 0])
            core.accept_delta(wanted-previous, input_dt=.02)
            previous = wanted
        core.step(.01)
    core.accept_delta(-previous)
    for _ in range(200):
        core.step(.01)
    assert abs(null @ (core.q-initial)) < .001
    np.testing.assert_allclose(backend.pose_jacobian(core.q, TCP)[0], before, atol=1e-5)


def test_redundancy_objective_does_not_change_linear_tcp_task_or_outlive_input():
    core = DifferentialServo(LinearBackend())
    core.reset(np.zeros(7), TCP)
    core.accept_delta([.003, 0, 0, 0, 0, 0], input_dt=.02)
    core.q[6] = .03  # perturb only the unobservable coordinate after motion starts
    # Restoration has only this 20 ms sample's velocity evidence. It must
    # neither alter the observable TCP nor keep restoring posture for seconds.
    for _ in range(4):
        core.step(.01)
    held_redundant_joint = core.q[6]
    for _ in range(400):
        core.step(.01)
    assert core.q[6] == pytest.approx(held_redundant_joint,abs=1e-10)
    assert .029 < core.q[6] <= .03
    assert abs(core.q[0]-.003) < 1e-5


def test_feedforward_holds_one_period_and_zero_input_cancels_it():
    core = DifferentialServo(LinearBackend())
    core.reset(np.zeros(7), TCP)
    core.accept_delta([.001, 0, 0, 0, 0, 0], input_dt=.02)
    core.step(.01)
    assert core.feedforward_remaining == pytest.approx(.01)
    core.accept_delta(np.zeros(6), input_dt=.02)
    np.testing.assert_array_equal(core.feedforward, 0)
    assert core.feedforward_remaining == 0


def test_stationary_bias_correction_is_not_multi_second_crawl():
    core = DifferentialServo(LinearBackend(), ServoConfig(automatic_bias_compensation=True))
    core.reset(np.zeros(7), TCP)
    core.accept_delta([.001, 0, 0, 0, 0, 0])
    history = [np.zeros(7)] * 36  # 350 ms pure transport delay
    reached = False
    for _ in range(120):
        measured = history[-36].copy()
        measured[0] -= .003
        history.append(core.step(.01, measured_q=measured))
        reached |= abs(measured[0] - .001) < .0003
        assert abs(history[-1][0]) < .006
    assert reached, "Stationary 3 mrad bias should correct within 1.2 seconds in this delayed model"


def test_encoder_hold_jitter_does_not_starve_other_joint_bias_correction():
    core = DifferentialServo(LinearBackend(), ServoConfig(automatic_bias_compensation=True))
    core.reset(np.zeros(7), TCP)
    core.accept_delta([0, .001, 0, 0, 0, 0])
    history = [np.zeros(7)] * 11
    for tick in range(1500):
        measured = history[-11].copy()
        measured[0] += .0002 * (-1 if tick % 2 else 1)
        measured[1] -= .003
        history.append(core.step(.01, measured_q=measured))
    assert abs(history[-1][1]-.004) < .0002
    assert abs(core.bias[1]-.003) < .0002


@pytest.mark.parametrize("delay", [0, 18, 35])
def test_experimental_moving_feedback_on_known_delayed_fake_actuator(delay):
    errors = []
    for gain in (1e-9, ServoConfig().feedback_gain):
        core = DifferentialServo(LinearBackend(), replace(ServoConfig(gain=24., automatic_bias_compensation=True, measured_feedback=True), feedback_gain=gain))
        core.reset(np.zeros(7), TCP)
        history = [np.zeros(7)] * (delay+1)
        previous = 0.
        motion_errors = []
        for tick in range(3000):
            wanted = .002*np.sin(np.pi*tick*.01) if tick < 1000 else 0.
            if tick % 2 == 0:
                core.accept_delta([wanted-previous, 0, 0, 0, 0, 0], input_dt=.02)
                previous = wanted
            measured = history[-delay-1].copy()
            measured[0] -= .003
            measured[0] += .00001*np.sin(tick*.02)
            history.append(core.step(.01, measured_q=measured))
            if 200 <= tick < 1000:
                motion_errors.append(abs(measured[0]-wanted))
            assert abs(core.q[0]) < .008
        errors.append(np.percentile(motion_errors, 95))
        assert np.ptp(np.array(history[-400:])[:, 0]) < .0003
    assert errors[1] < .75*errors[0]


@pytest.mark.parametrize("q", [np.full(7, 2.), np.full(7, np.nan)])
def test_invalid_initial_feedback_is_not_clamped_into_a_motion(q):
    with pytest.raises((ValueError, RuntimeError)):
        DifferentialServo(LinearBackend()).reset(q, TCP)


def fake_robot():
    robot = SimpleNamespace(q=np.zeros(7), writes=[], age=0., code=0)
    robot.get_joint_angles = lambda: SimpleNamespace(msg=robot.q.copy(), timestamp=time.time()-robot.age)
    robot.get_arm_status = lambda: SimpleNamespace(msg=SimpleNamespace(arm_status=robot.code, ctrl_mode=1),
                                                  timestamp=time.time()-robot.age)
    robot.get_joints_enable_status_list = lambda: [True]*7
    robot.get_tcp_pose = lambda: SimpleNamespace(msg=robot.q[:6], timestamp=time.time())
    def move(q):
        robot.q = np.array(q)
        robot.writes.append(q)
    robot.move_js = move
    return robot


def ready_worker():
    robot = fake_robot()
    worker = ArmServoWorker(robot, LinearBackend())
    worker.core.reset(robot.q, TCP)
    worker.core.accept_delta([.02, 0, 0, 0, 0, 0])
    worker.active = True
    worker.neutral_input = False
    worker.enabled = True
    worker.initialized = True
    worker.last_input = time.monotonic()
    worker.last_motion_input = worker.last_input
    worker.last_tick = time.monotonic() - .01
    return worker


@pytest.mark.parametrize("failure", ["stale", "disabled", "tracking", "deadline"])
def test_worker_fault_guards_never_send_target(failure):
    worker = ready_worker()
    if failure == "stale":
        worker.robot.age = 1
    elif failure == "disabled":
        worker.robot.code = 6
    elif failure == "tracking":
        worker.robot.q[0] = .3
    else:
        worker.last_tick -= 1
    with pytest.raises(RuntimeError):
        worker.tick()
    assert worker.robot.writes == []


def test_worker_pause_is_barrier_and_fault_is_exposed():
    worker = ready_worker()
    worker.tick()
    assert len(worker.robot.writes) == 1
    worker.pause()
    assert worker.last_sent_q is None
    worker.tick()
    assert len(worker.robot.writes) == 1
    worker.fault = "CAN write failed"
    with pytest.raises(RuntimeError, match="CAN write failed"):
        worker.raise_if_faulted()


def test_js_mode_selected_once_and_sdk_ownership_restored_before_other_writers():
    worker = ready_worker()
    robot = worker.robot
    robot.auto = True
    robot.mode_writes = []
    robot.get_auto_set_motion_mode_enabled = lambda: robot.auto
    robot.set_auto_set_motion_mode_enabled = lambda value: setattr(robot, "auto", value)
    robot.set_motion_mode = lambda value: robot.mode_writes.append(value)
    for _ in range(5):
        worker.last_tick = time.monotonic()-.01
        worker.tick()
    assert robot.mode_writes == ["js"]
    assert robot.auto is False
    worker.pause()
    assert robot.auto is True
    assert worker.auto_mode_before is None



def test_worker_watchdog_decelerates_then_becomes_inactive():
    worker = ready_worker()
    worker.core.velocity[0] = .1
    worker.last_input -= 1
    for _ in range(10):
        worker.last_tick = time.monotonic() - .01
        worker.tick()
    assert not worker.active
    np.testing.assert_allclose(worker.core.velocity, 0)
    assert not worker.enabled


def test_unarmed_and_stationary_grip_never_start_motion(monkeypatch):
    monkeypatch.setattr("threading.Thread.start", lambda thread: None)
    robot=fake_robot();worker=ArmServoWorker(robot,LinearBackend())
    assert worker.submit(np.array([.01,0,0,0,0,0]),TCP,None) is None
    worker.set_enabled(True)
    for i in range(300):
        jitter=.00005*np.sin(i*.07)
        last=.00005*np.sin((i-1)*.07) if i else 0.
        before,after=worker.submit(np.array([jitter-last,0,0,0,0,0]),TCP,None)
        np.testing.assert_array_equal(before,after)
    assert not worker.active
    assert worker.thread is None
    assert not robot.writes


def test_zero_heartbeat_does_not_reproject_or_refresh_motion_intent():
    core = DifferentialServo(LinearBackend())
    core.reset(np.zeros(7), TCP)
    core.target[0] = .02  # e.g. a reference change since the previous receipt
    core.quiet_time = .1
    before, after = core.accept_delta(np.zeros(6), input_dt=.02)
    np.testing.assert_array_equal(after, before)
    assert core.quiet_time == .1
    assert not core.feedback_streaming


def test_motion_then_idle_grip_holds_joint_reference_and_can_resume(monkeypatch):
    monkeypatch.setattr("threading.Thread.start", lambda thread: None)
    clock = SimpleNamespace(now=time.monotonic())
    monkeypatch.setattr("time.monotonic", lambda: clock.now)
    worker = ArmServoWorker(fake_robot(), LinearBackend())
    worker.set_enabled(True)

    def frame(delta):
        clock.now += .005
        receipt = worker.submit(np.array(delta), TCP, None)
        clock.now += .005
        worker.tick(clock.now)
        return receipt

    for _ in range(40):
        frame([.0002, 0, 0, 0, 0, 0])
    assert worker.active
    # Stop the hand but keep Grip and heartbeats. Include net-zero jitter and
    # actuator offset: neither may sustain indefinite IK/bias compensation.
    for i in range(200):
        worker.robot.q[1] -= .00001
        frame([.00005 * (-1 if i % 2 else 1), 0, 0, 0, 0, 0])
    assert worker.holding and worker.enabled and not worker.active
    writes = len(worker.robot.writes)
    held = worker.core.q.copy()
    held_bias = worker.core.bias.copy()
    for _ in range(500):
        frame([0]*6)
    assert len(worker.robot.writes) == writes
    np.testing.assert_array_equal(worker.core.q, held)
    np.testing.assert_array_equal(worker.core.bias, held_bias)
    before = worker.core.target.copy()
    receipt = frame([.0004, 0, 0, 0, 0, 0])
    assert worker.active and not worker.holding and worker.enabled
    np.testing.assert_allclose(receipt[0], before)
    assert np.max(np.abs(worker.core.q-held)) <= .00020001
    assert np.max(np.abs(worker.core.velocity)) <= .0200001


def test_continuous_motion_does_not_trigger_idle_hold(monkeypatch):
    monkeypatch.setattr("threading.Thread.start", lambda thread: None)
    clock = SimpleNamespace(now=time.monotonic())
    monkeypatch.setattr("time.monotonic", lambda: clock.now)
    worker = ArmServoWorker(fake_robot(), LinearBackend())
    worker.set_enabled(True)
    for i in range(300):
        clock.now += .005
        worker.submit(np.array([.0002, 0, 0, 0, 0, 0]), TCP, None)
        clock.now += .005
        worker.tick(clock.now)
        if i > 2:
            assert worker.active and not worker.holding


def advance_to_bounded_idle_hold(worker,monkeypatch):
    # Fresh heartbeats maintain Grip while the bounded stop reaches joint hold.
    clock=SimpleNamespace(now=time.monotonic())
    monkeypatch.setattr("time.monotonic",lambda:clock.now)
    worker.thread=object()  # only deterministic tick, no background fake-clock race
    for _ in range(180):
        clock.now+=.01
        worker.submit(np.zeros(6),TCP,None)
        worker.tick(clock.now)
        if worker.holding:
            return
    raise AssertionError("bounded settling failed to enter joint hold")


def test_idle_hold_still_requires_fresh_feedback_on_resumption(monkeypatch):
    monkeypatch.setattr("threading.Thread.start", lambda thread: None)
    worker = ready_worker()
    worker.last_motion_input -= 1
    advance_to_bounded_idle_hold(worker,monkeypatch)
    assert worker.holding
    writes = len(worker.robot.writes)
    worker.robot.age = 1
    # A held, initialized core must not bypass readiness checks when the next
    # intentional input arrives.
    with pytest.raises(RuntimeError, match="Stale"):
        worker.submit(np.array([.001, 0, 0, 0, 0, 0]), TCP, None)
    assert len(worker.robot.writes) == writes


@pytest.mark.parametrize("expire_via", ["tick", "submit"])
def test_input_watchdog_also_disarms_idle_hold_and_does_not_auto_resume(expire_via,monkeypatch):
    worker = ready_worker()
    worker.last_motion_input -= 1
    advance_to_bounded_idle_hold(worker,monkeypatch)
    assert worker.holding and worker.enabled and not worker.active
    writes = len(worker.robot.writes)
    worker.last_input -= 1
    if expire_via == "tick":
        worker.tick()
    assert worker.submit(np.array([.001, 0, 0, 0, 0, 0]), TCP, None) is None
    assert not worker.enabled
    assert len(worker.robot.writes) == writes
    worker.set_enabled(False)
    worker.set_enabled(True)
    assert worker.submit(np.zeros(6), TCP, None) is not None
    assert not worker.active


def test_explicit_grip_release_brakes_and_discards_old_target():
    worker=ready_worker();worker.core.velocity[0]=.1
    worker.set_enabled(False)
    assert worker.stopping
    for _ in range(20):
        worker.last_tick=time.monotonic()-.01
        worker.tick()
    assert not worker.active
    assert worker.submit(np.array([.01,0,0,0,0,0]),TCP,None) is None
    actual=worker.robot.q.copy()
    worker.set_enabled(True)
    before,after=worker.submit(np.zeros(6),TCP,None)
    np.testing.assert_allclose(before,actual[:6])
    np.testing.assert_allclose(after,before)
    assert not worker.active


def test_reclutch_keeps_applied_holding_offset_but_discards_old_physical_goal(monkeypatch):
    monkeypatch.setattr("threading.Thread.start", lambda thread: None)
    robot = fake_robot()
    worker = ArmServoWorker(robot, LinearBackend())
    old_command = np.array([.003, -.002, 0, 0, 0, 0, 0])
    worker.last_sent_q = old_command.copy()
    worker.last_sent_tcp = np.array(TCP)
    worker.set_enabled(True)
    before, after = worker.submit(np.zeros(6), TCP, None)
    np.testing.assert_array_equal(before, robot.q[:6])
    np.testing.assert_array_equal(after, before)
    np.testing.assert_allclose(worker.core.q, old_command)
    np.testing.assert_array_equal(worker.core.posture, old_command)
    np.testing.assert_allclose(worker.core.holding_offset, old_command-robot.q)
    np.testing.assert_array_equal(worker.core.bias, 0)
    assert not robot.writes
    worker.submit(np.array([.0003, 0, 0, 0, 0, 0]), TCP, None)
    worker.last_tick = time.monotonic()-.01
    worker.tick()
    assert np.max(np.abs(np.array(robot.writes[-1])-old_command)) <= .00020001
    worker.pause()
    robot.q = np.zeros(7)
    worker.set_enabled(True)
    worker.submit(np.zeros(6), TCP, None)
    np.testing.assert_array_equal(worker.core.bias, 0)
    np.testing.assert_array_equal(worker.core.holding_offset, 0)


def test_reclutch_does_not_clip_known_holding_command_into_a_joint_jump(monkeypatch):
    monkeypatch.setattr("threading.Thread.start", lambda thread: None)
    robot = fake_robot()
    worker = ArmServoWorker(robot, LinearBackend())
    old_command = np.array([.025, -.018, 0, 0, 0, 0, .016])
    worker.last_sent_q = old_command.copy()
    worker.last_sent_tcp = np.array(TCP)
    worker.set_enabled(True)
    worker.submit(np.zeros(6), TCP, None)
    assert not robot.writes
    np.testing.assert_allclose(worker.core.target, robot.q[:6])
    worker.submit(np.array([.001, 0, 0, 0, 0, 0]), TCP, None)
    worker.last_tick = time.monotonic()-.01
    worker.tick()
    assert np.max(np.abs(np.array(robot.writes[-1])-old_command)) <= .00020001
    assert np.max(np.abs(worker.core.bias)) <= worker.config.bias_maximum
    assert robot.writes[-1][6] == pytest.approx(old_command[6])


def test_reclutch_rejects_stale_cached_command_instead_of_replaying_it(monkeypatch):
    monkeypatch.setattr("threading.Thread.start", lambda thread: None)
    worker = ArmServoWorker(fake_robot(), LinearBackend())
    worker.last_sent_q = np.full(7, .1)
    worker.last_sent_tcp = np.array(TCP)
    worker.set_enabled(True)
    with pytest.raises(RuntimeError, match="reset before re-engaging"):
        worker.submit(np.array([.001, 0, 0, 0, 0, 0]), TCP, None)
    assert not worker.robot.writes


def test_teaching_mode_is_rejected_even_when_arm_enabled():
    robot=fake_robot()
    robot.get_arm_status=lambda:SimpleNamespace(msg=SimpleNamespace(arm_status=0,ctrl_mode=6),timestamp=time.time())
    worker=ArmServoWorker(robot,LinearBackend())
    with pytest.raises(RuntimeError,match="CAN control mode"):
        worker.set_enabled(True)
    assert not worker.enabled
    assert not robot.writes


def test_installer_is_idempotent_preserves_home_and_does_not_construct_server():
    source = """class NeroDualArmServer(PhysicalProtocolMixin):
    def __init__(self):
        raise RuntimeError('must never initialize hardware')
    home = [0, -.2, 0, 1.87, -.7, 0, 1.1]
if __name__ == '__main__':
    NeroDualArmServer()
"""
    patched = patch_source(source)
    assert patch_source(patched) == patched
    assert "home = [0, -.2, 0, 1.87, -.7, 0, 1.1]" in patched
    ast.parse(patched)


def test_v2_receipt_and_home_barrier_without_sdk(monkeypatch):
    import robots.dual_agilex_nero.cartesian_servo as module
    monkeypatch.setenv("NERO_CARTESIAN_SERVO", "differential")
    monkeypatch.setattr(module, "PinocchioBackend", lambda adapter: LinearBackend())
    monkeypatch.setattr(module.threading.Thread, "start", lambda thread: None)

    class Server(PhysicalProtocolMixin):
        tcp_offset = [0]*6
        limit_z = None
        left_ik_solver = None
        def left_robot_go_home(self):
            assert not self._cartesian_workers["left_robot"].active
            return "home"
    install_server(Server)
    server = Server()
    server.left_robot = fake_robot()
    server.set_cartesian_servo_enabled("left_robot", True)
    receipt = server.servo_p_OL_v2("left_robot", [.0003, 0, 0, 0, 0, 0], TCP)
    np.testing.assert_allclose(validate_receipt(receipt), [.0003, 0, 0, 0, 0, 0])
    assert server.get_teleop_protocol()["controller"] == "differential_servo"
    worker = server._cartesian_workers["left_robot"]
    writes_before = len(server.left_robot.writes)
    assert server.get_cartesian_servo_trace()["left_robot"][0]["event"] == "grip"
    assert len(server.left_robot.writes) == writes_before
    worker.fault = "test failure"
    with pytest.raises(RuntimeError, match="test failure"):
        server.get_ee_pose_v2("left")
    assert server.left_robot_go_home() == "home"
    assert worker.fault is None


def test_legacy_default_is_not_changed(monkeypatch):
    monkeypatch.delenv("NERO_CARTESIAN_SERVO", raising=False)
    class Server(PhysicalProtocolMixin):
        pass
    before = Server.servo_p_OL_v2
    install_server(Server)
    assert Server.servo_p_OL_v2 is before


def test_parallel_home_does_not_acquire_rpc_lock_from_executor_threads(monkeypatch):
    import threading
    monkeypatch.setenv("NERO_CARTESIAN_SERVO", "differential")
    main_thread = threading.get_ident()
    calls = []
    class Server(PhysicalProtocolMixin):
        left_robot = object()
        right_robot = object()
        def left_robot_go_home(self):
            assert threading.get_ident() != main_thread
            calls.append("left")
            return True
        def right_robot_go_home(self):
            assert threading.get_ident() != main_thread
            calls.append("right")
            return True
    install_server(Server)
    server = Server()
    assert server.robot_go_home() is True
    assert sorted(calls) == ["left", "right"]


def test_parallel_home_keeps_rpc_hub_heartbeats_running(monkeypatch):
    import gevent
    monkeypatch.setenv("NERO_CARTESIAN_SERVO", "differential")
    class Server(PhysicalProtocolMixin):
        left_robot = object()
        right_robot = object()
        def left_robot_go_home(self):
            time.sleep(.08)
            return True
        right_robot_go_home = left_robot_go_home
    install_server(Server)
    heartbeats = []
    def heartbeat():
        for _ in range(4):
            gevent.sleep(.01)
            heartbeats.append(True)
    background = gevent.spawn(heartbeat)
    assert Server().robot_go_home() is True
    assert len(heartbeats) == 4
    background.join()
