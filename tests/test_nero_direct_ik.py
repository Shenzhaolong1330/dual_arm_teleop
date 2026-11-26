"""Pure IK geometry and synchronous delivery tests; no SDK, CAN or RPC client."""
from dataclasses import replace
from types import SimpleNamespace
import time
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.dual_agilex_nero import ik_direct as direct
from robots.dual_agilex_nero.physical_protocol import PROTOCOL, pose_delta, validate_receipt


TCP = [0, 0, 0, 1, 0, 0, 0]


class LocalBackend:
    limits = np.tile([-2., 2.], (7, 1))
    jacobian = np.c_[np.diag([.25, .25, .25, 1., 1., 1.]), np.zeros(6)]

    def pose(self, q, tcp):
        return self.jacobian @ q

    def pose_jacobian(self, q, tcp):
        return self.pose(q, tcp), self.jacobian


class EulerChainBackend:
    """Nonlinear translation and a physical XYZ Euler rotation chain."""
    limits = np.tile([-1.5, 1.5], (7, 1))

    def pose(self, q, tcp):
        return np.r_[.25*np.sin(q[:3])+np.array([.05*q[6], 0, 0]),
                     Rotation.from_euler("xyz", q[3:6]).as_rotvec()]

    def pose_jacobian(self, q, tcp):
        jacobian = np.zeros((6, 7))
        jacobian[:3, :3] = np.diag(.25*np.cos(q[:3]))
        jacobian[0, 6] = .05
        rz = Rotation.from_euler("z", q[5])
        ry = Rotation.from_euler("y", q[4])
        jacobian[3:, 3] = (rz*ry).apply([1., 0., 0.])
        jacobian[3:, 4] = rz.apply([0., 1., 0.])
        jacobian[3:, 5] = [0., 0., 1.]
        return self.pose(q, tcp), jacobian


def test_rotation_log_derivative_matches_spatial_finite_difference():
    backend = EulerChainBackend()
    q = np.array([.2, -.3, .1, .5, -.4, .7, .1])
    target = backend.pose(np.array([.1, -.2, .2, -.4, .3, -.2, 0.]), TCP)
    current, jacobian = backend.pose_jacobian(q, TCP)
    error = pose_delta(current, target)
    predicted = -jacobian.copy()
    predicted[3:] = -direct._right_log_jacobian_inverse(error[3:]) @ jacobian[3:]
    epsilon = 1e-7
    measured = np.column_stack([
        (pose_delta(backend.pose(q+np.eye(7)[i]*epsilon, TCP), target)
         - pose_delta(backend.pose(q-np.eye(7)[i]*epsilon, TCP), target))/(2*epsilon)
        for i in range(7)
    ])
    np.testing.assert_allclose(predicted, measured, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("seed", [np.zeros(7), [.3, -.2, .2, .5, -.4, .7, -.1]])
def test_nonlinear_pose_solve_converges_near_previous_joint_solution(seed):
    backend = EulerChainBackend()
    solver = direct.DirectPoseIK(backend)
    seed = np.asarray(seed)
    target = backend.pose(seed+np.array([.02, -.01, .02, .012, -.015, .018, .01]), TCP)
    result = solver.solve(target, seed, TCP)
    assert result["accepted"] and result["converged"]
    assert result["command_reached_target"]
    assert np.linalg.norm(result["command_residual"][:3]) <= solver.config.position_tolerance
    assert np.linalg.norm(result["command_residual"][3:]) <= solver.config.rotation_tolerance
    assert np.max(np.abs(result["q"]-seed)) < .04
    np.testing.assert_array_equal(seed, np.asarray(seed))


def test_original_output_box_yields_honest_direction_preserving_partial_progress():
    solver = direct.DirectPoseIK(LocalBackend())
    target = np.array([.20, 0, 0, 0, 0, 0])
    result = solver.solve(target, np.zeros(7), TCP)
    assert result["accepted"] and not result["converged"]
    assert result["partial"] and 0 < result["progress_alpha"] < 1
    assert not result["command_reached_target"]
    assert .03 < result["q"][0] <= .044
    assert result["commanded_pose"][0] == pytest.approx(.25*result["q"][0])
    np.testing.assert_allclose(result["accepted_pose"], result["commanded_pose"])
    assert result["line_position_error_m"] <= solver.config.position_tolerance
    np.testing.assert_allclose(result["command_residual"],
                               pose_delta(result["commanded_pose"], target), atol=1e-12)


def test_distant_target_never_searches_or_delivers_a_distant_joint_branch():
    solver = direct.DirectPoseIK(LocalBackend())
    result = solver.solve([.35, 0, 0, 0, 0, 0], np.zeros(7), TCP)
    assert result["accepted"] and not result["converged"]
    assert np.all(np.abs(result["q"]) <= np.asarray(solver.config.output_step))
    assert np.max(np.abs(result["q"])) < solver.config.hard_jump


def test_bounded_local_solve_uses_available_redundancy_at_an_active_joint_limit():
    class Redundant(LocalBackend):
        jacobian = LocalBackend.jacobian.copy()
        jacobian[0, 6] = .25

    backend = Redundant()
    solver = direct.DirectPoseIK(backend)
    seed = np.zeros(7)
    seed[0] = backend.limits[0, 1]
    target = backend.pose(seed, TCP)+[.005, 0, 0, 0, 0, 0]
    result = solver.solve(target, seed, TCP)
    assert result["accepted"] and result["command_reached_target"]
    assert result["q"][0] <= backend.limits[0, 1]
    assert result["q"][6] > .019


def test_unreachable_target_returns_an_honest_hold_without_mutating_the_seed():
    class Singular(LocalBackend):
        jacobian = LocalBackend.jacobian.copy()
        jacobian[2] = 0

    solver = direct.DirectPoseIK(Singular())
    seed = np.zeros(7)
    result = solver.solve([0, 0, .001, 0, 0, 0], seed, TCP)
    assert result["accepted"] and not result["converged"]
    assert result["reason"] == "bounded_hold" and result["progress_alpha"] == 0
    np.testing.assert_array_equal(result["q"], seed)
    np.testing.assert_array_equal(result["accepted_pose"], np.zeros(6))
    np.testing.assert_array_equal(seed, np.zeros(7))


@pytest.mark.parametrize("value", [np.full(7, np.nan), np.full(7, 3.), np.zeros(6)])
def test_invalid_seed_is_not_silently_clipped_into_a_physical_command(value):
    with pytest.raises((ValueError, RuntimeError)):
        direct.DirectPoseIK(LocalBackend()).solve(np.zeros(6), value, TCP)


def test_repeated_reachable_steps_keep_the_original_per_command_bounds():
    solver = direct.DirectPoseIK(EulerChainBackend())
    seed = np.zeros(7)
    origin = solver.pose(seed, TCP)
    for frame in range(200):
        angle = frame*.03
        offset = np.array([.005*(np.cos(angle)-1), .005*np.sin(angle), 0,
                           0, 0, .01*np.sin(angle)])
        target = direct.integrate_pose(origin, offset)
        result = solver.solve(target, seed, TCP)
        assert result["accepted"] and result["command_reached_target"]
        assert np.all(np.abs(result["q"]-seed) <= np.array(solver.config.output_step)+1e-10)
        assert np.all(result["q"] >= solver.lower) and np.all(result["q"] <= solver.upper)
        seed = result["q"]


@pytest.mark.parametrize("plane", ["xy", "xz"])
def test_fixed_grip_preference_selects_a_closed_pose_branch_without_geometric_joint_drift(plane):
    class Curved(LocalBackend):
        limits = np.tile([-1., 1.], (7, 1))

        def pose_jacobian(self, q, tcp):
            co, si = np.cos(q[6]), np.sin(q[6])
            pose = np.r_[q[0]*co, q[1]+q[0]*si, q[2:6]]
            jacobian = np.zeros((6, 7))
            jacobian[0, 0], jacobian[0, 6] = co, -q[0]*si
            jacobian[1, 0], jacobian[1, 1], jacobian[1, 6] = si, 1., q[0]*co
            jacobian[2:6, 2:6] = np.eye(4)
            return pose, jacobian

        def pose(self, q, tcp):
            return self.pose_jacobian(q, tcp)[0]

    solver = direct.DirectPoseIK(Curved())
    anchor = np.array([.25, 0, 0, 0, 0, 0, .2])
    seed = anchor.copy()
    origin = solver.pose(seed, TCP)
    axis = 1 if plane == "xy" else 2
    for frame in range(801):
        theta = frame/800*4*np.pi
        offset = np.zeros(6)
        offset[[0, axis]] = [.05*(np.cos(theta)-1), .05*np.sin(theta)]
        result = solver.solve(direct.integrate_pose(origin, offset), seed, TCP, preferred_q=anchor)
        assert result["accepted"] and result["command_reached_target"]
        assert np.all(np.abs(result["q"]-seed) <= np.array(solver.config.output_step)+1e-10)
        seed = result["q"]
    assert np.max(np.abs(seed-anchor)) < .001


def test_preference_cannot_turn_a_reachable_joint_boundary_task_into_an_ik_failure():
    class Redundant(LocalBackend):
        jacobian = LocalBackend.jacobian.copy()
        jacobian[0, 6] = .25

    backend = Redundant()
    solver = direct.DirectPoseIK(backend)
    anchor = np.zeros(7)
    anchor[[0, 6]] = [1.99, 2.]
    target = backend.pose(anchor, TCP)+[.001, 0, 0, 0, 0, 0]
    result = solver.solve(target, anchor, TCP, preferred_q=anchor)
    assert result["accepted"] and result["command_reached_target"]
    assert np.all(result["q"] <= solver.upper)


def test_secondary_preference_cannot_trigger_the_jump_guard_for_a_valid_primary_task():
    solver = direct.DirectPoseIK(LocalBackend())
    seed = np.zeros(7)
    seed[6] = 1.2  # Purely redundant; this joint need not move for the task.
    target = np.array([.001, 0, 0, 0, 0, 0])
    primary = solver.solve(target, seed, TCP)
    preferred = solver.solve(target, seed, TCP, preferred_q=np.zeros(7))
    assert primary["accepted"] and preferred["accepted"]
    assert preferred["command_reached_target"]
    assert abs(preferred["solved_joints"][6]-seed[6]) <= solver.config.hard_jump
    assert np.all(np.abs(preferred["q"]-seed) <= np.array(solver.config.output_step)+1e-12)


def test_secondary_preference_cannot_turn_a_deliverable_nonlinear_task_into_clipping_error():
    class Curved(LocalBackend):
        def pose(self, q, tcp):
            pose = np.asarray(q[:6]).copy()
            pose[0] += q[6]**2
            return pose

        def pose_jacobian(self, q, tcp):
            jacobian = np.eye(6, 7)
            jacobian[0, 6] = 2*q[6]
            return self.pose(q, tcp), jacobian

    solver = direct.DirectPoseIK(Curved())
    seed = np.zeros(7)
    seed[[0, 6]] = [-.09, .3]
    target = np.array([.001, 0, 0, 0, 0, 0])
    primary = solver.solve(target, seed, TCP)
    preferred = solver.solve(target, seed, TCP, preferred_q=np.zeros(7))
    assert primary["accepted"] and preferred["accepted"]
    assert not primary["output_step_limited"]
    assert preferred["command_reached_target"]
    assert np.linalg.norm(preferred["command_residual"][:3]) <= solver.config.position_tolerance
    assert np.all(np.abs(preferred["solved_joints"]-seed) <= np.array(solver.config.output_step))


def test_secondary_preference_preserves_a_partial_task_and_stays_in_the_original_box():
    solver = direct.DirectPoseIK(LocalBackend())
    seed = np.zeros(7)
    seed[6] = 1.2
    target = np.array([.2, 0, 0, 0, 0, 0])
    primary = solver.solve(target, seed, TCP)
    preferred = solver.solve(target, seed, TCP, preferred_q=np.zeros(7))
    assert primary["accepted"] and preferred["accepted"]
    assert 0 < preferred["progress_alpha"] < 1
    assert np.all(np.abs(preferred["q"]-seed) <= np.asarray(solver.config.output_step)+1e-12)
    np.testing.assert_allclose(preferred["commanded_pose"], primary["commanded_pose"],
                               atol=solver.config.position_tolerance)


def test_every_numerical_iterate_respects_the_original_output_box_from_the_first_solve():
    class Recording(LocalBackend):
        def __init__(self):
            self.seen = []

        def pose(self, q, tcp):
            self.seen.append(np.asarray(q).copy())
            return super().pose(q, tcp)

    backend = Recording()
    seed = np.zeros(7)
    seed[6] = 1.2
    solver = direct.DirectPoseIK(backend)
    result = solver.solve([.25, -.25, .1, .4, -.5, .35], seed, TCP,
                          preferred_q=np.zeros(7))
    assert result["accepted"]
    assert len(backend.seen) > 3
    for evaluated in backend.seen:
        assert np.all(np.abs(evaluated-seed) <= np.asarray(solver.config.output_step)+1e-12)
        assert np.all(evaluated >= solver.lower) and np.all(evaluated <= solver.upper)


def test_partial_pure_yaw_never_turns_into_an_unrequested_translation():
    class Coupled(LocalBackend):
        jacobian = LocalBackend.jacobian.copy()
        jacobian[2, 5] = .5

    solver = direct.DirectPoseIK(Coupled())
    result = solver.solve([0, 0, 0, 0, 0, .1], np.zeros(7), TCP)
    assert result["accepted"] and result["partial"]
    assert 0 < result["progress_alpha"] < 1
    delivered = np.asarray(result["delivered_delta"])
    assert np.linalg.norm(delivered[:3]) <= solver.config.position_tolerance
    assert abs(delivered[5]-.1*result["progress_alpha"]) <= solver.config.rotation_tolerance
    assert result["line_position_error_m"] <= solver.config.position_tolerance
    assert result["line_rotation_error_rad"] <= solver.config.rotation_tolerance


def test_no_direction_preserving_ray_candidate_is_a_hold_even_if_off_ray_error_improves():
    class NoCompensation(LocalBackend):
        jacobian = LocalBackend.jacobian.copy()
        jacobian[2] = 0
        jacobian[2, 5] = .5

    solver = direct.DirectPoseIK(NoCompensation())
    result = solver.solve([0, 0, 0, 0, 0, .1], np.zeros(7), TCP,
                          preferred_q=np.array([0, 0, 0, 0, 0, 0, 1.]))
    assert result["accepted"] and result["reason"] == "bounded_hold"
    assert result["progress_alpha"] == 0
    np.testing.assert_array_equal(result["q"], np.zeros(7))
    np.testing.assert_array_equal(result["accepted_pose"], np.zeros(6))
    assert result["preference_iterations"] == 0


def test_alpha_does_not_apply_an_artificial_half_speed_gain_to_an_almost_deliverable_target():
    solver = direct.DirectPoseIK(LocalBackend())
    # The original box allows 11 mm; asking for 12 mm should make about 87%
    # geometric progress, rather than an unrelated 50% controller gain.
    result = solver.solve([.012, 0, 0, 0, 0, 0], np.zeros(7), TCP)
    assert .8 < result["progress_alpha"] < 1
    assert .010 < result["commanded_pose"][0] <= .011


def test_all_task_and_secondary_work_share_the_same_finite_update_budget():
    class Difficult(EulerChainBackend):
        pass

    config = replace(direct.DirectIKConfig(), max_solve_ms=100.)
    solver = direct.DirectPoseIK(Difficult(), config)
    result = solver.solve([.4, .3, -.3, .7, -.6, .5], np.zeros(7), TCP,
                          preferred_q=np.ones(7))
    assert result["accepted"]
    assert result["iterations"] <= config.max_iterations+2*config.projection_iterations
    assert result["task_attempts"] <= 4
    assert result["projection_attempts"] <= 3*config.max_preference_iterations
    assert np.all(np.isfinite(result["q"]))
    assert result["line_position_error_m"] <= config.position_tolerance
    assert result["line_rotation_error_rad"] <= config.rotation_tolerance


def test_cooperative_budget_exhaustion_returns_finite_truthful_hold_not_an_ik_exception(monkeypatch):
    timer = SimpleNamespace(now=0.)
    monkeypatch.setattr(direct, "time", SimpleNamespace(perf_counter=lambda: timer.now))

    class Expensive(LocalBackend):
        def pose(self, q, tcp):
            # A backend call cannot be preempted. Simulated long FK consumes
            # the budget before any Newton update; no motor action is invented.
            timer.now += .010
            return super().pose(q, tcp)

    solver = direct.DirectPoseIK(Expensive())
    result = solver.solve([.001, 0, 0, 0, 0, 0], np.zeros(7), TCP)
    assert result["accepted"] and result["reason"] == "bounded_hold"
    assert result["budget_exhausted"] and result["iterations"] == 0
    assert result["solver_reason"] == "wall_clock_budget"
    np.testing.assert_array_equal(result["q"], np.zeros(7))
    np.testing.assert_array_equal(result["accepted_pose"], np.zeros(6))


@pytest.fixture
def rig(monkeypatch):
    clock = SimpleNamespace(now=100.)
    monkeypatch.setattr(direct, "time", SimpleNamespace(
        monotonic=lambda: clock.now, time=lambda: clock.now,
        monotonic_ns=lambda: int(clock.now*1e9), perf_counter=time.perf_counter,
    ))
    robot = SimpleNamespace(q=np.zeros(7), writes=[], code=0, ctrl_mode=1,
                            age=0., enabled=[True]*7, missing=False)
    robot.get_joint_angles = lambda: (None if robot.missing else
        SimpleNamespace(msg=robot.q.copy(), timestamp=clock.now-robot.age))
    robot.get_arm_status = lambda: SimpleNamespace(
        msg=SimpleNamespace(arm_status=robot.code, ctrl_mode=robot.ctrl_mode),
        timestamp=clock.now-robot.age)
    robot.get_joints_enable_status_list = lambda: robot.enabled
    robot.move_js = lambda q: robot.writes.append(list(q))
    control = direct.DirectArmController(robot, LocalBackend())
    control.ik.solve = Mock(wraps=control.ik.solve)
    control.set_enabled(True)
    return clock, robot, control


def test_grip_gate_and_zero_heartbeats_never_solve_or_send_js(rig):
    clock, robot, control = rig
    original_seed = control.q.copy()
    for _ in range(25):
        clock.now += .02
        before, after, result = control.submit([0, 0, 0, 1e-27, -1e-28, 0], TCP)
        np.testing.assert_array_equal(before, after)
        assert result is None
    control.set_enabled(False)
    assert robot.writes == []
    control.ik.solve.assert_not_called()
    np.testing.assert_array_equal(control.q, original_seed)
    assert control.submit([.001, 0, 0, 0, 0, 0], TCP) is None


def test_small_encoder_overshoot_is_raw_feedback_not_extended_command_travel(rig):
    _, robot, control = rig
    robot.q[5] = -2.0005
    control.set_enabled(False)
    control.set_enabled(True)
    assert robot.writes == []
    assert control.feedback[5] == -2.0005
    assert control.q[5] == -2.
    _, _, numerical = control.submit(np.zeros(6), TCP)
    assert numerical is None and robot.writes == []
    _, _, result = control.submit([0, 0, 0, 0, 0, .01], TCP)
    assert result['converged']
    assert robot.writes[-1][5] > -2.
    assert np.all(np.asarray(robot.writes[-1]) >= control.ik.lower)
    assert control.feedback_boundary['excess_rad'][5] == pytest.approx(.0005)


def test_active_small_feedback_overshoot_does_not_reanchor_or_wake_a_stationary_solve(rig):
    _, robot, control = rig
    original = control.q.copy()
    robot.q[5] = -2.0005
    control.submit(np.zeros(6), TCP)
    np.testing.assert_array_equal(control.q, original)
    control.ik.solve.assert_not_called()
    assert robot.writes == []
    assert control.feedback[5] < control.ik.lower[5]


def test_gross_feedback_violation_aborts_with_raw_joint_and_limit_diagnostics(rig):
    _, robot, control = rig
    robot.q[5] = -2.10
    with pytest.raises(RuntimeError, match=r'J6=.*excess=0.10000000rad'):
        control.submit([.001, 0, 0, 0, 0, 0], TCP)
    assert robot.writes == []
    assert control.trace[-1]['raw_joint_feedback'][5] == -2.10
    assert control.trace[-1]['joint_lower'][5] == -2.
    control.ik.solve.assert_not_called()


def test_feedback_tolerance_never_allows_an_out_of_bounds_ik_seed():
    solver = direct.DirectPoseIK(LocalBackend())
    q = np.zeros(7)
    q[5] = -2.0005
    measured, _ = solver.feedback_bounds(q)
    assert measured[5] == q[5]
    with pytest.raises(RuntimeError, match='outside SDK/configured'):
        solver.solve(np.zeros(6), q, TCP)


def test_feedback_beyond_old_diagnostic_tolerance_does_not_abort_or_fabricate_state(rig):
    _, robot, control = rig
    robot.q[5] = -2.01
    control.submit(np.zeros(6), TCP)
    assert control.feedback[5] == -2.01
    assert control.feedback_boundary['exceeds_diagnostic_tolerance']
    assert control.feedback_boundary['outside_command_bounds']
    assert robot.writes == []
    control.ik.solve.assert_not_called()


def test_clutch_projection_does_not_allow_a_first_command_jump_from_real_feedback(rig):
    _, robot, control = rig
    robot.q[0] = -2.03
    control.set_enabled(False)
    control.set_enabled(True)
    measured = robot.q.copy()
    control.submit([.02, 0, 0, 0, 0, 0], TCP)
    assert len(robot.writes) == 1
    q = np.array(robot.writes[-1])
    assert np.all(np.abs(q-measured) <= np.array(control.config.output_step)+1e-10)
    assert np.all(q >= control.ik.lower) and np.all(q <= control.ik.upper)


def test_actual_j6_failure_sample_is_inside_sdk_range_and_can_move_through_old_urdf_limit():
    class NarrowURDF(LocalBackend):
        limits = LocalBackend.limits.copy()
        limits[5] = [-.73, .95]
        command_limits = limits.copy()
        command_limits[5] = [-.733039, .959932]
    solver = direct.DirectPoseIK(NarrowURDF())
    q = np.zeros(7)
    q[5] = .9523389063507058
    raw, diagnostic = solver.feedback_bounds(q)
    assert raw[5] == q[5] and not diagnostic['outside_command_bounds']
    target = solver.pose(q, TCP)+[0, 0, 0, 0, 0, .004]
    result = solver.solve(target, q, TCP)
    assert result['converged']
    assert .95 < result['q'][5] <= .959932
    assert abs(result['q'][5]-.9563389063507058) < 1e-6


def test_pinocchio_backend_retains_full_sdk_range_for_direct_ik_without_changing_legacy_mode():
    from robots.dual_agilex_nero.cartesian_servo import PinocchioBackend
    urdf = np.tile([-2., 2.], (7, 1))
    urdf[5] = [-.73, .95]
    sdk = urdf.copy()
    sdk[5] = [-.733039, .959932]
    class Kinematics:
        def __init__(self, **kwargs):
            self.urdf_path = 'model.urdf'
            self.end_effector_frame = 'tool'
            self.active_joint_names = list(range(7))
            self._active_q_idx = np.arange(7)
            self.model = SimpleNamespace(lowerPositionLimit=urdf[:, 0], upperPositionLimit=urdf[:, 1])
            self.bounds = kwargs.get('joint_limits', sdk)
        def get_joint_limits(self):
            return self.bounds.copy()
    backend = PinocchioBackend(SimpleNamespace(kinematics=Kinematics(), _T_ee_tcp=np.eye(4)))
    np.testing.assert_array_equal(backend.limits, urdf)
    np.testing.assert_array_equal(backend.command_limits, sdk)
    np.testing.assert_array_equal(backend.urdf_limits, urdf)
    solver = direct.DirectPoseIK(backend)
    assert solver.upper[5] == .959932


def test_blocked_nullspace_direction_does_not_clip_joints_and_repeatedly_repair_the_task():
    class Redundant(LocalBackend):
        jacobian = LocalBackend.jacobian.copy()
        jacobian[0, 6] = .25
    solver = direct.DirectPoseIK(Redundant())
    q = np.array([2., 0, 0, 0, 0, 0, 0])
    preferred = q.copy()
    preferred[6] = -1.
    result = solver.solve(solver.pose(q, TCP), q, TCP, preferred_q=preferred)
    assert result['converged']
    assert result['projection_attempts'] == 0
    np.testing.assert_array_equal(result['q'], q)


def test_task_scaling_linear_program_finds_the_direction_preserving_box_fraction():
    solver = direct.DirectPoseIK(LocalBackend(), replace(direct.DirectIKConfig(), max_solve_ms=100.))
    budget = dict(deadline=time.perf_counter()+.1, pose_evaluations=0)
    steps = np.asarray(solver.config.output_step)
    alpha, method = solver._linear_task_scale(np.array([.02, 0, 0, 0, 0, 0]),
                                             np.zeros(7), TCP, -steps, steps, budget)
    assert method == 'linear_program'
    assert alpha == pytest.approx(.25*.044/.02)


def test_nonzero_rpc_delivers_at_most_one_js_then_has_no_background_motion(rig):
    clock, robot, control = rig
    before, after, result = control.submit([.001, 0, 0, 0, 0, 0], TCP)
    assert len(robot.writes) == 1
    assert control.ik.solve.call_count == 1
    np.testing.assert_allclose(after-before, [.001, 0, 0, 0, 0, 0],
                               atol=control.config.position_tolerance)
    np.testing.assert_allclose(after, control.ik.pose(control.q, TCP), atol=1e-12)
    held = control.q.copy()
    for _ in range(50):
        clock.now += .02
        control.submit(np.zeros(6), TCP)
    assert len(robot.writes) == 1
    assert control.ik.solve.call_count == 1
    np.testing.assert_array_equal(control.q, held)
    assert not control.status()["active"] and not control.status()["background_worker"]


@pytest.mark.parametrize("plane", ["xy", "xz"])
def test_incremental_fk_receipts_do_not_accumulate_solve_error_over_two_large_circles(rig, plane):
    clock, robot, _ = rig
    # A changing translational Jacobian makes the DLS stopping residual
    # systematic rather than cancelling like a constant linear Jacobian.
    # This is the actual synchronous controller, including its FK receipts,
    # relative deltas and fixed Grip posture preference; no SDK is imported.
    seed = np.array([1.3, 0., 0., .2, -.1, .3, 0.])
    robot.q = seed.copy()

    def instant_plant(q):
        robot.q = np.asarray(q).copy()
        robot.writes.append(list(q))

    robot.move_js = instant_plant
    control = direct.DirectArmController(robot, EulerChainBackend())
    control.set_enabled(True)
    origin = control.ik.pose(seed, TCP)
    previous = np.zeros(6)
    errors = []
    for frame in range(801):
        clock.now += .02
        theta = frame/800*4*np.pi
        wanted = np.zeros(6)
        wanted[[0, 1 if plane == "xy" else 2]] = [.05*(np.cos(theta)-1), .05*np.sin(theta)]
        delta, previous = wanted-previous, wanted
        old_q, writes = robot.q.copy(), len(robot.writes)
        before, after, result = control.submit(delta, TCP)
        np.testing.assert_allclose(after, control.ik.pose(robot.q, TCP), atol=1e-12)
        assert np.all(np.abs(robot.q-old_q) <= np.asarray(control.config.output_step)+1e-12)
        assert len(robot.writes)-writes <= 1
        if result is not None:
            assert result["progress_alpha"] == 1
        errors.append(np.linalg.norm(pose_delta(after, direct.integrate_pose(origin, wanted))[:3]))
    # Same original closed-path posture threshold as the absolute-goal test.
    assert np.max(np.abs(robot.q-seed)) < .001
    assert max(errors) < 1e-5
    held_q, writes = robot.q.copy(), len(robot.writes)
    for _ in range(100):
        clock.now += .02
        _, after, result = control.submit(np.zeros(6), TCP)
        assert result is None
    np.testing.assert_array_equal(robot.q, held_q)
    assert len(robot.writes) == writes  # No delayed error correction on stop.


@pytest.mark.parametrize("fault", ["stale", "estop", "teaching", "disabled", "nonfinite", "bounds", "missing"])
def test_live_readiness_and_joint_bounds_are_checked_before_any_js(rig, fault):
    _, robot, control = rig
    if fault == "stale": robot.age = .2
    elif fault == "estop": robot.code = 1
    elif fault == "teaching": robot.ctrl_mode = 6
    elif fault == "disabled": robot.enabled[3] = False
    elif fault == "nonfinite": robot.q[0] = np.nan
    elif fault == "bounds": robot.q[0] = 3.
    elif fault == "missing": robot.missing = True
    with pytest.raises((ValueError, RuntimeError)):
        control.submit([.001, 0, 0, 0, 0, 0], TCP)
    assert not robot.writes
    control.ik.solve.assert_not_called()


def test_readiness_is_rechecked_after_solving_immediately_before_js(rig):
    _, robot, control = rig
    original = control.ik.solve
    def solve(*args, **kwargs):
        result = original(*args, **kwargs)
        robot.code = 1
        return result
    control.ik.solve = solve
    seed = control.q.copy()
    control.submit(np.zeros(6), TCP)
    goal = control.target.copy()
    with pytest.raises(RuntimeError, match="not ready"):
        control.submit([.001, 0, 0, 0, 0, 0], TCP)
    np.testing.assert_array_equal(control.q, seed)
    np.testing.assert_array_equal(control.target, goal)
    assert not robot.writes


def test_post_solve_stale_feedback_is_fatal_but_preserves_the_complete_failed_call_trace(rig):
    _, robot, control = rig
    original = control.ik.solve

    def solve(*args, **kwargs):
        result = original(*args, **kwargs)
        robot.age = .2
        return result

    control.ik.solve = solve
    seed = control.q.copy()
    with pytest.raises(RuntimeError, match="Stale"):
        control.submit([.001, 0, 0, 0, 0, 0], TCP)
    event = control.trace[-1]
    assert event["event"] == "error" and event["stage"] == "feedback_after"
    assert event["requested_delta"] == [.001, 0, 0, 0, 0, 0]
    assert event["seed"] == seed.tolist() and event["preferred_q"] == seed.tolist()
    assert event["requested_target"][0] == pytest.approx(.001)
    assert event["result"]["solve_ms"] >= 0
    assert event["result"]["accepted_pose"][0] > 0
    assert event["feedback_ages"]["joint_sec"] == pytest.approx(.2)
    assert event["feedback_ages_before"]["joint_sec"] == 0
    assert not event["wrote_js"] and not robot.writes
    np.testing.assert_array_equal(control.q, seed)


def test_existing_native_z_guard_also_checks_the_actual_partial_fk_before_write(rig):
    _, robot, control = rig
    original = control.ik.solve

    def solve(*args, **kwargs):
        result = original(*args, **kwargs)
        # Requested z=0 is legal, but a task-tolerance-sized actual FK dip
        # below the existing floor is still forbidden.
        result["q"][2] = -1e-6
        result["accepted_pose"] = control.ik.pose(result["q"], TCP).tolist()
        return result

    control.ik.solve = solve
    assert control.submit([.001, 0, 0, 0, 0, 0], TCP, limit_z=0.) is None
    assert control.last_rejection == "command_limit_z" and not robot.writes
    np.testing.assert_array_equal(control.q, np.zeros(7))


def test_unreachable_component_is_held_not_queued_and_next_feasible_action_is_immediate(rig):
    _, robot, control = rig
    class Singular(LocalBackend):
        jacobian = LocalBackend.jacobian.copy()
        jacobian[2] = 0
    control.ik.backend = Singular()
    control.submit(np.zeros(6), TCP)
    seed, target = control.q.copy(), control.target.copy()
    _, after, result = control.submit([0, 0, .001, 0, 0, 0], TCP)
    assert result["reason"] == "bounded_hold" and not result["command_reached_target"]
    np.testing.assert_array_equal(control.q, seed)
    np.testing.assert_array_equal(control.target, target)
    assert not robot.writes
    assert control.submit([.001, 0, 0, 0, 0, 0], TCP) is not None
    assert len(robot.writes) == 1
    assert control.target[2] == 0


def test_unknown_send_outcome_is_latched_without_retry_or_seed_commit(rig):
    _, robot, control = rig
    seed = control.q.copy()
    robot.move_js = Mock(side_effect=RuntimeError("reply lost"))
    with pytest.raises(RuntimeError, match="outcome unknown"):
        control.submit([.001, 0, 0, 0, 0, 0], TCP)
    np.testing.assert_array_equal(control.q, seed)
    assert not control.enabled
    with pytest.raises(RuntimeError, match="delivery fault"):
        control.submit([.001, 0, 0, 0, 0, 0], TCP)
    assert robot.move_js.call_count == 1


def test_partial_output_commits_only_actual_fk_and_never_replays_the_unexecuted_goal(rig):
    _, robot, control = rig
    before, after, result = control.submit([.2, 0, 0, 0, 0, 0], TCP)
    assert len(robot.writes) == 1
    assert result["partial"] and not result["command_reached_target"]
    assert .005 < after[0]-before[0] <= .25*control.config.output_step[0]
    np.testing.assert_allclose(after, LocalBackend().pose(np.asarray(robot.writes[-1]), TCP))
    assert result["requested_pose"][0] == pytest.approx(.03)
    assert result["command_residual"][0] > .018
    control.submit(np.zeros(6), TCP)
    assert len(robot.writes) == 1
    assert control.status()["command_residual"][0] > .018
    _, following, follow_result = control.submit([-.001, 0, 0, 0, 0, 0], TCP)
    assert following[0] < after[0]
    assert follow_result["requested_pose"][0] == pytest.approx(after[0]-.001)


def test_stale_client_cannot_replay_old_goal_on_its_next_submit(rig):
    clock, robot, control = rig
    control.submit([.001, 0, 0, 0, 0, 0], TCP)
    sent = len(robot.writes)
    clock.now += .501
    assert control.submit([.001, 0, 0, 0, 0, 0], TCP) is None
    assert not control.enabled and len(robot.writes) == sent
    robot.q[0] = .05
    control.set_enabled(True)
    before, after, result = control.submit(np.zeros(6), TCP)
    np.testing.assert_allclose(before, LocalBackend().pose(robot.q, TCP), atol=1e-12)
    np.testing.assert_array_equal(after, before)
    assert result is None and len(robot.writes) == sent


def test_new_client_true_gate_reanchors_after_old_idle_gap_but_fresh_true_is_idempotent(rig):
    clock, robot, control = rig
    control.submit([.001, 0, 0, 0, 0, 0], TCP)
    seed, target = control.q.copy(), control.target.copy()
    robot.q[0] = .05
    clock.now += .1
    control.set_enabled(True)
    np.testing.assert_array_equal(control.q, seed)
    np.testing.assert_array_equal(control.target, target)
    clock.now += .501
    control.set_enabled(True)
    np.testing.assert_array_equal(control.q, robot.q)
    assert control.target is None and control.tcp is None
    assert len(robot.writes) == 1


def test_joint_lead_is_diagnostic_and_does_not_reintroduce_the_new_point_zero_eight_guard(rig):
    clock, robot, control = rig
    for _ in range(50):
        clock.now += .02
        assert control.submit([.0005, 0, 0, 0, 0, 0], TCP) is not None
    assert len(robot.writes) == 50
    assert control.status()["joint_lead_rad"][0] > .09


def test_external_writer_barrier_discards_old_ik_state_without_any_write(rig):
    _, robot, control = rig
    control.submit([.001, 0, 0, 0, 0, 0], TCP)
    control.pause()
    assert not control.enabled and control.q is None and control.target is None
    assert control.submit([.001, 0, 0, 0, 0, 0], TCP) is None
    assert len(robot.writes) == 1


@pytest.fixture
def installed_server(monkeypatch, rig):
    clock, left, _ = rig
    from robots.dual_agilex_nero import cartesian_servo
    monkeypatch.setattr(cartesian_servo, "PinocchioBackend", lambda adapter: LocalBackend())
    monkeypatch.setenv("NERO_CARTESIAN_SERVO", "ik_direct")

    class Server:
        limit_z = None
        max_cart_step_m = .03
        max_rot_step_rad = .35

        def __init__(self):
            self.left_robot = left
            self.right_robot = SimpleNamespace(**vars(left))
            self.right_robot.q = np.zeros(7)
            self.right_robot.writes = []
            self.right_robot.get_joint_angles = lambda: SimpleNamespace(
                msg=self.right_robot.q.copy(), timestamp=clock.now)
            self.right_robot.move_js = lambda q: self.right_robot.writes.append(list(q))
            self.left_ik_solver = self.right_ik_solver = SimpleNamespace(
                _compute_step_limit=lambda: np.array([.044, .04, .044, .044, .052, .052, .06]))
            self.writers = []

        def get_teleop_protocol(self):
            return dict(protocol=PROTOCOL, tcp_offset_rpy=[0.]*6)

        def get_ee_pose_v2(self, side):
            return dict(protocol=PROTOCOL, pose=[0.]*6)

        def left_robot_go_home(self):
            self.writers.append(("home", "left"))
            return True

        def right_robot_go_home(self):
            self.writers.append(("home", "right"))
            return True

        def robot_go_home(self):
            raise AssertionError("Original parallel Home must use the serialized adapter")

        def servo_j(self, robot_arm, target):
            self.writers.append(("joint", robot_arm, target))
            return True

        def robot_stop(self, robot_arm):
            self.writers.append(("stop", robot_arm))

    direct.install_server(Server)
    return Server()


def test_installed_protocol_and_effective_receipt_identify_the_synchronous_path(installed_server):
    server = installed_server
    protocol = server.get_teleop_protocol()
    assert protocol["controller"] == "direct_pose_ik"
    assert protocol["controller_revision"] == "bounded_direct_pose_ik_v19"
    assert protocol["command_delivery"] == "one_target_one_js_v1"
    assert protocol["reference_tracking"] == "accepted_command_fk_v1"
    assert protocol["ik_bounds"] == "original_output_box_v1"
    assert protocol["partial_target"] == "command_fk_receipt_v1"
    assert protocol["clutch_gate"] == "explicit_hold_v1"
    assert protocol["measured_feedback"] is False and protocol["background_worker"] is False
    server.set_cartesian_servo_enabled("left_robot", True)
    heartbeat = server.servo_p_OL_v2("left_robot", np.zeros(6), TCP)
    np.testing.assert_array_equal(validate_receipt(heartbeat), np.zeros(6))
    receipt = server.servo_p_OL_v2("left_robot", [.001, 0, 0, 0, 0, 0], TCP)
    np.testing.assert_allclose(validate_receipt(receipt), [.001, 0, 0, 0, 0, 0], atol=1e-5)
    np.testing.assert_allclose(receipt["target_pose"],
                               LocalBackend().pose(np.asarray(server.left_robot.writes[-1]), TCP))
    assert receipt["target"] == "delivered_pose"
    assert receipt["command_reached_target"]
    assert len(server.left_robot.writes) == 1
    assert server.right_robot.writes == [] and server.writers == []


def test_installed_path_inherits_the_existing_server_per_axis_delta_clip(installed_server):
    server = installed_server
    server.set_cartesian_servo_enabled("left_robot", True)
    receipt = server.servo_p_OL_v2("left_robot", [.2, -.2, 0, 0, 0, .8], TCP)
    np.testing.assert_allclose(receipt["requested_delta"], [.03, -.03, 0, 0, 0, .35], atol=1e-12)
    delivered = validate_receipt(receipt)
    expected = receipt["progress_alpha"]*np.array(receipt["requested_delta"])
    np.testing.assert_allclose(delivered[:3], expected[:3], atol=1e-5)
    np.testing.assert_allclose(delivered[3:], expected[3:], atol=1e-4)
    assert receipt["partial"] and not receipt["command_reached_target"]
    assert len(server.left_robot.writes) == 1


def test_installed_other_joint_writer_pauses_its_grip_before_writing(installed_server):
    server = installed_server
    for arm in ("left_robot", "right_robot"):
        server.set_cartesian_servo_enabled(arm, True)
        server.servo_p_OL_v2(arm, np.zeros(6), TCP)
    assert server.servo_j("left_robot", [0.]*7)
    status = server.get_cartesian_servo_status()
    assert not status["left_robot"]["enabled"] and status["right_robot"]["enabled"]
    assert status["left_robot"]["joint_reference"] is None
    receipt = server.servo_p_OL_v2("left_robot", [.001, 0, 0, 0, 0, 0], TCP)
    assert not receipt["accepted"]
    assert server.left_robot.writes == []
    assert server.writers == [("joint", "left_robot", [0.]*7)]


def test_installed_parallel_home_releases_both_gates_without_nested_writer_deadlock(installed_server):
    server = installed_server
    for arm in ("left_robot", "right_robot"):
        server.set_cartesian_servo_enabled(arm, True)
    assert server.robot_go_home()
    assert not any(state["enabled"] for state in server.get_cartesian_servo_status().values())
    assert sorted(server.writers) == [("home", "left"), ("home", "right")]
    assert not server.left_robot.writes and not server.right_robot.writes


def test_installer_is_opt_in_and_has_no_effect_for_other_controller_modes(monkeypatch):
    monkeypatch.setenv("NERO_CARTESIAN_SERVO", "legacy")
    class Server:
        pass
    direct.install_server(Server)
    assert not hasattr(Server, "_direct_pose_ik_installed")
