"""Check the bounded IK without accessing a robot."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

from robots import create_robot, create_robot_config
from robots.dual_arm_schema import AXES, SIDES
from robots.dual_flexiv_wuji import flexiv_wuji
from robots.dual_flexiv_wuji.config_flexiv_wuji import (
    TELEOP_MAX_JOINT_ACCELERATION_RAD_S2,
    TELEOP_MAX_JOINT_STEP_RAD,
    TELEOP_MAX_JOINT_VELOCITY_RAD_S,
    TELEOP_MAX_TARGET_LEAD_RAD,
)
from robots.dual_flexiv_wuji.constrained_ik import ConstrainedIK, FlexivRDKKinematics, RDKJointLimits


HOME = np.array([
    0.42291723575239604, -0.7990338578403239, -0.15916353822863924,
    1.7713189944022707, -1.0173743881610386, 0.06942055815709859,
    1.006069743342674,
])
LOWER = np.array([-2.7926, -2.269, -2.967, -1.867, -2.967, -1.396, -2.967])
UPPER = np.array([2.7926, 2.269, 2.967, 2.688, 2.967, 4.538, 2.967])


class FakeRDKModel:
    def SyncKinematicsYAML(self, path):
        path = Path(path)
        text = yaml.safe_load(path.read_text())
        text["kinematics"]["joint2"]["x"] += 0.002
        path.write_text(yaml.safe_dump(text))
        return 7

    def Update(self, q, velocities):
        assert np.allclose(velocities, 0)
        self.q = np.array(q)

    def J(self, link):
        assert link == "flange"
        return finite_difference(lambda q: self.model._evaluate(q, at_tcp=False)[0], self.q)


def finite_difference(pose, q):
    def rotation(p):
        return Rotation.from_quat(p[[4, 5, 6, 3]])

    eps = 1e-6
    columns = []
    for axis in np.eye(len(q)):
        a, b = pose(q + eps * axis), pose(q - eps * axis)
        dxyz = a[:3] - b[:3]
        angular = (rotation(a) * rotation(b).inv()).as_rotvec()
        columns.append(np.concatenate((dxyz, angular)) / (2 * eps))
    return np.column_stack(columns)


@pytest.mark.parametrize("roll_deg", [0, -45, 45])
def test_calibrated_model_tcp_jacobian_matches_differentiated_fk(roll_deg):
    rdk = FakeRDKModel()
    tcp_in_flange = [0.02, 0.01, 0.13, 1, 0, 0, 0]
    base_model = FlexivRDKKinematics(rdk, tcp_in_flange=tcp_in_flange)
    mounting = Rotation.from_euler("x", roll_deg, degrees=True)
    model = FlexivRDKKinematics(rdk, tcp_in_flange=tcp_in_flange, base_to_rdk_rotation=mounting)
    rdk.model = model
    tcp, jacobian = model.evaluate(HOME)
    base_tcp, _ = base_model.evaluate(HOME)
    np.testing.assert_allclose(tcp[:3], mounting.apply(base_tcp[:3]), atol=1e-12)
    expected_orientation = mounting * Rotation.from_quat(base_tcp[[4, 5, 6, 3]])
    observed_orientation = Rotation.from_quat(tcp[[4, 5, 6, 3]])
    assert (expected_orientation.inv() * observed_orientation).magnitude() < 1e-12
    np.testing.assert_allclose(
        jacobian, finite_difference(lambda q: model.evaluate(q)[0], HOME), atol=1e-7,
    )
    flange = model._evaluate(HOME, at_tcp=False)[0]
    model.validate_against_rdk(HOME, flange, tcp)
    wrong = tcp.copy()
    wrong[0] += 0.05
    with pytest.raises(RuntimeError, match="TCP disagrees"):
        model.validate_against_rdk(HOME, flange, wrong)


def test_wuji_rdk_world_axes_are_not_rotated_twice():
    robot = flexiv_wuji.FlexivWujiDualArm(flexiv_wuji.FlexivWujiDualArmConfig(
        rdk_world_aligned_with_station=True,
        left_base_pose_in_world=[0, 0.16, 0, 0.9238795325, -0.3826834324, 0, 0],
        right_base_pose_in_world=[0, -0.16, 0, 0.9238795325, 0.3826834324, 0, 0],
    ))
    measured = np.array([0.75, 0.1, 0.15, 1, 0, 0, 0])
    lift = np.array([0, 0, 0.2, 0, 0, 0])
    for side, offset in (("left", 0.16), ("right", -0.16)):
        observation = {}
        robot._add_arm_observation(observation, side, SimpleNamespace(
            states=lambda: SimpleNamespace(tcp_pose=measured),
        ))
        np.testing.assert_allclose(list(observation.values()), [0.75, 0.1 + offset, 0.15, 0, 0, 0])
        np.testing.assert_array_equal(robot._public_delta_to_base(side, lift), lift)


@pytest.mark.parametrize("try_linear_step", [False, True])
def test_bounded_ik_achieves_small_motion_and_preserves_hold(try_linear_step):
    model = FlexivRDKKinematics(FakeRDKModel(), tcp_in_flange=[0, 0, 0.1, 1, 0, 0, 0])
    ik = ConstrainedIK(
        model, HOME, LOWER, UPPER, joint_window_rad=0.35, max_joint_step_rad=0.015,
    )
    target = ik.pose(HOME + [0.005, -0.003, 0.001, 0.009, -0.002, 0.003, 0])
    solved = ik.solve(target, HOME, try_linear_step=try_linear_step)
    assert solved is not None
    assert np.max(np.abs(solved - HOME)) <= 0.015
    assert np.linalg.norm(ik.pose(solved)[:3] - target[:3]) < 0.001
    np.testing.assert_array_equal(ik.solve(ik.pose(solved), solved, try_linear_step=try_linear_step), solved)
    unreachable = target.copy()
    unreachable[0] += 0.08
    assert ik.solve(unreachable, solved, try_linear_step=try_linear_step) is None


def test_initial_window_intersects_rdk_limits_and_rejects_invalid_seeds():
    q = HOME.copy()
    q[0] = UPPER[0] - 0.005
    ik = ConstrainedIK(
        FlexivRDKKinematics(FakeRDKModel()), q, LOWER, UPPER,
        joint_window_rad=[0.2, 0.25, 0.15, 0.35, 0.35, 0.22, 0.3], max_joint_step_rad=0.02,
    )
    assert ik.upper_q[0] == pytest.approx(UPPER[0])
    assert ik.lower_q[0] == pytest.approx(q[0] - 0.2)
    with pytest.raises(ValueError, match="outside the initial"):
        ik.validate_seed(q + [0.01, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize("try_linear_step", [False, True])
def test_home_nullspace_step_reduces_posture_error_with_tcp_priority(try_linear_step):
    model = FlexivRDKKinematics(FakeRDKModel(), tcp_in_flange=[0, 0, 0.1, 1, 0, 0, 0])
    _, _, axes = np.linalg.svd(model.evaluate(HOME)[1], full_matrices=True)
    seed = HOME + 0.3 * axes[-1]
    target = model.evaluate(seed + [0.005, -0.003, 0.001, 0.009, -0.002, 0.003, 0])[0]
    primary = ConstrainedIK(model, HOME, LOWER, UPPER, home_nullspace_max_step_rad=0.0)
    biased = ConstrainedIK(model, HOME, LOWER, UPPER, home_nullspace_max_step_rad=0.005)
    primary_q = primary.solve(target, seed, try_linear_step=try_linear_step)
    biased_q = biased.solve(target, seed, try_linear_step=try_linear_step)
    assert primary_q is not None and biased_q is not None
    step = biased_q - primary_q
    assert np.linalg.norm(step) == pytest.approx(0.005)
    assert np.linalg.norm(biased_q - HOME) < np.linalg.norm(primary_q - HOME)
    np.testing.assert_allclose(model.evaluate(primary_q)[1] @ step, 0, atol=1e-12)
    result = biased.pose(biased_q)
    assert np.linalg.norm(result[:3] - target[:3]) <= 0.001
    assert (Rotation.from_quat(result[[4, 5, 6, 3]]) *
            Rotation.from_quat(target[[4, 5, 6, 3]]).inv()).magnitude() <= 0.015
    np.testing.assert_array_equal(biased.solve(result, biased_q), biased_q)


def test_continuity_without_a_project_joint_window_uses_actual_rdk_limits():
    model = FlexivRDKKinematics(FakeRDKModel())
    ik = ConstrainedIK(model, HOME, LOWER, UPPER, joint_window_rad=None, max_joint_step_rad=0.045)
    np.testing.assert_array_equal(ik.lower_q, LOWER)
    np.testing.assert_array_equal(ik.upper_q, UPPER)
    seed = HOME + [0.42, 0, 0, 0, 0, 0, 0]
    desired = ik.pose(seed + [0.02, 0, 0, 0, 0, 0, 0])
    solution = ik.solve(desired, seed)
    assert solution is not None
    assert solution[0] > HOME[0] + 0.35
    assert np.max(np.abs(solution - seed)) <= 0.045
    np.testing.assert_array_equal(ik.with_reference(seed).upper_q, UPPER)
    with pytest.raises(ValueError, match="RDK joint limits"):
        ik.validate_seed(UPPER + 0.01)


@pytest.mark.parametrize("joint_delta", [[0., 0., 0., 0.2, 0., 0., 0.], [-0.5] * 7])
def test_live_ik_accepts_reachable_joint_motion_beyond_the_previous_step(joint_delta):
    ik = ConstrainedIK(FlexivRDKKinematics(FakeRDKModel()), HOME, LOWER, UPPER)
    seed = HOME.copy()
    seed[0] += 0.5
    target = ik.pose(seed + joint_delta)
    solved = ik.solve(target, seed, try_linear_step=True)
    assert solved is not None
    assert np.max(np.abs(solved - seed)) > 0.045
    achieved = ik.pose(solved)
    assert np.linalg.norm(achieved[:3] - target[:3]) <= 0.001
    rotation_error = Rotation.from_quat(achieved[[4, 5, 6, 3]]) * Rotation.from_quat(target[[4, 5, 6, 3]]).inv()
    assert rotation_error.magnitude() <= 0.015
    assert np.all((solved >= LOWER) & (solved <= UPPER))


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5, 6])
def test_incremental_tcp_targets_and_unreachable_input(monkeypatch, version):
    config = create_robot_config(
        "flexiv_wuji_dual_arm", arm_control_version=version, debug=False,
        max_cartesian_delta=None, max_rotation_delta=None,
    )
    robot = create_robot("flexiv_wuji_dual_arm", config)
    model = FlexivRDKKinematics(FakeRDKModel())
    start = model.evaluate(HOME)[0]
    joint_step = config.teleop_joint_limits()[0] if version >= 5 else (0.045 if version < 3 else None)
    for side in SIDES:
        robot._ik[side] = ConstrainedIK(
            model, HOME, LOWER, UPPER, max_joint_step_rad=joint_step,
            home_nullspace_max_step_rad=config.ik_home_nullspace_max_step_rad if version >= 4 else None,
        )
        robot._active_joint_targets[side] = HOME.copy()
        setattr(robot, f"_cached_{side}_pose7", start.copy())
    monkeypatch.setattr(robot, "_arm_state", lambda side: None)
    commands = []

    def send(side, q):
        commands.append((side, q))
        return True

    monkeypatch.setattr(robot, "_send_joint_impedance_target", send)

    step = {f"{side}_delta_ee_pose.{axis}": 0.0 for side in SIDES for axis in AXES}
    step["left_delta_ee_pose.x"] = 0.0005
    for _ in range(90):
        robot._send_impedance_deltas(step)
    assert len(commands) == 90 and step["left_delta_ee_pose.x"] == pytest.approx(0.0005)
    measured = model.evaluate(robot._active_joint_targets["left"])[0]
    expected = start[:3] + [0.045, 0., 0.]
    if version >= 2:
        np.testing.assert_allclose(robot._cached_left_pose7[:3], expected, atol=1e-10)
        assert np.linalg.norm(measured[:3] - expected) < 0.0001
    else:
        np.testing.assert_allclose(robot._cached_left_pose7, measured)
        assert np.linalg.norm(measured[:3] - expected) > 0.0001

    before_rejection = robot._cached_left_pose7.copy()
    step["left_delta_ee_pose.x"] = 1.
    robot._send_impedance_deltas(step)
    if version >= 5:
        accepted = step["left_delta_ee_pose.x"]
        assert 0 < accepted <= config.max_cartesian_delta
        np.testing.assert_allclose(robot._cached_left_pose7[0], before_rejection[0] + accepted)
        assert len(commands) == 91
        assert np.max(np.abs(commands[-1][1] - commands[-2][1])) <= joint_step + 1e-9
    else:
        assert step["left_delta_ee_pose.x"] == 0.
        robot._send_impedance_deltas(step)
        np.testing.assert_array_equal(robot._cached_left_pose7, before_rejection)
        assert len(commands) == 90


def test_legacy_arm_dispatch_sends_admissible_delta_with_motion_caps(monkeypatch):
    config = create_robot_config("flexiv_wuji_dual_arm", debug=False, arm_control_version=3)
    robot = create_robot("flexiv_wuji_dual_arm", config)
    pose = np.array([0., 0., 0., 1., 0., 0., 0.])
    target_q = HOME + 0.01
    dq_max = np.array([1.6, 1.7, 1.8, 2.1, 2.2, 2.3, 2.4])
    goals = []
    commands = []

    def solve(target, previous_q, **kwargs):
        goals.append(target.copy())
        return target_q if len(goals) == 1 else None

    for side in SIDES:
        setattr(robot, f"_cached_{side}_pose7", pose.copy())
        robot._active_joint_targets[side] = HOME.copy()
    robot._ik["left"] = SimpleNamespace(
        solve=solve, validate_seed=lambda q, **kwargs: q,
        validate_joint_feedback=lambda q, **kwargs: q,
    )
    robot._joint_velocity_limits["left"] = dq_max
    robot._flexivrdk = SimpleNamespace(Mode=SimpleNamespace(NRT_JOINT_IMPEDANCE="joint_impedance"))
    robot._left_robot = SimpleNamespace(
        connected=lambda: True, operational=lambda: True, mode=lambda: "joint_impedance",
        states=lambda: SimpleNamespace(q=HOME),
        SendJointPosition=lambda *args: commands.append(args),
    )
    monkeypatch.setattr(robot, "_arm_state", lambda side: None)
    action = {f"{side}_delta_ee_pose.{axis}": 0. for side in SIDES for axis in AXES}
    action["left_delta_ee_pose.x"] = 0.09
    robot._send_impedance_deltas(action)
    assert goals[0][0] == pytest.approx(0.09)
    assert action["left_delta_ee_pose.x"] == pytest.approx(0.09)
    q, dq, velocity, acceleration = commands[0]
    np.testing.assert_array_equal(q, target_q)
    np.testing.assert_array_equal(dq, np.zeros(7))
    np.testing.assert_array_equal(velocity, np.minimum(dq_max, TELEOP_MAX_JOINT_VELOCITY_RAD_S))
    np.testing.assert_array_equal(acceleration, np.full(7, TELEOP_MAX_JOINT_ACCELERATION_RAD_S2))

    robot._send_impedance_deltas(action)
    assert len(goals) == 2 and goals[1][0] == pytest.approx(0.18)
    assert len(commands) == 1
    assert action["left_delta_ee_pose.x"] == 0.
    np.testing.assert_array_equal(robot._cached_left_pose7, goals[0])


def test_native_cartesian_actions_reuse_the_gripper_servo(monkeypatch):
    config = create_robot_config(
        "flexiv_wuji_dual_arm", debug=False, arm_control_version=7,
        use_cartesian_servo_thread=True, send_arms_parallel=False,
        cartesian_acceleration_scale=1.2,
    )
    robot = create_robot("flexiv_wuji_dual_arm", config)
    robot.is_connected = True
    commands = []
    for side in SIDES:
        setattr(robot, f"_{side}_robot", SimpleNamespace(
            fault=lambda: False, SendCartesianMotionForce=lambda *args: commands.append(args),
        ))
        monkeypatch.setattr(robot._hands[side], "prepare_action", lambda q: q)
        monkeypatch.setattr(robot._hands[side], "send_action", lambda q: q)

    action = dict.fromkeys(robot.action_features, 0.)
    action.update({"left_delta_ee_pose.x": 0.05, "right_delta_ee_pose.x": 0.01})
    sent = robot.send_teleop_action(action, {"left": 1, "right": None})
    assert sent["left_delta_ee_pose.x"] == pytest.approx(0.02)
    assert sent["right_delta_ee_pose.x"] == 0.0
    robot._send_cartesian_pose_targets(robot._servo_left_target_pose7, robot._servo_right_target_pose7)
    assert [command[0][0] for command in commands] == pytest.approx([0.02, 0.0])
    for command in commands:
        assert command[-4:] == pytest.approx((0.8, 1.2, 3.6, 7.2))


@pytest.mark.parametrize("blocked", [None, "joint_step", "tracking_lag", "unreachable"])
@pytest.mark.parametrize("version", [5, 6])
def test_bounded_ik_retries_and_guards_dispatch(monkeypatch, blocked, version):
    config = create_robot_config(
        "flexiv_wuji_dual_arm", debug=False, arm_control_version=version,
        ik_max_joint_step_rad=0.027, joint_max_target_lead_rad=0.065,
        joint_max_velocity_rad_s=0.62, joint_max_acceleration_rad_s2=1.7,
    )
    if version == 6:
        limits = (0.027, 0.065, 0.62, 1.7)
    else:
        limits = (
            TELEOP_MAX_JOINT_STEP_RAD, TELEOP_MAX_TARGET_LEAD_RAD,
            TELEOP_MAX_JOINT_VELOCITY_RAD_S, TELEOP_MAX_JOINT_ACCELERATION_RAD_S2,
        )
    assert config.teleop_joint_limits() == limits
    step_limit, lead_limit, velocity_limit, acceleration_limit = limits
    robot = create_robot("flexiv_wuji_dual_arm", config)
    pose = np.array([0., 0., 0., 1., 0., 0., 0.])
    feedback = HOME - lead_limit if blocked == "tracking_lag" else HOME
    target_q = HOME + step_limit * (1.1 if blocked == "joint_step" else 0.75)
    goals = []
    commands = []

    def solve(target, previous_q, **kwargs):
        goals.append(target.copy())
        return target_q if len(goals) > 1 and blocked != "unreachable" else None

    for side in SIDES:
        setattr(robot, f"_cached_{side}_pose7", pose.copy())
        robot._active_joint_targets[side] = HOME.copy()
    robot._ik["left"] = SimpleNamespace(
        solve=solve, validate_seed=lambda q, **kwargs: q,
        validate_joint_feedback=lambda q, **kwargs: q,
    )
    robot._joint_velocity_limits["left"] = np.ones(7)
    robot._flexivrdk = SimpleNamespace(Mode=SimpleNamespace(NRT_JOINT_IMPEDANCE="joint_impedance"))
    robot._left_robot = SimpleNamespace(
        connected=lambda: True, operational=lambda: True, mode=lambda: "joint_impedance",
        states=lambda: SimpleNamespace(q=feedback),
        SendJointPosition=lambda *args: commands.append(args),
    )
    monkeypatch.setattr(robot, "_arm_state", lambda side: None)

    action = {f"{side}_delta_ee_pose.{axis}": 0. for side in SIDES for axis in AXES}
    action["left_delta_ee_pose.x"] = 0.05
    action["left_delta_ee_pose.rx"] = 0.12
    robot._send_impedance_deltas(action)
    expected = [0.02, 0.01, 0.005] if blocked == "unreachable" else [0.02, 0.01]
    assert [target[0] for target in goals] == pytest.approx(expected)
    assert Rotation.from_quat(goals[0][[4, 5, 6, 3]]).magnitude() == pytest.approx(0.04)
    if blocked is None:
        assert len(commands) == 1
        np.testing.assert_array_equal(commands[0][2], np.full(7, velocity_limit))
        np.testing.assert_array_equal(commands[0][3], np.full(7, acceleration_limit))
        assert action["left_delta_ee_pose.x"] == pytest.approx(0.01)
        assert action["left_delta_ee_pose.rx"] == pytest.approx(0.02)
        np.testing.assert_array_equal(robot._active_joint_targets["left"], target_q)
        np.testing.assert_array_equal(robot._cached_left_pose7, goals[-1])
    else:
        assert commands == []
        assert not any(action.values())
        np.testing.assert_array_equal(robot._active_joint_targets["left"], HOME)
        np.testing.assert_array_equal(robot._cached_left_pose7, pose)


def test_quest_rejected_pose_does_not_shift_next_reachable_absolute_pose(monkeypatch):
    robot = create_robot(
        "flexiv_wuji_dual_arm", create_robot_config("flexiv_wuji_dual_arm", debug=True, arm_control_version=4),
    )
    robot.connect()
    send = robot._send_cartesian_delta
    inputs = []

    def reject_first_left_goal(action):
        inputs.append(dict(action))
        if len(inputs) == 1:
            for axis in AXES:
                action[f"left_delta_ee_pose.{axis}"] = 0.
        send(action)

    monkeypatch.setattr(robot, "_send_cartesian_delta", reject_first_left_goal)
    zero = dict.fromkeys(robot.action_features, 0.)
    refs = {"left": 1, "right": 1}
    left = tuple(f"left_delta_ee_pose.{axis}" for axis in AXES)
    rejected_rotation = Rotation.from_rotvec([0.1, 0., 0.])
    returned_rotation = Rotation.from_rotvec([0., 0.05, 0.]) * rejected_rotation.inv()
    try:
        first = {**zero, left[0]: 0.01, left[3]: 0.1, "right_delta_ee_pose.x": 0.001}
        assert robot.send_teleop_action(first, refs)[left[0]] == 0.
        robot.send_teleop_action(zero, refs)
        assert all(inputs[-1][key] == 0. for key in left)
        # From 10 mm right back to 0.5 mm right. Y rotation is about a world axis.
        second = {**zero, left[0]: -0.0095, **dict(zip(left[3:], returned_rotation.as_rotvec()))}
        sent = robot.send_teleop_action(second, refs)
        np.testing.assert_allclose([sent[key] for key in left], [0.0005, 0, 0, 0, 0.05, 0], atol=1e-12)
        pose = robot.get_observation()
        assert pose["left_ee_pose.x"] == pytest.approx(0.0005)
        assert pose["right_ee_pose.x"] == pytest.approx(0.001)
    finally:
        robot.disconnect()


@pytest.mark.parametrize("clear", ["new_reference", "untracked", "rebase", "policy"])
def test_rejected_quest_goal_cannot_catch_up_after_reference_change(monkeypatch, clear):
    robot = create_robot("flexiv_wuji_dual_arm", create_robot_config("flexiv_wuji_dual_arm", debug=True))
    robot.connect()
    send = robot._send_cartesian_delta
    x = "left_delta_ee_pose.x"
    zero = dict.fromkeys(robot.action_features, 0.)
    refs = {"left": 1, "right": 1}
    try:
        monkeypatch.setattr(robot, "_send_cartesian_delta", lambda act: act.update({x: 0.}))
        robot.send_teleop_action({**zero, x: 0.01}, refs)
        monkeypatch.setattr(robot, "_send_cartesian_delta", send)
        if clear == "new_reference":
            refs["left"] += 1
        elif clear == "untracked":
            sent = robot.send_teleop_action({**zero, x: 0.01}, {**refs, "left": None})
            assert sent[x] == 0.
        elif clear == "rebase":
            robot.rebase_action_origin()
        else:
            robot.send_action(zero)
        sent = robot.send_teleop_action({**zero, x: 0.001}, refs)
        assert sent[x] == pytest.approx(0.001)
    finally:
        robot.disconnect()


@pytest.mark.parametrize("scenario", [
    "transient", "persistent", "fault", "invalid_reference", "near_limit", "near_limit_fault", "home_reference",
])
def test_flexiv_startup_checks_joint_feedback_before_switching_mode(monkeypatch, caplog, scenario):
    outside = HOME.copy()
    if scenario in ("near_limit", "near_limit_fault", "invalid_reference"):
        outside[0] = UPPER[0] + 1.07288e-5
        outside[6] = LOWER[6] - 1.23978e-5
    else:
        outside[0] = UPPER[0] + 0.001
        outside[6] = LOWER[6] - 0.002
    preferred_home = HOME + 0.02
    config = create_robot_config(
        "flexiv_wuji_dual_arm", debug=False, zero_ft_sensor_on_connect=False,
        right_home_joints=preferred_home.tolist() if scenario == "home_reference" else [],
        left_ik_reference_joints=HOME.tolist() if scenario == "invalid_reference" else None,
        right_ik_reference_joints=outside.tolist() if scenario == "invalid_reference" else None,
    )
    robot = create_robot("flexiv_wuji_dual_arm", config)
    now = 0.0
    reads = []
    mode_changes = []
    calibrations = []

    def advance(seconds):
        nonlocal now
        now += seconds

    def states():
        reads.append(now)
        if scenario == "home_reference":
            return SimpleNamespace(q=HOME, flange_pose="fresh flange", tcp_pose="fresh TCP")
        if scenario == "transient" and len(reads) > 1:
            return SimpleNamespace(q=HOME, flange_pose="fresh flange", tcp_pose="fresh TCP")
        return SimpleNamespace(q=outside, flange_pose="old flange", tcp_pose="old TCP")

    def calibrate(q, flange, tcp):
        calibrations.append((flange, tcp))
        np.testing.assert_array_equal(q, outside if scenario == "near_limit" else HOME)

    monkeypatch.setattr(flexiv_wuji, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    monkeypatch.setattr(flexiv_wuji, "FlexivRDKKinematics", lambda model, **kwargs: SimpleNamespace(
        validate_against_rdk=calibrate,
        evaluate=lambda q: (np.r_[q[:3], 1.0, 0.0, 0.0, 0.0], None),
    ))
    robot._flexivrdk = SimpleNamespace(
        Model=lambda arm: None,
        Tool=lambda arm: SimpleNamespace(params=lambda: SimpleNamespace(tcp_location=None)),
        Mode=SimpleNamespace(NRT_JOINT_IMPEDANCE="joint_impedance"),
    )
    arm = SimpleNamespace(
        info=lambda: SimpleNamespace(q_min=LOWER, q_max=UPPER, K_q_nom=np.ones(7), dq_max=np.ones(7)),
        states=states,
        operational=lambda: True,
        fault=lambda: scenario in ("fault", "near_limit_fault"),
        recovery=lambda: False,
        SwitchMode=mode_changes.append,
        SetJointImpedance=lambda stiffness, damping: None,
    )

    if scenario == "home_reference":
        robot._finish_prepare_robot("right", arm)
        np.testing.assert_array_equal(robot._active_joint_targets["right"], HOME)
        np.testing.assert_array_equal(robot._ik_reference_joints["right"], preferred_home)
        np.testing.assert_array_equal(robot._ik["right"].reference_q, preferred_home)
        return

    if scenario == "transient":
        robot._finish_prepare_robot("right", arm)
        assert reads == [0.0, 0.02]
        assert mode_changes == ["joint_impedance"]
        assert calibrations == [("fresh flange", "fresh TCP")]
        assert "J1=" in caplog.text and "A subsequent read was within the feedback tolerance" in caplog.text
        np.testing.assert_array_equal(robot._ik["right"].reference_q, HOME)
        return

    if scenario == "near_limit":
        robot._finish_prepare_robot("right", arm)
        assert reads == [0.0]
        assert mode_changes == ["joint_impedance"]
        assert calibrations == [("old flange", "old TCP")]
        expected = np.clip(outside, LOWER, UPPER)
        np.testing.assert_array_equal(robot._ik["right"].reference_q, expected)
        robot._ik["left"] = robot._ik["right"]
        monkeypatch.setattr(robot, "_arm_state", lambda side, **kwargs: states())
        robot._refresh_cached_poses()
        np.testing.assert_array_equal(robot._active_joint_targets["right"], expected)
        assert "Projected the IK seed into the command limits" in caplog.text
        for home in (False, True):
            with pytest.raises(ValueError, match="target is outside the RDK joint limits"):
                robot._send_joint_impedance_target("right", outside, home=home)
        return

    if scenario == "near_limit_fault":
        with pytest.raises(RuntimeError, match="right Flexiv arm lost readiness at the joint limit"):
            robot._finish_prepare_robot("right", arm)
        assert reads == [0.0]
        assert not mode_changes and not calibrations
        return

    if scenario == "invalid_reference":
        complaint = r"right Flexiv configured IK reference .* J1=.*excess 1\.07288e-05 rad, J7=.*"
    else:
        complaint = r"right Flexiv startup feedback .* J1=.*excess 0.001 rad, J7=.*"
    with pytest.raises(ValueError, match=complaint):
        robot._finish_prepare_robot("right", arm)
    assert not mode_changes and not calibrations
    if scenario == "invalid_reference":
        assert reads == []
    elif scenario == "fault":
        assert reads == [0.0]
    else:
        assert reads[-1] == pytest.approx(0.2)


@pytest.mark.parametrize("distance_scale", [1.0, 0.03, 0.0])
def test_shared_home_profile_with_asymmetric_limits_and_short_moves(distance_scale):
    distances = distance_scale * np.array([[1.2, 0.0, 0.3], [0.4, 0.8, 0.0]])
    caps = np.array([[0.5, 0.5, 0.5], [0.5, 0.2, 0.5]])
    velocity, acceleration, duration = flexiv_wuji._synchronized_home_limits(distances, caps, 2.0, 0.01)
    assert np.all(0 < velocity) and np.all(velocity <= caps)
    assert np.all(0 < acceleration) and np.all(acceleration <= 2.0)
    moving = distances > 0.01
    if not np.any(moving):
        assert duration == 0.0
        return
    normalized_speed = velocity[moving] / distances[moving]
    normalized_acceleration = acceleration[moving] / distances[moving]
    np.testing.assert_allclose(normalized_speed, 0.25 / distance_scale)
    np.testing.assert_allclose(normalized_acceleration, 2.0 / (1.2 * distance_scale))
    peak = min(0.3, np.sqrt(1.2 * distance_scale * 2.0))
    assert duration == pytest.approx(1.2 * distance_scale / peak + peak / 2.0)


@pytest.mark.parametrize("scenario", [
    "arms_only", "full_home", "invalid_target", "invalid_feedback", "unsettled_start",
    "hand_failure", "joint_timeout",
])
@pytest.mark.parametrize("version", [3, 4, 5, 7])
def test_direct_joint_home_and_ik_reference(monkeypatch, scenario, version):
    start_q = HOME.copy()
    start_q[-1] += 1.43
    right_target = HOME.copy()
    if scenario == "invalid_target":
        right_target[-1] = UPPER[-1] + 0.1
    config = create_robot_config(
        "flexiv_wuji_dual_arm", debug=False, arm_control_version=version,
        use_cartesian_servo_thread=version == 7,
        left_home_joints=HOME.tolist(), right_home_joints=right_target.tolist(),
        home_joint_max_vel=0.30, home_joint_max_acc=2.0, home_joint_timeout_sec=0.35,
    )
    robot = create_robot("flexiv_wuji_dual_arm", config)
    now = 0.0
    commands = []
    stopped_arms = []
    servo_events = []
    cartesian_session = version == 7 and scenario != "arms_only"

    def advance(seconds):
        nonlocal now
        assert seconds >= 0.0
        now += seconds

    monkeypatch.setattr(flexiv_wuji, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    joint_mode = "joint_impedance"
    cartesian_mode = "cartesian_motion_force"
    nominal_stiffness = np.linspace(100, 700, 7)

    class Arm:
        def __init__(self, side, q, kinematics):
            self.side = side
            self.q = q.copy()
            self.kinematics = kinematics
            self.target = None
            self.arrives_at = None
            self.current_mode = cartesian_mode if cartesian_session else joint_mode
            self.mode_changes = []
            self.impedance_restored_at = None
            self.home_profile = None

        def connected(self):
            return True

        def operational(self):
            return True

        def mode(self):
            return self.current_mode

        def fault(self):
            return False

        def states(self):
            if self.arrives_at is not None and now >= self.arrives_at:
                # Verify Home feedback against measured, rather than commanded, joints.
                self.q = self.target + 0.002
                self.arrives_at = None
            dq = np.full(7, 0.10) if scenario == "unsettled_start" else np.zeros(7)
            return SimpleNamespace(q=self.q, dq=dq, tcp_pose=self.kinematics.evaluate(self.q)[0])

        def SwitchMode(self, mode):
            assert mode in (joint_mode, cartesian_mode)
            self.current_mode = mode
            self.mode_changes.append(mode)

        def info(self):
            return SimpleNamespace(K_q_nom=nominal_stiffness)

        def SetJointImpedance(self, stiffness, damping):
            assert self.current_mode == joint_mode
            np.testing.assert_allclose(stiffness, config.joint_impedance_stiffness_scale * nominal_stiffness)
            np.testing.assert_allclose(damping, [config.joint_impedance_damping_ratio] * 7)
            self.impedance_restored_at = now

        def SendJointPosition(self, q, dq, max_velocity, max_acceleration):
            assert self.current_mode == joint_mode
            if cartesian_session:
                assert servo_events == ["pause"]
                assert self.impedance_restored_at is not None
            self.target = np.array(q)
            np.testing.assert_array_equal(self.target, HOME)
            assert dq == [0.0] * 7
            distance = np.abs(self.target - self.q)
            velocity = np.array(max_velocity)
            acceleration = np.array(max_acceleration)
            assert np.all(0 < velocity) and np.all(velocity <= config.home_joint_max_vel)
            assert np.all(0 < acceleration) and np.all(acceleration <= config.home_joint_max_acc)
            moving = distance > config.home_joint_tolerance
            self.home_profile = (velocity[moving] / distance[moving], acceleration[moving] / distance[moving])
            peak = np.minimum(velocity[moving], np.sqrt(distance[moving] * acceleration[moving]))
            travel_time = np.max(distance[moving] / peak + peak / acceleration[moving])
            if scenario != "joint_timeout" or self.side != "right":
                self.arrives_at = now + travel_time
            commands.append((f"{self.side}_arm", now))

        def Stop(self):
            stopped_arms.append(self.side)

        def SetForceControlAxis(self, enabled):
            assert self.current_mode == cartesian_mode
            assert enabled == [False] * 6

        def SetNullSpacePosture(self, q):
            assert self.current_mode == cartesian_mode
            np.testing.assert_allclose(q, HOME + 0.002)

    class Hand:
        def __init__(self, side):
            self.side = side
            self.closed = False
            self.completed = False
            self.disconnected = False

        def arm(self):
            pass

        def hold(self):
            pass

        def get_positions(self):
            return [0.0] * 20

        def check_control_ready(self):
            pass

        def home_steps(self, target, *, speed_rad_s, timeout_s, tolerance_rad):
            np.testing.assert_array_equal(target, np.zeros(20))
            assert speed_rad_s == config.hand_home_speed_rad_s
            assert timeout_s == config.hand_home_timeout_sec
            assert tolerance_rad == config.hand_home_tolerance_rad
            try:
                yield now + 0.02
                commands.append((f"{self.side}_hand", now))
                yield now + (0.05 if self.side == "left" else 0.10)
                if scenario == "hand_failure" and self.side == "left":
                    raise RuntimeError("Left hand lost Home feedback")
                self.completed = True
            finally:
                self.closed = True

        def cancel_pending_actions(self):
            pass

        def disconnect(self):
            self.disconnected = True

    robot._flexivrdk = SimpleNamespace(
        Mode=SimpleNamespace(NRT_JOINT_IMPEDANCE=joint_mode, NRT_CARTESIAN_MOTION_FORCE=cartesian_mode),
    )
    if cartesian_session:
        monkeypatch.setattr(robot, "_stop_cartesian_servo_thread", lambda: servo_events.append("pause"))
        monkeypatch.setattr(robot, "_start_cartesian_servo_thread", lambda: servo_events.append("resume"))
        monkeypatch.setattr(robot, "_zero_ft_sensor", lambda side, arm: None)
    robot._arms_only = scenario == "arms_only"
    robot.is_connected = True
    hands = {side: Hand(side) for side in ("left", "right")}
    robot._hands = hands
    arms = {}
    for side in SIDES:
        q = start_q.copy()
        if side == "right":
            q[-1] -= 0.4
        kinematics = FlexivRDKKinematics(FakeRDKModel(), tcp_in_flange=[0.02, 0.01, 0.09, 1, 0, 0, 0])
        arms[side] = Arm(side, q, kinematics)
        setattr(robot, f"_{side}_robot", arms[side])
        if version == 7:
            robot._native_joint_limits[side] = RDKJointLimits(LOWER, UPPER)
            robot._ik_reference_joints[side] = HOME.copy()
        else:
            robot._ik[side] = ConstrainedIK(
                kinematics, q if version == 3 else HOME, LOWER, UPPER,
                joint_window_rad=0.35 if version == 3 else None,
                max_joint_step_rad=TELEOP_MAX_JOINT_STEP_RAD if version in (3, 5) else None,
                home_nullspace_max_step_rad=config.ik_home_nullspace_max_step_rad if version >= 4 else None,
            )
        robot._joint_velocity_limits[side] = np.ones(7)
        if version == 3:
            with pytest.raises(ValueError, match="outside the initial"):
                robot._send_joint_impedance_target(side, HOME)
        if side == "right" and scenario == "invalid_feedback":
            arms[side].q[0] = UPPER[0] + 0.01

    failures = {
        "invalid_target": (ValueError, "right Flexiv configured Home target .*J7="),
        "invalid_feedback": (ValueError, "right Flexiv Home feedback .*J1="),
        "unsettled_start": (TimeoutError, "Flexiv arms did not settle before Home"),
        "hand_failure": (RuntimeError, "Left hand lost Home feedback"),
        "joint_timeout": (TimeoutError, "right Flexiv arm"),
    }
    if scenario in failures:
        error, message = failures[scenario]
        with pytest.raises(error, match=message):
            robot.go_home()
        assert set(stopped_arms) == set(SIDES)
        assert not robot.is_connected
    else:
        robot.go_home()

    if scenario in ("invalid_target", "invalid_feedback", "unsettled_start"):
        assert commands == []
        assert all(not arm.mode_changes for arm in arms.values())
        return

    first_home_command = min(at for _, at in commands)
    for arm in arms.values():
        modes = [joint_mode] if cartesian_session else []
        if cartesian_session and scenario not in failures:
            modes.append(cartesian_mode)
            assert servo_events == ["pause", "resume"]
        assert arm.mode_changes == modes
        if cartesian_session:
            assert arm.impedance_restored_at <= first_home_command

    for normalized_limits in zip(*(arm.home_profile for arm in arms.values()), strict=True):
        values = np.concatenate(normalized_limits)
        np.testing.assert_allclose(values, values[0])

    if scenario == "hand_failure":
        assert {name for name, _ in commands} == {"left_arm", "right_arm", "left_hand", "right_hand"}
        assert all(hand.closed and hand.disconnected for hand in hands.values())
        assert not hands["right"].completed
        return
    if scenario == "joint_timeout":
        assert all(hand.completed and hand.disconnected for hand in hands.values())
        return

    starts = dict(commands)
    assert starts["left_arm"] == starts["right_arm"]
    if scenario == "full_home":
        assert set(starts) == {"left_arm", "right_arm", "left_hand", "right_hand"}
        assert max(starts.values()) - min(starts.values()) <= 0.05
        assert all(hand.completed and hand.closed for hand in hands.values())
    else:
        assert set(starts) == {"left_arm", "right_arm"}
    for side in ("left", "right"):
        measured = HOME + 0.002
        expected_reference = measured if version == 3 or cartesian_session else HOME
        np.testing.assert_allclose(robot.get_ik_reference_joints()[side], expected_reference)
        np.testing.assert_allclose(robot._active_joint_targets[side], measured)
        if version == 7:
            assert not robot._ik
        else:
            upper_q = np.minimum(UPPER, measured + 0.35) if version == 3 else UPPER
            np.testing.assert_allclose(robot._ik[side].upper_q, upper_q)
