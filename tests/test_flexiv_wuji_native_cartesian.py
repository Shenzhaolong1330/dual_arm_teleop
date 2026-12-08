"""Exercise the Flexiv RDK arm command boundary without connecting hardware."""

from types import SimpleNamespace

import numpy as np
import pytest

from robots import create_robot, create_robot_config
from robots.dual_arm_schema import SIDES
from robots.dual_flexiv_wuji import flexiv_wuji
from robots.dual_flexiv_wuji.joint_limits import RDKJointLimits


HOME = np.array([
    0.42291723575239604, -0.7990338578403239, -0.15916353822863924,
    1.7713189944022707, -1.0173743881610386, 0.06942055815709859,
    1.006069743342674,
])
LOWER = np.array([-2.7926, -2.269, -2.967, -1.867, -2.967, -1.396, -2.967])
UPPER = np.array([2.7926, 2.269, 2.967, 2.688, 2.967, 4.538, 2.967])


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


@pytest.mark.parametrize("scenario", [
    "transient", "persistent", "fault", "invalid_home", "near_limit", "near_limit_fault", "home_reference",
])
def test_flexiv_startup_checks_joint_feedback_before_switching_mode(monkeypatch, caplog, scenario):
    outside = HOME.copy()
    if scenario in ("near_limit", "near_limit_fault", "invalid_home"):
        outside[0] = UPPER[0] + 1.07288e-5
        outside[6] = LOWER[6] - 1.23978e-5
    else:
        outside[0] = UPPER[0] + 0.001
        outside[6] = LOWER[6] - 0.002
    configured_home = outside if scenario == "invalid_home" else HOME + 0.02
    config = create_robot_config(
        "flexiv_wuji_dual_arm", debug=False, right_home_joints=configured_home.tolist(),
    )
    robot = create_robot("flexiv_wuji_dual_arm", config)
    now = 0.0
    reads = []
    calls = []

    def advance(seconds):
        nonlocal now
        now += seconds

    tcp = [0.5, 0.1, 0.15, 1., 0., 0., 0.]

    def states():
        reads.append(now)
        settled = scenario == "home_reference" or (scenario == "transient" and len(reads) > 1)
        return SimpleNamespace(q=HOME if settled else outside, tcp_pose=tcp)

    monkeypatch.setattr(flexiv_wuji, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    monkeypatch.setattr(robot, "_zero_ft_sensor", lambda side, arm: calls.append("zero_ft"))
    robot._flexivrdk = SimpleNamespace(Mode=SimpleNamespace(NRT_CARTESIAN_MOTION_FORCE="cartesian"))
    arm = SimpleNamespace(
        info=lambda: SimpleNamespace(q_min=LOWER, q_max=UPPER, dq_max=np.ones(7)),
        states=states,
        operational=lambda: True,
        fault=lambda: scenario in ("fault", "near_limit_fault"),
        recovery=lambda: False,
        SwitchMode=lambda mode: calls.append(mode),
        SetForceControlAxis=lambda axes: calls.append(axes),
        SetNullSpacePosture=lambda q: calls.append(q),
    )

    if scenario in ("home_reference", "transient", "near_limit"):
        robot._finish_prepare_robot("right", arm)
        expected = np.clip(outside, LOWER, UPPER) if scenario == "near_limit" else HOME
        assert calls == ["zero_ft", "cartesian", [False] * 6, expected.tolist()]
        if scenario == "transient":
            assert reads == [0.0, 0.02]
            assert "A subsequent read was within the feedback tolerance" in caplog.text
        else:
            assert reads == [0.0]

        if scenario == "near_limit":
            robot._joint_limits["left"] = robot._joint_limits["right"]
            monkeypatch.setattr(robot, "_arm_state", lambda side, **kwargs: states())
            joints = robot._refresh_arm_feedback()
            np.testing.assert_array_equal(joints["right"], expected)
            np.testing.assert_array_equal(robot._cached_right_pose7, tcp)
            assert "Projected the posture reference into the command limits" in caplog.text
            with pytest.raises(ValueError, match="target is outside the RDK joint limits"):
                robot._send_joint_impedance_target("right", outside)
        return

    if scenario == "near_limit_fault":
        with pytest.raises(RuntimeError, match="right Flexiv arm lost readiness at the joint limit"):
            robot._finish_prepare_robot("right", arm)
        assert reads == [0.0]
    elif scenario == "invalid_home":
        with pytest.raises(ValueError, match=r"right Flexiv configured Home target .* J1=.* J7="):
            robot._finish_prepare_robot("right", arm)
        assert reads == []
    else:
        with pytest.raises(ValueError, match=r"right Flexiv startup feedback .* J1=.*excess 0.001 rad, J7="):
            robot._finish_prepare_robot("right", arm)
        assert reads[-1] == pytest.approx(0.0 if scenario == "fault" else 0.2)
    assert calls == []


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
def test_direct_joint_home_and_cartesian_reference(monkeypatch, scenario):
    start_q = HOME.copy()
    start_q[-1] += 1.43
    right_target = HOME.copy()
    if scenario == "invalid_target":
        right_target[-1] = UPPER[-1] + 0.1
    config = create_robot_config(
        "flexiv_wuji_dual_arm", debug=False,
        left_home_joints=HOME.tolist(), right_home_joints=right_target.tolist(),
        home_joint_max_vel=0.30, home_joint_max_acc=2.0, home_joint_timeout_sec=0.35,
    )
    robot = create_robot("flexiv_wuji_dual_arm", config)
    now = 0.0
    commands = []
    stopped_arms = []
    servo_events = []
    cartesian_session = scenario != "arms_only"

    def advance(seconds):
        nonlocal now
        assert seconds >= 0.0
        now += seconds

    monkeypatch.setattr(flexiv_wuji, "time", SimpleNamespace(monotonic=lambda: now, sleep=advance))
    joint_mode = "joint_impedance"
    cartesian_mode = "cartesian_motion_force"
    nominal_stiffness = np.linspace(100, 700, 7)

    class Arm:
        def __init__(self, side, q):
            self.side = side
            self.q = q.copy()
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
            return SimpleNamespace(q=self.q, dq=dq, tcp_pose=[0.5, 0.1, 0.15, 1., 0., 0., 0.])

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
        arms[side] = Arm(side, q)
        setattr(robot, f"_{side}_robot", arms[side])
        robot._joint_limits[side] = RDKJointLimits(LOWER, UPPER)
        robot._joint_velocity_limits[side] = np.ones(7)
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
        np.testing.assert_allclose(robot.get_arm_joint_positions()[side], measured)
