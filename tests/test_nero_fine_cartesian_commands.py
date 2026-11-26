"""Small Nero increments must reach the RPC without a mixed-unit deadband."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from robots.dual_agilex_nero.config_nero import NeroDualArmConfig
from robots.dual_agilex_nero.nero_dual_arm import NeroDualArm
from robots.dual_agilex_nero.physical_protocol import PROTOCOL, integrate_pose
from robots.dual_arm_schema import AXES


def make_robot(tmp_path):
    quaternion = Rotation.from_euler("z", 90, degrees=True).as_quat()[[3, 0, 1, 2]].tolist()
    robot = NeroDualArm(NeroDualArmConfig(
        cameras={}, use_gripper=False, debug=False, calibration_dir=tmp_path,
        observation_pose_frame="world",
        left_base_pose_in_world=[0, 0.27, 0] + quaternion,
        right_base_pose_in_world=[0, -0.27, 0, 1, 0, 0, 0],
    ))
    robot._robot = Mock()
    robot.is_connected = True
    return robot


def action_for(left, right=None):
    right = np.zeros(6) if right is None else right
    return {
        f"{side}_delta_ee_pose.{axis}": float(value)
        for side, values in (("left", left), ("right", right))
        for axis, value in zip(AXES, values, strict=True)
    }


def vector(action, side):
    return np.array([action[f"{side}_delta_ee_pose.{axis}"] for axis in AXES])


def receipt(arm, delta):
    before = np.array([0.3, 0.1, 0.4, 0, 0, 0], dtype=float)
    return {
        "protocol": PROTOCOL, "accepted": True, "robot_arm": arm,
        "reference_pose": before.tolist(),
        "target_pose": integrate_pose(before, delta).tolist(),
        "effective_delta": np.asarray(delta).tolist(),
    }


class NeroFineCartesianCommandsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_small_increment_reaches_rpc_and_matches_effective_receipt(self):
        for delta in (
            [0.0005, 0, 0, 0, 0, 0],
            [0, -0.0003, 0.0002, 0, 0, 0],
            [0, 0, 0, 0.0005, 0, 0],
            [0.0005, 0, 0, 0, 0, 0.002],
        ):
            with self.subTest(delta=delta):
                robot = make_robot(self.root)
                robot._robot.servo_p_OL_v2.side_effect = lambda arm, sent, tcp: receipt(arm, sent)
                with patch.object(robot, "_should_send_action", return_value=True):
                    returned = robot.send_action(action_for(delta))
                robot._robot.servo_p_OL_v2.assert_called_once()
                arm, sent, tcp = robot._robot.servo_p_OL_v2.call_args.args
                self.assertEqual(arm, "left_robot")
                np.testing.assert_allclose(sent, robot._pose_transforms["left"].delta_to_base(delta), atol=1e-12)
                np.testing.assert_allclose(vector(returned, "left"), delta, atol=1e-12)
                np.testing.assert_array_equal(vector(returned, "right"), 0)

    def test_zero_increment_does_not_send_arm_rpc(self):
        for delta in (np.zeros(6), np.full(6, 1e-14)):
            with self.subTest(delta=delta):
                robot = make_robot(self.root)
                with patch.object(robot, "_should_send_action", return_value=True):
                    returned = robot.send_action(action_for(delta, delta))
                robot._robot.servo_p_OL_v2.assert_not_called()
                np.testing.assert_array_equal(vector(returned, "left"), 0)
                np.testing.assert_array_equal(vector(returned, "right"), 0)

    def test_both_arms_keep_their_own_server_effective_small_increment(self):
        robot = make_robot(self.root)
        left = np.array([0.0005, 0, 0, 0, 0, 0.0004])
        right = np.array([0, -0.0007, 0, 0.0006, 0, 0])
        scales = {"left_robot": 0.5, "right_robot": 0.25}
        robot._robot.servo_p_OL_v2.side_effect = lambda arm, sent, tcp: receipt(arm, sent * scales[arm])
        with patch.object(robot, "_should_send_action", return_value=True):
            returned = robot.send_action(action_for(left, right))
        self.assertEqual([call.args[0] for call in robot._robot.servo_p_OL_v2.call_args_list], ["left_robot", "right_robot"])
        np.testing.assert_allclose(vector(returned, "left"), left * 0.5, atol=1e-12)
        np.testing.assert_allclose(vector(returned, "right"), right * 0.25, atol=1e-12)

    def test_enabled_clutch_keeps_zero_heartbeat_and_release_disables_stream(self):
        robot = make_robot(self.root)
        robot._supports_servo_gate = True
        robot._robot.servo_p_OL_v2.side_effect = lambda arm, sent, tcp: receipt(arm, sent)
        action = action_for(np.zeros(6))
        action.update(left_grip_pressed=True, right_grip_pressed=False)
        with patch.object(robot, "_should_send_action", return_value=True):
            returned = robot.send_action(action)
            robot._robot.servo_p_OL_v2.assert_called_once()
            arm, delta, tcp = robot._robot.servo_p_OL_v2.call_args.args
            self.assertEqual(arm, "left_robot")
            np.testing.assert_array_equal(delta, 0)
            np.testing.assert_array_equal(vector(returned, "left"), 0)
            action["left_grip_pressed"] = False
            robot.send_action(action)
        self.assertEqual(robot._robot.servo_p_OL_v2.call_count, 1)
        self.assertEqual(
            [call.args for call in robot._robot.set_cartesian_servo_enabled.call_args_list],
            [("left_robot", True), ("left_robot", False)],
        )
