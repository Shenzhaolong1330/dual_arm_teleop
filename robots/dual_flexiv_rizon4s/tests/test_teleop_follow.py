"""Exercise configured Grip -> action processors -> Flexiv servo with fake I/O."""

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from lerobot.processor import make_default_processors
from robots import create_robot_config
from robots.dual_flexiv_rizon4s.flexiv_dual_arm import FlexivDualArm
from scripts.core.run_record import RecordConfig
from teleoperators.oculus_teleoperator import OculusTeleop


class Reader:
    def __init__(self):
        self.poses = {side: np.eye(4) for side in ("l", "r")}
        self.buttons = {"LG": False, "RG": False}

    def get_transformations_and_buttons(self):
        return self.poses, self.buttons

    def stop(self):
        pass


class TeleopFollowTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3]
        record = yaml.safe_load((root / "scripts/config/record_cfg.yaml").read_text())["record"]
        record["robot_type"] = "flexiv_dual_arm"
        record["run_mode"] = "run_record"
        self.rc = RecordConfig(record)
        self.reader = Reader()
        self.teleop = OculusTeleop(self.rc.create_teleop_config())
        with patch("teleoperators.oculus_teleoperator.oculus.oculus_dual_arm_robot.OculusReader",
                   return_value=self.reader):
            self.teleop.connect()
        self.addCleanup(self.teleop.disconnect)

    def test_left_grip_moves_only_right_servo_and_reaches_controller_call(self):
        self.assertTrue(self.teleop.cfg.mirror_teleop)
        self.reader.buttons["LG"] = True
        self.teleop.get_action()  # Capture the clutch reference on press.
        self.reader.poses["l"][0, 3] += 0.01
        raw = self.teleop.get_action()
        left = [raw[f"left_delta_ee_pose.{axis}"] for axis in ("x", "y", "z")]
        right = [raw[f"right_delta_ee_pose.{axis}"] for axis in ("x", "y", "z")]
        np.testing.assert_array_equal(left, 0)
        self.assertGreater(np.linalg.norm(right), 0)

        teleop_processor, robot_processor, _ = make_default_processors()
        action = robot_processor((teleop_processor((raw, {})), {}))
        config = create_robot_config("flexiv_dual_arm", **{
            **self.rc.robot_extra_config, "cameras": {}, "use_gripper": False, "debug": False,
        })
        adapter = FlexivDualArm(config)
        adapter.is_connected = True
        adapter._left_robot, adapter._right_robot = Mock(), Mock()
        pose = np.array([0.4, 0, 0.3, 1, 0, 0, 0], dtype=float)
        adapter._cached_left_pose7 = pose.copy()
        adapter._cached_right_pose7 = pose.copy()
        adapter._reset_servo_targets_from_cached()
        adapter.send_action(action)
        np.testing.assert_array_equal(adapter._servo_left_target_pose7, pose)
        self.assertGreater(np.linalg.norm(adapter._servo_right_target_pose7[:3] - pose[:3]), 0)

        original_send = adapter._send_cartesian_pose_targets
        def send_once(*args):
            original_send(*args)
            adapter._servo_stop_event.set()
        adapter._send_cartesian_pose_targets = send_once
        adapter._cartesian_servo_loop()
        command = adapter._right_robot.SendCartesianMotionForce.call_args.args[0]
        self.assertGreater(np.linalg.norm(np.array(command[:3]) - pose[:3]), 0)
        adapter._left_robot.SendCartesianMotionForce.assert_called_once()

    def test_trigger_alone_does_not_enable_arm_following(self):
        self.teleop.get_action()
        self.reader.buttons.update({"LTr": True, "leftTrig": (1.0,)})
        self.reader.poses["l"][0, 3] += 0.01
        action = self.teleop.get_action()
        self.assertFalse(action["left_grip_pressed"])
        self.assertFalse(action["right_grip_pressed"])
        self.assertEqual(action["right_gripper_width"], 0.0)
        for side in ("left", "right"):
            for axis in ("x", "y", "z", "rx", "ry", "rz"):
                self.assertEqual(action[f"{side}_delta_ee_pose.{axis}"], 0.0)


class CartesianCommandDelayTests(unittest.TestCase):
    def run_servo(self, adapter, times):
        clock = Mock(return_value=times[0])
        sent = []

        def capture(left, right):
            sent.append((left.copy(), right.copy()))
            if len(sent) == len(times):
                adapter._servo_stop_event.set()

        def advance_clock(timeout):
            if not adapter._servo_stop_event.is_set():
                clock.return_value = times[len(sent)]

        adapter._servo_stop_event.clear()
        module = "robots.dual_flexiv_rizon4s.flexiv_dual_arm"
        with (
            patch(f"{module}.time.perf_counter", clock),
            patch.object(adapter, "_send_cartesian_pose_targets", side_effect=capture),
            patch.object(adapter._servo_stop_event, "wait", side_effect=advance_clock),
        ):
            adapter._cartesian_servo_loop()
        return sent

    def make_adapter(self, delay_ms):
        cfg = create_robot_config(
            "flexiv_dual_arm",
            use_cartesian_servo_thread=True,
            cartesian_servo_hz=200,
            cartesian_servo_alpha=0.25,
            cartesian_command_delay_ms=delay_ms,
        )
        adapter = FlexivDualArm(cfg)
        adapter._servo_left_target_pose7[0] += 0.01
        adapter._servo_right_target_pose7[1] += 0.02
        return adapter

    def test_command_delay_holds_then_sends_due_pairs_without_burst(self):
        # The jump in time stands in for a scheduler stall.
        times = (0.0, 0.039, 0.075, 0.085, 0.120, 0.150, 0.180, 0.250)
        baseline_adapter = self.make_adapter(0)
        initial = (baseline_adapter._cached_left_pose7, baseline_adapter._cached_right_pose7)
        baseline = self.run_servo(baseline_adapter, times)
        self.assertGreater(baseline[0][0][0], initial[0][0])
        for delay_ms in (75, 150):
            with self.subTest(delay_ms=delay_ms):
                delayed = self.run_servo(self.make_adapter(delay_ms), times)
                for index, now in enumerate(times):
                    due = [i for i, source in enumerate(times[:index + 1]) if source + delay_ms / 1000 <= now]
                    np.testing.assert_array_equal(delayed[index], baseline[due[-1]] if due else initial)

    def test_stopped_loop_drops_pending_commands_before_restart(self):
        adapter = self.make_adapter(75)
        self.run_servo(adapter, (0.0, 0.005, 0.010))
        adapter._cached_left_pose7[0] = 0.4
        adapter._cached_right_pose7[1] = 0.5
        adapter._reset_servo_targets_from_cached()
        restarted = self.run_servo(adapter, (1.0, 1.005, 1.100, 1.200))
        for pair in restarted:
            np.testing.assert_array_equal(pair, (adapter._cached_left_pose7, adapter._cached_right_pose7))

    def test_invalid_delay_and_positive_delay_without_servo_are_rejected(self):
        for delay_ms in (-1, float("inf"), float("nan"), True):
            with self.subTest(delay_ms=delay_ms), self.assertRaisesRegex(ValueError, "delay_ms"):
                create_robot_config("flexiv_dual_arm", cartesian_command_delay_ms=delay_ms)
        with self.assertRaisesRegex(ValueError, "servo thread"):
            create_robot_config("flexiv_dual_arm", cartesian_command_delay_ms=75, use_cartesian_servo_thread=False)


class CartesianVelocityFeedforwardTests(unittest.TestCase):
    def test_velocity_uses_controller_axes_and_reaches_only_the_velocity_argument(self):
        config = create_robot_config(
            "flexiv_dual_arm", use_cartesian_servo_thread=True, cartesian_velocity_feedforward_scale=0.5
        )
        adapter = FlexivDualArm(config)
        adapter._left_robot, adapter._right_robot = Mock(), Mock()
        previous_rotation = Rotation.from_euler("x", 90, degrees=True)
        current_rotation = Rotation.from_rotvec([0, 0, 0.001]) * previous_rotation
        previous = np.r_[[0.4, 0, 0.3], previous_rotation.as_quat()[[3, 0, 1, 2]]]
        current = np.r_[[0.41, 0, 0.3], current_rotation.as_quat()[[3, 0, 1, 2]]]
        velocity = adapter._cartesian_target_velocity(previous, current, 0.005)
        np.testing.assert_allclose(velocity, [0.4, 0, 0, 0, 0, 0.1], atol=1e-12)
        stationary = adapter._cartesian_target_velocity(previous, previous, 0.005)
        np.testing.assert_allclose(stationary, [0] * 6, atol=1e-12)
        adapter._send_cartesian_pose_targets(current, previous, target_velocities=(velocity, stationary))
        adapter._left_robot.SendCartesianMotionForce.assert_called_once_with(
            current.tolist(), [0.0] * 6, velocity, 0.8, 1.2, 3.0, 6.0
        )
        adapter._right_robot.SendCartesianMotionForce.assert_called_once_with(
            previous.tolist(), [0.0] * 6, stationary, 0.8, 1.2, 3.0, 6.0
        )


if __name__ == "__main__":
    unittest.main()
