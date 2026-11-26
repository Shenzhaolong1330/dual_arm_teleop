"""Acceptance tool safety contract, exercised only with fake RPC and fake time."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.tools import evaluate_nero_servo as tool


class Clock:
    def __init__(self):
        self.value = 1.0

    def now(self):
        return self.value

    def sleep(self, seconds):
        self.value += max(seconds, 0.000001)


class FakeRPC:
    def __init__(self, clock):
        self.clock = clock
        self.writes = []
        self.worker = {}
        self.target = np.array([0.3, 0.1, 0.4, 0, 0, 0], dtype=float)
        self.error = None
        self.corrupt_receipt = False
        self.protocol = dict(
            protocol=tool.PROTOCOL, controller="differential_servo",
            clutch_gate="explicit_hold_v1", bounded_settling="task_only_finite_window_v1",
            pose_frame="arm_base", orientation="rotvec", rotation_delta="spatial_left_multiply",
            position_unit="m", rotation_unit="rad", tcp_offset_rpy=[0.0] * 6,
            receipt_semantics="accepted_bounded_cartesian_target",
        )

    def get_teleop_protocol(self):
        return copy.deepcopy(self.protocol)

    def get_cartesian_servo_status(self):
        return copy.deepcopy(self.worker)

    def left_robot_get_arm_status(self):
        return dict(arm_status=0, motion_status=0, all_joints_enabled=True, joint_enabled=[True] * 7)

    right_robot_get_arm_status = left_robot_get_arm_status

    def get_ee_pose_v2(self, side):
        native = tool._geometry.tool_pose(self.target, tool.TCP_IN_NATIVE, inverse=True)
        return dict(protocol=tool.PROTOCOL, pose=native.tolist(), feedback_timestamp=self.clock.now())

    def set_cartesian_servo_enabled(self, arm, enabled):
        self.writes.append(("gate", arm, enabled))
        self.worker[arm] = dict(enabled=enabled, active=False, stopping=False, fault=None)
        return copy.deepcopy(self.worker[arm])

    def servo_p_OL_v2(self, arm, delta, tcp):
        self.writes.append(("servo", arm, list(delta), list(tcp)))
        if self.error is not None:
            raise self.error
        before = self.target.copy()
        self.target = tool._geometry.integrate_pose(before, delta)
        reply = dict(protocol=tool.PROTOCOL, accepted=True, robot_arm=arm,
                     reference_pose=before.tolist(), target_pose=self.target.tolist(),
                     effective_delta=tool._geometry.pose_delta(before, self.target).tolist())
        if self.corrupt_receipt:
            reply["effective_delta"][0] += 1.0
        return reply

    def __getattr__(self, name):
        # Fail loudly if the tool ever adds an unreviewed RPC: in particular,
        # no Home, joint enabling, reset, camera, or gripper calls are allowed.
        raise AssertionError("Forbidden or unknown RPC: " + name)


class EvaluateNeroServoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.output = Path(self.tmp.name) / "result.json"
        self.clock = Clock()
        self.rpc = FakeRPC(self.clock)

    def run_tool(self, **kwargs):
        return tool.evaluate(self.rpc, self.output, clock=self.clock.now, sleep=self.clock.sleep, **kwargs)

    def test_default_is_read_only_and_saves_json_without_writes(self):
        result = self.run_tool()
        self.assertEqual(result["outcome"], "read_only_complete")
        self.assertEqual(self.rpc.writes, [])
        self.assertEqual(json.loads(self.output.read_text())["writes"], [])

    def test_direct_ik_uses_same_small_motion_envelope_without_outer_loop(self):
        self.rpc.protocol.update(controller="direct_pose_ik",
            controller_revision="bounded_direct_pose_ik_v19", command_delivery="one_target_one_js_v1",
            reference_tracking="accepted_command_fk_v1", ik_bounds="original_output_box_v1",
            partial_target="command_fk_receipt_v1")
        self.rpc.protocol.pop("bounded_settling")
        result = self.run_tool(execute=True, side="right")
        self.assertEqual(result["outcome"], "completed_sdk_measurement_only")
        nonzero = [row for row in self.rpc.writes if row[0] == "servo" and np.any(row[2])]
        self.assertEqual(len(nonzero), 4)
        self.assertTrue(all(row[1] == "right_robot" for row in nonzero))

    def test_offline_default_does_not_construct_rpc(self):
        self.assertEqual(tool.main(["--output", str(self.output)]), 0)
        result = json.loads(self.output.read_text())
        self.assertEqual(result["mode"], "offline_plan")
        self.assertEqual(result["hardware_writes"], 0)

    def test_motion_requires_explicit_single_arm_and_strict_small_parameters(self):
        with self.assertRaisesRegex(ValueError, "side"):
            self.run_tool(execute=True)
        for translation, rotation in ((0.0021, 0.5), (0.002, 0.51), (0, 0.5), (float("nan"), 0.5)):
            with self.subTest(translation=translation, rotation=rotation), self.assertRaises(ValueError):
                self.run_tool(execute=True, side="left", translation_m=translation, rotation_deg=rotation)
        self.assertEqual(self.rpc.writes, [])

    def test_execute_stays_in_small_envelope_and_preserves_zero_heartbeats(self):
        result = self.run_tool(execute=True, side="left")
        self.assertEqual(result["outcome"], "completed_sdk_measurement_only")
        servo = [row for row in self.rpc.writes if row[0] == "servo"]
        nonzero = [row for row in servo if np.any(row[2])]
        self.assertEqual(len(nonzero), 4)
        self.assertGreater(len(servo), 250)
        for row in servo:
            self.assertEqual(row[1], "left_robot")
            self.assertEqual(row[3], tool.TCP_IN_NATIVE)
            self.assertLessEqual(np.linalg.norm(row[2][:3]), 0.002)
            self.assertLessEqual(np.linalg.norm(row[2][3:]), np.deg2rad(0.5))
        self.assertEqual(self.rpc.writes[-1], ("gate", "left_robot", False))
        for stage in result["stages"]:
            self.assertLess(stage["final_error"]["position_error_m"], 1e-12)
            self.assertGreaterEqual(stage["elapsed_s"], 2.0)
        np.testing.assert_allclose(self.rpc.target, [0.3, 0.1, 0.4, 0, 0, 0], atol=1e-12)

    def test_error_and_keyboard_interrupt_save_partial_report_and_release(self):
        for error in (RuntimeError("transport failed"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                self.rpc = FakeRPC(self.clock)
                self.rpc.error = error
                result = self.run_tool(execute=True, side="right")
                self.assertIn(result["outcome"], ("error", "interrupted"))
                self.assertEqual(self.rpc.writes[-1], ("gate", "right_robot", False))
                self.assertEqual(json.loads(self.output.read_text())["error"]["type"], type(error).__name__)

    def test_old_protocol_and_existing_controller_refuse_without_writes(self):
        self.rpc.protocol.pop("bounded_settling")
        result = self.run_tool(execute=True, side="left")
        self.assertEqual(result["outcome"], "error")
        self.assertEqual(self.rpc.writes, [])
        self.rpc = FakeRPC(self.clock)
        self.rpc.worker["left_robot"] = dict(active=True, enabled=True, stopping=False, fault=None)
        result = self.run_tool(execute=True, side="left")
        self.assertEqual(result["outcome"], "error")
        self.assertEqual(self.rpc.writes, [])

    def test_bad_receipt_aborts_and_releases_gate(self):
        self.rpc.corrupt_receipt = True
        result = self.run_tool(execute=True, side="left")
        self.assertEqual(result["outcome"], "error")
        self.assertIn("inconsistent", result["error"]["message"])
        self.assertEqual(self.rpc.writes[-1], ("gate", "left_robot", False))

    def test_unhealthy_other_arm_refuses_without_gate_write(self):
        self.rpc.right_robot_get_arm_status = lambda: dict(arm_status=1)
        result = self.run_tool(execute=True, side="left")
        self.assertEqual(result["outcome"], "error")
        self.assertEqual(self.rpc.writes, [])

    def test_lost_enable_reply_still_attempts_gate_release(self):
        original = self.rpc.set_cartesian_servo_enabled
        def enable(arm, enabled):
            reply = original(arm, enabled)
            if enabled:
                raise RuntimeError("enable reply lost")
            return reply
        self.rpc.set_cartesian_servo_enabled = enable
        result = self.run_tool(execute=True, side="left")
        self.assertEqual(result["outcome"], "error")
        self.assertEqual(self.rpc.writes, [("gate", "left_robot", True), ("gate", "left_robot", False)])

    def test_large_sdk_excursion_aborts_and_releases_gate(self):
        original = self.rpc.get_ee_pose_v2
        def feedback(side):
            reply = original(side)
            if any(row[0] == "servo" for row in self.rpc.writes):
                reply["pose"][0] += 0.006
            return reply
        self.rpc.get_ee_pose_v2 = feedback
        result = self.run_tool(execute=True, side="left")
        self.assertEqual(result["outcome"], "error")
        self.assertIn("excursion", result["error"]["message"])
        self.assertEqual(self.rpc.writes[-1], ("gate", "left_robot", False))

    def add_hold_resume_residual(self, residual_m):
        original = self.rpc.servo_p_OL_v2
        nonzero_count = 0
        def submit(arm, delta, tcp):
            nonlocal nonzero_count
            if np.any(delta):
                nonzero_count += 1
            if np.any(delta) and nonzero_count == 2:
                old_goal = self.rpc.target.copy()
                # Mimic v9/v10's hold->resume: physical held-command anchor
                # differs from the prior goal by a nonzero residual, while
                # receipt.reference_pose still names the prior unfinished goal.
                self.rpc.target[0] += residual_m
                reply = original(arm, delta, tcp)
                reply["reference_pose"] = old_goal.tolist()
                reply["effective_delta"] = tool._geometry.pose_delta(old_goal, self.rpc.target).tolist()
                return reply
            return original(arm, delta, tcp)
        self.rpc.servo_p_OL_v2 = submit

    def test_bounded_hold_resume_residual_is_reported_without_false_failure(self):
        self.add_hold_resume_residual(-0.0003)
        result = self.run_tool(execute=True, side="left")
        self.assertEqual(result["outcome"], "completed_sdk_measurement_only")
        check = result["stages"][2]["receipt_checks"][0]
        np.testing.assert_allclose(check["reference_to_implied_anchor"], [-0.0003, 0, 0, 0, 0, 0], atol=1e-12)
        # The legitimate return has -1.3 mm effective change for a -1 mm
        # requested delta, reproducing the former overly-strict rejection.
        self.assertGreater(abs(check["effective_delta"][0]), tool.DEFAULT_TRANSLATION_M)
        self.assertEqual(result["accepted_target_envelope"]["translation_m"], 0.002)
        self.assertEqual(result["sdk_excursion_abort_limits"], dict(translation_m=0.003, rotation_deg=1.0))
        self.assertEqual(self.rpc.writes[-1], ("gate", "left_robot", False))

    def test_reanchor_allowance_does_not_allow_arbitrary_extra_increments(self):
        self.add_hold_resume_residual(0.0011)
        result = self.run_tool(execute=True, side="left")
        self.assertEqual(result["outcome"], "error")
        self.assertIn("reanchor allowance", result["error"]["message"])
        self.assertEqual(self.rpc.writes[-1], ("gate", "left_robot", False))
