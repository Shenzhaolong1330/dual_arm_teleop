"""Force-mode prerequisites with fake controllers; no hardware or real waits."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from robots.dual_flexiv_rizon4s.config_flexiv import FlexivDualArmConfig
from robots.dual_flexiv_rizon4s.flexiv_dual_arm import FlexivDualArm


class ForceModeReadinessTests(unittest.TestCase):
    def make_adapter(self, **overrides):
        config = dict(debug=False, switch_cartesian_mode_on_connect=True,
                      zero_ft_sensor_on_connect=False)
        config.update(overrides)
        adapter = FlexivDualArm(FlexivDualArmConfig(**config))
        adapter._flexivrdk = SimpleNamespace(Mode=SimpleNamespace(
            NRT_PRIMITIVE_EXECUTION="primitive",
            NRT_CARTESIAN_MOTION_FORCE="cartesian",
        ))
        return adapter

    def test_zero_finishes_before_cartesian_mode_even_with_flag_disabled(self):
        adapter = self.make_adapter()
        controller = Mock()
        controller.primitive_states.return_value = {"terminated": True}
        adapter._finish_prepare_robot("left", controller)
        self.assertEqual(controller.method_calls, [
            unittest.mock.call.SwitchMode("primitive"),
            unittest.mock.call.ExecutePrimitive("ZeroFTSensor", {}),
            unittest.mock.call.primitive_states(),
            unittest.mock.call.SwitchMode("cartesian"),
            unittest.mock.call.SetForceControlAxis([False] * 6),
        ])

    def test_explicit_impedance_is_applied_after_entering_cartesian_mode(self):
        adapter = self.make_adapter(cartesian_impedance_stiffness_scale=0.8)
        controller = Mock()
        controller.primitive_states.return_value = {"terminated": True}
        controller.info.return_value = SimpleNamespace(K_x_nom=[1000, 1200, 1400, 100, 120, 140])
        adapter._finish_prepare_robot("right", controller)
        self.assertEqual(controller.method_calls[-4:], [
            unittest.mock.call.SwitchMode("cartesian"),
            unittest.mock.call.SetForceControlAxis([False] * 6),
            unittest.mock.call.info(),
            unittest.mock.call.SetCartesianImpedance([800.0, 960.0, 1120.0, 80.0, 96.0, 112.0]),
        ])

    def test_setting_damping_alone_applies_nominal_stiffness(self):
        adapter = self.make_adapter(cartesian_impedance_damping_ratio=0.65)
        adapter._zero_ft_sensor = Mock()
        controller = Mock()
        nominal = [1000.0, 1200.0, 1400.0, 100.0, 120.0, 140.0]
        controller.info.return_value = SimpleNamespace(K_x_nom=nominal)
        adapter._finish_prepare_robot("left", controller)
        controller.SetCartesianImpedance.assert_called_once_with(nominal, [0.65] * 6)

    def test_explicit_damping_respects_the_rdk_range(self):
        for value in (0.29, 0.81, True, float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "damping_ratio"):
                self.make_adapter(cartesian_impedance_damping_ratio=value)

    def test_explicit_impedance_rejects_invalid_controller_stiffness(self):
        adapter = self.make_adapter(cartesian_impedance_stiffness_scale=1.0)
        adapter._zero_ft_sensor = Mock()
        controller = Mock()
        controller.info.return_value = SimpleNamespace(K_x_nom=[1000, 1000, 0, 100, 100, 100])
        with self.assertRaisesRegex(RuntimeError, "Invalid nominal Cartesian stiffness"):
            adapter._finish_prepare_robot("left", controller)
        controller.SetCartesianImpedance.assert_not_called()

    def test_explicit_impedance_scale_must_be_positive_and_at_most_nominal(self):
        for value in (0.0, 1.1, True, float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "stiffness_scale"):
                self.make_adapter(cartesian_impedance_stiffness_scale=value)

    def test_zero_failure_prevents_entering_cartesian_mode(self):
        adapter = self.make_adapter()
        adapter._zero_ft_sensor = Mock(side_effect=RuntimeError("zero failed"))
        controller = Mock()
        with self.assertRaisesRegex(RuntimeError, "zero failed"):
            adapter._finish_prepare_robot("left", controller)
        controller.SwitchMode.assert_not_called()

    def test_readonly_and_debug_do_not_zero_or_switch_modes(self):
        for options in ({"switch_cartesian_mode_on_connect": False},
                        {"debug": True, "zero_ft_sensor_on_connect": True}):
            with self.subTest(options=options):
                adapter = self.make_adapter(**options)
                controller = Mock()
                adapter._finish_prepare_robot("left", controller)
                self.assertEqual(controller.method_calls, [])

    def test_reset_zeroes_both_arms_after_gripper_setup(self):
        adapter = self.make_adapter(reset_go_home=True)
        adapter.is_connected = True
        adapter._left_robot = Mock()
        adapter._right_robot = Mock()
        sequence = Mock()
        for method in ("_stop_cartesian_servo_thread", "_execute_home_for_sides",
                       "_stop_arms_for_sides", "_prepare_grippers", "_initialize_grippers",
                       "move_gripper_width", "_finish_prepare_robot",
                       "_refresh_cached_poses", "_start_cartesian_servo_thread"):
            stub = Mock()
            setattr(adapter, method, stub)
            sequence.attach_mock(stub, method)
        adapter.reset()
        names = [call[0] for call in sequence.mock_calls]
        self.assertLess(names.index("move_gripper_width"), names.index("_finish_prepare_robot"))
        self.assertEqual(adapter._finish_prepare_robot.call_args_list, [
            unittest.mock.call("left", adapter._left_robot),
            unittest.mock.call("right", adapter._right_robot),
        ])


if __name__ == "__main__":
    unittest.main()
