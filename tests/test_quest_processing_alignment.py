"""Replay identical Quest streams through the real configured teleop pipelines."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from robots import create_robot_config
from robots.dual_arm_schema import recording_semantics, validate_recording_semantics
from robots.physical_alignment import physical_metadata
from scripts.core.run_record import RecordConfig
from scripts.utils.dataset_utils import validate_merge_semantics
from teleoperators.oculus_teleoperator import OculusTeleop, OculusTeleopConfig
from teleoperators.oculus_teleoperator.processing_profiles import (
    CROSS_EMBODIMENT_PROFILE, PROCESSING_PARAMETER_KEYS, processing_profile_parameters,
)

ROOT = Path(__file__).resolve().parents[1]
INSTALLATIONS = json.loads((ROOT / "tests/fixtures/quest_installation_mappings.json").read_text())


def record_config(path, run_mode="run_record"):
    record = yaml.safe_load((ROOT / "scripts/config/record_cfg.yaml").read_text())["record"]
    record["run_mode"] = run_mode
    record["policy"] = {"type": "act", "config_path": "scripts/config/policies/act_reason_config.yaml"}
    record["robot_type"] = "franka_dual_arm" if "franka" in str(path) else (
        "nero_dual_arm" if "nero_cofig" in str(path) else "flexiv_dual_arm"
    )
    record["das_config_path"] = str(ROOT / path)
    return RecordConfig(record)


class Reader:
    def __init__(self):
        self.poses = {hand: np.eye(4) for hand in ("l", "r")}
        self.missing = False
        self.buttons = {"LG": True, "RG": True, "leftTrig": (0.5,), "rightTrig": (0.5,)}

    def get_transformations_and_buttons(self):
        return {} if self.missing else self.poses, self.buttons

    def advance(self, left, right):
        for hand, delta in (("l", left), ("r", right)):
            self.poses[hand][:3, 3] += delta[:3]
            self.poses[hand][:3, :3] = Rotation.from_rotvec(delta[3:]).as_matrix() @ self.poses[hand][:3, :3]


def connect(config):
    reader = Reader()
    teleop = OculusTeleop(config)
    with patch("teleoperators.oculus_teleoperator.oculus.oculus_dual_arm_robot.OculusReader", return_value=reader):
        teleop.connect()
    return teleop, reader


def controller_frame_vectors(action, config):
    """Undo installation/routing only, so common response traces can be compared."""
    translation_basis = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
    rotation_basis = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    mirror = np.diag([-1, -1, 1]) if config.mirror_teleop else np.eye(3)
    result = {}
    for destination in ("left", "right"):
        source = ("right" if destination == "left" else "left") if config.mirror_teleop else destination
        signs = getattr(config, f"{source}_channel_signs")
        position = np.array([action[f"{destination}_delta_ee_pose.{axis}"] for axis in ("x", "y", "z")])
        rotation = np.array([action[f"{destination}_delta_ee_pose.{axis}"] for axis in ("rx", "ry", "rz")])
        position_map = mirror @ np.diag(signs[:3]) @ np.eye(3)[config.position_axis_order] @ translation_basis
        rotation_map = mirror @ np.diag(signs[3:]) @ np.eye(3)[config.rotation_axis_order] @ rotation_basis
        result[source] = np.r_[np.linalg.solve(position_map, position), np.linalg.solve(rotation_map, rotation)]
    return result


def canonical_teleop_config(path):
    """Test the common profile explicitly, including on Nero's installation."""
    config = record_config(path).create_teleop_config()
    config.processing_profile = CROSS_EMBODIMENT_PROFILE
    for key, value in processing_profile_parameters().items():
        setattr(config, key, value)
    return config


class QuestProcessingAlignmentTest(unittest.TestCase):
    def test_nero_normal_wrist_turn_keeps_translation_while_large_tracking_jump_still_stops(self):
        path = 'scripts/config/robots/nero_cofig.yaml'
        custom = record_config(path).create_teleop_config()
        common = canonical_teleop_config(path)
        for config, should_pass in ((custom, True), (common, False)):
            teleop, reader = connect(config)
            try:
                teleop.get_action()
                reader.advance(np.array([.005, 0, 0, 0, 0, .16]), np.zeros(6))
                output = controller_frame_vectors(teleop.get_action(), config)['left']
                if should_pass:
                    self.assertGreater(np.linalg.norm(output[:3]), 0.)
                    self.assertGreater(np.linalg.norm(output[3:]), 0.)
                else:
                    np.testing.assert_array_equal(output, np.zeros(6))
                reader.advance(np.array([.005, 0, 0, 0, 0, .6]), np.zeros(6))
                output = controller_frame_vectors(teleop.get_action(), config)['left']
                np.testing.assert_array_equal(output, np.zeros(6))
            finally:
                teleop.disconnect()

    def test_configured_response_profiles_preserve_installations(self):
        expected = processing_profile_parameters()
        for path, baseline in INSTALLATIONS.items():
            with self.subTest(path=path):
                raw = yaml.safe_load((ROOT / path).read_text())
                for key, value in baseline["mapping"].items():
                    self.assertEqual(raw["teleop"]["oculus_config"][key], value)
                for key, value in baseline["installation"].items():
                    self.assertEqual(raw["robot"][key], value)
                cfg = record_config(path).create_teleop_config()
                if "nero_cofig" in path:
                    self.assertIsNone(cfg.processing_profile)
                    self.assertEqual(cfg.processing_metadata()["profile"], "custom")
                    self.assertEqual(cfg.processing_metadata()["parameters"],
                                     {**expected, "action_smoothing_min_cutoff": 6.0, "action_spike_rotation": 0.35})
                    self.assertEqual(set(PROCESSING_PARAMETER_KEYS).intersection(raw["teleop"]["oculus_config"]),
                                     set(PROCESSING_PARAMETER_KEYS))
                else:
                    self.assertEqual(cfg.processing_profile, CROSS_EMBODIMENT_PROFILE)
                    self.assertEqual(cfg.processing_metadata()["parameters"], expected)
                    self.assertTrue(set(PROCESSING_PARAMETER_KEYS).isdisjoint(raw["teleop"]["oculus_config"]))

    def test_flexiv_controller_presets_are_shared_by_teleop_and_policy(self):
        hardware_path = ROOT / "scripts/config/robots/flexiv_config.yaml"
        hardware = yaml.safe_load(hardware_path.read_text())
        response_filename = hardware["controller_response_config"]
        response = yaml.safe_load(hardware_path.with_name(response_filename).read_text())

        with TemporaryDirectory() as directory:
            path = Path(directory) / hardware_path.name
            legacy_path = path.with_name("legacy_flexiv.yaml")
            legacy_path.write_text(yaml.safe_dump({
                key: value for key, value in hardware.items() if key != "controller_response_config"
            }))
            legacy = record_config(legacy_path)
            base_quest = legacy.create_teleop_config().processing_metadata()
            legacy_arm = create_robot_config("flexiv_dual_arm", **legacy.robot_extra_config)

            path.write_text(yaml.safe_dump(hardware))
            response_path = path.with_name(response_filename)
            for name, preset in response["controller_response_profiles"].items():
                response_path.write_text(yaml.safe_dump({**response, "controller_response": name}))
                expected = {**legacy.robot_extra_config, **{k: v for k, v in preset.items() if v is not None}}
                for mode in ("run_record", "run_policy"):
                    with self.subTest(profile=name, mode=mode):
                        config = record_config(path, run_mode=mode)
                        self.assertEqual(config.controller_response, name)
                        self.assertEqual(config.robot_extra_config, expected)
                        self.assertEqual(config.create_teleop_config().processing_metadata(), base_quest)
                        if name == "standard":
                            arm = create_robot_config("flexiv_dual_arm", **config.robot_extra_config)
                            self.assertEqual(config.robot_extra_config, legacy.robot_extra_config)
                            self.assertEqual(physical_metadata(arm), physical_metadata(legacy_arm))

            tuned_profiles = deepcopy(response["controller_response_profiles"])
            tuned_profiles["responsive"].update(
                cartesian_max_linear_vel=0.7,
                cartesian_impedance_stiffness_scale=0.8,
                cartesian_impedance_damping_ratio=0.65,
            )
            response_path.write_text(yaml.safe_dump({
                "controller_response": "responsive",
                "controller_response_profiles": tuned_profiles,
            }))
            tuned = record_config(path, run_mode="run_record")
            arm = create_robot_config("flexiv_dual_arm", **tuned.robot_extra_config)
            metadata = physical_metadata(arm)
            self.assertEqual(metadata["flexiv_rdk_cartesian_limits"]["max_linear_vel_m_s"], 0.7)
            self.assertEqual(metadata["flexiv_cartesian_impedance"], {"stiffness_scale": 0.8, "damping_ratio": 0.65})

            response_path.write_text(yaml.safe_dump({**response, "controller_response": "typo"}))
            for mode in ("run_record", "run_policy"):
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "controller_response"):
                    record_config(path, run_mode=mode)
            mixed = record_config(path, run_mode="run_mix")
            self.assertIsNone(mixed.controller_response)
            self.assertEqual(mixed.robot_extra_config, legacy.robot_extra_config)

    def test_recording_resume_can_distinguish_delayed_flexiv_runs_from_legacy_runs(self):
        standard = create_robot_config("flexiv_dual_arm", use_cartesian_servo_thread=True)
        delayed = create_robot_config(
            "flexiv_dual_arm", use_cartesian_servo_thread=True, cartesian_command_delay_ms=75
        )
        baseline = recording_semantics({}, standard)
        experimental = recording_semantics({}, delayed)
        validate_recording_semantics(experimental, {}, experimental)
        validate_recording_semantics(baseline, {}, baseline)
        for actual, expected in ((baseline, experimental), (experimental, baseline)):
            with self.assertRaisesRegex(ValueError, "flexiv_cartesian_command_delay_ms"):
                validate_recording_semantics(actual, {}, expected)

    def test_direct_config_uses_identical_defaults_without_shared_mutable_lists(self):
        first = OculusTeleopConfig(processing_profile=CROSS_EMBODIMENT_PROFILE)
        second = OculusTeleopConfig(processing_profile=CROSS_EMBODIMENT_PROFILE)
        self.assertEqual(first.processing_metadata()["parameters"], processing_profile_parameters())
        first.left_pose_scaler[0] = 9.0
        self.assertEqual(second.left_pose_scaler, [1.0, 1.0])
        self.assertEqual(processing_profile_parameters()["left_pose_scaler"], [1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "left_pose_scaler"):
            first.processing_metadata()

    def test_named_profile_rejects_local_drift_and_unknown_versions(self):
        base = yaml.safe_load((ROOT / "scripts/config/record_cfg.yaml").read_text())["record"]
        base["run_mode"] = "run_record"
        base["robot_type"] = "flexiv_dual_arm"
        for key, value in (("left_pose_scaler", [0.5, 1]), ("action_smoothing_method", "ema"),
                           ("action_deadband_rotation", 0), ("gripper_trigger_gamma", 0.7),
                           ("processing_profile", "typo_v1")):
            raw = deepcopy(base)
            raw["teleop"] = {"oculus_config": {key: value}}
            with self.subTest(key=key), self.assertRaises(ValueError):
                RecordConfig(raw)
        with self.assertRaisesRegex(ValueError, "gripper_trigger_gamma"):
            OculusTeleopConfig(processing_profile=CROSS_EMBODIMENT_PROFILE, gripper_trigger_gamma=0.7)
        raw = deepcopy(base)
        raw["fps"] = 15
        with self.assertRaisesRegex(ValueError, "fps=30"):
            RecordConfig(raw)
        # Deliberate custom experiments remain possible without masquerading as v1.
        raw["teleop"] = {"oculus_config": {"processing_profile": None, "action_smoothing_method": "ema"}}
        custom = RecordConfig(raw).create_teleop_config()
        self.assertEqual(custom.processing_metadata()["profile"], "custom")
        self.assertEqual(custom.action_smoothing_method, "ema")

    def test_named_profile_motion_streams_match_after_removing_geometry(self):
        traces = []
        for path in INSTALLATIONS:
            cfg = canonical_teleop_config(path)
            teleop, reader = connect(cfg)
            try:
                samples = [teleop.get_action()]
                deltas = [
                    ([0.001, -0.002, 0.003, 0.004, -0.005, 0.006], [-0.003, 0.001, 0.002, -0.007, 0.004, 0.005]),
                    ([0.00001] * 6, [-0.00001] * 6),  # Both below deadbands.
                    ([0.003, 0.001, -0.002, 0.006, 0.005, -0.004], [0.002, -0.003, 0.001, 0.003, -0.004, 0.005]),
                    ([0] * 6, [0] * 6),  # Filter tail.
                    ([0.2, 0, 0, 0.01, 0, 0], [0.2, 0, 0, 0.01, 0, 0]),  # Rejected spikes.
                    ([0.002, 0, 0, 0, 0.004, 0], [0, 0.002, 0, 0.004, 0, 0]),
                ]
                for left, right in deltas:
                    reader.advance(np.array(left), np.array(right))
                    samples.append(teleop.get_action())
                reader.missing = True
                samples.extend(teleop.get_action() for _ in range(3))
                reader.missing = False
                reader.buttons.update(LG=False, RG=False)
                samples.append(teleop.get_action())
                reader.advance(np.full(6, 0.01), np.full(6, 0.01))
                reader.buttons.update(LG=True, RG=True)
                samples.append(teleop.get_action())  # New clutch reference, no jump.
                traces.append([controller_frame_vectors(sample, cfg) for sample in samples])
            finally:
                teleop.disconnect()
        reference = traces[0]
        self.assertGreater(np.linalg.norm(reference[1]["left"]), 0)
        self.assertLess(np.linalg.norm(reference[1]["left"]), np.linalg.norm([0.001, -0.002, 0.003, 0.004, -0.005, 0.006]))
        for trace in traces:
            for i, sample in enumerate(trace):
                for side in ("left", "right"):
                    np.testing.assert_allclose(sample[side], reference[i][side], atol=1e-12)
            for i in (0, 5, 9, 10, 11):
                for side in ("left", "right"):
                    np.testing.assert_array_equal(trace[i][side], 0)

    def test_common_profile_deadband_and_rotation_spike_are_identical_from_a_fresh_reference(self):
        for path in INSTALLATIONS:
            for delta in ([0.00001] * 6, [0, 0, 0, 0.2, 0, 0]):
                cfg = canonical_teleop_config(path)
                teleop, reader = connect(cfg)
                try:
                    teleop.get_action()
                    reader.advance(np.array(delta), np.array(delta))
                    output = controller_frame_vectors(teleop.get_action(), cfg)
                    for value in output.values():
                        np.testing.assert_array_equal(value, 0)
                finally:
                    teleop.disconnect()

    def test_trigger_curve_matches_normalized_aperture_with_hardware_limits_retained(self):
        for path in INSTALLATIONS:
            cfg = record_config(path).create_teleop_config()
            teleop, reader = connect(cfg)
            try:
                for trigger in (0, 0.01, 0.02, 0.25, 0.5, 0.75, 0.98, 0.99, 1):
                    reader.buttons.update(leftTrig=(trigger,), rightTrig=(1 - trigger,))
                    actual = teleop.get_action()
                    for destination in ("left", "right"):
                        source = ("right" if destination == "left" else "left") if cfg.mirror_teleop else destination
                        raw_trigger = trigger if source == "left" else 1 - trigger
                        shaped = np.clip((raw_trigger - 0.02) / 0.96, 0, 1)
                        expected_open = 1 - shaped
                        width = actual[f"{destination}_gripper_width"]
                        normalized = (width - cfg.gripper_min_width) / (cfg.gripper_max_open - cfg.gripper_min_width)
                        self.assertAlmostEqual(normalized, expected_open)
                        self.assertGreaterEqual(width, cfg.gripper_min_width)
                        self.assertLessEqual(width, cfg.gripper_max_open)
            finally:
                teleop.disconnect()

    def test_processing_metadata_allows_other_installations_but_detects_response_drift(self):
        features = {"action": {"names": ["left_delta_ee_pose.x", "left_gripper_width", "right_gripper_width"]}}
        entries = [recording_semantics(features, teleop_config=record_config(path).create_teleop_config()) for path in INSTALLATIONS]
        reference = next(meta for meta in entries if meta["quest_processing"]["profile"] == CROSS_EMBODIMENT_PROFILE)
        for meta in entries:
            validate_recording_semantics(meta, features, meta)
            if meta["quest_processing"]["profile"] != reference["quest_processing"]["profile"]:
                with self.assertRaisesRegex(ValueError, "quest_processing"):
                    validate_merge_semantics(reference, meta)
            else:
                validate_merge_semantics(reference, meta)
        changed = deepcopy(reference)
        changed["quest_processing"]["parameters"]["gripper_trigger_gamma"] = 0.7
        with self.assertRaisesRegex(ValueError, "quest_processing"):
            validate_merge_semantics(reference, changed)
        with self.assertRaisesRegex(ValueError, "quest_processing"):
            validate_recording_semantics(reference, features, changed)
        old = deepcopy(reference)
        del old["quest_processing"]
        with self.assertRaisesRegex(ValueError, "quest_processing"):
            validate_merge_semantics(reference, old)

    def test_nero_low_latency_config_reaches_motion_speed_earlier(self):
        path = next(path for path in INSTALLATIONS if "nero_cofig" in path)
        response_frames = []
        for cfg in (record_config(path).create_teleop_config(), canonical_teleop_config(path)):
            teleop, reader = connect(cfg)
            reached = None
            try:
                teleop.get_action()
                for frame in range(1, 31):
                    delta = np.array([.001, 0, 0, 0, 0, 0])
                    reader.advance(delta, delta)
                    output = controller_frame_vectors(teleop.get_action(), cfg)
                    if reached is None and output["left"][0] >= .0009:
                        reached = frame
            finally:
                teleop.disconnect()
            self.assertIsNotNone(reached)
            response_frames.append(reached)
        self.assertLessEqual(response_frames[0], 3)
        self.assertGreaterEqual(response_frames[1], 12)


if __name__ == "__main__":
    unittest.main()
