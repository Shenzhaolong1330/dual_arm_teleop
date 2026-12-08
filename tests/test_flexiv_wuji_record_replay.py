"""Keep the new embodiment's recorded labels usable by the real replay entry point."""

from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import build_dataset_frame, hw_to_dataset_features, write_info
from robots import create_robot, create_robot_config
from robots.dual_arm_schema import DEX_JOINT_EPISODE_ANCHORS, command_target_action, recording_semantics
from scripts.core import run_replay
from scripts.core.run_record import RecordConfig, _default_scripts_dir, _load_record_cfg_yaml

ROBOT_TYPE = "flexiv_wuji_dual_arm"


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5, 6, 7])
def test_flexiv_wuji_episode_round_trip(tmp_path, monkeypatch, version):
    config = create_robot_config(
        ROBOT_TYPE, debug=True, max_cartesian_delta=0.012, cartesian_servo_alpha=0.62,
        hand_jump_threshold_rad=0.28 if version == 7 else None,
        hand_jump_duration_sec=0.32, hand_publish_fps=180.,
    )
    robot = create_robot(ROBOT_TYPE, config)
    assert len(robot.action_features) == len(robot.observation_features) == 52
    assert list(robot.action_features)[12:32] == [f"left_hand_joint_{n:02d}" for n in range(20)]
    features = {
        **hw_to_dataset_features(robot.action_features, "action"),
        **hw_to_dataset_features(robot.observation_features, "observation"),
    }
    root = tmp_path / "episode"
    repo_id = "local/flexiv-wuji-test"
    dataset = LeRobotDataset.create(
        repo_id, fps=30, features=features, robot_type=ROBOT_TYPE, root=root, use_videos=False,
    )
    dataset.meta.info.update(recording_semantics(features, config))
    control = dataset.meta.info["dex_arm_control"]
    control["version"] = version
    control["ik_previous_weight"] = 0.02  # Early datasets included retired solver fields.
    if version < 7:
        control.pop("cartesian_response")
    if version < 3:
        control["hand_max_joint_speed_rad_s"] = 2.0
    write_info(dataset.meta.info, dataset.root)

    robot.connect()
    initial_arm_joints = robot.rebase_action_origin()
    initial = robot.get_observation()
    assert initial["left_ee_pose.y"] == pytest.approx(0.3)
    assert initial["right_ee_pose.y"] == pytest.approx(-0.3)
    raw = dict.fromkeys(robot.action_features, 0.0)
    raw["left_delta_ee_pose.x"] = 0.5
    raw["right_hand_joint_00"] = 0.1
    with pytest.raises(ValueError, match="Missing"):
        robot.send_action({key: value for key, value in raw.items() if key != "left_hand_joint_00"})
    assert robot.get_observation() == initial
    labels = []
    for _ in range(3):
        obs = robot.get_observation()
        accepted = robot.send_action(raw)
        label = command_target_action(raw, accepted, features)
        labels.append(list(label.values()))
        assert label["left_delta_ee_pose.x"] == pytest.approx(0.012)
        assert label["right_hand_joint_00"] == pytest.approx(raw["right_hand_joint_00"])
        obs_frame = build_dataset_frame(features, obs, prefix="observation")
        act_frame = build_dataset_frame(features, label, prefix="action")
        dataset.add_frame({**obs_frame, **act_frame, "task": "offline replay"})
    from scripts.core.run_record import _save_camera_checked_episode

    _save_camera_checked_episode(robot, dataset, initial_arm_joints=initial_arm_joints)
    dataset.finalize()
    reference = robot.get_observation()
    robot.disconnect()

    original = run_replay.create_robot
    instances = []

    def capture(*args, **kwargs):
        instance = original(*args, **kwargs)
        instances.append(instance)
        return instance

    monkeypatch.setattr(run_replay, "log_say", lambda *_: None)
    monkeypatch.setattr(run_replay, "create_robot", capture)
    replay = run_replay.ReplayConfig({
        "dataset_name": repo_id, "dataset_root": str(root), "robot_type": ROBOT_TYPE,
        "robot": {"hand_max_joint_speed_rad_s": 1.0},
        "debug": True, "reset_on_finish": False,
    })
    run_replay.run_replay(replay, dry_run=True)
    run_replay.run_replay(replay)
    result = instances[-1]
    assert result.config.arm_control_version == 7
    assert result.config.use_cartesian_servo_thread
    if version == 7:
        assert result.config.cartesian_servo_alpha == config.cartesian_servo_alpha
        assert result.config.hand_jump_threshold_rad == 0.28
        assert result.config.hand_jump_duration_sec == 0.32
        assert result.config.hand_publish_fps == 180.
    else:
        assert result.config.hand_jump_threshold_rad is None
    result.connect()
    observed = result.get_observation()
    result.disconnect()
    assert observed["left_ee_pose.x"] == pytest.approx(reference["left_ee_pose.x"])
    assert observed["right_hand_joint_00"] == pytest.approx(reference["right_hand_joint_00"], abs=1e-6)
    persisted = LeRobotDataset(repo_id, root=root)
    assert np.allclose([row["action"] for row in persisted.hf_dataset], labels)
    assert run_replay._read_joint_episode_anchor(persisted.meta.info, 0) == initial_arm_joints


@pytest.mark.parametrize("version", [6, 7])
@pytest.mark.parametrize("outcome", ["success", "skip_finish_reset", "limited", "start_mismatch"])
def test_hardware_replay_homes_around_successful_playback(monkeypatch, outcome, version):
    config = create_robot_config(ROBOT_TYPE, debug=False)
    template = create_robot(ROBOT_TYPE, config)
    features = {
        **hw_to_dataset_features(template.action_features, "action"),
        **hw_to_dataset_features(template.observation_features, "observation"),
    }
    action = dict.fromkeys(template.action_features, 0.0)
    action["right_delta_ee_pose.x"] = 0.003
    anchor = {"left": [0.0] * 7, "right": [0.0] * 7}
    info = {
        **recording_semantics(features, config),
        DEX_JOINT_EPISODE_ANCHORS: {"0": {"initial_q_rad": anchor, "reference_q_rad": anchor}},
    }
    if version == 6:
        info["dex_arm_control"].update(
            version=6, mode="rdk_nrt_joint_impedance", ee_command="accepted_ik_input_delta",
        )
        info["dex_arm_control"].pop("cartesian_response")
    dataset = SimpleNamespace(
        fps=30, features=features, meta=SimpleNamespace(info=info, robot_type=ROBOT_TYPE),
        hf_dataset={"episode_index": [0, 0, 0], **{i: {"action": list(action.values())} for i in range(3)}},
    )
    calls = []

    def send_action(requested):
        calls.append("send")
        sent = dict(requested)
        if outcome == "limited" and calls.count("send") == 2:
            sent["right_delta_ee_pose.x"] = 0.0
        return sent

    def check_start(*args):
        calls.append("check_start")
        if outcome == "start_mismatch":
            raise ValueError("Recorded starting pose differs from Home")

    monkeypatch.setattr(run_replay, "LeRobotDataset", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(run_replay, "_check_dex_replay_start", check_start)
    monkeypatch.setattr(run_replay, "log_say", lambda *args: None)
    monkeypatch.setattr(run_replay, "busy_wait", lambda *args: None)
    def create_native_robot(robot_type, robot_config):
        assert robot_type == ROBOT_TYPE
        assert robot_config.arm_control_version == 7
        assert robot_config.use_cartesian_servo_thread
        return SimpleNamespace(
            name=ROBOT_TYPE, action_features=template.action_features, observation_features=template.observation_features,
            connect=lambda: calls.append("connect"), disconnect=lambda: calls.append("disconnect"),
            go_home=lambda: calls.append("home"), send_action=send_action,
            wait_for_hand_targets=lambda: calls.append("wait_hands"),
        )

    monkeypatch.setattr(run_replay, "create_robot", create_native_robot)
    replay = run_replay.ReplayConfig({
        "dataset_name": "local/guarded-wuji-test", "robot_type": ROBOT_TYPE, "robot": {}, "debug": False,
        "reset_on_finish": outcome != "skip_finish_reset",
    })
    start = ["connect", "home", "check_start"]
    if outcome == "limited":
        with pytest.raises(RuntimeError, match="replay stopped at frame 1"):
            run_replay.run_replay(replay)
        assert calls == [*start, "send", "send", "disconnect"]
    elif outcome == "start_mismatch":
        with pytest.raises(ValueError, match="starting pose differs"):
            run_replay.run_replay(replay)
        assert calls == [*start, "disconnect"]
    else:
        run_replay.run_replay(replay)
        finish = ["home"] if outcome == "success" else []
        assert calls == [*start, "send", "send", "send", "wait_hands", *finish, "disconnect"]


def test_flexiv_wuji_station_does_not_mirror_or_require_cameras():
    path = _default_scripts_dir() / "config" / "record_flexiv_wuji.yaml"
    config = RecordConfig(_load_record_cfg_yaml(path, use_station=False)["record"])
    assert config.robot_type == ROBOT_TYPE
    assert not config.mirror_teleop and not config.use_gripper
    assert not config.cameras_enabled
    assert config.robot_extra_config["hand_command_fps"] == config.fps
    assert config.fps == 30 and config.robot_extra_config["hand_publish_fps"] == 200


def test_live_wuji_recording_configures_three_rgb_streams_for_rerun():
    from lerobot.cameras.realsense.camera_realsense import RealSenseCamera
    from scripts.core.run_record import _rgb_camera_configs

    path = _default_scripts_dir() / "config" / "record_cfg.yaml"
    selected = _load_record_cfg_yaml(path, robot_type=ROBOT_TYPE, use_station=False)["record"]
    config = RecordConfig(selected)
    assert config.cameras_enabled and config.display
    cameras = _rgb_camera_configs(config)
    assert set(cameras) == {"left_wrist_image", "head_image", "right_wrist_image"}
    assert len({camera.serial_number_or_name for camera in cameras.values()}) == 3
    for camera in cameras.values():
        assert camera.serial_number_or_name.isdigit()
        assert (camera.width, camera.height, camera.fps) == (424, 240, 30)
    raw_frame = np.zeros((240, 424, 3), dtype=np.uint8)
    raw_frame[0, 0] = [12, 34, 56]
    for name, camera in cameras.items():
        expected = raw_frame[::-1, ::-1] if name == "right_wrist_image" else raw_frame
        np.testing.assert_array_equal(RealSenseCamera(camera)._postprocess_image(raw_frame), expected)


def test_obsolete_hand_speed_does_not_change_live_commands():
    path = _default_scripts_dir() / "config" / "record_flexiv_wuji.yaml"
    cfg = _load_record_cfg_yaml(path, robot_type=ROBOT_TYPE, use_station=False)["record"]
    cfg.setdefault("teleop", {})["hand_max_joint_speed_rad_s"] = 0.1
    assert "hand_max_joint_speed_rad_s" not in RecordConfig(cfg).robot_extra_config


def test_flexiv_wuji_teleop_and_policy_share_effective_labels(monkeypatch):
    from types import SimpleNamespace

    import torch

    from scripts.core import run_record

    monkeypatch.setattr(run_record, "busy_wait", lambda *_: None)
    captured = []
    for use_policy in (False, True):
        robot = create_robot(ROBOT_TYPE, create_robot_config(ROBOT_TYPE, debug=True))
        robot.connect()
        robot.rebase_action_origin()
        features = {
            **hw_to_dataset_features(robot.action_features, "action"),
            **hw_to_dataset_features(robot.observation_features, "observation"),
        }
        raw = dict.fromkeys(robot.action_features, 0.0)
        raw["right_delta_ee_pose.x"] = 0.04
        raw["left_hand_joint_01"] = 0.3
        events = {"exit_early": False}

        def input_action():
            events["exit_early"] = True
            return raw

        if use_policy:
            def predict(**_):
                input_action()
                return torch.tensor(list(raw.values())).unsqueeze(0)

            monkeypatch.setattr(run_record, "predict_action", predict)
            policy = SimpleNamespace(config=SimpleNamespace(device="cpu", use_amp=False), reset=lambda: None)
            processor = SimpleNamespace(reset=lambda: None)
            kwargs = dict(policy=policy, preprocessor=processor, postprocessor=processor)
        else:
            kwargs = dict(teleop=SimpleNamespace(get_action=input_action))

        output = []
        dataset = SimpleNamespace(fps=30, features=features, add_frame=output.append)
        run_record.record_loop_with_recorded_resets(
            robot=robot, events=events, fps=30, dataset=dataset, single_task="offline",
            teleop_action_processor=lambda frame: frame[0],
            robot_action_processor=lambda frame: frame[0],
            robot_observation_processor=lambda obs: obs,
            **kwargs,
        )
        robot.disconnect()
        assert len(output) == 1
        captured.append(output[0]["action"])

    np.testing.assert_allclose(captured[0], captured[1], atol=1e-6)


def test_manus_source_pairs_physical_sides_and_rejects_stale_frames():
    import time
    from types import SimpleNamespace

    from teleoperators.manus_input import ManusRetargeter, manus_to_mediapipe

    points = [[0.0, 0.0, 0.0]]
    points += [[0.04 + j * 0.015, (finger - 2) * 0.02, 0.004]
               for finger in range(5) for j in range(4)]
    order = tuple(range(21))
    raw = dict(zip(order, points, strict=True))
    prepared = manus_to_mediapipe(raw, order)
    np.testing.assert_allclose(prepared, np.array(points), atol=1e-7)
    del raw[order[-1]]
    with pytest.raises(ValueError, match="missing required node"):
        manus_to_mediapipe(raw, order)

    teleop = ManusRetargeter(left_glove_id="0x10", right_glove_id="0x20")
    teleop._initialized = True
    teleop._glove_sides = {0x20: "right", 0x10: "left"}
    now = time.monotonic()
    teleop._frames = {0x20: (now, prepared), 0x10: (now, prepared)}
    teleop._sessions = {
        "left": SimpleNamespace(step=lambda _: np.full(20, 0.1)),
        "right": SimpleNamespace(step=lambda _: np.full(20, -0.2)),
    }
    targets = teleop.get_action()
    assert len(targets) == 40
    assert targets["left_hand_joint_00"] == pytest.approx(0.1)
    assert targets["right_hand_joint_19"] == pytest.approx(-0.2)
    teleop._frames[0x10] = (now - 1.0, prepared)
    with pytest.raises(TimeoutError, match="left hand frame"):
        teleop.get_action()


@pytest.mark.parametrize("reject_right", [False, True])
def test_manus_loads_calibration_before_initializing_landmarks(tmp_path, monkeypatch, reject_right):
    import sys
    from enum import IntEnum
    from unittest.mock import Mock

    from cffi import FFI
    from teleoperators import manus_input

    class CalibrationResult(IntEnum):
        Success = 1
        WrongSideError = 3

    left, right = tmp_path / "left.mcal", tmp_path / "right.mcal"
    left.write_bytes(b"left\x00calibration")
    right.write_bytes(b"right\x00calibration")
    teleop = manus_input.ManusRetargeter(
        left_glove_id="0x10", right_glove_id="0x20",
        left_calibration_path=left, right_calibration_path=right,
    )
    teleop._glove_sides = {0x20: "right", 0x10: "left"}
    ffi = FFI()
    ffi.cdef("""
        typedef struct { int view, up, handedness; float unitScale; } CoordinateSystemVUH;
        typedef struct { int unused; } ManusHost;
        typedef int SetGloveCalibrationReturnCode;
    """)
    expected = [(0x10, left.read_bytes()), (0x20, right.read_bytes())]
    applied = []

    def set_calibration(glove_id, payload, size, result):
        applied.append((glove_id, bytes(ffi.buffer(payload, size))))
        result[0] = CalibrationResult.WrongSideError if reject_right and glove_id == 0x20 else CalibrationResult.Success
        return 0

    def count_hosts(count):
        count[0] = 1
        return 0

    lib = Mock(return_value=0)
    lib.configure_mock(**{
        f"{name}.return_value": 0 for name in (
            "CoreSdk_InitializeIntegrated", "CoreSdk_InitializeCoordinateSystemWithVUH", "CoreSdk_LookForHosts",
            "CoreSdk_GetAvailableHostsFound", "CoreSdk_ConnectToHost", "CoreSdk_SetRawSkeletonHandMotion",
            "CoreSdk_ShutDown",
        )
    })
    lib.CoreSdk_GetNumberOfAvailableHostsFound.side_effect = count_hosts
    lib.CoreSdk_SetGloveCalibration.side_effect = set_calibration
    sdk = SimpleNamespace(register_landscape_callback=lambda _: 0, register_raw_skeleton_callback=lambda _: 0)
    monkeypatch.setitem(sys.modules, "manus_sdk", SimpleNamespace(
        lib=lib, ffi=ffi, ManusSDK=lambda: sdk, SDKReturnCode=SimpleNamespace(Success=0),
        AxisPolarity=SimpleNamespace(PositiveZ=0), AxisView=SimpleNamespace(XFromViewer=0),
        HandMotion=SimpleNamespace(None_=0), Side=SimpleNamespace(Left=0, Right=1),
        ChainType=None, FingerJointType=None, SetGloveCalibrationReturnCode=CalibrationResult,
    ))
    monkeypatch.setitem(sys.modules, "wuji_sdk", SimpleNamespace(
        RetargetSession=SimpleNamespace(for_hand=Mock()), HandModel=SimpleNamespace(WujiHand2=0),
        Handedness=SimpleNamespace(Left=0, Right=1),
    ))
    monkeypatch.setattr(manus_input, "_landmark_roles", lambda *_: ())

    def prepare_landmarks(_):
        assert applied == expected

    prepare = Mock(side_effect=prepare_landmarks)
    monkeypatch.setattr(teleop, "_prepare_landmark_orders", prepare)
    monkeypatch.setattr(teleop, "read_targets", Mock(side_effect=[TimeoutError("awaiting skeleton"), {}]))

    if reject_right:
        with pytest.raises(RuntimeError, match="right glove .*WrongSideError"):
            teleop.connect()
        prepare.assert_not_called()
        lib.CoreSdk_ShutDown.assert_called_once()
    else:
        teleop.connect()
        assert prepare.call_count == 2
        teleop.disconnect()
    assert applied == expected


def test_manus_forwards_retargeted_joint_angles(monkeypatch):
    from types import SimpleNamespace

    from teleoperators import manus_input

    monkeypatch.setattr(manus_input, "time", SimpleNamespace(monotonic=lambda: 1.0))
    teleop = manus_input.ManusRetargeter()
    teleop._initialized = True
    teleop._glove_sides = {0x10: "left", 0x20: "right"}
    points = np.zeros((21, 3))
    teleop._frames = {0x10: (1.0, points), 0x20: (1.0, points)}
    teleop._sessions = {
        "left": SimpleNamespace(step=lambda _: np.full(20, np.deg2rad(-110))),
        "right": SimpleNamespace(step=lambda _: np.full(20, np.deg2rad(130))),
    }

    targets = teleop.get_action()
    assert teleop.get_action() == targets
    left = [targets[f"left_hand_joint_{i:02d}"] for i in range(20)]
    right = [targets[f"right_hand_joint_{i:02d}"] for i in range(20)]
    np.testing.assert_allclose(left, np.deg2rad(-110))
    np.testing.assert_allclose(right, np.deg2rad(130))


def test_manus_filter_advances_on_glove_frames_and_survives_pedal_reengagement(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from teleoperators import manus_input
    from teleoperators.oculus_teleoperator import OculusTeleopConfig
    from teleoperators.quest_manus import QuestManusTeleop

    class RetargetSession:
        def __init__(self):
            self.previous = None
            self.samples = 0

        def step(self, points):
            self.samples += 1
            value = points[0, 0]
            self.previous = value if self.previous is None else (self.previous + value) / 2
            return np.full(20, self.previous)

        def reset(self):
            self.previous = None

    now = 1.03
    monkeypatch.setattr(manus_input, "time", SimpleNamespace(monotonic=lambda: now))
    combined = QuestManusTeleop(OculusTeleopConfig(calibration_dir=tmp_path), {})
    combined.oculus_robot = Mock()
    teleop = combined._manus
    teleop._initialized = True
    teleop._glove_sides = {0x10: "left", 0x20: "right"}
    sessions = {side: RetargetSession() for side in ("left", "right")}
    teleop._sessions = sessions

    def observe(t, value, source_stamp=0):
        frame = t, np.full((21, 3), value)
        teleop._accept_skeleton_frames({0x10: frame, 0x20: frame}, source_stamp=source_stamp)

    observe(1.00, 0.0)
    for stamp, when in enumerate((1.01, 1.02, 1.03), 1):
        observe(when, 0.4, source_stamp=stamp)
    observe(1.02, 0.0)  # Out-of-order callbacks cannot rewind the filter.
    observe(1.03, 0.0)  # A duplicate sample cannot advance it again.
    observe(1.04, 0.0, source_stamp=3)  # The same SDK sample may arrive again.
    targets = teleop.get_action()
    assert targets["left_hand_joint_00"] == pytest.approx(0.35)
    assert teleop.get_action() == targets
    assert [session.samples for session in sessions.values()] == [4, 4]

    combined.reset_motion_reference()
    combined.oculus_robot.reset_motion_reference.assert_called_once_with()
    assert teleop.get_action() == targets
    assert [session.samples for session in sessions.values()] == [4, 4]

    teleop.reset_motion_reference()
    assert teleop.get_action()["left_hand_joint_00"] == pytest.approx(0.4)
    assert [session.samples for session in sessions.values()] == [5, 5]


@pytest.mark.parametrize("id_shift", [0, 100])
def test_manus_sdk_roles_match_mediapipe_finger_order(id_shift):
    from types import SimpleNamespace

    from teleoperators.manus_input import _landmark_order, _landmark_roles, manus_to_mediapipe

    chain = SimpleNamespace(Hand=13, FingerThumb=5, FingerIndex=6, FingerMiddle=7, FingerRing=8, FingerPinky=9)
    joint = SimpleNamespace(Invalid=0, Metacarpal=1, Proximal=2, Intermediate=3, Distal=4, Tip=5)
    roles = _landmark_roles(chain, joint)
    node_info = [SimpleNamespace(nodeId=id_shift, chainType=13, fingerJointType=0, side=1)]
    node_index = 1
    for finger in range(5, 10):
        for joint_type in ((1, 2, 4, 5) if finger == 5 else (1, 2, 3, 4, 5)):
            node_info.append(SimpleNamespace(
                nodeId=id_shift + node_index, chainType=finger, fingerJointType=joint_type, side=1,
            ))
            node_index += 1

    order = _landmark_order(reversed(node_info), roles, side=1)
    expected_order = (0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24)
    assert order == tuple(i + id_shift for i in expected_order)
    with pytest.raises(ValueError, match="missing landmark role"):
        _landmark_order(node_info[:-1], roles, side=1)

    wrist = np.array([0.11, -0.06, 0.03])
    points = np.vstack((
        wrist, [wrist + [0.042 + 0.016 * link, 0.02 * finger, 0.005]
                for finger in range(-2, 3) for link in range(4)],
    ))
    nodes = dict(zip(order, points, strict=True))
    np.testing.assert_allclose(manus_to_mediapipe(nodes, order), points - wrist, atol=1e-7)


def test_record_saves_per_episode_arm_anchor_for_live_replay():
    from scripts.core.run_record import _save_camera_checked_episode

    joints = {side: (np.arange(7) * 0.1).tolist() for side in ("left", "right")}
    info = {}
    robot = SimpleNamespace(check_camera_health=lambda: None)
    calls = []
    dataset = SimpleNamespace(
        meta=SimpleNamespace(total_episodes=3, info=info),
        save_episode=lambda: calls.append(info[DEX_JOINT_EPISODE_ANCHORS]["3"]),
    )
    _save_camera_checked_episode(robot, dataset, initial_arm_joints=joints)
    assert calls == [{"initial_q_rad": joints}]
    initial = run_replay._read_joint_episode_anchor(info, 3)
    assert initial == joints
    with pytest.raises(ValueError, match="No saved joint anchor"):
        run_replay._read_joint_episode_anchor(info, 4)

    wrong = SimpleNamespace(get_arm_joint_positions=lambda: {"left": [1] * 7, "right": [1] * 7})
    with pytest.raises(ValueError, match="joint configuration differs"):
        run_replay._check_dex_replay_start(wrong, None, 0, initial)


def test_live_replay_reads_joint_anchor_in_cartesian_mode(monkeypatch):
    config = create_robot_config(ROBOT_TYPE, debug=False)
    robot = create_robot(ROBOT_TYPE, config)
    robot.is_connected = True
    names = list(robot.observation_features)
    dataset = SimpleNamespace(
        features={"observation.state": {"names": names}},
        hf_dataset=[{"observation.state": np.zeros(len(names))}],
    )
    robot._flexivrdk = SimpleNamespace(Mode=SimpleNamespace(
        NRT_CARTESIAN_MOTION_FORCE="cartesian", NRT_JOINT_IMPEDANCE="joint",
    ))
    anchor = {"left": [0.1] * 7, "right": [-0.1] * 7}
    feedback = dict(anchor)
    modes = dict.fromkeys(anchor, "cartesian")
    for side in anchor:
        setattr(robot, f"_{side}_robot", SimpleNamespace(
            connected=lambda: True, operational=lambda: True,
            mode=lambda side=side: modes[side], states=lambda side=side: SimpleNamespace(q=feedback[side]),
        ))
    rebases = []
    monkeypatch.setattr(robot, "rebase_action_origin", lambda: rebases.append(True))
    monkeypatch.setattr(robot, "get_observation", lambda: dict.fromkeys(names, 0.0))

    run_replay._check_dex_replay_start(robot, dataset, 0, anchor)

    feedback["left"] = [0.13] * 7
    with pytest.raises(ValueError, match="left replay start joint configuration differs"):
        run_replay._check_dex_replay_start(robot, dataset, 0, anchor)
    modes["left"] = "idle"
    with pytest.raises(RuntimeError, match="left Flexiv arm is not ready"):
        run_replay._check_dex_replay_start(robot, dataset, 0, anchor)
    assert rebases == [True]


def test_flexiv_wuji_recording_reset_homes_arms_and_hands():
    q_home = [0.01] * 7
    config = create_robot_config(
        ROBOT_TYPE, debug=True, left_home_joints=q_home, right_home_joints=q_home,
    )
    robot = create_robot(ROBOT_TYPE, config)
    robot.connect()
    try:
        home = robot.get_observation()
        action = dict.fromkeys(robot.action_features, 0.0)
        action.update({
            "left_delta_ee_pose.x": 0.003,
            "right_delta_ee_pose.y": 0.004,
            "left_hand_joint_01": 0.01,
            "right_hand_joint_02": 0.01,
        })
        robot.send_action(action)
        displaced = robot.get_observation()
        for key in ("left_ee_pose.x", "right_ee_pose.y", "left_hand_joint_01", "right_hand_joint_02"):
            assert displaced[key] != home[key]
        robot.reset()
        assert robot.get_observation() == home
        assert robot.get_arm_joint_positions() == {"left": q_home, "right": q_home}
        robot.send_action(action)
        assert robot.get_observation() == displaced
    finally:
        robot.disconnect()
