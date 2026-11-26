"""Keep the new embodiment's recorded labels usable by the real replay entry point."""

import numpy as np
import pytest

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import build_dataset_frame, hw_to_dataset_features, write_info
from robots import create_robot, create_robot_config
from robots.dual_arm_schema import command_target_action, recording_semantics
from scripts.core import run_replay
from scripts.core.run_record import RecordConfig, _default_scripts_dir, _load_record_cfg_yaml

ROBOT_TYPE = "flexiv_wuji_dual_arm"


def test_flexiv_wuji_episode_round_trip(tmp_path, monkeypatch):
    config = create_robot_config(ROBOT_TYPE, debug=True)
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
    write_info(dataset.meta.info, dataset.root)

    robot.connect()
    robot.rebase_action_origin()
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
        assert label["left_delta_ee_pose.x"] == pytest.approx(config.max_cartesian_delta)
        assert 0 < label["right_hand_joint_00"] <= raw["right_hand_joint_00"] + 1e-7
        obs_frame = build_dataset_frame(features, obs, prefix="observation")
        act_frame = build_dataset_frame(features, label, prefix="action")
        dataset.add_frame({**obs_frame, **act_frame, "task": "offline replay"})
    dataset.save_episode()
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
        "robot": {}, "debug": True, "reset_on_finish": False,
    })
    run_replay.run_replay(replay, dry_run=True)
    run_replay.run_replay(replay)
    result = instances[-1]
    result.connect()
    observed = result.get_observation()
    result.disconnect()
    assert observed["left_ee_pose.x"] == pytest.approx(reference["left_ee_pose.x"])
    assert observed["right_hand_joint_00"] == pytest.approx(reference["right_hand_joint_00"], abs=1e-6)
    persisted = LeRobotDataset(repo_id, root=root)
    assert np.allclose([row["action"] for row in persisted.hf_dataset], labels)


def test_flexiv_wuji_station_does_not_mirror_or_require_cameras():
    path = _default_scripts_dir() / "config" / "record_flexiv_wuji.yaml"
    config = RecordConfig(_load_record_cfg_yaml(path, use_station=False)["record"])
    assert config.robot_type == ROBOT_TYPE
    assert not config.mirror_teleop and not config.use_gripper
    assert not config.cameras_enabled
    assert config.robot_extra_config["hand_command_fps"] == config.fps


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

    from teleoperators.manus_input import MEDIAPIPE_TO_MANUS, ManusRetargeter, manus_to_mediapipe

    points = [[0.0, 0.0, 0.0]]
    points += [[0.04 + j * 0.015, (finger - 2) * 0.02, 0.004]
               for finger in range(5) for j in range(4)]
    raw = dict(zip(MEDIAPIPE_TO_MANUS, points, strict=True))
    prepared = manus_to_mediapipe(raw)
    np.testing.assert_allclose(prepared, np.array(points) * [1, -1, 1], atol=1e-7)
    del raw[MEDIAPIPE_TO_MANUS[-1]]
    with pytest.raises(ValueError, match="missing required node"):
        manus_to_mediapipe(raw)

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
