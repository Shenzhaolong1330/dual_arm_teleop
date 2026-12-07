import gzip
import json
import os
import struct
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import rerun as rr

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from robots import create_robot, create_robot_config
from scripts.core import run_record as recording
from scripts.core.foot_pedal import FootPedal
from scripts.core.rerun_cameras import init_camera_blueprint


def test_three_live_camera_views_before_and_during_pedal_capture(tmp_path, monkeypatch):
    camera_names = ("left_wrist_image", "head_image", "right_wrist_image")
    cycle = 0

    def observe():
        nonlocal cycle
        cycle += 1
        rr.set_time("capture", sequence=cycle)
        return {key: np.full((6, 8, 3), cycle + i, np.uint8) for i, key in enumerate(camera_names)}

    robot = SimpleNamespace(cameras=dict.fromkeys(camera_names), get_observation=observe,
                            send_action=Mock(return_value={}))
    pedal = SimpleNamespace(enabled=False, generation=0)
    pedal_states = iter([False, True, True])

    def poll():
        pedal.enabled = next(pedal_states)

    pedal.poll = poll
    teleop = SimpleNamespace(get_action=Mock(return_value={}), reset_motion_reference=Mock())
    dataset = SimpleNamespace(features={}, fps=30, add_frame=Mock())
    monkeypatch.setattr(recording, "build_dataset_frame", lambda *args, **kwargs: {})
    monkeypatch.setattr(recording, "busy_wait", lambda _: None)
    path = tmp_path / "preview.rrd"
    with rr.RecordingStream("camera-preview-test") as stream:
        stream.save(path)
        init_camera_blueprint(camera_names, show_signals=True)
        recording.record_loop_with_recorded_resets(
            robot, {"exit_early": False}, 30, lambda pair: pair[0], lambda pair: pair[0], dict,
            teleop=teleop, dataset=dataset, foot_pedal=pedal, control_time_s=1 / 30, display_data=True,
        )
        stream.flush()
        stream.disconnect()
    saved = rr.dataframe.load_recording(path)
    for i, key in enumerate(camera_names):
        table = saved.view(index="capture", contents=f"/observation.{key}").select().read_all()
        assert table["capture"].to_pylist() == [1, 2]
        buffer = next(column for column in table.column_names if column.endswith(":Image:buffer"))
        assert [row[0][0] for row in table[buffer].to_pylist()] == [1 + i, 2 + i]
    robot.send_action.assert_called_once()
    teleop.get_action.assert_called_once()
    dataset.add_frame.assert_called_once()


def test_fault_trace_keeps_glove_sent_and_measured_positions_after_interruption(tmp_path, monkeypatch):
    keys = [f"{side}_hand_joint_{i:02d}" for side in ("left", "right") for i in range(20)]

    def frame(value):
        return dict.fromkeys(keys, value)

    robot = SimpleNamespace(get_observation=Mock(side_effect=[frame(0.1), frame(0.3), RuntimeError("encoder")]),
                            send_action=Mock(side_effect=[frame(0.2), frame(0.4)]))
    teleop = SimpleNamespace(get_action=Mock(side_effect=[frame(1.0), frame(1.2)]))
    dataset = SimpleNamespace(features={"action": {"names": keys}}, fps=30, add_frame=Mock())
    monkeypatch.setattr(recording, "build_dataset_frame", lambda *args, **kwargs: {})
    monkeypatch.setattr(recording, "busy_wait", lambda _: None)
    rows = deque(maxlen=1)
    with pytest.raises(RuntimeError, match="encoder") as error:
        recording.record_loop_with_recorded_resets(
            robot, {"exit_early": False}, 30, lambda pair: pair[0], lambda pair: pair[0], dict,
            dataset=dataset, teleop=teleop, hand_trace=rows,
        )
    path = recording._save_wuji_failure_trace(rows, str(error.value), tmp_path)
    with gzip.open(path, "rt") as stream:
        header, row = map(json.loads, stream)
    assert header["error"] == "encoder"
    assert row[0] <= row[1] <= row[2] <= header["export_monotonic_s"]
    assert row[3:] == [[value] * 40 for value in (0.3, 1.2, 0.4)]


def test_pedal_gates_frames_and_routes_episode_edges_to_home(tmp_path, monkeypatch):
    cfg_path = recording._default_scripts_dir() / "config" / "record_flexiv_wuji.yaml"
    cfg = recording.RecordConfig(recording._load_record_cfg_yaml(cfg_path, use_station=False)["record"])
    cfg.foot_pedal_device = Path("/dev/input/test-foot-pedal")
    cfg.dataset_root = tmp_path / "capture"
    cfg.dataset_name = "pedal/capture"
    cfg.display = False
    robot = create_robot(
        cfg.robot_type, create_robot_config(cfg.robot_type, debug=True, **cfg.robot_extra_config)
    )
    send = Mock(wraps=robot.send_action)
    monkeypatch.setattr(robot, "send_action", send)
    reset = robot.reset
    persisted_at_reset = []

    def observe_reset():
        info = json.loads((cfg.dataset_root / "meta/info.json").read_text())
        persisted_at_reset.append(info["total_episodes"])
        reset()

    monkeypatch.setattr(robot, "reset", observe_reset)

    # Pause, record one, release, reject a stale frame after a release/repress,
    # discard, then capture the retry and save while the middle pedal is up.
    pedal_polls = iter([
        (False, 0, None),
        (True, 1, None), (True, 1, None),
        (False, 1, None),
        (True, 2, None), (True, 3, None),
        (True, 3, None), (False, 3, "discard"),
        (False, 3, None),
        (True, 4, None), (True, 4, None),
        (False, 4, None), (False, 4, "save"),
    ])
    pedal = Mock()

    def poll():
        pedal.enabled, pedal.generation, event = next(pedal_polls)
        return event

    pedal.poll.side_effect = poll
    monkeypatch.setattr(recording, "FootPedal", lambda _: nullcontext(pedal))
    teleop = Mock()
    teleop.get_motion_reference_ids.side_effect = lambda: {
        "left": pedal.generation, "right": pedal.generation,
    }
    send_tracked = Mock(wraps=robot.send_teleop_action)
    monkeypatch.setattr(robot, "send_teleop_action", send_tracked)
    frame = dict.fromkeys(robot.action_features, 0.0)
    marker = "left_hand_joint_01"
    arm = "left_delta_ee_pose.x"
    frame[arm] = 0.001
    teleop.get_action.side_effect = [
        {**frame, marker: 0.01},
        {**frame, marker: 0.02},
        {**frame, marker: 0.03},
        {**frame, marker: 0.04},
    ]
    monkeypatch.setattr(recording, "create_robot", lambda *_: robot)
    monkeypatch.setattr(recording, "QuestManusTeleop", lambda *_: teleop)
    monkeypatch.setattr(recording, "busy_wait", lambda *_: None)
    monkeypatch.setattr(recording, "update_dataset_info", lambda *_: None)
    monkeypatch.setattr(recording, "init_keyboard_listener", Mock(side_effect=AssertionError("global keyboard")))
    monkeypatch.setattr(recording, "_wait_for_next_episode_with_teleop", Mock(side_effect=AssertionError("ungated wait")))
    monkeypatch.setattr(recording, "make_default_processors", lambda: (lambda pair: pair[0], lambda pair: pair[0], dict))

    recording.run_record(cfg)

    np.testing.assert_allclose(
        [entry.args[0][marker] for entry in send.call_args_list], [0.01, 0.04], atol=1e-6,
    )
    assert [entry.args[0][arm] for entry in send.call_args_list] == [0.001, 0.001]
    assert [entry.args[1] for entry in send_tracked.call_args_list] == [
        {"left": 1, "right": 1}, {"left": 4, "right": 4},
    ]
    assert not cfg.create_teleop_config().require_grip
    assert teleop.reset_motion_reference.call_count == 4
    assert pedal.require_release.call_count == 2
    assert persisted_at_reset == [0, 1]
    data = LeRobotDataset(cfg.dataset_name, root=cfg.dataset_root)
    assert data.num_episodes == len(data) == 1
    index = data.features["action"]["names"].index(marker)
    np.testing.assert_allclose(float(data[0]["action"][index]), 0.04, atol=1e-6)


def test_pedal_resynchronizes_only_at_home_boundary(monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    reader, writer = os.pipe2(os.O_NONBLOCK)
    pedal = FootPedal()
    pedal._fd = reader
    frame = struct.Struct("@llHHi")

    def emit(event_type, code, value):
        os.write(writer, frame.pack(0, 0, event_type, code, value))

    def held_space(fd, request, bitmap):
        assert fd == reader
        bitmap[57 // 8] |= 1 << (57 % 8)

    monkeypatch.setattr(fcntl, "ioctl", held_space)
    try:
        emit(0, 3, 0)  # The queue overran while Home had control.
        emit(1, 106, 1)
        pedal.require_release()
        assert pedal.poll() is None and not pedal.enabled
        emit(1, 57, 0)
        emit(1, 57, 1)
        assert pedal.poll() is None and pedal.enabled and pedal.generation == 1
        emit(0, 3, 0)  # A lost release during active teleop must fail closed.
        with pytest.raises(RuntimeError, match="SYN_DROPPED"):
            pedal.poll()
        assert not pedal.enabled
    finally:
        pedal.close()
        os.close(writer)


def test_pedal_forwards_current_glove_target_even_when_capture_slows(monkeypatch):
    now = 0.0
    frame_times = iter([0.35, 0.10, 0.10])
    joint = "left_hand_joint_00"

    def observe():
        nonlocal now
        now += next(frame_times)
        return {joint: 0.0}

    robot = SimpleNamespace(get_observation=observe, send_action=Mock())
    targets = [1.0, 0.4, -0.2]
    teleop = SimpleNamespace(
        get_action=Mock(side_effect=[{joint: target} for target in targets]),
        reset_motion_reference=Mock(),
    )
    pedal = SimpleNamespace(enabled=True, generation=1, poll=lambda: None)
    monkeypatch.setattr(recording, "time", SimpleNamespace(perf_counter=lambda: now))
    monkeypatch.setattr(recording, "busy_wait", lambda _: None)
    recording.record_loop_with_recorded_resets(
        robot, {"exit_early": False}, 30, lambda pair: pair[0], lambda pair: pair[0], dict,
        teleop=teleop, foot_pedal=pedal, control_time_s=3 / 30,
    )
    assert [call.args[0][joint] for call in robot.send_action.call_args_list] == targets


def test_pedal_release_cancels_long_hand_transition_before_new_reference(monkeypatch):
    joint = "left_hand_joint_00"
    pedal = SimpleNamespace(enabled=True, generation=1)
    pedal_polls = iter([(True, 1), (True, 1), (True, 1), (False, 1), (True, 2), (True, 2)])
    motion = []

    def poll():
        pedal.enabled, pedal.generation = next(pedal_polls)

    pedal.poll = poll
    robot = SimpleNamespace(get_observation=lambda: {joint: 0.0},
                            pause_hand_motion=lambda: motion.append("pause"),
                            send_action=lambda action: motion.append(action[joint]))
    teleop = SimpleNamespace(get_action=Mock(side_effect=[{joint: 1.0}, {joint: -1.0}, {joint: 0.5}]),
                             reset_motion_reference=lambda: motion.append("reference"))
    monkeypatch.setattr(recording, "busy_wait", lambda _: None)
    recording.record_loop_with_recorded_resets(
        robot, {"exit_early": False}, 30, lambda pair: pair[0], lambda pair: pair[0], dict,
        teleop=teleop, foot_pedal=pedal, control_time_s=2 / 30,
    )
    assert motion == ["pause", "reference", 1.0, "pause", "pause", "reference", 0.5]
