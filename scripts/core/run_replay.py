import argparse
import copy
import time

import numpy as np
from scipy.spatial.transform import Rotation
import yaml
import logging
logging.basicConfig(level=logging.WARNING, format="%(message)s")
from pathlib import Path
from typing import Dict, Any
from robots import SUPPORTED_ROBOTS, create_robot_config, create_robot
from robots.dual_flexiv_wuji.config_flexiv_wuji import apply_recorded_wuji_control
from robots.dual_arm_schema import (
    AXES, DEX_IK_EPISODE_ANCHORS, cartesian_action_keys, recording_semantics, validate_recording_semantics,
)
from scripts.core.robot_selection import (
    ROBOT_DETAIL_CONFIG_FILES, add_selection_arguments, load_session_config, merge_config,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.robot_utils import busy_wait
from lerobot.utils.utils import log_say


def _default_scripts_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_record_cfg_path() -> Path:
    return _default_scripts_dir() / "config" / "record_cfg.yaml"


ROBOT_CONFIG_DIR = Path("config") / "robots"


def _load_das_config(robot_type: str) -> Dict[str, Any]:
    config_name = ROBOT_DETAIL_CONFIG_FILES.get(robot_type)
    if config_name is None:
        raise ValueError(
            "No robot config mapping is defined for robot_type="
            f"{robot_type!r}. Add replay.robot or extend ROBOT_DETAIL_CONFIG_FILES."
        )
    das_config_path = _default_scripts_dir() / ROBOT_CONFIG_DIR / config_name
    with open(das_config_path, "r") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f"Robot config must be a mapping: {das_config_path}")
    detail_cfg = loaded.get("record", loaded)
    if not isinstance(detail_cfg, dict):
        raise ValueError(f"Robot config `record` section must be a mapping: {das_config_path}")
    return detail_cfg


def _hydrate_replay_robot_details(cfg: Dict[str, Any]) -> Dict[str, Any]:
    hydrated = copy.deepcopy(cfg)
    robot_type = hydrated.get("robot_type", "dobot_dual_arm")
    if "robot" in hydrated and hydrated.get("control_mode") is not None:
        return hydrated

    detail_cfg = _load_das_config(robot_type)
    hydrated["robot"] = merge_config(detail_cfg["robot"], hydrated.get("robot", {}))
    teleop_cfg = detail_cfg.get("teleop", {})
    hydrated.setdefault("control_mode", teleop_cfg.get("control_mode", "oculus"))
    return hydrated


def _load_record_cfg_yaml(cfg_path: Path, **selection) -> Dict[str, Any]:
    cfg = load_session_config(cfg_path, **selection)
    if not isinstance(cfg, dict) or "replay" not in cfg:
        raise ValueError(f"Replay config must contain a top-level `replay` mapping: {cfg_path}")
    return cfg


class ReplayConfig:
    def __init__(self, cfg: Dict[str, Any]):
        robot = cfg["robot"]

        # global config
        self.dataset_name: str = cfg["dataset_name"]
        self.episode_idx: int = int(cfg.get("episode_idx", 0))
        self.dataset_root = Path(cfg["dataset_root"]).expanduser() if cfg.get("dataset_root") else None

        # robot config
        # Support both `robot_ip` and legacy `ip` in YAML replay config.
        self.robot_ip: str = robot.get("robot_ip", robot.get("ip", "localhost"))
        self.robot_port: int = robot.get("robot_port", 4242)
        self.control_mode: str = cfg.get("control_mode", "oculus")
        self.robot_config: Dict[str, Any] = dict(robot)
        self.robot_config["robot_ip"] = self.robot_ip
        self.robot_config["robot_port"] = self.robot_port
        self.robot_config["control_mode"] = self.control_mode
        self.robot_config["debug"] = (
            bool(cfg.get("debug", False)) if cfg.get("robot_type") == "flexiv_wuji_dual_arm" else False
        )
        # Finish behavior: mirror run_record defaults.
        self.reset_on_finish: bool = cfg.get("reset_on_finish", True)
        self.disconnect_on_finish: bool = cfg.get("disconnect_on_finish", False)
        
        # Robot type selection (default to dobot_dual_arm for backward compatibility)
        self.robot_type: str = cfg.get("robot_type", "dobot_dual_arm")
        if self.robot_type not in SUPPORTED_ROBOTS:
            raise ValueError(
                f"Unsupported robot type: {self.robot_type}. "
                f"Supported types: {SUPPORTED_ROBOTS}"
            )

def _check_dex_replay_start(robot, dataset, frame_idx, joint_anchor=None):
    # A relative EE trajectory cannot be replayed from an arbitrary measured pose.
    if joint_anchor is not None:
        live_q = robot.get_arm_joint_positions()
        for side in ("left", "right"):
            error = np.max(np.abs(np.asarray(live_q[side]) - joint_anchor[side]))
            if not np.isfinite(error) or error > 0.025:
                raise ValueError(
                    f"{side} replay start joint configuration differs by {error:.4f} rad. "
                    "Match the recorded arm configuration before replay."
                )
    robot.rebase_action_origin()
    obs = robot.get_observation()
    names = list(dataset.features["observation.state"]["names"])
    initial = np.asarray(dataset.hf_dataset[frame_idx]["observation.state"], dtype=float)
    if initial.shape != (len(names),) or not np.isfinite(initial).all():
        raise ValueError("Replay episode initial state is invalid")
    expected = dict(zip(names, initial, strict=True))
    for side in ("left", "right"):
        keys = [f"{side}_ee_pose.{axis}" for axis in AXES]
        live = np.array([obs[key] for key in keys], dtype=float)
        target = np.array([expected[key] for key in keys])
        delta_xyz = np.linalg.norm(live[:3] - target[:3])
        delta_rot = (Rotation.from_rotvec(live[3:]) * Rotation.from_rotvec(target[3:]).inv()).magnitude()
        hand_error = max(abs(float(obs[key]) - expected[key]) for key in names if key.startswith(f"{side}_hand_"))
        if delta_xyz > 0.008 or delta_rot > 0.04 or hand_error > 0.12:
            raise ValueError(
                f"{side} replay start differs from the recorded anchor: "
                f"{delta_xyz:.4f} m, {delta_rot:.4f} rad, hand {hand_error:.4f} rad. "
                "Align the station to the first recorded observation before replay."
            )


def _read_ik_episode_anchor(info, episode_idx):
    anchors = info.get(DEX_IK_EPISODE_ANCHORS, {})
    anchor = anchors.get(str(episode_idx)) if isinstance(anchors, dict) else None
    if not isinstance(anchor, dict):
        raise ValueError(f"No saved IK reference or joint anchor for episode {episode_idx}")
    result = []
    for field in ("initial_q_rad", "reference_q_rad"):
        group = anchor.get(field)
        if not isinstance(group, dict) or set(group) != {"left", "right"}:
            raise ValueError(f"Invalid replay IK anchor field {field}")
        vectors = {side: np.asarray(group[side], dtype=float) for side in ("left", "right")}
        if any(q.shape != (7,) or not np.isfinite(q).all() for q in vectors.values()):
            raise ValueError(f"Replay IK anchor {field} must contain 7 finite radians per arm")
        result.append({side: q.tolist() for side, q in vectors.items()})
    return tuple(result)


def run_replay(replay_cfg: ReplayConfig, *, dry_run=False):
    episode_idx = replay_cfg.episode_idx
    dataset = LeRobotDataset(replay_cfg.dataset_name, root=getattr(replay_cfg, "dataset_root", None))
    selected_frame_indices = [
        i for i, ep in enumerate(dataset.hf_dataset["episode_index"]) if int(ep) == episode_idx
    ]
    if not selected_frame_indices:
        raise ValueError(f"Episode {episode_idx} not found in {replay_cfg.dataset_name}")

    dex_hand = replay_cfg.robot_type == "flexiv_wuji_dual_arm"
    kwargs = dict(replay_cfg.robot_config)
    joint_anchor = None
    if dex_hand:
        kwargs["hand_command_fps"] = dataset.fps
        apply_recorded_wuji_control(kwargs, dataset.meta.info)
        if not kwargs.get("debug", False):
            joint_anchor, reference = _read_ik_episode_anchor(dataset.meta.info, episode_idx)
            kwargs.update({f"{side}_ik_reference_joints": q for side, q in reference.items()})
    robot_config = create_robot_config(replay_cfg.robot_type, **kwargs)
    robot = create_robot(replay_cfg.robot_type, robot_config)
    action_names = list(dataset.features["action"]["names"])
    if dex_hand:
        if dataset.meta.robot_type != robot.name or action_names != list(robot.action_features):
            raise ValueError("The dataset does not match the Flexiv+Wuji 52-channel action order")
        if list(dataset.features["observation.state"]["names"]) != list(robot.observation_features):
            raise ValueError("The dataset does not match the Flexiv+Wuji 52-channel state order")
        expected = recording_semantics(dataset.features, robot_config)
        info = dataset.meta.info
        if robot_config.arm_control_version < 3:
            # Old hand labels already contain the effective finger targets.
            legacy_control = dict(info["dex_arm_control"])
            legacy_control.pop("hand_max_joint_speed_rad_s", None)
            info = {**info, "dex_arm_control": legacy_control}
        validate_recording_semantics(info, dataset.features, expected)

    actions = []
    if dex_hand or dry_run:
        for frame_idx in selected_frame_indices:
            vector = np.asarray(dataset.hf_dataset[frame_idx]["action"], dtype=float)
            if vector.shape != (len(action_names),) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid replay action at frame {frame_idx}")
            actions.append(dict(zip(action_names, vector.tolist(), strict=True)))
    if dry_run:
        print(f"DRY_RUN_OK: episode {episode_idx}, {len(actions)} frames, {len(action_names)} actions/frame.")
        return

    guarded_arm_keys = cartesian_action_keys(dataset.features) if dex_hand and not robot_config.debug else ()
    try:
        robot.connect()
        if dex_hand:
            robot.go_home()
            _check_dex_replay_start(robot, dataset, selected_frame_indices[0], joint_anchor)
        log_say(f"Replaying episode {episode_idx} with {len(selected_frame_indices)} frames")
        for j, frame_idx in enumerate(selected_frame_indices):
            t0 = time.perf_counter()
            action = actions[j] if actions else {
                name: float(dataset.hf_dataset[frame_idx]["action"][i])
                for i, name in enumerate(action_names)
            }
            sent = robot.send_action(action)
            if any(abs(sent[key] - action[key]) > 1e-8 for key in guarded_arm_keys):
                raise RuntimeError(f"Flexiv replay stopped at frame {frame_idx} because the arm target was limited")
            busy_wait(max(0.0, 1.0 / dataset.fps - (time.perf_counter() - t0)))
        if dex_hand:
            robot.wait_for_hand_targets()
        if replay_cfg.reset_on_finish:
            try:
                if dex_hand:
                    robot.go_home()
                else:
                    robot.reset()
            except Exception as exc:
                if dex_hand:
                    raise
                logging.warning("reset_on_finish failed: %s", exc)
    except BaseException:
        try:
            robot.disconnect()
        except Exception as cleanup_err:
            logging.warning("Replay disconnect failed: %s", cleanup_err)
        raise
    else:
        if dex_hand or replay_cfg.disconnect_on_finish:
            robot.disconnect()


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Replay a recorded LeRobot episode.")
    add_selection_arguments(parser)
    parser.add_argument(
        "--config",
        "--config-path",
        dest="config_path",
        type=Path,
        default=_default_record_cfg_path(),
        help="Path to record_cfg.yaml.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate the dataset without connecting hardware.")
    args = parser.parse_args(argv)
    cfg = _load_record_cfg_yaml(args.config_path, robot_type=args.robot_type,
                                station_path=args.station_config,
                                use_station=not args.no_station_config)

    replay_cfg = ReplayConfig(_hydrate_replay_robot_details(cfg["replay"]))

    if args.dry_run:
        run_replay(replay_cfg, dry_run=True)
    else:
        run_replay(replay_cfg)


if __name__ == "__main__":
    main()
