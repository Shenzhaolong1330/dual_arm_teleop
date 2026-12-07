import argparse
import copy
from collections import deque
from contextlib import ExitStack
import gzip
import json
import yaml
from pathlib import Path
from typing import Dict, Any
import numpy as np
from scripts.utils.dataset_utils import generate_dataset_name, update_dataset_info
from scripts.core.foot_pedal import FootPedal
from scripts.core.rerun_cameras import init_camera_blueprint, log_camera_observations, log_recording_preview
from scripts.core.robot_selection import add_selection_arguments, load_session_config
from robots import (
    SUPPORTED_ROBOTS,
    create_robot_config,
    create_robot,
)
from robots.dual_arm_schema import (
    DEX_IK_EPISODE_ANCHORS,
    GRIPPER_ACTION_SEMANTICS, GRIPPER_ACTION_SEMANTICS_KEY,
    metric_gripper_keys, cartesian_action_keys, dex_hand_action_keys, command_target_action,
    recording_semantics, validate_recording_semantics, finite_gripper_value,
)
from robots.dual_flexiv_wuji.config_flexiv_wuji import apply_recorded_wuji_control
from robots.camera_health import CameraStreamError, check_camera_health
from teleoperators.quest_manus import QuestManusTeleop
from teleoperators import (
    OculusTeleopConfig,
    OculusTeleop,
)
from teleoperators.oculus_teleoperator.processing_profiles import resolve_processing_config
from lerobot.cameras import make_cameras_from_configs
from lerobot.cameras.configs import ColorMode, Cv2Rotation
from lerobot.cameras.realsense.camera_realsense import RealSenseCameraConfig
from lerobot.processor import make_default_processors
from lerobot.utils.visualization_utils import init_rerun
from lerobot.utils.control_utils import init_keyboard_listener
# from send2trash import send2trash
import shutil
import termios, sys
import threading
import time
from tempfile import NamedTemporaryFile
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import hw_to_dataset_features, build_dataset_frame, write_info, load_info
from lerobot.utils.control_utils import sanity_check_dataset_robot_compatibility
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.utils import make_robot_action
from lerobot.processor.rename_processor import rename_stats
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.control_utils import predict_action
from lerobot.utils.robot_utils import busy_wait
from lerobot.utils.utils import get_safe_torch_device
from dataclasses import field
from scripts.core.policy_config_utils import (
    build_policy_config,
    load_policy_yaml,
    resolve_policy_config_path,
    self_test_policy_config_loader,
)
from scripts.core.robot_selection import (
    ROBOT_DETAIL_CONFIG_FILES, ROBOT_CONFIG_DIR, LEGACY_ROBOT_CONFIG_DIR,
    _resolve_das_config_path,
)

import logging

logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)

RUN_MIX_MOVEMENT_EPS = 1e-4
RUN_MIX_CHANGE_EPS = 5e-3
RUN_MIX_GRIPPER_SOFT_TAKEOVER_EPS = 0.1
RUN_MIX_WIDTH_CHANGE_EPS = 5e-4
RUN_MIX_WIDTH_SOFT_TAKEOVER_EPS = 5e-3
SUCCESS_ANNOTATION_TRUE = {
    "y",
    "yes",
    "1",
    "true",
    "success",
    "succeeded",
    "done",
    "complete",
    "completed",
}
SUCCESS_ANNOTATION_FALSE = {
    "n",
    "no",
    "0",
    "false",
    "fail",
    "failed",
    "failure",
    "aborted",
    "incomplete",
}
SUCCESS_POLICY_NONE = "none"
SUCCESS_POLICY_EXPLICIT = "explicit"
SUCCESS_POLICY_RECORDED_IS_SUCCESS = "recorded_is_success"
SUCCESS_POLICY_ALLOW_MISSING_FOR_SMOKE = "allow_missing_for_smoke"
VALID_RECORD_SUCCESS_POLICIES = {
    SUCCESS_POLICY_NONE,
    SUCCESS_POLICY_EXPLICIT,
    SUCCESS_POLICY_RECORDED_IS_SUCCESS,
    SUCCESS_POLICY_ALLOW_MISSING_FOR_SMOKE,
}
RUN_MODE_RECORD = "run_record"
RUN_MODE_POLICY = "run_policy"
RUN_MODE_MIX = "run_mix"
POLICY_RUN_MODES = {RUN_MODE_POLICY, RUN_MODE_MIX}
VALID_RUN_MODES = {RUN_MODE_RECORD, RUN_MODE_POLICY, RUN_MODE_MIX}
RESET_REQUEST_KEY = "reset_requested"
GRIPPER_COMMAND_KEY_CANDIDATES = {
    "left": ("left_gripper_width", "left_gripper_cmd", "left_gripper_cmd_bin"),
    "right": ("right_gripper_width", "right_gripper_cmd", "right_gripper_cmd_bin"),
}
BASE_ROBOT_CONFIG_KEYS = {
    "robot_ip",
    "robot_port",
    "use_gripper",
    "close_threshold",
    "gripper_reverse",
    "gripper_max_open",
    "gripper_force",
    "gripper_speed",
}


class ResetHomeOnRequestRobot:
    """Route teleop reset_requested edges to robot.reset() from the record layer."""

    def __init__(self, robot: Any):
        self._robot = robot
        self._reset_requested_latch = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._robot, name)

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        reset_pressed = bool(action.get("reset_requested", False))
        reset_edge = reset_pressed and not self._reset_requested_latch
        self._reset_requested_latch = reset_pressed

        if reset_edge:
            logging.info("[record] reset_requested from teleop; calling robot.reset()")
            self._robot.reset()
            return action
        if reset_pressed:
            return action

        return self._robot.send_action(action)


def _default_scripts_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_project_root() -> Path:
    return _default_scripts_dir().parent


def _default_record_cfg_path() -> Path:
    return _default_scripts_dir() / "config" / "record_cfg.yaml"


ROBOT_DETAIL_CONFIG_KEYS = ("teleop", "robot", "cameras")


def _deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_robot_detail_cfg(
    robot_type: str,
    scripts_dir: Path,
    project_root: Path,
    explicit_path: str | Path | None = None,
    *,
    run_mode: str = RUN_MODE_RECORD,
) -> Dict[str, Any]:
    das_config_path = _resolve_das_config_path(
        robot_type,
        scripts_dir=scripts_dir,
        project_root=project_root,
        explicit_path=explicit_path,
    )
    with open(das_config_path, "r") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f"Robot config must be a mapping: {das_config_path}")
    detail_cfg = loaded.get("record", loaded)
    if not isinstance(detail_cfg, dict):
        raise ValueError(f"Robot config `record` section must be a mapping: {das_config_path}")

    missing = [key for key in ROBOT_DETAIL_CONFIG_KEYS if key not in detail_cfg]
    if missing:
        raise ValueError(
            f"Robot config is missing required section(s) {missing}: {das_config_path}"
        )
    details = {key: copy.deepcopy(detail_cfg[key]) for key in ROBOT_DETAIL_CONFIG_KEYS}
    uses_flexiv_response = robot_type == "flexiv_dual_arm" or (
        robot_type == "flexiv_wuji_dual_arm" and details["robot"].get("arm_control_version") == 7
    )
    if not uses_flexiv_response or run_mode not in (RUN_MODE_RECORD, RUN_MODE_POLICY):
        return details
    if run_mode == RUN_MODE_RECORD and (
        "controller_response_config" not in detail_cfg and "controller_response" not in detail_cfg
    ):
        return details

    response_cfg = detail_cfg
    response_path = das_config_path
    config_key = (
        "controller_response_config" if "controller_response_config" in detail_cfg else "policy_response_config"
    )
    if config_key in detail_cfg:
        config_reference = detail_cfg[config_key]
        if not isinstance(config_reference, str) or not config_reference.strip():
            raise ValueError(f"{config_key} must be a file path in {das_config_path}")
        response_path = das_config_path.resolve().parent / Path(config_reference).expanduser()
        with response_path.open() as handle:
            response_cfg = yaml.safe_load(handle)
        if not isinstance(response_cfg, dict):
            raise ValueError(f"Flexiv controller response config must be a mapping: {response_path}")
    elif "controller_response" not in detail_cfg and "policy_response" not in detail_cfg:
        return details

    selection_key = "controller_response" if "controller_response" in response_cfg else "policy_response"
    name = response_cfg.get(selection_key)
    presets = response_cfg.get(f"{selection_key}_profiles")
    if not isinstance(presets, dict) or not isinstance(name, str) or name not in presets:
        raise ValueError(
            f"Invalid Flexiv controller_response {name!r} in {response_path}; "
            "select a name from controller_response_profiles."
        )
    preset = presets[name]
    fields = {
        "use_cartesian_servo_thread",
        "cartesian_servo_hz",
        "cartesian_servo_alpha",
        "max_cartesian_delta",
        "max_rotation_delta",
        "cartesian_max_linear_vel",
        "cartesian_max_angular_vel",
        "cartesian_max_linear_acc",
        "cartesian_max_angular_acc",
        "cartesian_acceleration_scale",
        "cartesian_command_delay_ms",
        "cartesian_velocity_feedforward_scale",
        "cartesian_impedance_stiffness_scale",
        "cartesian_impedance_damping_ratio",
    }
    if not isinstance(preset, dict) or set(preset) - fields:
        raise ValueError(f"Invalid Flexiv controller_response settings for {name!r} in {response_path}")
    details["robot"].update({key: value for key, value in preset.items() if value is not None})
    details["controller_response"] = name
    return details


def _hydrate_record_robot_details(
    cfg: Dict[str, Any],
    scripts_dir: Path,
    project_root: Path,
) -> Dict[str, Any]:
    hydrated = copy.deepcopy(cfg)
    robot_type = hydrated.get("robot_type", "dobot_dual_arm")
    explicit_path = hydrated.get("das_config_path") or hydrated.get("robot_config_path")
    needs_robot_details = any(key not in hydrated for key in ROBOT_DETAIL_CONFIG_KEYS)
    if not needs_robot_details and explicit_path is None and robot_type not in ROBOT_DETAIL_CONFIG_FILES:
        return hydrated

    detail_cfg = _load_robot_detail_cfg(
        robot_type,
        scripts_dir=scripts_dir,
        project_root=project_root,
        explicit_path=explicit_path,
        run_mode=str(hydrated.get("run_mode", RUN_MODE_RECORD)).strip().lower(),
    )
    for key in ROBOT_DETAIL_CONFIG_KEYS:
        if isinstance(hydrated.get(key), dict):
            hydrated[key] = _deep_merge_dicts(detail_cfg[key], hydrated[key])
        else:
            hydrated[key] = detail_cfg[key]
    hydrated["controller_response"] = detail_cfg.get("controller_response")
    return hydrated


def _validate_local_pretrained_path(pretrained_path: str | Path | None) -> None:
    """Fail early when an absolute/local checkpoint path is misspelled."""
    if not pretrained_path:
        return

    raw_path = str(pretrained_path)
    path = Path(raw_path).expanduser()
    is_local_reference = path.is_absolute() or raw_path.startswith(("~", ".")) or path.exists()
    if not is_local_reference:
        return

    if not path.is_dir():
        raise FileNotFoundError(
            "Local pretrained_path does not exist or is not a directory: "
            f"{path}\n"
            "Expected a checkpoint directory containing config.json and model.safetensors. "
            "For example: .../checkpoints/010000/pretrained_model"
        )

    missing = [name for name in ("config.json", "model.safetensors") if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Local pretrained_path is missing required file(s): {missing}\n"
            f"Path: {path}"
        )


def _normalize_record_success_policy(task_cfg: Dict[str, Any]) -> str:
    success_policy = task_cfg.get("success_policy")
    if success_policy is None:
        return (
            SUCCESS_POLICY_EXPLICIT
            if bool(task_cfg.get("annotate_success", False))
            else SUCCESS_POLICY_NONE
        )

    success_policy = str(success_policy).strip().lower()
    if success_policy not in VALID_RECORD_SUCCESS_POLICIES:
        raise ValueError(
            "`record.task.success_policy` must be one of "
            f"{sorted(VALID_RECORD_SUCCESS_POLICIES)}. Got: {success_policy!r}"
        )
    return success_policy


class RecordConfig:
    """Configuration class for recording sessions."""
    
    def __init__(
        self,
        cfg: Dict[str, Any],
        scripts_dir: Path | None = None,
        project_root: Path | None = None,
        config_source_name: str = "record_cfg.yaml",
        force_policy_config: bool = False,
    ):
        self.scripts_dir = Path(scripts_dir) if scripts_dir is not None else _default_scripts_dir()
        self.project_root = (
            Path(project_root) if project_root is not None else self.scripts_dir.parent
        )
        self.config_source_name = config_source_name
        cfg = _hydrate_record_robot_details(
            cfg,
            scripts_dir=self.scripts_dir,
            project_root=self.project_root,
        )
        storage = cfg["storage"]
        task = cfg["task"]
        time = cfg["time"]
        cam = cfg["cameras"]
        robot = cfg["robot"]
        policy = cfg.get("policy")
        teleop = cfg["teleop"]
        debug_cfg = cfg.get("debug", {})
        debug_options = debug_cfg if isinstance(debug_cfg, dict) else {}
        
        # Global config
        self.robot_type: str = cfg.get("robot_type", "dobot_dual_arm")
        if self.robot_type not in SUPPORTED_ROBOTS:
            raise ValueError(
                f"Unsupported robot type: {self.robot_type}. "
                f"Supported types: {SUPPORTED_ROBOTS}"
            )
        # YAML aliases cannot concatenate strings; expand the explicit token
        # before deriving the default dataset path. Literal repo IDs stay valid.
        self.repo_id: str = cfg["repo_id"].replace("{robot_type}", self.robot_type)
        self.debug: bool = bool(
            debug_options.get("robot_debug", cfg.get("robot_debug", False))
            if isinstance(debug_cfg, dict)
            else cfg.get("debug", True)
        )
        self.fps: str = cfg.get("fps", 15)
        self.dataset_path: Path = Path(cfg.get("dataset_path", HF_LEROBOT_HOME / self.repo_id))
        self.dataset_name: str | None = cfg.get("dataset_name")
        self.dataset_root: Path | None = (
            Path(cfg["dataset_root"]) if cfg.get("dataset_root") is not None else None
        )
        self.user_info: str = cfg.get("user_notes", None)
        self.run_mode: str = str(cfg.get("run_mode", RUN_MODE_RECORD)).strip().lower()
        self.controller_response: str | None = cfg.get("controller_response")
        if self.run_mode not in VALID_RUN_MODES:
            raise ValueError(
                f"Unsupported `record.run_mode`: {self.run_mode!r}. "
                f"Supported: {sorted(VALID_RUN_MODES)}"
            )
        self.rename_map: dict[str, str] = field(default_factory=dict)
        # Finish behavior: by default reset to home and keep connection to avoid server stop on close.
        self.reset_on_finish: bool = cfg.get("reset_on_finish", True)
        self.disconnect_on_finish: bool = cfg.get("disconnect_on_finish", False)
        # Finish behavior: by default reset to home and keep connection to avoid server stop on close.
        self.reset_on_finish: bool = cfg.get("reset_on_finish", True)
        self.disconnect_on_finish: bool = cfg.get("disconnect_on_finish", False)
        
        # Teleop config - parse based on control mode
        self.control_mode = teleop.get("control_mode", "oculus")
        self.dual_arm = teleop.get("dual_arm", True)
        self._parse_teleop_config(teleop)
        self.manus_config = {}
        self.foot_pedal_device: Path | None = None
        if self.robot_type == "flexiv_wuji_dual_arm":
            if self.mirror_teleop or not self.dual_arm:
                raise ValueError("Flexiv+Wuji requires same-side, dual-arm Quest input")
            if self.run_mode == RUN_MODE_MIX:
                raise ValueError("Flexiv+Wuji supports run_record and run_policy. Mixed takeover still uses a scalar gripper contract.")
            self.manus_config = dict(teleop.get("manus_config", {}))
            pedal_device = teleop.get("foot_pedal_device")
            if pedal_device is not None and self.run_mode == RUN_MODE_RECORD:
                if not isinstance(pedal_device, str) or not Path(pedal_device).is_absolute():
                    raise ValueError("teleop.foot_pedal_device must be an absolute Linux input event path")
                self.foot_pedal_device = Path(pedal_device)
        
        # Policy config is only required when the run mode actually executes a policy.
        self.policy_type: str | None = None
        self.policy_config_path: Path | None = None
        self.policy = None
        needs_policy = force_policy_config or self.run_mode in POLICY_RUN_MODES
        if needs_policy:
            if policy is None:
                raise ValueError(
                    "`record.policy` must be a mapping with at least `type` and "
                    "`config_path` when `record.run_mode` is run_policy/run_mix "
                    "or when policy dry-run is requested. "
                    f"Current run_mode: {self.run_mode!r}"
                )
            self._parse_policy_config(policy)
        elif policy is None:
            logging.info(
                "`record.policy` is empty; skipping policy config for run_mode=%s",
                self.run_mode,
            )
        
        # Robot config
        self.robot_ip: str = robot.get("robot_ip", "localhost")
        self.robot_port: int = robot.get("robot_port", 4242)
        self.use_gripper: bool = robot["use_gripper"]
        self.close_threshold = robot.get("close_threshold", 0.5)
        self.gripper_reverse: bool = robot.get("gripper_reverse", False)
        self.gripper_max_open: float = robot.get("gripper_max_open", 0.085)
        self.gripper_force: float = robot.get("gripper_force", 10.0)
        self.gripper_speed: float = robot.get("gripper_speed", 0.1)
        self.robot_extra_config: dict[str, Any] = {
            key: value
            for key, value in robot.items()
            if key not in BASE_ROBOT_CONFIG_KEYS and value is not None
        }
        
        # Task config
        self.num_episodes: int = task.get("num_episodes", 1)
        self.display: bool = task.get("display", True)
        self.task_description: str = task.get("description", "default task")
        self.resume: bool = task.get("resume", False)
        self.resume_dataset: str = task.get("resume_dataset", "")
        self.success_policy: str = _normalize_record_success_policy(task)
        self.annotate_success: bool = bool(task.get("annotate_success", False))
        self.default_success: bool = bool(task.get("default_success", False))
        self.success_prompt: str = task.get(
            "success_prompt",
            "====== [ANNOTATE] Was this episode successful and suitable "
            "for full-episode training?",
        )
        
        # Time config
        self.episode_time_sec: int = time.get("episode_time_sec", 60)
        self.reset_time_sec: int = time.get("reset_time_sec", 10)
        # save metadata period (number of episodes between metadata writes)
        # YAML uses `save_meta_period` — use the same name here.
        self.save_meta_period: int = time.get("save_meta_period", 1)
        
        # Cameras config (3 RealSense cameras: left wrist, right wrist, head)
        self.cameras_enabled = cam.get("enabled", True)
        self.left_wrist_cam_serial = cam.get("left_wrist_cam_serial")
        self.right_wrist_cam_serial = cam.get("right_wrist_cam_serial")
        self.right_wrist_cam_rotation = Cv2Rotation(cam.get("right_wrist_cam_rotation_deg", 0))
        self.head_cam_serial = cam.get("head_cam_serial")
        self.cam_width: int = cam.get("width", 424)
        self.cam_height: int = cam.get("height", 240)
        if self.robot_type == "flexiv_wuji_dual_arm" and self.cameras_enabled and not all(
            (self.left_wrist_cam_serial, self.right_wrist_cam_serial, self.head_cam_serial)
        ):
            raise ValueError("Enabled RGB recording requires all three RealSense serial numbers")
        if self.robot_type == "flexiv_wuji_dual_arm":
            self.robot_extra_config["hand_command_fps"] = self.fps
        
        # Storage config
        self.push_to_hub: bool = storage.get("push_to_hub", False)
    
    def _parse_teleop_config(self, teleop: Dict[str, Any]) -> None:
        """Parse teleoperation configuration based on control mode."""
        if self.control_mode == "oculus":
            oculus_cfg = resolve_processing_config(teleop.get("oculus_config", {}))
            self.quest_processing_profile = oculus_cfg.get("processing_profile")
            if (self.quest_processing_profile is not None
                    and float(self.fps) != float(oculus_cfg["action_smoothing_freq"])):
                fps = oculus_cfg["action_smoothing_freq"]
                raise ValueError(f"Quest processing_profile {self.quest_processing_profile} requires fps={fps:g}")
            self.use_gripper = oculus_cfg.get("use_gripper", True)
            self.oculus_ip = oculus_cfg.get("ip", "192.168.110.62")
            self.pose_scaler = oculus_cfg.get("pose_scaler", [1.0, 1.0])
            self.channel_signs = oculus_cfg.get("channel_signs", [1, 1, 1, 1, 1, 1])
            self.visualize_placo = oculus_cfg.get("visualize_placo", False)
            self.action_smoothing_method = oculus_cfg.get("action_smoothing_method", "ema")
            self.action_smoothing_alpha = oculus_cfg.get("action_smoothing_alpha", 0.35)
            self.action_smoothing_freq = oculus_cfg.get("action_smoothing_freq", 30.0)
            self.action_smoothing_min_cutoff = oculus_cfg.get("action_smoothing_min_cutoff", 1.2)
            self.action_smoothing_beta = oculus_cfg.get("action_smoothing_beta", 0.4)
            self.action_smoothing_d_cutoff = oculus_cfg.get("action_smoothing_d_cutoff", 1.0)
            self.action_missing_hold_frames = oculus_cfg.get("action_missing_hold_frames", 0)
            self.action_missing_decay = oculus_cfg.get("action_missing_decay", 0.5)
            self.action_deadband_translation = oculus_cfg.get("action_deadband_translation", 0.0)
            self.action_deadband_rotation = oculus_cfg.get("action_deadband_rotation", 0.0)
            self.action_spike_translation = oculus_cfg.get("action_spike_translation")
            self.action_spike_rotation = oculus_cfg.get("action_spike_rotation")
            self.gripper_trigger_deadzone = oculus_cfg.get("gripper_trigger_deadzone", 0.02)
            self.gripper_trigger_gamma = oculus_cfg.get("gripper_trigger_gamma", 1.0)
            self.oculus_timing_debug = bool(oculus_cfg.get("timing_debug", False))
            self.oculus_timing_debug_every_n = int(oculus_cfg.get("timing_debug_every_n", 30))
            self.oculus_timing_warn_ms = float(oculus_cfg.get("timing_warn_ms", 33.0))
            self.mirror_teleop = oculus_cfg.get("mirror_teleop", False)
            self.position_axis_order = oculus_cfg.get("position_axis_order", [0, 1, 2])
            self.rotation_axis_order = oculus_cfg.get("rotation_axis_order", [0, 1, 2])
            if self.dual_arm:
                self.left_pose_scaler = oculus_cfg.get("left_pose_scaler", self.pose_scaler)
                self.right_pose_scaler = oculus_cfg.get("right_pose_scaler", self.pose_scaler)
                self.left_channel_signs = oculus_cfg.get("left_channel_signs", self.channel_signs)
                self.right_channel_signs = oculus_cfg.get("right_channel_signs", self.channel_signs)
        
        else:
            raise ValueError(f"Unsupported control mode: {self.control_mode}. Supported: oculus")
    
    def _parse_policy_config(self, policy: Dict[str, Any]) -> None:
        """Parse policy configuration."""
        if not isinstance(policy, dict):
            raise ValueError(
                "`record.policy` must be a mapping with at least `type` and "
                f"`config_path`. Got: {type(policy).__name__}"
            )
        if not policy.get("type"):
            raise ValueError("`record.policy.type` is required when policy config is enabled.")
        self.policy_type = str(policy["type"]).strip().lower()
        self.policy_config_path = resolve_policy_config_path(
            policy,
            scripts_dir=self.scripts_dir,
            project_root=self.project_root,
            mode="reason",
        )
        policy_yaml = load_policy_yaml(self.policy_config_path)
        self.policy = build_policy_config(
            self.policy_type,
            policy_yaml,
            legacy_policy_dict=policy,
            legacy_source_name=self.config_source_name,
            config_path=self.policy_config_path,
            mode="reason",
        )
        _validate_local_pretrained_path(self.policy.pretrained_path)
    
    def create_teleop_config(self):
        """Create teleoperation configuration object."""
        if self.control_mode == "oculus":
            if self.dual_arm:
                return OculusTeleopConfig(
                    processing_profile=self.quest_processing_profile,
                    use_gripper=self.use_gripper,
                    require_grip=self.foot_pedal_device is None,
                    gripper_min_width=float(self.robot_extra_config.get("gripper_min_width", 0.0)),
                    gripper_max_open=self.gripper_max_open,
                    ip=self.oculus_ip,
                    left_pose_scaler=self.left_pose_scaler,
                    right_pose_scaler=self.right_pose_scaler,
                    left_channel_signs=self.left_channel_signs,
                    right_channel_signs=self.right_channel_signs,
                    action_smoothing_method=self.action_smoothing_method,
                    action_smoothing_alpha=self.action_smoothing_alpha,
                    action_smoothing_freq=self.action_smoothing_freq,
                    action_smoothing_min_cutoff=self.action_smoothing_min_cutoff,
                    action_smoothing_beta=self.action_smoothing_beta,
                    action_smoothing_d_cutoff=self.action_smoothing_d_cutoff,
                    action_missing_hold_frames=self.action_missing_hold_frames,
                    action_missing_decay=self.action_missing_decay,
                    action_deadband_translation=self.action_deadband_translation,
                    action_deadband_rotation=self.action_deadband_rotation,
                    action_spike_translation=self.action_spike_translation,
                    action_spike_rotation=self.action_spike_rotation,
                    gripper_trigger_deadzone=self.gripper_trigger_deadzone,
                    gripper_trigger_gamma=self.gripper_trigger_gamma,
                    timing_debug=self.oculus_timing_debug,
                    timing_debug_every_n=self.oculus_timing_debug_every_n,
                    timing_warn_ms=self.oculus_timing_warn_ms,
                    mirror_teleop=self.mirror_teleop,
                    position_axis_order=self.position_axis_order,
                    rotation_axis_order=self.rotation_axis_order,
                    visualize_placo=self.visualize_placo,
                )
            return OculusTeleopConfig(
                processing_profile=self.quest_processing_profile,
                use_gripper=self.use_gripper,
                gripper_min_width=float(self.robot_extra_config.get("gripper_min_width", 0.0)),
                gripper_max_open=self.gripper_max_open,
                ip=self.oculus_ip,
                pose_scaler=self.pose_scaler,
                channel_signs=self.channel_signs,
                action_smoothing_method=self.action_smoothing_method,
                action_smoothing_alpha=self.action_smoothing_alpha,
                action_smoothing_freq=self.action_smoothing_freq,
                action_smoothing_min_cutoff=self.action_smoothing_min_cutoff,
                action_smoothing_beta=self.action_smoothing_beta,
                action_smoothing_d_cutoff=self.action_smoothing_d_cutoff,
                action_missing_hold_frames=self.action_missing_hold_frames,
                action_missing_decay=self.action_missing_decay,
                gripper_trigger_deadzone=self.gripper_trigger_deadzone,
                gripper_trigger_gamma=self.gripper_trigger_gamma,
                timing_debug=self.oculus_timing_debug,
                timing_debug_every_n=self.oculus_timing_debug_every_n,
                timing_warn_ms=self.oculus_timing_warn_ms,
            )
        else:
            raise ValueError(f"Unsupported control mode: {self.control_mode}. Supported: oculus")


def handle_incomplete_dataset(dataset_path):
    if dataset_path.exists():
        print(f"====== [WARNING] Detected an incomplete dataset folder: {dataset_path} ======")
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        ans = input("Do you want to delete it? (y/n): ").strip().lower()
        if ans == "y":
            print(f"====== [DELETE] Removing folder: {dataset_path} ======")
            # Send to trash
            # send2trash(dataset_path)
            shutil.rmtree(dataset_path)
            print("====== [DONE] Incomplete dataset folder deleted successfully. ======")
        else:
            print("====== [KEEP] Incomplete dataset folder retained, please check manually. ======")


def _cleanup_unsaved_dataset(dataset, dataset_path: Path) -> None:
    """Never offer whole-folder deletion after an episode has been saved."""
    if dataset is not None and dataset.num_episodes > 0:
        logging.warning("[KEEP] Preserving %d saved episodes at %s", dataset.num_episodes, dataset_path)
        return
    handle_incomplete_dataset(dataset_path)


def _save_camera_checked_episode(robot, dataset, *, ik_anchor=None) -> None:
    check_camera_health(robot)
    if ik_anchor is None:
        dataset.save_episode()
        return
    # Put the per-episode seed in existing dataset metadata. It is not a
    # policy input and does not change the 52-element state/action tensors.
    episode = str(dataset.meta.total_episodes)
    anchors = dataset.meta.info.setdefault(DEX_IK_EPISODE_ANCHORS, {})
    anchors[episode] = ik_anchor
    try:
        dataset.save_episode()
    except BaseException:
        anchors.pop(episode, None)
        raise


def _discard_camera_failed_episode(dataset) -> None:
    if dataset is None or dataset.episode_buffer is None:
        return
    size = dataset.episode_buffer.get("size", 0)
    try:
        dataset.clear_episode_buffer()
        logging.error("[CAMERA] Discarded %d unsaved frames; completed episodes retained.", size)
    except Exception as exc:  # noqa: BLE001
        logging.error("[CAMERA] Failed to remove unsaved image files: %s; episode will not be saved", exc)


def _resolve_record_dataset_root(
    dataset_name: str,
    run_mode: str,
    dataset_root: Path | None = None,
) -> Path:
    if dataset_root is not None:
        return dataset_root
    base = Path(HF_LEROBOT_HOME) / dataset_name
    return base


def _clone_action_feature(action_feature: dict[str, Any]) -> dict[str, Any]:
    names = action_feature.get("names")
    return {
        "dtype": action_feature["dtype"],
        "shape": tuple(action_feature["shape"]),
        "names": list(names) if isinstance(names, list) else names,
    }


def _action_names_from_dataset(dataset: LeRobotDataset | None) -> list[str]:
    if dataset is None:
        return []
    action_feature = dataset.features.get(ACTION)
    if action_feature is None:
        return []
    names = action_feature.get("names")
    return list(names) if names is not None else []


def _complete_action_dict(
    action: dict[str, Any],
    action_names: list[str],
    fallback_action: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fallback_action = fallback_action or {}
    completed = dict(action)
    for name in action_names:
        if name not in completed:
            completed[name] = fallback_action.get(name, 0.0)
    return completed


def _missing_or_invalid_action_names(
    action: dict[str, Any],
    action_names: list[str],
) -> list[str]:
    missing: list[str] = []
    for name in action_names:
        if name not in action or action[name] is None:
            missing.append(name)
            continue
        try:
            value = float(action[name])
        except (TypeError, ValueError):
            missing.append(name)
            continue
        if not np.isfinite(value):
            missing.append(name)
    return missing


def _is_arm_override_active(
    teleop_raw_action: dict[str, Any],
    movement_eps: float = RUN_MIX_MOVEMENT_EPS,
) -> tuple[bool, str]:
    """Detect if teleop currently provides an arm/body override signal."""

    if bool(teleop_raw_action.get(RESET_REQUEST_KEY, False)):
        return True, RESET_REQUEST_KEY

    if bool(teleop_raw_action.get("left_grip_pressed", False)):
        return True, "left_grip_pressed"
    if bool(teleop_raw_action.get("right_grip_pressed", False)):
        return True, "right_grip_pressed"
    if bool(teleop_raw_action.get("is_expert_override", False)):
        return True, "is_expert_override"

    for key, value in teleop_raw_action.items():
        if key == RESET_REQUEST_KEY:
            continue
        try:
            num = float(value)
        except (TypeError, ValueError):
            continue

        lower_key = key.lower()
        if "delta" in lower_key or "pose" in lower_key:
            if abs(num) > movement_eps:
                return True, f"{key} motion={num:.4f}"

    return False, "no_arm_override_signal"


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clip_gripper_cmd(value: float) -> float:
    return min(1.0, max(0.0, value))


def _is_gripper_width_key(key: str | None) -> bool:
    return bool(key and key.endswith("_gripper_width"))


def _clip_gripper_action_value(value: float, key: str | None) -> float:
    """Keep physical widths non-negative; robot adapters apply upper limits."""

    if _is_gripper_width_key(key):
        return max(0.0, finite_gripper_value(value))
    return _clip_gripper_cmd(float(value))


def _flatten_feature_names(names: Any) -> list[str]:
    if names is None:
        return []
    if isinstance(names, str):
        return [names]
    if isinstance(names, dict):
        flattened: list[str] = []
        for value in names.values():
            flattened.extend(_flatten_feature_names(value))
        return flattened
    if isinstance(names, (list, tuple)):
        flattened = []
        for value in names:
            flattened.extend(_flatten_feature_names(value))
        return flattened
    return [str(names)]


def _action_names_from_features_or_names(features_or_names: Any) -> list[str]:
    if features_or_names is None:
        return []
    if isinstance(features_or_names, (list, tuple)):
        return [str(name) for name in features_or_names]
    if isinstance(features_or_names, dict):
        action_feature = features_or_names.get(ACTION)
        if isinstance(action_feature, dict):
            return _flatten_feature_names(action_feature.get("names"))
        if "names" in features_or_names:
            return _flatten_feature_names(features_or_names.get("names"))
        return [str(name) for name in features_or_names.keys()]
    return []


def resolve_gripper_command_keys(features_or_names: Any) -> dict[str, str]:
    """Resolve public gripper command keys from a robot/dataset action schema."""

    action_names = _action_names_from_features_or_names(features_or_names)
    action_name_set = set(action_names)
    resolved: dict[str, str] = {}
    for arm, candidates in GRIPPER_COMMAND_KEY_CANDIDATES.items():
        for key in candidates:
            if key in action_name_set:
                resolved[arm] = key
                break
    return resolved


def get_gripper_action_keys(robot) -> dict[str, str]:
    return resolve_gripper_command_keys(getattr(robot, "action_features", {}))


def _candidate_gripper_keys(arm: str, gripper_keys: dict[str, str]) -> list[str]:
    preferred = gripper_keys.get(arm)
    keys = [preferred] if preferred else []
    keys.extend(GRIPPER_COMMAND_KEY_CANDIDATES.get(arm, ()))
    seen: set[str] = set()
    result: list[str] = []
    for key in keys:
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(key)
    return result


def _gripper_command_value(
    arm: str,
    source: dict[str, Any] | None,
    gripper_keys: dict[str, str],
) -> float | None:
    if source is None:
        return None
    for key in _candidate_gripper_keys(arm, gripper_keys):
        if key not in source:
            continue
        value = _float_or_none(source.get(key))
        if value is not None:
            return _clip_gripper_action_value(value, key)
    return None


def normalize_gripper_command_keys(
    action: dict[str, Any],
    gripper_keys: dict[str, str],
) -> dict[str, Any]:
    """Copy known gripper aliases into the schema-selected action key."""

    normalized = dict(action)
    for arm, expected_key in gripper_keys.items():
        if expected_key in normalized:
            continue
        # A legacy normalized command cannot be copied into a physical-width
        # field without robot-specific limits. New X-embodiment teleop already
        # emits widths; keep old aliases only for legacy schemas.
        if _is_gripper_width_key(expected_key):
            continue
        for candidate in _candidate_gripper_keys(arm, gripper_keys):
            if candidate in normalized:
                normalized[expected_key] = normalized[candidate]
                break
    return normalized


def _reset_gripper_soft_takeover(state: dict[str, dict[str, Any]]) -> None:
    for arm_state in state.values():
        arm_state["active"] = False
        arm_state["hold"] = None
        arm_state["manual"] = False
        arm_state["ignore_until_released"] = False
        arm_state["released_to_policy"] = False
        arm_state["waiting_logged"] = False


def _current_gripper_cmd(
    arm: str,
    raw_obs: dict[str, Any],
    last_exec_action: dict[str, Any] | None,
    fallback_action: dict[str, Any],
    gripper_keys: dict[str, str],
) -> float | None:
    for source in (last_exec_action, raw_obs, fallback_action):
        value = _gripper_command_value(arm, source, gripper_keys)
        if value is not None:
            return value
    return None


def _gripper_request_reason(
    arm: str,
    teleop_raw_action: dict[str, Any],
    last_teleop_raw_action: dict[str, Any] | None,
    state: dict[str, dict[str, Any]],
    gripper_keys: dict[str, str],
    change_eps: float = RUN_MIX_CHANGE_EPS,
) -> str | None:
    arm_state = state[arm]
    if bool(teleop_raw_action.get(f"{arm}_gripper_release_requested", False)):
        should_log_release = (
            arm_state["active"]
            or arm_state["manual"]
            or not arm_state.get("released_to_policy", False)
            or not arm_state.get("ignore_until_released", False)
        )
        arm_state["active"] = False
        arm_state["hold"] = None
        arm_state["manual"] = False
        arm_state["ignore_until_released"] = True
        arm_state["released_to_policy"] = True
        arm_state["waiting_logged"] = False
        if should_log_release:
            logging.info(
                "[run_mix] %s gripper released to policy. waiting for trigger release before reacquire.",
                arm,
            )
        return None

    if arm_state.get("ignore_until_released", False):
        if bool(teleop_raw_action.get(f"{arm}_trigger_pressed", False)):
            return None
        arm_state["ignore_until_released"] = False
        return None

    if bool(teleop_raw_action.get(f"{arm}_trigger_pressed", False)):
        return f"{arm}_trigger_pressed"

    if last_teleop_raw_action is None:
        return None

    current = _gripper_command_value(arm, teleop_raw_action, gripper_keys)
    previous = _gripper_command_value(arm, last_teleop_raw_action, gripper_keys)
    if current is None or previous is None:
        return None

    delta = current - previous
    expected_key = gripper_keys.get(arm)
    change_eps = RUN_MIX_WIDTH_CHANGE_EPS if _is_gripper_width_key(expected_key) else change_eps
    if abs(delta) > change_eps:
        return f"{arm}_gripper_trigger_changed"
    return None


def _copy_arm_channels(target_action: dict[str, Any], expert_action: dict[str, Any]) -> set[str]:
    copied: set[str] = set()
    for arm in ("left", "right"):
        for axis in ("x", "y", "z", "rx", "ry", "rz"):
            key = f"{arm}_delta_ee_pose.{axis}"
            if key in expert_action:
                target_action[key] = expert_action[key]
                copied.add(key)

    if expert_action.get(RESET_REQUEST_KEY, False):
        target_action[RESET_REQUEST_KEY] = True

    return copied


def _clip_gripper_channels(action: dict[str, Any], gripper_keys: dict[str, str]) -> None:
    for arm in ("left", "right"):
        key = gripper_keys.get(arm)
        if key is None:
            continue
        value = _float_or_none(action.get(key))
        if value is not None:
            action[key] = _clip_gripper_action_value(value, key)


def _apply_gripper_channel_control(
    arm: str,
    target_action: dict[str, Any],
    expert_action: dict[str, Any],
    raw_obs: dict[str, Any],
    last_exec_action: dict[str, Any] | None,
    last_teleop_raw_action: dict[str, Any] | None,
    fallback_action: dict[str, Any],
    state: dict[str, dict[str, Any]],
    gripper_request_reason: str | None,
    hold_without_manual: bool,
    gripper_keys: dict[str, str],
) -> tuple[bool, str | None]:
    """Apply per-gripper teleop control without letting policy fight that gripper."""
    key = gripper_keys.get(arm)
    if key is None:
        return False, None
    if key not in target_action or key not in expert_action:
        return False, None

    arm_state = state[arm]
    if gripper_request_reason is not None:
        arm_state["manual"] = True
        arm_state["released_to_policy"] = False

    if not arm_state["manual"]:
        if arm_state.get("released_to_policy", False):
            # The user explicitly handed this gripper back to the policy (B for
            # right, Y for left). Do not let the arm-override hold logic below
            # freeze the gripper while the human keeps moving the arm.
            arm_state["hold"] = None
            arm_state["active"] = False
            arm_state["waiting_logged"] = False
            return False, None

        if hold_without_manual:
            hold = _current_gripper_cmd(
                arm,
                raw_obs,
                last_exec_action,
                fallback_action,
                gripper_keys,
            )
            if hold is not None:
                target_action[key] = hold
            return False, None

        arm_state["hold"] = None
        arm_state["active"] = False
        arm_state["waiting_logged"] = False
        return False, None

    teleop_cmd = _float_or_none(expert_action[key])
    if teleop_cmd is None:
        return False, None
    teleop_cmd = _clip_gripper_action_value(teleop_cmd, key)

    if arm_state["hold"] is None:
        hold = _current_gripper_cmd(
            arm,
            raw_obs,
            last_exec_action,
            fallback_action,
            gripper_keys,
        )
        arm_state["hold"] = teleop_cmd if hold is None else hold

    hold = arm_state["hold"]
    if not arm_state["active"]:
        previous_teleop_cmd = None
        if last_teleop_raw_action is not None:
            previous_teleop_cmd = _gripper_command_value(arm, last_teleop_raw_action, gripper_keys)

        takeover_eps = (
            RUN_MIX_WIDTH_SOFT_TAKEOVER_EPS
            if _is_gripper_width_key(key)
            else RUN_MIX_GRIPPER_SOFT_TAKEOVER_EPS
        )
        takeover_matched = abs(teleop_cmd - hold) <= takeover_eps
        if previous_teleop_cmd is not None:
            takeover_matched = takeover_matched or (
                abs(previous_teleop_cmd - hold) <= takeover_eps
            )

        if takeover_matched:
            arm_state["active"] = True
            if arm_state["waiting_logged"]:
                logging.info(
                    "[run_mix] %s gripper soft takeover acquired. hold=%.3f teleop=%.3f",
                    arm,
                    hold,
                    teleop_cmd,
                )
        else:
            target_action[key] = hold
            if not arm_state["waiting_logged"]:
                logging.info(
                    "[run_mix] %s gripper soft takeover waiting. hold=%.3f teleop=%.3f",
                    arm,
                    hold,
                    teleop_cmd,
                )
                arm_state["waiting_logged"] = True
            return True, f"{arm}_gripper_waiting"

    target_action[key] = teleop_cmd
    return True, gripper_request_reason or f"{arm}_gripper_active"


def run_mix_record_loop(
    robot,
    teleop,
    policy,
    preprocessor,
    postprocessor,
    dataset: LeRobotDataset | None,
    teleop_action_processor,
    robot_action_processor,
    robot_observation_processor,
    events: dict,
    fps: int,
    control_time_s: int | float,
    single_task: str,
    display_data: bool,
    success_policy: str = SUCCESS_POLICY_NONE,
) -> dict[str, Any]:
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    start_episode_t = time.perf_counter()
    timestamp_s = 0.0
    last_teleop_raw_action: dict[str, Any] | None = None

    expert_exec_steps = 0
    policy_exec_steps = 0
    saved_steps = 0
    intervention_count = 0
    complete_expert_label_steps = 0

    last_action_source = "policy"
    last_exec_action: dict[str, Any] | None = None
    action_names = _action_names_from_dataset(dataset)
    gripper_action_keys = resolve_gripper_command_keys(action_names)
    if gripper_action_keys:
        logging.info("[run_mix] gripper action keys: %s", gripper_action_keys)
    missing_gripper_warning_keys: set[str] = set()
    intervention_segment_id = -1
    intervention_active = False
    gripper_soft_takeover = {
        "left": {
            "active": False,
            "hold": None,
            "manual": False,
            "ignore_until_released": False,
            "released_to_policy": False,
            "waiting_logged": False,
        },
        "right": {
            "active": False,
            "hold": None,
            "manual": False,
            "ignore_until_released": False,
            "released_to_policy": False,
            "waiting_logged": False,
        },
    }
    while timestamp_s < control_time_s:
        loop_start_t = time.perf_counter()

        if events["exit_early"]:
            events["exit_early"] = False
            break

        raw_obs = robot.get_observation()
        obs_processed = robot_observation_processor(raw_obs)
        observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)

        # Episode controls take priority over policy inference and robot actions.
        teleop_raw_action = teleop.get_action()
        if _episode_control_boundary(teleop_raw_action, events):
            if events.get("episode_control"):
                break
            busy_wait(1 / fps)
            timestamp_s = time.perf_counter() - start_episode_t
            continue

        # (1) Policy inference.
        policy_action = predict_action(
            observation=observation_frame,
            policy=policy,
            device=get_safe_torch_device(policy.config.device),
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            use_amp=policy.config.use_amp,
            task=single_task,
            robot_type=robot.robot_type,
        )
        policy_action_processed = make_robot_action(policy_action, dataset.features)
        for key in metric_gripper_keys(dataset.features):
            if key not in policy_action_processed:
                raise ValueError(f"Policy did not produce gripper target {key}")
            finite_gripper_value(policy_action_processed[key])
        policy_action_processed = _complete_action_dict(policy_action_processed, action_names)
        policy_action_processed = normalize_gripper_command_keys(policy_action_processed, gripper_action_keys)

        # (2) Default execute policy action. Teleop may override selected channels below.
        exec_action = dict(policy_action_processed)
        action_source = "policy"
        is_expert = False
        frame_role = "policy"
        frame_segment_id = -1

        # (3) Expert override is split by channel: arm/body and grippers are independent.
        expert_action_raw = normalize_gripper_command_keys(
            dict(teleop_action_processor((teleop_raw_action, raw_obs))),
            gripper_action_keys,
        )
        for arm, key in gripper_action_keys.items():
            if key in expert_action_raw or key in missing_gripper_warning_keys:
                continue
            logging.warning(
                "[run_mix] expert action is missing expected %s gripper key `%s`; "
                "known aliases are %s. This frame will not be a complete expert label.",
                arm,
                key,
                list(GRIPPER_COMMAND_KEY_CANDIDATES[arm]),
            )
            missing_gripper_warning_keys.add(key)
        expert_action_missing_names = _missing_or_invalid_action_names(expert_action_raw, action_names)
        expert_action = dict(expert_action_raw)
        is_arm_override, arm_override_reason = _is_arm_override_active(teleop_raw_action)
        gripper_request_reasons = {
            arm: _gripper_request_reason(
                arm,
                teleop_raw_action,
                last_teleop_raw_action,
                gripper_soft_takeover,
                gripper_action_keys,
            )
            for arm in ("left", "right")
        }

        override_reasons: list[str] = []
        overridden_action_names: set[str] = set()

        if is_arm_override:
            overridden_action_names.update(_copy_arm_channels(exec_action, expert_action))
            override_reasons.append(arm_override_reason)
            # Flush policy temporal state only for arm/body interventions. Gripper-only
            # control should not disturb policy arm motion.
            policy.reset()

        for arm, gripper_reason in gripper_request_reasons.items():
            gripper_overridden, gripper_override_reason = _apply_gripper_channel_control(
                arm=arm,
                target_action=exec_action,
                expert_action=expert_action,
                raw_obs=raw_obs,
                last_exec_action=last_exec_action,
                last_teleop_raw_action=last_teleop_raw_action,
                fallback_action=policy_action_processed,
                state=gripper_soft_takeover,
                gripper_request_reason=gripper_reason,
                hold_without_manual=is_arm_override,
                gripper_keys=gripper_action_keys,
            )
            if gripper_overridden and gripper_override_reason is not None:
                gripper_key = gripper_action_keys.get(arm)
                if gripper_key is not None:
                    overridden_action_names.add(gripper_key)
                override_reasons.append(gripper_override_reason)

        if override_reasons:
            action_source = (
                "expert"
                if action_names and overridden_action_names.issuperset(set(action_names))
                else "mixed"
            )
            is_expert = True
            if last_action_source == "policy":
                logging.info(
                    "[run_mix] source->%s (teleop override). reason=%s",
                    action_source,
                    ", ".join(override_reasons),
                )
        elif last_action_source in {"expert", "mixed"}:
            logging.info(
                "[run_mix] source->policy (no expert override detected). last_reason=%s",
                "no_channel_override_signal",
            )
            _reset_gripper_soft_takeover(gripper_soft_takeover)
        else:
            pass

        _clip_gripper_channels(exec_action, gripper_action_keys)
        # Keep the expert label independent from policy/sent action. Missing
        # dimensions are zero-filled only so the raw LeRobot schema can be
        # written; export drops these rows via expert_label_complete=False.
        released_to_policy_action_names = [
            name
            for arm in ("left", "right")
            if gripper_soft_takeover[arm].get("released_to_policy", False)
            for name in [gripper_action_keys.get(arm)]
            if name is not None
        ]
        expert_action_missing_names = sorted(
            set(expert_action_missing_names) | set(released_to_policy_action_names)
        )
        expert_action = _complete_action_dict(expert_action_raw, action_names, fallback_action={})
        last_action_source = action_source

        reset_requested = bool(teleop_raw_action.get(RESET_REQUEST_KEY, False))
        waiting_only = bool(override_reasons) and all("waiting" in reason for reason in override_reasons)
        expert_label_complete = (
            bool(is_expert)
            and not waiting_only
            and not reset_requested
            and len(expert_action_missing_names) == 0
        )
        if is_expert and not waiting_only:
            if not intervention_active:
                intervention_segment_id += 1
                intervention_count += 1
                frame_role = "takeover_start"
            else:
                frame_role = "recovery"
            if reset_requested:
                frame_role = "reset"
            frame_segment_id = intervention_segment_id
            intervention_active = True
        elif waiting_only:
            frame_role = "ignore"
            frame_segment_id = -1
            intervention_active = False
        else:
            frame_role = "policy"
            frame_segment_id = -1
            intervention_active = False

        logging.debug(
            "[run_mix] action_source=%s frame_role=%s segment=%s reason=%s"
            " left_grip=%s right_grip=%s reset=%s",
            action_source,
            frame_role,
            frame_segment_id,
            ",".join(override_reasons) if override_reasons else "no_channel_override_signal",
            teleop_raw_action.get("left_grip_pressed", False),
            teleop_raw_action.get("right_grip_pressed", False),
            teleop_raw_action.get(RESET_REQUEST_KEY, False),
        )

        last_teleop_raw_action = teleop_raw_action

        # (4) Execute action.
        robot_action_to_send = robot_action_processor((exec_action, raw_obs))
        sent_action = normalize_gripper_command_keys(
            _complete_action_dict(dict(robot_action_to_send), action_names, fallback_action=exec_action),
            gripper_action_keys,
        )
        reset_action = dict(robot_action_to_send)
        if _is_reset_requested_action(teleop_raw_action):
            reset_action[RESET_REQUEST_KEY] = True
        if _metric_reset_boundary(reset_action, dataset.features, events):
            if events.get("reset_episode", False):
                break
            busy_wait(1 / fps)
            timestamp_s = time.perf_counter() - start_episode_t
            continue
        if reset_requested:
            sent_action[RESET_REQUEST_KEY] = True
            sent_action, reset_saved_steps = _record_run_mix_reset_motion(
                robot=robot,
                dataset=dataset,
                sent_action=sent_action,
                policy_action_processed=policy_action_processed,
                expert_action=expert_action,
                action_source=action_source,
                is_expert=is_expert,
                frame_segment_id=frame_segment_id,
                expert_action_missing_names=expert_action_missing_names,
                robot_observation_processor=robot_observation_processor,
                fps=fps,
                single_task=single_task,
                display_data=display_data,
                success_policy=success_policy,
                initial_obs_processed=obs_processed,
            )
            last_exec_action = dict(sent_action)
            saved_steps += reset_saved_steps
            if action_source in {"expert", "mixed"}:
                expert_exec_steps += reset_saved_steps
            else:
                policy_exec_steps += reset_saved_steps
            timestamp_s = time.perf_counter() - start_episode_t
            continue

        check_camera_health(robot)
        sent_action_raw = robot.send_action(sent_action)
        effective_targets = command_target_action({}, sent_action_raw, dataset.features)
        sent_action = normalize_gripper_command_keys(
            _complete_action_dict(
                dict(sent_action_raw or sent_action),
                action_names,
                fallback_action=exec_action,
            ),
            gripper_action_keys,
        )
        sent_action.update(effective_targets)
        last_exec_action = dict(sent_action)

        if action_source in {"expert", "mixed"}:
            expert_exec_steps += 1
        else:
            policy_exec_steps += 1
        if expert_label_complete:
            complete_expert_label_steps += 1

        # Raw run_mix logs intentionally keep the full timeline. `action` remains
        # the actual mixed command sent to the robot; export later rewrites
        # `action = expert_action` only when expert_label_complete=True.
        if dataset is not None:
            action_frame = build_dataset_frame(dataset.features, sent_action, prefix=ACTION)
            policy_action_frame = build_dataset_frame(
                dataset.features,
                policy_action_processed,
                prefix="policy_action",
            )
            expert_action_frame = build_dataset_frame(
                dataset.features,
                expert_action,
                prefix="expert_action",
            )
            sent_action_frame = build_dataset_frame(dataset.features, sent_action, prefix="sent_action")
            frame = {
                **observation_frame,
                **action_frame,
                **policy_action_frame,
                **expert_action_frame,
                **sent_action_frame,
                "action_source": action_source,
                "is_expert": np.array([is_expert], dtype=np.bool_),
                "intervention_segment_id": np.array([frame_segment_id], dtype=np.int64),
                "frame_role": frame_role,
                "expert_label_complete": np.array([expert_label_complete], dtype=np.bool_),
                "expert_action_missing": ",".join(expert_action_missing_names),
                "task": single_task,
            }
            if "success" in dataset.features:
                frame["success"] = np.array([False], dtype=np.bool_)
            if "success_policy" in dataset.features:
                frame["success_policy"] = success_policy
            if "success_inferred_from_recorded_episode" in dataset.features:
                frame["success_inferred_from_recorded_episode"] = np.array([False], dtype=np.bool_)
            check_camera_health(robot)
            dataset.add_frame(frame)
            saved_steps += 1

        if display_data:
            log_recording_preview(observation=obs_processed, action=sent_action)

        dt_s = time.perf_counter() - loop_start_t
        busy_wait(1 / fps - dt_s)
        timestamp_s = time.perf_counter() - start_episode_t

    return {
        "expert_exec_steps": expert_exec_steps,
        "policy_exec_steps": policy_exec_steps,
        "saved_steps": saved_steps,
        "expert_frame_ratio": expert_exec_steps / max(1, expert_exec_steps + policy_exec_steps),
        "intervention_count": intervention_count,
        "complete_expert_label_steps": complete_expert_label_steps,
    }


def _prompt_episode_success(prompt: str, default: bool = False) -> bool:
    suffix = "Y/n" if default else "y/N"
    prompt_text = prompt if "[y/n]" in prompt.lower() else f"{prompt} [{suffix}]: "
    while True:
        try:
            answer = input(prompt_text).strip().lower()
        except EOFError:
            logging.warning(
                "[run_mix] no stdin available for success annotation; using default=%s",
                default,
            )
            return bool(default)
        if not answer:
            return bool(default)
        if answer in SUCCESS_ANNOTATION_TRUE:
            return True
        if answer in SUCCESS_ANNOTATION_FALSE:
            return False
        logging.info("====== [WARNING] Please answer y/yes or n/no. ======")


def _set_episode_success_annotation(
    dataset: LeRobotDataset,
    *,
    success: bool | None,
    success_policy: str,
    inferred_from_recorded_episode: bool,
) -> None:
    if dataset.episode_buffer is None:
        return
    size = int(dataset.episode_buffer.get("size", 0) or 0)
    if "success" in dataset.episode_buffer and success is not None:
        dataset.episode_buffer["success"] = [
            np.array([success], dtype=np.bool_)
            for _ in range(size)
        ]
    if "success_policy" in dataset.episode_buffer:
        dataset.episode_buffer["success_policy"] = [success_policy for _ in range(size)]
    if "success_inferred_from_recorded_episode" in dataset.episode_buffer:
        dataset.episode_buffer["success_inferred_from_recorded_episode"] = [
            np.array([inferred_from_recorded_episode], dtype=np.bool_)
            for _ in range(size)
        ]


def _is_reset_requested_action(action: dict[str, Any] | None) -> bool:
    return isinstance(action, dict) and any(bool(action.get(key, False)) for key in (
        RESET_REQUEST_KEY, "left_arm_reset_requested", "right_arm_reset_requested",
    ))


def _episode_control_boundary(action: dict[str, Any], events: dict) -> bool:
    """Latch physical A/B presses across loops; simultaneous presses discard."""
    save = bool(action.get("save_episode_requested", False))
    discard = bool(action.get("discard_episode_requested", False))
    pressed = save or discard
    if pressed and not events.get("episode_control_held", False):
        events["episode_control"] = "discard" if discard else "save"
        events["reset_episode"] = True
        if discard:
            events["rerecord_episode"] = True
    events["episode_control_held"] = pressed
    return pressed


def _foot_episode_boundary(pedal: FootPedal, events: dict) -> bool:
    choice = pedal.poll()
    if choice is None:
        return False
    events["episode_control"] = choice
    events["reset_episode"] = True
    events["rerecord_episode"] = choice == "discard"
    return True


def _metric_reset_boundary(action, features, events) -> bool:
    """Latch a reset press; the outer loop saves first and resets outside recording."""
    if not (metric_gripper_keys(features) or cartesian_action_keys(features)):
        return False
    pressed = _is_reset_requested_action(action)
    if pressed and not events.get("metric_reset_held", False):
        events["reset_episode"] = True
    events["metric_reset_held"] = pressed
    return pressed


def _clear_robot_observation_cache(robot) -> None:
    if hasattr(robot, "clear_observation_cache"):
        robot.clear_observation_cache()
    elif hasattr(robot, "_cached_rpc_state"):
        robot._cached_rpc_state = None


def _start_robot_action_thread(robot, action: dict[str, Any]) -> tuple[threading.Thread, dict[str, Any]]:
    result: dict[str, Any] = {"sent_action": None, "error": None}

    def worker() -> None:
        try:
            check_camera_health(robot)
            if _is_reset_requested_action(action) and hasattr(robot, "send_action_for_recorded_reset"):
                result["sent_action"] = robot.send_action_for_recorded_reset(action)
            else:
                result["sent_action"] = robot.send_action(action)
        except Exception as exc:  # noqa: BLE001
            result["error"] = exc

    thread = threading.Thread(target=worker, name="recorded_reset_action", daemon=True)
    thread.start()
    return thread, result


def _raise_action_thread_error(result: dict[str, Any]) -> None:
    error = result.get("error")
    if error is not None:
        raise error


def _add_standard_record_frame(
    *,
    dataset: LeRobotDataset | None,
    dataset_features: dict[str, Any],
    obs_processed: dict[str, Any],
    action_values: dict[str, Any],
    single_task: str,
) -> None:
    if dataset is None:
        return
    observation_frame = build_dataset_frame(dataset_features, obs_processed, prefix=OBS_STR)
    action_frame = build_dataset_frame(dataset_features, action_values, prefix=ACTION)
    dataset.add_frame({**observation_frame, **action_frame, "task": single_task})


def _add_run_mix_record_frame(
    *,
    dataset: LeRobotDataset | None,
    obs_processed: dict[str, Any],
    sent_action: dict[str, Any],
    policy_action_processed: dict[str, Any],
    expert_action: dict[str, Any],
    action_source: str,
    is_expert: bool,
    frame_segment_id: int,
    frame_role: str,
    expert_label_complete: bool,
    expert_action_missing_names: list[str],
    single_task: str,
    success_policy: str,
) -> None:
    if dataset is None:
        return

    observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)
    action_frame = build_dataset_frame(dataset.features, sent_action, prefix=ACTION)
    policy_action_frame = build_dataset_frame(
        dataset.features,
        policy_action_processed,
        prefix="policy_action",
    )
    expert_action_frame = build_dataset_frame(
        dataset.features,
        expert_action,
        prefix="expert_action",
    )
    sent_action_frame = build_dataset_frame(dataset.features, sent_action, prefix="sent_action")
    frame = {
        **observation_frame,
        **action_frame,
        **policy_action_frame,
        **expert_action_frame,
        **sent_action_frame,
        "action_source": action_source,
        "is_expert": np.array([is_expert], dtype=np.bool_),
        "intervention_segment_id": np.array([frame_segment_id], dtype=np.int64),
        "frame_role": frame_role,
        "expert_label_complete": np.array([expert_label_complete], dtype=np.bool_),
        "expert_action_missing": ",".join(expert_action_missing_names),
        "task": single_task,
    }
    if "success" in dataset.features:
        frame["success"] = np.array([False], dtype=np.bool_)
    if "success_policy" in dataset.features:
        frame["success_policy"] = success_policy
    if "success_inferred_from_recorded_episode" in dataset.features:
        frame["success_inferred_from_recorded_episode"] = np.array([False], dtype=np.bool_)
    dataset.add_frame(frame)


def _record_run_mix_reset_motion(
    *,
    robot,
    dataset: LeRobotDataset | None,
    sent_action: dict[str, Any],
    policy_action_processed: dict[str, Any],
    expert_action: dict[str, Any],
    action_source: str,
    is_expert: bool,
    frame_segment_id: int,
    expert_action_missing_names: list[str],
    robot_observation_processor,
    fps: int,
    single_task: str,
    display_data: bool,
    success_policy: str,
    initial_obs_processed: dict[str, Any],
) -> tuple[dict[str, Any], int]:
    logging.info("[run_mix] Quest A pressed: recording go-home motion frames.")

    saved_steps = 0

    def add_frame(obs_processed: dict[str, Any]) -> None:
        nonlocal saved_steps
        check_camera_health(robot)
        _add_run_mix_record_frame(
            dataset=dataset,
            obs_processed=obs_processed,
            sent_action=sent_action,
            policy_action_processed=policy_action_processed,
            expert_action=expert_action,
            action_source=action_source,
            is_expert=is_expert,
            frame_segment_id=frame_segment_id,
            frame_role="reset",
            expert_label_complete=False,
            expert_action_missing_names=expert_action_missing_names,
            single_task=single_task,
            success_policy=success_policy,
        )
        saved_steps += 1
        if display_data:
            log_recording_preview(observation=obs_processed, action=sent_action)

    add_frame(initial_obs_processed)
    thread, result = _start_robot_action_thread(robot, sent_action)
    while thread.is_alive():
        loop_start_t = time.perf_counter()
        _clear_robot_observation_cache(robot)
        obs = robot.get_observation()
        obs_processed = robot_observation_processor(obs)
        add_frame(obs_processed)
        busy_wait(1 / fps - (time.perf_counter() - loop_start_t))

    thread.join()
    _raise_action_thread_error(result)

    _clear_robot_observation_cache(robot)
    final_obs = robot.get_observation()
    final_obs_processed = robot_observation_processor(final_obs)
    add_frame(final_obs_processed)

    return dict(result.get("sent_action") or sent_action), saved_steps


def _record_standard_reset_motion(
    *,
    robot,
    dataset: LeRobotDataset | None,
    dataset_features: dict[str, Any],
    action_values: dict[str, Any],
    robot_action_to_send: dict[str, Any],
    robot_observation_processor,
    fps: int,
    single_task: str,
    display_data: bool,
    initial_obs_processed: dict[str, Any],
) -> dict[str, Any]:
    logging.info("[RECORD] Quest A pressed: recording go-home motion frames.")
    check_camera_health(robot)
    _add_standard_record_frame(
        dataset=dataset,
        dataset_features=dataset_features,
        obs_processed=initial_obs_processed,
        action_values=action_values,
        single_task=single_task,
    )
    if display_data:
        log_recording_preview(observation=initial_obs_processed, action=action_values)

    thread, result = _start_robot_action_thread(robot, robot_action_to_send)
    while thread.is_alive():
        loop_start_t = time.perf_counter()
        _clear_robot_observation_cache(robot)
        obs = robot.get_observation()
        obs_processed = robot_observation_processor(obs)
        check_camera_health(robot)
        _add_standard_record_frame(
            dataset=dataset,
            dataset_features=dataset_features,
            obs_processed=obs_processed,
            action_values=action_values,
            single_task=single_task,
        )
        if display_data:
            log_recording_preview(observation=obs_processed, action=action_values)
        busy_wait(1 / fps - (time.perf_counter() - loop_start_t))

    thread.join()
    _raise_action_thread_error(result)

    _clear_robot_observation_cache(robot)
    final_obs = robot.get_observation()
    final_obs_processed = robot_observation_processor(final_obs)
    check_camera_health(robot)
    _add_standard_record_frame(
        dataset=dataset,
        dataset_features=dataset_features,
        obs_processed=final_obs_processed,
        action_values=action_values,
        single_task=single_task,
    )
    if display_data:
        log_recording_preview(observation=final_obs_processed, action=action_values)

    sent_action = result.get("sent_action")
    return dict(sent_action or robot_action_to_send)


def _save_wuji_failure_trace(rows, reason: str, directory: Path) -> Path:
    """Save host read/send times and the three hand vectors after disconnect."""
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, prefix="wuji_teleop_fault_", suffix=".jsonl.gz",
                           delete=False) as output:
        with gzip.open(output, "wt", encoding="utf-8") as trace:
            header = {
                "error": reason, "export_unix_s": time.time(),
                "export_monotonic_s": time.perf_counter(),
                "joint_order": "left then right, 20 joints per hand in firmware order",
                "columns": ["observation_read_s", "glove_read_s", "send_return_s",
                            "observed_rad", "retargeted_glove_rad", "sent_rad"],
                "clock": "host monotonic seconds at control-loop boundaries",
            }
            trace.write(json.dumps(header) + "\n")
            for row in rows:
                trace.write(json.dumps(row) + "\n")
    return Path(output.name)


def _send_recording_action(robot, action, teleop):
    if getattr(robot, "name", None) == "flexiv_wuji_dual_arm" and not _is_reset_requested_action(action):
        get_references = getattr(teleop, "get_motion_reference_ids", None)
        if get_references is not None:
            references = get_references()
            if references is not None:
                return robot.send_teleop_action(action, references)
    return robot.send_action(action)


def record_loop_with_recorded_resets(
    robot,
    events: dict,
    fps: int,
    teleop_action_processor,
    robot_action_processor,
    robot_observation_processor,
    dataset: LeRobotDataset | None = None,
    teleop=None,
    policy=None,
    preprocessor=None,
    postprocessor=None,
    control_time_s: int | float | None = None,
    single_task: str | None = None,
    display_data: bool = False,
    foot_pedal: FootPedal | None = None,
    hand_trace: deque | None = None,
) -> None:
    if dataset is not None and dataset.fps != fps:
        raise ValueError(f"The dataset fps should be equal to requested fps ({dataset.fps} != {fps}).")

    if policy is not None and preprocessor is not None and postprocessor is not None:
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()

    timestamp = 0.0
    start_episode_t = time.perf_counter()
    pedal_generation = None
    pause_hands = getattr(robot, "pause_hand_motion", None) if foot_pedal is not None else None
    trace_keys = ()
    if hand_trace is not None and dataset is not None and teleop is not None and policy is None:
        trace_keys = dex_hand_action_keys(dataset.features)
    recorded_frames = 0
    while control_time_s is None or (recorded_frames / fps if foot_pedal is not None else timestamp) < control_time_s:
        start_loop_t = time.perf_counter()

        if events["exit_early"]:
            events["exit_early"] = False
            if pause_hands is not None:
                pause_hands()
            break
        if foot_pedal is not None:
            at_boundary = _foot_episode_boundary(foot_pedal, events)
            if pause_hands is not None and (
                at_boundary or not foot_pedal.enabled or pedal_generation != foot_pedal.generation
            ):
                pause_hands()
            if at_boundary:
                break
            if not foot_pedal.enabled:
                if display_data and robot.cameras:
                    # Reading an observation also checks both hands' motion diagnostics.
                    log_camera_observations(robot.get_observation())
                else:
                    robot.check_hand_motion_health()
                busy_wait(1 / fps - (time.perf_counter() - start_loop_t))
                continue
            if pedal_generation != foot_pedal.generation:
                teleop.reset_motion_reference()
                pedal_generation = foot_pedal.generation

        obs = robot.get_observation()
        if trace_keys:
            observation_read_at = time.perf_counter()
        obs_processed = robot_observation_processor(obs)

        if policy is not None or dataset is not None:
            observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)
        else:
            observation_frame = None

        if policy is not None and preprocessor is not None and postprocessor is not None:
            action_values = predict_action(
                observation=observation_frame,
                policy=policy,
                device=get_safe_torch_device(policy.config.device),
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                use_amp=policy.config.use_amp,
                task=single_task,
                robot_type=robot.robot_type,
            )
            action_values = make_robot_action(action_values, dataset.features)
        elif teleop is not None:
            raw_action = teleop.get_action()
            if trace_keys:
                glove_read_at = time.perf_counter()
                glove_angles = [float(raw_action[key]) for key in trace_keys]
            if _episode_control_boundary(raw_action, events):
                if events.get("episode_control"):
                    break
                busy_wait(1 / fps)
                timestamp = time.perf_counter() - start_episode_t
                continue
            action_values = teleop_action_processor((raw_action, obs))
        else:
            logging.info(
                "No policy or teleoperator provided, skipping action generation. "
                "The robot won't be controlled in this loop."
            )
            busy_wait(1 / fps - (time.perf_counter() - start_loop_t))
            timestamp = time.perf_counter() - start_episode_t
            continue

        robot_action_to_send = robot_action_processor((action_values, obs))

        if foot_pedal is not None:
            # Input/observation processing can outlast a pedal transition.
            at_boundary = _foot_episode_boundary(foot_pedal, events)
            if pause_hands is not None and (
                at_boundary or not foot_pedal.enabled or pedal_generation != foot_pedal.generation
            ):
                pause_hands()
            if at_boundary:
                break
            if not foot_pedal.enabled or foot_pedal.generation != pedal_generation:
                busy_wait(1 / fps - (time.perf_counter() - start_loop_t))
                continue

        reset_action = dict(robot_action_to_send)
        if _is_reset_requested_action(action_values):
            reset_action[RESET_REQUEST_KEY] = True
        if _metric_reset_boundary(reset_action, dataset.features if dataset is not None else {}, events):
            if events.get("reset_episode", False):
                break
            busy_wait(1 / fps)
            timestamp = time.perf_counter() - start_episode_t
            continue

        if _is_reset_requested_action(action_values) or _is_reset_requested_action(robot_action_to_send):
            if _is_reset_requested_action(action_values):
                robot_action_to_send = dict(robot_action_to_send)
                robot_action_to_send[RESET_REQUEST_KEY] = True
            _record_standard_reset_motion(
                robot=robot,
                dataset=dataset,
                dataset_features=dataset.features if dataset is not None else {},
                action_values=action_values,
                robot_action_to_send=robot_action_to_send,
                robot_observation_processor=robot_observation_processor,
                fps=fps,
                single_task=single_task,
                display_data=display_data,
                initial_obs_processed=obs_processed,
            )
        else:
            check_camera_health(robot)
            sent_action = _send_recording_action(robot, robot_action_to_send, teleop if policy is None else None)
            if trace_keys:
                hand_trace.append((observation_read_at, glove_read_at, time.perf_counter(),
                                   [float(obs[key]) for key in trace_keys], glove_angles,
                                   [float(sent_action[key]) for key in trace_keys]))
            recorded_frames += 1
            if dataset is not None:
                action_values = command_target_action(action_values, sent_action, dataset.features)
                action_frame = build_dataset_frame(dataset.features, action_values, prefix=ACTION)
                check_camera_health(robot)
                dataset.add_frame({**observation_frame, **action_frame, "task": single_task})
            if display_data:
                log_recording_preview(observation=obs_processed, action=action_values)

        busy_wait(1 / fps - (time.perf_counter() - start_loop_t))
        timestamp = time.perf_counter() - start_episode_t


def _wait_for_next_episode_with_teleop(
    *,
    robot,
    teleop,
    events: dict,
    fps: int,
    teleop_action_processor,
    robot_action_processor,
    robot_observation_processor,
    display_data: bool,
) -> bool:
    moved = False
    logging.info("====== [WAIT] Press Right arrow to start the next episode ======")
    if teleop is None:
        logging.info("[WAIT] No teleop device is connected; waiting for Right arrow without robot control.")
        while not events["stop_recording"]:
            if events["rerecord_episode"]:
                logging.info("[WAIT] Left arrow is ignored while waiting; press Right arrow to continue or Esc to stop.")
                events["rerecord_episode"] = False
                events["exit_early"] = False
            if events["exit_early"]:
                events["exit_early"] = False
                break
            busy_wait(0.05)
        return False

    while not events["stop_recording"]:
        loop_start_t = time.perf_counter()

        if events["rerecord_episode"]:
            logging.info("[WAIT] Left arrow is ignored while waiting; press Right arrow to continue or Esc to stop.")
            events["rerecord_episode"] = False
            events["exit_early"] = False

        if events["exit_early"]:
            events["exit_early"] = False
            break

        obs = robot.get_observation()
        obs_processed = robot_observation_processor(obs)
        action_values = None

        if teleop is not None:
            act = teleop.get_action()
            # A/B also work from the keyboard-driven between-episode wait.
            if _episode_control_boundary(act, events):
                if events.pop("episode_control", None):
                    events["reset_episode"] = False
                    events["rerecord_episode"] = False
                    robot.reset()
                    return False
                busy_wait(1 / fps)
                continue
            action_values = teleop_action_processor((act, obs))
            robot_action_to_send = robot_action_processor((action_values, obs))
            if getattr(robot, "name", None) == "flexiv_wuji_dual_arm" or any(
                key in robot.action_features for key in ("left_gripper_width", "right_gripper_width")
            ):
                events["metric_reset_held"] = _is_reset_requested_action(robot_action_to_send)
                if events["metric_reset_held"]:
                    busy_wait(1 / fps)
                    continue
            _send_recording_action(robot, robot_action_to_send, teleop)
            moved = True

        if display_data and action_values is not None:
            log_recording_preview(observation=obs_processed, action=action_values)

        dt_s = time.perf_counter() - loop_start_t
        busy_wait(1 / fps - dt_s)
    return moved


def _rgb_camera_configs(record_cfg: RecordConfig) -> dict:
    return {
        name: RealSenseCameraConfig(
            serial_number_or_name=str(serial), fps=record_cfg.fps,
            width=record_cfg.cam_width, height=record_cfg.cam_height,
            color_mode=ColorMode.RGB, use_depth=False, rotation=rotation,
        )
        for name, serial, rotation in (
            ("left_wrist_image", record_cfg.left_wrist_cam_serial, Cv2Rotation.NO_ROTATION),
            ("right_wrist_image", record_cfg.right_wrist_cam_serial,
             getattr(record_cfg, "right_wrist_cam_rotation", Cv2Rotation.NO_ROTATION)),
            ("head_image", record_cfg.head_cam_serial, Cv2Rotation.NO_ROTATION),
        )
    }


def _preview_cameras(record_cfg: RecordConfig) -> None:
    configs = _rgb_camera_configs(record_cfg)
    cameras = make_cameras_from_configs(configs)
    try:
        with ExitStack() as stack:
            for name, camera in cameras.items():
                try:
                    camera.connect(warmup=False)
                finally:
                    if camera.is_connected:
                        stack.callback(camera.disconnect)
                camera.async_read(timeout_ms=5000)
                logging.info("[CAM] %s connected (%s)", name, configs[name].serial_number_or_name)
            init_rerun(session_name="Station RGB cameras")
            init_camera_blueprint(cameras)
            while True:
                images = {name: camera.async_read(timeout_ms=1500) for name, camera in cameras.items()}
                log_camera_observations(images)
    except KeyboardInterrupt:
        logging.info("[CAM] Preview closed")


def run_record(record_cfg: RecordConfig):
    print("====== [START] Starting recording ======")
    dataset_name = None
    dataset_root = None
    dataset = None
    created_dataset = False
    recording_started = False
    hand_trace = None
    is_dex = record_cfg.robot_type == "flexiv_wuji_dual_arm"
    robot = None
    teleop = None
    foot_pedal = None
    inputs = ExitStack()
    try:
        pedal_path = getattr(record_cfg, "foot_pedal_device", None)
        if pedal_path is not None:
            foot_pedal = inputs.enter_context(FootPedal(pedal_path))
            logging.info("[PEDAL] Hold Space to record. Left discards, Right saves; both return Home.")

        if record_cfg.dataset_name is not None:
            dataset_name = record_cfg.dataset_name
            data_version = "manual"
        else:
            dataset_name, data_version = generate_dataset_name(record_cfg)
        dataset_root = _resolve_record_dataset_root(
            dataset_name,
            record_cfg.run_mode,
            dataset_root=record_cfg.dataset_root,
        )

        # Check joint offsets
        # if not record_cfg.debug:
        #     check_joint_offsets(record_cfg)        
        
        camera_config = _rgb_camera_configs(record_cfg) if getattr(record_cfg, "cameras_enabled", True) else {}

        # Create teleop config using the new method
        teleop_config = record_cfg.create_teleop_config()
        
        # Create robot configuration dynamically based on robot_type
        robot_config_kwargs = {
            "robot_ip": record_cfg.robot_ip,
            "robot_port": record_cfg.robot_port,
            "cameras": camera_config,
            "debug": record_cfg.debug,
            "use_gripper": record_cfg.use_gripper,
            "gripper_max_open": record_cfg.gripper_max_open,
            "gripper_force": record_cfg.gripper_force,
            "gripper_speed": record_cfg.gripper_speed,
            "close_threshold": record_cfg.close_threshold,
            "gripper_reverse": record_cfg.gripper_reverse,
            "control_mode": record_cfg.control_mode,
            **record_cfg.robot_extra_config,
        }
        resume_info = load_info(dataset_root) if record_cfg.resume else None
        if is_dex and resume_info is not None:
            apply_recorded_wuji_control(robot_config_kwargs, resume_info)
        robot_config = create_robot_config(
            record_cfg.robot_type,
            **robot_config_kwargs,
        )
        if (record_cfg.robot_type == "flexiv_dual_arm"
                or (is_dex and robot_config.arm_control_version == 7)):
            _, _, linear_acc, angular_acc = robot_config.rdk_cartesian_limits
            logging.info(
                "[FLEXIV] controller_response=%s mode=%s alpha=%.3f "
                "linear_acc=%.2f m/s^2 angular_acc=%.2f rad/s^2 command_delay=%.1f ms",
                record_cfg.controller_response or "default",
                record_cfg.run_mode,
                robot_config.cartesian_servo_alpha,
                linear_acc,
                angular_acc,
                robot_config.cartesian_command_delay_ms,
            )

        # Initialize the robot dynamically based on robot_type
        robot = create_robot(record_cfg.robot_type, robot_config)

        # Configure the dataset features
        action_features = hw_to_dataset_features(robot.action_features, "action")
        obs_features = hw_to_dataset_features(robot.observation_features, "observation", use_video=True)
        dataset_features = {**action_features, **obs_features}
        if record_cfg.run_mode == RUN_MODE_MIX:
            # Extend dataset schema for DAgger mixed collection metadata.
            action_feature = dataset_features[ACTION]
            dataset_features["policy_action"] = _clone_action_feature(action_feature)
            dataset_features["expert_action"] = _clone_action_feature(action_feature)
            dataset_features["sent_action"] = _clone_action_feature(action_feature)
            dataset_features["action_source"] = {"dtype": "string", "shape": (1,), "names": None}
            dataset_features["is_expert"] = {"dtype": "bool", "shape": (1,), "names": None}
            dataset_features["intervention_segment_id"] = {
                "dtype": "int64",
                "shape": (1,),
                "names": None,
            }
            dataset_features["frame_role"] = {"dtype": "string", "shape": (1,), "names": None}
            dataset_features["expert_label_complete"] = {
                "dtype": "bool",
                "shape": (1,),
                "names": None,
            }
            dataset_features["expert_action_missing"] = {
                "dtype": "string",
                "shape": (1,),
                "names": None,
            }
            if (
                record_cfg.annotate_success
                or record_cfg.success_policy == SUCCESS_POLICY_RECORDED_IS_SUCCESS
            ):
                dataset_features["success"] = {
                    "dtype": "bool",
                    "shape": (1,),
                    "names": None,
                }
            if record_cfg.success_policy != SUCCESS_POLICY_NONE:
                dataset_features["success_policy"] = {"dtype": "string", "shape": (1,), "names": None}
                dataset_features["success_inferred_from_recorded_episode"] = {
                    "dtype": "bool",
                    "shape": (1,),
                    "names": None,
                }

        if record_cfg.run_mode == RUN_MODE_MIX:
            logging.info("====== [RUN_MIX] Mix mode config ======")
            logging.info(
                "[run_mix] robot_type=%s control_mode=%s fps=%s episode_time=%s reset_time=%s",
                record_cfg.robot_type,
                record_cfg.control_mode,
                record_cfg.fps,
                record_cfg.episode_time_sec,
                record_cfg.reset_time_sec,
            )
            logging.info(
                "[run_mix] policy=%s policy_device=%s pretrained_path=%s",
                type(record_cfg.policy).__name__,
                record_cfg.policy.device,
                record_cfg.policy.pretrained_path,
            )
            logging.info(
                "[run_mix] teleop dual_arm=%s oculus_ip=%s left_scaler=%s left_signs=%s right_scaler=%s right_signs=%s",
                record_cfg.dual_arm,
                getattr(record_cfg, "oculus_ip", "n/a"),
                getattr(record_cfg, "left_pose_scaler", None),
                getattr(record_cfg, "left_channel_signs", None),
                getattr(record_cfg, "right_pose_scaler", None),
                getattr(record_cfg, "right_channel_signs", None),
            )
            logging.info(
                "[run_mix] override detection: movement_eps=%.4f change_eps=%.4f gripper_soft_takeover_eps=%.4f",
                RUN_MIX_MOVEMENT_EPS,
                RUN_MIX_CHANGE_EPS,
                RUN_MIX_GRIPPER_SOFT_TAKEOVER_EPS,
            )
            logging.info(
                "[run_mix] success_policy=%s annotate_success=%s",
                record_cfg.success_policy,
                record_cfg.annotate_success,
            )

        semantics = recording_semantics(dataset_features, robot_config, teleop_config)
        if record_cfg.resume:
            validate_recording_semantics(resume_info, dataset_features, semantics)
            dataset = LeRobotDataset(
                dataset_name,
                root=dataset_root,
            )

            if hasattr(robot, "cameras") and len(robot.cameras) > 0:
                dataset.start_image_writer()
            sanity_check_dataset_robot_compatibility(dataset, robot, record_cfg.fps, dataset_features)
        else:
            # # Create the dataset
            dataset = LeRobotDataset.create(
                repo_id=dataset_name,
                fps=record_cfg.fps,
                features=dataset_features,
                robot_type=robot.name,
                root=dataset_root,
                use_videos=bool(camera_config),
                image_writer_threads=4 if camera_config else 0,
            )
            created_dataset = True
            if semantics:
                dataset.meta.info.update(semantics)
                write_info(dataset.meta.info, dataset.root)
        # Set the episode metadata buffer size to 1, so that each episode is saved immediately
        dataset.meta.metadata_buffer_size = record_cfg.save_meta_period

        if foot_pedal is None:
            _, events = init_keyboard_listener()
        else:
            events = dict(exit_early=False, rerecord_episode=False, stop_recording=False)
        if record_cfg.display and not is_dex:
            init_rerun(session_name="recording")

        # Create processor
        teleop_action_processor, robot_action_processor, robot_observation_processor = make_default_processors()
        preprocessor = None
        postprocessor = None

        # configure the teleop and policy
        if record_cfg.run_mode == RUN_MODE_RECORD:
            logging.info("====== [INFO] Running in teleoperation mode ======")
            teleop = (
                QuestManusTeleop(teleop_config, record_cfg.manus_config)
                if record_cfg.robot_type == "flexiv_wuji_dual_arm"
                else OculusTeleop(teleop_config)
            )
            policy = None
        elif record_cfg.run_mode == RUN_MODE_POLICY:
            logging.info("====== [INFO] Running in policy mode ======")
            policy = make_policy(record_cfg.policy, ds_meta=dataset.meta)
            teleop = None
        elif record_cfg.run_mode == RUN_MODE_MIX:
            logging.info("====== [INFO] Running in mixed mode ======")
            policy = make_policy(record_cfg.policy, ds_meta=dataset.meta)
            teleop = OculusTeleop(teleop_config)
        else:
            raise ValueError(
                f"Unsupported run_mode: {record_cfg.run_mode}. "
                f"Supported: {RUN_MODE_RECORD} | {RUN_MODE_POLICY} | {RUN_MODE_MIX}"
            )
        
        if policy is not None:
            preprocessor, postprocessor = make_pre_post_processors(
                policy_cfg=record_cfg.policy,
                pretrained_path=record_cfg.policy.pretrained_path,
                dataset_stats=rename_stats(dataset.meta.stats, {}),  # 使用空字典作为rename_map
                preprocessor_overrides={
                    "device_processor": {"device": record_cfg.policy.device},
                    "rename_observations_processor": {"rename_map": {}},  # 使用空字典作为rename_map
                },
            )

        if is_dex:
            # Check inputs before acquiring the hardware command paths.
            if teleop is not None:
                teleop.connect()
            elif policy is not None:
                expected = dataset_features[ACTION]["shape"]
                output = policy.config.output_features.get(ACTION)
                if output is None or tuple(output.shape) != tuple(expected):
                    raise ValueError(f"Flexiv+Wuji policy requires action shape {expected}")
            if record_cfg.display:
                logging.info("[STARTUP] Starting Rerun preview")
                init_rerun(session_name="recording")
                init_camera_blueprint(camera_config, show_signals=True)
            logging.info("[STARTUP] Connecting Flexiv arms and Wuji hands")
            robot.connect()
        else:
            robot.connect()
            if teleop is not None:
                teleop.connect()
        loop_robot = ResetHomeOnRequestRobot(robot) if teleop is not None else robot

        episode_idx = 0
        home_at_finish = False
        run_mix_episode_stats: list[dict[str, Any]] = []

        while episode_idx < record_cfg.num_episodes and not events["stop_recording"]:
            events["reset_episode"] = False
            ik_anchor = None
            if record_cfg.robot_type == "flexiv_wuji_dual_arm":
                initial_q = robot.rebase_action_origin()
                if not record_cfg.debug:
                    ik_anchor = {
                        "initial_q_rad": initial_q,
                        "reference_q_rad": robot.get_ik_reference_joints(),
                    }
            if foot_pedal is not None:
                foot_pedal.require_release()
                logging.info("[PEDAL] Episode %d ready. Press and hold Space to record.", episode_idx + 1)
            else:
                logging.info(f"====== [RECORD] Recording episode {episode_idx + 1} of {record_cfg.num_episodes} ======")
            recording_started = True
            if record_cfg.run_mode == RUN_MODE_MIX:
                mix_stats = run_mix_record_loop(
                    robot=loop_robot,
                    teleop=teleop,
                    policy=policy,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    dataset=dataset,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    events=events,
                    fps=record_cfg.fps,
                    control_time_s=record_cfg.episode_time_sec,
                    single_task=record_cfg.task_description,
                    display_data=record_cfg.display,
                    success_policy=record_cfg.success_policy,
                )
                mix_stats["episode_index"] = episode_idx
                logging.info(
                    "[run_mix] policy_exec_steps=%d expert_exec_steps=%d saved_steps=%d "
                    "expert_frame_ratio=%.4f interventions=%d complete_expert_labels=%d",
                    mix_stats["policy_exec_steps"],
                    mix_stats["expert_exec_steps"],
                    mix_stats["saved_steps"],
                    mix_stats["expert_frame_ratio"],
                    mix_stats["intervention_count"],
                    mix_stats["complete_expert_label_steps"],
                )
            else:
                if is_dex and record_cfg.run_mode == RUN_MODE_RECORD and not record_cfg.debug:
                    hand_trace = deque(maxlen=max(1, round(45 * record_cfg.fps)))
                record_loop_with_recorded_resets(
                    robot=robot,
                    events=events,
                    fps=record_cfg.fps,
                    teleop=teleop,
                    policy=policy,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    dataset=dataset,
                    control_time_s=record_cfg.episode_time_sec,
                    single_task=record_cfg.task_description,
                    display_data=record_cfg.display,
                    foot_pedal=foot_pedal,
                    hand_trace=hand_trace,
                )

            if dataset.episode_buffer is not None and dataset.episode_buffer.get("size", 0) > 0:
                home_at_finish = False
            reset_boundary = bool(events.pop("reset_episode", False))
            episode_control = events.pop("episode_control", None)
            saved_episode = False
            rerecord_requested = bool(events["rerecord_episode"])
            if rerecord_requested:
                logging.info("Re-recording episode requested: discard current episode and enter reset state.")
                events["rerecord_episode"] = False
                # Left arrow also sets exit_early=True. Clear it here so reset phase does not exit immediately.
                events["exit_early"] = False
                if dataset.episode_buffer is not None:
                    dataset.clear_episode_buffer()
            elif record_cfg.run_mode == RUN_MODE_MIX:
                has_recorded_frames = (
                    dataset.episode_buffer is not None and dataset.episode_buffer.get("size", 0) > 0
                )
                if has_recorded_frames:
                    if reset_boundary and episode_control != "save":
                        _set_episode_success_annotation(
                            dataset, success=False, success_policy=record_cfg.success_policy,
                            inferred_from_recorded_episode=False,
                        )
                        mix_stats["success"] = False
                        mix_stats["success_policy"] = record_cfg.success_policy
                        mix_stats["success_inferred_from_recorded_episode"] = False
                    elif (
                        record_cfg.success_policy == SUCCESS_POLICY_EXPLICIT
                        and record_cfg.annotate_success
                    ):
                        success = _prompt_episode_success(
                            record_cfg.success_prompt,
                            default=record_cfg.default_success,
                        )
                        _set_episode_success_annotation(
                            dataset,
                            success=success,
                            success_policy=record_cfg.success_policy,
                            inferred_from_recorded_episode=False,
                        )
                        mix_stats["success"] = success
                        mix_stats["success_policy"] = record_cfg.success_policy
                        mix_stats["success_inferred_from_recorded_episode"] = False
                        logging.info("[run_mix] episode %d success=%s", episode_idx + 1, success)
                    elif record_cfg.success_policy == SUCCESS_POLICY_RECORDED_IS_SUCCESS:
                        _set_episode_success_annotation(
                            dataset,
                            success=True,
                            success_policy=record_cfg.success_policy,
                            inferred_from_recorded_episode=True,
                        )
                        mix_stats["success"] = True
                        mix_stats["success_policy"] = record_cfg.success_policy
                        mix_stats["success_inferred_from_recorded_episode"] = True
                        logging.info(
                            "[run_mix] episode %d success=True inferred from saved recorded episode",
                            episode_idx + 1,
                        )
                    elif record_cfg.success_policy == SUCCESS_POLICY_ALLOW_MISSING_FOR_SMOKE:
                        _set_episode_success_annotation(
                            dataset,
                            success=None,
                            success_policy=record_cfg.success_policy,
                            inferred_from_recorded_episode=False,
                        )
                        mix_stats["success_policy"] = record_cfg.success_policy
                    _save_camera_checked_episode(robot, dataset)
                    saved_episode = True
                else:
                    logging.warning(
                        "[run_mix] episode %d has no recorded frames; skip saving this episode.",
                        episode_idx + 1,
                    )
            elif dataset.episode_buffer is not None and dataset.episode_buffer.get("size", 0) > 0:
                episode_metadata = {"ik_anchor": ik_anchor} if ik_anchor is not None else {}
                _save_camera_checked_episode(robot, dataset, **episode_metadata)
                saved_episode = True

            if saved_episode:
                if record_cfg.run_mode == RUN_MODE_MIX:
                    run_mix_episode_stats.append(mix_stats)
                episode_idx += 1
            more_episodes = episode_idx < record_cfg.num_episodes and not events["stop_recording"]
            # Save the nonempty segment before moving home; no return trajectory is recorded.
            if reset_boundary or (more_episodes and (saved_episode or rerecord_requested)):
                logging.info("====== [RESET] Resetting robot to home ======")
                robot.reset()
                home_at_finish = True
            if more_episodes and episode_control is None and foot_pedal is None:
                moved_while_waiting = _wait_for_next_episode_with_teleop(
                    robot=robot,
                    teleop=teleop,
                    events=events,
                    fps=record_cfg.fps,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    display_data=record_cfg.display,
                )
                # Waiting permits manual motion; do not assume the robot is still home.
                home_at_finish = home_at_finish and not moved_while_waiting

        # Clean up
        logging.info("Stop recording")

        # Reset robot to home position at the end (same intent as pressing A in teleop).
        if record_cfg.reset_on_finish and not home_at_finish:
            try:
                robot.reset()
            except Exception as reset_err:
                logging.warning(f"[WARNING] reset_on_finish failed: {reset_err}")

        # Nero disconnect closes the RPC transport without stopping the arms.
        if record_cfg.robot_type == "flexiv_wuji_dual_arm" or record_cfg.disconnect_on_finish:
            robot.disconnect()
        else:
            logging.info("[INFO] Skip robot.disconnect() to avoid stop/e-stop at session end.")

        if teleop is not None:
            teleop.disconnect()
        dataset.finalize()

        update_dataset_info(record_cfg, dataset_name, data_version)
        if record_cfg.push_to_hub:
            dataset.push_to_hub()

        result = {
            "dataset_name": dataset_name,
            "dataset_root": str(dataset_root),
            "data_version": data_version,
        }
        if record_cfg.run_mode == RUN_MODE_MIX:
            total_expert = sum(s["expert_exec_steps"] for s in run_mix_episode_stats)
            total_policy = sum(s["policy_exec_steps"] for s in run_mix_episode_stats)
            result["run_mix_stats"] = {
                "episodes": run_mix_episode_stats,
                "expert_frame_ratio": total_expert / max(1, total_expert + total_policy),
                "expert_episode_count": sum(
                    1 for s in run_mix_episode_stats if s["intervention_count"] > 0
                ),
                "intervention_count": sum(s["intervention_count"] for s in run_mix_episode_stats),
                "saved_steps": sum(s["saved_steps"] for s in run_mix_episode_stats),
                "complete_expert_label_steps": sum(
                    s["complete_expert_label_steps"] for s in run_mix_episode_stats
                ),
            }
        return result

    except Exception as e:
        logging.error("====== [ERROR] %s ======", e)
        camera_failure = isinstance(e, CameraStreamError)
        if camera_failure:
            _discard_camera_failed_episode(dataset)
        if robot is not None:
            try:
                robot.disconnect()
            except Exception as cleanup_err:  # noqa: BLE001
                logging.warning("[CLEANUP] robot.disconnect failed: %s", cleanup_err)
        if teleop is not None:
            try:
                teleop.disconnect()
            except Exception as cleanup_err:  # noqa: BLE001
                logging.warning("[CLEANUP] teleop.disconnect failed: %s", cleanup_err)
        if hand_trace:
            try:
                path = _save_wuji_failure_trace(hand_trace, str(e), Path.home() / ".wuji" / "logs")
                logging.error("[WUJI] Last %d hand commands and feedback saved to %s", len(hand_trace), path)
            except Exception as trace_err:
                logging.warning("[WUJI] Could not save hand command trace: %s", trace_err)
        if dataset is not None:
            try:
                dataset.finalize()
            except Exception as cleanup_err:  # noqa: BLE001
                logging.warning("[CLEANUP] dataset.finalize failed: %s", cleanup_err)
        dataset_path = dataset_root if dataset_root is not None else Path(HF_LEROBOT_HOME) / str(dataset_name)
        if created_dataset and not camera_failure:
            if foot_pedal is not None:
                logging.warning("[KEEP] Dataset folder retained at %s", dataset_path)
            elif is_dex and not recording_started:
                logging.error("[STARTUP] Recording never started. Dataset folder retained at %s", dataset_path)
            else:
                _cleanup_unsaved_dataset(dataset, dataset_path)
        elif camera_failure:
            logging.error(
                "[CAMERA] Recording aborted. Previously saved episodes retained in %s. "
                "Fix the camera connection before restarting.", dataset_path,
            )
        sys.exit(1)

    except KeyboardInterrupt:
        logging.info("\n====== [INFO] Ctrl+C detected, cleaning up incomplete dataset... ======")
        if robot is not None:
            try:
                robot.disconnect()
            except Exception as cleanup_err:  # noqa: BLE001
                logging.warning("[CLEANUP] robot.disconnect failed: %s", cleanup_err)
        if teleop is not None:
            try:
                teleop.disconnect()
            except Exception as cleanup_err:  # noqa: BLE001
                logging.warning("[CLEANUP] teleop.disconnect failed: %s", cleanup_err)
        if dataset is not None:
            try:
                dataset.finalize()
            except Exception as cleanup_err:  # noqa: BLE001
                logging.warning("[CLEANUP] dataset.finalize failed: %s", cleanup_err)
        dataset_path = dataset_root if dataset_root is not None else Path(HF_LEROBOT_HOME) / str(dataset_name)
        if created_dataset:
            if foot_pedal is not None:
                logging.warning("[KEEP] Dataset folder retained at %s", dataset_path)
            else:
                _cleanup_unsaved_dataset(dataset, dataset_path)
        sys.exit(1)
    finally:
        inputs.close()


def _load_record_cfg_yaml(cfg_path: Path, **selection) -> Dict[str, Any]:
    cfg = load_session_config(cfg_path, **selection)
    if not isinstance(cfg, dict) or "record" not in cfg:
        raise ValueError(f"Record config must contain a top-level `record` mapping: {cfg_path}")
    return cfg


def dry_run_policy_config(cfg_path: Path, **selection) -> RecordConfig:
    scripts_dir = _default_scripts_dir()
    project_root = _default_project_root()
    cfg = _load_record_cfg_yaml(cfg_path, **selection)
    record_cfg = RecordConfig(
        cfg["record"],
        scripts_dir=scripts_dir,
        project_root=project_root,
        config_source_name=str(cfg_path),
        force_policy_config=True,
    )
    logging.info("====== [POLICY CONFIG DRY-RUN] OK ======")
    logging.info("policy.type: %s", record_cfg.policy_type)
    logging.info("policy.config_path: %s", record_cfg.policy_config_path)
    logging.info("policy.config_class: %s", type(record_cfg.policy).__name__)
    logging.info("policy.device: %s", record_cfg.policy.device)
    logging.info("policy.pretrained_path: %s", record_cfg.policy.pretrained_path)
    return record_cfg


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Record LeRobot dual-arm data.")
    add_selection_arguments(parser)
    parser.add_argument("--repo-id", help="Dataset namespace/task, optionally containing {robot_type}.")
    preview = parser.add_mutually_exclusive_group()
    preview.add_argument("--dry-run", action="store_true", help="Validate and show the selected config without connecting hardware.")
    preview.add_argument("--preview-cameras", action="store_true",
                         help="Show the three RGB cameras in Rerun until Ctrl+C, without connecting robot actuators.")
    parser.add_argument(
        "--config",
        "--config-path",
        dest="config_path",
        type=Path,
        default=_default_record_cfg_path(),
        help="Path to record_cfg.yaml.",
    )
    parser.add_argument(
        "--dry-run-policy-config",
        action="store_true",
        help="Load record_cfg.yaml and the referenced policy yaml, build the policy config, then exit.",
    )
    parser.add_argument(
        "--self-test-policy-config",
        action="store_true",
        help="Run minimal in-process checks for the policy config loader, then exit.",
    )
    args = parser.parse_args(argv)
    selection = dict(robot_type=args.robot_type, station_path=args.station_config,
                     use_station=not args.no_station_config)

    if args.self_test_policy_config:
        self_test_policy_config_loader()
        return

    if args.dry_run_policy_config:
        dry_run_policy_config(args.config_path, **selection)
        return

    scripts_dir = _default_scripts_dir()
    project_root = _default_project_root()
    cfg = _load_record_cfg_yaml(args.config_path, **selection)
    if args.repo_id:
        cfg["record"]["repo_id"] = args.repo_id
    record_cfg = RecordConfig(
        cfg["record"],
        scripts_dir=scripts_dir,
        project_root=project_root,
        config_source_name=str(args.config_path),
    )
    if args.preview_cameras:
        _preview_cameras(record_cfg)
        return
    if args.dry_run:
        from robots.dual_arm_schema import action_feature_names, observation_state_feature_names
        from robots.physical_alignment import EMBODIMENT_IDS, physical_metadata
        alignment = None
        action_names = action_feature_names(use_gripper=record_cfg.use_gripper)
        state_names = observation_state_feature_names(use_gripper=record_cfg.use_gripper)
        if record_cfg.robot_type == "flexiv_wuji_dual_arm":
            config = create_robot_config(
                record_cfg.robot_type, **{"debug": record_cfg.debug, **record_cfg.robot_extra_config},
            )
            adapter = create_robot(record_cfg.robot_type, config)
            action_names = list(adapter.action_features)
            state_names = list(adapter.observation_features)
            alignment = recording_semantics(
                {"action": {"names": action_names}}, config, record_cfg.create_teleop_config(),
            )
        elif record_cfg.robot_type in EMBODIMENT_IDS:
            alignment = physical_metadata(create_robot_config(
                record_cfg.robot_type, use_gripper=record_cfg.use_gripper,
                gripper_max_open=record_cfg.gripper_max_open,
                gripper_force=record_cfg.gripper_force, gripper_speed=record_cfg.gripper_speed,
                gripper_reverse=record_cfg.gripper_reverse, **record_cfg.robot_extra_config,
            ))
        print(json.dumps({
            "robot_type": record_cfg.robot_type, "repo_id": record_cfg.repo_id,
            "run_mode": record_cfg.run_mode, "fps": record_cfg.fps,
            "robot_ip": record_cfg.robot_ip, "robot_port": record_cfg.robot_port,
            "robot": record_cfg.robot_extra_config,
            "cameras_enabled": record_cfg.cameras_enabled,
            "rerun_display": record_cfg.display,
            "cameras": {"left_wrist": record_cfg.left_wrist_cam_serial,
                        "right_wrist": record_cfg.right_wrist_cam_serial,
                        "head": record_cfg.head_cam_serial},
            "quest_processing": record_cfg.create_teleop_config().processing_metadata(),
            "foot_pedal_device": str(record_cfg.foot_pedal_device) if record_cfg.foot_pedal_device else None,
            "quest_requires_grip": record_cfg.create_teleop_config().require_grip,
            "physical_alignment": alignment,
            "action_names": action_names,
            "observation_state_names": state_names,
        }, indent=2, ensure_ascii=False))
        return
    run_record(record_cfg)

if __name__ == "__main__":
    main()
