import argparse
import json
import yaml
from pathlib import Path
from typing import Dict, Any
from robots import (
    SUPPORTED_ROBOTS,
    create_robot_config,
    create_robot,
)
from robots.dual_flexiv_wuji.config_flexiv_wuji import HOME_LIFT_HEIGHT_M, HOME_LIFT_SPEED_M_S
import logging
from scripts.core.robot_selection import (
    ROBOT_DETAIL_CONFIG_FILES, ROBOT_CONFIG_DIR, add_selection_arguments, load_selected_robot,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")


def _default_scripts_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_record_cfg_path() -> Path:
    return _default_scripts_dir() / "config" / "record_cfg.yaml"


def _apply_reset_runtime_overrides(robot_type: str, robot_cfg: Dict[str, Any]) -> None:
    if robot_type != "flexiv_dual_arm":
        return

    robot_cfg["stop_grippers_on_disconnect"] = False
    if robot_cfg.get("go_home_on_connect", False):
        robot_cfg["go_home_on_connect"] = False
        logging.info("[FLEXIV] robot-reset skips go_home_on_connect; reset() will home arms and grippers.")
    logging.info(
        "[FLEXIV] robot-reset gripper config: min_width=%s max_open=%s "
        "speed=%s home_uses=max_open init_timeout=%s init_settle=%s "
        "command_epsilon=%s",
        robot_cfg.get("gripper_min_width"),
        robot_cfg.get("gripper_max_open"),
        robot_cfg.get("gripper_speed"),
        robot_cfg.get("gripper_init_timeout_sec"),
        robot_cfg.get("gripper_init_settle_sec"),
        robot_cfg.get("gripper_command_epsilon"),
    )

    if robot_cfg.get("use_cartesian_servo_thread", False):
        robot_cfg["use_cartesian_servo_thread"] = False
        logging.info("[FLEXIV] robot-reset disables the Cartesian servo thread for one-shot reset.")

    if robot_cfg.get("switch_cartesian_mode_on_connect", True):
        robot_cfg["zero_ft_sensor_on_connect"] = True
        logging.warning(
            "[FLEXIV] robot-reset will run ZeroFTSensor before switching to "
            "NRT_CARTESIAN_MOTION_FORCE. Make sure both arms/tools are not touching anything."
        )


def _load_robot_cfg_from_das(robot_type: str) -> Dict[str, Any]:
    config_name = ROBOT_DETAIL_CONFIG_FILES.get(robot_type)
    if config_name is None:
        raise ValueError(
            "No robot config mapping is defined for robot_type="
            f"{robot_type!r}. Add record.robot or extend ROBOT_DETAIL_CONFIG_FILES."
        )
    das_config_path = _default_scripts_dir() / ROBOT_CONFIG_DIR / config_name
    with open(das_config_path, "r") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f"Robot config must be a mapping: {das_config_path}")
    detail_cfg = loaded.get("record", loaded)
    if not isinstance(detail_cfg, dict) or "robot" not in detail_cfg:
        raise ValueError(f"Robot config must contain a `robot` mapping: {das_config_path}")
    return dict(detail_cfg["robot"])


def _load_record_cfg_yaml(cfg_path: Path) -> Dict[str, Any]:
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or "record" not in cfg:
        raise ValueError(f"Reset config must contain a top-level `record` mapping: {cfg_path}")
    return cfg


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Reset a configured robot to its home position.")
    add_selection_arguments(parser)
    parser.add_argument(
        "--config",
        "--config-path",
        dest="config_path",
        type=Path,
        default=_default_record_cfg_path(),
        help="Path to record_cfg.yaml.",
    )
    home = parser.add_mutually_exclusive_group()
    home.add_argument("--go-home", action="store_true",
                      help="Move both Flexiv arms and both Wuji hands to Home together.")
    home.add_argument("--arms-home", action="store_true",
                      help="Move the two Flexiv arms to Home together.")
    home.add_argument("--hands-home", action="store_true",
                      help="Move only the two Wuji Hand 2 hands to their configured joint Home.")
    parser.add_argument("--dry-run", action="store_true", help="Print the configured target without connecting.")
    args = parser.parse_args(argv)
    robot_type, robot_cfg = load_selected_robot(
        args.config_path, robot_type=args.robot_type, station_path=args.station_config,
        use_station=not args.no_station_config,
    )
    dex = robot_type == "flexiv_wuji_dual_arm"
    if (args.go_home or args.arms_home or args.hands_home) and not dex:
        parser.error("--go-home, --arms-home and --hands-home are for the Flexiv+Wuji station")
    robot_cfg["debug"] = False
    if dex:
        robot_cfg["reset_go_home"] = True

    if args.dry_run:
        action = "hands_home" if args.hands_home else "arms_home" if args.arms_home else "home"
        summary = {"robot_type": robot_type, "action": action}
        if not dex:
            summary.update(
                left_home_joints_rad=robot_cfg.get("left_home_joints"),
                right_home_joints_rad=robot_cfg.get("right_home_joints"),
            )
        else:
            config = create_robot_config(robot_type, **robot_cfg)
            summary.update(left_tool_name=config.left_tool_name, right_tool_name=config.right_tool_name)
            if not args.hands_home:
                summary.update(
                    left_home_joints_rad=config.left_home_joints,
                    right_home_joints_rad=config.right_home_joints,
                    home_lift_height_m=HOME_LIFT_HEIGHT_M,
                    home_lift_speed_m_s=HOME_LIFT_SPEED_M_S,
                    home_joint_max_vel=config.home_joint_max_vel,
                    home_joint_max_acc=config.home_joint_max_acc,
                )
            if not args.arms_home:
                summary.update(
                    left_hand_home_joints_rad=config.left_hand_home_joints,
                    right_hand_home_joints_rad=config.right_hand_home_joints,
                    hand_publish_fps=config.hand_publish_fps,
                    hand_home_speed_rad_s=config.hand_home_speed_rad_s,
                    hand_home_tolerance_rad=config.hand_home_tolerance_rad,
                )
        print(json.dumps(summary, indent=2))
        return

    _apply_reset_runtime_overrides(robot_type, robot_cfg)
    robot_config = create_robot_config(robot_type=robot_type, **robot_cfg)
    robot = create_robot(robot_type, robot_config)
    try:
        if args.hands_home:
            robot.go_hands_home()
        elif args.arms_home:
            robot.connect_arms_only()
            robot.go_home()
        else:
            robot.connect()
            if args.go_home:
                robot.go_home()
            else:
                robot.reset()
        logging.info("Robot reset completed successfully.")
    finally:
        disconnect = getattr(robot, "disconnect", None)
        if callable(disconnect):
            try:
                disconnect()
            except Exception as exc:  # noqa: BLE001
                logging.warning("Robot disconnect failed during reset shutdown: %s", exc)

if __name__ == "__main__":
    main()
