"""
Configuration for the ROS2 dual-Franka + Robotiq robot.

The LeRobot process talks to a ZeroRPC server. The server owns the ROS2 node
and the exp_env_interact DualFrankaRobotiqEnv instance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.robots.config import RobotConfig


@RobotConfig.register_subclass("franka_dual_arm")
@dataclass
class FrankaDualArmConfig(RobotConfig):
    """Configuration for dual Franka arms with two Robotiq 2F-85 grippers."""

    name: str = "franka_dual_arm"

    # Unified ZeroRPC endpoint. The server controls both arms and both grippers.
    robot_ip: str = "127.0.0.1"
    robot_port: int = 4242
    rpc_timeout_sec: float = 30.0

    # Compatibility fields used by the generic recording config parser.
    gripper_ip: str = "127.0.0.1"
    gripper_port: int = 4242

    use_gripper: bool = True
    gripper_min_width: float = 0.0
    gripper_max_open: float = 0.085
    gripper_feedback_width_tolerance_m: float = 0.002
    gripper_force: float = 10.0
    gripper_speed: float = 0.1
    gripper_reverse: bool = False
    close_threshold: float = 0.5
    open_grippers_on_connect: bool = False
    reset_opens_grippers: bool = True
    reset_go_home: bool = True
    go_home_duration_sec: float | None = None
    go_home_rate_hz: float | None = None

    control_mode: str = "oculus"
    # Public LeRobot feature contract. X-embodiment is the default shared by
    # all supported dual-arm adapters; legacy modes remain load-only options.
    schema_mode: str = "x_embodiment"
    # Declares the upstream RPC frame; poses are already transformed there.
    # This adapter must not apply a second base-to-world transform.
    observation_pose_frame: str = "world"
    physical_calibration: dict = field(default_factory=dict)
    debug: bool = True

    num_joints_per_arm: int = 7
    max_joint_velocity: float = 2.0
    max_ee_velocity: float = 0.5
    max_joint_delta: float = 0.3
    # None disables wrapper-side action clipping. Keep controller/server-side
    # safety limits separate so recorded actions match what this wrapper sends.
    max_cartesian_delta: float | None = None
    max_rotation_delta: float | None = None

    # Optional JSONL recorder for debugging teleop action/state timing.
    action_state_log_enabled: bool = False
    action_state_log_dir: str = "logs/franka_action_state"
    action_state_log_every_n: int = 1
    action_state_log_raw_rpc: bool = False

    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    camera_frame_timeout_sec: float = 0.5
