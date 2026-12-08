"""Configuration for the Flexiv and Wuji Hand 2 station."""

from dataclasses import dataclass, field
from ipaddress import IPv4Address
import math

from lerobot.robots.config import RobotConfig

from robots.dual_flexiv_rizon4s.config_flexiv import FlexivDualArmConfig

from .wuji_hand import JOINT_COUNT, checked_joint_positions


NATIVE_ARM_CONTROL_VERSION = 7
CARTESIAN_TELEOP_FIELDS = (
    "use_cartesian_servo_thread", "send_arms_parallel", "cartesian_servo_hz", "cartesian_servo_alpha",
    "max_cartesian_delta", "max_rotation_delta", "cartesian_max_linear_vel", "cartesian_max_angular_vel",
    "cartesian_max_linear_acc", "cartesian_max_angular_acc", "cartesian_acceleration_scale",
    "cartesian_command_delay_ms", "cartesian_velocity_feedforward_scale",
    "cartesian_impedance_stiffness_scale", "cartesian_impedance_damping_ratio",
)


def apply_recorded_wuji_control(options: dict, dataset_info: dict) -> int:
    """Restore recorded hand timing and native Cartesian response, if present."""
    control = dataset_info.get("dex_arm_control")
    if not isinstance(control, dict):
        raise ValueError("Missing Flexiv+Wuji dataset control metadata")
    version = control.get("version")
    if type(version) is not int or not 1 <= version <= NATIVE_ARM_CONTROL_VERSION:
        raise ValueError(f"Unknown Flexiv+Wuji dataset arm control version {version!r}")
    transition = dataset_info.get("dex_hand_semantics", {}).get("jump_transition")
    if transition is None:
        options["hand_jump_threshold_rad"] = None
    else:
        options["hand_jump_threshold_rad"] = transition["threshold_rad"]
        options["hand_jump_duration_sec"] = transition["duration_sec"]
        options["hand_publish_fps"] = transition["publish_hz"]
    if version == NATIVE_ARM_CONTROL_VERSION:
        response = control.get("cartesian_response")
        if not isinstance(response, dict) or set(response) != set(CARTESIAN_TELEOP_FIELDS):
            raise ValueError("Missing Flexiv+Wuji Cartesian response settings in dataset metadata")
        if response["use_cartesian_servo_thread"] is not True:
            raise ValueError("Recorded Flexiv+Wuji Cartesian response requires the Cartesian servo thread")
        options.update(response)
    else:
        options["use_cartesian_servo_thread"] = True
    for key in ("joint_impedance_stiffness_scale", "joint_impedance_damping_ratio"):
        if key not in control:
            raise ValueError(f"Missing Flexiv+Wuji control field {key}")
        options[key] = control[key]
    return version


@RobotConfig.register_subclass("flexiv_wuji_dual_arm")
@dataclass
class FlexivWujiDualArmConfig(FlexivDualArmConfig):
    """World frame at the base midpoint, with +X forward, +Y left, and +Z up."""

    name: str = "flexiv_wuji_dual_arm"
    left_robot_sn: str = "Rizon4s-063334"
    right_robot_sn: str = "Rizon4s-063425"
    left_tool_name: str = "wuji_rs"
    right_tool_name: str = "wuji_rs"
    network_interface_whitelist: list[str] = field(default_factory=lambda: ["192.168.2.33"])
    left_hand_address: str = "192.168.2.211"
    right_hand_address: str = "192.168.2.212"
    left_hand_serial: str = "WH2JA01260810003"
    right_hand_serial: str = "WH2KA01260904021"
    hand_command_fps: float = 30.0
    hand_publish_fps: float = 200.0
    hand_jump_threshold_rad: float | None = None
    hand_jump_duration_sec: float = 0.20
    hand_control_mode: str = "position"
    left_hand_home_joints: list[float] = field(default_factory=lambda: [0.0] * JOINT_COUNT)
    right_hand_home_joints: list[float] = field(default_factory=lambda: [0.0] * JOINT_COUNT)
    hand_home_speed_rad_s: float = 0.36
    hand_home_tolerance_rad: float = 0.05
    hand_home_timeout_sec: float = 15.0
    ft_zero_timeout_sec: float = 15.0

    arm_control_version: int = NATIVE_ARM_CONTROL_VERSION
    joint_impedance_stiffness_scale: float = 0.5
    joint_impedance_damping_ratio: float = 0.7
    home_joint_max_vel: float = 0.30
    home_joint_max_acc: float = 2.0

    use_gripper: bool = False
    debug: bool = True
    switch_tool_on_connect: bool = False
    switch_cartesian_mode_on_connect: bool = False
    use_cartesian_servo_thread: bool = True
    clear_fault_on_connect: bool = False
    reset_go_home: bool = True
    observation_pose_frame: str = "world"
    # RDK can report mounting-compensated world axes, with its origin still at each base.
    rdk_world_aligned_with_station: bool = False
    left_base_pose_in_world: list[float] = field(
        default_factory=lambda: [0.0, 0.30, 0.0, 1.0, 0.0, 0.0, 0.0]
    )
    right_base_pose_in_world: list[float] = field(
        default_factory=lambda: [0.0, -0.30, 0.0, 1.0, 0.0, 0.0, 0.0]
    )

    max_cartesian_delta: float | None = 0.02
    max_rotation_delta: float | None = 0.04

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.rdk_world_aligned_with_station) is not bool:
            raise ValueError("rdk_world_aligned_with_station must be a boolean.")
        if self.use_gripper:
            raise ValueError("Flexiv+Wuji uses 20 hand joints per side. Set use_gripper: false.")
        if self.go_home_on_connect:
            raise ValueError("Flexiv+Wuji establishes its reference on connect. Request Home through reset.")
        if self.switch_cartesian_mode_on_connect:
            raise ValueError("Flexiv+Wuji configures its Cartesian mode after checking joint feedback.")
        if self.num_joints_per_arm != 7:
            raise ValueError("Flexiv+Wuji requires seven joints per arm.")
        if type(self.arm_control_version) is not int or self.arm_control_version != NATIVE_ARM_CONTROL_VERSION:
            raise ValueError(f"Flexiv+Wuji only supports native arm_control_version {NATIVE_ARM_CONTROL_VERSION}.")
        for name in ("left_home_joints", "right_home_joints"):
            values = getattr(self, name)
            if values and (len(values) != 7 or not all(math.isfinite(x) for x in values)):
                raise ValueError(f"{name} must contain seven finite joint angles.")
        # Match the shared gripper arm input envelope when no override is supplied.
        if self.max_cartesian_delta is None:
            self.max_cartesian_delta = 0.02
        if self.max_rotation_delta is None:
            self.max_rotation_delta = 0.04
        if not 0 < self.joint_impedance_stiffness_scale <= 1:
            raise ValueError("joint_impedance_stiffness_scale must be in (0, 1].")
        if not 0.3 <= self.joint_impedance_damping_ratio <= 0.8:
            raise ValueError("joint_impedance_damping_ratio must be in [0.3, 0.8].")
        if self.observation_pose_frame != "world":
            raise ValueError("Flexiv+Wuji requires the common world observation frame.")
        if self.left_robot_sn == self.right_robot_sn:
            raise ValueError("The left and right Flexiv arms must have distinct serial numbers.")
        left_ip = IPv4Address(self.left_hand_address)
        right_ip = IPv4Address(self.right_hand_address)
        if left_ip == right_ip:
            raise ValueError("The left and right Wuji hands must have distinct IPv4 addresses.")
        if self.left_hand_serial and self.left_hand_serial == self.right_hand_serial:
            raise ValueError("The left and right Wuji hands must have distinct serial numbers.")
        for name in (
            "max_cartesian_delta", "max_rotation_delta", "hand_jump_threshold_rad",
        ):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite.")
        for name in (
            "hand_command_fps", "hand_publish_fps", "hand_jump_duration_sec", "ft_zero_timeout_sec",
            "hand_home_speed_rad_s", "hand_home_tolerance_rad", "hand_home_timeout_sec",
            "home_joint_max_vel", "home_joint_max_acc", "home_joint_tolerance",
            "home_joint_timeout_sec",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        for side in ("left", "right"):
            try:
                checked_joint_positions(getattr(self, f"{side}_hand_home_joints"))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid {side}_hand_home_joints: {exc}") from exc
