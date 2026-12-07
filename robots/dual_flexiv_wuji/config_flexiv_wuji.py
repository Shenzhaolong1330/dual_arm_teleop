"""Configuration for the Flexiv and Wuji Hand 2 station."""

from dataclasses import dataclass, field
from ipaddress import IPv4Address
import math

from lerobot.robots.config import RobotConfig

from robots.dual_flexiv_rizon4s.config_flexiv import FlexivDualArmConfig

from .wuji_hand import JOINT_COUNT, checked_joint_positions


HOME_LIFT_HEIGHT_M = 0.20
HOME_LIFT_SPEED_M_S = 0.10
# Live joint commands are guarded even when replay uses an older IK version.
TELEOP_MAX_JOINT_STEP_RAD = 0.015
TELEOP_MAX_TARGET_LEAD_RAD = 0.04
TELEOP_MAX_JOINT_VELOCITY_RAD_S = 0.35
TELEOP_MAX_JOINT_ACCELERATION_RAD_S2 = 0.6


def apply_recorded_wuji_control(options: dict, dataset_info: dict) -> None:
    """Use the arm solver and step limits from the recording."""
    control = dataset_info.get("dex_arm_control")
    if not isinstance(control, dict):
        raise ValueError("Missing Flexiv+Wuji dataset control metadata")
    version = control.get("version")
    options["arm_control_version"] = version
    if version in (4, 5):
        key = "ik_home_nullspace_max_step_rad"
        if key not in control:
            raise ValueError(f"Missing Flexiv+Wuji control field {key}")
        options[key] = control[key]
    if version == 5:
        for field, key in (("max_cartesian_delta", "max_cartesian_delta_m"),
                           ("max_rotation_delta", "max_rotation_delta_rad")):
            if key not in control:
                raise ValueError(f"Missing Flexiv+Wuji control field {key}")
            options[field] = control[key]
    if version in (1, 2):
        for recorded_key, field_name in (
            ("ik_joint_window_rad", "ik_joint_window_rad"),
            ("ik_max_joint_step_rad", "ik_max_joint_step_rad"),
            ("joint_max_velocity_rad_s", "joint_max_velocity_rad_s"),
            ("joint_max_acceleration_rad_s2", "joint_max_acceleration_rad_s2"),
            ("max_cartesian_delta_m", "max_cartesian_delta"),
            ("max_rotation_delta_rad", "max_rotation_delta"),
        ):
            if recorded_key not in control:
                raise ValueError(f"Missing legacy Flexiv+Wuji control field {recorded_key}")
            options[field_name] = control[recorded_key]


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
    hand_control_mode: str = "position"
    left_hand_home_joints: list[float] = field(default_factory=lambda: [0.0] * JOINT_COUNT)
    right_hand_home_joints: list[float] = field(default_factory=lambda: [0.0] * JOINT_COUNT)
    hand_home_speed_rad_s: float = 0.60
    hand_home_tolerance_rad: float = 0.05
    hand_home_timeout_sec: float = 15.0
    ft_zero_timeout_sec: float = 15.0

    # All radians. References are optional recorded overrides used for replay.
    arm_control_version: int = 5
    left_ik_reference_joints: list[float] | None = None
    right_ik_reference_joints: list[float] | None = None
    ik_joint_window_rad: float | list[float] | None = None
    ik_max_joint_step_rad: float | None = None
    ik_previous_weight: float = 0.02
    ik_reference_weight: float = 0.002
    ik_home_nullspace_max_step_rad: float = 0.005
    ik_position_tolerance_m: float = 0.001
    ik_orientation_tolerance_rad: float = 0.015

    joint_impedance_stiffness_scale: float = 0.5
    joint_impedance_damping_ratio: float = 0.7
    joint_max_velocity_rad_s: float | None = None
    joint_max_acceleration_rad_s2: float = 2.0
    home_joint_max_vel: float = 0.5
    home_joint_max_acc: float = 2.0

    use_gripper: bool = False
    debug: bool = True
    switch_tool_on_connect: bool = False
    switch_cartesian_mode_on_connect: bool = False
    clear_fault_on_connect: bool = False
    reset_go_home: bool = True
    observation_pose_frame: str = "world"
    left_base_pose_in_world: list[float] = field(
        default_factory=lambda: [0.0, 0.30, 0.0, 1.0, 0.0, 0.0, 0.0]
    )
    right_base_pose_in_world: list[float] = field(
        default_factory=lambda: [0.0, -0.30, 0.0, 1.0, 0.0, 0.0, 0.0]
    )

    max_cartesian_delta: float | None = None
    max_rotation_delta: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.use_gripper:
            raise ValueError("Flexiv+Wuji uses 20 hand joints per side. Set use_gripper: false.")
        if self.go_home_on_connect:
            raise ValueError("Flexiv+Wuji establishes its reference on connect. Request Home through reset.")
        if self.switch_cartesian_mode_on_connect or self.use_cartesian_servo_thread:
            raise ValueError("The Flexiv+Wuji IK adapter requires joint impedance mode and the synchronous command path.")
        if self.num_joints_per_arm != 7:
            raise ValueError("The Flexiv+Wuji IK adapter requires seven joints per arm.")
        if type(self.arm_control_version) is not int or self.arm_control_version not in (1, 2, 3, 4, 5):
            raise ValueError("Unknown Flexiv+Wuji arm_control_version, expected a version from 1 to 5.")
        if self.arm_control_version >= 3:
            # Older station YAML may still specify the retired replay parameters.
            self.ik_joint_window_rad = None
            self.ik_max_joint_step_rad = None
            self.joint_max_velocity_rad_s = None
            if self.arm_control_version < 5:
                self.max_cartesian_delta = None
                self.max_rotation_delta = None
        if self.arm_control_version >= 5:
            # Match the X-Embodiment Flexiv input envelope.
            for name, ceiling in (("max_cartesian_delta", 0.02), ("max_rotation_delta", 0.04)):
                value = getattr(self, name)
                if value is None:
                    setattr(self, name, ceiling)
                elif isinstance(value, bool) or not 0 < value <= ceiling:
                    raise ValueError(f"{name} must be in (0, {ceiling}] for Flexiv+Wuji V5.")
        references = (self.left_ik_reference_joints, self.right_ik_reference_joints)
        if (references[0] is None) != (references[1] is None):
            raise ValueError("Configure both replay IK references together.")
        for name in ("left_home_joints", "right_home_joints", "left_ik_reference_joints", "right_ik_reference_joints"):
            values = getattr(self, name)
            if values is not None and (values or "reference" in name):
                if len(values) != 7 or not all(math.isfinite(x) for x in values):
                    raise ValueError(f"{name} must contain seven finite joint angles.")
        window = self.ik_joint_window_rad
        if isinstance(window, list):
            if len(window) != 7 or not all(math.isfinite(x) and x > 0 for x in window):
                raise ValueError("ik_joint_window_rad must contain seven positive finite values.")
        elif window is not None and (not math.isfinite(window) or window <= 0):
            raise ValueError("ik_joint_window_rad must be positive and finite.")
        if not 0 < self.joint_impedance_stiffness_scale <= 1:
            raise ValueError("joint_impedance_stiffness_scale must be in (0, 1].")
        if not 0.3 <= self.joint_impedance_damping_ratio <= 0.8:
            raise ValueError("joint_impedance_damping_ratio must be in [0.3, 0.8].")
        for name in ("ik_previous_weight", "ik_reference_weight", "ik_home_nullspace_max_step_rad"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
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
        for name in ("ik_max_joint_step_rad", "joint_max_velocity_rad_s", "max_cartesian_delta", "max_rotation_delta"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite.")
        for name in (
            "hand_command_fps", "hand_publish_fps", "ft_zero_timeout_sec",
            "hand_home_speed_rad_s", "hand_home_tolerance_rad", "hand_home_timeout_sec",
            "ik_position_tolerance_m", "ik_orientation_tolerance_rad",
            "joint_max_acceleration_rad_s2",
            "home_joint_max_vel", "home_joint_max_acc", "home_joint_tolerance",
            "home_joint_timeout_sec",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
        for side in ("left", "right"):
            try:
                checked_joint_positions(getattr(self, f"{side}_hand_home_joints"))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid {side}_hand_home_joints: {exc}") from exc
