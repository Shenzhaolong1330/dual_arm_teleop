"""Configuration for the Flexiv and Wuji Hand 2 station."""

from dataclasses import dataclass, field
from ipaddress import IPv4Address
import math

from lerobot.robots.config import RobotConfig

from robots.dual_flexiv_rizon4s.config_flexiv import FlexivDualArmConfig


@RobotConfig.register_subclass("flexiv_wuji_dual_arm")
@dataclass
class FlexivWujiDualArmConfig(FlexivDualArmConfig):
    """World frame at the base midpoint, with +X forward, +Y left, and +Z up."""

    name: str = "flexiv_wuji_dual_arm"
    left_robot_sn: str = "Rizon4s-063334"
    right_robot_sn: str = "Rizon4s-063425"
    network_interface_whitelist: list[str] = field(default_factory=lambda: ["192.168.2.33"])
    left_hand_address: str = "192.168.2.211"
    right_hand_address: str = "192.168.2.212"
    left_hand_serial: str = "WH2JA01260810003"
    right_hand_serial: str = "WH2KA01260904021"
    hand_max_joint_speed_rad_s: float = 1.0
    hand_command_fps: float = 30.0
    ft_zero_timeout_sec: float = 15.0

    use_gripper: bool = False
    debug: bool = True
    switch_tool_on_connect: bool = False
    clear_fault_on_connect: bool = False
    observation_pose_frame: str = "world"
    left_base_pose_in_world: list[float] = field(
        default_factory=lambda: [0.0, 0.30, 0.0, 1.0, 0.0, 0.0, 0.0]
    )
    right_base_pose_in_world: list[float] = field(
        default_factory=lambda: [0.0, -0.30, 0.0, 1.0, 0.0, 0.0, 0.0]
    )

    max_cartesian_delta: float = 0.012
    max_rotation_delta: float = 0.04
    cartesian_max_linear_vel: float = 0.20
    cartesian_max_angular_vel: float = 0.40
    cartesian_max_linear_acc: float = 0.80
    cartesian_max_angular_acc: float = 1.20

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.use_gripper:
            raise ValueError("Flexiv+Wuji uses 20 hand joints per side. Set use_gripper: false.")
        if self.go_home_on_connect or self.reset_go_home:
            raise ValueError("Flexiv+Wuji connect/reset hold the current pose. Disable automatic homing.")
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
        for name in ("hand_max_joint_speed_rad_s", "hand_command_fps", "ft_zero_timeout_sec"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite.")
