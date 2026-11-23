"""Configuration for a dual Flexiv Rizon4s setup controlled through Flexiv RDK."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from lerobot.cameras import CameraConfig
from lerobot.robots.config import RobotConfig


@RobotConfig.register_subclass("flexiv_dual_arm")
@dataclass
class FlexivDualArmConfig(RobotConfig):
    """Dual Flexiv Rizon4s robot configuration.

    Flexiv RDK connects by robot serial number, for example
    ``Rizon4s-123456``. Fill ``left_robot_sn`` and ``right_robot_sn`` in
    ``scripts/config/robots/flexiv_config.yaml`` before connecting hardware.
    """

    name: str = "flexiv_dual_arm"

    left_robot_sn: str = ""
    right_robot_sn: str = ""
    # RDK expects local interface IPv4 addresses, not device names or robot IPs.
    network_interface_whitelist: list[str] = field(default_factory=list)
    enable_timeout_sec: float = 30.0

    control_mode: str = "oculus"
    debug: bool = True

    use_gripper: bool = False
    left_gripper_name: str = ""
    right_gripper_name: str = ""
    left_tool_name: str = ""
    right_tool_name: str = ""
    switch_tool_on_connect: bool = True
    initialize_gripper_on_connect: bool = False
    gripper_init_strategy: str = "always"  # always | if_needed
    gripper_ready_timeout_sec: float = 2.0
    gripper_min_width: float = 0.0
    gripper_reverse: bool = False
    close_threshold: float = 0.5
    gripper_max_open: float = 0.100  # Flexiv-GN01 total aperture, metres
    gripper_feedback_width_tolerance_m: float = 0.002
    gripper_force: float = 10.0
    gripper_speed: float = 0.2
    gripper_control_mode: str = "move"  # move | force_feedback (GN01)
    gripper_feedback_force_limit: float = 5.0  # intermediate apertures only
    gripper_feedback_timeout_sec: float = 0.25
    # These two settings apply only to the legacy Move path.
    gripper_min_command_interval_sec: float = 0.0
    gripper_continuous_speed: float | None = None
    gripper_command_epsilon: float = 0.0005
    gripper_init_timeout_sec: float = 30.0
    gripper_init_settle_sec: float = 0.5
    stop_grippers_on_disconnect: bool = False
    action_debug: bool = True
    action_debug_every_n: int = 30
    timing_debug: bool = False
    timing_debug_every_n: int = 30
    timing_warn_ms: float = 33.0
    send_arms_parallel: bool = False
    use_cartesian_servo_thread: bool = False
    cartesian_servo_hz: float = 100.0
    cartesian_servo_alpha: float = 0.35
    # If provided, apply this fraction of each arm's nominal Cartesian stiffness.
    cartesian_impedance_stiffness_scale: float | None = None
    cartesian_impedance_damping_ratio: float | None = None

    enable_on_connect: bool = True
    clear_fault_on_connect: bool = True
    switch_cartesian_mode_on_connect: bool = True
    go_home_on_connect: bool = False
    reset_go_home: bool = False
    home_plan_name: str = "PLAN-Home"
    left_home_joints: list[float] = field(default_factory=list)
    right_home_joints: list[float] = field(default_factory=list)
    home_joint_max_vel: float = 1.0
    home_joint_max_acc: float = 2.0
    home_joint_tolerance: float = 0.01
    home_joint_timeout_sec: float = 20.0
    # Explicit zeroing outside Cartesian mode. Entering Cartesian motion-force
    # mode always requires zeroing after tool setup, regardless of this flag.
    zero_ft_sensor_on_connect: bool = False

    max_cartesian_delta: float | None = 0.03
    max_rotation_delta: float | None = 0.06
    cartesian_max_linear_vel: float = 0.8
    cartesian_max_angular_vel: float = 1.2
    cartesian_max_linear_acc: float = 3.0
    cartesian_max_angular_acc: float = 6.0
    cartesian_acceleration_scale: float | None = None
    cartesian_command_delay_ms: float = 0.0
    cartesian_velocity_feedforward_scale: float = 0.0
    left_mount_yaw_deg: float = 0.0
    right_mount_yaw_deg: float = 0.0

    # Public TCP observations can use a common station world frame. Keep "base"
    # as the default for existing setups and datasets. Explicit extrinsics are
    # required for both arms when selecting "world"; no spacing is assumed.
    observation_pose_frame: str = "base"  # base | world
    # T_world_base: [x, y, z, qw, qx, qy, qz], metres / quaternion (RDK order).
    # Existing mount_yaw maps action increments WORLD -> BASE, so its inverse
    # gives BASE -> WORLD when defining a world aligned with the action frame.
    left_base_pose_in_world: list[float] | None = None
    right_base_pose_in_world: list[float] | None = None
    physical_calibration: dict = field(default_factory=dict)

    num_joints_per_arm: int = 7
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    camera_read_timeout_ms: int = 1000
    camera_warmup_attempts: int = 10
    camera_frame_timeout_sec: float = 0.5

    # Compatibility fields accepted from the generic record config parser.
    robot_ip: str = "localhost"
    robot_port: int = 4242
    rpc_timeout_sec: float = 30.0
    open_grippers_on_connect: bool = False
    reset_opens_grippers: bool = False
    go_home_duration_sec: float | None = None
    go_home_rate_hz: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        damping = self.cartesian_impedance_damping_ratio
        if damping is not None and (
            isinstance(damping, bool) or not isinstance(damping, (int, float)) or not 0.3 <= damping <= 0.8
        ):
            raise ValueError("cartesian_impedance_damping_ratio must be in [0.3, 0.8].")
        scale = self.cartesian_acceleration_scale
        if scale is not None and (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or not math.isfinite(scale)
            or scale <= 0.0
        ):
            raise ValueError("cartesian_acceleration_scale must be finite and positive.")
        delay_ms = self.cartesian_command_delay_ms
        if (
            isinstance(delay_ms, bool)
            or not isinstance(delay_ms, (int, float))
            or not math.isfinite(delay_ms)
            or delay_ms < 0.0
        ):
            raise ValueError("cartesian_command_delay_ms must be finite and nonnegative.")
        if delay_ms > 0.0 and not self.use_cartesian_servo_thread:
            raise ValueError("cartesian_command_delay_ms requires the Cartesian servo thread.")
        velocity_scale = self.cartesian_velocity_feedforward_scale
        if (
            isinstance(velocity_scale, bool)
            or not isinstance(velocity_scale, (int, float))
            or not 0.0 <= velocity_scale <= 1.0
        ):
            raise ValueError("cartesian_velocity_feedforward_scale must be in [0, 1].")
        if velocity_scale > 0.0 and not self.use_cartesian_servo_thread:
            raise ValueError("cartesian_velocity_feedforward_scale requires the Cartesian servo thread.")

    @property
    def rdk_cartesian_limits(self) -> tuple[float, float, float, float]:
        scale = 1.0 if self.cartesian_acceleration_scale is None else self.cartesian_acceleration_scale
        return (
            self.cartesian_max_linear_vel,
            self.cartesian_max_angular_vel,
            self.cartesian_max_linear_acc * scale,
            self.cartesian_max_angular_acc * scale,
        )
