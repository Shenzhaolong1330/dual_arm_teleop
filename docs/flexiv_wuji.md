# 双 Flexiv Rizon4s + Wuji Hand 2

## 启动与检查

当前工位用 Python 3.10、Flexiv RDK 1.9.0、Wuji SDK 2026.11.23、MANUS Core 3.2.1 Python SDK。Wuji 和 MANUS 的厂商运行时与原采集环境分开安装。

```bash
source /home/ziang/szl_ws/flexiv-local/env.sh
cd /home/ziang/szl_ws/Le-nero/dual_arm_data_collection/dual_arm_teleop
export WUJI_TELEMETRY_DISABLE=1
export PYTHONPATH="/home/ziang/szl_ws/flexiv-local/dex-sdk-py310/manus/Python:/home/ziang/szl_ws/flexiv-local/dex-sdk-py310/runtime${PYTHONPATH:+:$PYTHONPATH}"
robot-record --config scripts/config/record_flexiv_wuji.yaml --dry-run
```

- Quest 左右手柄对应同侧机械臂，`mirror_teleop: false`。MANUS 左右手套对应同侧灵巧手。工位在 `teleop.manus_config` 绑定 MANUS 左手 `0x1834B508` 和右手 `0xF4207F95`。
- 工位的 `setup_oculus` 安装 Quest 读取程序。Flexiv + Wuji 默认使用 `flexiv_wuji_tracking_v4`，采集启动时通过 `tracking-grip.apk` 读取固定追踪空间中的实体 Touch 握持点。[读取程序构建与信号说明](../teleoperators/oculus_teleoperator/oculus/tracking_grip_build.md)
- 单独检查 Quest 可运行 `python -m scripts.tools.check_quest_tracking --seconds 10`。每侧的 `touch_frames` 是观测到的有效手柄帧数。`BOTH_CONTROLLERS_OK` 表示检查期间至少有一帧同时看到两个有效的实体手柄。
- 默认设备配置为左臂 `063334`、右臂 `063425`，左手 `192.168.2.211`、右手 `192.168.2.212`。左右臂在 Flexiv Elements 中都使用 `wuji_rs`。适配器读取各自控制器上的 TCP 和负载配置。当前 Python Position 示例要求 Wuji Hand 2 固件 3.0.0 或更新。 [Wuji Python SDK](https://pypi.org/project/wuji-sdk/2026.11.23/)
- `--dry-run` 只输出配置和字段。会话配置默认 `robot_debug: true`，用模拟反馈和执行，但普通 `run_record` 仍使用真实 Quest/MANUS 输入。真机联调时先确认两台控制器均启用已标定的 `wuji_rs`，再将 `robot_debug` 设为 false。手套需要上电、成对连接并完成标定。
- 工位实机入口 `robot-record` 默认采集左腕、头部和右腕三路 RGB，规格为 424×240、30 fps。右腕画面在读取时按 `right_wrist_cam_rotation_deg` 旋转 180°，校正倒装后用于预览和录制。Rerun 的 Cameras 标签页在脚踏松开和踩下时均显示实时画面。踩下中踏板时同步写入新数据集的视频、状态和动作。
- `robot-record --preview-cameras` 单独打开三路画面。预览终端中按 Ctrl+C 可释放相机，随后可启动正式录制。显式选择 `record_flexiv_wuji.yaml` 时使用模拟机器人配置。

MANUS Core 导出的左右手 `.mcal` 可以放在本地仓库的 `calibration/manus/`。在 `station.local.yaml` 的 `robots.flexiv_wuji_dual_arm.teleop.manus_config` 中设置 `left_calibration_path` 和 `right_calibration_path`，相对路径以仓库根目录为准。采集启动时，MANUS SDK 按已配置的手套 ID 应用校准，成功后终端会显示 `[MANUS] Applied` 并开始读取骨架。校准文件缺失或 SDK 拒绝导入会中止启动。未指定路径的一侧使用 SDK 当前的校准。[MANUS SDK 校准导入](https://docs.manus-meta.com/3.2.1/Plugins/SDK/C%2B%2B/SDK%20Client/#loading-glove-calibrations)

## 脚踏采集

5090 的 `scripts/config/station.local.yaml` 在 `robots.flexiv_wuji_dual_arm.teleop.foot_pedal_device` 指向 PCsensor 脚踏板的 Linux 键盘设备。该设置用于 `run_record`。

- 左踏板（←）丢弃当前段，双臂、双手回 Home，段号不变。
- 右踏板（→）保存当前非空段，双臂、双手回 Home，进入下一段。
- 中踏板（空格）按住时接收 Quest 位姿和 MANUS 动作并写帧，Quest 握持键无需按下。松开即暂停接收动作并保留当前段。双臂保持目标，双手清除尚未执行的插值并保持最后下发的位置。每次回 Home 后要重新踩下中踏板。用 Ctrl+C 退出。
- 两个边键触发的是单独的回位流程。执行前确认双臂、双手的回位空间畅通。

## Wuji 手指跟随与诊断

MANUS 每次收到新骨架时更新 Wuji SDK 重定向和内置滤波。采集循环以 30 Hz 提交最新的左右手绝对关节目标，执行器以 200 Hz 接收指令。正常跟随时用六步线性插值。每侧任一关节的目标跳变超过 0.50 rad 时，用 0.20 秒缓入缓出。使能或重踩后的第一帧以实测手指位置为起点。缓动期间的小幅手套更新保留当前过渡进度。参数 `hand_jump_threshold_rad` 和 `hand_jump_duration_sec` 在 [Wuji 工位配置](../scripts/config/robots/flexiv_wuji_config.yaml) 中。

工位默认使用 Position 模式，沿用设备已有的限矩和指令滤波设置。数据集以 30 Hz 保存插值终点和实测关节反馈。回放沿用录制时的插值参数。启用缓动前录制的数据继续使用原有插值。手指零位 Home 以 200 Hz 发布按回位速度生成的关节位置。

Wuji SDK 记录固件报告的 `Warning` 级别告警，包括编码器告警 `0x0003`（`Enc1BitRate`）。在关节反馈有效时，告警期间可继续采集和回位。程序会在停机级故障或关节反馈失效时停止控制。编码器告警反复出现时，按厂商流程排查线缆、磁性干扰和编码器。[Wuji 编码器告警排查](https://docs.wuji.tech/docs/en/wuji-hand/latest/troubleshooting#encoder-warnings)

异常退出时，实机 MANUS 采集将本段最近接受的目标写入 `~/.wuji/logs/wuji_teleop_fault_*.jsonl.gz`。每帧保存关节反馈、手套目标、插值终点及读取和提交时间，角度单位为 rad。

## Flexiv 原生笛卡尔控制与 Home

新采集和策略运行使用 V7。程序将世界系 TCP 增量交给与夹爪版共用的 200 Hz 伺服线程，再通过 Flexiv RDK 的 `NRT_CARTESIAN_MOTION_FORCE` 下发 TCP 目标。六个力控轴关闭，控制器负责关节求解和插补。启动时清零力传感器，零空间参考使用切入笛卡尔模式时的实测关节构型。 [Flexiv RDK 控制模式](https://www.flexiv.com/software/rdk/manual/v1.x/control_modes.html)

- [flexiv_controller_response.yaml](../scripts/config/robots/flexiv_controller_response.yaml) 同时控制夹爪版和 Wuji 版的新采集。当前 `responsive` 预设使用 200 Hz、`alpha=0.70`，RDK 平移和旋转速度上限为 0.8 m/s 和 1.2 rad/s，实际加速度上限为 3.6 m/s² 和 7.2 rad/s²。两版共用每帧 0.02 m、0.04 rad 的 TCP 增量上限。
- Quest 使用固定追踪空间中的左右手柄握持点（`lg`、`rg`）。`flexiv_wuji_tracking_v4` 使用 5 Hz 位姿低通与 1:1 增益。中踏板踩下时建立参考，左右手柄对应同侧 TCP。某侧丢跟时保持当前目标。Quest 的 ADB 日志流中断后自动重连，恢复后重新建立参考。
- 数据集记录控制器版本和响应参数。V1–V6 数据集回放时将保存的 TCP 增量交给原生笛卡尔控制，实际关节轨迹可能与原录制不同。用新数据集采集原生笛卡尔动作，已有 V7 数据集可继续录制。
- 回位目标仍在 [flexiv_wuji_config.yaml](../scripts/config/robots/flexiv_wuji_config.yaml) 的 `left_home_joints` 和 `right_home_joints`。采集中的回位暂停笛卡尔线程，等双臂停稳后切换到关节阻抗模式，直接同步回 Home。到位后以实测 TCP 重建参考，恢复笛卡尔控制。独立的 `robot-reset` 结束后退出。

```bash
robot-reset --config scripts/config/record_flexiv_wuji.yaml --dry-run
robot-reset --config scripts/config/record_flexiv_wuji.yaml --go-home --dry-run
robot-reset --config scripts/config/record_flexiv_wuji.yaml --hands-home --dry-run
```

程序从双臂实测关节角规划直接回位。行程短的关节使用更低的速度和加速度上限，使两臂按同一进度回到 Home。两臂目标并行下发，分别检查反馈到位。配置上限为 0.30 rad/s 和 2.0 rad/s²，关节速度也受 RDK 反馈上限约束。双手同时回到各自配置的 20 个关节角，各关节回位指令的速度上限为 0.36 rad/s，固件需 3.0.0+。`--go-home` 回双臂和双手，`--arms-home` 回双臂，`--hands-home` 回双手。采集回位发生在当前段保存后，段内数据对齐用实测状态。 [Wuji Hand 2 零位示例](https://github.com/wuji-technology/wuji-sdk/blob/v2026.11.23/examples/python/wuji_hand_2/2_publish.py#L96-L104) · [Position 模式](https://github.com/wuji-technology/wuji-sdk/blob/v2026.11.23/examples/python/wuji_hand_2/8_position_mode.py)

启动、重建参考和回位读取机械臂编码器时，在 RDK 关节限位边缘接受 20 µrad 的测量容差。零空间参考投影到 RDK 命令范围内，关节目标按 RDK 的原始边界校验。[Flexiv RDK 关节限位](https://www.flexiv.com/software/rdk/api/structflexiv_1_1rdk_1_1_robot_info.html)

## 数据格式和动作执行

公共世界坐标原点在两机械臂基座连线中点，+X 向前、+Y 朝左臂、+Z 向上。基座间距 0.32 m，左臂绕 +X 轴转 −45°，右臂转 +45°。两台 RDK 控制器的反馈方向已与工位坐标轴对齐，各自的原点仍在机械基座中心。记录 EE 位姿时加入各自的 Y 偏移，平移为 m，姿态为旋转向量 rad。笛卡尔指令使用 RDK 控制器坐标。

| 字段 | 维度与顺序 |
|---|---|
| `action` | 12 个同一世界系的双臂 EE 有效增量，后接 40 个适配器接受的 Wuji 绝对关节目标，角度为 rad。 |
| `observation.state` | 12 个 Flexiv 实测绝对 EE 位姿，后接 40 个 Wuji 实测绝对关节角，角度为 rad。 |

左右臂分别占 6 维，然后是左右手各 20 个固件顺序关节。用 MANUS SDK 的 `NodeInfo` 按指链和关节类型读取骨架，再以腕部为原点、保留右手坐标系，重排为米制的 21 个 MediaPipe 点。每侧调用对应手别的 Wuji Hand 2 `RetargetSession` 输出固件顺序的关节角。持续缺点或过期帧会中止该次采集。 [Wuji 重定向接口](https://docs.wuji.tech/docs/en/wuji-sdk/latest/retargeting) · [MANUS 骨架节点接口](https://docs.manus-meta.com/3.2.1/Plugins/SDK/C%2B%2B/SDK%20Minimal%20Client/)

Wuji 的开源 MANUS 示例给出了 Metaglove Pro 的标定、按左右手分流和约 120 Hz 的 ROS 话题检查方法。该仓库已归档。与本机版本一致的 SDK 示例展示了如何取最新手部骨架、用 `RetargetSession` 重定向并发布 Position 指令，示例使用 Wuji Glove 输入，循环上限为 120 Hz，指令低通为 40 Hz。[Wuji 的 MANUS 接入说明](https://github.com/wuji-technology/wuji-hand-teleop/blob/main/src/input_devices/manus_input/README.md) · [Wuji Hand 2 实机遥操示例](https://github.com/wuji-technology/wuji-sdk/blob/v2026.11.23/examples/python/retargeting/1_teleop_real.py)

`run_record` 的 Quest+MANUS 输出、`run_policy` 的 52 维策略输出、`robot-replay` 读取的 52 维动作都调用 `FlexivWujiDualArm.send_action()`。录制保存适配器接受的有效动作，回放无需连接手套。段首根据实测位姿设定积分原点。实机采集在每段元数据里保存两臂段首的实测关节角，供回放校验起步构型。回放会核对列序、元数据和实机相对首帧的偏差，开始前将两臂和两手摆到数据集第一帧附近。回放对齐以当前实测状态重新建立动作原点。

```bash
robot-replay --config scripts/config/record_flexiv_wuji.yaml --dry-run
```

回放前将配置里的 `replay.dataset_name` 或 `replay.dataset_root` 指向实际录制结果。移除 `--dry-run` 会执行回放，使用真机前需明确设置 `replay.debug: false`。Flexiv+Wuji 在下发第一帧前先让双臂和双手回 Home，再校验录制起点。正常播放完且最后的手指目标已下发后，`replay.reset_on_finish: true` 会让双臂和双手再次回 Home。策略需要与该 52 维动作及当次观测配置匹配的 checkpoint。现有标量夹爪的 DAgger 混合接管模式单独维护。
