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

## 脚踏采集

5090 的 `scripts/config/station.local.yaml` 在 `robots.flexiv_wuji_dual_arm.teleop.foot_pedal_device` 指向 PCsensor 脚踏板的 Linux 键盘设备。该设置用于 `run_record`。

- 左踏板（←）丢弃当前段，双臂、双手回 Home，段号不变。
- 右踏板（→）保存当前非空段，双臂、双手回 Home，进入下一段。
- 中踏板（空格）按住时接收 Quest 位姿和 MANUS 动作并写帧，Quest 握持键无需按下。松开即暂停接收动作并保留当前段。双臂保持目标，双手完成最后一段已提交的插值后保持目标。每次回 Home 后要重新踩下中踏板。用 Ctrl+C 退出。
- 两个边键触发的是单独的回位流程。执行前确认双臂、双手的回位空间畅通。

## Wuji 手指跟随与诊断

MANUS 每次收到新骨架时更新 Wuji SDK 重定向和内置滤波。采集循环以 30 Hz 提交最新的左右手绝对关节目标。发送给执行器前，每侧从上一条已发布位置开始线性插值，以 200 Hz 发布，正常调度下六次发送到达当前目标。踏板松开时继续更新手套输入和设备诊断，下一次踩下时用当前 Quest 位姿重建双臂动作参考。

工位默认使用 Position 模式，沿用设备已有的限矩和指令滤波设置。数据集以 30 Hz 保存插值终点和实测关节反馈。回放以相同方式将已保存的目标插值后发送。手指零位 Home 以 200 Hz 发布按回位速度生成的关节位置。

Wuji SDK 记录固件报告的 `Warning` 级别告警，包括编码器告警 `0x0003`（`Enc1BitRate`）。在关节反馈有效时，告警期间可继续采集和回位。程序会在停机级故障或关节反馈失效时停止控制。编码器告警反复出现时，按厂商流程排查线缆、磁性干扰和编码器。[Wuji 编码器告警排查](https://docs.wuji.tech/docs/en/wuji-hand/latest/troubleshooting#encoder-warnings)

异常退出时，实机 MANUS 采集将本段最近接受的目标写入 `~/.wuji/logs/wuji_teleop_fault_*.jsonl.gz`。每帧保存关节反馈、手套目标、插值终点及读取和提交时间，角度单位为 rad。

## Flexiv 关节阻抗、IK 与 Home

遥操作和策略仍输入世界坐标系的 EE 增量。每侧使用控制器实机标定的运动学和当前工具 TCP 求受约束 IK，再通过 Flexiv RDK `NRT_JOINT_IMPEDANCE` 下发关节目标。启动会核对运动学与控制器反馈。当前 Python 接口的 RDK 实时插补由控制器执行。 [Flexiv RDK 控制模式](https://www.flexiv.com/software/rdk/manual/v1.x/control_modes.html) · [Flexiv 运动学同步](https://www.flexiv.com/software/rdk/api/classflexiv_1_1rdk_1_1_model.html)

- 新录制使用控制器版本 5，沿用 X-Embodiment Flexiv 的单帧 TCP 输入上限（20 mm 平移、0.04 rad 旋转）。IK 在 RDK 关节限位和上一指令 ±0.015 rad 的窗口内求解完整 TCP 位姿。求解失败时尝试缩短动作，仍无解时保持上一目标。Home 零空间修正在同一窗口内执行，每步最多 0.005 rad，并检查 TCP 位姿误差。
- 真机下发关节目标前检查相邻目标的变化及与编码器反馈的距离。各关节分别限制在 0.015 rad 和 0.04 rad 内，RDK 轨迹使用至多 0.35 rad/s 和 0.6 rad/s²。续录和回放读取原控制版本，并受下发限值约束。真机回放遇到受限的臂动作会结束该次回放。
- 机械臂关节轨迹使用 RDK 返回的各轴速度上限。RDK 的 `SendJointPosition` 要求显式提供规划加速度，本工位沿用 2.0 rad/s²。关节阻抗刚度为标称值的 75%，阻尼比为 0.70。[Flexiv RDK 指令接口](https://www.flexiv.com/software/rdk/api/classflexiv_1_1rdk_1_1_robot.html)
- Quest 使用固定追踪空间中的左右手柄握持点（`lg`、`rg`）。开始前面向工位正前方设好 Quest 的正前方向。中踏板踩下时建立参考，沿前、左、上三个方向的手柄位移以 1:1 比例映射到同侧 TCP。需要给头显重新定向时先松开中踏板。
- 某侧手柄失去追踪时，该臂保持当前目标，日志显示是哪个手柄丢跟和恢复。Quest 的 ADB 日志流中断后自动重连，收到新的有效位姿时重建运动参考。
- 在遥操端对手柄握持点绝对位姿做 5 Hz 低通，再计算末端增量。细小平移也参与滤波，静止后目标收敛到输入位置。一次 IK 拒绝的位移会在同一段有效跟踪内与后续手柄动作合并，因此退回可达范围时仍对应原来的位置。
- 双臂 Home 保存在 `left_home_joints` 和 `right_home_joints`。命令行 `robot-reset` 与采集段间的 reset 用 Flexiv `MoveL` 让两侧 TCP 各自沿工位 +Z 连续抬升 20 cm，目标速度为 0.10 m/s，手指保持当前姿态。两侧都从实测反馈确认到位后，双臂恢复关节阻抗，与双手并行回 Home，全部到位后刷新动作参考。任一臂抬升不可达或未到位时中止回位。[Flexiv MoveL 文档](https://www.flexiv.com/software/primitives/en/3.9/rizon4/Motion.html#movel)

```bash
robot-reset --config scripts/config/record_flexiv_wuji.yaml --dry-run
robot-reset --config scripts/config/record_flexiv_wuji.yaml --go-home --dry-run
robot-reset --config scripts/config/record_flexiv_wuji.yaml --hands-home --dry-run
```

抬升到位后，程序用双臂实测关节角一起规划关节回位。行程短的关节使用更低的速度和加速度上限，使两臂按同一进度回到 Home。两臂目标并行下发，分别检查反馈到位。配置上限为 0.50 rad/s 和 2.0 rad/s²，关节速度也受 RDK 反馈上限约束。双手同时回到各自配置的 20 个关节角，各关节回位指令的速度上限为 0.60 rad/s，固件需 3.0.0+。`--go-home` 回双臂和双手，`--arms-home` 回双臂，`--hands-home` 回双手。采集回位发生在当前段保存后，段内数据对齐用实测状态。 [Wuji Hand 2 零位示例](https://github.com/wuji-technology/wuji-sdk/blob/v2026.11.23/examples/python/wuji_hand_2/2_publish.py#L96-L104) · [Position 模式](https://github.com/wuji-technology/wuji-sdk/blob/v2026.11.23/examples/python/wuji_hand_2/8_position_mode.py)

启动、重建参考和回位读取机械臂编码器时，在 RDK 关节限位边缘接受 20 µrad 的测量容差。IK 初值投影到 RDK 命令范围内，关节目标按 RDK 的原始边界校验。[Flexiv RDK 关节限位](https://www.flexiv.com/software/rdk/api/structflexiv_1_1rdk_1_1_robot_info.html)

## 数据格式和动作执行

公共世界坐标原点在两机械臂基座连线中点，+X 向前、+Y 朝左臂、+Z 向上。基座间距 0.60 m。EE 使用机器人控制器当前工具的反馈位姿，平移为 m，姿态为旋转向量 rad。

| 字段 | 维度与顺序 |
|---|---|
| `action` | 12 个同一世界系的双臂 EE 有效增量，后接 40 个适配器接受的 Wuji 绝对关节目标，角度为 rad。 |
| `observation.state` | 12 个 Flexiv 实测绝对 EE 位姿，后接 40 个 Wuji 实测绝对关节角，角度为 rad。 |

左右臂分别占 6 维，然后是左右手各 20 个固件顺序关节。用 MANUS SDK 的 `NodeInfo` 按指链和关节类型读取骨架，再以腕部为原点、保留右手坐标系，重排为米制的 21 个 MediaPipe 点。每侧调用对应手别的 Wuji Hand 2 `RetargetSession` 输出固件顺序的关节角。持续缺点或过期帧会中止该次采集。 [Wuji 重定向接口](https://docs.wuji.tech/docs/en/wuji-sdk/latest/retargeting) · [MANUS 骨架节点接口](https://docs.manus-meta.com/3.2.1/Plugins/SDK/C%2B%2B/SDK%20Minimal%20Client/)

Wuji 的开源 MANUS 示例给出了 Metaglove Pro 的标定、按左右手分流和约 120 Hz 的 ROS 话题检查方法。该仓库已归档。与本机版本一致的 SDK 示例展示了如何取最新手部骨架、用 `RetargetSession` 重定向并发布 Position 指令，示例使用 Wuji Glove 输入，循环上限为 120 Hz，指令低通为 40 Hz。[Wuji 的 MANUS 接入说明](https://github.com/wuji-technology/wuji-hand-teleop/blob/main/src/input_devices/manus_input/README.md) · [Wuji Hand 2 实机遥操示例](https://github.com/wuji-technology/wuji-sdk/blob/v2026.11.23/examples/python/retargeting/1_teleop_real.py)

`run_record` 的 Quest+MANUS 输出、`run_policy` 的 52 维策略输出、`robot-replay` 读取的 52 维动作都调用 `FlexivWujiDualArm.send_action()`。录制保存适配器接受的有效动作，回放无需连接手套。段首根据实测位姿设定积分原点。实机采集也会在每段元数据中保存两臂段首的关节积分起点和会话 IK 参考，供回放校验相同的关节构型并恢复录制时的 IK 姿态偏好。回放会核对列序、元数据和实机相对首帧的偏差，开始前将两臂和两手摆到数据集第一帧附近。回放对齐以当前实测状态重新建立动作原点。

```bash
robot-replay --config scripts/config/record_flexiv_wuji.yaml --dry-run
```

回放前将配置里的 `replay.dataset_name` 或 `replay.dataset_root` 指向实际录制结果。移除 `--dry-run` 会执行回放，使用真机前需明确设置 `replay.debug: false`。策略需要与该 52 维动作及当次观测配置匹配的 checkpoint。现有标量夹爪的 DAgger 混合接管模式单独维护。
