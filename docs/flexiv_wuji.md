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

- Quest 左右手柄对应同侧机械臂，`mirror_teleop: false`。MANUS 左右手套对应同侧灵巧手。手套序列号可在本机配置中的 `teleop.manus_config` 明确绑定。
- 默认设备配置为左臂 `063334`、右臂 `063425`，左手 `192.168.2.211`、右手 `192.168.2.212`。开始真机数采前核对 Flexiv Elements 的工具名及安装后的 TCP、负载，以及左右手固件。当前 Python Position 示例要求 Wuji Hand 2 固件 3.0.0 或更新。 [Wuji Python SDK](https://pypi.org/project/wuji-sdk/2026.11.23/)
- `--dry-run` 只输出配置和字段。会话配置默认 `robot_debug: true`，用模拟反馈和执行，但普通 `run_record` 仍使用真实 Quest/MANUS 输入。真机联调时在工位配置填入两个已核对的工具名后，将 `robot_debug` 设为 false。手套需要上电、成对连接并完成标定。
- 当前 RGB 关闭，录制可只保存状态和动作。三台 RealSense 接好后在工位配置启用 `cameras.enabled`，填写左右腕和头部序列号，并新建带图像的采集集。

## 数据格式和动作执行

公共世界坐标原点在两机械臂基座连线中点，+X 向前、+Y 朝左臂、+Z 向上。基座间距 0.60 m。EE 使用机器人控制器当前工具的反馈位姿，平移为 m，姿态为旋转向量 rad。

| 字段 | 维度与顺序 |
|---|---|
| `action` | 12 个同一世界系的双臂 EE 有效增量，后接 40 个限幅后下发的 Wuji 绝对关节目标，角度为 rad。 |
| `observation.state` | 12 个 Flexiv 实测绝对 EE 位姿，后接 40 个 Wuji 实测绝对关节角，角度为 rad。 |

左右臂分别占 6 维，然后是左右手各 20 个固件顺序关节。手套的每侧骨架先转换成米制的 21 点，再由 Wuji Hand 2 对应手别的 `RetargetSession` 解算；缺点和过期帧会中止该次采集。 [Wuji 重定向接口](https://docs.wuji.tech/docs/en/wuji-sdk/latest/retargeting) · [MANUS Python 回调](https://docs.manus-meta.com/3.2.0/Plugins/SDK/Python/SDK%20Client/)

`run_record` 的 Quest+MANUS 输出、`run_policy` 的 52 维策略输出、`robot-replay` 读取的 52 维动作都调用 `FlexivWujiDualArm.send_action()`。录制保存适配器接受的有效动作，回放无需连接手套。段首根据实测位姿设定积分原点。回放会核对列序、元数据和实机相对首帧的偏差，开始前将两臂和两手摆到数据集第一帧附近。重置只以当前实测状态重新建立动作原点。

```bash
robot-replay --config scripts/config/record_flexiv_wuji.yaml --dry-run
```

回放前将配置里的 `replay.dataset_name` 或 `replay.dataset_root` 指向实际录制结果。移除 `--dry-run` 会执行回放，使用真机前需明确设置 `replay.debug: false`。策略需要与该 52 维动作及当次观测配置匹配的 checkpoint。现有标量夹爪的 DAgger 混合接管模式单独维护。
