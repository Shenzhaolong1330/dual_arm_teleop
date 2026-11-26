# Nero 启动路径与夹爪零点修复（2026-11-08）

## sudo 启动找不到文件

新伺服入口位于 NUC（`dc@wbcdNUC`）的 `/home/dc/szl_ws/start_nero_servo.sh`。旧写法在内部用 `$HOME/szl_ws/start_nero_server.sh`，经 sudo 启动时会误找 `/root/szl_ws/`。

已改为按入口文件自身目录寻找相邻 launcher；经 sudo 启动时会转回原操作者账户运行服务，避免留下无法由 dc 结束的 root Server。正常启动无需给整段脚本加 sudo，原 launcher 仅在 CAN 初始化需要权限时调用 sudo。

在 NUC 运行：

```bash
bash /home/dc/szl_ws/start_nero_servo.sh --check
bash /home/dc/szl_ws/start_nero_servo.sh
```

路径修复已在 `HOME=/root` 环境下通过只读 `--check`；没有再次启动电机。入口备份为 `/home/dc/szl_ws/start_nero_servo.sh.before-sudo-path-cb8b9b04368f`。

## 夹爪不能真正闭合

诊断先按操作者要求执行原 Home 和夹爪闭开 reset，再发送 0 mm / 2 N 闭合目标。原始反馈无电压、过流、过温或传感器故障，编码器接近零，但操作者确认两只指尖仍有间隙。由此确认编码器零点与物理闭合位置不一致，增加握力或改变连续扳机映射不能修正这个零点。

全开时右爪只能反馈约 86.4 mm，左爪约 93.2 mm。物理闭合后重新标零，两爪全开都恢复为约 94.8 mm：

| 状态 | 左夹爪 | 右夹爪 |
| --- | --- | --- |
| 原全开反馈 | 93.203 mm | 86.404 mm |
| 修复后全开反馈 | 94.804 mm | 94.781 mm |
| 修复后全关反馈 | 0.097 mm | 0.085 mm |
| 操作者目视确认 | 真正贴合 | 真正贴合 |

没有提高 2 N 指令力，没有放宽开度范围。修复后读取和控制仍使用原来的米制总开口，符合现有跨本体数据定义。

还修复了 Nero 客户端的端点去抖：连续扳机接近闭合时，0.5 mm 指令去抖可能吃掉最后的精确 0 mm 指令。现在全开/全关端点只要与上一目标不同就会发送，相同端点仍去重，中间开度沿用原去抖。

本次校准证据也写入 Nero 专属配置的 `physical_calibration.evidence.gripper_aperture_calibration`，供后续数据的校准标识追踪。没有更改既有数据文件或其他本体配置。

## 校准方式与回执限制

厂商 [AgxGripper API](https://github.com/agilexrobotics/pyAgxArm/blob/master/docs/effector/agx_gripper/agx_gripper_api.md#calibrate-gripper--calibrate_gripper) 中的 `calibrate_gripper()` 是把**当前位置**设置为零点，不会自动寻找闭合硬限位。不能在有间隙时调用，也不能把每次 `robot-reset` 当作重新标零。

专用工具位于 `robots/dual_agilex_nero/calibrate_gripper_zero.py`：默认只预览；`--apply` 要求 Server 已停止，并持有同一个启动锁。工具只失能夹爪，反馈确认失能后等待人工闭合、手移开确认，再写入零点。它不使能/失能或移动机械臂。中断或未确认时不写零、不自动重新使能夹爪。

本机 Nero 桥接未返回 SDK 期待的标零 ACK，`homing_status` 也保持 false。左爪首次写入后脚本因此停止，没有重试；随后明确选择只处理右爪一次，进入需要人工终点确认的诊断流程。两只爪各发送过一次零点命令。最终使用完整开合反馈及操作者“两只都能贴合”的确认验证效果，没有将缺少 ACK 当作成功。

`--allow-missing-ack` 仅用于此类桥接诊断，会将结果标记为 `physical_endpoint_check_required`；它不是自动认定标定成功的开关。若处理上一轮未处理的单侧，使用 `--zero-sides left` 或 `--zero-sides right`，避免重复写入未知结果的零点。

此次只验证了重新连接 SDK/Server 后正常，未进行断电重启后的保持性测试。

## reset 通信修复

诊断开始时，日志显示双臂此前经历软件急停；恢复后首次 Home 未到位，重建 SDK 会话后原 Home 已恢复正常。没有改 Home 位置、限位或添加无限重试。

另外修复了并行 Home 原生线程等待期间阻塞 ZeroRPC 心跳的问题：等待 future 时改为协作让出 gevent hub。回归测试确认长等待期间心跳仍可运行。夹爪测试均在确认 Home 到位后进行。

原始记录保存在工作站 `/home/ziang/szl_ws/audits/nero-gripper-20261108/` 和 NUC `/home/dc/szl_ws/nero-gripper-evaluation-20261108/`。记录包含闭开目标、原始宽度/力、故障位、标零 ACK 缺失和最终物理确认。
