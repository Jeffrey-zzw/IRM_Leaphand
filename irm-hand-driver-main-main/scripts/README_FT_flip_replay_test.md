# 正式运行轨迹提取与重放

默认轨迹是 **2026-11-25 16:42:04** 的 `FLIP_OUT`。也可以提取其他运行的旋转或翻转策略阶段，并指定需要重放的电机。播放轨迹期间，其余电机保持 0°。

## 16:48:32 这次运行的旋转阶段

已提取这次运行最后一个旋转阶段。按下文方式启动相机和守护驱动，将速度和加速度都设为 50，再运行以下命令。

```bash
source ~/inhand_ws/setup_ros.sh
cd ~/irm-hand-driver-main
/usr/bin/python3 scripts/FT_flip_replay_test.py --trajectory scripts/trajectories/20261125_164832_238956_58167_ROT_CW_1_ids1_5_9.csv
```

该段为 `ROT_CW`，439 帧、21.810 秒，原记录的 `speed_raw=50`、`accel_raw=50`。策略日志没有完成事件，记录在运行中停止。程序按原始时间戳重放目标，发完末帧后回到 `RESET_HAND` 准备姿态。

## 提取其他运行

```bash
# 根据记录目录的时间前缀查看策略阶段
/usr/bin/python3 scripts/FT_extract_trajectory.py --session 20261125_164832 --list

# 提取最后一段旋转，默认只提取 1、5、9 号
/usr/bin/python3 scripts/FT_extract_trajectory.py --session 20261125_164832 --phase ROT

# 提取最后一段翻转，并指定电机
/usr/bin/python3 scripts/FT_extract_trajectory.py --session latest --phase FLIP --ids 1 5 9
```

提取命令会输出对应的重放命令。`--phase ROT_CW`、`ROT_CCW`、`FLIP_OUT`、`FLIP_IN` 可指定具体策略，`--number 1` 可选同类型的第一段（默认最后一段）。需要截取阶段的一部分时，可用 `--start-offset 18 --end-offset 21`，数字为相对于策略开始时刻的秒数。提取过程只读取日志，不连接电机。

提取依据 `events.csv` 标记确定阶段，从 `commands.csv` 读取同一帧各电机的原始目标与时间戳，从 `motors.csv` 取得开始前反馈、速度及加速度设置。如果不同电机或时刻的速度、加速度设置不同，重放时须通过参数明确指定统一的设置。

## 使用守护驱动重放

回放通过 `/object_transform` 读取相机识别的方块中心。已运行的相机和方块位姿节点可直接复用。需要启动时，先在一个终端运行相机和 AprilTag 检测。

```bash
source ~/inhand_ws/setup_ros.sh
roslaunch leap_hardware camera_tag_check.launch
```

在另一个终端启动方块位姿发布程序。

```bash
source ~/inhand_ws/setup_ros.sh
roslaunch leap_hardware existing_camera_object_check.launch
```

退出占用电机串口的程序，清理机械手周围的障碍物并保持可以断电。另开终端启动守护驱动，守护驱动启动时会移动 ID 13。以下速度和加速度对应默认轨迹。

```bash
source ~/inhand_ws/setup_ros.sh
roslaunch leap_hardware guarded_hand_trial.launch speed_raw:=50 accel_raw:=40
```

再开终端运行回放脚本。电机速度和加速度寄存器默认取自轨迹的 JSON 元数据，也可以用 `--speed-raw` 和 `--accel-raw` 指定，两项都须与守护驱动的启动值一致。

```bash
source ~/inhand_ws/setup_ros.sh
cd ~/irm-hand-driver-main
/usr/bin/python3 scripts/FT_flip_replay_test.py
```

每按一次回车执行一轮。程序从实测姿态平滑移到轨迹起点，启用指尖补偿时使用补偿后的起点。默认轨迹将 1、5、9 号电机移到原记录起点，其余电机移到 0°。插值发完后，所有关节的起点误差须在 8° 以内并持续 0.2 秒，默认最多等待 10 秒，可用 `--settle-timeout` 调整。程序发完末帧后平滑回到任务 B 的 `RESET_HAND` 准备姿态。

每轮在手指移动前采集方块起点，在 `RESET_HAND` 到位后采集终点。`flip_cube_positions_*.csv` 按阶段记录轮次、状态、时间和世界坐标系下的方块中心 XYZ（毫米）。每次采集最多等待 3 秒。起点缺失时跳过本轮。终点缺失时保留起点，终点坐标留空并记录状态。终端会打印日志路径，默认在本次守护驱动的电机会话目录 `~/inhand_ws/logs/motor_sessions/<会话>/` 下。守护驱动没有电机会话目录时，记录写到 `--output-root`。

终点采样结束后，直接按回车开始下一轮，本轮评分留空。输入 `1` 再按回车会为刚完成的这一轮记录「效果很好」，在同一 CSV 中追加一行 `phase=rating`、`manual_score=1` 的记录。评分保存后，再空按一次回车开始下一轮。输入 `q` 退出。

`middle_thumb_reset_test.py` 的普通复位、`--centered` 和 `--auto-fixed-flip` 模式也使用相同的起止位置记录和评分操作。终点在整轮动作成功后采集。日志写入本次守护驱动电机会话目录下的 `middle_thumb_cube_positions_*.csv`。

- `--start-speed-deg-s` 设置守护回放前去轨迹起点时最快关节的计划速度，须为有限正数，默认 `50` °/s。每轮用实测姿态到目标的最大关节角度差除以该速度计算插值时间。例如最大角度差为 `130`° 时约用 `2.6` 秒，行程较短时用时也较短。插值后继续等待稳定到位。
- `--replay-speed` 控制轨迹帧的播放倍率，须为正数。默认 `1.0` 按原始帧间隔播放，`0.5` 把帧间隔放大一倍，`2.0` 把帧间隔减半。此参数也适用于直连回放。
- `--reset-move-time` 设置守护回放后返回 `RESET_HAND` 的插值时间，须为正数，默认 `1.5` 秒。修改该参数可独立调节这段过渡，发送完插值目标后还需等待电机确认到位。

完整的 16 电机轨迹可叠加指尖偏置，单位是世界坐标系中的毫米。各轴可组合，正负号对应轴的正负方向。终端会显示各轴的模型偏移范围和最大空间误差。

- 食指使用 `--index-x-mm`、`--index-y-mm`、`--index-z-mm`，无名指使用 `--ring-x-mm`、`--ring-y-mm`、`--ring-z-mm`。例如在 candidate7 命令中加入 `--index-x-mm 2 --index-z-mm -1.5 --ring-x-mm -2.5 --ring-z-mm -2`。传入任一食指或无名指偏置参数时，两指省略的 X/Z 参数取 `0`，省略的 Y 参数分别取 `+5` 和 `-10`。只做这两指的 X/Z 补偿时，传入 `--index-y-mm 0 --ring-y-mm 0`。
- 拇指使用 `--thumb-x-mm`、`--thumb-y-mm`、`--thumb-z-mm`，各轴默认 `0`。例如在 candidate7 命令中加入 `--thumb-x-mm 1.5 --thumb-y-mm 2 --thumb-z-mm -1`。只传拇指偏置参数时，食指和无名指沿用轨迹目标。candidate7 全程使用同一组偏置后的拇指目标。设置非零拇指偏置时，请省略 `--hold-thumb`，该选项会保持拇指启动时的实测位置。

省略全部偏置参数时，按原始指尖轨迹回放。

输入 `q` 退出回放程序。完成一轮复位后，守护驱动继续保持手部准备姿态。动作中按 `Ctrl+C` 或遇到执行故障时，脚本通过守护驱动请求释放扭矩。守护驱动的电机记录默认写入 `~/inhand_ws/logs/motor_sessions/`。

默认 `FLIP_OUT` 轨迹各电机的目标范围为：ID 1 约 32.34°～77.43°，ID 5 约 31.99°～80.24°，ID 9 约 11.07°～55.72°。轨迹使用电机原始位置 2048 为 0°，直接保存原始编码器目标值。起点使用原始片段首帧前最近的反馈，读取各个电机的时间不同，并非严格同时采样。由于其他电机和接触状态不同，本测试不能完整恢复原机械手的负载和接触状态。

## 直连串口诊断

停止守护驱动后可用 `--direct` 直连串口并立即执行一次，结束或中断时释放扭矩。可用 `--port` 指定串口。旧命令的 `--tail-seconds 2.05` 指发完末帧后继续发送该帧目标 2.05 秒。此参数用于直连诊断，默认 1 秒。守护回放读取旧命令中的该参数时会提示并直接进入手部复位。

测试结果默认保存在 `~/irm-hand-driver-main/logs/flip_replay_tests/时间_进程号/`，其中包括以下记录。

- `source_trajectory.csv`、`source_metadata.json`：所用原始目标、时间和来源副本。
- `commands.csv`、`motors.csv`：只包含 1、5、9 号电机的发送目标和反馈；后者包括实际速度、电流、电压、负载、温度、状态、PID、速度、加速度、电流设定、内部目标和目标位置寄存器。
- `position.png`、`velocity.png`、`acceleration.png`：分别对比上位机目标、电机内部目标和实际反馈；虚线后的部分是末端保持。目标速度/加速度由记录位置差分估算，实际速度是电机反馈、实际加速度是速度反馈差分估算。
- `replay_timing.csv`、`events.csv`、`run_config.json`、`summary.json`：记录调度时间、运行参数、事件和数据完整性。

`--derivative-window 0` 可使用相邻采样点差分。原始帧间隔大多数约 50 毫秒，最短仅几毫秒，`replay_timing.csv` 记录每帧计划和实际发送时间。

可单独重绘已有的直连测试数据。

```bash
/usr/bin/python3 scripts/FT_flip_replay_test.py --plot-only ~/irm-hand-driver-main/logs/flip_replay_tests/某次测试目录
```
