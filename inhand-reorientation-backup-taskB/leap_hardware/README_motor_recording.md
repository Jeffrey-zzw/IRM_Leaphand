# 电机运行记录

使用 `guarded_hand_trial.launch` 时默认自动记录。每次启动驱动创建一个目录：
`~/inhand_ws/logs/motor_sessions/时间_进程号/`。停止驱动后，先完成扭矩释放流程，再在后台为各阶段生成图片，保存在 `phase_plots/`：`position/`、`velocity/` 和 `acceleration/` 分别保存位置、速度、加速度对比图。每张图片包含 16 个电机的上位机目标、电机内部目标、实际反馈曲线，以及方块位置与姿态曲线。每个电机上方显示该阶段实际回读的速度、加速度设定；如果设定变化，灰色竖虚线标记变化时刻，并可在 `phase_limits.csv` 查看详细数值。已有的旧版图片不会删除。如果仅退出 `taskB_highlevel.py` 而驱动仍在运行，记录会继续；可手动运行绘图脚本查看已写入的数据。

```bash
source ~/inhand_ws/setup_ros.sh
motor_session_dir="$(ls -td ~/inhand_ws/logs/motor_sessions/*/ | head -n 1)"
rosrun leap_hardware plot_motor_session.py "$motor_session_dir"
xdg-open "$motor_session_dir/phase_plots"
```

目录中的文件：

- `motors.csv`：逐电机反馈，包含时间戳、上位机最近下发的目标、实际位置、实际速度、电流、电压、负载、温度、状态、Kp/Kd、速度与加速度设置、电流限制和电机侧目标。角度以原始位置 2048 对应 0°。`host_tracking_error_deg` 是实际位置减上位机目标；`internal_tracking_error_deg` 是实际位置减电机内部目标。
- `commands.csv`：驱动每次广播目标位置后，为每个电机记录一行；一次广播发送成功不代表每个电机都已收到或执行。
- `cube_pose.csv`：方块位姿更新，包含世界坐标系位置（米）、四元数 xyzw 和换算得到的 roll/pitch/yaw（度），以及发布和接收时间。时间戳是位姿节点的发布时间，不是相机曝光时间。
- `tag_detections.csv`：相机当前检测到的标签 ID 和按配置映射的可见面；可见面不一定是朝上面，也不一定被位姿融合算法采用。
- `events.csv`：记录通信错误、驱动停止原因、上位机动作提示、任务目标面、标签映射以及方块位姿更新中断和恢复。
- `metadata.json` / `summary.json`：记录数据含义、行数、队列丢弃数量以及写入错误。若进程意外中止，`summary.json` 可能不存在，已经写入的 CSV 仍可用于手动绘图。
- `phase_plots/position/`、`phase_plots/velocity/`、`phase_plots/acceleration/`：按阶段分别生成的位置、速度、加速度图片。`phase_plots/phase_index.csv` 指向三种图片，`phase_limits.csv` 是速度与加速度设定回读明细。例如 `RESET_HAND` 是手部复位，`FLIP_OUT_GRASP` 是翻转前抓取准备，`FLIP_OUT` 是翻转策略；方块复位的四个步骤分别保存。图片横轴为该阶段开始后的秒数。结束后后台绘图出错时查看同目录下的 `plot.log`。

方块位姿只在 `/object_transform` 有更新时记录；中断期间不会用旧值填充，图片也不会跨超过 0.5 秒的空档连线。`events.csv` 中 `cube_pose_missing` 只表示 0.5 秒未收到位姿更新，原因可能是标签不可见、相机或位姿节点未运行等。阶段由 `events.csv` 的动作标记识别，如果缺少标记则无法可靠分段；新增功能启用前的旧记录也没有方块位姿数据，不能补回。

`motor_goal_register` 对应寄存器 42–43，`motor_internal_target` 对应只读寄存器 67–68。Kp/Kd、`speed_raw`、`accel_raw` 和 `current_limit_raw` 是电机运行时寄存器回读值，不是启动配置的假定值。`current_limit_raw` 是位置模式下寄存器 44–45 的目标电流，换算按 0.0065 A/计数；`load_percent` 是电机报告的驱动输出占空比，不能当作直接测得的力矩。各 ID 依次读取，时间并非严格同步；记录每秒刷新到文件，断电或强制结束程序可能丢失最后一小段数据。

实际速度使用电机的速度反馈，按 0.732 rpm/计数换算为 4.392°/s/计数；实际加速度由速度反馈差分估算。上位机和电机内部目标只记录了位置，目标速度分别由对应目标位置差分估算，目标加速度再对估算的目标速度差分。默认采用约 0.2 秒时间窗口，窗口两端选择临近的实际采样点，阶段首尾可能不对称；`phase_index.csv` 记录使用的窗口长度。图中的实际速度是未平滑的电机反馈。窗口方法可减轻发送间隔短、位置量化带来的尖峰，但会平滑短时变化。以上估算不使用为绘制阶梯图插入的虚拟首尾点；超过 0.5 秒的数据空档不做差分或连线。

如需查看未经窗口平滑的相邻点差分，可在手动绘图时增加 `--derivative-window 0`，例如 `rosrun leap_hardware plot_motor_session.py "$motor_session_dir" --output-dir "$motor_session_dir/phase_plots_raw_diff" --derivative-window 0`；此时差分点位于对应源数据的时间中点。上位机目标的差分结果不等同于电机内部设定的速度或加速度。限速和加速度设定分别来自 HLS 46–47 与 41 号寄存器，换算为 4.392°/s/计数和 8.79°/s²/计数；加速度原始值 0 表示最大加速度，不是 0°/s²。设定描述电机内部运动规划参数，不能把差分曲线是否超过设定值直接等同于电机是否违反限制。较旧记录缺少字段时，无法估算的曲线留空。

通过 `record_motors:=false` 可以关闭记录；通过 `motor_log_dir:=绝对路径` 可以改变保存位置。新增记录功能不写入电机寄存器；启动原有 guarded 驱动仍会按原流程驱动手部。
