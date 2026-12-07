# 手内方块翻转环境配置记录

**2026-11-21 状态更新：** 16 个电机已短时同时到 0° 附近并确认退出后扭矩关闭；释放后部分关节会回弹。自动翻转尚未完成，最近一次 14 号反馈电流最高记录约 2.09 A，随后已停止并回读确认扭矩关闭，记录见 `logs/guarded_flip_trial_20261121_1841_hand.log`。根据用户要求，试验接口不设置额外的软件电流停机阈值；软件位置范围已放宽至 ±180°，详情与原设置备份见[范围记录](scripts/FT_motor_test_range_analysis.md)。

本文记录当前电脑 `irm` 用户的配置，工作空间为 `~/inhand_ws`。项目源码位于 `~/inhand_ws/src/inhand_reorientation`，评测源码位于同一目录下的 `RGMC_In-Hand_Manipulation_2024`，使用 `real-eval` 分支。

已安装 ROS Noetic、RealSense SDK、Pinocchio、NVIDIA 535 驱动、Miniconda 和 `rlgpu` 环境；`rlgpu` 使用 Python 3.8、PyTorch 2.2.2 + CUDA 11.8、Isaac Gym Preview 4 和原项目指定的 Python 依赖。三个策略权重与抓取缓存已放在 `leap_sim/leapsim/runs` 和 `leap_sim/leapsim/cache`。`~/inhand_ws/rlgpu-requirements.lock.txt` 记录本机 Python 包版本，其中 Pillow 9.5.0 用于兼容原项目指定的 NumPy 1.20.3，pyserial 3.5 用于飞特串口模块。

工作空间已使用系统 Python 编译，15 个 ROS 包均通过。重启后 NVIDIA RTX 4060、CUDA 和三个策略网络的 GPU 推理均已通过检查。已连接的 D405 能通过 ROS 发布彩色图像，AprilTag 检测节点也能接收图像；早期检查时没有检测到标签，后续标定采样已识别 ID 34。`/dev/ttyACM0` 的电机 ID 0–15 均通过只读通信检查。

## 检查 GPU

需要重新检查时，打开终端运行：

```bash
nvidia-smi
source ~/inhand_ws/setup_rlgpu.sh
python -c 'import isaacgym, torch; print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "GPU 可用:", torch.cuda.is_available())'
```

`nvidia-smi` 应显示 NVIDIA 显卡，最后一项应为 `True`。`dialout` 串口用户组已生效。Isaac Gym 与 PyTorch 一起使用时，应先导入 `isaacgym` 再导入 `torch`。

## 打开环境

ROS 硬件节点使用系统 Python。在一个新的终端执行：

```bash
source ~/inhand_ws/setup_ros.sh
rosversion -d
roslaunch --nodes leap_hardware system.launch
```

最后一条只解析并列出节点，不会启动节点或连接电机。若该终端已激活 Conda 环境，应先执行 `conda deactivate`。

运行强化学习代理和任务程序的终端分别执行：

```bash
source ~/inhand_ws/setup_rlgpu.sh
```

这会激活 `rlgpu` 并加载同一 ROS 工作空间。两个 `setup_*.sh` 还配置了 Noetic 的 Pinocchio Python 路径；重新打开终端后需要重新 `source`。

## 相机和标签检查

只启动相机和 AprilTag 检测，不连接电机控制节点：

```bash
source ~/inhand_ws/setup_ros.sh
roslaunch leap_hardware camera_tag_check.launch
```

保持该终端运行，在另一个终端打开图像查看器：

```bash
source ~/inhand_ws/setup_ros.sh
rosrun rqt_image_view rqt_image_view
```

在窗口中选择 `/tag_detections_image`。也可以在第二个终端执行 `rostopic echo -n 1 /tag_detections` 查看检测结果；`detections: []` 表示该帧没有识别到配置的标签。

项目使用 `tag36h11` AprilTag，方块 A–F 面对应 ID 34、44、36、32、42、40；配置的标签尺寸为 20 mm，指标签黑白边界的边长。标定标签为 ID 0，配置尺寸为 80 mm。应按实际打印尺寸核对这些参数，打印并固定标签后再检查识别。

当前 D405 的 **SDK 序列号**为 `130322273850`，已写入启动文件。19 组采样计算的 Park 外参已写入 `leap_hardware/config/rgmc_d405_calib.yaml` 供试验，尚未完成实体基准的绝对精度验证；原配置备份为 `~/inhand_ws/calibration_checks/rgmc_d405_calib_before_trial_20261121_163255_626772.yaml`。

## 不自动驱动电机的手眼标定

标定将相机观察到的标签位姿，与电机读数推算出的指尖位姿配对，用多组不同姿态计算相机相对于手掌的外参。采样期间相机和手掌必须固定，标签也必须始终固定在同一指尖上。

1. 可复用方块 A 面的 ID 34 标签：将整个方块牢固固定在第 4 指的末端硬质部件上，让标签始终朝向相机；该手指连接的电机 ID 为 8–11，其中 11 号电机连接最末端。普通抓握会使方块相对指尖滑动，不能代替刚性固定。若使用另一张 ID 34 标签，应保证相机画面中只出现一张 ID 34，并核对黑色外框边长与配置的 20 mm 一致。
2. 保持上面的 `camera_tag_check.launch` 正在运行。确认电机零位和正方向已按 README 设置，并支撑好手指；用户已确认完成该设置。不要强行转动有阻力或存在干涉的关节。
3. 在新终端运行：

   ```bash
   source ~/inhand_ws/setup_ros.sh
   roslaunch leap_hardware readonly_handeye.launch
   ```

   该辅助程序只读取第 4 指的 8、9、10、11 号电机，不发送电机位置或扭矩写指令，也不读取其他电机。它会检查这四个电机的扭矩关闭、位置模式和状态，并在这四个电机通信异常或读数跳变时停止提供关节数据；不要同时启动其他占用串口的程序。未读取其他电机不代表其状态正常。多圈位置反馈、关节零位、方向和机械装配与模型的一致性仍需人工确认。
4. 在安全范围内手动调整手指到多组不同姿态；每次保持标签可见并停稳后，点击窗口里的 **Take Sample**。尽量涵盖不同方向的转动，采集约 10–20 组；相机、手掌与标签的固定关系不要改变。
5. 点击 **Compute** 后，输出框会显示位置、方向的 RMS 及最大内部离散，默认算法是 Park，可在窗口中切换算法。离散并非独立的绝对误差，不能单凭数值断定实机可用。检查结果后点击 **Save**，结果保存在 `~/.ros/easy_handeye/inhand_readonly_calib_eye_on_base.yaml`，不会自动覆盖项目原有标定文件。需要核验标定结果和坐标方向，再决定是否将结果应用到项目中。

作为任务尺度参考，`leap_task_B/config/taskB_XL.yaml` 当前配置的翻转前 XY 居中阈值为 5 mm；控制代码使用配置的偏航容差的一半，即约 5.7°。这是判断方块是否居中的任务阈值，不是相机标定误差合格线。实际位姿误差应明显小于任务容差，并需独立测量；本轮拟合离散再小，也可能存在共同的系统偏差。

每次采样立即备份到 `~/inhand_ws/calibration_checks/autosave_*.json`；除两组空间变换外，还记录采样时间附近的 8–11 号电机编码器读数以及时间差。电机依次读取，因此时间戳不是各电机的精确同步采样时刻。若未找到足够接近的读数，会在日志中提示该样本缺少电机位置。标定程序异常退出时，之前成功备份的采样仍保留。

如果窗口意外关闭，且**相机、手掌和标签与指尖的固定关系都未变化，标签也未发生松动**，可以用日志中打印出的备份路径恢复采样。例如（将路径替换成实际文件）：

```bash
source ~/inhand_ws/setup_ros.sh
roslaunch leap_hardware readonly_handeye.launch restore_samples:=/home/irm/inhand_ws/calibration_checks/autosave_实际文件名.json
```

恢复时会检查坐标系，原备份不会被覆盖；恢复后继续采样会写入新的备份。若标签拆过、重新固定过或发生松动，应重新开始一轮，不能把两次采样混在一起。其他电机曾出现的磁编码异常仍需排查；8–11 号电机若出现相同异常，程序仍会停止。

如果要使用 ID 0 标签，可在原相机检测配置中使用尺寸正确的 ID 0，并以 `roslaunch leap_hardware readonly_handeye.launch tag_frame:=tag_0` 启动。第一次实际标定已保存，但其采样一致性较差，暂不应用。

### 检查标定一致性

采样结束并点击 **Compute** 和 **Save** 后，保持标定窗口运行，在另一个终端执行：

```bash
source ~/inhand_ws/setup_ros.sh
cd ~/irm-hand-driver-main
/usr/bin/python3 scripts/check_handeye_calibration.py
```

脚本只读取已保存的标定和窗口中的采样，不会发送电机指令或更改标定文件；它会将数据备份到 `~/inhand_ws/calibration_checks/`。`位置离散`和`方向离散`表示用每组数据反推出的“标签相对指尖”的变化，固定牢靠时应尽量小。数值是用于拟合的采样内部一致性，不能作为独立的绝对误差；还应在没有参与计算的新姿态下检查，并核对方块和手掌的实际位置与方向。普通重启会开始新一轮；需要继续原采样时，应按上面的条件显式恢复对应的自动备份。重新采样后应先点击 **Compute** 和 **Save**，以确保所读采样与标定文件对应。

第一次 15 组采样的位置离散 RMS 为 91.7 mm，方向离散 RMS 为 19.7°，相对 50 mm 方块过大，暂不用于控制。原始采样及当时的标定文件已备份至 `~/inhand_ws/calibration_checks/handeye_samples_20261121_150254.json`。采样时方块可能未固定牢固，这是一个需要排查的原因。

2026-11-21 15:15 保存的一轮使用 18 组采样和 Tsai-Lenz 算法，位置离散 RMS 为 136.7 mm、方向离散 RMS 为 26.5°，不适合用于实机控制。用相同采样离线计算 Park 算法时，内部离散为 8.2 mm、5.4°；逐次留出一组的交叉验证约为 10.1 mm、6.0°。该轮采样和原标定已备份至 `~/inhand_ws/calibration_checks/handeye_20261121_151620_308374.json`。

15:31 保存的最新一轮同样有 18 组采样，Tsai-Lenz 的位置离散 RMS 为 122.2 mm、方向离散 RMS 为 32.2°。用同一批数据离线计算的 Park 候选为 7.5 mm、3.6°，逐次留出一组的交叉验证约为 8.5 mm、4.0°。Park 候选保存在 `~/inhand_ws/calibration_checks/candidate_park_NOT_APPLIED_20261121_153311_443178.yaml`；采样和原标定备份为 `~/inhand_ws/calibration_checks/handeye_20261121_153219_254968.json`。这些结果均不是独立物理测量，Park 候选未应用，也不能仅凭这些数值断定实际精度达标。

16:00 的一轮用 Park 算法拟合 19 组采样，位置和方向内部离散分别为 RMS 5.0 mm、4.0°，最大 10.4 mm、10.9°。固定该候选外参和标签安装关系后，新增 8 个未用于拟合的姿态；新姿态相对原标签参考的差异为 RMS 6.0 mm、3.4°，最大 9.6 mm、4.2°。这是一轮留出姿态验证，仍共用相机、标签和机械手模型，不能代替实体基准的绝对测量。本轮候选来源保存在 `~/inhand_ws/calibration_checks/candidate_park_NOT_APPLIED_20261121_160437_532378.yaml`，其内容已作为试验配置写入项目的 `rgmc_d405_calib.yaml`；验证报告和新姿态保存在 `~/inhand_ws/calibration_checks/handeye_20261121_160736_042489.json`。

随后将方块 A 面朝上放到操作平面，连续两秒识别到 61 次 ID 34，测得的方块中心相对项目配置目标的水平差为约 14.8 mm；这只是一次读取，并非外参绝对误差。操作平台没有确定的中心标记，配置目标和平台实际位置的关系、方块摆放及标签相对方块的偏移尚未独立核对。

若要用操作平面和实物方块做进一步检查，应先确保相机和手掌没移动，检查操作平面与手掌缺口的对齐，以及实际方块边长、A 面标签尺寸和位置与项目配置一致。将方块 A 面朝相机，利用平面的固定参考和尺子确认方块位置，再用下面的只读命令计算候选外参下的方块位置：

```bash
source ~/inhand_ws/setup_ros.sh
cd ~/irm-hand-driver-main
python3 scripts/measure_candidate_cube.py \
  --calibration ~/inhand_ws/calibration_checks/candidate_park_NOT_APPLIED_20261121_160437_532378.yaml
```

需要保持相机检测和只读手眼标定窗口运行；工具不驱动电机，也不发布或应用标定。它输出的是**相对于任务配置中心**的差值，只有独立确认该配置中心与操作平面的实体基准一致，才能把两者比较用于评估定位误差；打印件位置、方块尺寸与标签偏移的偏差也会影响结果。该工具目前通过了合成坐标测试，尚未用居中放置的实体方块完成验证。

### 用新姿态检查旧的 Park 候选

13 组采样得到的 Park 候选保存在 `~/inhand_ws/calibration_checks/candidate_park_NOT_APPLIED_20261121_151238_193979.yaml`，并未应用到实机。用户确认两次采样之间相机与手掌的相对位置未变化；13 组和 18 组分别计算的 Park 结果，估计相机位置相差约 40.4 mm。各轮标签可以固定在指尖的不同位置，但每轮内部必须保持固定。这个差异不能单独确定哪一轮正确，候选不应直接用于实机运动。

验证时不必恢复标签原来的贴法：只要相机和手掌的相对位置不变，可以把标签重新牢固地固定在同一指尖的任意位置。在相机识别程序保持运行时，启动新的 `readonly_handeye.launch`，确认采样列表为空；使用未用于原计算的新姿态采集若干组，采样过程中保持标签相对指尖固定。**不要点击 Compute 或 Save**，在另一个终端运行：

```bash
source ~/inhand_ws/setup_ros.sh
cd ~/irm-hand-driver-main
/usr/bin/python3 scripts/check_handeye_calibration.py \
  --calibration ~/inhand_ws/calibration_checks/candidate_park_NOT_APPLIED_20261121_151238_193979.yaml \
  --independent-test
```

该检查固定使用旧的相机外参，从新采样估计本轮的标签安装关系并计算其离散，不会重新拟合或应用相机外参。它可以发现不一致，仍不能排除所有共同的系统误差；还需要用手掌上已知位置或外部测量检查绝对位置。此模式只验证了模拟数据和服务调用，尚未验证用户的新姿态。

## 实机运行前需要完成

1. 确认串口设备、电机 ID、零位、方向、机构活动范围、供电和断电方式。启动文件默认串口为 `/dev/ttyACM0`、波特率为 1,000,000；设备不同可分别用 `port:=实际设备路径` 和 `baudrate:=实际值` 覆盖。
2. 16:21 只读检查时，16 个电机均可通信、处于位置模式且扭矩关闭，状态字为 0；13 号电机反馈为 2136，程序启动目标约 3097（编码器计数）。按单圈反馈估算相差约 84.5°；部分电机反馈未包含完整圈数，不可仅凭此估算完整运动。启动前应重新核对实际位置、全路径和多圈状态。
3. 启动手部节点时会写入 P=30、I=0、D=70，并发送初始位置；`free_move:=true` 也不会阻止初始位置写入。项目原有的 `leap_calibration.launch` 也会启动手部节点；本节使用的 `readonly_handeye.launch` 为只读辅助程序。

ROS 工作空间中的 `leap_hardware/src/leap_hardware/FT_client.py` 已改为分别写加速度、速度和目标位置，保留电机现有的目标电流（44–45）和转矩限制（48–49），不再写入 1500。16:21 只读结果中，ID 0–11、15 的目标电流和 EEPROM 保护电流原始值均为 500，ID 12–14 为 1000；这些是寄存器原始值，不是实际电流的毫安数，也不能确定是出厂默认值。用户说明之前主要用 `FT_motor_test.py` 驱动同一套硬件，该程序同样保留原有电流设置。新 ROS 写入路径仅在模拟总线上测试，尚未驱动实机；项目根目录的 `scripts/FT_client.py` 仍会写入 1500。

独立的 `FT_motor_test.py` 已取消启动和菜单操作中自动修改多圈反馈。0、3、4、7、8、11、12、13 号原先处于多圈位置模式但只提供单圈反馈；已在扭矩关闭时把这些电机的 EEPROM 位置范围改成单圈，并完成回读，未改相位寄存器。4 号和 12 号随后按用户要求调整了限位，详见[范围记录](scripts/FT_motor_test_range_analysis.md)。16 个电机的低速同步 0° 复位已短时实机通过，但断扭矩后有明显回弹。`FT_throw.py` 是独立程序，仍使用其原有的反馈切换流程。

2026-11-21 用户提供了各电机的工作范围，角度和 `FT_motor_test.py` 一致，即 `(位置步数 - 2048) × 360/4096`。根据测试记录先做保守收窄；之后按用户要求调整了部分关节限位，详见[范围分析](scripts/FT_motor_test_range_analysis.md)。当前值保存在 [`scripts/FT_motor_test_joint_limits.json`](scripts/FT_motor_test_joint_limits.json)，由 `FT_motor_test.py` 和本机 `guarded_hand_trial.launch` 接口加载；软件 JSON 不会自行写入电机，原 `system.launch` 的手部节点及 `FT_throw.py` 不读取此文件。工作范围不能确保多关节或与方块的运动路径没有碰撞。

当日 17 时许的只读快照中，16 个电机均有正常反馈且扭矩关闭；ID 1、2、6、9、10、12 分别为 −16.96°、−20.65°、−22.32°、−17.93°、−23.82°、−24.61°，低于对应工作下限。这只是当时的状态，不能替代控制前的检查。校准保存的 27 个样本中也有部分 ID 8、9、10 的读数超出本工作范围；这本身不能证明标定无效，也不能扩大工作范围。

**暂不要直接启动全部电机：** ROS 节点仍会设置 PID 并发送所有电机的启动目标，位置命令还沿用速度原始值 1000 和加速度原始值 0；用户此前使用的 `FT_motor_test.py` 默认速度、加速度均为 1。需确认当前装配的运动范围、启动路径和断电方式后，再逐步进行有反馈的实机测试。之前出现过间歇性磁编码状态错误，一次只读正常不能证明已经排除。

系统 SciPy 1.3 缺少项目使用的新版旋转矩阵 API，已在 ROS 工作空间 `ros_utils.py` 中增加兼容；方块位姿发布和服务已在隔离 ROS 环境中使用真实相机采样回放测试，未驱动电机。

工作空间保留上游的 `publish_joint_state=false` 设置：强化学习代理会发布关节状态，上游注明多个独立硬件查询不受支持。系统安装、编译与策略检查的日志位于 `~/inhand_ws`。
