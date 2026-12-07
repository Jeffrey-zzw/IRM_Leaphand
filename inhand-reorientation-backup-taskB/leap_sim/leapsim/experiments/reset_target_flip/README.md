# FLIP_OUT 复位位置仿真

这个实验只使用 Isaac Gym，不启动机械手节点，也不连接电机。它使用上位机的 `FLIP_OUT` 模型、动作缩放、20 Hz 控制频率，以及项目自己的抓取逆运动学，比较当前翻转复位目标和 Git HEAD 中原始目标。

2026-11-25 的数据来自 `results/smooth_validated_20261125/` 和 `results/direct_with_recorded_20261125/`，图为 `results/flip_target_comparison.png`。结果 JSON 保留了模型校验值、初始状态、姿态、参数和成功时间；CSV 记录了方块轨迹。已标记 `INVALID.txt` 的目录是初始化阶段发现异常时的中间数据，不可用来判断结果。

## 测试内容

- 当前配置的翻转复位目标为 XY `(-52.5, 30.0)` mm；Git HEAD 的原始目标为 `(-50.0, 25.04605)` mm。实际复位代码使用目标 XY，Z 使用当前相机检测的高度。
- 每组测试中心和 XY 轴上各 2 mm 的四个偏移点。抓取姿态由每个方块位置分别计算；常规对照先按 1.5 s 将手从准备姿态移动到抓取姿态，然后执行网络。
- 初始高度取最近实机翻转准备时检测的约 88.62 mm，朝向取复位逻辑使用的最近 90°，即 -90°。
- 额外重放最近一次 `FLIP_OUT` 开始前记录的 16 个电机反馈和方块位姿。电机与相机采样时间不完全同步，仿真启动也会经过约 0.2 s 的稳定过程，因此这是近似重放。
- 成功要求 B 面法向与竖直方向夹角小于约 15.2°，A 面不再朝上，并在 20 Hz 下连续出现四帧。额外要求方块高度不低于仿真手掌区域，且相对初始 XY 偏移不超过 50 mm；这不是实际操作平面范围的精确模型。
- 为观察策略后续轨迹，仿真没有在首次成功时取消策略。真实上位机检测成功后会请求停止，因此图中成功后的动作不是实机完整状态机的预测。

常规对照在当前和原始目标各完成了 5 次，均达到上述判定；记录状态的近似重放也达到判定。这只是少量固定条件下的结果，不能用作实机成功率，也不能证明手指之间不会发生碰撞。仿真中质量和摩擦使用固定值，未模拟相机标签遮挡、实机 HLS 电机速度/加速度/电流限制、机械间隙和完整上位机复位状态机。

## 重跑

```bash
source ~/inhand_ws/setup_rlgpu.sh
cd ~/inhand_ws/src/inhand_reorientation/leap_sim/leapsim

python experiments/reset_target_flip/evaluate.py \
  --approach-mode smooth \
  --output experiments/reset_target_flip/results/my_smooth_run

python experiments/reset_target_flip/evaluate.py \
  --approach-mode direct --include-recorded-start \
  --output experiments/reset_target_flip/results/my_recorded_run

python experiments/reset_target_flip/plot_results.py \
  --smooth experiments/reset_target_flip/results/my_smooth_run \
  --recorded experiments/reset_target_flip/results/my_recorded_run \
  --output experiments/reset_target_flip/results/my_comparison.png
```

脚本默认选择最新一条有方块位姿记录的 `FLIP_OUT` 抓取事件；实际选中的来源、复位目标和物体初始位姿可在对应的 `result.json` 中核对。复用输出目录会覆盖其中同名结果文件。
