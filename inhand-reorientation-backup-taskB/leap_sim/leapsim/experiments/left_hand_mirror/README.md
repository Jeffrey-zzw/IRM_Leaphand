# 左右手策略镜像仿真

这是独立的 Isaac Gym 仿真，不启动 ROS 电机节点，也不访问真实机械手。右手模型来自 `assets/leap_hand/leaphand_high_palm.urdf`；左手模型由该模型及其碰撞网格镜像生成。

仿真约定左手关节坐标 `q_left = -q_right`。运行时会将左手观测映射到原模型坐标，再将动作映射回左手。这个符号约定是测试所用的模型约定；实际左手电机的 ID、方向、零位及限位仍需按实物建立映射。

左右手使用配对的初始抓取姿态、方块尺寸和接触参数。方块质量固定为 0.05 kg，刚性摩擦系数为 0.4，软指尖摩擦系数为 1.2；不施加额外随机扰动。方块尺寸在标准 50 mm 的 0.975–1.025 倍内抽样。评估从原项目抓取缓存中的已抓住姿态开始，仅测试神经网络动作原语，不包括相机检测和高层重新抓取。

为使两侧碰撞体严格配对，生成脚本镜像右手的 Isaac Gym Preview 4 V-HACD 碰撞分解结果，并只创建本实验左手模型对应的缓存文件。它不会覆盖已有的不同缓存文件。如果右手 V-HACD 缓存不存在，应先运行一次右手评估。

## 本机测试结果

每条轨迹最多运行 200 个控制周期，约 10 秒。翻转按原仿真程序的目标条件计数，姿态容差为 0.4 rad（约 23°），不能理解成每次都精确转到 90°。旋转按首次终止前累计达到目标方向 90° 计数。

| 原右手策略 | 右手 | 镜像左手 | 初始姿态数 |
|---|---:|---:|---:|
| 向外翻转，达到原程序成功条件 | 62 | 62 | 64 |
| 顺时针旋转，达到 90° | 64 | 64 | 64 |
| 逆时针旋转，达到 90° | 20 | 20 | 32 |

以同一世界坐标观察时，镜像会使绕竖直轴的顺、逆时针方向互换。两侧结果接近，但逆时针策略本身在部分初始姿态下没有达到 90°。

## 重跑

```bash
source ~/inhand_ws/setup_rlgpu.sh
cd ~/inhand_ws/src/inhand_reorientation/leap_sim/leapsim

# 首次运行右手会建立原始碰撞网格缓存。
python experiments/left_hand_mirror/evaluate.py --policy flip --hand right --envs 32 --steps 200 --seed 42 --output experiments/left_hand_mirror/results/flip_right.json

# 生成镜像左手网格、关节轴和对应的碰撞缓存。
python experiments/left_hand_mirror/generate_mirror.py

python experiments/left_hand_mirror/evaluate.py --policy flip --hand left --envs 32 --steps 200 --seed 42 --output experiments/left_hand_mirror/results/flip_left.json
```

`--policy` 也可用 `cw` 或 `ccw`；左右手比较时应使用相同的 `--seed`、`--envs` 和 `--steps`。结果 JSON 包含每组初始姿态、角度、是否达到目标和终止情况。
