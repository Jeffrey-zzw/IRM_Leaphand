# 工作空间配置快照

此目录中的 `setup_ros.sh`、`setup_rlgpu.sh` 和 `rlgpu-requirements.lock.txt` 是
`~/inhand_ws/` 中同名文件的备份快照。它们与原文件不会自动同步。修改原文件后，
在提交驱动仓库之前更新快照：

```bash
cp -p ~/inhand_ws/setup_ros.sh ~/inhand_ws/setup_rlgpu.sh \
  ~/inhand_ws/rlgpu-requirements.lock.txt ~/irm-hand-driver-main/workspace_setup/
```

恢复时可将这三个文件复制回 `~/inhand_ws/`。`setup_rlgpu.sh` 使用本机的
`/home/irm/miniconda3` 路径；其他电脑需要检查路径、安装依赖并重新编译工作空间。
更详细的环境记录见本仓库根目录的 `INHAND_ENVIRONMENT.md`。

工作空间的主要源码在独立的 Git 仓库 `~/inhand_ws/src/inhand_reorientation`，
需要单独提交和备份。评测仓库 `~/inhand_ws/src/RGMC_In-Hand_Manipulation_2024`
当前没有本地修改，可从 <https://github.com/Rice-RobotPI-Lab/RGMC_In-Hand_Manipulation_2024>
获取；本机使用 `real-eval` 分支、提交 `b2a04f5580ee03f89ba060b6708fc8f1ecd4a18d`。

策略权重和抓取缓存不包含在源码备份中，可按 `inhand_reorientation/README.md`
提供的 Datasets 链接重新下载。ROS、Miniconda、Isaac Gym 等环境以及构建结果、
运行日志均需另外安装、重建或备份。

`inhand_reorientation` 中的仿真实验结果目录默认不纳入备份；其中有少量被脚本
直接读取的结果文件作为例外纳入。部分实验或回放还依赖未备份的原始电机会话日志，
仅恢复源码不能保证这些历史实验可重现。
