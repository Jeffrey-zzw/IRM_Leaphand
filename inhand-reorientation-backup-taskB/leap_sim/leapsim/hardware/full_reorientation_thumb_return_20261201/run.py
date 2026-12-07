#!/usr/bin/env python3
"""Run the independent full flow with thumb return collision checks."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import full_reorientation_flow as flow


if __name__ == "__main__":
    try:
        print("启动拇指返回避碰版：中指复位返回阶段检查拇指与方块，模型阈值 −6 mm。", flush=True)
        flow.main()
    except (OSError, ValueError, RuntimeError, flow.rospy.ROSException) as exc:
        print("无法运行全流程加速版：{}".format(exc), file=sys.stderr, flush=True)
        sys.exit(1)
