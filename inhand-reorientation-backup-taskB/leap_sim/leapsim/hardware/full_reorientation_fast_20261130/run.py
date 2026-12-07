#!/usr/bin/env python3
"""Run the faster full flow while keeping the original entry point unchanged."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))

import full_reorientation_flow as flow


if __name__ == "__main__":
    try:
        print("启动全流程加速版：连续搬运并跳过已到位的准备动作。", flush=True)
        flow.main()
    except (OSError, ValueError, RuntimeError, flow.rospy.ROSException) as exc:
        print("无法运行全流程加速版：{}".format(exc), file=sys.stderr, flush=True)
        sys.exit(1)
