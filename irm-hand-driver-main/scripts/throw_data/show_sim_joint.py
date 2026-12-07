#!/usr/bin/env python3
"""Show a motor's positive direction on the simulated LEAP Hand."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = Path("/home/wang-wenbo/leap_hand_mujoco/models/scene_left_hls3915.xml")


def joint_info(model, profile, motor_id, degrees):
    joints = json.loads(profile.read_text(encoding="utf-8"))["joints"]
    matches = [joint for joint in joints if joint["id"] == motor_id]
    if len(matches) != 1:
        raise ValueError("映射文件中找不到唯一的电机 ID")
    joint = matches[0]
    name, direction = joint["actuator"], joint.get("direction")
    if type(direction) is not int or direction not in (-1, 1):
        raise ValueError("映射文件缺少有效的电机方向")
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if aid < 0:
        raise ValueError(f"模型中找不到执行器 {name}")
    joint_id = model.actuator_trnid[aid, 0]
    qpos = model.jnt_qposadr[joint_id]
    angle = direction * math.radians(degrees)
    if model.jnt_limited[joint_id] and not model.jnt_range[joint_id, 0] <= angle <= model.jnt_range[joint_id, 1]:
        raise ValueError("所选角度超出仿真模型范围")
    return name, int(qpos), angle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True, type=int, help="实机电机 ID：0–15")
    parser.add_argument("--degrees", type=float, default=10.0, help="电机正方向角度，默认 10°")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--profile", type=Path, default=HERE / "mapping.example.json")
    parser.add_argument("--headless-check", action="store_true", help="只检查模型和角度，不打开窗口")
    args = parser.parse_args()
    if not math.isfinite(args.degrees) or not 0 < args.degrees <= 30:
        parser.error("仿真角度必须大于 0 且不超过 30°")
    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    name, qpos, angle = joint_info(model, args.profile, args.id, args.degrees)
    print(f"ID {args.id} 对应 {name}：电机正方向 +{args.degrees:g}°，"
          f"对应仿真关节 {math.degrees(angle):+g}°。", flush=True)
    print("这是仿真运动学预览，不连接电机。", flush=True)
    if args.headless_check:
        data.qpos[qpos] = angle
        mujoco.mj_forward(model, data)
        if not np.isfinite(data.qpos).all():
            raise ValueError("仿真关节位置无效")
        return
    if os.environ.get("XDG_SESSION_TYPE") == "wayland" and os.environ.get("DISPLAY"):
        os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
    from mujoco import viewer as mj_viewer

    start = time.monotonic()
    with mj_viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            phase = (1 - math.cos(2 * math.pi * (time.monotonic() - start) / 4)) / 2
            with viewer.lock():
                data.qpos[qpos] = angle * phase
                mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()
