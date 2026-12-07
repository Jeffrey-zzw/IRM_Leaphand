#!/usr/bin/env python3
"""Read an AprilTag and calculate a cube pose using a candidate camera transform.

This diagnostic does not publish TF, drive motors, or modify any calibration.
The configured task center is only a software reference until its physical
location on the operation plane has independently been established.
"""

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import transforms3d as tfs
import yaml


def matrix_from_xyz_quaternion(xyz, xyzw):
    xyz = np.asarray(xyz, dtype=float)
    xyzw = np.asarray(xyzw, dtype=float)
    if xyz.shape != (3,) or xyzw.shape != (4,) or not np.isfinite(xyz).all() or not np.isfinite(xyzw).all():
        raise ValueError("变换包含无效数据")
    if abs(np.linalg.norm(xyzw) - 1.0) > 1e-3:
        raise ValueError("变换的四元数未归一化")
    x, y, z, w = xyzw
    result = np.eye(4)
    result[:3, :3] = tfs.quaternions.quat2mat([w, x, y, z])
    result[:3, 3] = xyz
    return result


def message_to_matrix(msg):
    p, q = msg.translation, msg.rotation
    return matrix_from_xyz_quaternion([p.x, p.y, p.z], [q.x, q.y, q.z, q.w])


def xyz_rpy_matrix(xyz, rpy):
    result = np.eye(4)
    result[:3, :3] = tfs.euler.euler2mat(*rpy, axes="sxyz")
    result[:3, 3] = xyz
    return result


def tag_from_cube(face_config):
    """Use the exact face and AprilTag offsets of object_pose_publisher.py."""
    cube_from_face = xyz_rpy_matrix(face_config["xyz"], face_config["rpy"])
    face_from_tag = xyz_rpy_matrix([0.01, 0.01, 0.0], [0.0, 0.0, math.pi / 2])
    return np.linalg.inv(cube_from_face @ face_from_tag)


def world_from_cube(world_from_palm, palm_from_camera, camera_from_tag, tag_from_object):
    return world_from_palm @ palm_from_camera @ camera_from_tag @ tag_from_object


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True, help="待验证的候选标定文件")
    parser.add_argument("--duration", type=float, default=2.0, help="停稳后采集的时间，单位秒")
    args = parser.parse_args()
    if not 0.5 <= args.duration <= 10:
        parser.error("采集时长须在 0.5–10 秒之间")

    import rospy
    import rospkg
    import tf2_ros

    with args.calibration.open() as stream:
        config = yaml.safe_load(stream)
    params, value = config["parameters"], config["transformation"]
    if params["eye_on_hand"] or params["robot_base_frame"] != "palm_lower":
        raise ValueError("该检查需要 palm_lower 的 eye-on-base 相机标定")
    palm_from_camera = matrix_from_xyz_quaternion([value[k] for k in ("x", "y", "z")],
                                                  [value[k] for k in ("qx", "qy", "qz", "qw")])
    packages = rospkg.RosPack()
    face_path = Path(packages.get_path("leap_hardware")) / "config/cube_face_offset.yaml"
    target_path = Path(packages.get_path("leap_task_B")) / "config/taskB_XL.yaml"
    with face_path.open() as stream:
        face = yaml.safe_load(stream)["faces"]["A"]
    with target_path.open() as stream:
        target = np.asarray(yaml.safe_load(stream)["object_center_pos"], dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("任务配置中的方块中心无效")
    tag_from_object = tag_from_cube(face)

    rospy.init_node("inhand_candidate_cube_measurement", anonymous=True, disable_signals=True)
    buffer = tf2_ros.Buffer()
    listener = tf2_ros.TransformListener(buffer)
    try:
        world_from_palm = message_to_matrix(buffer.lookup_transform(
            "world", "palm_lower", rospy.Time(0), rospy.Duration(8)).transform)
    except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as exc:
        print("无法获取手掌坐标，请保持只读标定窗口运行：{}".format(exc), file=sys.stderr)
        return 1

    print("正在读取 ID 34；请保持方块静止且 A 面持续朝向相机。")
    deadline = time.monotonic() + 10 + args.duration
    start = None
    last_stamp = None
    complete = False
    positions, yaws = [], []
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        try:
            tag = buffer.lookup_transform(params["tracking_base_frame"], "tag_34", rospy.Time(0),
                                          rospy.Duration(0.2))
            stamp = tag.header.stamp
            age = (rospy.Time.now() - stamp).to_sec()
            if stamp.to_sec() <= 0 or age < -0.1 or age > 0.3 or stamp == last_stamp:
                time.sleep(0.03)
                continue
            if last_stamp is not None and (stamp - last_stamp).to_sec() > 0.3:
                # Require a continuous observation, rather than joining poses
                # across a period when the tag may have moved out of view.
                start = None
                positions, yaws = [], []
            last_stamp = stamp
            if start is None:
                start = time.monotonic()
            cube = world_from_cube(world_from_palm, palm_from_camera,
                                   message_to_matrix(tag.transform), tag_from_object)
            positions.append(cube[:3, 3])
            yaws.append(math.atan2(cube[1, 0], cube[0, 0]))
            if time.monotonic() - start >= args.duration:
                complete = True
                break
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            pass
        time.sleep(0.03)
    if len(positions) < 5:
        print("ID 34 连续识别不足；请让 A 面朝向相机并保持可见后重试。", file=sys.stderr)
        return 1
    # If detection was interrupted, do not silently report a partial interval.
    if not complete:
        print("采样过程中 ID 34 中断，无法完成连续测量。", file=sys.stderr)
        return 1
    samples = np.asarray(positions)
    mean = samples.mean(axis=0)
    delta = (mean - target) * 1000.0
    yaw = math.degrees(math.atan2(np.mean(np.sin(yaws)), np.mean(np.cos(yaws))))
    print("有效检测: {} 次；预测方块中心 world 坐标 (mm): [{:.1f}, {:.1f}, {:.1f}]".format(
        len(positions), *(mean * 1000.0)))
    print("相对任务配置中心 XYZ 差值 (mm): [{:+.1f}, {:+.1f}, {:+.1f}]；水平距离 {:.1f} mm".format(
        *delta, float(np.linalg.norm(delta[:2]))))
    print("预测方块偏航: {:+.1f}°；采样期间 XYZ 变化范围 (mm): {}".format(
        yaw, np.round(np.ptp(samples, axis=0) * 1000.0, 1).tolist()))
    print("注意：这是相对软件配置中心的差值；须先独立核对配置中心是否对应操作平面的实际中心。")
    print("方块尺寸、标签尺寸及安装位置也必须与项目配置一致；本工具不控制电机。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
