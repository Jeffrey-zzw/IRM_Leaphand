#!/usr/bin/env python3
"""Check consistency of saved eye-on-base calibration samples without writes.

This tool reads the calibration server's get_sample_list service, saves a
local snapshot, and computes the spread of the
tag pose in the fingertip frame. It does not control the hand or change the
saved calibration. Source the in-hand ROS workspace before running it.
"""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import numpy as np
import transforms3d as tfs
import yaml


DEFAULT_CALIBRATION = Path.home() / ".ros/easy_handeye/inhand_readonly_calib_eye_on_base.yaml"
DEFAULT_SNAPSHOT_DIR = Path.home() / "inhand_ws/calibration_checks"


def transform_matrix(translation, quaternion_xyzw):
    xyz = np.asarray(translation, dtype=float)
    xyzw = np.asarray(quaternion_xyzw, dtype=float)
    if xyz.shape != (3,) or xyzw.shape != (4,) or not np.isfinite(xyz).all() or not np.isfinite(xyzw).all():
        raise ValueError("变换包含无效的位置或四元数")
    if abs(np.linalg.norm(xyzw) - 1.0) > 1e-3:
        raise ValueError("变换四元数未归一化")
    x, y, z, w = xyzw
    result = np.eye(4)
    result[:3, :3] = tfs.quaternions.quat2mat([w, x, y, z])
    result[:3, 3] = xyz
    return result


def angular_distance_degrees(first, second):
    relative = first.T @ second
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(float(cosine)))


def mean_pose(poses):
    translation = np.mean([pose[:3, 3] for pose in poses], axis=0)
    u, _, vh = np.linalg.svd(sum(pose[:3, :3] for pose in poses))
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vh)
    return translation, u @ correction @ vh


def sample_consistency(robot_from_base, base_from_camera, camera_from_tag):
    """Return spread of fingertip-from-tag poses for an eye-on-base setup.

    The easy_handeye eye-on-base sampler stores fingertip-from-palm and
    camera-from-tag; the saved calibration is palm-from-camera.
    """
    if len(robot_from_base) != len(camera_from_tag) or len(robot_from_base) < 3:
        raise ValueError("至少需要三组数量相同的机器人和相机采样")
    tag_in_fingertip = [robot @ base_from_camera @ camera
                        for robot, camera in zip(robot_from_base, camera_from_tag)]
    translations = np.array([pose[:3, 3] for pose in tag_in_fingertip])
    mean_translation, mean_rotation = mean_pose(tag_in_fingertip)
    position_mm = np.linalg.norm(translations - mean_translation, axis=1) * 1000.0
    orientation_deg = np.array([
        angular_distance_degrees(mean_rotation, pose[:3, :3]) for pose in tag_in_fingertip
    ])
    robot_angles = [angular_distance_degrees(first[:3, :3], second[:3, :3])
                    for i, first in enumerate(robot_from_base)
                    for second in robot_from_base[i + 1:]]
    return {
        "sample_count": len(tag_in_fingertip),
        "position_rms_mm": float(np.sqrt(np.mean(position_mm ** 2))),
        "position_median_mm": float(np.median(position_mm)),
        "position_max_mm": float(np.max(position_mm)),
        "orientation_rms_deg": float(np.sqrt(np.mean(orientation_deg ** 2))),
        "orientation_median_deg": float(np.median(orientation_deg)),
        "orientation_max_deg": float(np.max(orientation_deg)),
        "max_robot_rotation_deg": float(max(robot_angles)),
        "position_by_sample_mm": position_mm.tolist(),
        "orientation_by_sample_deg": orientation_deg.tolist(),
    }


def prediction_against_reference(old_robot, old_camera, new_robot, new_camera, base_from_camera):
    """Predict new tag poses against the old fixed mount, without refitting either."""
    if len(old_robot) != len(old_camera) or len(old_robot) < 3:
        raise ValueError("原始参考至少需要三组配对采样")
    if len(new_robot) != len(new_camera) or len(new_robot) < 3:
        raise ValueError("验证至少需要三组配对采样")
    old_poses = [a @ base_from_camera @ b for a, b in zip(old_robot, old_camera)]
    new_poses = [a @ base_from_camera @ b for a, b in zip(new_robot, new_camera)]
    old_position, old_rotation = mean_pose(old_poses)
    new_position, new_rotation = mean_pose(new_poses)
    distances = np.array([np.linalg.norm(value[:3, 3] - old_position) * 1000.0
                          for value in new_poses])
    angles = np.array([angular_distance_degrees(old_rotation, value[:3, :3])
                       for value in new_poses])
    return {
        "sample_count": len(new_poses),
        "position_rms_mm": float(np.sqrt(np.mean(distances ** 2))),
        "position_max_mm": float(np.max(distances)),
        "orientation_rms_deg": float(np.sqrt(np.mean(angles ** 2))),
        "orientation_max_deg": float(np.max(angles)),
        "mean_mount_shift_mm": float(np.linalg.norm(new_position - old_position) * 1000.0),
        "mean_mount_shift_deg": angular_distance_degrees(old_rotation, new_rotation),
        "position_by_sample_mm": distances.tolist(),
        "orientation_by_sample_deg": angles.tolist(),
    }


def from_message(message):
    return {
        "translation": [message.translation.x, message.translation.y, message.translation.z],
        "quaternion_xyzw": [message.rotation.x, message.rotation.y, message.rotation.z, message.rotation.w],
    }


def matrix_from_record(record):
    # Support the first snapshot as well as snapshots created by this tool.
    quaternion = record.get("quaternion_xyzw", record.get("rotation_xyzw"))
    return transform_matrix(record["translation"], quaternion)


def require_matching_frames(original, candidate):
    keys = ("eye_on_hand", "robot_base_frame", "robot_effector_frame",
            "tracking_base_frame", "tracking_marker_frame")
    if any(original["parameters"][key] != candidate["parameters"][key] for key in keys):
        raise ValueError("备份采样与候选标定使用的坐标系不一致")


def exclude_reference_prefix(robots, cameras, reference, candidate):
    """Keep only new live samples after verifying the frozen training prefix."""
    require_matching_frames(reference["saved_calibration"], candidate)
    old_robots = reference["fingertip_from_palm"]
    old_cameras = reference["camera_from_tag"]
    if len(old_robots) != len(old_cameras) or len(robots) != len(cameras):
        raise ValueError("参考采样或当前采样的数量不一致")
    if len(robots) < len(old_robots):
        raise ValueError("当前窗口缺少原始采样，不能按原采样数量划分验证数据")
    computed = reference.get("computed_candidate_not_applied")
    if not computed:
        raise ValueError("参考备份中没有对应的计算结果")
    original = computed["calibration"]
    require_matching_frames(original, candidate)

    def candidate_matrix(config):
        value = config["transformation"]
        return transform_matrix([value[key] for key in ("x", "y", "z")],
                                [value[key] for key in ("qx", "qy", "qz", "qw")])

    if not np.allclose(candidate_matrix(original), candidate_matrix(candidate), rtol=0, atol=1e-8):
        raise ValueError("指定的候选外参与参考备份中计算的外参不一致")
    for index, (robot, camera, old_robot, old_camera) in enumerate(
            zip(robots, cameras, old_robots, old_cameras), start=1):
        if (not np.allclose(matrix_from_record(robot), matrix_from_record(old_robot), rtol=0, atol=1e-8)
                or not np.allclose(matrix_from_record(camera), matrix_from_record(old_camera), rtol=0, atol=1e-8)):
            raise ValueError("当前窗口第 {} 组采样与原始参考不一致，不能自动划分验证数据".format(index))
    count = len(old_robots)
    return robots[count:], cameras[count:], count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, help="要检查的标定文件，默认使用当前保存的文件")
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    parser.add_argument("--snapshot", type=Path, help="离线检查已备份的标定和采样")
    parser.add_argument("--independent-test", action="store_true",
                        help="用指定的固定外参检查当前采样，不重新计算或保存外参")
    parser.add_argument("--reference-samples", type=Path,
                        help="核对并排除本窗口中已用于拟合的原始采样，只检查后来新增的采样")
    parser.add_argument("--same-marker-mount", action="store_true",
                        help="标签未重新固定时，同时对比新增采样与原采样的标签安装关系")
    args = parser.parse_args()
    if args.independent_test and (not args.calibration or args.snapshot):
        parser.error("独立采样检查需要指定 --calibration，并从当前标定窗口读取采样")
    if args.reference_samples and not args.independent_test:
        parser.error("--reference-samples 只能与 --independent-test 一起使用")
    if args.same_marker_mount and not args.reference_samples:
        parser.error("--same-marker-mount 需要指定 --reference-samples")

    excluded_reference_count = 0
    if args.snapshot:
        with args.snapshot.open() as stream:
            saved = json.load(stream)
        config = saved["saved_calibration"]
        if args.calibration:
            with args.calibration.open() as stream:
                candidate = yaml.safe_load(stream)
            require_matching_frames(config, candidate)
            config = candidate
        robots = saved.get("fingertip_from_palm", saved.get("robot_effector_from_base"))
        cameras = saved["camera_from_tag"]
    else:
        import rospy
        from easy_handeye_msgs.srv import TakeSample

        with (args.calibration or DEFAULT_CALIBRATION).open() as stream:
            config = yaml.safe_load(stream)
        name = config["parameters"]["namespace"].rstrip("/") + "/get_sample_list"
        rospy.init_node("handeye_consistency_check", anonymous=True, disable_signals=True)
        try:
            rospy.wait_for_service(name, timeout=5)
            samples = rospy.ServiceProxy(name, TakeSample)().samples
        except (rospy.ROSException, rospy.ServiceException) as exc:
            print("无法读取采样，请保持标定窗口运行：{}".format(exc), file=sys.stderr)
            return 1
        if args.independent_test:
            prefix = config["parameters"]["namespace"].rstrip("/") + "/"
            for key in ("eye_on_hand", "robot_base_frame", "robot_effector_frame", "tracking_base_frame"):
                if rospy.get_param(prefix + key, None) != config["parameters"][key]:
                    print("当前标定窗口与候选外参的 {} 不一致，不能比较。".format(key), file=sys.stderr)
                    return 1
        robots = [from_message(value) for value in samples.hand_world_samples]
        cameras = [from_message(value) for value in samples.camera_marker_samples]
        if args.reference_samples:
            try:
                with args.reference_samples.open() as stream:
                    reference = json.load(stream)
                robots, cameras, excluded_reference_count = exclude_reference_prefix(
                    robots, cameras, reference, config)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print("无法安全区分拟合采样和验证采样：{}".format(exc), file=sys.stderr)
                return 1
        if len(robots) < 3 or len(robots) != len(cameras):
            instructions = ("请继续采集新姿态，无需点击 Compute 或 Save。" if args.independent_test
                            else "请先完成采样，并点击 Compute 和 Save。")
            print("当前只有 {} 组关节采样和 {} 组标签采样，尚不足以检查。{}".format(
                len(robots), len(cameras), instructions), file=sys.stderr)
            return 1

    params = config["parameters"]
    if params["eye_on_hand"]:
        raise ValueError("此检查仅支持相机固定在手掌外的 eye-on-base 标定")
    if "transformation" not in config:
        raise ValueError("此文件是采样自动备份，请用 --calibration 指定要检查的候选标定")
    calibration = config["transformation"]
    pose = transform_matrix([calibration[k] for k in ("x", "y", "z")],
                            [calibration[k] for k in ("qx", "qy", "qz", "qw")])
    result = sample_consistency(
        [matrix_from_record(value) for value in robots],
        pose,
        [matrix_from_record(value) for value in cameras],
    )
    reference_prediction = None
    if args.same_marker_mount:
        reference_prediction = prediction_against_reference(
            [matrix_from_record(value) for value in reference["fingertip_from_palm"]],
            [matrix_from_record(value) for value in reference["camera_from_tag"]],
            [matrix_from_record(value) for value in robots],
            [matrix_from_record(value) for value in cameras], pose)
    if args.snapshot:
        snapshot = args.snapshot
    else:
        args.snapshot_dir.mkdir(parents=True, exist_ok=True)
        snapshot = args.snapshot_dir / ("handeye_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
        with snapshot.open("x") as stream:
            json.dump({"saved_calibration": config, "fingertip_from_palm": robots,
                       "camera_from_tag": cameras, "consistency": result,
                       "evaluation_mode": "fixed_candidate" if args.independent_test else "saved_calibration",
                       "calibration_source": str(args.calibration or DEFAULT_CALIBRATION),
                       "excluded_reference_samples": excluded_reference_count,
                       "reference_samples_source": str(args.reference_samples) if args.reference_samples else None,
                       "prediction_against_original_mount": reference_prediction},
                      stream, ensure_ascii=False, indent=2, allow_nan=False)

    print("采样数量: {}".format(result["sample_count"]))
    if excluded_reference_count:
        print("已核对并排除原始拟合采样: {} 组".format(excluded_reference_count))
    print("位置离散 (毫米): RMS {:.1f}, 中位数 {:.1f}, 最大 {:.1f}".format(
        result["position_rms_mm"], result["position_median_mm"], result["position_max_mm"]))
    print("方向离散 (度):   RMS {:.1f}, 中位数 {:.1f}, 最大 {:.1f}".format(
        result["orientation_rms_deg"], result["orientation_median_deg"], result["orientation_max_deg"]))
    print("采样中指尖最大相对转角: {:.1f}°".format(result["max_robot_rotation_deg"]))
    if reference_prediction:
        print("相对原固定标签参考: 位置 RMS {:.1f} mm、最大 {:.1f} mm；"
              "方向 RMS {:.1f}°、最大 {:.1f}°".format(
                  reference_prediction["position_rms_mm"], reference_prediction["position_max_mm"],
                  reference_prediction["orientation_rms_deg"], reference_prediction["orientation_max_deg"]))
        print("两批标签参考平均差异: {:.1f} mm、{:.1f}°（要求标签安装关系不变）".format(
            reference_prediction["mean_mount_shift_mm"], reference_prediction["mean_mount_shift_deg"]))
    print("原始采样备份: {}".format(snapshot))
    print("这是采样的内部一致性，并非独立的绝对误差。")
    if args.independent_test:
        print("固定外参检查：请确保本次姿态未用于拟合候选外参，且标签在本轮始终固定。")
        if args.same_marker_mount:
            print("原标签参考比较要求标签在两批采样之间也没有移动；不需要点击 Compute 或 Save。")
        else:
            print("标签可以重新固定在指尖的其他位置；本轮不需要点击 Compute 或 Save。")
    elif not args.snapshot:
        print("请确认当前采样与保存文件对应；重新采样后应先点击 Compute 和 Save。")
    print("标签安装牢固、手掌与相机固定，并用未参与拟合的姿态检查，才能更可靠地评估。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
