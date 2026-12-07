#!/usr/bin/python3
"""Move the fourth finger through recorded poses and calibrate a fixed camera."""

from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

import rospy
import serial
import tf2_ros
import yaml
from sensor_msgs.msg import JointState

from easy_handeye.handeye_calibration import HandeyeCalibration, HandeyeCalibrationParameters
from easy_handeye.handeye_calibration_backend_opencv import HandeyeCalibrationBackendOpenCV
from leap_hardware.auto_handeye import (MOTOR_IDS, SCALE, evaluate_validation,
                                         interpolate_ticks, load_plan, nearest_pose)
from leap_hardware.calibration_quality import evaluate_eye_on_base
from leap_hardware.guarded_ft import GuardedFT, GuardError, RAD_SCALE
from leap_hardware.scservo_sdk import sms_sts


LEAP_ZERO = 3.14159


class FingerGuard(GuardedFT):
    IDS = MOTOR_IDS

    def _check_position(self, motor_id, ticks, source="position"):
        # Automatic calibration has no added software joint-angle ranges.
        # Preserve the driver's single-turn representation and motor settings.
        if not 0 <= ticks <= 4095:
            raise GuardError("ID {} {} {} is not single-revolution".format(motor_id, source, ticks))
        firmware_low, firmware_high, phase = self.config[motor_id]
        if firmware_low == firmware_high == 0:
            if not phase & 0x10:
                raise GuardError("ID {} multi-turn feedback incomplete".format(motor_id))
        elif not firmware_low <= ticks <= firmware_high:
            raise GuardError("ID {} {} {} outside motor limit {}..{}".format(
                motor_id, source, ticks, firmware_low, firmware_high))

    def connect(self):
        # Lock before resetting the serial input buffer. The shared SDK normally
        # takes its lock only after opening and flushing the device.
        self.port.ser = serial.Serial(port=self.port_name, baudrate=self.baudrate,
                                      bytesize=serial.EIGHTBITS, timeout=0,
                                      exclusive=True)
        self.port.is_open = True
        self.port.ser.reset_input_buffer()
        self.port.tx_time_per_byte = 10000.0 / self.baudrate
        self.packet = sms_sts(self.port)

    def set_targets(self, ticks):
        if len(ticks) != len(self.IDS):
            raise GuardError("Expected four targets")
        with self.lock:
            if self.fault or self.active != set(self.IDS):
                raise GuardError("Fourth-finger motors are not active")
            if self.latest is None or time.monotonic() - self.latest_time > 0.4:
                raise GuardError("Motor feedback is stale; refusing movement")
            self._write_positions(dict(zip(self.IDS, ticks)))


def write_atomic(path, writer):
    path = Path(path)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                         prefix=".auto-handeye-", delete=False) as stream:
            temp = stream.name
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, str(path))
    finally:
        if temp and os.path.exists(temp):
            os.unlink(temp)


def transform_record(stamped):
    p, q = stamped.transform.translation, stamped.transform.rotation
    return {"parent_frame": stamped.header.frame_id, "child_frame": stamped.child_frame_id,
            "stamp_secs": stamped.header.stamp.to_sec(), "translation": [p.x, p.y, p.z],
            "quaternion_xyzw": [q.x, q.y, q.z, q.w]}


def check_tag_settings():
    prefix = "/apriltag_ros_continuous_node/"
    family = rospy.get_param(prefix + "tag_family", "")
    tags = rospy.get_param(prefix + "standalone_tags", [])
    if (family != "tag36h11" or not isinstance(tags, list) or len(tags) != 1 or
            tags[0].get("id") != 0 or abs(float(tags[0].get("size", 0)) - 0.019) > 1e-6 or
            not rospy.get_param(prefix + "publish_tf", False)):
        raise RuntimeError("需先启动 ID 0、19 mm 的相机检测程序，且启用 TF")


def check_port_unused(port):
    # Cooperating ROS drivers also use an exclusive lock. fuser catches other
    # existing local owners which might not use that lock.
    result = subprocess.run(["fuser", "-s", port], check=False, timeout=3)
    if result.returncode == 0:
        raise RuntimeError("{} 已被占用；请退出手动标定和所有电机控制程序".format(port))
    if result.returncode != 1:
        raise RuntimeError("无法确认串口 {} 是否空闲".format(port))


class AutoCalibration:
    def __init__(self, plan, plan_path):
        self.plan, self.plan_path = plan, plan_path
        speed = int(rospy.get_param("~speed_raw", 500))
        accel = int(rospy.get_param("~accel_raw", 100))
        if speed <= 0:
            raise ValueError("speed_raw 必须为 1–32767")
        self.guard = FingerGuard(rospy.get_param("~port", "/dev/ttyACM0"),
                                 int(rospy.get_param("~baudrate", 1000000)), {},
                                 speed_raw=speed, accel_raw=accel, max_temp_c=55,
                                 current_limit_a=None, peak_current_a=None)
        self.max_step_deg = float(rospy.get_param("~max_step_deg", 8.0))
        self.motion_timeout = float(rospy.get_param("~motion_timeout", 12.0))
        self.sample_timeout = float(rospy.get_param("~sample_timeout", 5.0))
        if not 0 < self.max_step_deg <= 15:
            raise ValueError("max_step_deg 须在 0–15° 之间")
        if not 1 <= self.motion_timeout <= 120 or not 1 <= self.sample_timeout <= 60:
            raise ValueError("动作或采样超时参数无效")
        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer)
        self.publisher = rospy.Publisher("/auto_handeye/joint_states", JointState, queue_size=1)
        self.current = None
        self.fit_samples, self.validation_samples = [], []
        directory = Path(rospy.get_param("~backup_directory", "~/inhand_ws/calibration_checks")).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        prefix = "auto_handeye_id0_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f_") + uuid.uuid4().hex[:6]
        self.backup = directory / (prefix + ".json")
        self.candidate_path = directory / (prefix + "_candidate_NOT_APPLIED.yaml")
        self.parameters = HandeyeCalibrationParameters(
            namespace="/inhand_auto_calib_eye_on_base/", eye_on_hand=False,
            robot_base_frame="palm_lower", robot_effector_frame="fingertip_3",
            tracking_base_frame="camera_d405_link", tracking_marker_frame="tag_0",
            freehand_robot_movement=True)
        self.records = {"format": "inhand_auto_handeye_v1", "status": "running",
                        "plan_file": plan_path, "motor_ids": list(MOTOR_IDS),
                        "software_joint_limits_deg": None,
                        "position_encoding": "single-turn encoder ticks 0..4095",
                        "settings": {"speed_raw": speed, "accel_raw": accel,
                                     "max_step_deg": self.max_step_deg},
                        "saved_calibration": {"parameters": vars(self.parameters)},
                        "fingertip_from_palm": [], "camera_from_tag": [],
                        "motor_positions": [], "sample_groups": [],
                        "source_poses": [], "skipped_poses": [],
                        "computed_candidate_not_applied": None,
                        "validation_against_fit_mount": None}

    def save(self):
        write_atomic(self.backup, lambda f: json.dump(self.records, f, ensure_ascii=False,
                                                     indent=2, allow_nan=False))

    def publish_feedback(self):
        if rospy.is_shutdown():
            raise RuntimeError("ROS 已关闭")
        feedback = self.guard.read_feedback()
        self.current = [feedback[i]["ticks"] for i in MOTOR_IDS]
        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        msg.name = ["joint_{}".format(i) for i in MOTOR_IDS]
        msg.position = [ticks * RAD_SCALE - LEAP_ZERO for ticks in self.current]
        self.publisher.publish(msg)
        return feedback

    def camera_transform(self):
        transform = self.buffer.lookup_transform("camera_d405_link", "tag_0", rospy.Time(0),
                                                 rospy.Duration(0.03))
        age = (rospy.Time.now() - transform.header.stamp).to_sec()
        if transform.header.stamp.to_sec() <= 0 or not -0.1 <= age <= 0.5:
            raise RuntimeError("标签位姿已过期")
        return transform

    def robot_transform(self):
        transform = self.buffer.lookup_transform("fingertip_3", "palm_lower", rospy.Time(0),
                                                 rospy.Duration(0.03))
        age = (rospy.Time.now() - transform.header.stamp).to_sec()
        if transform.header.stamp.to_sec() <= 0 or not -0.1 <= age <= 0.5:
            raise RuntimeError("关节位姿已过期")
        return transform

    def wait_for_initial_tag(self):
        start = time.monotonic()
        while time.monotonic() - start < self.sample_timeout:
            if rospy.is_shutdown():
                raise RuntimeError("ROS 已关闭")
            try:
                self.camera_transform()
                return
            except (tf2_ros.TransformException, RuntimeError):
                time.sleep(0.1)
        raise RuntimeError("未检测到新鲜的 ID 0 标签，尚未启用电机")

    def wait_for_target(self, targets, stable_seconds=0.3):
        start = time.monotonic()
        stable_since = None
        while time.monotonic() - start < self.motion_timeout:
            feedback = self.publish_feedback()
            reached = all(abs(feedback[i]["ticks"] - t) * SCALE <= 1.5 and
                          feedback[i]["moving"] == 0 for i, t in zip(MOTOR_IDS, targets))
            if reached:
                stable_since = stable_since or time.monotonic()
                if time.monotonic() - stable_since >= stable_seconds:
                    return
            else:
                stable_since = None
            time.sleep(0.1)
        raise GuardError("目标位置未在 {:.1f} 秒内到位并停止，当前角度 {}".format(
            self.motion_timeout, [round((v - 2048) * SCALE, 1) for v in self.current]))

    def move_to(self, target):
        for step in interpolate_ticks(self.current, target, self.max_step_deg):
            # Poll immediately before the write; set_targets rejects stale feedback.
            self.publish_feedback()
            self.guard.set_targets(step)
            self.wait_for_target(step)

    def capture(self, pose):
        start, stable_since, fresh_since = time.monotonic(), None, None
        while time.monotonic() - start < self.sample_timeout:
            feedback = self.publish_feedback()
            settled = all(abs(feedback[i]["ticks"] - t) * SCALE <= 1.5 and
                          feedback[i]["moving"] == 0 for i, t in zip(MOTOR_IDS, pose["ticks"]))
            stable_since = (stable_since or time.monotonic()) if settled else None
            try:
                optical, robot = self.camera_transform(), self.robot_transform()
                if abs((optical.header.stamp - robot.header.stamp).to_sec()) > 0.3:
                    raise RuntimeError("相机和关节时间差过大")
                fresh_since = fresh_since or time.monotonic()
            except (tf2_ros.TransformException, RuntimeError):
                fresh_since = None
            if (stable_since and fresh_since and time.monotonic() - stable_since >= 1.0 and
                    time.monotonic() - fresh_since >= 0.5):
                sample = {"robot": robot, "optical": optical}
                (self.fit_samples if pose["group"] == "fit" else self.validation_samples).append(sample)
                self.records["fingertip_from_palm"].append(transform_record(robot))
                self.records["camera_from_tag"].append(transform_record(optical))
                self.records["motor_positions"].append({"motor_ids": list(MOTOR_IDS),
                                                       "encoder_ticks": list(self.current),
                                                       "joint_angle_rad": list((t * RAD_SCALE - LEAP_ZERO)
                                                                               for t in self.current)})
                self.records["sample_groups"].append(pose["group"])
                self.records["source_poses"].append(pose)
                self.save()
                return True
            time.sleep(0.1)
        self.records["skipped_poses"].append(pose)
        self.save()
        return False

    def compute(self):
        if len(self.fit_samples) < 10:
            raise RuntimeError("有效拟合样本只有 {} 组，至少需要 10 组；检查标签可见性".format(
                len(self.fit_samples)))
        calibration = HandeyeCalibrationBackendOpenCV().compute_calibration(
            self.parameters, self.fit_samples, algorithm="Park")
        if calibration is None:
            raise RuntimeError("未能计算标定结果")
        metrics = evaluate_eye_on_base(self.fit_samples, calibration.transformation.transform)
        candidate = HandeyeCalibration.to_dict(calibration)
        self.records["computed_candidate_not_applied"] = {"calibration": candidate,
                                                           "internal_consistency": metrics,
                                                           "algorithm": "OpenCV/Park"}
        self.save()
        write_atomic(self.candidate_path, lambda f: yaml.safe_dump(candidate, f, allow_unicode=True,
                                                                   sort_keys=False))
        rospy.loginfo("拟合 %d 组：位置 RMS %.2f mm，角度 RMS %.2f°",
                      len(self.fit_samples), metrics["position_rms_mm"], metrics["orientation_rms_deg"])
        rospy.loginfo("候选外参已单独保存，尚未应用：%s", self.candidate_path)
        return calibration

    def run_group(self, group):
        remaining = [dict(p) for p in self.plan["poses"] if p["group"] == group]
        total = len(remaining)
        for index in range(total):
            pose = nearest_pose(remaining, self.current)
            remaining.remove(pose)
            rospy.loginfo("%s 姿态 %d/%d：目标角度 %s 度", "拟合" if group == "fit" else "验证",
                          index + 1, total, [round((v - 2048) * SCALE, 1) for v in pose["ticks"]])
            self.move_to(pose["ticks"])
            if self.capture(pose):
                rospy.loginfo("已采样：拟合 %d 组，验证 %d 组", len(self.fit_samples),
                              len(self.validation_samples))
            else:
                rospy.logwarn("本姿态未获得稳定且新鲜的标签与关节数据，已跳过")

    def run(self):
        check_tag_settings()
        rospy.loginfo("等待 ID 0 标签进入相机视野；此时尚未启用电机")
        self.wait_for_initial_tag()
        check_port_unused(self.guard.port_name)
        self.save()
        self.guard.connect()
        self.guard.preflight()
        for _ in range(10):
            self.publish_feedback()
            time.sleep(0.1)
        rospy.loginfo("将仅控制 ID 8–11；速度 %d，加速度 %d；Ctrl+C 可停止。",
                      self.guard.speed_raw, self.guard.accel_raw)
        self.guard.start_group(dict(zip(MOTOR_IDS, self.current)))
        self.wait_for_target(self.current)
        self.run_group("fit")
        calibration = self.compute()
        self.run_group("validation")
        if len(self.validation_samples) >= 3:
            result = evaluate_validation(self.fit_samples, self.validation_samples,
                                         calibration.transformation.transform)
            self.records["validation_against_fit_mount"] = result
            rospy.loginfo("留出验证 %d 组：位置 RMS %.2f / 最大 %.2f mm；角度 RMS %.2f / 最大 %.2f°",
                          result["sample_count"], result["position_rms_mm"], result["position_max_mm"],
                          result["orientation_rms_deg"], result["orientation_max_deg"])
            rospy.loginfo("留出验证是固定标签安装关系下的一致性，不能代替绝对定位测量。")
        else:
            rospy.logwarn("仅采到 %d 组验证数据，少于 3 组，未计算留出验证。", len(self.validation_samples))
        self.records["status"] = "complete"
        self.save()
        rospy.loginfo("完整记录：%s", self.backup)


def main():
    rospy.init_node("auto_handeye_id0")
    plan_path = rospy.get_param("~plan_file")
    plan = load_plan(plan_path)
    fit_count = sum(p["group"] == "fit" for p in plan["poses"])
    validation_count = sum(p["group"] == "validation" for p in plan["poses"])
    rospy.loginfo("姿态计划：拟合 %d、验证 %d；无额外软件关节角度范围", fit_count, validation_count)
    if not rospy.get_param("~execute", False):
        rospy.loginfo("预览模式，不连接电机；启动时指定 execute:=true 才会驱动。")
        return
    if fit_count < 10 or validation_count < 3:
        raise RuntimeError("姿态计划至少需要 10 个拟合姿态和 3 个验证姿态")
    program = AutoCalibration(plan, plan_path)
    try:
        program.run()
    except Exception as exc:
        program.records["status"] = "stopped"
        program.records["error"] = str(exc)
        try:
            program.save()
        except Exception as backup_error:
            rospy.logerr("保存中断记录失败：%s", backup_error)
        rospy.logerr("自动标定停止：%s；已保存的数据：%s", exc, program.backup)
        raise
    finally:
        result = program.guard.stop()
        if result:
            if all(result.values()):
                rospy.logwarn("已确认关闭 8–11 号电机扭矩；手指可能随重力移动。")
            else:
                rospy.logerr("以下电机扭矩关闭未确认：%s；请检查电源。",
                             [i for i, ok in result.items() if not ok])


if __name__ == "__main__":
    main()
