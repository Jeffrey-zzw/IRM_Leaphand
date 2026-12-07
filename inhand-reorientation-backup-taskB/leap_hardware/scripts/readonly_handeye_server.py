#!/usr/bin/env python3
"""Hand-eye server with per-sample local backups and consistency reporting."""

from collections import deque
from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import uuid

import rospy
import rospkg
import yaml
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import JointState
from easy_handeye.handeye_calibration import HandeyeCalibration
from easy_handeye.handeye_server import HandeyeServer
from leap_hardware.calibration_quality import evaluate_eye_on_base


MOTOR_IDS = (8, 9, 10, 11)
LEAP_ZERO = 3.14159
MAX_JOINT_OFFSET_SECONDS = 0.25


def _transform_record(stamped):
    p, q = stamped.transform.translation, stamped.transform.rotation
    return {
        "translation": [p.x, p.y, p.z],
        "quaternion_xyzw": [q.x, q.y, q.z, q.w],
        "parent_frame": stamped.header.frame_id,
        "child_frame": stamped.child_frame_id,
        "stamp_secs": stamped.header.stamp.to_sec(),
    }


def _joint_record(history, sample_time):
    if not history:
        return None
    stamp, positions = min(history, key=lambda value: abs(value[0] - sample_time))
    delta = stamp - sample_time
    if abs(delta) > MAX_JOINT_OFFSET_SECONDS:
        return None
    return {
        "motor_ids": list(MOTOR_IDS),
        "joint_angle_rad": list(positions),
        "servo_position_rad": [value + LEAP_ZERO for value in positions],
        "encoder_ticks": [int(round((value + LEAP_ZERO) * 4096.0 / (2.0 * math.pi)))
                          for value in positions],
        "joint_state_stamp_secs": stamp,
        "offset_from_robot_sample_ms": delta * 1000.0,
        "note": "Nearest joint-state message; sequential motor reads share an approximate timestamp.",
    }


def _restore_transform(record, parent, child):
    if record.get("parent_frame") != parent or record.get("child_frame") != child:
        raise ValueError("backup contains unexpected transform frames")
    xyz = record.get("translation", [])
    xyzw = record.get("quaternion_xyzw", [])
    stamp = record.get("stamp_secs")
    if (len(xyz) != 3 or len(xyzw) != 4 or not isinstance(stamp, (int, float))
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in list(xyz) + list(xyzw) + [stamp])
            or stamp < 0 or abs(sum(v * v for v in xyzw) - 1.0) > 0.002):
        raise ValueError("backup contains an invalid transform")
    result = TransformStamped()
    result.header.frame_id, result.child_frame_id = parent, child
    result.header.stamp = rospy.Time.from_sec(stamp)
    result.transform.translation.x, result.transform.translation.y, result.transform.translation.z = xyz
    (result.transform.rotation.x, result.transform.rotation.y,
     result.transform.rotation.z, result.transform.rotation.w) = xyzw
    return result


def _task_centering_reference():
    """Read task thresholds for context; they are not calibration limits."""
    try:
        path = Path(rospkg.RosPack().get_path("leap_task_B")) / "config/taskB_XL.yaml"
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        xy = float(config["tolerance"]["xy"])
        yaw = float(config["tolerance"]["yaw"])
        if not math.isfinite(xy) or not math.isfinite(yaw) or xy <= 0 or yaw <= 0:
            raise ValueError("task tolerances must be positive and finite")
        return {"task_center_xy_mm": xy * 1000.0,
                "task_center_yaw_deg": math.degrees(yaw / 2.0)}
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError,
            rospkg.ResourceNotFound) as exc:
        rospy.logwarn("Could not load task centering reference: %s", exc)
        return {}


class BackedUpHandeyeServer(HandeyeServer):
    def __init__(self):
        self.sample_lock = threading.RLock()
        self.joint_lock = threading.Lock()
        self.joint_history = deque(maxlen=300)
        self.joint_records = []
        self.computation = None
        self.restored_from = None
        self.started = datetime.now().isoformat(timespec="seconds")
        directory = Path(rospy.get_param("~backup_directory", "~/inhand_ws/calibration_checks")).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        self.backup_path = directory / ("autosave_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f_")
                                        + uuid.uuid4().hex[:8] + ".json")
        self.joint_sub = rospy.Subscriber("/readonly_calibration/joint_states", JointState,
                                          self._on_joint_state, queue_size=50)
        super().__init__()
        # Park had substantially smaller residuals in the earlier recordings;
        # this does not establish independent accuracy.
        self.calibration_algorithm = "OpenCV/Park"
        restore_path = rospy.get_param("~restore_samples", "")
        if restore_path:
            self._restore_samples(Path(restore_path).expanduser())
        self._clear_result()
        self._save_backup()
        rospy.loginfo("Each hand-eye sample is backed up to %s", self.backup_path)

    def _restore_samples(self, path):
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
        if data.get("format") != "inhand_handeye_autosave_v1":
            raise ValueError("restore file is not an in-hand sample backup")
        old = data["saved_calibration"]["parameters"]
        for key in ("eye_on_hand", "robot_base_frame", "robot_effector_frame",
                    "tracking_base_frame", "tracking_marker_frame"):
            if old.get(key) != getattr(self.parameters, key):
                raise ValueError("backup frame/setting differs: {}".format(key))
        robots, optical, joints = (data["fingertip_from_palm"], data["camera_from_tag"],
                                   data["motor_positions"])
        if not (len(robots) == len(optical) == len(joints)):
            raise ValueError("backup sample counts differ")
        samples = []
        for robot, tag, joint in zip(robots, optical, joints):
            if joint is not None and joint.get("motor_ids") != list(MOTOR_IDS):
                raise ValueError("backup contains unexpected motor IDs")
            samples.append({
                "robot": _restore_transform(robot, self.parameters.robot_effector_frame,
                                             self.parameters.robot_base_frame),
                "optical": _restore_transform(tag, self.parameters.tracking_base_frame,
                                               self.parameters.tracking_marker_frame),
            })
        self.sampler.samples = samples
        self.joint_records = joints
        self.restored_from = str(path)
        rospy.logwarn("Restored %d samples. Continue only if camera, palm and tag attachment are unchanged.",
                      len(samples))

    def _on_joint_state(self, msg):
        by_name = dict(zip(msg.name, msg.position))
        names = ["joint_{}".format(motor_id) for motor_id in MOTOR_IDS]
        if not all(name in by_name for name in names):
            return
        values = [float(by_name[name]) for name in names]
        if not all(math.isfinite(value) for value in values):
            return
        with self.joint_lock:
            self.joint_history.append((msg.header.stamp.to_sec(), values))

    def _clear_result(self):
        self.last_calibration = None
        self.computation = None
        rospy.set_param(self.parameters.namespace + "last_consistency", {})

    def _save_backup(self):
        samples = self.sampler.get_samples()
        if len(samples) != len(self.joint_records):
            raise ValueError("sample/joint record counts do not match")
        payload = {
            "format": "inhand_handeye_autosave_v1",
            "session_started": self.started,
            "restored_from": self.restored_from,
            "saved_calibration": {"parameters": dict(vars(self.parameters))},
            "fingertip_from_palm": [_transform_record(sample["robot"]) for sample in samples],
            "camera_from_tag": [_transform_record(sample["optical"]) for sample in samples],
            "motor_positions": self.joint_records,
            "computed_candidate_not_applied": self.computation,
        }
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(self.backup_path.parent),
                                             prefix=".inhand-sample-", delete=False) as stream:
                temp_path = stream.name
                json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_path, str(self.backup_path))
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)

    def _persist_or_fail(self):
        try:
            self._save_backup()
        except Exception as exc:
            rospy.logerr("Hand-eye samples remain in memory but backup failed: %s", exc)
            raise rospy.ServiceException("Sample backup failed: {}".format(exc))

    def get_sample_lists(self, request):
        with self.sample_lock:
            return super().get_sample_lists(request)

    def take_sample(self, request):
        with self.sample_lock:
            response = super().take_sample(request)
            sample = self.sampler.get_samples()[-1]
            with self.joint_lock:
                record = _joint_record(list(self.joint_history), sample["robot"].header.stamp.to_sec())
            self.joint_records.append(record)
            if record is None:
                rospy.logwarn("Sample captured, but no sufficiently recent motor positions were available")
            self._clear_result()
            self._persist_or_fail()
            rospy.loginfo("Sample %d backed up (motor positions %s)", len(self.joint_records),
                          "recorded" if record else "unavailable")
            return response

    def remove_sample(self, request):
        with self.sample_lock:
            index = request.sample_index
            response = super().remove_sample(request)
            if 0 <= index < len(self.joint_records):
                del self.joint_records[index]
                self._clear_result()
                self._persist_or_fail()
            return response

    def remove_last_sample(self, _message=None):
        with self.sample_lock:
            if self.joint_records:
                self.sampler.remove_sample(len(self.joint_records) - 1)
                self.joint_records.pop()
                self._clear_result()
                self._persist_or_fail()

    def compute_calibration(self, request):
        with self.sample_lock:
            if len(self.joint_records) < 3:
                raise rospy.ServiceException("At least three different poses are required")
            result = super().compute_calibration(request)
            if result.valid:
                try:
                    if self.parameters.eye_on_hand:
                        raise ValueError("consistency display requires eye-on-base")
                    metrics = evaluate_eye_on_base(self.sampler.get_samples(),
                                                   result.calibration.transform.transform)
                    metrics["algorithm"] = self.calibration_algorithm
                    metrics.update(_task_centering_reference())
                    self.computation = {"calibration": HandeyeCalibration.to_dict(self.last_calibration),
                                        "internal_consistency": metrics}
                    self._persist_or_fail()
                    rospy.set_param(self.parameters.namespace + "last_consistency", metrics)
                except Exception as exc:
                    self._clear_result()
                    rospy.logerr("Calibration result is invalid or could not be evaluated: %s", exc)
                    result.valid = False
            return result


def main():
    rospy.init_node("easy_handeye")
    BackedUpHandeyeServer()
    rospy.spin()


if __name__ == "__main__":
    main()
