#!/usr/bin/env python3
"""Supervised, low-speed ROS hand interface for a first real-world trial."""

import math
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import rospkg
import rospy
import yaml
from geometry_msgs.msg import TransformStamped
from rosgraph_msgs.msg import Log
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool, SetBoolResponse, Trigger, TriggerResponse

try:
    from apriltag_ros.msg import AprilTagDetectionArray
except ImportError:
    AprilTagDetectionArray = None

from leap_hardware import leap_hand_utils as lhu
from leap_hardware.fingertip_height_guard import FingertipHeightGuard
from leap_hardware.guarded_ft import GuardedFT, GuardError, RAD_SCALE, VEL_SCALE, load_limits
from leap_hardware.motor_session_recorder import MotorSessionRecorder
from leap_hardware.srv import (leap_position, leap_positionResponse,
                               leap_velocity, leap_velocityResponse,
                               leap_effort, leap_effortResponse)


class GuardedNode:
    def __init__(self):
        path = rospy.get_param("~joint_limits_file")
        model_path = Path(rospkg.RosPack().get_path("my_robot_description")) / "urdf/leaphand.urdf"
        height_guard = FingertipHeightGuard(str(model_path))
        # The operator requested disabling this trial's software current trips.
        # This does not write the motor's existing current/overload registers.
        self.hand = GuardedFT(rospy.get_param("~port", "/dev/ttyACM0"),
                              int(rospy.get_param("~baudrate", 1000000)), load_limits(path),
                              current_limit_a=None, peak_current_a=None,
                              speed_raw=rospy.get_param("~speed_raw", 1),
                              accel_raw=rospy.get_param("~accel_raw", 1),
                              max_temp_c=rospy.get_param("~max_temp_c", 55),
                              height_guard=height_guard)
        self.stopping = False
        self._failure_reported = False
        self.stop_lock = threading.Lock()
        self.stop_results = None
        self.recorder = None
        rospy.set_param("~motor_session_dir", "")
        if rospy.get_param("~record_motors", True):
            try:
                root = rospy.get_param("~motor_log_dir", "~/inhand_ws/logs/motor_sessions")
                self.recorder = MotorSessionRecorder(root)
                self.hand.recorder = self.recorder
                rospy.set_param("~motor_session_dir", str(self.recorder.directory))
                rospy.loginfo("Motor session recording: %s", self.recorder.directory)
            except Exception as exc:
                rospy.logerr("Motor session recording could not start: %s", exc)
        rospy.on_shutdown(self.close)
        if self.recorder is not None:
            try:
                self.setup_cube_recording()
            except Exception as exc:
                rospy.logwarn("Cube recording setup failed: %s", exc)
        try:
            self.hand.connect()
            self.hand.preflight()
            # The original node's initial pose has ID 13 at pi + 1.61 rad.
            # Move it first, so the other fingers do not hold load throughout.
            thumb = {13: int((math.pi + 1.61) / RAD_SCALE)}
            rospy.logwarn("Guarded startup: moving ID 13 at raw speed %d", self.hand.speed_raw)
            self.hand.start_group(thumb)
            self.hand.wait_for(thumb, 40.0)
            rospy.loginfo("ID 13 startup target reached")
            # Keep the other fingers at their measured relaxed positions. A
            # forced zero-position hold drew more than the rated current in
            # this hand; the task agent can interpolate from measured pose.
            current = self.hand.read_feedback()
            others = {i: current[i]["ticks"] for i in range(16) if i != 13}
            rospy.logwarn("Guarded startup: holding remaining IDs at their measured positions")
            self.hand.start_group(others)
            self.hand.wait_for(others, 5.0)
            self.hand.read_feedback()
        except Exception as exc:
            self.hand._record("event", "startup_failure", None, str(exc))
            self.close()
            raise

        self.feedback_pub = rospy.Publisher("/leaphand_node/feedback", JointState, queue_size=1)
        self.worker = threading.Thread(target=self.monitor, name="guarded_feedback", daemon=True)
        self.worker.start()
        rospy.Service("/leap_position", leap_position, self.position_service)
        rospy.Service("/leap_velocity", leap_velocity, self.velocity_service)
        rospy.Service("/leap_effort", leap_effort, self.effort_service)
        rospy.Service("/leaphand_node/emergency_release", Trigger, self.emergency_release_service)
        rospy.Service("/leaphand_node/rotation_height_guard", SetBool, self.rotation_height_guard_service)
        rospy.Subscriber("/leaphand_node/cmd_leap", JointState, self.receive_pose, queue_size=1)
        rospy.Subscriber("/leaphand_node/cmd_allegro", JointState, self.receive_allegro, queue_size=1)
        rospy.Subscriber("/leaphand_node/cmd_ones", JointState, self.receive_ones, queue_size=1)
        rospy.Subscriber("/hand_action_detail", String, self.record_action_detail, queue_size=20)
        rospy.logwarn("Guarded hand ready; raw speed %d, raw acceleration %d; "
                      "已启用电机温度 ≥ %d°C 时尝试释放扭矩；"
                      "|负载| ≥ 96%% 持续 0.5 秒时释放扭矩；"
                      "旋转策略运行时启用指尖中心高度 < 60 mm 持续 0.5 秒保护；"
                      "软件电流停机未启用",
                      self.hand.speed_raw, self.hand.accel_raw, self.hand.max_temp_c)

    def setup_cube_recording(self):
        self.cube_record_lock = threading.Lock()
        self.cube_last_update = time.monotonic()
        self.cube_missing = False
        self.tag_faces = {}
        config = rospy.get_param("/cube_pose_publisher/cube_tag_file",
                                 str(Path(__file__).resolve().parent.parent / "config/tags_cube.yaml"))
        try:
            with open(config, encoding="utf-8") as handle:
                faces = yaml.safe_load(handle)["faces"]
            for face, details in faces.items():
                for tag_id in details["tag"]:
                    self.tag_faces[int(tag_id)] = str(face)
        except Exception as exc:
            rospy.logwarn("Tag-to-face mapping unavailable; tag IDs will still be recorded: %s", exc)
        self.hand._record("event", "cube_tag_config", None,
                          "path={}; id_to_face={}".format(config, self.tag_faces))
        self.cube_record_sub = rospy.Subscriber("/object_transform", TransformStamped,
                                               self.record_cube_pose, queue_size=20)
        if AprilTagDetectionArray is not None:
            self.tags_record_sub = rospy.Subscriber("/tag_detections", AprilTagDetectionArray,
                                                   self.record_tag_detections, queue_size=20)
        else:
            rospy.logwarn("apriltag_ros messages unavailable; tag detections will not be recorded")
        self.task_record_sub = rospy.Subscriber("/rosout", Log, self.record_task_status, queue_size=50)
        self.cube_record_timer = rospy.Timer(rospy.Duration(0.25), self.check_cube_updates)

    def record_cube_pose(self, message):
        if self.stopping:
            return
        with self.cube_record_lock:
            was_missing = self.cube_missing
            self.cube_missing = False
            self.cube_last_update = time.monotonic()
        if was_missing:
            self.hand._record("event", "cube_pose_restored", None, "/object_transform updates resumed")
        p, q = message.transform.translation, message.transform.rotation
        self.hand._record("cube_pose", message.header.stamp.to_sec(), rospy.get_time(),
                          message.header.frame_id, message.child_frame_id,
                          (p.x, p.y, p.z), (q.x, q.y, q.z, q.w))

    def record_tag_detections(self, message):
        if self.stopping:
            return
        tag_ids = sorted({int(tag_id) for detection in message.detections for tag_id in detection.id})
        faces = sorted({self.tag_faces[tag_id] for tag_id in tag_ids if tag_id in self.tag_faces})
        self.hand._record("tag_detections", message.header.stamp.to_sec(), rospy.get_time(),
                          message.header.frame_id, tag_ids, faces)

    def record_task_status(self, message):
        if self.stopping or message.name.rstrip("/").split("/")[-1] != "taskB_highlevel":
            return
        prefixes = ("开始目标:", "任务阶段：", "目标执行结束:", "目标面已朝上",
                    "当前面已是目标面", "相机暂未识别到")
        if message.msg.startswith(prefixes):
            self.hand._record("event", "task", None, message.msg)

    def check_cube_updates(self, _event):
        if self.stopping:
            return
        with self.cube_record_lock:
            if self.cube_missing or time.monotonic() - self.cube_last_update <= 0.5:
                return
            self.cube_missing = True
        self.hand._record("event", "cube_pose_missing", None, "No /object_transform update for 0.5 s")

    def close(self):
        with self.stop_lock:
            if self.stopping:
                return self.stop_results
            self.stopping = True
            if self.hand.active and self.hand.fault:
                rospy.logerr("Attempting torque release on the current connection; if not confirmed, switch off motor power")
            results = self.hand.stop()
            self.stop_results = results
            if results:
                failed = [motor_id for motor_id, ok in results.items() if not ok]
                if failed:
                    rospy.logerr("Torque release could not be confirmed for IDs %s; switch off power", failed)
                    rospy.logerr("Last release/read-back errors: %s", self.hand.release_failure_reasons)
                else:
                    rospy.logwarn("Torque release confirmed for IDs %s", sorted(results))
            if self.hand.close_error:
                rospy.logwarn("Serial port close failed: %s", self.hand.close_error)
            recorder = getattr(self, "recorder", None)
            if recorder is not None:
                try:
                    recorder.event("stop", None, "torque release: {}".format(results))
                    finished = recorder.close()
                    if recorder.dropped or recorder.error:
                        rospy.logerr("Motor recording incomplete: dropped=%d writer_error=%s",
                                     recorder.dropped, recorder.error)
                    if finished:
                        script = Path(__file__).resolve().with_name("plot_motor_session.py")
                        plot_log = (recorder.directory / "plot.log").open("w", encoding="utf-8")
                        try:
                            command = [sys.executable, str(script), str(recorder.directory)]
                            if rospy.get_param("~plot_position_error_only", False):
                                command.append("--position-error-only")
                            subprocess.Popen(command,
                                             stdout=plot_log, stderr=subprocess.STDOUT,
                                             start_new_session=True)
                        finally:
                            plot_log.close()
                        rospy.loginfo("Motor and cube data saved; generating phase plots in %s/phase_plots",
                                      recorder.directory)
                    else:
                        rospy.logerr("Motor log writer did not finish; plot was not started")
                except Exception as exc:
                    rospy.logerr("Motor recording finalization failed: %s", exc)
            return results

    def rotation_height_guard_service(self, request):
        try:
            self.hand.set_height_guard_enabled(request.data)
        except Exception as exc:
            return SetBoolResponse(success=False, message=str(exc))
        message = "旋转指尖高度保护已{}".format("启用" if request.data else "关闭")
        rospy.loginfo("%s", message)
        return SetBoolResponse(success=True, message=message)

    def emergency_release_service(self, _request):
        """Stop accepting goals, release and report read-back before shutting down."""
        try:
            results = self.close()
            failed = [motor_id for motor_id, ok in (results or {}).items() if not ok]
            success = bool(results) and not failed
            if success:
                message = "所有受控电机扭矩关闭已回读确认"
            elif failed:
                message = "电机 {} 扭矩关闭未确认，请立即断电".format(failed)
            else:
                message = "无法确认扭矩关闭，请立即断电"
        except Exception as exc:
            success = False
            message = "扭矩释放失败，请立即断电: {}".format(exc)

        def shutdown_after_response():
            time.sleep(0.5)
            rospy.signal_shutdown("emergency torque release requested")

        threading.Thread(target=shutdown_after_response, name="release_shutdown", daemon=True).start()
        return TriggerResponse(success=success, message=message)

    def fail(self, exc):
        message = "Guarded hand stopped: {}".format(exc)
        with self.hand.lock:
            if getattr(self, "stopping", False) or getattr(self, "_failure_reported", False):
                return
            self._failure_reported = True
            if not self.hand.fault:
                self.hand.fault = message
            self.hand._record("event", "guard_stop", None, message)
        rospy.logerr(message)
        rospy.signal_shutdown(message)

    def monitor(self):
        while not self.stopping and not rospy.is_shutdown():
            try:
                samples = self.hand.read_feedback()
                msg = JointState()
                msg.header.stamp = rospy.Time.now()
                msg.name = ["joint_{}".format(i) for i in range(16)]
                msg.position = [samples[i]["ticks"] * RAD_SCALE for i in range(16)]
                self.feedback_pub.publish(msg)
                max_current = max((abs(s["current"]), i) for i, s in samples.items())
                max_temp = max((s["temperature"], i) for i, s in samples.items())
                rospy.loginfo_throttle(2.0, "Feedback: max |current| %.3f A (ID %d), max temp %d C (ID %d)",
                                       max_current[0], max_current[1], max_temp[0], max_temp[1])
                if self.recorder is not None and (self.recorder.error or self.recorder.dropped):
                    rospy.logerr_throttle(5.0, "Motor recording incomplete: dropped=%d writer_error=%s",
                                          self.recorder.dropped, self.recorder.error)
            except Exception as exc:
                if not self.stopping:
                    self.fail(exc)
                return
            time.sleep(0.1)

    def get_values(self, key, scale):
        try:
            samples = self.hand.get_latest()
            return [samples[i][key] * scale for i in range(16)]
        except Exception as exc:
            self.fail(exc)
            raise rospy.ServiceException(str(exc))

    def position_service(self, _):
        return leap_positionResponse(position=self.get_values("ticks", RAD_SCALE))

    def velocity_service(self, _):
        return leap_velocityResponse(velocity=self.get_values("speed", VEL_SCALE))

    def effort_service(self, _):
        return leap_effortResponse(effort=self.get_values("current", 1.0))

    def send(self, values):
        try:
            # Once release starts, queued commands must never re-enable torque.
            with self.hand.lock:
                if self.stopping:
                    return
                self.hand.command(values)
        except Exception as exc:
            self.fail(exc)

    def receive_pose(self, msg):
        self.send(msg.position)

    def record_action_detail(self, msg):
        self.hand._record("event", "action", None, msg.data)

    def receive_allegro(self, msg):
        try:
            self.send(lhu.allegro_to_LEAPhand(msg.position, zeros=False))
        except Exception as exc:
            self.fail(exc)

    def receive_ones(self, msg):
        try:
            values = np.asarray(msg.position, dtype=float)
            if values.shape != (16,) or not np.all(np.isfinite(values)) or np.any(np.abs(values) > 1.000001):
                raise GuardError("Normalized joint command must contain 16 finite values in [-1, 1]")
            self.send(lhu.sim_ones_to_LEAPhand(values))
        except Exception as exc:
            self.fail(exc)


def main():
    rospy.init_node("leaphand_node")
    node = None
    try:
        node = GuardedNode()
        rospy.spin()
    except Exception as exc:
        rospy.logerr("Guarded hand did not start: %s", exc)
        raise
    finally:
        if node is not None:
            node.close()


if __name__ == "__main__":
    main()
