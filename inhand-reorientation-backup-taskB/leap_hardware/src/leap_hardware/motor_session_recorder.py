"""Asynchronous, passive recording of commands and HLS runtime feedback."""

import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import threading
import time


SCALE = 360.0 / 4096.0
SPEED_SCALE = 0.732 * 6.0
FEEDBACK_FIELDS = [
    "timestamp", "unix_time_s", "elapsed_s", "motor_id",
    "host_target_ticks", "host_target_deg", "position_ticks", "position_deg",
    "host_tracking_error_deg", "internal_tracking_error_deg",
    "velocity_raw", "velocity_deg_s", "current_raw", "current_A", "voltage_V",
    "load_register_raw", "load_percent", "temperature_C", "status", "response_error",
    "moving", "torque_enabled", "kp_raw", "kd_raw", "ki_raw", "speed_raw",
    "accel_raw", "current_limit_raw", "current_limit_A", "torque_limit_raw",
    "motor_goal_register_ticks", "motor_goal_register_deg",
    "motor_internal_target_ticks", "motor_internal_target_deg",
]
COMMAND_FIELDS = ["timestamp", "unix_time_s", "elapsed_s", "motor_id", "target_ticks", "target_deg"]
EVENT_FIELDS = ["timestamp", "unix_time_s", "elapsed_s", "event", "motor_id", "detail"]
CUBE_FIELDS = ["timestamp", "unix_time_s", "elapsed_s", "source_stamp_ros_s", "receive_ros_s",
               "frame_id", "child_frame_id", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw",
               "roll_deg", "pitch_deg", "yaw_deg"]
TAG_FIELDS = ["timestamp", "unix_time_s", "elapsed_s", "source_stamp_ros_s", "receive_ros_s",
              "frame_id", "tag_ids", "visible_faces"]


def _word(data, offset):
    return data[offset] | (data[offset + 1] << 8)


def _signed(value, sign_bit=15):
    bit = 1 << sign_bit
    return -(value & (bit - 1)) if value & bit else value


def _degrees(ticks):
    return round((ticks - 2048) * SCALE, 6)


def quaternion_euler_degrees(q):
    x, y, z, w = q
    norm = math.sqrt(sum(v * v for v in q))
    if not math.isfinite(norm) or norm < 1e-12:
        return ("", "", "")
    x, y, z, w = (v / norm for v in (x, y, z, w))
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return tuple(round(math.degrees(v), 6) for v in (roll, pitch, yaw))


class MotorSessionRecorder:
    """Put events in a bounded queue; CSV writes never run in the motor thread."""

    def __init__(self, root, queue_size=16384):
        self.start_mono = time.monotonic()
        self.start_wall = time.time()
        name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + str(os.getpid())
        self.directory = Path(root).expanduser() / name
        self.directory.mkdir(parents=True, exist_ok=False)
        self.queue = queue.Queue(maxsize=queue_size)
        self.stopping = threading.Event()
        self.error = None
        self.dropped = 0
        self.counts = {"feedback": 0, "commands": 0, "events": 0, "cube": 0, "tags": 0}
        self._stats_lock = threading.Lock()
        self.files = {}
        self.writers = {}
        try:
            for key, filename, fields in (
                ("feedback", "motors.csv", FEEDBACK_FIELDS),
                ("commands", "commands.csv", COMMAND_FIELDS),
                ("events", "events.csv", EVENT_FIELDS),
                ("cube", "cube_pose.csv", CUBE_FIELDS),
                ("tags", "tag_detections.csv", TAG_FIELDS),
            ):
                handle = (self.directory / filename).open("w", newline="", encoding="utf-8")
                self.files[key] = handle
                self.writers[key] = csv.DictWriter(handle, fieldnames=fields)
                self.writers[key].writeheader()
                handle.flush()
            self._json("metadata.json", {
                "started": datetime.fromtimestamp(self.start_wall).astimezone().isoformat(timespec="microseconds"),
                "started_unix_s": self.start_wall,
                "angle_convention": "(signed motor ticks - 2048) * 360 / 4096 degrees",
                "command_semantics": "host sync write transmitted; not per-motor acknowledged",
                "motor_internal_target": "read-only HLS register 67-68",
                "motor_goal_register": "writable HLS register 42-43 read back",
                "current_limit": "HLS target-current registers 44-45, 0.0065 A per count",
                "load": "HLS registers 60-61, signed output duty percent; not measured torque",
                "sampling": "timestamps are per motor response; IDs are read sequentially",
                "cube_pose": "filtered /object_transform updates; position in parent frame, quaternion xyzw",
                "cube_source_stamp": "ROS transform publish time; not the original camera exposure time",
                "tag_faces": "visible AprilTag IDs mapped using configured tags_cube.yaml; not necessarily face-up",
            })
        except Exception:
            for handle in self.files.values():
                handle.close()
            raise
        self.thread = threading.Thread(target=self._run, name="motor_session_writer", daemon=True)
        self.thread.start()

    def _json(self, filename, data):
        with (self.directory / filename).open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    def _put(self, kind, payload):
        if self.stopping.is_set():
            return
        entry = (kind, time.time(), time.monotonic(), payload)
        try:
            self.queue.put_nowait(entry)
        except queue.Full:
            with self._stats_lock:
                self.dropped += 1

    def feedback(self, motor_id, data, response_error, host_target):
        self._put("feedback", (motor_id, bytes(data), response_error, host_target))

    def commands(self, targets):
        self._put("commands", tuple(targets.items()))

    def event(self, event, motor_id, detail):
        self._put("events", (event, motor_id, str(detail)))

    def cube_pose(self, source_stamp, receive_ros, frame, child_frame, position, quaternion):
        self._put("cube", (source_stamp, receive_ros, frame, child_frame, tuple(position), tuple(quaternion)))

    def tag_detections(self, source_stamp, receive_ros, frame, tag_ids, faces):
        self._put("tags", (source_stamp, receive_ros, frame, tuple(tag_ids), tuple(faces)))

    def _times(self, wall, mono):
        return {
            "timestamp": datetime.fromtimestamp(wall).astimezone().isoformat(timespec="microseconds"),
            "unix_time_s": "{:.6f}".format(wall),
            "elapsed_s": "{:.6f}".format(mono - self.start_mono),
        }

    def _feedback_row(self, times, payload):
        motor_id, data, response_error, host_target = payload
        position = _signed(_word(data, 16))
        velocity = _signed(_word(data, 18))
        load_register = _word(data, 20)
        current = _signed(_word(data, 29))
        motor_goal = _signed(_word(data, 2))
        internal_goal = _signed(_word(data, 27))
        current_limit = _signed(_word(data, 4))
        row = dict(times)
        row.update({
            "motor_id": motor_id,
            "host_target_ticks": "" if host_target is None else host_target,
            "host_target_deg": "" if host_target is None else _degrees(host_target),
            "position_ticks": position, "position_deg": _degrees(position),
            "host_tracking_error_deg": "" if host_target is None else round((position - host_target) * SCALE, 6),
            "internal_tracking_error_deg": round((position - internal_goal) * SCALE, 6),
            "velocity_raw": velocity, "velocity_deg_s": round(velocity * SPEED_SCALE, 4),
            "current_raw": current, "current_A": round(current * 0.0065, 6),
            "voltage_V": round(data[22] * 0.1, 1),
            "load_register_raw": load_register,
            "load_percent": round(_signed(load_register, 10) * 0.1, 1),
            "temperature_C": data[23], "status": data[25], "response_error": response_error,
            "moving": data[26], "torque_enabled": data[0],
            "kp_raw": data[10], "kd_raw": data[11], "ki_raw": data[12],
            "speed_raw": _word(data, 6), "accel_raw": data[1],
            "current_limit_raw": current_limit, "current_limit_A": round(current_limit * 0.0065, 6),
            "torque_limit_raw": _word(data, 8),
            "motor_goal_register_ticks": motor_goal, "motor_goal_register_deg": _degrees(motor_goal),
            "motor_internal_target_ticks": internal_goal, "motor_internal_target_deg": _degrees(internal_goal),
        })
        return row

    def _flush(self):
        for handle in self.files.values():
            handle.flush()

    def _run(self):
        last_flush = time.monotonic()
        try:
            while not self.stopping.is_set() or not self.queue.empty():
                try:
                    kind, wall, mono, payload = self.queue.get(timeout=0.2)
                except queue.Empty:
                    kind = None
                if kind:
                    times = self._times(wall, mono)
                    if kind == "feedback":
                        self.writers[kind].writerow(self._feedback_row(times, payload))
                        self.counts[kind] += 1
                    elif kind == "commands":
                        for motor_id, target in payload:
                            row = dict(times, motor_id=motor_id, target_ticks=target, target_deg=_degrees(target))
                            self.writers[kind].writerow(row)
                            self.counts[kind] += 1
                    elif kind == "cube":
                        source, received, frame, child, pos, quat = payload
                        roll, pitch, yaw = quaternion_euler_degrees(quat)
                        row = dict(times, source_stamp_ros_s=source, receive_ros_s=received,
                                   frame_id=frame, child_frame_id=child,
                                   x_m=pos[0], y_m=pos[1], z_m=pos[2],
                                   qx=quat[0], qy=quat[1], qz=quat[2], qw=quat[3],
                                   roll_deg=roll, pitch_deg=pitch, yaw_deg=yaw)
                        self.writers[kind].writerow(row)
                        self.counts[kind] += 1
                    elif kind == "tags":
                        source, received, frame, ids, faces = payload
                        self.writers[kind].writerow(dict(times, source_stamp_ros_s=source,
                                                         receive_ros_s=received, frame_id=frame,
                                                         tag_ids=";".join(str(i) for i in ids),
                                                         visible_faces=";".join(faces)))
                        self.counts[kind] += 1
                    else:
                        event, motor_id, detail = payload
                        self.writers[kind].writerow(dict(times, event=event, motor_id=motor_id, detail=detail))
                        self.counts[kind] += 1
                if time.monotonic() - last_flush >= 1.0:
                    self._flush()
                    last_flush = time.monotonic()
            self._flush()
        except Exception as exc:
            self.error = "{}: {}".format(type(exc).__name__, exc)
        finally:
            for handle in self.files.values():
                try:
                    handle.close()
                except Exception:
                    pass
            try:
                self._json("summary.json", {
                    "ended": datetime.now().astimezone().isoformat(timespec="microseconds"),
                    "rows": self.counts, "dropped_queue_events": self.dropped, "writer_error": self.error,
                })
            except Exception as exc:
                self.error = self.error or "summary: {}".format(exc)

    def close(self, timeout=5.0):
        self.stopping.set()
        self.thread.join(timeout=timeout)
        return not self.thread.is_alive()
