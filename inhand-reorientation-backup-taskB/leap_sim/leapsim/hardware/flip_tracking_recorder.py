"""Asynchronously record policy/transition targets and cached joint feedback."""

import csv
from datetime import datetime
import math
import os
import queue
import threading
import time

import numpy as np


def motor_target_degrees(commands, hand, normal_to_hand):
    """Reconstruct the target sent through the ROS hand interface, in motor order."""
    lower, upper = hand.leap_dof_lower, hand.leap_dof_upper
    normalized = (2 * commands - lower - upper) / (upper - lower)
    normalized = np.clip(hand.sim_to_real(normalized), -1.0, 1.0)
    return np.rad2deg(normal_to_hand(normalized) - math.pi)


def motor_tracking_degrees(commands, observed, hand, normal_to_hand):
    """Apply the same ordering and normalization as the ROS hand interface."""
    target_deg = motor_target_degrees(commands, hand, normal_to_hand)
    feedback_deg = np.rad2deg(hand.sim_to_real(observed) + 3.14 - math.pi)
    return target_deg, feedback_deg


class FlipTrackingRecorder:
    """Diagnostic only: a delayed feedback sample is not a collision detector."""

    def __init__(self, directory, policy, on_warning, on_complete,
                 warn_degrees=10.0, warn_duration=0.5):
        os.makedirs(directory, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.path = os.path.join(directory, "{}_{}.csv".format(policy, stamp))
        self._file = open(self.path, "x", newline="", encoding="utf-8")
        self._queue = queue.Queue(maxsize=4096)
        self._stop = threading.Event()
        self._on_warning = on_warning
        self._on_complete = on_complete
        self._warn_degrees = warn_degrees
        self._warn_duration = warn_duration
        self._start_time = time.monotonic()
        self._dropped = 0
        self._error = None
        self._thread = threading.Thread(target=self._run, name="flip-tracking-log", daemon=True)
        self._thread.start()

    def record(self, issued_time, read_time, wall_time, target_deg, feedback_deg, stage=""):
        if self._error is not None or self._stop.is_set():
            return
        # Copy because the policy reuses its arrays on the next iteration.
        item = (issued_time, read_time, wall_time, target_deg.copy(), feedback_deg.copy(), stage)
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self._dropped += 1

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            self._notify(self._on_warning, "跟踪记录仍在写入，程序退出过快可能丢失部分数据")

    @staticmethod
    def _notify(callback, message):
        try:
            callback(message)
        except Exception:
            # Logging must not affect motor control or shutdown.
            pass

    def _run(self):
        count = 0
        max_error = 0.0
        max_error_id = None
        above_since = [None] * 16
        warned = False
        try:
            with self._file as stream:
                writer = csv.writer(stream)
                header = ["wall_time_unix_s", "elapsed_s", "publish_to_readout_s",
                          "max_abs_error_deg", "max_error_id", "stage"]
                for motor_id in range(16):
                    header.extend(["id{}_target_deg".format(motor_id),
                                   "id{}_feedback_deg".format(motor_id),
                                   "id{}_error_deg".format(motor_id)])
                writer.writerow(header)
                stream.flush()
                last_flush = time.monotonic()
                while not self._stop.is_set() or not self._queue.empty():
                    try:
                        issued_time, read_time, wall_time, target, feedback, stage = self._queue.get(timeout=0.2)
                    except queue.Empty:
                        if time.monotonic() - last_flush >= 1.0:
                            stream.flush()
                            last_flush = time.monotonic()
                        continue
                    error = target - feedback
                    largest_id = max(range(16), key=lambda motor_id: abs(error[motor_id]))
                    largest = abs(error[largest_id])
                    if largest > max_error:
                        max_error, max_error_id = largest, largest_id
                    row = ["{:.6f}".format(wall_time), "{:.4f}".format(read_time - self._start_time),
                           "{:.4f}".format(read_time - issued_time), "{:.3f}".format(largest), largest_id, stage]
                    for motor_id in range(16):
                        row.extend(["{:.3f}".format(target[motor_id]),
                                    "{:.3f}".format(feedback[motor_id]),
                                    "{:.3f}".format(error[motor_id])])
                        if abs(error[motor_id]) >= self._warn_degrees:
                            if above_since[motor_id] is None:
                                above_since[motor_id] = read_time
                            elif not warned and read_time - above_since[motor_id] >= self._warn_duration:
                                warned = True
                                self._notify(self._on_warning,
                                             "跟踪提醒: {} 号电机目标与反馈偏差持续较大，详见记录".format(motor_id))
                        else:
                            above_since[motor_id] = None
                    writer.writerow(row)
                    count += 1
                    if time.monotonic() - last_flush >= 1.0:
                        stream.flush()
                        last_flush = time.monotonic()
            self._notify(self._on_complete,
                         "动作跟踪记录已保存: {}；样本 {}，丢弃 {}，最大偏差 {:.1f}° (ID {})".format(
                             self.path, count, self._dropped, max_error, max_error_id))
        except Exception as exc:
            self._error = exc
            self._notify(self._on_warning, "跟踪记录失败: {}".format(exc))
