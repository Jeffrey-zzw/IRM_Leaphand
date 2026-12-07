"""Check fresh motor feedback before advancing a reset trajectory."""

import math
import threading
import time

import numpy as np


class ResetTrackingError(RuntimeError):
    """The hand failed to track a reset target or feedback is unavailable."""


class ResetActionPreempted(Exception):
    """The current action was preempted after its recovery motion."""


JOINT_NAMES = ["joint_{}".format(i) for i in range(16)]


class ResetFeedbackGuard:
    def __init__(self, tolerance_deg=8.0, settle_timeout=0.0, stable_time=0.2,
                 max_age=0.4, max_tracking_error_deg=30.0,
                 max_tracking_duration=1.0):
        values = (tolerance_deg, stable_time, max_age,
                  max_tracking_error_deg, max_tracking_duration)
        if (any(not math.isfinite(v) or v <= 0 for v in values) or
                not math.isfinite(settle_timeout) or settle_timeout < 0 or
                (settle_timeout > 0 and stable_time >= settle_timeout)):
            raise ValueError("Invalid reset feedback parameters")
        self.tolerance_deg = tolerance_deg
        self.settle_timeout = settle_timeout
        self.stable_time = stable_time
        self.max_age = max_age
        self.max_tracking_error_deg = max_tracking_error_deg
        self.max_tracking_duration = max_tracking_duration
        self._lock = threading.Lock()
        self._sample = None
        self._sequence = 0
        self._bad_since = [None] * 16

    def update_joint_state(self, message, now):
        stamp = message.header.stamp.to_sec()
        if message.name != JOINT_NAMES or stamp <= 0 or not -self.max_age <= now - stamp <= self.max_age:
            return False
        return self.update(message.position)

    def update(self, position_radians):
        values = np.asarray(position_radians, dtype=float)
        if values.shape != (16,) or not np.all(np.isfinite(values)):
            return False
        degrees = np.rad2deg(values - math.pi)
        with self._lock:
            self._sequence += 1
            self._sample = (self._sequence, time.monotonic(), degrees)
        return True

    def snapshot(self):
        with self._lock:
            sample = self._sample
        if sample is None or time.monotonic() - sample[1] > self.max_age:
            raise ResetTrackingError("电机反馈未更新或已过期")
        return sample

    def begin_motion(self):
        self._bad_since = [None] * 16
        self.snapshot()

    def check_motion(self, target_deg):
        _, _, actual = self.snapshot()
        target = np.asarray(target_deg, dtype=float)
        if target.shape != (16,) or not np.all(np.isfinite(target)):
            raise ResetTrackingError("复位目标无效")
        errors = np.abs(target - actual)
        now = time.monotonic()
        for motor_id, error in enumerate(errors):
            if error > self.max_tracking_error_deg:
                if self._bad_since[motor_id] is None:
                    self._bad_since[motor_id] = now
                elif now - self._bad_since[motor_id] >= self.max_tracking_duration:
                    raise ResetTrackingError("{} 号电机持续跟不上目标（偏差约 {:.1f}°）".format(
                        motor_id, error))
            else:
                self._bad_since[motor_id] = None

    def wait_until_reached(self, target_deg, after_sequence, interrupt):
        """Require distinct fresh samples to remain within tolerance."""
        deadline = time.monotonic() + self.settle_timeout if self.settle_timeout else None
        last_sequence = after_sequence
        first_good_time = None
        last_error = None
        while True:
            interrupt()
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                if last_error is None:
                    raise ResetTrackingError("等待电机到位时没有新的反馈")
                motor_id = int(np.argmax(last_error))
                raise ResetTrackingError("{} 号电机未到位（偏差约 {:.1f}°）".format(
                    motor_id, last_error[motor_id]))
            self.check_motion(target_deg)
            sequence, received, actual = self.snapshot()
            if sequence > last_sequence:
                last_sequence = sequence
                last_error = np.abs(np.asarray(target_deg) - actual)
                if np.max(last_error) <= self.tolerance_deg:
                    if first_good_time is None:
                        first_good_time = received
                    elif received - first_good_time >= self.stable_time:
                        return
                else:
                    first_good_time = None
            time.sleep(0.05 if deadline is None else min(0.05, max(0.0, deadline - now)))

    def wait_for_grasp(self, target_deg, after_sequence, interrupt,
                       tolerance_deg=8.0, stable_time=0.2, on_sample=None):
        """Wait for a stable grasp without aborting solely for a large error."""
        target = np.asarray(target_deg, dtype=float)
        if (target.shape != (16,) or not np.all(np.isfinite(target)) or
                not math.isfinite(tolerance_deg) or tolerance_deg <= 0 or
                not math.isfinite(stable_time) or stable_time <= 0):
            raise ResetTrackingError("抓取目标或到位参数无效")
        last_sequence = after_sequence
        first_good_time = None
        while True:
            interrupt()
            sequence, received, actual = self.snapshot()
            if sequence > last_sequence:
                last_sequence = sequence
                errors = np.abs(target - actual)
                motor_id = int(np.argmax(errors))
                largest = float(errors[motor_id])
                if on_sample is not None:
                    on_sample(motor_id, largest, actual)
                if largest <= tolerance_deg:
                    if first_good_time is None:
                        first_good_time = received
                    elif received - first_good_time >= stable_time:
                        return motor_id, largest, actual.copy()
                else:
                    first_good_time = None
            time.sleep(0.05)
