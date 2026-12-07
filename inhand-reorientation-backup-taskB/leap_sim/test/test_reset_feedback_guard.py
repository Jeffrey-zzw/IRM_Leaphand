#!/usr/bin/env python3
"""Exercise reset feedback gating without hardware or ROS."""

import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim" / "hardware"))
from reset_feedback_guard import ResetActionPreempted, ResetFeedbackGuard, ResetTrackingError


class FeedbackGateTest(unittest.TestCase):
    def guard(self, **kwargs):
        options = dict(tolerance_deg=8, settle_timeout=0.3, stable_time=0.04,
                       max_age=0.25, max_tracking_error_deg=30, max_tracking_duration=0.1)
        options.update(kwargs)
        guard = ResetFeedbackGuard(**options)
        guard.update(np.full(16, math.pi))
        return guard

    def test_joint_state_requires_ordered_names_and_a_fresh_stamp(self):
        guard = self.guard()
        names = ["joint_{}".format(i) for i in range(16)]
        message = SimpleNamespace(name=names, position=np.full(16, math.pi),
                                  header=SimpleNamespace(stamp=SimpleNamespace(to_sec=lambda: 99.)))
        sequence = guard.snapshot()[0]
        self.assertFalse(guard.update_joint_state(message, 100.))
        message.header.stamp.to_sec = lambda: 100.
        message.name = names[::-1]
        self.assertFalse(guard.update_joint_state(message, 100.))
        self.assertEqual(guard.snapshot()[0], sequence)
        message.name = names
        self.assertTrue(guard.update_joint_state(message, 100.))
        self.assertEqual(guard.snapshot()[0], sequence + 1)

    def test_waits_for_distinct_stable_in_tolerance_samples(self):
        guard = self.guard()
        previous = guard.snapshot()[0]
        target = np.full(16, 3.0)

        def publish():
            for _ in range(5):
                time.sleep(0.03)
                guard.update(np.full(16, math.pi + math.radians(3)))

        worker = threading.Thread(target=publish)
        worker.start()
        try:
            guard.wait_until_reached(target, previous, lambda: None)
        finally:
            worker.join()
        self.assertGreaterEqual(guard.snapshot()[0] - previous, 3)

    def test_no_progress_times_out(self):
        guard = self.guard(settle_timeout=0.15, stable_time=0.03, max_age=0.4)
        previous = guard.snapshot()[0]
        worker = threading.Thread(target=lambda: [
            (time.sleep(0.025), guard.update(np.full(16, math.pi))) for _ in range(7)])
        worker.start()
        try:
            with self.assertRaisesRegex(ResetTrackingError, "未到位"):
                guard.wait_until_reached(np.full(16, 12.0), previous, lambda: None)
        finally:
            worker.join()

    def test_zero_timeout_waits_until_reached(self):
        guard = self.guard(settle_timeout=0.0, stable_time=0.03, max_age=0.25)
        previous = guard.snapshot()[0]

        def publish():
            for _ in range(8):
                time.sleep(0.03)
                guard.update(np.full(16, math.pi))
            for _ in range(5):
                time.sleep(0.03)
                guard.update(np.full(16, math.pi + math.radians(12)))

        worker = threading.Thread(target=publish)
        worker.start()
        started = time.monotonic()
        try:
            guard.wait_until_reached(np.full(16, 12.0), previous, lambda: None)
        finally:
            worker.join()
        self.assertGreater(time.monotonic() - started, 0.2)

    def test_stale_feedback_and_persistent_large_error_fail(self):
        guard = self.guard(max_age=0.03)
        time.sleep(0.04)
        with self.assertRaisesRegex(ResetTrackingError, "过期"):
            guard.begin_motion()
        guard = self.guard(max_tracking_duration=0.05)
        guard.begin_motion()
        target = np.zeros(16)
        target[6] = 45
        guard.check_motion(target)
        time.sleep(0.06)
        with self.assertRaisesRegex(ResetTrackingError, "6 号电机"):
            guard.check_motion(target)

    def test_preemption_interrupts_wait(self):
        guard = self.guard()
        def interrupt():
            raise ResetActionPreempted()
        with self.assertRaises(ResetActionPreempted):
            guard.wait_until_reached(np.zeros(16), guard.snapshot()[0], interrupt)

    def test_grasp_waits_for_fresh_stable_feedback_without_error_timeout(self):
        guard = self.guard(settle_timeout=0.15, max_age=0.25,
                           max_tracking_error_deg=5, max_tracking_duration=0.05)
        previous = guard.snapshot()[0]
        seen_errors = []

        def publish():
            for _ in range(10):
                time.sleep(0.03)
                guard.update(np.full(16, math.pi + math.radians(40)))
            for _ in range(10):
                time.sleep(0.03)
                guard.update(np.full(16, math.pi + math.radians(3)))

        worker = threading.Thread(target=publish)
        worker.start()
        started = time.monotonic()
        try:
            motor_id, error, actual = guard.wait_for_grasp(
                np.full(16, 3.0), previous, lambda: None,
                tolerance_deg=2.0, stable_time=0.06,
                on_sample=lambda motor_id, error, actual: seen_errors.append(error))
        finally:
            worker.join()
        self.assertGreater(time.monotonic() - started, guard.settle_timeout)
        self.assertGreater(max(seen_errors), guard.max_tracking_error_deg)
        self.assertLessEqual(error, 2.0)
        self.assertEqual(motor_id, 0)
        np.testing.assert_allclose(actual, np.full(16, 3.0), atol=1e-8)

    def test_grasp_wait_rejects_stale_feedback_and_can_be_preempted(self):
        guard = self.guard(max_age=0.06)
        with self.assertRaisesRegex(ResetTrackingError, "过期"):
            guard.wait_for_grasp(np.zeros(16), guard.snapshot()[0], lambda: None)
        guard = self.guard()
        def interrupt():
            raise ResetActionPreempted()
        with self.assertRaises(ResetActionPreempted):
            guard.wait_for_grasp(np.zeros(16), guard.snapshot()[0], interrupt)


if __name__ == "__main__":
    unittest.main()
