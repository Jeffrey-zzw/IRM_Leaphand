"""Exercise the reset/check/fixed-flip sequence without a ROS master or hand."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import isaacgym  # Must precede the agent's torch import.
import numpy as np
import rospy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim/hardware"))
import agent_hw
from fixed_flip_trajectory import DEFAULT_TRAJECTORY, load_fixed_flip
from middle_thumb_trial import RAD_PER_TICK


class CenteredAutoFlipTests(unittest.TestCase):
    def test_original_full_hand_trajectory_is_loaded(self):
        initial, frames = load_fixed_flip(DEFAULT_TRAJECTORY)
        self.assertEqual(len(initial), 16)
        self.assertEqual(initial[13], 3132)
        self.assertEqual(len(frames), 40)
        self.assertEqual(frames[0][0], 0.)
        self.assertAlmostEqual(frames[-1][0], 1.949992)
        self.assertEqual(frames[0][1][0], 1527)
        self.assertEqual(frames[0][1][15], 2843)

    def test_reset_repeats_until_7_5mm_then_flips_and_resets_hand(self):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        player.object_center_pose = np.zeros(7)
        player._check_reset_interrupt = lambda enabled: None
        player._log_action = lambda *args: None
        events = []
        readings = iter((np.array([.0076, 0.]), np.array([.0075, 0.])))
        player.reset_object_centered_test = lambda keep_avoidance=False: events.append(
            ("reset_object", keep_avoidance))
        player._post_reset_cube_xy = lambda: (events.append("check"), next(readings))[1]
        player._restore_centered_avoidance = lambda: events.append("restore_fingers")
        player._run_fixed_flip = lambda initial, frames: events.append("fixed_flip")
        player.reset_hand = lambda: events.append("reset_hand")
        with patch.object(agent_hw.rospy, "get_param", return_value="unused"), \
             patch.object(agent_hw, "load_limits", return_value={}), \
             patch.object(agent_hw, "load_fixed_flip", return_value=([2048] * 16, [(0., [2048] * 16)])):
            player.reset_centered_then_fixed_flip()
        self.assertEqual(events, [("reset_object", True), "check", ("reset_object", True),
                                  "check", "restore_fingers", "fixed_flip", "reset_hand"])

    def test_failed_reset_does_not_start_flip(self):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        player.object_center_pose = np.zeros(7)
        player._check_reset_interrupt = lambda enabled: None
        player._log_action = lambda *args: None
        player.reset_object_centered_test = lambda keep_avoidance=False: (_ for _ in ()).throw(RuntimeError("reset failed"))
        player._run_fixed_flip = lambda *args: self.fail("flip must not start")
        player.reset_hand = lambda: self.fail("must not start another motion")
        with patch.object(agent_hw.rospy, "get_param", return_value="unused"), \
             patch.object(agent_hw, "load_limits", return_value={}), \
             patch.object(agent_hw, "load_fixed_flip", return_value=([2048] * 16, [(0., [2048] * 16)])):
            with self.assertRaisesRegex(RuntimeError, "reset failed"):
                player.reset_centered_then_fixed_flip()

    def test_missing_and_old_camera_messages_are_not_used(self):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        player._check_reset_interrupt = lambda enabled: None
        player._log_action = lambda *args: None

        class Stamp:
            def __init__(self, seconds):
                self.seconds = seconds

            def to_sec(self):
                return self.seconds

            def __sub__(self, other):
                return Stamp(self.seconds - other.seconds)

        def msg(stamp, x):
            return SimpleNamespace(header=SimpleNamespace(stamp=Stamp(stamp), frame_id="world"),
                                   transform=SimpleNamespace(translation=SimpleNamespace(x=x, y=.02)))

        messages = [rospy.ROSException("camera temporarily unavailable"), msg(99., 1.), msg(100., .01)]
        with patch.object(agent_hw.rospy, "Time", SimpleNamespace(now=lambda: Stamp(100.))), \
             patch.object(agent_hw.rospy, "wait_for_message", side_effect=messages) as wait, \
             patch.object(agent_hw.rospy, "logwarn_throttle"):
            xy = player._post_reset_cube_xy()
        np.testing.assert_allclose(xy, [.01, .02])
        self.assertEqual(wait.call_count, 3)

    def test_fixed_frames_and_hold_use_guarded_publisher(self):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        now = [100.]
        sent = []
        initial, frames = load_fixed_flip(DEFAULT_TRAJECTORY)

        class Feedback:
            sequence = 0
            tolerance_deg = 8.
            stable_time = .2

            def snapshot(self):
                self.sequence += 1
                ticks = np.asarray(initial).copy()
                # 92 ticks are just outside 8°, and 91 ticks are just inside.
                ticks[0] -= 92 if now[0] < 100.35 - 1e-7 else 91
                return self.sequence, now[0], np.rad2deg(ticks * RAD_PER_TICK - np.pi)

        class Publisher:
            def get_num_connections(self):
                return 1

            def publish(self, message):
                sent.append((now[0], np.trunc(np.asarray(message.position) / RAD_PER_TICK).astype(int)))

        player.reset_feedback = Feedback()
        player._middle_thumb_command_pub = Publisher()
        player._check_reset_interrupt = lambda enabled: None
        player._log_action = lambda *args: None
        with patch.object(agent_hw.time, "monotonic", side_effect=lambda: now[0]), \
             patch.object(agent_hw.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + max(seconds, 1e-8))):
            player._run_fixed_flip(initial, frames)
        np.testing.assert_array_equal(sent[0][1], initial)
        self.assertGreaterEqual(sent[1][0] - sent[0][0], .55 - 1e-7)
        self.assertLess(sent[1][0] - sent[0][0], .65)
        for item, (timestamp, ticks) in zip(sent[1:1 + len(frames)], frames):
            np.testing.assert_array_equal(item[1], ticks)
            self.assertAlmostEqual(item[0] - sent[1][0], timestamp, places=6)
        np.testing.assert_array_equal(sent[-1][1], frames[-1][1])
        self.assertGreaterEqual(now[0] - sent[len(frames)][0], 2.05 - 1e-7)


if __name__ == "__main__":
    unittest.main()
