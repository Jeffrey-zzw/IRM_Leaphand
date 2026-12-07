#!/usr/bin/env python3
"""Test fingertip height protection without a hand or serial connection."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import rospkg

from leap_hardware.fingertip_height_guard import FingertipHeightGuard
from leap_hardware.hardware_controller import LeapHand
from leap_hardware.leaphand_pinocchio import LeapHandPinocchio


MODEL = os.path.join(rospkg.RosPack().get_path("my_robot_description"), "urdf/leaphand.urdf")


class FingertipHeightGuardTest(unittest.TestCase):
    def setUp(self):
        self.guard = FingertipHeightGuard(MODEL)

    def test_heights_match_the_existing_policy_for_all_four_fingers(self):
        reference = LeapHand.__new__(LeapHand)
        reference.leap_kin = LeapHandPinocchio(MODEL)
        reference.current_joint_velocities = np.zeros(16)
        reference.set_default()
        reference.enable_publisher = False

        def position_only(name):
            frame = reference.leap_kin.data.oMf[reference.leap_kin.model.getFrameId(name)]
            return np.array(frame.translation).copy(), [0, 0, 0, 1]

        rng = np.random.RandomState(107)
        with patch.object(reference.leap_kin, "getFrameGlobalPose", side_effect=position_only), \
             patch.object(reference.leap_kin, "getFrameGlobalVelocity", return_value=(np.zeros(3), np.zeros(3))):
            for _ in range(100):
                encoder = 3.14 + rng.uniform(-1.1, 1.5, size=16)
                reference.leap_position = lambda: SimpleNamespace(position=encoder)
                reference.poll_joint_position()
                expected = reference.poll_fingertip_state()[0][:, 2]
                np.testing.assert_allclose(self.guard.heights(encoder), expected, atol=1e-12)

    def test_limit_requires_same_finger_to_remain_below_for_half_a_second(self):
        readings = ([.059, .070, .070, .070], [.059, .070, .070, .070],
                    [.060, .059, .070, .070], [.059, .070, .070, .070],
                    [.059, .070, .070, .070], [.059, .070, .070, .070])
        with patch.object(self.guard, "heights", side_effect=readings):
            for t in (1.0, 1.49, 1.5, 1.6, 2.09):
                self.assertEqual(self.guard.update([0] * 16, t), [])
            violations = self.guard.update([0] * 16, 2.1)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0][0], "finger1_tip_center")
        self.assertAlmostEqual(violations[0][1], .059)
        self.assertAlmostEqual(violations[0][2], .5)

    def test_invalid_positions_and_times_are_rejected(self):
        for positions in ([3.14] * 15, [3.14] * 15 + [float('nan')]):
            with self.assertRaises(ValueError):
                self.guard.update(positions, 1.0)
        with self.assertRaises(ValueError):
            self.guard.update([3.14] * 16, float('nan'))
        self.guard.update([3.14] * 16, 2.0)
        with self.assertRaises(ValueError):
            self.guard.update([3.14] * 16, 1.0)


if __name__ == "__main__":
    unittest.main()
