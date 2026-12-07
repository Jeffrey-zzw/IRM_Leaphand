#!/usr/bin/python3
"""Compare the thumb diagnostic with the policy's actual FK pipeline."""

import importlib.util
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rospkg
import rospy

from leap_hardware.hardware_controller import LeapHand
from leap_hardware.leaphand_pinocchio import LeapHandPinocchio


PACKAGE = rospkg.RosPack().get_path("leap_hardware")
MODEL = os.path.join(rospkg.RosPack().get_path("my_robot_description"), "urdf/leaphand.urdf")
spec = importlib.util.spec_from_file_location("thumb_height_check", os.path.join(PACKAGE, "scripts/thumb_height_check.py"))
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


class ThumbHeightCheckTest(unittest.TestCase):
    def test_computation_matches_policy_fk_for_multiple_full_hand_poses(self):
        rng = np.random.RandomState(68)
        positions = diagnostic.ThumbModel(MODEL)
        reference = LeapHand.__new__(LeapHand)
        reference.leap_kin = LeapHandPinocchio(MODEL)
        reference.current_joint_velocities = np.zeros(16)
        real_to_sim = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]
        # The system Python's older SciPy lacks Rotation.from_matrix. Its
        # quaternion is irrelevant here; use the model's same translation.
        def position_only(frame_name):
            frame = reference.leap_kin.data.oMf[reference.leap_kin.model.getFrameId(frame_name)]
            return np.array(frame.translation).copy(), [0, 0, 0, 1]
        with patch.object(reference.leap_kin, "getFrameGlobalPose", side_effect=position_only), \
             patch.object(reference.leap_kin, "getFrameGlobalVelocity", return_value=(np.zeros(3), np.zeros(3))):
            for _ in range(20):
                encoder_positions = 3.14 + rng.uniform(-1.1, 1.5, size=16)
                reference.current_joint_positions = (encoder_positions - 3.14)[real_to_sim]
                expected = reference.poll_fingertip_state()[0][3, :3]
                full_angles = diagnostic.model_angles(encoder_positions, "driver")
                readonly_angles = diagnostic.model_angles(encoder_positions[12:16], "readonly")
                np.testing.assert_allclose(positions.position(full_angles), expected, atol=1e-12)
                np.testing.assert_allclose(positions.position(readonly_angles), expected, atol=1e-12)

    def test_threshold_comes_from_policy_and_can_be_changed(self):
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as stream:
            stream.write("class Agent:\n def check_hand_control_failed(self):\n  min_fingertip_height_m = 0.052\n")
            stream.flush()
            self.assertAlmostEqual(diagnostic.read_policy_height_limit(stream.name), 0.052)

    def test_marker_indicates_below_limit_and_follows_position(self):
        with patch.object(diagnostic.rospy, "Time", wraps=rospy.Time):
            result = diagnostic.build_markers(np.array([-0.088, 0.041, 0.052]), 0.059, rospy.Time(100))
        self.assertEqual(result.markers[0].header.frame_id, diagnostic.FRAME)
        self.assertAlmostEqual(result.markers[0].pose.position.z, 0.052)
        self.assertIn("52.0 mm", result.markers[1].text)
        self.assertIn("BELOW", result.markers[1].text)
        self.assertAlmostEqual(result.markers[2].pose.position.z, 0.059)
        self.assertEqual(result.markers[0].lifetime, rospy.Duration(1.0))

    def test_rejects_bad_data(self):
        for source, positions in [("readonly", [1, 2, 3]), ("driver", [3.14] * 15 + [float("nan")])]:
            with self.assertRaises(ValueError):
                diagnostic.model_angles(positions, source)


if __name__ == "__main__":
    unittest.main()
