#!/usr/bin/env python3
"""Exercise perception transform helpers under old and new SciPy APIs."""

import unittest
from unittest.mock import patch
import numpy as np
import rospy
import transforms3d as tfs
from leap_hardware import ros_utils


class RosUtilsCompatibilityTest(unittest.TestCase):
    def setUp(self):
        self.zero = ros_utils.xyz_rpy_to_rigidtransform([0, 0, 0], [0, 0, 0])
        self.target = ros_utils.xyz_rpy_to_rigidtransform([0.1, -0.2, 0.3], [0, 0, 1.0])

    def test_pose_conversions_preserve_translation_and_rotation(self):
        expected_rotation = tfs.euler.euler2mat(0, 0, 1.0)
        np.testing.assert_allclose(self.target[:3, :3], expected_rotation, atol=1e-8)
        with patch("leap_hardware.ros_utils.rospy.Time.now", return_value=rospy.Time(1)):
            message = ros_utils.rigidtransform_to_ros_transform(self.target)
        recovered = ros_utils.ros_transform_to_rigidtransform(message)
        np.testing.assert_allclose(recovered, self.target, atol=1e-8)
        vec = ros_utils.transform_to_posevec(self.target)
        np.testing.assert_allclose(vec[:3], [0.1, -0.2, 0.3], atol=1e-8)
        qx, qy, qz, qw = vec[3:]
        np.testing.assert_allclose(tfs.quaternions.quat2mat([qw, qx, qy, qz]), expected_rotation, atol=1e-8)
        np.testing.assert_allclose(ros_utils.transform_to_pos_rvec(self.target)[3:], [0, 0, 1], atol=1e-8)

    def test_interpolation_average_and_velocity(self):
        expected = ros_utils.xyz_rpy_to_rigidtransform([0.05, -0.1, 0.15], [0, 0, 0.5])
        np.testing.assert_allclose(ros_utils.interpolate_two_transforms(self.zero, self.target), expected, atol=1e-8)
        np.testing.assert_allclose(ros_utils.average_transforms(np.array([self.zero, self.target])), expected, atol=1e-8)
        position, rotation = ros_utils.substract_two_transforms(self.zero, self.target)
        np.testing.assert_allclose(position, [0.1, -0.2, 0.3], atol=1e-8)
        np.testing.assert_allclose(rotation, [0, 0, 1.0], atol=1e-8)
        v, w = ros_utils.compute_velocity_from_two_transforms(self.zero, self.target, 2.0)
        np.testing.assert_allclose(v, [0.05, -0.1, 0.15], atol=1e-8)
        np.testing.assert_allclose(w, [0, 0, 0.5], atol=1e-8)


if __name__ == "__main__":
    unittest.main()
