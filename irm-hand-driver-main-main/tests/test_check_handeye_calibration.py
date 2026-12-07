"""Validate the frame convention and numerical calibration consistency check."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import transforms3d as tfs


script = Path(__file__).parents[1] / "scripts" / "check_handeye_calibration.py"
spec = importlib.util.spec_from_file_location("check_handeye_calibration", str(script))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def pose(axis, angle, xyz):
    result = np.eye(4)
    result[:3, :3] = tfs.axangles.axangle2mat(axis, angle)
    result[:3, 3] = xyz
    return result


def record(matrix):
    w, x, y, z = tfs.quaternions.mat2quat(matrix[:3, :3])
    return {"translation": matrix[:3, 3].tolist(), "quaternion_xyzw": [x, y, z, w]}


class HandeyeConsistencyTest(unittest.TestCase):
    def setUp(self):
        self.camera_in_base = pose([0, 1, 0], 0.7, [0.05, -0.03, 0.4])
        self.tag_in_fingertip = pose([1, 0, 0], -0.3, [0.01, 0.02, 0.03])
        self.robot_samples = [
            pose([1, 0, 0], 0.1, [0.01, 0.02, 0.03]),
            pose([0, 1, 0], -0.5, [0.02, 0.01, 0.02]),
            pose([0, 0, 1], 0.6, [-0.01, 0.03, 0.04]),
            pose([1, 1, 0], 0.3, [0.04, -0.02, 0.05]),
        ]
        # With fixed X=base<-camera and Y=fingertip<-tag, A_i X B_i = Y.
        self.camera_samples = [np.linalg.inv(self.camera_in_base) @ np.linalg.inv(robot)
                               @ self.tag_in_fingertip for robot in self.robot_samples]

    def test_consistent_synthetic_poses_have_near_zero_spread(self):
        result = module.sample_consistency(self.robot_samples, self.camera_in_base, self.camera_samples)
        self.assertEqual(result["sample_count"], 4)
        self.assertLess(result["position_rms_mm"], 1e-8)
        self.assertLess(result["orientation_rms_deg"], 1e-5)

    def test_slipping_marker_produces_nonzero_spread(self):
        self.camera_samples[1] = self.camera_samples[1].copy()
        self.camera_samples[1][0, 3] += 0.04
        result = module.sample_consistency(self.robot_samples, self.camera_in_base, self.camera_samples)
        self.assertGreater(result["position_rms_mm"], 10)

    def test_fixed_camera_can_be_checked_after_marker_is_remounted(self):
        new_mount = pose([0, 0, 1], -0.8, [-0.03, 0.04, 0.08])
        new_camera_samples = [np.linalg.inv(self.camera_in_base) @ np.linalg.inv(robot) @ new_mount
                              for robot in self.robot_samples]
        result = module.sample_consistency(self.robot_samples, self.camera_in_base, new_camera_samples)
        self.assertLess(result["position_rms_mm"], 1e-8)
        self.assertLess(result["orientation_rms_deg"], 1e-5)

        wrong_camera = self.camera_in_base.copy()
        wrong_camera[0, 3] += 0.04
        wrong = module.sample_consistency(self.robot_samples, wrong_camera, new_camera_samples)
        self.assertGreater(wrong["position_rms_mm"], 5)

    def test_rejects_invalid_quaternion_and_insufficient_samples(self):
        with self.assertRaises(ValueError):
            module.transform_matrix([0, 0, 0], [0, 0, 0, 0])
        with self.assertRaises(ValueError):
            module.sample_consistency(self.robot_samples[:2], self.camera_in_base, self.camera_samples[:2])

    def test_refuses_a_candidate_with_different_frames(self):
        params = {"eye_on_hand": False, "robot_base_frame": "palm_lower",
                  "robot_effector_frame": "fingertip_3", "tracking_base_frame": "camera_d405_link",
                  "tracking_marker_frame": "tag_34"}
        different = dict(params, tracking_marker_frame="tag_0")
        with self.assertRaises(ValueError):
            module.require_matching_frames({"parameters": params}, {"parameters": different})

    def test_new_pose_selection_checks_original_samples_and_candidate(self):
        params = {"eye_on_hand": False, "robot_base_frame": "palm_lower",
                  "robot_effector_frame": "fingertip_3", "tracking_base_frame": "camera_d405_link",
                  "tracking_marker_frame": "tag_34"}
        camera = record(self.camera_in_base)
        xyzw = camera["quaternion_xyzw"]
        candidate = {"parameters": params, "transformation": dict(zip(
            ("x", "y", "z", "qx", "qy", "qz", "qw"), camera["translation"] + xyzw))}
        robots = [record(value) for value in self.robot_samples]
        cameras = [record(value) for value in self.camera_samples]
        reference = {"saved_calibration": {"parameters": params},
                     "fingertip_from_palm": robots[:2], "camera_from_tag": cameras[:2],
                     "computed_candidate_not_applied": {"calibration": candidate}}
        r, c, count = module.exclude_reference_prefix(robots, cameras, reference, candidate)
        self.assertEqual(count, 2)
        self.assertEqual(r, robots[2:])
        self.assertEqual(c, cameras[2:])

        changed = [dict(value) for value in robots]
        changed[0] = dict(changed[0], translation=[5, 5, 5])
        with self.assertRaisesRegex(ValueError, "第 1 组"):
            module.exclude_reference_prefix(changed, cameras, reference, candidate)
        altered_candidate = {"parameters": params, "transformation": dict(candidate["transformation"], x=0.7)}
        with self.assertRaisesRegex(ValueError, "候选外参"):
            module.exclude_reference_prefix(robots, cameras, reference, altered_candidate)

    def test_held_out_prediction_uses_training_mount_without_refitting(self):
        result = module.prediction_against_reference(
            self.robot_samples, self.camera_samples, self.robot_samples, self.camera_samples,
            self.camera_in_base)
        self.assertLess(result["position_rms_mm"], 1e-8)
        self.assertLess(result["orientation_rms_deg"], 1e-5)
        displaced = [value.copy() for value in self.camera_samples]
        for value in displaced:
            value[0, 3] += 0.01
        wrong = module.prediction_against_reference(
            self.robot_samples, self.camera_samples, self.robot_samples, displaced,
            self.camera_in_base)
        self.assertGreater(wrong["position_rms_mm"], 5)


if __name__ == "__main__":
    unittest.main()
