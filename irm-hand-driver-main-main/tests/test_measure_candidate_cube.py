"""Check the project cube-tag geometry without a camera or motor."""

import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np


script = Path(__file__).parents[1] / "scripts" / "measure_candidate_cube.py"
spec = importlib.util.spec_from_file_location("measure_candidate_cube", str(script))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CubeMeasurementTest(unittest.TestCase):
    def test_face_a_offset_matches_project_geometry(self):
        face = {"xyz": [0.0, 0.0, 0.025], "rpy": [0, 0, 0]}
        tag_from_cube = module.tag_from_cube(face)
        np.testing.assert_allclose(tag_from_cube[:3, 3], [-0.01, 0.01, -0.025], atol=1e-12)
        np.testing.assert_allclose(tag_from_cube[:3, :3],
                                   [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-12)

    def test_known_pose_is_recovered_with_rotated_frames(self):
        world_from_palm = module.xyz_rpy_matrix([0, 0, 0], [math.pi, 0, 0])
        palm_from_camera = module.xyz_rpy_matrix([0.12, -0.08, 0.4], [0.2, -0.1, 1.1])
        expected = module.xyz_rpy_matrix([-0.05, 0.03, 0.084], [0, 0, 0.3])
        offset = module.tag_from_cube({"xyz": [0, 0, 0.025], "rpy": [0, 0, 0]})
        camera_from_tag = (np.linalg.inv(palm_from_camera) @ np.linalg.inv(world_from_palm)
                           @ expected @ np.linalg.inv(offset))
        measured = module.world_from_cube(world_from_palm, palm_from_camera, camera_from_tag, offset)
        np.testing.assert_allclose(measured, expected, atol=1e-12)

    def test_rejects_bad_quaternion(self):
        with self.assertRaises(ValueError):
            module.matrix_from_xyz_quaternion([0, 0, 0], [0, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
