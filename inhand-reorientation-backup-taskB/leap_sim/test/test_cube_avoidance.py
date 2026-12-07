"""Offline checks for pre-contact cube avoidance; no ROS or motors are started."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim/hardware"))
import cube_avoidance
from cube_avoidance import CubeAvoidancePlanner, search_joint_path, shorten_joint_path, FINGER_MESH_LINKS
from leap_hardware.leap_hand_utils import LEAPsim_limits
from middle_thumb_trial import RAD_PER_TICK


class Hand:
    real_to_sim_indices = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]
    sim_to_real_indices = [1, 0, 2, 3, 9, 8, 10, 11, 13, 12, 14, 15, 4, 5, 6, 7]
    low, high = LEAPsim_limits()
    leap_dof_lower = low[real_to_sim_indices]
    leap_dof_upper = high[real_to_sim_indices]

    def sim_to_real(self, q):
        return q[self.sim_to_real_indices]


class CubeAvoidanceTests(unittest.TestCase):
    def test_blocked_direct_path_is_routed_around_obstacle(self):
        start, goal = np.zeros(16), np.zeros(16)
        start[0], goal[0] = -1., 1.

        def clear(a, b):
            points = np.linspace(a, b, 201)
            return not np.any((np.abs(points[:, 0]) < .28) & (np.abs(points[:, 1]) < .28))

        path = search_joint_path(start, goal, np.full(16, -2.), np.full(16, 2.), [0, 1], clear)
        self.assertFalse(clear(start, goal))
        self.assertIsNotNone(path)
        self.assertGreater(len(path), 1)
        self.assertTrue(all(clear(a, b) for a, b in zip([start] + path, path)))
        np.testing.assert_allclose(path[-1], goal)

    def test_start_inside_obstacle_rejects_instead_of_returning_a_path(self):
        start, goal = np.zeros(16), np.ones(16)
        clear = lambda a, b: not (np.linalg.norm(a[:2]) < .5 or np.linalg.norm(b[:2]) < .5)
        self.assertIsNone(search_joint_path(start, goal, -np.ones(16), np.ones(16), [0, 1], clear))

    def test_shortcut_skips_only_collision_free_waypoints(self):
        start = np.array([-1., 0.])
        path = [np.array([-1., 1.]), np.array([0., 1.]), np.array([1., 1.]), np.array([1., 0.])]
        def clear(a, b):
            samples = np.linspace(a, b, 201)
            return not np.any((np.abs(samples[:, 0]) < .28) & (np.abs(samples[:, 1]) < .28))
        self.assertFalse(clear(start, path[-1]))
        shorter = shorten_joint_path(start, path, clear)
        self.assertLess(len(shorter), len(path))
        self.assertTrue(all(clear(a, b) for a, b in zip([start] + shorter, shorter)))
        np.testing.assert_array_equal(shorter[-1], path[-1])

    def test_real_mesh_checker_sees_cube_at_each_finger(self):
        urdf = Path(__file__).resolve().parents[2] / "my_robot_description/urdf/leaphand.urdf"
        model = pin.buildModelFromUrdf(str(urdf))
        hand = Hand()
        raw = np.full(16, 2048.) * RAD_PER_TICK
        limits = {i: (-180., 180.) for i in range(16)}
        q = np.zeros(16)
        far = np.array([2., 2., 2., 0., 0., 0., 1.])
        checker = CubeAvoidancePlanner(model, hand, limits, raw, far)
        self.assertTrue(checker.clear(q))
        for name in ("fingertip_new_0", "fingertip_2_new_0", "fingertip_3_new_0",
                     "thumb_fingertip_new_0"):
            index = next(i for i, item in enumerate(checker.geometry.geometryObjects) if item.name == name)
            pose = checker.geometry_data.oMg[index]
            center = pose.rotation @ checker.checker.local_centers[index] + pose.translation
            cube = np.r_[center, [0., 0., 0., 1.]]
            self.assertFalse(CubeAvoidancePlanner(model, hand, limits, raw, cube).clear(q), name)

    def test_negative_margin_still_checks_overlapping_boxes_and_enforces_boundary(self):
        urdf = Path(__file__).resolve().parents[2] / "my_robot_description/urdf/leaphand.urdf"
        model, hand = pin.buildModelFromUrdf(str(urdf)), Hand()
        raw = np.full(16, 2048.) * RAD_PER_TICK
        limits = {i: (-180., 180.) for i in range(16)}
        q = np.zeros(16)
        checker = CubeAvoidancePlanner(model, hand, limits, raw, [2., 2., 2., 0., 0., 0., 1.],
                                       cube_margin=-.006)
        checker.clear(q)
        index = next(i for i, item in enumerate(checker.geometry.geometryObjects)
                     if item.name == "fingertip_new_0")
        pose = checker.geometry_data.oMg[index]
        center = pose.rotation @ checker.checker.local_centers[index] + pose.translation
        checker = CubeAvoidancePlanner(model, hand, limits, raw, [*center, 0., 0., 0., 1.],
                                       cube_margin=-.006)
        for distance, expected in ((-.005, True), (-.006, False), (-.007, False)):
            with self.subTest(distance=distance), patch.object(
                    cube_avoidance.fcl, 'distance',
                    side_effect=lambda a, ta, b, tb, req, result:
                    distance if b is checker.box else .01):
                self.assertEqual(checker.clear(q), expected)

    def test_reused_mesh_keeps_separate_state_for_each_cube(self):
        urdf = Path(__file__).resolve().parents[2] / "my_robot_description/urdf/leaphand.urdf"
        model, hand = pin.buildModelFromUrdf(str(urdf)), Hand()
        raw = np.full(16, 2048.) * RAD_PER_TICK
        limits = {i: (-180., 180.) for i in range(16)}
        q = np.zeros(16)
        far = CubeAvoidancePlanner(model, hand, limits, raw, [2., 2., 2., 0., 0., 0., 1.], reuse_model=True)
        self.assertTrue(far.clear(q))
        index = next(i for i, item in enumerate(far.geometry.geometryObjects) if item.name == 'fingertip_new_0')
        pose = far.geometry_data.oMg[index]
        center = pose.rotation @ far.checker.local_centers[index] + pose.translation
        near = CubeAvoidancePlanner(model, hand, limits, raw, [*center, 0., 0., 0., 1.], reuse_model=True)
        self.assertIs(far.geometry, near.geometry)
        self.assertIsNot(far.data, near.data)
        self.assertIsNot(far.geometry_data, near.geometry_data)
        self.assertFalse(near.clear(q))
        self.assertTrue(far.clear(q))

    def test_only_selected_fingers_are_checked(self):
        urdf = Path(__file__).resolve().parents[2] / "my_robot_description/urdf/leaphand.urdf"
        model, hand = pin.buildModelFromUrdf(str(urdf)), Hand()
        raw = np.full(16, 2048.) * RAD_PER_TICK
        limits = {i: (-180., 180.) for i in range(16)}
        for active in (("finger1", "thumb"), ("finger2", "thumb")):
            checker = CubeAvoidancePlanner(model, hand, limits, raw, [2., 2., 2., 0., 0., 0., 1.],
                                           reuse_model=True, active_fingers=active)
            expected = set(FINGER_MESH_LINKS[active[0]] + FINGER_MESH_LINKS[active[1]])
            self.assertEqual({checker.geometry.geometryObjects[i].name for i in checker.links}, expected)
            self.assertEqual(len(checker.pair_first), 25)
            self.assertTrue(all(checker.geometry.geometryObjects[int(i)].name in expected
                                for i in np.r_[checker.pair_first, checker.pair_second]))


if __name__ == "__main__":
    unittest.main()
