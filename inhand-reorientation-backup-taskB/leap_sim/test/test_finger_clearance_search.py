"""Offline checks for multi-joint avoidance and opposing-face search."""
import math
import contextlib
import io
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim/hardware"))
from finger_clearance import ClearanceUnavailable, FingerClearance, select_centered_plan
from middle_thumb_trial import (ACTIVE_MOTORS, FIXED_AVOIDANCE_TICKS, RAD_PER_TICK,
                                CenteredPlanUnreachable, centered_plan,
                                fixed_avoidance_pose, middle_thumb_raw_target)
from leap_hardware import leap_hand_utils as lhu


class SyntheticClearance(FingerClearance):
    def __init__(self, impossible=False):
        self.hand = None
        self.motor_limits = None
        self.model = SimpleNamespace(lowerPositionLimit=np.full(16, -1.0),
                                     upperPositionLimit=np.full(16, 1.0))
        self.impossible = impossible

    def distances(self, q):
        # The starting pose and transition are clear. The planned middle
        # finger movement needs a combined change to two index joints.
        if q[8] < .2:
            return {"食指": .02, "无名指": .02}
        if self.impossible:
            return {"食指": .001, "无名指": .02}
        closeness = ((q[0] - .45) / .3) ** 2 + ((q[1] + .35) / .3) ** 2
        return {"食指": .002 + .008 * math.exp(-closeness), "无名指": .02}


class ClearanceSearchTests(unittest.TestCase):
    def test_search_moves_multiple_joints_and_checks_complete_path(self):
        checker = SyntheticClearance()
        start = np.zeros(16)
        end = start.copy()
        end[8] = 1.
        goal, moved, distances = checker.select(start, [end])
        self.assertEqual(moved, ["食指"])
        self.assertGreater(goal[0], .15)
        self.assertLess(goal[1], -.1)
        np.testing.assert_array_equal(goal[4:], start[4:])
        self.assertGreaterEqual(distances["食指"], .006)
        self.assertGreaterEqual(min(checker.trajectory_clearance(start, [goal]).values()), .001)

    def test_search_also_moves_ring_finger_when_it_blocks(self):
        checker = SyntheticClearance()
        checker.distances = lambda q: {"食指": .02, "无名指": .01 if q[8] < .2 or q[12] > .15 else .001}
        start = np.zeros(16)
        target = start.copy()
        target[8] = 1.
        pose, moved, distances = checker.select(start, [target])
        self.assertEqual(moved, ["无名指"])
        self.assertGreater(pose[12], .15)
        np.testing.assert_array_equal(pose[:12], start[:12])
        self.assertGreaterEqual(distances["无名指"], .006)

    def test_search_can_adjust_both_passive_fingers(self):
        checker = SyntheticClearance()
        checker.distances = lambda q: {
            "食指": .01 if q[8] < .2 or q[0] > .15 else .001,
            "无名指": .01 if q[8] < .2 or q[12] > .15 else .001,
        }
        start = np.zeros(16)
        target = start.copy()
        target[8] = 1.
        pose, moved, distances = checker.select(start, [target])
        self.assertEqual(moved, ["食指", "无名指"])
        self.assertGreater(pose[0], .15)
        self.assertGreater(pose[12], .15)
        self.assertGreaterEqual(min(distances.values()), .006)

    def test_exhausted_search_rejects_without_producing_a_pose(self):
        checker = SyntheticClearance(impossible=True)
        start = np.zeros(16)
        end = start.copy()
        end[8] = 1.
        with self.assertRaises(ClearanceUnavailable):
            checker.select(start, [end])

    def test_search_is_interruptible(self):
        checker = SyntheticClearance()
        start = np.zeros(16)
        end = start.copy()
        end[8] = 1.
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            checker.select(start, [end], interrupt=lambda: (_ for _ in ()).throw(RuntimeError("cancelled")))

    def test_existing_pose_is_held_when_it_is_already_clear(self):
        checker = SyntheticClearance()
        checker.distances = lambda q: {"食指": .01, "无名指": .01}
        start = np.zeros(16)
        end = start.copy()
        end[8] = 1.
        result, moved, _ = checker.select(start, [end])
        np.testing.assert_array_equal(result, start)
        self.assertEqual(moved, [])

    def test_only_middle_positive_thumb_negative_faces_are_planned(self):
        class Kin:
            part_joints_id = {"thumb": np.arange(4, 8), "finger1": np.arange(8, 12)}
            joints_id_to_lower_limit = np.full(16, -10.)
            joints_id_to_upper_limit = np.full(16, 10.)

            def fingerIKSQP(self, name, pose, weights, seed):
                return np.r_[pose[:3, 3], 0.]

            def getTcpGlobalPose(self, name, q):
                return q[:3], [0, 0, 0, 1]

        class Commander:
            leap_kin = Kin()

            def set_fake_cube_transform_from_pos_quat(self, position, quaternion):
                self._cube_transform = np.eye(4)
                self._cube_transform[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
                self._cube_transform[:3, 3] = position

        quat = Rotation.from_euler("z", -67, degrees=True).as_quat()
        plans = centered_plan(Commander(), [0, 0, .08, *quat], [.01, .02],
                              np.zeros(16), return_all=True)
        self.assertEqual(len(plans), 2)
        self.assertEqual({plan["thumb_side_world"] for plan in plans}, {"-X", "-Y"})
        self.assertTrue(all(abs(plan["yaw_target_deg"] + 90) < 1e-6 for plan in plans))
        rotation = Rotation.from_quat(quat).as_matrix()
        for plan in plans:
            normal = np.asarray(plan["normal"])
            face_center = np.array([0., 0., .08]) + rotation @ (normal * .025 + [0., 0., .008])
            # The thumb's pre-contact and contact offsets both follow the face normal.
            np.testing.assert_allclose(plan["q"][0][4:7], face_center + rotation @ (normal * .0175))
            np.testing.assert_allclose(plan["q"][1][4:7], face_center + rotation @ (normal * .01))
        self.assertEqual([plan["priority"] for plan in plans], [0, 1])
        custom = centered_plan(Commander(), [0, 0, .08, *quat], [.01, .02],
                               np.zeros(16), thumb_precontact_gap=.023, return_all=True)
        self.assertEqual(len(custom), 2)
        for plan in custom:
            normal = np.asarray(plan["normal"])
            face_center = np.array([0., 0., .08]) + rotation @ (normal * .025 + [0., 0., .008])
            np.testing.assert_allclose(plan["q"][0][4:7], face_center + rotation @ (normal * .023))
            np.testing.assert_allclose(plan["q"][1][4:7], face_center + rotation @ (normal * .01))
        with self.assertRaises(ValueError):
            centered_plan(Commander(), [0, 0, .08, *quat], [.01, .02], np.zeros(16),
                          thumb_precontact_gap=-.001)
        for yaw in (-180., -135., -90., -45., 0., 45., 90., 135., 180.):
            rotated = Rotation.from_euler("z", yaw, degrees=True).as_quat()
            result = centered_plan(Commander(), [0, 0, .08, *rotated], [.01, .02],
                                   np.zeros(16), return_all=True)
            sides = {p["thumb_side_world"] for p in result}
            expected = {"-Y"} if result[0]["clockwise_over_five"] else {"-X", "-Y"}
            self.assertEqual(sides, expected)
        # Start both fingers next to the +/-Y faces; that pair must beat -X.
        nearby_y = np.zeros(16)
        nearby_y[4:7] = [0., -.0425, .088]
        nearby_y[8:11] = [0., .039, .088]
        identity = Rotation.from_euler("z", 0, degrees=True).as_quat()
        ranked = centered_plan(Commander(), [0, 0, .08, *identity], [.01, .02],
                               nearby_y, return_all=True)
        self.assertEqual(ranked[0]["thumb_side_world"], "-Y")
        self.assertLess(ranked[0]["approach_distance_m"], ranked[1]["approach_distance_m"])
        # Only the clockwise-over-5 case overrides the closer X face.
        for yaw in (-4.9, -5., -5.1, 6., -96., 84.):
            rotated = Rotation.from_euler("z", yaw, degrees=True).as_quat()
            rotation = Rotation.from_quat(rotated).as_matrix()
            # Start fingers exactly beside the negative-X-oriented face pair.
            normals = [np.array(n) for n in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
            normal = min(normals, key=lambda n: (rotation @ n)[0])
            nearby_x = np.zeros(16)
            nearby_x[4:7] = np.array([0., 0., .08]) + rotation @ (normal * .0425 + [0, 0, .008])
            nearby_x[8:11] = np.array([0., 0., .08]) + rotation @ (-normal * .039 + [0, 0, .008])
            ranked = centered_plan(Commander(), [0, 0, .08, *rotated], [.01, .02],
                                   nearby_x, return_all=True)
            expected = ["-Y"] if yaw in (-5.1, -96., 84.) else ["-X", "-Y"]
            self.assertEqual([plan["thumb_side_world"] for plan in ranked], expected,
                             "yaw={}".format(yaw))

    def test_clockwise_y_retries_ik_but_rejects_high_error(self):
        class Kin:
            part_joints_id = {"thumb": np.arange(4, 8), "finger1": np.arange(8, 12)}
            joints_id_to_lower_limit = np.full(16, -1.)
            joints_id_to_upper_limit = np.full(16, 1.)

            def __init__(self, error, retry_succeeds=False):
                self.error = error
                self.retry_succeeds = retry_succeeds
                self.calls = 0

            def fingerIKSQP(self, name, pose, weights, seed):
                self.calls += 1
                error = self.error if name == "finger1" else 0.
                if self.retry_succeeds and np.linalg.norm(seed) > 1e-8:
                    error = 0.
                return np.r_[pose[:3, 3] + [error, 0., 0.], 0.]

            def getTcpGlobalPose(self, name, q):
                return q[:3], [0, 0, 0, 1]

        class Commander:
            def __init__(self, error, retry_succeeds=False):
                self.leap_kin = Kin(error, retry_succeeds)

            def set_fake_cube_transform_from_pos_quat(self, position, quaternion):
                self._cube_transform = np.eye(4)
                self._cube_transform[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
                self._cube_transform[:3, 3] = position

        quat = Rotation.from_euler("z", -6., degrees=True).as_quat()
        for error, retry_succeeds, expected_error in ((.0019, False, 1.9),
                                                       (.003, True, 0.),
                                                       (.006, True, 0.)):
            commander = Commander(error, retry_succeeds)
            plans = centered_plan(commander, [0, 0, .08, *quat], [.01, .02],
                                  np.zeros(16), return_all=True)
            self.assertEqual([p["thumb_side_world"] for p in plans], ["-Y"])
            self.assertAlmostEqual(plans[0]["max_ik_error_mm"], expected_error, places=5)
            if error > .002:
                self.assertGreater(commander.leap_kin.calls, 14)
        for error in (.0021, .003, .006):
            commander = Commander(error, False)
            self.assertIsNone(centered_plan(commander, [0, 0, .08, *quat], [.01, .02],
                                            np.zeros(16)))

    def test_clockwise_y_only_otherwise_try_nearest_then_fallback(self):
        class Kin:
            part_joints_id = {"thumb": np.arange(4, 8), "finger1": np.arange(8, 12)}
            joints_id_to_lower_limit = np.full(16, -1.)
            joints_id_to_upper_limit = np.full(16, 1.)

            def __init__(self, failing):
                self.failing = failing
                self.thumb_attempts = []

            def fingerIKSQP(self, name, pose, weights, seed):
                position = pose[:3, 3].copy()
                if name == "thumb":
                    side = "-Y" if position[1] < -.01 else "-X"
                    self.thumb_attempts.append(side)
                    if side in self.failing:
                        position[0] += .01
                return np.r_[position, 0.]

            def getTcpGlobalPose(self, name, q):
                return q[:3], [0, 0, 0, 1]

        class Commander:
            def __init__(self, failing):
                self.leap_kin = Kin(failing)

            def set_fake_cube_transform_from_pos_quat(self, position, quaternion):
                self._cube_transform = np.eye(4)
                self._cube_transform[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
                self._cube_transform[:3, 3] = position

        for yaw, y_only in ((-6., True), (-5.1, True), (-5., False), (-4.9, False),
                            (6., False), (-96., True), (84., True), (96., False)):
            quat = Rotation.from_euler("z", yaw, degrees=True).as_quat()
            cube = [0, 0, .08, *quat]
            rotation = Rotation.from_quat(quat).as_matrix()
            normals = [np.array(n) for n in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]

            def start_near(axis):
                normal = min(normals, key=lambda n: (rotation @ n)[axis])
                start = np.zeros(16)
                start[4:7] = np.array([0., 0., .08]) + rotation @ (normal * .0425 + [0, 0, .008])
                start[8:11] = np.array([0., 0., .08]) + rotation @ (-normal * .039 + [0, 0, .008])
                return start

            near_y = start_near(1)
            commander = Commander(set())
            plan = centered_plan(commander, cube, [0, 0], near_y)
            self.assertEqual(plan["thumb_side_world"], "-Y")
            self.assertEqual(set(commander.leap_kin.thumb_attempts), {"-Y"})
            commander = Commander({"-Y"})
            plan = centered_plan(commander, cube, [0, 0], near_y)
            self.assertEqual(commander.leap_kin.thumb_attempts[0], "-Y")
            if y_only:
                self.assertIsNone(plan)
                self.assertNotIn("-X", commander.leap_kin.thumb_attempts)
            else:
                self.assertEqual(plan["thumb_side_world"], "-X")
                self.assertIn("-X", commander.leap_kin.thumb_attempts)
                near_x = start_near(0)
                self.assertEqual(centered_plan(Commander(set()), cube, [0, 0], near_x)
                                 ["thumb_side_world"], "-X")
                self.assertEqual(centered_plan(Commander({"-X"}), cube, [0, 0], near_x)
                                 ["thumb_side_world"], "-Y")
            commander = Commander({"-Y", "-X"})
            self.assertIsNone(centered_plan(commander, cube, [0, 0], near_y))

    def test_preferred_face_searches_avoidance_before_falling_back(self):
        calls = []
        preferred = {"normal": [-1, 0, 0], "priority": 0, "thumb_side_world": "-X", "q": [np.zeros(16)]}
        fallback = {"normal": [1, 0, 0], "priority": 2, "thumb_side_world": "+X", "q": [np.ones(16)]}

        class Checker:
            def select(self, q, targets, allow_move, **kwargs):
                is_preferred = targets[0][0] == 0
                calls.append((is_preferred, allow_move))
                if is_preferred and not allow_move:
                    raise ClearanceUnavailable("食指阻挡")
                changed = q.copy()
                changed[0] = .2 if is_preferred else 0.
                return changed, ["食指"] if is_preferred else [], {"食指": .01, "无名指": .01}

        plan, pose, moved, _ = select_centered_plan([preferred, fallback], Checker(),
                                                     np.zeros(16), np.zeros(16))
        self.assertIs(plan, preferred)
        self.assertEqual(moved, ["食指"])
        self.assertEqual(pose[0], .2)
        self.assertEqual(calls, [(True, True)])

    def test_other_face_is_tried_if_preferred_search_fails(self):
        preferred = {"normal": [-1, 0, 0], "priority": 0, "thumb_side_world": "-X", "q": [np.zeros(16)]}
        fallback = {"normal": [0, -1, 0], "priority": 1, "thumb_side_world": "-Y", "q": [np.ones(16)]}

        class Checker:
            def select(self, q, targets, **kwargs):
                if targets[0][0] == 0:
                    raise ClearanceUnavailable("不可避让")
                return q, [], {"食指": .01, "无名指": .01}

        plan, _, _, _ = select_centered_plan([preferred, fallback], Checker(),
                                              np.zeros(16), np.zeros(16))
        self.assertIs(plan, fallback)

    def test_opposite_face_is_never_used_when_preferred_faces_fail(self):
        preferred = {"normal": [-1, 0, 0], "priority": 0, "thumb_side_world": "-X", "q": [np.zeros(16)]}
        reversed_plan = {"normal": [1, 0, 0], "priority": 2, "thumb_side_world": "+X", "q": [np.ones(16)]}
        calls = []

        class Checker:
            def select(self, q, targets, **kwargs):
                calls.append(targets[0][0])
                if targets[0][0] == 0:
                    raise ClearanceUnavailable("不可避让")
                return q, [], {"食指": .01, "无名指": .01}

        with self.assertRaises(ClearanceUnavailable):
            select_centered_plan([preferred, reversed_plan], Checker(), np.zeros(16), np.zeros(16))
        self.assertEqual(calls, [0.])

    def test_motor_quantization_does_not_shift_a_tick_when_reencoded(self):
        class Hand:
            real_to_sim_indices = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]
            sim_to_real_indices = [1, 0, 2, 3, 9, 8, 10, 11, 13, 12, 14, 15, 4, 5, 6, 7]
            lo, hi = lhu.LEAPsim_limits()
            leap_dof_lower = lo[real_to_sim_indices]
            leap_dof_upper = hi[real_to_sim_indices]

            def sim_to_real(self, q):
                return q[self.sim_to_real_indices]

        hand = Hand()
        checker = SyntheticClearance()
        checker.hand = hand
        checker.motor_limits = {i: (-90., 60.) for i in range(16)}
        raw = np.full(16, math.pi)
        reference = np.zeros(16)
        rng = np.random.RandomState(42)
        for _ in range(100):
            candidate = rng.uniform(-1.5, 1.5, 16)
            command = middle_thumb_raw_target(candidate, hand, raw, ACTIVE_MOTORS)
            expected = np.trunc(command / RAD_PER_TICK)
            stable = checker._quantize(candidate, reference, raw)
            actual = np.trunc(middle_thumb_raw_target(stable, hand, raw, ACTIVE_MOTORS) / RAD_PER_TICK)
            held_ids = [0, 1, 2, 3, 8, 9, 10, 11]
            np.testing.assert_array_equal(actual[held_ids], expected[held_ids])
            index_only = checker._quantize(candidate, reference, raw, np.arange(4))
            np.testing.assert_array_equal(index_only[4:], reference[4:])
        lower, upper = checker._bounds(np.arange(4))
        for vector in (lower, upper, (lower + upper) / 2):
            candidate = reference.copy()
            candidate[:4] = vector
            command = middle_thumb_raw_target(candidate, hand, raw, ACTIVE_MOTORS)
            degrees = (np.trunc(command / RAD_PER_TICK) - 2048) * 360. / 4096.
            self.assertTrue(np.all(degrees[:4] >= -90.))
            self.assertTrue(np.all(degrees[:4] <= 60.))

    def test_fixed_avoidance_uses_exact_recorded_ticks_and_holds_active_fingers(self):
        class Hand:
            real_to_sim_indices = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]
            sim_to_real_indices = [1, 0, 2, 3, 9, 8, 10, 11, 13, 12, 14, 15, 4, 5, 6, 7]
            lo, hi = lhu.LEAPsim_limits()
            leap_dof_lower = lo[real_to_sim_indices]
            leap_dof_upper = hi[real_to_sim_indices]

            def sim_to_real(self, q):
                return q[self.sim_to_real_indices]

        hand = Hand()
        raw = np.full(16, 2048 * RAD_PER_TICK)
        start = np.linspace(-.5, .5, 16)
        limits = {i: (-180, 180) for i in range(16)}
        target = fixed_avoidance_pose(start, hand, limits)
        np.testing.assert_array_equal(target[4:12], start[4:12])
        command = middle_thumb_raw_target(target, hand, raw, ACTIVE_MOTORS)
        for motor_id, ticks in FIXED_AVOIDANCE_TICKS.items():
            self.assertEqual(int(command[motor_id] / RAD_PER_TICK), ticks)
        limits[8] = (-20, 20)
        with self.assertRaises(CenteredPlanUnreachable):
            fixed_avoidance_pose(start, hand, limits)

    def test_fixed_pose_clears_recorded_natural_approach(self):
        from leap_task_B.leap_grasp_cube import LeapGraspCommander

        class Hand:
            real_to_sim_indices = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]
            sim_to_real_indices = [1, 0, 2, 3, 9, 8, 10, 11, 13, 12, 14, 15, 4, 5, 6, 7]
            lo, hi = lhu.LEAPsim_limits()
            leap_dof_lower = lo[real_to_sim_indices]
            leap_dof_upper = hi[real_to_sim_indices]

            def sim_to_real(self, q):
                return q[self.sim_to_real_indices]

        hand = Hand()
        raw = np.array([1370, 2083, 2355, 2773, 2048, 2252, 2833, 2726,
                        2537, 1975, 2660, 2702, 2096, 3196, 2794, 2971]) * RAD_PER_TICK
        start = (raw - 3.14159)[hand.real_to_sim_indices]
        fixed = fixed_avoidance_pose(start, hand, {i: (-180, 180) for i in range(16)})
        command = middle_thumb_raw_target(fixed, hand, raw, ACTIVE_MOTORS)
        raw = np.trunc(command / RAD_PER_TICK) * RAD_PER_TICK
        start = (raw - 3.14159)[hand.real_to_sim_indices]
        cube = [-.0604896332, .0439714631, .0903087014,
                .5466235228, -.4675684491, .5636544257, .4060494528]
        with contextlib.redirect_stdout(io.StringIO()):
            commander = LeapGraspCommander(visualize=False)
            plans = centered_plan(commander, cube, [-.0525, .03], start, hand, raw, return_all=True)
        self.assertTrue(plans)
        self.assertEqual(plans[0]["normal"], [1, 0, 0])
        checker = FingerClearance(commander.leap_kin.model, hand)
        _, _, distances = checker.select(start, plans[0]["q"], allow_move=False, start_raw=raw)
        self.assertGreater(distances["食指"], .006)
        self.assertGreater(distances["无名指"], .006)


if __name__ == "__main__":
    unittest.main()
