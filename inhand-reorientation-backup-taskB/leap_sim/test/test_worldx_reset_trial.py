"""Offline tests for the isolated conditional world-X reset planner."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim/hardware"))
from middle_thumb_trial import centered_plan as original_plan
from worldx_reset_trial_planner import centered_plan
import parallel_reset_planner as parallel


class Kin:
    part_joints_id = {"thumb": np.arange(4, 8), "finger1": np.arange(8, 12)}
    joints_id_to_lower_limit = np.full(16, -10.)
    joints_id_to_upper_limit = np.full(16, 10.)

    def fingerIKSQP(self, name, pose, weights, seed):
        return np.r_[pose[:3, 3], 0.]

    def getTcpGlobalPose(self, name, q):
        return q[:3], [0., 0., 0., 1.]


class Commander:
    leap_kin = Kin()

    def set_fake_cube_transform_from_pos_quat(self, position, quaternion):
        self._cube_transform = np.eye(4)
        self._cube_transform[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
        self._cube_transform[:3, 3] = position


class WorldXResetPlannerTests(unittest.TestCase):
    def plan(self, yaw, initial=None, **kwargs):
        quat = Rotation.from_euler("z", yaw, degrees=True).as_quat()
        start = np.zeros(16) if initial is None else initial
        return centered_plan(Commander(), [0., 0., .089, *quat], [.01, .02], start,
                             return_all=True, **kwargs)

    def test_relaxed_search_keeps_only_complete_paths_below_four_mm(self):
        class OffsetKin(Kin):
            offset = .0025

            def fingerIKSQP(self, name, pose, weights, seed):
                return np.r_[pose[:3, 3] + [self.offset, 0., 0.], 0.]

        class OffsetCommander(Commander):
            leap_kin = OffsetKin()

        commander = OffsetCommander()
        args = (commander, [0., 0., .089, 0., 0., 0., 1.], [.01, .02], np.zeros(16))
        self.assertEqual(centered_plan(*args, return_all=True), [])
        plans = centered_plan(*args, return_all=True, ik_tolerance=.004)
        self.assertTrue(plans)
        self.assertTrue(all(len(plan['q']) == 7 and 2. < plan['max_ik_error_mm'] < 4.
                            for plan in plans))
        commander.leap_kin.offset = .0041
        self.assertEqual(centered_plan(*args, return_all=True, ik_tolerance=.004), [])

    def test_middle_full_flow_prefers_nearest_valid_strict_path(self):
        hand = SimpleNamespace(real_to_sim_indices=list(range(16)),
                               leap_dof_lower=np.full(16, -1.), leap_dof_upper=np.ones(16))
        commander = SimpleNamespace(leap_kin=SimpleNamespace(model=object()))
        snapshot = {'cube': np.array([0., 0., .089, 0., 0., 0., 1.]), 'raw': np.ones(16) * np.pi,
                    'limits': {}, 'init_pose': np.zeros(16), 'retaining_middle_avoidance': True,
                    'goal_xy': np.zeros(2), 'reset_cube_z': .089, 'thumb_precontact_gap': .0175,
                    'cube_margin': -.005, 'yaw_adjust_rad': None}
        for errors, blocked, expected, examined in (((1.8, .2), set(), '-X', ['-X']),
                                                    ((1.8, .2), {'-X'}, '-Y', ['-X', '-Y']),
                                                    ((3., 2.5), set(), '-Y', ['-Y'])):
            with self.subTest(errors=errors, blocked=blocked):
                plans = [{'thumb_side_world': side, 'max_ik_error_mm': error,
                          'q': [np.full(16, value)]}
                         for side, error, value in (('-X', errors[0], 1.), ('-Y', errors[1], 2.))]
                seen = []
                checker = SimpleNamespace(plan=Mock(side_effect=lambda start, target, *args:
                    seen.append('-X' if target[0] == 1. else '-Y') or
                    (None if seen[-1] in blocked else [target])))
                def fake_planner(*args, **kwargs):
                    self.assertEqual(kwargs['middle_contact_margin'], .009)
                    for candidate in plans:
                        if kwargs['stop_on_plan'](candidate):
                            return [candidate]
                    return plans
                with patch.object(parallel, '_raw_target', return_value=snapshot['raw']), \
                     patch.object(parallel, 'fixed_avoidance_pose'), \
                     patch.object(parallel, 'CubeAvoidancePlanner', return_value=checker), \
                     patch.object(parallel, 'centered_plan', side_effect=fake_planner):
                    result = parallel._middle_plan(commander, hand, snapshot)
                self.assertEqual(result['middle']['thumb_side_world'], expected)
                self.assertEqual(seen, examined)

    def test_home_and_avoidance_keep_independent_first_valid_paths(self):
        hand = SimpleNamespace(real_to_sim_indices=list(range(16)),
                               leap_dof_lower=np.full(16, -1.), leap_dof_upper=np.ones(16))
        commander = SimpleNamespace(leap_kin=SimpleNamespace(model=object()))
        snapshot = {'cube': np.array([0., 0., .089, 0., 0., 0., 1.]), 'raw': np.ones(16) * np.pi,
                    'limits': {}, 'init_pose': np.zeros(16), 'retaining_middle_avoidance': True,
                    'goal_xy': np.zeros(2), 'reset_cube_z': .089, 'thumb_precontact_gap': .0175,
                    'cube_margin': -.005, 'yaw_adjust_rad': None, 'four_enabled': True,
                    'retaining_home_pose': True}
        plans = [{'thumb_side_world': side, 'max_ik_error_mm': error,
                  'q': [np.full(16, value) for _ in range(7)]}
                 for side, error, value in (('-X', .3, 1.), ('-Y', .7, 2.))]
        ordinary = SimpleNamespace(plan=Mock(side_effect=lambda start, target, *args: [target]))
        home = SimpleNamespace(plan=Mock(side_effect=lambda start, target, *args: [target]))
        collision = SimpleNamespace(clear=Mock(return_value=True),
                                    trajectory_clear=Mock(side_effect=[False, True]))
        def fake_planner(*args, **kwargs):
            for plan in plans:
                if kwargs['stop_on_plan'](plan):
                    return [plan]
            return plans
        with patch.object(parallel, '_raw_target', return_value=snapshot['raw']) as raw_target, \
             patch.object(parallel, 'fixed_avoidance_pose'), \
             patch.object(parallel, 'CubeAvoidancePlanner', side_effect=[ordinary, home]), \
             patch.object(parallel, 'prepare_four_finger_collision', return_value=collision), \
             patch.object(parallel, 'centered_plan', side_effect=fake_planner):
            result = parallel._middle_plan(commander, hand, snapshot)
        np.testing.assert_array_equal(raw_target.call_args_list[0].args[3], parallel.HELD_MOTORS)
        self.assertEqual(result['middle']['thumb_side_world'], '-X')
        self.assertEqual(result['four']['thumb_side_world'], '-Y')
        self.assertTrue(result['four']['passive_reset_hand'])
        for point in result['four']['q']:
            np.testing.assert_allclose(point[parallel.HELD_SIM], np.pi - 3.14159)

    def test_extra_closing_moves_only_middle_contact_targets(self):
        before = {p['thumb_side_world']: p for p in self.plan(0., middle_contact_margin=.007)}
        after = {p['thumb_side_world']: p for p in self.plan(0., middle_contact_margin=.009)}
        self.assertEqual(before.keys(), after.keys())
        for side in before:
            for i, (old, new) in enumerate(zip(before[side]['waypoint_targets'], after[side]['waypoint_targets'])):
                np.testing.assert_allclose(old['thumb'], new['thumb'], atol=1e-12)
                distance = np.linalg.norm(new['finger1'] - old['finger1'])
                self.assertAlmostEqual(distance, .002 if 0 < i < 6 else 0., places=9)

    def test_explicit_yaw_adjustment_plans_requested_target_not_nearest_axis(self):
        plans = self.plan(10., yaw_adjust_rad=np.pi / 2.)
        self.assertTrue(plans)
        for plan in plans:
            self.assertTrue(plan['explicit_yaw_target'])
            self.assertAlmostEqual(plan['yaw_start_deg'], 10.)
            self.assertAlmostEqual(plan['yaw_target_deg'], 100.)
            self.assertAlmostEqual(plan['yaw_adjust_deg'], 90.)
            rotation = Rotation.from_euler('z', 100., degrees=True).as_matrix()
            expected = np.array([.01, .02, .089]) + rotation @ (
                np.asarray(plan['normal']) * (.025 + .014) + [0., 0., .008])
            np.testing.assert_allclose(plan['waypoint_targets'][-1]['thumb'], expected, atol=1e-12)

    def test_horizontal_full_flow_targets_ignore_roll_and_pitch(self):
        def plans(roll, pitch):
            quat = Rotation.from_euler('xyz', (roll, pitch, 20.), degrees=True).as_quat()
            return centered_plan(Commander(), [0., 0., .089, *quat], [.01, .02], np.zeros(16),
                                 return_all=True, horizontal=True)
        level = {plan['thumb_side_world']: plan for plan in plans(0., 0.)}
        tilted = {plan['thumb_side_world']: plan for plan in plans(8., -6.)}
        self.assertEqual(level.keys(), tilted.keys())
        for side in level:
            for first, second in zip(level[side]['waypoint_targets'], tilted[side]['waypoint_targets']):
                for name in ('thumb', 'finger1'):
                    np.testing.assert_allclose(first[name], second[name], atol=1e-12)
                    self.assertAlmostEqual(second[name][2], .097)

    def test_fixed_followers_try_two_offsets_without_follow_error_or_grid_search(self):
        class Solver:
            def __init__(self, kin, name):
                self.name = name
                self.indices = np.arange(4) if name == 'finger0' else np.arange(8, 12)

            def paths(self, targets, start):
                # The first ring offset has no IK solution; accept the second pair.
                if self.name == 'finger2' and targets[0, 1] > .058:
                    return iter(())
                return iter((np.tile(np.array([.1, .2, .3, .4]), (5, 1)),))

        start = np.zeros(16)
        points = [np.full(16, .05 * i) for i in range(7)]
        plan = {'q': points, 'approach_path': [points[0]], 'max_ik_error_mm': .42}
        snapshot = {'cube': np.array([0., 0., .089, 0., 0., 0., 1.]),
                    'goal_xy': np.array([.01, .02]), 'reset_cube_z': .089}
        checker = SimpleNamespace(quantize=Mock(side_effect=lambda q, _: q))
        commander = SimpleNamespace(leap_kin=SimpleNamespace(model=object()))
        collision = SimpleNamespace(trajectory_clear=Mock(return_value=True))
        with patch.object(parallel, 'FingertipIK', Solver), \
             patch.object(parallel, 'prepare_four_finger_collision', return_value=collision):
            follow = parallel._four_finger_variant(commander, snapshot, plan, start, checker)
        self.assertEqual(follow['follow_offsets_mm'], ((28, -50, 14), (10, 55, 20)))
        self.assertEqual(len(follow['q']), 7)
        for original, combined in zip(points, follow['q']):
            np.testing.assert_array_equal(combined[4:8], original[4:8])
            np.testing.assert_array_equal(combined[12:16], original[12:16])
        self.assertEqual(plan['max_ik_error_mm'], .42)
        attempts = []
        class Unreachable(Solver):
            def paths(self, targets, start):
                attempts.append(tuple(targets[0]))
                return iter(())
        with patch.object(parallel, 'FingertipIK', Unreachable), \
             patch.object(parallel, 'prepare_four_finger_collision', return_value=collision):
            self.assertIsNone(parallel._four_finger_variant(
                SimpleNamespace(leap_kin=SimpleNamespace(model=object())), snapshot, plan, start, checker))
        self.assertEqual(len(attempts), 2)  # Only the two fixed pairs are tried.

        class Reachable(Solver):
            def paths(self, targets, start):
                return iter((np.tile(np.array([.1, .2, .3, .4]), (5, 1)),))
        collision.trajectory_clear.side_effect = (False, True)
        with patch.object(parallel, 'FingertipIK', Reachable), \
             patch.object(parallel, 'prepare_four_finger_collision', return_value=collision):
            follow = parallel._four_finger_variant(
                SimpleNamespace(leap_kin=SimpleNamespace(model=object())), snapshot, plan, start, checker)
        self.assertEqual(follow['follow_offsets_mm'], ((28, -50, 14), (10, 55, 20)))

    def test_clockwise_x_precontact_is_world_x_total_offset(self):
        yaw = -15.
        rotation = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        plans = self.plan(yaw, world_x_precontact_offset=.027)
        self.assertEqual({p["thumb_side_world"] for p in plans}, {"-X", "-Y"})
        for plan in plans:
            normal = np.asarray(plan["normal"])
            center = np.array([0., 0., .089]) + rotation @ (normal * .025 + [0., 0., .008])
            if plan["thumb_side_world"] == "-X":
                expected = center + [-.027, 0., 0.]
            else:
                expected = center + rotation @ (normal * .0175)
            np.testing.assert_allclose(plan["q"][0][4:7], expected, atol=1e-12)
            # The next contact point remains the original face-normal target.
            np.testing.assert_allclose(plan["q"][1][4:7],
                                       center + rotation @ (normal * .010), atol=1e-12)

    def test_other_yaws_match_original_planner_exactly(self):
        for yaw in (-5., -4., 0., 15.):
            quat = Rotation.from_euler("z", yaw, degrees=True).as_quat()
            cube = [0., 0., .089, *quat]
            old = original_plan(Commander(), cube, [.01, .02], np.zeros(16), return_all=True)
            new = centered_plan(Commander(), cube, [.01, .02], np.zeros(16), return_all=True,
                                world_x_precontact_offset=.040)
            self.assertEqual([p["thumb_side_world"] for p in new],
                             [p["thumb_side_world"] for p in old])
            for before, after in zip(old, new):
                np.testing.assert_allclose(before["q"], after["q"], atol=1e-12)

    def test_clockwise_face_order_follows_actual_approach_distance(self):
        yaw = -15.
        rotation = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        normals = [np.array(v, dtype=float) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
        for axis, expected in ((0, "-X"), (1, "-Y")):
            normal = min(normals, key=lambda n: (rotation @ n)[axis])
            face_center = np.array([0., 0., .089]) + rotation @ (normal * .025 + [0., 0., .008])
            start = np.zeros(16)
            start[4:7] = (face_center + [-.027, 0., 0.] if axis == 0 else
                          face_center + rotation @ (normal * .0175))
            start[8:11] = np.array([0., 0., .089]) + rotation @ (-normal * .039 + [0., 0., .008])
            plans = self.plan(yaw, start)
            self.assertEqual(plans[0]["thumb_side_world"], expected)
            self.assertLess(plans[0]["approach_distance_m"], plans[1]["approach_distance_m"])

    def test_offset_parameter_and_input_validation(self):
        for offset in (.012, .027, .039):
            plan = next(p for p in self.plan(-15., world_x_precontact_offset=offset)
                        if p["thumb_side_world"] == "-X")
            normal = np.asarray(plan["normal"])
            rotation = Rotation.from_euler("z", -15., degrees=True).as_matrix()
            face = np.array([0., 0., .089]) + rotation @ (normal * .025 + [0., 0., .008])
            np.testing.assert_allclose(plan["q"][0][4:7], face + [-offset, 0., 0.])
        for offset in (-.001, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.plan(-15., world_x_precontact_offset=offset)

    def test_middle_contact_margin_moves_only_closure_and_transfer_inward(self):
        for yaw in (-15., 18.):
            original = {plan["thumb_side_world"]: plan for plan in self.plan(yaw)}
            with_margin = {plan["thumb_side_world"]: plan for plan in self.plan(yaw, middle_contact_margin=.001)}
            self.assertEqual(original.keys(), with_margin.keys())
            for side, before in original.items():
                after = with_margin[side]
                for index, progress in enumerate((0., 0., .25, .5, .75, 1., 1.)):
                    expected = np.zeros(16)
                    if 0 < index < 6:
                        angle = yaw + progress * after["yaw_adjust_deg"]
                        rotation = Rotation.from_euler("z", angle, degrees=True)
                        expected[8:11] = .001 * rotation.apply(after["normal"])
                    np.testing.assert_allclose(after["q"][index] - before["q"][index], expected, atol=1e-12)

    def test_invalid_middle_contact_margin_is_rejected(self):
        for margin in (-.001, .010, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.plan(0., middle_contact_margin=margin)

    def test_fingers_have_independent_world_offsets_and_thumb_margin(self):
        yaw = 18.
        middle_offset = np.array([-.001, .002, -.003])
        thumb_offset = np.array([.003, -.001, .002])
        thumb_margin = .0015
        original = {p["thumb_side_world"]: p for p in self.plan(yaw)}
        adjusted = {p["thumb_side_world"]: p for p in self.plan(
            yaw, middle_contact_offset=middle_offset, thumb_contact_offset=thumb_offset,
            thumb_contact_margin=thumb_margin)}
        self.assertEqual(original.keys(), adjusted.keys())
        for side, before in original.items():
            after = adjusted[side]
            for index, progress in enumerate((0., 0., .25, .5, .75, 1., 1.)):
                expected = np.zeros(16)
                if 0 < index < 6:
                    angle = yaw + progress * after["yaw_adjust_deg"]
                    outward = Rotation.from_euler("z", angle, degrees=True).apply(after["normal"])
                    expected[4:7] = thumb_offset - thumb_margin * outward
                    expected[8:11] = middle_offset
                np.testing.assert_allclose(after["q"][index] - before["q"][index], expected, atol=1e-12)

    def test_invalid_thumb_margin_and_world_offsets_are_rejected(self):
        cases = ({"thumb_contact_margin": -.001}, {"thumb_contact_margin": .010},
                 {"middle_contact_offset": (0., float("nan"), 0.)}, {"thumb_contact_offset": (0., 0.)})
        for options in cases:
            with self.assertRaises(ValueError):
                self.plan(0., **options)

    def test_clockwise_x_rejection_falls_back_to_y(self):
        class RejectXKin(Kin):
            def fingerIKSQP(self, name, pose, weights, seed):
                position = pose[:3, 3].copy()
                if name == "thumb" and abs(position[0]) > abs(position[1]):
                    position[2] += .01
                return np.r_[position, 0.]

        class RejectXCommander(Commander):
            leap_kin = RejectXKin()

        yaw = -15.
        rotation = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        normals = [np.array(v) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
        normal = min(normals, key=lambda n: (rotation @ n)[0])
        cube_center = np.array([0., 0., .089])
        face = cube_center + rotation @ (normal * .025 + [0., 0., .008])
        start = np.zeros(16)
        start[4:7] = face + [-.027, 0., 0.]
        start[8:11] = cube_center + rotation @ (-normal * .039 + [0., 0., .008])
        quat = Rotation.from_euler("z", yaw, degrees=True).as_quat()
        result = centered_plan(RejectXCommander(), [*cube_center, *quat], [.01, .02], start)
        self.assertEqual(result["thumb_side_world"], "-Y")


if __name__ == "__main__":
    unittest.main()
