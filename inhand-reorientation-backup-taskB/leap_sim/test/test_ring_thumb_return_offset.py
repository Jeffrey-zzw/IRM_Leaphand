"""Offline checks for the ring/thumb trial's offset return."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import isaacgym  # Import before agent_hw loads torch.
import numpy as np

hardware_dir = Path(__file__).resolve().parents[1] / "leapsim/hardware"
sys.path.insert(0, str(hardware_dir if hardware_dir.is_dir() else Path(__file__).resolve().parent))
import ring_thumb_trial_planner as planner
import ring_thumb_reset_trial as trial
import continuous_reset_flip_trial as continuous
import full_reorientation_flow as flow
from cube_avoidance import CubeAvoidanceUnavailable
from leap_hardware import leap_hand_utils as lhu
from middle_thumb_trial import CenteredPlanUnreachable, RAD_PER_TICK, middle_thumb_raw_target
from reset_feedback_guard import ResetTrackingError


REQUESTED_INDEX_TICKS = np.array([1462, 2439, 2216, 2971])


class Hand:
    real_to_sim_indices = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]
    sim_to_real_indices = [1, 0, 2, 3, 9, 8, 10, 11, 13, 12, 14, 15, 4, 5, 6, 7]
    lower, upper = lhu.LEAPsim_limits()
    leap_dof_lower = lower[real_to_sim_indices]
    leap_dof_upper = upper[real_to_sim_indices]

    def sim_to_real(self, values):
        return values[self.sim_to_real_indices]


class LinearKin:
    part_joints_id = {"thumb": np.arange(4, 8), "finger2": np.arange(12, 16)}
    joints_id_to_lower_limit = Hand.leap_dof_lower
    joints_id_to_upper_limit = Hand.leap_dof_upper
    model = object()

    def getTcpGlobalPose(self, name, q):
        return q[:3].copy(), [0., 0., 0., 1.]

    def fingerIKSQP(self, name, pose, weight, seed):
        return np.r_[pose[:3, 3], seed[3]]


class ClearModel:
    def __init__(self, *args, **kwargs):
        pass

    def cube_clear(self, *args, **kwargs):
        return True

    def distances(self, q):
        return {"finger": .01}

    def trajectory_clearance(self, *args, **kwargs):
        return {"finger": .01}


class ClearAvoidance:
    def __init__(self, _model, hand, _limits, start_raw, _cube, _interrupt=None, *, cube_margin=None,
                 reuse_model=False, simplify_path=False, active_fingers=None):
        self.hand, self.start_raw = hand, start_raw

    def plan(self, _start, goal, *args):
        return [np.asarray(goal).copy()]

    def segment_clear(self, *args, **kwargs):
        return True

    def quantize(self, q, held_motors=()):
        raw = middle_thumb_raw_target(q, self.hand, self.start_raw, held_motors)
        return (np.trunc(raw / RAD_PER_TICK) * RAD_PER_TICK - 3.14159)[self.hand.real_to_sim_indices]


class OffsetPlanTests(unittest.TestCase):
    def setUp(self):
        avoidance = patch.object(planner, "CubeAvoidancePlanner", ClearAvoidance)
        avoidance.start()
        self.addCleanup(avoidance.stop)
        self.hand = Hand()
        self.kin = LinearKin()
        self.limits = {motor: (-180., 180.) for motor in range(16)}
        self.reference = np.full(16, math.pi - 3.14159)
        start_ticks = np.full(16, 2048)
        start_ticks[13] += 26  # Measured thumb differs from reset_hand by about 0.04 radians.
        self.raw = start_ticks * RAD_PER_TICK
        self.start = (self.raw - 3.14159)[self.hand.real_to_sim_indices]
        half_yaw = math.radians(10.) / 2.
        self.cube = [-.040, .040, .089, 0., 0., math.sin(half_yaw), math.cos(half_yaw)]

    def plan(self):
        with patch.object(planner, "FingerClearance", ClearModel):
            return planner.ring_thumb_plan(self.kin, self.cube, self.start, self.hand,
                                           self.raw, self.limits, [-.040, .030], reset_sim=self.reference)

    def test_return_offsets_reset_hand_reference_and_preserves_other_motors(self):
        result = self.plan()
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result["goal_xy"], [-.040, .030])
        np.testing.assert_allclose(result["return_tip"], self.reference[4:7] + [0., -.050, 0.])
        ticks = np.trunc(middle_thumb_raw_target(result["return_q"], self.hand, self.raw,
                                                planner.HELD_MOTORS) / RAD_PER_TICK)
        decoded = (ticks * RAD_PER_TICK - 3.14159)[self.hand.real_to_sim_indices]
        np.testing.assert_allclose(decoded[4:7], result["return_tip"], atol=.002)
        np.testing.assert_array_equal(ticks[:12], np.rint(self.raw[:12] / RAD_PER_TICK))
        self.assertGreater(abs(result["return_tip"][1] - (self.start[5] - .050)), .03)

    def test_relaxed_search_keeps_complete_safe_candidates(self):
        original = self.kin.fingerIKSQP

        def biased(name, pose, weight, seed):
            solution = original(name, pose, weight, seed)
            if pose[2, 3] > .08:  # Keep the separate thumb return at 2 mm.
                solution[0] += .0025
            return solution

        self.kin.fingerIKSQP = biased
        with patch.object(planner, "FingerClearance", ClearModel):
            args = (self.kin, self.cube, self.start, self.hand, self.raw, self.limits, [-.040, .030])
            self.assertIsNone(planner.ring_thumb_plan(*args, reset_sim=self.reference))
            plans = planner.ring_thumb_plan(*args, reset_sim=self.reference,
                                            ik_tolerance=.004, return_all=True)
        self.assertTrue(plans)
        self.assertTrue(all(len(plan['q']) == 7 and 2. < plan['max_ik_error_mm'] < 4.
                            for plan in plans))

    def test_full_flow_stops_at_first_two_mm_face_and_uses_requested_rotation(self):
        args = (self.kin, self.cube, self.start, self.hand, self.raw, self.limits, [-.040, .030])
        with patch.object(planner, 'FingerClearance', side_effect=AssertionError('unexpected 5 mm check')), \
             patch.object(planner, 'return_path_clear', side_effect=AssertionError('unexpected return check')), \
             patch.object(ClearAvoidance, 'plan', autospec=True,
                          side_effect=lambda self, start, goal, *args: [np.asarray(goal).copy()]) as approach:
            plans = planner.ring_thumb_plan(*args, reset_sim=self.reference, ik_tolerance=.004,
                                            return_all=True, full_flow=True,
                                            cube_margin=-.005, yaw_adjust_rad=-math.pi / 2.)
        self.assertEqual(len(plans), 1)
        self.assertEqual(approach.call_count, 2)  # First complete face exceeds 2 mm.
        self.assertAlmostEqual(plans[0]['yaw_start_deg'], 10.)
        self.assertAlmostEqual(plans[0]['yaw_target_deg'], -80.)
        self.assertTrue(plans[0]['explicit_yaw_target'])
        normal = np.asarray(plans[0]['normal'], dtype=float)
        angle = math.radians(-80.)
        outward = np.array([math.cos(angle) * normal[0] - math.sin(angle) * normal[1],
                            math.sin(angle) * normal[0] + math.cos(angle) * normal[1], 0.])
        expected = np.array([-.040, .030, .089 + .008]) + (.025 + .014) * outward
        np.testing.assert_allclose(plans[0]['q'][-1][self.kin.part_joints_id['thumb']][:3], expected)

    def test_full_flow_limits_motor_8_during_ik_and_restores_model_bounds(self):
        id8 = self.hand.real_to_sim_indices.index(8)
        original_lower = self.kin.joints_id_to_lower_limit[id8]
        original_solve = self.kin.fingerIKSQP
        seen_lower = []

        def solve(name, pose, weight, seed):
            if name == 'finger2':
                seen_lower.append(self.kin.joints_id_to_lower_limit[id8])
            return original_solve(name, pose, weight, seed)

        self.kin.fingerIKSQP = solve
        args = (self.kin, self.cube, self.start, self.hand, self.raw, self.limits, [-.040, .030])
        plans = planner.ring_thumb_plan(*args, reset_sim=self.reference, ik_tolerance=.004,
                                        return_all=True, full_flow=True)
        self.assertTrue(plans)
        self.assertTrue(seen_lower)
        self.assertTrue(all(value > math.radians(-30.) for value in seen_lower))
        self.assertEqual(self.kin.joints_id_to_lower_limit[id8], original_lower)
        for point in (*plans[0]['approach_path'], *plans[0]['q'], plans[0]['return_q']):
            raw = middle_thumb_raw_target(point, self.hand, self.raw, planner.HELD_MOTORS)
            tick = math.trunc(raw[8] / RAD_PER_TICK)
            self.assertGreater((tick - 2048) * 360. / 4096., -30.)

    def test_full_flow_checks_remaining_faces_if_none_meets_two_mm(self):
        original = self.kin.fingerIKSQP
        def biased(name, pose, weight, seed):
            solution = original(name, pose, weight, seed)
            if pose[2, 3] > .08:
                solution[0] += .0025
            return solution
        self.kin.fingerIKSQP = biased
        args = (self.kin, self.cube, self.start, self.hand, self.raw, self.limits, [-.040, .030])
        with patch.object(ClearAvoidance, 'plan', autospec=True,
                          side_effect=lambda self, start, goal, *args: [np.asarray(goal).copy()]) as approach:
            plans = planner.ring_thumb_plan(*args, reset_sim=self.reference, ik_tolerance=.004,
                                            return_all=True, full_flow=True)
        self.assertEqual(approach.call_count, 4)
        self.assertTrue(plans)
        self.assertTrue(all(2. < plan['max_ik_error_mm'] < 4. for plan in plans))

    def test_cached_target_angle_is_checked_without_rechecking_collision_paths(self):
        args = (self.kin, self.cube, self.start, self.hand, self.raw, self.limits, [-.040, .030])
        plans = planner.ring_thumb_plan(*args, reset_sim=self.reference, ik_tolerance=.004,
                                        return_all=True, full_flow=True, yaw_adjust_rad=-math.pi / 2.)
        player = object.__new__(flow.FullFlowPlayer)
        player.leap_hw = self.hand
        player.real_to_sim_indices = self.hand.real_to_sim_indices
        player.grasp_commander = SimpleNamespace(leap_kin=self.kin)
        player._record = Mock()
        player._check_reset_interrupt = Mock()
        cached = {'plan': plans[0], 'cube': np.asarray(self.cube), 'goal_xy': np.array([-.040, .030]),
                  'allowed_error_mm': 2., 'kind': 'ring'}
        with patch.object(flow, 'CubeAvoidancePlanner', side_effect=AssertionError('unexpected collision recheck')):
            player._full_flow_validate_ring_after(cached, np.asarray(self.cube), self.raw,
                                                  self.start, self.limits)
        self.assertLess(cached['plan']['max_ik_error_mm'], 2.)

    def test_planner_searches_when_start_goal_or_path_is_outside_old_rectangles(self):
        # The last pair has both endpoints in the old rectangles but its
        # straight path crosses their gap.
        for start_xy, goal_xy in (((-.058, .020), (-.040, .030)),
                                  ((-.040, .040), (-.080, 0.)),
                                  ((-.080, .028), (-.040, .020))):
            with self.subTest(start=start_xy, goal=goal_xy), \
                    patch.object(planner, "FingerClearance", ClearModel), \
                    patch.object(self.kin, "fingerIKSQP", wraps=self.kin.fingerIKSQP) as solve:
                cube = self.cube.copy()
                cube[:2] = start_xy
                result = planner.ring_thumb_plan(self.kin, cube, self.start, self.hand,
                                                 self.raw, self.limits, goal_xy, reset_sim=self.reference)
                self.assertGreater(solve.call_count, 0)
                self.assertIsNotNone(result)
                np.testing.assert_allclose(result["goal_xy"], goal_xy)

    def test_no_transfer_plan_when_offset_return_path_is_blocked(self):
        with patch.object(planner, "return_path_clear", return_value=False) as check:
            self.assertIsNone(self.plan())
        self.assertGreater(check.call_count, 0)

    def test_no_transfer_plan_when_offset_exceeds_motor_limit(self):
        self.limits[13] = (-.5, .5)
        self.assertIsNone(self.plan())

    def test_return_checker_rejects_finger_and_cube_collisions(self):
        checker = ClearModel()
        start, goal = np.zeros(16), np.ones(16)
        checker.distances = lambda q: {"finger": .004 if q[0] >= .5 else .01}
        self.assertFalse(planner.return_path_clear(checker, start, goal, np.zeros(3), 0., 5))
        checker.distances = lambda q: {"finger": .01}
        checker.cube_clear = lambda q, *args, **kwargs: q[0] < .5
        self.assertFalse(planner.return_path_clear(checker, start, goal, np.zeros(3), 0., 5))

    def test_cube_avoidance_failure_is_not_a_generic_transfer_rejection(self):
        with patch.object(planner.CubeAvoidancePlanner, "plan", return_value=None):
            with self.assertRaises(CubeAvoidanceUnavailable):
                self.plan()


class OffsetExecutionTests(unittest.TestCase):
    def setUp(self):
        avoidance = patch.object(trial.agent_hw, "CubeAvoidancePlanner", ClearAvoidance)
        avoidance.start()
        self.addCleanup(avoidance.stop)
        self.player = object.__new__(trial.RingThumbTrialPlayer)
        p = self.player
        p.leap_hw = Hand()
        p.real_to_sim_indices = p.leap_hw.real_to_sim_indices
        p.init_pose = np.zeros(16)
        p.smooth_move_time = 1.5
        p._middle_thumb_command_pub = SimpleNamespace(get_num_connections=lambda: 1)
        p._check_reset_interrupt = Mock()
        p._log_action = Mock()
        p.publish_target = Mock()
        p._middle_thumb_move = Mock()
        p.grasp_commander = SimpleNamespace(leap_kin=SimpleNamespace(model=object()))
        p.trial_target_xy = np.array([-.040, .030])
        self.cube = np.array([-.040, .040, .089, 0., 0., 0., 1.])
        p.read_supported_pose = Mock(return_value=(self.cube, 0.))
        p.read_cube = Mock(return_value=(self.cube, 0.))
        raw = np.full(16, 2048.) * RAD_PER_TICK
        ticks = np.trunc(middle_thumb_raw_target(p.init_pose, p.leap_hw, raw, ()) / RAD_PER_TICK)
        ticks[:4] = REQUESTED_INDEX_TICKS
        self.preparation_raw = ticks * RAD_PER_TICK
        self.preparation_sim = (self.preparation_raw - 3.14159)[p.real_to_sim_indices]
        p._middle_thumb_joint_feedback = Mock(return_value=(self.preparation_raw, self.preparation_sim))
        self.return_q = self.preparation_sim.copy()
        self.return_q[4] -= .2
        self.plan = {"q": [self.preparation_sim.copy() for _ in range(7)],
                     "approach_path": [self.preparation_sim.copy()],
                     "goal_xy": (-.040, .030), "goal_y_limit_mm": 30,
                     "yaw_start_deg": 0., "yaw_target_deg": 0., "max_ik_error_mm": .1,
                     "return_q": self.return_q, "return_tip": np.array([-.1, -.03, .1])}
        p.plan_transfer = Mock(return_value=(self.plan, self.cube, 0.))
        self.patch_get_param = patch.object(trial.rospy, "get_param", return_value="limits.json")
        self.patch_load_limits = patch.object(trial, "load_limits",
                                             return_value={i: (-180., 180.) for i in range(16)})
        self.patch_checker = patch.object(trial, "FingerClearance", return_value=ClearModel())
        for item in (self.patch_get_param, self.patch_load_limits, self.patch_checker):
            item.start()
            self.addCleanup(item.stop)

    def test_preparation_and_plan_use_requested_index_positions(self):
        self.player.transfer_cube()
        prep_sim = self.player._middle_thumb_move.call_args_list[0].args[0]
        command = middle_thumb_raw_target(prep_sim, self.player.leap_hw, self.preparation_raw, ())
        np.testing.assert_array_equal(np.trunc(command[:4] / RAD_PER_TICK), REQUESTED_INDEX_TICKS)
        plan_args = self.player.plan_transfer.call_args_list[0].args
        np.testing.assert_array_equal(np.rint(plan_args[3][:4] / RAD_PER_TICK), REQUESTED_INDEX_TICKS)
        np.testing.assert_array_equal(plan_args[-1], self.preparation_sim)
        for call in self.player._middle_thumb_move.call_args_list[1:]:
            np.testing.assert_array_equal(np.rint(call.args[1][:4] / RAD_PER_TICK), REQUESTED_INDEX_TICKS)

    def test_requested_index_positions_still_respect_motor_limits(self):
        limits = {i: (-180., 180.) for i in range(16)}
        limits[1] = (-180., 20.)
        with patch.object(trial, "load_limits", return_value=limits):
            with self.assertRaisesRegex(CenteredPlanUnreachable, "1 号电机准备目标超出"):
                self.player.transfer_cube()
        self.player.plan_transfer.assert_not_called()
        self.player._middle_thumb_move.assert_not_called()

    def test_last_move_uses_offset_and_checks_measured_return_start(self):
        self.player.transfer_cube()
        last = self.player._middle_thumb_move.call_args_list[-1]
        np.testing.assert_array_equal(last.args[0], self.return_q)
        self.assertFalse(last.kwargs.get("returning", False))
        np.testing.assert_array_equal(last.kwargs["held_motors"], planner.HELD_MOTORS)
        np.testing.assert_array_equal(self.player.plan_transfer.call_args.args[-1], self.preparation_sim)
        with patch.object(trial, "return_path_clear", return_value=False):
            with self.assertRaises(ResetTrackingError):
                last.kwargs["validate_start"](self.preparation_sim, 30)

    def test_stationary_plan_still_sends_no_motor_commands(self):
        self.plan["q"] = ()
        self.player.transfer_cube()
        self.player._middle_thumb_move.assert_not_called()

    def test_replan_keeps_reset_hand_as_reference(self):
        measured_ticks = np.rint(self.preparation_raw / RAD_PER_TICK)
        measured_ticks[13] += 1
        measured_raw = measured_ticks * RAD_PER_TICK
        measured_sim = (measured_raw - 3.14159)[self.player.real_to_sim_indices]
        self.player._middle_thumb_joint_feedback.side_effect = [
            (self.preparation_raw, self.preparation_sim), (measured_raw, measured_sim)]
        self.player.transfer_cube()
        self.assertEqual(self.player.plan_transfer.call_count, 2)
        for call in self.player.plan_transfer.call_args_list:
            np.testing.assert_array_equal(call.args[-1], self.preparation_sim)
        np.testing.assert_array_equal(self.player.plan_transfer.call_args_list[1].args[2], measured_sim)

    def test_cached_full_flow_path_is_reused_after_preparation(self):
        self.player._full_flow_cached_ring = {'plan': self.plan}
        self.player._centered_return_raw = self.preparation_raw.copy()
        self.player.full_flow_cube_margin = -.005
        self.player.full_flow_ring_avoidance_ticks = flow.FullFlowPlayer.full_flow_ring_avoidance_ticks
        self.player._full_flow_validate_cached_start = Mock()
        self.player._full_flow_validate_ring_after = Mock()
        self.player.plan_transfer.side_effect = AssertionError('unexpected second planning call')
        with patch.object(trial, 'FingerClearance', side_effect=AssertionError('unexpected 5 mm check')), \
             patch.object(trial, 'return_path_clear', side_effect=AssertionError('unexpected return check')):
            self.player.transfer_cube()
        self.player.plan_transfer.assert_not_called()
        self.player._full_flow_validate_cached_start.assert_called_once()
        self.player._full_flow_validate_ring_after.assert_called_once()
        self.assertGreater(self.player._middle_thumb_move.call_count, 1)
        self.assertIsNone(self.player._middle_thumb_move.call_args.kwargs['validate_start'])
        self.assertIsNone(self.player._centered_return_raw)
        np.testing.assert_array_equal(self.player._middle_thumb_move.call_args.kwargs['held_motors'],
                                      planner.HELD_MOTORS)
        preparation = self.player._middle_thumb_move.call_args_list[0].args[0]
        raw = middle_thumb_raw_target(preparation, self.player.leap_hw, self.preparation_raw, ())
        np.testing.assert_array_equal(np.trunc(raw[:8] / RAD_PER_TICK),
                                      flow.FullFlowPlayer.full_flow_ring_avoidance_ticks)

    def test_full_flow_checks_precontact_before_ring_finger_closes(self):
        self.player._full_flow_cached_ring = {'plan': self.plan}
        self.player.full_flow_cube_margin = -.005
        self.player.full_flow_ring_avoidance_ticks = flow.FullFlowPlayer.full_flow_ring_avoidance_ticks
        self.player._full_flow_validate_cached_start = Mock()
        self.player._full_flow_validate_ring_after = Mock()
        self.player._full_flow_check_precontact = Mock(side_effect=continuous.ResetStartChanged())
        with self.assertRaises(continuous.ResetStartChanged):
            self.player.transfer_cube()
        self.player._full_flow_check_precontact.assert_called_once_with(self.player._full_flow_cached_ring)
        messages = [call.args[0] for call in self.player._log_action.call_args_list]
        self.assertTrue(any('步骤 2/6' in message for message in messages))
        self.assertFalse(any('步骤 3/6' in message for message in messages))

    def test_rejected_plan_sends_no_motor_commands(self):
        self.player.plan_transfer.side_effect = CenteredPlanUnreachable("no safe return")
        with self.assertRaises(CenteredPlanUnreachable):
            self.player.transfer_cube()
        self.player._middle_thumb_move.assert_not_called()

    def test_blocked_preparation_sends_no_motor_commands(self):
        with patch.object(ClearAvoidance, "plan", return_value=None):
            with self.assertRaises(CubeAvoidanceUnavailable):
                self.player.transfer_cube()
        self.player._middle_thumb_move.assert_not_called()

    def test_valid_pose_with_no_plan_has_a_distinct_rejection(self):
        with patch.object(trial, "ring_thumb_plan", return_value=None):
            with self.assertRaises(trial.RingThumbPlanUnavailable):
                trial.RingThumbTrialPlayer.plan_transfer(
                    self.player, self.cube, 0., self.preparation_sim, self.preparation_raw,
                    {i: (-180., 180.) for i in range(16)}, self.preparation_sim)

    def test_camera_failure_is_not_reported_as_no_plan(self):
        self.player.read_supported_pose.side_effect = CenteredPlanUnreachable("camera unavailable")
        with patch.object(trial, "ring_thumb_plan", return_value=None):
            with self.assertRaises(CenteredPlanUnreachable) as caught:
                trial.RingThumbTrialPlayer.plan_transfer(
                    self.player, self.cube, 0., self.preparation_sim, self.preparation_raw,
                    {i: (-180., 180.) for i in range(16)}, self.preparation_sim)
        self.assertNotIsInstance(caught.exception, trial.RingThumbPlanUnavailable)

    def test_outside_old_xy_rectangles_is_accepted_but_invalid_height_or_tilt_stops(self):
        outside = np.array([-.080, 0., .089, 0., 0., 0., 1.])
        self.player.read_cube.return_value = (outside, 0.)
        cube, yaw = trial.RingThumbTrialPlayer.read_supported_pose(self.player)
        np.testing.assert_array_equal(cube, outside)
        self.assertEqual(yaw, 0.)

        for cube in (np.array([-.080, 0., .040, 0., 0., 0., 1.]),
                     np.array([-.080, 0., .089, math.sin(math.radians(15.) / 2.),
                               0., 0., math.cos(math.radians(15.) / 2.)])):
            self.player.read_cube.return_value = (cube, 0.)
            with self.assertRaises(CenteredPlanUnreachable) as caught:
                trial.RingThumbTrialPlayer.read_supported_pose(self.player)
            self.assertNotIsInstance(caught.exception, trial.RingThumbPlanUnavailable)

    def test_continuous_player_executes_the_standalone_transfer(self):
        player = object.__new__(continuous.ContinuousTrialPlayer)
        cube = self.cube.copy()
        cube[:2] = (-.058, .020)
        player.leap_hw = self.player.leap_hw
        player.real_to_sim_indices = self.player.real_to_sim_indices
        player.init_pose = self.player.init_pose
        player.trial_target_xy = self.player.trial_target_xy
        player.trial_target, player.tolerance_faces = continuous.load_tolerance(continuous.FLIP_REGION)
        player.reset_faces = continuous.load_reset_region(continuous.RESET_REGION, continuous.FLIP_REGION)
        player.smooth_move_time = .8
        player.reset_feedback = SimpleNamespace(settle_timeout=0., max_tracking_error_deg=1000000.,
                                                max_tracking_duration=1.)
        player._middle_thumb_command_pub = SimpleNamespace(get_num_connections=lambda: 1)
        player._middle_thumb_joint_feedback = Mock(return_value=(self.preparation_raw, self.preparation_sim))
        player.grasp_commander = self.player.grasp_commander
        player.read_supported_pose = Mock(return_value=(cube, 0.))
        player.read_cube = Mock(return_value=(cube, 0.))
        player.publish_target = Mock()
        player._check_reset_interrupt = Mock()
        player._log_action = Mock()
        player._record = Mock()
        player._reset_bypass_cube = cube
        player._reset_bypass_reason = "ring_first"
        player._confirm_reset_start = False
        with patch.object(trial, "ring_thumb_plan", return_value=self.plan), \
                patch.object(continuous.TrialPlayer, "_middle_thumb_move") as move:
            player._ring_thumb_reset()
        self.assertGreater(move.call_count, 1)
        prep = move.call_args_list[0].args[0]
        command = middle_thumb_raw_target(prep, player.leap_hw, self.preparation_raw, ())
        np.testing.assert_array_equal(np.trunc(command[:4] / RAD_PER_TICK), REQUESTED_INDEX_TICKS)
        self.assertTrue(any(call.args[:2] == ("ring_before_first_command", continuous.measure_pose(cube))
                            for call in player._record.call_args_list))
        self.assertFalse(player._confirm_ring_start)


if __name__ == "__main__":
    unittest.main()
