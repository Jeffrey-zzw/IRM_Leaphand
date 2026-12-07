"""Verify fixed-offset priority and guarded execution without driving a hand."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim/hardware"))
from four_finger_reset_planner import (FIXED_OFFSET_PAIRS_MM, FIXED_OFFSETS_MM, FOLLOW_CLEARANCE, SEGMENTS,
                                       FollowPlan, FourFingerResetPlanner, offset_grid)
from four_finger_reset_trial import FourFingerTrialPlayer
from middle_thumb_trial import CenteredPlanUnreachable, RAD_PER_TICK
from reset_feedback_guard import ResetTrackingError


CUBE = np.array([-.055, .020, .089, 0., 0., 0., 1.])
GOAL = np.array([-.0454, .0316])


class OffsetPreferenceTests(unittest.TestCase):
    def plan_with(self, try_offsets):
        planner = object.__new__(FourFingerResetPlanner)
        planner.commander = Mock()
        planner.hand = Mock()
        planner.start_raw = np.zeros(16)
        planner.command_ticks = Mock(return_value=np.full(16, 2048))
        planner.decode_ticks = Mock(return_value=np.zeros(16))
        planner.clearance = SimpleNamespace(clear=Mock(return_value=True))
        planner.cube_avoidance = Mock(return_value=SimpleNamespace(clear=Mock(return_value=True)))
        planner._try_offsets = Mock(side_effect=try_offsets)
        plans = [{"q": np.zeros((7, 16)), "thumb_side_world": side} for side in ("-X", "-Y")]
        with patch("four_finger_reset_planner.centered_plan", return_value=plans):
            return planner.plan(CUBE, GOAL, np.zeros(16), np.zeros(16), .089, .0175)

    def test_other_face_with_fixed_offsets_precedes_any_search(self):
        selected = object()
        calls = []

        def try_offsets(face, orders, _height, source, _interrupt):
            calls.append((face.side, source))
            self.assertEqual(orders, tuple((offset,) for offset in FIXED_OFFSETS_MM))
            return selected if face.side == "-Y" else None

        self.assertIs(self.plan_with(try_offsets), selected)
        self.assertEqual(calls, [("-X", "fixed"), ("-Y", "fixed")])

    def test_all_fixed_pairs_are_tried_before_the_grid(self):
        selected, calls = object(), []

        def try_offsets(face, orders, _height, source, _interrupt):
            calls.append((face.side, orders, source))
            if orders == tuple((offset,) for offset in FIXED_OFFSET_PAIRS_MM[-1]) and face.side == "-Y":
                return selected
            return None

        self.assertIs(self.plan_with(try_offsets), selected)
        self.assertEqual(calls, [(side, tuple((offset,) for offset in pair), "fixed")
                                 for pair in FIXED_OFFSET_PAIRS_MM for side in ("-X", "-Y")])

    def test_fixed_pairs_respect_requested_bounds(self):
        self.assertGreater(len(FIXED_OFFSET_PAIRS_MM), 0)
        self.assertLessEqual(len(FIXED_OFFSET_PAIRS_MM), 5)
        for pair in FIXED_OFFSET_PAIRS_MM:
            for (x, y, z), sign in zip(pair, (-1, 1)):
                self.assertTrue(-30 <= x <= 30 and 30 <= sign * y <= 60 and 0 <= z <= 40)

    def test_exhausted_search_checks_both_faces_and_full_requested_grid(self):
        calls = []

        def try_offsets(face, orders, _height, source, _interrupt):
            calls.append((face.side, source, len(orders[0])))
            if source == "search":
                for offsets, sign in zip(orders, (-1, 1)):
                    self.assertTrue(all(-30 <= x <= 30 and 30 <= sign * y <= 60 and 0 <= z <= 40
                                        for x, y, z in offsets))
            return None

        with self.assertRaisesRegex(CenteredPlanUnreachable, "1 mm"):
            self.plan_with(try_offsets)
        self.assertEqual([(side, source) for side, source, _ in calls],
                         [(side, "fixed") for _ in FIXED_OFFSET_PAIRS_MM for side in ("-X", "-Y")] +
                         [(side, "search") for _ in (10, 5, 1) for side in ("-X", "-Y")])
        self.assertGreater(calls[-1][2], calls[-3][2])
        self.assertEqual(len(offset_grid("finger0", 1)), 61 * 31 * 41)
        self.assertIn((29, -59, 39), offset_grid("finger0", 1))
        self.assertIn((-29, 59, 1), offset_grid("finger2", 1))

    def test_only_four_finger_checker_uses_half_mm_clearance(self):
        commander = SimpleNamespace(leap_kin=SimpleNamespace(model=object()))
        with patch("four_finger_reset_planner.FollowingFingerClearance") as checker, \
                patch("four_finger_reset_planner.FingertipIK"):
            planner = FourFingerResetPlanner(commander, object())
        checker.assert_called_once_with(commander.leap_kin.model, margin=.0005, cube_margin=0.)
        self.assertIs(planner.clearance, checker.return_value)
        self.assertEqual(FOLLOW_CLEARANCE, .0005)

    def test_one_mm_grid_can_find_a_pair_missing_from_coarser_grids(self):
        selected = object()
        pair = ((29, -59, 39), (-29, 59, 1))

        def try_offsets(_face, orders, _height, source, _interrupt):
            return selected if source == "search" and all(offset in grid for offset, grid in zip(pair, orders)) else None

        self.assertIs(self.plan_with(try_offsets), selected)


class FourFingerExecutionTests(unittest.TestCase):
    def player(self, away_from_home=False):
        player = object.__new__(FourFingerTrialPlayer)
        home_ticks = np.full(16, 2048)
        start_ticks = home_ticks - int(away_from_home)
        points = np.zeros((len(SEGMENTS) + 1, 16))
        points[1:-1] = np.arange(1, len(SEGMENTS))[:, None] * .01
        plan = FollowPlan(points, CUBE, GOAL, "-X", FIXED_OFFSETS_MM, "fixed", .0002)
        player.reset_cube_z = .089
        player.thumb_precontact_gap_mm = 17.5
        player.smooth_move_time = .8
        player.init_pose = np.zeros(16)
        player.disabled_fingers = []
        player._middle_thumb_command_pub = SimpleNamespace(get_num_connections=lambda: 1)
        player.reset_feedback = Mock()
        player._read_cube = Mock(return_value=CUBE)
        player._middle_thumb_joint_feedback = Mock(side_effect=[
            (start_ticks * RAD_PER_TICK, points[0]),
            (start_ticks * RAD_PER_TICK, points[0]),
            (home_ticks * RAD_PER_TICK, points[0]),
        ])
        player.leap_hw = SimpleNamespace(leap_dof_lower=np.full(16, -1.),
                                          leap_dof_upper=np.full(16, 1.))
        player.follow_planner = Mock()
        player.follow_planner.command_ticks.return_value = home_ticks
        player.follow_planner.decode_ticks.return_value = points[0]
        player.follow_planner.check_preparation.return_value = True
        player.follow_planner.check_segment.return_value = 0.
        player.follow_planner.cube_avoidance.return_value.segment_clear.return_value = True
        player._confirmed_plan = Mock(return_value=plan)
        player._report_centered_end = Mock()
        player._centered_goal_xy = Mock(return_value=GOAL)
        player._log_action = Mock()
        player._check_reset_interrupt = Mock()
        return player, plan

    def run_player(self, player):
        with patch("four_finger_reset_trial.rospy.get_param", return_value="unused"), \
                patch("four_finger_reset_trial.load_limits", return_value={}):
            player._run_follow_reset()

    def test_plan_rejection_sends_no_commands_even_when_hand_is_away_from_home(self):
        player, _ = self.player(away_from_home=True)
        player._confirmed_plan.side_effect = CenteredPlanUnreachable("no four-finger plan")
        player._middle_thumb_move = Mock()
        with self.assertRaises(CenteredPlanUnreachable):
            self.run_player(player)
        player._middle_thumb_move.assert_not_called()

    def test_uses_all_motors_for_each_stage_and_returns_to_home(self):
        player, plan = self.player()
        moves = []

        def move(goal, raw, *, total_time, validate_start, held_sim, held_motors):
            self.assertEqual((held_sim, held_motors), ((), ()))
            validate_start(plan.points[0], 5)
            moves.append((goal.copy(), total_time))

        player._middle_thumb_move = move
        self.run_player(player)
        np.testing.assert_equal([q for q, _ in moves], plan.points[1:])
        self.assertEqual([elapsed for _, elapsed in moves], [.8, .8, .2, .2, .2, .2, .8, .8])
        self.assertEqual(player.follow_result["offset_source"], "fixed")
        player._report_centered_end.assert_called_once()

    def test_changed_joint_feedback_rejects_before_first_segment_command(self):
        player, plan = self.player()
        player.follow_planner.cube_avoidance.return_value.segment_clear.return_value = False
        sent = []

        def move(goal, raw, *, validate_start, **_options):
            validate_start(plan.points[0], 5)
            sent.append(goal)

        player._middle_thumb_move = Mock(side_effect=move)
        with self.assertRaisesRegex(ResetTrackingError, "方块间隙"):
            self.run_player(player)
        self.assertFalse(sent)
        player._middle_thumb_move.assert_called_once()
        player._report_centered_end.assert_not_called()

    def test_guarded_move_checks_actual_start_before_publishing(self):
        player, plan = self.player()
        raw = np.full(16, 2048) * RAD_PER_TICK
        player.leap_hw.leap_position = Mock(return_value=SimpleNamespace(position=raw))
        player.real_to_sim_indices = list(range(16))
        player.control_hz = 20
        player._middle_thumb_command_pub.publish = Mock()
        validate = Mock(side_effect=ResetTrackingError("unsafe start"))
        with self.assertRaisesRegex(ResetTrackingError, "unsafe start"):
            player._middle_thumb_move(plan.points[1], raw, held_sim=(), held_motors=(), validate_start=validate)
        np.testing.assert_allclose(validate.call_args.args[0], raw - 3.14159)
        self.assertEqual(validate.call_args.args[1], 16)
        player._middle_thumb_command_pub.publish.assert_not_called()
        player.reset_feedback.begin_motion.assert_not_called()


if __name__ == "__main__":
    unittest.main()
