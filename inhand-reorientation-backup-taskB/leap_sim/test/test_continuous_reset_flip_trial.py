"""Exercise the continuous trial without connecting to a motor or ROS master."""
import csv
from contextlib import ExitStack
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim/hardware"))
import continuous_reset_flip_trial as trial
from middle_thumb_trial import CenteredPlanUnreachable
from reset_feedback_guard import ResetActionPreempted, ResetTrackingError
from worldx_reset_trial import inside_tolerance


def cube_from_pose(pose, z_mm=89.):
    angle = math.radians(pose[2]) / 2.
    return (pose[0] / 1000., pose[1] / 1000., z_mm / 1000.,
            0., 0., math.sin(angle), math.cos(angle))


class StatisticalRegionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reset_faces = trial.load_reset_region(trial.RESET_REGION, trial.FLIP_REGION)
        cls.target, cls.flip_faces = trial.load_tolerance(trial.FLIP_REGION)
        cls.no_contact = trial.load_no_contact_region(trial.NO_CONTACT_REGION)

    def test_green_region_uses_only_xy_and_folded_yaw(self):
        for yaw in (-2.5, 0., 2.49, 90., -90.):
            self.assertTrue(trial.inside_no_contact_region((-30., 0., yaw), self.no_contact))
        for yaw in (-45., -20., 0., 20., 44.9):
            self.assertTrue(trial.inside_no_contact_region((-24., 15., yaw), self.no_contact))
        self.assertFalse(trial.inside_no_contact_region((-40., 0., 0.), self.no_contact))
        self.assertFalse(trial.inside_no_contact_region((-30., 50., 0.), self.no_contact))
        self.assertFalse(trial.inside_no_contact_region((-22.1, 0., 0.), self.no_contact))
        self.assertFalse(trial.inside_no_contact_region((float("nan"), 0., 0.), self.no_contact))

    def test_green_region_treats_polygon_holes_and_boundaries_as_outside(self):
        square = ((0., 0.), (10., 0.), (10., 10.), (0., 10.), (0., 0.))
        hole = ((4., 4.), (6., 4.), (6., 6.), (4., 6.), (4., 4.))
        slices = {0: ((square, hole),)}
        self.assertTrue(trial.inside_no_contact_region((2., 2., 0.), slices))
        for pose in ((0., 2., 0.), (4., 5., 0.), (5., 5., 0.), (11., 2., 0.)):
            self.assertFalse(trial.inside_no_contact_region(pose, slices))

    def test_green_region_file_rejects_wrong_finger_set(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text('{"frame":"world","fingers":["thumb","middle"]}')
            with self.assertRaisesRegex(RuntimeError, "不接触区域"):
                trial.load_no_contact_region(path)

    def test_reset_and_flip_gates_match_recorded_rejudgments(self):
        path = trial.STATS_DIR / "worldx_reset_rejudged_20261129_retest_1453.csv"
        reset_count = flip_count = 0
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["start_inside_7mm_fit"]:
                    pose = tuple(float(row["start_" + col]) for col in ("x_mm", "y_mm", "theta_deg"))
                    self.assertEqual(trial.inside_reset_region(pose, self.reset_faces),
                                     row["start_inside_7mm_fit"] == "True")
                    reset_count += 1
                if row["result_rejudged"] in ("passed", "outside_tolerance"):
                    pose = tuple(float(row["end_" + col]) for col in ("x_mm", "y_mm", "theta_deg"))
                    self.assertEqual(inside_tolerance(pose, self.target, self.flip_faces),
                                     row["result_rejudged"] == "passed")
                    flip_count += 1
        self.assertEqual((reset_count, flip_count), (36, 46))

    def test_recent_successes_extend_original_reset_region(self):
        previous = trial.load_reset_region(
            trial.STATS_DIR / "worldx_reset_start_region_7mm_20261129_retest_1453.json", trial.FLIP_REGION)
        document = json.loads(trial.RESET_REGION.read_text(encoding="utf-8"))
        self.assertEqual(document["counts"]["passed"], {"total": 26, "included": 26})
        self.assertEqual(len(document["added_continuous_successes"]), 3)
        for sample in document["added_continuous_successes"]:
            with self.subTest(timestamp=sample["timestamp"]):
                with Path(sample["source_csv"]).open(encoding="utf-8", newline="") as stream:
                    records = list(csv.DictReader(stream))
                start = next(r for r in records if r["timestamp"] == sample["timestamp"])
                end = next(r for r in records if r["timestamp"] == sample["end_timestamp"])
                start_pose = tuple(float(start[key]) for key in ("x_mm", "y_mm", "theta_deg"))
                end_pose = tuple(float(end[key]) for key in ("x_mm", "y_mm", "theta_deg"))
                self.assertEqual((start["stage"], end["stage"], end["decision"]),
                                 ("reset_plan_start", "flip_check", "inside"))
                self.assertFalse(trial.inside_reset_region(start_pose, previous))
                self.assertTrue(trial.inside_reset_region(start_pose, self.reset_faces))
                self.assertTrue(inside_tolerance(end_pose, self.target, self.flip_faces))

    def test_cube_symmetry_and_invalid_observation(self):
        # An artificial region adjacent to +45 degrees must include -45 too.
        faces = ((0., 0., 1., -45.), (0., 0., -1., 44.))
        self.assertTrue(trial.inside_reset_region((0., 0., -45.), faces))
        self.assertFalse(trial.inside_reset_region((0., 0., 0.), faces))
        for value in (math.nan, math.inf, -math.inf):
            self.assertFalse(trial.inside_reset_region((value, 0., 0.), faces))

    def test_replan_threshold_wraps_angle_and_uses_fit_padding(self):
        self.assertFalse(trial.reset_pose_moved((0., 0., 44.5), (1., 1.91, -44.5)))
        self.assertTrue(trial.reset_pose_moved((0., 0., 0.), (1.01, 0., 0.)))
        self.assertTrue(trial.reset_pose_moved((0., 0., 0.), (0., 1.92, 0.)))
        self.assertTrue(trial.reset_pose_moved((0., 0., 0.), (0., 0., 2.01)))

    def test_edge_stillness_uses_position_and_full_orientation(self):
        start = cube_from_pose((-80., 0., 0.))
        self.assertTrue(trial.edge_pose_unchanged(start, cube_from_pose((-79.1, 3.9, 1.9), 90.9)))
        for changed in (cube_from_pose((-78.9, 0., 0.)), cube_from_pose((-80., 4.1, 0.)),
                        cube_from_pose((-80., 0., 2.1)), cube_from_pose((-80., 0., 0.), 91.1),
                        cube_from_pose((-80., 0., 90.))):
            self.assertFalse(trial.edge_pose_unchanged(start, changed))
        tilt = math.radians(11.) / 2.
        self.assertFalse(trial.edge_pose_unchanged(start, (*start[:3], math.sin(tilt), 0., 0., math.cos(tilt))))
        self.assertTrue(trial.edge_pose_unchanged(start, (*start[:3], *[-q for q in start[3:]])))

    def test_rejects_mismatched_statistics(self):
        with self.assertRaisesRegex(RuntimeError, "不匹配"):
            trial.load_reset_region(trial.RESET_REGION, Path("different_flip.json"))


class SequenceTests(unittest.TestCase):
    def player(self, observations):
        player = object.__new__(trial.ContinuousTrialPlayer)
        player.reset_faces = trial.load_reset_region(trial.RESET_REGION, trial.FLIP_REGION)
        player.no_contact_slices = trial.load_no_contact_region(trial.NO_CONTACT_REGION)
        player.trial_target, player.tolerance_faces = trial.load_tolerance(trial.FLIP_REGION)
        player._check_reset_interrupt = Mock()
        player._check_command_conflicts = Mock()
        player._log_action = Mock()
        player._record = Mock()
        events = []
        samples = iter(observations)

        def observe_cube(stage):
            events.append(stage)
            item = next(samples)
            if isinstance(item, Exception):
                raise item
            return cube_from_pose(item) if len(item) == 3 else item

        player._observe_cube = observe_cube
        player._edge_recovery = Mock(side_effect=lambda: events.append("edge"))
        player._ring_thumb_reset = Mock(side_effect=lambda: events.append("ring_thumb_reset"))
        player.reset_object_centered_test = Mock(side_effect=lambda **_: events.append("reset"))
        player._flip = Mock(side_effect=lambda: events.append("flip"))
        return player, events

    def test_edge_retry_reset_retry_and_exactly_one_flip(self):
        outside = (0., 0., 0.)
        reset_start = (-50., 30., 0.)
        flip_outside = (-59.5078642175, 49.54506012, 25.535308)
        player, events = self.player([outside, outside, reset_start, reset_start, flip_outside, reset_start, reset_start])

        def reject_ring():
            events.append("ring_thumb_reset")
            raise trial.RingThumbPlanUnavailable("no plan")

        player._ring_thumb_reset.side_effect = reject_ring
        player._run_sequence()
        self.assertEqual(events, ["reset_check", "ring_thumb_reset", "ring_rejected_after", "edge",
                                  "edge_recovery_after", "reset_check", "reset", "flip_check", "reset_check",
                                  "reset", "flip_check", "flip"])
        self.assertEqual(player._flip.call_count, 1)
        self.assertEqual(player.reset_object_centered_test.call_args.kwargs, {"recover_edge": False})

    def test_reset_replan_if_start_leaves_region(self):
        pose = (-50., 30., 0.)
        player, events = self.player([pose, pose, pose])
        player.reset_object_centered_test.side_effect = [trial.ResetStartChanged(), None]
        player._run_sequence()
        self.assertEqual(events, ["reset_check", "reset_check", "flip_check", "flip"])
        self.assertEqual(player.reset_object_centered_test.call_count, 2)

    def test_camera_or_plan_failure_never_triggers_another_motion(self):
        for failure in (ResetTrackingError("no camera"), CenteredPlanUnreachable("no plan")):
            with self.subTest(failure=failure):
                pose = (-50., 30., 0.)
                player, events = self.player([pose, failure])
                if isinstance(failure, CenteredPlanUnreachable):
                    player.reset_object_centered_test.side_effect = failure
                with self.assertRaises(type(failure)):
                    player._run_sequence()
                player._edge_recovery.assert_not_called()
                player._flip.assert_not_called()

    def test_changed_pose_is_caught_before_first_motor_command(self):
        player, _ = self.player([])
        player._confirm_reset_start = True
        player.trial_start_pose = (-50., 30., 0.)
        player._observe_cube = Mock(return_value=cube_from_pose((-50., 30., 3.)))
        with self.assertRaises(trial.ResetStartChanged):
            player._middle_thumb_move(None, None)
        self.assertEqual(player._record.call_args.args[2], "outside_or_moved")

    def test_stationary_recovery_attempts_middle_after_ring_has_no_plan(self):
        start = (-80., 0., 0.)
        after = (-79.5, 3., 1.)
        flip = (-50., 30., 0.)
        player, events = self.player([start, start, after, flip])

        def reject_ring():
            events.append("ring_thumb_reset")
            raise trial.RingThumbPlanUnavailable("no plan")

        def reset(**kwargs):
            self.assertEqual(kwargs, {"recover_edge": False})
            self.assertTrue(trial.edge_pose_unchanged(player._reset_bypass_cube, cube_from_pose(after)))
            self.assertFalse(trial.inside_reset_region(after, player.reset_faces))
            events.append("middle_thumb_reset")

        player._ring_thumb_reset.side_effect = reject_ring
        player.reset_object_centered_test.side_effect = reset
        player._run_sequence()
        self.assertEqual(events, ["reset_check", "ring_thumb_reset", "ring_rejected_after", "edge",
                                  "edge_recovery_after", "middle_thumb_reset", "flip_check", "flip"])
        self.assertIsNone(player._reset_bypass_cube)

    def test_green_region_skips_recovery_and_runs_ring_thumb(self):
        green, flip = (-30., 0., 0.), (-50., 30., 0.)
        player, events = self.player([green, flip])
        self.assertFalse(trial.inside_reset_region(green, player.reset_faces))
        self.assertTrue(trial.inside_no_contact_region(green, player.no_contact_slices))

        def reset():
            self.assertEqual(player._reset_bypass_reason, "ring_first")
            self.assertTrue(player._reset_pose_allowed(cube_from_pose(green)))
            events.append("ring_thumb_reset")

        player._ring_thumb_reset.side_effect = reset
        player._run_sequence()
        self.assertEqual(events, ["reset_check", "ring_thumb_reset", "flip_check", "flip"])
        player._edge_recovery.assert_not_called()
        player.reset_object_centered_test.assert_not_called()

    def test_ring_success_outside_green_also_skips_recovery(self):
        outside, flip = (-80., 0., 0.), (-50., 30., 0.)
        player, events = self.player([outside, flip])
        self.assertFalse(trial.inside_no_contact_region(outside, player.no_contact_slices))
        player._run_sequence()
        self.assertEqual(events, ["reset_check", "ring_thumb_reset", "flip_check", "flip"])
        player._edge_recovery.assert_not_called()
        player.reset_object_centered_test.assert_not_called()

    def test_ring_success_outside_flip_region_returns_to_start(self):
        outside = (-80., 0., 0.)
        reset_start = (-50., 30., 0.)
        flip_outside = (-59.5078642175, 49.54506012, 25.535308)
        player, events = self.player([outside, flip_outside, reset_start, reset_start])
        player._run_sequence()
        self.assertEqual(events, ["reset_check", "ring_thumb_reset", "flip_check", "reset_check", "reset",
                                  "flip_check", "flip"])

    def test_movement_after_ring_rejection_returns_to_start(self):
        green, moved = (-30., 0., 0.), (-50., 30., 0.)
        player, events = self.player([green, moved, moved, moved])

        def reject_ring():
            events.append("ring_thumb_reset")
            raise trial.RingThumbPlanUnavailable("no plan")

        player._ring_thumb_reset.side_effect = reject_ring
        player._run_sequence()
        self.assertEqual(events, ["reset_check", "ring_thumb_reset", "ring_rejected_after", "reset_check",
                                  "reset", "flip_check", "flip"])
        player._edge_recovery.assert_not_called()

    def test_green_region_ring_rejection_falls_back_to_middle(self):
        green, flip = (-30., 0., 0.), (-50., 30., 0.)
        player, events = self.player([green, green, flip])

        def reject_ring():
            events.append("ring_thumb_reset")
            raise trial.RingThumbPlanUnavailable("no plan")

        player._ring_thumb_reset.side_effect = reject_ring

        def reset(**kwargs):
            self.assertEqual(kwargs, {"recover_edge": False})
            self.assertEqual(player._reset_bypass_reason, "no_contact")
            self.assertTrue(player._reset_pose_allowed(cube_from_pose(green)))
            events.append("middle_thumb_reset")

        player.reset_object_centered_test.side_effect = reset
        player._run_sequence()
        self.assertEqual(events, ["reset_check", "ring_thumb_reset", "ring_rejected_after",
                                  "middle_thumb_reset", "flip_check", "flip"])
        player._edge_recovery.assert_not_called()
        player._ring_thumb_reset.assert_called_once()

    def test_green_bypass_is_revoked_if_observed_pose_leaves_green(self):
        player, _ = self.player([])
        player._reset_bypass_cube = cube_from_pose((-33.8, 0., 0.))
        player._reset_bypass_reason = "no_contact"
        self.assertTrue(player._reset_pose_allowed(player._reset_bypass_cube))
        self.assertFalse(player._reset_pose_allowed(cube_from_pose((-34., 0., 0.))))
        with patch.object(trial, "inside_reset_region", return_value=True):
            self.assertFalse(player._reset_pose_allowed(player._reset_bypass_cube))

    def test_inside_reset_region_takes_priority_over_green_region(self):
        pose = (-50., 30., 0.)
        player, events = self.player([pose, pose])
        with patch.object(trial, "inside_no_contact_region", return_value=True):
            player._run_sequence()
        self.assertEqual(events, ["reset_check", "reset", "flip_check", "flip"])
        player._edge_recovery.assert_not_called()
        player._ring_thumb_reset.assert_not_called()

    def test_recent_success_now_goes_directly_to_middle_thumb(self):
        pose = (-37.892589632653795, 36.1698325254137, 35.82522432136516)
        player, events = self.player([pose, (-41.14, 33.65, -8.39)])
        player._run_sequence()
        self.assertEqual(events, ["reset_check", "reset", "flip_check", "flip"])
        player._edge_recovery.assert_not_called()
        player._ring_thumb_reset.assert_not_called()

    def test_ring_thumb_no_plan_falls_back_to_middle_thumb(self):
        start, flip = (-80., 0., 0.), (-50., 30., 0.)
        player, events = self.player([start, start, start, flip])
        player._ring_thumb_reset.side_effect = trial.RingThumbPlanUnavailable("no plan")

        def reset(**kwargs):
            self.assertEqual(kwargs, {"recover_edge": False})
            self.assertTrue(player._confirm_reset_start)
            self.assertTrue(player._reset_pose_allowed(cube_from_pose(start)))
            events.append("middle_thumb_reset")

        player.reset_object_centered_test.side_effect = reset
        player._run_sequence()
        self.assertEqual(events, ["reset_check", "ring_rejected_after", "edge", "edge_recovery_after",
                                  "middle_thumb_reset", "flip_check", "flip"])
        player._ring_thumb_reset.assert_called_once()
        self.assertIsNone(player._reset_bypass_cube)

    def test_outside_old_ring_rectangles_does_not_trigger_edge(self):
        start, flip = (-80., 0., 0.), (-50., 30., 0.)
        player, events = self.player([start, flip])
        player.read_cube = Mock(return_value=(np.asarray(cube_from_pose(start)), 0.))

        def reset():
            trial.RingThumbTrialPlayer.read_supported_pose(player)
            events.append("ring_thumb_reset")

        player._ring_thumb_reset.side_effect = reset
        player._run_sequence()
        self.assertEqual(events, ["reset_check", "ring_thumb_reset", "flip_check", "flip"])
        player._edge_recovery.assert_not_called()

    def test_middle_no_plan_stops_before_flip_or_any_other_action(self):
        for start in ((-50., 30., 0.), (-30., 0., 0.), (-80., 0., 0.)):
            with self.subTest(start=start):
                player, events = self.player([start, start, start])
                player._ring_thumb_reset.side_effect = trial.RingThumbPlanUnavailable("no plan")
                player.reset_object_centered_test.side_effect = CenteredPlanUnreachable("middle no plan")
                with self.assertRaisesRegex(CenteredPlanUnreachable, "middle no plan"):
                    player._run_sequence()
                player.reset_object_centered_test.assert_called_once()
                player._flip.assert_not_called()
                self.assertIsNone(player._reset_bypass_cube)

    def test_camera_loss_after_ring_rejection_stops_before_recovery(self):
        player, events = self.player([(-80., 0., 0.), ResetTrackingError("no camera")])
        player._ring_thumb_reset.side_effect = trial.RingThumbPlanUnavailable("no plan")
        with self.assertRaises(ResetTrackingError):
            player._run_sequence()
        self.assertEqual(events, ["reset_check", "ring_rejected_after"])
        player._edge_recovery.assert_not_called()
        player.reset_object_centered_test.assert_not_called()

    def test_ring_thumb_camera_or_driver_failure_does_not_fall_back(self):
        for failure in (CenteredPlanUnreachable("camera unavailable"), ResetTrackingError("motor fault")):
            with self.subTest(failure=failure):
                start = (-80., 0., 0.)
                player, events = self.player([start, start])
                player._ring_thumb_reset.side_effect = failure
                with self.assertRaises(type(failure)):
                    player._run_sequence()
                player.reset_object_centered_test.assert_not_called()
                player._flip.assert_not_called()
                self.assertIsNone(player._reset_bypass_cube)

    def test_ring_thumb_checks_fresh_pose_before_first_motion(self):
        player, _ = self.player([])
        start = cube_from_pose((-30., 0., 0.))
        player._reset_bypass_cube = start
        player._reset_bypass_reason = "ring_first"
        player._ring_plan_cube = start
        player._confirm_ring_start = True
        player._confirm_reset_start = False
        player.read_supported_pose = Mock(return_value=(np.asarray(start), 0.))
        with patch.object(trial.TrialPlayer, "_middle_thumb_move", return_value="sent") as move:
            self.assertEqual(player._middle_thumb_move("target", "raw"), "sent")
            move.assert_called_once_with("target", "raw")
        player._confirm_ring_start = True
        moved = cube_from_pose((-35., 0., 0.))
        player.read_supported_pose = Mock(return_value=(np.asarray(moved), 0.))
        with patch.object(trial.TrialPlayer, "_middle_thumb_move") as move:
            with self.assertRaises(trial.ResetStartChanged):
                player._middle_thumb_move("target", "raw")
            move.assert_not_called()

    def test_stationary_recovery_exception_allows_only_its_fresh_pose(self):
        player, _ = self.player([])
        outside = cube_from_pose((-80., 0., 0.))
        player._reset_bypass_cube = outside
        player._reset_bypass_reason = "edge_still"
        self.assertTrue(player._reset_pose_allowed(outside))
        self.assertFalse(player._reset_pose_allowed(cube_from_pose((-75., 0., 0.))))
        player._reset_bypass_cube = None
        self.assertFalse(player._reset_pose_allowed(outside))

    def test_stationary_recovery_bypass_reaches_first_move_but_rejects_later_drift(self):
        player, _ = self.player([])
        outside = cube_from_pose((-80., 0., 0.))
        player._reset_bypass_cube = outside
        player._reset_bypass_reason = "edge_still"
        player.trial_start_pose = (-80., 0., 0.)
        with patch.object(trial.TrialPlayer, "_middle_thumb_trial_start", return_value=(outside, 1, 2)):
            self.assertEqual(player._middle_thumb_trial_start(), (outside, 1, 2))
        player._confirm_reset_start = True
        player._observe_cube = Mock(return_value=outside)
        with patch.object(trial.TrialPlayer, "_middle_thumb_move", return_value="sent") as move:
            self.assertEqual(player._middle_thumb_move("target", "raw"), "sent")
            move.assert_called_once_with("target", "raw")
        player._confirm_reset_start = True
        player._observe_cube = Mock(return_value=cube_from_pose((-75., 0., 0.)))
        with patch.object(trial.TrialPlayer, "_middle_thumb_move") as move:
            with self.assertRaises(trial.ResetStartChanged):
                player._middle_thumb_move("target", "raw")
            move.assert_not_called()

    def test_camera_loss_after_recovery_does_not_start_reset(self):
        start = (-80., 0., 0.)
        player, events = self.player([start, start, ResetTrackingError("no camera")])
        player._ring_thumb_reset.side_effect = trial.RingThumbPlanUnavailable("no plan")
        with self.assertRaises(ResetTrackingError):
            player._run_sequence()
        self.assertEqual(events, ["reset_check", "ring_rejected_after", "edge", "edge_recovery_after"])
        player.reset_object_centered_test.assert_not_called()
        player._flip.assert_not_called()

    def test_obviously_invalid_cube_height_stops_before_motion(self):
        player, _ = self.player([])
        invalid = cube_from_pose((-39., 30., 0.), z_mm=-100.)
        with patch.object(trial, "fresh_world_cube", return_value=invalid):
            with self.assertRaisesRegex(ResetTrackingError, "Z=-100.0 mm"):
                trial.ContinuousTrialPlayer._observe_cube(player, "reset_check")
        self.assertEqual(player._record.call_args.kwargs["decision"], "invalid_height")
        player._edge_recovery.assert_not_called()
        player.reset_object_centered_test.assert_not_called()

    def test_invalid_height_rechecked_at_reset_plan_start(self):
        player, _ = self.player([])
        player.trial_start_pose = (-50., 30., 0.)
        invalid = cube_from_pose(player.trial_start_pose, z_mm=-100.)
        with patch.object(trial.TrialPlayer, "_middle_thumb_trial_start", return_value=(invalid, 1, 2)):
            with self.assertRaisesRegex(ResetTrackingError, "Z=-100.0 mm"):
                player._middle_thumb_trial_start()

    def test_cancel_during_any_phase_requests_torque_release(self):
        player, _ = self.player([])
        player._run_sequence = Mock(side_effect=ResetActionPreempted())
        player._create_tracking_recorder = Mock(return_value=None)
        player._request_guard_release = Mock(return_value=(True, "released"))
        player._action_server = SimpleNamespace(set_preempted=Mock())
        with patch.object(trial.agent_hw.rospy, "loginfo"):
            player.execute_cb(SimpleNamespace(policy_name=trial.POLICY))
        player._request_guard_release.assert_called_once()
        player._action_server.set_preempted.assert_called_once_with(text="released")


class FlipTimingTests(unittest.TestCase):
    def test_ring_thumb_reuses_standalone_parameters_and_restores_them(self):
        player = object.__new__(trial.ContinuousTrialPlayer)
        player.smooth_move_time = .8
        player.reset_feedback = SimpleNamespace(settle_timeout=0., max_tracking_error_deg=1000000.,
                                                max_tracking_duration=1.)

        def transfer(instance):
            self.assertIs(instance, player)
            self.assertTrue(instance._confirm_ring_start)
            self.assertEqual((instance.smooth_move_time, instance.reset_feedback.settle_timeout,
                              instance.reset_feedback.max_tracking_error_deg), (1.5, 3., 30.))

        with patch.object(trial.RingThumbTrialPlayer, "transfer_cube", side_effect=transfer):
            player._ring_thumb_reset()
        self.assertEqual((player.smooth_move_time, player.reset_feedback.settle_timeout,
                          player.reset_feedback.max_tracking_error_deg), (.8, 0., 1000000.))
        self.assertFalse(player._confirm_ring_start)

    def test_ring_thumb_restores_parameters_before_fallback_on_rejection(self):
        player = object.__new__(trial.ContinuousTrialPlayer)
        player.smooth_move_time = .8
        player.reset_feedback = SimpleNamespace(settle_timeout=0., max_tracking_error_deg=1000000.,
                                                max_tracking_duration=1.)
        with patch.object(trial.RingThumbTrialPlayer, "transfer_cube",
                          side_effect=trial.RingThumbPlanUnavailable("no plan")):
            with self.assertRaises(trial.RingThumbPlanUnavailable):
                player._ring_thumb_reset()
        self.assertEqual((player.smooth_move_time, player.reset_feedback.settle_timeout,
                          player.reset_feedback.max_tracking_error_deg), (.8, 0., 1000000.))
        self.assertFalse(player._confirm_ring_start)

    def test_edge_uses_its_own_recent_timing_and_feedback_settings(self):
        player = object.__new__(trial.ContinuousTrialPlayer)
        player.smooth_move_time = .8
        player.reset_feedback = SimpleNamespace(settle_timeout=0., max_tracking_error_deg=1000000.,
                                                max_tracking_duration=1.)
        player.set_run_model_based_policy = Mock()

        def recover():
            self.assertEqual((player.smooth_move_time, player.reset_feedback.settle_timeout,
                              player.reset_feedback.max_tracking_error_deg), (1.5, 3., 30.))

        player.reset_object_aggressive = Mock(side_effect=recover)
        player._edge_recovery()
        self.assertEqual((player.smooth_move_time, player.reset_feedback.settle_timeout,
                          player.reset_feedback.max_tracking_error_deg), (.8, 0., 1000000.))

    def test_flip_uses_replay_timing_and_restores_reset_feedback_settings(self):
        player = object.__new__(trial.ContinuousTrialPlayer)
        feedback = SimpleNamespace(tolerance_deg=8., stable_time=.2, settle_timeout=0.,
                                   max_tracking_error_deg=1000000., max_tracking_duration=1.,
                                   snapshot=Mock(return_value=(1, 0., [0.] * 16)),
                                   wait_for_grasp=Mock(), wait_until_reached=Mock())
        player.reset_feedback = feedback
        player._check_reset_interrupt = Mock()
        player._log_action = Mock()
        player._middle_thumb_command_pub = SimpleNamespace(get_num_connections=lambda: 1, publish=Mock())
        player.control_hz = 20
        player.flip_initial = [2108] * 16
        player.flip_reset_ticks = [2048] * 16
        player.flip_frames = [object()]
        player.flip_metadata = {"fingertip_offset_compensation": {"frame": "world"}}
        moves = []

        def interpolate(start, target, duration, rate, guard, send):
            self.assertEqual((guard.max_tracking_error_deg, guard.settle_timeout), (30., 10.))
            moves.append((start, target, duration, rate))
            send(target)
            return [0.] * 16, 1

        def playback(frames, config, tail, send, refresh, event, started, *, replay_speed):
            self.assertEqual((frames, tail, replay_speed), (player.flip_frames, 0., 1.))
            refresh()

        replay = SimpleNamespace(base=SimpleNamespace(SCALE=360. / 4096., RAD_SCALE=2 * math.pi / 4096.),
                                 measured_ticks=Mock(return_value=[2048] * 16),
                                 interpolate_to_ticks=interpolate, replay_frames=playback)
        player.replay = replay
        player._flip()
        self.assertAlmostEqual(moves[0][2], 60 * (360. / 4096.) / 60.)
        self.assertEqual(moves[1][2], 1.5)
        self.assertEqual((feedback.max_tracking_error_deg, feedback.settle_timeout), (1000000., 0.))
        feedback.wait_for_grasp.assert_called_once()
        feedback.wait_until_reached.assert_called_once()


class InteractiveRoundsTests(unittest.TestCase):
    def run_session(self, answers, statuses, reasons, wait_results=None):
        client = Mock()
        client.wait_for_server.return_value = True
        client.wait_for_result.side_effect = wait_results or [True] * len(statuses)
        client.get_state.side_effect = statuses
        client.get_goal_status_text.side_effect = reasons
        view = Mock()
        view.poll.return_value = None
        prompts = []
        answers = iter(answers)

        def read_input(_prompt):
            prompts.append(client.send_goal.call_count)
            return next(answers)

        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            for target, value in (("load_reset_region", Mock(return_value=())),
                                  ("load_no_contact_region", Mock(return_value={})),
                                  ("load_tolerance", Mock(return_value=((0., 0., 0.), ()))),
                                  ("check_trial_conflicts", Mock()),
                                  ("ContinuousTrialPlayer", Mock()),
                                  ("start_view", Mock(return_value=view))):
                stack.enter_context(patch.object(trial, target, value))
            stack.enter_context(patch.object(trial.rosnode, "get_node_names", return_value=[]))
            stack.enter_context(patch.object(trial.rospy, "myargv", return_value=["trial"]))
            stack.enter_context(patch.object(trial.rospy, "get_param", return_value=directory))
            stack.enter_context(patch.object(trial.rospy, "is_shutdown", return_value=False))
            stack.enter_context(patch.object(trial.rospy, "signal_shutdown"))
            stack.enter_context(patch.object(trial.signal, "signal"))
            stack.enter_context(patch.object(trial.agent_hw, "centered_plan"))
            stack.enter_context(patch.object(trial.actionlib, "SimpleActionClient", return_value=client))
            stack.enter_context(patch("builtins.input", side_effect=read_input))
            try:
                trial.main()
                error = None
            except RuntimeError as exc:
                error = str(exc)
        return client, prompts, error

    def test_each_completed_round_waits_for_another_enter(self):
        client, prompts, error = self.run_session(
            ["", "", "q"], [trial.GoalStatus.SUCCEEDED] * 2, ["", ""])
        self.assertIsNone(error)
        self.assertEqual(prompts, [0, 1, 2])
        self.assertEqual(client.send_goal.call_count, 2)

    def test_planning_rejection_allows_a_new_round_after_enter(self):
        client, prompts, error = self.run_session(
            ["", "", "q"], [trial.GoalStatus.ABORTED, trial.GoalStatus.SUCCEEDED],
            [trial.PLAN_REJECTION_STATUS_PREFIX + "没有可行路径", ""])
        self.assertIsNone(error)
        self.assertEqual(prompts, [0, 1, 2])
        self.assertEqual(client.send_goal.call_count, 2)

    def test_driver_failure_still_stops_without_starting_another_round(self):
        client, prompts, error = self.run_session(
            ["", ""], [trial.GoalStatus.ABORTED], ["驱动异常"])
        self.assertIn("驱动异常", error)
        self.assertEqual(prompts, [0])
        self.assertEqual(client.send_goal.call_count, 1)

    def test_interrupt_during_a_round_still_cancels_the_goal(self):
        client, prompts, error = self.run_session(
            [""], [], ["已释放"], wait_results=[KeyboardInterrupt(), True])
        self.assertIsNone(error)
        self.assertEqual(prompts, [0])
        client.cancel_goal.assert_called_once()


if __name__ == "__main__":
    unittest.main()
