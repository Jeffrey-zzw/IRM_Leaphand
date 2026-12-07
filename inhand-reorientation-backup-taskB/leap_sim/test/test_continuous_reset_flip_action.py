"""Action-server integration tests on an explicitly isolated ROS master."""
import os
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

import actionlib
from actionlib_msgs.msg import GoalStatus
import numpy as np
import rospy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim/hardware"))
import continuous_reset_flip_trial as trial
from leap_task_B.msg import RunPolicyAction, RunPolicyGoal
from middle_thumb_trial import CenteredPlanUnreachable


@unittest.skipUnless(os.environ.get("INHAND_SIMULATED_ACTION_TEST") == "1",
                     "only run with an explicitly isolated ROS master")
class SimulatedActionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rospy.init_node("continuous_reset_flip_offline_test", anonymous=True, disable_signals=True)

    @classmethod
    def tearDownClass(cls):
        rospy.signal_shutdown("simulated action test finished")

    def create_player(self, suffix):
        player = object.__new__(trial.ContinuousTrialPlayer)
        player.trial_action = "/continuous_reset_flip_offline_{}_{}".format(os.getpid(), suffix)
        player.trial_topic = player.trial_action + "/target"
        player.trial_target, player.tolerance_faces = trial.load_tolerance(trial.FLIP_REGION)
        player.reset_faces = trial.load_reset_region(trial.RESET_REGION, trial.FLIP_REGION)
        player.no_contact_slices = trial.load_no_contact_region(trial.NO_CONTACT_REGION)
        player.reset_cube_z = .089
        player._monitor_reset_edge = False
        player._create_tracking_recorder = Mock(return_value=None)
        player._log_action = Mock()
        player._record = Mock()
        player._check_command_conflicts = Mock()
        player._request_guard_release = Mock(return_value=(True, "simulated release"))
        player.start_action_server()
        client = actionlib.SimpleActionClient(player.trial_action, RunPolicyAction)
        self.assertTrue(client.wait_for_server(rospy.Duration(3.)))
        self.addCleanup(player._action_server.action_server.stop)
        return player, client

    def test_successive_goals_each_run_recovery_reset_and_flip(self):
        player, client = self.create_player("complete")
        values = iter(((0., 0., .089, 0., 0., 0., 1.),
                       (0., 0., .089, 0., 0., 0., 1.),
                       (-.05, .03, .089, 0., 0., 0., 1.),
                       (-.05, .03, .089, 0., 0., 0., 1.),
                       (-.05, .03, .089, 0., 0., 0., 1.)) * 2)
        events = []
        player._observe_cube = lambda stage: next(values)

        def reject_ring():
            events.append("ring_rejected")
            raise trial.RingThumbPlanUnavailable("no plan")

        player._ring_thumb_reset = reject_ring
        player._edge_recovery = lambda: events.append("edge")
        player.reset_object_centered_test = lambda **_: events.append("reset")
        player._flip = lambda: events.append("flip")
        for count in (1, 2):
            client.send_goal(RunPolicyGoal(policy_name=trial.POLICY))
            self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
            self.assertEqual(client.get_state(), GoalStatus.SUCCEEDED)
            self.assertEqual(events, ["ring_rejected", "edge", "reset", "flip"] * count)

    def test_cancel_during_recovery_is_acknowledged_and_releases(self):
        player, client = self.create_player("cancel")
        entered = threading.Event()
        player._observe_cube = lambda stage: (0., 0., .089, 0., 0., 0., 1.)
        player._ring_thumb_reset = Mock(side_effect=trial.RingThumbPlanUnavailable("no plan"))

        def recovery():
            entered.set()
            while True:
                player._check_reset_interrupt(True)
                time.sleep(.01)

        player._edge_recovery = recovery
        client.send_goal(RunPolicyGoal(policy_name=trial.POLICY))
        self.assertTrue(entered.wait(3.))
        client.cancel_goal()
        self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.PREEMPTED)
        self.assertEqual(client.get_goal_status_text(), "simulated release")
        player._request_guard_release.assert_called_once()

    def test_stationary_edge_recovery_can_start_reset_outside_region(self):
        player, client = self.create_player("stationary")
        outside = (-.08, 0., .089, 0., 0., 0., 1.)
        target = (-.05, .03, .089, 0., 0., 0., 1.)
        values = iter((outside, outside, outside, target))
        events = []
        player._observe_cube = lambda stage: next(values)
        player._edge_recovery = lambda: events.append("edge")

        def reject_ring():
            events.append("ring_rejected")
            raise trial.RingThumbPlanUnavailable("no plan")

        def reset(**_):
            self.assertEqual(player._reset_bypass_cube, outside)
            events.append("middle_thumb_reset")

        player._ring_thumb_reset = reject_ring
        player.reset_object_centered_test = reset
        player._flip = lambda: events.append("flip")
        client.send_goal(RunPolicyGoal(policy_name=trial.POLICY))
        self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.SUCCEEDED)
        self.assertEqual(events, ["ring_rejected", "edge", "middle_thumb_reset", "flip"])
        self.assertIsNone(player._reset_bypass_cube)

    def test_ring_thumb_plan_failure_falls_back_to_middle_thumb(self):
        player, client = self.create_player("fallback")
        outside = (-.03, 0., .089, 0., 0., 0., 1.)
        target = (-.05, .03, .089, 0., 0., 0., 1.)
        values = iter((outside, outside, target))
        events = []
        player._observe_cube = lambda stage: next(values)
        player._edge_recovery = lambda: events.append("edge")

        def reject_ring():
            events.append("ring_rejected")
            raise trial.RingThumbPlanUnavailable("no plan")

        player._ring_thumb_reset = reject_ring
        player.reset_object_centered_test = lambda **_: events.append("middle_thumb_reset")
        player._flip = lambda: events.append("flip")
        client.send_goal(RunPolicyGoal(policy_name=trial.POLICY))
        self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.SUCCEEDED)
        self.assertEqual(events, ["ring_rejected", "middle_thumb_reset", "flip"])
        self.assertIsNone(player._reset_bypass_cube)

    def test_middle_no_plan_ends_round_without_flip(self):
        player, client = self.create_player("middle_no_plan")
        player._observe_cube = lambda stage: (-.05, .03, .089, 0., 0., 0., 1.)
        player.reset_object_centered_test = Mock(side_effect=CenteredPlanUnreachable("no middle plan"))
        player._edge_recovery = Mock()
        player._ring_thumb_reset = Mock()
        player._flip = Mock()
        client.send_goal(RunPolicyGoal(policy_name=trial.POLICY))
        self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.ABORTED)
        self.assertTrue(client.get_goal_status_text().startswith(trial.PLAN_REJECTION_STATUS_PREFIX))
        player._edge_recovery.assert_not_called()
        player._ring_thumb_reset.assert_not_called()
        player._flip.assert_not_called()

    def test_green_region_skips_recovery_and_runs_ring_thumb(self):
        player, client = self.create_player("green")
        green = (-.030, 0., .089, 0., 0., 0., 1.)
        target = (-.05, .03, .089, 0., 0., 0., 1.)
        values = iter((green, target))
        events = []
        player._observe_cube = lambda stage: next(values)
        player._edge_recovery = lambda: events.append("edge")
        player._ring_thumb_reset = lambda: events.append("ring_thumb_reset")
        player.reset_object_centered_test = lambda **_: events.append("middle_thumb_reset")
        player._flip = lambda: events.append("flip")
        client.send_goal(RunPolicyGoal(policy_name=trial.POLICY))
        self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.SUCCEEDED)
        self.assertEqual(events, ["ring_thumb_reset", "flip"])

    def test_outside_old_ring_rectangles_can_run_without_edge_recovery(self):
        player, client = self.create_player("outside_old_rectangles")
        outside = (-.058, .020, .089, 0., 0., 0., 1.)
        target = (-.05, .03, .089, 0., 0., 0., 1.)
        values = iter((outside, target))
        events = []
        player._observe_cube = lambda stage: next(values)
        player.read_cube = Mock(return_value=(np.asarray(outside), 0.))
        player._edge_recovery = lambda: events.append("edge")

        def ring():
            trial.RingThumbTrialPlayer.read_supported_pose(player)
            events.append("ring_thumb_reset")

        player._ring_thumb_reset = ring
        player.reset_object_centered_test = lambda **_: events.append("middle_thumb_reset")
        player._flip = lambda: events.append("flip")
        client.send_goal(RunPolicyGoal(policy_name=trial.POLICY))
        self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.SUCCEEDED)
        self.assertEqual(events, ["ring_thumb_reset", "flip"])

    def test_invalid_height_aborts_and_requests_release(self):
        player, client = self.create_player("invalid_height")
        player._edge_recovery = Mock()
        with patch.object(trial, "fresh_world_cube", return_value=(-.04, .03, -.1, 0., 0., 0., 1.)):
            client.send_goal(RunPolicyGoal(policy_name=trial.POLICY))
            self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.ABORTED)
        self.assertIn("Z=-100.0 mm", client.get_goal_status_text())
        player._request_guard_release.assert_called_once()
        player._edge_recovery.assert_not_called()


if __name__ == "__main__":
    unittest.main()
