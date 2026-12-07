"""Offline checks for migrated CW output and its independent test entry point."""
from pathlib import Path
import csv
import math
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import isaacgym  # Must precede agent_hw's torch import.
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "leap_sim/leapsim/hardware"))
import agent_hw
import clockwise_z_offset_trial as trial
from leap_hardware.cartesian_lift import CartesianTipLift
from leap_hardware.leaphand_pinocchio import LeapHandPinocchio
from leap_hardware.leap_hand_utils import LEAPsim_limits, sim_ones_to_LEAPhand
from reset_feedback_guard import ResetTrackingError


R2S = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]
S2R = [1, 0, 2, 3, 9, 8, 10, 11, 13, 12, 14, 15, 4, 5, 6, 7]
GRASP = np.array([.82734108, -.96673522, .85219457, 1.23107064,
                  .18795716, 1.68653176, 1.26630884, 1.38760922,
                  .63587846, .08164916, 1.3074288, 1.02658787,
                  .85317195, .91820292, 1.66673973, .44664986])


class CartesianLiftTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = LeapHandPinocchio(str(ROOT / "my_robot_description/urdf/leaphand.urdf"))
        cls.lift = CartesianTipLift(cls.kin)
        lower, upper = LEAPsim_limits()
        cls.lower, cls.upper = lower[R2S], upper[R2S]

    def test_four_tips_move_up_without_accumulating(self):
        start = GRASP.copy()
        out, diag = self.lift.apply_sim_target(start, .005, self.lower, self.upper, S2R, R2S)
        again, _ = self.lift.apply_sim_target(start, .005, self.lower, self.upper, S2R, R2S)
        np.testing.assert_array_equal(start, GRASP)
        np.testing.assert_allclose(out, again, atol=1e-10)
        self.assertEqual(len(diag), 4)
        for item in diag:
            self.assertLess(np.linalg.norm(item["xyz_error_mm"]), 1.)
        # Include the guarded driver's encoder rounding in a separate check.
        normalized = (2 * out - self.lower - self.upper) / (self.upper - self.lower)
        motor = sim_ones_to_LEAPhand(normalized[S2R])
        ticks = np.trunc(motor / (2. * np.pi / 4096.))
        delivered = (ticks * (2. * np.pi / 4096.) - 3.14)[R2S]
        for finger in ("finger0", "finger1", "finger2", "thumb"):
            ids = self.kin.part_joints_id[finger]
            before = self.kin.getTcpGlobalPose(finger, start[ids])[0].copy()
            after = self.kin.getTcpGlobalPose(finger, delivered[ids])[0].copy()
            self.assertLess(np.linalg.norm(after - before - [0., 0., .005]), .001)

    def test_limit_bound_solution_matches_transfer_behavior(self):
        nominal = np.array([.75702193, -1.01343154, 1.2275578, .86522153,
                            .13012938, 1.72164553, 1.13060943, 1.32820887,
                            .6198292, .01980426, 1.22062495, .92731087,
                            .67156681, 1.047, 1.885, .21300792])
        out, diag = self.lift.apply_sim_target(nominal, .005, self.lower, self.upper, S2R, R2S)
        ring = next(item for item in diag if item["finger"] == "finger2")
        self.assertTrue(np.isfinite(out).all())
        self.assertGreater(np.linalg.norm(ring["xyz_error_mm"]), 3.)
        self.assertLess(ring["achieved_lift_mm"], 3.)

    def test_thumb_minimum_applies_after_lift_to_low_recorded_target(self):
        degrees = [-37.68, 38.348, 28.921, 86.62, 15.976, 28.36, 79.831, 59.219,
                   16.308, 49.684, 73.663, 33.683, 33.945, 117.954, 89.354, 67.097]
        motor_sim = np.deg2rad(degrees) + math.pi - 3.14159
        motor_sim[12] += .1
        nominal = motor_sim[R2S]
        base, _ = self.lift.apply_sim_target(nominal, .005, self.lower, self.upper, S2R, R2S)
        bounded, diag = self.lift.apply_sim_target(nominal, .005, self.lower, self.upper, S2R, R2S,
                                                   finger_min_z_m={'thumb': .060})
        thumb = next(item for item in diag if item['finger'] == 'thumb')
        self.assertAlmostEqual(thumb['requested_z_mm'], 60.)
        self.assertAlmostEqual(thumb['achieved_z_mm'], 60., delta=.1)
        others = [i for i in range(16) if i not in self.kin.part_joints_id['thumb']]
        np.testing.assert_allclose(bounded[others], base[others], atol=1e-9)
        normalized = np.clip(((2 * bounded - self.lower - self.upper) /
                              (self.upper - self.lower))[S2R], -1., 1.)
        ticks = np.trunc(sim_ones_to_LEAPhand(normalized) / (2. * math.pi / 4096.))
        thumb_q = ticks[12:16] * (2. * math.pi / 4096.) - 3.14159
        self.assertGreaterEqual(self.kin.getTcpGlobalPose('thumb', thumb_q)[0][2], .060)

    def test_invalid_input_is_rejected(self):
        nominal = GRASP.copy()
        nominal[0] = np.nan
        with self.assertRaises(ValueError):
            self.lift.apply_sim_target(nominal, .005, self.lower, self.upper, S2R, R2S)


class PolicyIntegrationTest(unittest.TestCase):
    def make_player(self, policy="ROT_CW", lift_mm=5., checks=None):
        if not agent_hw.torch.cuda.is_available():
            self.skipTest("the original policy loop requires CUDA")
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        lower, upper = LEAPsim_limits()
        lower, upper = lower[R2S], upper[R2S]
        sent = []
        hand = SimpleNamespace(leap_dof_lower=lower, leap_dof_upper=upper,
                               poll_joint_position=lambda: (GRASP.copy(), None),
                               command_joint_position=lambda commands: sent.append(commands.copy()) or True)
        player.leap_hw = hand
        player.leap_dof_lower = agent_hw.torch.tensor(lower, dtype=agent_hw.torch.float32).cuda()
        player.leap_dof_upper = agent_hw.torch.tensor(upper, dtype=agent_hw.torch.float32).cuda()
        player.rot_cw_tcp_lift_mm = lift_mm
        player.sim_to_real_indices, player.real_to_sim_indices = S2R, R2S
        player.rot_cw_tcp_lifter = SimpleNamespace(
            apply_sim_target=MagicMock(side_effect=lambda q, *_args: (q + .1, [])))
        player.current_policy_name = policy
        player.current_player = SimpleNamespace(is_rnn=False)
        player.current_player_config = {"task": {"env": {
            "include_history": True, "include_targets": True, "include_obj_target": False}}}
        player.num_obs_single = 32
        player.action_scale = .04
        player.enable_stop_after_every_flip = False
        player.control_rate = SimpleNamespace(sleep=MagicMock())
        player.check_hand_control_failed = MagicMock()
        player.preempt_cb = MagicMock()
        player._action_server = SimpleNamespace(
            is_preempt_requested=MagicMock(side_effect=checks or [False, False, False, False, True]),
            set_preempted=MagicMock())
        seen = []

        def network(obs):
            seen.append(obs[0, -16:].cpu().numpy().copy())
            return agent_hw.torch.full((1, 16), .5, device="cuda:0")

        player.forward_network = network
        return player, sent, seen

    def test_cw_command_is_corrected_once_history_and_recording_are_correct(self):
        player, sent, seen = self.make_player()
        recorder = SimpleNamespace(record=MagicMock())
        tracking = lambda commands, *_args: (commands.copy(), np.zeros(16))
        with patch.object(agent_hw, "motor_tracking_degrees", side_effect=tracking):
            player._deploy_current_policy(recorder)
        self.assertEqual(len(sent), 2)
        self.assertEqual(player.rot_cw_tcp_lifter.apply_sim_target.call_count, 2)
        np.testing.assert_allclose(seen[0], GRASP, atol=1e-6)
        np.testing.assert_allclose(seen[1], GRASP + .02, atol=1e-6)
        np.testing.assert_allclose(sent[0], GRASP + .02 + .1, atol=1e-6)
        np.testing.assert_allclose(sent[1], GRASP + .04 + .1, atol=1e-6)
        np.testing.assert_allclose(recorder.record.call_args_list[0].args[3], sent[0])
        player.preempt_cb.assert_called_once()
        player._action_server.set_preempted.assert_called_once()

    def test_full_flow_thumb_floor_reaches_the_output_lifter(self):
        player, sent, _ = self.make_player(checks=[False, False, True])
        player.rot_cw_thumb_min_z_m = .060
        player.rot_cw_tcp_lifter.apply_sim_target.side_effect = lambda q, *_args, **_kwargs: (q, [])
        player._deploy_current_policy()
        self.assertEqual(len(sent), 1)
        self.assertEqual(player.rot_cw_tcp_lifter.apply_sim_target.call_args.kwargs,
                         {'finger_min_z_m': {'thumb': .060}})

    def test_other_policies_and_zero_offset_bypass_lift(self):
        for policy, lift_mm in (("ROT_CCW", 5.), ("FLIP_IN", 5.), ("ROT_CW", 0.)):
            with self.subTest(policy=policy, lift=lift_mm):
                player, sent, seen = self.make_player(policy, lift_mm, [False, False, True])
                player._deploy_current_policy()
                self.assertEqual(len(sent), 2)
                player.rot_cw_tcp_lifter.apply_sim_target.assert_not_called()
                np.testing.assert_allclose(sent[0], GRASP + .02, atol=1e-6)
                np.testing.assert_allclose(seen[1], GRASP + .02, atol=1e-6)

    def test_cancellation_during_ik_sends_no_corrected_command(self):
        player, sent, _ = self.make_player(checks=[False, True, True])
        player._deploy_current_policy()
        self.assertEqual(sent, [])
        player.preempt_cb.assert_called_once()
        player._action_server.set_preempted.assert_called_once()

    def test_ik_exception_sends_no_command(self):
        player, sent, _ = self.make_player(checks=[False])
        player.rot_cw_tcp_lifter.apply_sim_target.side_effect = ValueError("unreachable")
        with self.assertRaisesRegex(ResetTrackingError, "unreachable"):
            player._deploy_current_policy()
        self.assertEqual(sent, [])

    def test_imperfect_ik_is_reported_but_sent_as_in_transfer_package(self):
        player, sent, _ = self.make_player(checks=[False, False, True])
        diagnostic = {"finger": "finger2", "xyz_error_mm": [2., 0., 0.], "achieved_lift_mm": 3.}
        player.rot_cw_tcp_lifter.apply_sim_target.side_effect = lambda q, *_args: (q + .1, [diagnostic])
        with patch.object(agent_hw.rospy, "logwarn_throttle") as warning:
            player._deploy_current_policy()
        self.assertEqual(len(sent), 1)
        np.testing.assert_allclose(sent[0], GRASP + .12, atol=1e-6)
        warning.assert_called_once()

    def test_large_successive_command_is_reported_without_changing_target(self):
        player, sent, _ = self.make_player()
        player.rot_cw_tcp_lifter.apply_sim_target.side_effect = [
            (GRASP + .02 + .1, []), (GRASP + .04 + 1., [])]
        with patch.object(agent_hw.rospy, "logwarn_throttle") as warning:
            player._deploy_current_policy()
        self.assertEqual(len(sent), 2)
        np.testing.assert_allclose(sent[1], GRASP + 1.04)
        warning.assert_called_once()

    def test_standalone_uses_original_policy_loop_without_second_lift(self):
        player = object.__new__(trial.ClockwiseLiftPlayer)
        player._check_conflicts = MagicMock()
        player._trial_deploy_active = False
        send = MagicMock(return_value=True)
        player.leap_hw = SimpleNamespace(command_joint_position=send,
                                         pub_joint=SimpleNamespace(get_num_connections=lambda: 1))
        command = np.arange(16, dtype=float)

        def parent_loop(this, recorder):
            self.assertIsNone(recorder)
            this.leap_hw.command_joint_position(command)

        with patch.object(agent_hw.MultiHardwarePlayer, "_deploy_current_policy", parent_loop):
            player._deploy_current_policy()
        np.testing.assert_array_equal(send.call_args.args[0], command)
        self.assertIs(player.leap_hw.command_joint_position, send)
        self.assertFalse(player._trial_deploy_active)

    def test_missing_cube_does_not_start_rotation(self):
        player = object.__new__(trial.ClockwiseLiftPlayer)
        player._check_conflicts = MagicMock()
        player._action_server = SimpleNamespace(set_aborted=MagicMock())
        player.trial_log = SimpleNamespace(start_round=MagicMock())
        with patch.object(trial, "fresh_world_cube", return_value=None), \
             patch.object(agent_hw.MultiHardwarePlayer, "_execute_cb") as execute:
            player._execute_cb(SimpleNamespace(policy_name="ROT_CW"))
        execute.assert_not_called()
        player.trial_log.start_round.assert_not_called()
        player._action_server.set_aborted.assert_called_once()

    def test_camera_start_is_recorded_before_grasp_or_rotation(self):
        player = object.__new__(trial.ClockwiseLiftPlayer)
        player._check_conflicts = MagicMock()
        events = []
        player.trial_log = SimpleNamespace(start_round=lambda cube: events.append(("start", cube)))
        player._log_action = MagicMock()
        player.rot_cw_tcp_lift_mm = 5.
        cube = (-.05, .03, .09, 0., 0., 0., 1.)
        with patch.object(trial, "fresh_world_cube", return_value=cube), \
             patch.object(agent_hw.MultiHardwarePlayer, "_execute_cb",
                          lambda self, goal: events.append(("move", goal.policy_name))):
            player._execute_cb(SimpleNamespace(policy_name="ROT_CW"))
        self.assertEqual(events, [("start", cube), ("move", "ROT_CW")])


class RotationTrialLogTest(unittest.TestCase):
    @staticmethod
    def cube(x, y, yaw_deg):
        half_angle = math.radians(yaw_deg) / 2.
        return (x, y, .089, 0., 0., math.sin(half_angle), math.cos(half_angle))

    def test_score_and_skip_are_associated_with_the_correct_start_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            log = trial.RotationTrialLog(directory)
            try:
                log.start_round(self.cube(-.05, .03, 100.))
                log.offer_rating(0)
                with patch.object(trial.rospy, "is_shutdown", return_value=False), \
                     patch("builtins.input", side_effect=["1", ""]):
                    self.assertTrue(log.wait_for_next_round())
                log.start_round(self.cube(-.04, .025, -20.))
                log.offer_rating(1)
                with patch.object(trial.rospy, "is_shutdown", return_value=False), \
                     patch("builtins.input", return_value=""):
                    self.assertTrue(log.wait_for_next_round())
                log.start_round(self.cube(-.06, .04, 0.))
                with log.path.open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
            finally:
                log.close()
        self.assertEqual([(row["round"], row["phase"], row["manual_score"]) for row in rows],
                         [("1", "start", ""), ("1", "rating", "1"),
                          ("2", "start", ""), ("3", "start", "")])
        for row in rows[:2]:
            self.assertEqual(row["frame_id"], "world")
            self.assertAlmostEqual(float(row["x_mm"]), -50.)
            self.assertAlmostEqual(float(row["y_mm"]), 30.)
            self.assertAlmostEqual(float(row["theta_deg"]), 10.)
        self.assertAlmostEqual(float(rows[2]["theta_deg"]), -20.)

    def test_unstarted_round_cannot_receive_a_rating(self):
        with tempfile.TemporaryDirectory() as directory:
            log = trial.RotationTrialLog(directory)
            try:
                log.offer_rating(0)
                with patch.object(trial.rospy, "is_shutdown", return_value=False), \
                     patch("builtins.input", side_effect=["1", "q"]):
                    self.assertFalse(log.wait_for_next_round())
                with log.path.open(encoding="utf-8", newline="") as stream:
                    self.assertEqual(list(csv.DictReader(stream)), [])
            finally:
                log.close()

    def test_interactive_session_scores_then_starts_next_round(self):
        with tempfile.TemporaryDirectory() as directory:
            log = trial.RotationTrialLog(directory)
            player = SimpleNamespace(trial_log=log, rot_cw_tcp_lift_mm=5., _check_conflicts=MagicMock())
            cubes = iter((self.cube(-.05, .03, 10.), self.cube(-.04, .025, -5.)))
            client = SimpleNamespace(wait_for_server=MagicMock(return_value=True),
                                     wait_for_result=MagicMock(side_effect=[False, True, False, True]),
                                     send_goal=MagicMock(side_effect=lambda goal: log.start_round(next(cubes))),
                                     cancel_goal=MagicMock(), get_state=lambda: trial.GoalStatus.PREEMPTED,
                                     get_goal_status_text=lambda: "preempted")
            try:
                with patch.object(trial.rospy, "myargv", return_value=["trial"]), \
                     patch.object(trial.rospy, "is_shutdown", return_value=False), \
                     patch.object(trial.rospy, "signal_shutdown"), \
                     patch.object(trial, "check_command_conflicts"), \
                     patch.object(trial, "ClockwiseLiftPlayer", return_value=player), \
                     patch.object(trial.actionlib, "SimpleActionClient", return_value=client), \
                     patch.object(trial.signal, "signal"), \
                     patch.object(trial.select, "select", return_value=([object()], [], [])), \
                     patch.object(trial.sys, "stdin", SimpleNamespace(readline=MagicMock(side_effect=["\n", "\n"]))), \
                     patch("builtins.input", side_effect=["", "1", "", "q"]):
                    trial.main()
                with log.path.open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
            finally:
                log.close()
        self.assertEqual(client.send_goal.call_count, 2)
        self.assertEqual(client.cancel_goal.call_count, 2)
        self.assertEqual([(row["round"], row["phase"], row["manual_score"]) for row in rows],
                         [("1", "start", ""), ("1", "rating", "1"), ("2", "start", "")])


if __name__ == "__main__":
    unittest.main()
