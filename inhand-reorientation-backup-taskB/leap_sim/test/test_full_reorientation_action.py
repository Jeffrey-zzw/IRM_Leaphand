"""Combined-flow action tests: run only against an explicitly isolated ROS master."""
import csv
import io
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import actionlib
from actionlib_msgs.msg import GoalStatus
import numpy as np
import rospy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'leapsim/hardware'))
import full_reorientation_flow as flow
from leap_task_B.msg import RunPolicyAction, RunPolicyGoal


@unittest.skipUnless(os.environ.get('INHAND_SIMULATED_ACTION_TEST') == '1', 'isolated ROS master required')
class SimulatedActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rospy.init_node('full_reorientation_offline_test', anonymous=True, disable_signals=True)

    @classmethod
    def tearDownClass(cls):
        rospy.signal_shutdown('simulated test finished')

    def player_and_client(self, suffix):
        player = object.__new__(flow.FullFlowPlayer)
        player.trial_action = '/full_flow_offline_{}_{}'.format(os.getpid(), suffix)
        player.trial_topic = player.trial_action + '/target'
        player.trial_target, player.tolerance_faces = flow.continuous.load_tolerance(flow.continuous.FLIP_REGION)
        player.trial_target_xy = np.asarray(player.trial_target[:2]) / 1000.
        player.rotation_target, player.rotation_faces = flow.load_rotation_region(flow.ROTATION_REGION)
        player.reset_cube_z = .089
        player.rotation_deployed = threading.Event()
        player.normal_rotation_stop = threading.Event()
        player.rotation_vision_ready = threading.Event()
        player.rotation_vision_stamp = 0.
        player.rotation_waiting = threading.Event()
        player.vision = Mock()
        player.vision.latest_cube.return_value = (-.048, .04, .089, 0., 0., 0., 1.)
        player._rotation_command_checks = False
        player._monitor_reset_edge = False
        player._centered_return_raw = None
        player._full_flow_excluded_methods = set()
        player.workflow_ready = True
        player.smooth_move_time = .8
        player._create_tracking_recorder = Mock(return_value=None)
        player._log_action = Mock()
        player._record = Mock()
        player._check_command_conflicts = Mock()
        player._request_guard_release = Mock(return_value=(True, 'simulated release'))
        player._require_rotation_start = Mock()
        player.start_action_server()
        client = actionlib.SimpleActionClient(player.trial_action, RunPolicyAction)
        self.assertTrue(client.wait_for_server(rospy.Duration(3.)))
        self.addCleanup(player._action_server.action_server.stop)
        return player, client

    def test_rotation_reset_uses_new_goal_then_restores_flip_goal(self):
        player, client = self.player_and_client('reset')
        flip_target = player.trial_target
        flip_xy = player.trial_target_xy.copy()
        player._observe = Mock(side_effect=[(0., 0., 0.), player.rotation_target])
        def reset_once():
            self.assertEqual(player.trial_target, player.rotation_target)
            np.testing.assert_allclose(player.trial_target_xy, np.asarray(player.rotation_target[:2]) / 1000.)
            return True
        player._one_rotation_reset = Mock(side_effect=reset_once)
        client.send_goal(RunPolicyGoal(policy_name=flow.ROTATION_RESET))
        self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.SUCCEEDED)
        player._one_rotation_reset.assert_called_once()
        self.assertEqual(player.trial_target, flip_target)
        np.testing.assert_allclose(player.trial_target_xy, flip_xy)

    def test_reset_exhaustion_aborts_action_without_guard_release(self):
        player, client = self.player_and_client('no_plan')
        player._run_rotation_reset = Mock(side_effect=flow.ResetCandidatesExhausted('no candidate'))
        client.send_goal(RunPolicyGoal(policy_name=flow.ROTATION_RESET))
        self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.ABORTED)
        self.assertTrue(client.get_goal_status_text().startswith(flow.WAIT_FOR_ADJUSTMENT))
        player._request_guard_release.assert_not_called()

    def test_real_rotation_checkpoint_loads_with_hardware_disabled(self):
        rotation_target, rotation_faces = flow.load_rotation_region(flow.ROTATION_REGION)
        flip_target, flip_faces = flow.continuous.load_tolerance(flow.continuous.FLIP_REGION)
        reset_faces = flow.continuous.load_reset_region(flow.continuous.RESET_REGION, flow.continuous.FLIP_REGION)
        no_contact = flow.continuous.load_no_contact_region(flow.continuous.NO_CONTACT_REGION)
        stream = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(flow.rospy, 'init_node'), \
             patch.object(flow.continuous.ContinuousTrialPlayer, 'initialize_hardware') as hardware, \
             patch.object(flow.FullFlowPlayer, 'start_action_server') as server:
            player = flow.FullFlowPlayer(rotation_target, rotation_faces, flip_target, flip_faces,
                                         reset_faces, no_contact, csv.writer(stream), stream, Path(directory))
        hardware.assert_called_once()
        server.assert_called_once()
        self.assertIsNotNone(player.policy_name_to_player_map[flow.ROTATE])
        self.assertIn('chocolate-lake-144', player.policy_name_to_config_map[flow.ROTATE]['checkpoint'])
        self.assertEqual(player.rot_cw_tcp_lift_mm, 5.)
        self.assertAlmostEqual(player.smooth_move_time, .8)

    def test_real_policy_loop_pauses_on_camera_loss_with_simulated_hand(self):
        if not flow.agent_hw.torch.cuda.is_available():
            self.skipTest('policy loop needs CUDA')
        rotation_target, rotation_faces = flow.load_rotation_region(flow.ROTATION_REGION)
        flip_target, flip_faces = flow.continuous.load_tolerance(flow.continuous.FLIP_REGION)
        reset_faces = flow.continuous.load_reset_region(flow.continuous.RESET_REGION, flow.continuous.FLIP_REGION)
        no_contact = flow.continuous.load_no_contact_region(flow.continuous.NO_CONTACT_REGION)
        stream = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, patch.object(flow.rospy, 'init_node'), \
             patch.object(flow.continuous.ContinuousTrialPlayer, 'initialize_hardware'), \
             patch.object(flow.FullFlowPlayer, 'start_action_server'):
            player = flow.FullFlowPlayer(rotation_target, rotation_faces, flip_target, flip_faces,
                                         reset_faces, no_contact, csv.writer(stream), stream, Path(directory))
        player.current_policy_name = flow.ROTATE
        player.switch_to_policy(flow.ROTATE)
        player._check_command_conflicts = Mock()
        player._log_action = Mock()
        player._request_guard_release = Mock()
        player._action_server = Mock()
        stop = threading.Event()
        player._action_server.is_preempt_requested.side_effect = stop.is_set
        camera_ok = threading.Event()
        camera_ok.set()
        allow = threading.Event()
        allow.set()
        done = threading.Event()
        position = (-.048, .04, .089, 0., 0., 0., 1.)
        player.vision = Mock()
        player.vision.latest_cube.side_effect = lambda: position if camera_ok.is_set() else None
        hand = Mock()
        hand.pub_joint.get_num_connections.return_value = 1
        hand.poll_joint_position.return_value = (np.zeros(16, dtype=np.float32), None)
        hand.poll_fingertip_state.return_value = (np.tile(position[:3], (4, 1)), ['a', 'b', 'c', 'd'])
        hand.leap_dof_lower = np.full(16, -2.)
        hand.leap_dof_upper = np.full(16, 2.)
        hand.command_joint_position.return_value = True
        player.leap_hw = hand
        player.object_state_proxy = Mock(side_effect=AssertionError('stale object service used'))
        player.rot_cw_tcp_lifter = Mock()
        player.rot_cw_tcp_lifter.apply_sim_target.side_effect = lambda commands, *args: (commands, [])
        original_command = hand.command_joint_position
        failures = []
        def authorize():
            while not done.is_set():
                if camera_ok.is_set() and allow.is_set():
                    player.rotation_vision_stamp = time.monotonic()
                    player.rotation_vision_ready.set()
                time.sleep(.02)
        def deploy():
            try:
                player._deploy_current_policy()
            except Exception as exc:
                failures.append(exc)
        refresher = threading.Thread(target=authorize, daemon=True)
        worker = threading.Thread(target=deploy, daemon=True)
        with patch.object(flow.agent_hw.MultiHardwarePlayer, 'preempt_cb') as hand_return:
            refresher.start()
            worker.start()
            try:
                deadline = time.monotonic() + 5.
                while original_command.call_count < 2 and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertGreaterEqual(original_command.call_count, 2, failures)
                allow.clear()
                camera_ok.clear()
                self.assertTrue(player.rotation_waiting.wait(3.))
                count_at_pause = original_command.call_count
                time.sleep(.25)
                self.assertEqual(original_command.call_count, count_at_pause)
                player._request_guard_release.assert_not_called()
                camera_ok.set()
                time.sleep(.1)
                self.assertEqual(original_command.call_count, count_at_pause)
                allow.set()  # Simulate the coordinator rechecking face and target yaw.
                deadline = time.monotonic() + 3.
                while original_command.call_count == count_at_pause and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertGreater(original_command.call_count, count_at_pause)
                player.normal_rotation_stop.set()
                stop.set()
                worker.join(3.)
                self.assertFalse(worker.is_alive())
                hand_return.assert_called_once_with(player)
                player._request_guard_release.assert_not_called()
                self.assertEqual(failures, [])
            finally:
                player.normal_rotation_stop.set()
                stop.set()
                done.set()
                camera_ok.set()
                allow.set()
                worker.join(3.)
                refresher.join(1.)

    def test_complete_target_waits_for_rotation_return_before_flip(self):
        player, client = self.player_and_client('target')
        events = []
        desired = flow.DESIRED_YAW_DICT['A']['B']
        position = (*[v / 1000. for v in player.rotation_target[:2]], .089, 0., 0., 0., 1.)
        vision = Mock()
        vision.wait_cube.return_value = position
        vision.latest_cube.return_value = position
        vision.wait_face.return_value = (desired + 1., 1.)
        vision.face.return_value = (desired, 1.)
        vision.face_after_flip.return_value = 'B'
        vision.control_failed.return_value = False
        player.vision = vision
        player._observe_cube = Mock(return_value=position)
        view = Mock()
        view.poll.return_value = None
        coordinator = flow.FullFlowCoordinator(player, vision, client, view, .2, .5)
        def base_action(self, goal):
            if goal.policy_name == 'RESET_HAND':
                events.append('prepare')
                self._action_server.set_succeeded()
            elif goal.policy_name == flow.ROTATE:
                events.append('rotation')
                self.rotation_deployed.set()
                while not self._action_server.is_preempt_requested():
                    time.sleep(.005)
                self.preempt_cb()
                self._action_server.set_preempted()
            else:
                raise AssertionError(goal.policy_name)
        def hand_return(self):
            time.sleep(.1)
            events.append('hand_return')
        def flip_action(self, goal):
            self.current_policy_name = goal.policy_name
            self._flip()
            self._action_server.set_succeeded()
        def fixed_flip(self):
            events.append('flip')
        with patch.object(flow.agent_hw.MultiHardwarePlayer, '_execute_cb', base_action), \
             patch.object(flow.agent_hw.MultiHardwarePlayer, 'preempt_cb', hand_return), \
             patch.object(flow.continuous.ContinuousTrialPlayer, '_execute_cb', flip_action), \
             patch.object(flow.continuous.ContinuousTrialPlayer, '_flip', fixed_flip):
            coordinator.execute_target('A', 'B')
        self.assertEqual(events, ['prepare', 'rotation', 'hand_return', 'flip'])
        self.assertFalse(coordinator.active)
        player._request_guard_release.assert_not_called()

    def test_emergency_cancel_releases_instead_of_moving_hand(self):
        player, client = self.player_and_client('emergency')
        entered = threading.Event()
        def rotating(self, goal):
            entered.set()
            while not self._action_server.is_preempt_requested():
                time.sleep(.005)
            self.preempt_cb()
        with patch.object(flow.agent_hw.MultiHardwarePlayer, '_execute_cb', rotating), \
             patch.object(flow.agent_hw.MultiHardwarePlayer, 'preempt_cb') as normal_return:
            client.send_goal(RunPolicyGoal(policy_name=flow.ROTATE))
            self.assertTrue(entered.wait(3.))
            client.cancel_goal()
            self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.PREEMPTED)
        self.assertEqual(client.get_goal_status_text(), 'simulated release')
        player._request_guard_release.assert_called_once()
        normal_return.assert_not_called()

    def test_unexpected_rotation_failure_requests_release(self):
        player, client = self.player_and_client('failure')
        def fail(self, goal):
            raise RuntimeError('simulated policy failure')
        with patch.object(flow.agent_hw.MultiHardwarePlayer, '_execute_cb', fail):
            client.send_goal(RunPolicyGoal(policy_name=flow.ROTATE))
            self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.ABORTED)
        self.assertIn('simulated policy failure', client.get_goal_status_text())
        player._request_guard_release.assert_called_once()

    def test_start_gate_refuses_changed_pose_without_rotation(self):
        player, client = self.player_and_client('changed')
        player._require_rotation_start.side_effect = flow.RotationRegionChanged('outside')
        with patch.object(flow.agent_hw.MultiHardwarePlayer, '_execute_cb') as motion:
            client.send_goal(RunPolicyGoal(policy_name=flow.ROTATE))
            self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.ABORTED)
        self.assertTrue(client.get_goal_status_text().startswith(flow.REGION_CHANGED))
        motion.assert_not_called()
        player._request_guard_release.assert_not_called()

    def test_bounded_reset_finishes_then_waits_for_camera_without_release(self):
        player, client = self.player_and_client('camera_wait')
        camera_restored = threading.Event()
        motion_finished = threading.Event()
        flip = Mock()
        position = (*[v / 1000. for v in player.rotation_target[:2]], .089, 0., 0., 0., 1.)
        def next_pose(interrupt):
            interrupt()
            return position if camera_restored.is_set() else None
        def bounded_sequence(self):
            motion_finished.set()
            self._observe_cube('flip_check')
            flip()
        with patch.object(flow.continuous, 'fresh_world_cube', side_effect=next_pose), \
             patch.object(flow.FullFlowPlayer, '_run_sequence', bounded_sequence):
            client.send_goal(RunPolicyGoal(policy_name=flow.FLIP))
            self.assertTrue(motion_finished.wait(3.))
            try:
                # The previous implementation released torque after 3 s.
                time.sleep(3.2)
                self.assertFalse(client.wait_for_result(rospy.Duration(.1)))
                player._request_guard_release.assert_not_called()
                flip.assert_not_called()
            finally:
                camera_restored.set()
            self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.SUCCEEDED)
        flip.assert_called_once()
        player._request_guard_release.assert_not_called()

    def test_automatic_stop_while_rotation_waits_returns_hand_without_release(self):
        player, client = self.player_and_client('pause_cancel')
        publisher = Mock()
        publisher.get_num_connections.return_value = 1
        command = Mock(return_value=True)
        player.leap_hw = type('FakeHand', (), {})()
        player.leap_hw.pub_joint = publisher
        player.leap_hw.command_joint_position = command
        def action(self, goal):
            self._deploy_current_policy()
        def deploy(self, recorder):
            self.leap_hw.command_joint_position([0.] * 16)
        with patch.object(flow.agent_hw.MultiHardwarePlayer, '_execute_cb', action), \
             patch.object(flow.agent_hw.MultiHardwarePlayer, '_deploy_current_policy', deploy), \
             patch.object(flow.agent_hw.MultiHardwarePlayer, 'preempt_cb') as hand_return:
            client.send_goal(RunPolicyGoal(policy_name=flow.ROTATE))
            self.assertTrue(player.rotation_waiting.wait(3.))
            command.assert_not_called()
            player.normal_rotation_stop.set()
            client.cancel_goal()
            self.assertTrue(client.wait_for_result(rospy.Duration(3.)))
        self.assertEqual(client.get_state(), GoalStatus.PREEMPTED)
        hand_return.assert_called_once_with(player)
        player._request_guard_release.assert_not_called()


if __name__ == '__main__':
    unittest.main()
