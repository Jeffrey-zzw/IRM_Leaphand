import math
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

folder = Path(__file__).resolve().parent
sys.path[:0] = [str(folder), str(folder.parent)]
import full_reorientation_flow as flow
from actionlib_msgs.msg import GoalStatus
from leap_task_B.msg import RunPolicyGoal


def cube(y=.03):
    return (-.049, y, .089, 0., 0., 0., 1.)


class RotationPauseTests(TestCase):
    def coordinator(self):
        player = Mock()
        player.rotation_deployed = threading.Event()
        player.rotation_vision_ready = threading.Event()
        player.rotation_grasp_pause = threading.Event()
        player.normal_rotation_stop = threading.Event()
        player.rotation_y_guard_holding = threading.Event()
        player.rotation_y_guard_triggered = threading.Event()
        player.rotation_y_guard_pose = None
        vision, client, view = Mock(), Mock(), Mock()
        vision.latest_cube.return_value = cube()
        view.poll.return_value = None
        client.get_state.return_value = GoalStatus.PREEMPTED
        client.get_goal_status_text.return_value = ''
        client.send_goal.side_effect = lambda _: player.rotation_deployed.set()
        return flow.FullFlowCoordinator(player, vision, client, view, .2, .5), player, vision, client

    def player(self):
        player = object.__new__(flow.FullFlowPlayer)
        player.current_policy_name = flow.ROTATE
        player.rotation_y_guard_triggered = threading.Event()
        player.rotation_y_guard_holding = threading.Event()
        player.rotation_grasp_pause = threading.Event()
        player.rotation_vision_ready = threading.Event()
        player.normal_rotation_stop = threading.Event()
        player.rotation_deployed = threading.Event()
        player._rotation_y_guard_lock = threading.Lock()
        player._rotation_height_guard_enabled = False
        player.vision = SimpleNamespace(latest_cube=Mock(return_value=cube()))
        player._action_server = Mock()
        player._action_server.is_preempt_requested.return_value = False
        player.reset_hand = Mock()
        player._request_guard_release = Mock()
        player._log_action = Mock()
        return player

    def test_tilted_grasp_without_stable_face_times_out_and_resets(self):
        coordinator, player, vision, client = self.coordinator()
        vision.face.return_value = (0., .7)
        client.wait_for_result.side_effect = [False, True]
        def face_wait(**kwargs):
            kwargs['interrupt']()
            time.sleep(kwargs['timeout'] + .002)
            raise flow.RotationFaceWaitTimeout()
        vision.initial_face.side_effect = face_wait
        def cancel():
            self.assertTrue(player.rotation_grasp_pause.is_set())
            self.assertTrue(player.normal_rotation_stop.is_set())
        client.cancel_goal.side_effect = cancel
        with patch.object(flow, 'ROTATION_FACE_WAIT_S', .03), \
             patch.object(flow.rospy, 'is_shutdown', return_value=False):
            self.assertFalse(coordinator._rotate('A', 1., .2))
        client.cancel_goal.assert_called_once()
        self.assertFalse(player.rotation_grasp_pause.is_set())
        self.assertFalse(coordinator.active)
        self.assertTrue(any(call.args[2:3] == ('unstable_face_reset',)
                            for call in player._record.call_args_list))

    def test_same_face_still_tilted_does_not_restart_the_deadline(self):
        coordinator, _, vision, client = self.coordinator()
        vision.face.return_value = (0., .7)
        vision.initial_face.side_effect = lambda **_: (time.sleep(.006) or 'A')
        client.wait_for_result.side_effect = [False] * 30 + [True]
        client.cancel_goal.side_effect = lambda: setattr(client.wait_for_result, 'side_effect', None)
        client.wait_for_result.return_value = True
        with patch.object(flow, 'ROTATION_FACE_WAIT_S', .025), \
             patch.object(flow.rospy, 'is_shutdown', return_value=False):
            self.assertFalse(coordinator._rotate('A', 1., .2))
        self.assertGreater(vision.initial_face.call_count, 1)
        client.cancel_goal.assert_called_once()

    def test_lost_cube_at_deadline_waits_until_pose_returns(self):
        coordinator, player, vision, client = self.coordinator()
        vision.face.return_value = (0., .7)
        def lost_during_search(**kwargs):
            time.sleep(kwargs['timeout'] + .002)
            vision.latest_cube.return_value = None
            raise flow.RotationFaceWaitTimeout()
        vision.initial_face.side_effect = lost_during_search
        polls = []
        def wait_result(_):
            polls.append(True)
            if len(polls) == 2:
                self.assertTrue(player.rotation_grasp_pause.is_set())
                client.cancel_goal.assert_not_called()
            if len(polls) == 3:
                vision.latest_cube.return_value = cube()
                vision.face.return_value = (1., 1.)
            return len(polls) >= 4
        client.wait_for_result.side_effect = wait_result
        vision.control_failed.return_value = False
        with patch.object(flow, 'ROTATION_FACE_WAIT_S', .02), \
             patch.object(flow.rospy, 'is_shutdown', return_value=False):
            self.assertTrue(coordinator._rotate('A', 1., .2))
        self.assertEqual(len(polls), 4)
        client.cancel_goal.assert_called_once()

    def test_stable_face_before_deadline_resumes_without_early_reset(self):
        coordinator, player, vision, client = self.coordinator()
        vision.face.side_effect = [(0., .7), (1., 1.)]
        vision.initial_face.return_value = 'A'
        vision.control_failed.return_value = False
        client.wait_for_result.side_effect = [False, False, True]
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            self.assertTrue(coordinator._rotate('A', 1., .2))
        client.cancel_goal.assert_called_once()
        self.assertFalse(any(call.args[2:3] == ('unstable_face_reset',)
                             for call in player._record.call_args_list))

    def test_y_guard_interrupts_face_search_before_reset(self):
        coordinator, player, vision, client = self.coordinator()
        vision.face.return_value = (0., .7)
        client.wait_for_result.side_effect = [False, True]
        def face_wait(**kwargs):
            player.rotation_y_guard_pose = cube(.081)
            player.rotation_y_guard_triggered.set()
            kwargs['interrupt']()
        vision.initial_face.side_effect = face_wait
        def cancel():
            self.assertTrue(player.rotation_y_guard_holding.is_set())
            self.assertFalse(player.normal_rotation_stop.is_set())
        client.cancel_goal.side_effect = cancel
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            self.assertFalse(coordinator._rotate('A', 1., .2))
        client.cancel_goal.assert_called_once()
        self.assertFalse(any(call.args[2:3] == ('unstable_face_reset',)
                             for call in player._record.call_args_list))

    def test_blocked_face_service_respects_the_deadline(self):
        observer = object.__new__(flow.FaceAndCubeObserver)
        observer._service_lock = threading.Lock()
        observer._pending_lock = threading.Lock()
        observer._pending_face = None
        observer.latest_cube = Mock(return_value=cube())
        release = threading.Event()
        observer._face_service = Mock(side_effect=lambda _: release.wait(1.))
        started = time.monotonic()
        try:
            with patch.object(flow.rospy, 'is_shutdown', return_value=False):
                with self.assertRaises(flow.RotationFaceWaitTimeout):
                    observer.initial_face(timeout=.06)
            self.assertLess(time.monotonic() - started, .4)
        finally:
            release.set()

    def test_pause_during_grasp_waits_then_normal_cancel_calls_reset(self):
        player = self.player()
        player.rotation_grasp_pause.set()
        failures = []
        def move():
            try:
                player._check_reset_interrupt(True)
            except Exception as exc:
                failures.append(exc)
        with patch.object(flow.rospy, 'is_shutdown', return_value=False):
            worker = threading.Thread(target=move)
            worker.start()
            try:
                time.sleep(.08)
                self.assertTrue(worker.is_alive())
                player.normal_rotation_stop.set()
                player._action_server.is_preempt_requested.return_value = True
                worker.join(1.)
                self.assertFalse(worker.is_alive())
            finally:
                player.rotation_grasp_pause.clear()
                worker.join(1.)
        self.assertEqual(len(failures), 1)
        self.assertIsInstance(failures[0], flow.RotationAutomaticPreempted)
        player.reset_hand.assert_called_once_with(enable_preempt=False)
        player._request_guard_release.assert_not_called()

    def test_normal_cancel_during_grasp_reports_preempted_after_reset(self):
        player = self.player()
        player.smooth_move_time = .8
        player._require_rotation_start = Mock()
        player.grasp_commander = Mock()
        player._action_server.is_preempt_requested.return_value = True
        def grasp(instance, _):
            instance.normal_rotation_stop.set()
            instance._check_reset_interrupt(True)
        with patch.object(flow.agent_hw.MultiHardwarePlayer, '_execute_cb', grasp):
            player._execute_cb(RunPolicyGoal(policy_name=flow.ROTATE))
        player.reset_hand.assert_called_once_with(enable_preempt=False)
        player._action_server.set_preempted.assert_called_once()
        player._request_guard_release.assert_not_called()

    def test_y_guard_takes_priority_over_automatic_reset(self):
        player = self.player()
        player.normal_rotation_stop.set()
        player._action_server.is_preempt_requested.return_value = True
        player.vision.latest_cube.return_value = cube(.081)
        with self.assertRaises(flow.RotationYGuardPreempted):
            player._check_reset_interrupt(True)
        player.reset_hand.assert_not_called()


if __name__ == '__main__':
    main()
