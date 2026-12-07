"""Exercise consecutive resets and edge interruption without hardware."""
from pathlib import Path
import math
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import isaacgym  # Must precede torch through agent_hw.
import numpy as np
import rospy
from geometry_msgs.msg import TransformStamped

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim/hardware"))
import agent_hw
import continuous_reset_flip_trial as continuous
from leap_hardware import leap_hand_utils as lhu
from middle_thumb_trial import HELD_MOTORS, RAD_PER_TICK


class CenteredResetSequenceTests(unittest.TestCase):
    def make_player(self, trigger_edge=False):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        order = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]
        inverse = [1, 0, 2, 3, 9, 8, 10, 11, 13, 12, 14, 15, 4, 5, 6, 7]
        lower, upper = lhu.LEAPsim_limits()
        state = {"ticks": np.full(16, 2048), "sent": [], "events": []}

        class Hand:
            real_to_sim_indices = order
            leap_dof_lower = lower[order]
            leap_dof_upper = upper[order]

            def sim_to_real(self, q):
                return q[inverse]

            def leap_position(self):
                return SimpleNamespace(position=state["ticks"] * RAD_PER_TICK)

        class Feedback:
            def begin_motion(self):
                pass

            def check_motion(self, target):
                pass

            def snapshot(self):
                return 1, 0., (state["ticks"] - 2048) * 360. / 4096.

            def wait_until_reached(self, target, sequence, interrupt):
                interrupt()

        class Publisher:
            def publish(self, message):
                ticks = np.trunc(np.asarray(message.position) / RAD_PER_TICK).astype(int)
                state["ticks"] = ticks
                state["sent"].append(ticks.copy())
                state["events"].append("command")
                if trigger_edge and len(state["sent"]) == 5:
                    player._on_reset_cube_pose(self.message(-.071, .03, 100.))

            @staticmethod
            def message(x, y, stamp):
                msg = TransformStamped()
                msg.header.frame_id = "world"
                msg.header.stamp = rospy.Time.from_sec(stamp)
                msg.transform.translation.x = x
                msg.transform.translation.y = y
                return msg

        player.leap_hw = Hand()
        player.real_to_sim_indices = order
        player.init_pose = np.zeros(16)
        player.smooth_move_time = .05
        player.control_hz = 20
        player.control_rate = SimpleNamespace(sleep=lambda: None)
        player.reset_feedback = Feedback()
        player._middle_thumb_command_pub = Publisher()
        player._action_server = SimpleNamespace(is_preempt_requested=lambda: False)
        player._monitor_reset_edge = False
        player._reset_edge_event = None
        player._reset_cube_sample = (-.055, .03, 100.)
        player._centered_return_raw = None
        player.disabled_fingers = []
        player.current_policy_name = "RESET_OBJECT_FLIP"
        player.grasp_commander = object()
        player._cube_avoidance_planner = lambda *args: SimpleNamespace(
            plan=lambda _start, goal, *args: [np.asarray(goal).copy()],
            segment_clear=lambda *args, **kwargs: True)
        player.rot_reset_pos = [-.0611, .0256]
        player.thumb_precontact_gap_mm = 17.5
        player.reset_cube_z = .0898
        player._log_action = lambda *args: None
        player.object_state_proxy = lambda: SimpleNamespace(pose=[-.055, .03, .08])

        def feedback():
            raw = state["ticks"] * RAD_PER_TICK
            return raw.copy(), (raw - 3.14159)[order]

        def start():
            raw, sim = feedback()
            return [-.055, .03, .08, 0., 0., 0., 1.], raw, sim

        def reset_hand():
            state["events"].append("reset_hand")
            state["ticks"] = np.full(16, 2048)
            player._centered_return_raw = None

        def recover():
            self.assertFalse(player._monitor_reset_edge)
            state["events"].append("edge_recovery")
            player._centered_return_raw = None

        player._middle_thumb_joint_feedback = feedback
        player._middle_thumb_trial_start = start
        player.reset_hand = reset_hand
        player.reset_object_aggressive = recover
        return player, state, Publisher.message

    def test_fixed_cube_height_is_used_again_after_edge_retry(self):
        player, state, _ = self.make_player()
        original_start = player._middle_thumb_trial_start
        observations = [[-.055, .03, .081, 0., 0., 0., 1.],
                        [-.054, .032, .096, 0., 0., .1, .995]]
        planned = []

        def start():
            _, raw, sim = original_start()
            return observations[len(planned)].copy(), raw, sim

        def plan(_commander, cube, _goal, start_sim, *args, **kwargs):
            planned.append(list(cube))
            if len(planned) == 1:
                return None
            return {"q": [start_sim.copy() for _ in range(7)], "yaw_start_deg": 0.,
                    "yaw_target_deg": 0., "max_ik_error_mm": 0., "thumb_side_world": "-Y"}

        player._middle_thumb_trial_start = start
        with patch.object(rospy, "is_shutdown", return_value=False), \
             patch.object(rospy, "get_time", return_value=100.), \
             patch.object(rospy, "get_param", return_value="unused"), \
             patch.object(rospy, "wait_for_message", side_effect=rospy.ROSException("no image")), \
             patch.object(agent_hw, "load_limits", return_value={i: (-180., 180.) for i in range(16)}), \
             patch.object(agent_hw, "centered_plan", side_effect=plan):
            player.reset_object_centered_main()
        self.assertEqual(len(planned), 2)
        for observed, actual in zip(observations, planned):
            self.assertEqual(actual[:2], observed[:2])
            self.assertEqual(actual[2], .0898)
            self.assertEqual(actual[3:], observed[3:])
        self.assertEqual(state["events"].count("edge_recovery"), 1)

    def test_full_flow_duration_hook_applies_to_preparation_and_reset_paths(self):
        player, state, _ = self.make_player()
        player._full_flow_motion_duration = Mock(return_value=.2)
        start = np.zeros(16)
        target = np.full(16, .1)
        issued = []
        player.leap_hw.command_joint_position = lambda position: issued.append((time.monotonic(), position.copy())) or True
        with patch.object(rospy, 'is_shutdown', return_value=False):
            player.move_hand_to_pose(start, target, total_time=1.5)
            raw, sim = player._middle_thumb_joint_feedback()
            player._middle_thumb_move(sim + .1, raw, total_time=1.5)
        self.assertEqual(player._full_flow_motion_duration.call_count, 2)
        self.assertEqual(len(issued), 5)
        self.assertEqual(len(state['sent']), 5)
        self.assertTrue(all(b[0] - a[0] >= .049 for a, b in zip(issued, issued[1:])))

    def test_cached_full_flow_path_is_reused_after_preparation(self):
        player, state, _ = self.make_player()
        _, sim = player._middle_thumb_joint_feedback()
        points = [sim.copy() for _ in range(7)]
        plan = {"q": points, "approach_path": [points[0]], "yaw_start_deg": 0.,
                "yaw_target_deg": 0., "max_ik_error_mm": 1., "thumb_side_world": "-Y"}
        player._full_flow_cached_middle = {"plan": plan}
        player._full_flow_validate_cached_start = Mock()
        player._full_flow_validate_middle_after = Mock()
        with patch.object(rospy, "is_shutdown", return_value=False), \
             patch.object(rospy, "get_time", return_value=100.), \
             patch.object(rospy, "get_param", return_value="unused"), \
             patch.object(rospy, "wait_for_message", side_effect=rospy.ROSException("no image")), \
             patch.object(agent_hw, "load_limits", return_value={i: (-180., 180.) for i in range(16)}), \
             patch.object(agent_hw, "centered_plan", side_effect=AssertionError("unexpected IK")) as solve:
            player.reset_object_centered_test(recover_edge=False)
        solve.assert_not_called()
        player._full_flow_validate_cached_start.assert_called_once()
        player._full_flow_validate_middle_after.assert_called_once()
        self.assertTrue(state["sent"])

    def test_reset_hand_variant_holds_passive_fingers_throughout_reset(self):
        player, state, _ = self.make_player()
        state['ticks'][HELD_MOTORS] = 2200
        _, sim = player._middle_thumb_joint_feedback()
        points = [sim.copy() for _ in range(7)]
        plan = {"q": points, "approach_path": [points[0]], "yaw_start_deg": 0.,
                "yaw_target_deg": 0., "max_ik_error_mm": 1., "thumb_side_world": "-Y",
                "passive_reset_hand": True}
        player._full_flow_cached_middle = {"kind": "four", "plan": plan}
        player._full_flow_validate_cached_start = Mock()
        player._full_flow_validate_middle_after = Mock()
        player._full_flow_four_clear = Mock(return_value=True)
        player._full_flow_four_preparation_clear = Mock(return_value=True)
        player._full_flow_check_four_motion = Mock()
        player._cube_avoidance_planner = lambda *args: SimpleNamespace(
            plan=lambda _start, goal, *args: [np.asarray(goal).copy()],
            segment_clear=lambda current, goal, held, iterations, extra: extra(current) if extra else True)
        player._report_centered_end = Mock()
        original_move = player._middle_thumb_move
        completed = []
        def move(*args, **kwargs):
            result = original_move(*args, **kwargs)
            completed.append(state['ticks'].copy())
            return result
        player._middle_thumb_move = move
        with patch.object(rospy, "is_shutdown", return_value=False), \
             patch.object(rospy, "get_param", return_value="unused"), \
             patch.object(agent_hw, "load_limits", return_value={i: (-180., 180.) for i in range(16)}):
            player.reset_object_centered_test(keep_avoidance=True, recover_edge=False)
        self.assertGreater(len(completed), 2)
        self.assertTrue(np.any(completed[0][HELD_MOTORS] != 2200))
        for row in completed[1:]:
            np.testing.assert_array_equal(row[HELD_MOTORS], completed[0][HELD_MOTORS])
        player._full_flow_four_clear.assert_called()
        player._full_flow_four_preparation_clear.assert_called()
        self.assertEqual(player._full_flow_check_four_motion.call_count, 7)

    def test_home_replan_keeps_already_prepared_passive_fingers(self):
        player, state, _ = self.make_player()
        state['ticks'][HELD_MOTORS] = 2200
        _, sim = player._middle_thumb_joint_feedback()
        points = [sim.copy() for _ in range(7)]
        plan = {"q": points, "approach_path": [points[0]], "yaw_start_deg": 0.,
                "yaw_target_deg": 0., "max_ik_error_mm": 1., "passive_reset_hand": True}
        player._full_flow_cached_middle = {"kind": "four", "plan": plan,
                                           "retain_prepared_fingers": True}
        player._full_flow_validate_cached_start = Mock()
        player._full_flow_validate_middle_after = Mock()
        player._full_flow_four_clear = Mock(return_value=True)
        player._full_flow_four_preparation_clear = Mock(return_value=True)
        player._full_flow_check_four_motion = Mock()
        player._cube_avoidance_planner = lambda *args: SimpleNamespace(
            plan=lambda _start, goal, *args: [np.asarray(goal).copy()],
            segment_clear=lambda current, goal, held, iterations, extra: extra(current) if extra else True)
        player._report_centered_end = Mock()
        with patch.object(rospy, "is_shutdown", return_value=False), \
             patch.object(rospy, "get_param", return_value="unused"), \
             patch.object(agent_hw, "load_limits", return_value={i: (-180., 180.) for i in range(16)}):
            player.reset_object_centered_test(keep_avoidance=True, recover_edge=False)
        self.assertTrue(state['sent'])
        for row in state['sent']:
            np.testing.assert_array_equal(row[HELD_MOTORS], np.full(len(HELD_MOTORS), 2200))

    def test_full_flow_keeps_avoidance_when_prepared_path_becomes_stale(self):
        player, state, _ = self.make_player()
        _, sim = player._middle_thumb_joint_feedback()
        points = [sim.copy() for _ in range(7)]
        plan = {"q": points, "approach_path": [points[0]], "yaw_start_deg": 0.,
                "yaw_target_deg": 0., "max_ik_error_mm": 1., "thumb_side_world": "-Y"}
        player._full_flow_cached_middle = {"plan": plan}
        player._full_flow_validate_cached_start = Mock()
        player._full_flow_validate_middle_after = Mock(side_effect=[continuous.ResetStartChanged(), None])
        with patch.object(rospy, "is_shutdown", return_value=False), \
             patch.object(rospy, "get_time", return_value=100.), \
             patch.object(rospy, "get_param", return_value="unused"), \
             patch.object(rospy, "wait_for_message", side_effect=rospy.ROSException("no image")), \
             patch.object(rospy, "logwarn"), \
             patch.object(agent_hw, "load_limits", return_value={i: (-180., 180.) for i in range(16)}):
            with self.assertRaises(continuous.ResetStartChanged):
                player.reset_object_centered_test(keep_avoidance=True, recover_edge=False)
            self.assertTrue(player._full_flow_cached_middle['preparation_complete'])
            held = state["ticks"][HELD_MOTORS].copy()
            self.assertIsNotNone(player._centered_return_raw)
            start = len(state["sent"])
            player.reset_object_centered_test(keep_avoidance=True, recover_edge=False)
        for command in state["sent"][start:]:
            np.testing.assert_array_equal(command[HELD_MOTORS], held)
        np.testing.assert_array_equal(state["ticks"][HELD_MOTORS], held)
        self.assertIsNotNone(player._centered_return_raw)

    def test_full_flow_checks_precontact_before_middle_finger_closes(self):
        player, _, _ = self.make_player()
        _, sim = player._middle_thumb_joint_feedback()
        points = [sim.copy() for _ in range(7)]
        plan = {"q": points, "approach_path": [points[0]], "yaw_start_deg": 0.,
                "yaw_target_deg": 0., "max_ik_error_mm": 1., "thumb_side_world": "-Y"}
        player._full_flow_cached_middle = {"plan": plan}
        player._full_flow_validate_cached_start = Mock()
        player._full_flow_validate_middle_after = Mock()
        player._full_flow_check_precontact = Mock(side_effect=continuous.ResetStartChanged())
        player._log_action = Mock()
        with patch.object(rospy, "is_shutdown", return_value=False), \
             patch.object(rospy, "get_param", return_value="unused"), \
             patch.object(agent_hw, "load_limits", return_value={i: (-180., 180.) for i in range(16)}):
            with self.assertRaises(continuous.ResetStartChanged):
                player.reset_object_centered_test(keep_avoidance=True, recover_edge=False)
        player._full_flow_check_precontact.assert_called_once_with(player._full_flow_cached_middle)
        messages = [call.args[0] for call in player._log_action.call_args_list]
        self.assertTrue(any("步骤 2/6" in message for message in messages))
        self.assertFalse(any("步骤 3/6" in message for message in messages))
        self.assertIsNotNone(player._centered_return_raw)

    def test_consecutive_resets_hold_avoidance_then_restore_for_next_action(self):
        player, state, _ = self.make_player()

        def plan(_commander, _cube, _goal, start, *args, **kwargs):
            targets = []
            for offset in (.1, .12, .14, .16, .18, .2, .1):
                q = start.copy()
                q[4:12] += offset
                targets.append(q)
            return {"q": targets, "yaw_start_deg": 0., "yaw_target_deg": 0.,
                    "max_ik_error_mm": 0., "thumb_side_world": "-Y"}

        with patch.object(rospy, "is_shutdown", return_value=False), \
             patch.object(rospy, "get_time", return_value=100.), \
             patch.object(rospy, "get_param", return_value="unused"), \
             patch.object(rospy, "wait_for_message", side_effect=rospy.ROSException("no image")), \
             patch.object(rospy, "logwarn"), \
             patch.object(agent_hw, "load_limits", return_value={i: (-180., 180.) for i in range(16)}), \
             patch.object(agent_hw, "centered_plan", side_effect=plan):
            player.reset_object_centered_main()
            held = state["ticks"][HELD_MOTORS].copy()
            self.assertFalse(np.all(held == 2048))
            first_length = len(state["sent"])
            player.reset_object_centered_main()
            self.assertEqual(state["events"].count("reset_hand"), 0)
            for command in state["sent"][first_length:]:
                np.testing.assert_array_equal(command[HELD_MOTORS], held)
            active = state["ticks"][[4, 5, 6, 7, 12, 13, 14, 15]].copy()
            original_held = np.rint(player._centered_return_raw[HELD_MOTORS] / RAD_PER_TICK).astype(int)

            def flip(initial, frames):
                np.testing.assert_array_equal(state["ticks"][HELD_MOTORS], original_held)
                np.testing.assert_array_equal(state["ticks"][[4, 5, 6, 7, 12, 13, 14, 15]], active)
                state["events"].append("fixed_flip")

            player._run_fixed_flip = flip
            player._action_result = object()
            player._action_server.set_succeeded = lambda result: state["events"].append("succeeded")
            with patch.object(agent_hw, "load_fixed_flip", return_value=([2048] * 16, [])):
                player._execute_cb(SimpleNamespace(policy_name="FLIP_OUT"))
            self.assertEqual(state["events"][-3:], ["fixed_flip", "reset_hand", "succeeded"])
            self.assertIsNone(player._centered_return_raw)

    def test_entering_edge_stops_reset_and_runs_recovery(self):
        player, state, message = self.make_player(trigger_edge=True)
        plan = {"q": [np.zeros(16) for _ in range(7)], "yaw_start_deg": 0.,
                "yaw_target_deg": 0., "max_ik_error_mm": 0., "thumb_side_world": "-Y"}
        with patch.object(rospy, "is_shutdown", return_value=False), \
             patch.object(rospy, "get_time", return_value=100.), \
             patch.object(rospy, "get_param", return_value="unused"), \
             patch.object(agent_hw, "load_limits", return_value={i: (-180., 180.) for i in range(16)}), \
             patch.object(agent_hw, "centered_plan", return_value=plan):
            self.assertFalse(player.reset_object_centered_main())
        self.assertEqual(state["events"][-2:], ["command", "edge_recovery"])
        self.assertEqual(len(state["sent"]), 6)  # Fifth motion command, then hold feedback.
        np.testing.assert_array_equal(state["sent"][-1], state["sent"][-2])
        self.assertFalse(player._monitor_reset_edge)

    def test_standalone_rejects_no_plan_and_runs_valid_plan_without_edge_recovery(self):
        for reachable in (False, True):
            with self.subTest(reachable=reachable):
                player, state, _ = self.make_player(trigger_edge=True)
                player._reset_cube_sample = (-.08, .075, 100.)
                player._action_result = object()
                player._action_server.set_succeeded = lambda result: state["events"].append("succeeded")
                player._action_server.set_aborted = lambda text: state["events"].append("aborted")
                player._create_tracking_recorder = lambda *args: None

                def plan(_commander, _cube, _goal, start, *args, **kwargs):
                    if not reachable:
                        return None
                    return {"q": [start.copy() for _ in range(7)], "yaw_start_deg": 0.,
                            "yaw_target_deg": 0., "max_ik_error_mm": 0., "thumb_side_world": "-Y"}

                with patch.object(rospy, "is_shutdown", return_value=False), \
                     patch.object(rospy, "get_time", return_value=100.), \
                     patch.object(rospy, "get_param", return_value="unused"), \
                     patch.object(rospy, "wait_for_message", side_effect=rospy.ROSException("no image")), \
                     patch.object(rospy, "loginfo"), patch.object(rospy, "logwarn"), \
                     patch.object(agent_hw, "load_limits", return_value={i: (-180., 180.) for i in range(16)}), \
                     patch.object(agent_hw, "centered_plan", side_effect=plan):
                    player.execute_cb(SimpleNamespace(policy_name="RESET_OBJECT_CENTERED_TEST"))

                self.assertNotIn("edge_recovery", state["events"])
                if reachable:
                    self.assertIn("succeeded", state["events"])
                    self.assertGreater(len(state["sent"]), 5)
                else:
                    self.assertEqual(state["events"], ["aborted"])
                    self.assertEqual(state["sent"], [])

    def test_only_fresh_edge_is_latched(self):
        player, _, message = self.make_player()
        player._monitor_reset_edge = True
        with patch.object(rospy, "is_shutdown", return_value=False), \
             patch.object(rospy, "get_time", return_value=100.), \
             patch.object(rospy, "logwarn_throttle"):
            player._on_reset_cube_pose(message(-.071, .03, 99.))
            player._check_reset_interrupt(True)  # An old image does not stop motion.
            player._on_reset_cube_pose(message(-.071, .03, 100.))
            player._on_reset_cube_pose(message(-.055, .03, 100.))
            with self.assertRaises(agent_hw.CubeReachedResetEdge):
                player._check_reset_interrupt(True)
        self.assertTrue(agent_hw.cube_in_reset_edge(-.07, 0.))
        self.assertTrue(agent_hw.cube_in_reset_edge(-.051, .051))
        self.assertTrue(agent_hw.cube_in_reset_edge(-.0351, .051))
        self.assertFalse(agent_hw.cube_in_reset_edge(-.035, .051))
        self.assertFalse(agent_hw.cube_in_reset_edge(-.06, .05))


if __name__ == "__main__":
    unittest.main()
