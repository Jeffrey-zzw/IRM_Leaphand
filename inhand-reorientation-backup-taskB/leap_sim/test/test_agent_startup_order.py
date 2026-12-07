#!/usr/bin/env python3
"""Exercise action-server startup with a simulated hand and a ROS master.

The test action names are unique, and no real hand or serial port is opened.
"""

import os
from pathlib import Path
import sys
import threading
import unittest
from unittest import mock

import actionlib
from actionlib_msgs.msg import GoalStatus
import rosgraph
import rospy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim" / "hardware"))
import agent_hw
from leap_task_B.msg import RunPolicyAction, RunPolicyActionResult, RunPolicyGoal


class StartupOrderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not rosgraph.is_master_online():
            raise unittest.SkipTest("ROS master required for the action-client startup test")
        rospy.init_node("inhand_agent_startup_test", anonymous=True, disable_signals=True)

    @classmethod
    def tearDownClass(cls):
        rospy.signal_shutdown("startup tests finished")

    @staticmethod
    def config(player):
        player.flip_stop_detect_threshold = 0.01

    def make_param_getter(self, action_name):
        original = rospy.get_param

        def get_param(name, default=None):
            if name == "action_name":
                return action_name
            if name == "~require_guarded_hand":
                return False
            return original(name, default)

        return get_param

    def test_task_waits_until_hand_initialization_finishes(self):
        action_name = "/inhand_startup_test_{}".format(os.getpid())
        waiting = threading.Event()
        allow_finish = threading.Event()
        received = threading.Event()
        result = {}

        def fake_hardware(player):
            waiting.set()
            if not allow_finish.wait(5):
                raise RuntimeError("test hand initialization timed out")
            player.leap_hw = object()
            player.object_state_proxy = object()

        def fake_execute(player, goal):
            if not hasattr(player, "leap_hw"):
                raise AssertionError("action executed before hand initialization")
            result["policy"] = goal.policy_name
            received.set()
            player._action_server.set_succeeded(RunPolicyActionResult())

        def build_player():
            try:
                result["player"] = agent_hw.MultiHardwarePlayer()
            except Exception as exc:
                result["error"] = exc

        with mock.patch.object(agent_hw.rospy, "init_node"), \
             mock.patch.object(agent_hw.rospy, "get_param", side_effect=self.make_param_getter(action_name)), \
             mock.patch.object(agent_hw.MultiHardwarePlayer, "load_and_initialize_agent_config", self.config), \
             mock.patch.object(agent_hw.MultiHardwarePlayer, "initialize_hardware", fake_hardware), \
             mock.patch.object(agent_hw.MultiHardwarePlayer, "_execute_cb", fake_execute), \
             mock.patch.object(agent_hw, "LeapGraspCommander"), \
             mock.patch.object(agent_hw, "FlipStopDetector"):
            worker = threading.Thread(target=build_player, daemon=True)
            worker.start()
            try:
                self.assertTrue(waiting.wait(3), "simulated hand did not enter initialization")
                client = actionlib.SimpleActionClient(action_name, RunPolicyAction)
                self.assertFalse(client.wait_for_server(rospy.Duration(0.5)),
                                 "task server became available before the hand")
                allow_finish.set()
                worker.join(3)
                self.assertFalse(worker.is_alive())
                self.assertNotIn("error", result)
                self.assertTrue(client.wait_for_server(rospy.Duration(3)))
                client.send_goal(RunPolicyGoal(policy_name="RESET_HAND"))
                self.assertTrue(client.wait_for_result(rospy.Duration(3)))
                self.assertTrue(received.is_set())
                self.assertEqual(result["policy"], "RESET_HAND")
                self.assertEqual(client.get_state(), GoalStatus.SUCCEEDED)
            finally:
                allow_finish.set()
                worker.join(3)
                if "player" in result:
                    result["player"]._action_server.action_server.stop()

    def test_failed_hand_initialization_never_starts_action_server(self):
        action_name = "/inhand_startup_failure_test_{}".format(os.getpid())

        def fail_hardware(_player):
            raise RuntimeError("simulated hand startup failure")

        with mock.patch.object(agent_hw.rospy, "init_node"), \
             mock.patch.object(agent_hw.rospy, "get_param", side_effect=self.make_param_getter(action_name)), \
             mock.patch.object(agent_hw.MultiHardwarePlayer, "load_and_initialize_agent_config", self.config), \
             mock.patch.object(agent_hw.MultiHardwarePlayer, "initialize_hardware", fail_hardware), \
             mock.patch.object(agent_hw, "LeapGraspCommander"), \
             mock.patch.object(agent_hw, "FlipStopDetector"):
            with self.assertRaisesRegex(RuntimeError, "simulated hand"):
                agent_hw.MultiHardwarePlayer()
            client = actionlib.SimpleActionClient(action_name, RunPolicyAction)
            self.assertFalse(client.wait_for_server(rospy.Duration(0.5)))


if __name__ == "__main__":
    unittest.main()
