"""Exercise mainline routing without connecting to the hand or ROS master."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import isaacgym  # Must precede the agent's torch import.
import numpy as np
import yaml
from actionlib_msgs.msg import GoalStatus

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "leap_sim/leapsim/hardware"))
sys.path.insert(0, str(ROOT / "leap_task_B/scripts"))
import agent_hw
import taskB_highlevel
from leap_task_B.taskB_utils import TaskBState


class MainlineRoutingTests(unittest.TestCase):
    def test_config_uses_same_position_and_7_5mm_tolerance(self):
        with (ROOT / "leap_task_B/config/taskB_XL.yaml").open() as stream:
            config = yaml.safe_load(stream)
        self.assertEqual(config["object_center_pos"][:2], [-.0525, .03])
        self.assertEqual(config["reset_object_pos"]["rot"], config["object_center_pos"])
        self.assertEqual(config["reset_object_pos"]["flip"], config["object_center_pos"])
        self.assertEqual(config["tolerance"]["xy"], .0075)

    def test_centered_main_preserves_edge_threshold_and_order(self):
        for position, is_edge in (((-.070, 0.), True), ((-.0351, .051), True),
                                  ((-.035, .051), False), ((-.060, .050), False)):
            player = object.__new__(agent_hw.MultiHardwarePlayer)
            events = []
            player._log_action = lambda *args: None
            player._check_reset_interrupt = lambda enabled: None
            player.reset_hand = lambda: events.append("reset_hand")
            player.object_state_proxy = lambda: SimpleNamespace(pose=[*position, 0., 0., 0., 0., 1.])
            player.reset_object_aggressive = lambda: events.append("edge")
            player._reset_object_centered_test = lambda hand_already_reset=False, keep_avoidance=False: events.append(
                ("centered", hand_already_reset, keep_avoidance))
            player.reset_object_centered_main()
            self.assertEqual(events, ["reset_hand"] + (["edge"] if is_edge else []) + [("centered", True, True)])

    def test_reset_aliases_and_original_actions_dispatch(self):
        for name, expected in (("RESET_OBJECT", ["centered", "succeeded"]),
                               ("RESET_OBJECT_ROT", ["centered", "succeeded"]),
                               ("RESET_OBJECT_FLIP", ["centered", "succeeded"]),
                               ("RESET_OBJECT_AGGRESSIVE", ["model", "edge", "succeeded"]),
                               ("RESET_HAND", ["model", "reset_hand", "succeeded"])):
            player = object.__new__(agent_hw.MultiHardwarePlayer)
            events = []
            player._log_action = lambda *args: None
            player._action_result = object()
            player._action_server = SimpleNamespace(set_succeeded=lambda result: events.append("succeeded"))
            player.set_run_model_based_policy = lambda: events.append("model")
            player.reset_hand = lambda: events.append("reset_hand")
            player.reset_object_aggressive = lambda: events.append("edge")
            player.reset_object_centered_main = lambda: events.append("centered")
            player._execute_cb(SimpleNamespace(policy_name=name))
            self.assertEqual(events, expected, name)

    def test_rotation_requests_use_clockwise_network(self):
        for name in ("ROT_CW", "ROT_CCW"):
            player = object.__new__(agent_hw.MultiHardwarePlayer)
            events = []
            player._log_action = lambda *args: None
            player.set_run_rl_policy = lambda: events.append("rl")
            player.switch_to_policy = lambda policy: events.append(policy)
            player.grasp_commander = SimpleNamespace(set_fingertip_radius=lambda radius: events.append("radius"),
                                                      reset_fingertip_radius=lambda: events.append("radius_reset"))
            player.rot_fingertip_radius = .01
            player.grasp_object = lambda: events.append("grasp")
            player.deploy_current_policy = lambda: events.append("deploy")
            player._execute_cb(SimpleNamespace(policy_name=name))
            self.assertEqual(events, ["rl", "ROT_CW", "radius", "grasp", "radius_reset", "deploy"])
            self.assertEqual(player.current_policy_name, "ROT_CW")

    def test_highlevel_rotates_clockwise_and_cancels_when_target_reached(self):
        for current, desired in ((0., np.pi / 2), (np.pi / 2, 0.)):
            player = object.__new__(taskB_highlevel.TaskBHighLevel)
            state = {"yaw": current, "checks": 0}
            events = []
            player.info = SimpleNamespace(current_face="A", target_face="B", desired_yaw=desired,
                                          tolerance_yaw=.2,
                                          object_local_pose=SimpleNamespace(yaw=lambda: state["yaw"]))
            player.call_reset_hand = lambda: events.append("reset_hand")
            player._check_target_reachable = lambda: True
            player._check_current_visible = lambda: True
            player._check_face_upwards = lambda face: True
            player._prepare_rotation = lambda: True
            player.fsm_rate = SimpleNamespace(sleep=lambda: None)

            def check_timeout():
                state["checks"] += 1
                if state["checks"] > 8:
                    self.fail("state machine did not finish")
                return False

            def send_goal(goal):
                events.append(goal.policy_name)
                state["yaw"] = desired

            def stop_after_rotation():
                player.info.current_state = TaskBState.ERROR
                return False

            player._check_timeout = check_timeout
            player._prepare_flip = stop_after_rotation
            player._action_client = SimpleNamespace(send_goal=send_goal,
                                                     cancel_goal=lambda: events.append("cancel"))
            with patch.object(taskB_highlevel.rospy, "get_time", return_value=100.), \
                 patch.object(taskB_highlevel.rospy, "logdebug_throttle"):
                player.execute_current_face()
            self.assertEqual(events, ["reset_hand", "ROT_CW", "cancel"])

    def test_startup_restores_only_clockwise_rotation_network(self):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        player.package_paths = {"leap_sim": str(ROOT / "leap_sim")}
        player.control_hz = 20
        player.get_dof_limits = lambda: None
        with patch.object(agent_hw.rospy, "get_param", side_effect=lambda name, default=None: default), \
             patch.object(agent_hw.rospy, "Publisher", return_value=object()), \
             patch.object(agent_hw, "restore", side_effect=lambda config, path: (object(), {})) as restore:
            player.load_and_initialize_agent_config()
        self.assertEqual(restore.call_count, 1)
        self.assertIsNotNone(player.policy_name_to_player_map["ROT_CW"])
        self.assertIsNone(player.policy_name_to_player_map["ROT_CCW"])
        self.assertIsNone(player.policy_name_to_player_map["FLIP_OUT"])

    def test_flip_out_replays_once_then_resets_before_success(self):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        events = []
        player._log_action = lambda *args: None
        player._action_result = object()
        player._action_server = SimpleNamespace(set_succeeded=lambda result: events.append("succeeded"))
        player._run_fixed_flip = lambda initial, frames: events.append(("fixed", initial, frames))
        player.reset_hand = lambda: events.append("reset_hand")
        player.switch_to_policy = lambda name: self.fail("fixed flip must not use a neural policy")
        initial, frames = [2048] * 16, [(0., [2048] * 16)]
        with patch.object(agent_hw.rospy, "get_param", return_value="unused"), \
             patch.object(agent_hw, "load_limits", return_value={}), \
             patch.object(agent_hw, "load_fixed_flip", return_value=(initial, frames)):
            player._execute_cb(SimpleNamespace(policy_name="FLIP_OUT"))
        self.assertEqual(events, [("fixed", initial, frames), "reset_hand", "succeeded"])

    def test_fixed_flip_waits_for_completion_then_checks_or_retries(self):
        player = object.__new__(taskB_highlevel.TaskBHighLevel)
        player.info = SimpleNamespace(current_state=TaskBState.FLIP_OUT, current_face="A", target_face="B")
        player._action_client = SimpleNamespace(get_state=lambda: GoalStatus.ACTIVE)
        player._check_face_upwards = lambda face: self.fail("must wait until fixed flip finishes")
        player._update_fixed_flip()
        self.assertEqual(player.info.current_state, TaskBState.FLIP_OUT)

        player._action_client = SimpleNamespace(get_state=lambda: GoalStatus.SUCCEEDED)
        player._check_face_upwards = lambda face: face == "B"
        player._update_fixed_flip()
        self.assertEqual(player.info.current_state, TaskBState.DONE)

        player.info.current_state = TaskBState.FLIP_OUT
        player._check_face_upwards = lambda face: face == "A"
        player._update_fixed_flip()
        self.assertEqual(player.info.current_state, TaskBState.BEFORE_ROTATE)

        player.info.current_state = TaskBState.FLIP_OUT
        player._action_client = SimpleNamespace(get_state=lambda: GoalStatus.ABORTED,
                                                get_goal_status_text=lambda: "failure")
        player._update_fixed_flip()
        self.assertEqual(player.info.current_state, TaskBState.ERROR)

    def test_checks_use_the_configured_xy_tolerance(self):
        player = object.__new__(taskB_highlevel.TaskBHighLevel)
        pose = SimpleNamespace(xy=lambda: np.array([.0075, 0.]), yaw=lambda: 0.)
        player.info = SimpleNamespace(object_local_pose=pose, tolerance_xy=.0075,
                                      tolerance_yaw=.2, desired_yaw=0.)
        player.object_center_pos = np.zeros(3)
        player._check_current_visible = lambda: True
        self.assertTrue(player._check_rotate_start_condition())
        self.assertTrue(player._check_flip_start_condition())
        pose.xy = lambda: np.array([.0076, 0.])
        self.assertFalse(player._check_rotate_start_condition())
        self.assertFalse(player._check_flip_start_condition())


if __name__ == "__main__":
    unittest.main()
