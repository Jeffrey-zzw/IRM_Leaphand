"""Verify the fixed two-finger trial without connecting to a hand or camera."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import isaacgym  # Must precede the agent's torch import.
import numpy as np
import rospy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "leapsim/hardware"))
import agent_hw
from leap_hardware import leap_hand_utils as lhu
from finger_clearance import ClearanceUnavailable
from middle_thumb_trial import (ACTIVE_MOTORS, FIXED_AVOIDANCE_TICKS, HELD_MOTORS,
                                RAD_PER_TICK)


class Hand:
    real_to_sim_indices = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]
    sim_to_real_indices = [1, 0, 2, 3, 9, 8, 10, 11, 13, 12, 14, 15, 4, 5, 6, 7]
    lo, hi = lhu.LEAPsim_limits()
    leap_dof_lower = lo[real_to_sim_indices]
    leap_dof_upper = hi[real_to_sim_indices]

    def sim_to_real(self, q):
        return q[self.sim_to_real_indices]


class CenteredTrialCameraTests(unittest.TestCase):
    def test_camera_loss_after_start_does_not_stop_fixed_trial(self):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        player.leap_hw = Hand()
        player.real_to_sim_indices = player.leap_hw.real_to_sim_indices
        player.init_pose = np.zeros(16)
        player.rot_reset_pos = [-.0525, .03]
        player.grasp_commander = object()
        player.smooth_move_time = 1.5
        player.thumb_precontact_gap_mm = 23.0
        player.disabled_fingers = []
        player._check_reset_interrupt = lambda enabled: None
        messages, commands, poses = [], [], []
        player._log_action = lambda message, *args: messages.append(message % args if args else message)
        initial_pose = [-.055, .035, .088, 0., 0., 0., 1.]
        initial_raw = np.full(16, 2048 * RAD_PER_TICK)
        initial_sim = (initial_raw - 3.14159)[player.real_to_sim_indices]
        player._middle_thumb_trial_start = lambda: (initial_pose, initial_raw, initial_sim)
        player._middle_thumb_joint_feedback = lambda: (initial_raw, initial_sim)
        player._middle_thumb_move = lambda goal, raw, **kwargs: commands.append((goal, kwargs))

        class Clearance:
            def select(self, q, targets, **kwargs):
                return q, [], {"食指": .01, "无名指": .01}

            def trajectory_clearance(self, q, targets, **kwargs):
                return {"食指": .01, "无名指": .01}

        player._centered_clearance = Clearance()
        plan = {"q": [initial_sim.copy() for _ in range(7)], "yaw_start_deg": -10.,
                "yaw_target_deg": 0., "max_ik_error_mm": 6.7, "normal": [1, 0, 0],
                "thumb_side_world": "-Y", "clockwise_over_five": True}

        def plan_from_snapshot(commander, cube, *args, **kwargs):
            poses.append(list(cube))
            self.assertAlmostEqual(kwargs["thumb_precontact_gap"], .023)
            return [plan]

        limits = {i: (-180., 180.) for i in range(16)}
        with patch.object(agent_hw, "centered_plan", side_effect=plan_from_snapshot), \
             patch.object(agent_hw, "load_limits", return_value=limits), \
             patch.object(rospy, "get_param", return_value="unused"), \
             patch.object(rospy, "wait_for_message", side_effect=rospy.ROSException("lost")) as camera:
            player.reset_object_centered_test()

        self.assertEqual(camera.call_count, 1)  # Optional final observation only.
        self.assertEqual(poses, [initial_pose, initial_pose])
        self.assertEqual(len(commands), 11)  # reset, avoid, 7 points, and both returns
        self.assertTrue(any("Y 方向未找到 4 mm" in message for message in messages))
        target, kwargs = commands[1]
        command = agent_hw.middle_thumb_raw_target(target, player.leap_hw, initial_raw, ACTIVE_MOTORS)
        for motor_id, ticks in FIXED_AVOIDANCE_TICKS.items():
            self.assertEqual(int(command[motor_id] / RAD_PER_TICK), ticks)
        self.assertTrue(any("无法确认最终位置和角度" in message for message in messages))

        commands.clear()
        with patch.object(agent_hw, "centered_plan", side_effect=plan_from_snapshot), \
             patch.object(agent_hw, "load_limits", return_value=limits), \
             patch.object(rospy, "get_param", return_value="unused"), \
             patch.object(rospy, "wait_for_message", side_effect=rospy.ROSException("lost")):
            player.reset_object_centered_test(hand_already_reset=True)
        self.assertEqual(len(commands), 10)  # The mainline already ran reset_hand.
        self.assertEqual(commands[0][1]["held_motors"].tolist(), ACTIVE_MOTORS.tolist())

    def test_searched_avoidance_is_sent_before_active_fingers(self):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        player.leap_hw = Hand()
        player.real_to_sim_indices = player.leap_hw.real_to_sim_indices
        player.init_pose = np.zeros(16)
        player.rot_reset_pos = [-.0525, .03]
        player.grasp_commander = object()
        player.smooth_move_time = 1.5
        player.thumb_precontact_gap_mm = 17.5
        player.disabled_fingers = []
        player._check_reset_interrupt = lambda enabled: None
        player._log_action = lambda *args: None
        raw = np.full(16, 2048 * RAD_PER_TICK)
        state = {"raw": raw.copy()}
        start = (raw - 3.14159)[player.real_to_sim_indices]
        player._middle_thumb_trial_start = lambda: ([-.055, .035, .088, 0., 0., 0., 1.], raw.copy(), start)
        player._middle_thumb_joint_feedback = lambda: (state["raw"].copy(),
            (state["raw"] - 3.14159)[player.real_to_sim_indices])
        commands = []

        def move(goal, original, **kwargs):
            command = agent_hw.middle_thumb_raw_target(goal, player.leap_hw, original,
                                                       kwargs.get("held_motors", HELD_MOTORS))
            state["raw"] = np.trunc(command / RAD_PER_TICK) * RAD_PER_TICK
            commands.append((state["raw"].copy(), kwargs))

        player._middle_thumb_move = move
        blocked_above = FIXED_AVOIDANCE_TICKS[1] * RAD_PER_TICK - 3.14159 - .05

        class Clearance:
            def select(self, q, targets, allow_move, **kwargs):
                if q[0] > blocked_above:
                    if not allow_move:
                        raise ClearanceUnavailable("食指阻挡")
                    adjusted = q.copy()
                    adjusted[0] -= .15
                    return adjusted, ["食指"], {"食指": .01, "无名指": .01}
                return q, [], {"食指": .01, "无名指": .01}

            def trajectory_clearance(self, q, targets, **kwargs):
                return {"食指": .01, "无名指": .01}

        player._centered_clearance = Clearance()
        plan = {"q": [start.copy() for _ in range(7)], "yaw_start_deg": -10.,
                "yaw_target_deg": 0., "max_ik_error_mm": .1, "normal": [1, 0, 0], "priority": 0,
                "thumb_side_world": "-X"}
        with patch.object(agent_hw, "centered_plan", return_value=[plan]), \
             patch.object(agent_hw, "load_limits", return_value={i: (-180., 180.) for i in range(16)}), \
             patch.object(rospy, "get_param", return_value="unused"), \
             patch.object(rospy, "wait_for_message", side_effect=rospy.ROSException("lost")):
            player.reset_object_centered_test()

        self.assertEqual(len(commands), 11)
        # The second move is passive-finger avoidance; the searched index
        # target must be applied before the third move starts the approach.
        self.assertEqual(commands[1][1]["held_motors"].tolist(), ACTIVE_MOTORS.tolist())
        self.assertLess(commands[1][0][1] / RAD_PER_TICK, FIXED_AVOIDANCE_TICKS[1] - 50)

    def test_missing_initial_camera_does_not_request_emergency_release(self):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        player.current_policy_name = "RESET_OBJECT_CENTERED_TEST"
        player.rot_reset_pos = [-.0525, .03]
        player._middle_thumb_command_pub = SimpleNamespace(get_num_connections=lambda: 1)
        player._check_reset_interrupt = lambda enabled: None
        player._log_action = lambda *args: None
        player._create_tracking_recorder = lambda *args: None
        errors = []
        player._action_server = SimpleNamespace(set_aborted=lambda text: errors.append(text))
        player._abort_reset = lambda exc: self.fail("camera absence should not release torque")
        package = str(Path(__file__).resolve().parents[2] / "leap_task_B")
        goal = SimpleNamespace(policy_name="RESET_OBJECT_CENTERED_TEST")
        with patch.object(agent_hw.rospkg, "RosPack", return_value=SimpleNamespace(get_path=lambda name: package)), \
             patch.object(rospy, "wait_for_message", side_effect=rospy.ROSException("lost")):
            player.execute_cb(goal)
        self.assertEqual(len(errors), 1)
        self.assertIn("方块当前不可见", errors[0])

    def test_no_allowed_face_rejects_before_moving(self):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        player.leap_hw = Hand()
        player.real_to_sim_indices = player.leap_hw.real_to_sim_indices
        player.init_pose = np.zeros(16)
        player.rot_reset_pos = [-.0525, .03]
        player.thumb_precontact_gap_mm = 17.5
        player.grasp_commander = object()
        player._centered_clearance = object()
        player._check_reset_interrupt = lambda enabled: None
        player._log_action = lambda *args: None
        raw = np.full(16, 2048 * RAD_PER_TICK)
        start = (raw - 3.14159)[player.real_to_sim_indices]
        player._middle_thumb_trial_start = lambda: ([-.055, .035, .088, 0., 0., 0., 1.], raw, start)
        player._middle_thumb_move = lambda *args, **kwargs: self.fail("must not move without an allowed face")
        with patch.object(agent_hw, "centered_plan", return_value=[]), \
             patch.object(agent_hw, "load_limits", return_value={i: (-180., 180.) for i in range(16)}), \
             patch.object(rospy, "get_param", return_value="unused"):
            with self.assertRaisesRegex(agent_hw.CenteredPlanUnreachable, "无法求出有效的双指目标"):
                player.reset_object_centered_test()

    def test_changed_check_point_requires_agent_restart(self):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        player.current_policy_name = "RESET_OBJECT_CENTERED_FIXED_FLIP"
        player.rot_reset_pos = [-.0525, .03]
        player.object_center_pose = np.array([-.06, .03, .084, 0., 0., 0., 1.])
        package = str(Path(__file__).resolve().parents[2] / "leap_task_B")
        with patch.object(agent_hw.rospkg, "RosPack", return_value=SimpleNamespace(get_path=lambda name: package)):
            with self.assertRaisesRegex(agent_hw.ResetTrackingError, "检查点配置已变化"):
                player._middle_thumb_trial_start()


if __name__ == "__main__":
    unittest.main()
