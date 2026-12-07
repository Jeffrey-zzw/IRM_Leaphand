"""Check the rotation-only guard lifecycle without running the real hand."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import isaacgym  # Must precede the agent's torch import.

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "leap_sim/leapsim/hardware"))
import agent_hw


class RotationHeightGuardTest(unittest.TestCase):
    def make_player(self, policy):
        player = object.__new__(agent_hw.MultiHardwarePlayer)
        player.current_policy_name = policy
        player._rotation_height_guard_enabled = False
        player._create_tracking_recorder = lambda *args: None
        return player

    def test_only_rotation_policy_deployment_activates_guard(self):
        for policy in ("ROT_CW", "ROT_CCW", "FLIP_IN", "FLIP_OUT"):
            with self.subTest(policy=policy):
                player = self.make_player(policy)
                events = []

                def set_guard(enabled):
                    player._rotation_height_guard_enabled = enabled
                    events.append(("guard", enabled))

                def deploy(_recorder):
                    events.append(("deploy", player._rotation_height_guard_enabled))

                player._set_rotation_height_guard = set_guard
                player._deploy_current_policy = deploy
                player.deploy_current_policy()
                if policy.startswith("ROT_"):
                    self.assertEqual(events, [("guard", True), ("deploy", True), ("guard", False)])
                else:
                    self.assertEqual(events, [("deploy", False)])

    def test_rotation_error_disables_guard(self):
        player = self.make_player("ROT_CW")
        events = []
        player._set_rotation_height_guard = lambda enabled: events.append(enabled)
        player._deploy_current_policy = MagicMock(side_effect=RuntimeError("rotation failed"))
        with self.assertRaisesRegex(RuntimeError, "rotation failed"):
            player.deploy_current_policy()
        self.assertEqual(events, [True, False])

    def test_rotation_grasp_precedes_guard_activation(self):
        player = self.make_player("ROT_CW")
        events = []
        player._log_action = lambda *args: None
        player._restore_centered_avoidance = lambda: None
        player.set_run_rl_policy = lambda: None
        player.switch_to_policy = lambda policy: None
        player.rot_fingertip_radius = .01
        player.grasp_commander = SimpleNamespace(set_fingertip_radius=lambda radius: None,
                                                 reset_fingertip_radius=lambda: None)
        player.grasp_object = lambda: events.append(("grasp", player._rotation_height_guard_enabled))

        def set_guard(enabled):
            player._rotation_height_guard_enabled = enabled
            events.append(("guard", enabled))

        player._set_rotation_height_guard = set_guard
        player._deploy_current_policy = lambda recorder: events.append(("deploy", player._rotation_height_guard_enabled))
        player._execute_cb(SimpleNamespace(policy_name="ROT_CW"))
        self.assertEqual(events, [("grasp", False), ("guard", True),
                                  ("deploy", True), ("guard", False)])

    def test_preempt_disables_guard_before_reset_hand(self):
        player = self.make_player("ROT_CW")
        player._rotation_height_guard_enabled = True
        events = []
        player._set_rotation_height_guard = lambda enabled: events.append(("guard", enabled))
        player.reset_hand = lambda enable_preempt: events.append(("reset", enable_preempt))
        player.preempt_cb()
        self.assertEqual(events, [("guard", False), ("reset", False)])

    def test_preempt_does_not_reset_when_disarm_fails(self):
        player = self.make_player("ROT_CW")
        player._rotation_height_guard_enabled = True
        player._set_rotation_height_guard = MagicMock(side_effect=RuntimeError("service unavailable"))
        player.reset_hand = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "service unavailable"):
            player.preempt_cb()
        player.reset_hand.assert_not_called()

    def test_shutdown_disarms_only_if_rotation_guard_is_enabled(self):
        player = self.make_player("ROT_CW")
        player._set_rotation_height_guard = MagicMock()
        player._shutdown_rotation_height_guard()
        player._set_rotation_height_guard.assert_not_called()
        player._rotation_height_guard_enabled = True
        player._shutdown_rotation_height_guard()
        player._set_rotation_height_guard.assert_called_once_with(False)

    def test_activation_failure_never_runs_rotation(self):
        player = self.make_player("ROT_CW")
        player._rotation_height_guard_proxy = MagicMock(side_effect=[
            SimpleNamespace(success=False, message="unavailable"),
            SimpleNamespace(success=True, message="disabled")])
        player._deploy_current_policy = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "无法启用旋转高度保护"):
            player.deploy_current_policy()
        player._deploy_current_policy.assert_not_called()
        self.assertEqual([c.args[0] for c in player._rotation_height_guard_proxy.call_args_list], [True, False])

    def test_failed_disarm_requests_torque_release(self):
        player = self.make_player("ROT_CW")
        player._rotation_height_guard_proxy = MagicMock(side_effect=[
            SimpleNamespace(success=True, message="enabled"),
            SimpleNamespace(success=False, message="unavailable")])
        player._deploy_current_policy = MagicMock()
        player._request_guard_release = MagicMock(return_value=(True, "released"))
        with patch.object(agent_hw.rospy, "logerr"):
            with self.assertRaisesRegex(RuntimeError, "无法关闭旋转高度保护"):
                player.deploy_current_policy()
        player._request_guard_release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
