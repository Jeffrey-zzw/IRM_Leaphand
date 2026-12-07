"""Offline tests for automatic start-face detection and the fixed sequence."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import taskB_highlevel
from leap_task_B.taskB_utils import DESIRED_YAW_DICT, TaskBOfflineMode, TaskBState


class InitialFaceTests(unittest.TestCase):
    def test_detection_requires_one_stable_upward_face(self):
        player = object.__new__(taskB_highlevel.TaskBHighLevel)
        scans = [set(), {"B"}, {"A", "B"}, {"B"}, {"B"}, {"B"}]
        calls = []

        def is_up(face):
            scan = scans[len(calls) // 6]
            calls.append(face)
            return face in scan

        player._check_face_upwards = is_up
        rate = SimpleNamespace(sleep=lambda: None)
        with patch.object(taskB_highlevel.rospy, "Rate", return_value=rate), \
             patch.object(taskB_highlevel.rospy, "is_shutdown", return_value=False), \
             patch.object(taskB_highlevel.rospy, "loginfo"), \
             patch.object(taskB_highlevel.rospy, "loginfo_throttle"):
            self.assertEqual(player._wait_for_initial_face(), "B")
        self.assertEqual(len(calls), 6 * len(scans))

    def test_fixed_sequence_starts_from_any_face_and_stays_reachable(self):
        cycle = ["A", "B", "C", "D", "E", "F", "E", "D", "C", "B"]
        for initial in "ABCDEF":
            player = object.__new__(taskB_highlevel.TaskBHighLevel)
            player.info = SimpleNamespace(current_face="A", current_state=None)
            player._wait_for_initial_face = lambda: initial
            transitions = []

            def execute(target):
                current = player.info.current_face
                transitions.append((current, target))
                self.assertIsNotNone(DESIRED_YAW_DICT[current][target])
                player.info.current_state = TaskBState.DONE
                return True

            player.execute_new_face = execute
            player.main_offline_test(mode=TaskBOfflineMode.FIXED)
            self.assertEqual(len(transitions), 99)
            index = cycle.index(initial)
            expected = [cycle[(index + step) % len(cycle)] for step in range(1, 100)]
            self.assertEqual([target for _, target in transitions], expected)
            self.assertEqual(transitions[0][0], initial)

    def test_no_action_if_detection_is_interrupted(self):
        player = object.__new__(taskB_highlevel.TaskBHighLevel)
        player._wait_for_initial_face = lambda: None
        player.execute_new_face = lambda _: self.fail("must not issue a goal")
        player.main_offline_test(mode=TaskBOfflineMode.FIXED)


if __name__ == "__main__":
    unittest.main()
