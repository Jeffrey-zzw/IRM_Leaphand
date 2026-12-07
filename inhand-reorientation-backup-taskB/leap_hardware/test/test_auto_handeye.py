#!/usr/bin/env python3
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import rospy
from geometry_msgs.msg import TransformStamped
from transforms3d.euler import euler2mat
from transforms3d.quaternions import mat2quat

from leap_hardware.auto_handeye import (MOTOR_IDS, SCALE, evaluate_validation,
                                         interpolate_ticks, load_plan)
from leap_hardware.guarded_ft import GuardError


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("auto_handeye_script", ROOT / "scripts/auto_handeye_id0.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def message(matrix):
    result = TransformStamped()
    t = result.transform.translation
    t.x, t.y, t.z = matrix[:3, 3]
    q = result.transform.rotation
    q.w, q.x, q.y, q.z = mat2quat(matrix[:3, :3])
    return result


def make_pose(angles, translation):
    result = np.eye(4)
    result[:3, :3] = euler2mat(*angles)
    result[:3, 3] = translation
    return result


class AutoHandeyeTest(unittest.TestCase):
    def test_plan_and_interpolation_remain_single_turn(self):
        plan = load_plan(ROOT / "config/auto_handeye_id0_poses.json")
        self.assertGreaterEqual(sum(p["group"] == "fit" for p in plan["poses"]), 10)
        self.assertGreaterEqual(sum(p["group"] == "validation" for p in plan["poses"]), 3)
        first, last = plan["poses"][0]["ticks"], plan["poses"][-1]["ticks"]
        path = interpolate_ticks(first, last, 8.0)
        self.assertEqual(path[-1], last)
        for previous, following in zip([first] + path, path):
            for before, after in zip(previous, following):
                # Integer rounding can add one encoder tick to a step.
                self.assertLessEqual(abs(after - before) * SCALE, 8.0 + SCALE)
                self.assertLessEqual(0, after)
                self.assertLessEqual(after, 4095)

    def test_plan_accepts_previous_working_range_but_rejects_invalid_encoder(self):
        with (ROOT / "config/auto_handeye_id0_poses.json").open() as stream:
            plan = json.load(stream)
        plan["poses"][0]["ticks"][0] = 4095
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(plan))
            self.assertEqual(load_plan(path)["poses"][0]["ticks"][0], 4095)
            plan["poses"][0]["ticks"][0] = 4096
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "Invalid encoder target"):
                load_plan(path)

    def test_finger_guard_uses_motor_settings_not_old_working_range(self):
        guard = script.FingerGuard.__new__(script.FingerGuard)
        guard.config = {motor_id: (0, 0, 0x10) for motor_id in MOTOR_IDS}
        # The previous -23.9° threshold rejected this -23.90625° feedback.
        guard._check_position(10, 1776, "feedback")
        guard._check_position(8, 4095, "target")
        with self.assertRaisesRegex(GuardError, "not single-revolution"):
            guard._check_position(8, 4096)
        guard.config[8] = (1000, 3000, 0x10)
        with self.assertRaisesRegex(GuardError, "outside motor limit"):
            guard._check_position(8, 999)

    def test_validation_uses_fitting_mount_not_validation_mean(self):
        camera = make_pose((0.1, -0.3, 0.2), (0.02, -0.04, 0.4))
        mount = make_pose((0.3, 0.1, -0.1), (0.01, 0.02, 0.03))
        shifted = mount.copy()
        shifted[:3, 3] += [0.010, 0, 0]
        def sample(robot, tag_mount):
            return {"robot": message(robot),
                    "optical": message(np.linalg.inv(camera) @ np.linalg.inv(robot) @ tag_mount)}
        robots = [make_pose((i * 0.13, -i * 0.05, i * 0.07), (0.01 * i, 0, 0))
                  for i in range(6)]
        fit = [sample(r, mount) for r in robots[:3]]
        validation = [sample(r, shifted) for r in robots[3:]]
        metrics = evaluate_validation(fit, validation, message(camera).transform)
        self.assertAlmostEqual(metrics["position_rms_mm"], 10.0, places=5)
        self.assertAlmostEqual(metrics["position_max_mm"], 10.0, places=5)

    def test_motion_writes_only_after_fresh_active_four_motor_feedback(self):
        guard = script.FingerGuard.__new__(script.FingerGuard)
        guard.lock = threading.RLock()
        guard.fault = None
        guard.active = set(MOTOR_IDS)
        guard.latest = {i: {} for i in MOTOR_IDS}
        guard.latest_time = time.monotonic()
        guard._write_positions = MagicMock()
        guard.set_targets([2048, 2050, 2060, 2070])
        guard._write_positions.assert_called_once_with({8: 2048, 9: 2050, 10: 2060, 11: 2070})
        guard._write_positions.reset_mock()
        guard.latest_time -= 10
        with self.assertRaises(GuardError):
            guard.set_targets([2048] * 4)
        guard._write_positions.assert_not_called()
        guard.latest_time = time.monotonic()
        guard.active.remove(8)
        with self.assertRaises(GuardError):
            guard.set_targets([2048] * 4)
        guard._write_positions.assert_not_called()

    def test_exception_releases_motors(self):
        instance = MagicMock()
        instance.run.side_effect = RuntimeError("simulated read failure")
        instance.guard.stop.return_value = {i: True for i in MOTOR_IDS}
        instance.records = {}
        plan = {"poses": ([{"group": "fit"}] * 10 + [{"group": "validation"}] * 3)}
        with patch.object(script.rospy, "init_node"), \
             patch.object(script.rospy, "get_param", side_effect=lambda key, default=None:
                   "/tmp/plan.json" if key == "~plan_file" else True), \
             patch.object(script.rospy, "loginfo"), patch.object(script.rospy, "logerr"), \
             patch.object(script.rospy, "logwarn"), \
             patch.object(script, "load_plan", return_value=plan), \
             patch.object(script, "AutoCalibration", return_value=instance):
            with self.assertRaisesRegex(RuntimeError, "simulated read failure"):
                script.main()
        instance.save.assert_called_once()
        instance.guard.stop.assert_called_once()
        self.assertEqual(instance.records["status"], "stopped")

    def test_end_to_end_with_simulated_hand_and_camera(self):
        plan = load_plan(ROOT / "config/auto_handeye_id0_poses.json")
        camera = make_pose((0.2, -0.4, 0.1), (0.03, -0.05, 0.4))
        mount = make_pose((0.1, 0.3, -0.2), (0.01, 0.02, 0.04))

        class FakeTime:
            elapsed = 0.0
            def monotonic(self):
                return self.elapsed
            def sleep(self, delay):
                self.elapsed += delay

        class FakeHand:
            def __init__(self, port, baudrate, limits, **kwargs):
                self.port_name = port
                self.speed_raw, self.accel_raw = kwargs["speed_raw"], kwargs["accel_raw"]
                self.current = [2100, 2000, 2000, 2100]
                self.commands = []
            def connect(self):
                pass
            def preflight(self):
                pass
            def start_group(self, targets):
                self.current = [targets[i] for i in MOTOR_IDS]
            def set_targets(self, values):
                self.current = list(values)
                self.commands.append(list(values))
            def read_feedback(self):
                return {i: {"ticks": t, "moving": 0} for i, t in zip(MOTOR_IDS, self.current)}

        with tempfile.TemporaryDirectory() as directory:
            params = {"~backup_directory": directory}
            with patch.object(script, "FingerGuard", FakeHand), \
                 patch.object(script, "time", FakeTime()), \
                 patch.object(script, "check_tag_settings"), patch.object(script, "check_port_unused"), \
                 patch.object(script.rospy, "get_param", side_effect=lambda k, d=None: params.get(k, d)), \
                 patch.object(script.rospy, "is_shutdown", return_value=False), \
                 patch.object(script.rospy, "Publisher", return_value=MagicMock()), \
                 patch.object(script.rospy.Time, "now", return_value=rospy.Time(100)), \
                 patch.object(script.rospy, "loginfo"), patch.object(script.rospy, "logwarn"), \
                 patch.object(script.tf2_ros, "Buffer", return_value=MagicMock()), \
                 patch.object(script.tf2_ros, "TransformListener", return_value=MagicMock()):
                program = script.AutoCalibration(plan, "simulated-plan.json")
                def robot_matrix():
                    a = [(x - 2048) * 2 * math.pi / 4096 for x in program.guard.current]
                    return make_pose((a[0], a[1], a[2] + 0.5 * a[3]),
                                     (0.02 * a[0], 0.02 * a[1], 0.01 * a[3]))
                def stamped(matrix, parent, child):
                    result = message(matrix)
                    result.header.stamp = rospy.Time(100)
                    result.header.frame_id, result.child_frame_id = parent, child
                    return result
                program.robot_transform = lambda: stamped(robot_matrix(), "fingertip_3", "palm_lower")
                program.camera_transform = lambda: stamped(
                    np.linalg.inv(camera) @ np.linalg.inv(robot_matrix()) @ mount,
                    "camera_d405_link", "tag_0")
                program.run()
                output = json.loads(program.backup.read_text())
                self.assertEqual(output["status"], "complete")
                self.assertEqual(output["sample_groups"].count("fit"), 18)
                self.assertEqual(output["sample_groups"].count("validation"), 6)
                self.assertLess(output["validation_against_fit_mount"]["position_rms_mm"], 0.001)
                self.assertTrue(program.candidate_path.exists())
                self.assertGreater(len(program.guard.commands), 24)
                for command in program.guard.commands:
                    for ticks in command:
                        self.assertLessEqual(0, ticks)
                        self.assertLessEqual(ticks, 4095)


if __name__ == "__main__":
    unittest.main()
