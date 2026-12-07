#!/usr/bin/env python3
"""Offline verification of source fidelity and replay with a fake hand."""

import csv
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import FT_flip_replay_test as replay
from leap_hardware.cube_trial_log import CubeTrialLog, wait_for_cube_position

spec = importlib.util.spec_from_file_location("fake_sine_tests", ROOT / "tests/test_ft_sine_test.py")
fake_tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fake_tests)


class FlipReplayTest(unittest.TestCase):
    def test_measured_ticks_are_integers_for_numpy_feedback(self):
        expected = [1850 + 31 * motor_id for motor_id in range(16)]
        angles = (np.array(expected) - 2048) * replay.base.SCALE
        feedback = SimpleNamespace(snapshot=lambda: (1, 0., angles))
        ticks = replay.measured_ticks(feedback)
        self.assertEqual(ticks, expected)
        self.assertTrue(all(isinstance(tick, int) for tick in ticks))

    def test_cube_sampling_uses_only_new_finite_world_positions(self):
        def message(stamp, frame="world", x=-.05):
            return SimpleNamespace(
                header=SimpleNamespace(frame_id=frame, stamp=SimpleNamespace(to_sec=lambda: stamp)),
                transform=SimpleNamespace(translation=SimpleNamespace(x=x, y=.025, z=.085)),
            )

        rospy = SimpleNamespace(get_time=lambda: 100., is_shutdown=lambda: False,
                                wait_for_message=Mock(side_effect=[
                                    message(99.9), message(100., "camera"), message(100., x=float("nan")),
                                    message(100., "/world"),
                                ]))
        self.assertEqual(wait_for_cube_position(rospy, object), (100., -50., 25., 85.))
        self.assertEqual(rospy.wait_for_message.call_count, 4)

    def test_scoring_waits_for_a_separate_enter_to_advance(self):
        rospy = SimpleNamespace(is_shutdown=lambda: False)
        with tempfile.TemporaryDirectory() as directory:
            trials = CubeTrialLog(directory, "cube_test", rospy, object)
            try:
                with patch("leap_hardware.cube_trial_log.wait_for_cube_position", return_value=(100., -50., 25., 85.)), \
                     patch("builtins.input", side_effect=["1", "", "1", "1", "", "", "q"]) as enter:
                    self.assertTrue(trials.wait_for_next_round("测试"))
                    self.assertTrue(trials.start_round())
                    trials.finish_round()
                    self.assertTrue(trials.wait_for_next_round("测试"))
                    self.assertEqual(enter.call_count, 5)
                    self.assertTrue(trials.start_round())
                    trials.finish_round()
                    self.assertTrue(trials.wait_for_next_round("测试"))
                    self.assertEqual(enter.call_count, 6)
                    self.assertFalse(trials.wait_for_next_round("测试"))
            finally:
                trials.close()
            with trials.path.open(newline="", encoding="utf-8") as stream:
                phases = [(row["round"], row["phase"], row["manual_score"]) for row in csv.DictReader(stream)]
            self.assertEqual(phases, [("1", "start", ""), ("1", "end", ""), ("1", "rating", "1"),
                                      ("2", "start", ""), ("2", "end", "")])

    def test_hold_thumb_keeps_start_positions_through_preparation_and_replay(self):
        held = (1801, 2402, 2953, 3304)

        class HandWithThumbAwayFromZero(fake_tests.FakeHand):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.positions[12:16] = held
                self.targets = self.positions[:]

        trajectory = ROOT / "scripts/trajectories/fixed_flip_candidate7_all16.csv"
        original, _, original_initial = replay.load_trajectory(trajectory)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(replay.base, "GuardedFT", HandWithThumbAwayFromZero), \
             patch.object(replay.base, "plot_results"):
            args = replay.make_parser().parse_args([
                "--trajectory", str(trajectory), "--speed-raw", "50", "--accel-raw", "50",
                "--tail-seconds", ".1", "--hold-thumb", "--output-root", directory,
            ])
            self.assertEqual(replay.run_test(args), 0)
            hand = fake_tests.FakeHand.last_instance
            self.assertTrue(hand.stopped)
            session = next(Path(directory).iterdir())
            config = json.loads((session / "run_config.json").read_text())
            self.assertTrue(config["hold_thumb"])
            self.assertEqual(config["held_thumb_ticks"], {str(i): held[i - 12] for i in range(12, 16)})

            # Every commanded preparation, replay, and tail position holds the thumb.
            for _, targets in hand.command_history:
                self.assertEqual(tuple(targets[12:16]), held)
            first_targets = hand.command_history[0][1]
            self.assertEqual(first_targets[:12], [original_initial[i] for i in range(12)])

            with (session / "replay_timing.csv").open(encoding="utf-8-sig") as handle:
                timing = list(csv.DictReader(handle))
            self.assertEqual(len(timing), len(original))
            for sent, frame in zip(timing, original):
                for motor_id in range(12):
                    self.assertEqual(int(sent["id{}_ticks".format(motor_id)]), frame["targets"][motor_id])
                for motor_id in range(12, 16):
                    self.assertEqual(int(sent["id{}_ticks".format(motor_id)]), held[motor_id - 12])

    def test_compensated_replay_scales_send_times_and_preserves_unselected_fingers(self):
        trajectory = ROOT / "scripts/trajectories/fixed_flip_candidate7_all16.csv"
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(replay.base, "GuardedFT", fake_tests.FakeHand), \
             patch.object(replay.base, "plot_results"):
            args = replay.make_parser().parse_args([
                "--trajectory", str(trajectory), "--speed-raw", "50", "--accel-raw", "50",
                "--tail-seconds", "0", "--index-y-mm", "5", "--ring-y-mm", "-10",
                "--replay-speed", "2", "--hold-thumb", "--output-root", directory,
            ])
            self.assertEqual(replay.run_test(args), 0)
            session = next(Path(directory).iterdir())
            config = json.loads((session / "run_config.json").read_text())
            self.assertEqual(config["source_file"], str(trajectory))
            self.assertEqual(config["replay_speed"], 2.0)
            self.assertEqual(config["fingertip_offset_compensation"]["fingers"]["index"]["requested_y_mm"], 5.)
            self.assertEqual(config["fingertip_offset_compensation"]["fingers"]["ring"]["requested_y_mm"], -10.)
            source, _, source_initial = replay.load_trajectory(trajectory)
            (session / "source_trajectory.json").write_bytes((session / "source_metadata.json").read_bytes())
            changed, _, changed_initial = replay.load_trajectory(session / "source_trajectory.csv")
            self.assertEqual([f["relative_s"] for f in source], [f["relative_s"] for f in changed])
            for original, adjusted in zip(source, changed):
                for motor_id in (*range(4, 8), *range(12, 16)):
                    self.assertEqual(original["targets"][motor_id], adjusted["targets"][motor_id])
            for motor_id in (*range(4, 8), *range(12, 16)):
                self.assertEqual(source_initial[motor_id], changed_initial[motor_id])
            self.assertTrue(any(a["targets"][0] != b["targets"][0] for a, b in zip(source, changed)))
            self.assertTrue(any(a["targets"][8] != b["targets"][8] for a, b in zip(source, changed)))
            with (session / "replay_timing.csv").open(encoding="utf-8-sig") as handle:
                timing = list(csv.DictReader(handle))
            self.assertEqual(len(timing), len(source))
            for sent, frame in zip(timing, changed):
                self.assertAlmostEqual(float(sent["planned_s"]), frame["relative_s"] / 2.0)
                for motor_id in range(16):
                    expected = 2048 if motor_id in replay.THUMB_IDS else frame["targets"][motor_id]
                    self.assertEqual(int(sent["id{}_ticks".format(motor_id)]), expected)

    def test_replay_accepts_x_and_z_offsets_with_default_or_explicit_y(self):
        trajectory = ROOT / "scripts/trajectories/fixed_flip_candidate7_thumb_hold_20261126_224920.csv"
        args = replay.make_parser().parse_args([
            "--trajectory", str(trajectory), "--speed-raw", "50", "--accel-raw", "50",
            "--index-x-mm", "2", "--index-z-mm", "1",
            "--ring-x-mm", "-2", "--ring-y-mm", "0", "--ring-z-mm", "-1",
        ])
        with patch.object(replay, "run_direct", return_value=0) as run_direct:
            self.assertEqual(replay.run_test(args), 0)
        run_direct.assert_called_once()
        _, _, metadata, _, _ = run_direct.call_args.args
        fingers = metadata["fingertip_offset_compensation"]["fingers"]
        index = fingers["index"]
        ring = fingers["ring"]
        self.assertEqual(index["requested_xyz_mm"], [2., 5., 1.])
        self.assertEqual(ring["requested_xyz_mm"], [-2., 0., -1.])
        self.assertGreater(index["achieved_xyz_mm_range"][0][0], 1.)
        self.assertGreater(index["achieved_xyz_mm_range"][2][1], .5)
        self.assertLess(ring["achieved_xyz_mm_range"][0][1], -1.)
        self.assertLess(ring["achieved_xyz_mm_range"][2][1], -.5)

    def test_thumb_xyz_offsets_only_the_fixed_thumb(self):
        trajectory = ROOT / "scripts/trajectories/fixed_flip_candidate7_thumb_hold_20261126_224920.csv"
        original, _, original_initial = replay.load_trajectory(trajectory)
        args = replay.make_parser().parse_args([
            "--trajectory", str(trajectory), "--speed-raw", "50", "--accel-raw", "50",
            "--thumb-x-mm", "1.5", "--thumb-y-mm", "2", "--thumb-z-mm", "-1",
        ])
        with patch.object(replay, "run_direct", return_value=0) as run_direct:
            self.assertEqual(replay.run_test(args), 0)
        run_direct.assert_called_once()
        _, frames, metadata, initial, _ = run_direct.call_args.args
        thumb = {i: initial[i] for i in replay.THUMB_IDS}
        self.assertNotEqual(thumb, {i: original_initial[i] for i in replay.THUMB_IDS})
        diagnostics = metadata["fingertip_offset_compensation"]["fingers"]["thumb"]
        self.assertEqual(diagnostics["requested_xyz_mm"], [1.5, 2., -1.])
        self.assertLess(diagnostics["max_xyz_error_mm"], .2)
        self.assertEqual([frame["relative_s"] for frame in frames], [frame["relative_s"] for frame in original])
        for i in range(12):
            self.assertEqual(initial[i], original_initial[i])
        for adjusted, source in zip(frames, original):
            self.assertEqual(adjusted["targets"], {**source["targets"], **thumb})

    def test_thumb_offset_cannot_override_hold_thumb(self):
        args = replay.make_parser().parse_args(["--hold-thumb", "--thumb-y-mm", "2"])
        with patch.object(replay.subprocess, "run") as compensate:
            with self.assertRaisesRegex(ValueError, "--hold-thumb"):
                replay.run_test(args)
        compensate.assert_not_called()

    def test_extracted_frames_match_original_transmissions(self):
        frames, metadata, initial = replay.load_trajectory(replay.DEFAULT_TRAJECTORY)
        self.assertEqual(len(frames), 75)
        self.assertAlmostEqual(frames[-1]["relative_s"], 3.659610)
        self.assertAlmostEqual(frames[1]["relative_s"], .004079)
        self.assertEqual(initial, {1: 2549, 5: 2384, 9: 2434})
        self.assertEqual((metadata["source_speed_raw"], metadata["source_accel_raw"]), (50, 40))
        source = Path(metadata["source_session"]) / "commands.csv"
        if not source.exists():
            self.skipTest("Original motor-session log is unavailable")
        first = Decimal(metadata["source_first_frame_elapsed_s"])
        last = Decimal(metadata["source_last_frame_elapsed_s"])
        groups = {}
        with source.open() as handle:
            for row in csv.DictReader(handle):
                t, mid = Decimal(row["elapsed_s"]), int(row["motor_id"])
                if first <= t <= last and mid in replay.IDS:
                    groups.setdefault(t, {})[mid] = int(row["target_ticks"])
        self.assertEqual(len(groups), len(frames))
        for frame, timestamp in zip(frames, sorted(groups)):
            self.assertAlmostEqual(frame["relative_s"], float(timestamp - first))
            self.assertEqual(frame["targets"], groups[timestamp])

    def test_replay_records_selected_motors_and_releases(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(replay.base, "GuardedFT", fake_tests.FakeHand):
            args = replay.make_parser().parse_args(["--output-root", directory, "--tail-seconds", ".1"])
            self.assertEqual(replay.run_test(args), 0)
            hand = fake_tests.FakeHand.last_instance
            self.assertTrue(hand.stopped)
            self.assertEqual((hand.speed, hand.accel), (50, 40))
            self.assertEqual(hand.active, set(range(16)))
            session = next(Path(directory).iterdir())
            config = json.loads((session / "run_config.json").read_text())
            self.assertEqual(config["status"], "completed")
            self.assertEqual(config["test_type"], "trajectory_replay")
            with (session / "replay_timing.csv").open(encoding="utf-8-sig") as handle:
                timing = list(csv.DictReader(handle))
            self.assertEqual(len(timing), 75)
            frames, _, _ = replay.load_trajectory(replay.DEFAULT_TRAJECTORY)
            for record, frame in zip(timing, frames):
                self.assertAlmostEqual(float(record["planned_s"]), frame["relative_s"])
                for motor_id in replay.IDS:
                    self.assertEqual(int(record["id{}_ticks".format(motor_id)]), frame["targets"][motor_id])
            start, end = config["replay_start_elapsed_s"], config["replay_end_elapsed_s"]
            transmitted = [targets for at, targets in hand.command_history if start <= at <= end]
            self.assertGreaterEqual(len(transmitted), len(frames))
            for targets, frame in zip(transmitted, frames):
                for motor_id in replay.IDS:
                    self.assertEqual(targets[motor_id], frame["targets"][motor_id])
            for at, targets in hand.command_history:
                if start <= at <= end:
                    self.assertTrue(all(targets[i] == 2048 for i in range(16) if i not in replay.IDS))
            for filename in ("motors.csv", "commands.csv"):
                with (session / filename).open() as handle:
                    ids = {int(row["motor_id"]) for row in csv.DictReader(handle)}
                self.assertEqual(ids, set(replay.IDS))
            for filename in ("position.png", "velocity.png", "acceleration.png",
                             "source_trajectory.csv", "source_metadata.json"):
                self.assertGreater((session / filename).stat().st_size, 0)
            self.assertFalse((session / "cube_pose.csv").exists())

    def test_command_failure_releases_torque(self):
        class FailingHand(fake_tests.FakeHand):
            def command(self, radians):
                raise RuntimeError("simulated serial failure")

        with tempfile.TemporaryDirectory() as directory, patch.object(replay.base, "GuardedFT", FailingHand):
            args = replay.make_parser().parse_args(["--output-root", directory])
            self.assertEqual(replay.run_test(args), 1)
            self.assertTrue(fake_tests.FakeHand.last_instance.stopped)
            session = next(Path(directory).iterdir())
            config = json.loads((session / "run_config.json").read_text())
            self.assertEqual(config["status"], "failed")
            self.assertEqual(len(config["torque_release_confirmed"]), 16)

    def test_partial_replay_is_saved_and_releases_torque(self):
        class FailingHand(fake_tests.FakeHand):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.command_count = 0

            def command(self, radians):
                self.command_count += 1
                if self.command_count == 4:
                    raise RuntimeError("simulated serial failure during replay")
                super().command(radians)

        with tempfile.TemporaryDirectory() as directory, patch.object(replay.base, "GuardedFT", FailingHand):
            args = replay.make_parser().parse_args(["--output-root", directory])
            self.assertEqual(replay.run_test(args), 1)
            self.assertTrue(fake_tests.FakeHand.last_instance.stopped)
            session = next(Path(directory).iterdir())
            config = json.loads((session / "run_config.json").read_text())
            self.assertEqual(config["status"], "failed")
            with (session / "replay_timing.csv").open(encoding="utf-8-sig") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 2)
            self.assertTrue((session / "position.png").exists())


if __name__ == "__main__":
    unittest.main()
