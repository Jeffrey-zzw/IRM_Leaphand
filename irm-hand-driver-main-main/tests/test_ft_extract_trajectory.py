#!/usr/bin/env python3
"""Verify extraction against logged broadcasts and replay compatibility."""

import csv
from decimal import Decimal
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import FT_extract_trajectory as extract
import FT_flip_replay_test as replay
from test_ft_sine_test import FakeHand


class ExtractTest(unittest.TestCase):
    def test_recorded_rotation_matches_original(self):
        session = Path.home() / "inhand_ws/logs/motor_sessions/20261125_164832_238956_58167"
        if not session.exists():
            self.skipTest("Original session is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            parser_args = ["--session", str(session), "--phase", "ROT", "--output", tmp + "/rotation.csv"]
            with patch.object(sys, "argv", ["extract"] + parser_args):
                self.assertEqual(extract.main(), 0)
            frames, metadata, initial = replay.load_trajectory(Path(tmp) / "rotation.csv")
            self.assertEqual((metadata["source_phase"], metadata["source_phase_end_event"]), ("ROT_CW", "stop"))
            self.assertEqual((metadata["source_speed_raw"], metadata["source_accel_raw"]), (50, 50))
            self.assertEqual(len(frames), 439)
            self.assertEqual(set(initial), {1, 5, 9})
            self.assertAlmostEqual(float(metadata["original_peak_id5"]["host_tracking_error_deg"]), -47.8125)
            first = Decimal(metadata["source_first_frame_elapsed_s"])
            last = Decimal(metadata["source_last_frame_elapsed_s"])
            source = {}
            with (session / "commands.csv").open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    at, motor_id = Decimal(row["elapsed_s"]), int(row["motor_id"])
                    if first <= at <= last and motor_id in (1, 5, 9):
                        source.setdefault(at, {})[motor_id] = int(row["target_ticks"])
            self.assertEqual(len(source), len(frames))
            for frame, at in zip(frames, sorted(source)):
                self.assertEqual(frame["relative_s"], float(at - first))
                self.assertEqual(frame["targets"], source[at])

    def test_select_other_motors_and_time_range(self):
        session = Path.home() / "inhand_ws/logs/motor_sessions/20261125_164832_238956_58167"
        if not session.exists():
            self.skipTest("Original session is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "clip.csv"
            args = ["--session", str(session), "--ids", "4", "6", "--start-offset", "18", "--end-offset", "18.2", "--output", str(output)]
            with patch.object(sys, "argv", ["extract"] + args):
                self.assertEqual(extract.main(), 0)
            frames, metadata, initial = replay.load_trajectory(output)
            self.assertEqual(metadata["motor_ids"], [4, 6])
            self.assertEqual(set(initial), {4, 6})
            self.assertTrue(all(set(f["targets"]) == {4, 6} for f in frames))
            self.assertGreaterEqual(Decimal(metadata["source_first_frame_elapsed_s"]), Decimal(metadata["source_action_elapsed_s"]) + 18)
            self.assertLessEqual(Decimal(metadata["source_last_frame_elapsed_s"]), Decimal(metadata["source_action_elapsed_s"]) + Decimal("18.2"))
            with patch.object(replay.base, "GuardedFT", FakeHand):
                replay_args = replay.make_parser().parse_args([
                    "--trajectory", str(output), "--output-root", tmp + "/runs", "--tail-seconds", "0"])
                self.assertEqual(replay.run_test(replay_args), 0)
                self.assertEqual((FakeHand.last_instance.speed, FakeHand.last_instance.accel), (50, 50))
                run = next((Path(tmp) / "runs").iterdir())
                with (run / "commands.csv").open() as handle:
                    self.assertEqual({int(row["motor_id"]) for row in csv.DictReader(handle)}, {4, 6})


if __name__ == "__main__":
    unittest.main()
