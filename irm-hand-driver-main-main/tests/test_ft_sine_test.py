#!/usr/bin/env python3
"""Offline checks for the sine test, with a fake motor driver."""

import csv
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch


PATH = Path(__file__).resolve().parents[1] / "scripts/FT_sine_test.py"
spec = importlib.util.spec_from_file_location("ft_sine_test", PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FakeHand:
    """Fake serial driver that feeds realistic register snapshots to the logger."""
    last_instance = None

    def __init__(self, port, baudrate, limits, **kwargs):
        FakeHand.last_instance = self
        self.recorder = kwargs["recorder"]
        self.speed = kwargs["speed_raw"]
        self.accel = kwargs["accel_raw"]
        self.positions = [2048] * 16
        self.positions[2] = 2070  # One held motor starts away from zero.
        self.targets = self.positions[:]
        self.config = {i: (0, 4095, 226) for i in range(16)}
        self.active = set()
        self.stopped = False
        self.command_history = []

    def connect(self):
        pass

    def preflight(self):
        return self.read_feedback()

    def _check_position(self, motor_id, target, source):
        if not 0 <= target <= 4095:
            raise ValueError("invalid target")

    def start_group(self, targets):
        self.active.update(targets)
        self.targets = [targets[i] for i in range(16)]
        self.recorder.commands(targets)

    def command(self, radians):
        self.targets = [int(value / module.RAD_SCALE) for value in radians]
        self.command_history.append((time.monotonic() - self.recorder.start_mono, self.targets[:]))
        self.recorder.commands({i: self.targets[i] for i in range(16)})

    def read_feedback(self):
        self.positions = self.targets[:]
        result = {}
        for motor_id in range(16):
            data = bytearray(31)
            data[0] = 1 if motor_id in self.active else 0
            data[1] = self.accel
            for offset, value in ((2, self.targets[motor_id]), (4, 500), (6, self.speed),
                                  (8, 1000), (16, self.positions[motor_id]), (27, self.targets[motor_id])):
                data[offset] = value & 255
                data[offset + 1] = value >> 8
            data[10], data[11], data[22], data[23] = 30, 35, 120, 30
            self.recorder.feedback(motor_id, data, 0, self.targets[motor_id])
            result[motor_id] = {"ticks": self.positions[motor_id]}
        return result

    def stop(self):
        self.stopped = True
        return {motor_id: True for motor_id in self.active}


class SineTest(unittest.TestCase):
    def test_defaults_and_waveform(self):
        args = module.make_parser().parse_args([])
        low, high = module.validate_options(args)
        self.assertEqual(args.ids, [1, 5, 9])
        self.assertEqual((args.period, args.min_deg, args.max_deg), (2.5, 0, 40))
        self.assertEqual(module.validate_options(args), (low, high))
        for time, angle in ((0, 0), (.625, 20), (1.25, 40), (1.875, 20), (2.5, 0)):
            self.assertAlmostEqual(module.sine_degrees(time, 0, 40, 2.5), angle)
        for tick in (module.sine_ticks(i / 100, 0, 40, 2.5, low, high) for i in range(251)):
            self.assertGreaterEqual((tick - 2048) * module.SCALE, 0)
            self.assertLessEqual((tick - 2048) * module.SCALE, 40)

    def test_parse_and_reject_invalid_options(self):
        self.assertEqual(module.parse_ids(["9,1", "5"]), [1, 5, 9])
        for argv in (["--ids", "1,1"], ["--ids", "16"], ["--min-deg", "20", "--max-deg", "20"],
                     ["--period", "0"], ["--accel-raw", "255"], ["--speed-raw", "0"]):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                module.validate_options(module.make_parser().parse_args(argv))

    def test_recording_plots_and_release_with_fake_driver(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(module, "GuardedFT", FakeHand):
            args = module.make_parser().parse_args(["--ids", "1,5,9", "--min-deg", "0", "--max-deg", "4",
                                                    "--period", ".4", "--cycles", "1", "--speed-raw", "37",
                                                    "--accel-raw", "17", "--output-root", directory])
            self.assertEqual(module.run_test(args), 0)
            self.assertTrue(FakeHand.last_instance.stopped)
            self.assertEqual(FakeHand.last_instance.active, set(range(16)))
            self.assertEqual((FakeHand.last_instance.speed, FakeHand.last_instance.accel), (37, 17))
            session = next(Path(directory).iterdir())
            config = json.loads((session / "run_config.json").read_text())
            self.assertEqual(config["status"], "completed")
            self.assertTrue(config["reset_uses_test_motion_parameters"])
            self.assertGreater(config["sine_end_elapsed_s"], config["sine_start_elapsed_s"])
            with (session / "commands.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            start, end = config["sine_start_elapsed_s"], config["sine_end_elapsed_s"]
            rows = [r for r in rows if start <= float(r["elapsed_s"]) <= end]
            self.assertEqual({int(row["motor_id"]) for row in rows}, {1, 5, 9})
            for motor_id in (1, 5, 9):
                positions = [float(r["target_deg"]) for r in rows if int(r["motor_id"]) == motor_id]
                self.assertTrue(positions)
                self.assertGreater(max(positions), 3.5)
                self.assertGreaterEqual(min(positions), 0)
                self.assertLessEqual(max(positions), 4)
            history = FakeHand.last_instance.command_history
            preparation = [targets for at, targets in history if at < start]
            self.assertEqual(preparation, [[2048] * 16])
            for at, targets in history:
                if start <= at <= end:
                    self.assertTrue(all(targets[i] == 2048 for i in range(16) if i not in (1, 5, 9)))
            with (session / "motors.csv").open() as handle:
                feedback = list(csv.DictReader(handle))
                headers = feedback[0].keys()
            self.assertEqual({int(row["motor_id"]) for row in feedback}, {1, 5, 9})
            self.assertEqual({(row["speed_raw"], row["accel_raw"]) for row in feedback
                              if row["torque_enabled"] == "1"}, {("37", "17")})
            for key in ("position_deg", "velocity_deg_s", "motor_internal_target_deg", "current_A",
                        "voltage_V", "kp_raw", "kd_raw", "speed_raw", "accel_raw"):
                self.assertIn(key, headers)
            for filename in ("position.png", "velocity.png", "acceleration.png"):
                self.assertGreater((session / filename).stat().st_size, 1000)
            self.assertFalse((session / "cube_pose.csv").exists())

    def test_releases_after_a_command_failure(self):
        class FailingHand(FakeHand):
            def command(self, radians):
                raise RuntimeError("simulated communication error")

        with tempfile.TemporaryDirectory() as directory, patch.object(module, "GuardedFT", FailingHand):
            args = module.make_parser().parse_args(["--output-root", directory])
            self.assertEqual(module.run_test(args), 1)
            self.assertTrue(FakeHand.last_instance.stopped)
            session = next(Path(directory).iterdir())
            config = json.loads((session / "run_config.json").read_text())
            self.assertEqual(config["status"], "failed")
            self.assertEqual(len(config["torque_release_confirmed"]), 16)


if __name__ == "__main__":
    unittest.main()
