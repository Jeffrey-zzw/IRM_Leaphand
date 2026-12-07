#!/usr/bin/env python3
"""Safety-critical cases for the read-only calibration position reader."""

import importlib.util
import math
from pathlib import Path
import unittest


script = Path(__file__).parents[1] / "scripts" / "readonly_leap_position.py"
spec = importlib.util.spec_from_file_location("readonly_leap_position", str(script))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ReadOnlyPacket:
    """A packet interface that exposes no write methods."""

    def __init__(self):
        self.positions = {i: 2048 for i in range(16)}
        self.torque = {i: 0 for i in range(16)}
        self.fail_id = None
        self.calls = []

    def readTxRx(self, motor_id, address, size):
        self.calls.append((motor_id, address, size))
        if motor_id == self.fail_id:
            return [], -1, 0
        if (address, size) == (30, 11):
            data = [0] * 11
            data[0], data[3], data[10] = 1, 0, self.torque[motor_id]
            return data, 0, 0
        if (address, size) == (56, 15):
            raw = self.positions[motor_id]
            data = [0] * 15
            data[0], data[1] = raw & 0xff, (raw >> 8) & 0xff
            return data, 0, 0
        raise AssertionError("Unexpected register access")


class PositionReaderTest(unittest.TestCase):
    def setUp(self):
        self.packet = ReadOnlyPacket()
        self.reader = module.PositionReader(self.packet, range(16))

    def test_reads_all_positions_as_radians_without_write_access(self):
        self.packet.positions[13] = 0x800a
        values = self.reader.read()
        self.assertEqual(len(values), 16)
        self.assertAlmostEqual(values[0], math.pi)
        self.assertAlmostEqual(values[13], -10 * 2 * math.pi / 4096)
        self.assertEqual(set((address, size) for _, address, size in self.packet.calls),
                         {(30, 11), (56, 15)})

    def test_torque_on_or_communication_failure_never_returns_a_partial_sample(self):
        self.packet.torque[7] = 1
        with self.assertRaises(module.ReadOnlyError):
            self.reader.read()
        self.assertIsNone(self.reader.previous)
        self.packet.torque[7] = 0
        self.packet.fail_id = 12
        with self.assertRaises(module.ReadOnlyError):
            self.reader.read()
        self.assertIsNone(self.reader.previous)

    def test_encoder_wrap_latches_an_error_until_restart(self):
        self.reader.read()
        self.packet.positions[11] = 0
        self.reader.read()  # Exactly 2048 ticks remains within the allowed delta.
        self.packet.positions[11] = 4095
        with self.assertRaisesRegex(module.ReadOnlyError, "possible encoder wrap"):
            self.reader.read()
        self.packet.positions[11] = 0
        with self.assertRaisesRegex(module.ReadOnlyError, "possible encoder wrap"):
            self.reader.read()


if __name__ == "__main__":
    unittest.main()
