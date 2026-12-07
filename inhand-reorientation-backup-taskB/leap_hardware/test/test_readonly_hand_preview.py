#!/usr/bin/env python3
"""Check the supplied preview against recorded feedback without motor writes."""

import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest


PACKAGE = Path(__file__).parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))
spec = importlib.util.spec_from_file_location("readonly_hand_preview", PACKAGE / "scripts" / "readonly_hand_preview.py")
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)

DATA_FILE = PACKAGE / "config" / "readonly_direction_preview_20261128.json"
TICKS = [2029, 150, 1657, 71, 2035, 1297, 241, 3905, 2060, 1887, 973, 2639, 1698, 3352, 3132, 2558]
MODEL_DEGREES = [-1.58, -14.68, -29.45, -16.53, -1.05, -12.84, -30.77, -15.12,
                 1.15, -14.06, -32.17, -4.93, -32.25, 114.61, 95.72, 62.75]


class ReadOnlyPacket:
    """The mock intentionally exposes no motor-write methods."""

    def __init__(self, references):
        self.phases = [phase for phase, _ in references]
        self.offsets = [list(offset) for _, offset in references]
        self.torques = [0] * 16
        self.reads = []

    def readTxRx(self, motor_id, address, size):
        self.reads.append((motor_id, address, size))
        if (address, size) == (18, 1):
            return [self.phases[motor_id]], 0, 0
        if (address, size) == (31, 2):
            return self.offsets[motor_id], 0, 0
        if (address, size) == (30, 11):
            data = [0] * 11
            data[0], data[3], data[10] = 1, 0, self.torques[motor_id]
            return data, 0, 0
        if (address, size) == (56, 15):
            data = [0] * 15
            data[0], data[1] = TICKS[motor_id] & 0xff, TICKS[motor_id] >> 8
            return data, 0, 0
        raise AssertionError("Unexpected register read")


class ReadOnlyHandPreviewTest(unittest.TestCase):
    def setUp(self):
        self.origins, self.references = preview.load_preview(DATA_FILE)
        self.packet = ReadOnlyPacket(self.references)
        self.reader = preview.PositionReader(self.packet, range(16))

    def test_recorded_posture_matches_other_computer(self):
        self.reader.read()
        preview.verify_registers(self.reader, self.references)
        values = self.reader.read()
        angles = preview.model_angles(values, self.origins)
        for actual, expected in zip(angles, MODEL_DEGREES):
            self.assertLess(abs(math.degrees(actual) - expected), 0.0051)
        self.assertEqual({(address, size) for _, address, size in self.packet.reads},
                         {(18, 1), (31, 2), (30, 11), (56, 15)})

    def test_wrong_motor_registers_stop_the_preview(self):
        self.packet.phases[1] ^= 0x80
        with self.assertRaisesRegex(RuntimeError, "ID 1"):
            preview.verify_registers(self.reader, self.references)
        self.packet.phases[1] ^= 0x80
        self.packet.offsets[10][0] ^= 1
        with self.assertRaisesRegex(RuntimeError, "ID 10"):
            preview.verify_registers(self.reader, self.references)

    def test_torque_on_rejects_feedback(self):
        self.packet.torques[6] = 1
        with self.assertRaisesRegex(Exception, "ID 6"):
            self.reader.read()

    def test_unverified_and_incomplete_records_are_rejected(self):
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preview.json"
            data["status"] = "incomplete"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                preview.load_preview(path)
            data["status"] = "verified"
            del data["final"]["15"]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "ID 15"):
                preview.load_preview(path)

    def test_invalid_positions_and_reference_count_are_rejected(self):
        with self.assertRaises(ValueError):
            preview.model_angles([0.0] * 15, self.origins)
        with self.assertRaises(ValueError):
            preview.model_angles([math.nan] + [0.0] * 15, self.origins)
        with self.assertRaises(ValueError):
            preview.verify_registers(self.reader, self.references[:-1])


if __name__ == "__main__":
    unittest.main()
