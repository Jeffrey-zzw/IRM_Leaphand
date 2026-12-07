import sys
from pathlib import Path
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import FT_set_single_turn_limits as setup


class FakeBus:
    def __init__(self):
        self.memory = {i: bytearray(128) for i in range(16)}
        self.writes = []
        self.fail_after = None
        for i, mem in self.memory.items():
            mem[7] = i
            mem[18] = 0xE2 if i in setup.CONVERT_IDS else 0x74
            mem[30] = 1
            mem[55] = 1
            mem[56:58] = (2048).to_bytes(2, "little")

    def readTxRx(self, motor_id, address, size):
        return list(self.memory[motor_id][address:address + size]), 0, 0

    def write1ByteTxRx(self, motor_id, address, value):
        mem = self.memory[motor_id]
        self.writes.append((motor_id, address, bytes([value])))
        mem[address] = value
        if self.fail_after == (motor_id, address, value):
            self.fail_after = None
            return -6, 0
        return 0, 0

    def writeTxRx(self, motor_id, address, size, data):
        mem = self.memory[motor_id]
        assert address == 9 and size == 4 and mem[40] == 0 and mem[55] == 0
        self.writes.append((motor_id, address, bytes(data)))
        mem[address:address + size] = bytes(data)
        if self.fail_after == (motor_id, address, None):
            self.fail_after = None
            return -6, 0
        return 0, 0

    def getTxRxResult(self, result):
        return f"error {result}"


class FakeJournal:
    def __init__(self):
        self.entries = []

    def record(self, event, **fields):
        self.entries.append((event, fields))


class SetSingleTurnTest(unittest.TestCase):
    def setUp(self):
        self.bus = FakeBus()
        self.limits = setup.load_joint_limits(setup.DEFAULT_LIMITS)
        self.journal = FakeJournal()

    def test_conversion_preserves_phase_torque_and_current(self):
        motors, states = setup.preflight(self.bus, self.limits, list(range(16)))
        self.assertEqual(self.bus.writes, [])
        for motor_id in setup.CONVERT_IDS:
            setup.convert_one(motors[motor_id], states[motor_id],
                              setup.ticks_for_limits(*self.limits[motor_id]), self.journal)
        self.assertEqual([(i, a) for i, a, _ in self.bus.writes],
                         [(i, a) for i in setup.CONVERT_IDS for a in (55, 9, 55)])
        for motor_id in setup.CONVERT_IDS:
            mem = self.bus.memory[motor_id]
            self.assertEqual((mem[18], mem[40], mem[55]), (0xE2, 0, 1))
            self.assertEqual((int.from_bytes(mem[9:11], "little"),
                              int.from_bytes(mem[11:13], "little")),
                             setup.ticks_for_limits(*self.limits[motor_id]))

    def test_preflight_rejects_unsafe_conditions_before_any_write(self):
        for change in ("position", "torque", "status", "lock", "secondary"):
            with self.subTest(change=change):
                bus = FakeBus()
                if change == "position":
                    bus.memory[1][56:58] = (0x8001).to_bytes(2, "little")
                elif change == "torque":
                    bus.memory[1][40] = 1
                elif change == "status":
                    bus.memory[1][65] = 2
                elif change == "lock":
                    bus.memory[1][55] = 0
                else:
                    bus.memory[1][7] = 3
                with self.assertRaises(setup.MotorError):
                    setup.preflight(bus, self.limits, list(range(16)))
                self.assertEqual(bus.writes, [])

    def test_changed_position_before_writes_stops_setting(self):
        motors, states = setup.preflight(self.bus, self.limits, list(range(16)))
        def hand_moved(_seconds):
            self.bus.memory[2][56:58] = (2060).to_bytes(2, "little")
        with mock.patch.object(setup.time, "sleep", side_effect=hand_moved):
            with self.assertRaisesRegex(setup.MotorError, "位置变化"):
                setup.verify_stability(motors, states)
        self.assertEqual(self.bus.writes, [])

    def test_lost_write_reply_relocks_and_reports_uncertain_result(self):
        motors, states = setup.preflight(self.bus, self.limits, list(range(16)))
        self.bus.fail_after = (0, 9, None)
        with self.assertRaises(setup.MotorError):
            setup.convert_one(motors[0], states[0],
                              setup.ticks_for_limits(*self.limits[0]), self.journal)
        self.assertEqual(self.bus.memory[0][55], 1)
        self.assertEqual([a for _, a, _ in self.bus.writes], [55, 9, 55])
        self.assertNotIn("complete", [entry[0] for entry in self.journal.entries])

    def test_lost_unlock_reply_still_relocks_without_limit_write(self):
        motors, states = setup.preflight(self.bus, self.limits, list(range(16)))
        self.bus.fail_after = (0, 55, 0)
        with self.assertRaises(setup.MotorError):
            setup.convert_one(motors[0], states[0],
                              setup.ticks_for_limits(*self.limits[0]), self.journal)
        self.assertEqual(self.bus.memory[0][55], 1)
        self.assertEqual([a for _, a, _ in self.bus.writes], [55, 55])

    def test_existing_single_turn_limits_can_be_changed_with_torque_off(self):
        mem = self.bus.memory[12]
        mem[9:11] = (1787).to_bytes(2, "little")
        mem[11:13] = (2958).to_bytes(2, "little")
        motor = setup.Motor(self.bus, 12, -37.2, 80, require_range=True)
        state = setup.read_state(motor)
        desired = setup.ticks_for_limits(-37.2, 80)
        self.assertEqual(desired, (1625, 2958))
        setup.convert_one(motor, state, desired, self.journal)
        self.assertEqual((int.from_bytes(mem[9:11], "little"),
                          int.from_bytes(mem[11:13], "little")), desired)
        self.assertEqual((mem[18], mem[40], mem[55]), (0xE2, 0, 1))

    def test_full_single_turn_range_rounds_to_encoder_endpoints(self):
        self.assertEqual(setup.ticks_for_limits(-180, 180), (0, 4095))
        for limits in ((-180.1, 180), (-180, 180.1)):
            with self.subTest(limits=limits), self.assertRaises(setup.MotorError):
                setup.ticks_for_limits(*limits)

    def test_id4_expansion_writes_only_limits_and_preserves_phase(self):
        mem = self.bus.memory[4]
        mem[9:11] = (1832).to_bytes(2, "little")
        mem[11:13] = (2275).to_bytes(2, "little")
        motor = setup.Motor(self.bus, 4, -53, 53, require_range=True)
        state = setup.read_state(motor)
        desired = setup.ticks_for_limits(-53, 53)
        self.assertEqual(desired, (1445, 2651))
        setup.convert_one(motor, state, desired, self.journal)
        self.assertEqual([(i, a) for i, a, _ in self.bus.writes], [(4, 55), (4, 9), (4, 55)])
        self.assertEqual((int.from_bytes(mem[9:11], "little"),
                          int.from_bytes(mem[11:13], "little")), desired)
        self.assertEqual((mem[18], mem[40], mem[55]), (0xE2, 0, 1))


if __name__ == "__main__":
    unittest.main()
