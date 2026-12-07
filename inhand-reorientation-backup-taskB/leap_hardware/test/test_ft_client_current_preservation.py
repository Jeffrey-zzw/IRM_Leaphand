#!/usr/bin/env python3
"""Test FT position packets without opening a serial port or driving motors."""

import unittest
import threading
from unittest.mock import Mock
import numpy as np
from leap_hardware.FT_client import FTClient, COMM_SUCCESS, COMM_TX_FAIL


class FakePacket:
    def __init__(self, fail_address=None):
        self.sent = []
        self.fail_address = fail_address

    @staticmethod
    def scs_lobyte(value):
        return value & 0xff

    @staticmethod
    def scs_hibyte(value):
        return (value >> 8) & 0xff

    def syncWriteTxOnly(self, address, length, params, byte_count):
        self.sent.append((address, length, list(params), byte_count))
        return COMM_TX_FAIL if address == self.fail_address else COMM_SUCCESS


class CurrentPreservationTest(unittest.TestCase):
    def setUp(self):
        self.client = object.__new__(FTClient)
        self.client.motor_ids = [8, 9]
        self.client._is_connected = True
        self.client._command_lock = threading.RLock()
        self.client.pos_scale = 2 * np.pi / 4096
        self.client.vel_scale = 0.732 * 2 * np.pi / 60
        self.client.packet_handler = FakePacket()
        self.client.set_torque_enabled = Mock()
        self.client.handle_packet_result = Mock(return_value=False)

    def test_simple_commands_leave_current_and_torque_registers_untouched(self):
        self.client.write_desired_pos_simple([8, 9], np.array([np.pi, np.pi]))
        frames = self.client.packet_handler.sent
        self.assertEqual([(address, length) for address, length, _, _ in frames],
                         [(41, 1), (46, 2), (42, 2)])
        self.assertEqual(frames[2][2], [8, 0, 8, 9, 0, 8])  # 2048 ticks for both
        for address, length, _, _ in frames:
            self.assertFalse(set(range(address, address + length)) & {44, 45, 48, 49})

    def test_advanced_command_encodes_each_motor_without_writing_current(self):
        self.client.write_desired_pos_vel_acc(
            [8, 9], np.array([np.pi, np.pi]),
            np.array([self.client.vel_scale * 10, self.client.vel_scale * 20]), np.array([3, 4]))
        frames = self.client.packet_handler.sent
        self.assertEqual(frames[0][2], [8, 3, 9, 4])
        self.assertEqual(frames[1][2], [8, 10, 0, 9, 20, 0])
        self.assertEqual([(f[0], f[1]) for f in frames], [(41, 1), (46, 2), (42, 2)])

    def test_failed_speed_frame_sends_no_position_frame(self):
        self.client.packet_handler.fail_address = 46
        with self.assertRaises(OSError):
            self.client.write_desired_pos_simple([8, 9], np.array([np.pi, np.pi]))
        self.assertEqual([f[0] for f in self.client.packet_handler.sent], [41, 46])

    def test_invalid_position_fails_before_any_position_frame(self):
        with self.assertRaises(ValueError):
            self.client.write_desired_pos_simple([8, 9], np.array([np.pi, 10.0]))
        self.assertEqual(self.client.packet_handler.sent, [])
        self.client.set_torque_enabled.assert_called_once_with([8, 9], False)

    def test_duplicate_motor_ids_fail_before_transmission(self):
        with self.assertRaises(ValueError):
            self.client.write_desired_pos_simple([8, 8], np.array([np.pi, np.pi]))
        self.assertEqual(self.client.packet_handler.sent, [])


if __name__ == "__main__":
    unittest.main()
