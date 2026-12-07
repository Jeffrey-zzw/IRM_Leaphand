#!/usr/bin/env python3
"""Behavior checks for the hand guard; all packets are simulated."""

import math
import importlib.util
import os
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from leap_hardware.guarded_ft import GuardedFT, GuardError, RAD_SCALE
from leap_hardware.fingertip_height_guard import FingertipHeightGuard
from leap_hardware.scservo_sdk import COMM_SUCCESS
import rospkg


script_path = os.path.join(rospkg.RosPack().get_path('leap_hardware'), 'scripts/leapnode_guarded.py')
script_spec = importlib.util.spec_from_file_location('leapnode_guarded_for_test', script_path)
node_module = importlib.util.module_from_spec(script_spec)
script_spec.loader.exec_module(node_module)


class FakePacket:
    def __init__(self):
        self.mem = {i: bytearray(100) for i in range(16)}
        self.frames = []
        self.bad_read = None
        for m in self.mem.values():
            m[11:13] = (4095).to_bytes(2, 'little')
            m[18] = 0xe2
            m[30] = 1
            m[55] = 1
            m[56:58] = (2048).to_bytes(2, 'little')
            m[62] = 120
            m[63] = 30

    def readTxRx(self, motor_id, address, length):
        if self.bad_read == (motor_id, address):
            return [], -1, 0
        return list(self.mem[motor_id][address:address + length]), COMM_SUCCESS, 0

    def write1ByteTxRx(self, motor_id, address, value):
        self.mem[motor_id][address] = value
        return COMM_SUCCESS, 0

    def syncWriteTxOnly(self, address, length, params, count):
        records = []
        for pos in range(0, count, length + 1):
            motor_id = params[pos]
            data = params[pos + 1:pos + 1 + length]
            records.append((motor_id, data))
            self.mem[motor_id][address:address + length] = bytes(data)
            if address == 42:
                self.mem[motor_id][40] = 1
        self.frames.append((address, records))
        return COMM_SUCCESS


class GuardTest(unittest.TestCase):
    def setUp(self):
        limits = {i: (-30, 100) for i in range(16)}
        self.guard = GuardedFT('/not-a-device', 1000000, limits)
        self.guard.packet = FakePacket()
        self.guard.preflight()

    def test_preflight_does_not_write(self):
        self.assertEqual(self.guard.packet.frames, [])

    def test_valid_start_preloads_then_sets_target(self):
        self.guard.start_group({13: 2060})
        self.assertEqual([f[0] for f in self.guard.packet.frames], [41, 46, 42, 42])
        self.assertEqual(self.guard.packet.frames[2][1], [(13, [0, 8])])
        self.assertEqual(self.guard.packet.frames[3][1], [(13, [12, 8])])
        self.assertEqual(self.guard.packet.mem[13][40], 1)

    def test_start_applies_requested_speed_and_acceleration(self):
        self.guard.speed_raw = 7
        self.guard.accel_raw = 3
        self.guard.start_group({13: 2060})
        self.assertEqual(self.guard.packet.frames[0], (41, [(13, [3])]))
        self.assertEqual(self.guard.packet.frames[1], (46, [(13, [7, 0])]))
        self.assertEqual(self.guard.packet.mem[13][41], 3)
        self.assertEqual(int.from_bytes(self.guard.packet.mem[13][46:48], 'little'), 7)

    def test_unconfirmed_speed_does_not_send_position(self):
        self.guard.packet.bad_read = (13, 46)
        with self.assertRaises(GuardError):
            self.guard.start_group({13: 2060})
        self.assertEqual([frame[0] for frame in self.guard.packet.frames], [41, 46])
        self.assertEqual(self.guard.packet.mem[13][40], 0)

    def test_invalid_motion_parameters_fail_before_connecting(self):
        for speed, accel in ((-1, 1), (32768, 1), (1, -1), (1, 255), (True, 1), (1, True), (1.5, 1)):
            with self.subTest(speed=speed, accel=accel):
                with self.assertRaises(GuardError):
                    GuardedFT('/not-a-device', 1000000, {}, speed_raw=speed, accel_raw=accel)

    def test_motion_parameter_endpoints_encode_and_read_back(self):
        for speed, accel in ((0, 0), (32767, 254)):
            with self.subTest(speed=speed, accel=accel):
                guard = GuardedFT('/not-a-device', 1000000, {i: (-30, 100) for i in range(16)},
                                  speed_raw=speed, accel_raw=accel)
                guard.packet = FakePacket()
                guard.preflight()
                guard.start_group({13: 2060})
                self.assertEqual(guard.packet.mem[13][41], accel)
                self.assertEqual(int.from_bytes(guard.packet.mem[13][46:48], 'little'), speed)

    def test_outside_target_rejected_before_any_write(self):
        with self.assertRaisesRegex(GuardError, 'startup target'):
            self.guard.start_group({13: 1000})
        self.assertEqual(self.guard.packet.frames, [])

    def test_invalid_full_command_rejected_without_transmitting(self):
        positions = [math.pi] * 16
        positions[5] = (2048 - 400) * RAD_SCALE
        with self.assertRaisesRegex(GuardError, 'target'):
            self.guard.command(positions)
        self.assertEqual(self.guard.packet.frames, [])

    def test_stale_and_failed_feedback_are_not_reused(self):
        self.guard.latest_time = time.monotonic() - 1
        with self.assertRaises(GuardError):
            self.guard.command([math.pi] * 16)
        self.guard.packet.bad_read = (2, 56)
        with self.assertRaises(GuardError):
            self.guard.read_feedback()
        self.assertEqual(self.guard.packet.frames, [])

    def test_status_temperature_and_sustained_current_are_faults(self):
        self.guard.active.add(1)
        memory = self.guard.packet.mem[1]
        memory[65] = 2
        with self.assertRaises(GuardError):
            self.guard.read_feedback()
        memory[65] = 0
        memory[63] = 55
        with self.assertRaises(GuardError):
            self.guard.read_feedback()
        memory[63] = 30
        memory[69:71] = (100).to_bytes(2, 'little')  # 0.65 A
        self.guard.overcurrent_since[1] = time.monotonic() - 4
        with self.assertRaises(GuardError):
            self.guard.read_feedback()

    def test_preflight_rejects_single_turn_feedback_in_multi_mode(self):
        self.guard.packet.mem[3][11:13] = b'\x00\x00'
        with self.assertRaises(GuardError):
            self.guard.preflight()

    def test_outside_feedback_identifies_feedback_not_target(self):
        self.guard.packet.mem[4][56:58] = (1600).to_bytes(2, 'little')
        with self.assertRaisesRegex(GuardError, 'feedback'):
            self.guard.read_feedback()

    def test_disabled_current_trips_still_check_status_and_temperature(self):
        self.guard.current_limit_a = None
        self.guard.peak_current_a = None
        self.guard.active.add(1)
        self.guard.packet.mem[1][69:71] = (200).to_bytes(2, 'little')
        self.assertAlmostEqual(self.guard.read_feedback()[1]['current'], 1.3)
        self.guard.packet.mem[1][63] = 55
        with self.assertRaises(GuardError):
            self.guard.read_feedback()

    def test_custom_temperature_limit_and_invalid_parameters(self):
        for value in (0, -1, 256, True, False, 45.0, float('nan'), '45', None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(GuardError, 'max_temp_c'):
                    GuardedFT('/not-a-device', 1000000, {}, max_temp_c=value)
        guard = GuardedFT('/not-a-device', 1000000,
                          {i: (-30, 100) for i in range(16)}, max_temp_c=45)
        guard.packet = FakePacket()
        guard.preflight()
        guard.active.add(1)
        guard.packet.mem[1][63] = 44
        self.assertEqual(guard.read_feedback()[1]['temperature'], 44)
        guard.packet.mem[1][63] = 45
        with self.assertRaisesRegex(GuardError, 'ID 1 temperature 45°C'):
            guard.read_feedback()

    def test_custom_temperature_limit_stops_and_releases_active_motors(self):
        node = node_module.GuardedNode.__new__(node_module.GuardedNode)
        node.hand = self.guard
        node.stopping = False
        node.stop_lock = threading.Lock()
        node.stop_results = None
        node.recorder = None
        self.guard.max_temp_c = 45
        self.guard.port.is_open = True
        self.guard.port.ser = MagicMock()
        self.guard.active = {0, 3, 8}
        self.guard.packet.mem[3][63] = 45
        for motor_id in self.guard.active:
            self.guard.packet.mem[motor_id][40] = 1
        with patch.object(node_module.rospy, 'is_shutdown', return_value=False), \
             patch.object(node_module.rospy, 'signal_shutdown', side_effect=lambda _: node.close()) as shutdown:
            node.monitor()
        shutdown.assert_called_once()
        self.assertEqual(node.stop_results, {0: True, 3: True, 8: True})
        self.assertEqual(self.guard.packet.frames[0][0], 40)
        self.assertIn('ID 3 temperature 45°C', self.guard.fault)

    def test_sustained_load_trips_at_96_percent_in_either_direction(self):
        for sign in (0, 0x0400):
            with self.subTest(sign=sign):
                guard = GuardedFT('/not-a-device', 1000000,
                                  {i: (-30, 100) for i in range(16)},
                                  current_limit_a=None, peak_current_a=None)
                guard.packet = FakePacket()
                guard.preflight()
                guard.active.add(13)
                guard.packet.mem[13][60:62] = (sign | 960).to_bytes(2, 'little')
                with patch('leap_hardware.guarded_ft.time.monotonic', return_value=10.0):
                    guard.read_feedback()
                with patch('leap_hardware.guarded_ft.time.monotonic', return_value=10.49):
                    guard.read_feedback()
                with patch('leap_hardware.guarded_ft.time.monotonic', return_value=10.5):
                    with self.assertRaisesRegex(GuardError, r'ID 13.*96\.0%.*0\.50'):
                        guard.read_feedback()
                self.assertIsNotNone(guard.fault)
                with self.assertRaises(GuardError):
                    guard.command([math.pi] * 16)
                self.assertEqual(guard.packet.frames, [])

    def test_load_timer_resets_below_threshold_and_is_per_motor(self):
        self.guard.active.update((1, 2))
        memory1, memory2 = self.guard.packet.mem[1], self.guard.packet.mem[2]
        memory1[60:62] = (960).to_bytes(2, 'little')
        with patch('leap_hardware.guarded_ft.time.monotonic', return_value=10.0):
            self.guard.read_feedback()
        memory1[60:62] = (959).to_bytes(2, 'little')
        memory2[60:62] = (960).to_bytes(2, 'little')
        with patch('leap_hardware.guarded_ft.time.monotonic', return_value=10.3):
            self.guard.read_feedback()
        memory1[60:62] = (0x0400 | 960).to_bytes(2, 'little')
        memory2[60:62] = (959).to_bytes(2, 'little')
        with patch('leap_hardware.guarded_ft.time.monotonic', return_value=10.6):
            self.guard.read_feedback()
        with patch('leap_hardware.guarded_ft.time.monotonic', return_value=11.0):
            self.guard.read_feedback()
        with patch('leap_hardware.guarded_ft.time.monotonic', return_value=11.1):
            with self.assertRaisesRegex(GuardError, 'ID 1'):
                self.guard.read_feedback()

    def test_load_fault_in_monitor_releases_active_motors(self):
        node = node_module.GuardedNode.__new__(node_module.GuardedNode)
        node.hand = self.guard
        node.stopping = False
        node.stop_lock = threading.Lock()
        node.stop_results = None
        node.recorder = None
        self.guard.port.is_open = True
        self.guard.port.ser = MagicMock()
        self.guard.active = {0, 3, 8}
        self.guard.overload_since[3] = time.monotonic() - 1.0
        self.guard.packet.mem[3][60:62] = (960).to_bytes(2, 'little')
        for motor_id in self.guard.active:
            self.guard.packet.mem[motor_id][40] = 1
        with patch.object(node_module.rospy, 'is_shutdown', return_value=False), \
             patch.object(node_module.rospy, 'signal_shutdown', side_effect=lambda _: node.close()) as shutdown:
            node.monitor()
        shutdown.assert_called_once()
        self.assertEqual(node.stop_results, {0: True, 3: True, 8: True})
        self.assertEqual(self.guard.packet.frames[0][0], 40)
        self.assertIn('负载', self.guard.fault)

    def test_sustained_low_fingertip_latches_and_releases_active_motors(self):
        node = node_module.GuardedNode.__new__(node_module.GuardedNode)
        node.hand = self.guard
        node.stopping = False
        node.stop_lock = threading.Lock()
        node.stop_results = None
        node.recorder = None
        self.guard.port.is_open = True
        self.guard.port.ser = MagicMock()
        self.guard.active = set(range(16))
        for motor_id in self.guard.active:
            self.guard.packet.mem[motor_id][40] = 1
        self.guard.height_guard = MagicMock()
        self.guard.set_height_guard_enabled(True)
        self.guard.height_guard.update.side_effect = [[], [('thumb_tip_center', 0.054, 0.5)]]
        self.guard.read_feedback()
        positions = self.guard.height_guard.update.call_args.args[0]
        self.assertEqual(positions, [2048 * RAD_SCALE] * 16)
        with patch.object(node_module.rospy, 'is_shutdown', return_value=False), \
             patch.object(node_module.rospy, 'signal_shutdown', side_effect=lambda _: node.close()):
            node.monitor()
        self.assertEqual(node.stop_results, {i: True for i in range(16)})
        self.assertEqual(self.guard.packet.frames[0][0], 40)
        self.assertIn('thumb_tip_center', self.guard.fault)
        self.assertIn('54.0 mm', self.guard.fault)
        with self.assertRaises(GuardError):
            self.guard.command([math.pi] * 16)
        self.assertEqual(len(self.guard.packet.frames), 1)

    def test_real_model_and_simulated_feedback_trip_after_half_a_second(self):
        model = os.path.join(rospkg.RosPack().get_path('my_robot_description'), 'urdf/leaphand.urdf')
        self.guard.height_guard = FingertipHeightGuard(model)
        self.guard.set_height_guard_enabled(True)
        # The fake 2048-tick pose has all fingertip centers below 60 mm.
        with patch('leap_hardware.guarded_ft.time.monotonic', return_value=10.0):
            self.guard.read_feedback()
        with patch('leap_hardware.guarded_ft.time.monotonic', return_value=10.49):
            self.guard.read_feedback()
        with patch('leap_hardware.guarded_ft.time.monotonic', return_value=10.5):
            with self.assertRaisesRegex(GuardError, 'finger1_tip_center.*60 mm.*0.50'):
                self.guard.read_feedback()
        self.assertIsNotNone(self.guard.fault)
        with self.assertRaises(GuardError):
            self.guard.command([math.pi] * 16)

    def test_height_calculation_error_latches_and_blocks_commands(self):
        self.guard.height_guard = MagicMock()
        self.guard.set_height_guard_enabled(True)
        self.guard.height_guard.update.side_effect = ValueError('invalid model')
        with self.assertRaisesRegex(GuardError, '指尖高度保护计算失败'):
            self.guard.read_feedback()
        with self.assertRaises(GuardError):
            self.guard.command([math.pi] * 16)
        self.assertEqual(self.guard.packet.frames, [])

    def test_height_guard_is_inactive_outside_rotation_and_resets_between_rotations(self):
        model = os.path.join(rospkg.RosPack().get_path('my_robot_description'), 'urdf/leaphand.urdf')
        self.guard.height_guard = FingertipHeightGuard(model)
        # All fingertips are below 60 mm in the fake 2048-tick pose.
        for instant in (10.0, 11.0):
            with patch('leap_hardware.guarded_ft.time.monotonic', return_value=instant):
                self.guard.read_feedback()
        self.assertIsNone(self.guard.fault)
        self.guard.set_height_guard_enabled(True)
        for instant in (20.0, 20.4):
            with patch('leap_hardware.guarded_ft.time.monotonic', return_value=instant):
                self.guard.read_feedback()
        self.guard.set_height_guard_enabled(False)
        with patch('leap_hardware.guarded_ft.time.monotonic', return_value=21.0):
            self.guard.read_feedback()
        self.guard.set_height_guard_enabled(True)
        for instant in (22.0, 22.49):
            with patch('leap_hardware.guarded_ft.time.monotonic', return_value=instant):
                self.guard.read_feedback()
        with patch('leap_hardware.guarded_ft.time.monotonic', return_value=22.5):
            with self.assertRaisesRegex(GuardError, 'finger1_tip_center.*0.50'):
                self.guard.read_feedback()

    def test_rotation_height_service_refuses_activation_without_guard(self):
        node = node_module.GuardedNode.__new__(node_module.GuardedNode)
        node.hand = self.guard
        result = node.rotation_height_guard_service(type('Request', (), {'data': True})())
        self.assertFalse(result.success)
        self.assertIn('不可用', result.message)

    def test_node_configures_height_guard_before_hand_startup(self):
        hand = MagicMock()
        hand.read_feedback.return_value = {i: {'ticks': 2048} for i in range(16)}
        hand.speed_raw = 1
        hand.accel_raw = 1
        hand.max_temp_c = 45

        def param(name, default=None):
            return {'~joint_limits_file': '/tmp/limits.json', '~record_motors': False,
                    '~max_temp_c': 45}.get(name, default)

        with patch.object(node_module.rospy, 'get_param', side_effect=param), \
             patch.object(node_module.rospy, 'set_param'), \
             patch.object(node_module.rospy, 'on_shutdown'), \
             patch.object(node_module.rospy, 'Publisher'), \
             patch.object(node_module.rospy, 'Service'), \
             patch.object(node_module.rospy, 'Subscriber'), \
             patch.object(node_module.threading, 'Thread'), \
             patch.object(node_module.rospkg, 'RosPack') as rospack, \
             patch.object(node_module, 'FingertipHeightGuard') as guard_factory, \
             patch.object(node_module, 'load_limits', return_value={}), \
             patch.object(node_module, 'GuardedFT', return_value=hand) as hand_factory:
            rospack.return_value.get_path.return_value = '/fake/description'
            node_module.GuardedNode()
        guard_factory.assert_called_once_with('/fake/description/urdf/leaphand.urdf')
        self.assertIs(hand_factory.call_args.kwargs['height_guard'], guard_factory.return_value)
        self.assertEqual(hand_factory.call_args.kwargs['max_temp_c'], 45)
        hand.connect.assert_called_once()
        hand.preflight.assert_called_once()

    def test_node_does_not_open_hand_when_height_model_is_unavailable(self):
        with patch.object(node_module.rospy, 'get_param', return_value='/tmp/limits.json'), \
             patch.object(node_module.rospkg, 'RosPack'), \
             patch.object(node_module, 'FingertipHeightGuard', side_effect=ValueError('invalid model')), \
             patch.object(node_module, 'GuardedFT') as hand_factory:
            with self.assertRaisesRegex(ValueError, 'invalid model'):
                node_module.GuardedNode()
        hand_factory.assert_not_called()

    def test_stop_releases_all_active_motors_and_latches_stopped(self):
        packet = self.guard.packet
        self.guard.port.is_open = True
        self.guard.port.ser = MagicMock()
        self.guard.active = {0, 3, 8}
        for i in self.guard.active:
            packet.mem[i][40] = 1
        result = self.guard.stop()
        self.assertEqual(result, {0: True, 3: True, 8: True})
        self.assertEqual(packet.frames[0], (40, [(0, [0]), (3, [0]), (8, [0])]))
        self.assertTrue(self.guard.closed)
        with self.assertRaisesRegex(GuardError, 'stopped'):
            self.guard.command([math.pi] * 16)

    def test_stop_retries_release_but_never_claims_unreadable_motor_off(self):
        packet = self.guard.packet
        self.guard.port.is_open = True
        self.guard.port.ser = MagicMock()
        self.guard.active = {0, 1}
        packet.mem[0][40] = packet.mem[1][40] = 1
        packet.bad_read = (1, 40)
        with patch('leap_hardware.guarded_ft.time.sleep'):
            result = self.guard.stop()
        self.assertEqual(result, {0: True, 1: False})
        self.assertEqual([frame[0] for frame in packet.frames], [40, 40])
        self.assertEqual(packet.frames[1][1], [(1, [0])])

    def test_stop_can_confirm_readback_when_write_ack_was_lost(self):
        packet = self.guard.packet
        self.guard.port.is_open = True
        self.guard.port.ser = MagicMock()
        self.guard.active = {1}
        packet.mem[1][40] = 1
        def dropped_ack(motor_id, address, value):
            packet.mem[motor_id][address] = value
            return -6, 0
        packet.write1ByteTxRx = dropped_ack
        self.assertEqual(self.guard.stop(), {1: True})

    def test_stop_reports_all_active_unconfirmed_when_port_closed(self):
        self.guard.active = {0, 2, 15}
        self.guard.port.is_open = False
        self.assertEqual(self.guard.stop(), {0: False, 2: False, 15: False})
        self.assertEqual(set(self.guard.release_failure_reasons), {0, 2, 15})
        self.assertTrue(self.guard.closed)

    def test_stop_retries_when_bus_recovers_after_first_attempt(self):
        packet = self.guard.packet
        self.guard.port.is_open = True
        self.guard.port.ser = MagicMock()
        self.guard.active = {0, 1}
        packet.mem[0][40] = packet.mem[1][40] = 1
        original_broadcast = packet.syncWriteTxOnly
        original_write = packet.write1ByteTxRx
        original_read = packet.readTxRx
        attempts = []
        def intermittent_broadcast(address, length, params, count):
            attempts.append(address)
            if len(attempts) == 1:
                return COMM_SUCCESS  # Host sent it; motors did not receive it.
            return original_broadcast(address, length, params, count)
        def intermittent_write(motor_id, address, value):
            if len(attempts) == 1:
                return -6, 0
            return original_write(motor_id, address, value)
        def intermittent_read(motor_id, address, length):
            if len(attempts) == 1 and address == 40:
                return [], -6, 0
            return original_read(motor_id, address, length)
        packet.syncWriteTxOnly = intermittent_broadcast
        packet.write1ByteTxRx = intermittent_write
        packet.readTxRx = intermittent_read
        with patch('leap_hardware.guarded_ft.time.sleep'):
            self.assertEqual(self.guard.stop(), {0: True, 1: True})
        self.assertEqual(attempts, [40, 40])
        self.assertEqual(self.guard.release_failure_reasons, {})

    def test_serial_close_failure_does_not_hide_release_outcome(self):
        self.guard.port.is_open = True
        self.guard.port.ser = MagicMock()
        self.guard.port.ser.close.side_effect = OSError('adapter disconnected')
        self.guard.active = {0}
        self.assertEqual(self.guard.stop(), {0: True})
        self.assertIn('adapter disconnected', self.guard.close_error)
        self.assertTrue(self.guard.closed)

    def test_stop_recovers_sdk_busy_flag_after_interrupted_io(self):
        packet = self.guard.packet
        self.guard.port.is_open = True
        self.guard.port.is_using = True
        self.guard.port.ser = MagicMock()
        self.guard.active = {2}
        packet.mem[2][40] = 1
        original = packet.syncWriteTxOnly
        def fail_if_busy(*args):
            if self.guard.port.is_using:
                return -1
            return original(*args)
        packet.syncWriteTxOnly = fail_if_busy
        self.assertEqual(self.guard.stop(), {2: True})
        self.guard.port.ser.reset_input_buffer.assert_called()

    def test_concurrent_service_errors_do_not_repeat_fault_shutdown(self):
        node = node_module.GuardedNode.__new__(node_module.GuardedNode)
        node.hand = self.guard
        with patch.object(node_module.rospy, 'logerr') as log_error, \
             patch.object(node_module.rospy, 'signal_shutdown') as shutdown:
            node.fail(GuardError('ID 0 timeout'))
            node.fail(GuardError('ID 0 timeout'))
        self.assertEqual(log_error.call_count, 1)
        self.assertEqual(shutdown.call_count, 1)
        self.assertIn('ID 0 timeout', self.guard.fault)

    def test_emergency_release_confirms_and_rejects_later_commands(self):
        node = node_module.GuardedNode.__new__(node_module.GuardedNode)
        node.hand = self.guard
        node.stopping = False
        node.stop_lock = threading.Lock()
        node.stop_results = None
        self.guard.port.is_open = True
        self.guard.port.ser = MagicMock()
        self.guard.active = {4, 5, 6, 7}
        for motor_id in self.guard.active:
            self.guard.packet.mem[motor_id][40] = 1
        with patch.object(node_module.threading, 'Thread') as shutdown_thread:
            response = node.emergency_release_service(None)
        self.assertTrue(response.success)
        self.assertEqual(node.close(), {4: True, 5: True, 6: True, 7: True})
        self.assertEqual(self.guard.packet.frames[0][0], 40)
        frame_count = len(self.guard.packet.frames)
        node.send([math.pi] * 16)
        self.assertEqual(len(self.guard.packet.frames), frame_count)
        shutdown_thread.return_value.start.assert_called_once()

    def test_emergency_release_reports_unconfirmed_motor(self):
        node = node_module.GuardedNode.__new__(node_module.GuardedNode)
        node.hand = self.guard
        node.stopping = False
        node.stop_lock = threading.Lock()
        node.stop_results = None
        self.guard.port.is_open = True
        self.guard.port.ser = MagicMock()
        self.guard.active = {5, 6}
        self.guard.packet.bad_read = (6, 40)
        with patch.object(node_module.threading, 'Thread'), \
             patch('leap_hardware.guarded_ft.time.sleep'):
            response = node.emergency_release_service(None)
        self.assertFalse(response.success)
        self.assertIn('6', response.message)
        self.assertIn('断电', response.message)
        self.assertEqual(node.stop_results, {5: True, 6: False})


if __name__ == '__main__':
    unittest.main()
