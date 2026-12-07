#!/usr/bin/env python3
"""Offline integration checks; no serial device or motor is used."""

import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from leap_hardware.guarded_ft import GuardedFT, GuardError
from leap_hardware.motor_session_recorder import MotorSessionRecorder
from test_guarded_ft import FakePacket


class MotorSessionTest(unittest.TestCase):
    def test_sustained_load_trip_is_recorded_with_logging_enabled(self):
        with tempfile.TemporaryDirectory() as root:
            recorder = MotorSessionRecorder(root)
            guard = GuardedFT('/unused', 1000000, {i: (-180, 180) for i in range(16)},
                              current_limit_a=None, peak_current_a=None, recorder=recorder)
            guard.packet = FakePacket()
            guard.preflight()
            guard.active.add(13)
            guard.packet.mem[13][60:62] = (0x0400 | 960).to_bytes(2, 'little')
            with patch('leap_hardware.guarded_ft.time.monotonic', return_value=10.0):
                guard.read_feedback()
            with patch('leap_hardware.guarded_ft.time.monotonic', return_value=10.5):
                with self.assertRaisesRegex(GuardError, 'ID 13'):
                    guard.read_feedback()
            self.assertTrue(recorder.close())
            with (recorder.directory / 'motors.csv').open() as handle:
                rows = [row for row in csv.DictReader(handle) if row['motor_id'] == '13']
            self.assertEqual(rows[-1]['load_percent'], '-96.0')
            with (recorder.directory / 'events.csv').open() as handle:
                events = list(csv.DictReader(handle))
            self.assertEqual((events[-1]['event'], events[-1]['motor_id']), ('load_limit', '13'))

    def test_cube_pose_and_visible_tags_are_recorded_with_shared_timebase(self):
        with tempfile.TemporaryDirectory() as root:
            recorder = MotorSessionRecorder(root)
            recorder.cube_pose(123.0, 123.1, 'world', 'cube', (0.1, -0.2, 0.09),
                               (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)))
            recorder.tag_detections(122.9, 123.1, 'camera', [34, 44], ['A', 'B'])
            recorder.event('cube_pose_missing', None, 'No update')
            self.assertTrue(recorder.close())
            with (recorder.directory / 'cube_pose.csv').open() as handle:
                pose = next(csv.DictReader(handle))
            self.assertEqual((pose['frame_id'], pose['child_frame_id']), ('world', 'cube'))
            self.assertAlmostEqual(float(pose['y_m']), -0.2)
            self.assertAlmostEqual(float(pose['yaw_deg']), 90.0)
            self.assertAlmostEqual(float(pose['source_stamp_ros_s']), 123.0)
            with (recorder.directory / 'tag_detections.csv').open() as handle:
                tags = next(csv.DictReader(handle))
            self.assertEqual((tags['tag_ids'], tags['visible_faces']), ('34;44', 'A;B'))
            self.assertLessEqual(float(pose['elapsed_s']), float(tags['elapsed_s']))
            summary = json.loads((recorder.directory / 'summary.json').read_text())
            self.assertEqual((summary['rows']['cube'], summary['rows']['tags']), (1, 1))

    def test_register_values_and_every_command_are_recorded(self):
        with tempfile.TemporaryDirectory() as root:
            recorder = MotorSessionRecorder(root)
            guard = GuardedFT('/unused', 1000000, {i: (-180, 180) for i in range(16)},
                              speed_raw=50, accel_raw=5, recorder=recorder)
            guard.packet = FakePacket()
            memory = guard.packet.mem[5]
            memory[44:46] = (500).to_bytes(2, 'little')
            memory[48:50] = (980).to_bytes(2, 'little')
            memory[50:53] = bytes([30, 35, 4])
            memory[58:60] = (0x8003).to_bytes(2, 'little')
            memory[60:62] = (0x0400 | 27).to_bytes(2, 'little')
            memory[67:69] = (2050).to_bytes(2, 'little')
            memory[69:71] = (0x800a).to_bytes(2, 'little')
            guard.preflight()
            guard.start_group({5: 2060})
            guard.command([math.pi] * 16)
            guard.command([math.pi + 0.01] * 16)
            guard.read_feedback()
            self.assertTrue(recorder.close())
            with (recorder.directory / 'motors.csv').open() as handle:
                rows = [row for row in csv.DictReader(handle) if row['motor_id'] == '5']
            first, last = rows[0], rows[-1]
            self.assertEqual(first['host_target_ticks'], '')
            self.assertEqual(first['velocity_raw'], '-3')
            self.assertAlmostEqual(float(first['velocity_deg_s']), -13.176)
            self.assertEqual(first['load_percent'], '-2.7')
            self.assertAlmostEqual(float(first['current_A']), -0.065)
            self.assertEqual(first['voltage_V'], '12.0')
            self.assertEqual(first['temperature_C'], '30')
            self.assertEqual((first['kp_raw'], first['kd_raw']), ('30', '35'))
            self.assertEqual(first['current_limit_raw'], '500')
            self.assertEqual(first['motor_internal_target_ticks'], '2050')
            self.assertEqual((last['speed_raw'], last['accel_raw']), ('50', '5'))
            self.assertEqual(last['host_target_ticks'], last['motor_goal_register_ticks'])
            with (recorder.directory / 'commands.csv').open() as handle:
                commands = [row for row in csv.DictReader(handle) if row['motor_id'] == '5']
            self.assertEqual(len(commands), 4)  # preload, startup target, two commands
            self.assertEqual(commands[-2]['target_ticks'], '2048')
            self.assertGreater(int(commands[-1]['target_ticks']), 2048)
            self.assertEqual([frame[0] for frame in guard.packet.frames], [41, 46, 42, 42, 42, 42])
            summary = json.loads((recorder.directory / 'summary.json').read_text())
            self.assertEqual(summary['dropped_queue_events'], 0)
            self.assertIsNone(summary['writer_error'])

    def test_failed_response_is_recorded_and_still_stops_guard(self):
        with tempfile.TemporaryDirectory() as root:
            recorder = MotorSessionRecorder(root)
            guard = GuardedFT('/unused', 1000000, {i: (-180, 180) for i in range(16)}, recorder=recorder)
            guard.packet = FakePacket()
            guard.preflight()
            read = guard.packet.readTxRx
            def fail_for_id_3(motor_id, address, length):
                data, result, error = read(motor_id, address, length)
                return (data, result, 2) if (motor_id, address, length) == (3, 40, 31) else (data, result, error)
            guard.packet.readTxRx = fail_for_id_3
            with self.assertRaises(GuardError):
                guard.read_feedback()
            self.assertTrue(recorder.close())
            with (recorder.directory / 'motors.csv').open() as handle:
                responses = [row['response_error'] for row in csv.DictReader(handle) if row['motor_id'] == '3']
            self.assertEqual(responses[-1], '2')
            with (recorder.directory / 'events.csv').open() as handle:
                events = list(csv.DictReader(handle))
            self.assertEqual(events[-1]['event'], 'read_error')
            self.assertIn('response=2', events[-1]['detail'])

    def test_recorder_callback_failure_does_not_block_control(self):
        class BrokenRecorder:
            def __getattr__(self, name):
                def fail(*args):
                    raise OSError('disk failure')
                return fail
        guard = GuardedFT('/unused', 1000000, {i: (-180, 180) for i in range(16)}, recorder=BrokenRecorder())
        guard.packet = FakePacket()
        guard.preflight()
        guard.start_group({5: 2060})
        self.assertEqual(guard.packet.mem[5][42:44], (2060).to_bytes(2, 'little'))


if __name__ == '__main__':
    unittest.main()
