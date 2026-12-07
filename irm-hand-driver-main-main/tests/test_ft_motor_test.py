import csv
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import pty
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import FT_motor_test as tool


class FakePacket:
    def __init__(self):
        self.memory = bytearray(256)
        self.put_word(9, 0)
        self.put_word(11, 4095)
        self.memory[18] = tool.FULL_POSITION_FEEDBACK
        self.memory[30] = 1
        self.memory[33] = 0
        self.memory[40] = 0
        self.memory[55] = 1
        self.put_word(56, 2048)
        self.memory[62] = 120
        self.memory[63] = 25
        self.writes = []
        self.torque_before_writes = []
        self.sync_frames = []
        self.auto_enable = True
        self.fail_once = None
        self.response_error = 0

    def put_word(self, address, value):
        self.memory[address:address + 2] = value.to_bytes(2, "little")

    def readTxRx(self, motor_id, address, length):
        return list(self.memory[address:address + length]), 0, self.response_error

    def write1ByteTxRx(self, motor_id, address, value):
        self.torque_before_writes.append(self.memory[40])
        self.writes.append((address, value, 1))
        self.memory[address] = value
        if self.fail_once == (address, value):
            self.fail_once = None
            return -6, 0
        return 0, 0

    def write2ByteTxRx(self, motor_id, address, value):
        self.torque_before_writes.append(self.memory[40])
        self.writes.append((address, value, 2))
        self.put_word(address, value)
        if address == 42:
            self.memory[40] = 1  # HLS can enable torque when a goal is written.
        if self.fail_once == (address, value):
            self.fail_once = None
            return -6, 0
        return 0, 0

    def getTxRxResult(self, result):
        return f"communication error {result}"

    def syncWriteTxOnly(self, address, size, params, param_length):
        records = []
        for index in range(0, param_length, size + 1):
            motor_id = params[index]
            data = bytes(params[index + 1:index + 1 + size])
            value = int.from_bytes(data, "little")
            records.append((motor_id, data))
            self.writes.append((address, value, size))
            self.memory[address:address + size] = data
            if address == 42 and self.auto_enable:
                self.memory[40] = 1
            if self.fail_once == (address, value):
                self.fail_once = None
                self.sync_frames.append((address, records))
                return -6
        self.sync_frames.append((address, records))
        return 0


class SerialEmulator:
    """Small fake HLS device over a pseudo-terminal; no physical serial port."""

    def __init__(self, motor_ids=(20,)):
        self.master, self.slave = pty.openpty()
        self.memories = {motor_id: FakePacket().memory for motor_id in motor_ids}
        self.memory = self.memories[motor_ids[0]]
        for memory in self.memories.values():
            memory[69] = 20
        self.saw_feedback = threading.Event()
        self.saw_all_feedback = threading.Event()
        self.saw_release = threading.Event()
        self.saw_reset = threading.Event()
        self.saw_deadzone_read = threading.Event()
        self.saw_deadzone_write = threading.Event()
        self.saw_gain_read = threading.Event()
        self.saw_gain_write = threading.Event()
        self.saw_dropped_gain_read = threading.Event()
        self.drop_gain_read_once = set()
        self.calibrations = []
        self.feedback_ids = set()
        self.saw_target = threading.Event()
        self.shutdown = threading.Event()
        self.instructions = []
        self.writes = []
        self.write_details = []
        self.sync_frames = []
        self.drop_once = set()
        self.drop_ack_once = set()
        self.auto_enable = {motor_id: True for motor_id in motor_ids}
        self.worker = threading.Thread(target=self.emulate, daemon=True)

    def __enter__(self):
        self.saved_gains = {motor_id: bytearray(memory[21:24])
                            for motor_id, memory in self.memories.items()}
        self.saved_deadzones = {motor_id: bytearray(memory[26:28])
                                for motor_id, memory in self.memories.items()}
        self.saved_phases = {motor_id: memory[18] for motor_id, memory in self.memories.items()}
        self.worker.start()
        return self

    def power_cycle(self):
        for motor_id, memory in self.memories.items():
            memory[26:28] = self.saved_deadzones[motor_id]
            memory[18] = self.saved_phases[motor_id]
            memory[40] = 0
            memory[55] = 1

    def __exit__(self, *args):
        self.shutdown.set()
        self.worker.join(1)
        os.close(self.master)
        os.close(self.slave)

    def emulate(self):
        data = bytearray()
        while not self.shutdown.is_set():
            ready, _, _ = select.select([self.master], [], [], 0.1)
            if not ready:
                continue
            try:
                data.extend(os.read(self.master, 1024))
            except OSError:
                return
            while len(data) >= 4:
                if data[:2] != b"\xff\xff":
                    del data[0]
                    continue
                length = data[3] + 4
                if len(data) < length:
                    break
                frame = data[:length]
                del data[:length]
                motor_id, instruction = frame[2], frame[4]
                self.instructions.append(instruction)
                address = frame[5]
                if instruction == 0x83 and motor_id == 0xfe:
                    size = frame[6]
                    params = frame[7:-1]
                    records = []
                    for index in range(0, len(params), size + 1):
                        target_id = params[index]
                        values = bytes(params[index + 1:index + 1 + size])
                        records.append((target_id, values))
                        if (address, target_id) in self.drop_once:
                            self.drop_once.remove((address, target_id))
                            continue
                        if target_id in self.memories:
                            memory = self.memories[target_id]
                            memory[address:address + size] = values
                            if address == 42 and self.auto_enable[target_id]:
                                memory[40] = 1
                    self.sync_frames.append((address, records))
                    if address == 40 and all(values == b"\x00" for _, values in records):
                        self.saw_release.set()
                    if address == 26:
                        self.saw_deadzone_write.set()
                    if address in (50, 51):
                        self.saw_gain_write.set()
                    if address == 42 and all(
                            values == b"\x00\x08" for _, values in records):
                        self.saw_reset.set()
                    continue  # Broadcast writes have no response.
                if motor_id not in self.memories:
                    continue
                memory = self.memories[motor_id]
                if instruction == 1:
                    payload = bytearray()
                elif instruction == 2:
                    count = frame[6]
                    if (address == 50 and count == 1 and self.saw_gain_write.is_set()
                            and motor_id in self.drop_gain_read_once):
                        self.drop_gain_read_once.remove(motor_id)
                        self.saw_dropped_gain_read.set()
                        continue
                    payload = memory[address:address + count]
                    if address == 56:
                        self.saw_feedback.set()
                        self.feedback_ids.add(motor_id)
                        if len(self.feedback_ids) == len(self.memories):
                            self.saw_all_feedback.set()
                    if address == 26:
                        self.saw_deadzone_read.set()
                    if address == 50:
                        self.saw_gain_read.set()
                elif instruction == 3:
                    payload = bytearray()
                    values = frame[6:-1]
                    self.write_details.append((motor_id, address, bytes(values), memory[40], memory[55]))
                    if (address, motor_id) in self.drop_once:
                        self.drop_once.remove((address, motor_id))
                        continue
                    if 21 <= address <= 23 and memory[40] == 0 and memory[55] == 0:
                        self.saved_gains[motor_id][address - 21] = values[0]
                    if address == 26 and len(values) == 2 and memory[40] == 0 and memory[55] == 0:
                        self.saved_deadzones[motor_id][:] = values
                    if address == 18 and len(values) == 1 and memory[40] == 0 and memory[55] == 0:
                        self.saved_phases[motor_id] = values[0]
                    memory[address:address + len(values)] = values
                    if address == 26:
                        self.saw_deadzone_write.set()
                    if address == 42:
                        memory[40] = 1  # Simulate HLS automatic torque enable.
                    self.writes.append((address, bytes(values)))
                    if address == 42 and values == bytearray([11, 8]):
                        self.saw_target.set()
                    if (address, motor_id) in self.drop_ack_once:
                        self.drop_ack_once.remove((address, motor_id))
                        continue
                elif instruction == 0x0B:
                    payload = bytearray()
                    memory[56:58] = (2048).to_bytes(2, "little")
                    self.calibrations.append(motor_id)
                else:
                    continue
                reply = bytearray([0xff, 0xff, motor_id, len(payload) + 2, 0]) + payload
                reply.append((~sum(reply[2:])) & 0xff)
                os.write(self.master, reply)


def write_emulator_joint_limits(servo, log_path):
    path = Path(log_path).with_suffix(".limits.json")
    path.write_text(json.dumps({"limits_deg": {
        str(motor_id): [-1000, 1000] for motor_id in servo.memories
    }}), encoding="utf-8")
    return path


def launch_menu(servo, log_path, input_slave):
    # A separate end-to-end test covers the full scan; keep failure tests fast.
    code = ("import sys; sys.path.insert(0, 'scripts'); import FT_motor_test as tool; "
            f"tool.scan_motors = lambda packet: {list(servo.memories)}; "
            "raise SystemExit(tool.main())")
    return subprocess.Popen(
        [sys.executable, "-B", "-u", "-c", code,
         "-d", os.ttyname(servo.slave), "--log", str(log_path),
         "--joint-limits", str(write_emulator_joint_limits(servo, log_path))],
        stdin=input_slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, cwd=Path(__file__).resolve().parents[1],
    )


class MotorTest(unittest.TestCase):
    def setUp(self):
        self.packet = FakePacket()
        self.motor = tool.Motor(self.packet, 20, -10.0, 10.0, 0, 0)

    def test_feedback_decodes_signs_and_error_status(self):
        self.packet.put_word(58, 0x8005)
        self.packet.put_word(60, 0x0400 | 450)
        self.packet.put_word(69, 0x8003)
        self.packet.memory[65] = 4
        self.packet.response_error = 8
        feedback = self.motor.feedback()
        self.assertEqual((feedback.position, feedback.speed, feedback.load, feedback.current),
                         (2048, -5, -450, -3))
        self.assertEqual((feedback.status, feedback.response_error), (4, 8))
        self.assertFalse(feedback.clean)

    def test_centered_angle_is_used_in_display_and_csv(self):
        self.assertEqual(tool.position_degrees(2048), 0)
        self.assertAlmostEqual(tool.position_degrees(2022), -2.28515625)
        file = io.StringIO(newline="")
        recorder = tool.Recorder(file)
        self.packet.put_word(56, 2022)
        self.motor.config()
        with mock.patch("builtins.print") as output:
            tool.sample_motors([self.motor], recorder, display=True)
        self.assertIn("位置 -2.29°", output.call_args.args[0])
        file.seek(0)
        row = next(csv.DictReader(file))
        self.assertEqual(row["position_raw"], "2022")
        self.assertEqual(row["position_deg"], "-2.2852")

    def test_multiturn_feedback_is_temporarily_enabled_and_restored(self):
        self.packet.put_word(11, 0)
        self.packet.memory[18] = 0xE2
        motor = tool.Motor(self.packet, 20)
        feedback, config = motor.feedback(), motor.config()
        with self.assertRaisesRegex(tool.MotorError, "只返回单圈角度"):
            motor.validate(2054, feedback, config)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch("builtins.print"):
            tool.enable_full_feedback([motor], recorder)
            self.assertEqual(self.packet.memory[18], 0xF2)
            config = motor.config()
            motor.move(2054, motor.feedback(), config, speed=1, acceleration=1)
            self.assertEqual(self.packet.writes[-1], (42, 2054, 2))
            tool.stop_group([motor])
            self.assertTrue(tool.restore_feedback([motor], recorder))
        self.assertEqual(self.packet.memory[18], 0xE2)
        self.assertEqual(self.packet.memory[55], 1)
        self.assertTrue(all(address not in (9, 11, 44, 48, 55)
                            for address, _, _ in self.packet.writes))

    def test_single_turn_feedback_in_multiturn_mode_blocks_motion(self):
        self.packet.put_word(11, 0)
        self.packet.memory[18] = 0xE2
        motor = tool.Motor(self.packet, 20)
        with self.assertRaisesRegex(tool.MotorError, "只返回单圈角度"):
            motor.move(2054, motor.feedback(), motor.config(), speed=1, acceleration=1)
        self.assertEqual(self.packet.writes, [])
        self.assertEqual(self.packet.memory[40], 0)

    def test_multiturn_signed_position_encoding_for_move_and_hold(self):
        self.packet.put_word(11, 0)
        self.packet.put_word(56, 0x800A)
        motor = tool.Motor(self.packet, 20)
        feedback, config = motor.feedback(), motor.config()
        self.assertEqual(feedback.position, -10)
        motor.move(-6, feedback, config, speed=1, acceleration=1)
        position_writes = [value for address, value, _ in self.packet.writes if address == 42]
        self.assertEqual(position_writes, [0x800A, 0x8006])
        motor.stop()
        snapshots = tool.prepare_hold([motor])
        tool.hold_group([motor], snapshots, speed=1, acceleration=1)
        self.assertEqual(self.packet.sync_frames[-1], (42, [(20, b"\x0a\x80")]))

    def test_feedback_change_skips_unsafe_lock_and_active_torque(self):
        recorder = tool.Recorder(io.StringIO(newline=""))
        for lock, torque in ((0, 0), (1, 1)):
            with self.subTest(lock=lock, torque=torque):
                self.packet.memory[18] = 0xE2
                self.packet.memory[55] = lock
                self.packet.memory[40] = torque
                motor = tool.Motor(self.packet, 20)
                with mock.patch("builtins.print"):
                    tool.enable_full_feedback([motor], recorder)
                self.assertEqual(self.packet.memory[18], 0xE2)
                self.assertIsNone(motor.original_phase)
                self.assertEqual(self.packet.writes, [])

    def test_restore_does_not_write_if_lock_or_other_phase_bits_changed(self):
        recorder = tool.Recorder(io.StringIO(newline=""))
        for lock, phase in ((0, 0xF2), (1, 0xF3)):
            with self.subTest(lock=lock, phase=phase):
                self.packet.memory[18] = phase
                self.packet.memory[55] = lock
                motor = tool.Motor(self.packet, 20)
                motor.original_phase = 0xE2
                with mock.patch("builtins.print"):
                    self.assertFalse(tool.restore_feedback([motor], recorder))
                self.assertEqual(self.packet.memory[18], phase)
                self.assertEqual(self.packet.writes, [])

    def test_hold_uses_fresh_position_and_enables_torque(self):
        snapshots = tool.prepare_hold([self.motor])
        self.packet.put_word(56, 2052)
        tool.hold_group([self.motor], snapshots, speed=1, acceleration=1)
        self.assertEqual(self.packet.writes, [(41, 1, 1), (46, 1, 2), (42, 2052, 2)])
        self.assertEqual(self.motor.last_goal, 2052)
        self.assertEqual(self.packet.memory[40], 1)
        self.motor.stop()
        self.assertEqual(self.packet.memory[40], 0)

    def test_hold_synchronously_enables_when_goal_does_not_auto_enable(self):
        self.packet.auto_enable = False
        snapshots = tool.prepare_hold([self.motor])
        tool.hold_group([self.motor], snapshots, speed=1, acceleration=1)
        self.assertEqual([address for address, _ in self.packet.sync_frames], [41, 46, 42, 40])
        self.assertEqual(self.packet.memory[40], 1)

    def test_hold_refuses_enabled_torque_or_large_position_change(self):
        snapshots = tool.prepare_hold([self.motor])
        self.packet.put_word(56, 2060)
        with self.assertRaises(tool.MotorError):
            tool.hold_group([self.motor], snapshots, speed=1, acceleration=1)
        self.assertNotIn(42, [address for address, _, _ in self.packet.writes])
        self.packet.put_word(56, 2048)
        self.packet.memory[40] = 1
        with self.assertRaises(tool.MotorError):
            tool.prepare_hold([self.motor])

    def test_group_hold_checks_all_motors_before_writing(self):
        second = tool.Motor(self.packet, 21, -10.0, 10.0, 0, 0)
        config = second.config()
        with mock.patch.object(second, "config", return_value={**config, "torque": 1}), \
             self.assertRaises(tool.MotorError):
            tool.prepare_hold([self.motor, second])
        self.assertEqual(self.packet.sync_frames, [])
        self.assertEqual(self.packet.writes, [])

    def test_hold_uncertain_goal_write_still_attempts_torque_off(self):
        snapshots = tool.prepare_hold([self.motor])
        self.packet.fail_once = (42, 2048)
        with self.assertRaises(tool.MotorError):
            tool.hold_group([self.motor], snapshots, speed=1, acceleration=1)
        self.assertEqual(self.packet.memory[40], 1)
        self.assertTrue(self.motor.control_started)
        self.motor.stop()
        self.assertEqual(self.packet.memory[40], 0)

    def test_menu_position_test_executes_and_records_move(self):
        csv_file = io.StringIO(newline="")
        recorder = tool.Recorder(csv_file)
        motors = []
        args = SimpleNamespace(rate=5.0, min_deg=-10, max_deg=10, speed_raw=1, accel_raw=1,
                               expect_goal_torque_raw=None, expect_torque_limit_raw=None)
        with mock.patch.object(tool, "scan_motors", return_value=[20]), \
             mock.patch.object(tool, "menu_line", side_effect=["20", "3", "+5", "q"]), \
             mock.patch("builtins.print"):
            tool.run_menu(self.packet, motors, recorder, args)
        self.assertTrue(motors[0].control_started)
        self.assertEqual(self.packet.writes[-1], (42, 2105, 2))
        csv_file.seek(0)
        events = [row["event"] for row in csv.DictReader(csv_file)]
        self.assertIn("move_attempt", events)
        self.assertIn("move_sent", events)
        motors[0].stop()

    def test_read_failure_during_control_stops_test(self):
        self.motor.control_started = True
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch.object(self.motor, "feedback", side_effect=tool.MotorError("timeout")), \
             mock.patch("builtins.print"), self.assertRaises(tool.MotorError):
            tool.sample_motors([self.motor], recorder, display=False)
        self.motor.stop()
        self.assertEqual(self.packet.writes, [(40, 0, 1)])

    def test_confirmed_move_preloads_current_and_never_writes_torque_target(self):
        feedback, config = self.motor.feedback(), self.motor.config()
        self.motor.move(2059, feedback, config, speed=1, acceleration=1)
        self.assertEqual(self.packet.writes, [
            (41, 1, 1), (46, 1, 2), (42, 2048, 2), (40, 1, 1), (42, 2059, 2)
        ])
        self.assertEqual(self.packet.torque_before_writes[3], 1)
        self.assertTrue(all(not (address <= 44 < address + size or
                                 address <= 45 < address + size)
                            for address, _, size in self.packet.writes))
        self.assertEqual(self.motor.last_goal, 2059)
        self.assertEqual(self.motor.stop(), "已发送关闭扭矩并回读确认")
        self.assertEqual(self.packet.memory[40], 0)

    def test_torque_already_enabled_is_turned_off_on_exit_after_move(self):
        self.packet.memory[40] = 1
        feedback, config = self.motor.feedback(), self.motor.config()
        self.motor.move(2059, feedback, config, speed=1, acceleration=1)
        self.assertEqual(self.packet.writes, [(41, 1, 1), (46, 1, 2), (42, 2059, 2)])
        self.motor.stop()
        self.assertEqual(self.packet.memory[40], 0)

    def test_uncertain_enable_ack_still_attempts_torque_off(self):
        feedback, config = self.motor.feedback(), self.motor.config()
        self.packet.fail_once = (40, 1)
        with self.assertRaises(tool.MotorError):
            self.motor.move(2059, feedback, config, speed=1, acceleration=1)
        self.assertTrue(self.motor.control_started)
        self.motor.stop()
        self.assertEqual(self.packet.memory[40], 0)
        self.assertNotIn((42, 2059, 2), self.packet.writes)

    def test_bad_mode_resolution_status_or_limits_forbid_writes(self):
        feedback, config = self.motor.feedback(), self.motor.config()
        for changes in ({"mode": 1}, {"resolution": 2}, {"min_tick": 2000, "max_tick": 100},
                        {"goal_torque_raw": 1500}, {"torque_limit_raw": 1000}):
            with self.subTest(changes=changes), self.assertRaises(tool.MotorError):
                self.motor.validate(2059, feedback, {**config, **changes})
        with self.assertRaises(tool.MotorError):
            self.motor.validate(2200, feedback, config)
        self.packet.memory[65] = 4
        with self.assertRaises(tool.MotorError):
            self.motor.validate(2059, self.motor.feedback(), config)
        self.assertEqual(self.packet.writes, [])

    def test_moving_relative_target_uses_latest_position(self):
        self.packet.memory[40] = 1
        self.packet.memory[66] = 3
        self.packet.put_word(58, 10)
        feedback, config = self.motor.feedback(), self.motor.config()
        self.packet.put_word(56, 2060)
        target = self.motor.move(2070, feedback, config, speed=100, acceleration=10)
        self.assertEqual(target, 2082)
        self.assertEqual(self.packet.writes, [(41, 10, 1), (46, 100, 2), (42, 2082, 2)])

    def test_relative_move_checks_rebased_target_against_limits(self):
        self.packet.memory[40] = 1
        self.packet.memory[66] = 1
        feedback, config = self.motor.feedback(), self.motor.config()
        self.packet.put_word(56, 2145)
        with self.assertRaisesRegex(tool.MotorError, "安全范围"):
            self.motor.move(2070, feedback, config, speed=100, acceleration=10)
        self.assertEqual(self.packet.writes, [])

    def test_menu_needs_no_limits_but_requires_terminal(self):
        with mock.patch.object(tool.sys.stdin, "isatty", return_value=True):
            args = tool.parse_args([])
        self.assertIsNone(args.min_deg)
        self.assertIsNone(args.expect_goal_torque_raw)
        self.assertEqual(args.joint_limits_by_id[8], (-180, 180))
        with mock.patch.object(tool.sys.stdin, "isatty", return_value=False), \
             mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            tool.parse_args([])

    def test_speed_and_acceleration_argument_endpoints(self):
        with mock.patch.object(tool.sys.stdin, "isatty", return_value=True):
            for speed, accel in ((0, 0), (32767, 254)):
                with self.subTest(speed=speed, accel=accel):
                    args = tool.parse_args(["--speed-raw", str(speed), "--accel-raw", str(accel)])
                    self.assertEqual((args.speed_raw, args.accel_raw), (speed, accel))
            for speed, accel in ((-1, 1), (32768, 1), (1, -1), (1, 255)):
                with self.subTest(speed=speed, accel=accel), \
                     mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
                    tool.parse_args(["--speed-raw", str(speed), "--accel-raw", str(accel)])

    def test_hand_working_ranges_are_checked_per_motor(self):
        with mock.patch.object(tool.sys.stdin, "isatty", return_value=True):
            args = tool.parse_args([])
        expected = {motor_id: (-180, 180) for motor_id in range(16)}
        self.assertEqual(args.joint_limits_by_id, expected)
        for motor_id, (low, high) in expected.items():
            with self.subTest(motor_id=motor_id):
                motor = tool.configured_motor(self.packet, motor_id, args)
                feedback, config = motor.feedback(), motor.config()
                motor.validate(2048, feedback, config)
                for degrees in (low - 1, high + 1):
                    target = round(2048 + degrees / tool.POSITION_SCALE)
                    with self.assertRaises(tool.MotorError):
                        motor.validate(target, feedback, config)
        self.assertEqual(self.packet.writes, [])

    def test_outside_range_or_unknown_id_refuses_position_and_reset(self):
        with mock.patch.object(tool.sys.stdin, "isatty", return_value=True):
            args = tool.parse_args([])
        args.joint_limits_by_id[2] = (-22.2, 109)
        motor = tool.configured_motor(self.packet, 2, args)
        self.packet.put_word(56, round(2048 - 23 / tool.POSITION_SCALE))
        with self.assertRaisesRegex(tool.MotorError, "安全范围"):
            tool.prepare_reset([motor])
        unknown = tool.configured_motor(self.packet, 20, args)
        with self.assertRaisesRegex(tool.MotorError, "未配置工作范围"):
            unknown.validate(2048, unknown.feedback(), unknown.config())
        self.assertEqual(self.packet.writes, [])

    def test_global_limits_only_narrow_motor_range(self):
        with mock.patch.object(tool.sys.stdin, "isatty", return_value=True):
            args = tool.parse_args(["--min-deg", "-5", "--max-deg", "100"])
        args.joint_limits_by_id[9] = (-19.1, 65)
        motor = tool.configured_motor(self.packet, 9, args)
        self.assertEqual((motor.low_deg, motor.high_deg), (-5, 65))
        with self.assertRaisesRegex(tool.MotorError, "安全范围"):
            motor.validate(round(2048 + 70 / tool.POSITION_SCALE), motor.feedback(), motor.config())
        with mock.patch.object(tool.sys.stdin, "isatty", return_value=True):
            args = tool.parse_args(["--min-deg", "75", "--max-deg", "90"])
        args.joint_limits_by_id[9] = (-19.1, 65)
        motor = tool.configured_motor(self.packet, 9, args)
        with self.assertRaisesRegex(tool.MotorError, "没有有效交集"):
            motor.validate(2048, motor.feedback(), motor.config())
        self.assertEqual(self.packet.writes, [])

    def test_working_range_never_bypasses_incomplete_multiturn_feedback(self):
        with mock.patch.object(tool.sys.stdin, "isatty", return_value=True):
            args = tool.parse_args([])
        self.packet.put_word(11, 0)
        self.packet.memory[18] = 0xE2
        motor = tool.configured_motor(self.packet, 8, args)
        with self.assertRaisesRegex(tool.MotorError, "只返回单圈角度"):
            motor.validate(2048, motor.feedback(), motor.config())
        self.assertEqual(self.packet.writes, [])

    def test_bad_working_range_files_fail_closed(self):
        bad_inputs = (
            '{}', '{"limits_deg":{}}', '{"limits_deg":{"0":[10,-10]}}',
            '{"limits_deg":{"0":[false,10]}}', '{"limits_deg":{"0":[NaN,10]}}',
            '{"limits_deg":{"0":[0,10],"0":[0,20]}}',
            '{"limits_deg":{"01":[0,10]}}', '{"limits_deg":{"x":[0,10]}}',
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            for contents in bad_inputs:
                with self.subTest(contents=contents):
                    path.write_text(contents, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        tool.load_joint_limits(path)
            with mock.patch.object(tool.sys.stdin, "isatty", return_value=True), \
                 mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
                tool.parse_args(["--joint-limits", str(path)])

    def test_scan_checks_ids_0_to_31_and_keeps_responsive_error_ids(self):
        packet = mock.Mock()
        packet.ping.side_effect = lambda motor_id: (
            (123, 0, 4 if motor_id == 23 else 0) if motor_id in (20, 23) else (0, -6, 0)
        )
        with mock.patch("builtins.print"):
            self.assertEqual(tool.scan_motors(packet), [20, 23])
        self.assertEqual([call.args[0] for call in packet.ping.call_args_list], list(range(32)))

    def test_menu_rejects_unscanned_or_duplicate_ids_before_selecting(self):
        motors = []
        args = SimpleNamespace(min_deg=None, max_deg=None,
                               expect_goal_torque_raw=None, expect_torque_limit_raw=None)
        with mock.patch.object(tool, "menu_line", side_effect=["20,99", "20,20", "20,21"]), \
             mock.patch("builtins.print"):
            selected = tool.select_menu_motors([20, 21], motors, self.packet, None, args)
        self.assertEqual([motor.motor_id for motor in selected], [20, 21])
        self.assertEqual(self.packet.writes, [])

    def test_menu_hold_can_be_retried_after_preflight_rejection(self):
        motors = []
        args = SimpleNamespace(rate=5.0, min_deg=None, max_deg=None, speed_raw=1, accel_raw=1,
                               expect_goal_torque_raw=None, expect_torque_limit_raw=None)
        recorder = tool.Recorder(io.StringIO(newline=""))
        actual_prepare_hold = tool.prepare_hold
        attempts = []

        def prepare(selected):
            attempts.append(len(self.packet.sync_frames))
            if len(attempts) == 1:
                raise tool.MotorError("电机仍在移动")
            return actual_prepare_hold(selected)

        with mock.patch.object(tool, "scan_motors", return_value=[20]), \
             mock.patch.object(tool, "menu_line", side_effect=["20", "1", "", "", "q"]), \
             mock.patch.object(tool, "prepare_hold", side_effect=prepare), \
             mock.patch("builtins.print"):
            tool.run_menu(self.packet, motors, recorder, args)
        self.assertEqual(attempts, [1, 1])
        self.assertEqual([address for address, _ in self.packet.sync_frames], [40, 41, 46, 42])
        self.assertEqual(motors[0].last_goal, 2048)

    def test_id_selection_accepts_comma_or_spaces_and_rejects_duplicates(self):
        self.assertEqual(tool.parse_ids("20,21 22 23"), [20, 21, 22, 23])
        with self.assertRaises(ValueError):
            tool.parse_ids("20,21,20")

    def test_id_limit_fits_one_sdk_sync_packet(self):
        ids = [str(motor_id) for motor_id in range(tool.MAX_SYNC_IDS)]
        self.assertEqual(len(tool.parse_ids(",".join(ids))), tool.MAX_SYNC_IDS)
        with self.assertRaises(ValueError):
            tool.parse_ids(",".join(ids + [str(tool.MAX_SYNC_IDS)]))

    def test_move_with_multiple_ids_is_rejected_without_writes(self):
        recorder = tool.Recorder(io.StringIO(newline=""))
        args = SimpleNamespace(rate=5.0, min_deg=-10, max_deg=10, speed_raw=1, accel_raw=1,
                               expect_goal_torque_raw=None, expect_torque_limit_raw=None)
        with mock.patch.object(tool, "scan_motors", return_value=[20, 21]), \
             mock.patch.object(tool, "menu_line", side_effect=["20,21", "3", "q"]), \
             mock.patch("builtins.print"):
            tool.run_menu(self.packet, [], recorder, args)
        self.assertEqual(self.packet.writes, [])

    def test_optional_range_must_have_both_limits(self):
        with mock.patch.object(tool.sys.stdin, "isatty", return_value=True), \
             mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            tool.parse_args(["--min-deg", "170"])

    def test_motion_over_one_degree_keeps_motor_limits(self):
        motor = tool.Motor(self.packet, 20)
        feedback, config = motor.feedback(), motor.config()
        target = tool.target_from_offset("+5", feedback)
        self.assertEqual(target, 2105)
        motor.validate(target, feedback, config)
        with self.assertRaises(tool.MotorError):
            motor.validate(target, feedback, {**config, "max_tick": 2050})
        self.assertEqual(self.packet.writes, [])

    def test_parse_deadzone_accepts_one_or_two_values(self):
        for text, expected in (("0", (0, 0)), ("16", (16, 16)), ("1 2", (1, 2)),
                               ("2, 1", (2, 1))):
            with self.subTest(text=text):
                self.assertEqual(tool.parse_deadzone(text), expected)
        for text in ("", "17", "-1", "1 2 3", "1.5", "abc"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                tool.parse_deadzone(text)

    def test_half_degree_steps_are_valid_in_both_directions(self):
        motor = tool.Motor(self.packet, 20)
        feedback, config = motor.feedback(), motor.config()
        for offset, expected in (("+0.5", 2054), ("-0.5", 2042)):
            with self.subTest(offset=offset):
                target = tool.target_from_offset(offset, feedback)
                self.assertEqual(target, expected)
                motor.validate(target, feedback, config)
        self.assertEqual(self.packet.writes, [])

    def test_feedback_after_simple_motion_needs_no_range(self):
        motor = tool.Motor(self.packet, 20)
        motor.config()
        motor.control_started = True
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch("builtins.print"):
            tool.sample_motors([motor], recorder, display=False)
        self.assertEqual(self.packet.writes, [])

    def test_log_does_not_invent_feedback_on_error(self):
        csv_file = io.StringIO(newline="")
        recorder = tool.Recorder(csv_file)
        recorder.record("read_error", message="timeout", motor_id=20)
        csv_file.seek(0)
        row = next(csv.DictReader(csv_file))
        self.assertEqual(row["position_raw"], "")
        self.assertEqual(row["current_A"], "")
        self.assertEqual(row["message"], "timeout")

    def test_out_of_range_feedback_stops_control(self):
        self.motor.config()
        self.motor.control_started = True
        self.packet.put_word(56, 2300)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch("builtins.print"), self.assertRaises(tool.MotorError):
            tool.sample_motors([self.motor], recorder, display=False)
        self.motor.stop()
        self.assertEqual(self.packet.writes, [(40, 0, 1)])

    def test_menu_readonly_with_simulated_serial_device(self):
        with SerialEmulator() as servo, tempfile.TemporaryDirectory() as tmp:
            servo.memory[40] = 1
            log_path = Path(tmp) / "sample.csv"
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, log_path, input_slave)
            try:
                os.write(input_master, b"20\n")
                self.assertTrue(servo.saw_feedback.wait(3), "simulated servo did not receive feedback read")
                os.write(input_master, b"q\n")
                output, errors = process.communicate(timeout=3)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 0, errors)
            self.assertIn("未修改扭矩", output)
            self.assertTrue(servo.instructions)
            self.assertEqual(set(servo.instructions), {2})
            self.assertEqual(servo.memory[40], 1)
            with log_path.open(encoding="utf-8", newline="") as file:
                samples = [row for row in csv.DictReader(file) if row["event"] == "sample"]
            self.assertTrue(samples)
            self.assertEqual(samples[0]["position_raw"], "2048")
            self.assertEqual(samples[0]["current_A"], "0.13")

    def test_deadzone_save_survives_power_cycle_and_releases_only_selection(self):
        with SerialEmulator((20, 21, 22)) as servo, tempfile.TemporaryDirectory() as tmp:
            servo.memories[20][40] = 1
            servo.memories[21][40] = 1
            servo.memories[20][26:28] = b"\x00\x01"
            servo.memories[21][26:28] = b"\x05\x06"
            servo.memories[22][26:28] = b"\x02\x00"
            for motor_id in (20, 21, 22):
                servo.saved_deadzones[motor_id][:] = servo.memories[motor_id][26:28]
            input_master, input_slave = pty.openpty()
            log_path = Path(tmp) / "deadzone.csv"
            process = launch_menu(servo, log_path, input_slave)
            try:
                os.write(input_master, b"20,22\n")
                self.assertTrue(servo.saw_feedback.wait(3))
                os.write(input_master, b"6\n")
                self.assertTrue(servo.saw_deadzone_read.wait(3))
                os.write(input_master, b"3 4\n")
                self.assertTrue(servo.saw_deadzone_write.wait(3))
                os.write(input_master, b"q\n")
                output, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 0, errors)
            self.assertIn("死区已写入 EEPROM 并回读", output)
            self.assertTrue(all(address == 40 for address, _ in servo.sync_frames))
            self.assertTrue(all({motor_id for motor_id, _ in records} == {20, 22}
                                for _, records in servo.sync_frames))
            self.assertEqual(servo.memories[21][26:28], b"\x05\x06")
            self.assertEqual([servo.memories[motor_id][40] for motor_id in (20, 21, 22)], [0, 1, 0])
            self.assertTrue(all(memory[55] == 1 for memory in servo.memories.values()))
            writes = [item for item in servo.write_details if item[1] == 26]
            self.assertEqual([(motor_id, values, torque, lock)
                              for motor_id, _, values, torque, lock in writes],
                             [(20, b"\x03\x04", 0, 0), (22, b"\x03\x04", 0, 0)])
            servo.memories[20][26:28] = b"\x07\x07"  # Simulate a later volatile change.
            servo.power_cycle()
            self.assertEqual([bytes(servo.memories[motor_id][26:28]) for motor_id in (20, 21, 22)],
                             [b"\x03\x04", b"\x05\x06", b"\x03\x04"])
            with log_path.open(encoding="utf-8", newline="") as file:
                attempts = [row for row in csv.DictReader(file) if row["event"] == "deadzone_attempt"]
            self.assertEqual({row["motor_id"]: row["message"] for row in attempts},
                             {"20": "0,1 -> 3,4", "22": "2,0 -> 3,4"})

    def test_deadzone_rejects_unlocked_eeprom_without_writes(self):
        self.packet.memory[55] = 0
        args = SimpleNamespace(rate=5.0, min_deg=None, max_deg=None, speed_raw=1, accel_raw=1,
                               expect_goal_torque_raw=None, expect_torque_limit_raw=None)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch.object(tool, "scan_motors", return_value=[20]), \
             mock.patch.object(tool, "menu_line", side_effect=["20", "6", "1", "q"]), \
             mock.patch("builtins.print") as output:
            tool.run_menu(self.packet, [], recorder, args)
        self.assertTrue(any("写锁不为 1" in str(call) for call in output.call_args_list))
        self.assertEqual(self.packet.writes, [])

    def test_partial_deadzone_write_reports_failure(self):
        with SerialEmulator((20, 21)) as servo, tempfile.TemporaryDirectory() as tmp:
            servo.drop_once.add((26, 21))
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "deadzone_failure.csv", input_slave)
            try:
                os.write(input_master, b"20,21\n")
                self.assertTrue(servo.saw_feedback.wait(3))
                os.write(input_master, b"6\n")
                self.assertTrue(servo.saw_deadzone_read.wait(3))
                os.write(input_master, b"1\n")
                _, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 1)
            self.assertIn("部分电机可能已修改", errors)
            self.assertEqual(servo.memories[20][26:28], b"\x01\x01")
            self.assertEqual(servo.memories[21][26:28], b"\x00\x00")
            self.assertTrue(all(memory[40] == 0 and memory[55] == 1
                                for memory in servo.memories.values()))

    def test_deadzone_save_relocks_after_lost_acknowledgement(self):
        ids = (20,)
        with SerialEmulator(ids) as servo, tempfile.TemporaryDirectory() as tmp:
            servo.drop_ack_once.add((26, 20))
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "deadzone_lost_ack.csv", input_slave)
            try:
                os.write(input_master, b"20\n")
                self.assertTrue(servo.saw_feedback.wait(3))
                os.write(input_master, b"6\n")
                self.assertTrue(servo.saw_deadzone_read.wait(3))
                os.write(input_master, b"2 3\n")
                _, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 1)
            self.assertIn("部分电机可能已修改", errors)
            self.assertEqual(servo.memory[55], 1)
            self.assertEqual(servo.saved_deadzones[20], b"\x02\x03")

    def test_deadzone_save_persists_even_when_live_values_already_match(self):
        with SerialEmulator((20,)) as servo:
            servo.saved_deadzones[20][:] = b"\x01\x01"
            servo.memory[26:28] = b"\x02\x02"  # Already changed without saving.
            port = tool.PortHandler(os.ttyname(servo.slave))
            self.assertTrue(port.setBaudRate(1000000))
            try:
                packet = tool.sms_sts(port)
                motor = tool.Motor(packet, 20)
                previous, torque = tool.prepare_deadzone_save([motor], [motor])
                with mock.patch("builtins.print"):
                    tool.save_deadzones([motor], previous, torque, 2, 2,
                                        tool.Recorder(io.StringIO(newline="")))
                servo.power_cycle()
                self.assertEqual(servo.memory[26:28], b"\x02\x02")
            finally:
                port.closePort()

    def test_interrupted_deadzone_save_attempts_to_relock(self):
        motor = tool.Motor(self.packet, 20)
        previous, torque = tool.prepare_deadzone_save([motor], [motor])
        original_write = motor.write

        def interrupt_after_save(address, value, size):
            original_write(address, value, size)
            if address == 26:
                raise KeyboardInterrupt

        with mock.patch.object(motor, "write", side_effect=interrupt_after_save):
            with self.assertRaises(KeyboardInterrupt):
                tool.save_deadzones([motor], previous, torque, 3, 4,
                                    tool.Recorder(io.StringIO(newline="")))
        self.assertEqual(self.packet.memory[55], 1)
        self.assertFalse(motor.eeprom_unlock_pending)
        self.assertTrue(motor.control_started)

    def test_deadzone_secondary_id_conflict_does_not_release_or_write(self):
        with SerialEmulator((20, 21)) as servo:
            servo.memories[20][40] = 1
            servo.memories[21][7] = 20
            port = tool.PortHandler(os.ttyname(servo.slave))
            self.assertTrue(port.setBaudRate(1000000))
            try:
                packet = tool.sms_sts(port)
                motors = [tool.Motor(packet, motor_id) for motor_id in (20, 21)]
                with self.assertRaisesRegex(tool.MotorError, "副 ID 20"):
                    tool.prepare_deadzone_save(motors, [motors[0]])
                self.assertEqual(servo.memories[20][40], 1)
                self.assertEqual(servo.writes, [])
                self.assertEqual(servo.sync_frames, [])
            finally:
                port.closePort()

    def test_reverse_direction_batch_saves_and_preserves_unselected_motor(self):
        with SerialEmulator((20, 21, 22)) as servo:
            servo.memories[20][18] = 0x74
            servo.memories[22][18] = 0xE2
            servo.memories[20][31:33] = b"\x9f\x84"
            servo.memories[22][31:33] = b"\x23\x01"
            servo.memories[20][40] = 1
            port = tool.PortHandler(os.ttyname(servo.slave))
            self.assertTrue(port.setBaudRate(1000000))
            try:
                packet = tool.sms_sts(port)
                motors = [tool.Motor(packet, motor_id) for motor_id in (20, 21, 22)]
                selected = [motors[0], motors[2]]
                log = io.StringIO(newline="")
                recorder = tool.Recorder(log)
                previous = tool.prepare_direction_reverse(motors, selected)
                with mock.patch("builtins.print"):
                    tool.reverse_directions(motors, selected, previous, recorder)
                self.assertEqual([servo.memories[i][18] for i in (20, 21, 22)], [0xF2, 0x10, 0x64])
                writes = [entry for entry in servo.write_details if entry[1] == 18]
                self.assertEqual([(i, value, torque, lock) for i, _, value, torque, lock in writes],
                                 [(20, b"\xf2", 0, 0), (22, b"\x64", 0, 0)])
                self.assertNotIn(42, [entry[1] for entry in servo.write_details])
                self.assertNotIn(31, [entry[1] for entry in servo.write_details])
                self.assertTrue(all(servo.memories[i][40] == 0 and servo.memories[i][55] == 1
                                    for i in (20, 22)))
                log.seek(0)
                rows = list(csv.DictReader(log))
                for motor_id, offset in (("20", "0x849F"), ("22", "0x0123")):
                    before = next(row for row in rows if row["motor_id"] == motor_id
                                  and row["event"] == "direction_before")
                    after = next(row for row in rows if row["motor_id"] == motor_id
                                 and row["event"] == "direction_saved")
                    self.assertIn(offset, before["message"])
                    self.assertIn(offset, after["message"])
                servo.power_cycle()
                self.assertEqual([servo.memories[i][18] for i in (20, 21, 22)], [0xF2, 0x10, 0x64])
                previous = tool.prepare_direction_reverse(motors, selected)
                with mock.patch("builtins.print"):
                    tool.reverse_directions(motors, selected, previous, recorder)
                self.assertEqual([servo.memories[i][18] for i in (20, 22)], [0x74, 0xE2])
            finally:
                port.closePort()

    def test_reverse_direction_rejects_stale_preview_and_invalid_result(self):
        motor = tool.Motor(self.packet, 20)
        recorder = tool.Recorder(io.StringIO(newline=""))
        previous = tool.prepare_direction_reverse([motor], [motor])
        self.packet.memory[18] = 0x74
        with self.assertRaisesRegex(tool.MotorError, "已变化"):
            tool.reverse_directions([motor], [motor], previous, recorder)
        self.assertEqual(self.packet.writes, [])
        self.packet.memory[18] = 0x79  # Reversal would produce the invalid value 0xff.
        with self.assertRaisesRegex(tool.MotorError, "超出允许范围"):
            tool.prepare_direction_reverse([motor], [motor])
        self.assertEqual(self.packet.writes, [])

    def test_reverse_direction_needs_offset_backup_before_writing(self):
        motor = tool.Motor(self.packet, 20)
        previous = tool.prepare_direction_reverse([motor], [motor])
        original_read = motor.read

        def read(address, length, require_clean=True):
            if address == 31:
                raise tool.MotorError("位置偏移读取失败")
            return original_read(address, length, require_clean=require_clean)

        with mock.patch.object(motor, "read", side_effect=read), \
             self.assertRaisesRegex(tool.MotorError, "位置偏移读取失败"):
            tool.reverse_directions([motor], [motor], previous,
                                    tool.Recorder(io.StringIO(newline="")))
        self.assertEqual(self.packet.writes, [])

    def test_reverse_direction_waits_for_transient_feedback_to_settle(self):
        motor = tool.Motor(self.packet, 20)
        previous = tool.prepare_direction_reverse([motor], [motor])
        original_feedback = motor.feedback
        transient_reads = []

        def feedback():
            current = original_feedback()
            if self.packet.memory[18] == 0x96 and not transient_reads:
                transient_reads.append(True)
                return replace(current, moving=1, speed=4)
            return current

        with mock.patch.object(motor, "feedback", side_effect=feedback), \
             mock.patch("builtins.print"):
            tool.reverse_directions([motor], [motor], previous,
                                    tool.Recorder(io.StringIO(newline="")))
        self.assertEqual(self.packet.memory[18], 0x96)
        self.assertEqual(self.packet.memory[55], 1)
        self.assertEqual(len(transient_reads), 1)

    def test_reverse_direction_lost_write_ack_relocks_and_stops_batch(self):
        with SerialEmulator((20, 21)) as servo:
            servo.memories[20][18] = 0x74
            servo.memories[21][18] = 0x74
            servo.drop_ack_once.add((18, 20))
            port = tool.PortHandler(os.ttyname(servo.slave))
            self.assertTrue(port.setBaudRate(1000000))
            try:
                packet = tool.sms_sts(port)
                motors = [tool.Motor(packet, motor_id) for motor_id in (20, 21)]
                previous = tool.prepare_direction_reverse(motors, motors)
                with self.assertRaisesRegex(tool.MotorError, "部分电机可能已修改"):
                    tool.reverse_directions(motors, motors, previous,
                                            tool.Recorder(io.StringIO(newline="")))
                self.assertEqual([servo.memories[i][18] for i in (20, 21)], [0xF2, 0x74])
                self.assertTrue(all(servo.memories[i][55] == 1 for i in (20, 21)))
            finally:
                port.closePort()

    def test_reverse_direction_menu_cancel_leaves_motor_unchanged(self):
        args = SimpleNamespace(rate=5.0, min_deg=None, max_deg=None, speed_raw=1, accel_raw=1,
                               expect_goal_torque_raw=None, expect_torque_limit_raw=None)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch.object(tool, "scan_motors", return_value=[20]), \
             mock.patch.object(tool, "menu_line", side_effect=["20", "9", "", "q"]), \
             mock.patch("builtins.print"):
            tool.run_menu(self.packet, [], recorder, args)
        self.assertEqual(self.packet.writes, [])

    def test_reverse_direction_menu_saves_confirmed_selection(self):
        args = SimpleNamespace(rate=5.0, min_deg=None, max_deg=None, speed_raw=1, accel_raw=1,
                               expect_goal_torque_raw=None, expect_torque_limit_raw=None)
        log = io.StringIO(newline="")
        recorder = tool.Recorder(log)
        with mock.patch.object(tool, "scan_motors", return_value=[20]), \
             mock.patch.object(tool, "menu_line", side_effect=["20", "9", "reverse", "q"]), \
             mock.patch("builtins.print"):
            tool.run_menu(self.packet, [], recorder, args)
        self.assertEqual(self.packet.memory[18], 0x96)
        self.assertEqual(self.packet.memory[55], 1)
        self.assertEqual([address for address, _, _ in self.packet.writes], [55, 18, 55])
        log.seek(0)
        self.assertIn("direction_saved", [row["event"] for row in csv.DictReader(log)])

    def test_parse_gain_accepts_one_pid_value(self):
        for text, expected in (("P 30", (50, 30)), ("d 70", (51, 70)), ("I 2", (52, 2)),
                               ("p 0", (50, 0)), ("D 254", (51, 254))):
            with self.subTest(text=text):
                self.assertEqual(tool.parse_gain(text), expected)
        for text in ("", "P", "I -1", "p -1", "d 255", "p 1 2", "p 1.5"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                tool.parse_gain(text)

    def test_parse_gains_uses_pid_order_and_rejects_invalid_input(self):
        self.assertEqual(tool.parse_gains("30 4 35"), {50: 30, 52: 4, 51: 35})
        self.assertEqual(tool.parse_gains("30,4,35"), {50: 30, 52: 4, 51: 35})
        self.assertEqual(tool.parse_gains("i 4"), {52: 4})
        for text in ("", "30 4", "30 4 35 40", "30 -1 35", "30 256 35", "p 1 2"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                tool.parse_gains(text)

    def test_repeated_gain_changes_restore_original_per_parameter(self):
        self.packet.memory[50:52] = b"\x20\x28"
        motor = tool.Motor(self.packet, 20)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch("builtins.print"):
            tool.set_gain([motor], [motor], 50, 30, recorder)
            tool.set_gain([motor], [motor], 51, 70, recorder)
            tool.set_gain([motor], [motor], 50, 28, recorder)
            self.assertEqual(motor.original_gains, {50: 32, 51: 40})
            self.assertTrue(tool.restore_gains([motor], [motor], recorder))
        self.assertEqual(self.packet.memory[50:52], b"\x20\x28")
        self.assertEqual(motor.original_gains, {})
        self.assertEqual({address for address, _, _ in self.packet.writes}, {50, 51})
        self.assertEqual(self.packet.memory[40], 0)

    def test_batch_pid_temporary_and_permanent_save_with_distinct_motors(self):
        ids = (20, 21, 22)
        servo = SerialEmulator(ids)
        initial = {20: (32, 40, 1), 21: (45, 46, 2), 22: (50, 60, 3)}
        for motor_id in ids:
            memory = servo.memories[motor_id]
            memory[7] = motor_id
            memory[21:24] = bytes(initial[motor_id])
            memory[50:53] = bytes(initial[motor_id])
        with servo:
            port = tool.PortHandler(os.ttyname(servo.slave))
            self.assertTrue(port.setBaudRate(1000000))
            try:
                packet = tool.sms_sts(port)
                motors = [tool.Motor(packet, motor_id) for motor_id in ids]
                selected = [motors[0], motors[2]]
                recorder = tool.Recorder(io.StringIO(newline=""))
                with mock.patch("builtins.print"):
                    for address, value in tool.parse_gains("30 4 35").items():
                        tool.set_gain(motors, selected, address, value, recorder)
                    self.assertTrue(tool.restore_gains(motors, selected, recorder))
                for motor_id in ids:
                    self.assertEqual(tuple(servo.memories[motor_id][50:53]), initial[motor_id])
                    self.assertEqual(tuple(servo.saved_gains[motor_id]), initial[motor_id])

                with mock.patch("builtins.print"):
                    tool.set_gain_values(motors, selected, 50, [28, 29], recorder)
                    tool.set_gain_values(motors, selected, 52, [4, 5], recorder)
                    for motor_id in (20, 22):
                        servo.memories[motor_id][40] = 1
                    requests = [{address: servo.memories[motor.motor_id][address]
                                 for address in (50, 51, 52)} for motor in selected]
                    tool.save_gains(motors, selected, requests, recorder)
                    self.assertTrue(tool.restore_gains(motors, motors, recorder))
                    tool.set_gain(motors, selected, 50, 31, recorder)
                    self.assertTrue(tool.restore_gains(motors, motors, recorder))
                self.assertEqual(tuple(servo.saved_gains[20]), (28, 40, 4))
                self.assertEqual(tuple(servo.saved_gains[22]), (29, 60, 5))
                self.assertEqual(tuple(servo.saved_gains[21]), initial[21])
                self.assertEqual(tuple(servo.memories[20][50:53]), (28, 40, 4))
                self.assertEqual(tuple(servo.memories[22][50:53]), (29, 60, 5))
                self.assertEqual(tuple(servo.memories[21][50:53]), initial[21])
                self.assertEqual([servo.memories[motor_id][40] for motor_id in ids], [0, 0, 0])
                self.assertTrue(all(servo.memories[motor_id][55] == 1 for motor_id in ids))
                eeprom_writes = [item for item in servo.write_details if 21 <= item[1] <= 23]
                self.assertEqual(len(eeprom_writes), 6)
                self.assertTrue(all(motor_id in (20, 22) and torque == 0 and lock == 0
                                    for motor_id, _, _, torque, lock in eeprom_writes))
            finally:
                port.closePort()

    def test_save_pid_menu_saves_current_temporary_values(self):
        self.packet.memory[21:24] = bytes((32, 40, 0))
        self.packet.memory[50:53] = bytes((32, 40, 0))
        motors = []
        args = SimpleNamespace(rate=5.0, min_deg=None, max_deg=None, speed_raw=1, accel_raw=1,
                               expect_goal_torque_raw=None, expect_torque_limit_raw=None)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch.object(tool, "scan_motors", return_value=[20]), \
             mock.patch.object(tool, "menu_line", side_effect=["all", "7", "30 4 35", "8", "s", "q"]), \
             mock.patch("builtins.print"):
            tool.run_menu(self.packet, motors, recorder, args)
            self.assertTrue(tool.restore_gains(motors, motors, recorder))
        self.assertEqual(self.packet.memory[21:24], bytes((30, 35, 4)))
        self.assertEqual(self.packet.memory[50:53], bytes((30, 35, 4)))
        self.assertEqual(motors[0].original_gains, {})
        self.assertEqual(self.packet.memory[55], 1)

    def test_failed_permanent_write_relocks_and_reports_partial_save(self):
        self.packet.memory[21:24] = bytes((32, 40, 0))
        self.packet.memory[50:53] = bytes((32, 40, 0))
        self.packet.fail_once = (22, 35)
        motor = tool.Motor(self.packet, 20)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with self.assertRaisesRegex(tool.MotorError, "部分参数可能已保存"):
            tool.save_gains([motor], [motor], [{50: 30, 51: 35, 52: 4}], recorder)
        self.assertEqual(self.packet.memory[55], 1)
        self.assertFalse(motor.eeprom_unlock_pending)
        self.assertNotIn((23, 4, 1), self.packet.writes)
        self.assertEqual(self.packet.memory[40], 0)

    def test_saving_one_gain_preserves_other_temporary_changes(self):
        self.packet.memory[21:24] = bytes((32, 40, 0))
        self.packet.memory[50:53] = bytes((32, 40, 0))
        motor = tool.Motor(self.packet, 20)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch("builtins.print"):
            tool.set_gain([motor], [motor], 50, 30, recorder)
            tool.set_gain([motor], [motor], 52, 4, recorder)
            tool.save_gains([motor], [motor], [{50: 30}], recorder)
            self.assertEqual(motor.original_gains, {52: 0})
            self.assertTrue(tool.restore_gains([motor], [motor], recorder))
        self.assertEqual(self.packet.memory[21:24], bytes((30, 40, 0)))
        self.assertEqual(self.packet.memory[50:53], bytes((30, 40, 0)))

    def test_interrupted_permanent_write_attempts_relock(self):
        motor = tool.Motor(self.packet, 20)
        recorder = tool.Recorder(io.StringIO(newline=""))
        original_write = motor.write

        def interrupt_after_write(address, value, size):
            original_write(address, value, size)
            if address == 21:
                raise KeyboardInterrupt

        with mock.patch.object(motor, "write", side_effect=interrupt_after_write):
            with self.assertRaises(KeyboardInterrupt):
                tool.save_gains([motor], [motor], [{50: 30, 51: 35}], recorder)
        self.assertEqual(self.packet.memory[55], 1)
        self.assertFalse(motor.eeprom_unlock_pending)

    def test_failed_relock_can_be_retried_during_cleanup(self):
        self.packet.fail_once = (55, 1)
        motor = tool.Motor(self.packet, 20)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with self.assertRaisesRegex(tool.MotorError, "写锁未确认恢复"):
            tool.save_gains([motor], [motor], [{50: 30}], recorder)
        self.assertTrue(motor.eeprom_unlock_pending)
        with mock.patch("builtins.print"):
            self.assertTrue(tool.relock_pending_eeprom([motor]))
        self.assertFalse(motor.eeprom_unlock_pending)
        self.assertEqual(self.packet.memory[55], 1)

    def test_permanent_save_allows_motion_but_requires_locked_eeprom(self):
        motor = tool.Motor(self.packet, 20)
        recorder = tool.Recorder(io.StringIO(newline=""))
        self.packet.memory[40] = 1
        self.packet.memory[66] = 1
        self.packet.put_word(58, 10)
        self.packet.memory[55] = 0
        with self.assertRaisesRegex(tool.MotorError, "写锁不是 1"):
            tool.save_gains([motor], [motor], [{50: 30}], recorder)
        self.assertEqual(self.packet.writes, [])
        self.packet.memory[55] = 1
        with mock.patch("builtins.print"):
            tool.save_gains([motor], [motor], [{50: 30}], recorder)
        self.assertEqual(self.packet.memory[40], 0)
        self.assertEqual(self.packet.memory[55], 1)
        self.assertEqual((self.packet.memory[21], self.packet.memory[50]), (30, 30))
        self.assertLess(self.packet.writes.index((40, 0, 1)),
                        self.packet.writes.index((21, 30, 1)))

    def test_gain_rejects_secondary_id_collision_before_writes(self):
        self.packet.memory[7] = 20
        self.packet.memory[50] = 32
        motors = [tool.Motor(self.packet, 20), tool.Motor(self.packet, 21)]
        recorder = tool.Recorder(io.StringIO(newline=""))
        with self.assertRaisesRegex(tool.MotorError, "副 ID 20"):
            tool.set_gain(motors, [motors[0]], 50, 30, recorder)
        self.assertEqual(self.packet.writes, [])
        self.assertEqual(motors[0].original_gains, {})

    def test_gain_restore_does_not_overwrite_external_changes(self):
        self.packet.memory[50] = 32
        motor = tool.Motor(self.packet, 20)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch("builtins.print"):
            tool.set_gain([motor], [motor], 50, 30, recorder)
            self.packet.memory[50] = 99
            with mock.patch("sys.stderr", new_callable=io.StringIO):
                self.assertFalse(tool.restore_gains([motor], [motor], recorder))
        self.assertEqual(self.packet.memory[50], 99)
        self.assertEqual(motor.original_gains, {50: 32})

    def test_gain_restore_refuses_changed_control_mode(self):
        self.packet.memory[50] = 32
        motor = tool.Motor(self.packet, 20)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch("builtins.print"):
            tool.set_gain([motor], [motor], 50, 30, recorder)
            self.packet.memory[33] = 1
            with mock.patch("sys.stderr", new_callable=io.StringIO):
                self.assertFalse(tool.restore_gains([motor], [motor], recorder))
        self.assertEqual(self.packet.memory[50], 30)
        self.assertEqual(motor.original_gains, {50: 32})

    def test_gain_restore_failure_is_reported_and_keeps_original(self):
        self.packet.memory[50] = 32
        motor = tool.Motor(self.packet, 20)
        csv_file = io.StringIO(newline="")
        recorder = tool.Recorder(csv_file)
        with mock.patch("builtins.print"):
            tool.set_gain([motor], [motor], 50, 30, recorder)
            with mock.patch.object(tool, "sync_write", side_effect=tool.MotorError("通信失败")), \
                 mock.patch("sys.stderr", new_callable=io.StringIO):
                self.assertFalse(tool.restore_gains([motor], [motor], recorder))
        self.assertEqual(self.packet.memory[50], 30)
        self.assertEqual(motor.original_gains, {50: 32})
        csv_file.seek(0)
        self.assertIn("gain_restore_error", [row["event"] for row in csv.DictReader(csv_file)])

    def test_cleanup_reports_when_serial_input_cannot_be_cleared(self):
        port = SimpleNamespace(is_using=True, ser=mock.Mock())
        port.ser.reset_input_buffer.side_effect = OSError("串口断开")
        with mock.patch.object(tool.time, "sleep"), mock.patch("sys.stderr", new_callable=io.StringIO):
            self.assertFalse(tool.prepare_serial_cleanup(port, uncertain=True))
        self.assertFalse(port.is_using)

    def test_main_skips_gain_restore_if_interrupted_input_cannot_be_cleared(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(log=Path(tmp) / "failed_cleanup.csv", baud=1000000,
                                   device="unused")
            port = mock.Mock()
            port.is_open = True
            port.is_using = True
            port.setBaudRate.return_value = True
            port.ser.reset_input_buffer.side_effect = OSError("串口断开")
            motor = SimpleNamespace(motor_id=20, monitored=True, control_started=False,
                                    last_goal=None, original_gains={50: 32}, original_phase=None)

            def interrupted(packet, motors, recorder, options):
                motors.append(motor)
                raise KeyboardInterrupt

            with mock.patch.object(tool, "parse_args", return_value=args), \
                 mock.patch.object(tool, "PortHandler", return_value=port), \
                 mock.patch.object(tool, "sms_sts"), \
                 mock.patch.object(tool, "run_menu", side_effect=interrupted), \
                 mock.patch.object(tool, "stop_group", return_value={20: "未修改扭矩"}), \
                 mock.patch.object(tool, "restore_gains") as restore, \
                 mock.patch.object(tool, "restore_feedback") as restore_phase, \
                 mock.patch.object(tool.time, "sleep"), mock.patch("sys.stdout", new_callable=io.StringIO), \
                 mock.patch("sys.stderr", new_callable=io.StringIO) as errors:
                self.assertEqual(tool.main([]), 1)
            restore.assert_not_called()
            restore_phase.assert_not_called()
            self.assertIn("无法安全恢复 P/D 或相位", errors.getvalue())

    def test_gain_menu_r_restores_before_exit(self):
        self.packet.memory[50:52] = b"\x20\x28"
        motors = []
        args = SimpleNamespace(rate=5.0, min_deg=None, max_deg=None, speed_raw=1, accel_raw=1,
                               expect_goal_torque_raw=None, expect_torque_limit_raw=None)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch.object(tool, "scan_motors", return_value=[20]), \
             mock.patch.object(tool, "menu_line", side_effect=["20", "7", "p 30", "7", "r", "q"]), \
             mock.patch("builtins.print"):
            tool.run_menu(self.packet, motors, recorder, args)
        self.assertEqual(self.packet.memory[50:52], b"\x20\x28")
        self.assertEqual(motors[0].original_gains, {})
        self.assertEqual(self.packet.sync_frames, [(50, [(20, b"\x1e")]), (50, [(20, b"\x20")])])

    def test_uncertain_gain_write_can_restore_original(self):
        self.packet.memory[50] = 32
        self.packet.fail_once = (50, 30)
        motor = tool.Motor(self.packet, 20)
        recorder = tool.Recorder(io.StringIO(newline=""))
        with self.assertRaisesRegex(tool.MotorError, "部分电机可能已修改"):
            tool.set_gain([motor], [motor], 50, 30, recorder)
        self.assertEqual(self.packet.memory[50], 30)
        with mock.patch("builtins.print"):
            self.assertTrue(tool.restore_gains([motor], [motor], recorder))
        self.assertEqual(self.packet.memory[50], 32)

    def test_menu_gain_changes_only_selection_and_restores_on_exit(self):
        ids = (20, 21, 22)
        with SerialEmulator(ids) as servo, tempfile.TemporaryDirectory() as tmp:
            for motor_id, gain in zip(ids, (32, 45, 50)):
                memory = servo.memories[motor_id]
                memory[7] = motor_id
                memory[21:23] = b"\x06\x07"
                memory[50:52] = bytes((gain, 40))
            servo.memories[20][40] = 1
            servo.memories[21][40] = 1
            input_master, input_slave = pty.openpty()
            log_path = Path(tmp) / "gain.csv"
            process = launch_menu(servo, log_path, input_slave)
            try:
                os.write(input_master, b"20,22\n")
                self.assertTrue(servo.saw_feedback.wait(3))
                os.write(input_master, b"7\n")
                self.assertTrue(servo.saw_gain_read.wait(3))
                os.write(input_master, b"p 30\n")
                self.assertTrue(servo.saw_gain_write.wait(3))
                os.write(input_master, b"q\n")
                output, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 0, errors)
            self.assertIn("P 已恢复为", output)
            self.assertEqual(servo.sync_frames, [
                (50, [(20, b"\x1e"), (22, b"\x1e")]),
                (50, [(20, b"\x20"), (22, b"\x32")]),
            ])
            self.assertEqual([servo.memories[m][50] for m in ids], [32, 45, 50])
            self.assertEqual([servo.memories[m][51] for m in ids], [40, 40, 40])
            self.assertEqual([servo.memories[m][40] for m in ids], [1, 1, 0])
            self.assertTrue(all(memory[21:23] == b"\x06\x07" and memory[55] == 1
                                for memory in servo.memories.values()))
            with log_path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual({int(row["motor_id"]) for row in rows if row["event"] == "gain_restored"}, {20, 22})

    def test_gain_restores_previously_selected_id_after_reselection(self):
        with SerialEmulator((20, 21)) as servo, tempfile.TemporaryDirectory() as tmp:
            servo.memories[20][7] = 20
            servo.memories[21][7] = 21
            servo.memories[20][50] = 32
            servo.memories[21][50] = 44
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "gain_reselect.csv", input_slave)
            first_selected, changed, reselect, second_selected = (threading.Event() for _ in range(4))
            transcript = []

            def capture_output():
                selections = 0
                for line in process.stdout:
                    transcript.append(line)
                    if "可通信的 ID：" in line:
                        selections += 1
                        if selections == 2:
                            reselect.set()
                    if "当前 ID：20" in line:
                        first_selected.set()
                    if "已将 ID 20 的 P" in line:
                        changed.set()
                    if "当前 ID：21" in line:
                        second_selected.set()

            worker = threading.Thread(target=capture_output, daemon=True)
            worker.start()
            try:
                os.write(input_master, b"20\n")
                self.assertTrue(first_selected.wait(3))
                os.write(input_master, b"7\n")
                self.assertTrue(servo.saw_gain_read.wait(3))
                os.write(input_master, b"p 30\n")
                self.assertTrue(changed.wait(3))
                os.write(input_master, b"4\n")
                self.assertTrue(reselect.wait(3))
                os.write(input_master, b"21\n")
                self.assertTrue(second_selected.wait(3))
                os.write(input_master, b"q\n")
                process.wait(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                worker.join(1)
                os.close(input_master)
                os.close(input_slave)
            errors = process.stderr.read()
            process.stderr.close()
            process.stdout.close()
            self.assertEqual(process.returncode, 0, errors)
            self.assertIn("ID 20：P 已恢复为 32", "".join(transcript))
            self.assertEqual(servo.sync_frames, [(50, [(20, b"\x1e")]), (50, [(20, b"\x20")])])
            self.assertEqual([servo.memories[m][50] for m in (20, 21)], [32, 44])

    def test_partial_gain_write_is_restored_on_failure(self):
        with SerialEmulator((20, 21)) as servo, tempfile.TemporaryDirectory() as tmp:
            servo.memories[20][50] = 32
            servo.memories[21][50] = 44
            servo.drop_once.add((50, 21))
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "gain_failure.csv", input_slave)
            try:
                os.write(input_master, b"20,21\n")
                self.assertTrue(servo.saw_feedback.wait(3))
                os.write(input_master, b"7\n")
                self.assertTrue(servo.saw_gain_read.wait(3))
                os.write(input_master, b"p 30\n")
                self.assertTrue(servo.saw_gain_write.wait(3))
                _, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 1)
            self.assertIn("部分电机可能已修改", errors)
            self.assertEqual([servo.memories[m][50] for m in (20, 21)], [32, 44])
            self.assertTrue(all(memory[40] == 0 and memory[55] == 1
                                for memory in servo.memories.values()))

    def test_interrupted_gain_read_still_attempts_restoration(self):
        with SerialEmulator((20,)) as servo, tempfile.TemporaryDirectory() as tmp:
            servo.memory[50] = 32
            servo.drop_gain_read_once.add(20)
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "gain_interrupt.csv", input_slave)
            try:
                os.write(input_master, b"20\n")
                self.assertTrue(servo.saw_feedback.wait(3))
                os.write(input_master, b"7\n")
                self.assertTrue(servo.saw_gain_read.wait(3))
                os.write(input_master, b"p 30\n")
                self.assertTrue(servo.saw_dropped_gain_read.wait(3))
                process.send_signal(signal.SIGINT)
                output, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 0, errors)
            self.assertIn("已中断", output)
            self.assertEqual(servo.memory[50], 32)

    def test_menu_position_with_simulated_serial_and_terminal(self):
        with SerialEmulator() as servo, tempfile.TemporaryDirectory() as tmp:
            servo.memory[44:46] = (150).to_bytes(2, "little")
            servo.memory[48:50] = (300).to_bytes(2, "little")
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "motion.csv", input_slave)
            try:
                os.write(input_master, b"20\n")
                self.assertTrue(servo.saw_feedback.wait(3))
                os.write(input_master, b"3\n+1\n")
                self.assertTrue(servo.saw_target.wait(3), "target was not sent immediately")
                os.write(input_master, b"q\n")
                output, errors = process.communicate(timeout=3)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 0, errors)
            self.assertEqual([address for address, _ in servo.writes], [41, 46, 42, 40, 42])
            self.assertEqual(servo.sync_frames[-1], (40, [(20, b"\x00")]))
            self.assertEqual(servo.memory[40], 0)
            self.assertEqual(int.from_bytes(servo.memory[44:46], "little"), 150)
            self.assertEqual(int.from_bytes(servo.memory[48:50], "little"), 300)
            self.assertIn("已同步关闭扭矩并回读确认", output)

    def test_menu_scans_and_syncs_release_hold_then_reselects(self):
        ids = (20, 21, 22, 23)
        with SerialEmulator(ids) as servo, tempfile.TemporaryDirectory() as tmp:
            for memory in servo.memories.values():
                memory[40] = 1
                memory[44:46] = (150).to_bytes(2, "little")
                memory[48:50] = (300).to_bytes(2, "little")
            input_master, input_slave = pty.openpty()
            scanned = threading.Event()
            selected = threading.Event()
            released = threading.Event()
            held = threading.Event()
            reselect = threading.Event()
            moved = threading.Event()
            held_ids = set()
            transcript = []
            log_path = Path(tmp) / "menu.csv"
            process = subprocess.Popen(
                [sys.executable, "-B", "-u", "scripts/FT_motor_test.py",
                 "-d", os.ttyname(servo.slave), "--log", str(log_path),
                 "--joint-limits", str(write_emulator_joint_limits(servo, log_path))],
                stdin=input_slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, cwd=Path(__file__).resolve().parents[1],
            )

            def capture_output():
                for line in process.stdout:
                    transcript.append(line)
                    if "可通信的 ID：" in line:
                        if scanned.is_set():
                            reselect.set()
                        else:
                            scanned.set()
                    if "当前 ID：20, 21, 22, 23" in line:
                        selected.set()
                    if "已同步释放并回读确认" in line:
                        released.set()
                    if "已确认扭矩使能" in line:
                        held_ids.add(int(line.split()[1]))
                        if held_ids == set(ids):
                            held.set()
                    if "已发送目标" in line:
                        moved.set()

            worker = threading.Thread(target=capture_output, daemon=True)
            worker.start()
            positions = {20: 2059, 21: 2100, 22: 2200, 23: 2300}
            try:
                self.assertTrue(scanned.wait(25), "ID scan did not finish")
                self.assertIn("可通信的 ID：20, 21, 22, 23", "".join(transcript))
                self.assertEqual(servo.sync_frames, [])
                os.write(input_master, b"20,21 22,23\n")
                self.assertTrue(selected.wait(3), "ID selection did not finish")
                self.assertEqual(servo.sync_frames, [])
                os.write(input_master, b"1\n")
                self.assertTrue(released.wait(3), "menu selection did not release immediately")
                self.assertEqual(servo.sync_frames[0],
                                 (40, [(motor_id, b"\x00") for motor_id in ids]))
                for motor_id, position in positions.items():
                    servo.memories[motor_id][56:58] = position.to_bytes(2, "little")
                os.write(input_master, b"\n")
                self.assertTrue(held.wait(3), "pressing Enter did not hold immediately")
                self.assertEqual([records for address, records in servo.sync_frames if address == 42], [[
                    (motor_id, positions[motor_id].to_bytes(2, "little")) for motor_id in ids
                ]])
                self.assertTrue(all(memory[40] == 1 for memory in servo.memories.values()))
                os.write(input_master, b"4\n")
                self.assertTrue(reselect.wait(3), "reselection did not open")
                os.write(input_master, b"20\n")
                # Input in separate writes, like a user typing at the prompts.
                for _ in range(100):
                    if "当前 ID：20\n" in "".join(transcript):
                        break
                    threading.Event().wait(0.01)
                self.assertIn("当前 ID：20\n", "".join(transcript))
                self.assertTrue(all(memory[40] == 1 for memory in servo.memories.values()))
                os.write(input_master, b"3\n")
                for _ in range(100):
                    if "输入相对角度" in "".join(transcript):
                        break
                    threading.Event().wait(0.01)
                self.assertIn("输入相对角度", "".join(transcript))
                os.write(input_master, b"+0.5\n")
                self.assertTrue(moved.wait(3), "position test did not execute")
                os.write(input_master, b"q\n")
                process.wait(timeout=3)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                worker.join(1)
                os.close(input_master)
                os.close(input_slave)
            errors = process.stderr.read()
            process.stderr.close()
            process.stdout.close()
            self.assertEqual(process.returncode, 0, errors)
            self.assertEqual(servo.sync_frames[-1],
                             (40, [(motor_id, b"\x00") for motor_id in ids]))
            for memory in servo.memories.values():
                self.assertEqual(memory[40], 0)
                self.assertEqual(int.from_bytes(memory[44:46], "little"), 150)
                self.assertEqual(int.from_bytes(memory[48:50], "little"), 300)
            with log_path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            for event in ("sample", "released", "hold_sent"):
                self.assertEqual({int(row["motor_id"]) for row in rows if row["event"] == event}, set(ids))

    def test_menu_reset_targets_only_selected_and_restores_feedback_mode(self):
        ids = (10, 11, 12)
        with SerialEmulator(ids) as servo, tempfile.TemporaryDirectory() as tmp:
            for motor_id, position in zip(ids, (1980, 2050, 2100)):
                memory = servo.memories[motor_id]
                memory[11:13] = b"\x00\x00"
                memory[18] = 0xF2 if motor_id in (10, 12) else 0xE2
                memory[56:58] = position.to_bytes(2, "little")
                memory[44:46] = (500).to_bytes(2, "little")
                memory[48:50] = (1000).to_bytes(2, "little")
            unselected = servo.memories[11]
            unselected[40] = 1
            unselected[41] = 17
            unselected[42:44] = (2200).to_bytes(2, "little")
            unselected[46:48] = (123).to_bytes(2, "little")
            input_master, input_slave = pty.openpty()
            log_path = Path(tmp) / "reset.csv"
            process = launch_menu(servo, log_path, input_slave)
            try:
                os.write(input_master, b"10,12\n")
                self.assertTrue(servo.saw_feedback.wait(3))
                self.assertEqual([servo.memories[motor_id][18] for motor_id in ids], [0xF2, 0xE2, 0xF2])
                self.assertFalse(servo.sync_frames)
                self.assertFalse(any(address == 18 for _, address, _, _, _ in servo.write_details))
                os.write(input_master, b"5\n")
                self.assertTrue(servo.saw_reset.wait(3), "selected IDs did not receive the reset target")
                os.write(input_master, b"q\n")
                output, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 0, errors)
            self.assertIn("已同步发送复位目标 0°", output)
            reset_frames = [records for address, records in servo.sync_frames if address == 42]
            self.assertEqual(reset_frames[-1], [(motor_id, b"\x00\x08") for motor_id in (10, 12)])
            for address, records in servo.sync_frames:
                if address in (40, 41, 42, 46):
                    self.assertEqual({motor_id for motor_id, _ in records}, {10, 12})
            for motor_id, memory in servo.memories.items():
                self.assertEqual((memory[18], memory[55]), (0xF2 if motor_id in (10, 12) else 0xE2, 1))
                self.assertEqual(int.from_bytes(memory[44:46], "little"), 500)
                self.assertEqual(int.from_bytes(memory[48:50], "little"), 1000)
            self.assertEqual((unselected[40], unselected[41]), (1, 17))
            self.assertEqual(int.from_bytes(unselected[42:44], "little"), 2200)
            self.assertEqual(int.from_bytes(unselected[46:48], "little"), 123)
            self.assertEqual([servo.memories[motor_id][40] for motor_id in (10, 12)], [0, 0])
            with log_path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            sent = [row for row in rows if row["event"] == "reset_sent"]
            self.assertEqual({int(row["motor_id"]) for row in sent}, {10, 12})
            self.assertTrue(all(row["target_raw"] == "2048" and row["target_deg"] == "0.0" for row in sent))

    def test_startup_does_not_modify_feedback_or_torque(self):
        ids = (10, 11)
        with SerialEmulator(ids) as servo, tempfile.TemporaryDirectory() as tmp:
            for memory in servo.memories.values():
                memory[18] = 0xE2
                memory[40] = 0
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "phase_failure.csv", input_slave)
            try:
                os.write(input_master, b"q\n")
                _, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 0, errors)
            self.assertTrue(all(memory[18] == 0xE2 and memory[40] == 0
                                for memory in servo.memories.values()))
            self.assertEqual(servo.writes, [])
            self.assertEqual(servo.sync_frames, [])

    def test_reset_rejects_single_turn_feedback_without_switching_it(self):
        ids = (10, 11)
        with SerialEmulator(ids) as servo, tempfile.TemporaryDirectory() as tmp:
            for motor_id, memory in servo.memories.items():
                memory[11:13] = b"\x00\x00"
                memory[18] = 0xE2 if motor_id == 10 else 0xF2
                memory[40] = 0
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "no_auto_reset.csv", input_slave)
            try:
                os.write(input_master, b"all\n")
                self.assertTrue(servo.saw_feedback.wait(3))
                os.write(input_master, b"5\n")
                time.sleep(0.3)
                os.write(input_master, b"q\n")
                output, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 0, errors)
            self.assertIn("未发送复位指令", output)
            self.assertIn("只返回单圈角度", output)
            self.assertEqual(servo.writes, [])
            self.assertEqual(servo.sync_frames, [])

    def test_position_test_does_not_switch_single_turn_feedback(self):
        with SerialEmulator((10,)) as servo, tempfile.TemporaryDirectory() as tmp:
            servo.memory[11:13] = b"\x00\x00"
            servo.memory[18] = 0xE2
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "no_auto_move.csv", input_slave)
            try:
                os.write(input_master, b"10\n")
                self.assertTrue(servo.saw_feedback.wait(3))
                os.write(input_master, b"3\n+1\n")
                time.sleep(0.3)
                os.write(input_master, b"q\n")
                output, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 0, errors)
            self.assertIn("未发送指令", output)
            self.assertIn("只返回单圈角度", output)
            self.assertEqual(servo.writes, [])
            self.assertEqual(servo.sync_frames, [])

    def test_feedback_helper_still_restores_a_partial_broadcast(self):
        # FT_throw.py still uses this helper even though this menu no longer does.
        ids = (10, 11)
        with SerialEmulator(ids) as servo:
            for memory in servo.memories.values():
                memory[18] = 0xE2
                memory[40] = 0
            servo.drop_once.add((18, 11))
            port = tool.PortHandler(os.ttyname(servo.slave))
            self.assertTrue(port.setBaudRate(1000000))
            motors = [tool.Motor(tool.sms_sts(port), motor_id) for motor_id in ids]
            # Both motors must share the same packet handler.
            motors[1].packet = motors[0].packet
            recorder = tool.Recorder(io.StringIO(newline=""))
            try:
                with mock.patch("builtins.print"):
                    with self.assertRaisesRegex(tool.MotorError, "回读不一致"):
                        tool.enable_full_feedback(motors, recorder)
                    self.assertTrue(tool.restore_feedback(motors, recorder))
            finally:
                port.closePort()
            self.assertTrue(all(memory[18] == 0xE2 and memory[40] == 0
                                for memory in servo.memories.values()))
            self.assertFalse(any(address in (40, 41, 42, 46) for address, _ in servo.sync_frames))

    def test_partial_reset_write_releases_all_and_restores_feedback(self):
        ids = (10, 11)
        with SerialEmulator(ids) as servo, tempfile.TemporaryDirectory() as tmp:
            for motor_id, position in zip(ids, (1980, 2100)):
                memory = servo.memories[motor_id]
                memory[11:13] = b"\x00\x00"
                memory[18] = 0xF2
                memory[56:58] = position.to_bytes(2, "little")
            servo.drop_once.add((42, 11))
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "reset_failure.csv", input_slave)
            try:
                os.write(input_master, b"10,11\n")
                self.assertTrue(servo.saw_feedback.wait(3))
                os.write(input_master, b"5\n")
                _, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 1)
            self.assertIn("回读不一致", errors)
            self.assertTrue(all(memory[18] == 0xF2 and memory[40] == 0
                                for memory in servo.memories.values()))
            self.assertEqual(servo.sync_frames[-1],
                             (40, [(motor_id, b"\x00") for motor_id in ids]))
            self.assertTrue(servo.saw_reset.is_set())
            goal_frames = [records for address, records in servo.sync_frames if address == 42]
            self.assertEqual(goal_frames, [[(motor_id, b"\x00\x08") for motor_id in ids]])

    def test_reset_preflight_rejects_unexpected_multiple_turns(self):
        self.packet.put_word(11, 0)
        self.packet.put_word(56, 0x8800)
        motor = tool.Motor(self.packet, 20)
        with self.assertRaisesRegex(tool.MotorError, "超过 359"):
            tool.prepare_reset([motor])
        self.assertEqual(self.packet.writes, [])

    def test_reset_cancellation_before_goal_releases_motor(self):
        self.packet.put_word(56, 2000)
        motor = tool.Motor(self.packet, 20)
        snapshots = tool.prepare_reset([motor])
        recorder = tool.Recorder(io.StringIO(newline=""))
        with mock.patch.object(tool, "reset_cancelled", side_effect=[False] * 4 + [True]):
            self.assertFalse(tool.reset_group([motor], snapshots, recorder, speed=1, acceleration=1))
        goal_frames = [records for address, records in self.packet.sync_frames if address == 42]
        self.assertEqual(goal_frames, [])
        with mock.patch("builtins.print"):
            tool.stop_group([motor])
        self.assertEqual(self.packet.memory[40], 0)

    def test_reset_accepts_motion_and_sends_zero_without_intermediate_goal(self):
        for torque in (0, 1):
            with self.subTest(torque=torque):
                packet = FakePacket()
                packet.memory[40] = torque
                packet.memory[66] = 3
                packet.put_word(58, 10)
                packet.put_word(56, 2000)
                motor = tool.Motor(packet, 20, -10, 10)
                snapshots = tool.prepare_reset([motor])
                packet.put_word(56, 2020)
                recorder = tool.Recorder(io.StringIO(newline=""))
                with mock.patch.object(tool, "reset_cancelled", return_value=False):
                    self.assertTrue(tool.reset_group([motor], snapshots, recorder, speed=100, acceleration=10))
                goals = [records for address, records in packet.sync_frames if address == 42]
                self.assertEqual(goals, [[(20, b"\x00\x08")]])
                self.assertEqual(packet.memory[40], 1)
                self.assertEqual(motor.last_goal, 2048)

    def test_reset_enables_only_motors_without_automatic_torque(self):
        ids = (20, 21)
        with SerialEmulator(ids) as servo:
            servo.memories[20][40] = 1
            servo.memories[20][66] = 1
            servo.memories[21][40] = 0
            servo.auto_enable[21] = False
            port = tool.PortHandler(os.ttyname(servo.slave))
            self.assertTrue(port.setBaudRate(1000000))
            try:
                packet = tool.sms_sts(port)
                motors = [tool.Motor(packet, motor_id) for motor_id in ids]
                snapshots = tool.prepare_reset(motors)
                recorder = tool.Recorder(io.StringIO(newline=""))
                with mock.patch.object(tool, "reset_cancelled", return_value=False):
                    self.assertTrue(tool.reset_group(motors, snapshots, recorder, speed=100, acceleration=10))
                self.assertEqual([servo.memories[motor_id][40] for motor_id in ids], [1, 1])
                enables = [records for address, records in servo.sync_frames if address == 40]
                self.assertEqual(enables, [[(21, b"\x01")]])
            finally:
                port.closePort()

    def test_partial_sync_hold_failure_releases_all_selected_motors(self):
        ids = (20, 21)
        with SerialEmulator(ids) as servo, tempfile.TemporaryDirectory() as tmp:
            servo.memories[21][56:58] = (2100).to_bytes(2, "little")
            servo.drop_once.add((42, 21))
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "failure.csv", input_slave)
            try:
                os.write(input_master, b"20,21\n")
                self.assertTrue(servo.saw_all_feedback.wait(3))
                os.write(input_master, b"1\n")
                self.assertTrue(servo.saw_release.wait(3))
                os.write(input_master, b"\n")
                output, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 1)
            self.assertIn("回读不一致", errors)
            self.assertTrue(all(memory[40] == 0 for memory in servo.memories.values()))
            self.assertEqual(servo.sync_frames[-1],
                             (40, [(motor_id, b"\x00") for motor_id in ids]))
            self.assertIn("已同步关闭扭矩并回读确认", output)

    def test_partial_sync_release_is_reported_and_retried(self):
        ids = (20, 21)
        with SerialEmulator(ids) as servo, tempfile.TemporaryDirectory() as tmp:
            for memory in servo.memories.values():
                memory[40] = 1
            servo.drop_once.add((40, 21))
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "release_failure.csv", input_slave)
            try:
                os.write(input_master, b"20,21\n")
                self.assertTrue(servo.saw_all_feedback.wait(3))
                os.write(input_master, b"1\n")
                _, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 1)
            self.assertIn("回读不一致", errors)
            release_frames = [records for address, records in servo.sync_frames if address == 40]
            self.assertEqual(len(release_frames), 2)
            self.assertTrue(all(memory[40] == 0 for memory in servo.memories.values()))

    def test_mixed_automatic_enable_stops_and_releases_group(self):
        ids = (20, 21)
        with SerialEmulator(ids) as servo, tempfile.TemporaryDirectory() as tmp:
            servo.auto_enable[21] = False
            input_master, input_slave = pty.openpty()
            process = launch_menu(servo, Path(tmp) / "mixed.csv", input_slave)
            try:
                os.write(input_master, b"20,21\n")
                self.assertTrue(servo.saw_all_feedback.wait(3))
                os.write(input_master, b"1\n")
                self.assertTrue(servo.saw_release.wait(3))
                os.write(input_master, b"\n")
                _, errors = process.communicate(timeout=4)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                os.close(input_master)
                os.close(input_slave)
            self.assertEqual(process.returncode, 1)
            self.assertIn("扭矩使能状态不一致", errors)
            self.assertTrue(all(memory[40] == 0 for memory in servo.memories.values()))
            self.assertEqual(servo.sync_frames[-1],
                             (40, [(motor_id, b"\x00") for motor_id in ids]))


if __name__ == "__main__":
    unittest.main()
