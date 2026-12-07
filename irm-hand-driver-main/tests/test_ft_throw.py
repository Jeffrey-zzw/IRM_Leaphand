import csv
import io
import json
import math
import os
from pathlib import Path
import select
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import FT_throw as throw  # noqa: E402
from FT_motor_test import Feedback, Motor, MotorError  # noqa: E402
from throw_data import export_throw  # noqa: E402


def complete_joints():
    return throw.load_profile(throw.DEFAULT_PROFILE, complete=True)


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.times, self.positions = throw.load_motion(throw.DEFAULT_MOTION)

    def test_profile_uses_names_not_simulator_array_order(self):
        joints = throw.load_profile(throw.DEFAULT_PROFILE)
        ids = {item["actuator"]: item["id"] for item in joints}
        self.assertEqual(ids["if_rot_act"], 0)
        self.assertEqual(ids["if_mcp_act"], 1)
        self.assertEqual(ids["mf_mcp_act"], 5)
        self.assertEqual(ids["rf_mcp_act"], 9)
        self.assertEqual(ids["th_ipl_act"], 15)
        self.assertEqual({j["id"] for j in joints if j["direction"] == -1}, {0, 4, 8})
        self.assertTrue(all(j["zero_tick"] == 2048 for j in joints))
        throw.load_profile(throw.DEFAULT_PROFILE, complete=True)

    def test_incomplete_profile_does_not_open_port_or_create_log(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "motor.csv"
            profile = Path(folder) / "mapping.json"
            joints = complete_joints()
            joints[0]["direction"] = None
            profile.write_text(json.dumps({"joints": joints}))
            from contextlib import redirect_stderr
            with patch.object(throw, "PortHandler") as port, redirect_stderr(io.StringIO()):
                result = throw.main(["run", "--profile", str(profile), "--log", str(log)])
            self.assertEqual(result, 1)
            port.assert_not_called()
            self.assertFalse(log.exists())

    def test_encoder_conversion_and_slow_resampling(self):
        joints = complete_joints()
        joints[0]["direction"] = -1
        clock, ticks = throw.make_plan(self.times, self.positions, joints, 2)
        expected = round(2048 - self.positions[0, 0] * 4096 / (2 * math.pi))
        self.assertEqual(ticks[0, 0], expected)
        self.assertEqual(len(clock), 241)
        self.assertTrue(np.allclose(np.diff(clock), .01))
        _, normal = throw.make_plan(self.times, self.positions, joints, 1)
        np.testing.assert_array_equal(ticks[::2], normal)

    def test_no_mechanical_limit_check_and_duplicate_id_rejected(self):
        joints = complete_joints()
        joints[0].update(min_tick=2050, max_tick=2051)
        _, plan = throw.make_plan(self.times, self.positions, joints, 1)
        self.assertGreater(plan[0, 0], 2051)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mapping.json"
            joints = complete_joints()
            joints[1]["id"] = joints[0]["id"]
            path.write_text(json.dumps({"joints": joints}))
            with self.assertRaisesRegex(MotorError, "重复"):
                throw.load_profile(path, complete=True)

    def test_side_direction_for_nonzero_simulated_angle(self):
        positions = self.positions.copy()
        for motor_id in (0, 4, 8):
            joints = complete_joints()
            index = next(i for i, joint in enumerate(joints) if joint["id"] == motor_id)
            positions[1, index] = .1
            _, plan = throw.make_plan(self.times[:2], positions[:2], joints, 1)
            self.assertLess(plan[1, index], 2048)

    def test_unrepresentable_position_rejected(self):
        joints = complete_joints()
        joints[0]["zero_tick"] = 32767
        with self.assertRaisesRegex(MotorError, "寄存器表示"):
            throw.make_plan(self.times, self.positions, joints, 1)

    def test_automatic_log_name_and_failed_port_are_recorded(self):
        args = SimpleNamespace(motion=Path("motion.csv"), profile=Path("mapping.json"),
                               slow=2., speed_raw=None, accel_raw=12, baud=1000000)
        name = throw.automatic_log_path(args).name
        self.assertIn("motion_mapping_slow2_vkeep_a12_prepV10A10_b1000000", name)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "auto.csv"
            from contextlib import redirect_stderr, redirect_stdout
            with patch.object(throw, "automatic_log_path", return_value=path), \
                 patch.object(throw, "PortHandler", side_effect=OSError("port unavailable")), \
                 redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                result = throw.main(["run"])
            self.assertEqual(result, 1)
            with path.open(newline="") as file:
                events = list(csv.DictReader(file))
            self.assertEqual([r["event"] for r in events], ["parameters", "run_stopped"])

    def test_target_rates_show_original_and_slow_interpolation(self):
        _, normal = throw.resample_motion(self.times, self.positions, 1)
        speed, accel = throw.target_rates(normal)
        self.assertAlmostEqual(float(speed.max()), 100.119, places=2)
        self.assertAlmostEqual(float(accel.max()), 20045.171, places=1)
        _, slowed = throw.resample_motion(self.times, self.positions, 10)
        speed_slow, accel_slow = throw.target_rates(slowed)
        self.assertAlmostEqual(float(speed_slow.max()), 10.0119, places=2)
        self.assertAlmostEqual(float(accel_slow.max()), 2004.517, places=1)

    def test_export_matches_simulation_trace(self):
        path = Path("/home/wang-wenbo/leap_hand_mujoco/results/cycle_thumb_late/traces/d60_P2_dt0.25ms.npz")
        if not path.exists():
            self.skipTest("原始仿真轨迹不在本机")
        times, positions = export_throw.extract(path)
        np.testing.assert_allclose(times, self.times, atol=1e-9)
        np.testing.assert_allclose(positions, self.positions, atol=5.1e-10)


class SimMotor(Motor):
    def __init__(self, packet, motor_id, position):
        super().__init__(packet, motor_id)
        self.position = int(position)
        self.torque = 0
        self.settings = {41: 1, 46: 10}

    def config(self):
        self.last_config = {"min_tick": 0, "max_tick": 0, "phase": 16,
                            "resolution": 1, "mode": 0, "torque": self.torque,
                            "goal_torque_raw": 500, "torque_limit_raw": 1000}
        return self.last_config

    def feedback(self):
        return Feedback(self.position, 0, 0, 12.0, 30, 0, 0, 0, 0)

    def read(self, address, size, require_clean=True):
        value = self.settings.get(address, 1)
        return ([(value >> (8 * n)) & 255 for n in range(size)], 0)


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.joints = complete_joints()
        times, positions = throw.load_motion(throw.DEFAULT_MOTION)
        self.times, self.plan = throw.make_plan(times[:3], positions[:3], self.joints, 1)
        self.motors = [SimMotor(object(), j["id"], p) for j, p in zip(self.joints, self.plan[0])]
        self.writes = []
        self.released = False
        self.restored = False
        self.clock = FakeClock()
        self.output = io.StringIO()

    def sync(self, motors, address, values, size):
        self.writes.append((address, list(values)))
        for motor, value in zip(motors, values):
            if address == 42:
                motor.position, motor.torque = value, 1
            elif address == 40:
                motor.torque = value
            elif address in (41, 46):
                motor.settings[address] = value

    def verify(self, motors, address, expected, size, **kwargs):
        actual = [m.position if address == 42 else m.torque if address == 40 else m.settings[address]
                  for m in motors]
        self.assertEqual(actual, list(expected))

    def stop(self, motors):
        self.released = True
        for motor in motors:
            motor.torque = 0
        return {motor.motor_id: "已同步关闭扭矩并回读确认" for motor in motors}

    def restore(self, motors, recorder):
        self.restored = True
        return True

    def feedback(self, reader, motors):
        return [(m.position, m.torque, m.feedback()) for m in motors]

    def invoke(self, feedback=None, speed=None, accel=None):
        class Reader:
            def __init__(self, *_):
                pass

            def addParam(self, _):
                return True

        patches = [patch.object(throw, "scan", return_value=self.motors),
                   patch.object(throw, "check_gain_secondary_ids"),
                   patch.object(throw, "enable_full_feedback"),
                   patch.object(throw, "GroupSyncRead", Reader),
                   patch.object(throw, "group_feedback", side_effect=feedback or self.feedback),
                   patch.object(throw, "sync_write", side_effect=self.sync),
                   patch.object(throw, "verify_values", side_effect=self.verify),
                   patch.object(throw, "prepare_serial_cleanup", return_value=True),
                   patch.object(throw, "stop_group", side_effect=self.stop),
                   patch.object(throw, "restore_feedback", side_effect=self.restore),
                   patch.object(throw.time, "monotonic", side_effect=self.clock.monotonic),
                   patch.object(throw.time, "sleep", side_effect=self.clock.sleep)]
        from contextlib import ExitStack, redirect_stderr, redirect_stdout
        with ExitStack() as stack, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            for item in patches:
                stack.enter_context(item)
            throw.run_motion(object(), object(), self.joints, self.times, self.plan,
                             csv.writer(self.output), speed, accel)

    def test_prepares_pose_then_replays_and_restores_runtime_settings(self):
        self.invoke(speed=20, accel=3)
        self.assertTrue(self.released and self.restored)
        self.assertTrue(all(m.settings == {41: 1, 46: 10} for m in self.motors))
        self.assertFalse({44, 48, 50, 51, 52} & {address for address, _ in self.writes})
        self.assertEqual(sum(address == 42 for address, _ in self.writes), len(self.times) + 2)
        self.assertEqual([(addr, values[0]) for addr, values in self.writes[:2]], [(41, 10), (46, 10)])
        events = list(csv.reader(io.StringIO(self.output.getvalue())))
        self.assertEqual(sum(row[2] == "sample" for row in events), len(self.times) * 16)
        self.assertTrue(any(row[2] == "prepare" for row in events))
        self.assertLess(next(i for i, row in enumerate(events) if row[2] == "prepare_complete"),
                        next(i for i, row in enumerate(events) if row[2] == "motion_start"))

    def test_incorrect_goal_ack_stops_and_releases(self):
        def bad_feedback(reader, motors):
            rows = self.feedback(reader, motors)
            if sum(address == 42 for address, _ in self.writes) >= 3:
                rows[0] = (rows[0][0] + 1, rows[0][1], rows[0][2])
            return rows
        with self.assertRaisesRegex(MotorError, "回读不一致"):
            self.invoke(feedback=bad_feedback)
        self.assertTrue(self.released and self.restored)
        self.assertEqual(sum(address == 42 for address, _ in self.writes), 3)

    def test_late_read_stops_instead_of_bursting_remaining_frames(self):
        def slow_feedback(reader, motors):
            if sum(address == 42 for address, _ in self.writes) >= 3:
                self.clock.now += .03
            return self.feedback(reader, motors)
        with self.assertRaisesRegex(MotorError, "超时"):
            self.invoke(feedback=slow_feedback)
        self.assertTrue(self.released and self.restored)
        self.assertEqual(sum(address == 42 for address, _ in self.writes), 3)

    def test_start_pose_mismatch_does_not_block_motion(self):
        self.motors[0].position += 500
        self.invoke()
        goals = [values for address, values in self.writes if address == 42]
        self.assertEqual(goals[0][0], self.plan[0, 0] + 500)
        self.assertEqual(goals[1][0], self.plan[0, 0])
        self.assertEqual(len(goals), len(self.times) + 2)

    def test_start_pose_is_reread_before_torque_can_be_enabled(self):
        first_position = self.motors[0].position + 50
        calls = 0
        def moved_after_check(reader, motors):
            nonlocal calls
            calls += 1
            if calls == 1:
                motors[0].position = first_position
            return self.feedback(reader, motors)
        self.invoke(feedback=moved_after_check)
        self.assertEqual(next(values for address, values in self.writes if address == 42)[0], first_position)

    def test_tracking_error_does_not_block_motion(self):
        def lagging_feedback(reader, motors):
            if sum(address == 42 for address, _ in self.writes) >= 3:
                return [(m.position, m.torque, Feedback(0, 0, 0, 12.0, 30, 0, 0, 0, 0))
                        for m in motors]
            return self.feedback(reader, motors)
        self.invoke(feedback=lagging_feedback)
        self.assertEqual(sum(address == 42 for address, _ in self.writes), len(self.times) + 2)

    def test_prepare_timeout_does_not_start_throw_and_releases(self):
        def stuck_feedback(reader, motors):
            if sum(address == 42 for address, _ in self.writes) >= 2:
                return [(m.position, m.torque, Feedback(0, 0, 0, 12.0, 30, 0, 0, 0, 0))
                        for m in motors]
            return self.feedback(reader, motors)
        with patch.object(throw, "PREP_TIMEOUT_S", .2):
            with self.assertRaisesRegex(MotorError, "未开始抛球"):
                self.invoke(feedback=stuck_feedback)
        self.assertTrue(self.released and self.restored)
        self.assertEqual(sum(address == 42 for address, _ in self.writes), 2)
        self.assertNotIn("motion_start", self.output.getvalue())

    def test_prepare_timeout_reports_the_motor_and_feedback(self):
        def one_motor_short(reader, motors):
            rows = self.feedback(reader, motors)
            if sum(address == 42 for address, _ in self.writes) >= 2:
                goal, torque, fb = rows[0]
                rows[0] = (goal, torque,
                           Feedback(fb.position - 29, 0, 0, 12.0, 42, 0, 0, 100, 0))
            return rows
        with patch.object(throw, "PREP_TIMEOUT_S", .2):
            with self.assertRaises(MotorError) as caught:
                self.invoke(feedback=one_motor_short)
        detail = str(caught.exception)
        self.assertIn("ID 1", detail)
        self.assertIn("误差 +2.55°", detail)
        self.assertIn("电流 +0.650 A", detail)
        self.assertIn("温度 42°C", detail)
        self.assertNotIn("ID 2", detail)

    def test_prepare_waits_for_moving_flag_to_clear(self):
        preparation_reads = 0
        def delayed_feedback(reader, motors):
            nonlocal preparation_reads
            rows = self.feedback(reader, motors)
            if sum(address == 42 for address, _ in self.writes) == 2:
                preparation_reads += 1
                if preparation_reads <= 3:
                    goal, torque, fb = rows[0]
                    rows[0] = (goal, torque, Feedback(fb.position, 0, 0, 12.0, 30, 0, 1, 0, 0))
            return rows
        self.invoke(feedback=delayed_feedback)
        self.assertGreater(preparation_reads, 3)
        self.assertGreaterEqual(self.clock.now - 1000.0, .35)
        self.assertIn("motion_start", self.output.getvalue())

    def test_zero_acceleration_option_means_max_and_is_restored(self):
        self.invoke(accel=0)
        accel_writes = [values for address, values in self.writes if address == 41]
        self.assertEqual([values[0] for values in accel_writes], [10, 0, 1])
        self.assertTrue(all(m.settings[41] == 1 for m in self.motors))

    def test_fault_immediately_after_enabling_prevents_first_motion_frame(self):
        calls = 0
        def bad_initial_goal(reader, motors):
            nonlocal calls
            calls += 1
            rows = self.feedback(reader, motors)
            if calls == 2:
                rows[0] = (rows[0][0] + 1, rows[0][1], rows[0][2])
            return rows
        with self.assertRaisesRegex(MotorError, "初始目标"):
            self.invoke(feedback=bad_initial_goal)
        self.assertTrue(self.released and self.restored)
        self.assertEqual(sum(address == 42 for address, _ in self.writes), 1)

    def test_partial_group_read_is_not_accepted(self):
        class Reader:
            last_result = False
            data_dict = {}

            def txRxPacket(self):
                return throw.COMM_SUCCESS
        with self.assertRaisesRegex(MotorError, "读取失败"):
            throw.group_feedback(Reader(), self.motors)

    def test_unconfirmed_torque_off_is_reported_and_settings_not_restored(self):
        def failed_stop(motors):
            self.released = True
            return {motor.motor_id: ("关闭未确认" if motor.motor_id == 1 else "已关闭")
                    for motor in motors}
        self.stop = failed_stop
        with self.assertRaisesRegex(MotorError, "扭矩关闭未确认"):
            self.invoke(speed=20)
        self.assertTrue(self.released)
        self.assertFalse(self.restored)
        self.assertTrue(all(m.settings[46] == 20 for m in self.motors))


class PacketTests(unittest.TestCase):
    def test_real_sdk_sync_write_and_full_feedback_packet_layout(self):
        from scservo_sdk import GroupSyncRead, sms_sts
        from FT_motor_test import sync_write

        class VirtualPort:
            def __init__(self):
                self.is_using = False
                self.incoming = bytearray()
                self.goals = {i: 2048 for i in range(16)}
                self.timed_out = False
                self.corrupt_id = None

            def clearPort(self):
                pass

            def writePort(self, packet):
                if packet[4] == 0x83:
                    self.assert_write(packet)
                elif packet[4] == 0x82:
                    self.make_responses(packet)
                return len(packet)

            def assert_write(self, packet):
                assert packet[5:7] == [42, 2]
                for n in range(7, len(packet) - 1, 3):
                    self.goals[packet[n]] = packet[n + 1] | packet[n + 2] << 8

            def make_responses(self, packet):
                assert packet[5:7] == [40, 31]
                for motor_id in packet[7:-1]:
                    data = [0] * 31
                    data[0] = 1
                    goal = self.goals[motor_id]
                    data[2:4] = [goal & 255, goal >> 8]
                    data[16:18] = [goal & 255, goal >> 8]
                    data[18:20] = [0x03, 0x80]  # speed -3, sign-magnitude
                    data[22:24] = [120, 33]
                    data[29:31] = [10, 0]
                    body = [motor_id, 33, 0, *data]
                    checksum = (~sum(body)) & 255
                    if motor_id == self.corrupt_id:
                        checksum ^= 1
                    self.incoming.extend([255, 255, *body, checksum])

            def readPort(self, length):
                data = bytes(self.incoming[:length])
                del self.incoming[:length]
                return data

            def setPacketTimeout(self, length):
                self.timed_out = False

            def isPacketTimeout(self):
                if self.incoming:
                    return False
                if self.timed_out:
                    return True
                self.timed_out = True
                return False

        port = VirtualPort()
        packet = sms_sts(port)
        motors = [Motor(packet, i) for i in range(16)]
        goals = [2000 + i for i in range(16)]
        sync_write(motors, 42, goals, 2)
        reader = GroupSyncRead(packet, 40, 31)
        for motor in motors:
            self.assertTrue(reader.addParam(motor.motor_id))
        feedback = throw.group_feedback(reader, motors)
        self.assertEqual([row[0] for row in feedback], goals)
        self.assertEqual([row[1] for row in feedback], [1] * 16)
        self.assertEqual([row[2].position for row in feedback], goals)
        self.assertEqual(feedback[0][2].speed, -3)
        self.assertEqual(feedback[0][2].voltage, 12.0)
        self.assertEqual(feedback[0][2].temperature, 33)
        self.assertEqual(feedback[0][2].current, 10)
        # The SDK's final return code can be successful even when an earlier
        # motor's packet is corrupt; the aggregate flag must still stop motion.
        port.corrupt_id = 3
        with self.assertRaisesRegex(MotorError, "读取失败"):
            throw.group_feedback(reader, motors)

    def test_full_runner_over_a_simulated_serial_port(self):
        """Exercise actual SDK framing, preflight, logging and torque cleanup."""
        from contextlib import redirect_stderr, redirect_stdout
        import pty

        joints = complete_joints()
        times, positions = throw.load_motion(throw.DEFAULT_MOTION)
        _, plan = throw.make_plan(times[:3], positions[:3], joints, 1)
        memory = {}
        for joint, pos in zip(joints, plan[0]):
            mid = joint["id"]
            registers = bytearray(128)
            registers[3:5] = bytes((0x15, 0x39))
            registers[5] = registers[7] = mid
            registers[18], registers[30], registers[33] = 0, 1, 0
            registers[40], registers[41], registers[55] = 0, 1, 1
            for addr, value in ((42, int(pos)), (44, 500), (46, 100), (48, 1000), (56, int(pos))):
                registers[addr:addr + 2] = value.to_bytes(2, "little")
            registers[62:64] = bytes((120, 30))
            memory[mid] = registers
        master, slave = pty.openpty()
        device = os.ttyname(slave)
        stop = threading.Event()
        writes = []

        def reply(mid, payload=b""):
            body = bytes((mid, len(payload) + 2, 0)) + bytes(payload)
            os.write(master, bytes((255, 255)) + body + bytes(((~sum(body)) & 255,)))

        def process(frame):
            mid, instruction = frame[2], frame[4]
            params = frame[5:-1]
            if instruction == 1 and mid in memory:
                reply(mid)
            elif instruction == 2 and mid in memory:
                reply(mid, memory[mid][params[0]:params[0] + params[1]])
            elif instruction == 3 and mid in memory:
                address = params[0]
                writes.append(address)
                memory[mid][address:address + len(params) - 1] = params[1:]
                reply(mid)
            elif instruction == 0x82:
                address, size = params[:2]
                for target in params[2:]:
                    if target in memory:
                        reply(target, memory[target][address:address + size])
            elif instruction == 0x83:
                address, size = params[:2]
                writes.append(address)
                for offset in range(2, len(params), size + 1):
                    target = params[offset]
                    if target not in memory:
                        continue
                    values = params[offset + 1:offset + 1 + size]
                    memory[target][address:address + size] = values
                    if address == 42:
                        memory[target][56:58] = values
                        memory[target][40] = 1

        def serve():
            buffer = bytearray()
            while not stop.is_set():
                ready, _, _ = select.select([master], [], [], .05)
                if not ready:
                    continue
                buffer.extend(os.read(master, 4096))
                while len(buffer) >= 4:
                    if buffer[:2] != b"\xff\xff":
                        del buffer[0]
                        continue
                    length = buffer[3] + 4
                    if len(buffer) < length:
                        break
                    frame = bytes(buffer[:length])
                    del buffer[:length]
                    if frame[-1] == ((~sum(frame[2:-1])) & 255):
                        process(frame)

        worker = threading.Thread(target=serve, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as folder:
                folder = Path(folder)
                profile, motion, log = folder / "profile.json", folder / "motion.csv", folder / "log.csv"
                profile.write_text(json.dumps({"joints": joints}))
                with motion.open("w", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(("time_s", *throw.ACTUATORS))
                    writer.writerows(np.column_stack((times[:3], positions[:3])))
                # PTYs are not a hardware timing benchmark; deadline logic is
                # independently exercised with the fake-clock tests above.
                with patch.object(throw, "MAX_LATE_S", .5), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    code = throw.main(["run", "--profile", str(profile), "--motion", str(motion),
                                       "--device", device, "--log", str(log)])
                self.assertEqual(code, 0)
                self.assertEqual([r[40] for r in memory.values()], [0] * 16)
                self.assertEqual([r[18] for r in memory.values()], [0] * 16)
                self.assertEqual(writes, [18, 41, 46, 42, 42, 41, 46, 42, 42, 42, 40, 46, 41] + [18] * 16)
                with log.open(newline="") as file:
                    records = list(csv.DictReader(file))
                self.assertEqual(len([r for r in records if r["event"] == "sample"]), 48)
                self.assertTrue(all(None not in row for row in records))
                self.assertEqual(len([r for r in records if r["event"] == "motor_config"]), 16)
                self.assertEqual(len([r for r in records if r["event"] == "settings"]), 16)
        finally:
            stop.set()
            worker.join(timeout=2)
            os.close(slave)
            os.close(master)


if __name__ == "__main__":
    unittest.main()
