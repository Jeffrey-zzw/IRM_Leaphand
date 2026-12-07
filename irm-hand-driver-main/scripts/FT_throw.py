#!/usr/bin/env python3
"""Inspect or replay one recorded LEAP Hand throw on HLS3915M motors."""

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np

from FT_motor_test import (
    FULL_POSITION_FEEDBACK, Motor, MotorError, POSITION_SCALE,
    check_gain_secondary_ids, decode_feedback, enable_full_feedback,
    position_raw, prepare_serial_cleanup, restore_feedback,
    stop_group, sync_write, verify_values, word,
)
from scservo_sdk import COMM_SUCCESS, GroupSyncRead, PortHandler, sms_sts
from throw_data.export_throw import ACTUATORS


DATA_DIR = Path(__file__).resolve().parent / "throw_data"
DEFAULT_MOTION = DATA_DIR / "d60_P2_first_throw_100hz.csv"
DEFAULT_PROFILE = DATA_DIR / "mapping.example.json"
PERIOD = 0.01
MAX_LATE_S = 0.005
TICKS_PER_RAD = 4096 / (2 * math.pi)
PREP_SPEED_RAW = 10
PREP_ACCEL_RAW = 10
PREP_TOLERANCE_TICKS = math.ceil(2 / POSITION_SCALE)
PREP_POLL_S = 0.05
PREP_STABLE_S = 0.2
PREP_TIMEOUT_S = 30.0


def load_motion(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        if tuple(next(reader, ())) != ("time_s", *ACTUATORS):
            raise MotorError("轨迹列名称或关节顺序不正确")
        try:
            values = np.asarray([[float(x) for x in row] for row in reader], dtype=float)
        except ValueError as exc:
            raise MotorError("轨迹包含无效数字或列数不一致") from exc
    if values.ndim != 2 or values.shape[1] != 17 or len(values) < 2:
        raise MotorError("轨迹格式不正确")
    if not np.isfinite(values).all():
        raise MotorError("轨迹包含非有限数值")
    times = values[:, 0]
    if not np.isclose(times[0], 0, atol=1e-9) or not np.allclose(
            np.diff(times), PERIOD, atol=1e-8, rtol=0):
        raise MotorError("轨迹必须从 0 秒开始，并以 10 ms 等间隔采样")
    if times[-1] > 5:
        raise MotorError("单次动作不能超过 5 秒")
    return times, values[:, 1:]


def load_profile(path, complete=False):
    with Path(path).open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise MotorError("映射文件必须是 JSON 对象")
    joints = data.get("joints")
    if not isinstance(joints, list) or len(joints) != len(ACTUATORS):
        raise MotorError("映射文件必须包含 16 个关节")
    by_name = {}
    ids = set()
    for joint in joints:
        if not isinstance(joint, dict) or joint.get("actuator") not in ACTUATORS:
            raise MotorError("映射文件存在未知关节")
        name, motor_id = joint["actuator"], joint.get("id")
        if name in by_name or type(motor_id) is not int or not 0 <= motor_id <= 31 or motor_id in ids:
            raise MotorError("关节名称或 ID 重复，或 ID 不在 0–31 范围")
        by_name[name] = joint
        ids.add(motor_id)
    if set(by_name) != set(ACTUATORS):
        raise MotorError("映射文件缺少关节")
    ordered = [by_name[name] for name in ACTUATORS]
    if complete:
        for joint in ordered:
            sign, zero = joint.get("direction"), joint.get("zero_tick")
            if type(sign) is not int or sign not in (-1, 1):
                raise MotorError(f"ID {joint['id']} 尚未确认仿真与电机的方向对应")
            if type(zero) is not int:
                raise MotorError(f"ID {joint['id']} 尚未填写零位")
    return ordered


def resample_motion(times, positions, slow):
    if not math.isfinite(slow) or not 1 <= slow <= 20:
        raise MotorError("慢放倍数必须在 1–20 之间")
    # Keep the hardware update interval at 10 ms even when slowing the action.
    last = round(times[-1] * slow / PERIOD)
    wall_times = np.arange(last + 1, dtype=float) * PERIOD
    sim_times = np.minimum(wall_times / slow, times[-1])
    q = np.column_stack([np.interp(sim_times, times, positions[:, i]) for i in range(16)])
    return wall_times, q


def target_rates(q):
    speed = np.max(np.abs(np.diff(q, axis=0)), axis=0) / PERIOD * 60 / (2 * math.pi)
    accel = (np.max(np.abs(np.diff(q, n=2, axis=0)), axis=0) / PERIOD**2 * 180 / math.pi
             if len(q) > 2 else np.zeros(q.shape[1]))
    return speed, accel


def make_plan(times, positions, joints, slow):
    wall_times, q = resample_motion(times, positions, slow)
    ticks = np.empty(q.shape, dtype=np.int64)
    for i, joint in enumerate(joints):
        values = np.rint(joint["zero_tick"] + joint["direction"] * q[:, i] * TICKS_PER_RAD)
        if not np.isfinite(values).all() or np.any(np.abs(values) > 32767):
            raise MotorError(f"ID {joint['id']} 的目标无法用位置寄存器表示")
        ticks[:, i] = values.astype(np.int64)
    return wall_times, ticks


def preview(times, positions, joints, slow=1.0):
    _, q = resample_motion(times, positions, slow)
    print(f"单次轨迹：{len(times)} 帧，{times[-1]:.2f} 秒，目标更新 100 Hz")
    speed, accel = target_rates(q)
    print(f"按 {slow:g} 倍慢放，目标峰值速度约 {speed.max():.1f} rpm，"
          f"离散目标峰值加速度约 {accel.max():.0f}°/s²。")
    print("按 10 ms 目标差分估算，不含编码器取整；这些不是实测电机速度或加速度。")
    print("ID  仿真关节         初始角°  最小角°  最大角°   电机位置起始/目标范围")
    for i, joint in enumerate(joints):
        degrees = np.degrees(positions[:, i])
        sign, zero = joint.get("direction"), joint.get("zero_tick")
        if type(sign) is int and sign in (-1, 1) and type(zero) is int:
            ticks = np.rint(zero + sign * positions[:, i] * TICKS_PER_RAD).astype(np.int64)
            converted = f"{ticks[0]}/{ticks.min()}–{ticks.max()}"
        else:
            converted = "未确认方向/零位"
        print(f"{joint['id']:2d}  {joint['actuator']:<15} {degrees[0]:8.2f} {degrees.min():8.2f} "
              f"{degrees.max():8.2f}   {converted}")
    print("角度和换算值来自仿真；程序不检查实机起始位置或机械活动范围。")


def scan(packet):
    motors = []
    for motor_id in range(32):
        _, result, error = packet.ping(motor_id)
        if result == COMM_SUCCESS:
            if error:
                raise MotorError(f"ID {motor_id} 的 PING 应答错误 0x{error:02X}")
            motors.append(Motor(packet, motor_id))
    return motors


def mapped_motors(found, joints):
    lookup = {motor.motor_id: motor for motor in found}
    missing = [joint["id"] for joint in joints if joint["id"] not in lookup]
    if missing:
        raise MotorError("没有找到需要的电机 ID：" + ", ".join(map(str, missing)))
    return [lookup[joint["id"]] for joint in joints]


def inspect(packet, joints):
    found = scan(packet)
    print("可通信 ID：" + (", ".join(str(m.motor_id) for m in found) or "无"))
    selected = mapped_motors(found, joints)
    check_gain_secondary_ids(found, selected)
    for motor in selected:
        config, feedback = motor.config(), motor.feedback()
        runtime, _ = motor.read(41, 9)
        factory, _ = motor.read(84, 3)
        acceleration, speed = runtime[0], word(runtime, 5)
        acceleration_text = "最大" if acceleration == 0 else f"{acceleration * 8.79:.1f}°/s²"
        print(f"ID {motor.motor_id:2d} 位置={feedback.position} 速度原始值={feedback.speed} "
              f"电流={feedback.current * 0.0065:.3f}A 温度={feedback.temperature}°C "
              f"状态=0x{feedback.status:02X} 应答=0x{feedback.response_error:02X} "
              f"扭矩={config['torque']} 模式={config['mode']} 分辨率={config['resolution']} "
              f"相位=0x{config['phase']:02X} 固件限位={config['min_tick']}–{config['max_tick']} "
              f"加速度原始值={acceleration}({acceleration_text}) "
              f"运行速度原始值={speed}({speed * 0.732:.2f}rpm) "
              f"出厂速度限值/加速度限值/倍数原始值(84–86)={factory[0]}/{factory[1]}/{factory[2]} "
              f"目标电流原始值={config['goal_torque_raw']} 转矩限制原始值={config['torque_limit_raw']}")
    print("只读取了参数，未写入电机。多圈模式且相位第 4 位为 0 时，位置可能只反馈单圈。")


def automatic_log_path(args):
    def label(value):
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:50]

    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
    speed = "keep" if args.speed_raw is None else str(args.speed_raw)
    accel = "keep" if args.accel_raw is None else str(args.accel_raw)
    filename = (f"throw_{stamp}_{label(args.motion.stem)}_{label(args.profile.stem)}"
                f"_slow{args.slow:g}_v{speed}_a{accel}"
                f"_prepV{PREP_SPEED_RAW}A{PREP_ACCEL_RAW}_b{args.baud}.csv")
    return Path("logs") / filename


def group_feedback(reader, motors):
    result = reader.txRxPacket()
    if result != COMM_SUCCESS or not reader.last_result:
        raise MotorError("同步读取失败，反馈可能不完整")
    observations = []
    for motor in motors:
        payload = reader.data_dict.get(motor.motor_id)
        if payload is None or len(payload) != 32:
            raise MotorError(f"ID {motor.motor_id} 的同步反馈不完整")
        error, data = payload[0], payload[1:]
        feedback = decode_feedback(data[16:31], error)
        observations.append((word(data, 2), data[0], feedback))
    return observations


class EventLog:
    def __init__(self, writer):
        self.writer = writer

    def record(self, event, *args, **kwargs):
        self.writer.writerow([time.monotonic(), "", event, kwargs.get("motor_id", ""),
                              "", "", "", "", "", "", "", "", "", "", "", "",
                              kwargs.get("message", "")])


def log_feedback(writer, event, motion_time, motor, target, observation):
    echo, torque, fb = observation
    writer.writerow([f"{time.monotonic():.6f}", motion_time, event, motor.motor_id, target,
                     echo, fb.position, fb.speed, f"{fb.current * .0065:.4f}",
                     fb.voltage, fb.temperature, torque, f"0x{fb.status:02X}",
                     f"0x{fb.response_error:02X}", fb.moving, fb.load, ""])


def prepare_pose(motors, reader, plan_start, writer):
    goals = [position_raw(int(value)) for value in plan_start]
    sync_write(motors, 42, goals, 2)
    verify_values(motors, 42, goals, 2)
    start, stable_since = time.monotonic(), None
    print("正在回到仿真起始姿态；到位后自动开始播放。")
    while True:
        observations = group_feedback(reader, motors)
        now = time.monotonic()
        ready = True
        waiting = []
        for motor, target, encoded, observation in zip(motors, plan_start, goals, observations):
            echo, torque, fb = observation
            log_feedback(writer, "prepare", "", motor, encoded, observation)
            if echo != encoded or torque != 1 or not fb.clean:
                raise MotorError(f"ID {motor.motor_id} 准备姿态时的目标回读、扭矩或状态异常")
            if abs(fb.position - int(target)) > PREP_TOLERANCE_TICKS or fb.moving:
                ready = False
                waiting.append(
                    f"ID {motor.motor_id} 目标 {int(target)}、反馈 {fb.position}、"
                    f"误差 {(int(target) - fb.position) * POSITION_SCALE:+.2f}°、"
                    f"运动标志 {fb.moving}、电流 {fb.current * .0065:+.3f} A、"
                    f"温度 {fb.temperature}°C"
                )
        if ready:
            stable_since = now if stable_since is None else stable_since
            if now - stable_since >= PREP_STABLE_S:
                return
        else:
            stable_since = None
        if now - start >= PREP_TIMEOUT_S:
            detail = "；".join(waiting) if waiting else "所有电机尚未稳定满 0.2 秒"
            raise MotorError(f"准备姿态未在 30 秒内到位并稳定，未开始抛球：{detail}")
        time.sleep(PREP_POLL_S)


def run_motion(packet, port, joints, wall_times, plan, writer, speed_raw=None, accel_raw=None,
               requirements=None):
    recorder = EventLog(writer)
    found = scan(packet)
    motors = mapped_motors(found, joints)
    check_gain_secondary_ids(found, motors)
    for motor in motors:
        config = motor.config()
        recorder.record("motor_config", motor_id=motor.motor_id, message=json.dumps(config))
        if config["torque"] != 0 or config["mode"] != 0 or config["resolution"] != 1:
            raise MotorError(f"ID {motor.motor_id} 必须关闭扭矩，且处于位置模式和分辨率 1")
        print(f"ID {motor.motor_id}：沿用目标电流原始值 {config['goal_torque_raw']}、"
              f"转矩限制原始值 {config['torque_limit_raw']}。")
    uncertain = False
    changed_runtime = []
    try:
        # On 0/0 multi-turn mode, single-turn feedback cannot establish the true
        # position. Reuse the existing RAM-only phase setup and restoration.
        need_full = [motor for motor in motors if motor.last_config["min_tick"] ==
                     motor.last_config["max_tick"] == 0 and not
                     motor.last_config["phase"] & FULL_POSITION_FEEDBACK]
        enable_full_feedback(need_full, recorder)
        for motor in motors:
            config = motor.config()
            if (config["min_tick"] == config["max_tick"] == 0 and not
                    config["phase"] & FULL_POSITION_FEEDBACK):
                raise MotorError(f"ID {motor.motor_id} 未开启完整位置反馈，无法读取当前位置")

        settings = [(41, 1, accel_raw, PREP_ACCEL_RAW, "加速度"),
                    (46, 2, speed_raw, PREP_SPEED_RAW, "速度")]
        old_settings = {}
        for address, size, _, _, _ in settings:
            old_values = []
            for motor in motors:
                data, _ = motor.read(address, size)
                old_values.append(data[0] if size == 1 else word(data, 0))
            old_settings[address] = old_values
        if requirements is None:
            requirements = target_rates(plan / TICKS_PER_RAD)
        peak_speeds, peak_accels = requirements
        run_speeds = old_settings[46] if speed_raw is None else [speed_raw] * len(motors)
        run_accels = old_settings[41] if accel_raw is None else [accel_raw] * len(motors)
        for motor, old_speed, old_accel, speed, accel, needed_speed, needed_accel in zip(
                motors, old_settings[46], old_settings[41], run_speeds, run_accels,
                peak_speeds, peak_accels):
            accel_text = "最大" if accel == 0 else f"{accel * 8.79:.1f}°/s²"
            print(f"ID {motor.motor_id}：当前速度/加速度 {old_speed}/{old_accel}；"
                  f"抛球设置 {speed}({speed * .732:.2f}rpm)/{accel}({accel_text})；"
                  f"目标峰值 {needed_speed:.1f}rpm、{needed_accel:.0f}°/s²。")
            recorder.record("settings", motor_id=motor.motor_id, message=json.dumps({
                "original_speed_raw": old_speed, "original_accel_raw": old_accel,
                "run_speed_raw": speed, "run_accel_raw": accel,
                "target_peak_rpm": round(float(needed_speed), 2),
                "target_peak_accel_deg_s2": round(float(needed_accel), 1)}))
            if speed == 0 or speed * .732 < needed_speed:
                print(f"ID {motor.motor_id}：速度设置可能不足以跟随目标。")
            if accel != 0 and accel * 8.79 < needed_accel:
                print(f"ID {motor.motor_id}：加速度设置低于目标差分估计值，实际跟随需测量。")
        for address, size, _, prep, _ in settings:
            # Track before writing: an interrupted write may still take effect.
            changed_runtime.append((address, size, old_settings[address]))
            sync_write(motors, address, [prep] * len(motors), size)
            verify_values(motors, address, [prep] * len(motors), size)
        print(f"准备阶段速度/加速度原始值：{PREP_SPEED_RAW}/{PREP_ACCEL_RAW}。")

        reader = GroupSyncRead(packet, 40, 31)
        for motor in motors:
            if not reader.addParam(motor.motor_id):
                raise MotorError(f"ID {motor.motor_id} 无法加入同步读取")
        # Refresh all positions together immediately before the first write:
        # individual startup reads may be stale while the unpowered hand moves.
        observations = group_feedback(reader, motors)
        initial = []
        for motor, (_, torque, feedback) in zip(motors, observations):
            if torque != 0 or not feedback.clean:
                raise MotorError(f"ID {motor.motor_id} 的扭矩或状态异常")
            initial.append(feedback.position)
        # The current-position goal may itself enable torque. Mark all motors
        # before attempting the write, so all are released on any error.
        for motor in motors:
            motor.control_started = True
        initial_raw = [position_raw(x) for x in initial]
        sync_write(motors, 42, initial_raw, 2)
        verify_values(motors, 42, initial_raw, 2)
        observations = group_feedback(reader, motors)
        torque = [row[1] for row in observations]
        if all(value == 0 for value in torque):
            sync_write(motors, 40, [1] * len(motors), 1)
            verify_values(motors, 40, [1] * len(motors), 1)
            observations = group_feedback(reader, motors)
        elif not all(value == 1 for value in torque):
            raise MotorError("电机扭矩使能状态不一致")
        for motor, expected, (echo, torque, fb) in zip(motors, initial_raw, observations):
            if echo != expected or torque != 1 or not fb.clean:
                raise MotorError(f"ID {motor.motor_id} 的初始目标、扭矩或状态异常")

        recorder.record("prepare_start", message=f"speed_raw={PREP_SPEED_RAW},accel_raw={PREP_ACCEL_RAW}")
        prepare_pose(motors, reader, plan[0], writer)
        recorder.record("prepare_complete", message="已到位并稳定，开始恢复抛球设置")
        for address, size, requested, _, label in settings:
            values = old_settings[address] if requested is None else [requested] * len(motors)
            sync_write(motors, address, values, size)
            verify_values(motors, address, values, size)
            print(f"抛球阶段已设置{label}：" + ("沿用原值" if requested is None else str(requested)))

        start = time.monotonic()
        recorder.record("motion_start")
        for t, goal in zip(wall_times, plan):
            deadline = start + float(t)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            now = time.monotonic()
            if now - deadline > MAX_LATE_S:
                raise MotorError("控制周期严重超时，停止发送后续目标")
            values = [position_raw(int(x)) for x in goal]
            sync_write(motors, 42, values, 2)
            observations = group_feedback(reader, motors)
            for motor, target, (echo, torque, fb) in zip(motors, values, observations):
                log_feedback(writer, "sample", f"{t:.2f}", motor, target, (echo, torque, fb))
                if echo != target or torque != 1 or not fb.clean:
                    raise MotorError(f"ID {motor.motor_id} 目标回读不一致或报告错误")
        recorder.record("motion_complete")
        print("一次动作的目标已发送并回读；下面尝试释放电机。")
    except BaseException as exc:
        uncertain = True
        try:
            recorder.record("error", message=str(exc) or type(exc).__name__)
        except OSError:
            pass
        raise
    finally:
        serial_clean = prepare_serial_cleanup(port, uncertain)
        results = stop_group(motors)
        cleanup_errors = []
        for motor in motors:
            if motor.control_started:
                print(f"ID {motor.motor_id}：{results[motor.motor_id]}")
                try:
                    recorder.record("shutdown", motor_id=motor.motor_id, message=results[motor.motor_id])
                except OSError:
                    pass
                if not results[motor.motor_id].startswith("已"):
                    cleanup_errors.append(f"ID {motor.motor_id} 的扭矩关闭未确认")
        if serial_clean and not cleanup_errors:
            for address, size, values in reversed(changed_runtime):
                try:
                    sync_write(motors, address, values, size)
                    verify_values(motors, address, values, size)
                    recorder.record("setting_restored", message=f"address={address}, values={values}")
                except Exception as exc:
                    cleanup_errors.append(f"地址 {address} 的原设置未确认恢复：{exc}")
                    break
            if cleanup_errors:
                cleanup_errors.append("通信状态不可靠，多圈反馈设置未恢复")
            elif not restore_feedback(motors, recorder):
                cleanup_errors.append("多圈反馈未全部恢复")
        else:
            cleanup_errors.append("串口或扭矩状态不可靠，原设置未恢复")
        if cleanup_errors:
            original = sys.exc_info()[1]
            detail = "；".join(cleanup_errors)
            if original:
                detail += f"；原停止原因：{original}"
            raise MotorError(detail + "；请断电检查")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preview", "inspect", "run"))
    parser.add_argument("--motion", type=Path, default=DEFAULT_MOTION)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--device", default="/dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=1000000)
    parser.add_argument("--slow", type=float, default=1.0, help="动作慢放倍数，1–20")
    parser.add_argument("--speed-raw", type=int, help="可选：临时设置运行速度原始值")
    parser.add_argument("--accel-raw", type=int, help="可选：临时设置加速度原始值")
    parser.add_argument("--log", type=Path, help="可选：指定新的 CSV 路径；默认自动保存在 logs 目录")
    args = parser.parse_args(argv)
    port = None
    try:
        times, positions = load_motion(args.motion)
        joints = load_profile(args.profile, complete=args.command == "run")
        if args.command == "preview":
            preview(times, positions, joints, args.slow)
            return 0
        if args.command == "run":
            if args.speed_raw is not None and not 1 <= args.speed_raw <= 32767:
                raise MotorError("速度原始值必须在 1–32767 之间")
            if args.accel_raw is not None and not 0 <= args.accel_raw <= 254:
                raise MotorError("加速度原始值必须在 0–254 之间")
            wall_times, plan = make_plan(times, positions, joints, args.slow)
            _, q = resample_motion(times, positions, args.slow)
            requirements = target_rates(q)
            log_path = args.log or automatic_log_path(args)
            if args.log is None:
                log_path.parent.mkdir(parents=True, exist_ok=True)
            log = log_path.open("x", encoding="utf-8", newline="", buffering=1)
            print(f"CSV 记录：{log_path}", flush=True)
            writer = csv.writer(log)
            writer.writerow(["monotonic_s", "motion_time_s", "event", "motor_id", "goal_raw", "goal_readback_raw",
                             "position_raw", "speed_raw", "current_A", "voltage_V", "temperature_C",
                             "torque_enabled", "status", "response_error", "moving", "load_raw", "message"])
            EventLog(writer).record("parameters", message=json.dumps({
                "motion": str(args.motion), "profile": str(args.profile), "device": args.device,
                "baud": args.baud, "slow": args.slow, "speed_raw": args.speed_raw,
                "accel_raw": args.accel_raw, "started_at": datetime.now().astimezone().isoformat(),
                "prepare_speed_raw": PREP_SPEED_RAW, "prepare_accel_raw": PREP_ACCEL_RAW},
                ensure_ascii=False))
        else:
            log = None
        try:
            port = PortHandler(args.device)
            if not port.setBaudRate(args.baud):
                raise MotorError("串口波特率不受支持")
            packet = sms_sts(port)
            if args.command == "inspect":
                inspect(packet, joints)
            else:
                run_motion(packet, port, joints, wall_times, plan, writer, args.speed_raw, args.accel_raw,
                           requirements)
        except (OSError, ValueError, KeyError, MotorError, KeyboardInterrupt) as exc:
            if log is not None:
                try:
                    EventLog(writer).record("run_stopped", message=str(exc) or type(exc).__name__)
                except OSError:
                    pass
            raise
        finally:
            if port is not None and port.is_open:
                port.closePort()
            if log is not None:
                log.close()
        return 0
    except KeyboardInterrupt:
        print("\n已中断；如果正在运动，已尝试释放电机。", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, MotorError) as exc:
        print(f"停止：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
