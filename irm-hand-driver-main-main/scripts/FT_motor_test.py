#!/usr/bin/env python3
"""HLS3915M monitor and position test with synchronized release and hold."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import select
import sys
import time

from scservo_sdk import COMM_SUCCESS, GroupSyncWrite, PortHandler, sms_sts
from scservo_sdk.port_handler import LATENCY_TIMER
from scservo_sdk.protocol_packet_handler import TXPACKET_MAX_LEN


POSITION_SCALE = 360.0 / 4096
CENTER_POSITION = 2048
MAX_POSITION = 4095
MAX_MULTI_POSITION = 32767
FULL_POSITION_FEEDBACK = 0x10
DIRECTION_PHASE_BITS = 0x86
MAX_RESET_DEG = MAX_POSITION * POSITION_SCALE
POSITION_TOLERANCE_DEG = 0.5
GAIN_ADDRESSES = {"p": 50, "d": 51, "i": 52}
GAIN_NAMES = {address: name.upper() for name, address in GAIN_ADDRESSES.items()}
GAIN_EEPROM = {50: 21, 51: 22, 52: 23}
# A two-byte sync write needs 8 framing bytes and 3 bytes per motor.
MAX_SYNC_IDS = (TXPACKET_MAX_LEN - 8) // 3
DEFAULT_JOINT_LIMITS = Path(__file__).with_name("FT_motor_test_joint_limits.json")


class MotorError(Exception):
    pass


def sign_magnitude(value, sign_bit):
    sign = 1 << sign_bit
    return -(value & (sign - 1)) if value & sign else value


def word(data, offset):
    return data[offset] | (data[offset + 1] << 8)


def position_degrees(position):
    return (position - CENTER_POSITION) * POSITION_SCALE


def position_raw(position):
    if not -MAX_MULTI_POSITION <= position <= MAX_MULTI_POSITION:
        raise MotorError("目标位置超出寄存器可表示的范围")
    return (-position | 0x8000) if position < 0 else position


def position_limits(config):
    low, high = config["min_tick"], config["max_tick"]
    if low == high == 0:
        if not config["phase"] & FULL_POSITION_FEEDBACK:
            raise MotorError("电机处于多圈模式，但只返回单圈角度，无法确定完整位置")
        return -MAX_MULTI_POSITION, MAX_MULTI_POSITION
    if 0 <= low < high <= MAX_POSITION:
        return low, high
    raise MotorError("电机角度限制配置无效，拒绝运动")


@dataclass(frozen=True)
class Feedback:
    position: int
    speed: int
    load: int
    voltage: float
    temperature: int
    status: int
    moving: int
    current: int
    response_error: int

    @property
    def clean(self):
        return self.status == 0 and self.response_error == 0


def decode_feedback(data, response_error):
    if len(data) != 15:
        raise MotorError(f"反馈长度不正确：期望 15 字节，实际 {len(data)} 字节")
    return Feedback(
        position=sign_magnitude(word(data, 0), 15),
        speed=sign_magnitude(word(data, 2), 15),
        load=sign_magnitude(word(data, 4), 10),
        voltage=data[6] * 0.1,
        temperature=data[7],
        status=data[9],
        moving=data[10],
        current=sign_magnitude(word(data, 13), 15),
        response_error=response_error,
    )


class Motor:
    def __init__(self, packet, motor_id, low_deg=None, high_deg=None,
                 expected_goal_torque=None, expected_torque_limit=None,
                 require_range=False):
        self.packet = packet
        self.motor_id = motor_id
        self.low_deg = low_deg
        self.high_deg = high_deg
        self.require_range = require_range
        self.expected_goal_torque = expected_goal_torque
        self.expected_torque_limit = expected_torque_limit
        self.control_started = False
        self.last_goal = None
        self.last_config = None
        self.original_phase = None
        self.original_gains = {}
        self.expected_gains = {}
        self.eeprom_unlock_pending = False
        self.monitored = False

    def read(self, address, length, require_clean=True):
        data, result, error = self.packet.readTxRx(self.motor_id, address, length)
        if result != COMM_SUCCESS:
            raise MotorError(self.packet.getTxRxResult(result) or f"通信错误 {result}")
        if len(data) != length:
            raise MotorError(f"地址 {address} 的返回长度不正确")
        if require_clean and error:
            raise MotorError(f"电机应答错误：0x{error:02X}")
        return data, error

    def feedback(self):
        data, error = self.read(56, 15, require_clean=False)
        return decode_feedback(data, error)

    def config(self):
        limits, _ = self.read(9, 4)
        phase, _ = self.read(18, 1)
        config, _ = self.read(30, 11)
        runtime, _ = self.read(41, 9)
        self.last_config = {
            "min_tick": word(limits, 0),
            "max_tick": word(limits, 2),
            "phase": phase[0],
            "resolution": config[0],
            "mode": config[3],
            "torque": config[10],
            "goal_torque_raw": word(runtime, 3),
            "torque_limit_raw": word(runtime, 7),
        }
        return self.last_config

    def validate(self, target, feedback, config, max_step=None):
        if (self.low_deg is None) != (self.high_deg is None):
            raise MotorError("手指角度范围需要同时提供上下限")
        if self.require_range and self.low_deg is None:
            raise MotorError("该 ID 未配置工作范围，拒绝位置控制")
        if self.low_deg is not None and self.low_deg >= self.high_deg:
            raise MotorError("该 ID 的工作范围与命令行范围没有有效交集")
        if not feedback.clean:
            raise MotorError("电机有状态错误，拒绝发送位置")
        if config["mode"] != 0:
            raise MotorError(f"电机运行模式为 {config['mode']}，仅支持位置伺服模式 0")
        if config["resolution"] != 1:
            raise MotorError(f"角度分辨率为 {config['resolution']}，仅支持分辨率 1")
        if config["torque"] not in (0, 1):
            raise MotorError(f"扭矩开关状态异常：{config['torque']}")
        if ((self.expected_goal_torque is not None and
             config["goal_torque_raw"] != self.expected_goal_torque) or
                (self.expected_torque_limit is not None and
                 config["torque_limit_raw"] != self.expected_torque_limit)):
            raise MotorError("电机中的目标电流或转矩限制与期望值不同")
        firmware_min, firmware_max = position_limits(config)
        if not (firmware_min <= feedback.position <= firmware_max and
                firmware_min <= target <= firmware_max):
            raise MotorError("当前位置或目标超出电机自身角度限制")
        current_deg = position_degrees(feedback.position)
        target_deg = position_degrees(target)
        if self.low_deg is not None and not (
                self.low_deg <= current_deg <= self.high_deg and
                self.low_deg <= target_deg <= self.high_deg):
            raise MotorError("当前位置或目标超出输入的安全范围")
        if max_step is not None and abs(target_deg - current_deg) > max_step:
            raise MotorError(f"单次变化超过 {max_step:g}°，拒绝运动")

    def write(self, address, value, size):
        if size == 1:
            result, error = self.packet.write1ByteTxRx(self.motor_id, address, value)
        else:
            result, error = self.packet.write2ByteTxRx(self.motor_id, address, value)
        if result != COMM_SUCCESS or error:
            detail = self.packet.getTxRxResult(result) if result != COMM_SUCCESS else f"应答错误 0x{error:02X}"
            raise MotorError(f"写入地址 {address} 失败或未确认：{detail}")
        data, _ = self.read(address, size)
        observed = data[0] if size == 1 else word(data, 0)
        if observed != value:
            raise MotorError(f"地址 {address} 回读为 {observed}，与写入值 {value} 不同")

    def move(self, target, reviewed_feedback, reviewed_config, speed, acceleration):
        feedback = self.feedback()
        config = self.config()
        if config != reviewed_config:
            raise MotorError("操作前电机配置或扭矩状态已变化，请重试")
        # The menu accepts a relative move. Anchor it to the latest position so
        # movement between the menu read and this read does not reverse it.
        target = feedback.position + (target - reviewed_feedback.position)
        self.validate(target, feedback, config)

        # Once any write is attempted, shutdown must try to turn torque off.
        self.control_started = True
        self.write(41, acceleration, 1)
        self.write(46, speed, 2)
        if config["torque"] == 0:
            # HLS may enable torque when a goal is written. Preloading the latest
            # position reduces the initial position difference but can still move.
            self.write(42, position_raw(feedback.position), 2)
            self.write(40, 1, 1)
            feedback = self.feedback()
            config = self.config()
            self.validate(target, feedback, config)
            if config["torque"] != 1:
                raise MotorError("扭矩未确认使能")
        self.write(42, position_raw(target), 2)
        self.last_goal = target
        return target

    def stop(self):
        if not self.control_started:
            return "只读退出，未修改扭矩"
        try:
            result, error = self.packet.write1ByteTxRx(self.motor_id, 40, 0)
            data, read_error = self.read(40, 1, require_clean=False)
            if result != COMM_SUCCESS or error or read_error or data[0] != 0:
                raise MotorError("关闭扭矩的应答或回读未通过")
            return "已发送关闭扭矩并回读确认"
        except Exception as exc:
            return f"无法确认扭矩已关闭：{exc}；请使用现场断电方式"


FIELDS = [
    "timestamp", "elapsed_s", "motor_id", "event", "target_raw", "target_deg",
    "position_raw", "position_deg", "speed_raw", "load_raw", "load_percent",
    "voltage_V", "temperature_C", "current_raw", "current_A", "moving",
    "status", "response_error", "message",
]


class Recorder:
    def __init__(self, file):
        self.file = file
        self.writer = csv.DictWriter(file, fieldnames=FIELDS)
        self.writer.writeheader()
        self.file.flush()
        self.start = time.monotonic()

    def record(self, event, feedback=None, target=None, message="", *, motor_id):
        row = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "elapsed_s": round(time.monotonic() - self.start, 3),
            "motor_id": motor_id,
            "event": event,
            "message": message,
        }
        if target is not None:
            row.update(target_raw=target, target_deg=round(position_degrees(target), 4))
        if feedback is not None:
            row.update(
                position_raw=feedback.position,
                position_deg=round(position_degrees(feedback.position), 4),
                speed_raw=feedback.speed,
                load_raw=feedback.load,
                load_percent=round(feedback.load / 10, 1),
                voltage_V=round(feedback.voltage, 1),
                temperature_C=feedback.temperature,
                current_raw=feedback.current,
                current_A=round(feedback.current * 0.0065, 4),
                moving=feedback.moving,
                status=f"0x{feedback.status:02X}",
                response_error=f"0x{feedback.response_error:02X}",
            )
        self.writer.writerow(row)
        self.file.flush()


def load_joint_limits(path):
    """Read per-motor working ranges; reject malformed or duplicate entries."""
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"重复的配置项：{key}")
            result[key] = value
        return result

    with path.open(encoding="utf-8") as file:
        document = json.load(file, object_pairs_hook=unique_pairs)
    if not isinstance(document, dict) or not isinstance(document.get("limits_deg"), dict):
        raise ValueError("需要 limits_deg 字典")
    entries = document["limits_deg"]
    if not entries:
        raise ValueError("未配置任何电机范围")
    limits = {}
    for key, pair in entries.items():
        if not key.isdigit() or str(int(key)) != key or not 0 <= int(key) <= 253:
            raise ValueError(f"电机 ID 无效：{key}")
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) for value in pair)):
            raise ValueError(f"ID {key} 的范围必须是两个有限数字")
        low, high = pair
        if not position_degrees(-MAX_MULTI_POSITION) <= low < high <= position_degrees(MAX_MULTI_POSITION):
            raise ValueError(f"ID {key} 的角度范围无效")
        limits[int(key)] = (low, high)
    return limits


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="HLS3915M 电机监测、同步释放和保持")
    parser.add_argument("-d", "--device", default="/dev/ttyACM0", help="串口设备")
    parser.add_argument("-b", "--baud", type=int, default=1000000, help="串口波特率")
    parser.add_argument("--rate", type=float, default=5.0, help="读取频率，默认 5 Hz")
    parser.add_argument("--log", type=Path, help="CSV 文件路径，不能覆盖已有文件")
    parser.add_argument("--joint-limits", type=Path, default=DEFAULT_JOINT_LIMITS,
                        help="逐电机工作范围 JSON 文件")
    parser.add_argument("--min-deg", type=float, help="可选：归中角度安全下限，须与 --max-deg 一起使用")
    parser.add_argument("--max-deg", type=float, help="可选：归中角度安全上限，须与 --min-deg 一起使用")
    parser.add_argument("--expect-goal-torque-raw", type=int, help="可选：期望的目标电流原始值（44，仅比对）")
    parser.add_argument("--expect-torque-limit-raw", type=int, help="可选：期望的转矩限制原始值（48，仅比对）")
    parser.add_argument("--speed-raw", type=int, default=1, help="速度原始值 0–32767，0 表示停止，默认 1")
    parser.add_argument("--accel-raw", type=int, default=1, help="加速度原始值 0–254，0 表示最大加速度，默认 1")
    args = parser.parse_args(argv)
    if not math.isfinite(args.rate) or not 0.2 <= args.rate <= 20:
        parser.error("读取频率必须在 0.2–20 Hz 之间")
    if not 0 <= args.speed_raw <= 32767:
        parser.error("速度原始值必须在 0–32767 之间")
    if not 0 <= args.accel_raw <= 254:
        parser.error("加速度原始值必须在 0–254 之间")
    if (args.min_deg is None) != (args.max_deg is None):
        parser.error("--min-deg 和 --max-deg 需要同时提供")
    if args.min_deg is not None and (
            not math.isfinite(args.min_deg) or not math.isfinite(args.max_deg) or
            not position_degrees(-MAX_MULTI_POSITION) <= args.min_deg < args.max_deg <= position_degrees(MAX_MULTI_POSITION)):
        parser.error("手指角度范围无效")
    if any(value is not None and not 0 <= value <= 65535 for value in
           (args.expect_goal_torque_raw, args.expect_torque_limit_raw)):
        parser.error("目标电流和转矩限制的期望原始值必须在 0–65535 之间")
    try:
        args.joint_limits_by_id = load_joint_limits(args.joint_limits)
    except (OSError, ValueError) as exc:
        parser.error(f"无法读取逐电机工作范围 {args.joint_limits}：{exc}")
    if not sys.stdin.isatty():
        parser.error("菜单需要交互式终端，不能从管道或文件输入")
    return args


def configured_motor(packet, motor_id, args):
    """Intersect the per-motor range with any explicit global restrictions."""
    limits = getattr(args, "joint_limits_by_id", None)
    if limits is None:
        # Preserve the programmatic API for callers constructing their own args.
        low, high, require_range = args.min_deg, args.max_deg, False
    elif motor_id not in limits:
        low, high, require_range = None, None, True
    else:
        low, high = limits[motor_id]
        if args.min_deg is not None:
            low = max(low, args.min_deg)
            high = min(high, args.max_deg)
        require_range = True
    return Motor(packet, motor_id, low, high,
                 args.expect_goal_torque_raw, args.expect_torque_limit_raw,
                 require_range=require_range)


def parse_ids(text):
    try:
        values = [int(part) for part in text.replace(",", " ").split()]
    except ValueError as exc:
        raise ValueError("电机 ID 请输入整数，使用空格或逗号分隔") from exc
    if not values or any(not 0 <= motor_id <= 253 for motor_id in values):
        raise ValueError("电机 ID 必须在 0–253 之间")
    if len(values) != len(set(values)):
        raise ValueError("电机 ID 不能重复")
    if len(values) > MAX_SYNC_IDS:
        raise ValueError(f"一次同步控制最多支持 {MAX_SYNC_IDS} 个电机")
    return values


def target_from_offset(text, feedback):
    try:
        value = float(text)
    except ValueError as exc:
        raise MotorError("位置必须是数字") from exc
    if not math.isfinite(value):
        raise MotorError("位置必须是有限数字")
    value += feedback.position * POSITION_SCALE
    if not -MAX_MULTI_POSITION * POSITION_SCALE <= value <= MAX_MULTI_POSITION * POSITION_SCALE:
        raise MotorError("目标超出多圈位置寄存器范围")
    return round(value / POSITION_SCALE)


def parse_deadzone(text):
    try:
        values = [int(part) for part in text.replace(",", " ").split()]
    except ValueError as exc:
        raise ValueError("死区请输入 0–16 的整数") from exc
    if len(values) not in (1, 2) or any(not 0 <= value <= 16 for value in values):
        raise ValueError("输入一个或两个 0–16 的整数")
    return values[0], values[-1]


def parse_gain(text):
    parts = text.lower().split()
    if len(parts) != 2 or parts[0] not in GAIN_ADDRESSES:
        raise ValueError("请输入 P、I 或 D 和一个 0–254 的整数，例如 P 30")
    try:
        value = int(parts[1])
    except ValueError as exc:
        raise ValueError("参数值必须是 0–254 的整数") from exc
    if not 0 <= value <= 254:
        raise ValueError("参数值必须是 0–254 的整数")
    return GAIN_ADDRESSES[parts[0]], value


def parse_gains(text):
    """Accept either one named gain or three values in P, I, D order."""
    parts = text.replace(",", " ").split()
    if len(parts) != 3:
        address, value = parse_gain(text)
        return {address: value}
    try:
        values = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError("请输入 P I D 三个 0–254 的整数") from exc
    if any(not 0 <= value <= 254 for value in values):
        raise ValueError("参数值必须是 0–254 的整数")
    return dict(zip((50, 52, 51), values))


def sync_write(motors, address, values, size):
    if len(motors) != len(values) or not motors:
        raise MotorError("同步写参数数量不正确")
    packet = motors[0].packet
    if any(motor.packet is not packet for motor in motors):
        raise MotorError("同步控制要求电机使用同一串口")
    group = GroupSyncWrite(packet, address, size)
    for motor, value in zip(motors, values):
        data = [(value >> (8 * offset)) & 0xff for offset in range(size)]
        if not group.addParam(motor.motor_id, data):
            raise MotorError(f"ID {motor.motor_id} 无法加入同步写")
    result = group.txPacket()
    if result != COMM_SUCCESS:
        raise MotorError(f"同步写地址 {address} 发送失败：{packet.getTxRxResult(result)}")


def readback(motors, address, size, require_clean=True):
    values, errors = [], []
    for motor in motors:
        try:
            data, _ = motor.read(address, size, require_clean=require_clean)
            value = data[0] if size == 1 else word(data, 0)
            values.append(value)
        except Exception as exc:
            values.append(None)
            errors.append(f"ID {motor.motor_id}: {exc}")
    if errors:
        raise MotorError("读取失败：" + "；".join(errors))
    return values


def verify_values(motors, address, expected, size, require_clean=True):
    values = readback(motors, address, size, require_clean=require_clean)
    mismatches = [
        f"ID {motor.motor_id}: {value} != {wanted}"
        for motor, value, wanted in zip(motors, values, expected) if value != wanted
    ]
    if mismatches:
        raise MotorError(f"地址 {address} 回读不一致：" + "；".join(mismatches))


def check_gain_secondary_ids(motors, targets, require_clean=True):
    selected_ids = {motor.motor_id for motor in targets}
    for motor, secondary in zip(motors, readback(motors, 7, 1, require_clean=require_clean)):
        if secondary in selected_ids and secondary != motor.motor_id:
            raise MotorError(f"ID {motor.motor_id} 的副 ID {secondary} 与所选 ID 冲突")


def set_gain(motors, selected, address, value, recorder):
    set_gain_values(motors, selected, address, [value] * len(selected), recorder)


def set_gain_values(motors, selected, address, values, recorder):
    if (address not in GAIN_NAMES or len(selected) != len(values) or not selected or
            any(not isinstance(value, int) or not 0 <= value <= 254 for value in values)):
        raise MotorError("PID 参数地址或数值无效")
    for motor in selected:
        config = motor.config()
        feedback = motor.feedback()
        if config["mode"] != 0 or config["torque"] not in (0, 1) or not feedback.clean:
            raise MotorError(f"ID {motor.motor_id} 不是正常的位置伺服状态")
    current = readback(selected, address, 1)
    for motor, old in zip(selected, current):
        if address in motor.original_gains and old not in motor.expected_gains[address]:
            raise MotorError(f"ID {motor.motor_id} 的参数已被外部修改，停止写入")
    changes = [(motor, old, value) for motor, old, value in zip(selected, current, values) if old != value]
    if not changes:
        print("所选电机的参数已是该值。")
        return
    affected = [motor for motor, _, _ in changes]
    check_gain_secondary_ids(motors, affected)
    name = GAIN_NAMES[address]
    for motor, old, value in changes:
        motor.original_gains.setdefault(address, old)
        motor.expected_gains.setdefault(address, set()).update((old, value))
        recorder.record("gain_attempt", message=f"{name} {old} -> {value}", motor_id=motor.motor_id)
    try:
        sync_write(affected, address, [value for _, _, value in changes], 1)
        verify_values(affected, address, [value for _, _, value in changes], 1)
    except Exception as exc:
        raise MotorError(f"{name} 写入或回读失败，部分电机可能已修改；将尝试恢复：{exc}") from exc
    for motor, _, value in changes:
        recorder.record("gain_set", message=f"{name} {value}", motor_id=motor.motor_id)
    if len(set(values)) == 1:
        print(f"已将 ID {', '.join(str(m.motor_id) for m in affected)} 的 {name} 设为 {values[0]} 并回读确认。")
    else:
        print(f"已更新 {name} 并逐个回读确认：" + ", ".join(
            f"ID {motor.motor_id}={value}" for motor, _, value in changes))


def restore_gains(motors, selected, recorder):
    targets = [motor for motor in selected if motor.original_gains]
    if not targets:
        return True

    def record_result(event, motor, message):
        try:
            recorder.record(event, message=message, motor_id=motor.motor_id)
        except OSError:
            pass

    success = True
    for address, name in GAIN_NAMES.items():
        changes = []
        for motor in targets:
            if address not in motor.original_gains:
                continue
            try:
                mode, _ = motor.read(33, 1, require_clean=False)
                data, _ = motor.read(address, 1, require_clean=False)
                if data[0] not in motor.expected_gains[address]:
                    raise MotorError(f"当前值 {data[0]} 与本程序记录不符")
                if data[0] != motor.original_gains[address]:
                    if mode[0] != 0:
                        raise MotorError("电机运行模式已改变")
                    changes.append(motor)
                    continue
                del motor.original_gains[address]
                del motor.expected_gains[address]
                message = f"{name} 已是原值 {data[0]}"
                print(f"ID {motor.motor_id}：{message}。")
                record_result("gain_restored", motor, message)
            except Exception as exc:
                success = False
                message = f"无法确认恢复 {name}：{exc}"
                print(f"ID {motor.motor_id}：{message}", file=sys.stderr)
                record_result("gain_restore_error", motor, message)
        if not changes:
            continue
        try:
            check_gain_secondary_ids(motors, changes, require_clean=False)
        except Exception as exc:
            success = False
            message = f"无法安全恢复 {name}：{exc}"
            print(f"{message}；请断电后检查。", file=sys.stderr)
            for motor in changes:
                record_result("gain_restore_error", motor, message)
            continue
        try:
            sync_write(changes, address, [motor.original_gains[address] for motor in changes], 1)
        except Exception as exc:
            print(f"{name} 恢复指令未确认：{exc}", file=sys.stderr)
        for motor in changes:
            try:
                data, _ = motor.read(address, 1, require_clean=False)
                if data[0] != motor.original_gains[address]:
                    raise MotorError(f"回读为 {data[0]}，原值为 {motor.original_gains[address]}")
                message = f"{name} 已恢复为 {data[0]}"
                del motor.original_gains[address]
                del motor.expected_gains[address]
                print(f"ID {motor.motor_id}：{message}。")
                record_result("gain_restored", motor, message)
            except Exception as exc:
                success = False
                message = f"无法确认恢复 {name}：{exc}"
                print(f"ID {motor.motor_id}：{message}", file=sys.stderr)
                record_result("gain_restore_error", motor, message)
    if not success:
        print("部分 PID 未确认恢复；请断电后检查。", file=sys.stderr)
    return success


def relock_eeprom(motor):
    motor.write(55, 1, 1)
    motor.eeprom_unlock_pending = False


def save_gains(motors, selected, requests, recorder):
    """Save selected gains to EEPROM and apply them to the runtime registers."""
    if not selected or len(selected) != len(requests):
        raise MotorError("PID 保存参数数量不正确")
    addresses = set(requests[0])
    if (not addresses or not addresses <= set(GAIN_NAMES) or
            any(set(request) != addresses or any(not isinstance(value, int) or not 0 <= value <= 254
                                                  for value in request.values()) for request in requests)):
        raise MotorError("PID 保存参数无效")

    check_gain_secondary_ids(motors, selected)
    prior = []
    torque_on = False
    for motor, request in zip(selected, requests):
        config, feedback = motor.config(), motor.feedback()
        lock, _ = motor.read(55, 1)
        if config["mode"] != 0 or config["torque"] not in (0, 1) or not feedback.clean:
            raise MotorError(f"ID {motor.motor_id} 不是正常的位置伺服状态，未保存")
        if lock[0] != 1:
            raise MotorError(f"ID {motor.motor_id} 写锁不是 1，未保存")
        torque_on |= config["torque"] == 1
        previous = {}
        for address in sorted(addresses):
            runtime, _ = motor.read(address, 1)
            if address in motor.original_gains and runtime[0] not in motor.expected_gains[address]:
                raise MotorError(f"ID {motor.motor_id} 的 {GAIN_NAMES[address]} 已被外部修改")
            stored, _ = motor.read(GAIN_EEPROM[address], 1)
            previous[address] = stored[0]
        prior.append(previous)

    if torque_on:
        release_group(selected)
        print("已释放所选电机的扭矩，保存后保持释放。", flush=True)
    for motor in selected:
        config, feedback = motor.config(), motor.feedback()
        if config["mode"] != 0 or config["torque"] != 0 or not feedback.clean:
            raise MotorError(f"ID {motor.motor_id} 未处于扭矩关闭的正常状态，未保存")

    for motor, request, previous in zip(selected, requests, prior):
        for address in sorted(addresses):
            if address in motor.original_gains:
                # Some firmware may copy an EEPROM write to the runtime register.
                motor.expected_gains[address].add(request[address])
            recorder.record("gain_save_attempt", motor_id=motor.motor_id,
                            message=f"{GAIN_NAMES[address]} {previous[address]} -> {request[address]}")
        motor.eeprom_unlock_pending = True  # An unacknowledged unlock may still have succeeded.
        try:
            motor.write(55, 0, 1)
            for address in sorted(addresses):
                torque, _ = motor.read(40, 1)
                if torque[0] != 0:
                    raise MotorError("扭矩状态已变化")
                motor.write(GAIN_EEPROM[address], request[address], 1)
        except Exception as exc:
            raise MotorError(f"ID {motor.motor_id} 保存失败，部分参数可能已保存：{exc}") from exc
        finally:
            try:
                relock_eeprom(motor)
            except Exception as exc:
                raise MotorError(f"ID {motor.motor_id} 写锁未确认恢复，部分参数可能已保存：{exc}") from exc
        for address in sorted(addresses):
            recorder.record("gain_saved", motor_id=motor.motor_id,
                            message=f"{GAIN_NAMES[address]} {previous[address]} -> {request[address]}")
        print(f"ID {motor.motor_id}：所选参数已写入 EEPROM 并回读，写锁已恢复。", flush=True)

    try:
        for address in sorted(addresses):
            set_gain_values(motors, selected, address, [request[address] for request in requests], recorder)
            # A successful permanent save becomes the baseline for subsequent temporary edits.
            for motor in selected:
                motor.original_gains.pop(address, None)
                motor.expected_gains.pop(address, None)
    except Exception as exc:
        raise MotorError(f"EEPROM 已写入，但运行参数更新未完成；请检查并在重新上电后核实：{exc}") from exc
    print("所选 PID 已保存并应用；退出不会恢复这些参数。")


def relock_pending_eeprom(motors):
    success = True
    for motor in motors:
        if not getattr(motor, "eeprom_unlock_pending", False):
            continue
        try:
            relock_eeprom(motor)
            print(f"ID {motor.motor_id}：已重新锁定 EEPROM。")
        except Exception as exc:
            success = False
            print(f"ID {motor.motor_id}：无法确认 EEPROM 已重新锁定：{exc}；请断电检查。", file=sys.stderr)
    return success


def prepare_deadzone_save(motors, selected):
    """Check every discovered secondary ID and the selected motor settings."""
    if not selected:
        raise MotorError("未选择电机")
    check_gain_secondary_ids(motors, selected)
    locks = readback(selected, 55, 1)
    unlocked = [motor.motor_id for motor, lock in zip(selected, locks) if lock != 1]
    if unlocked:
        raise MotorError("以下 ID 的写锁不为 1：" + ", ".join(map(str, unlocked)))
    torque_states = readback(selected, 40, 1)
    if any(torque not in (0, 1, 2) for torque in torque_states):
        raise MotorError("所选电机的扭矩状态异常")
    previous = readback(selected, 26, 2)
    return previous, torque_states


def save_deadzones(selected, previous, torque_states, positive, negative, recorder):
    """Save HLS deadzones to EEPROM, leaving selected motors released."""
    if (not selected or len(previous) != len(selected) or len(torque_states) != len(selected) or
            not all(isinstance(value, int) and 0 <= value <= 16 for value in (positive, negative))):
        raise MotorError("死区保存参数无效")
    if any(torque != 0 for torque in torque_states):
        release_group(selected)
        print("已关闭所选电机的扭矩，保存后保持关闭。", flush=True)
    if any(value != 0 for value in readback(selected, 40, 1)):
        raise MotorError("所选电机的扭矩未全部关闭，未保存死区")
    if any(value != 1 for value in readback(selected, 55, 1)):
        raise MotorError("所选电机的写锁已变化，未保存死区")

    for motor in selected:
        motor.control_started = True  # Cleanup must attempt torque-off after an interrupted save.
    value = positive | (negative << 8)
    for motor, old in zip(selected, previous):
        message = f"{old & 0xff},{old >> 8} -> {positive},{negative}"
        recorder.record("deadzone_attempt", message=message, motor_id=motor.motor_id)
        # A failed unlock acknowledgement does not prove that it was rejected.
        motor.eeprom_unlock_pending = True
        try:
            motor.write(55, 0, 1)
            torque, _ = motor.read(40, 1)
            if torque[0] != 0:
                raise MotorError("扭矩状态已变化")
            motor.write(26, value, 2)
        except Exception as exc:
            raise MotorError(f"ID {motor.motor_id} 死区保存失败，部分电机可能已修改：{exc}") from exc
        finally:
            try:
                relock_eeprom(motor)
            except Exception as exc:
                raise MotorError(f"ID {motor.motor_id} 写锁未确认恢复，部分电机可能已修改：{exc}") from exc
        recorder.record("deadzone_set", message=f"正向 {positive}，反向 {negative}；EEPROM",
                        motor_id=motor.motor_id)
        print(f"ID {motor.motor_id}：死区已写入 EEPROM 并回读，写锁已恢复。", flush=True)


def direction_state(motor, expected_lock=1, allow_motion=False):
    config, feedback = motor.config(), motor.feedback()
    lock, _ = motor.read(55, 1)
    phase = config["phase"]
    if (motor.original_phase is not None or config["mode"] != 0 or
            config["resolution"] != 1 or config["torque"] not in (0, 1, 2)):
        raise MotorError(f"ID {motor.motor_id} 配置或扭矩状态不满足反向条件")
    if not feedback.clean:
        raise MotorError(f"ID {motor.motor_id} 状态 0x{feedback.status:02X}，"
                         f"应答错误 0x{feedback.response_error:02X}")
    if not allow_motion and (feedback.moving or abs(feedback.speed) > 1):
        raise MotorError(f"ID {motor.motor_id} 正在移动（标志 {feedback.moving}，速度 {feedback.speed}）")
    if lock[0] != expected_lock:
        raise MotorError(f"ID {motor.motor_id} 写锁不是 {expected_lock}")
    if phase > 254 or (phase ^ DIRECTION_PHASE_BITS) > 254:
        raise MotorError(f"ID {motor.motor_id} 反向后的相位超出允许范围")
    return config, feedback


def confirm_direction_change(motor, expected):
    # Changing the feedback direction can briefly produce a speed/moving flag.
    # Wait for two stable readings before continuing to the next motor.
    last_position = None
    for _ in range(9):
        config, feedback = direction_state(motor, allow_motion=True)
        if config != expected or config["torque"] != 0:
            raise MotorError("反向后的配置或扭矩状态不符")
        if not feedback.moving and abs(feedback.speed) <= 1:
            if last_position is not None and abs(feedback.position - last_position) <= 5:
                return feedback
            last_position = feedback.position
        else:
            last_position = None
        time.sleep(0.25)
    raise MotorError("反向后的位置反馈未稳定")


def prepare_direction_reverse(motors, selected):
    if not selected:
        raise MotorError("未选择电机")
    check_gain_secondary_ids(motors, selected)
    return [direction_state(motor) for motor in selected]


def reverse_directions(motors, selected, previous, recorder):
    """Reverse current directions in EEPROM without issuing position commands."""
    if not selected or len(selected) != len(previous):
        raise MotorError("反向参数数量不正确")
    fresh = prepare_direction_reverse(motors, selected)
    for motor, (old_config, old_feedback), (config, feedback) in zip(selected, previous, fresh):
        if config != old_config or abs(feedback.position - old_feedback.position) > 5:
            raise MotorError(f"ID {motor.motor_id} 设置或位置已变化，未反向")

    # Record each motor's phase and position offset before changing any motor.
    offsets = readback(selected, 31, 2)
    for motor, (config, feedback), offset in zip(selected, fresh, offsets):
        old = config["phase"]
        recorder.record("direction_before", feedback, motor_id=motor.motor_id,
                        message=f"相位 0x{old:02X} -> 0x{old ^ DIRECTION_PHASE_BITS:02X}；"
                                f"位置偏移原始值(31–32) 0x{offset:04X}；扭矩 {config['torque']}")
    if any(config["torque"] != 0 for config, _ in fresh):
        release_group(selected)
        print("已关闭所选电机的扭矩，反向后保持关闭。", flush=True)

    stopped = [direction_state(motor) for motor in selected]
    for motor, (old_config, _), (config, _) in zip(selected, fresh, stopped):
        if config != {**old_config, "torque": 0}:
            raise MotorError(f"ID {motor.motor_id} 设置或扭矩已变化，未反向")
    time.sleep(0.25)
    stable = [direction_state(motor) for motor in selected]
    for motor, (config, feedback), (current, latest) in zip(selected, stopped, stable):
        if current != config or abs(latest.position - feedback.position) > 5:
            raise MotorError(f"ID {motor.motor_id} 设置或位置不稳定，未反向")

    for motor, (config, feedback), offset in zip(selected, stable, offsets):
        try:
            current, latest = direction_state(motor)
            if current != config or abs(latest.position - feedback.position) > 5:
                raise MotorError("设置或位置已变化")
            old = config["phase"]
            new = old ^ DIRECTION_PHASE_BITS
            recorder.record("direction_attempt", latest, motor_id=motor.motor_id,
                            message=f"相位 0x{old:02X} -> 0x{new:02X}")
            # A lost acknowledgement may still mean the EEPROM was unlocked.
            motor.eeprom_unlock_pending = True
            try:
                motor.write(55, 0, 1)
                unlocked, latest = direction_state(motor, expected_lock=0)
                if unlocked != config or abs(latest.position - feedback.position) > 5:
                    raise MotorError("解锁后设置或位置已变化")
                motor.write(18, new, 1)
            finally:
                relock_eeprom(motor)
            after = confirm_direction_change(motor, {**config, "phase": new})
            motor.last_goal = None
            offset_after = readback([motor], 31, 2)[0]
            recorder.record("direction_saved", after, motor_id=motor.motor_id,
                            message=f"相位 0x{old:02X} -> 0x{new:02X}；"
                                    f"位置偏移原始值(31–32) 0x{offset_after:04X}；写锁 1；扭矩 0")
            print(f"ID {motor.motor_id}：相位 0x{old:02X} -> 0x{new:02X}，已回读并重新加锁；"
                  f"位置 {position_degrees(latest.position):.2f}° -> {position_degrees(after.position):.2f}°；"
                  f"位置偏移原始值 0x{offset:04X} -> 0x{offset_after:04X}。", flush=True)
        except Exception as exc:
            raise MotorError(f"ID {motor.motor_id} 反向失败，部分电机可能已修改；请检查相位和写锁：{exc}") from exc


def enable_full_feedback(motors, recorder):
    changes = []
    for motor in motors:
        try:
            config = motor.config()
            if config["phase"] & FULL_POSITION_FEEDBACK:
                continue
            if config["torque"] != 0:
                raise MotorError("扭矩未关闭")
            lock, _ = motor.read(55, 1)
            if lock[0] != 1:
                raise MotorError("写锁不是 1，无法保证临时修改")
            changes.append((motor, config["phase"]))
        except MotorError as exc:
            print(f"ID {motor.motor_id} 未开启多圈反馈：{exc}。")
            recorder.record("feedback_setup_skipped", message=str(exc), motor_id=motor.motor_id)
    if not changes:
        return
    for motor, phase in changes:
        config = motor.config()
        lock, _ = motor.read(55, 1)
        if config["phase"] != phase or config["torque"] != 0 or lock[0] != 1:
            raise MotorError(f"ID {motor.motor_id} 相位、扭矩或写锁已变化，停止切换反馈")
    for motor, phase in changes:
        if motor.original_phase is None:
            motor.original_phase = phase
    changed_motors = [motor for motor, _ in changes]
    phases = [phase | FULL_POSITION_FEEDBACK for _, phase in changes]
    sync_write(changed_motors, 18, phases, 1)
    verify_values(changed_motors, 18, phases, 1)
    for motor in changed_motors:
        motor.config()
        recorder.record("feedback_enabled", message="临时开启多圈反馈", motor_id=motor.motor_id)
    print("已临时开启多圈反馈 ID：" + ", ".join(str(m.motor_id) for m in changed_motors))


def restore_feedback(motors, recorder):
    success = True
    for motor in motors:
        if motor.original_phase is None:
            continue
        try:
            phase, _ = motor.read(18, 1)
            if phase[0] != motor.original_phase:
                lock, _ = motor.read(55, 1)
                torque, _ = motor.read(40, 1)
                if lock[0] != 1 or torque[0] != 0:
                    raise MotorError("写锁不为 1 或扭矩未关闭")
                if phase[0] != motor.original_phase | FULL_POSITION_FEEDBACK:
                    raise MotorError("相位其他位已变化")
                motor.write(18, motor.original_phase, 1)
            message = "已恢复原相位"
        except Exception as exc:
            success = False
            message = f"无法确认恢复原相位：{exc}；请断电后检查"
        print(f"ID {motor.motor_id}：{message}")
        try:
            recorder.record("feedback_restored", message=message, motor_id=motor.motor_id)
        except OSError:
            pass
    return success


def release_group(motors):
    for motor in motors:
        motor.control_started = True
    values = [0] * len(motors)
    sync_write(motors, 40, values, 1)
    verify_values(motors, 40, values, 1, require_clean=False)
    for motor in motors:
        motor.last_goal = None


def prepare_hold(motors):
    snapshots = []
    for motor in motors:
        try:
            config = motor.config()
            feedback = motor.feedback()
            if config["torque"] != 0:
                raise MotorError("扭矩尚未关闭，请先使用 release")
            motor.validate(feedback.position, feedback, config)
            snapshots.append((feedback, config))
        except Exception as exc:
            raise MotorError(f"ID {motor.motor_id} 不满足保持条件：{exc}") from exc
    return snapshots


def hold_group(motors, snapshots, speed, acceleration):
    for motor in motors:
        motor.control_started = True
    for address, size, value in ((41, 1, acceleration), (46, 2, speed)):
        values = [value] * len(motors)
        sync_write(motors, address, values, size)
        verify_values(motors, address, values, size)

    targets = []
    for motor, (previous_feedback, previous_config) in zip(motors, snapshots):
        try:
            config = motor.config()
            feedback = motor.feedback()
            motor.validate(feedback.position, feedback, config)
            if config != previous_config or config["torque"] != 0:
                raise MotorError("电机配置或扭矩状态已变化")
            if abs(feedback.position - previous_feedback.position) * POSITION_SCALE > POSITION_TOLERANCE_DEG:
                raise MotorError("位置已变化，请让手指静止后重试")
            targets.append(feedback.position)
        except Exception as exc:
            raise MotorError(f"ID {motor.motor_id} 不能保持：{exc}") from exc

    # HLS can enable torque on the synchronized goal write itself.
    encoded_targets = [position_raw(target) for target in targets]
    sync_write(motors, 42, encoded_targets, 2)
    verify_values(motors, 42, encoded_targets, 2)
    states = readback(motors, 40, 1)
    if all(state == 0 for state in states):
        sync_write(motors, 40, [1] * len(motors), 1)
        verify_values(motors, 40, [1] * len(motors), 1)
    elif not all(state == 1 for state in states):
        raise MotorError("电机的扭矩使能状态不一致，无法确认同步保持")
    for motor, target in zip(motors, targets):
        motor.last_goal = target


def prepare_reset(motors):
    snapshots = []
    for motor in motors:
        try:
            config, feedback = motor.config(), motor.feedback()
            motor.validate(CENTER_POSITION, feedback, config, max_step=MAX_RESET_DEG)
            snapshots.append((feedback, config))
        except Exception as exc:
            raise MotorError(f"ID {motor.motor_id} 不满足复位条件：{exc}") from exc
    return snapshots


def reset_cancelled():
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if not ready:
        return False
    line = sys.stdin.readline()
    if not line or line.strip().lower() in ("q", "quit"):
        print("已请求退出，尝试关闭已控制电机的扭矩。")
        return True
    print("复位期间输入 q 可退出。")
    return False


def reset_group(motors, snapshots, recorder, speed, acceleration):
    if reset_cancelled():
        return False
    for motor, (feedback, _) in zip(motors, snapshots):
        motor.control_started = True
        motor.monitored = True
        recorder.record("reset_attempt", feedback, target=CENTER_POSITION, motor_id=motor.motor_id)
    for address, size, value in ((41, 1, acceleration), (46, 2, speed)):
        values = [value] * len(motors)
        sync_write(motors, address, values, size)
        verify_values(motors, address, values, size)
        if reset_cancelled():
            return False

    for motor, (_, previous_config) in zip(motors, snapshots):
        if reset_cancelled():
            return False
        config, feedback = motor.config(), motor.feedback()
        recorder.record("reset_checked", feedback, target=CENTER_POSITION, motor_id=motor.motor_id)
        try:
            motor.validate(CENTER_POSITION, feedback, config, max_step=MAX_RESET_DEG)
        except MotorError as exc:
            raise MotorError(f"ID {motor.motor_id} 不满足复位条件：{exc}") from exc
        if config != previous_config:
            raise MotorError(f"ID {motor.motor_id} 的配置或扭矩状态已变化，停止复位")
    if reset_cancelled():
        return False
    goals = [CENTER_POSITION] * len(motors)
    # Writing the absolute goal can enable HLS torque and start movement.
    # Do not first capture a moving motor's position as an intermediate goal.
    sync_write(motors, 42, goals, 2)
    verify_values(motors, 42, goals, 2)
    states = readback(motors, 40, 1)
    if any(state not in (0, 1) for state in states):
        raise MotorError("复位时电机扭矩状态异常")
    if any(state == 0 and previous_config["torque"] == 1
           for state, (_, previous_config) in zip(states, snapshots)):
        raise MotorError("复位时已有扭矩的电机意外关闭，停止复位")
    needs_enable = [motor for motor, state in zip(motors, states) if state == 0]
    if needs_enable:
        sync_write(needs_enable, 40, [1] * len(needs_enable), 1)
        verify_values(needs_enable, 40, [1] * len(needs_enable), 1)
    for motor in motors:
        motor.last_goal = CENTER_POSITION
        recorder.record("reset_sent", target=CENTER_POSITION, motor_id=motor.motor_id)
    return True


def stop_group(motors):
    active = [motor for motor in motors if motor.control_started]
    results = {motor.motor_id: "未修改扭矩" for motor in motors}
    if not active:
        return results
    try:
        release_group(active)
        for motor in active:
            results[motor.motor_id] = "已同步关闭扭矩并回读确认"
    except Exception as exc:
        print(f"同步关闭扭矩未全部确认：{exc}；将逐个重试。", file=sys.stderr)
        for motor in active:
            results[motor.motor_id] = motor.stop()
    return results


def show_config(motors, recorder):
    for motor in motors:
        if motor.require_range:
            if motor.low_deg is None:
                range_text = "未配置工作范围，只能读取，不能保持或位置控制"
            elif motor.low_deg >= motor.high_deg:
                range_text = "工作范围与命令行范围没有有效交集，不能保持或位置控制"
            else:
                range_text = f"工作范围 {motor.low_deg:g}°–{motor.high_deg:g}°"
            print(f"ID {motor.motor_id}：{range_text}。")
            recorder.record("working_range", message=range_text, motor_id=motor.motor_id)
        try:
            config = motor.config()
            mode = "多圈绝对位置" if config["min_tick"] == config["max_tick"] == 0 else "单圈位置"
            feedback_mode = "多圈" if config["phase"] & FULL_POSITION_FEEDBACK else "单圈"
            details = (f"电机角度限制 {config['min_tick']}–{config['max_tick']} 步（{mode}），"
                       f"位置反馈 {feedback_mode}（相位 0x{config['phase']:02X}），"
                       f"角度分辨率 {config['resolution']}，运行模式 {config['mode']}，"
                       f"扭矩开关 {config['torque']}，目标电流原始值(44) {config['goal_torque_raw']}，"
                       f"转矩限制原始值(48) {config['torque_limit_raw']}")
            print(f"ID {motor.motor_id}：{details}")
            if config["min_tick"] == config["max_tick"] == 0 and not config["phase"] & FULL_POSITION_FEEDBACK:
                print(f"ID {motor.motor_id}：当前位置仅有单圈反馈，可以查看，但位置控制和保持会被拒绝。")
            recorder.record("config", message=details, motor_id=motor.motor_id)
        except Exception as exc:
            print(f"ID {motor.motor_id} 读取配置失败：{exc}；将继续尝试读取反馈。", file=sys.stderr)
            recorder.record("config_error", message=str(exc), motor_id=motor.motor_id)
    print("电机自身限制不等于装配后的手指安全范围。")


def sample_motors(motors, recorder, display):
    for motor in motors:
        try:
            feedback = motor.feedback()
            recorder.record("sample", feedback, motor.last_goal, motor_id=motor.motor_id)
            if display:
                print(f"ID {motor.motor_id}  位置 {position_degrees(feedback.position):.2f}°  "
                      f"速度原始值 {feedback.speed}  电流 {feedback.current * 0.0065:.3f} A  "
                      f"电压 {feedback.voltage:.1f} V  温度 {feedback.temperature}°C  "
                      f"负载 {feedback.load / 10:.1f}%  移动 {feedback.moving}  状态 0x{feedback.status:02X}  "
                      f"应答错误 0x{feedback.response_error:02X}")
            if any(item.control_started for item in motors) and not feedback.clean:
                raise MotorError("电机报告错误")
            if motor.control_started:
                if motor.last_config is None:
                    raise MotorError("尚未读取电机位置配置")
                low, high = position_limits(motor.last_config)
                if not low <= feedback.position <= high:
                    raise MotorError("反馈位置超出电机位置范围")
                if (motor.low_deg is not None and not
                        motor.low_deg <= position_degrees(feedback.position) <= motor.high_deg):
                    raise MotorError("反馈位置超出输入的安全范围")
        except Exception as exc:
            recorder.record("read_error", target=motor.last_goal, message=str(exc), motor_id=motor.motor_id)
            print(f"ID {motor.motor_id} 读取失败：{exc}", file=sys.stderr)
            if any(item.control_started for item in motors):
                raise MotorError("控制期间读取失败，停止测试") from exc


def scan_motors(packet):
    found = []
    print("正在扫描 ID 0–31，请稍候……", flush=True)
    for motor_id in range(32):
        _, result, error = packet.ping(motor_id)
        if result == COMM_SUCCESS:
            found.append(motor_id)
            if error:
                print(f"ID {motor_id} 可以通信，但应答有错误：0x{error:02X}", flush=True)
    return found


def menu_line(motors, recorder, args, display=False):
    """Wait for one line while continuing to record and check motor feedback."""
    next_sample = next_display = 0.0
    while True:
        now = time.monotonic()
        if now >= next_sample:
            sample_motors([motor for motor in motors if motor.monitored], recorder,
                          display=display and now >= next_display)
            if now >= next_display:
                next_display = now + 1.0
            next_sample = time.monotonic() + 1.0 / args.rate
        ready, _, _ = select.select([sys.stdin], [], [], max(0.0, next_sample - time.monotonic()))
        if ready:
            line = sys.stdin.readline()
            return line.strip() if line else None


def select_menu_motors(found, motors, packet, recorder, args):
    print("可通信的 ID：" + ", ".join(map(str, found)))
    while True:
        print("输入要控制的 ID（逗号或空格分隔，all 选择全部，q 退出）：", flush=True)
        line = menu_line(motors, recorder, args)
        if line is None or line.lower() in ("q", "quit"):
            return None
        try:
            ids = parse_ids(" ".join(map(str, found)) if line.lower() == "all" else line)
            missing = [motor_id for motor_id in ids if motor_id not in found]
            if missing:
                raise ValueError("未扫描到 ID：" + ", ".join(map(str, missing)))
            if len({motor.motor_id for motor in motors} | set(ids)) > MAX_SYNC_IDS:
                raise ValueError(f"一次运行最多跟踪 {MAX_SYNC_IDS} 个不同电机，请退出后重新选择")
        except ValueError as exc:
            print(f"选择无效：{exc}")
            continue
        existing = {motor.motor_id: motor for motor in motors}
        selected = []
        for motor_id in ids:
            if motor_id not in existing:
                motor = configured_motor(packet, motor_id, args)
                motors.append(motor)
                existing[motor_id] = motor
            existing[motor_id].monitored = True
            selected.append(existing[motor_id])
        return selected


def run_menu(packet, motors, recorder, args):
    while True:
        found = scan_motors(packet)
        if found:
            break
        while True:
            print("未扫描到电机，请检查供电、接线和波特率。输入 r 重新扫描，或输入 q 退出：", flush=True)
            line = sys.stdin.readline()
            if not line or line.strip().lower() in ("q", "quit"):
                return
            if line.strip().lower() == "r":
                break
            print("请输入 r 或 q。")
    motors.extend(configured_motor(packet, motor_id, args) for motor_id in found)
    print("使用电机当前的反馈设置，不自动修改相位寄存器。")
    if getattr(args, "joint_limits_by_id", None) is not None:
        print(f"已载入逐电机软件工作范围：{args.joint_limits}；未配置范围的 ID 禁止位置控制。")
    selected = select_menu_motors(found, motors, packet, recorder, args)
    if selected is None:
        return
    show_config(selected, recorder)
    print("手指释放后可能移动；保持时也可能动作。请支撑手指并准备随时断电。")
    while True:
        selected_ids = ", ".join(str(motor.motor_id) for motor in selected)
        print(f"\n当前 ID：{selected_ids}")
        print("  1：同步释放，调整手指后按回车保持当前位置")
        print("  2：显示并记录反馈（按回车返回）")
        print("  3：单电机位置测试")
        print("  4：重新选择 ID（其他已控制电机保持当前状态）")
        print("  5：当前选中的电机同步复位到 0°")
        print("  6：永久保存当前选中电机的正、反向死区")
        print("  7：批量临时调整或恢复当前选中电机的 PID")
        print("  8：批量永久保存当前选中电机的 PID")
        print("  9：反转当前选中电机的方向并永久保存")
        print("  q：退出（尝试释放本程序控制过的所有电机）", flush=True)
        choice = menu_line(motors, recorder, args)
        if choice is None or choice.lower() in ("q", "quit"):
            return
        if choice == "1":
            for motor in selected:
                recorder.record("release_attempt", motor_id=motor.motor_id)
            release_group(selected)
            for motor in selected:
                recorder.record("released", motor_id=motor.motor_id)
            print(f"已同步释放并回读确认 ID：{selected_ids}。")
            while True:
                print("调整到期望位置后，直接按回车保持；输入 q 退出：", flush=True)
                line = menu_line(motors, recorder, args)
                if line is None or line.lower() in ("q", "quit"):
                    return
                if line:
                    print("请直接按回车保持，或输入 q 退出。")
                    continue
                try:
                    snapshots = prepare_hold(selected)
                except MotorError as exc:
                    print(f"未发送保持指令：{exc}")
                    continue
                for motor, (feedback, _) in zip(selected, snapshots):
                    recorder.record("hold_attempt", feedback, motor_id=motor.motor_id)
                hold_group(selected, snapshots, args.speed_raw, args.accel_raw)
                for motor in selected:
                    recorder.record("hold_sent", target=motor.last_goal, motor_id=motor.motor_id)
                    print(f"ID {motor.motor_id} 已确认扭矩使能，目标 {position_degrees(motor.last_goal):.2f}°。")
                break
        elif choice == "2":
            print("显示反馈中；按回车返回菜单，输入 q 退出。", flush=True)
            line = menu_line(motors, recorder, args, display=True)
            if line is None or line.lower() in ("q", "quit"):
                return
        elif choice == "3":
            if len(selected) != 1:
                print("位置测试只支持一个 ID，请先使用 4 重新选择。")
                continue
            motor = selected[0]
            print("输入相对角度（例如 +5 或 -5）；直接回车返回：", flush=True)
            line = menu_line(motors, recorder, args)
            if line is None or line.lower() in ("q", "quit"):
                return
            if not line:
                continue
            try:
                feedback, config = motor.feedback(), motor.config()
                target = target_from_offset(line, feedback)
                motor.validate(target, feedback, config)
            except (MotorError, ValueError) as exc:
                print(f"未发送指令：{exc}")
                continue
            recorder.record("move_attempt", feedback, target, motor_id=motor.motor_id)
            target = motor.move(target, feedback, config, args.speed_raw, args.accel_raw)
            recorder.record("move_sent", target=target, motor_id=motor.motor_id)
            print(f"ID {motor.motor_id} 已发送目标 {position_degrees(target):.2f}°并回读确认。")
        elif choice == "4":
            replacement = select_menu_motors(found, motors, packet, recorder, args)
            if replacement is None:
                return
            selected = replacement
            show_config(selected, recorder)
        elif choice == "5":
            print(f"正在检查当前选中的 ID：{selected_ids}，复位目标为 0°。")
            if reset_cancelled():
                return
            try:
                snapshots = prepare_reset(selected)
            except MotorError as exc:
                print(f"未发送复位指令：{exc}")
                continue
            if not reset_group(selected, snapshots, recorder, args.speed_raw, args.accel_raw):
                return
            print("已同步发送复位目标 0°；可按 2 查看反馈，输入 q 尝试关闭扭矩并退出。")
        elif choice == "6":
            previous = readback(selected, 26, 2)
            for motor, value in zip(selected, previous):
                print(f"ID {motor.motor_id}：当前正向死区 {value & 0xff}，反向死区 {value >> 8}。")
            print("死区将永久保存；输入后会关闭所选电机扭矩，保存后保持关闭。")
            print("输入 0–16：一个数同时设置正反，两个数分别设置正反；直接回车返回：", flush=True)
            line = menu_line(motors, recorder, args)
            if line is None or line.lower() in ("q", "quit"):
                return
            if not line:
                continue
            try:
                positive, negative = parse_deadzone(line)
            except ValueError as exc:
                print(f"未修改死区：{exc}")
                continue
            try:
                previous, torque_states = prepare_deadzone_save(motors, selected)
            except MotorError as exc:
                print(f"未保存死区：{exc}")
                continue
            save_deadzones(selected, previous, torque_states, positive, negative, recorder)
            print("所选死区已保存，重新上电后可进入选项 6 查看并核实。")
        elif choice in ("7", "8"):
            runtime_values = [motor.read(50, 3)[0] for motor in selected]
            stored_values = [motor.read(21, 3)[0] for motor in selected]
            for motor, runtime, stored in zip(selected, runtime_values, stored_values):
                originals = ", ".join(
                    f"{GAIN_NAMES[address]}={original}"
                    for address, original in sorted(motor.original_gains.items())
                )
                suffix = f"（待恢复原值 {originals}）" if originals else ""
                print(f"ID {motor.motor_id}：运行 P={runtime[0]} I={runtime[2]} D={runtime[1]}；"
                      f"保存区 P={stored[0]} I={stored[2]} D={stored[1]}{suffix}")
            print("I 的运行寄存器也可能用于恒速模式；厂家对位置模式的说明存在冲突。")
            if choice == "7":
                print("临时修改或恢复会立即影响电机，扭矩开启时可能动作；退出时尝试恢复。")
                print("输入 P I D 三个数，例如 30 0 35；或输入 P 30、I 0、D 35 改一项；"
                      "输入 r 恢复所选 ID，空回车返回：", flush=True)
            else:
                print("永久保存会先释放所选电机的扭矩，保存后保持释放；请支撑手指。")
                print("s 会将运行 I（52）的值写入保存区 I（23），两者在厂家资料中的说明有冲突。")
                print("输入 P I D 三个数，例如 30 0 35；或输入 P 30、I 0、D 35 改一项；"
                      "输入 s 保存各电机当前运行值，空回车返回：", flush=True)
            line = menu_line(motors, recorder, args)
            if line is None or line.lower() in ("q", "quit"):
                return
            if not line:
                continue
            if choice == "7" and line.lower() == "r":
                if not any(motor.original_gains for motor in selected):
                    print("本程序未临时修改所选电机的 PID。")
                elif not restore_gains(motors, selected, recorder):
                    raise MotorError("部分 PID 未确认恢复，停止测试")
                continue
            try:
                if choice == "8" and line.lower() == "s":
                    runtime_values = [motor.read(50, 3)[0] for motor in selected]
                    requests = [{50: value[0], 51: value[1], 52: value[2]} for value in runtime_values]
                else:
                    values = parse_gains(line)
                    requests = [values.copy() for _ in selected]
            except ValueError as exc:
                print(f"未修改 PID：{exc}")
                continue
            if choice == "7":
                for address, value in values.items():
                    set_gain(motors, selected, address, value, recorder)
            else:
                save_gains(motors, selected, requests, recorder)
        elif choice == "9":
            try:
                previous = prepare_direction_reverse(motors, selected)
            except MotorError as exc:
                print(f"未反向：{exc}")
                continue
            for motor, (config, feedback) in zip(selected, previous):
                phase = config["phase"]
                print(f"ID {motor.motor_id}：相位 0x{phase:02X} -> 0x{phase ^ DIRECTION_PHASE_BITS:02X}；"
                      f"当前位置 {position_degrees(feedback.position):.2f}°；扭矩 {config['torque']}。")
            print("将永久反转所选电机当前方向；如扭矩已开启会先关闭，完成后保持关闭。")
            print("反向会改变位置反馈方向，可能使位置读数和 RViz 姿态发生明显变化；本功能不会校准零位。")
            print("使用原有位置目标或轨迹前，请核对方向、零位和行程，必要时重新校准。")
            print("输入 reverse 执行，直接回车取消：", flush=True)
            line = menu_line(motors, recorder, args)
            if line is None or line.lower() in ("q", "quit"):
                return
            if line.lower() != "reverse":
                print("已取消反向。")
                continue
            reverse_directions(motors, selected, previous, recorder)
            print("所选电机已反向；再次执行会再次翻转当前方向。请重新核对零位和行程。")
        else:
            print("请输入菜单中的序号或 q。")


def prepare_serial_cleanup(port, uncertain=False):
    if not port.is_using and not uncertain:
        return True
    try:
        # The SDK can leave this flag set if an interrupt cuts off a transaction.
        # No other thread uses this port; let a late response arrive and discard it.
        time.sleep((LATENCY_TIMER + 10) / 1000)
        port.ser.reset_input_buffer()
        return True
    except Exception as exc:
        print(f"无法清理中断的串口响应：{exc}", file=sys.stderr)
        return False
    finally:
        port.is_using = False


def main(argv=None):
    args = parse_args(argv)
    log_path = args.log or Path("logs") / (
        f"hls_test_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_motors.csv"
    )
    port = PortHandler(args.device)
    motors = []
    exit_code = 0
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("x", encoding="utf-8", newline="") as log_file:
            recorder = Recorder(log_file)
            print(f"CSV 记录：{log_path}")
            if not port.setBaudRate(args.baud):
                raise MotorError(f"不支持波特率 {args.baud}")
            packet = sms_sts(port)
            uncertain = False
            try:
                run_menu(packet, motors, recorder, args)
            except KeyboardInterrupt:
                uncertain = True
                print("\n已中断。")
            except Exception as exc:
                uncertain = True
                exit_code = 1
                print(f"测试停止：{exc}", file=sys.stderr)
                for motor in motors:
                    try:
                        recorder.record("error", target=motor.last_goal, message=str(exc), motor_id=motor.motor_id)
                    except OSError:
                        pass
            finally:
                serial_clean = prepare_serial_cleanup(port, uncertain)
                results = stop_group(motors)
                for motor in motors:
                    if not motor.monitored and not motor.control_started:
                        continue
                    result = results[motor.motor_id]
                    print(f"ID {motor.motor_id}：{result}")
                    try:
                        recorder.record("shutdown", target=motor.last_goal, message=result, motor_id=motor.motor_id)
                    except OSError:
                        pass
                    if motor.control_started and not result.startswith("已"):
                        exit_code = 1
                if serial_clean:
                    if not relock_pending_eeprom(motors):
                        exit_code = 1
                    if not restore_gains(motors, motors, recorder):
                        exit_code = 1
                    if not restore_feedback(motors, recorder):
                        exit_code = 1
                else:
                    print("串口响应未清理，扭矩回读不可靠，无法安全恢复 P/D 或相位；"
                          "如正在保存 PID、死区或方向，写锁状态也未确认；请断电后检查。", file=sys.stderr)
                    exit_code = 1
    except (OSError, MotorError) as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        exit_code = 1
    finally:
        if port.is_open:
            port.closePort()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
