#!/usr/bin/env python3
"""Set verified per-motor single-turn limits with torque off; never command motion."""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import serial
from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts

from FT_motor_test import Motor, MotorError, load_joint_limits, position_degrees, scan_motors, word


MOTOR_IDS = tuple(range(16))
CONVERT_IDS = (0, 3, 4, 7, 8, 11, 12, 13)
DEFAULT_LIMITS = Path(__file__).with_name("FT_motor_test_joint_limits.json")


def ticks_for_limits(low, high):
    """Round inwards so EEPROM goals cannot exceed the software interval."""
    if not -180 <= low < high <= 180:
        raise MotorError("工作范围超出单圈角度 −180°～180°")
    min_tick = math.ceil(2048 + low * 4096 / 360)
    # +180 degrees is tick 4096, while a single-turn encoder ends at 4095.
    max_tick = min(4095, math.floor(2048 + high * 4096 / 360))
    if not 0 <= min_tick < max_tick <= 4095:
        raise MotorError("工作范围无法表示为单圈位置范围")
    return min_tick, max_tick


def read_state(motor):
    config = motor.config()
    feedback = motor.feedback()
    secondary, _ = motor.read(7, 1)
    lock, _ = motor.read(55, 1)
    if (config["torque"] != 0 or config["mode"] != 0 or
            config["resolution"] != 1 or not feedback.clean or feedback.moving or
            abs(feedback.speed) > 1):
        raise MotorError(f"ID {motor.motor_id} 状态、扭矩或运动状态不满足要求")
    angle = position_degrees(feedback.position)
    if motor.low_deg is None or not motor.low_deg <= angle <= motor.high_deg:
        raise MotorError(f"ID {motor.motor_id} 当前位置 {angle:.2f}° 超出工作范围")
    return {"config": config, "position": feedback.position,
            "secondary": secondary[0], "lock": lock[0]}


def preflight(packet, limits, found):
    if set(found) != set(MOTOR_IDS) or len(found) != len(MOTOR_IDS):
        raise MotorError("扫描结果不是预期的 ID 0–15，未写入")
    if set(limits) != set(MOTOR_IDS):
        raise MotorError("工作范围文件必须完整包含 ID 0–15，未写入")
    motors = {i: Motor(packet, i, *limits[i], require_range=True) for i in MOTOR_IDS}
    states = {i: read_state(motors[i]) for i in MOTOR_IDS}
    for i, state in states.items():
        if state["lock"] != 1:
            raise MotorError(f"ID {i} EEPROM 写锁未锁定，未写入")
        if state["secondary"] in CONVERT_IDS and state["secondary"] != i:
            raise MotorError(f"ID {i} 的副 ID 与待修改电机冲突，未写入")
    for i in CONVERT_IDS:
        config = states[i]["config"]
        desired = ticks_for_limits(*limits[i])
        actual = (config["min_tick"], config["max_tick"])
        if config["phase"] != 0xE2:
            raise MotorError(f"ID {i} 的相位不符合已备份设置，未写入")
        if actual not in ((0, 0), desired):
            raise MotorError(f"ID {i} 的电机限位与预期不符，未写入")
    return motors, states


def verify_stability(motors, states):
    """Require all joints to remain static before making any EEPROM change."""
    for _ in range(2):
        time.sleep(0.25)
        latest = {i: read_state(motors[i]) for i in MOTOR_IDS}
        for i in MOTOR_IDS:
            if (latest[i]["config"] != states[i]["config"] or
                    latest[i]["lock"] != states[i]["lock"] or
                    latest[i]["secondary"] != states[i]["secondary"] or
                    abs(latest[i]["position"] - states[i]["position"]) > 5):
                raise MotorError(f"ID {i} 状态或位置变化，未写入")
    return latest


class Journal:
    def __init__(self, path):
        self.file = path.open("x", encoding="utf-8")

    def record(self, event, **fields):
        self.file.write(json.dumps({"time": datetime.now().astimezone().isoformat(),
                                    "event": event, **fields}, ensure_ascii=False) + "\n")
        self.file.flush()
        os.fsync(self.file.fileno())

    def close(self):
        self.file.close()


def convert_one(motor, original, desired, journal):
    motor_id = motor.motor_id
    min_tick, max_tick = desired
    fresh = read_state(motor)
    if (fresh["config"] != original["config"] or fresh["lock"] != 1 or
            fresh["secondary"] != original["secondary"] or
            abs(fresh["position"] - original["position"]) > 5):
        raise MotorError(f"ID {motor_id} 状态或位置已变化，停止设置")
    journal.record("before_unlock", id=motor_id, original=fresh, desired=desired)
    try:
        # Track this attempt even if the response is lost: it may have unlocked.
        motor.write(55, 0, 1)
        unlocked = read_state(motor)
        if (unlocked["config"] != original["config"] or unlocked["lock"] != 0 or
                abs(unlocked["position"] - original["position"]) > 5):
            raise MotorError(f"ID {motor_id} 解锁后状态变化，未写入角度限制")
        payload = [min_tick & 255, min_tick >> 8, max_tick & 255, max_tick >> 8]
        journal.record("write_attempt", id=motor_id, address=9, data=payload)
        result, error = motor.packet.writeTxRx(motor_id, 9, 4, payload)
        if result != COMM_SUCCESS or error:
            raise MotorError(f"ID {motor_id} 角度限制写入未确认：comm={result}, error={error}")
        data, _ = motor.read(9, 4)
        if (word(data, 0), word(data, 2)) != desired:
            raise MotorError(f"ID {motor_id} 角度限制回读不一致")
        journal.record("limit_readback", id=motor_id, values=desired)
    finally:
        try:
            motor.write(55, 1, 1)
            journal.record("relocked", id=motor_id)
        except BaseException as exc:
            journal.record("relock_failed", id=motor_id, error=str(exc))
            raise MotorError(f"ID {motor_id} 无法确认重新加锁；停止并检查") from exc
    verified = read_state(motor)
    expected_config = {**original["config"], "min_tick": min_tick, "max_tick": max_tick}
    if (verified["config"] != expected_config or verified["lock"] != 1 or
            verified["secondary"] != original["secondary"] or
            abs(verified["position"] - original["position"]) > 5):
        raise MotorError(f"ID {motor_id} 写入后的状态与预期不符，停止并检查")
    journal.record("complete", id=motor_id, verified=verified)
    return verified


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="/dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=1000000)
    parser.add_argument("--limits", type=Path, default=DEFAULT_LIMITS)
    parser.add_argument("--apply", action="store_true", help="写入角度限制；默认只读检查")
    args = parser.parse_args(argv)
    limits = load_joint_limits(args.limits)
    if subprocess.run(["fuser", args.device], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode == 0:
        raise MotorError("串口正被其他程序使用，未写入")
    port = PortHandler(args.device)
    journal = None
    try:
        port.ser = serial.Serial(args.device, baudrate=args.baud, timeout=0, exclusive=True)
        port.is_open = True
        port.baudrate = args.baud
        port.tx_time_per_byte = 10000.0 / args.baud
        packet = sms_sts(port)
        found = scan_motors(packet)
        motors, states = preflight(packet, limits, found)
        states = verify_stability(motors, states)
        for i in CONVERT_IDS:
            print(f"ID {i}：当前 {position_degrees(states[i]['position']):.2f}°，"
                  f"单圈限制 {ticks_for_limits(*limits[i])}，相位保留 0xE2。", flush=True)
        if not args.apply:
            print("只读检查完成，未写入。")
            return 0
        log_dir = Path(__file__).resolve().parent.parent / "logs"
        log_dir.mkdir(exist_ok=True)
        path = log_dir / ("single_turn_limits_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jsonl")
        journal = Journal(path)
        journal.record("preflight", device=args.device, limits=limits, states=states)
        print(f"设置日志：{path}", flush=True)
        for i in CONVERT_IDS:
            desired = ticks_for_limits(*limits[i])
            if (states[i]["config"]["min_tick"], states[i]["config"]["max_tick"]) == desired:
                journal.record("already_configured", id=i)
                print(f"ID {i}：已是目标限制，跳过。", flush=True)
                continue
            convert_one(motors[i], states[i], desired, journal)
            print(f"ID {i}：单圈限制已写入并回读，扭矩关闭、相位不变、写锁已恢复。", flush=True)
            time.sleep(0.05)
        journal.record("all_complete")
        return 0
    except BaseException as exc:
        if journal is not None:
            try:
                journal.record("stopped", error=repr(exc))
            except OSError:
                pass
        print(f"设置停止：{exc}。部分电机参数可能已改变，请先检查日志和回读。", file=sys.stderr)
        return 1
    finally:
        if journal is not None:
            journal.close()
        if port.ser is not None:
            port.ser.close()


if __name__ == "__main__":
    sys.exit(main())
