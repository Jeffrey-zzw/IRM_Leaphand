#!/usr/bin/env python3
"""Read motor feedback and publish the verified direction-migration preview."""

import json
import math
from pathlib import Path
import sys
import time

import rospy
import serial
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32MultiArray

from leap_hardware.scservo_sdk import PortHandler, sms_sts

# Catkin's devel wrapper does not export the source script's classes.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from readonly_leap_position import PositionReader


MOTOR_IDS = tuple(range(16))
TICKS_PER_RADIAN = 4096.0 / (2.0 * math.pi)


def load_preview(path):
    with open(path, encoding="utf-8") as stream:
        preview = json.load(stream)
    if not isinstance(preview, dict):
        raise ValueError("方向预览记录格式无效")
    origins = preview.get("preview_origin_radians")
    final = preview.get("final")
    if (preview.get("status") != "verified" or not isinstance(origins, list) or
            len(origins) != len(MOTOR_IDS) or
            not all(isinstance(value, (int, float)) and math.isfinite(value) for value in origins) or
            not isinstance(final, dict)):
        raise ValueError("方向预览记录不完整或未验证")

    references = []
    for motor_id in MOTOR_IDS:
        item = final.get(str(motor_id))
        if not isinstance(item, dict) or item.get("id") != motor_id:
            raise ValueError("方向预览记录缺少 ID {}".format(motor_id))
        phase = item.get("phase_18")
        config = item.get("config_5_39")
        if (not isinstance(phase, int) or not 0 <= phase <= 255 or
                not isinstance(config, list) or len(config) < 28 or
                any(not isinstance(value, int) or not 0 <= value <= 255 for value in config[26:28])):
            raise ValueError("ID {} 的方向或零位记录无效".format(motor_id))
        references.append((phase, config[26:28]))
    return origins, references


def verify_registers(reader, references):
    if len(references) != len(MOTOR_IDS):
        raise ValueError("方向预览记录必须包含 16 个电机")
    for motor_id, (expected_phase, expected_offset) in zip(MOTOR_IDS, references):
        phase = reader._read(motor_id, 18, 1)[0]
        offset = reader._read(motor_id, 31, 2)
        if phase != expected_phase or offset != expected_offset:
            raise RuntimeError("ID {} 的方向或零位寄存器与预览记录不一致".format(motor_id))


def model_angles(positions, origins):
    if (len(positions) != len(MOTOR_IDS) or len(origins) != len(MOTOR_IDS) or
            not all(math.isfinite(value) for value in positions) or
            not all(math.isfinite(value) for value in origins)):
        raise ValueError("预期收到按 ID 排序的 16 个有效电机位置和预览原点")
    return [position - origin for position, origin in zip(positions, origins)]


def open_readonly_port(port_name, baudrate):
    # Open with an exclusive lock before configuring or flushing the serial port.
    port = PortHandler(port_name)
    if port.getCFlagBaud(baudrate) <= 0:
        raise ValueError("不支持的波特率：{}".format(baudrate))
    port.baudrate = baudrate
    try:
        port.ser = serial.Serial(port=port_name, baudrate=baudrate,
                                 bytesize=serial.EIGHTBITS, timeout=0, exclusive=True)
        port.is_open = True
        port.ser.reset_input_buffer()
        port.tx_time_per_byte = 1000.0 / baudrate * 10.0
        return port
    except Exception:
        if port.is_open:
            port.closePort()
        raise


def main():
    rospy.init_node("readonly_hand_preview")
    port_name = rospy.get_param("~port", "/dev/ttyACM0")
    baudrate = int(rospy.get_param("~baudrate", 1000000))
    frequency = float(rospy.get_param("~frequency", 5.0))
    if not port_name.startswith("/dev/") or not math.isfinite(frequency) or not 0 < frequency <= 10:
        raise ValueError("串口必须位于 /dev，读取频率必须大于 0 且不超过 10 Hz")
    origins, references = load_preview(rospy.get_param("~preview_file"))

    port = None
    try:
        port = open_readonly_port(port_name, baudrate)
        reader = PositionReader(sms_sts(port), MOTOR_IDS)
        reader.read()  # Require all motors to be in position mode with torque off.
        verify_registers(reader, references)
        positions = reader.read()

        publisher = rospy.Publisher("/readonly_hand/joint_states", JointState, queue_size=1)
        ticks_publisher = rospy.Publisher("/readonly_hand/raw_ticks", Int32MultiArray, queue_size=1)
        rate = rospy.Rate(frequency)
        next_report = 0.0
        rospy.logwarn("当前为方向迁移期间的只读预览，仅用于显示，不用于手部控制")
        rospy.loginfo("已连接 %s；只发送读取指令", port_name)
        while not rospy.is_shutdown():
            angles = model_angles(positions, origins)
            ticks = [int(round(position * TICKS_PER_RADIAN)) for position in positions]
            msg = JointState()
            msg.header.stamp = rospy.Time.now()
            msg.name = ["joint_{}".format(motor_id) for motor_id in MOTOR_IDS]
            msg.position = angles
            publisher.publish(msg)
            ticks_publisher.publish(Int32MultiArray(data=ticks))
            if time.monotonic() >= next_report:
                print("\n电机ID   原始位置(tick)   电机角度(deg)   模型关节角(deg)", flush=True)
                for motor_id, tick, position, angle in zip(MOTOR_IDS, ticks, positions, angles):
                    print("{:>5} {:>15} {:>15.2f} {:>17.2f}".format(
                        motor_id, tick, math.degrees(position), math.degrees(angle)), flush=True)
                next_report = time.monotonic() + 2.0
            rate.sleep()
            if not rospy.is_shutdown():
                positions = reader.read()
    except Exception as exc:
        rospy.logerr("只读手部预览停止：%s", exc)
        raise
    finally:
        if port is not None and port.is_open:
            port.closePort()


if __name__ == "__main__":
    main()
