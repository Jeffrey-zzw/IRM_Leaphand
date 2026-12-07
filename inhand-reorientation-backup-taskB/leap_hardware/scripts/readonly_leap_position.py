#!/usr/bin/env python3
"""Expose HLS joint positions to ROS using read instructions only.

This calibration helper deliberately does not instantiate FTClient: its cleanup
handler can write to the torque register. Only read instructions are sent here.
"""

import math
import threading

import rospy

from leap_hardware.scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts
from leap_hardware.srv import leap_position, leap_positionResponse


class ReadOnlyError(Exception):
    pass


class PositionReader:
    def __init__(self, packet, motor_ids):
        self.packet = packet
        self.motor_ids = list(motor_ids)
        self.previous = None
        self.fault = None
        self.lock = threading.Lock()

    def _read(self, motor_id, address, size):
        data, result, error = self.packet.readTxRx(motor_id, address, size)
        if result != COMM_SUCCESS or error or len(data) != size:
            status_names = [(1, "voltage"), (2, "magnetic encoder"),
                            (4, "temperature"), (8, "current")]
            status = ", ".join(name for bit, name in status_names if error & bit)
            raise ReadOnlyError(
                "ID {} read {} failed (comm={}, response={}, bytes={}; status={})".format(
                    motor_id, address, result, error, len(data), status or "none/unknown"
                )
            )
        return data

    def read(self):
        with self.lock:
            if self.fault:
                raise ReadOnlyError(self.fault)
            positions = []
            for motor_id in self.motor_ids:
                # HLS addresses 30..40 contain resolution, mode and torque state.
                config = self._read(motor_id, 30, 11)
                if config[0] != 1 or config[3] != 0 or config[10] != 0:
                    raise ReadOnlyError(
                        "ID {} must have resolution 1, position mode and torque off "
                        "(got {}, {}, {})".format(
                            motor_id, config[0], config[3], config[10]
                        )
                    )
                # HLS 56..70 is read-only feedback; address 65 is status.
                feedback = self._read(motor_id, 56, 15)
                if feedback[9] != 0:
                    raise ReadOnlyError(
                        "ID {} status is 0x{:02x}".format(motor_id, feedback[9])
                    )
                raw = feedback[0] | (feedback[1] << 8)
                ticks = -(raw & 0x7fff) if raw & 0x8000 else raw
                positions.append(ticks)

            if self.previous is not None:
                for motor_id, before, after in zip(self.motor_ids, self.previous, positions):
                    if abs(after - before) > 2048:
                        self.fault = (
                            "ID {} position jumped from {} to {}; possible encoder wrap. "
                            "Stop calibration and verify the joint position.".format(
                                motor_id, before, after
                            )
                        )
                        raise ReadOnlyError(self.fault)
            self.previous = positions
            return [ticks * (2.0 * math.pi / 4096.0) for ticks in positions]


def main():
    rospy.init_node("readonly_leap_position")
    port_name = rospy.get_param("~port", "/dev/ttyACM0")
    baudrate = int(rospy.get_param("~baudrate", 1000000))
    motor_ids = rospy.get_param("~motor_ids", list(range(16)))
    if not motor_ids or any(not isinstance(i, int) or not 0 <= i < 16 for i in motor_ids):
        raise ReadOnlyError("~motor_ids must contain motor IDs from 0 to 15")
    if len(set(motor_ids)) != len(motor_ids):
        raise ReadOnlyError("~motor_ids contains duplicate IDs")
    port = PortHandler(port_name)
    port.baudrate = baudrate
    try:
        if not port.openPort():
            raise ReadOnlyError("Could not open {} at {} baud".format(port_name, baudrate))
        # Cooperating clients must not share this serial connection.
        port.ser.exclusive = True
        reader = PositionReader(sms_sts(port), motor_ids)
        reader.read()  # Fail before advertising the service if any motor is unsafe to read.

        def get_position(_request):
            try:
                return leap_positionResponse(position=reader.read())
            except ReadOnlyError as exc:
                rospy.logerr("Read-only calibration stopped: %s", exc)
                raise rospy.ServiceException(str(exc))

        rospy.Service("/readonly_calibration/leap_position", leap_position, get_position)
        rospy.loginfo("Read-only joint position service ready on %s", port_name)
        rospy.spin()
    finally:
        if port.is_open:
            port.closePort()


if __name__ == "__main__":
    main()
