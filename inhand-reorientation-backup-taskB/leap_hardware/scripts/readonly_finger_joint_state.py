#!/usr/bin/env python3
"""Publish only the fourth finger's joints, with no motor writes."""

import rospy
from sensor_msgs.msg import JointState

from leap_hardware.srv import leap_position


MOTOR_IDS = (8, 9, 10, 11)
LEAP_ZERO = 3.14159  # Same convention as leap_hand_utils.LEAPhand_to_LEAPsim.


def joint_angles(motor_positions):
    if len(motor_positions) != len(MOTOR_IDS):
        raise ValueError("Expected exactly four positions, in motor ID order 8, 9, 10, 11")
    return [position - LEAP_ZERO for position in motor_positions]


def main():
    rospy.init_node("readonly_finger_joint_state")
    rospy.wait_for_service("/readonly_calibration/leap_position")
    read_position = rospy.ServiceProxy("/readonly_calibration/leap_position", leap_position)
    publisher = rospy.Publisher("/readonly_calibration/joint_states", JointState, queue_size=1)
    rate = rospy.Rate(rospy.get_param("~frequency", 10.0))
    while not rospy.is_shutdown():
        # Any sensor/status error intentionally stops publication rather than
        # allowing a calibration sample to use stale or invalid positions.
        positions = read_position().position
        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        msg.name = ["joint_{}".format(motor_id) for motor_id in MOTOR_IDS]
        msg.position = joint_angles(positions)
        publisher.publish(msg)
        rate.sleep()


if __name__ == "__main__":
    main()
