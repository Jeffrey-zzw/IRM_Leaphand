#!/usr/bin/env python3
"""Display thumb feedback in RViz without writing to the motors."""

import math

import rosgraph
import rospy
import tf2_ros
from sensor_msgs.msg import JointState

from leap_hardware.srv import leap_position


MOTOR_IDS = (12, 13, 14, 15)
# Match hardware_controller.LEAPhand_to_LEAPsim exactly, so this display
# reproduces the joint positions used by the manipulation policy.
MODEL_ZERO = 3.14


def model_angles(motor_positions):
    if len(motor_positions) != len(MOTOR_IDS):
        raise ValueError("预期按 12、13、14、15 顺序收到四个电机位置")
    if not all(math.isfinite(position) for position in motor_positions):
        raise ValueError("拇指位置包含非有限数值")
    return [position - MODEL_ZERO for position in motor_positions]


def existing_joint_publishers():
    master = rosgraph.Master(rospy.get_name())
    publishers, _, _ = master.getSystemState()
    return next((nodes for topic, nodes in publishers if topic == "/joint_states"), [])


def main():
    rospy.init_node("readonly_thumb_joint_state")
    existing = existing_joint_publishers()
    if existing:
        raise RuntimeError("/joint_states 已有发布者 {}；请先退出动作程序，避免两套姿态冲突".format(existing))

    service = "/readonly_thumb/leap_position"
    rospy.loginfo("只读拇指检查：等待 12–15 号电机的位置服务")
    rospy.wait_for_service(service)
    read_position = rospy.ServiceProxy(service, leap_position)
    publisher = rospy.Publisher("/joint_states", JointState, queue_size=1)
    tf_buffer = tf2_ros.Buffer()
    tf_listener = tf2_ros.TransformListener(tf_buffer)
    next_height_report = rospy.Time(0)
    rate = rospy.Rate(rospy.get_param("~frequency", 10.0))
    rospy.loginfo("只读拇指检查已启动：不会发送位置、扭矩或设置指令；按 Ctrl+C 退出")

    while not rospy.is_shutdown():
        positions = read_position().position
        angles = model_angles(positions)
        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        msg.name = ["joint_{}".format(motor_id) for motor_id in MOTOR_IDS]
        msg.position = angles
        publisher.publish(msg)
        rospy.loginfo_throttle(
            2.0, "拇指模型角度: 12=%+.1f° 13=%+.1f° 14=%+.1f° 15=%+.1f°",
            *(math.degrees(angle) for angle in angles)
        )
        now = rospy.Time.now()
        if now >= next_height_report:
            next_height_report = now + rospy.Duration(2.0)
            try:
                tip = tf_buffer.lookup_transform("world", "thumb_tip_center", rospy.Time(0))
                age = (now - tip.header.stamp).to_sec()
                if age > 1.0:
                    rospy.logwarn("拇指模型坐标已过期 %.1f 秒，请检查 /joint_states 与 RViz 的模型节点", age)
                else:
                    rospy.loginfo("拇指模型世界坐标 Z=%.1fmm（策略下限 60mm；不是实物离平台的高度）",
                                  tip.transform.translation.z * 1000)
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
                rospy.logwarn("暂时无法读取拇指模型坐标；请确认机器人模型节点正在运行")
        rate.sleep()


if __name__ == "__main__":
    main()
