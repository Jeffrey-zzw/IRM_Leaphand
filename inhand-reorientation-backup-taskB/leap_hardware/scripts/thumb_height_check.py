#!/usr/bin/python3
"""Display the manipulation policy's computed thumb center without commanding motors."""

import ast
import math
import os
import time

import numpy as np
import rospy
import rospkg
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from visualization_msgs.msg import Marker, MarkerArray

from leap_hardware.leaphand_pinocchio import LeapHandPinocchio
from leap_hardware.srv import leap_position


MOTOR_IDS = (12, 13, 14, 15)
MODEL_ZERO = 3.14  # LeapHand.LEAPhand_to_LEAPsim uses this exact value.
FRAME = "thumb_height_check/world"


def read_policy_height_limit(path):
    """Read the literal threshold from the policy without importing or running it."""
    with open(path, encoding="utf-8") as stream:
        tree = ast.parse(stream.read(), filename=path)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "check_hand_control_failed":
            for statement in node.body:
                if isinstance(statement, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == "min_fingertip_height_m" for t in statement.targets):
                    value = ast.literal_eval(statement.value)
                    if (isinstance(value, bool) or not isinstance(value, (float, int)) or
                            not math.isfinite(value)):
                        raise ValueError("指尖高度下限不是有效数字")
                    return float(value)
    raise ValueError("未在 check_hand_control_failed 中找到固定的高度阈值；请用 height_limit_mm 手动指定")


def model_angles(positions, source):
    values = list(positions)
    if source == "readonly":
        ids = list(MOTOR_IDS)
    elif source == "driver":
        ids = list(range(16))
    else:
        raise ValueError("source 只能是 readonly 或 driver")
    if len(values) != len(ids) or not all(math.isfinite(value) for value in values):
        raise ValueError("电机位置数据无效，预期收到 {} 个有限数值".format(len(ids)))
    return dict(zip(ids, [float(value) - MODEL_ZERO for value in values]))


class ThumbModel:
    def __init__(self, urdf_path):
        self.kin = LeapHandPinocchio(urdf_path)
        self.frame_id = self.kin.model.getFrameId("thumb_tip_center")
        if self.frame_id >= len(self.kin.model.frames):
            raise ValueError("手部模型中没有 thumb_tip_center")

    def position(self, angles):
        # Other fingers have separate kinematic chains, so their angles do not
        # affect the thumb. updateFK uses the same Pinocchio model and q ordering
        # as LeapHand.poll_fingertip_state; unlike getFrameGlobalPose we need no
        # SciPy quaternion conversion for this position-only diagnostic.
        self.kin.updateFK("thumb", np.array([angles[i] for i in MOTOR_IDS]))
        result = np.array(self.kin.data.oMf[self.frame_id].translation, dtype=float).copy()
        if not np.isfinite(result).all():
            raise ValueError("模型指尖位置无效")
        return result


def marker(stamp, marker_id, marker_type):
    msg = Marker()
    msg.header.frame_id = FRAME
    msg.header.stamp = stamp
    msg.ns = "thumb_height"
    msg.id = marker_id
    msg.type = marker_type
    msg.action = Marker.ADD
    msg.pose.orientation.w = 1.0
    # Stale feedback or an exited process must not leave a live-looking display.
    msg.lifetime = rospy.Duration(1.0)
    return msg


def build_markers(position, limit_m, stamp):
    below = position[2] < limit_m
    color = (1.0, 0.15, 0.05) if below else (0.1, 1.0, 0.2)

    tip = marker(stamp, 0, Marker.SPHERE)
    tip.pose.position.x, tip.pose.position.y, tip.pose.position.z = position
    tip.scale.x = tip.scale.y = tip.scale.z = 0.01
    tip.color.r, tip.color.g, tip.color.b = color
    tip.color.a = 1.0

    text = marker(stamp, 1, Marker.TEXT_VIEW_FACING)
    text.pose.position.x, text.pose.position.y = position[0], position[1]
    text.pose.position.z = position[2] + 0.035
    text.scale.z = 0.012
    text.color.r, text.color.g, text.color.b = color
    text.color.a = 1.0
    text.text = "Thumb Z: {:.1f} mm\nLimit: {:.1f} mm ({})".format(
        position[2] * 1000, limit_m * 1000, "BELOW" if below else "OK")

    plane = marker(stamp, 2, Marker.CUBE)
    plane.pose.position.x, plane.pose.position.y, plane.pose.position.z = -0.05, 0.03, limit_m
    plane.scale.x, plane.scale.y, plane.scale.z = 0.20, 0.20, 0.001
    plane.color.r, plane.color.g, plane.color.b, plane.color.a = 1.0, 0.35, 0.05, 0.18
    return MarkerArray(markers=[tip, text, plane])


def main():
    rospy.init_node("thumb_height_check")
    source = rospy.get_param("~source", "readonly")
    if source not in ("readonly", "driver"):
        raise ValueError("source 只能是 readonly 或 driver")
    rate_hz = float(rospy.get_param("~rate", 10.0))
    if not math.isfinite(rate_hz) or not 0 < rate_hz <= 30:
        raise ValueError("rate 必须在 0–30 Hz 之间")
    limit_arg = str(rospy.get_param("~height_limit_mm", "auto"))
    if limit_arg == "auto":
        policy_path = os.path.join(rospkg.RosPack().get_path("leap_sim"), "leapsim/hardware/agent_hw.py")
        limit_m = read_policy_height_limit(policy_path)
        rospy.loginfo("模型高度阈值从当前 agent_hw.py 读取：%.1f mm；若文件刚修改，执行器需重启才能同步。",
                      limit_m * 1000)
    else:
        limit_m = float(limit_arg) / 1000.0
        if not math.isfinite(limit_m):
            raise ValueError("height_limit_mm 必须是有限数值")
        rospy.loginfo("模型高度阈值由命令指定：%.1f mm；请确认与执行器一致。", limit_m * 1000)

    model_path = os.path.join(rospkg.RosPack().get_path("my_robot_description"), "urdf/leaphand.urdf")
    model = ThumbModel(model_path)
    service_name = "/thumb_height_check/readonly_position" if source == "readonly" else "/leap_position"
    joint_pub = rospy.Publisher("/thumb_height_check/joint_states", JointState, queue_size=1)
    marker_pub = rospy.Publisher("/thumb_height_check/markers", MarkerArray, queue_size=1)
    height_pub = rospy.Publisher("/thumb_height_check/height_mm", Float64, queue_size=1)
    rospy.loginfo("等待位置反馈服务 %s；本工具不发送运动或扭矩指令。", service_name)
    rospy.wait_for_service(service_name)
    read_position = rospy.ServiceProxy(service_name, leap_position)
    rate = rospy.Rate(rate_hz)
    while not rospy.is_shutdown():
        start = time.monotonic()
        try:
            angles = model_angles(read_position().position, source)
            # Do not treat a delayed service response as current feedback.
            if time.monotonic() - start > 0.5:
                raise RuntimeError("位置服务响应超过 0.5 秒")
            pos = model.position(angles)
            stamp = rospy.Time.now()
            joint = JointState()
            joint.header.stamp = stamp
            joint.name = ["joint_{}".format(i) for i in angles]
            joint.position = list(angles.values())
            joint_pub.publish(joint)
            marker_pub.publish(build_markers(pos, limit_m, stamp))
            height_pub.publish(Float64(data=pos[2] * 1000.0))
            rospy.loginfo_throttle(2, "拇指模型指尖 XYZ=(%.1f, %.1f, %.1f) mm；高度下限 %.1f mm；%s",
                                   *(pos * 1000), limit_m * 1000,
                                   "低于阈值" if pos[2] < limit_m else "未低于阈值")
        except (rospy.ServiceException, ValueError, RuntimeError) as exc:
            rospy.logwarn_throttle(2, "无法读取拇指位置，旧标记会自动消失：%s", exc)
        rate.sleep()


if __name__ == "__main__":
    main()
