#!/usr/bin/env python3
"""Display the camera's world-frame cube pose and folded yaw in RViz."""

import cmath
import math
from pathlib import Path
import subprocess

from geometry_msgs.msg import TransformStamped
import rosgraph
import rospkg
import rospy
from tf.transformations import quaternion_matrix
from visualization_msgs.msg import Marker


MARKER_TOPIC = "/visualization_marker"
POSE_TOPIC = "/object_transform"


def make_pose_marker(message, now):
    position, rotation = message.transform.translation, message.transform.rotation
    xyz = (position.x, position.y, position.z)
    quaternion = (rotation.x, rotation.y, rotation.z, rotation.w)
    age = (now - message.header.stamp).to_sec()
    if (message.header.frame_id.lstrip("/") != "world" or message.header.stamp.is_zero() or
            not -.1 <= age < .5 or not all(map(math.isfinite, (*xyz, *quaternion))) or
            math.hypot(*quaternion) < 1e-6):
        return None

    matrix = quaternion_matrix(quaternion)
    vertical = max(range(3), key=lambda axis: abs(matrix[2, axis]))
    phase = sum(cmath.exp(4j * math.atan2(matrix[1, axis], matrix[0, axis]))
                for axis in range(3) if axis != vertical)
    yaw = math.degrees(cmath.phase(phase)) / 4.

    marker = Marker()
    marker.header.frame_id = "world"
    marker.header.stamp = now
    marker.ns = "ft_cube_pose_readout"
    marker.type = Marker.TEXT_VIEW_FACING
    marker.action = Marker.ADD
    marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = xyz
    marker.pose.position.z += .07
    marker.pose.orientation.w = 1.
    marker.scale.z = .010
    marker.color.r, marker.color.g, marker.color.b, marker.color.a = (1., .96, .70, 1.)
    marker.text = "X={:.2f}  Y={:.2f}  Z={:.2f} mm\nθ={:+.2f}°".format(*(value * 1000. for value in xyz), yaw)
    marker.lifetime = rospy.Duration(.5 - max(age, 0.))
    return marker


def main():
    rospy.init_node("ft_cube_pose_rviz", anonymous=True)
    publisher = rospy.Publisher(MARKER_TOPIC, Marker, queue_size=1)

    def receive(message):
        marker = make_pose_marker(message, rospy.Time.now())
        if marker is not None:
            rospy.loginfo_once("已收到相机方块位姿。标签显示在 RViz 的「识别方块」里。")
            publisher.publish(marker)

    subscriber = rospy.Subscriber(POSE_TOPIC, TransformStamped, receive, queue_size=1)
    viewer = None
    try:
        publications, subscriptions, _ = rosgraph.Master(rospy.get_name()).getSystemState()
        if not dict(publications).get(POSE_TOPIC):
            rospy.logwarn("当前没有相机方块位姿发布节点。请启动 existing_camera_object_check.launch。")
        marker_subscribers = dict(subscriptions).get(MARKER_TOPIC, ())
        if any("rviz" in node.rsplit("/", 1)[-1] for node in marker_subscribers):
            rospy.loginfo("正在使用已打开的 RViz，等待相机方块位姿。")
            rospy.spin()
            return 0

        config = Path(rospkg.RosPack().get_path("my_robot_description")) / "rviz/view_leaphand.rviz"
        rospy.loginfo("正在打开 RViz，等待相机方块位姿。")
        viewer = subprocess.Popen(["rosrun", "rviz", "rviz", "-d", str(config)], start_new_session=True)
        while not rospy.is_shutdown():
            try:
                return viewer.wait(timeout=.25)
            except subprocess.TimeoutExpired:
                continue
        return 0
    finally:
        subscriber.unregister()
        if viewer is not None and viewer.poll() is None:
            viewer.terminate()
            try:
                viewer.wait(timeout=3)
            except subprocess.TimeoutExpired:
                viewer.kill()
                viewer.wait()


if __name__ == "__main__":
    raise SystemExit(main())
