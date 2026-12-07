#!/usr/bin/python3
"""Show task targets, edge recovery, and optional live cube coordinates in RViz."""

import math
from pathlib import Path

from geometry_msgs.msg import Point, PointStamped, TransformStamped
import rospkg
import rospy
from visualization_msgs.msg import Marker
import yaml


def read_targets(path, tolerance_mm=0.):
    with open(path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    check = [float(value) for value in config["object_center_pos"][:3]]
    rotate = [float(value) for value in config["reset_object_pos"]["rot"][:2]]
    radius = float(tolerance_mm) / 1000. if tolerance_mm else float(config["tolerance"]["xy"])
    if (len(check) != 3 or len(rotate) != 2 or radius <= 0 or
            not all(math.isfinite(value) for value in check + rotate + [radius])):
        raise ValueError("invalid target coordinates or XY tolerance")
    return check, rotate, radius


def base_marker(stamp, marker_id, kind, xyz, color):
    marker = Marker()
    marker.header.frame_id = "world"
    marker.header.stamp = stamp
    marker.ns = "task_target_xy"
    marker.id = marker_id
    marker.type = kind
    marker.action = Marker.ADD
    marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = xyz
    marker.pose.orientation.w = 1.0
    marker.color.r, marker.color.g, marker.color.b = color
    marker.color.a = 1.0
    marker.lifetime = rospy.Duration(2.5)
    return marker


def make_edge_recovery_markers(stamp, z=0.060):
    # Match the reset_object/reset_object_centered_main condition in agent_hw.py:
    # x <= -0.07 or (x < -0.035 and y > 0.05). The finite extents below only
    # bound the drawing; the actual trigger regions extend indefinitely.
    # The reference plane height only affects the drawing.
    color = (1.0, 0.18, 0.08)
    markers = []
    for marker_id, (x0, x1, y0, y1) in enumerate((
            (-0.18, -0.07, -0.12, 0.18),
            (-0.07, -0.035, 0.05, 0.18))):
        area = base_marker(stamp, marker_id, Marker.CUBE,
                           ((x0 + x1) / 2, (y0 + y1) / 2, z), color)
        area.ns = "edge_recovery_area"
        area.scale.x, area.scale.y, area.scale.z = x1 - x0, y1 - y0, 0.0005
        area.color.a = 0.18
        markers.append(area)

    border = base_marker(stamp, 2, Marker.LINE_STRIP, (0, 0, z + 0.0003), color)
    border.ns = "edge_recovery_area"
    border.scale.x = 0.0015
    border.points = [Point(-0.07, -0.12, 0), Point(-0.07, 0.05, 0),
                     Point(-0.035, 0.05, 0), Point(-0.035, 0.18, 0)]
    markers.append(border)

    label = base_marker(stamp, 3, Marker.TEXT_VIEW_FACING, (-0.12, 0.1, z + 0.012), color)
    label.ns = "edge_recovery_area"
    label.scale.z = 0.009
    label.text = "EDGE RECOVERY  Z={:g} mm".format(z * 1000)
    markers.append(label)
    return markers


def make_markers(stamp, check, rotate, radius, edge_display_z=0.060, trial_reset=False,
                 show_edge_recovery=True):
    # These targets constrain XY only. Lift their symbols above the nominal
    # cube center to keep them visible; the display height is not a Z target.
    base_z = check[2]
    symbol_z = base_z + 0.04
    blue = (0.05, 0.85, 1.0)
    orange = (1.0, 0.45, 0.05)
    overlap = rotate is not None and math.hypot(check[0] - rotate[0], check[1] - rotate[1]) < 1e-6
    markers = []
    targets = [(check[:2], blue, "CHECK XY", 0.012)]
    if rotate is not None:
        targets.append((rotate, orange, "ROT RESET XY", 0.026))
    for index, (xy, color, label, label_offset) in enumerate(targets):
        # If XY matches, stagger the symbols vertically so both remain visible.
        point_z = symbol_z + (0.025 if overlap and index == 1 else 0.0)
        xyz = (xy[0], xy[1], point_z)
        point = base_marker(stamp, index * 3, Marker.SPHERE, xyz, color)
        point.scale.x = point.scale.y = point.scale.z = 0.006
        markers.append(point)

        stem_z = symbol_z + 0.003 if overlap and index == 1 else base_z
        stem = base_marker(stamp, index * 3 + 1, Marker.LINE_LIST,
                           (xy[0], xy[1], stem_z), color)
        stem.scale.x = 0.001
        stem.points = [Point(0.0, 0.0, 0.0), Point(0.0, 0.0, point_z - stem_z)]
        markers.append(stem)

        text = base_marker(stamp, index * 3 + 2, Marker.TEXT_VIEW_FACING,
                           (xy[0], xy[1], point_z + (0.012 if overlap else label_offset)), color)
        text.scale.z = 0.01
        if index == 0:
            text.text = "CHECK ({:.1f}, {:.1f}) mm  R={:.1f} mm".format(
                xy[0] * 1000, xy[1] * 1000, radius * 1000)
        elif trial_reset:
            text.text = "TRIAL TARGET ({:.1f}, {:.1f}) mm".format(xy[0] * 1000, xy[1] * 1000)
        else:
            text.text = label
        markers.append(text)

    ring = base_marker(stamp, 6, Marker.LINE_STRIP,
                       (check[0], check[1], symbol_z), blue)
    ring.scale.x = 0.001
    ring.points = [Point(radius * math.cos(i * 2 * math.pi / 48),
                         radius * math.sin(i * 2 * math.pi / 48), 0.0)
                   for i in range(49)]
    markers.append(ring)
    if show_edge_recovery:
        markers.extend(make_edge_recovery_markers(stamp, edge_display_z))
    return markers


def make_cube_xy_marker(message, stamp):
    position = message.transform.translation
    age = (stamp - message.header.stamp).to_sec()
    if (message.header.frame_id.lstrip("/") != "world" or message.header.stamp.is_zero() or
            not -0.1 <= age < 0.5 or
            not all(math.isfinite(value) for value in (position.x, position.y, position.z))):
        return None
    marker = base_marker(stamp, 0, Marker.TEXT_VIEW_FACING,
                         (position.x, position.y, position.z + 0.10), (1.0, 0.95, 0.5))
    marker.ns = "cube_xy"
    marker.scale.z = 0.012
    marker.text = "CUBE  X={:.1f} mm  Y={:.1f} mm".format(position.x * 1000, position.y * 1000)
    marker.lifetime = rospy.Duration(0.5 - max(age, 0.0))
    return marker


def main():
    rospy.init_node("task_target_markers")
    default_path = Path(rospkg.RosPack().get_path("leap_task_B")) / "config" / "taskB_XL.yaml"
    path = rospy.get_param("~config_file", str(default_path))
    tolerance_mm = float(rospy.get_param("~check_tolerance_mm", 0.))
    edge_display_z = float(rospy.get_param("~edge_display_z", 0.060))
    show_edge_recovery = rospy.get_param("~show_edge_recovery", True)
    publisher = rospy.Publisher(rospy.get_param("~topic", "/visualization_marker"), Marker, queue_size=20)
    target_topic = rospy.get_param("~trial_target_topic", "")
    trial_xy = None
    if target_topic:
        def receive_target(message):
            nonlocal trial_xy
            xy = (message.point.x, message.point.y)
            if message.header.frame_id == "world" and all(math.isfinite(value) for value in xy):
                trial_xy = xy
            else:
                trial_xy = None
                for marker_id in (3, 4, 5):
                    marker = base_marker(rospy.Time.now(), marker_id, Marker.SPHERE, (0, 0, 0), (0, 0, 0))
                    marker.action = Marker.DELETE
                    publisher.publish(marker)

        rospy.Subscriber(target_topic, PointStamped, receive_target, queue_size=1)
    if rospy.get_param("~show_cube_xy", False):
        def publish_cube_xy(message):
            marker = make_cube_xy_marker(message, rospy.Time.now())
            if marker is not None:
                publisher.publish(marker)

        rospy.Subscriber("/object_transform", TransformStamped, publish_cube_xy, queue_size=1)
    rate = rospy.Rate(2)
    rospy.loginfo("Showing task XY targets from %s (no motor commands)", path)
    while not rospy.is_shutdown():
        try:
            check, rotate, radius = read_targets(path, tolerance_mm)
            for marker in make_markers(rospy.Time.now(), check, trial_xy if target_topic else rotate,
                                       radius, edge_display_z, trial_reset=bool(target_topic),
                                       show_edge_recovery=show_edge_recovery):
                publisher.publish(marker)
        except (OSError, KeyError, IndexError, TypeError, ValueError, yaml.YAMLError) as exc:
            rospy.logwarn_throttle(5.0, "Cannot read task target markers: %s", exc)
        rate.sleep()


if __name__ == "__main__":
    main()
