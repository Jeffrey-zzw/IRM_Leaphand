#!/usr/bin/env python3
"""Run guarded edge recovery and two-finger resets until one fixed flip."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

import actionlib
from actionlib_msgs.msg import GoalStatus
import numpy as np
import rosgraph
import rosnode
import rospy
from sensor_msgs.msg import JointState

import agent_hw
from fixed_flip_trajectory import DEFAULT_TRAJECTORY, load_fixed_flip
from leap_hardware.guarded_ft import load_limits
from leap_task_B.msg import RunPolicyAction, RunPolicyGoal
from middle_thumb_reset_test import start_view
from reset_feedback_guard import ResetTrackingError
from ring_thumb_reset_trial import RingThumbPlanUnavailable, RingThumbTrialPlayer, yaw_difference
from ring_thumb_trial_planner import cube_yaw_offset_deg
from worldx_reset_trial import (PLAN_REJECTION_STATUS_PREFIX, TrialPlayer, check_trial_conflicts,
                                fresh_world_cube, inside_tolerance, load_tolerance, measure_pose)
from worldx_reset_trial_planner import centered_plan


DRIVER_REPO = Path.home() / "irm-hand-driver-main"
STATS_DIR = DRIVER_REPO / "logs"
RESET_REGION = STATS_DIR / "worldx_reset_start_region_7mm_20261129_continuous_1656.json"
FLIP_REGION = STATS_DIR / "flip_start_pose_tolerance_20261129_retest_1453.json"
NO_CONTACT_REGION = STATS_DIR / "edge_no_contact_20261129/palm_thumb_ring_regions.json"
ACTION = "/continuous_reset_flip_trial/run_policy"
POLICY = "RESET_CONTINUOUS_FLIP_TEST"
TARGET_TOPIC = "/continuous_reset_flip_trial_view/trial_target_xy"
COMMAND_TOPICS = ("/leaphand_node/cmd_leap", "/leaphand_node/cmd_allegro", "/leaphand_node/cmd_ones")
MIN_CUBE_Z_M = .04

# The same offsets and timing as the 2026-11-29 fixed-flip replay tests.
FLIP_OFFSETS = dict(index_x_mm=10., index_y_mm=-2., index_z_mm=0.,
                    ring_x_mm=-5., ring_y_mm=4., ring_z_mm=-15.,
                    thumb_x_mm=0., thumb_y_mm=0., thumb_z_mm=0.)


def load_reset_region(path, flip_path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        faces = tuple(tuple(map(float, row)) for row in data["halfspaces_xytheta_abs"])
        if (data["frame_id"] != "world" or data["acceptance_subject"] != "worldx_reset_start" or
                data["label_gate"] != flip_path.name or not faces or
                any(len(row) != 4 or not all(map(math.isfinite, row)) for row in faces)):
            raise ValueError("复位范围、坐标系或对应的翻转统计文件不匹配")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuntimeError("无法加载复位起点统计范围 {}：{}".format(path, exc)) from exc
    return faces


def inside_reset_region(pose, faces):
    x, y, theta = pose
    if not all(map(math.isfinite, (x, y, theta))):
        return False
    # Cube edge orientation is periodic. The original fit specifies testing
    # all three representatives, including across the +/-45 degree seam.
    return any(all(a*x + b*y + c*angle + d <= 1e-8 for a, b, c, d in faces)
               for angle in (theta, theta - 90., theta + 90.))


def load_no_contact_region(path):
    """Load the previously calculated thumb/ring XY polygons for each yaw slice."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["frame"] != "world" or data["fingers"] != ["thumb", "ring"] or
                data["cube_side_mm"] != 50. or data["cube_z_mm"] != 89. or
                data["theta_spacing_deg"] != 5. or data["theta_slice_half_width_deg"] != 2.5):
            raise ValueError("绿色区域的方块模型或角度切片不匹配")
        slices = {}
        for theta in range(-45, 46, 5):
            polygons = []
            for polygon in data["slices"][str(theta)]["no_contact_polygons_mm"]:
                rings = []
                for ring in polygon:
                    points = tuple(tuple(map(float, point)) for point in ring)
                    if (len(points) < 4 or points[0] != points[-1] or
                            any(len(point) != 2 or not all(map(math.isfinite, point)) for point in points)):
                        raise ValueError("绿色区域多边形无效")
                    rings.append(points)
                if not rings:
                    raise ValueError("绿色区域缺少多边形边界")
                polygons.append(tuple(rings))
            slices[theta] = tuple(polygons)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuntimeError("无法加载拇指／无名指不接触区域 {}：{}".format(path, exc)) from exc
    return slices


def _point_in_ring(x, y, ring):
    """Return None on the boundary, otherwise whether a point lies inside."""
    inside = False
    for (ax, ay), (bx, by) in zip(ring, ring[1:]):
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        if (length and abs(dx * (y - ay) - dy * (x - ax)) <= 1e-4 * length and
                min(ax, bx) - 1e-4 <= x <= max(ax, bx) + 1e-4 and
                min(ay, by) - 1e-4 <= y <= max(ay, by) + 1e-4):
            return None
        if (ay > y) != (by > y) and x < ax + (y - ay) * dx / dy:
            inside = not inside
    return inside


def inside_no_contact_region(pose, slices):
    """Use only world X/Y and folded theta to query the existing green region."""
    x, y, theta = pose
    if not all(map(math.isfinite, (x, y, theta))):
        return False
    theta = (theta + 45.) % 90. - 45.
    theta_slice = int(math.floor((theta + 2.5) / 5.)) * 5
    for polygon in slices[theta_slice]:
        if _point_in_ring(x, y, polygon[0]) is not True:
            continue
        if all(_point_in_ring(x, y, hole) is False for hole in polygon[1:]):
            return True
    return False


def reset_pose_moved(planned, observed, *, x_tolerance_mm=1.):
    # Reuse the padding in the current statistical fit when deciding whether
    # a plan computed before preparation still describes the observed cube.
    dx, dy = (abs(observed[i] - planned[i]) for i in (0, 1))
    angle = abs((observed[2] - planned[2] + 45.) % 90. - 45.)
    return dx > x_tolerance_mm or dy > 1.91 or angle > 2.


def edge_pose_deltas(before, after):
    """Compare world XYZ, folded yaw and full quaternion orientation."""
    first, second = measure_pose(before), measure_pose(after)
    dx, dy = second[0] - first[0], second[1] - first[1]
    dz = (after[2] - before[2]) * 1000.
    yaw = (second[2] - first[2] + 45.) % 90. - 45.
    q1, q2 = before[3:], after[3:]
    dot = sum(a * b for a, b in zip(q1, q2)) / (math.hypot(*q1) * math.hypot(*q2))
    rotation = math.degrees(2. * math.acos(min(1., abs(dot))))
    return dx, dy, dz, yaw, rotation


def edge_pose_unchanged(before, after, *, x_tolerance_mm=1.):
    # Static camera recording showed peak-to-peak XYZ jitter of approximately
    # 0.64, 3.82 and 1.74 mm, and up to 8.93 degrees between quaternions.
    limits = (x_tolerance_mm, 4., 2., 2., 10.)  # XYZ mm, folded yaw and full rotation deg
    return all(abs(delta) <= limit for delta, limit in zip(edge_pose_deltas(before, after), limits))


def recent_centered_plan(*args, **kwargs):
    return centered_plan(*args, world_x_precontact_offset=.027, middle_contact_margin=.007,
                         thumb_contact_margin=0., middle_contact_offset=(0., 0., 0.),
                         thumb_contact_offset=(0., 0., 0.), **kwargs)


class ResetStartChanged(Exception):
    """The observed reset start left the region before the first command."""


class ContinuousTrialPlayer(TrialPlayer):
    node_name = "continuous_reset_flip_trial_agent"
    trial_action = ACTION
    trial_policy = POLICY
    trial_topic = TARGET_TOPIC
    load_policy_checkpoints = False
    centered_trial_policies = TrialPlayer.centered_trial_policies + (POLICY,)

    def __init__(self, target, flip_faces, reset_faces, no_contact_slices, writer, log_stream, directory):
        self.reset_faces = reset_faces
        self.no_contact_slices = no_contact_slices
        self.writer = writer
        self.log_stream = log_stream
        self.directory = directory
        self._confirm_reset_start = False
        self._confirm_ring_start = False
        self._ring_plan_cube = None
        self.trial_target_xy = np.asarray(target[:2], dtype=float) / 1000.
        self._reset_bypass_cube = None
        self._reset_bypass_reason = None
        super().__init__(target, flip_faces)

    def load_and_initialize_agent_config(self):
        # Match the latest world-X reset command, while retaining ROS overrides.
        for name, value in (("~smooth_move_time", .8), ("~thumb_precontact_gap_mm", 17.5),
                            ("~reset_max_tracking_error_deg", 1000000.),
                            ("~reset_settle_timeout", 0.)):
            if not rospy.has_param(name):
                rospy.set_param(name, value)
        super().load_and_initialize_agent_config()

    def initialize_hardware(self):
        rospy.set_param("~require_guarded_hand", True)
        for name in ("speed_raw", "accel_raw"):
            actual = rospy.get_param("/leaphand_node/" + name, None)
            if actual != 50:
                raise RuntimeError("守护驱动 {}={}；最近的复位与翻转测试使用 50".format(name, actual))
        self._check_command_conflicts()
        super().initialize_hardware()

        # Generate exactly the compensated trajectory used in the recent
        # replay test, before accepting a goal or sending any motion commands.
        script_dir = DRIVER_REPO / "scripts"
        sys.path.insert(0, str(script_dir))
        from FT_fingertip_offset import compensate
        import FT_flip_replay_test as replay

        self.replay = replay
        limits_path = Path(rospy.get_param("/leaphand_node/joint_limits_file"))
        path = self.directory / "continuous_flip_compensated_{:%Y%m%d_%H%M%S_%f}.csv".format(datetime.now())
        print("正在离线计算最近使用的固定翻转指尖补偿：{}".format(path), flush=True)
        compensate(DEFAULT_TRAJECTORY, path, limits_path=limits_path,
                   **getattr(self, "flip_offsets", FLIP_OFFSETS))
        limits = load_limits(limits_path)
        load_fixed_flip(path, limits)  # Validate the complete compensated trajectory and initial pose.
        self.flip_frames, self.flip_metadata, initial = replay.load_trajectory(path)
        self.flip_initial = [initial[i] for i in range(16)]
        self.flip_reset_ticks = replay.load_reset_hand()
        for motor_id, tick in enumerate(self.flip_reset_ticks):
            angle = (tick - 2048) * 360. / 4096.
            if not 0 <= tick <= 4095 or not limits[motor_id][0] <= angle <= limits[motor_id][1]:
                raise ValueError("翻转后的 reset_hand 超出 {} 号电机范围".format(motor_id))

    def _check_command_conflicts(self):
        master = rosgraph.Master(rospy.get_name())
        publishers, _, _ = master.getSystemState()
        publishers = dict(publishers)
        conflicts = {node for topic in COMMAND_TOPICS for node in publishers.get(topic, ())}
        conflicts.discard(rospy.get_name())
        if conflicts:
            raise RuntimeError("请先退出其他手部控制程序：{}".format(", ".join(sorted(conflicts))))

    def _record(self, stage, pose=None, decision="", detail=""):
        self.writer.writerow((datetime.now().astimezone().isoformat(timespec="milliseconds"), stage,
                              *(pose or ("", "", "")), decision, detail))
        self.log_stream.flush()

    def _observe_cube(self, stage):
        cube = fresh_world_cube(lambda: self._check_reset_interrupt(True))
        if cube is None:
            self._record(stage, decision="camera_unavailable")
            raise ResetTrackingError("3 秒内没有新的 world 方块位姿，停止连续测试")
        self._check_cube_height(cube, stage)
        pose = measure_pose(cube)
        self._log_action("连续测试: %s 方块 X=%.2f mm，Y=%.2f mm，θ=%+.2f°", stage, *pose)
        return cube

    def _check_cube_height(self, cube, stage):
        # The modeled palm platform is near 64 mm. A centre below 40 mm
        # cannot describe the 50 mm cube resting there; do not act on it.
        if not math.isfinite(cube[2]) or cube[2] < MIN_CUBE_Z_M:
            self._record(stage, decision="invalid_height", detail="z_mm={:.1f}".format(cube[2] * 1000.))
            raise ResetTrackingError("方块 world Z={:.1f} mm 明显无效，停止连续测试".format(cube[2] * 1000.))

    def _observe(self, stage):
        return measure_pose(self._observe_cube(stage))

    def _reset_pose_allowed(self, cube):
        pose = measure_pose(cube)
        anchor = getattr(self, "_reset_bypass_cube", None)
        reason = getattr(self, "_reset_bypass_reason", None)
        x_tolerance = getattr(self, "full_flow_x_tolerance_mm", 1.)
        if reason == "ring_first":
            return (anchor is not None and not inside_reset_region(pose, self.reset_faces) and
                    edge_pose_unchanged(anchor, cube, x_tolerance_mm=x_tolerance))
        if reason == "no_contact":
            return (anchor is not None and not inside_reset_region(pose, self.reset_faces) and
                    inside_no_contact_region(pose, self.no_contact_slices) and
                    edge_pose_unchanged(anchor, cube, x_tolerance_mm=x_tolerance))
        if inside_reset_region(pose, self.reset_faces):
            return True
        return anchor is not None and edge_pose_unchanged(anchor, cube, x_tolerance_mm=x_tolerance)

    def _middle_thumb_trial_start(self):
        cube, raw, sim = super()._middle_thumb_trial_start()
        self._check_cube_height(cube, "reset_plan_start")
        if not self._reset_pose_allowed(cube):
            self._record("reset_plan_start", self.trial_start_pose, "outside")
            raise ResetStartChanged()
        decision = "inside" if inside_reset_region(self.trial_start_pose, self.reset_faces) else self._reset_bypass_reason
        self._record("reset_plan_start", self.trial_start_pose, decision)
        return cube, raw, sim

    # Reuse the current standalone ring/thumb trial without starting another
    # node or creating a second publisher for the guarded hand.
    read_cube = RingThumbTrialPlayer.read_cube
    read_supported_pose = RingThumbTrialPlayer.read_supported_pose
    publish_target = RingThumbTrialPlayer.publish_target

    def plan_transfer(self, cube, yaw, start_sim, start_raw, limits, reset_sim):
        result = RingThumbTrialPlayer.plan_transfer(self, cube, yaw, start_sim, start_raw, limits, reset_sim)
        self._ring_plan_cube = np.asarray(result[1], dtype=float).copy()
        return result

    def _middle_thumb_move(self, *args, **kwargs):
        if getattr(self, "_confirm_ring_start", False):
            cube, yaw = self.read_supported_pose()
            planned = self._ring_plan_cube
            if (planned is None or not self._reset_pose_allowed(cube) or
                    np.linalg.norm(cube[:2] - planned[:2]) > .002 or
                    yaw_difference(yaw, cube_yaw_offset_deg(planned[3:])) > 2.):
                self._record("ring_before_first_command", measure_pose(cube), "outside_or_moved")
                raise ResetStartChanged()
            self._record("ring_before_first_command", measure_pose(cube), "confirmed")
            self._confirm_ring_start = False
        if self._confirm_reset_start:
            cube = self._observe_cube("reset_before_first_command")
            pose = measure_pose(cube)
            if (not self._reset_pose_allowed(cube) or
                    reset_pose_moved(self.trial_start_pose, pose,
                                     x_tolerance_mm=getattr(self, "full_flow_x_tolerance_mm", 1.))):
                self._record("reset_before_first_command", pose, "outside_or_moved")
                raise ResetStartChanged()
            decision = "inside" if inside_reset_region(pose, self.reset_faces) else self._reset_bypass_reason
            self._record("reset_before_first_command", pose, decision)
            self._confirm_reset_start = False
        return super()._middle_thumb_move(*args, **kwargs)

    def _ring_thumb_reset(self):
        feedback = self.reset_feedback
        previous = (self.smooth_move_time, feedback.settle_timeout,
                    feedback.max_tracking_error_deg, feedback.max_tracking_duration)
        self.smooth_move_time = 1.5
        feedback.settle_timeout = 3.
        feedback.max_tracking_error_deg, feedback.max_tracking_duration = 30., 1.
        self._confirm_ring_start = True
        self._ring_plan_cube = None
        try:
            RingThumbTrialPlayer.transfer_cube(self)
        finally:
            self._confirm_ring_start = False
            self._ring_plan_cube = None
            (self.smooth_move_time, feedback.settle_timeout,
             feedback.max_tracking_error_deg, feedback.max_tracking_duration) = previous

    def _edge_recovery(self):
        feedback = self.reset_feedback
        previous = (self.smooth_move_time, feedback.settle_timeout,
                    feedback.max_tracking_error_deg, feedback.max_tracking_duration)
        self.smooth_move_time = 1.5
        feedback.settle_timeout = 3.
        feedback.max_tracking_error_deg, feedback.max_tracking_duration = 30., 1.
        try:
            self.set_run_model_based_policy()
            self.reset_object_aggressive()
        finally:
            (self.smooth_move_time, feedback.settle_timeout,
             feedback.max_tracking_error_deg, feedback.max_tracking_duration) = previous

    def _flip(self):
        # FT_flip_replay_test uses its own feedback settings, distinct from
        # the relaxed tracking-error setting in the recent reset command.
        feedback = self.reset_feedback
        names = ("tolerance_deg", "stable_time", "settle_timeout",
                 "max_tracking_error_deg", "max_tracking_duration")
        previous = {name: getattr(feedback, name) for name in names}
        feedback.tolerance_deg, feedback.stable_time, feedback.settle_timeout = 8., .2, 10.
        feedback.max_tracking_error_deg, feedback.max_tracking_duration = 30., 1.
        replay = self.replay

        def refresh():
            self._check_reset_interrupt(True)
            if self._middle_thumb_command_pub.get_num_connections() < 1:
                raise ResetTrackingError("固定翻转无法连接守护驱动")
            feedback.snapshot()

        def send(ticks):
            refresh()
            self._middle_thumb_command_pub.publish(JointState(
                position=[(tick + .25) * replay.base.RAD_SCALE for tick in ticks]))

        try:
            refresh()
            current = replay.measured_ticks(feedback)
            travel = max(abs(a - b) for a, b in zip(self.flip_initial, current)) * replay.base.SCALE
            duration = travel / 60.
            self._log_action("固定翻转: 前往轨迹起点，最大行程 %.1f°，计划 %.2f 秒", travel, duration)
            target, sequence = replay.interpolate_to_ticks(current, self.flip_initial, duration,
                                                            self.control_hz, feedback, send)
            deadline = time.monotonic() + 10.

            def check_settle():
                refresh()
                if time.monotonic() >= deadline:
                    raise ResetTrackingError("固定翻转起点未在 10 秒内到位")

            feedback.wait_for_grasp(target, sequence, check_settle,
                                    tolerance_deg=8., stable_time=.2)
            started = time.monotonic()
            config = {"ids": list(range(16)),
                      "fingertip_offset_compensation": self.flip_metadata["fingertip_offset_compensation"]}
            replay.replay_frames(self.flip_frames, config, 0., send, refresh,
                                 lambda text: self._log_action("%s", text), started, replay_speed=1.)
            self._log_action("固定翻转: 轨迹已发送，返回 reset_hand")
            current = replay.measured_ticks(feedback)
            duration_limiter = getattr(self, "_full_flow_motion_duration", None)
            duration = (1.5 if duration_limiter is None else
                        duration_limiter(np.asarray(current) * replay.base.RAD_SCALE,
                                         np.asarray(self.flip_reset_ticks) * replay.base.RAD_SCALE))
            last_sent = [None]

            def reset_send(ticks):
                if duration_limiter is not None and last_sent[0] is not None:
                    delay = 1. / self.control_hz - (time.monotonic() - last_sent[0])
                    if delay > 0.:
                        time.sleep(delay)
                send(ticks)
                last_sent[0] = time.monotonic()

            target, sequence = replay.interpolate_to_ticks(current,
                                                            self.flip_reset_ticks, duration,
                                                            self.control_hz, feedback, reset_send)
            feedback.wait_until_reached(target, sequence, refresh)
        finally:
            for name, value in previous.items():
                setattr(feedback, name, value)

    def _run_sequence(self):
        while True:
            self._reset_bypass_cube = None
            self._reset_bypass_reason = None
            self._check_reset_interrupt(True)
            self._check_command_conflicts()
            cube = self._observe_cube("reset_check")
            pose = measure_pose(cube)
            try:
                if inside_reset_region(pose, self.reset_faces):
                    self._record("reset_check", pose, "inside", "middle_thumb_reset")
                    self._log_action("连续测试: 起点在中指复位统计范围，尝试中指＋拇指复位")
                    self._confirm_reset_start = True
                    self.reset_object_centered_test(recover_edge=False)
                else:
                    self._record("reset_check", pose, "outside", "ring_thumb_reset")
                    self._reset_bypass_cube = cube
                    self._reset_bypass_reason = "ring_first"
                    self._log_action("连续测试: 起点不在中指复位范围，先尝试无名指＋拇指复位")
                    try:
                        self._ring_thumb_reset()
                        self._record("ring_thumb_reset", decision="completed")
                    except RingThumbPlanUnavailable as exc:
                        self._record("ring_thumb_reset", decision="planning_rejected", detail=str(exc))
                        self._log_action("连续测试: 无名指＋拇指无解，重新读取方块位姿：%s", exc)
                        current = self._observe_cube("ring_rejected_after")
                        current_pose = measure_pose(current)
                        if (not edge_pose_unchanged(cube, current) or
                                inside_reset_region(current_pose, self.reset_faces)):
                            self._record("ring_rejected_after", current_pose, "changed", "retry_reset_check")
                            self._log_action("连续测试: 方块位姿变化或进入中指范围，重新判断起点")
                            continue
                        self._check_command_conflicts()
                        if inside_no_contact_region(current_pose, self.no_contact_slices):
                            self._record("ring_rejected_after", current_pose, "no_contact", "middle_thumb_reset")
                            self._reset_bypass_cube = current
                            self._reset_bypass_reason = "no_contact"
                            self._log_action("连续测试: 位于不接触绿色区域，跳过边缘恢复，尝试中指＋拇指复位")
                        else:
                            self._record("ring_rejected_after", current_pose, "uncertain", "edge_recovery")
                            self._log_action("连续测试: 不在不接触绿色区域，执行边缘恢复")
                            self._edge_recovery()
                            after = self._observe_cube("edge_recovery_after")
                            delta = edge_pose_deltas(current, after)
                            detail = "dx={:+.2f},dy={:+.2f},dz={:+.2f} mm,yaw={:+.2f},rotation={:.2f} deg".format(*delta)
                            if not edge_pose_unchanged(current, after):
                                self._record("edge_recovery", measure_pose(after), "moved", detail)
                                self._log_action("连续测试: 边缘恢复后方块已移动（%s），重新判断起点", detail)
                                continue
                            self._record("edge_recovery", measure_pose(after), "unchanged", detail)
                            self._reset_bypass_cube = after
                            self._reset_bypass_reason = "edge_still"
                            self._log_action("连续测试: 边缘恢复后方块基本不动（%s），尝试中指＋拇指复位", detail)
                            self._check_command_conflicts()
                        self._confirm_reset_start = True
                        self.reset_object_centered_test(recover_edge=False)
            except ResetStartChanged:
                self._log_action("连续测试: 复位开始前方块已离开范围或发生移动，重新判断")
                continue
            finally:
                self._confirm_reset_start = False
                self._reset_bypass_cube = None
                self._reset_bypass_reason = None

            self._check_command_conflicts()
            pose = self._observe("flip_check")
            if not inside_tolerance(pose, self.trial_target, self.tolerance_faces):
                self._record("flip_check", pose, "outside", "retry_reset_check")
                self._log_action("连续测试: 不在翻转统计范围，返回起点重新判断")
                continue
            self._record("flip_check", pose, "inside", "fixed_flip")
            self._log_action("连续测试: 已进入翻转统计范围，执行一次固定翻转")
            self._flip()
            self._record("flip", decision="trajectory_completed")
            return

    def _execute_cb(self, goal):
        self.current_policy_name = goal.policy_name
        self._log_action("动作开始: %s - 连续复位和翻转测试", POLICY)
        try:
            self._run_sequence()
        except Exception as exc:
            self._record("stopped", decision=type(exc).__name__, detail=str(exc))
            raise
        self._log_action("动作分支结束: %s，固定翻转已播放，手部已复位", POLICY)
        self._action_server.set_succeeded()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(rospy.myargv()[1:])
    reset_faces = load_reset_region(RESET_REGION, FLIP_REGION)
    no_contact_slices = load_no_contact_region(NO_CONTACT_REGION)
    target, flip_faces = load_tolerance(FLIP_REGION)
    check_trial_conflicts()
    if "/continuous_reset_flip_trial_agent" in rosnode.get_node_names():
        raise RuntimeError("请先退出正在运行的连续复位和翻转测试")
    directory_name = rospy.get_param("/leaphand_node/motor_session_dir", "")
    if not directory_name or not Path(directory_name).is_dir():
        raise RuntimeError("守护节点未启用电机日志记录，请检查 guarded_hand_trial.launch")
    directory = Path(directory_name)

    agent_hw.centered_plan = recent_centered_plan
    log_path = directory / "continuous_reset_flip_{:%Y%m%d_%H%M%S_%f}.csv".format(datetime.now())
    with log_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp", "stage", "x_mm", "y_mm", "theta_deg", "decision", "detail"))
        stream.flush()
        player = ContinuousTrialPlayer(target, flip_faces, reset_faces, no_contact_slices, writer, stream, directory)
        client = actionlib.SimpleActionClient(ACTION, RunPolicyAction)
        if not client.wait_for_server(rospy.Duration(5.)):
            raise RuntimeError("连续测试动作服务未就绪")
        view = start_view(show_cube_xy=True, namespace="continuous_reset_flip_trial_view",
                          target_topic=TARGET_TOPIC)
        previous_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
        active = False
        try:
            print("\n结果记录：{}".format(log_path), flush=True)
            print("复位起点范围已加入 2026-11-29 16:47、16:53、16:56 的三次连续测试成功样本；翻转范围沿用原统计。", flush=True)
            print("复位范围内先尝试中指＋拇指；范围外先尝试无名指＋拇指。", flush=True)
            print("无名指无解时：绿色区域尝试中指；其他区域做边缘恢复，不动则尝试中指。", flush=True)
            while not rospy.is_shutdown():
                answer = input("\n按回车开始一轮连续测试，输入 q 退出：").strip().lower()
                if answer == "q":
                    return
                if answer:
                    continue
                if rospy.is_shutdown() or view.poll() is not None:
                    raise RuntimeError("RViz 已退出或 ROS 已关闭，未启动连续测试")
                client.send_goal(RunPolicyGoal(policy_name=POLICY))
                active = True
                while not client.wait_for_result(rospy.Duration(.2)):
                    if rospy.is_shutdown() or view.poll() is not None:
                        raise KeyboardInterrupt
                active = False
                status = client.get_state()
                reason = client.get_goal_status_text()
                if status == GoalStatus.SUCCEEDED:
                    print("本轮固定翻转轨迹和手部复位已完成；实际翻转效果请查看方块。", flush=True)
                elif status == GoalStatus.ABORTED and reason.startswith(PLAN_REJECTION_STATUS_PREFIX):
                    print("本轮规划被拒绝：{}。".format(reason[len(PLAN_REJECTION_STATUS_PREFIX):]), flush=True)
                else:
                    raise RuntimeError("连续测试停止：{}".format(reason))
        except (KeyboardInterrupt, EOFError):
            if active:
                print("正在取消动作并请求释放扭矩。", flush=True)
                client.cancel_goal()
                if not client.wait_for_result(rospy.Duration(5.)):
                    print("未收到取消确认，请检查驱动及扭矩释放情况。", file=sys.stderr, flush=True)
                else:
                    print("取消结果：{}".format(client.get_goal_status_text()), flush=True)
        finally:
            signal.signal(signal.SIGINT, previous_sigint)
            view.terminate()
            try:
                view.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                view.kill()
                view.wait()
            rospy.signal_shutdown("continuous reset and flip trial finished")
    return player


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, rospy.ROSException) as exc:
        print("无法运行连续复位和翻转测试：{}".format(exc), file=sys.stderr, flush=True)
        sys.exit(1)
