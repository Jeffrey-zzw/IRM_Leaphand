#!/usr/bin/env python3
"""Run a camera-guided ring/thumb transfer as a separate guarded hand trial."""
import argparse
import math
from pathlib import Path
import sys

import numpy as np
import rospy
from geometry_msgs.msg import PointStamped, TransformStamped

import agent_hw
from finger_clearance import FingerClearance, MIN_CLEARANCE
from leap_hardware.guarded_ft import load_limits
from leap_task_B.taskB_utils import get_3x3_rotation_from_quat
from middle_thumb_trial import (CenteredPlanUnreachable, RAD_PER_TICK,
                                middle_thumb_raw_target)
from reset_feedback_guard import ResetTrackingError
from ring_thumb_trial_planner import (CONTACT_OFFSET_M, HELD_MOTORS, HELD_SIM,
                                     PLAN_HEIGHT_M, THUMB_PRECONTACT_GAP_M, cube_yaw_offset_deg,
                                     full_flow_ring_limits, return_path_clear, ring_thumb_plan)
from worldx_reset_trial import (PLAN_REJECTION_STATUS_PREFIX, TOLERANCE_PATH, check_trial_conflicts,
                                load_tolerance, run_trial)


ACTION = "/ring_thumb_reset_trial/run_policy"
POLICY = "RESET_OBJECT_RING_THUMB_TEST"
TARGET_TOPIC = "/ring_thumb_reset_trial_view/trial_target_xy"
# FT_motor_test position display for IDs 0–3: -51.50, 34.37, 14.77, 81.12 degrees.
RING_INDEX_AVOIDANCE_TICKS = (1462, 2439, 2216, 2971)


class RingThumbPlanUnavailable(CenteredPlanUnreachable):
    """A fresh supported cube pose has no valid ring/thumb transfer plan."""


def yaw_difference(first, second):
    return abs((first - second + 45.) % 90. - 45.)


class RingThumbTrialPlayer(agent_hw.MultiHardwarePlayer):
    node_name = "ring_thumb_reset_trial_agent"
    centered_trial_policies = agent_hw.CENTERED_TRIAL_POLICIES + (POLICY,)
    plan_rejection_status_prefix = PLAN_REJECTION_STATUS_PREFIX

    def __init__(self, target):
        self.trial_target_xy = np.asarray(target[:2], dtype=float) / 1000.
        super().__init__()

    def initialize_hardware(self):
        rospy.set_param("~require_guarded_hand", True)
        if not rospy.has_param("~reset_settle_timeout"):
            rospy.set_param("~reset_settle_timeout", 3.)
        super().initialize_hardware()

    def start_action_server(self):
        self.action_name = ACTION
        self.trial_target_pub = rospy.Publisher(TARGET_TOPIC, PointStamped, queue_size=1, latch=True)
        super().start_action_server()

    def execute_cb(self, goal):
        if goal.policy_name != POLICY:
            self._action_server.set_aborted(text="本测试只接受无名指和拇指搬移")
            return
        super().execute_cb(goal)

    def _execute_cb(self, goal):
        self.current_policy_name = goal.policy_name
        self.trial_target_pub.publish(PointStamped())
        self._log_action("动作开始: %s - 无名指和拇指搬移测试", POLICY)
        try:
            self.transfer_cube()
        except CenteredPlanUnreachable:
            self._log_action("动作分支结束: %s，未完成试验", POLICY)
            raise
        self._log_action("动作分支结束: %s，正在报告动作结果", POLICY)
        self._action_server.set_succeeded(self._action_result)

    def read_cube(self):
        self._check_reset_interrupt(True)
        try:
            message = rospy.wait_for_message("/object_transform", TransformStamped, timeout=2.)
        except rospy.ROSException as exc:
            self._check_reset_interrupt(True)
            raise CenteredPlanUnreachable("相机没有新的方块位姿") from exc
        self._check_reset_interrupt(True)
        age = (rospy.Time.now() - message.header.stamp).to_sec()
        position, rotation = message.transform.translation, message.transform.rotation
        cube = np.array([position.x, position.y, position.z, rotation.x, rotation.y,
                         rotation.z, rotation.w])
        if (message.header.frame_id.lstrip("/") != "world" or message.header.stamp.is_zero() or
                not -.1 <= age <= .5 or not np.isfinite(cube).all()):
            raise CenteredPlanUnreachable("方块位姿过期、无效或不在 world 坐标系")
        try:
            yaw = cube_yaw_offset_deg(cube[3:])
        except ValueError as exc:
            raise CenteredPlanUnreachable(str(exc)) from exc
        return cube, yaw

    def read_supported_pose(self, *, check_tilt=True):
        cube, yaw = self.read_cube()
        if not .075 <= cube[2] <= .105:
            raise CenteredPlanUnreachable(
                "方块中心高度 {:.1f} mm 不在 75～105 mm 范围".format(cube[2] * 1000.))
        if check_tilt:
            z_axis_alignment = np.max(np.abs(get_3x3_rotation_from_quat(cube[3:])[2]))
            if z_axis_alignment < math.cos(math.radians(10.)):
                raise CenteredPlanUnreachable("方块倾斜不符合平放规划条件")
        return cube, yaw

    def publish_target(self, goal_xy):
        marker = PointStamped()
        marker.header.frame_id = "world"
        marker.header.stamp = rospy.Time.now()
        marker.point.x, marker.point.y = goal_xy
        marker.point.z = PLAN_HEIGHT_M
        self.trial_target_pub.publish(marker)

    def plan_transfer(self, cube, yaw, start_sim, start_raw, limits, reset_sim):
        for _ in range(2):
            probing = getattr(self, "_full_flow_probe_ring", False)
            extra = ({"ik_tolerance": .004, "return_all": True,
                      "cube_margin": self.full_flow_cube_margin, "full_flow": True,
                      "yaw_adjust_rad": (self._full_flow_adjust_for_cube(cube)
                                         if getattr(self, "_full_flow_reset_yaw_delta", None) is not None
                                         else None)} if probing else {})
            plan = ring_thumb_plan(self.grasp_commander.leap_kin, cube, start_sim, self.leap_hw,
                                   start_raw, limits, self.trial_target_xy,
                                   interrupt=lambda: self._check_reset_interrupt(True),
                                   reset_sim=reset_sim, **extra)
            if probing:
                plan = min(plan, key=lambda item: item["max_ik_error_mm"]) if plan else None
            confirmed, confirmed_yaw = self.read_supported_pose()
            if probing:
                self._full_flow_validate_cube_unchanged(cube, confirmed)
            if np.linalg.norm(confirmed[:2] - cube[:2]) <= .002 and yaw_difference(confirmed_yaw, yaw) <= 2.:
                if plan is None:
                    raise RingThumbPlanUnavailable("无法规划到中指／拇指项目的目标并安全返回偏置姿态")
                if plan["q"]:
                    return plan, cube, yaw
                yaw_stationary = (math.isclose(confirmed_yaw, 0., abs_tol=1e-5)
                                  if extra.get("yaw_adjust_rad") is None else
                                  math.isclose(extra["yaw_adjust_rad"], 0., abs_tol=1e-7))
                if np.linalg.norm(confirmed[:2] - self.trial_target_xy) <= 1e-6 and yaw_stationary:
                    plan["goal_xy"] = tuple(confirmed[:2])
                    return plan, confirmed, confirmed_yaw
            cube, yaw = confirmed, confirmed_yaw
        raise CenteredPlanUnreachable("方块在规划过程中仍在移动，无法使用当前路径")

    def transfer_cube(self):
        if self._middle_thumb_command_pub.get_num_connections() < 1:
            raise ResetTrackingError("电机命令话题未连接守护节点")
        cube, yaw = self.read_supported_pose()
        limits = load_limits(rospy.get_param("/leaphand_node/joint_limits_file"))
        original_raw, original_sim = self._middle_thumb_joint_feedback()
        hand = self.leap_hw
        cached = getattr(self, "_full_flow_cached_ring", None)
        full_flow = getattr(self, "_full_flow_probe_ring", False) or cached is not None
        if full_flow:
            limits = full_flow_ring_limits(limits)
        avoidance_ticks = (self.full_flow_ring_avoidance_ticks if full_flow else RING_INDEX_AVOIDANCE_TICKS)
        preparation = np.clip(self.init_pose, hand.leap_dof_lower, hand.leap_dof_upper)
        preparation_ticks = np.trunc(middle_thumb_raw_target(preparation, hand, original_raw, ()) /
                                     RAD_PER_TICK)
        preparation_ticks[:len(avoidance_ticks)] = avoidance_ticks
        for motor, tick in enumerate(preparation_ticks):
            degrees = (tick - 2048) * 360. / 4096.
            if not 0 <= tick <= 4095 or not limits[motor][0] <= degrees <= limits[motor][1]:
                raise CenteredPlanUnreachable("{} 号电机准备目标超出软件范围".format(motor))
        preparation_raw = preparation_ticks * RAD_PER_TICK
        preparation_sim = (preparation_raw - 3.14159)[self.real_to_sim_indices]
        preparation = ((preparation_ticks + .25) * RAD_PER_TICK - 3.14159)[self.real_to_sim_indices]
        self._log_action("方块复位(双指): 从实测位置=(%.1f, %.1f) mm、偏角 %.1f° 搜索目标",
                         *(cube[:2] * 1000.), yaw)
        if cached is not None:
            self._full_flow_validate_cached_start(cached, cube, original_raw, self.trial_target_xy)
            plan = cached["plan"]
            self._ring_plan_cube = np.asarray(cube, dtype=float).copy()
        else:
            plan, cube, yaw = self.plan_transfer(cube, yaw, preparation_sim, preparation_raw, limits,
                                                 preparation_sim)
        if getattr(self, "_full_flow_probe_ring", False):
            return {"plan": plan, "cube": np.asarray(cube, dtype=float).copy(),
                    "raw": original_raw.copy(), "goal_xy": self.trial_target_xy.copy()}

        if plan["q"]:
            self._log_action("方块复位(双指): 步骤 1/6，手部到准备姿态，%s",
                             "食指和中指避让" if full_flow else "食指避让、中指保持准备姿态")
            self._log_action("方块复位(双指): 避让 ID 0–%d 目标 %s°", len(avoidance_ticks) - 1,
                             ", ".join("{:.2f}".format((tick - 2048) * 360. / 4096.) for tick in avoidance_ticks))
            self._move_cube_avoiding(cube, original_raw, original_sim, preparation, limits)
            if full_flow:
                # Ring preparation changes the passive-finger pose, so a
                # previously remembered middle-reset avoidance is no longer valid.
                self._centered_return_raw = None
            observed, observed_yaw = self.read_supported_pose()
            start_raw, start_sim = self._middle_thumb_joint_feedback()
            if cached is not None:
                self._full_flow_validate_ring_after(cached, observed, start_raw, start_sim, limits)
                cube, yaw = observed, observed_yaw
            elif (not np.array_equal(np.rint(start_raw / RAD_PER_TICK), preparation_ticks) or
                    np.linalg.norm(observed[:2] - cube[:2]) > .0003 or yaw_difference(observed_yaw, yaw) > .3):
                self._log_action("方块复位(双指): 用准备后的最新方块和关节反馈更新路径")
                plan, cube, yaw = self.plan_transfer(observed, observed_yaw, start_sim, start_raw, limits,
                                                     preparation_sim)
            else:
                cube, yaw = observed, observed_yaw

        goal_xy = np.asarray(plan["goal_xy"])
        self.publish_target(goal_xy)
        if not plan["q"]:
            self._log_action("方块复位(双指): 当前方块已在目标位置=(%.1f, %.1f) mm，偏角 %.1f°",
                             *(goal_xy * 1000.), yaw)
            return
        self._log_action("方块复位(双指): 无名指＋拇指，起点=(%.1f, %.1f) mm，目标=(%.1f, %.1f) mm，"
                         "偏角 %.1f° → %.1f°，接触偏移 %.1f mm，拇指预接触 %.1f mm，最大模型误差 %.2f mm",
                         *(cube[:2] * 1000.), *(goal_xy * 1000.),
                         plan["yaw_start_deg"], plan["yaw_target_deg"], CONTACT_OFFSET_M * 1000.,
                         THUMB_PRECONTACT_GAP_M * 1000., plan["max_ik_error_mm"])

        held = {"held_sim": HELD_SIM, "held_motors": HELD_MOTORS}
        points = plan["q"]
        self._log_action("方块复位(双指): 步骤 2/6，无名指和拇指接近方块两侧")
        clearance = (None if cached is not None else
                     FingerClearance(self.grasp_commander.leap_kin.model, ring_trial=True))
        avoidance = self._cube_avoidance_planner(cube, start_raw, limits)
        extra_clear = (None if clearance is None else
                       lambda q: min(clearance.distances(q).values()) >= MIN_CLEARANCE)
        self._execute_cube_avoidance_path(
            avoidance, plan["approach_path"], start_raw, HELD_SIM, HELD_MOTORS, extra_clear)
        check_precontact = getattr(self, "_full_flow_check_precontact", None)
        if cached is not None and check_precontact is not None:
            check_precontact(cached)
        self._log_action("方块复位(双指): 步骤 3/6，无名指和拇指接触方块")
        self._middle_thumb_move(points[1], start_raw, **held)
        self._log_action("方块复位(双指): 步骤 4/6，双指调整方块位置和角度")
        for index, point in enumerate(points[2:6]):
            self._middle_thumb_move(point, start_raw, total_time=self.smooth_move_time / 4., **held,
                                    start_sim_override=None if index == 0 else points[index + 1],
                                    wait_at_end=index == 3, continue_tracking=index > 0)
        self._log_action("方块复位(双指): 步骤 5/6，无名指和拇指张开")
        self._middle_thumb_move(points[6], start_raw, **held)
        self._log_action("方块复位(双指): 步骤 6/6，无名指返回准备姿态，拇指指尖回到 "
                         "reset_hand 位置的 world −Y 50 mm，目标=(%.1f, %.1f, %.1f) mm",
                         *(plan["return_tip"] * 1000.))
        cube_end = np.array([*goal_xy, PLAN_HEIGHT_M])

        def validate_return(current, iterations):
            if not return_path_clear(clearance, current, plan["return_q"], cube_end, 0., iterations + 1,
                                     interrupt=lambda: self._check_reset_interrupt(True)):
                raise ResetTrackingError("实测关节起点下的偏置返回路径未通过碰撞检查")

        self._middle_thumb_move(plan["return_q"], start_raw,
                                validate_start=None if cached is not None else validate_return, **held)
        try:
            observed, yaw = self.read_cube()
        except CenteredPlanUnreachable as exc:
            self._log_action("方块复位(双指): 动作已结束，无法确认最终位姿：%s", exc)
        else:
            error_mm = np.linalg.norm(observed[:2] - goal_xy) * 1000.
            self._log_action("方块复位(双指): 结束位置=(%.1f, %.1f, %.1f) mm，"
                             "XY 目标偏差 %.1f mm，距最近正姿态偏角 %.1f°",
                             *(observed[:3] * 1000.), error_mm, yaw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(rospy.myargv()[1:])
    check_trial_conflicts()
    path = rospy.get_param("/leaphand_node/motor_session_dir", "")
    if not path or not Path(path).is_dir():
        raise RuntimeError("守护节点未启用电机日志记录，请检查 guarded_hand_trial.launch")
    target, _ = load_tolerance(TOLERANCE_PATH)
    player = RingThumbTrialPlayer(target)
    run_trial(ACTION, POLICY, "ring_thumb", (
        "方块目标与中指／拇指项目一致：world X={:.1f} mm，Y={:.1f} mm，偏角 {:.0f}°。".format(*target),
        "规划高度 %.1f mm，接触偏移 %.1f mm。动作开始后，无名指和拇指从两侧搬移。" %
        (PLAN_HEIGHT_M * 1000., CONTACT_OFFSET_M * 1000.),
        "搬移后无名指回准备姿态，拇指指尖回到 reset_hand 的 world −Y 50 mm。",
    ), target_topic=TARGET_TOPIC)
    return player


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, rospy.ROSException) as exc:
        print("无法启动无名指和拇指测试：{}".format(exc), file=sys.stderr)
        sys.exit(1)
