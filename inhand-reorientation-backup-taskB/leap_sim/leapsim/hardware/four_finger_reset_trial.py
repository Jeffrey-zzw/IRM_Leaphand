#!/usr/bin/env python3
"""Run one supervised, guarded four-finger reset on the real LEAP hand."""
import argparse
import csv
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import rospy
from scipy.spatial.transform import Rotation

from four_finger_reset_planner import FIXED_OFFSET_PAIRS_MM, SEGMENTS, FourFingerResetPlanner
from leap_hardware.guarded_ft import load_limits
from leap_task_B.taskB_utils import get_z_up_rotation
from middle_thumb_trial import CenteredPlanUnreachable, RAD_PER_TICK
from reset_feedback_guard import ResetTrackingError
from worldx_reset_trial import (TOLERANCE_PATH, TrialPlayer, check_trial_conflicts,
                                fresh_world_cube, load_tolerance, measure_pose, run_trial)


ACTION = "/four_finger_reset_trial/run_policy"
POLICY = "RESET_OBJECT_FOUR_FINGER_TEST"
TARGET_TOPIC = "/four_finger_reset_trial_view/trial_target_xy"
RESULT_FIELDS = ("offset_source", "index_x_mm", "index_y_mm", "index_z_mm",
                 "ring_x_mm", "ring_y_mm", "ring_z_mm", "thumb_side_world", "max_follow_error_mm")


def cube_moved(previous, current):
    if np.linalg.norm(current[:3] - previous[:3]) > .001:
        return True
    yaw_difference = abs((measure_pose(current)[2] - measure_pose(previous)[2] + 45.) % 90. - 45.)
    up = [get_z_up_rotation(Rotation.from_quat(cube[3:]).as_matrix())[:, 2]
          for cube in (previous, current)]
    return yaw_difference > 1. or np.dot(up[0], up[1]) < np.cos(np.deg2rad(1.))


class FourFingerTrialPlayer(TrialPlayer):
    node_name = "four_finger_reset_trial_agent"
    load_policy_checkpoints = False
    trial_action = ACTION
    trial_policy = POLICY
    trial_topic = TARGET_TOPIC
    centered_trial_policies = TrialPlayer.centered_trial_policies + (POLICY,)

    def __init__(self, target, tolerance_faces):
        self.follow_result = dict.fromkeys(RESULT_FIELDS, "")
        super().__init__(target, tolerance_faces)

    def initialize_hardware(self):
        rospy.set_param("~require_guarded_hand", True)
        if not rospy.has_param("~reset_settle_timeout"):
            rospy.set_param("~reset_settle_timeout", 3.)
        super().initialize_hardware()
        self.follow_planner = FourFingerResetPlanner(self.grasp_commander, self.leap_hw)

    def execute_cb(self, goal):
        self.follow_result = dict.fromkeys(RESULT_FIELDS, "")
        super().execute_cb(goal)

    def _execute_cb(self, goal):
        self.current_policy_name = goal.policy_name
        self._log_action("动作开始: %s - 四指跟随复位测试", POLICY)
        try:
            self._run_follow_reset()
        except CenteredPlanUnreachable:
            self._log_action("动作分支结束: %s，未完成试验", POLICY)
            raise
        self._log_action("动作分支结束: %s，正在报告动作结果", POLICY)
        self._action_server.set_succeeded(self._action_result)

    def _interrupt(self):
        self._check_reset_interrupt(True)

    def _read_cube(self):
        cube = fresh_world_cube(self._interrupt)
        self._interrupt()
        if cube is None:
            raise CenteredPlanUnreachable("相机未收到新的 world 方块位姿")
        return np.asarray(cube)

    def _follow_progress(self, text):
        self._log_action("方块复位(四指): %s", text)

    def _confirmed_plan(self, cube, start, home, previous=None):
        planner = self.follow_planner
        if previous is not None and not cube_moved(previous.cube, cube):
            points = previous.points.copy()
            points[0] = start
            refreshed = replace(previous, points=points, cube=cube)
            error = planner.check(refreshed, self.reset_cube_z, interrupt=self._interrupt)
            if error is not None:
                return replace(refreshed, max_error_m=error)
        for _ in range(2):
            try:
                plan = planner.plan(cube, self._centered_goal_xy(), start, home, self.reset_cube_z,
                                    self.thumb_precontact_gap_mm / 1000., interrupt=self._interrupt,
                                    progress=self._follow_progress)
            except CenteredPlanUnreachable:
                observed = self._read_cube()
                if not cube_moved(cube, observed):
                    raise
                cube = observed
                self._follow_progress("方块位置已变化，使用最新位姿重新规划")
                continue
            observed = self._read_cube()
            if not cube_moved(cube, observed):
                refreshed = replace(plan, cube=observed)
                error = planner.check(refreshed, self.reset_cube_z, interrupt=self._interrupt)
                if error is not None:
                    return replace(refreshed, max_error_m=error)
            cube = observed
            self._follow_progress("用最新的方块位姿重新规划")
        raise CenteredPlanUnreachable("方块位姿在规划期间变化，未能确认四指路径")

    def _run_follow_reset(self):
        if self._middle_thumb_command_pub.get_num_connections() < 1:
            raise ResetTrackingError("电机命令话题未连接守护节点")
        cube = self._read_cube()
        self.trial_start_pose = measure_pose(cube)
        self.reset_feedback.snapshot()
        original_raw, _ = self._middle_thumb_joint_feedback()
        planner, hand = self.follow_planner, self.leap_hw
        planner.set_motor_limits(load_limits(rospy.get_param("/leaphand_node/joint_limits_file")), original_raw)
        canonical = np.clip(self.init_pose, hand.leap_dof_lower, hand.leap_dof_upper)
        ticks = planner.command_ticks(canonical)
        if ticks is None:
            raise CenteredPlanUnreachable("reset_hand 的准备姿态超出驱动软件关节范围")
        home = planner.decode_ticks(ticks + .25)
        plan = self._confirmed_plan(cube, planner.decode_ticks(ticks), home)

        self.reset_feedback.snapshot()
        start_raw, start_sim = self._middle_thumb_joint_feedback()
        moving = {"held_sim": (), "held_motors": ()}
        if not np.array_equal(np.rint(start_raw / RAD_PER_TICK), ticks):
            self._log_action("方块复位(四指): 步骤 1/%d，四指移动到 reset_hand 准备姿态", len(SEGMENTS) + 1)
            preparation = planner.plan_approach(plan.cube, start_sim, home, self._interrupt)
            if preparation is None:
                raise CenteredPlanUnreachable("当前手姿到 reset_hand 未找到避开方块的路径")
            self._execute_cube_avoidance_path(planner.cube_avoidance(plan.cube, self._interrupt),
                                              preparation, start_raw,
                                              extra_clear=planner.following_clear(plan.cube))
            cube = self._read_cube()
            start_raw, start_sim = self._middle_thumb_joint_feedback()
        else:
            cube = plan.cube
        plan = self._confirmed_plan(cube, start_sim, home, previous=plan)
        self.trial_start_pose = measure_pose(plan.cube)
        self.disabled_fingers.clear()
        self.follow_result = dict(zip(RESULT_FIELDS, (plan.source, *plan.offsets_mm[0], *plan.offsets_mm[1],
                                                       plan.side, plan.max_error_m * 1000.)))
        label = "固定偏置" if plan.source == "fixed" else "搜索偏置"
        self._log_action("方块复位(四指): 采用%s，食指 %s mm、无名指 %s mm，拇指 %s，最大跟随误差 %.2f mm",
                         label, *plan.offsets_mm, plan.side, plan.max_error_m * 1000.)

        for segment, phase in enumerate(SEGMENTS):
            self._log_action("方块复位(四指): 步骤 %d/%d，%s", segment + 2, len(SEGMENTS) + 1, phase)

            if segment == 0:
                self._execute_cube_avoidance_path(
                    planner.cube_avoidance(plan.cube, self._interrupt),
                    plan.approach_path or (plan.points[1],), start_raw,
                    extra_clear=planner.following_clear(plan.cube))
                continue

            def validate_motion(current, iterations):
                if planner.check_segment(plan, segment, self.reset_cube_z, start=current,
                                         iterations=iterations, track=False, interrupt=self._interrupt) is None:
                    raise ResetTrackingError(f"实测关节起点下的{phase}段未通过间隙和关节范围检查")

            duration = self.smooth_move_time / 4. if 2 <= segment <= 5 else self.smooth_move_time
            self._middle_thumb_move(plan.points[segment + 1], start_raw, total_time=duration,
                                    validate_start=validate_motion, **moving)
        self._report_centered_end(plan, self._centered_goal_xy())


def main():
    parser = argparse.ArgumentParser(description="独立实机四指复位测试，固定偏置优先")
    parser.parse_args(rospy.myargv()[1:])
    check_trial_conflicts()
    player = FourFingerTrialPlayer(*load_tolerance(TOLERANCE_PATH))
    directory = Path(rospy.get_param("/leaphand_node/motor_session_dir", "") or
                     Path.home() / "inhand_ws/logs")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "four_finger_reset_results_{:%Y%m%d_%H%M%S_%f}.csv".format(datetime.now())
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("round", "timestamp", "start_x_mm", "start_y_mm", "start_theta_deg",
                         "end_x_mm", "end_y_mm", "end_theta_deg", "result", "detail", *RESULT_FIELDS))
        stream.flush()

        def report(number, status, reason, rejected):
            player.report_result(writer, number, status, reason, rejected, contact_settings=player.follow_result)
            stream.flush()

        run_trial(ACTION, POLICY, "four_finger", (
            "四指都从 reset_hand 开始，松开后回到 reset_hand。",
            "优先试 {} 组固定偏置，再搜索给定的 XYZ 范围。".format(len(FIXED_OFFSET_PAIRS_MM)),
            "各轮偏置、起止位姿和结果将写入 {}。".format(path),
        ), target_topic=TARGET_TOPIC, report_result=report)
    return player


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, rospy.ROSException) as exc:
        print("无法启动四指复位测试：{}".format(exc), file=sys.stderr)
        sys.exit(1)
