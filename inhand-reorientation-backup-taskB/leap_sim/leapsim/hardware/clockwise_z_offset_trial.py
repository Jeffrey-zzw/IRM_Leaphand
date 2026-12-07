#!/usr/bin/env python3
"""独立运行全流程的顺时针旋转，将策略的四个指尖目标沿 world +Z 抬高 5 mm。"""
import argparse
import csv
from datetime import datetime
from pathlib import Path
import select
import signal
import sys
import threading
import time

import actionlib
from actionlib_msgs.msg import GoalStatus
import numpy as np
import rosgraph
import rospy

import agent_hw
from leap_task_B.msg import RunPolicyAction, RunPolicyGoal
from reset_feedback_guard import ResetTrackingError
from worldx_reset_trial import fresh_world_cube, measure_pose


ACTION = "/clockwise_z_offset_trial/run_policy"
POLICY = "ROT_CW"
COMMAND_TOPICS = ("/leaphand_node/cmd_leap", "/leaphand_node/cmd_allegro", "/leaphand_node/cmd_ones")
CUBE_UNAVAILABLE = "没有新的 world 方块位姿，未开始旋转"


def check_command_conflicts(own_node):
    try:
        publishers, _, _ = rosgraph.Master(own_node).getSystemState()
        publishers = dict(publishers)
        conflicts = {node for topic in COMMAND_TOPICS for node in publishers.get(topic, ())}
        conflicts.discard(own_node)
    except Exception as exc:
        raise ResetTrackingError("无法检查其他手部控制节点：{}".format(exc)) from exc
    if conflicts:
        raise ResetTrackingError("请先退出其他手部控制程序：{}".format(", ".join(sorted(conflicts))))


class RotationTrialLog:
    """Record each action's camera start pose and optional operator rating."""

    def __init__(self, directory):
        directory = Path(directory).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "clockwise_rotation_results_{:%Y%m%d_%H%M%S_%f}.csv".format(datetime.now())
        self._stream = self.path.open("x", encoding="utf-8", newline="")
        self._lock = threading.Lock()
        self._writer = csv.writer(self._stream)
        self.round_number = 0
        self._last_pose = None
        self._rating = None
        try:
            self._writer.writerow(("round", "phase", "timestamp", "frame_id", "x_mm", "y_mm", "theta_deg",
                                   "manual_score"))
            self._stream.flush()
        except OSError:
            self._stream.close()
            raise
        print("顺时针旋转起点和评分记录：{}".format(self.path), flush=True)

    def _record(self, number, phase, pose, score=""):
        self._writer.writerow((number, phase, datetime.now().astimezone().isoformat(timespec="milliseconds"),
                               "world", *pose, score))
        self._stream.flush()

    def start_round(self, cube):
        pose = measure_pose(cube)
        with self._lock:
            number = self.round_number + 1
            self._record(number, "start", pose)
            self.round_number = number
            self._last_pose = pose
        print("第 {} 轮起点 world X={:.2f} mm，Y={:.2f} mm，θ={:+.2f}°。".format(number, *pose), flush=True)

    def offer_rating(self, previous_number):
        with self._lock:
            if self.round_number > previous_number:
                self._rating = (self.round_number, self._last_pose)

    def wait_for_next_round(self):
        while not rospy.is_shutdown():
            if self._rating is None:
                prompt = "\n按回车开始，或输入 q 退出："
            else:
                prompt = "\n按回车开始下一轮，输入 1 再回车标记本轮效果很好，或输入 q 退出："
            answer = input(prompt).strip().lower()
            if answer == "q":
                return False
            if answer == "1" and self._rating is not None:
                with self._lock:
                    number, pose = self._rating
                    self._record(number, "rating", pose, 1)
                    self._rating = None
                print("已将第 {} 轮标记为效果很好。".format(number), flush=True)
                continue
            if not answer:
                self._rating = None
                return True
        return False

    def close(self):
        with self._lock:
            self._stream.close()


class ClockwiseLiftPlayer(agent_hw.MultiHardwarePlayer):
    node_name = "clockwise_z_offset_trial_agent"

    def __init__(self):
        self._next_conflict_check = 0.
        self._trial_deploy_active = False
        super().__init__()

    def initialize_hardware(self):
        rospy.set_param("~require_guarded_hand", True)
        super().initialize_hardware()

    def start_action_server(self):
        self.action_name = ACTION
        directory = rospy.get_param("/leaphand_node/motor_session_dir", "") or Path.home() / "inhand_ws/logs"
        self.trial_log = RotationTrialLog(directory)
        rospy.on_shutdown(self.trial_log.close)
        super().start_action_server()

    def _check_conflicts(self, force=False):
        now = time.monotonic()
        if force or now >= self._next_conflict_check:
            check_command_conflicts(rospy.get_name())
            self._next_conflict_check = now + .5

    def _check_reset_interrupt(self, enable_preempt):
        self._check_conflicts()
        super()._check_reset_interrupt(enable_preempt)

    def execute_cb(self, goal):
        if goal.policy_name != POLICY:
            self._action_server.set_aborted(text="本测试只接受 ROT_CW")
            return
        super().execute_cb(goal)

    def _execute_cb(self, goal):
        self._check_conflicts(force=True)
        cube = fresh_world_cube(lambda: self._check_reset_interrupt(True))
        if cube is None:
            self._action_server.set_aborted(text=CUBE_UNAVAILABLE)
            return
        self.trial_log.start_round(cube)
        self._log_action("独立顺时针测试: 方块中心=(%.1f, %.1f, %.1f) mm，旋转目标指尖 world Z +%.1f mm",
                         *(1000. * np.asarray(cube[:3])), self.rot_cw_tcp_lift_mm)
        super()._execute_cb(goal)

    def _deploy_current_policy(self, recorder=None):
        original_command = self.leap_hw.command_joint_position
        self._trial_deploy_active = True

        def checked_command(commands):
            if self._trial_deploy_active:
                self._check_conflicts()
                if self.leap_hw.pub_joint.get_num_connections() < 1:
                    raise ResetTrackingError("旋转命令未连接守护驱动")
            return original_command(commands)

        self.leap_hw.command_joint_position = checked_command
        try:
            super()._deploy_current_policy(recorder)
        finally:
            self._trial_deploy_active = False
            self.leap_hw.command_joint_position = original_command

    def preempt_cb(self):
        self._trial_deploy_active = False
        super().preempt_cb()


def cancel_and_wait(client, player):
    print("正在停止旋转并按原流程复位手部，请等待。", flush=True)
    client.cancel_goal()
    try:
        completed = client.wait_for_result(rospy.Duration(30.))
    except KeyboardInterrupt:
        completed = False
    if not completed:
        print("未收到取消完成确认，正在请求释放扭矩。", file=sys.stderr, flush=True)
        _, detail = player._request_guard_release()
        print(detail, file=sys.stderr, flush=True)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(rospy.myargv()[1:])
    check_command_conflicts("/clockwise_z_offset_trial_preflight")
    player = ClockwiseLiftPlayer()
    client = actionlib.SimpleActionClient(ACTION, RunPolicyAction)
    if not client.wait_for_server(rospy.Duration(5.)):
        raise RuntimeError("顺时针测试动作服务未就绪")
    previous_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
    active = False
    try:
        print("\n已就绪：按回车开始抓取和顺时针旋转；旋转时再按回车停止并复位。", flush=True)
        print("旋转网络目标的四个指尖统一 world +Z {:.1f} mm；准备抓取和停止后的复位不加偏置。".format(
            player.rot_cw_tcp_lift_mm), flush=True)
        print("本测试不自动按方块目标角度停止。输入 q 退出。", flush=True)
        while not rospy.is_shutdown() and player.trial_log.wait_for_next_round():
            player._check_conflicts(force=True)
            previous_number = player.trial_log.round_number
            client.send_goal(RunPolicyGoal(policy_name=POLICY))
            active = True
            print("抓取／旋转运行中；按回车停止并复位，或输入 q 停止后退出。", flush=True)
            exit_after_stop = False
            while not rospy.is_shutdown():
                if client.wait_for_result(rospy.Duration(.05)):
                    active = False
                    break
                if select.select([sys.stdin], [], [], .05)[0]:
                    line = sys.stdin.readline()
                    if line == "" or line.strip().lower() == "q":
                        exit_after_stop = True
                    elif line.strip():
                        continue
                    if not cancel_and_wait(client, player):
                        return
                    active = False
                    break
            if active:
                break
            status, detail = client.get_state(), client.get_goal_status_text()
            if status == GoalStatus.PREEMPTED:
                print("旋转已停止，手部复位动作已结束。", flush=True)
                player.trial_log.offer_rating(previous_number)
            elif status == GoalStatus.ABORTED and detail == CUBE_UNAVAILABLE:
                print("{}；可调整方块后重试。".format(detail), flush=True)
            else:
                print("旋转结束，状态 {}：{}".format(status, detail), flush=True)
                if status == GoalStatus.SUCCEEDED:
                    player.trial_log.offer_rating(previous_number)
                else:
                    break
            if exit_after_stop:
                break
    except (KeyboardInterrupt, EOFError):
        if active:
            cancel_and_wait(client, player)
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        rospy.signal_shutdown("clockwise Z offset trial finished")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, rospy.ROSException) as exc:
        print("无法运行顺时针旋转测试：{}".format(exc), file=sys.stderr)
        sys.exit(1)
