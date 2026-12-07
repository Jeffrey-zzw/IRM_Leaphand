#!/usr/bin/env python3
"""Open the trial view and request one supervised two-finger object reset."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

import actionlib
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import TransformStamped
import rosnode
import rospy
from std_msgs.msg import String

from leap_hardware.cube_trial_log import CubeTrialLog
from leap_task_B.msg import RunPolicyAction, RunPolicyGoal


POLICY = "RESET_OBJECT_MIDDLE_THUMB_TEST"


def check_other_action_clients():
    active = {"/taskB_highlevel", "/test_action_client"}.intersection(rosnode.get_node_names())
    if active:
        raise RuntimeError("请先退出其他动作程序：{}".format(", ".join(sorted(active))))


def system_environment():
    env = os.environ.copy()
    for key in ("PYTHONHOME", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        env.pop(key, None)
    for key in ("PATH", "PYTHONPATH", "LD_LIBRARY_PATH"):
        if key in env:
            env[key] = ":".join(p for p in env[key].split(":") if p and "/miniconda" not in p)
    return env


def start_view(check_tolerance_mm=0., show_cube_xy=False, namespace="/", target_topic="",
               show_edge_recovery=False):
    command = ["/bin/bash", "-c", "source ~/inhand_ws/setup_ros.sh && "
               'exec roslaunch leap_hardware middle_thumb_trial_view.launch "$@"',
               "middle_thumb_trial_view", "check_tolerance_mm:={}".format(float(check_tolerance_mm)),
               "show_cube_xy:={}".format(str(show_cube_xy).lower()), "view_namespace:={}".format(namespace)]
    if target_topic:
        command.append("trial_target_topic:={}".format(target_topic))
    if show_edge_recovery:
        command.append("show_edge_recovery:=true")
    return subprocess.Popen(command, env=system_environment(), start_new_session=True)


def wait_for_recorded_end(directory, start_time, policy=None):
    if directory is None:
        return
    end_marker = "动作分支结束: " + (POLICY if policy is None else policy)
    path = directory / "events.csv"
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        try:
            with path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    if (float(row.get("unix_time_s") or 0) >= start_time and
                            row.get("event") == "action" and
                            row.get("detail", "").startswith(end_marker)):
                        return
        except (OSError, ValueError):
            pass
        time.sleep(.2)


def generate_plots(directory, number, run_label=""):
    if not directory or not directory.is_dir():
        print("没有找到本次电机日志目录，无法生成图。", flush=True)
        return
    suffix = "{}{:02d}".format(run_label, number)
    output = directory / "phase_plots_live_{}".format(suffix)
    script = Path(__file__).resolve().parents[3] / "leap_hardware/scripts/plot_motor_session.py"
    if not script.is_file():
        print("找不到绘图程序：{}".format(script), flush=True)
        return
    with (directory / "plot_live_{}.log".format(suffix)).open("w", encoding="utf-8") as log:
        subprocess.Popen(["/usr/bin/python3", str(script), str(directory),
                          "--output-dir", str(output), "--position-error-only"],
                         stdout=log, stderr=subprocess.STDOUT, env=system_environment(),
                         start_new_session=True)
    print("正在后台生成位置和跟踪误差图：{}".format(output), flush=True)


def main():
    global POLICY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centered", action="store_true", help="use opposing face centers")
    parser.add_argument("--auto-fixed-flip", action="store_true",
                        help="repeat centered reset until within 7.5 mm, then replay the fixed flip")
    args = parser.parse_args()
    if args.auto_fixed_flip:
        POLICY = "RESET_OBJECT_CENTERED_FIXED_FLIP"
    elif args.centered:
        POLICY = "RESET_OBJECT_CENTERED_TEST"
    rospy.init_node("middle_thumb_reset_test", disable_signals=True)
    check_other_action_clients()
    if not rospy.has_param("/robot_description"):
        raise RuntimeError("没有机器人模型；请先启动 existing_camera_object_check.launch")
    rospy.wait_for_service("/leap_position", timeout=5.0)
    rospy.wait_for_service("/leaphand_node/emergency_release", timeout=5.0)
    path = rospy.get_param("/leaphand_node/motor_session_dir", "")
    if not path:
        raise RuntimeError("守护节点未启用电机日志记录，请检查并重新启动")
    directory = Path(path)
    rospy.set_param("/leaphand_node/plot_position_error_only", True)
    client = actionlib.SimpleActionClient("run_policy", RunPolicyAction)
    if not client.wait_for_server(rospy.Duration(5)):
        raise RuntimeError("没有可用的 agent_hw.py 动作服务，请先启动执行器")
    rospy.Subscriber("/hand_action_detail", String,
                     lambda msg: print("[动作] {}".format(msg.data), flush=True), queue_size=20)
    view = start_view(7.5 if args.auto_fixed_flip else 0.)
    in_progress = False
    interrupted = False
    cube_trials = None
    try:
        cube_trials = CubeTrialLog(directory, "middle_thumb_cube_positions", rospy, TransformStamped)
        print("\nRViz 正在打开；确认方块、四指和目标圈显示正常。", flush=True)
        if args.centered or args.auto_fixed_flip:
            print("先回到 reset_hand 姿态，再让食指和无名指进入固定避让姿态。", flush=True)
            print("开始前识别一次方块；动作中不因相机丢失而停止。", flush=True)
            print("双指移动方块，并尝试将 Z 轴角调整到最近的正方向。", flush=True)
            if args.auto_fixed_flip:
                print("复位后检查方块中心是否在检查点 7.5 mm 内；否则继续复位。", flush=True)
                print("进入容差后播放固定翻转轨迹，然后执行 reset_hand。", flush=True)
        else:
            print("食指、无名指保持启动时的目标；正常完成后中指和拇指回到起始姿态。", flush=True)
        print("动作过程中观察机械手，并保持能够随时断电。", flush=True)
        prompt = "按回车开始复位并翻转" if args.auto_fixed_flip else "按回车开始一次复位"
        while cube_trials.wait_for_next_round(prompt):
            if view.poll() is not None:
                raise RuntimeError("RViz 已退出，测试未启动")
            check_other_action_clients()
            if not cube_trials.start_round():
                continue
            started = time.time()
            print("开始双指复位并按需翻转，请观察实际动作。" if args.auto_fixed_flip else
                  "开始双指复位，请观察实际动作。", flush=True)
            client.send_goal(RunPolicyGoal(policy_name=POLICY))
            in_progress = True
            next_guard_check = time.monotonic()
            while not client.wait_for_result(rospy.Duration(.2)):
                if rospy.is_shutdown():
                    raise KeyboardInterrupt
                if view.poll() is not None:
                    print("RViz 已退出，正在取消动作。", flush=True)
                    client.cancel_goal()
                    break
                if time.monotonic() >= next_guard_check:
                    next_guard_check = time.monotonic() + 1.0
                    if "/leaphand_node" not in rosnode.get_node_names():
                        print("驱动已停止，请查看电机扭矩释放结果。", flush=True)
                        client.cancel_goal()
                        break
            in_progress = False
            result = client.get_state()
            if result == GoalStatus.SUCCEEDED:
                cube_trials.finish_round()
                if args.auto_fixed_flip:
                    print("固定翻转和 reset_hand 已完成。", flush=True)
                else:
                    print("动作结束：手已返回准备姿态；方块是否对位请查看位姿日志。" if args.centered else
                          "动作完成：中指、拇指已返回开始姿态；手仍由驱动保持。", flush=True)
            else:
                cube_trials.abort_round("motion_failed")
                reason = client.get_goal_status_text()
                if "方块当前不可见" in reason:
                    print("开始前没有识别到方块，未发送动作；请调整方块视野后重试。", flush=True)
                    continue
                if "未发送电机目标" in reason or "双指动作未执行" in reason:
                    print("动作已拒绝：{}；电机仍由驱动保持。".format(reason), flush=True)
                else:
                    print("动作未完成：{}；请查看执行器与驱动终端的扭矩释放结果。".format(reason), flush=True)
            wait_for_recorded_end(directory, started)
            generate_plots(directory, cube_trials.round_number)
            if result != GoalStatus.SUCCEEDED:
                break
    except (KeyboardInterrupt, EOFError):
        interrupted = True
        if in_progress:
            print("正在取消动作并请求释放扭矩；请查看驱动终端的释放确认。", flush=True)
            client.cancel_goal()
            client.wait_for_result(rospy.Duration(5))
            if client.get_state() not in (GoalStatus.PREEMPTED, GoalStatus.ABORTED):
                print("未收到取消确认，请立即断开电机电源。", flush=True)
            time.sleep(1.2)
            generate_plots(directory, cube_trials.round_number)
    finally:
        if cube_trials is not None:
            cube_trials.abort_round("interrupted" if interrupted else "motion_failed")
            cube_trials.close()
        view.terminate()
        try:
            view.wait(timeout=5)
        except subprocess.TimeoutExpired:
            view.kill()
        rospy.signal_shutdown("two-finger trial client finished")
    print("测试窗口已关闭；如需释放电机，请停止 guarded_hand_trial.launch 并查看释放结果。", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, rospy.ROSException) as exc:
        print("无法启动双指测试：{}".format(exc), file=sys.stderr)
        sys.exit(1)
