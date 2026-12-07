#!/usr/bin/env python3
"""Run an isolated centered-reset test with a conditional world-X approach."""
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
from geometry_msgs.msg import PointStamped, TransformStamped
import rosnode
import rospy

import agent_hw
from leap_hardware.cube_trial_log import CUBE_POSE_TIMEOUT
from leap_task_B.msg import RunPolicyAction, RunPolicyGoal
from middle_thumb_trial import CENTER_TIP_OFFSET, CenteredPlanUnreachable
from middle_thumb_reset_test import generate_plots, start_view, wait_for_recorded_end
from worldx_reset_trial_planner import centered_plan, cube_edge_yaw_deg


ACTION = "/worldx_reset_trial/run_policy"
POLICY = "RESET_OBJECT_CENTERED_TEST"
PLAN_REJECTION_STATUS_PREFIX = "规划拒绝："
TARGET_TOPIC = "/worldx_reset_trial_view/trial_target_xy"
TOLERANCE_PATH = Path(__file__).resolve().with_name("worldx_reset_tolerance.json")


def load_tolerance(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        target = tuple(float(data["reset_target"][key]) for key in ("x_mm", "y_mm", "theta_deg"))
        faces = tuple(tuple(map(float, row)) for row in data["halfspaces_abcd"])
        if (data["frame_id"] != "world" or not all(map(math.isfinite, target)) or target[2] != 0.
                or not faces or any(len(row) != 4 or not all(map(math.isfinite, row)) or row[3] <= 0
                                    for row in faces)):
            raise ValueError("需要 world 系目标（折叠偏航 0°）和有效的容差边界")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuntimeError("无法加载复位容差 {}：{}".format(path, exc)) from exc
    return target, faces


def measure_pose(cube):
    if not all(map(math.isfinite, cube)) or math.hypot(*cube[3:]) < 1e-6:
        raise ValueError("方块位姿无效")
    return cube[0] * 1000., cube[1] * 1000., cube_edge_yaw_deg(cube[3:])


def inside_tolerance(pose, target, faces):
    dx, dy, dtheta = (value - origin for value, origin in zip(pose, target))
    return all(a * dx + b * dy + c * dtheta <= d + 1e-9 for a, b, c, d in faces)


def fresh_world_cube(interrupt=None):
    after = rospy.Time.now()
    deadline = time.monotonic() + CUBE_POSE_TIMEOUT
    while not rospy.is_shutdown():
        if interrupt is not None:
            interrupt()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            timeout = min(remaining, .2) if interrupt is not None else remaining
            msg = rospy.wait_for_message("/object_transform", TransformStamped, timeout=timeout)
        except rospy.ROSException:
            if interrupt is None:
                return None
            continue
        stamp = msg.header.stamp
        if (msg.header.frame_id.lstrip("/") != "world" or stamp.is_zero() or stamp < after or
                not -.1 <= (rospy.Time.now() - stamp).to_sec() <= .5):
            continue
        p, q = msg.transform.translation, msg.transform.rotation
        try:
            cube = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
            measure_pose(cube)
            return cube
        except ValueError:
            continue
    return None


def fresh_world_pose():
    cube = fresh_world_cube()
    return measure_pose(cube) if cube is not None else None


class TrialPlayer(agent_hw.MultiHardwarePlayer):
    plan_rejection_status_prefix = PLAN_REJECTION_STATUS_PREFIX
    trial_action = ACTION
    trial_policy = POLICY
    trial_topic = TARGET_TOPIC

    def __init__(self, target, tolerance_faces):
        self.trial_target = target
        self.tolerance_faces = tolerance_faces
        self.trial_start_pose = self.trial_end_pose = None
        super().__init__()

    def start_action_server(self):
        self.action_name = self.trial_action
        self.trial_target_pub = rospy.Publisher(self.trial_topic, PointStamped, queue_size=1, latch=True)
        marker = PointStamped()
        marker.header.frame_id = "world"
        marker.header.stamp = rospy.Time.now()
        marker.point.x, marker.point.y = self._centered_goal_xy()
        marker.point.z = self.reset_cube_z
        self.trial_target_pub.publish(marker)
        super().start_action_server()

    def execute_cb(self, goal):
        if goal.policy_name != self.trial_policy:
            self._action_server.set_aborted(text="独立测试只接受 {}".format(self.trial_policy))
            return
        self.trial_start_pose = self.trial_end_pose = None
        super().execute_cb(goal)

    def _centered_goal_xy(self):
        return [value / 1000. for value in self.trial_target[:2]]

    def _middle_thumb_trial_start(self):
        cube, raw, sim = super()._middle_thumb_trial_start()
        try:
            self.trial_start_pose = measure_pose(cube)
        except ValueError as exc:
            raise CenteredPlanUnreachable(str(exc)) from exc
        return cube, raw, sim

    def _report_centered_end(self, plan, goal_xy):
        self.trial_end_pose = fresh_world_pose()

    def report_result(self, writer, number, status, reason, rejected, *, contact_settings):
        if status == GoalStatus.SUCCEEDED:
            if self.trial_end_pose is None:
                result, label = "end_pose_unavailable", "相机没有有效终点，结果未判定"
            elif inside_tolerance(self.trial_end_pose, self.trial_target, self.tolerance_faces):
                result, label = "passed", "复位成功，终点在容差内"
            else:
                result, label = "outside_tolerance", "复位未达标，终点在容差外"
            endpoint = ""
            if self.trial_end_pose is not None:
                endpoint = "，实测终点 X={:.2f} mm，Y={:.2f} mm，θ={:+.2f}°".format(*self.trial_end_pose)
            print("第 {} 轮 {}{}。".format(number, label, endpoint), flush=True)
        elif rejected:
            result = "planning_rejected"
        elif status == GoalStatus.PREEMPTED:
            result = "interrupted"
        else:
            result = "action_failed"
        writer.writerow((number, datetime.now().astimezone().isoformat(timespec="milliseconds"),
                         *(self.trial_start_pose or ("", "", "")),
                         *(self.trial_end_pose or ("", "", "")), result, reason, *contact_settings.values()))

    def _log_action(self, message, *args):
        if message == "方块复位(双指): 优先较近侧；顺时针偏转超过 5° 时只尝试 Y 侧":
            message = "方块复位(双指): X/Y 侧按接近距离依次尝试"
        elif message == "方块复位(双指): 拇指接触前总偏移 %.1f mm":
            message = "方块复位(双指): 常规拇指面法线偏移 %.1f mm"
        return super()._log_action(message, *args)


def check_trial_conflicts():
    try:
        nodes = set(rosnode.get_node_names())
    except rosnode.ROSNodeIOException as exc:
        raise RuntimeError("无法连接 ROS；请先启动相机、方块识别和 guarded_hand_trial.launch") from exc
    conflict = nodes.intersection({"/hardware_agent_node", "/taskB_highlevel",
                                   "/worldx_reset_trial_agent", "/ring_thumb_reset_trial_agent",
                                   "/edge_recovery_trial_agent", "/four_finger_reset_trial_agent"})
    if conflict:
        raise RuntimeError("请先退出正在运行的上位机或同一测试节点：{}".format(", ".join(sorted(conflict))))


def run_trial(action, policy, name, ready_messages, target_topic="", show_edge_recovery=False, *,
              report_result=None):
    client = actionlib.SimpleActionClient(action, RunPolicyAction)
    if not client.wait_for_server(rospy.Duration(5.0)):
        raise RuntimeError("独立复位动作服务未就绪")
    log_path = rospy.get_param("/leaphand_node/motor_session_dir", "")
    directory = Path(log_path) if log_path else None
    run_label = "{}_{:%Y%m%d_%H%M%S_%f}_".format(name, datetime.now())

    def plot_attempt(number, started):
        wait_for_recorded_end(directory, started, policy=policy)
        try:
            generate_plots(directory, number, run_label=run_label)
        except OSError as exc:
            rospy.logwarn("无法启动位置和跟踪误差绘图：%s", exc)

    view = start_view(show_cube_xy=True, namespace=name + "_reset_trial_view", target_topic=target_topic,
                      show_edge_recovery=show_edge_recovery)
    rospy.on_shutdown(view.terminate)
    # Let Ctrl+C interrupt input or cancel the action before ROS shuts down.
    previous_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
    in_progress = False
    number = 0
    try:
        view_detail = "边缘恢复范围" if show_edge_recovery else "试验目标"
        print("\nRViz 正在打开，显示识别到的方块 X/Y（mm）和{}。".format(view_detail), flush=True)
        for message in ready_messages:
            print(message, flush=True)
        while not rospy.is_shutdown():
            answer = input("\n按回车执行一次复位，输入 q 退出：").strip().lower()
            if answer == "q":
                break
            if answer:
                continue
            number += 1
            started = time.time()
            client.send_goal(RunPolicyGoal(policy_name=policy))
            in_progress = True
            while not rospy.is_shutdown() and not client.wait_for_result(rospy.Duration(.2)):
                pass
            in_progress = False
            status = client.get_state()
            reason = client.get_goal_status_text()
            rejected = status == GoalStatus.ABORTED and reason.startswith(PLAN_REJECTION_STATUS_PREFIX)
            if status == GoalStatus.SUCCEEDED:
                if report_result is None:
                    print("复位动作已完成；请结合相机或 RViz 检查方块。", flush=True)
            elif rejected:
                detail = reason[len(PLAN_REJECTION_STATUS_PREFIX):]
                print("本轮已拒绝：{}。调整方块后可按回车再试。".format(detail), flush=True)
            else:
                print("复位未完成：{}；请查看执行器和驱动日志。".format(reason), flush=True)
            if report_result is not None:
                report_result(number, status, reason, rejected)
            plot_attempt(number, started)
            if status != GoalStatus.SUCCEEDED and not rejected:
                break
    except (KeyboardInterrupt, EOFError):
        if in_progress:
            client.cancel_goal()
            if not client.wait_for_result(rospy.Duration(5.0)):
                print("未收到取消确认，请检查驱动及扭矩释放情况。", file=sys.stderr, flush=True)
            if report_result is not None:
                report_result(number, GoalStatus.PREEMPTED, "用户取消动作", False)
            plot_attempt(number, started)
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        rospy.signal_shutdown("independent reset test finished")
        try:
            view.wait(timeout=25)
        except subprocess.TimeoutExpired:
            view.kill()
            view.wait()


def main():
    parser = argparse.ArgumentParser(description="独立测试一次或多次双指复位")
    parser.add_argument("--world-x-offset-mm", type=float, default=27.0,
                        help="顺时针偏转超过 5° 且选 X 侧时，接触面中心沿 world -X 的总偏移（毫米）")
    for finger, label, default in (("middle", "中指", 1.), ("thumb", "拇指", 0.)):
        parser.add_argument(f"--{finger}-contact-margin-mm", type=float, default=default,
                            help=f"闭合和搬移时{label}沿方块面法线向内的距离（毫米），默认 {default:g}")
        parser.add_argument(f"--{finger}-contact-offset-mm", type=float, nargs=3, metavar=("X", "Y", "Z"),
                            default=(0., 0., 0.), help=f"闭合和搬移时{label}的 world XYZ 偏置（毫米）")
    args = parser.parse_args(rospy.myargv()[1:])
    if not math.isfinite(args.world_x_offset_mm) or args.world_x_offset_mm < 0:
        parser.error("--world-x-offset-mm 必须是非负的有限数值")
    contact_settings = {}
    for finger in ("middle", "thumb"):
        margin = getattr(args, f"{finger}_contact_margin_mm")
        offset = getattr(args, f"{finger}_contact_offset_mm")
        if not 0 <= margin < CENTER_TIP_OFFSET * 1000.:
            parser.error(f"--{finger}-contact-margin-mm 须为非负有限数值且小于 {CENTER_TIP_OFFSET * 1000.:g} mm")
        if not all(map(math.isfinite, offset)):
            parser.error(f"--{finger}-contact-offset-mm 的 X、Y、Z 须为有限数值")
        contact_settings[f"{finger}_contact_margin_mm"] = margin
        contact_settings.update((f"{finger}_contact_offset_{axis}_mm", value) for axis, value in zip("xyz", offset))

    target, tolerance_faces = load_tolerance(TOLERANCE_PATH)
    check_trial_conflicts()

    def trial_plan(*plan_args, **plan_kwargs):
        plan = centered_plan(*plan_args, world_x_precontact_offset=args.world_x_offset_mm / 1000.,
                             middle_contact_margin=args.middle_contact_margin_mm / 1000.,
                             thumb_contact_margin=args.thumb_contact_margin_mm / 1000.,
                             middle_contact_offset=tuple(value / 1000. for value in args.middle_contact_offset_mm),
                             thumb_contact_offset=tuple(value / 1000. for value in args.thumb_contact_offset_mm),
                             **plan_kwargs)
        if plan and isinstance(plan, dict):
            if plan["clockwise_over_five"] and plan["thumb_side_world"] == "-X":
                rospy.loginfo("测试接近目标: 顺时针偏转超过 5°、X 侧，接触面中心沿 world -X %.1f mm",
                              args.world_x_offset_mm)
            else:
                gap = plan_kwargs.get("thumb_precontact_gap")
                if gap is None:
                    gap = .0175
                rospy.loginfo("测试接近目标: %s 侧，沿原接触面法线偏移 %.1f mm",
                              plan["thumb_side_world"], 1000. * float(gap))
        return plan

    agent_hw.centered_plan = trial_plan
    player = TrialPlayer(target, tolerance_faces)
    directory = Path(rospy.get_param("/leaphand_node/motor_session_dir", "") or
                     Path.home() / "inhand_ws/logs")
    directory.mkdir(parents=True, exist_ok=True)
    log_file = directory / "worldx_reset_results_{:%Y%m%d_%H%M%S_%f}.csv".format(datetime.now())
    with log_file.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("round", "timestamp", "start_x_mm", "start_y_mm", "start_theta_deg",
                         "end_x_mm", "end_y_mm", "end_theta_deg", "result", "detail", *contact_settings))
        stream.flush()

        def report_result(number, status, reason, rejected):
            player.report_result(writer, number, status, reason, rejected, contact_settings=contact_settings)
            stream.flush()

        run_trial(ACTION, POLICY, "worldx", (
            "独立复位测试已就绪：顺时针超过 5° 且选中 X 侧时，world -X 偏移 %.1f mm。" %
            args.world_x_offset_mm,
            "复位目标 X={:.2f} mm，Y={:.2f} mm，θ={:.0f}°。按复位后的相机位姿判断三维容差。".format(*target),
            "接触余量为中指 {:g} mm、拇指 {:g} mm。".format(args.middle_contact_margin_mm,
                                                          args.thumb_contact_margin_mm),
            "世界 XYZ 接触偏置为中指 {} mm、拇指 {} mm。".format(tuple(args.middle_contact_offset_mm),
                                                               tuple(args.thumb_contact_offset_mm)),
            "双指动作规划高度 %.1f mm，指尖 IK 误差上限 2 mm。" %
            (player.reset_cube_z * 1000.),
            "各轮起点、终点和结果将写入 {}。".format(log_file),
        ), target_topic=TARGET_TOPIC, report_result=report_result)
    # Keep an explicit reference until shutdown completes.
    return player


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, rospy.ROSException) as exc:
        print("无法启动独立复位测试：{}".format(exc), file=sys.stderr)
        sys.exit(1)
