#!/usr/bin/env python3
"""Replay a recorded policy trajectory through the guarded hand driver."""

import argparse
import copy
import csv
from datetime import datetime
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import FT_sine_test as base


IDS = (1, 5, 9)
THUMB_IDS = (12, 13, 14, 15)
FINGERTIP_OFFSET_DEFAULTS = {
    "index_x_mm": 0., "index_y_mm": 5., "index_z_mm": 0.,
    "ring_x_mm": 0., "ring_y_mm": -10., "ring_z_mm": 0.,
    "thumb_x_mm": 0., "thumb_y_mm": 0., "thumb_z_mm": 0.,
}
START_TOLERANCE_DEG = 8.0
DEFAULT_START_SPEED_DEG_S = 50.0
DEFAULT_TRAJECTORY = Path(__file__).resolve().parent / "trajectories/flip_20261125_164204_id1_5_9.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "logs/flip_replay_tests"


def load_trajectory(path):
    """Load actual broadcast ticks and offsets; never interpolate target positions."""
    path = Path(path).expanduser()
    metadata_path = path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    ids = metadata.get("motor_ids")
    if (not isinstance(ids, list) or not ids or len(ids) != len(set(ids)) or
            any(isinstance(i, bool) or not isinstance(i, int) or i not in range(16) for i in ids)):
        raise ValueError("轨迹元数据中的电机 ID 必须是不重复的 0–15")
    frames = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            t = float(row["relative_s"])
            targets = {i: int(row["id{}_target_ticks".format(i)]) for i in ids}
            if (not math.isfinite(t) or t < 0 or any(not 0 <= tick <= 4095 for tick in targets.values()) or
                    (frames and t <= frames[-1]["relative_s"])):
                raise ValueError("轨迹时间或目标编码器值无效")
            frames.append({"relative_s": t, "targets": targets})
    if (len(frames) < 2 or abs(frames[0]["relative_s"]) > 1e-6 or
            len(frames) != int(metadata["frame_count"]) or
            abs(frames[-1]["relative_s"] - float(metadata["duration_s"])) > 1e-6):
        raise ValueError("轨迹帧数、起止时间与元数据不一致")
    initial = {i: int(metadata["initial_feedback"][str(i)]["position_ticks"]) for i in ids}
    if any(not 0 <= value <= 4095 for value in initial.values()):
        raise ValueError("记录的初始位置不是有效单圈编码器值")
    return frames, metadata, initial


def replay_frames(frames, config, tail_seconds, send, refresh, event, start_mono, *, replay_speed=1.0):
    """Send each original target at the requested rate and record the send time."""
    label = "补偿目标" if config.get("fingertip_offset_compensation") else "原始目标"
    event(label + "重放开始")
    begin = time.monotonic()
    config["replay_start_elapsed_s"] = begin - start_mono
    config["replay_end_elapsed_s"] = config["replay_start_elapsed_s"]
    timing = []
    config["timing_rows"] = timing
    planned_times = [frame["relative_s"] / replay_speed for frame in frames]
    print("开始重放：{} 帧，{:g} 倍速，计划 {:.3f} 秒。".format(
        len(frames), replay_speed, planned_times[-1]), flush=True)
    try:
        for index, (frame, planned_s) in enumerate(zip(frames, planned_times)):
            deadline = begin + planned_s
            remaining = deadline - time.monotonic()
            # Long gaps still need feedback so the driver's freshness check
            # does not reject the next recorded command.
            while remaining > 0.25:
                time.sleep(min(0.15, remaining - 0.1))
                refresh()
                remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            ticks = [frame["targets"].get(i, 2048) for i in range(16)]
            send_start = time.monotonic()
            send(ticks)
            send_end = time.monotonic()
            row = {"frame": index, "planned_s": planned_s,
                   "send_start_s": send_start - begin, "send_end_s": send_end - begin,
                   "late_ms": (send_start - deadline) * 1000}
            row.update({"id{}_ticks".format(i): ticks[i] for i in config["ids"]})
            timing.append(row)
            # Some source frames are only a few milliseconds apart. Avoid an
            # all-motor read between them; refresh feedback in longer gaps.
            next_deadline = (begin + planned_times[index + 1] if index + 1 < len(planned_times)
                             else None)
            if next_deadline is None or next_deadline - time.monotonic() >= 0.025:
                refresh()

        event(label + ("重放结束，继续保持最后目标" if tail_seconds > 0 else "重放结束"))
        if tail_seconds > 0:
            print("轨迹目标已发送；保持最后目标 {:g} 秒以观察跟踪。".format(tail_seconds), flush=True)
            last_targets = [frames[-1]["targets"].get(i, 2048) for i in range(16)]
            tail_begin = time.monotonic()
            count = 0
            while time.monotonic() - tail_begin < tail_seconds:
                send(last_targets)
                refresh()
                count = base.wait_next_deadline(tail_begin, count, .05)
    finally:
        config["replay_end_elapsed_s"] = time.monotonic() - start_mono
        if tail_seconds > 0:
            event("动作重放及末端保持结束")


def write_timing(path, rows, ids):
    fields = (["frame", "planned_s", "send_start_s", "send_end_s", "late_ms"] +
              ["id{}_ticks".format(i) for i in ids])
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def apply_thumb_hold(frames, start_ticks, held):
    for motor_id, tick in held.items():
        start_ticks[motor_id] = tick
        for frame in frames:
            frame["targets"][motor_id] = tick


def resolve_fingertip_offsets(args):
    specified = {name: getattr(args, name, None) for name in FINGERTIP_OFFSET_DEFAULTS}
    if all(value is None for value in specified.values()):
        return {}
    use_index_ring_defaults = any(value is not None for name, value in specified.items()
                                  if not name.startswith("thumb_"))
    defaults = FINGERTIP_OFFSET_DEFAULTS if use_index_ring_defaults else {}
    return {name: defaults.get(name, 0.) if value is None else value for name, value in specified.items()}


def run_test(args, *, guarded=False):
    for key in ("start_speed_deg_s", "reset_move_time", "replay_speed"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("--{} 须为有限正数".format(key.replace("_", "-")))
    offsets = resolve_fingertip_offsets(args)
    if offsets:
        if not all(math.isfinite(value) for value in offsets.values()):
            raise ValueError("指尖补偿值必须是有限数值")
        if args.hold_thumb and any(offsets[name] for name in ("thumb_x_mm", "thumb_y_mm", "thumb_z_mm")):
            raise ValueError("拇指偏置与 --hold-thumb 冲突，请移除 --hold-thumb 来回放偏置后的拇指目标")
        offset_options = ["--{}={}".format(name.replace("_", "-"), value) for name, value in offsets.items()]
        helper = Path(__file__).resolve().with_name("FT_fingertip_offset.py")
        setup = Path.home() / "inhand_ws/setup_rlgpu.sh"
        interpreter = Path.home() / "miniconda3/envs/rlgpu/bin/python"
        source = args.trajectory.expanduser().resolve()
        if guarded:
            import rospy

            limits_file = guarded_limits_path(rospy)
        else:
            limits_file = args.limits
        with tempfile.TemporaryDirectory(prefix="ft_fingertip_offset_") as directory:
            result = Path(directory) / "trajectory.csv"
            print("正在离线计算指尖补偿；此时尚未连接电机。", flush=True)
            subprocess.run([
                "/bin/bash", "-c", 'source "$1" && shift && exec "$@"', "ft_offset",
                str(setup), str(interpreter), str(helper), "--trajectory", str(source),
                "--output", str(result), "--limits", str(limits_file.expanduser().resolve()),
                *offset_options,
            ], check=True)
            compensated_args = copy.copy(args)
            compensated_args.original_trajectory = source
            compensated_args.trajectory = result
            for name in offsets:
                setattr(compensated_args, name, None)
            return run_test(compensated_args, guarded=guarded)
    if args.tail_seconds is None:
        args.tail_seconds = 0. if guarded else 1.
    for key in ("settle_timeout", "tail_seconds", "derivative_window"):
        if not math.isfinite(getattr(args, key)):
            raise ValueError("{} 必须为有限数值".format(key))
    if args.settle_timeout <= 0 or args.tail_seconds < 0 or args.derivative_window < 0:
        raise ValueError("等待超时须大于 0；末端保持和差分窗口须不小于 0")
    if guarded and args.tail_seconds:
        print("--tail-seconds 只用于直连诊断。守护回放在末帧后开始手部复位。", flush=True)
    args.trajectory = args.trajectory.expanduser().resolve()
    frames, source, initial = load_trajectory(args.trajectory)
    if not math.isfinite(frames[-1]["relative_s"] / args.replay_speed):
        raise ValueError("--replay-speed 太小，超出可表示的轨迹时长")
    ids = source["motor_ids"]
    if args.hold_thumb:
        ids = sorted(set(ids) | set(THUMB_IDS))
    for argument, key in (("speed_raw", "source_speed_raw"), ("accel_raw", "source_accel_raw")):
        if getattr(args, argument) is None:
            value = source.get(key)
            if value is None:
                raise ValueError("原记录的 {} 不一致或缺失，请通过 --{} 显式指定".format(
                    argument, argument.replace("_", "-")))
            setattr(args, argument, int(value))
    if not 1 <= args.speed_raw <= 32767 or not 0 <= args.accel_raw <= 254:
        raise ValueError("speed_raw 须为 1–32767，accel_raw 须为 0–254")
    if guarded:
        return run_guarded(args, frames, source, initial, ids)
    return run_direct(args, frames, source, initial, ids)


def run_direct(args, frames, source, initial, ids):
    limits = base.load_limits(args.limits)
    recorder = base.SelectedMotorRecorder(args.output_root, ids)
    # Preserve the actual input files for later auditing and comparison.
    shutil.copyfile(args.trajectory, recorder.directory / "source_trajectory.csv")
    shutil.copyfile(args.trajectory.with_suffix(".json"), recorder.directory / "source_metadata.json")
    config = {"created_at": datetime.now().astimezone().isoformat(), "test_type": "trajectory_replay",
              "ids": ids, "source_file": str(getattr(args, "original_trajectory", args.trajectory)),
              "fingertip_offset_compensation": source.get("fingertip_offset_compensation"),
              "source_session": source["source_session"],
              "source_phase": source.get("source_phase", "动作"),
              "source_sha256": hashlib.sha256(args.trajectory.read_bytes()).hexdigest(),
              "source_duration_s": frames[-1]["relative_s"], "source_frame_count": len(frames),
              "source_speed_raw": source["source_speed_raw"], "source_accel_raw": source["source_accel_raw"],
              "source_initial_feedback": source["initial_feedback"], "source_command_range_deg": source["command_range_deg"],
              "source_peak_id5": source.get("original_peak_id5"), "speed_raw": args.speed_raw,
              "accel_raw": args.accel_raw, "tail_seconds": args.tail_seconds, "replay_speed": args.replay_speed,
              "derivative_window": args.derivative_window, "settle_timeout": args.settle_timeout,
              "port": args.port, "baudrate": args.baudrate, "limits_file": str(args.limits),
              "hold_thumb": args.hold_thumb,
              "other_motor_target_deg": 0, "status": "initializing",
              "replay_start_elapsed_s": None, "replay_end_elapsed_s": None}
    config_path = recorder.directory / "run_config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print("记录目录：{}".format(recorder.directory), flush=True)
    print("原轨迹：{}、{} 帧、{:.3f} 秒；记录电机 ID {}，未列出的电机保持 0°。".format(
        config["source_phase"], len(frames), frames[-1]["relative_s"], ", ".join(map(str, ids))), flush=True)
    print("速度 raw={}，加速度 raw={}（原记录为 {}、{}）。".format(
        args.speed_raw, args.accel_raw, source["source_speed_raw"], source["source_accel_raw"]), flush=True)
    hand = base.GuardedFT(args.port, args.baudrate, limits, current_limit_a=None, peak_current_a=None,
                          speed_raw=args.speed_raw, accel_raw=args.accel_raw, recorder=recorder)
    exit_code = 0
    release = {}
    recording_finished = False
    try:
        hand.connect()
        current = hand.preflight()
        start_ticks = [initial.get(i, 2048) for i in range(16)]
        if args.hold_thumb:
            held = {i: current[i]["ticks"] for i in THUMB_IDS}
            config["held_thumb_ticks"] = {str(i): tick for i, tick in held.items()}
            apply_thumb_hold(frames, start_ticks, held)
            print("拇指 ID 12–15 保持启动时的位置：{}。".format(held), flush=True)
        for motor_id in range(16):
            targets = [start_ticks[motor_id]] + [f["targets"].get(motor_id, 2048) for f in frames]
            for target in set(targets):
                hand._check_position(motor_id, target, "replay target")
        config["initial_motor_ticks"] = {str(i): current[i]["ticks"] for i in ids}
        config["motor_limits_and_phase"] = {str(i): list(hand.config[i]) for i in ids}
        hand.start_group({i: current[i]["ticks"] for i in range(16)})
        hand.read_feedback()
        config["status"] = "preparing"
        if source.get("fingertip_offset_compensation"):
            print("准备：其他电机移动到补偿后的轨迹起点或 0°。" if args.hold_thumb else
                  "准备：测试电机移动到补偿后的轨迹起点，其余电机移动到 0°。", flush=True)
        else:
            print("准备：其他电机移动到原记录的初始反馈位置或 0°。" if args.hold_thumb else
                  "准备：测试电机移动到原记录的初始反馈位置，其余电机移动到 0°。", flush=True)
        base.wait_for_targets(hand, recorder, start_ticks, 20, args.settle_timeout, "重放起点",
                              tolerance_deg=START_TOLERANCE_DEG)
        config["status"] = "running"

        def refresh():
            hand.read_feedback()
            base.check_recorder(recorder)

        replay_frames(frames, config, args.tail_seconds, partial(base.send_ticks, hand), refresh,
                      partial(recorder.event, "action", None), recorder.start_mono, replay_speed=args.replay_speed)
        config["status"] = "completed"
    except (KeyboardInterrupt, base.StopRequested):
        config["status"] = "interrupted"
        exit_code = 130
        print("\n测试中断，正在释放扭矩。", file=sys.stderr, flush=True)
    except Exception as exc:
        config["status"] = "failed"
        config["error"] = "{}: {}".format(type(exc).__name__, exc)
        exit_code = 1
        print("测试停止：{}".format(exc), file=sys.stderr, flush=True)
    finally:
        try:
            release = hand.stop()
        except Exception as exc:
            config["release_exception"] = str(exc)
            print("无法确认扭矩释放，请立即断电：{}".format(exc), file=sys.stderr, flush=True)
            exit_code = 1
        failed = [i for i, ok in release.items() if not ok]
        config["torque_release_confirmed"] = release
        if failed:
            print("以下电机扭矩释放未确认，请立即断电：{}".format(failed), file=sys.stderr, flush=True)
            exit_code = 1
        elif release:
            print("扭矩关闭已回读确认：{}".format(sorted(release)), flush=True)
        recorder.event("stop", None, "torque release: {}".format(release))
        recording_finished = recorder.close()
        config["recording_finished"] = recording_finished
        config["recording_dropped"] = recorder.dropped
        config["recording_error"] = recorder.error
        timing = config.pop("timing_rows", [])
        write_timing(recorder.directory / "replay_timing.csv", timing, ids)
        if timing:
            late = sorted(max(0, row["late_ms"]) for row in timing)
            config["timing_max_late_ms"] = max(late)
            config["timing_p95_late_ms"] = late[round(.95 * (len(late) - 1))]
            print("轨迹帧发送数量 {}/{}；最大调度延迟 {:.1f} 毫秒。".format(
                len(timing), len(frames), config["timing_max_late_ms"]), flush=True)
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        if recording_finished:
            for filename in ("cube_pose.csv", "tag_detections.csv"):
                (recorder.directory / filename).unlink(missing_ok=True)
    if not recording_finished or recorder.error or recorder.dropped:
        print("记录不完整，请检查 {}".format(recorder.directory), file=sys.stderr, flush=True)
        exit_code = 1
    if recording_finished and config["replay_start_elapsed_s"] is not None:
        try:
            base.plot_results(recorder.directory)
        except Exception as exc:
            print("绘图失败，但 CSV 已保存：{}".format(exc), file=sys.stderr, flush=True)
            exit_code = 1
    print("测试数据：{}".format(recorder.directory), flush=True)
    return exit_code


def guarded_limits_path(rospy):
    path = rospy.get_param("/leaphand_node/joint_limits_file", "")
    if not path:
        raise RuntimeError("请先启动 guarded_hand_trial.launch")
    return Path(path).expanduser()


def load_reset_hand():
    """Read the same canonical pose and model mapping as Task B RESET_HAND."""
    from xml.etree import ElementTree

    import numpy as np
    import rospkg
    import yaml
    from leap_hardware import leap_hand_utils

    packages = rospkg.RosPack()
    task_config = Path(packages.get_path("leap_task_B")) / "config/taskB_XL.yaml"
    with task_config.open(encoding="utf-8") as handle:
        task = yaml.safe_load(handle)
    pose = np.asarray(task["leap_canonical_pose_v2"], dtype=float)
    if pose.shape != (16,) or not np.isfinite(pose).all():
        raise ValueError("RESET_HAND 的准备姿态无效")

    sim_package = Path(packages.get_path("leap_sim"))
    policy_dir = sim_package / "leapsim/cfg/dict"
    with (policy_dir / "task_B_config.yaml").open(encoding="utf-8") as handle:
        policies = yaml.safe_load(handle)
    first_policy = next(((group, name) for group, entries in policies.items()
                         for name in entries.values() if name != "None"), None)
    if first_policy is None:
        raise ValueError("RESET_HAND 找不到 Task B 的机械手模型配置")
    with (policy_dir / "leap-{}-{}.yaml".format(*first_policy)).open(encoding="utf-8") as handle:
        environment = yaml.safe_load(handle)["task"]["env"]
    order = environment["sim_to_real_indices"]
    if sorted(order) != list(range(16)):
        raise ValueError("RESET_HAND 的电机关节顺序无效")

    asset = ElementTree.parse(sim_package / environment["asset"]["handAsset"])
    bounds = {int(joint.attrib["name"]): [float(joint.find("limit").attrib[key]) for key in ("lower", "upper")]
              for joint in asset.getroot().findall("joint") if joint.attrib["type"] == "revolute"}
    lower, upper = np.asarray([bounds[i] for i in range(16)]).T
    if not np.isfinite([lower, upper]).all() or np.any(lower >= upper):
        raise ValueError("RESET_HAND 的机械手模型关节范围无效")
    normalized = np.clip(leap_hand_utils.unscale(pose[order], lower, upper), -1., 1.)
    radians = leap_hand_utils.sim_ones_to_LEAPhand(normalized)
    return (radians / base.RAD_SCALE).astype(int).tolist()


def measured_ticks(feedback):
    _, _, actual = feedback.snapshot()
    return [int(round(2048 + angle / base.SCALE)) for angle in actual]


def interpolate_to_ticks(start_ticks, target_ticks, duration, rate_hz, feedback, send):
    """Send an interpolated move between two motor positions."""
    feedback.begin_motion()
    steps = max(1, round(duration * rate_hz))
    begin = time.monotonic()
    for step in range(1, steps + 1):
        progress = step / steps
        delay = begin + progress * duration - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        ticks = [round(start + progress * (target - start)) for start, target in zip(start_ticks, target_ticks)]
        degrees = [(tick - 2048) * base.SCALE for tick in ticks]
        feedback.check_motion(degrees)
        sequence = feedback.snapshot()[0]
        send(ticks)
    return degrees, sequence


def run_guarded(args, frames, source, initial, ids):
    import rosgraph
    import rospy
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    from leap_hardware.cube_trial_log import CubeTrialLog

    sys.path.insert(0, str(base.INHAND_REPO / "leap_sim/leapsim/hardware"))
    from reset_feedback_guard import ResetFeedbackGuard

    driver = "/leaphand_node"
    position_service = "/leap_position"
    release_service = driver + "/emergency_release"
    feedback_topic = driver + "/feedback"
    command_topic = driver + "/cmd_leap"
    command_topics = (command_topic, driver + "/cmd_allegro", driver + "/cmd_ones")
    limits = base.load_limits(guarded_limits_path(rospy))
    reset_ticks = load_reset_hand()
    move_rate = float(rospy.get_param("control_hz", 20))
    if not math.isfinite(move_rate) or move_rate <= 0:
        raise ValueError("关节过渡的控制频率须为正数")
    if not math.isfinite(args.reset_move_time * move_rate):
        raise ValueError("--reset-move-time 太大，超出可表示的复位步数")
    for setting in ("speed_raw", "accel_raw"):
        expected = getattr(args, setting)
        actual = rospy.get_param(driver + "/" + setting, None)
        if actual != expected:
            raise RuntimeError("守护驱动 {}={}，请使用 {}:={} 启动守护驱动".format(
                setting, actual, setting, expected))

    master = rosgraph.Master(rospy.get_name())
    for service in (position_service, release_service):
        rospy.wait_for_service(service, timeout=3.0)
    driver_uri = master.lookupService(release_service)
    command = rospy.Publisher(command_topic, JointState, queue_size=1, tcp_nodelay=True)
    action = rospy.Publisher("/hand_action_detail", String, queue_size=20)
    feedback = ResetFeedbackGuard(tolerance_deg=START_TOLERANCE_DEG, settle_timeout=args.settle_timeout)

    def receive_feedback(message):
        feedback.update_joint_state(message, rospy.get_time())

    subscriber = rospy.Subscriber(feedback_topic, JointState, receive_feedback, queue_size=1)

    def check_driver():
        if any(master.lookupService(service) != driver_uri for service in (position_service, release_service)):
            raise RuntimeError("守护驱动服务已变更，请重新启动回放测试")
        publishers, subscribers, _ = master.getSystemState()
        publishers = dict(publishers)
        if (publishers.get(feedback_topic) != [driver] or
                driver not in dict(subscribers).get(command_topic, ()) or not command.get_num_connections()):
            raise RuntimeError("守护驱动的指令或反馈话题未就绪")
        conflicts = {node for topic in command_topics for node in publishers.get(topic, ())}
        conflicts.discard(rospy.get_name())
        if conflicts:
            raise RuntimeError("请先退出其他手部控制程序：{}".format(", ".join(sorted(conflicts))))

    def refresh():
        if rospy.is_shutdown() or not command.get_num_connections():
            raise RuntimeError("守护驱动连接中断")
        feedback.snapshot()

    def send(ticks):
        refresh()
        command.publish(JointState(position=[(tick + .25) * base.RAD_SCALE for tick in ticks]))

    active = False
    cube_trials = None
    try:
        first = rospy.wait_for_message(feedback_topic, JointState, timeout=3.0)
        receive_feedback(first)
        connection_deadline = time.monotonic() + 3.0
        while (not command.get_num_connections() and not rospy.is_shutdown() and
               time.monotonic() < connection_deadline):
            time.sleep(.02)
        check_driver()
        refresh()
        print("守护驱动已连接，起点允许最大偏差 {:.1f}°，持续 {:.1f} 秒。".format(
            feedback.tolerance_deg, feedback.stable_time), flush=True)
        log_dir = rospy.get_param(driver + "/motor_session_dir", "") or args.output_root
        cube_trials = CubeTrialLog(log_dir, "flip_cube_positions", rospy, TransformStamped)
        while cube_trials.wait_for_next_round("按回车播放一次"):
            check_driver()
            start_ticks = [initial.get(i, 2048) for i in range(16)]
            if args.hold_thumb:
                current_ticks = measured_ticks(feedback)
                held = {i: current_ticks[i] for i in THUMB_IDS}
                apply_thumb_hold(frames, start_ticks, held)
            for motor_id, start_tick in enumerate(start_ticks):
                low, high = limits[motor_id]
                targets = {start_tick, reset_ticks[motor_id]} | {frame["targets"].get(motor_id, 2048) for frame in frames}
                if any(not 0 <= tick <= 4095 or not low <= (tick - 2048) * base.SCALE <= high for tick in targets):
                    raise ValueError("{} 号电机的轨迹或复位目标超出守护驱动限位".format(motor_id))

            if not cube_trials.start_round():
                continue

            current_ticks = measured_ticks(feedback)
            travel_deg = max(abs(target - current) for target, current in zip(start_ticks, current_ticks)) * base.SCALE
            start_duration = travel_deg / args.start_speed_deg_s
            if not math.isfinite(start_duration * move_rate):
                raise ValueError("--start-speed-deg-s 太小，超出可表示的起点过渡步数")
            started = time.monotonic()
            action.publish("动作开始: FIXED_FLIP_REPLAY - 固定轨迹回放")
            detail = "准备: 正在移到重放起点，最大关节行程 {:.1f}°，按 {:g}°/秒计划过渡 {:.2f} 秒".format(
                travel_deg, args.start_speed_deg_s, start_duration)
            action.publish(detail)
            print(detail, flush=True)
            active = True
            start_deg, sequence = interpolate_to_ticks(current_ticks, start_ticks, start_duration, move_rate,
                                                       feedback, send)
            deadline = time.monotonic() + args.settle_timeout

            def check_settle():
                refresh()
                if time.monotonic() >= deadline:
                    raise RuntimeError("重放起点未在 {:.1f} 秒内到位".format(args.settle_timeout))

            feedback.wait_for_grasp(start_deg, sequence, check_settle, tolerance_deg=feedback.tolerance_deg,
                                    stable_time=feedback.stable_time)
            config = {"ids": ids, "fingertip_offset_compensation": source.get("fingertip_offset_compensation")}
            replay_frames(frames, config, 0, send, refresh, action.publish, started, replay_speed=args.replay_speed)
            action.publish("手部复位: 正在返回 RESET_HAND 准备姿态")
            print("轨迹播放结束，正在返回 RESET_HAND，计划过渡 {:g} 秒。".format(args.reset_move_time), flush=True)
            reset_deg, sequence = interpolate_to_ticks(measured_ticks(feedback), reset_ticks, args.reset_move_time,
                                                       move_rate, feedback, send)
            feedback.wait_until_reached(reset_deg, sequence, refresh)
            active = False
            action.publish("动作分支结束: FIXED_FLIP_REPLAY")
            cube_trials.finish_round()
            print("本轮完成，手部已回到 RESET_HAND。", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        if active:
            try:
                if master.lookupService(release_service) != driver_uri:
                    raise RuntimeError("原守护驱动已退出")
                result = rospy.ServiceProxy(release_service, Trigger)()
                print(result.message, file=sys.stderr, flush=True)
            except Exception as release_error:
                print("无法确认扭矩释放：{}".format(release_error), file=sys.stderr, flush=True)
        interrupted = isinstance(exc, (KeyboardInterrupt, base.StopRequested))
        if cube_trials is not None:
            cube_trials.abort_round("interrupted" if interrupted else "motion_failed")
        if interrupted:
            return 130
        raise
    finally:
        subscriber.unregister()
        if cube_trials is not None:
            cube_trials.close()
    return 0


def make_parser():
    parser = argparse.ArgumentParser(description="通过 ROS 守护驱动重放位置轨迹，按回车播放一次并复位",
                                     epilog="仅传拇指偏置时，食指和无名指按轨迹原值回放。")
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY, help="原始轨迹 CSV，同目录需有同名 JSON")
    parser.add_argument("--speed-raw", type=int, help="速度寄存器，默认使用轨迹原记录中的值")
    parser.add_argument("--accel-raw", type=int, help="加速度寄存器，默认使用轨迹原记录中的值")
    parser.add_argument("--replay-speed", type=float, default=1.0, help="轨迹播放倍率，默认 1；0.5 为半速")
    parser.add_argument("--start-speed-deg-s", type=float, default=DEFAULT_START_SPEED_DEG_S,
                        help="守护模式去轨迹起点时行程最大关节的计划速度（度/秒），默认 50")
    parser.add_argument("--reset-move-time", type=float, default=1.5, help="守护模式回 RESET_HAND 的过渡时间（秒），默认 1.5")
    parser.add_argument("--tail-seconds", type=float, default=None, help="直连模式的末帧保持时间（秒），默认 1")
    for finger, label in (("index", "食指"), ("ring", "无名指"), ("thumb", "拇指")):
        for axis in "xyz":
            default = FINGERTIP_OFFSET_DEFAULTS["{}_{}_mm".format(finger, axis)]
            parser.add_argument("--{}-{}-mm".format(finger, axis), type=float, metavar="MM",
                                help="{}世界坐标 {} 偏置（毫米），启用补偿时默认 {:g}".format(
                                    label, axis.upper(), default))
    parser.add_argument("--hold-thumb", action="store_true", help="保持拇指 ID 12–15 每轮开始时的位置，不回放拇指轨迹")
    parser.add_argument("--settle-timeout", type=float, default=10, help="重放起点和守护复位到位等待超时（秒）")
    parser.add_argument("--derivative-window", type=float, default=.2, help="速度、加速度估算窗口（秒）")
    parser.add_argument("--direct", action="store_true", help="直连串口诊断，启动后立即回放")
    parser.add_argument("--port", default="/dev/ttyACM0", help="直连模式串口，默认 /dev/ttyACM0")
    parser.add_argument("--baudrate", type=int, default=1000000, help="直连模式波特率，默认 1000000")
    parser.add_argument("--limits", type=Path, default=base.DEFAULT_LIMITS, help="直连模式工作范围 JSON 文件")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT,
                        help="直连模式测试记录根目录，或守护节点未记录时方块位置日志的目录")
    parser.add_argument("--plot-only", type=Path, help="只重绘指定测试目录，不连接电机")
    return parser


def main():
    args = make_parser().parse_args()
    if args.plot_only:
        try:
            base.plot_results(args.plot_only)
            return 0
        except Exception as exc:
            print("绘图失败：{}".format(exc), file=sys.stderr)
            return 1

    def on_terminate(_signum, _frame):
        raise base.StopRequested()

    signal.signal(signal.SIGTERM, on_terminate)
    rospy = None
    try:
        if not args.direct:
            try:
                import rosgraph
                import rospy
            except ImportError as exc:
                raise RuntimeError("请先执行 source ~/inhand_ws/setup_ros.sh") from exc
            if not rosgraph.is_master_online():
                raise RuntimeError("请先启动 guarded_hand_trial.launch")
            rospy.init_node("fixed_flip_replay_test", anonymous=True, disable_signals=True)
        return run_test(args, guarded=not args.direct)
    except (KeyboardInterrupt, base.StopRequested):
        return 130
    except Exception as exc:
        print("回放停止：{}".format(exc), file=sys.stderr, flush=True)
        return 2
    finally:
        if rospy is not None and rospy.core.is_initialized():
            rospy.signal_shutdown("fixed flip replay finished")


if __name__ == "__main__":
    sys.exit(main())
