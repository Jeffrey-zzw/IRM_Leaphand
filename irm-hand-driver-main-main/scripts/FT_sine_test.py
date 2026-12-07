#!/usr/bin/env python3
"""HLS hand sine tracking test; uses the inhand workspace's guarded driver."""

import argparse
from datetime import datetime
import importlib.util
import json
import math
from pathlib import Path
import signal
import sys
import time


INHAND_REPO = Path.home() / "inhand_ws/src/inhand_reorientation"
HARDWARE_SRC = INHAND_REPO / "leap_hardware/src"
PLOT_SCRIPT = INHAND_REPO / "leap_hardware/scripts/plot_motor_session.py"
DEFAULT_LIMITS = Path(__file__).resolve().with_name("FT_motor_test_joint_limits.json")
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "logs/sine_tests"
sys.path.insert(0, str(HARDWARE_SRC))

try:
    from leap_hardware.guarded_ft import GuardedFT, RAD_SCALE, SCALE, load_limits
    from leap_hardware.motor_session_recorder import MotorSessionRecorder
except ImportError as exc:
    raise SystemExit("无法加载 inhand_ws 电机驱动：{}；请检查 {}".format(exc, HARDWARE_SRC))


class StopRequested(Exception):
    pass


class SelectedMotorRecorder(MotorSessionRecorder):
    """Use the existing session format but persist only the selected IDs."""
    def __init__(self, root, selected_ids):
        self.selected_ids = frozenset(selected_ids)
        super().__init__(root)
        metadata_path = self.directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for field in ("cube_pose", "cube_source_stamp", "tag_faces"):
            metadata.pop(field, None)
        metadata["recorded_motor_ids"] = sorted(self.selected_ids)
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    def feedback(self, motor_id, data, response_error, host_target):
        if motor_id in self.selected_ids:
            super().feedback(motor_id, data, response_error, host_target)

    def commands(self, targets):
        selected = {motor_id: target for motor_id, target in targets.items()
                    if motor_id in self.selected_ids}
        if selected:
            super().commands(selected)


def parse_ids(values):
    try:
        result = [int(item) for value in values for item in str(value).split(",") if item.strip()]
    except ValueError:
        raise ValueError("电机 ID 必须是 0–15 的整数")
    if not result or len(set(result)) != len(result) or any(i < 0 or i > 15 for i in result):
        raise ValueError("电机 ID 必须是 0–15 且不能重复")
    return sorted(result)


def validate_options(args):
    args.ids = parse_ids(args.ids)
    for name in ("min_deg", "max_deg", "period", "rate_hz", "settle_timeout",
                 "derivative_window"):
        if not math.isfinite(getattr(args, name)):
            raise ValueError("{} 必须为有限数值".format(name))
    if args.min_deg >= args.max_deg:
        raise ValueError("--min-deg 必须小于 --max-deg")
    if args.period <= 0 or args.rate_hz <= 0 or args.settle_timeout <= 0:
        raise ValueError("周期、频率和等待时间必须大于 0")
    if args.derivative_window < 0:
        raise ValueError("差分窗口必须不小于 0")
    if not 1 <= args.speed_raw <= 32767 or not 0 <= args.accel_raw <= 254:
        raise ValueError("speed_raw 须为 1–32767，accel_raw 须为 0–254")
    if args.cycles < 1:
        raise ValueError("循环次数必须至少为 1")
    low_tick = math.ceil(2048 + args.min_deg / SCALE - 1e-10)
    high_tick = math.floor(2048 + args.max_deg / SCALE + 1e-10)
    if low_tick < 0 or high_tick > 4095 or low_tick > high_tick:
        raise ValueError("角度范围超出单圈编码器范围，或没有可表示的编码器位置")
    return low_tick, high_tick


def sine_degrees(elapsed, minimum, maximum, period):
    """Start at the minimum and return there after each complete cycle."""
    center = (minimum + maximum) / 2.0
    amplitude = (maximum - minimum) / 2.0
    return center - amplitude * math.cos(2.0 * math.pi * elapsed / period)


def sine_ticks(elapsed, minimum, maximum, period, low_tick, high_tick):
    tick = round(2048 + sine_degrees(elapsed, minimum, maximum, period) / SCALE)
    return max(low_tick, min(high_tick, tick))


def send_ticks(hand, ticks):
    # GuardedFT.command converts radians to integer ticks with int(). Add a
    # fraction of a tick so floating-point roundoff cannot select tick - 1.
    hand.command([(int(tick) + 0.25) * RAD_SCALE for tick in ticks])


def wait_next_deadline(start, count, period):
    """Keep elapsed-time scheduling without bursts after a slow read."""
    count += 1
    now = time.monotonic()
    if start + count * period <= now:
        count = math.floor((now - start) / period) + 1
    remaining = start + count * period - time.monotonic()
    if remaining > 0:
        time.sleep(remaining)
    return count


def check_recorder(recorder):
    if recorder.error or recorder.dropped:
        raise RuntimeError("记录异常：丢弃 {} 条，写入错误 {}".format(recorder.dropped, recorder.error))


def prepare_hand(hand, recorder, start_ticks, rate_hz, timeout):
    """Move to the test start using the same motor speed and acceleration."""
    recorder.event("action", None, "准备: 使用正弦测试的速度和加速度移动到起点")
    print("准备：所有电机按本次测试的速度和加速度设定移动到起点。", flush=True)
    wait_for_targets(hand, recorder, start_ticks, rate_hz, timeout, "准备起点")


def wait_for_targets(hand, recorder, targets, rate_hz, timeout, stage, tolerance_deg=2.0):
    """Wait for all held motors at a stationary endpoint."""
    interval = 1.0 / rate_hz
    start_wait = time.monotonic()
    stable_since = None
    max_error = float("inf")
    next_report = start_wait + 2.0
    # A stationary endpoint needs only one position write. Let the servo's
    # configured speed and acceleration determine the motion profile.
    send_ticks(hand, targets)
    while time.monotonic() - start_wait < timeout:
        feedback = hand.read_feedback()
        check_recorder(recorder)
        max_error = max(abs(feedback[i]["ticks"] - targets[i]) * SCALE for i in range(16))
        if max_error <= tolerance_deg:
            stable_since = stable_since or time.monotonic()
            if time.monotonic() - stable_since >= 0.2:
                print("{}已到位：最大位置偏差 {:.1f}°".format(stage, max_error), flush=True)
                return
        else:
            stable_since = None
        if time.monotonic() >= next_report:
            print("{}：等待电机到位，最大位置偏差 {:.1f}°".format(stage, max_error), flush=True)
            next_report = time.monotonic() + 2.0
        time.sleep(interval)
    raise RuntimeError("{}未到位，最大偏差 {:.1f}°".format(stage, max_error))


def execute_sine(hand, recorder, args, low_tick, high_tick, config):
    """Send the same elapsed-time waveform to selected IDs; hold the others at zero."""
    recorder.event("action", None, "正弦测试开始")
    begin = time.monotonic()
    config["sine_start_elapsed_s"] = begin - recorder.start_mono
    config["sine_end_elapsed_s"] = config["sine_start_elapsed_s"]
    count = 0
    next_report = 0.0
    duration = args.cycles * args.period
    try:
        while True:
            elapsed = min(time.monotonic() - begin, duration)
            goal = sine_ticks(elapsed, args.min_deg, args.max_deg, args.period, low_tick, high_tick)
            targets = [goal if motor_id in args.ids else 2048 for motor_id in range(16)]
            send_ticks(hand, targets)
            feedback = hand.read_feedback()
            check_recorder(recorder)
            if elapsed >= next_report:
                actual = ", ".join("{}:{:.1f}°".format(i, (feedback[i]["ticks"] - 2048) * SCALE)
                                   for i in args.ids)
                print("正弦 {:.1f}/{:.1f} 秒，目标 {:.1f}°，实际 {}".format(
                    elapsed, duration, (goal - 2048) * SCALE, actual), flush=True)
                next_report = elapsed + 1.0
            if elapsed >= duration:
                return
            count = wait_next_deadline(begin, count, 1.0 / args.rate_hz)
    finally:
        config["sine_end_elapsed_s"] = time.monotonic() - recorder.start_mono
        recorder.event("action", None, "正弦测试结束")


def _load_plot_module():
    spec = importlib.util.spec_from_file_location("inhand_phase_plot", PLOT_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载绘图模块 {}".format(PLOT_SCRIPT))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plot_results(directory):
    """Create three comparison charts for selected motors in a test recording."""
    directory = Path(directory).expanduser()
    config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    is_replay = config.get("test_type") == "trajectory_replay"
    if is_replay:
        start, end = config.get("replay_start_elapsed_s"), config.get("replay_end_elapsed_s")
        test_name = "{} 动作重放".format(config.get("source_phase", "记录"))
        replay_speed = config.get("replay_speed", 1.0)
        planned_replay_duration = config["source_duration_s"] / replay_speed
        subtitle = "原始动作 {:.2f} 秒".format(config["source_duration_s"])
        if replay_speed != 1.0:
            subtitle += "，{:g} 倍速".format(replay_speed)
    else:
        start, end = config.get("sine_start_elapsed_s"), config.get("sine_end_elapsed_s")
        test_name = "正弦测试"
        subtitle = "范围 {}–{}°，周期 {} 秒".format(config["min_deg"], config["max_deg"], config["period"])
    if start is None or end is None or end <= start:
        print("没有测试数据，跳过绘图。")
        return []
    mod = _load_plot_module()
    feedback = mod.read_series(directory / "motors.csv",
                               ["elapsed_s", "position_deg", "motor_internal_target_deg", "velocity_deg_s",
                                "speed_raw", "accel_raw"],
                               optional_columns=("motor_internal_target_deg", "velocity_deg_s",
                                                 "speed_raw", "accel_raw"))
    commands = mod.read_series(directory / "commands.csv", ["elapsed_s", "target_deg"])
    ids = config["ids"]
    window = config["derivative_window"]
    plots = []
    for quantity, label, unit in (("position", "位置", "°"), ("velocity", "速度", "°/s"),
                                  ("acceleration", "加速度", "°/s²")):
        figure, axes = mod.plt.subplots(len(ids), 1, figsize=(16, max(5, len(ids) * 3.2)),
                                        sharex=True, squeeze=False)
        figure.subplots_adjust(left=0.08, right=0.985, bottom=0.11, top=0.82, hspace=0.55)
        figure.suptitle("{} · {}  |  ID {}  |  {}".format(
            test_name, label, ", ".join(map(str, ids)), subtitle),
            fontsize=15, y=0.985)
        legend = [mod.Line2D([0], [0], color="#e68613", lw=1.2, label="上位机目标"),
                  mod.Line2D([0], [0], color="#39966a", lw=1.2, ls="--", label="电机内部目标"),
                  mod.Line2D([0], [0], color="#2565ae", lw=1.2, label="实际反馈")]
        figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .94), ncol=3)
        figure.text(.5, .89, "设定值为电机运行时寄存器回读；灰色虚线表示设定发生变化。", ha="center", fontsize=10)
        for index, motor_id in enumerate(ids):
            axis = axes[index, 0]
            ft, actual, internal, velocity, speeds, accels = mod.clip_feedback(feedback[motor_id], start, end)
            if quantity == "position":
                ct, host = mod.clip_commands(commands[motor_id], start, end)
                axis.step(ct, host, where="post", color="#e68613", linewidth=1)
                axis.plot(*mod.break_feedback_gaps(ft, internal), "--", color="#39966a", linewidth=1)
                axis.plot(*mod.break_feedback_gaps(ft, actual), color="#2565ae", linewidth=1)
            else:
                ct, host = mod.clip_feedback(commands[motor_id], start, end)
                series = mod.dynamics_series(ft, internal, velocity, ct, host, window)[quantity]
                for (times, values), color, style in zip(series, ("#e68613", "#39966a", "#2565ae"),
                                                        ("-", "--", "-")):
                    axis.plot(*mod.break_feedback_gaps(times, values), linestyle=style, color=color, linewidth=1)
                axis.axhline(0, color="#aaaaaa", linewidth=.5)
                if not any(math.isfinite(value) for times, values in series for value in values):
                    axis.text(.5, .5, "有效样本不足", transform=axis.transAxes, ha="center", va="center")
            changes = mod.observed_changes(ft, speeds, accels)
            for at, _speed, _accel in changes[1:]:
                axis.axvline(at, color="#777777", linestyle=":", linewidth=.6)
            if is_replay and planned_replay_duration < end - start:
                axis.axvline(planned_replay_duration, color="#777777", linestyle="--", linewidth=.8)
            axis.set_title("ID {}    速度设定: {}    加速度设定: {}".format(
                motor_id, mod.describe_limit(changes, 1), mod.describe_limit(changes, 2)), fontsize=10)
            axis.set_ylabel("{} ({})".format(label, unit), fontsize=9)
            axis.set_xlim(0, max(end - start, .01))
            axis.grid(alpha=.25)
        axes[-1, 0].set_xlabel("{}开始后的时间（秒）".format("重放" if is_replay else "正弦"))
        note = ("目标速度、加速度由各自目标位置差分估算；实际速度为电机反馈，实际加速度由速度差分估算。"
                "窗口 {:.2f} 秒，0 表示相邻点差分。".format(window))
        if is_replay:
            note += " 原始动作结束后继续保持最后目标。"
        figure.text(.5, .025, note, ha="center", fontsize=9)
        path = directory / (quantity + ".png")
        figure.savefig(path, dpi=130)
        mod.plt.close(figure)
        plots.append(path)
        print("已保存图：{}".format(path), flush=True)
    return plots


def run_test(args):
    low_tick, high_tick = validate_options(args)
    limits = load_limits(args.limits)
    recorder = SelectedMotorRecorder(args.output_root, args.ids)
    config = {"created_at": datetime.now().astimezone().isoformat(), "ids": args.ids,
              "min_deg": args.min_deg, "max_deg": args.max_deg, "period": args.period,
              "speed_raw": args.speed_raw, "accel_raw": args.accel_raw, "cycles": args.cycles,
              "rate_hz": args.rate_hz, "reset_uses_test_motion_parameters": True,
              "settle_timeout": args.settle_timeout, "derivative_window": args.derivative_window,
              "port": args.port, "baudrate": args.baudrate, "limits_file": str(args.limits),
              "limits_deg": {str(i): limits[i] for i in args.ids}, "other_motor_target_deg": 0,
              "sine_formula": "(min+max)/2 - (max-min)/2*cos(2*pi*t/period)",
              "sine_start_elapsed_s": None, "sine_end_elapsed_s": None,
              "status": "initializing"}
    config_path = recorder.directory / "run_config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print("记录目录：{}".format(recorder.directory), flush=True)
    print("测试 ID {}：{}–{}°，周期 {} 秒，共 {} 周；其余 {} 个电机保持 0°。".format(
        args.ids, args.min_deg, args.max_deg, args.period, args.cycles, 16 - len(args.ids)), flush=True)
    print("速度 raw={}，加速度 raw={}；测试结束将尝试释放所有电机扭矩。".format(
        args.speed_raw, args.accel_raw), flush=True)
    hand = GuardedFT(args.port, args.baudrate, limits, current_limit_a=None, peak_current_a=None,
                     speed_raw=args.speed_raw, accel_raw=args.accel_raw, recorder=recorder)
    exit_code = 0
    release = {}
    recording_finished = False
    try:
        hand.connect()
        current = hand.preflight()
        # Validate every target and the full sine envelope before enabling torque.
        for motor_id in range(16):
            for target in ((low_tick, high_tick) if motor_id in args.ids else (2048,)):
                hand._check_position(motor_id, target, "test target")
        config["initial_motor_ticks"] = {str(i): current[i]["ticks"] for i in args.ids}
        config["motor_limits_and_phase"] = {str(i): list(hand.config[i]) for i in args.ids}
        hand.start_group({i: current[i]["ticks"] for i in range(16)})
        hand.read_feedback()
        start_ticks = [low_tick if i in args.ids else 2048 for i in range(16)]
        config["status"] = "preparing"
        prepare_hand(hand, recorder, start_ticks, args.rate_hz, args.settle_timeout)
        config["status"] = "running"
        execute_sine(hand, recorder, args, low_tick, high_tick, config)
        recorder.event("action", None, "正弦结束，等待回到起点")
        wait_for_targets(hand, recorder, start_ticks, args.rate_hz, args.settle_timeout, "正弦结束后起点")
        config["status"] = "completed"
    except (KeyboardInterrupt, StopRequested):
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
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        if recording_finished:
            # The shared recorder creates these files even though this test
            # does not subscribe to a camera or record tag detections.
            for filename in ("cube_pose.csv", "tag_detections.csv"):
                (recorder.directory / filename).unlink(missing_ok=True)
    if not recording_finished or recorder.error or recorder.dropped:
        print("记录不完整，请检查 {}".format(recorder.directory), file=sys.stderr, flush=True)
        exit_code = 1
    if recording_finished and config["sine_start_elapsed_s"] is not None:
        try:
            plot_results(recorder.directory)
        except Exception as exc:
            print("绘图失败，但 CSV 已保存：{}".format(exc), file=sys.stderr, flush=True)
            exit_code = 1
    print("测试数据：{}".format(recorder.directory), flush=True)
    return exit_code


def make_parser():
    parser = argparse.ArgumentParser(description="16 电机保持/正弦跟踪测试（不需要 ROS）")
    parser.add_argument("--ids", nargs="+", default=["1", "5", "9"], help="测试电机 ID，空格或逗号分隔")
    parser.add_argument("--min-deg", type=float, default=0.0, help="正弦最小角度，默认 0°")
    parser.add_argument("--max-deg", type=float, default=40.0, help="正弦最大角度，默认 40°")
    parser.add_argument("--period", type=float, default=2.5, help="正弦周期（秒），默认 2.5")
    parser.add_argument("--speed-raw", type=int, default=50, help="复位及正弦测试速度寄存器，默认 50")
    parser.add_argument("--accel-raw", type=int, default=50, help="复位及正弦测试加速度寄存器，默认 50；0 表示最大")
    parser.add_argument("--cycles", type=int, default=4, help="正弦周期数，默认 4")
    parser.add_argument("--rate-hz", type=float, default=20, help="目标下发频率，默认 20 Hz")
    parser.add_argument("--settle-timeout", type=float, default=10, help="每次等待起点到位的超时（秒），默认 10")
    parser.add_argument("--derivative-window", type=float, default=.2, help="绘图差分窗口（秒），默认 0.2；0 表示相邻采样")
    parser.add_argument("--port", default="/dev/ttyACM0", help="串口，默认 /dev/ttyACM0")
    parser.add_argument("--baudrate", type=int, default=1000000, help="波特率，默认 1000000")
    parser.add_argument("--limits", type=Path, default=DEFAULT_LIMITS, help="工作范围 JSON 文件")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT, help="测试记录根目录")
    parser.add_argument("--plot-only", type=Path, help="只重绘指定测试目录，不连接电机")
    return parser


def main():
    args = make_parser().parse_args()
    if args.plot_only:
        try:
            plot_results(args.plot_only)
            return 0
        except Exception as exc:
            print("绘图失败：{}".format(exc), file=sys.stderr)
            return 1
    try:
        validate_options(args)
    except ValueError as exc:
        print("参数错误：{}".format(exc), file=sys.stderr)
        return 2

    def on_terminate(_signum, _frame):
        raise StopRequested()

    signal.signal(signal.SIGTERM, on_terminate)
    return run_test(args)


if __name__ == "__main__":
    sys.exit(main())
