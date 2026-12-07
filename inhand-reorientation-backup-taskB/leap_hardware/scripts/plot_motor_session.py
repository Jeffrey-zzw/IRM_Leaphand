#!/usr/bin/env python3
"""Plot each recorded motor-control phase, without contacting the hand."""

import argparse
from bisect import bisect_left, bisect_right
import csv
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams["font.sans-serif"] = ["AR PL UMing CN", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


POLICIES = {"ROT_CW", "ROT_CCW", "FLIP_IN", "FLIP_OUT", "FIXED_FLIP"}
SPEED_DEG_S_PER_RAW = 0.732 * 6.0
ACCEL_DEG_S2_PER_RAW = 8.79
MAX_FEEDBACK_GAP_S = 0.5
DEFAULT_DERIVATIVE_WINDOW_S = 0.2


def read_series(path, columns, optional_columns=()):
    result = {i: [[] for _ in columns] for i in range(16)}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                motor_id = int(row["motor_id"])
                values = []
                for column in columns:
                    try:
                        values.append(float(row[column]))
                    except (KeyError, ValueError, TypeError):
                        if column not in optional_columns:
                            raise
                        values.append(float("nan"))
                series = result[motor_id]
            except (ValueError, KeyError, TypeError):
                # An actively written or power-interrupted file may end mid-row.
                continue
            for destination, value in zip(series, values):
                destination.append(value)
    return result


def read_events(path):
    if not path.exists():
        return []
    events = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                events.append((float(row["elapsed_s"]), row["event"], row["detail"]))
            except (KeyError, ValueError, TypeError):
                continue
    return sorted(events, key=lambda event: event[0])


def read_cube(path):
    if not path.exists():
        return []
    result = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                position = [float(row[key]) * 1000 for key in ("x_m", "y_m", "z_m")]
                rotation = [float(row[key]) if row[key] else float("nan")
                            for key in ("roll_deg", "pitch_deg", "yaw_deg")]
                result.append((float(row["elapsed_s"]), position, rotation))
            except (KeyError, ValueError, TypeError):
                continue
    return result


def find_phases(events, feedback, commands):
    """Use action markers; leave waits between completed actions unplotted."""
    all_times = [time for series in (feedback, commands) for values in series.values()
                 for time in values[0]]
    if not all_times:
        return []
    first_time, last_time = min(all_times), max(all_times)
    starts = [time for time, event, detail in events
              if event == "action" and detail.startswith("动作开始:")]
    if not starts:
        return []  # Do not invent boundaries when the phase events were not recorded.
    first_action = starts[0]
    startup_commands = [time for values in commands.values() for time in values[0]
                        if time < first_action]
    phases = []
    if startup_commands:
        # Include the startup motion and a short settling tail, not a long idle.
        startup_end = min(first_action, last_time, max(startup_commands) + 0.5)
        if startup_end > first_time:
            phases.append({"name": "STARTUP", "start": first_time, "end": startup_end,
                           "detail": "驱动启动"})

    current = None
    active_policy = None

    def close(time):
        nonlocal current
        if current is not None:
            end = min(time, last_time)
            if end > current["start"]:
                phases.append(dict(current, end=end))
            current = None

    def start(name, time, detail, force=False):
        nonlocal current
        if not force and current is not None and current["name"] == name:
            return
        close(time)
        current = {"name": name, "start": max(first_time, time), "detail": detail}

    recovery_steps = {
        "手部先回到准备姿态": 1,
        "发送抬起手指姿态": 2,
        "发送手指伸出姿态": 3,
        "发送手指收回姿态": 4,
        "手部回到准备姿态": 5,
    }
    for time, event, detail in events:
        if time > last_time:
            break
        if event == "guard_stop":
            close(time)
            active_policy = None
            continue
        if event != "action":
            continue
        action = re.match(r"动作开始:\s*([A-Z0-9_]+)", detail)
        policy = re.match(r"策略运行:\s*([A-Z0-9_]+)", detail)
        step = re.match(r"方块复位\(([^)]+)\):\s*步骤\s*(\d+)/\d+", detail)
        if action:
            active_policy = action.group(1)
            if active_policy in POLICIES:
                name = active_policy + "_GRASP"
            elif active_policy.startswith("RESET_OBJECT") and active_policy != "RESET_OBJECT_AGGRESSIVE":
                name = active_policy + "_STEP_1"
            else:
                name = active_policy
            start(name, time, detail, force=True)
        elif policy:
            active_policy = policy.group(1)
            start(active_policy, time, detail)
        elif detail.startswith("固定翻转: 手指移动到轨迹起始姿态"):
            active_policy = "FIXED_FLIP"
            start("FIXED_FLIP_PREPARE", time, detail)
        elif step:
            mode = step.group(1)
            if active_policy and active_policy.startswith("RESET_OBJECT"):
                prefix = active_policy
            else:
                prefix = "RESET_OBJECT_" + re.sub(r"[^A-Z0-9_]+", "_", mode.upper())
            start(prefix + "_STEP_" + step.group(2), time, detail)
        elif detail.startswith("边缘恢复:"):
            text = detail.split(":", 1)[1].strip()
            if text in recovery_steps:
                start("EDGE_RECOVERY_STEP_{}".format(recovery_steps[text]), time, detail)
        elif (detail.startswith("手部复位:") and current is not None and
              current["name"] in POLICIES):
            # A preempted rotation/flip returns the hand before the next action.
            start(current["name"] + "_RETURN", time, detail)
        elif detail.startswith("动作分支结束:"):
            close(time)
            active_policy = None
    close(last_time)
    return phases


def clip_feedback(series, start, end):
    times = series[0]
    left, right = bisect_left(times, start), bisect_right(times, end)
    return [[v - start for v in times[left:right]]] + [values[left:right] for values in series[1:]]


def clip_commands(series, start, end):
    times, positions = series
    left, right = bisect_left(times, start), bisect_right(times, end)
    clipped_times = [t - start for t in times[left:right]]
    clipped_positions = positions[left:right]
    if left:
        # The last goal remains active until another target is transmitted.
        clipped_times.insert(0, 0.0)
        clipped_positions = [positions[left - 1]] + clipped_positions
    if clipped_times and clipped_times[-1] < end - start:
        clipped_times.append(end - start)
        clipped_positions.append(clipped_positions[-1])
    return clipped_times, clipped_positions


def finite_difference(times, values, max_gap=MAX_FEEDBACK_GAP_S):
    """Differentiate adjacent samples at their midpoint, without bridging gaps."""
    if len(times) != len(values):
        raise ValueError("Timestamps and samples must have the same length")
    output_times, output_values = [], []
    for index in range(1, len(times)):
        t0, t1 = times[index - 1], times[index]
        v0, v1 = values[index - 1], values[index]
        dt = t1 - t0
        if not (math.isfinite(t0) and math.isfinite(t1) and 0 < dt <= max_gap
                and math.isfinite(v0) and math.isfinite(v1)):
            # A NaN breaks the line instead of connecting unrelated samples.
            output_times.append(t1)
            output_values.append(float("nan"))
            continue
        output_times.append((t0 + t1) / 2.0)
        output_values.append((v1 - v0) / dt)
    return output_times, output_values


def estimate_acceleration(times, velocities, max_gap=MAX_FEEDBACK_GAP_S):
    return finite_difference(times, velocities, max_gap)


def windowed_difference(times, values, window_s=DEFAULT_DERIVATIVE_WINDOW_S, max_gap=MAX_FEEDBACK_GAP_S):
    """Estimate derivatives over a time window without crossing missing data.

    At each recorded sample use the nearest samples at or beyond half a
    window on either side, or the available boundary samples. The window can
    be asymmetric at the edges. A zero window uses adjacent-sample differences.
    """
    if len(times) != len(values):
        raise ValueError("Timestamps and samples must have the same length")
    if not math.isfinite(window_s) or window_s < 0:
        raise ValueError("Derivative window must be finite and nonnegative")
    if window_s == 0:
        return finite_difference(times, values, max_gap)
    result = [float("nan")] * len(times)
    start = 0
    while start < len(times):
        if not math.isfinite(times[start]) or not math.isfinite(values[start]):
            start += 1
            continue
        end = start + 1
        while end < len(times):
            dt = times[end] - times[end - 1]
            if not (math.isfinite(times[end]) and math.isfinite(values[end]) and 0 < dt <= max_gap):
                break
            end += 1
        if end - start >= 2:
            for index in range(start, end):
                left = max(start, bisect_right(times, times[index] - window_s / 2, start, index + 1) - 1)
                right = min(end - 1, bisect_left(times, times[index] + window_s / 2, index, end))
                dt = times[right] - times[left]
                if 0 < dt <= max_gap:
                    result[index] = (values[right] - values[left]) / dt
        start = end
    return list(times), result


def position_dynamics(times, positions, window_s=0):
    """Estimate target velocity and acceleration from recorded target positions."""
    velocity_time, velocity = windowed_difference(times, positions, window_s)
    acceleration_time, acceleration = windowed_difference(velocity_time, velocity, window_s)
    return (velocity_time, velocity), (acceleration_time, acceleration)


def dynamics_series(feedback_time, internal_target, actual_velocity, command_time, host_target, window_s):
    """Build the host, internal-target, and actual curves for both quantities."""
    host_velocity, host_acceleration = position_dynamics(command_time, host_target, window_s)
    internal_velocity, internal_acceleration = position_dynamics(feedback_time, internal_target, window_s)
    actual_acceleration = windowed_difference(feedback_time, actual_velocity, window_s)
    return {
        "velocity": (host_velocity, internal_velocity, (feedback_time, actual_velocity)),
        "acceleration": (host_acceleration, internal_acceleration, actual_acceleration),
    }


def observed_changes(times, speeds, accelerations):
    """Return the first readback and all subsequent setting changes in a phase."""
    if not (len(times) == len(speeds) == len(accelerations)):
        raise ValueError("Limit timestamps and samples must have the same length")
    changes = []
    previous = None
    for time, speed, acceleration in zip(times, speeds, accelerations):
        pair = (int(speed) if math.isfinite(speed) else None,
                int(acceleration) if math.isfinite(acceleration) else None)
        if pair == (None, None):
            continue
        if pair != previous:
            changes.append((time, *pair))
            previous = pair
    return changes


def describe_limit(changes, index):
    """Format readback values, treating acceleration zero as maximum acceleration."""
    values = [row[index] for row in changes]
    if not values or all(value is None for value in values):
        return "未记录"
    if any(value != values[0] for value in values):
        observed = sorted({value for value in values if value is not None})
        if len(observed) <= 3 and None not in values:
            raw = "/".join(str(value) for value in observed)
        else:
            raw = "{}–{}".format(min(observed), max(observed))
        return "raw={}（变化，见明细）".format(raw)
    value = values[0]
    if index == 1:
        if not 0 <= value <= 32767:
            return "raw={}（未换算）".format(value)
        return "{} ≈ {:.2f}°/s".format(value, value * SPEED_DEG_S_PER_RAW)
    if value == 0:
        return "0（最大加速度）"
    if not 0 < value <= 254:
        return "raw={}（未换算）".format(value)
    return "{} ≈ {:.2f}°/s²".format(value, value * ACCEL_DEG_S2_PER_RAW)


def break_feedback_gaps(times, values, max_gap=MAX_FEEDBACK_GAP_S):
    """Avoid drawing a line across missing motor feedback."""
    output_times, output_values = [], []
    for index, (time, value) in enumerate(zip(times, values)):
        if index and time - times[index - 1] > max_gap:
            output_times.append(time)
            output_values.append(float("nan"))
        output_times.append(time)
        output_values.append(value)
    return output_times, output_values


def tracking_errors(feedback_time, actual, internal_target, command_time, host_target):
    """Compare feedback with the most recently issued host goal and motor goal."""
    host_errors, internal_errors = [], []
    for time, position, target in zip(feedback_time, actual, internal_target):
        index = bisect_right(command_time, time) - 1
        host = host_target[index] if index >= 0 else float("nan")
        host_errors.append(position - host)
        internal_errors.append(position - target)
    return host_errors, internal_errors


def plot_cube_series(axis, samples, start, labels, angular=False):
    colors = ("#2565ae", "#e68613", "#39966a")
    if not samples:
        axis.text(0.5, 0.5, "本阶段没有记录方块位姿", transform=axis.transAxes,
                  ha="center", va="center", fontsize=9)
        return
    for idx, (label, color) in enumerate(zip(labels, colors)):
        times, values = [], []
        previous = None
        for time, position, rotation in samples:
            value = (rotation if angular else position)[idx]
            if previous and (time - previous[0] > 0.5 or
                             (angular and abs(value - previous[1]) > 180)):
                times.append(time - start)
                values.append(float("nan"))
            times.append(time - start)
            values.append(value)
            previous = (time, value)
        axis.plot(times, values, color=color, linewidth=1, marker=".", markersize=1, label=label)
    axis.legend(loc="best", ncol=3, fontsize=7)


def plot_phase(feedback, commands, cube, phase, output, quantity,
               derivative_window_s=DEFAULT_DERIVATIVE_WINDOW_S):
    start, end = phase["start"], phase["end"]
    titles = {"position": "位置", "tracking_error": "跟踪误差", "velocity": "速度", "acceleration": "加速度"}
    ylabels = {"position": "位置 (°)", "tracking_error": "位置误差 (°)", "velocity": "速度 (°/s)", "acceleration": "加速度 (°/s²)"}
    method = ("相邻采样差分" if derivative_window_s == 0 else
              "约 {:.2f} 秒时间窗口差分".format(derivative_window_s))
    notes = {
        "position": "位置零点为 2048 步。上位机目标采用实际发送的目标；内部目标与实际位置来自电机反馈。",
        "tracking_error": "误差 = 实际位置 − 目标位置；上位机目标取反馈时刻之前最近一次发送的目标。",
        "velocity": "上位机与内部目标速度由目标位置{}估算；实际速度采用电机反馈。".format(method),
        "acceleration": "目标加速度由位置两次{}估算；实际加速度由速度反馈{}估算。".format(method, method),
    }
    if quantity not in titles:
        raise ValueError("Unknown plot quantity: {}".format(quantity))
    figure = plt.figure(figsize=(20, 16))
    figure.subplots_adjust(left=0.055, right=0.99, bottom=0.055, top=0.89, wspace=0.22, hspace=0.62)
    grid = figure.add_gridspec(5, 4, height_ratios=[1, 1, 1, 1, 1.1])
    figure.suptitle("{}  |  {}  |  记录时间 {:.2f}–{:.2f} 秒".format(
        phase["name"], titles[quantity], start, end),
                    fontsize=16, y=0.993)
    handles = [Line2D([0], [0], color="#e68613", lw=1, label="上位机目标"),
               Line2D([0], [0], color="#39966a", lw=1, ls="--", label="电机内部目标"),
               Line2D([0], [0], color="#2565ae", lw=1.2, label="实际反馈")]
    if quantity == "tracking_error":
        handles = [Line2D([0], [0], color="#e68613", lw=1, label="实际 − 上位机目标"),
                   Line2D([0], [0], color="#39966a", lw=1, ls="--", label="实际 − 电机内部目标")]
    first_axis = None
    limit_rows = []
    for motor_id in range(16):
        axis = figure.add_subplot(grid[motor_id // 4, motor_id % 4], sharex=first_axis)
        if first_axis is None:
            first_axis = axis
        feedback_time, actual, internal_target, velocity, speeds, accelerations = clip_feedback(
            feedback[motor_id], start, end)
        if quantity == "position":
            command_time, host_target = clip_commands(commands[motor_id], start, end)
            axis.step(command_time, host_target, where="post", color="#e68613", linewidth=1)
            axis.plot(*break_feedback_gaps(feedback_time, internal_target), "--", color="#39966a", linewidth=0.9)
            axis.plot(*break_feedback_gaps(feedback_time, actual), color="#2565ae", linewidth=1.1)
        elif quantity == "tracking_error":
            command_time, host_target = clip_commands(commands[motor_id], start, end)
            host_error, internal_error = tracking_errors(feedback_time, actual, internal_target,
                                                         command_time, host_target)
            axis.plot(*break_feedback_gaps(feedback_time, host_error), color="#e68613", linewidth=1)
            axis.plot(*break_feedback_gaps(feedback_time, internal_error), "--", color="#39966a", linewidth=0.9)
            axis.axhline(0, color="#999999", linewidth=0.5)
        else:
            # Use only actual recorded commands, not the artificial start/end
            # points inserted by clip_commands for drawing a position step.
            real_command_time, real_host_target = clip_feedback(commands[motor_id], start, end)
            host, internal, actual_series = dynamics_series(feedback_time, internal_target, velocity,
                                                             real_command_time, real_host_target,
                                                             derivative_window_s)[quantity]
            axis.plot(*break_feedback_gaps(*host), color="#e68613", linewidth=1)
            axis.plot(*break_feedback_gaps(*internal), "--", color="#39966a", linewidth=0.9)
            axis.plot(*break_feedback_gaps(*actual_series), color="#2565ae", linewidth=1.1)
            if not any(math.isfinite(value) for series in (host, internal, actual_series) for value in series[1]):
                axis.text(0.5, 0.5, "有效样本不足", transform=axis.transAxes,
                          ha="center", va="center", fontsize=8)
            axis.axhline(0, color="#999999", linewidth=0.5)
        changes = observed_changes(feedback_time, speeds, accelerations)
        for time, speed, accel in changes:
            speed_dps = speed * SPEED_DEG_S_PER_RAW if speed is not None and 0 <= speed <= 32767 else ""
            accel_dps2 = accel * ACCEL_DEG_S2_PER_RAW if accel is not None and 0 < accel <= 254 else ""
            limit_rows.append({"phase": phase["name"], "motor_id": motor_id,
                               "time_in_phase_s": "{:.6f}".format(time),
                               "session_elapsed_s": "{:.6f}".format(start + time),
                               "speed_raw": "" if speed is None else speed,
                               "speed_limit_deg_s": "{:.3f}".format(speed_dps) if speed_dps != "" else "",
                               "accel_raw": "" if accel is None else accel,
                               "accel_setting_deg_s2": "{:.3f}".format(accel_dps2) if accel_dps2 != "" else "",
                               "note": "accel=0 means maximum acceleration" if accel == 0 else ""})
        # Exact setting-change times and values are retained in phase_limits.csv.
        for time, _speed, _accel in changes[1:]:
            axis.axvline(time, color="#777777", linestyle=":", linewidth=0.6)
        axis.set_title("ID {}   速度设定: {}\n加速度设定: {}".format(
            motor_id, describe_limit(changes, 1), describe_limit(changes, 2)), fontsize=8, pad=5)
        axis.set_xlim(0, max(end - start, 0.01))
        axis.set_ylabel(ylabels[quantity], fontsize=8)
        axis.grid(True, alpha=0.25)
        axis.tick_params(labelsize=8)
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3, fontsize=10)
    figure.text(0.5, 0.935,
                "设定值为该阶段电机寄存器回读（原始值 ≈ 换算值）；灰色虚线表示设定发生变化。",
                ha="center", fontsize=10)
    cube_samples = [item for item in cube if start <= item[0] <= end]
    cube_pos = figure.add_subplot(grid[4, :2], sharex=first_axis)
    cube_rot = figure.add_subplot(grid[4, 2:], sharex=first_axis)
    plot_cube_series(cube_pos, cube_samples, start, ("x", "y", "z"))
    plot_cube_series(cube_rot, cube_samples, start, ("roll", "pitch", "yaw"), angular=True)
    for axis, title, ylabel in ((cube_pos, "方块中心（世界坐标系）", "位置 (mm)"),
                                (cube_rot, "方块姿态", "角度 (°)")):
        axis.set_title(title, fontsize=10)
        axis.set_ylabel(ylabel, fontsize=8)
        axis.set_xlabel("阶段开始后的时间（秒）")
        axis.tick_params(labelsize=8)
        axis.grid(True, alpha=0.25)
    figure.text(0.5, 0.015, notes[quantity], ha="center", fontsize=10)
    figure.savefig(output, dpi=120)
    plt.close(figure)
    return len(cube_samples), limit_rows


def plot_session(directory, output=None, derivative_window_s=DEFAULT_DERIVATIVE_WINDOW_S,
                 position_error_only=False):
    if not math.isfinite(derivative_window_s) or derivative_window_s < 0:
        raise ValueError("Derivative window must be finite and nonnegative")
    directory = Path(directory).expanduser()
    optional = ("motor_internal_target_deg", "velocity_deg_s", "speed_raw", "accel_raw")
    feedback = read_series(directory / "motors.csv",
                           ["elapsed_s", "position_deg", "motor_internal_target_deg", "velocity_deg_s",
                            "speed_raw", "accel_raw"], optional_columns=optional)
    commands = read_series(directory / "commands.csv", ["elapsed_s", "target_deg"])
    cube = read_cube(directory / "cube_pose.csv")
    phases = find_phases(read_events(directory / "events.csv"), feedback, commands)
    output = Path(output).expanduser() if output else directory / "phase_plots"
    if output.suffix.lower() == ".png":
        raise ValueError("Each phase has its own image; --output must be a directory, not a .png file")
    output.mkdir(parents=True, exist_ok=True)
    quantities = ("position", "tracking_error") if position_error_only else ("position", "velocity", "acceleration")
    for quantity in quantities:
        (output / quantity).mkdir(exist_ok=True)
    index, limits = [], []
    for number, phase in enumerate(phases, 1):
        filename = "{:02d}_{}.png".format(number, phase["name"])
        paths = {quantity: str(Path(quantity) / filename)
                 for quantity in quantities}
        cube_count = 0
        for quantity, relative_path in paths.items():
            cube_count, phase_limits = plot_phase(feedback, commands, cube, phase,
                                                  output / relative_path, quantity, derivative_window_s)
            if quantity == "position":
                for row in phase_limits:
                    row["file"] = paths["position"]
                limits.extend(phase_limits)
            print("Saved {}".format(output / relative_path), flush=True)
        index.append({"file": paths["position"], "velocity_file": paths.get("velocity", ""),
                      "acceleration_file": paths.get("acceleration", ""),
                      "tracking_error_file": paths.get("tracking_error", ""), "phase": phase["name"],
                      "derivative_window_s": "{:.3f}".format(derivative_window_s),
                      "start_s": "{:.6f}".format(phase["start"]),
                      "end_s": "{:.6f}".format(phase["end"]),
                      "duration_s": "{:.6f}".format(phase["end"] - phase["start"]),
                      "cube_samples": cube_count, "start_event": phase["detail"]})
    with (output / "phase_index.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "velocity_file", "acceleration_file", "tracking_error_file", "phase",
                                                     "derivative_window_s", "start_s", "end_s", "duration_s",
                                                     "cube_samples", "start_event"])
        writer.writeheader()
        writer.writerows(index)
    with (output / "phase_limits.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "phase", "motor_id", "time_in_phase_s",
                                                     "session_elapsed_s", "speed_raw", "speed_limit_deg_s",
                                                     "accel_raw", "accel_setting_deg_s2", "note"])
        writer.writeheader()
        writer.writerows(limits)
    if not phases:
        print("No plottable phases; check motor data and events.csv", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_directory", help="Directory containing motors.csv, commands.csv and events.csv")
    parser.add_argument("--output-dir", "--output", dest="output", help="Output directory; defaults to phase_plots")
    parser.add_argument("--derivative-window", type=float, default=DEFAULT_DERIVATIVE_WINDOW_S,
                        help="seconds for windowed derivatives (default: 0.2); use 0 for adjacent samples")
    parser.add_argument("--position-error-only", action="store_true",
                        help="only generate phase position and tracking error plots")
    args = parser.parse_args()
    plot_session(args.session_directory, args.output, args.derivative_window, args.position_error_only)


if __name__ == "__main__":
    main()
