#!/usr/bin/env python3
"""Extract recorded policy broadcasts for replay without contacting hardware."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import shlex
import sys


ROOT = Path(__file__).resolve().parent.parent
SESSIONS = Path.home() / "inhand_ws/logs/motor_sessions"
OUTPUT = ROOT / "scripts/trajectories"
POLICIES = {"ROT_CW", "ROT_CCW", "FLIP_IN", "FLIP_OUT"}


def resolve_session(spec):
    candidate = Path(spec).expanduser()
    if candidate.is_dir():
        return candidate.resolve()
    dirs = sorted((p for p in SESSIONS.iterdir() if p.is_dir()), reverse=True)
    if spec == "latest":
        if not dirs:
            raise ValueError("没有找到记录目录")
        return dirs[0]
    matches = [p for p in dirs if p.name.startswith(spec)]
    if len(matches) != 1:
        raise ValueError("运行目录匹配到 {} 个：{}".format(len(matches), ", ".join(p.name for p in matches)))
    return matches[0]


def read_commands(path, ids):
    grouped = {}
    last_time = None
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            at = Decimal(row["elapsed_s"])
            last_time = at if last_time is None else max(at, last_time)
            motor_id = int(row["motor_id"])
            if motor_id not in ids:
                continue
            group = grouped.setdefault(at, {})
            if motor_id in group:
                raise ValueError("同一时间戳重复记录了 ID {} 的目标：{}".format(motor_id, at))
            group[motor_id] = int(row["target_ticks"])
    if last_time is None:
        raise ValueError("commands.csv 没有记录")
    return grouped, last_time


def read_policy_phases(path, last_time):
    phases = []
    active = None
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: Decimal(row["elapsed_s"]))
    for row in rows:
        at = Decimal(row["elapsed_s"])
        event, detail = row["event"], row["detail"]
        policy = re.match(r"策略运行:\s*([A-Z0-9_]+)", detail) if event == "action" else None
        boundary = (event in ("guard_stop", "stop") or
                    (event == "action" and (policy or detail.startswith("动作开始:") or
                     detail.startswith("动作分支结束:") or detail.startswith("手部复位:"))))
        if active is not None and boundary:
            active.update(end=min(at, last_time), end_event=event, end_detail=detail)
            if active["end"] > active["start"]:
                phases.append(active)
            active = None
        if policy and policy.group(1) in POLICIES and at <= last_time:
            active = {"name": policy.group(1), "start": at, "timestamp": row["timestamp"],
                      "start_detail": detail}
    if active is not None and last_time > active["start"]:
        active.update(end=last_time, end_event="end_of_recording", end_detail="记录结束")
        phases.append(active)
    return phases


def phase_match(name, selector):
    return name.startswith(selector + "_") if selector in ("ROT", "FLIP") else name == selector


def read_feedback(path, ids, first, last):
    before = {}
    settings = {i: {"speed_raw": set(), "accel_raw": set()} for i in ids}
    peak = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            motor_id, at = int(row["motor_id"]), Decimal(row["elapsed_s"])
            if motor_id not in settings:
                continue
            if at < first:
                if motor_id not in before or at > Decimal(before[motor_id]["elapsed_s"]):
                    before[motor_id] = row
            elif at <= last:
                for key in ("speed_raw", "accel_raw"):
                    if row.get(key, "") != "":
                        settings[motor_id][key].add(int(row[key]))
                if row.get("host_tracking_error_deg", ""):
                    if (motor_id not in peak or abs(float(row["host_tracking_error_deg"])) >
                            abs(float(peak[motor_id]["host_tracking_error_deg"]))):
                        peak[motor_id] = {key: row.get(key, "") for key in (
                            "elapsed_s", "host_target_deg", "motor_internal_target_deg",
                            "position_deg", "host_tracking_error_deg")}
    if set(before) != set(ids):
        raise ValueError("缺少首帧之前的反馈：ID {}".format(sorted(set(ids) - set(before))))
    initial = {}
    for motor_id in ids:
        row = before[motor_id]
        initial[str(motor_id)] = {key: row.get(key, "") for key in (
            "elapsed_s", "position_ticks", "position_deg", "motor_internal_target_ticks",
            "velocity_deg_s", "speed_raw", "accel_raw")}
        initial[str(motor_id)]["age_before_first_frame_ms"] = float((first - Decimal(row["elapsed_s"])) * 1000)
        for key in ("speed_raw", "accel_raw"):
            if row.get(key, "") != "":
                settings[motor_id][key].add(int(row[key]))
    return initial, settings, peak


def extract(args):
    ids = sorted(args.ids)
    if not ids or len(ids) != len(set(ids)) or any(i not in range(16) for i in ids):
        raise ValueError("--ids 必须是不重复的 0–15 电机 ID")
    session = resolve_session(args.session)
    commands, last_time = read_commands(session / "commands.csv", set(ids))
    phases = read_policy_phases(session / "events.csv", last_time)
    if args.list:
        print("运行目录：{}".format(session))
        for i, p in enumerate(phases, 1):
            print("{}: {}  {}  会话 {:.3f}–{:.3f}s".format(i, p["name"], p["timestamp"], p["start"], p["end"]))
        if not phases:
            print("没有找到策略运行阶段。")
        return None
    candidates = [p for p in phases if phase_match(p["name"], args.phase)]
    if not candidates:
        raise ValueError("没有找到 {} 策略阶段；用 --list 查看".format(args.phase))
    if args.number == 0:
        raise ValueError("--number 从 1 开始；-1 表示最后一个")
    try:
        phase = candidates[args.number - 1 if args.number > 0 else args.number]
    except IndexError:
        raise ValueError("{} 阶段只有 {} 段".format(args.phase, len(candidates)))
    begin = phase["start"] + args.start_offset
    finish = phase["end"] if args.end_offset is None else phase["start"] + args.end_offset
    if args.start_offset < 0 or begin < phase["start"] or finish > phase["end"] or begin >= finish:
        raise ValueError("截取范围须位于阶段内，且结束时间大于开始时间")
    selected = [(t, commands[t]) for t in sorted(commands) if begin <= t <= finish]
    if len(selected) < 2:
        raise ValueError("所选范围内不足两帧目标")
    for at, targets in selected:
        if set(targets) != set(ids):
            raise ValueError("时间 {} 的目标缺少 ID {}，无法同步重放".format(at, sorted(set(ids) - set(targets))))
    first, last = selected[0][0], selected[-1][0]
    initial, settings, peak = read_feedback(session / "motors.csv", ids, first, last)
    settings_json = {str(i): {key: sorted(values) for key, values in settings[i].items()} for i in ids}
    combined = {key: set().union(*(settings[i][key] for i in ids)) for key in ("speed_raw", "accel_raw")}
    common = {key: next(iter(values)) if len(values) == 1 and all(settings[i][key] for i in ids) else None
              for key, values in combined.items()}
    source_range = {str(i): [min((targets[i] - 2048) * 360 / 4096 for _, targets in selected),
                             max((targets[i] - 2048) * 360 / 4096 for _, targets in selected)] for i in ids}
    metadata = {"source_session": str(session), "source_phase": phase["name"],
                "source_action_elapsed_s": str(phase["start"]), "source_phase_start_timestamp": phase["timestamp"],
                "source_phase_end_event": phase["end_event"], "source_phase_end_detail": phase["end_detail"],
                "source_first_frame_elapsed_s": str(first), "source_last_frame_elapsed_s": str(last),
                "frame_count": len(selected), "duration_s": str(last - first), "motor_ids": ids,
                "source_speed_raw": common["speed_raw"], "source_accel_raw": common["accel_raw"],
                "source_settings_by_motor": settings_json, "initial_feedback": initial,
                "command_range_deg": source_range, "peak_tracking_error_by_motor": {str(i): v for i, v in peak.items()},
                "original_peak_id5": peak.get(5),
                "note": "Original broadcast targets and timestamps; initial feedback is asynchronous."}
    if args.output is None:
        label = "{}_{}_{}_ids{}".format(session.name, phase["name"], phases.index(phase) + 1,
                                        "_".join(map(str, ids)))
        if args.start_offset != 0 or args.end_offset is not None:
            label += "_{}-{}s".format(args.start_offset, args.end_offset if args.end_offset is not None else "end")
        destination = OUTPUT / (label + ".csv")
    else:
        destination = args.output.expanduser().resolve()
    if destination.suffix.lower() != ".csv":
        raise ValueError("输出文件须以 .csv 结尾")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = ["relative_s", "source_elapsed_s"]
    for i in ids:
        fields.extend(["id{}_target_ticks".format(i), "id{}_target_deg".format(i)])
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for at, targets in selected:
            row = {"relative_s": str(at - first), "source_elapsed_s": str(at)}
            for i in ids:
                row.update({"id{}_target_ticks".format(i): targets[i],
                            "id{}_target_deg".format(i): round((targets[i] - 2048) * 360 / 4096, 6)})
            writer.writerow(row)
    destination.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已提取 {}：{}，{} 帧，{:.3f} 秒，电机 {}".format(
        phase["name"], phase["timestamp"], len(selected), float(last - first), ids))
    print("原记录速度 raw={}，加速度 raw={}；结束事件 {}。".format(
        common["speed_raw"], common["accel_raw"], phase["end_event"]))
    for i in ids:
        if i in peak:
            print("ID {} 原始最大目标与反馈偏差 {:.2f}°".format(i, abs(float(peak[i]["host_tracking_error_deg"]))))
    print("轨迹：{}".format(destination))
    print("运行重放：/usr/bin/python3 {} --trajectory {}".format(
        shlex.quote(str(ROOT / "scripts/FT_flip_replay_test.py")), shlex.quote(str(destination))))
    return destination


def main():
    parser = argparse.ArgumentParser(description="从正式运行记录提取策略目标，不连接电机")
    parser.add_argument("--session", default="latest", help="运行目录、目录名前缀或 latest（默认）")
    parser.add_argument("--list", action="store_true", help="列出本次运行的策略阶段")
    parser.add_argument("--phase", choices=("ROT", "ROT_CW", "ROT_CCW", "FLIP", "FLIP_IN", "FLIP_OUT"),
                        default="ROT", help="阶段类型，ROT 表示旋转，FLIP 表示翻转")
    parser.add_argument("--number", type=int, default=-1, help="同类型阶段编号，从 1 开始；默认 -1（最后一段）")
    parser.add_argument("--ids", type=int, nargs="+", default=[1, 5, 9], help="需要提取的电机 ID，默认 1 5 9")
    parser.add_argument("--start-offset", type=Decimal, default=Decimal(0), help="从阶段开始后多少秒截取")
    parser.add_argument("--end-offset", type=Decimal, help="在阶段开始后多少秒结束截取")
    parser.add_argument("--output", type=Path, help="指定输出 CSV 路径；旁边会生成同名 JSON")
    args = parser.parse_args()
    try:
        extract(args)
    except (OSError, ValueError, KeyError, InvalidOperation) as exc:
        print("提取失败：{}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
