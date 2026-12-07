#!/usr/bin/env python3
"""Plot validated FLIP_OUT simulations; this reads files and never starts ROS."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["AR PL UMing CN", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_run(directory):
    directory = Path(directory)
    data = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    if data.get("valid") is False or not data.get("free_space_initialization_check"):
        raise ValueError("This is not a validated run: " + str(directory))
    series = defaultdict(list)
    with (directory / "cube_trajectories.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            series[row["case"]].append(row)
    return data, series


def angle(row):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(row["face_B_up_dot"])))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smooth", type=Path, required=True)
    parser.add_argument("--recorded", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, series = load_run(args.smooth)
    replay, replay_series = load_run(args.recorded)
    if data["settings"]["approach_mode"] != "smooth" or replay["settings"]["approach_mode"] != "direct":
        raise ValueError("Expected a smooth run and a direct recorded-start run")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    fig.suptitle("FLIP_OUT 仿真：复位目标位置对比（A 面到 B 面）", fontsize=15, weight="bold")
    colors = {(0, 0): "#124e96", (2, 0): "#e3773f", (-2, 0): "#7a5cab",
              (0, 2): "#229763", (0, -2): "#c55862"}

    for col, group in enumerate(("current", "original")):
        ax = axes[0, col]
        position = data[group + "_reset_xy_m"]
        title = "当前目标" if group == "current" else "原始目标"
        ax.set_title("{}: ({:.1f}, {:.1f}) mm".format(title, position[0]*1000, position[1]*1000))
        for case in (c for c in data["cases"] if c["group"] == group):
            key = tuple(case["offset_mm"])
            rows = series[case["name"]]
            ax.plot([float(r["flip_s"]) for r in rows], [angle(r) for r in rows],
                    color=colors[key], linewidth=2 if key == (0, 0) else 1.2,
                    alpha=1 if key == (0, 0) else 0.7,
                    label="位置偏移 ({:+d}, {:+d}) mm".format(*key))
        ax.axhline(math.degrees(math.acos(.965)), color="#ad3333", linestyle="--", linewidth=1,
                   label="B 面朝上判定阈值")
        ax.set(xlabel="策略开始后的时间（秒）", ylabel="B 面法向与竖直方向夹角（度）",
               xlim=(0, 10), ylim=(0, 180))
        ax.grid(alpha=.25)
        ax.legend(fontsize=8, ncol=2, loc="upper right")

    ax = axes[1, 0]
    for case in (c for c in data["cases"] if c["group"] == "current"):
        key = tuple(case["offset_mm"])
        rows = series[case["name"]]
        ax.plot([1000*float(r["x_sim_m"]) for r in rows], [1000*float(r["y_sim_m"]) for r in rows],
                color=colors[key], linewidth=2 if key == (0, 0) else 1.2, alpha=.8,
                label="位置偏移 ({:+d}, {:+d})".format(*key))
        ax.scatter([case["cube_ros_xyz_m"][0]*1000], [case["cube_ros_xyz_m"][1]*1000],
                   marker="o", color=colors[key], s=25)
        if case["first_B_up_stable_0_2s"] is not None:
            goal_row = min(rows, key=lambda r: abs(float(r["flip_s"]) - case["first_B_up_stable_0_2s"]))
            ax.scatter([float(goal_row["x_sim_m"])*1000], [float(goal_row["y_sim_m"])*1000],
                       marker="x", color=colors[key], s=40)
    ax.set_title("当前目标：方块 XY 轨迹（圆点：开始；叉号：B 面朝上）")
    ax.set(xlabel="世界坐标 X（mm）", ylabel="世界坐标 Y（mm）")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1, 1]
    for name, source, label, color in (
        ("current_+0_+0mm", series, "当前目标，平滑抓取", "#124e96"),
        ("recorded_policy_start", replay_series, "实机记录起点，近似重放", "#bb5a28"),
    ):
        if name not in source:
            raise ValueError("Missing case " + name)
        rows = source[name]
        ax.plot([float(r["flip_s"]) for r in rows], [angle(r) for r in rows],
                label=label, color=color, linewidth=2)
    ax.axhline(math.degrees(math.acos(.965)), color="#ad3333", linestyle="--", linewidth=1,
               label="B 面朝上判定阈值")
    ax.set_title("实机记录起点对照")
    ax.set(xlabel="策略开始后的时间（秒）", ylabel="B 面法向与竖直方向夹角（度）",
           xlim=(0, 10), ylim=(0, 180))
    ax.grid(alpha=.25)
    ax.legend(fontsize=9)

    fig.text(.5, -.01,
             "使用固定仿真物理参数；未模拟相机遮挡和实机 HLS 电机动态。"
             "为观察后续轨迹，首次成功后仿真仍继续运行。",
             ha="center", fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(args.output)


if __name__ == "__main__":
    main()
