#!/usr/bin/env python3
"""Export the first 100 Hz throw from a saved LEAP Hand simulation trace."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ACTUATORS = (
    "if_mcp_act", "if_rot_act", "if_pip_act", "if_dip_act",
    "mf_mcp_act", "mf_rot_act", "mf_pip_act", "mf_dip_act",
    "rf_mcp_act", "rf_rot_act", "rf_pip_act", "rf_dip_act",
    "th_cmc_act", "th_axl_act", "th_mcp_act", "th_ipl_act",
)
EXPECTED_COLUMNS = (
    "time", "ball_xyz", "ball_quaternion_wxyz", "ball_linear_velocity",
    "ball_angular_velocity", "hand_palm_floor", "if_mf_rf_th_contact",
    "motor_target", "motor_position", "motor_velocity", "motor_torque",
    "torque_lower", "torque_upper",
)
TARGET_START = 21
FIRST_SHOT_DURATION = 1.2


def extract(path):
    """Return command times and targets; trace rows are sampled after mj_step."""
    with np.load(path, allow_pickle=False) as trace:
        if tuple(trace["motor_names"].tolist()) != ACTUATORS:
            raise ValueError("轨迹执行器名称或顺序与预期不符")
        if tuple(trace["columns"].tolist()) != EXPECTED_COLUMNS:
            raise ValueError("轨迹列定义与预期不符")
        samples = np.asarray(trace["samples"], dtype=float)
        period = float(trace["control_period_s"])
        dt = float(trace["physics_dt_s"])
        shots = np.asarray(trace["shot_times_s"], dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 117 or not np.isfinite(samples).all():
        raise ValueError("轨迹数据形状不符或包含非有限数值")
    if not np.isclose(period, 0.01, atol=1e-10) or not 0 < dt <= period:
        raise ValueError("轨迹不是预期的 100 Hz 控制数据")
    if len(shots) == 0 or not np.isfinite(shots).all():
        raise ValueError("轨迹缺少有效的起抛时间")
    # The controller writes targets before a physics step; the saved sample
    # timestamp is after that step, so subtract dt to recover command time.
    time = samples[:, 0] - dt - shots[0]
    mask = (time >= -1e-8) & (time <= FIRST_SHOT_DURATION + 1e-8)
    time, targets = time[mask], samples[mask, TARGET_START:TARGET_START + 16]
    expected = np.arange(round(FIRST_SHOT_DURATION / period) + 1) * period
    if len(time) != len(expected) or not np.allclose(time, expected, atol=1e-8, rtol=0):
        raise ValueError("第一次拨球的 0–1.2 秒轨迹不完整或采样时间不均匀")
    return expected, targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="仿真保存的 .npz 轨迹")
    parser.add_argument("output", type=Path, help="新建的 CSV 文件")
    args = parser.parse_args()
    time, targets = extract(args.trace)
    metadata_path = args.output.with_suffix(".json")
    if args.output.exists() or metadata_path.exists():
        raise FileExistsError("输出 CSV 或同名元数据已存在")
    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("time_s", *ACTUATORS))
        for t, row in zip(time, targets):
            writer.writerow((f"{t:.2f}", *(f"{value:.9f}" for value in row)))
    metadata = {
        "description": "仿真轨迹的第一次拨球及接球目标",
        "source_trace": str(args.trace),
        "source_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        "csv_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "sample_period_s": 0.01,
        "duration_s": FIRST_SHOT_DURATION,
        "frames": len(time),
        "note": "仿真目标角，单位 rad；不是实机编码器位置，也不包含多次循环控制。",
    }
    with metadata_path.open("x", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(f"已导出 {len(time)} 帧：{args.output}；来源：{metadata_path}")


if __name__ == "__main__":
    main()
