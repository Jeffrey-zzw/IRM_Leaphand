#!/usr/bin/env python3
"""Replan and validate the two-finger reset on several simulated cube poses."""
import argparse
import json
import math
from pathlib import Path

import isaacgym  # Must precede torch.
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from leapsim.experiments.fixed_flip.search import free_case, setup
from leapsim.experiments.reset_target_flip.evaluate import set_initial_states
from compare_middle_thumb import GOAL_XY, make_plan
from replay_baseline import CASES, ROOT, read_record


OUT = Path(__file__).resolve().parent / "results/middle_thumb_validation"
CASES_OFFSETS = [(0, 0, 0), (5, 0, 0), (-5, 0, 0), (0, 5, 0), (0, -5, 0),
                 (5, 5, 0), (5, -5, 0), (-5, 5, 0), (-5, -5, 0),
                 (0, 0, 5), (0, 0, -5), (12, 0, 0), (0, 15, 0)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal-x", type=float, default=float(GOAL_XY[0]), help="goal X in metres")
    parser.add_argument("--goal-y", type=float, default=float(GOAL_XY[1]), help="goal Y in metres")
    parser.add_argument("--virtual-cube-length", type=float, default=.05, help="IK cube length in metres")
    parser.add_argument("--height-bias", type=float, default=.01, help="IK fingertip height bias in metres")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    goal_xy = np.array([args.goal_x, args.goal_y])
    if not np.isfinite(goal_xy).all() or not math.isfinite(args.virtual_cube_length) or \
            not math.isfinite(args.height_bias) or args.virtual_cube_length <= 0:
        parser.error("goal and IK values must be finite, and cube length must be positive")
    begin, a, b, end = CASES["second"]
    cube, _, q0, _, pose = read_record(ROOT, begin, end)
    q0 = np.asarray(q0)
    cases, plans = [], []
    for dx, dy, dyaw in CASES_OFFSETS:
        quat = (Rotation.from_euler("z", dyaw, degrees=True) * Rotation.from_quat(pose[3:])).as_quat()
        pose_variant = [pose[0] + dx / 1000, pose[1] + dy / 1000, pose[2], *quat]
        cases.append({"name": str((dx, dy, dyaw)), "cube_ros_xyz_m": pose_variant[:3],
                      "cube_quat_xyzw": pose_variant[3:], "grasp_q": q0.tolist()})
        plans.append(make_plan(pose_variant, q0, args.virtual_cube_length, args.height_bias,
                               "middle_thumb", goal_xy))
    cases.append(free_case(q0.tolist()))
    print("Replanned {} initial poses".format(len(plans)), flush=True)
    env, _ = setup(42, len(cases))
    qinit, _, expected = set_initial_states(env, cases, q0.tolist(), "direct")
    zeros = torch.zeros((len(cases), 16), device=env.device)
    env.forced_targets = qinit
    env.step(zeros)
    dot = min(1., abs(float(torch.dot(expected[-1, 3:7], env.object_pose[-1, 3:7]))))
    free_deg = math.degrees(2 * math.acos(dot))
    free_xy = float(torch.linalg.norm(expected[-1, :2] - env.object_pose[-1, :2]) * 1000)
    if free_deg > 1 or free_xy > 1:
        raise RuntimeError("Free-space simulator initialization failed")
    for _ in range(4):
        env.step(zeros)
    start = env.object_pose[:-1, :7].cpu().numpy().copy()
    total = end - begin
    t2, t3 = a - begin, b - begin
    history, times, tip_forces = [], [], []
    for step in range(math.ceil(total / env.control_dt) + 1):
        t = min(step * env.control_dt, total)
        targets = []
        for q1, q2 in plans:
            if t < t2:
                f = min(t / 1.5, 1.)
                q = (1 - f) * q0 + f * q1
            elif t < t3:
                f = min((t - t2) / 1.5, 1.)
                q = (1 - f) * q1 + f * q2
            else:
                f = min((t - t3) / 1.5, 1.)
                q = (1 - f) * q2 + f * q0
            targets.append(q.tolist())
        targets.append(q0.tolist())
        env.forced_targets = torch.tensor(targets, dtype=torch.float, device=env.device)
        env.step(zeros)
        history.append(env.object_pose[:-1, :7].cpu().numpy().copy())
        tip_forces.append(env.fingertip_soft_force[:-1].cpu().numpy().copy())
        times.append(t + env.control_dt)
    history, times, tip_forces = np.asarray(history), np.asarray(times), np.asarray(tip_forces)
    results = []
    for i, offset in enumerate(CASES_OFFSETS):
        first, last = start[i, :2], history[-1, i, :2]
        first_error = float(np.linalg.norm(first - goal_xy) * 1000)
        last_error = float(np.linalg.norm(last - goal_xy) * 1000)
        up = float(Rotation.from_quat(history[-1, i, 3:7]).as_matrix()[2, 2])
        min_z = float((history[:, i, 2].min() - .5) * 1000)
        forces = np.linalg.norm(tip_forces[:, i], axis=-1)
        ok = bool(last_error <= 5 and up >= math.cos(math.radians(15)) and min_z >= 75)
        item = {"offset_mm_deg": offset, "start_xy_mm": (first * 1000).tolist(),
                "end_xy_mm": (last * 1000).tolist(), "initial_error_mm": first_error,
                "final_error_mm": last_error, "final_up_dot": up, "min_center_z_mm": min_z,
                "peak_tip_net_force_N_index_thumb_middle_ring": forces.max(axis=0).tolist(),
                "within_5mm_upright_and_on_platform": ok}
        results.append(item)
        print("offset {:>13} -> end ({:6.1f}, {:6.1f}) mm, error {:5.1f} mm {}".format(
            str(offset), last[0] * 1000, last[1] * 1000, last_error, "OK" if ok else "MISS"), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "cube_history.npz", time_s=times, object_pose=history,
                        start_object_pose=start)
    summary = {"source_session": str(ROOT), "source_cube_pose": cube, "goal_xy_m": goal_xy.tolist(),
               "virtual_cube_length_m": args.virtual_cube_length, "height_bias_m": args.height_bias,
               "replanned_each_pose": True,
               "free_space_error_mm": free_xy, "free_space_error_deg": free_deg,
               "result_count": len(results), "within_5mm_upright_count": sum(x["within_5mm_upright_and_on_platform"] for x in results),
               "cases": results, "limitations": ["Simulator contacts do not match the real reset quantitatively.",
               "A nominal initial hand pose is reused across cases; measured robot assembly differences are not modeled.",
               "Fixed open-loop plan per case: no live vision correction during the movement.",
               "Net tip force may come from contacts other than the cube; no physical robot or servo dynamics modeled."]}
    (args.output / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Finished {}/{}; results {}".format(summary["within_5mm_upright_count"], len(results), args.output), flush=True)


if __name__ == "__main__":
    main()
