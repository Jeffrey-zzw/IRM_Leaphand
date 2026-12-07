#!/usr/bin/env python3
"""Compare middle-finger/thumb object reset plans in Isaac Gym only."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path

import isaacgym  # Must precede torch.
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from leapsim.experiments.fixed_flip.search import free_case, setup
from leapsim.experiments.reset_target_flip.evaluate import set_initial_states
from compare_thumb import solve
from replay_baseline import CASES, ROOT, read_record


OUT = Path(__file__).resolve().parent / "results/middle_thumb_comparison"
GOAL_XY = np.array([-.05, .045])
METHODS = [
    ("recorded_original", None, None, "recorded"),
    ("middle_thumb_25_30", .025, .030, "middle_thumb"),
    ("middle_thumb_25_20", .025, .020, "middle_thumb"),
    ("middle_thumb_25_10", .025, .010, "middle_thumb"),
    ("middle_thumb_40_20", .040, .020, "middle_thumb"),
    ("middle_thumb_40_10", .040, .010, "middle_thumb"),
    ("middle_thumb_50_20", .050, .020, "middle_thumb"),
    ("middle_thumb_50_10", .050, .010, "middle_thumb"),
    ("thumb_only_50_10", .050, .010, "thumb_only"),
]
OFFSETS = [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)]


def make_plan(pose, q0, length, height, mode, goal_xy=GOAL_XY):
    # The project's IK orders the simulated joints as index, thumb, middle, ring.
    approach, target = solve(pose, q0, length, height, "all", goal_xy=goal_xy)
    approach, target = np.asarray(approach), np.asarray(target)
    fixed = (slice(0, 4), slice(12, 16)) if mode == "middle_thumb" else (
        slice(0, 4), slice(8, 12), slice(12, 16))
    for sl in fixed:
        approach[sl] = q0[sl]
        target[sl] = q0[sl]
        if not (np.array_equal(approach[sl], q0[sl]) and np.array_equal(target[sl], q0[sl])):
            raise RuntimeError("A disabled finger's target was changed")
    return approach, target


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal-x", type=float, default=float(GOAL_XY[0]), help="goal X in metres")
    parser.add_argument("--goal-y", type=float, default=float(GOAL_XY[1]), help="goal Y in metres")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    goal_xy = np.array([args.goal_x, args.goal_y])
    if not np.isfinite(goal_xy).all():
        parser.error("goal coordinates must be finite")
    begin, approach_end, push_end, end = CASES["second"]
    cube, _, q0, frames, pose = read_record(ROOT, begin, end)
    q0 = np.asarray(q0)
    cases = [{"name": name, "cube_ros_xyz_m": [pose[0] + dx / 1000,
                                                   pose[1] + dy / 1000, pose[2]],
              "cube_quat_xyzw": pose[3:], "grasp_q": q0.tolist()}
             for name, _, _, _ in METHODS for dx, dy in OFFSETS]
    cases.append(free_case(q0.tolist()))
    env, _ = setup(42, len(cases))
    qinit, _, commanded = set_initial_states(env, cases, q0.tolist(), "direct")
    zeros = torch.zeros((len(cases), 16), device=env.device)
    env.forced_targets = qinit
    env.step(zeros)
    dot = min(1., abs(float(torch.dot(commanded[-1, 3:7], env.object_pose[-1, 3:7]))))
    free_deg = math.degrees(2 * math.acos(dot))
    free_xy = float(torch.linalg.norm(commanded[-1, :2] - env.object_pose[-1, :2]) * 1000)
    if free_deg > 1 or free_xy > 1:
        raise RuntimeError("Free-space simulator initialization failed")
    for _ in range(4):
        env.step(zeros)
    start = env.object_pose[:-1, :7].cpu().numpy().copy()
    start_q = env.leap_hand_dof_pos[:-1].cpu().numpy().copy()
    print("Solving middle-finger/thumb plans with index and ring targets held", flush=True)
    plans = [None if mode == "recorded" else make_plan(pose, q0, length, height, mode, goal_xy)
             for _, length, height, mode in METHODS]
    total = end - begin
    t2, t3 = approach_end - begin, push_end - begin
    progress = -1
    object_history, joints_history, target_history, tip_history, tip_force_history, times = [], [], [], [], [], []
    for step in range(math.ceil(total / env.control_dt) + 1):
        t = min(step * env.control_dt, total)
        while progress + 1 < len(frames) and frames[progress + 1][0] <= t:
            progress += 1
        targets = []
        for plan in plans:
            if plan is None:
                q = q0 if progress < 0 else np.asarray(frames[progress][1])
            else:
                q1, q2 = plan
                if t < t2:
                    f = min(t / 1.5, 1.)
                    q = (1 - f) * q0 + f * q1
                elif t < t3:
                    f = min((t - t2) / 1.5, 1.)
                    q = (1 - f) * q1 + f * q2
                else:
                    f = min((t - t3) / 1.5, 1.)
                    q = (1 - f) * q2 + f * q0
            targets.extend([q.tolist()] * len(OFFSETS))
        targets.append(q0.tolist())
        env.forced_targets = torch.tensor(targets, dtype=torch.float, device=env.device)
        env.step(zeros)
        times.append(t + env.control_dt)
        object_history.append(env.object_pose[:-1, :7].cpu().numpy().copy())
        joints_history.append(env.leap_hand_dof_pos[:-1].cpu().numpy().copy())
        target_history.append(np.asarray(targets[:-1]))
        tip_history.append(env.eval_tip[:-1].cpu().numpy().copy())
        tip_force_history.append(env.fingertip_soft_force[:-1].cpu().numpy().copy())
    times = np.asarray(times)
    objects, joints, targets, tips, forces = map(np.asarray, (object_history, joints_history,
                                                               target_history, tip_history, tip_force_history))
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "simulation_history.npz", time_s=times, object_pose=objects,
                        joint_position=joints, joint_target=targets, tip_position=tips,
                        tip_net_force=forces, start_object_pose=start, start_joint_position=start_q)
    result = {"created_at": datetime.now().astimezone().isoformat(), "source_session": str(ROOT),
              "source_cube_pose": cube, "goal_xy_m": goal_xy.tolist(), "control_dt_s": env.control_dt,
              "phase_boundaries_s": [t2, t3, total], "free_space_error_deg": free_deg,
              "free_space_error_mm": free_xy, "offsets_mm": OFFSETS, "methods": [],
              "limitations": ["Physics is not calibrated to this real hand and differs from the recorded real reset.",
                  "Index and ring targets are held at the starting position; passive contact is still possible.",
                  "All perturbed cases use the nominal initial-pose IK plan; no visual feedback while moving.",
                  "Tip forces are net contact forces, not object-specific force sensors.",
                  "No real motor speed/current limits or self-collision audit; not a physical success rate."]}
    with (args.output / "cube.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "dx_mm", "dy_mm", "time_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"])
        for j, t in enumerate(times):
            for k, (name, _, _, _) in enumerate(METHODS):
                for s, (dx, dy) in enumerate(OFFSETS):
                    p = objects[j, k * len(OFFSETS) + s]
                    writer.writerow([name, dx, dy, t, p[0], p[1], p[2] - .5, *p[3:]])
    for k, (name, length, height, mode) in enumerate(METHODS):
        scores = []
        for s, (dx, dy) in enumerate(OFFSETS):
            index = k * len(OFFSETS) + s
            xy0, xy1 = start[index, :2], objects[-1, index, :2]
            initial_error = float(np.linalg.norm(xy0 - goal_xy) * 1000)
            final_error = float(np.linalg.norm(xy1 - goal_xy) * 1000)
            orientation = Rotation.from_quat(objects[-1, index, 3:7])
            up_dot = float(orientation.as_matrix()[2, 2])
            a, b = (int(np.argmin(abs(times - t))) for t in (t2, t3))
            soft_force = np.linalg.norm(forces[:, index], axis=-1)
            scores.append({"offset_mm": [dx, dy], "start_xyz_mm": [float(x * 1000) for x in xy0] + [float((start[index, 2] - .5) * 1000)],
                "approach_end_xy_mm": [float(x * 1000) for x in objects[a, index, :2]],
                "push_end_xy_mm": [float(x * 1000) for x in objects[b, index, :2]],
                "end_xyz_mm": [float(x * 1000) for x in xy1] + [float((objects[-1, index, 2] - .5) * 1000)],
                "error_before_mm": initial_error, "error_after_mm": final_error,
                "up_dot": up_dot, "min_center_height_mm": float((objects[:, index, 2].min() - .5) * 1000),
                "held_index_max_deviation_deg": float(np.max(abs(joints[:, index, 0:4] - q0[0:4])) * 180 / math.pi),
                "held_ring_max_deviation_deg": float(np.max(abs(joints[:, index, 12:16] - q0[12:16])) * 180 / math.pi),
                "tip_net_force_max_N_index_thumb_middle_ring": soft_force.max(axis=0).tolist(),
                "xy_within_5mm_and_upright": bool(final_error <= 5 and up_dot >= math.cos(math.radians(15)))})
        good = sum(v["xy_within_5mm_and_upright"] for v in scores)
        result["methods"].append({"name": name, "virtual_cube_length_m": length, "height_bias_m": height,
                                  "mode": mode, "cases": scores, "within_5mm_upright_count": good})
        nom = scores[0]
        print("{}: nominal {:.1f} -> {:.1f} mm, end {} mm; 5mm+upright {}/{}".format(
            name, nom["error_before_mm"], nom["error_after_mm"],
            [round(x, 1) for x in nom["end_xyz_mm"][:2]], good, len(scores)), flush=True)
    (args.output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("Saved:", args.output, flush=True)


if __name__ == "__main__":
    run()
