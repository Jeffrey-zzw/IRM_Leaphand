#!/usr/bin/env python3
"""Try centered, opposing thumb/middle-finger grasps in Isaac Gym only."""
import argparse
import contextlib
import csv
import io
import json
import math
from pathlib import Path

import isaacgym  # Must precede torch.
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from leap_task_B.leap_grasp_cube import LeapGraspCommander
from leap_task_B.taskB_utils import get_4x4_transform_from_pos_quat
from leapsim.experiments.fixed_flip.search import free_case, setup
from leapsim.experiments.reset_target_flip.evaluate import set_initial_states
from leapsim.experiments.reset_object_sim.replay_baseline import read_record


HERE = Path(__file__).resolve().parent
SESSION = Path.home() / "inhand_ws/logs/motor_sessions/20261126_145427_679915_56884"
START, END = 38.055913, 43.308292
GOAL = np.array([-.0525, .030])
OFFSETS = [(0, 0, 0), (5, 0, 0), (-5, 0, 0), (0, 5, 0), (0, -5, 0),
           (0, 0, 5), (0, 0, -5)]  # mm, mm, degrees
EXTRA_RADII = [.010, .007, .005]  # fingertip-center offset outside 25-mm cube face
HEIGHT = .008  # 8 mm above the cube center
TOLERANCE = .002  # maximum IK position residual, per finger/waypoint
NORMALS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))
STAGES = ("approach", "close", "hold", "move_1", "move_2", "move_3", "move_4", "open", "return")
DURATIONS = (1.2, .8, .3, .4, .4, .4, .4, .8, 1.2)


def centered_plan(commander, pose, goal_xy, q0, extra_radius):
    """Search opposing faces; reject unless both fingers reach every waypoint."""
    commander.set_fake_cube_transform_from_pos_quat(pose[:3], pose[3:])
    transform = commander._cube_transform.copy()
    goal = np.asarray(goal_xy, dtype=float)
    start = transform[:3, 3].copy()
    destination = np.array([goal[0], goal[1], start[2]])
    weight = np.diag([10, 10, 10, 0, 0, 0])
    best = None
    for normal in NORMALS:
        normal = np.asarray(normal, dtype=float)
        # Outward approach, centered grasp, four translation waypoints, release.
        waypoints = [(start, extra_radius + .004), (start, extra_radius)]
        waypoints += [(start * (1 - a) + destination * a, extra_radius)
                      for a in (.25, .5, .75, 1.)]
        waypoints += [(destination, extra_radius + .004)]
        current = q0.copy()
        all_q, max_error, travel = [], 0., 0.
        feasible = True
        for position, radius in waypoints:
            desired = current.copy()
            for name, sign in (("thumb", 1), ("finger1", -1)):
                indices = commander.leap_kin.part_joints_id[name]
                local = sign * normal * (.025 + radius) + np.array([0., 0., HEIGHT])
                target = position + transform[:3, :3] @ local
                target_pose = get_4x4_transform_from_pos_quat(target, [0, 0, 0, 1])
                with contextlib.redirect_stdout(io.StringIO()):
                    solution = commander.leap_kin.fingerIKSQP(name, target_pose, weight, current[indices])
                actual = commander.leap_kin.getTcpGlobalPose(name, solution)[0].copy()
                error = float(np.linalg.norm(actual - target))
                lower = commander.leap_kin.joints_id_to_lower_limit[indices]
                upper = commander.leap_kin.joints_id_to_upper_limit[indices]
                if (not np.isfinite(solution).all() or not np.isfinite(error) or error > TOLERANCE or
                        np.any(solution < lower - 1e-6) or np.any(solution > upper + 1e-6)):
                    feasible = False
                    break
                max_error = max(max_error, error)
                desired[indices] = solution
            if not feasible:
                break
            travel += float(np.linalg.norm(desired - current))
            current = desired
            all_q.append(desired.copy())
        if feasible and (best is None or travel < best["travel"]):
            # Add explicit settling and return; other fingers retain q0 throughout.
            sequence = [all_q[0], all_q[1], all_q[1], *all_q[2:6], all_q[6], q0.copy()]
            best = {"normal": normal.astype(int).tolist(), "q": sequence,
                    "max_ik_error_mm": max_error * 1000, "travel": travel}
    return best


def finger_metrics(pose, tips, forces, normal):
    """Geometric/force proxies; net body forces do not identify the other body."""
    rotation = Rotation.from_quat(pose[3:7])
    n = np.asarray(normal, dtype=float)
    details = []
    for tip_index, sign in ((1, 1), (2, -1)):
        local = rotation.inv().apply(tips[tip_index] - pose[:3])
        axis = sign * n
        normal_mm = float(np.dot(local, axis) * 1000)
        tangent_mm = float(np.dot(local, [-axis[1], axis[0], 0]) * 1000)
        height_mm = float(local[2] * 1000)
        force_n = float(np.linalg.norm(forces[tip_index]))
        near_center = (18 <= normal_mm <= 50 and abs(tangent_mm) <= 10 and
                       -2 <= height_mm <= 20)
        details.append({"face_normal_mm": normal_mm, "face_tangent_mm": tangent_mm,
                        "height_above_center_mm": height_mm, "net_tip_force_N": force_n,
                        "near_face_center": near_center,
                        "contact_proxy": bool(near_center and force_n >= .05)})
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results/centered_grasp_trial")
    args = parser.parse_args()
    cube, feedback, q_recorded, _, pose = read_record(SESSION, START, END)
    q_recorded = np.asarray(q_recorded, dtype=float)
    variants = []
    for radius in EXTRA_RADII:
        for dx, dy, dyaw in OFFSETS:
            quat = (Rotation.from_euler("z", dyaw, degrees=True) * Rotation.from_quat(pose[3:])).as_quat()
            variants.append({"name": "radius{}_x{}_y{}_yaw{}".format(round(radius * 1000), dx, dy, dyaw),
                             "radius": radius, "offset": [dx, dy, dyaw],
                             "cube_ros_xyz_m": [pose[0] + dx / 1000, pose[1] + dy / 1000, pose[2]],
                             "cube_quat_xyzw": quat.tolist(), "grasp_q": q_recorded.tolist()})
    env, _ = setup(42, len(variants) + 1)
    cases = variants + [free_case(q_recorded.tolist())]
    q_init, _, commanded = set_initial_states(env, cases, q_recorded.tolist(), "direct")
    zeros = torch.zeros((len(cases), 16), device=env.device)
    env.forced_targets = q_init
    for _ in range(5):
        env.step(zeros)
    poses0 = env.object_pose.cpu().numpy().copy()
    qs0 = env.leap_hand_dof_pos.cpu().numpy().copy()
    dot = min(1., abs(float(np.dot(poses0[-1, 3:7], commanded[-1, 3:7].cpu().numpy()))))
    if np.linalg.norm(poses0[-1, :2] - commanded[-1, :2].cpu().numpy()) > .001 or 2 * math.acos(dot) > math.radians(1):
        raise RuntimeError("Free-space simulation initialization failed")
    with contextlib.redirect_stdout(io.StringIO()):
        commander = LeapGraspCommander(visualize=False)
    max_initial_adjust = float(np.max(abs(q_init[0].cpu().numpy() - q_recorded)) * 180 / np.pi)
    plans = []
    for i, case in enumerate(variants):
        settled = poses0[i].copy()
        settled[2] -= .5
        plan = centered_plan(commander, settled, GOAL, qs0[i], case["radius"])
        plans.append(plan)
        print("{}: {}".format(case["name"], "rejected (IK)" if plan is None else
              "face={} IK max={:.2f} mm".format(plan["normal"], plan["max_ik_error_mm"])), flush=True)
    far = poses0[0].copy()
    far[:3] = [.8, .8, .09]
    unreachable = centered_plan(commander, far, GOAL, qs0[0], .010)
    if unreachable is not None:
        raise RuntimeError("Unreachable-point rejection check unexpectedly succeeded")

    boundaries = np.r_[0., np.cumsum(DURATIONS)]
    targets, positions, history, tips, forces, times, phase_indices = [], [], [], [], [], [], []
    for step in range(math.ceil(boundaries[-1] / env.control_dt) + 1):
        time_s = min(step * env.control_dt, boundaries[-1])
        phase = min(int(np.searchsorted(boundaries[1:], time_s, side="right")), len(STAGES) - 1)
        fraction = min(1., (time_s - boundaries[phase]) / DURATIONS[phase])
        q_cmd = []
        for i, plan in enumerate(plans):
            if plan is None:
                q_cmd.append(qs0[i])
            else:
                previous = qs0[i] if phase == 0 else plan["q"][phase - 1]
                q_cmd.append(previous * (1 - fraction) + plan["q"][phase] * fraction)
        q_cmd.append(qs0[-1])
        env.forced_targets = torch.tensor(np.asarray(q_cmd), dtype=torch.float, device=env.device)
        env.step(zeros)
        times.append(time_s + env.control_dt)
        phase_indices.append(phase)
        history.append(env.object_pose[:-1, :7].cpu().numpy().copy())
        tips.append(env.eval_tip[:-1].cpu().numpy().copy())
        positions.append(env.leap_hand_dof_pos[:-1].cpu().numpy().copy())
        forces.append((env.fingertip_rigid_force[:-1] + env.fingertip_soft_force[:-1]).cpu().numpy().copy())
        targets.append(np.asarray(q_cmd[:-1]))
    times, phase_indices = np.asarray(times), np.asarray(phase_indices)
    history, tips, forces, targets, positions = map(np.asarray, (history, tips, forces, targets, positions))
    grip_idx = int(np.argmin(abs(times - boundaries[3])))
    move_start, move_end = boundaries[3], boundaries[7]
    carrying = np.flatnonzero((times >= move_start) & (times <= move_end))
    results = []
    for i, (case, plan) in enumerate(zip(variants, plans)):
        item = {"name": case["name"], "offset_mm_deg": case["offset"],
                "fingertip_outside_face_mm": case["radius"] * 1000,
                "reachable_by_ik": plan is not None,
                "settle_drift_mm": float(np.linalg.norm(poses0[i, :2] - commanded[i, :2].cpu().numpy()) * 1000)}
        if plan is not None:
            grip = finger_metrics(history[grip_idx, i], tips[grip_idx, i], forces[grip_idx, i], plan["normal"])
            evidence = [finger_metrics(history[k, i], tips[k, i], forces[k, i], plan["normal"]) for k in carrying]
            both_near = np.mean([all(f["near_face_center"] for f in pair) for pair in evidence])
            both_force = np.mean([all(f["contact_proxy"] for f in pair) for pair in evidence])
            final = history[-1, i]
            final_error = float(np.linalg.norm(final[:2] - GOAL) * 1000)
            upright = float(Rotation.from_quat(final[3:7]).as_matrix()[2, 2])
            item.update({"thumb_face_normal_local": plan["normal"], "max_ik_error_mm": plan["max_ik_error_mm"],
                         "grip_thumb_middle": grip, "move_both_near_center_fraction": float(both_near),
                         "grip_max_joint_error_deg_thumb_middle": [float(np.max(abs(
                             positions[grip_idx, i, sl] - targets[grip_idx, i, sl])) * 180 / np.pi)
                             for sl in (slice(4, 8), slice(8, 12))],
                         "move_both_contact_proxy_fraction": float(both_force),
                         "start_xy_mm": (poses0[i, :2] * 1000).tolist(),
                         "move_end_xy_mm": (history[int(np.argmin(abs(times - move_end))), i, :2] * 1000).tolist(),
                         "end_xy_mm": (final[:2] * 1000).tolist(), "final_error_mm": final_error,
                         "final_up_dot": upright,
                         "final_within_5mm_and_upright": bool(final_error <= 5 and upright >= math.cos(math.radians(15)))})
            print("{}: end err {:.1f} mm; both near center {:.0f}%; contact proxy {:.0f}%".format(
                case["name"], final_error, both_near * 100, both_force * 100), flush=True)
        results.append(item)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "history.npz", times=times, phase_indices=phase_indices,
                        object_pose=history, tip_position=tips, tip_net_force=forces,
                        joint_target=targets, joint_position=positions,
                        initial_q=qs0[:-1], initial_object_pose=poses0[:-1])
    summary = {"source_session": str(SESSION), "source_cube_pose": cube,
               "source_oldest_motor_sample_age_ms": max((START - float(row["elapsed_s"])) * 1000 for row in feedback.values()),
               "goal_xy_m": GOAL.tolist(), "cube_side_mm": 50, "height_above_center_mm": HEIGHT * 1000,
               "ik_tolerance_mm": TOLERANCE * 1000, "unreachable_ik_rejected": True,
               "initial_joint_clamp_max_deg": max_initial_adjust,
               "phase_names": list(STAGES), "phase_end_times_s": boundaries[1:].tolist(),
               "cases": results, "limitations": [
                   "Simulation only; starting hand is clamped to model limits and may differ from real assembly.",
                   "Tip force is the net force on each fingertip, not a cube-specific contact measurement.",
                   "A failed numerical IK solve is rejected but does not prove no solution exists.",
                   "No explicit self-collision audit; contact and friction are not calibrated to hardware."]}
    (args.output / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Saved {}".format(args.output), flush=True)


if __name__ == "__main__":
    main()
