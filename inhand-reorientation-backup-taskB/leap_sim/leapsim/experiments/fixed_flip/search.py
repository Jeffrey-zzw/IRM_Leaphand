#!/usr/bin/env python3
"""Search open-loop FLIP_OUT trajectories using the project's Isaac Gym model.

Only simulator APIs are used; this script does not connect to the hand.
"""
import argparse
import copy
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random

import isaacgym  # Must precede torch.
from isaacgym.torch_utils import quat_apply
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from leapsim.experiments.left_hand_mirror.evaluate import create_player
from leapsim.experiments.reset_target_flip.evaluate import (
    TrialFlip, set_initial_states,
)

HERE = Path(__file__).resolve().parent
LEAPSIM = HERE.parents[1]
POLICY = LEAPSIM / "cfg/dict/leap-flip-still-vortex-168.yaml"
BASELINE = LEAPSIM / "experiments/reset_target_flip/results/direct_with_recorded_20261125/result.json"


def setup(seed, count, graphics=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.pop("RVIZ", None)
    with POLICY.open() as handle:
        config = yaml.safe_load(handle)
    task = copy.deepcopy(config["task"])
    if graphics:
        task["enableCameraSensors"] = True
    setting = task["env"]
    setting["numEnvs"] = count
    setting.pop("debug", None)
    setting["forceScale"] = 0.0
    task["randomize"] = False
    task["on_evaluation"] = False
    rand = setting["randomization"]
    rand.update({"randomizeCOM": False, "randomizeMass": True, "randomizeMassLower": .05,
                 "randomizeMassUpper": .05, "randomizeFriction": True,
                 "randomizeFrictionLower": .4, "randomizeFrictionUpper": .4,
                 "randomizeSiliconFrictionLower": 1.2, "randomizeSiliconFrictionUpper": 1.2,
                 "randomizePDGains": True, "randomizePGainLower": 3., "randomizePGainUpper": 3.,
                 "randomizeDGainLower": .1, "randomizeDGainUpper": .1,
                 "randomizeScale": True, "scaleListInit": True, "randomizeScaleList": [1.],
                 "joint_limits": 0})
    rand.pop("joint_noise", None)
    old_uniform = np.random.uniform
    draws = []

    def fixed_scale(low=0., high=1., size=None):
        if (size is None and np.isscalar(low) and np.isscalar(high) and
                abs(float(low) - .975) < 1e-8 and abs(float(high) - 1.025) < 1e-8):
            draws.append(1.)
            return 1.
        return old_uniform(low, high, size)

    np.random.uniform = fixed_scale
    try:
        env = TrialFlip(task, "cuda:0", "cuda:0", 0 if graphics else -1, True)
    finally:
        np.random.uniform = old_uniform
    if len(draws) != count:
        raise RuntimeError("Unexpected cube scale draws: {} vs {}".format(len(draws), count))
    env.prepare_evaluation()
    env.action_scale = .04167
    return env, config


def scenario(dx, dy, yaw, base, grasp):
    return {"name": "x{:+g}_y{:+g}_yaw{:+g}".format(dx, dy, yaw),
            "offset_mm": [dx, dy], "yaw_offset_deg": yaw,
            "cube_ros_xyz_m": [base[0] + dx / 1000., base[1] + dy / 1000., base[2]],
            "cube_quat_xyzw": Rotation.from_euler("z", -90 + yaw, degrees=True).as_quat().tolist(),
            "grasp_q": grasp}


def grid(step_mm, step_deg, base, grasp):
    return [scenario(dx, dy, yaw, base, grasp)
            for dx in (-step_mm, 0., step_mm)
            for dy in (-step_mm, 0., step_mm)
            for yaw in (-step_deg, 0., step_deg)]


def free_case(grasp):
    return {"name": "free_space_control", "offset_mm": [0, 0], "yaw_offset_deg": 0,
            "cube_ros_xyz_m": [-.20, .20, .20],
            "cube_quat_xyzw": Rotation.from_euler("z", -90, degrees=True).as_quat().tolist(),
            "grasp_q": grasp}


def initialize(env, cases, grasp, extra_settle_steps=0):
    q, _, cube = set_initial_states(env, cases, grasp, "direct")
    zeros = torch.zeros((len(cases), 16), dtype=torch.float, device=env.device)
    env.forced_targets = q
    env.step(zeros)
    free = env.object_pose[-1]
    dot = min(1., abs(float(torch.dot(cube[-1, 3:7], free[3:7]).item())))
    angle = math.degrees(2 * math.acos(dot))
    free_xy = float(torch.linalg.norm(cube[-1, :2] - free[:2]).item() * 1000)
    if angle > 1. or free_xy > 1.:
        raise RuntimeError("Free-space initial-state validation failed: {:.2f} deg, {:.2f} mm".format(angle, free_xy))
    for _ in range(4 + extra_settle_steps):
        env.step(zeros)
    actual_pose = env.object_pose.clone()
    shift = torch.linalg.norm(actual_pose[:, :3] - cube[:, :3], dim=1) * 1000.
    q_start = env.leap_hand_dof_pos.clone()
    env.prev_targets[:] = q_start
    env.cur_targets[:] = q_start
    env.progress_buf[:] = 0
    return zeros, actual_pose, q_start, shift, {"angle_deg": angle, "xy_mm": free_xy}


def initial_obs(env, q):
    normalized = 2 * (q - env.leap_hand_dof_lower_limits) / (
        env.leap_hand_dof_upper_limits - env.leap_hand_dof_lower_limits) - 1
    phase = torch.tensor([0., 1.], device=env.device).repeat(len(q), 1)
    frame = torch.cat((normalized, q, env.goal_states[:, 3:7], phase), dim=1)
    return frame.repeat(1, 3).float()


def update_obs(env, obs, step):
    q = env.leap_hand_dof_pos.clone()
    normalized = 2 * (q - env.leap_hand_dof_lower_limits) / (
        env.leap_hand_dof_upper_limits - env.leap_hand_dof_lower_limits) - 1
    angle = step * math.pi * env.control_dt
    phase = torch.tensor([math.sin(angle), math.cos(angle)], device=env.device).repeat(len(q), 1)
    frame = torch.cat((normalized, env.cur_targets.clone(), env.goal_states[:, 3:7], phase), dim=1)
    return torch.cat((obs[:, frame.shape[1]:], frame), dim=1).float()


def pose_measures(env, start):
    b_axis = torch.zeros((env.num_envs, 3), device=env.device)
    b_axis[:, 1] = -1.
    a_axis = torch.zeros_like(b_axis)
    a_axis[:, 2] = 1.
    pose = env.object_pose
    b_up = quat_apply(pose[:, 3:7], b_axis)[:, 2]
    a_up = quat_apply(pose[:, 3:7], a_axis)[:, 2]
    drift = torch.linalg.norm(pose[:, :2] - start[:, :2], dim=1)
    valid = (pose[:, 2] >= .575) & (drift <= .05)
    return b_up, a_up, drift, valid


def run_policy(env, player, cases, grasp, candidates, scenario_count, steps):
    zeros, start, q, shift, free = initialize(env, cases, grasp)
    obs = initial_obs(env, q)
    player.init_rnn()
    env.forced_targets = None
    indices = torch.tensor([i * scenario_count for i in range(candidates)], device=env.device)
    trajectory = []
    for step in range(steps):
        with torch.no_grad():
            action = player.get_action(obs, True)
        env.step(action)
        trajectory.append(env.cur_targets[indices].clone())
        obs = update_obs(env, obs, step)
    return torch.stack(trajectory), shift.cpu().numpy(), free


def replay(env, cases, grasp, trajectory, selected, hold_steps, capture=False, extra_settle_steps=0):
    """Each selected item is (candidate index, number of recorded frames)."""
    zeros, start, _, shift, free = initialize(env, cases, grasp, extra_settle_steps)
    n_groups = len(selected)
    n_scenarios = (len(cases) - 1) // n_groups
    max_steps = max(length for _, length in selected) + hold_steps
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    stable = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    outcomes = [None] * n_groups
    history = []
    candidate_indices = torch.tensor([v[0] for v in selected], device=env.device)
    lengths = torch.tensor([v[1] for v in selected], device=env.device)
    start_xyz = start[:, :3].clone()
    for step in range(max_steps):
        frame_indices = torch.minimum(torch.full_like(lengths, step), lengths - 1)
        targets = trajectory[frame_indices, candidate_indices]
        targets = torch.repeat_interleave(targets, n_scenarios, dim=0)
        env.forced_targets = torch.cat((targets, targets[:1]), dim=0)
        env.step(zeros)
        b, a, drift, valid = pose_measures(env, start_xyz)
        alive &= valid
        up = alive & (b >= .965) & (a < .965)
        stable = torch.where(up, stable + 1, torch.zeros_like(stable))
        for group, (_, length) in enumerate(selected):
            if step + 1 == length + hold_steps:
                lo, hi = group * n_scenarios, (group + 1) * n_scenarios
                outcomes[group] = {
                    "success": (stable[lo:hi] >= 4).cpu().numpy(),
                    "face_b_up": b[lo:hi].cpu().numpy(),
                    "drift_mm": (1000 * drift[lo:hi]).cpu().numpy(),
                    "still_in_area": alive[lo:hi].cpu().numpy(),
                }
        if capture:
            history.append(torch.cat((env.object_pose[:, :7], b[:, None], a[:, None],
                                      drift[:, None], valid[:, None]), dim=1).cpu().numpy())
    return outcomes, shift.cpu().numpy(), free, (np.asarray(history) if capture else None)


def search(args):
    with BASELINE.open() as handle:
        source = json.load(handle)
    reference = next(c for c in source["cases"] if c["name"] == "current_+0_+0mm")
    base, grasp = reference["cube_ros_xyz_m"], reference["grasp_q"]
    train = grid(4., 5., base, grasp)
    validation = grid(2., 2.5, base, grasp)
    seeds = [scenario(*v, base, grasp) for v in (
        (0, 0, 0), (4, 0, 0), (-4, 0, 0), (0, 4, 0), (0, -4, 0),
        (0, 0, 5), (0, 0, -5), (4, 4, 0), (-4, -4, 0))]
    c, n = len(seeds), len(train)
    env, config = setup(args.seed, c * n + 1)
    print("Environment ready: {} candidates, {} poses each.".format(c, n), flush=True)
    player, _ = create_player(config, env.num_obs, env.num_envs, args.seed)
    seed_cases = [seed for seed in seeds for _ in range(n)] + [free_case(grasp)]
    steps, hold_steps = 120, 40  # Candidate window 6 s; hold the final target 2 s.
    trajectory, seed_shift, free = run_policy(env, player, seed_cases, grasp, c, n, steps)
    print("Recorded {} candidate sequences; max seed settle shift {:.2f} mm.".format(
        c, max(seed_shift[:-1])), flush=True)
    # Test identical fixed targets/stop time with two pre-start holding times.
    prefixes = [40, 50, 60, 70, 80]
    waits = [0, 10]  # Extra wait at the initial grasp: 0 s and 0.5 s.
    train_cases = train * c + [free_case(grasp)]
    results = {}
    for prefix in prefixes:
        selections = [(i, prefix) for i in range(c)]
        for wait in waits:
            outcomes, shifts, _, _ = replay(env, train_cases, grasp, trajectory, selections, hold_steps,
                                             extra_settle_steps=wait)
            for i, outcome in enumerate(outcomes):
                key = (i, prefix)
                results.setdefault(key, []).append({"success": int(outcome["success"].sum()),
                    "center": bool(outcome["success"][13]),
                    "max_shift_mm": float(max(shifts[i*n:(i+1)*n]))})
            print("prefix {:.2f}s extra wait {:.2f}s: best {}/{}".format(prefix * env.control_dt,
                  wait * env.control_dt, max(int(o["success"].sum()) for o in outcomes), n), flush=True)
    ranked = [{"candidate": i, "frames": prefix, "train_success_each_wait": [r["success"] for r in rows],
               "train_success": min(r["success"] for r in rows),
               "train_center_success": all(r["center"] for r in rows),
               "max_initial_settle_shift_mm": max(r["max_shift_mm"] for r in rows)}
              for (i, prefix), rows in results.items()]
    ranked.sort(key=lambda x: (x["train_success"], sum(x["train_success_each_wait"]),
                               x["train_center_success"], -x["frames"]), reverse=True)
    chosen = ranked[0]
    candidate, length = chosen["candidate"], chosen["frames"]
    valid_cases = validation * c + [free_case(grasp)]
    validations = []
    for wait in waits:
        outcomes, shifts, free_check, history = replay(
            env, valid_cases, grasp, trajectory, [(candidate, length)] * c, hold_steps,
            capture=True, extra_settle_steps=wait)
        validations.append((wait, outcomes[0], shifts, free_check, history[:, :n]))
    print("Selected candidate {}, {:.2f}s: training {}/{}, validation {} / {} each.".format(
        candidate, length * env.control_dt, chosen["train_success"], n,
        [int(item[1]["success"].sum()) for item in validations], n), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    q_traj = trajectory[:length, candidate].cpu().numpy()
    order = config["task"]["env"]["sim_to_real_indices"]
    with (args.output / "fixed_trajectory.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s"] + ["id{}_deg".format(i) for i in range(16)])
        for frame, q in enumerate(q_traj):
            writer.writerow([round(frame * env.control_dt, 6)] +
                            [round(float(q[k]) * 180 / math.pi, 4) for k in order])
    np.save(args.output / "fixed_trajectory_sim_rad.npy", q_traj)
    np.save(args.output / "candidates_sim_rad.npy", trajectory.cpu().numpy())
    for wait, _, _, _, history in validations:
        np.save(args.output / ("validation_cube_history_wait{}.npy".format(wait)), history)
    with (args.output / "validation.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["extra_wait_s", "dx_mm", "dy_mm", "yaw_offset_deg", "initial_settle_shift_mm",
                         "B_face_up_at_end", "face_B_up_dot_at_end", "xy_drift_mm", "within_work_area"])
        for wait, valid, shifts, _, _ in validations:
            for i, case in enumerate(validation):
                writer.writerow([wait * env.control_dt, *case["offset_mm"], case["yaw_offset_deg"], float(shifts[i]),
                                 int(valid["success"][i]), float(valid["face_b_up"][i]),
                                 float(valid["drift_mm"][i]), int(valid["still_in_area"][i])])
    result = {
        "created_at": datetime.now().astimezone().isoformat(), "source": str(POLICY),
        "method": "Policy-generated targets replayed open loop with identical starting joint command and common stop time",
        "base_cube_ros_xyz_m": base, "base_yaw_deg": -90, "initial_grasp_sim_rad": grasp,
        "selection_grid": {"x_mm": [-4, 0, 4], "y_mm": [-4, 0, 4], "yaw_deg": [-5, 0, 5]},
        "validation_grid": {"x_mm": [-2, 0, 2], "y_mm": [-2, 0, 2], "yaw_deg": [-2.5, 0, 2.5]},
        "candidate_seed_offsets": [{"xy_mm": s["offset_mm"], "yaw_deg": s["yaw_offset_deg"]} for s in seeds],
        "selected_candidate": candidate, "fixed_frames": length,
        "fixed_duration_s": length * env.control_dt, "hold_s": hold_steps * env.control_dt,
        "extra_wait_s": [v * env.control_dt for v in waits],
        "control_dt_s": env.control_dt, "selection_success": chosen["train_success"],
        "selection_success_each_wait": chosen["train_success_each_wait"], "selection_count_each_wait": n,
        "validation_success_each_wait": [int(v[1]["success"].sum()) for v in validations],
        "validation_count_each_wait": n,
        "validation_center_success_each_wait": [bool(v[1]["success"][13]) for v in validations],
        "max_validation_settle_shift_mm": max(float(max(v[2][:n])) for v in validations),
        "free_space_check": validations[-1][3],
        "score_rule": "At the same fixed stop time, B face within 15.2 deg of up for final 0.2 s of 2 s hold, A no longer up, cube above palm and within 50 mm of its starting XY throughout",
        "settings": {"seed": args.seed, "cube_side_m": .05, "cube_mass_kg": .05,
                     "object_friction": .4, "fingertip_friction": 1.2,
                     "sim_p": 3, "sim_d": .1, "sim_leap_hand_root_z_offset_m": .5,
                     "action_scale_rad": .04167},
        "limitations": ["no HLS motor speed, acceleration or current limits",
                        "no mechanical play, camera uncertainty, explicit self-collision audit or full task state machine",
                        "fixed nominal grasp is directly initialized, not approached from reset pose",
                        "fixed single friction/mass parameters; results are not real-hardware success rates"]}
    (args.output / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    ranking = [{k: row[k] for k in ("candidate", "frames", "train_success", "train_success_each_wait", "train_center_success",
                                    "max_initial_settle_shift_mm")} for row in ranked]
    (args.output / "candidate_ranking.json").write_text(json.dumps(ranking, indent=2), encoding="utf-8")
    print("Saved:", args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=HERE / "results" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    search(parser.parse_args())


if __name__ == "__main__":
    main()
