#!/usr/bin/env python3
"""Compare the current and original reset XY using the real FLIP_OUT policy.

Runs only Isaac Gym.  The cube is placed at the chosen XY, the latest recorded
height and the nearest right-angle yaw, then the project's own grasp IK and
the policy are executed.  No ROS hand node or motor device is accessed.
"""

import argparse
import copy
import csv
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
from contextlib import redirect_stdout

import isaacgym  # Must be imported before torch.
from isaacgym import gymtorch
from isaacgym.torch_utils import quat_apply
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from leapsim.experiments.left_hand_mirror.evaluate import EvalFlip, create_player
from leap_task_B.leap_grasp_cube import LeapGraspCommander


HERE = Path(__file__).resolve()
LEAPSIM = HERE.parents[2]
REPOSITORY = HERE.parents[4]
POLICY_FILE = LEAPSIM / "cfg/dict/leap-flip-still-vortex-168.yaml"
TASK_FILE = REPOSITORY / "leap_task_B/config/taskB_XL.yaml"
FLIP_WINDOW = 10.0


class TrialFlip(EvalFlip):
    """Use the project's physics but don't silently reset a failed rollout."""
    forced_targets = None
    action_scale = 1 / 24

    def pre_physics_step(self, actions):
        if self.forced_targets is not None:
            self.global_counter += 1
            self.actions = torch.zeros_like(actions, device=self.device)
            self.cur_targets[:] = self.forced_targets
            self.prev_targets[:] = self.forced_targets
        else:
            previous = self.prev_targets.clone()
            super().pre_physics_step(actions)
            desired = previous + self.action_scale * self.actions
            self.cur_targets[:] = torch.maximum(torch.minimum(desired, self.leap_hand_dof_upper_limits),
                                                self.leap_hand_dof_lower_limits)
            self.prev_targets[:] = self.cur_targets

    def post_physics_step(self):
        self.progress_buf += 1
        self.randomize_buf += 1
        self.reset_buf[:] = 0
        self.early_termination_buf[:] = 0
        self._refresh_gym()
        self.compute_reward(self.actions)  # Record the original task's termination flags.
        self.reset_buf[:] = 0
        self.reset_goal_buf[:] = 0
        self.compute_observations()


def latest_grasp_record(log_root):
    directories = sorted((p for p in log_root.glob("*/") if p.is_dir()), reverse=True)
    for directory in directories:
        events_path, poses_path = directory / "events.csv", directory / "cube_pose.csv"
        if not events_path.exists() or not poses_path.exists():
            continue
        with events_path.open(encoding="utf-8") as handle:
            events = list(csv.DictReader(handle))
        candidates = [r for r in events if r.get("event") == "action"
                      and "抓取准备(FLIP_OUT)" in r.get("detail", "")
                      and "正在计算指尖姿态" in r.get("detail", "")]
        if not candidates:
            continue
        event = candidates[-1]
        with poses_path.open(encoding="utf-8") as handle:
            poses = list(csv.DictReader(handle))
        t = float(event["elapsed_s"])
        before = [r for r in poses if 0 <= t - float(r["elapsed_s"]) <= 0.25]
        if not before:
            continue
        pose = max(before, key=lambda r: float(r["elapsed_s"]))
        return directory, event, pose
    raise RuntimeError("No recent FLIP_OUT grasp with a fresh recorded cube pose was found")


def make_cases(task_config, old_config, pose):
    new_xy = task_config["reset_object_pos"]["flip"][:2]
    old_xy = old_config["reset_object_pos"]["flip"][:2]
    height = float(pose["z_m"])
    measured_yaw = float(pose["yaw_deg"])
    # reset_object uses the current height and the nearest 90-degree yaw.
    yaw = round(measured_yaw / 90.0) * 90.0
    quat = Rotation.from_euler("z", yaw, degrees=True).as_quat()
    offsets_mm = [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)]
    commander = LeapGraspCommander(visualize=False)
    commander.set_cube_length(task_config["control"]["rl_cube_length"])
    commander.set_fingertip_radius(task_config["control"]["flip_fingertip_radius"])
    commander.reset_fingertip_height_bias()
    cases = []
    for label, base in (("current", new_xy), ("original", old_xy)):
        for dx, dy in offsets_mm:
            xyz = [float(base[0]) + dx / 1000.0, float(base[1]) + dy / 1000.0, height]
            commander.set_fake_cube_transform_from_pos_quat(xyz, quat)
            # The existing IK prints optimizer progress for every finger.
            with redirect_stdout(io.StringIO()):
                q = commander.solve_hand_grasp_IK(use_saved_ftip_pos=False)
            if not np.all(np.isfinite(q)):
                raise RuntimeError("IK returned nonfinite values for {}".format(xyz))
            cases.append({"name": "{}_{:+d}_{:+d}mm".format(label, dx, dy),
                          "group": label, "offset_mm": [dx, dy],
                          "cube_ros_xyz_m": xyz, "cube_quat_xyzw": quat.tolist(),
                          "grasp_q": q.tolist()})
    return cases, yaw


def recorded_start_case(directory, grasp_event, sim_order):
    """Reconstruct one measured state at the latest policy-start event.

    Telemetry is sampled asynchronously. The most recent samples before the
    event are used, so this is an approximation, not a synchronized snapshot.
    """
    with (directory / "events.csv").open(encoding="utf-8") as handle:
        events = list(csv.DictReader(handle))
    after_grasp = [r for r in events if r.get("event") == "action"
                   and "策略运行: FLIP_OUT" in r.get("detail", "")
                   and float(r["elapsed_s"]) >= float(grasp_event["elapsed_s"])]
    if not after_grasp:
        raise RuntimeError("No policy start follows the latest recorded grasp")
    start = min(after_grasp, key=lambda r: float(r["elapsed_s"]))
    t = float(start["elapsed_s"])
    with (directory / "cube_pose.csv").open(encoding="utf-8") as handle:
        poses = [r for r in csv.DictReader(handle) if 0 <= t - float(r["elapsed_s"]) <= 0.25]
    if not poses:
        raise RuntimeError("No fresh cube pose before the recorded policy start")
    pose = max(poses, key=lambda r: float(r["elapsed_s"]))
    motors = {}
    with (directory / "motors.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            age = t - float(row["elapsed_s"])
            if 0 <= age <= 0.25:
                motor_id = int(row["motor_id"])
                if motor_id not in motors or float(row["elapsed_s"]) > float(motors[motor_id]["elapsed_s"]):
                    motors[motor_id] = row
    if set(motors) != set(range(16)):
        raise RuntimeError("Missing fresh motor feedback before the recorded policy start")
    # This is the same conversion as guarded position service followed by
    # hardware_controller.LEAPhand_to_LEAPsim and real_to_sim.
    q = [int(motors[i]["position_ticks"]) * (2 * math.pi / 4096) - 3.14 for i in sim_order]
    return {"name": "recorded_policy_start", "group": "recorded", "offset_mm": [0, 0],
            "cube_ros_xyz_m": [float(pose[k]) for k in ("x_m", "y_m", "z_m")],
            "cube_quat_xyzw": [float(pose[k]) for k in ("qx", "qy", "qz", "qw")],
            "grasp_q": q, "source_policy_start_event": start,
            "source_cube_pose": pose,
            "oldest_motor_sample_age_s": max(t - float(motors[i]["elapsed_s"]) for i in motors)}


def set_initial_states(env, cases, canonical, approach_mode):
    n = len(cases)
    device = env.device
    cube = torch.tensor([c["cube_ros_xyz_m"] + c["cube_quat_xyzw"] for c in cases],
                        device=device, dtype=torch.float)
    # ROS world->palm is Rx(pi); the simulator positions its palm with the
    # same orientation at z=0.5 m. Thus the world frames differ by z only.
    cube[:, 2] += env.cfg["env"]["leap_hand_start_z"]
    q_goal = torch.tensor([c["grasp_q"] for c in cases], dtype=torch.float, device=device)
    q_goal = torch.maximum(torch.minimum(q_goal, env.leap_hand_dof_upper_limits), env.leap_hand_dof_lower_limits)
    q_initial = (q_goal.clone() if approach_mode == "direct" else
                 torch.tensor(canonical, dtype=torch.float, device=device).repeat(n, 1))
    env.root_state_tensor[env.object_indices, :7] = cube
    env.root_state_tensor[env.object_indices, 7:13] = 0
    env.goal_init_state[:, :3] = cube[:, :3]
    env.goal_states[:, :3] = cube[:, :3]
    env.goal_states[:, 3:7] = torch.tensor([0, math.sin(math.pi/4), 0, math.cos(math.pi/4)],
                                           device=device)
    env.root_state_tensor[env.goal_object_indices, :3] = cube[:, :3] + env.goal_displacement_tensor
    env.root_state_tensor[env.goal_object_indices, 3:7] = env.goal_states[:, 3:7]
    env.root_state_tensor[env.goal_object_indices, 7:13] = 0
    env.object_init_pose_buf[:] = cube
    env.init_pose_buf[:] = q_initial
    env.leap_hand_dof_pos[:] = q_initial
    env.leap_hand_dof_vel[:] = 0
    env.prev_targets[:] = q_initial
    env.cur_targets[:] = q_initial
    env.progress_buf[:] = 0
    env.reset_buf[:] = 0
    env.at_reset_buf[:] = 1
    env.previous_object_rot[:] = cube[:, 3:7]
    roots = torch.unique(torch.cat((env.object_indices, env.goal_object_indices)).to(torch.int32))
    # Isaac Gym's GPU setter may consume index pointers on the next simulate;
    # keep these tensors alive instead of leaving them to Python's GC.
    env._trial_root_indices = roots
    ok = env.gym.set_actor_root_state_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.root_state_tensor),
                                                      gymtorch.unwrap_tensor(roots), len(roots))
    if not ok:
        raise RuntimeError("Unable to set initial object and goal actor states")
    hand_ids = env.hand_indices.to(torch.int32)
    env._trial_hand_indices = hand_ids
    env.gym.set_dof_state_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.dof_state),
                                          gymtorch.unwrap_tensor(hand_ids), len(hand_ids))
    env.gym.set_dof_position_target_tensor_indexed(env.sim, gymtorch.unwrap_tensor(env.prev_targets),
                                                    gymtorch.unwrap_tensor(hand_ids), len(hand_ids))
    return q_initial, q_goal, cube


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.environ.pop("RVIZ", None)
    with TASK_FILE.open() as handle:
        highlevel = yaml.safe_load(handle)
    original_text = subprocess.check_output(["git", "-C", str(REPOSITORY), "show",
                                             "HEAD:leap_task_B/config/taskB_XL.yaml"], text=True)
    original = yaml.safe_load(original_text)
    directory, event, recorded_pose = latest_grasp_record(args.log_root)
    cases, yaw = make_cases(highlevel, original, recorded_pose)
    with POLICY_FILE.open() as handle:
        config = yaml.safe_load(handle)
    if args.include_recorded_start:
        if args.approach_mode != "direct":
            raise ValueError("--include-recorded-start requires --approach-mode direct")
        cases.append(recorded_start_case(directory, event, config["task"]["env"]["real_to_sim_indices"]))
    # A free-space cube is a control: without contact its initialized
    # orientation must remain unchanged after the first physics step.
    free_quat = Rotation.from_euler("z", yaw, degrees=True).as_quat().tolist()
    cases.append({"name": "free_space_state_check", "group": "validation", "offset_mm": [0, 0],
                  "cube_ros_xyz_m": [-0.20, 0.20, 0.20], "cube_quat_xyzw": free_quat,
                  "grasp_q": highlevel["leap_canonical_pose_v2"]})
    print("Latest observed cube: xyz={}, yaw={:.2f}°. Reset yaw={}°.".format(
        [round(float(recorded_pose[k]), 6) for k in ("x_m", "y_m", "z_m")],
        float(recorded_pose["yaw_deg"]), yaw), flush=True)
    print("Comparing {} current and {} original target poses".format(
        sum(c["group"] == "current" for c in cases), sum(c["group"] == "original" for c in cases)), flush=True)

    task = copy.deepcopy(config["task"])
    settings = task["env"]
    settings["numEnvs"] = len(cases)
    settings.pop("debug", None)
    settings["forceScale"] = 0.0
    task["randomize"] = False
    task["on_evaluation"] = False
    rand = settings["randomization"]
    rand.update({"randomizeCOM": False, "randomizeMass": True, "randomizeMassLower": 0.05,
                 "randomizeMassUpper": 0.05, "randomizeFriction": True,
                 "randomizeFrictionLower": 0.4, "randomizeFrictionUpper": 0.4,
                 "randomizeSiliconFrictionLower": 1.2, "randomizeSiliconFrictionUpper": 1.2,
                 "randomizePDGains": True, "randomizePGainLower": 3.0, "randomizePGainUpper": 3.0,
                 "randomizeDGainLower": 0.1, "randomizeDGainUpper": 0.1,
                 "randomizeScale": True, "scaleListInit": True, "randomizeScaleList": [1.0],
                 "joint_limits": 0})
    rand.pop("joint_noise", None)
    # The task normally picks a scale in [0.975, 1.025] while creating each
    # actor. Choose exactly 1.0 at creation time. Changing actor scale after
    # prepare_sim silently restores initial poses in the GPU pipeline.
    original_uniform = np.random.uniform
    scale_draws = []

    def fixed_scale_uniform(low=0.0, high=1.0, size=None):
        if (size is None and np.isscalar(low) and np.isscalar(high) and
                abs(float(low) - 0.975) < 1e-8 and abs(float(high) - 1.025) < 1e-8):
            scale_draws.append(1.0)
            return 1.0
        return original_uniform(low, high, size)

    np.random.uniform = fixed_scale_uniform
    try:
        env = TrialFlip(task, "cuda:0", "cuda:0", -1, True)
    finally:
        np.random.uniform = original_uniform
    if len(scale_draws) != len(cases):
        raise RuntimeError("Unexpected object-scale initialization: {} draws for {} cases".format(
            len(scale_draws), len(cases)))
    env.action_scale = highlevel["control"]["action_scale"]
    env.prepare_evaluation()
    for ptr in env.envs:
        cube_handle = env.gym.find_actor_handle(ptr, "object_cube")
        if abs(env.gym.get_actor_scale(ptr, cube_handle) - 1.0) > 1e-5:
            raise RuntimeError("Failed to set simulated cube to exactly 50 mm")
    player, checkpoint = create_player(config, env.num_obs, len(cases), args.seed)
    q_initial, q_goal, cube_initial = set_initial_states(env, cases, highlevel["leap_canonical_pose_v2"],
                                                        args.approach_mode)
    zero = torch.zeros((len(cases), 16), dtype=torch.float, device=env.device)
    commanded_root = env.root_state_tensor[env.object_indices, :7].clone()
    preparation_rows = []

    def capture_preparation(stage, elapsed):
        pose = env.object_pose.detach().cpu().numpy()
        velocity = env.object_angvel.detach().cpu().numpy()
        for k, case in enumerate(cases):
            preparation_rows.append([case["name"], stage, round(elapsed, 6),
                                     *pose[k].tolist(), *velocity[k].tolist()])

    env.forced_targets = q_initial
    env.step(zero)
    capture_preparation("settle", env.control_dt)
    after_first_step = env.object_pose.clone()
    free_q0 = cube_initial[-1, 3:7]
    free_q1 = after_first_step[-1, 3:7]
    free_dot = min(1.0, abs(float(torch.dot(free_q0, free_q1).item())))
    free_rotation_error = math.degrees(2 * math.acos(free_dot))
    free_xy_error = float(torch.linalg.norm(cube_initial[-1, :2] - after_first_step[-1, :2]).item() * 1000)
    if free_rotation_error > 1.0 or free_xy_error > 1.0:
        raise RuntimeError("Free-space initial-state control failed: rotation {:.1f}°, XY {:.1f}mm".format(
            free_rotation_error, free_xy_error))
    # Use the 1.5 s transition used by the most recent recorded run.
    approach_steps = round(args.approach_s / env.control_dt) if args.approach_mode == "smooth" else 0
    for i in range(approach_steps):
        env.forced_targets = q_initial + (q_goal - q_initial) * ((i + 1) / approach_steps)
        env.step(zero)
        capture_preparation("approach", (i + 1) * env.control_dt)
    stable_count = torch.zeros(len(cases), device=env.device, dtype=torch.long)
    ready = torch.zeros(len(cases), device=env.device, dtype=torch.bool)
    ready_at = torch.full((len(cases),), -1.0, device=env.device)
    max_error = None
    for i in range(round(2.0 / env.control_dt)):
        env.forced_targets = q_goal
        env.step(zero)
        capture_preparation("hold", (i + 1) * env.control_dt)
        max_error = torch.rad2deg(torch.max(torch.abs(env.leap_hand_dof_pos - q_goal), dim=1).values)
        stable_count = torch.where(max_error <= 8.0, stable_count + 1, torch.zeros_like(stable_count))
        now_ready = (stable_count >= 4) & ~ready
        ready_at[now_ready] = (i + 1) * env.control_dt
        ready |= now_ready
        if ready.all():
            break
    q_start = env.leap_hand_dof_pos.clone()
    pose_start = env.object_pose.clone()
    # agent_hw starts with target=measured joints and three identical history frames.
    env.prev_targets[:] = q_start
    env.cur_targets[:] = q_start
    env.forced_targets = None
    goal = env.goal_states[:, 3:7].clone()
    norm = 2 * (q_start - env.leap_hand_dof_lower_limits) / (
        env.leap_hand_dof_upper_limits - env.leap_hand_dof_lower_limits) - 1
    initial_phase = torch.tensor([0.0, 1.0], device=env.device).repeat(len(cases), 1)
    frame = torch.cat((norm, q_start, goal, initial_phase), dim=1)
    obs = frame.repeat(1, 3).float()
    env.progress_buf[:] = 0
    # B face outward normal from cube_face_offset.yaml: [0,-1,0].
    b_axis = torch.tensor([0., -1., 0.], device=env.device).repeat(len(cases), 1)
    a_axis = torch.tensor([0., 0., 1.], device=env.device).repeat(len(cases), 1)
    rows = []
    first_up = np.full(len(cases), np.nan)
    first_stable = np.full(len(cases), np.nan)
    first_exit = np.full(len(cases), np.nan)
    stable = np.zeros(len(cases), dtype=int)
    max_b_up = np.full(len(cases), -1.0)
    still_valid = np.ones(len(cases), dtype=bool)
    training_done_first = np.full(len(cases), -1, dtype=int)
    step_count = round(FLIP_WINDOW / env.control_dt)
    for step in range(step_count):
        with torch.no_grad():
            action = player.get_action(obs, True)
        env.step(action)
        pose = env.eval_pose.detach().cpu().numpy()
        b_up = quat_apply(env.eval_pose[:, 3:7], b_axis)[:, 2].detach().cpu().numpy()
        a_up = quat_apply(env.eval_pose[:, 3:7], a_axis)[:, 2].detach().cpu().numpy()
        original_done = env.eval_done.detach().cpu().numpy().astype(bool)
        training_done_first[(training_done_first < 0) & original_done] = step + 1
        now_s = (step + 1) * env.control_dt
        for k, case in enumerate(cases):
            dx = pose[k, 0] - case["cube_ros_xyz_m"][0]
            dy = pose[k, 1] - case["cube_ros_xyz_m"][1]
            # Also require the cube to remain near the work area and above the palm.
            valid_area = pose[k, 2] >= 0.575 and math.hypot(dx, dy) <= 0.05
            if not valid_area and still_valid[k]:
                first_exit[k] = now_s
                still_valid[k] = False
            if still_valid[k]:
                max_b_up[k] = max(max_b_up[k], b_up[k])
            up = bool(b_up[k] > 0.965 and a_up[k] <= 0.965 and still_valid[k])
            if up and np.isnan(first_up[k]):
                first_up[k] = now_s
            stable[k] = stable[k] + 1 if up else 0
            if stable[k] >= 4 and np.isnan(first_stable[k]):
                first_stable[k] = now_s
            rows.append([case["name"], round(now_s, 6), *pose[k].tolist(), float(b_up[k]),
                         float(a_up[k]), math.hypot(dx, dy), int(valid_area), int(up)])
        actual = env.leap_hand_dof_pos.clone()
        norm = 2 * (actual - env.leap_hand_dof_lower_limits) / (
            env.leap_hand_dof_upper_limits - env.leap_hand_dof_lower_limits) - 1
        phase_angle = step * (2 * math.pi / 2.0) * env.control_dt
        phase = torch.tensor([math.sin(phase_angle), math.cos(phase_angle)], device=env.device).repeat(len(cases), 1)
        frame = torch.cat((norm, env.cur_targets.clone(), goal, phase), dim=1)
        obs = torch.cat((obs[:, frame.shape[1]:], frame), dim=1).float()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "cube_trajectories.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "flip_s", "x_sim_m", "y_sim_m", "z_sim_m", "qx", "qy", "qz", "qw",
                         "face_B_up_dot", "face_A_up_dot", "xy_drift_m", "within_work_area", "B_up"])
        writer.writerows(rows)
    with (args.output / "grasp_preparation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "stage", "stage_time_s", "x_sim_m", "y_sim_m", "z_sim_m",
                         "qx", "qy", "qz", "qw", "wx_rad_s", "wy_rad_s", "wz_rad_s"])
        writer.writerows(preparation_rows)
    def maybe(x):
        return None if not math.isfinite(float(x)) else float(x)
    for k, case in enumerate(cases):
        case.update({"ready_within_8deg": bool(ready[k].item()), "ready_time_s": float(ready_at[k].item()),
                     "commanded_root_before_first_step": commanded_root[k].tolist(),
                     "cube_after_first_step": after_first_step[k].tolist(),
                     "grasp_max_error_deg_at_policy_start": float(max_error[k].item()),
                     "actual_policy_start_cube_ros_xyz_m": (pose_start[k, :3] - torch.tensor([0, 0, 0.5], device=env.device)).tolist(),
                     "actual_policy_start_cube_quat_xyzw": pose_start[k, 3:7].tolist(),
                     "actual_policy_start_joint_q": q_start[k].tolist(),
                     "initial_position_shift_mm": float(torch.linalg.norm(pose_start[k, :3] - cube_initial[k, :3]).item() * 1000),
                     "first_exit_work_area_s": maybe(first_exit[k]),
                     "first_B_up_s": maybe(first_up[k]), "first_B_up_stable_0_2s": maybe(first_stable[k]),
                     "best_B_angle_to_up_deg": (None if max_b_up[k] == -1 else
                                                 float(math.degrees(math.acos(max(-1, min(1, max_b_up[k])))))),
                     "original_sim_first_done_step": int(training_done_first[k])})
    result = {
        "date": datetime.now().astimezone().isoformat(), "source_session": str(directory),
        "source_grasp_event": event, "source_cube_pose": recorded_pose,
        "current_reset_xy_m": highlevel["reset_object_pos"]["flip"][:2],
        "original_reset_xy_m": original["reset_object_pos"]["flip"][:2],
        "reset_height_m": float(recorded_pose["z_m"]), "reset_yaw_deg": yaw,
        "free_space_initialization_check": {"rotation_error_deg": free_rotation_error,
                                             "xy_error_mm": free_xy_error},
        "checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "joint_order": env.gym.get_asset_dof_names(env.hand_asset), "cases": cases,
        "settings": {"seed": args.seed, "control_dt_s": env.control_dt, "action_scale": env.action_scale,
                     "approach_mode": args.approach_mode,
                     "approach_s": args.approach_s if args.approach_mode == "smooth" else 0,
                     "flip_s": FLIP_WINDOW, "cube_side_m": 0.05,
                     "cube_mass_kg": 0.05, "rigid_friction": 0.4, "fingertip_friction": 1.2,
                     "p_gain": 3, "d_gain": 0.1, "sim_root_height_offset_m": 0.5,
                     "face_B_up_threshold": 0.965, "face_A_not_up_threshold": 0.965,
                     "stable_seconds": 0.2, "area_max_xy_drift_m": 0.05, "min_cube_sim_z_m": 0.575,
                     "training_auto_resets": "disabled; recorded original would-terminate step",
                     "limitation": "no camera visibility, HLS motor speed/acceleration/current, or full high-level resets"}}
    (args.output / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("RESULT", json.dumps({group: {"ready": sum(c["ready_within_8deg"] for c in cases if c["group"] == group),
                                        "ever_up": sum(c["first_B_up_s"] is not None for c in cases if c["group"] == group),
                                        "stable_up": sum(c["first_B_up_stable_0_2s"] is not None for c in cases if c["group"] == group)}
                                for group in ("current", "original", "recorded")
                                if any(c["group"] == group for c in cases)}), flush=True)
    print("Saved", args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-root", type=Path, default=Path.home() / "inhand_ws/logs/motor_sessions")
    parser.add_argument("--output", type=Path, default=HERE.parent / "results" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--approach-s", type=float, default=1.5)
    parser.add_argument("--approach-mode", choices=("smooth", "direct"), default="smooth",
                        help="smooth: run the grasp transition; direct: initialize at the IK grasp")
    parser.add_argument("--include-recorded-start", action="store_true",
                        help="also replay the latest measured FLIP_OUT start state (direct mode only)")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
