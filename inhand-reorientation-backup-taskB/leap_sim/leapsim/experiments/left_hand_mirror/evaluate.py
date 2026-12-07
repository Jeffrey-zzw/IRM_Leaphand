#!/usr/bin/env python3
"""Headless mirrored-hand policy evaluation. No ROS or hardware access."""
import argparse
import copy
import hashlib
import json
import os
import random
from pathlib import Path

# Isaac Gym must be imported before torch.
import isaacgym  # noqa: F401
from isaacgym.torch_utils import quat_conjugate, quat_mul
import gym
import numpy as np
import torch
import yaml
from rl_games.algos_torch import model_builder
from rl_games.torch_runner import Runner, _override_sigma, _restore

from leapsim.learning import amp_continuous, amp_models, amp_network_builder, amp_players
from leapsim.tasks.leap_hand_flip import LeapHandFlip
from leapsim.tasks.leap_hand_rot import LeapHandRot
from leapsim.utils.rlgames_utils import RLGPUAlgoObserver


HERE = Path(__file__).resolve()
LEAPSIM = HERE.parents[2]
SIM_ROOT = HERE.parents[3]
POLICIES = {
    "flip": "leap-flip-still-vortex-168.yaml",
    "cw": "leap-rot-chocolate-lake-144.yaml",
    "ccw": "leap-rot-feasible-valley-160.yaml",
}


def reflect_pose_tensor(poses):
    """Reflect xyz and xyzw quaternion in the world Y plane (S R S)."""
    out = poses.clone()
    out[..., 1] *= -1
    out[..., 3] *= -1
    out[..., 5] *= -1
    return out


def left_observation_to_right(obs, include_object_target):
    """Map this experiment's left q=-q_right convention into the training convention."""
    frame_count = 3
    out = obs.clone().reshape(obs.shape[0], frame_count, -1)
    out[:, :, :16] *= -1  # normalized joint positions: left limits are mirrored too
    out[:, :, 16:32] *= -1  # previous joint position targets, in radians
    if include_object_target:
        # Frames contain the desired orientation as xyzw. Reflection S R S
        # maps quaternion (x, y, z, w) to (-x, y, -z, w).
        out[:, :, 32] *= -1
        out[:, :, 34] *= -1
    return out.reshape_as(obs)


class EvaluationMixin:
    """Capture pre-reset state, and construct a mirrored environment when requested."""
    mirror_left = False

    def _init_object_pose(self):
        hand_pose, object_pose = super()._init_object_pose()
        if self.mirror_left:
            object_pose.p.y *= -1
            object_pose.r.x *= -1
            object_pose.r.z *= -1
        return hand_pose, object_pose

    def prepare_evaluation(self):
        tip_names = ["finger1_tip_center", "thumb_tip_center", "finger2_tip_center", "finger3_tip_center"]
        self.eval_tip_indices = [self.gym.find_asset_rigid_body_index(self.hand_asset, name) for name in tip_names]
        if any(index < 0 for index in self.eval_tip_indices):
            raise RuntimeError("A required fingertip frame is missing from the hand asset")
        if self.mirror_left:
            for scale, states in self.saved_grasping_states.items():
                states = states.clone()
                states[:, :16] *= -1
                states[:, 16:23] = reflect_pose_tensor(states[:, 16:23])
                self.saved_grasping_states[scale] = states
            # Angular velocity is an axial vector: (-wx, wy, -wz).
            self.rot_axis_buf[:, 0] *= -1
            self.rot_axis_buf[:, 2] *= -1

    def compute_reward(self, actions):
        super().compute_reward(actions)
        # Base tasks reset some envs immediately afterwards, so copy first.
        self.eval_pose = self.object_pose.clone()
        self.eval_done = self.done_buf.clone()
        self.eval_tip = self.rigid_body_states[:, self.eval_tip_indices, :3].clone()
        self.eval_q = self.leap_hand_dof_pos.clone()
        self.eval_success = (self.reset_goal_buf.clone() if hasattr(self, "reset_goal_buf")
                             else torch.zeros_like(self.done_buf))


class EvalFlip(EvaluationMixin, LeapHandFlip):
    pass


class EvalRot(EvaluationMixin, LeapHandRot):
    pass


def create_player(config, obs_size, env_count, seed):
    train = copy.deepcopy(config["train"])
    # Runner.load reseeds Python/NumPy/torch from this field. Override the
    # checkpoint's training seed so different evaluation seeds sample new grasps.
    train["params"]["seed"] = seed
    train["params"]["config"]["env_info"] = {
        "observation_space": gym.spaces.Box(np.full(obs_size, -np.inf), np.full(obs_size, np.inf)),
        "action_space": gym.spaces.Box(np.full(16, -1.0), np.full(16, 1.0)),
        "agents": 1,
    }
    runner = Runner(RLGPUAlgoObserver())
    runner.algo_factory.register_builder("amp_continuous", lambda **kw: amp_continuous.AMPAgent(**kw))
    runner.player_factory.register_builder("amp_continuous", lambda **kw: amp_players.AMPPlayerContinuous(**kw))
    model_builder.register_model("continuous_amp", lambda network, **kw: amp_models.ModelAMPContinuous(network))
    model_builder.register_network("amp", lambda **kw: amp_network_builder.AMPBuilder())
    runner.load(train)
    runner.reset()
    player = runner.create_player()
    checkpoint = LEAPSIM / "runs" / config["checkpoint"]
    restore_args = {"train": False, "play": True, "checkpoint": str(checkpoint), "sigma": None}
    _restore(player, restore_args)
    _override_sigma(player, restore_args)
    player.get_batch_size(torch.zeros((env_count, obs_size), device="cuda:0"), env_count)
    player.init_rnn()
    return player, checkpoint


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    # Prevent an inherited visualization setting from disabling simulated actions.
    os.environ.pop("RVIZ", None)

    with (LEAPSIM / "cfg/dict" / POLICIES[args.policy]).open() as f:
        config = yaml.safe_load(f)
    task = copy.deepcopy(config["task"])
    e = task["env"]
    e["numEnvs"] = args.envs
    e.pop("debug", None)  # The original debug mode can exit and write files during rollout.
    e["forceScale"] = 0.0
    task["randomize"] = False
    task["on_evaluation"] = False
    rand = e["randomization"]
    # Paired tests: no COM perturbation; use the same fixed contact/mass/PD
    # parameters on each side. The original cache still supplies varied grasps.
    rand["randomizeCOM"] = False
    rand["randomizeMass"] = True
    rand["randomizeMassLower"] = rand["randomizeMassUpper"] = 0.05
    rand["randomizeFriction"] = True
    rand["randomizeFrictionLower"] = rand["randomizeFrictionUpper"] = 0.4
    rand["randomizeSiliconFrictionLower"] = rand["randomizeSiliconFrictionUpper"] = 1.2
    rand["randomizePDGains"] = True
    rand["randomizePGainLower"] = rand["randomizePGainUpper"] = 3.0
    rand["randomizeDGainLower"] = rand["randomizeDGainUpper"] = 0.1
    rand.pop("joint_noise", None)
    rand["joint_limits"] = 0
    rand["randomizeScale"] = True
    rand["scaleListInit"] = True
    rand["randomizeScaleList"] = [1.0]

    mirrored = args.hand == "left"
    if mirrored:
        e["asset"]["handAsset"] = "assets/leap_hand_mirror_paired/leaphand_high_palm.urdf"
    env_type = EvalFlip if args.policy == "flip" else EvalRot
    env_type.mirror_left = mirrored
    env = env_type(task, "cuda:0", "cuda:0", -1, True)
    env.prepare_evaluation()
    player, checkpoint = create_player(config, env.num_obs, args.envs, args.seed)

    ids = torch.arange(args.envs, dtype=torch.long, device=env.device)
    env.reset_idx(ids)
    init_q = env.init_pose_buf.detach().clone()
    init_obj = env.object_init_pose_buf.detach().clone()
    obs = env.reset()["obs"]
    prev_quat = env.eval_pose[:, 3:7].clone()
    active = torch.ones(args.envs, dtype=torch.bool, device=env.device)
    signed_angle = torch.zeros(args.envs, device=env.device)
    peak_angle = torch.zeros_like(signed_angle)
    task_success = torch.zeros_like(active)
    terminated = torch.zeros_like(active)
    termination_step = torch.full((args.envs,), -1, dtype=torch.int32, device=env.device)
    initial_tip = env.eval_tip.clone()
    initial_obs = obs.clone()
    axis = 1 if args.policy == "flip" else 2
    sign = 1 if args.policy in ("flip", "ccw") else -1
    if mirrored and axis == 2:
        sign *= -1

    for step in range(1, args.steps + 1):
        policy_obs = left_observation_to_right(obs, args.policy == "flip") if mirrored else obs
        with torch.no_grad():
            action = player.get_action(policy_obs, True)
        if mirrored:
            action = -action
        observations, _, _, _ = env.step(action)
        obs = observations["obs"]
        q = env.eval_pose[:, 3:7]
        delta = quat_mul(q, quat_conjugate(prev_quat))
        delta = torch.where(delta[:, 3:4] < 0, -delta, delta)
        increments = 2.0 * torch.atan2(delta[:, axis], delta[:, 3]) * sign
        signed_angle += torch.where(active, increments, torch.zeros_like(increments))
        peak_angle = torch.where(active, torch.maximum(peak_angle, signed_angle), peak_angle)
        task_success |= active & env.eval_success.bool()
        just_done = active & env.eval_done.bool()
        termination_step[just_done] = step
        terminated |= just_done
        active &= ~just_done
        prev_quat = q.clone()
        if not active.any():
            break

    def array(tensor):
        return tensor.detach().cpu().numpy().tolist()

    if mirrored:
        init_q = -init_q
        init_obj = reflect_pose_tensor(init_obj)
        initial_tip[:, :, 1] *= -1
        initial_obs = left_observation_to_right(initial_obs, args.policy == "flip")
    result = {
        "policy": args.policy,
        "hand": args.hand,
        "seed": args.seed,
        "requested_steps": args.steps,
        "executed_steps": step,
        "control_dt_s": float(env.control_dt),
        "num_envs": args.envs,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "joint_order": env.gym.get_asset_dof_names(env.hand_asset),
        "rigid_body_count": env.gym.get_asset_rigid_body_count(env.hand_asset),
        "rigid_shape_count": env.gym.get_asset_rigid_shape_count(env.hand_asset),
        "object_scales": array(env.obj_scales),
        "initial_joint_angles_in_right_convention": array(init_q),
        "initial_object_pose_in_right_convention": array(init_obj),
        "initial_tip_positions_in_right_convention": array(initial_tip),
        "initial_policy_observations": array(initial_obs),
        "peak_signed_axis_degrees": array(torch.rad2deg(peak_angle)),
        "final_signed_axis_degrees": array(torch.rad2deg(signed_angle)),
        "task_success": array(task_success),
        "terminated": array(terminated),
        "termination_step": array(termination_step),
        "assumptions": {
            "left_joint_coordinates": "q_left = -q_right; motor IDs/offsets are not measured",
            "reflection": "world and link local Y; poses transformed with S R S",
            "object_mass_kg": 0.05,
            "rigid_friction": 0.4,
            "soft_friction": 1.2,
            "pd_gains": [3.0, 0.1],
            "random_forces": False,
            "object_com_randomization": False,
            "initialization": "original grasp cache; policy primitive only, no high-level regrasp",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("RESULT", json.dumps({"policy": args.policy, "hand": args.hand,
                                "num_envs": args.envs, "steps": step,
                                "goal_successes": int(task_success.sum()),
                                "reached_75_deg": int((torch.rad2deg(peak_angle) >= 75).sum()),
                                "reached_90_deg": int((torch.rad2deg(peak_angle) >= 90).sum()),
                                "terminated": int(terminated.sum()),
                                "mean_peak_deg": float(torch.rad2deg(peak_angle).mean())}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=tuple(POLICIES), required=True)
    p.add_argument("--hand", choices=("right", "left"), required=True)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.envs < 1 or a.steps < 1:
        p.error("--envs and --steps must be positive")
    run(a)


if __name__ == "__main__":
    main()
