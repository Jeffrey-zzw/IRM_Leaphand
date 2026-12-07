#!/usr/bin/env python3
"""Interactive Isaac Gym replay of the recorded reset; no hardware access."""
import argparse
import json
import math
import time
from pathlib import Path

import isaacgym  # Must precede torch.
from isaacgym import gymapi, gymutil
import numpy as np
import torch

from leapsim.experiments.fixed_flip.search import free_case, setup
from leapsim.experiments.reset_target_flip.evaluate import set_initial_states
from replay_baseline import CASES, ROOT, read_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--middle-thumb", action="store_true",
                       help="show the simulated middle-finger/thumb reset toward (-50,45) mm")
    modes.add_argument("--middle-thumb-52530", action="store_true",
                       help="show the simulated middle-finger/thumb reset toward (-52.5,30) mm")
    args = parser.parse_args()
    middle_thumb = args.middle_thumb or args.middle_thumb_52530
    begin, approach_end, push_end, end = CASES["second"]
    _, _, q0, frames, pose = read_record(ROOT, begin, end)
    offsets = [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)]
    cases = [{"name": str(offset),
              "cube_ros_xyz_m": [pose[0] + offset[0] / 1000,
                                  pose[1] + offset[1] / 1000, pose[2]],
              "cube_quat_xyzw": pose[3:], "grasp_q": q0} for offset in offsets]
    cases.append(free_case(q0))
    if middle_thumb:
        from compare_middle_thumb import make_plan
        case_dir = "middle_thumb_52530_compare" if args.middle_thumb_52530 else "middle_thumb_comparison"
        method_name = "middle_thumb_40_20" if args.middle_thumb_52530 else "middle_thumb_50_10"
        directory = Path(__file__).resolve().parent / "results" / case_dir
        result = json.loads((directory / "result.json").read_text())
        method_index = next(i for i, method in enumerate(result["methods"])
                            if method["name"] == method_name)
        method = result["methods"][method_index]
        history = np.load(directory / "simulation_history.npz")
        index = method_index * len(result["offsets_mm"])
        original = np.column_stack((history["time_s"], history["object_pose"][:, index],
                                    history["joint_position"][:, index]))
        q0_array = np.asarray(q0)
        candidate_plan = make_plan(pose, q0_array, method["virtual_cube_length_m"],
                                   method["height_bias_m"], "middle_thumb", result["goal_xy_m"])
    else:
        original = np.load(Path(__file__).resolve().parent /
                           "results/baseline_second/baseline_sim_history.npy")[:, 0, :]
    env, _ = setup(42, len(cases), graphics=True)
    viewer = env.gym.create_viewer(env.sim, gymapi.CameraProperties())
    if viewer is None:
        raise RuntimeError("Could not open the Isaac Gym viewer")
    ptr = env.envs[0]
    for key, action in [(gymapi.KEY_SPACE, "pause"), (gymapi.KEY_N, "next"),
                        (gymapi.KEY_R, "restart"), (gymapi.KEY_1, "top"),
                        (gymapi.KEY_2, "side"), (gymapi.KEY_ESCAPE, "quit")]:
        env.gym.subscribe_viewer_keyboard_event(viewer, key, action)

    def camera(top=False):
        pos = (-.07, -.06, .94) if top else (-.25, -.19, .83)
        env.gym.viewer_camera_look_at(viewer, ptr, gymapi.Vec3(*pos),
                                      gymapi.Vec3(-.05, .03, .58))

    def restart():
        q, _, command = set_initial_states(env, cases, q0, "direct")
        env.forced_targets = q
        env.step(zeros)
        dot = min(1., abs(float(torch.dot(command[-1, 3:7], env.object_pose[-1, 3:7]))))
        if math.degrees(2 * math.acos(dot)) > 1:
            raise RuntimeError("Free-space initialization did not match the source pose")
        for _ in range(4):
            env.step(zeros)
        return 0, -1

    zeros = torch.zeros((len(cases), 16), device=env.device)
    camera()
    step, progress = restart()
    paused = True
    running = True
    next_step_at = time.monotonic()
    current_phase = None
    max_error_mm = 0.
    axes = gymutil.AxesGeometry(.05)
    print("\n仿真窗口已打开（不会连接或驱动电机）。", flush=True)
    if middle_thumb:
        print("当前：中指和拇指复位方案；食指和无名指目标保持准备姿态。", flush=True)
        print("目标 XY：({:.1f}, {:.1f}) mm".format(
            result["goal_xy_m"][0] * 1000, result["goal_xy_m"][1] * 1000), flush=True)
    print("空格：播放/暂停  N：单步  R：回到开始  1/2：切换初始视角  Esc：退出", flush=True)
    print("鼠标拖动和滚轮可以调整视角。初始为暂停状态。", flush=True)
    while running and not env.gym.query_viewer_has_closed(viewer):
        single_step = False
        for event in env.gym.query_viewer_action_events(viewer):
            if event.value <= 0:
                continue
            if event.action == "quit":
                running = False
            elif event.action == "pause":
                paused = not paused
                next_step_at = time.monotonic()
            elif event.action == "next":
                paused = True
                single_step = True
            elif event.action == "restart":
                step, progress = restart()
                paused = True
                current_phase = None
                max_error_mm = 0.
                print("回到开始，已暂停。", flush=True)
            elif event.action in ("top", "side"):
                camera(event.action == "top")

        if running and (single_step or (not paused and time.monotonic() >= next_step_at)):
            if step < len(original):
                t = min(step * env.control_dt, end - begin)
                if middle_thumb:
                    q1, q2 = candidate_plan
                    if t < approach_end - begin:
                        fraction = min(t / 1.5, 1.)
                        target = (1 - fraction) * q0_array + fraction * q1
                    elif t < push_end - begin:
                        fraction = min((t - (approach_end - begin)) / 1.5, 1.)
                        target = (1 - fraction) * q1 + fraction * q2
                    else:
                        fraction = min((t - (push_end - begin)) / 1.5, 1.)
                        target = (1 - fraction) * q2 + fraction * q0_array
                else:
                    while progress + 1 < len(frames) and frames[progress + 1][0] <= t:
                        progress += 1
                    target = q0 if progress < 0 else frames[progress][1]
                env.forced_targets = torch.tensor(target, dtype=torch.float, device=env.device).repeat(len(cases), 1)
                env.step(zeros)
                cube = env.object_pose[0, :3].cpu().numpy()
                error = float(np.linalg.norm(cube[:2] - original[step, 1:3]) * 1000)
                max_error_mm = max(max_error_mm, error)
                actual_t = min(t + env.control_dt, end - begin)
                phase = ("接近方块" if actual_t < approach_end - begin else
                         "推向目标" if actual_t < push_end - begin else "手部退回")
                if phase != current_phase or single_step:
                    print("{:.2f}s  {}  方块 X={:.1f} Y={:.1f} mm".format(
                        actual_t, phase, cube[0] * 1000, cube[1] * 1000), flush=True)
                    current_phase = phase
                step += 1
                next_step_at = time.monotonic() + env.control_dt / .5
            else:
                paused = True
                print("回放结束；与已保存的方块轨迹最大偏差 {:.2f} mm。按 R 可重看。".format(
                    max_error_mm), flush=True)
        env.gym.fetch_results(env.sim, True)
        env.gym.step_graphics(env.sim)
        env.gym.clear_lines(viewer)
        gymutil.draw_lines(axes, env.gym, viewer, ptr,
                           gymapi.Transform(p=gymapi.Vec3(0, 0, .5)))
        env.gym.draw_viewer(viewer, env.sim, True)
        time.sleep(.02)
    env.gym.destroy_viewer(viewer)


if __name__ == "__main__":
    main()
