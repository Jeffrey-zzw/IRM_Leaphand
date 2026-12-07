#!/usr/bin/env python3
"""Render the selected fixed trajectory in three simulated starting poses."""
import argparse
import json
from pathlib import Path
import subprocess

import isaacgym  # Must precede torch.
from isaacgym import gymapi
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from search import free_case, initialize, pose_measures, scenario, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    directory = args.result.expanduser().resolve()
    meta = json.loads((directory / "result.json").read_text())
    grasp, base = meta["initial_grasp_sim_rad"], meta["base_cube_ros_xyz_m"]
    variants = [(0, 0, 0), (-4, -4, -5), (4, 4, 5)]
    cases = [scenario(*p, base, grasp) for p in variants] + [free_case(grasp)]
    env, _ = setup(meta["settings"]["seed"], len(cases), graphics=True)
    properties = gymapi.CameraProperties()
    properties.width, properties.height = 480, 420
    properties.horizontal_fov = 44.
    cameras = []
    for ptr in env.envs[:len(variants)]:
        handle = env.gym.create_camera_sensor(ptr, properties)
        if handle < 0:
            raise RuntimeError("Failed to create simulated camera")
        env.gym.set_camera_location(handle, ptr, gymapi.Vec3(-.25, -.19, .83),
                                    gymapi.Vec3(-.05, .03, .58))
        cameras.append(handle)
    zeros, start, _, _, _ = initialize(env, cases, grasp)
    initial_xyz = start[:, :3].clone()
    sequence = torch.tensor(np.load(directory / "fixed_trajectory_sim_rad.npy"), device=env.device)
    pre_steps = 10
    post_steps = 40
    outpath = directory / "fixed_flip_three_poses.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1440x420", "-r", "20", "-i", "-", "-an", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "20", str(outpath)]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    try:
        for frame in range(pre_steps + len(sequence) + post_steps):
            if frame < pre_steps:
                target = torch.tensor(grasp, dtype=torch.float, device=env.device)
                label, elapsed = "START", 0.
            elif frame < pre_steps + len(sequence):
                i = frame - pre_steps
                target = sequence[i]
                label, elapsed = "FIXED MOTION", (i + 1) * env.control_dt
            else:
                target = sequence[-1]
                label, elapsed = "HOLD", (frame - pre_steps + 1) * env.control_dt
            env.forced_targets = target[None, :].repeat(len(cases), 1)
            env.step(zeros)
            b, a, _, _ = pose_measures(env, initial_xyz)
            env.gym.fetch_results(env.sim, True)
            env.gym.step_graphics(env.sim)
            env.gym.render_all_camera_sensors(env.sim)
            images = []
            for i, (ptr, camera, variant) in enumerate(zip(env.envs, cameras, variants)):
                pixels = env.gym.get_camera_image(env.sim, ptr, camera, gymapi.IMAGE_COLOR)
                rgba = np.asarray(pixels, dtype=np.uint8).reshape(properties.height, properties.width, 4)
                image = Image.fromarray(rgba[:, :, :3].copy(), "RGB")
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, properties.width, 66), fill=(18, 22, 29))
                draw.text((10, 7), "dx={:+g} mm  dy={:+g} mm  yaw={:+g} deg".format(*variant),
                          font=font, fill=(255, 255, 255))
                draw.text((10, 34), "{}  {:.2f}s   B-up={:.2f}".format(label, elapsed, float(b[i])),
                          font=font, fill=(233, 235, 240))
                images.append(np.asarray(image))
            encoder.stdin.write(np.concatenate(images, axis=1).tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("ffmpeg failed")
    finally:
        if encoder.poll() is None:
            encoder.kill()
    print("Video:", outpath, flush=True)


if __name__ == "__main__":
    main()
