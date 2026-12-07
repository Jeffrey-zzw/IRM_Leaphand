#!/usr/bin/env python3
"""Render the saved 21:59 RESET_OBJECT baseline; never accesses hardware."""
import json
import math
from pathlib import Path
import subprocess

import isaacgym  # Import before torch.
from isaacgym import gymapi
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from leapsim.experiments.fixed_flip.search import free_case, setup
from leapsim.experiments.reset_target_flip.evaluate import set_initial_states
from replay_baseline import CASES, ROOT, read_record


HERE = Path(__file__).resolve().parent
OUT = HERE / "results/baseline_second"


def main():
    begin, approach_end, push_end, end = CASES["second"]
    _, _, q0, frames, pose = read_record(ROOT, begin, end)
    offsets = [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)]
    cases = [{"name": str(offset),
              "cube_ros_xyz_m": [pose[0] + offset[0] / 1000,
                                  pose[1] + offset[1] / 1000, pose[2]],
              "cube_quat_xyzw": pose[3:], "grasp_q": q0} for offset in offsets]
    cases.append(free_case(q0))
    original = np.load(OUT / "baseline_sim_history.npy")[:, 0, :]
    env, _ = setup(42, len(cases), graphics=True)
    camera_props = gymapi.CameraProperties()
    camera_props.width, camera_props.height = 720, 600
    camera_props.horizontal_fov = 44
    ptr = env.envs[0]
    cameras = []
    positions = [(-.07, -.06, .94), (-.25, -.19, .83)]
    for position in positions:
        camera = env.gym.create_camera_sensor(ptr, camera_props)
        if camera < 0:
            raise RuntimeError("Failed to create the simulation camera")
        env.gym.set_camera_location(camera, ptr, gymapi.Vec3(*position),
                                    gymapi.Vec3(-.05, .03, .58))
        cameras.append(camera)

    initial, _, commanded = set_initial_states(env, cases, q0, "direct")
    zero = torch.zeros((len(cases), 16), device=env.device)
    env.forced_targets = initial
    env.step(zero)
    dot = min(1., abs(float(torch.dot(commanded[-1, 3:7], env.object_pose[-1, 3:7]))))
    if math.degrees(2 * math.acos(dot)) > 1:
        raise RuntimeError("Free-space initial-state validation failed")
    for _ in range(4):
        env.step(zero)

    out_video = OUT / "reset_baseline_two_views.mp4"
    encoder = subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", "1440x696", "-r", "10", "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19",
        str(out_video),
    ], stdin=subprocess.PIPE)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 19)
    title_font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 21)

    def render(t, phase):
        env.gym.fetch_results(env.sim, True)
        env.gym.step_graphics(env.sim)
        env.gym.render_all_camera_sensors(env.sim)
        xyz = env.object_pose[0, :3].cpu().numpy()
        panels = []
        for camera, name, camera_pos in zip(cameras, ("俯视角", "侧上视角"), positions):
            image_data = env.gym.get_camera_image(env.sim, ptr, camera, gymapi.IMAGE_COLOR)
            rgba = np.asarray(image_data, dtype=np.uint8).reshape(600, 720, 4)
            image = Image.new("RGB", (720, 696), (22, 27, 35))
            image.paste(Image.fromarray(rgba[:, :, :3].copy(), "RGB"), (0, 96))
            draw = ImageDraw.Draw(image)
            draw.text((12, 7), "仿真回放 · " + name + " · " + phase,
                      font=title_font, fill=(255, 255, 255))
            draw.text((12, 40), "仿真时间 {:.2f} 秒    方块 X {:.1f}  Y {:.1f} mm".format(
                t, xyz[0] * 1000, xyz[1] * 1000), font=font, fill=(227, 232, 238))
            draw.text((12, 69), "目标 X -50.0  Y 45.0 mm    拇指目标固定", font=font,
                      fill=(227, 232, 238))
            # Project the world XY axes onto each camera's viewing plane.
            forward = np.array([-.05, .03, .58]) - np.array(camera_pos)
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0., 0., 1.])
            right /= np.linalg.norm(right)
            up = np.cross(right, forward)
            origin = np.array([650., 650.])
            draw.rectangle((580, 575, 719, 695), fill=(28, 33, 40))
            for axis, label, color in (([1., 0., 0.], "+X", (255, 100, 95)),
                                       ([0., 1., 0.], "+Y", (110, 225, 130))):
                vector = np.array([np.dot(axis, right), -np.dot(axis, up)])
                vector /= np.linalg.norm(vector)
                tip = origin + vector * 39
                perpendicular = np.array([-vector[1], vector[0]])
                draw.line([tuple(origin), tuple(tip)], fill=color, width=4)
                draw.polygon([tuple(tip), tuple(tip - vector * 9 + perpendicular * 4),
                              tuple(tip - vector * 9 - perpendicular * 4)], fill=color)
                draw.text(tuple(tip + vector * 4 - np.array([8, 10])), label, font=font, fill=color)
            panels.append(np.asarray(image))
        return np.concatenate(panels, axis=1).tobytes()

    errors_xy, errors_q = [], []
    try:
        first = render(0., "接近方块前")
        for _ in range(10):
            encoder.stdin.write(first)
        progress = -1
        total = end - begin
        for step in range(math.ceil(total / env.control_dt) + 1):
            t = min(step * env.control_dt, total)
            while progress + 1 < len(frames) and frames[progress + 1][0] <= t:
                progress += 1
            target = q0 if progress < 0 else frames[progress][1]
            env.forced_targets = torch.tensor(target, dtype=torch.float, device=env.device).repeat(len(cases), 1)
            env.step(zero)
            actual_t = t + env.control_dt
            obj = env.object_pose[0, :7].cpu().numpy()
            q = env.leap_hand_dof_pos[0].cpu().numpy()
            errors_xy.append(float(np.linalg.norm(obj[:2] - original[step, 1:3]) * 1000))
            errors_q.append(float(np.max(np.abs(q - original[step, 8:]) * 180 / math.pi)))
            phase = ("接近方块" if actual_t < approach_end - begin else
                     "推向目标" if actual_t < push_end - begin else "手部退回")
            final = render(min(actual_t, total), phase)
            encoder.stdin.write(final)
        for _ in range(10):
            encoder.stdin.write(final)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("ffmpeg failed")
    finally:
        if encoder.poll() is None:
            encoder.kill()
    result = {"source": str(OUT / "baseline_sim_history.npy"), "video": str(out_video),
              "max_cube_xy_difference_mm": max(errors_xy),
              "mean_cube_xy_difference_mm": float(np.mean(errors_xy)),
              "max_joint_difference_deg": max(errors_q), "playback_speed": 0.5}
    (OUT / "render_report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
