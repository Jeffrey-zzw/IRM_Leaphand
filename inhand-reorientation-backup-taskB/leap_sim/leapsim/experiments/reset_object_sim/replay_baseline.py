#!/usr/bin/env python3
"""Replay a recorded RESET_OBJECT in Isaac Gym; never opens a motor device."""
import argparse
import csv
import json
import math
from pathlib import Path

import isaacgym  # Must precede torch.
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from leapsim.experiments.fixed_flip.search import free_case, setup
from leapsim.experiments.reset_target_flip.evaluate import set_initial_states


ROOT = Path.home() / "inhand_ws/logs/motor_sessions/20261125_215811_592787_194046"
CASES = {
    "first": (44.650721, 46.475574, 48.307687, 50.120477),
    "second": (70.394283, 72.177750, 74.007544, 75.824116),
}
ORDER = [1, 0, 2, 3, 12, 13, 14, 15, 5, 4, 6, 7, 9, 8, 10, 11]


def read_record(session, begin, end):
    with (session / "cube_pose.csv").open(newline="") as handle:
        cube = max((r for r in csv.DictReader(handle) if 0 <= begin - float(r["elapsed_s"]) < .25),
                   key=lambda r: float(r["elapsed_s"]))
    feedback = {}
    with (session / "motors.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            motor_id, t = int(row["motor_id"]), float(row["elapsed_s"])
            if 0 <= begin - t < .25 and (motor_id not in feedback or t > float(feedback[motor_id]["elapsed_s"])):
                feedback[motor_id] = row
    if set(feedback) != set(range(16)):
        raise ValueError("Missing recent feedback before recorded reset")
    q = [int(feedback[i]["position_ticks"]) * 2 * math.pi / 4096 - math.pi for i in ORDER]
    groups = {}
    with (session / "commands.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            t = float(row["elapsed_s"])
            if begin <= t <= end:
                groups.setdefault(t, {})[int(row["motor_id"])] = int(row["target_ticks"])
    frames = []
    for t, motors in sorted(groups.items()):
        if set(motors) != set(range(16)):
            raise ValueError("Missing targets at {}".format(t))
        frames.append((t - begin, [motors[i] * 2 * math.pi / 4096 - math.pi for i in ORDER]))
    pose = [float(cube[k]) for k in ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")]
    return cube, feedback, q, frames, pose


def run(args):
    begin, step2_end, step3_end, end = CASES[args.case]
    cube, feedback, q0, frames, pose = read_record(args.session, begin, end)
    shifts = [(0., 0., 0.), (2., 0., 0.), (-2., 0., 0.), (0., 2., 0.), (0., -2., 0.)]
    variants = []
    for dx, dy, dyaw in shifts:
        quat = (Rotation.from_euler("z", dyaw, degrees=True) * Rotation.from_quat(pose[3:])).as_quat().tolist()
        variants.append({"name": "x{:+g}_y{:+g}_yaw{:+g}".format(dx, dy, dyaw),
                         "cube_ros_xyz_m": [pose[0]+dx/1000, pose[1]+dy/1000, pose[2]],
                         "cube_quat_xyzw": quat, "grasp_q": q0})
    cases = variants + [free_case(q0)]
    env, _ = setup(42, len(cases))
    q_init, _, commanded = set_initial_states(env, cases, q0, "direct")
    zeros = torch.zeros((len(cases), 16), device=env.device)
    env.forced_targets = q_init
    env.step(zeros)
    # A free-space control detects corrupted GPU initialization.
    free_dot = min(1., abs(float(torch.dot(commanded[-1, 3:7], env.object_pose[-1, 3:7]).item())))
    free_deg = math.degrees(2 * math.acos(free_dot))
    free_xy = float(torch.linalg.norm(commanded[-1, :2] - env.object_pose[-1, :2]).item() * 1000)
    if free_deg > 1 or free_xy > 1:
        raise RuntimeError("Free-space initialization failed: {}°, {} mm".format(free_deg, free_xy))
    for _ in range(4):
        env.step(zeros)
    start = env.object_pose.clone()
    settle_mm = torch.linalg.norm(start[:, :3] - commanded[:, :3], dim=1).cpu().numpy()*1000
    progress = -1
    history = []
    total = end - begin
    for step in range(math.ceil(total/env.control_dt)+1):
        t = min(step * env.control_dt, total)
        while progress + 1 < len(frames) and frames[progress+1][0] <= t:
            progress += 1
        target = q0 if progress < 0 else frames[progress][1]
        env.forced_targets = torch.tensor(target, dtype=torch.float, device=env.device).repeat(len(cases), 1)
        env.step(zeros)
        history.append(np.column_stack((np.repeat(t + env.control_dt, len(variants)),
                         env.object_pose[:len(variants), :7].cpu().numpy(),
                         env.leap_hand_dof_pos[:len(variants), :].cpu().numpy())))
    args.output.mkdir(parents=True, exist_ok=True)
    history = np.stack(history)
    np.save(args.output / "baseline_sim_history.npy", history)
    with (args.output / "baseline_cube.csv").open("w", newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(["case","elapsed_s","x_world_m","y_world_m","z_world_m","qx","qy","qz","qw"])
        for frame in history:
            for case,row in zip(variants,frame):
                writer.writerow([case["name"],row[0],row[1],row[2],row[3]-.5,*row[4:8]])
    results=[]
    for i,case in enumerate(variants):
        rows=history[:,i,:]; item={"name":case["name"],"requested_start_xyz_m":case["cube_ros_xyz_m"],
            "after_settle_xyz_m":[float(start[i,0]),float(start[i,1]),float(start[i,2])-.5],
            "settle_movement_mm":float(settle_mm[i])}
        for label,target in (("approach_end",step2_end-begin),("target_move_end",step3_end-begin),("return_end",end-begin)):
            j=int(np.argmin(abs(rows[:,0]-target))); item[label+"_xyz_m"]=[float(rows[j,1]),float(rows[j,2]),float(rows[j,3])-.5]
        results.append(item)
    result={"recorded_session":str(args.session),"case":args.case,"elapsed_start_s":begin,"elapsed_end_s":end,
            "step2_end_s":step2_end,"step3_end_s":step3_end,"frame_count":len(frames),
            "source_initial_cube":{k:cube[k] for k in ("timestamp","elapsed_s","x_m","y_m","z_m","qx","qy","qz","qw")},
            "source_oldest_motor_sample_age_ms":max((begin-float(x["elapsed_s"]))*1000 for x in feedback.values()),
            "control_dt_s":env.control_dt,"free_space_initialization":{"rotation_error_deg":free_deg,"xy_error_mm":free_xy},
            "simulation":"Fixed 50mm cube, 50g, friction .4/1.2, simulator position actuator; no physical motor speed/current model",
            "cases":results}
    (args.output/'baseline_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,default=ROOT)
    parser.add_argument('--case',choices=sorted(CASES),default='second')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'results/baseline_second')
    run(parser.parse_args())


if __name__=='__main__':
    main()
