#!/usr/bin/env python3
"""Retest shortlisted fixed trajectories in a separately initialized simulator."""
import argparse
import csv
import json
import math
from pathlib import Path

import isaacgym  # Must precede torch.
import numpy as np
import torch

from search import free_case, grid, replay, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    src = args.result.resolve()
    meta = json.loads((src / "result.json").read_text())
    ranking = json.loads((src / "candidate_ranking.json").read_text())
    trajectory = torch.tensor(np.load(src / "candidates_sim_rad.npy"), device="cuda:0")
    grasp, base = meta["initial_grasp_sim_rad"], meta["base_cube_ros_xyz_m"]
    training, validation = grid(4., 5., base, grasp), grid(2., 2.5, base, grasp)
    env, config = setup(meta["settings"]["seed"], 28)
    cases = training + [free_case(grasp)]
    shortlist = [r for r in ranking if r["train_success"] == 27][:6]
    results = []
    for item in shortlist:
        per_wait = []
        for wait in (0, 10):
            outcomes, shifts, _, _ = replay(env, cases, grasp, trajectory,
                                             [(item["candidate"], item["frames"])], 40,
                                             extra_settle_steps=wait)
            result = outcomes[0]
            per_wait.append({"extra_wait_s": wait * env.control_dt,
                             "success": int(result["success"].sum()),
                             "center_success": bool(result["success"][13]),
                             "min_final_b_up_dot": float(min(result["face_b_up"])),
                             "max_settle_shift_mm": float(max(shifts[:27])),
                             "failed_pose_names": [training[i]["name"] for i in range(27)
                                                   if not result["success"][i]]})
        row = {"candidate": item["candidate"], "frames": item["frames"], "waits": per_wait,
               "worst_success": min(r["success"] for r in per_wait),
               "worst_b_up_dot": min(r["min_final_b_up_dot"] for r in per_wait)}
        results.append(row)
        print("candidate {} / {} frames: {} / 27 each".format(item["candidate"], item["frames"],
              [r["success"] for r in per_wait]), flush=True)
    if not results:
        raise RuntimeError("No successful candidates were available to retest")
    results.sort(key=lambda r: (r["worst_success"], sum(x["success"] for x in r["waits"]),
                                r["worst_b_up_dot"], -r["frames"]), reverse=True)
    best = results[0]
    candidate, length = best["candidate"], best["frames"]
    valid_cases = validation + [free_case(grasp)]
    validations = []
    for wait in (0, 10):
        outcomes, shifts, free_check, _ = replay(env, valid_cases, grasp, trajectory,
                                                 [(candidate, length)], 40, extra_settle_steps=wait)
        validations.append((wait, outcomes[0], shifts, free_check))
    args.output.mkdir(parents=True, exist_ok=True)
    q = trajectory[:length, candidate].cpu().numpy()
    np.save(args.output / "fixed_trajectory_sim_rad.npy", q)
    order = config["task"]["env"]["sim_to_real_indices"]
    with (args.output / "fixed_trajectory.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s"] + ["id{}_deg".format(i) for i in range(16)])
        for i, frame in enumerate(q):
            writer.writerow([round(i * env.control_dt, 6)] +
                            [round(float(frame[k]) * 180 / math.pi, 4) for k in order])
    with (args.output / "validation.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["extra_wait_s", "dx_mm", "dy_mm", "yaw_offset_deg", "initial_settle_shift_mm",
                         "B_face_up_at_end", "face_B_up_dot_at_end", "xy_drift_mm", "within_work_area"])
        for wait, result, shifts, _ in validations:
            for i, case in enumerate(validation):
                writer.writerow([wait * env.control_dt, *case["offset_mm"], case["yaw_offset_deg"],
                                 float(shifts[i]), int(result["success"][i]),
                                 float(result["face_b_up"][i]), float(result["drift_mm"][i]),
                                 int(result["still_in_area"][i])])
    meta.update({"source_search_result": str(src), "selected_candidate": candidate, "fixed_frames": length,
                 "fixed_duration_s": length * env.control_dt,
                 "independent_simulator_env_count": 28, "independent_shortlist_results": results,
                 "independent_selection_success_each_wait": [r["success"] for r in best["waits"]],
                 "independent_validation_success_each_wait": [int(v[1]["success"].sum()) for v in validations],
                 "independent_validation_count_each_wait": 27,
                 "independent_validation_center_success_each_wait": [bool(v[1]["success"][13]) for v in validations]})
    # The original large-batch validation referred to another selected trajectory.
    for key in ("selection_success", "selection_success_each_wait", "validation_success_each_wait",
                "validation_center_success_each_wait"):
        meta.pop(key, None)
    (args.output / "result.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Best candidate {} / {} frames, selection {} / 27; validation {} / 27.".format(
        candidate, length, meta["independent_selection_success_each_wait"],
        meta["independent_validation_success_each_wait"]), flush=True)


if __name__ == "__main__":
    main()
