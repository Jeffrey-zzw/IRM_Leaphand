"""Planning and motor-order conversion for the isolated two-finger trial."""
import contextlib
import io
import math

import numpy as np

from leap_hardware import leap_hand_utils as lhu
from leap_task_B.taskB_utils import (compute_angle_distance, get_euler_from_quat,
                                   get_quat_from_euler, get_z_up_quat,
                                   get_4x4_transform_from_pos_quat)


# Sim order is index, thumb, middle, ring. Motor order is 0..15.
HELD_SIM = np.array([0, 1, 2, 3, 12, 13, 14, 15])
HELD_MOTORS = np.array([0, 1, 2, 3, 8, 9, 10, 11])
ACTIVE_SIM = np.array([4, 5, 6, 7, 8, 9, 10, 11])
ACTIVE_MOTORS = np.array([4, 5, 6, 7, 12, 13, 14, 15])
RAD_PER_TICK = 2.0 * math.pi / 4096.0
CENTER_HEIGHT = .008
CENTER_TIP_OFFSET = .010
CENTER_THUMB_APPROACH_MARGIN = .0075
CENTER_IK_TOLERANCE = .002
# Combine the index pose recorded at 18:00 and the ring pose at 18:01.
FIXED_AVOIDANCE_TICKS = {0: 1367, 1: 1855, 2: 2356, 3: 2772,
                         8: 2680, 9: 1857, 10: 2836, 11: 2247}


class CenteredPlanUnreachable(Exception):
    """No opposing-face plan met the waypoint tolerance."""


def middle_thumb_plan(commander, cube_pose, goal_xy, initial_sim):
    """Use the same IK and parameters as the selected simulated candidate."""
    cube = np.asarray(cube_pose, dtype=float).copy()
    goal = np.asarray(goal_xy, dtype=float)
    initial = np.asarray(initial_sim, dtype=float)
    if (cube.shape != (7,) or goal.shape != (2,) or initial.shape != (16,) or
            not np.isfinite(cube).all() or not np.isfinite(goal).all() or
            not np.isfinite(initial).all()):
        raise ValueError("方块姿态、复位目标或电机起点无效")
    norm = np.linalg.norm(cube[3:])
    if norm < 1e-6:
        raise ValueError("方块姿态的四元数无效")
    cube[3:] /= norm
    yaw = get_euler_from_quat(get_z_up_quat(cube[3:]))[2]
    nearest_yaw = min((-np.pi / 2, 0., np.pi / 2, np.pi),
                      key=lambda candidate: compute_angle_distance(yaw, candidate))
    previous = (commander.cube_length, commander.fingertip_height_bias,
                commander.fingertip_radius)
    try:
        commander.set_cube_length(.04)
        commander.set_fingertip_height_bias(.02)
        commander.set_fingertip_radius(.01)
        commander.set_fake_cube_transform_from_pos_quat(cube[:3], cube[3:])
        approach = np.asarray(commander.solve_hand_grasp_IK(use_saved_ftip_pos=False), dtype=float).copy()
        commander.set_fake_cube_transform_from_pos_quat(
            [goal[0], goal[1], cube[2]], get_quat_from_euler([0., 0., nearest_yaw]))
        target = np.asarray(commander.solve_hand_grasp_IK(use_saved_ftip_pos=True), dtype=float).copy()
    finally:
        commander.set_cube_length(previous[0])
        commander.set_fingertip_height_bias(previous[1])
        commander.set_fingertip_radius(previous[2])
    if (approach.shape != (16,) or target.shape != (16,) or
            not np.isfinite(approach).all() or not np.isfinite(target).all()):
        raise ValueError("中指和拇指的逆运动学结果无效")
    approach[HELD_SIM] = initial[HELD_SIM]
    target[HELD_SIM] = initial[HELD_SIM]
    return approach, target, nearest_yaw


def middle_thumb_raw_target(sim_position, hand, starting_motor_position, held_motors=HELD_MOTORS):
    """Match the existing sim-to-hardware conversion while holding 8 IDs exactly."""
    pose = np.asarray(sim_position, dtype=float)
    starting = np.asarray(starting_motor_position, dtype=float)
    lower, upper = np.asarray(hand.leap_dof_lower), np.asarray(hand.leap_dof_upper)
    if (pose.shape != (16,) or starting.shape != (16,) or lower.shape != (16,) or
            upper.shape != (16,) or not np.isfinite(pose).all() or
            not np.isfinite(starting).all() or np.any(upper <= lower)):
        raise ValueError("电机目标或模型范围无效")
    normalized = (2 * pose - lower - upper) / (upper - lower)
    # Keep an out-of-model starting pose continuous. The planned waypoints
    # themselves are clipped to the model bounds by the caller.
    normalized = hand.sim_to_real(normalized)
    raw = np.asarray(lhu.sim_ones_to_LEAPhand(normalized), dtype=float)
    # GuardedFT converts radians with int(); use an interior fraction of each
    # original encoder tick to avoid a one-tick floating-point rounding change.
    held_motors = np.asarray(held_motors, dtype=int)
    held_ticks = np.rint(starting[held_motors] / RAD_PER_TICK)
    raw[held_motors] = (held_ticks + .25) * RAD_PER_TICK
    return raw


def fixed_avoidance_pose(start_sim, hand, motor_limits):
    """Set both resting fingers to the selected motor ticks."""
    pose = np.asarray(start_sim, dtype=float).copy()
    if pose.shape != (16,) or not np.isfinite(pose).all():
        raise ValueError("固定避让姿态的电机起点无效")
    for motor_id, ticks in FIXED_AVOIDANCE_TICKS.items():
        angle = (ticks - 2048) * 360. / 4096.
        if not 0 <= ticks <= 4095 or not motor_limits[motor_id][0] <= angle <= motor_limits[motor_id][1]:
            raise CenteredPlanUnreachable("固定避让目标超出 {} 号电机当前软件范围".format(motor_id))
        sim_index = hand.real_to_sim_indices.index(motor_id)
        pose[sim_index] = (ticks + .25) * RAD_PER_TICK - 3.14159
    return pose


def centered_plan(commander, cube_pose, goal_xy, start_sim, hand=None, start_raw=None,
                  extra_radius=CENTER_TIP_OFFSET, return_all=False, thumb_precontact_gap=None):
    """Plan middle-positive and thumb-negative opposing cube faces.

    Return face plans with pre-contact, contact, four move points and release.
    For clockwise offsets over 5 degrees, try only Y. Otherwise try the
    closer side first. Every waypoint must be within 2 mm IK error.
    """
    if thumb_precontact_gap is None:
        thumb_precontact_gap = extra_radius + CENTER_THUMB_APPROACH_MARGIN
    cube = np.asarray(cube_pose, dtype=float).copy()
    goal = np.asarray(goal_xy, dtype=float)
    q0 = np.asarray(start_sim, dtype=float)
    if (cube.shape != (7,) or goal.shape != (2,) or q0.shape != (16,) or
            not np.isfinite(cube).all() or not np.isfinite(goal).all() or
            not np.isfinite(q0).all() or not math.isfinite(extra_radius) or extra_radius <= 0 or
            not math.isfinite(thumb_precontact_gap) or thumb_precontact_gap < 0):
        raise ValueError("方块姿态、目标或电机起点无效")
    norm = np.linalg.norm(cube[3:])
    if norm < 1e-6:
        raise ValueError("方块四元数无效")
    cube[3:] /= norm
    commander.set_fake_cube_transform_from_pos_quat(cube[:3], cube[3:])
    transform = commander._cube_transform.copy()
    start = transform[:3, 3].copy()
    destination = np.array([goal[0], goal[1], start[2]])
    yaw_start = math.atan2(transform[1, 0], transform[0, 0])
    yaw_target = min((-math.pi, -math.pi / 2, 0., math.pi / 2, math.pi),
                     key=lambda value: abs(math.atan2(math.sin(value - yaw_start),
                                                      math.cos(value - yaw_start))))
    yaw_delta = math.atan2(math.sin(yaw_target - yaw_start), math.cos(yaw_target - yaw_start))
    clockwise_over_five = yaw_delta > math.radians(5.) + 1e-9
    rng = np.random.RandomState(42)
    weight = np.diag([10, 10, 10, 0, 0, 0])
    fingertips = {}
    for name in ("thumb", "finger1"):
        indices = commander.leap_kin.part_joints_id[name]
        fingertips[name] = np.asarray(commander.leap_kin.getTcpGlobalPose(name, q0[indices])[0]).copy()
    plans = []
    faces = []
    for normal in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
        normal = np.asarray(normal, dtype=float)
        outward = transform[:3, :3] @ normal
        axis = int(np.argmax(np.abs(outward[:2])))
        side = ("+" if outward[axis] >= 0 else "-") + "XY"[axis]
        # Never swap the requested middle-positive / thumb-negative sides.
        if side == "-Y" or (side == "-X" and not clockwise_over_five):
            faces.append((normal, side))

    def distance_to_face(face):
        normal, _ = face
        thumb = start + transform[:3, :3] @ (
            normal * (.025 + thumb_precontact_gap) + [0., 0., CENTER_HEIGHT])
        middle = start + transform[:3, :3] @ (
            -normal * (.025 + extra_radius + .004) + [0., 0., CENTER_HEIGHT])
        return (np.linalg.norm(thumb - fingertips["thumb"]) +
                np.linalg.norm(middle - fingertips["finger1"]))

    faces.sort(key=distance_to_face)
    for normal, side in faces:
        retry_y = clockwise_over_five and side == "-Y"
        points = [(start, extra_radius + .004, 0.), (start, extra_radius, 0.)]
        points += [(start * (1 - a) + destination * a, extra_radius, a)
                   for a in (.25, .5, .75, 1.)]
        points += [(destination, extra_radius + .004, 1.)]
        current = q0.copy()
        all_q, max_error, travel, approach_distance = [], 0., 0., 0.
        feasible = True
        for point_index, (position, radius, progress) in enumerate(points):
            angle = yaw_delta * progress
            c, s = math.cos(angle), math.sin(angle)
            rotation_z = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            rotation = rotation_z @ transform[:3, :3]
            desired = current.copy()
            targets = {}
            for name, sign in (("thumb", 1), ("finger1", -1)):
                indices = commander.leap_kin.part_joints_id[name]
                if name == "thumb" and point_index == 0:
                    local = normal * (.025 + thumb_precontact_gap) + np.array([0., 0., CENTER_HEIGHT])
                    targets[name] = position + rotation @ local
                else:
                    local = sign * normal * (.025 + radius) + np.array([0., 0., CENTER_HEIGHT])
                    targets[name] = position + rotation @ local
                if point_index == 0:
                    approach_distance += float(np.linalg.norm(targets[name] - fingertips[name]))
                target_pose = get_4x4_transform_from_pos_quat(targets[name], [0, 0, 0, 1])
                with contextlib.redirect_stdout(io.StringIO()):
                    solution = commander.leap_kin.fingerIKSQP(name, target_pose, weight, current[indices])
                lower = commander.leap_kin.joints_id_to_lower_limit[indices]
                upper = commander.leap_kin.joints_id_to_upper_limit[indices]
                if retry_y:
                    def candidate_error(candidate):
                        if (not np.isfinite(candidate).all() or np.any(candidate < lower - 1e-6) or
                                np.any(candidate > upper + 1e-6)):
                            return float("inf")
                        checked_candidate = desired.copy()
                        checked_candidate[indices] = candidate
                        if hand is not None:
                            if start_raw is None:
                                raise ValueError("缺少原始电机起点")
                            commanded = middle_thumb_raw_target(checked_candidate, hand, start_raw)
                            ticks = np.trunc(commanded / RAD_PER_TICK)
                            checked_candidate = (ticks * RAD_PER_TICK - 3.14159)[hand.real_to_sim_indices]
                        actual = commander.leap_kin.getTcpGlobalPose(name, checked_candidate[indices])[0]
                        error = float(np.linalg.norm(actual - targets[name]))
                        return error if np.isfinite(error) else float("inf")

                    candidates = [(candidate_error(solution), solution)]
                    if candidates[0][0] > CENTER_IK_TOLERANCE:
                        seeds = [(lower + upper) / 2] + [rng.uniform(lower, upper) for _ in range(24)]
                        for seed in seeds:
                            with contextlib.redirect_stdout(io.StringIO()):
                                candidate = commander.leap_kin.fingerIKSQP(name, target_pose, weight, seed)
                            candidates.append((candidate_error(candidate), candidate))
                        good = [item for item in candidates if item[0] <= CENTER_IK_TOLERANCE]
                        if good:
                            solution = min(good, key=lambda item: np.linalg.norm(item[1] - current[indices]))[1]
                        else:
                            solution = min(candidates, key=lambda item: item[0])[1]
                if (not np.isfinite(solution).all() or np.any(solution < lower - 1e-6) or
                        np.any(solution > upper + 1e-6)):
                    feasible = False
                    break
                desired[indices] = solution
            if not feasible:
                break
            # Check the pose after the actual controller's conversion too.
            checked = desired
            if hand is not None:
                if start_raw is None:
                    raise ValueError("缺少原始电机起点")
                commanded = middle_thumb_raw_target(desired, hand, start_raw)
                ticks = np.trunc(commanded / RAD_PER_TICK)
                checked = (ticks * RAD_PER_TICK - 3.14159)[hand.real_to_sim_indices]
            for name in ("thumb", "finger1"):
                indices = commander.leap_kin.part_joints_id[name]
                actual = commander.leap_kin.getTcpGlobalPose(name, checked[indices])[0].copy()
                error = float(np.linalg.norm(actual - targets[name]))
                if not np.isfinite(error) or error > CENTER_IK_TOLERANCE:
                    feasible = False
                    break
                max_error = max(max_error, error)
            if not feasible:
                break
            travel += float(np.linalg.norm(desired - current))
            current = desired
            all_q.append(desired.copy())
        if feasible:
            plans.append({"normal": normal.astype(int).tolist(), "q": all_q,
                          "max_ik_error_mm": max_error * 1000, "travel": travel,
                          "thumb_side_world": side, "approach_distance_m": approach_distance,
                          "clockwise_over_five": clockwise_over_five,
                          "yaw_start_deg": math.degrees(yaw_start),
                          "yaw_target_deg": math.degrees(yaw_target),
                          "yaw_adjust_deg": math.degrees(yaw_delta)})
            if not return_all:
                plans[-1]["priority"] = 0
                return plans[-1]
    plans.sort(key=lambda plan: (plan["approach_distance_m"], plan["travel"]))
    for priority, plan in enumerate(plans):
        plan["priority"] = priority
    return plans if return_all else (plans[0] if plans else None)
