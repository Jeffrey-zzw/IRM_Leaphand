#!/usr/bin/env python3
"""Isolated test copy of the centered planner with a conditional world-X approach."""
import contextlib
import io
import math

import numpy as np

from leap_task_B.taskB_utils import get_3x3_rotation_from_quat, get_4x4_transform_from_pos_quat
from middle_thumb_trial import (CENTER_HEIGHT, CENTER_TIP_OFFSET, CENTER_THUMB_APPROACH_MARGIN,
                                CENTER_IK_TOLERANCE, RAD_PER_TICK, middle_thumb_raw_target)


def cube_edge_yaw_deg(quaternion):
    """Measure the signed yaw of the two horizontal edges modulo 90 degrees."""
    rotation = get_3x3_rotation_from_quat(quaternion)
    vertical = np.argmax(np.abs(rotation[2]))
    edges = np.delete(rotation, vertical, axis=1)
    headings = np.arctan2(edges[1], edges[0])
    return math.degrees(np.angle(np.exp(4j * headings).sum())) / 4.


def horizontal_rotation(rotation):
    """Keep the upright face heading while ignoring camera roll and pitch."""
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def centered_plan(commander, cube_pose, goal_xy, start_sim, hand=None, start_raw=None,
                  extra_radius=CENTER_TIP_OFFSET, return_all=False, thumb_precontact_gap=None,
                  world_x_precontact_offset=.027, middle_contact_margin=0., *, thumb_contact_margin=0.,
                  middle_contact_offset=(0., 0., 0.), thumb_contact_offset=(0., 0., 0.),
                  ik_tolerance=CENTER_IK_TOLERANCE, yaw_adjust_rad=None, stop_on_plan=None,
                  horizontal=False):
    """Plan middle-positive and thumb-negative opposing cube faces.

    Return face plans with pre-contact, contact, four move points and release.
    X/Y face order follows approach distance for every yaw. For clockwise
    offsets over 5 degrees only, X-side thumb precontact uses a world-X offset.
    Contact margins shift closure and transfer targets inward; XYZ offsets
    are added in the world frame. Both are measured in metres.
    """
    if thumb_precontact_gap is None:
        thumb_precontact_gap = extra_radius + CENTER_THUMB_APPROACH_MARGIN
    cube = np.asarray(cube_pose, dtype=float).copy()
    goal = np.asarray(goal_xy, dtype=float)
    q0 = np.asarray(start_sim, dtype=float)
    if (cube.shape != (7,) or goal.shape != (2,) or q0.shape != (16,) or
            not np.isfinite(cube).all() or not np.isfinite(goal).all() or
            not np.isfinite(q0).all() or not math.isfinite(extra_radius) or extra_radius <= 0 or
            not math.isfinite(thumb_precontact_gap) or thumb_precontact_gap < 0 or
            not math.isfinite(world_x_precontact_offset) or world_x_precontact_offset < 0 or
            not math.isfinite(ik_tolerance) or not 0. < ik_tolerance <= .004 or
            (yaw_adjust_rad is not None and
             (not math.isfinite(yaw_adjust_rad) or abs(yaw_adjust_rad) > math.pi + 1e-9))):
        raise ValueError("方块姿态、目标或电机起点无效")
    if not 0. <= middle_contact_margin < extra_radius:
        raise ValueError("中指接触余量须非负且小于指尖模型半径")
    if not 0. <= thumb_contact_margin < extra_radius:
        raise ValueError("拇指接触余量须非负且小于指尖模型半径")
    offsets = np.asarray((thumb_contact_offset, middle_contact_offset), dtype=float)
    if offsets.shape != (2, 3) or not np.isfinite(offsets).all():
        raise ValueError("指尖接触偏置须为有限的 world XYZ 向量")
    norm = np.linalg.norm(cube[3:])
    if norm < 1e-6:
        raise ValueError("方块四元数无效")
    cube[3:] /= norm
    commander.set_fake_cube_transform_from_pos_quat(cube[:3], cube[3:])
    transform = commander._cube_transform.copy()
    if horizontal:
        transform[:3, :3] = horizontal_rotation(transform[:3, :3])
    start = transform[:3, 3].copy()
    destination = np.array([goal[0], goal[1], start[2]])
    yaw_start = math.atan2(transform[1, 0], transform[0, 0])
    if yaw_adjust_rad is not None:
        yaw_delta = yaw_adjust_rad
    elif horizontal:
        yaw_delta = -((yaw_start + math.pi / 4.) % (math.pi / 2.) - math.pi / 4.)
    else:
        yaw_delta = -math.radians(cube_edge_yaw_deg(cube[3:]))
    yaw_target = yaw_start + yaw_delta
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
        if side in ("-Y", "-X"):
            faces.append((normal, side))

    def thumb_precontact(position, rotation, normal, side):
        face_center = position + rotation @ (normal * .025 + [0., 0., CENTER_HEIGHT])
        if clockwise_over_five and side == "-X":
            return face_center + np.array([-world_x_precontact_offset, 0., 0.])
        return face_center + rotation @ (normal * thumb_precontact_gap)

    def distance_to_face(face):
        normal, side = face
        thumb = thumb_precontact(start, transform[:3, :3], normal, side)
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
        all_q, all_targets, max_error, travel, approach_distance = [], [], 0., 0., 0.
        feasible = True
        for point_index, (position, radius, progress) in enumerate(points):
            grasping = 0 < point_index < len(points) - 1
            angle = yaw_delta * progress
            c, s = math.cos(angle), math.sin(angle)
            rotation_z = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            rotation = rotation_z @ transform[:3, :3]
            desired = current.copy()
            targets = {}
            for name, sign, margin, offset in (("thumb", 1, thumb_contact_margin, offsets[0]),
                                               ("finger1", -1, middle_contact_margin, offsets[1])):
                indices = commander.leap_kin.part_joints_id[name]
                if name == "thumb" and point_index == 0:
                    targets[name] = thumb_precontact(position, rotation, normal, side)
                else:
                    contact_radius = radius - margin if grasping else radius
                    local = sign * normal * (.025 + contact_radius) + np.array([0., 0., CENTER_HEIGHT])
                    targets[name] = position + rotation @ local
                    if grasping:
                        targets[name] += offset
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
                if not np.isfinite(error) or error > ik_tolerance:
                    feasible = False
                    break
                max_error = max(max_error, error)
            if not feasible:
                break
            travel += float(np.linalg.norm(desired - current))
            current = desired
            all_q.append(desired.copy())
            all_targets.append({name: target.copy() for name, target in targets.items()})
        if feasible:
            plans.append({"normal": normal.astype(int).tolist(), "q": all_q,
                          "waypoint_targets": all_targets,
                          "max_ik_error_mm": max_error * 1000, "travel": travel,
                          "thumb_side_world": side, "approach_distance_m": approach_distance,
                          "clockwise_over_five": clockwise_over_five,
                          "yaw_start_deg": math.degrees(yaw_start),
                          "yaw_target_deg": math.degrees(yaw_target),
                          "yaw_adjust_deg": math.degrees(yaw_delta),
                          "explicit_yaw_target": yaw_adjust_rad is not None,
                          "horizontal": horizontal})
            if not return_all:
                plans[-1]["priority"] = 0
                return plans[-1]
            if stop_on_plan is not None and stop_on_plan(plans[-1]):
                plans[-1]["priority"] = len(plans) - 1
                return plans[-1:]
    plans.sort(key=lambda plan: (plan["approach_distance_m"], plan["travel"]))
    for priority, plan in enumerate(plans):
        plan["priority"] = priority
    return plans if return_all else (plans[0] if plans else None)
