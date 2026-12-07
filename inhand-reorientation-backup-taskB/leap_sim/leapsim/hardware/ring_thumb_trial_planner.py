"""Plan a ring/thumb trial from measured joints and cube pose."""
import contextlib
import io
import math

import numpy as np

from cube_avoidance import CubeAvoidancePlanner, CubeAvoidanceUnavailable
from finger_clearance import FingerClearance, MIN_CLEARANCE
from leap_task_B.taskB_utils import (get_4x4_transform_from_pos_quat, get_euler_from_quat,
                                    get_z_up_quat)
from middle_thumb_trial import CENTER_HEIGHT, CENTER_IK_TOLERANCE, RAD_PER_TICK, middle_thumb_raw_target


PLAN_HEIGHT_M = .089
CONTACT_OFFSET_M = .010
THUMB_PRECONTACT_GAP_M = .0175
THUMB_RETURN_Y_OFFSET_M = -.050
HELD_SIM = np.array([0, 1, 2, 3, 8, 9, 10, 11])
HELD_MOTORS = np.arange(8)
FINGERS = (("thumb", 1), ("finger2", -1))
RING_FULL_FLOW_MIN_ID8_TICK = math.floor(2048. - 30. * 4096. / 360.) + 1


def full_flow_ring_limits(limits):
    """Keep motor 8 strictly above -30 degrees for a full-flow ring reset."""
    limited = dict(limits)
    lower, upper = limited[8]
    minimum = (RING_FULL_FLOW_MIN_ID8_TICK - 2048) * 360. / 4096.
    limited[8] = (max(lower, minimum), upper)
    return limited


def cube_yaw_offset_deg(quaternion):
    """Measure yaw against the nearest axis-aligned orientation of a square face."""
    rotation = np.asarray(quaternion, dtype=float)
    if rotation.shape != (4,) or not np.isfinite(rotation).all() or np.linalg.norm(rotation) < 1e-6:
        raise ValueError("方块四元数无效")
    yaw = math.degrees(get_euler_from_quat(get_z_up_quat(rotation))[2])
    return (yaw + 45.) % 90. - 45.


def return_path_clear(clearance, start, goal, cube_center, yaw, samples, interrupt=None):
    """Check the final joint-space return against other fingers and the cube."""
    for fraction in np.linspace(0., 1., samples):
        if interrupt is not None:
            interrupt()
        q = (1. - fraction) * start + fraction * goal
        if (min(clearance.distances(q).values()) < MIN_CLEARANCE or
                not clearance.cube_clear(q, cube_center, yaw, approach=True)):
            return False
    return True


def ring_thumb_plan(kin, cube_pose, start_sim, hand, start_raw, limits, goal_xy, interrupt=None,
                    reset_sim=None, *, ik_tolerance=CENTER_IK_TOLERANCE, return_all=False, cube_margin=None,
                    full_flow=False, yaw_adjust_rad=None):
    """Plan an opposing-face path to the same target as the middle/thumb trial."""
    if full_flow:
        limits = full_flow_ring_limits(limits)
    cube = np.asarray(cube_pose, dtype=float)
    q0 = np.asarray(start_sim, dtype=float)
    goal_xy = np.asarray(goal_xy, dtype=float)
    if (cube.shape != (7,) or q0.shape != (16,) or goal_xy.shape != (2,) or
            not np.isfinite(cube).all() or not np.isfinite(q0).all() or not np.isfinite(goal_xy).all() or
            not math.isfinite(ik_tolerance) or not 0. < ik_tolerance <= .004 or
            (yaw_adjust_rad is not None and
             (not math.isfinite(yaw_adjust_rad) or abs(yaw_adjust_rad) > math.pi + 1e-9))):
        raise ValueError("方块位姿或电机起点无效")
    yaw_deg = cube_yaw_offset_deg(cube[3:])
    start = np.array([cube[0], cube[1], PLAN_HEIGHT_M])
    stationary_plan = None
    yaw = math.radians(yaw_deg)
    yaw_delta = -yaw if yaw_adjust_rad is None else yaw_adjust_rad
    yaw_target = yaw + yaw_delta
    if math.isclose(yaw_delta, 0., abs_tol=1e-7) and np.linalg.norm(start[:2] - goal_xy) <= 1e-6:
        stationary_plan = {"q": (), "goal_xy": tuple(goal_xy), "yaw_start_deg": yaw_deg,
                           "yaw_target_deg": math.degrees(yaw_target), "max_ik_error_mm": 0.}
        return [stationary_plan] if return_all else stationary_plan
    rng = np.random.RandomState(42)
    weight = np.diag([10, 10, 10, 0, 0, 0])
    lower_deg, upper_deg = np.asarray([limits[motor] for motor in range(16)]).T

    def quantize(q):
        raw = middle_thumb_raw_target(q, hand, start_raw, HELD_MOTORS)
        ticks = np.trunc(raw / RAD_PER_TICK)
        degrees = (ticks - 2048) * 360. / 4096.
        if (np.any(ticks < 0) or np.any(ticks > 4095) or
                np.any(degrees < lower_deg) or np.any(degrees > upper_deg)):
            return None
        return (ticks * RAD_PER_TICK - 3.14159)[hand.real_to_sim_indices]

    def solve_finger(name, target, q, generator=rng, tolerance=ik_tolerance):
        indices = kin.part_joints_id[name]
        original_lower = kin.joints_id_to_lower_limit
        if full_flow and name == "finger2":
            id8_index = list(hand.real_to_sim_indices).index(8)
            min_tick = math.ceil(2048. + lower_deg[8] * 4096. / 360. - 1e-9)
            # Stay inside the accepted tick after converting and truncating.
            minimum = (min_tick + 1e-4) * RAD_PER_TICK - 3.14159
            restricted_lower = np.asarray(original_lower, dtype=float).copy()
            restricted_lower[id8_index] = max(restricted_lower[id8_index], minimum)
            kin.joints_id_to_lower_limit = restricted_lower
        try:
            lower = kin.joints_id_to_lower_limit[indices]
            upper = kin.joints_id_to_upper_limit[indices]
            if np.any(lower > upper):
                return None
            transform = get_4x4_transform_from_pos_quat(target, [0., 0., 0., 1.])
            initial = np.clip(q[indices], lower, upper) if full_flow else q[indices]
            seeds = [initial, (lower + upper) / 2]
            seeds += [generator.uniform(lower, upper) for _ in range(2)]
            best, best_error = None, float("inf")
            for seed in seeds:
                if interrupt is not None:
                    interrupt()
                with contextlib.redirect_stdout(io.StringIO()):
                    solved = kin.fingerIKSQP(name, transform, weight, seed)
                if (not np.isfinite(solved).all() or np.any(solved < lower - 1e-6) or
                        np.any(solved > upper + 1e-6)):
                    continue
                candidate = q.copy()
                candidate[indices] = solved
                checked = quantize(candidate)
                if checked is None:
                    continue
                actual = kin.getTcpGlobalPose(name, checked[indices])[0]
                error = float(np.linalg.norm(actual - target))
                if error <= CENTER_IK_TOLERANCE and error <= tolerance:
                    return candidate
                if math.isfinite(error) and error <= tolerance and error < best_error:
                    best, best_error = candidate, error
            return best
        finally:
            if full_flow and name == "finger2":
                kin.joints_id_to_lower_limit = original_lower

    def face_targets(position, angle, normal, gaps):
        c, s = math.cos(angle), math.sin(angle)
        nx, ny = normal
        outward = np.array([c * nx - s * ny, s * nx + c * ny, 0.])
        center = position + [0., 0., CENTER_HEIGHT]
        return {name: center + sign * (.025 + gap) * outward
                for (name, sign), gap in zip(FINGERS, gaps)}

    def solve_waypoint(q, targets):
        for name, target in targets.items():
            q = solve_finger(name, target, q)
            if q is None:
                return None
        checked = quantize(q)
        if checked is None:
            return None
        max_error = 0.
        for name, target in targets.items():
            actual = kin.getTcpGlobalPose(name, checked[kin.part_joints_id[name]])[0]
            error = float(np.linalg.norm(actual - target))
            if not math.isfinite(error) or error > ik_tolerance:
                return None
            max_error = max(max_error, error)
        return q, checked, max_error

    # The offset is relative to the quantized reset_hand pose, not a possibly
    # imperfect measured preparation pose used as this round's starting point.
    reference = q0 if reset_sim is None else np.asarray(reset_sim, dtype=float)
    if reference.shape != (16,) or not np.isfinite(reference).all():
        raise ValueError("reset_hand 参考姿态无效")
    thumb_indices = kin.part_joints_id["thumb"]
    return_tip = kin.getTcpGlobalPose("thumb", reference[thumb_indices])[0].copy()
    return_tip[1] += THUMB_RETURN_Y_OFFSET_M
    # Keep the existing separate 2 mm requirement on the final return offset.
    return_q = solve_finger("thumb", return_tip, q0, generator=np.random.RandomState(43),
                            tolerance=CENTER_IK_TOLERANCE)
    if return_q is None:
        return [] if return_all else stationary_plan
    return_raw = middle_thumb_raw_target(return_q, hand, start_raw, HELD_MOTORS)
    return_ticks = np.trunc(return_raw / RAD_PER_TICK)
    # Encode the inside of each tick so the final command cannot truncate to
    # a neighboring tick; in particular, the ring returns to its start tick.
    return_q = ((return_ticks + .25) * RAD_PER_TICK - 3.14159)[hand.real_to_sim_indices]
    return_checked = quantize(return_q)
    if return_checked is None:
        return [] if return_all else stationary_plan

    cube_option = {} if cube_margin is None else {"cube_margin": cube_margin}
    clearance = None if full_flow else FingerClearance(kin.model, ring_trial=True, **cube_option)
    avoidance_option = dict(cube_option)
    if full_flow:
        avoidance_option["reuse_model"] = True
        avoidance_option["simplify_path"] = True
        avoidance_option["active_fingers"] = ("finger2", "thumb")
    avoidance = CubeAvoidancePlanner(kin.model, hand, limits, start_raw, cube, interrupt, **avoidance_option)
    if clearance is not None and not clearance.cube_clear(q0, start, yaw):
        raise CubeAvoidanceUnavailable("无名指复位的准备姿态与方块间隙不足")
    open_gap = CONTACT_OFFSET_M + .004
    approach_gaps = (THUMB_PRECONTACT_GAP_M, open_gap)
    contact_gaps = (CONTACT_OFFSET_M, CONTACT_OFFSET_M)
    tips = {name: kin.getTcpGlobalPose(name, q0[kin.part_joints_id[name]])[0].copy()
            for name, _ in FINGERS}
    normals = (((0, -1), "-Y"), ((-1, 0), "-X"), ((0, 1), "+Y"), ((1, 0), "+X"))
    approaches = [(normal, side, face_targets(start, yaw, normal, approach_gaps))
                  for normal, side in normals]
    approaches.sort(key=lambda candidate: sum(np.linalg.norm(target - tips[name])
                                               for name, target in candidate[2].items()))
    had_precontact = had_clear_approach = False

    def candidate_faces():
        nonlocal had_precontact, had_clear_approach
        for normal, side, targets in approaches:
            precontact = solve_waypoint(q0, targets)
            if precontact is None:
                continue
            had_precontact = True
            extra_clear = (None if clearance is None else
                           lambda q: min(clearance.distances(q).values()) >= MIN_CLEARANCE)
            approach = avoidance.plan(q0, precontact[0], HELD_SIM, HELD_MOTORS, extra_clear)
            if approach is None:
                continue
            had_clear_approach = True
            contact = solve_waypoint(precontact[0], face_targets(start, yaw, normal, contact_gaps))
            if contact is not None:
                yield normal, side, [precontact, contact], approach

    faces = candidate_faces()
    if not full_flow:
        faces = list(faces)
        if not faces:
            if had_precontact and not had_clear_approach:
                raise CubeAvoidanceUnavailable("无名指和拇指到预接触点未找到避开方块的路径")
            return [] if return_all else stationary_plan

    stages = [(fraction, contact_gaps) for fraction in (.25, .5, .75, 1.)]
    stages.append((1., (open_gap, open_gap)))
    end = np.array([*goal_xy, PLAN_HEIGHT_M])
    if clearance is not None:
        for fraction in np.linspace(0., 1., 9)[1:]:
            if interrupt is not None:
                interrupt()
            if not clearance.cube_clear(q0, (1. - fraction) * start + fraction * end,
                                        yaw + fraction * yaw_delta):
                return [] if return_all else stationary_plan
    plans = []
    for normal, side, leading, approach in faces:
        waypoints = list(leading)
        for fraction, gaps in stages:
            targets = face_targets((1. - fraction) * start + fraction * end,
                                   yaw + fraction * yaw_delta, normal, gaps)
            point = solve_waypoint(waypoints[-1][0], targets)
            if point is None:
                break
            waypoints.append(point)
        else:
            points, checked, errors = zip(*waypoints)
            if clearance is None:
                path_clear = True
            else:
                approach_checked = [avoidance.quantize(q, HELD_MOTORS) for q in approach]
                distances = clearance.trajectory_clearance(q0, approach_checked + list(checked[1:]),
                                                           interrupt=interrupt, stop_below=MIN_CLEARANCE)
                path_clear = (min(distances.values()) >= MIN_CLEARANCE and
                              return_path_clear(clearance, checked[-1], return_checked, end, yaw_target, 9,
                                                interrupt=interrupt))
            if path_clear:
                plan = {"q": points, "goal_xy": goal_xy,
                        "max_ik_error_mm": max(errors) * 1000.,
                        "yaw_start_deg": yaw_deg, "yaw_target_deg": math.degrees(yaw_target),
                        "yaw_adjust_deg": math.degrees(yaw_delta),
                        "explicit_yaw_target": yaw_adjust_rad is not None, "thumb_side_world": side,
                        "normal": normal, "approach_path": approach,
                        "return_q": return_q, "return_tip": return_tip}
                if not return_all:
                    return plan
                plans.append(plan)
                if full_flow and plan["max_ik_error_mm"] <= CENTER_IK_TOLERANCE * 1000.:
                    return plans[-1:]
    if full_flow and not plans and had_precontact and not had_clear_approach:
        raise CubeAvoidanceUnavailable("无名指和拇指到预接触点未找到避开方块的路径")
    return plans if return_all else stationary_plan
