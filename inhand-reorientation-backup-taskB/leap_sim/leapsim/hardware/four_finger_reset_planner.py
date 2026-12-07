"""Plan a world-X reset with the index and ring following world-space offsets."""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product, zip_longest

import numpy as np
from scipy.spatial.transform import Rotation

from cube_avoidance import CUBE_MARGIN, CubeAvoidancePlanner
from finger_clearance import FollowingFingerClearance
from leap_task_B.taskB_utils import get_z_up_rotation
from middle_thumb_trial import CENTER_IK_TOLERANCE, CenteredPlanUnreachable, RAD_PER_TICK, middle_thumb_raw_target
from worldx_reset_trial_planner import centered_plan, cube_edge_yaw_deg


FOLLOWERS = ("finger0", "finger2")
# Offline selection from the logged reset_hand poses; each tuple is (index, ring).
FIXED_OFFSET_PAIRS_MM = (
    ((30, -50, 22), (-27, 60, 8)),
    ((28, -50, 14), (10, 55, 20)),
)
FIXED_OFFSETS_MM = FIXED_OFFSET_PAIRS_MM[0]
FOLLOW_CLEARANCE = .0005
PROGRESS = np.array([0., 0., 0., .25, .5, .75, 1., 1., 1.])
FOLLOW_WAYPOINTS = [0, 0, 1, 2, 3, 4, 4]
SEGMENTS = ("接近", "闭合", "搬运 1/4", "搬运 2/4", "搬运 3/4", "搬运 4/4", "张开", "返回")
COLLISION_SUBSTEPS = 20
SCREEN_SUBSTEPS = 4
IK_BRANCHES = 17


@dataclass(frozen=True)
class FollowPlan:
    points: np.ndarray
    cube: np.ndarray
    goal_xy: np.ndarray
    side: str
    offsets_mm: tuple = ()
    source: str = ""
    max_error_m: float = 0.
    approach_path: tuple = ()


def offset_grid(finger, step):
    sign = -1 if finger == "finger0" else 1
    reference = FIXED_OFFSETS_MM[FOLLOWERS.index(finger)]
    options = ((x, sign * y, z) for x, y, z in product(range(-30, 31, step),
                                                       range(30, 61, step), range(0, 41, step)))
    return sorted(options, key=lambda offset: sum((a - b) ** 2 for a, b in zip(offset, reference)))


def cube_geometry(cube, goal_xy, progress):
    start = np.asarray(cube[:3])
    end = np.r_[goal_xy, start[2]]
    centers = start + progress[:, None] * (end - start)
    rotation = get_z_up_rotation(Rotation.from_quat(cube[3:]).as_matrix())
    angles = -np.deg2rad(cube_edge_yaw_deg(cube[3:])) * progress
    about_z = np.column_stack((np.zeros((len(angles), 2)), angles))
    return centers, Rotation.from_rotvec(about_z).as_matrix() @ rotation


@lru_cache(maxsize=48)
def segment_samples(cube, goal_xy, segment, substeps, iterations):
    fractions = np.linspace(0., 1., substeps + 1)
    if iterations:
        fractions = np.union1d(fractions, np.linspace(0., 1., iterations + 1))
    start, end = PROGRESS[segment:segment + 2]
    centers, rotations = cube_geometry(cube, goal_xy, start + fractions * (end - start))
    return fractions, centers, rotations


class FingertipIK:
    """Sample the first joint and solve the remaining LEAP finger chain for position."""

    def __init__(self, kin, name):
        self.indices = kin.part_joints_id[name]
        self.lower = kin.joints_id_to_lower_limit[self.indices]
        self.upper = kin.joints_id_to_upper_limit[self.indices]
        placements = [kin.model.jointPlacements[int(i) + 1] for i in self.indices]
        self.origin, self.first, self.second, self.third = [item.translation.copy() for item in placements]
        self.tip = kin.model.frames[kin.tcp_links_id[name]].placement.translation.copy()
        self.q0 = np.linspace(self.lower[0], self.upper[0], 241)
        self.sine, self.cosine = np.sin(self.q0), np.cos(self.q0)

    def solutions(self, target):
        # In the proximal joint frame, the second joint rotates the pair (u, lateral).
        # Undo its abduction, then solve the two coplanar distal links by the cosine law.
        x, y, z = target - self.origin
        a = x * self.cosine + z * self.sine - self.first[1]
        b = y - self.first[2]
        radial_sq = a * a + b * b
        lateral = -(self.second[1] - self.third[2] - self.tip[2])
        u = np.sqrt(np.maximum(radial_sq - lateral * lateral, 0.))
        wx = self.first[0] - self.second[2] + x * self.sine - z * self.cosine
        distal, tip = complex(*self.third[:2]), complex(*self.tip[:2])
        phase = np.angle(tip) - np.angle(distal)
        candidates = []
        for sign in (1., -1.):
            ux = sign * u
            q1 = np.arctan2(b * ux - a * lateral, a * ux + b * lateral)
            wy = self.second[0] - ux
            cos_q3 = ((wx * wx + wy * wy - abs(distal) ** 2 - abs(tip) ** 2) /
                      (2 * abs(distal) * abs(tip)))
            valid = ((radial_sq >= lateral * lateral) & (q1 >= self.lower[1]) & (q1 <= self.upper[1]) &
                     (np.abs(cos_q3) <= 1.))
            if not np.any(valid):
                continue
            q3_abs = np.arccos(cos_q3[valid])
            q0, q1, wrist = self.q0[valid], q1[valid], wx[valid] + 1j * wy[valid]
            for direction in (1., -1.):
                q3 = phase + direction * q3_abs
                q2 = np.angle((distal + tip * np.exp(-1j * q3)) / wrist)
                q = np.column_stack((q0, q1, q2, q3))
                candidates.append(q[np.all((q >= self.lower) & (q <= self.upper), axis=1)])
        q = np.vstack(candidates) if candidates else np.empty((0, 4))
        return q[np.argsort(q[:, 0], kind="stable")]

    def paths(self, targets, start):
        layers = [self.solutions(target) for target in targets]
        if not all(map(len, layers)):
            return
        count = len(layers[0])
        nearest = np.argmin(np.linalg.norm(layers[0] - start, axis=1))
        spread = np.rint(np.linspace(0, count - 1, IK_BRANCHES)).astype(int)
        for i in dict.fromkeys((nearest, *spread)):
            path = [layers[0][i]]
            for layer in layers[1:]:
                path.append(layer[np.argmin(np.linalg.norm(layer - path[-1], axis=1))])
            yield np.asarray(path)


class FourFingerResetPlanner:
    def __init__(self, commander, hand, clearance=None):
        self.commander = commander
        self.kin = commander.leap_kin
        self.hand = hand
        self.clearance = (clearance if clearance is not None else
                          FollowingFingerClearance(self.kin.model, margin=FOLLOW_CLEARANCE,
                                                   cube_margin=CUBE_MARGIN))
        self.ik = {name: FingertipIK(self.kin, name) for name in FOLLOWERS}

    def set_motor_limits(self, limits, start_raw):
        self.limits = limits
        self.lower_deg, self.upper_deg = np.array([limits[i] for i in range(16)]).T
        self.start_raw = start_raw
        self._cached_cube = None
        self._cached_avoidance = None

    def cube_avoidance(self, cube, interrupt=None):
        key = tuple(cube)
        if self._cached_cube != key:
            self._cached_avoidance = CubeAvoidancePlanner(self.kin.model, self.hand, self.limits,
                                                          self.start_raw, cube, interrupt)
            self._cached_cube = key
        self._cached_avoidance.interrupt = interrupt
        return self._cached_avoidance

    def following_clear(self, cube, finger=None, exact=True):
        centers, rotations = cube_geometry(cube, cube[:2], np.array([0.]))
        return lambda q: self.clearance.clear(q, centers[0], rotations[0], finger, exact=exact)

    def plan_approach(self, cube, start, goal, interrupt=None):
        return self.cube_avoidance(cube, interrupt).plan(
            start, goal, extra_clear=self.following_clear(cube))

    def command_ticks(self, q):
        raw = middle_thumb_raw_target(q, self.hand, self.start_raw, ())
        ticks = np.trunc(raw / RAD_PER_TICK).astype(int)
        degrees = (ticks - 2048) * 360. / 4096.
        if (np.any((ticks < 0) | (ticks > 4095)) or
                np.any((degrees < self.lower_deg) | (degrees > self.upper_deg))):
            return None
        return ticks

    def decode_ticks(self, ticks):
        return (ticks * RAD_PER_TICK - 3.14159)[self.hand.real_to_sim_indices]

    def check_segment(self, plan, segment, planning_z, start=None, iterations=None, *,
                      finger=None, exact=True, substeps=COLLISION_SUBSTEPS, track=True, interrupt=None):
        left = plan.points[segment] if start is None else start
        right = plan.points[segment + 1]
        if segment == 0:
            avoidance = self.cube_avoidance(plan.cube, interrupt)
            for point in plan.approach_path or (right,):
                if not avoidance.segment_clear(left, point, iterations=iterations,
                                               extra_clear=self.following_clear(plan.cube, finger, exact)):
                    return None
                left = point
            return 0.
        samples = segment_samples(tuple(plan.cube), tuple(plan.goal_xy), segment, substeps, iterations)
        followers = FOLLOWERS if finger is None else (finger,)
        offsets = [(name, np.asarray(plan.offsets_mm[FOLLOWERS.index(name)]) / 1000.)
                   for name in followers] if track and 1 <= segment <= 6 else ()
        max_error = 0.
        for fraction, center, rotation in zip(*samples):
            if interrupt is not None:
                interrupt()
            ticks = self.command_ticks((1. - fraction) * left + fraction * right)
            if ticks is None:
                return None
            joints = self.decode_ticks(ticks)
            if not self.clearance.clear(joints, center, rotation, finger, exact=exact):
                return None
            if offsets:
                planned_center = np.r_[center[:2], planning_z]
                for name, offset in offsets:
                    target = planned_center + offset
                    actual = self.kin.getTcpGlobalPose(name, joints[self.ik[name].indices])[0]
                    error = float(np.linalg.norm(actual - target))
                    if not np.isfinite(error) or error > CENTER_IK_TOLERANCE:
                        return None
                    max_error = max(max_error, error)
        return max_error

    def check(self, plan, planning_z, *, finger=None, exact=True, substeps=COLLISION_SUBSTEPS,
              skip_approach=False, interrupt=None):
        maximum = 0.
        for segment in range(int(skip_approach), len(SEGMENTS)):
            error = self.check_segment(plan, segment, planning_z, finger=finger, exact=exact,
                                       substeps=substeps, interrupt=interrupt)
            if error is None:
                return None
            maximum = max(maximum, error)
        return maximum

    def check_preparation(self, cube, start, goal, planning_z, iterations=None, interrupt=None):
        return self.cube_avoidance(cube, interrupt).segment_clear(
            start, goal, iterations=iterations, extra_clear=self.following_clear(cube))

    def _paths(self, face, name, offset, planning_z, interrupt):
        ik = self.ik[name]
        centers = np.linspace(np.r_[face.cube[:2], planning_z], np.r_[face.goal_xy, planning_z], 5)
        targets = centers + np.asarray(offset) / 1000.
        i = FOLLOWERS.index(name)
        offsets = list(FIXED_OFFSETS_MM)
        offsets[i] = offset
        for profile in ik.paths(targets, face.points[0, ik.indices]):
            if interrupt is not None:
                interrupt()
            points = face.points.copy()
            points[1:-1, ik.indices] = profile[FOLLOW_WAYPOINTS]
            candidate = replace(face, points=points, offsets_mm=tuple(offsets))
            if self.check(candidate, planning_z, finger=name, exact=False, substeps=SCREEN_SUBSTEPS,
                          skip_approach=True,
                          interrupt=interrupt) is None:
                continue
            if self.check(candidate, planning_z, finger=name, exact=False, skip_approach=True,
                          interrupt=interrupt) is not None:
                yield offset, profile

    def _combine(self, face, pair, planning_z, source, interrupt):
        points = face.points.copy()
        offsets = tuple(offset for offset, _ in pair)
        for name, (_, profile) in zip(FOLLOWERS, pair):
            points[1:-1, self.ik[name].indices] = profile[FOLLOW_WAYPOINTS]
        plan = replace(face, points=points, offsets_mm=offsets, source=source)
        error = self.check(plan, planning_z, skip_approach=True, interrupt=interrupt)
        if error is None:
            return None
        approach = self.plan_approach(plan.cube, points[0], points[1], interrupt)
        if approach is None:
            return None
        plan = replace(plan, approach_path=tuple(approach))
        error = self.check(plan, planning_z, interrupt=interrupt)
        return None if error is None else replace(plan, max_error_m=error)

    def _profiles(self, face, name, offsets, planning_z, interrupt):
        for offset in offsets:
            if interrupt is not None:
                interrupt()
            yield from self._paths(face, name, offset, planning_z, interrupt)

    def _try_offsets(self, face, orders, planning_z, source, interrupt):
        streams = [self._profiles(face, name, offsets, planning_z, interrupt)
                   for name, offsets in zip(FOLLOWERS, orders)]
        valid = [[], []]
        for pair in zip_longest(*streams):
            for i, candidate in enumerate(pair):
                if candidate is None:
                    continue
                for other in valid[1 - i]:
                    ordered = (candidate, other) if i == 0 else (other, candidate)
                    plan = self._combine(face, ordered, planning_z, source, interrupt)
                    if plan is not None:
                        return plan
                valid[i].append(candidate)
            if not all(valid):
                break
        return None

    def plan(self, cube, goal_xy, start_sim, return_sim, planning_z, thumb_gap, *, interrupt=None, progress=None):
        cube, goal_xy = np.asarray(cube, dtype=float), np.asarray(goal_xy, dtype=float)
        if (cube.shape != (7,) or goal_xy.shape != (2,) or not np.isfinite(cube).all()
                or not np.isfinite(goal_xy).all() or np.linalg.norm(cube[3:]) < 1e-6):
            raise CenteredPlanUnreachable("方块位姿或目标无效")
        raw = self.start_raw
        planned_cube = cube.copy()
        planned_cube[2] = planning_z
        if progress is not None:
            progress("先试固定偏置")
        active_plans = centered_plan(self.commander, planned_cube, goal_xy, start_sim,
                                     self.hand, raw, return_all=True, thumb_precontact_gap=thumb_gap,
                                     world_x_precontact_offset=.027, middle_contact_margin=.007)
        if not active_plans:
            raise CenteredPlanUnreachable("中指和拇指未找到合格夹持路径")
        start_ticks = self.command_ticks(start_sim)
        if start_ticks is None or not self.cube_avoidance(cube, interrupt).clear(self.decode_ticks(start_ticks)):
            raise CenteredPlanUnreachable("四指准备姿态与方块或其他手指间隙不足")
        faces = [FollowPlan(np.vstack((start_sim, p["q"], return_sim)), cube, goal_xy, p["thumb_side_world"])
                 for p in active_plans]
        centers, rotations = cube_geometry(cube, goal_xy, np.array([0., 1.]))
        for stage, joints, center, rotation in zip(("起点", "目标"), (start_sim, return_sim),
                                                   centers, rotations):
            ticks = self.command_ticks(joints)
            if ticks is None:
                raise CenteredPlanUnreachable(f"{stage}的 reset_hand 姿态超出驱动软件关节范围")
            if not self.clearance.clear(self.decode_ticks(ticks), center, rotation, exact=True):
                raise CenteredPlanUnreachable(f"{stage}的 reset_hand 手指间距不足或与方块重叠，偏置无法改变该姿态")
        for fixed_pair in FIXED_OFFSET_PAIRS_MM:
            fixed = tuple((offset,) for offset in fixed_pair)
            for face in faces:
                plan = self._try_offsets(face, fixed, planning_z, "fixed", interrupt)
                if plan is not None:
                    return plan
        if progress is not None:
            progress("固定偏置未通过，开始搜索范围内的偏置")
        for step in (10, 5, 1):
            if progress is not None:
                progress(f"搜索 {step} mm 偏置网格")
            orders = [tuple(dict.fromkeys((offset, *offset_grid(name, step))))
                      for name, offset in zip(FOLLOWERS, FIXED_OFFSETS_MM)]
            for face in faces:
                plan = self._try_offsets(face, orders, planning_z, "search", interrupt)
                if plan is not None:
                    return plan
        raise CenteredPlanUnreachable("固定偏置和范围内的 1 mm 网格搜索均未找到合格的四指轨迹")
