"""Plan pre-contact joint paths around the observed cube, without commanding motors."""
import copy
import math

import hppfcl as fcl
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

from finger_clearance import FINGER_MESH_LINKS, FingerClearance
from middle_thumb_trial import CenteredPlanUnreachable, RAD_PER_TICK, middle_thumb_raw_target


CUBE_MARGIN = 0.
FINGER_MARGIN = .0005
MAX_JOINT_STEP = .03
MAX_SEARCH_ITERATIONS = 120


class CubeAvoidanceUnavailable(CenteredPlanUnreachable):
    """No acceptable pre-contact path was found around the cube."""


def search_joint_path(start, goal, lower, upper, movable, segment_clear, interrupt=None):
    """Try a straight segment, then a bounded, deterministic bidirectional search.

    The returned list excludes the start and includes the goal.  Failure only
    means that this bounded search did not find a path.
    """
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    movable = np.asarray(movable, dtype=int)
    if segment_clear(start, goal):
        return [goal.copy()]
    if not len(movable) or not segment_clear(start, start) or not segment_clear(goal, goal):
        return None

    rng = np.random.RandomState(42)
    low = np.maximum(lower[movable], np.minimum(start[movable], goal[movable]) - .8)
    high = np.minimum(upper[movable], np.maximum(start[movable], goal[movable]) + .8)
    if np.any(low >= high):
        return None
    # Each tree stores joint poses and parent indices.  The boolean identifies
    # the tree rooted at the actual start even when the trees are swapped.
    trees = [([start.copy()], [-1], True), ([goal.copy()], [-1], False)]

    def extend(tree, target):
        nodes, parents, _ = tree
        distances = [np.linalg.norm((point - target)[movable]) for point in nodes]
        parent = int(np.argmin(distances))
        delta = target[movable] - nodes[parent][movable]
        length = np.linalg.norm(delta)
        if length < 1e-9:
            return parent, True
        point = nodes[parent].copy()
        point[movable] += delta * min(1., .55 / length)
        if not segment_clear(nodes[parent], point):
            return None, False
        nodes.append(point)
        parents.append(parent)
        return len(nodes) - 1, length <= .55

    def chain(tree, index):
        nodes, parents, _ = tree
        result = []
        while index >= 0:
            result.append(nodes[index])
            index = parents[index]
        return list(reversed(result))

    for iteration in range(MAX_SEARCH_ITERATIONS):
        if interrupt is not None:
            interrupt()
        first, second = trees
        sample = start.copy()
        sample[movable] = (second[0][0][movable] if iteration % 5 == 0 else
                           rng.uniform(low, high))
        index, _ = extend(first, sample)
        if index is not None:
            target = first[0][index]
            while True:
                other, reached = extend(second, target)
                if other is None:
                    break
                if reached:
                    a, b = chain(first, index), chain(second, other)
                    path = a + list(reversed(b))[1:] if first[2] else b + list(reversed(a))[1:]
                    return [point.copy() for point in path[1:]]
        trees.reverse()
    return None


def shorten_joint_path(start, path, segment_clear):
    """Skip intermediate waypoints only when the whole shortcut is clear."""
    points = [np.asarray(start, dtype=float)] + list(path)
    shortened = []
    index = 0
    while index < len(points) - 1:
        next_index = index + 1
        for candidate in range(len(points) - 1, index + 1, -1):
            if segment_clear(points[index], points[candidate]):
                next_index = candidate
                break
        shortened.append(points[next_index])
        index = next_index
    return shortened


class CubeAvoidancePlanner:
    """Check selected modeled fingers against the cube and each other."""

    @staticmethod
    def prepare_model(model):
        """Cache immutable mesh geometry; each planner owns its own state."""
        template = getattr(model, "_full_flow_cube_geometry", None)
        if template is None:
            template = FingerClearance(model)
            model._full_flow_cube_geometry = template
        return template

    def __init__(self, model, hand, limits, start_raw, cube, interrupt=None, *, cube_margin=None,
                 reuse_model=False, simplify_path=False, active_fingers=None):
        cube = np.asarray(cube, dtype=float)
        if (cube.shape != (7,) or not np.isfinite(cube).all() or
                np.linalg.norm(cube[3:]) < 1e-6):
            raise ValueError("方块位姿无效，无法检查避碰")
        self.strict_cube_margin = cube_margin is not None
        cube_margin = CUBE_MARGIN if cube_margin is None else cube_margin
        if not math.isfinite(cube_margin):
            raise ValueError("方块间隙阈值无效")
        self.hand, self.start_raw, self.interrupt = hand, np.asarray(start_raw, dtype=float), interrupt
        self.cube_margin = cube_margin
        self.simplify_path = simplify_path
        self.model = model
        if reuse_model:
            self.checker = copy.copy(self.prepare_model(model))
            self.checker.data = model.createData()
            self.checker.geometry_data = pin.GeometryData(self.checker.geometry)
        else:
            self.checker = FingerClearance(model)
        self.geometry, self.data = self.checker.geometry, self.checker.data
        self.geometry_data = self.checker.geometry_data
        names = {item.name: i for i, item in enumerate(self.geometry.geometryObjects)}
        selected = tuple(FINGER_MESH_LINKS) if active_fingers is None else tuple(active_fingers)
        if len(selected) < 2 or len(set(selected)) != len(selected) or any(name not in FINGER_MESH_LINKS for name in selected):
            raise ValueError("碰撞检查手指列表无效")
        groups = [[names[name] for name in FINGER_MESH_LINKS[finger]] for finger in selected]
        self.links = [index for group in groups for index in group]
        pairs = [(a, b) for i, group in enumerate(groups) for other in groups[i + 1:]
                 for a in group for b in other]
        self.pair_first, self.pair_second = np.asarray(pairs).T
        self.center = cube[:3].copy()
        self.rotation = Rotation.from_quat(cube[3:]).as_matrix()
        self.box = fcl.Box(.05, .05, .05)
        self.box_transform = fcl.Transform3f(self.rotation, self.center)
        self.box_half = np.abs(self.rotation) @ np.full(3, .025)
        self.distance_request, self.distance_result = fcl.DistanceRequest(), fcl.DistanceResult()
        lower_deg, upper_deg = np.asarray([limits[i] for i in range(16)], dtype=float).T
        self.lower_deg, self.upper_deg = lower_deg, upper_deg
        order = hand.real_to_sim_indices
        self.lower = np.maximum(np.asarray(hand.leap_dof_lower),
                                (np.deg2rad(lower_deg) + math.pi - 3.14159)[order])
        self.upper = np.minimum(np.asarray(hand.leap_dof_upper),
                                (np.deg2rad(upper_deg) + math.pi - 3.14159)[order])

    def quantize(self, q, held_motors=()):
        raw = middle_thumb_raw_target(q, self.hand, self.start_raw, held_motors)
        ticks = np.trunc(raw / RAD_PER_TICK)
        degrees = (ticks - 2048) * 360. / 4096.
        if (not np.isfinite(ticks).all() or np.any(ticks < 0) or np.any(ticks > 4095) or
                np.any(degrees < self.lower_deg) or np.any(degrees > self.upper_deg)):
            return None
        return (ticks * RAD_PER_TICK - 3.14159)[self.hand.real_to_sim_indices]

    def clear(self, q):
        pin.updateGeometryPlacements(self.model, self.data, self.geometry, self.geometry_data, q)
        centers = np.zeros((len(self.geometry.geometryObjects), 3))
        halves = np.zeros_like(centers)
        for index in self.links:
            pose = self.geometry_data.oMg[index]
            origin = pose.rotation @ self.checker.local_centers[index] + pose.translation
            half = np.abs(pose.rotation) @ self.checker.local_half_sizes[index]
            centers[index], halves[index] = origin, half
            separation = np.maximum(np.abs(origin - self.center) - half - self.box_half, 0.)
            # AABB distances cannot be negative, even for overlapping boxes.
            if np.linalg.norm(separation) > max(0., self.cube_margin):
                continue
            self.distance_result.clear()
            distance = fcl.distance(self.geometry.geometryObjects[index].geometry,
                                    fcl.Transform3f(pose.rotation, pose.translation),
                                    self.box, self.box_transform, self.distance_request,
                                    self.distance_result)
            if (not np.isfinite(distance) or distance < self.cube_margin or
                    (self.strict_cube_margin and distance == self.cube_margin)):
                return False
        first, second = self.pair_first, self.pair_second
        gap = np.maximum(np.abs(centers[first] - centers[second]) - halves[first] - halves[second], 0.)
        nearby = np.linalg.norm(gap, axis=1) < FINGER_MARGIN
        for first, second in zip(first[nearby], second[nearby]):
            first, second = int(first), int(second)
            a, b = self.geometry_data.oMg[first], self.geometry_data.oMg[second]
            self.distance_result.clear()
            distance = fcl.distance(self.geometry.geometryObjects[first].geometry,
                                    fcl.Transform3f(a.rotation, a.translation),
                                    self.geometry.geometryObjects[second].geometry,
                                    fcl.Transform3f(b.rotation, b.translation),
                                    self.distance_request, self.distance_result)
            if not np.isfinite(distance) or distance < FINGER_MARGIN:
                return False
        return True

    def segment_clear(self, start, goal, held_motors=(), iterations=None, extra_clear=None):
        start, goal = np.asarray(start), np.asarray(goal)
        steps = max(1, int(math.ceil(np.max(np.abs(goal - start)) / MAX_JOINT_STEP)), iterations or 0)
        fractions = np.linspace(0., 1., steps + 1)
        if iterations:
            fractions = np.union1d(fractions, np.linspace(0., 1., iterations + 1))
        for fraction in fractions:
            if self.interrupt is not None:
                self.interrupt()
            q = self.quantize((1. - fraction) * start + fraction * goal, held_motors)
            if q is None or not self.clear(q) or (extra_clear is not None and not extra_clear(q)):
                return False
        return True

    def plan(self, start, goal, held_sim=(), held_motors=(), extra_clear=None):
        start, goal = np.asarray(start, dtype=float).copy(), np.asarray(goal, dtype=float).copy()
        held_sim = np.asarray(held_sim, dtype=int)
        goal[held_sim] = start[held_sim]
        movable = np.setdiff1d(np.arange(16), held_sim)
        check = lambda a, b: self.segment_clear(a, b, held_motors, extra_clear=extra_clear)
        path = search_joint_path(start, goal, self.lower, self.upper, movable, check, self.interrupt)
        if self.simplify_path and path is not None and len(path) > 1:
            path = shorten_joint_path(start, path, check)
        return path
