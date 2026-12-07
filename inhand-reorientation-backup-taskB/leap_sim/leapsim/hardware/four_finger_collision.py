"""The three requested inter-finger checks for full-flow four-finger resets."""
import math

import numpy as np

from cube_avoidance import MAX_JOINT_STEP
from finger_clearance import ClearanceUnavailable, FINGER_MESH_LINKS, FollowingFingerClearance
from middle_thumb_trial import ACTIVE_SIM


FINGER_PAIRS = (("finger0", "finger1"), ("finger2", "finger1"), ("finger0", "thumb"))
FINGER_MARGIN = .0005
MIN_SUBSTEPS = 20


class FourFingerCollision:
    def __init__(self, model):
        self.checker = FollowingFingerClearance(model, margin=FINGER_MARGIN)
        names = {obj.name: i for i, obj in enumerate(self.checker.geometry.geometryObjects)}
        pairs = [(names[a], names[b]) for first, second in FINGER_PAIRS
                 for a in FINGER_MESH_LINKS[first] for b in FINGER_MESH_LINKS[second]]
        self.checker.follow_pairs[None] = np.asarray(pairs, dtype=int).T
        self.center = np.zeros(3)
        self.rotation = np.eye(3)

    def clear(self, joints):
        try:
            return self.checker.clear(joints, self.center, self.rotation, exact=True)
        except ClearanceUnavailable:
            return False

    def segment_clear(self, avoidance, start, goal, held_motors=(), iterations=None, interrupt=None):
        start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        if (start.shape != (16,) or goal.shape != (16,) or
                not np.isfinite(start).all() or not np.isfinite(goal).all()):
            return False
        steps = max(MIN_SUBSTEPS, math.ceil(float(np.max(np.abs(goal - start))) / MAX_JOINT_STEP),
                    iterations or 0)
        fractions = np.linspace(0., 1., steps + 1)
        if iterations:
            fractions = np.union1d(fractions, np.linspace(0., 1., iterations + 1))
        for fraction in fractions:
            if interrupt is not None:
                interrupt()
            joints = avoidance.quantize((1. - fraction) * start + fraction * goal, held_motors)
            if joints is None or not self.clear(joints):
                return False
        return True

    def trajectory_clear(self, avoidance, start, plan, interrupt=None):
        approach, points = plan["approach_path"], plan["q"]
        if not approach or len(points) != 7:
            return False
        returned = np.asarray(points[-1], dtype=float).copy()
        returned[ACTIVE_SIM] = np.asarray(start)[ACTIVE_SIM]
        nodes = [np.asarray(start), *approach, *points[1:], returned]
        return all(self.segment_clear(avoidance, left, right, interrupt=interrupt)
                   for left, right in zip(nodes, nodes[1:]))


def prepare_four_finger_collision(model):
    """Build once per process; the parent and the planning worker own separate models."""
    checker = getattr(model, "_full_flow_four_finger_collision", None)
    if checker is None:
        checker = FourFingerCollision(model)
        model._full_flow_four_finger_collision = checker
    return checker
