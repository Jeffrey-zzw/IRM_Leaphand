"""Model-check the thumb against the cube during a middle-finger reset return."""
import math

import hppfcl as fcl
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

from cube_avoidance import CubeAvoidancePlanner, FINGER_MARGIN
from finger_clearance import FINGER_MESH_LINKS
from middle_thumb_trial import ACTIVE_SIM, HELD_MOTORS, HELD_SIM, middle_thumb_raw_target


THUMB_RETURN_MARGIN_M = -.006


def predicted_return_cube(cube, goal_xy, height, plan):
    """Use the same horizontal target pose as the middle/thumb planner."""
    pose = np.asarray(cube, dtype=float).copy()
    goal = np.asarray(goal_xy, dtype=float)
    yaw = math.radians(float(plan["yaw_target_deg"]))
    if (pose.shape != (7,) or goal.shape != (2,) or not np.isfinite(pose).all() or
            not np.isfinite(goal).all() or not math.isfinite(height) or not math.isfinite(yaw)):
        raise ValueError("拇指返回的预测方块位姿无效")
    pose[:3] = (goal[0], goal[1], height)
    pose[3:] = (0., 0., math.sin(yaw / 2.), math.cos(yaw / 2.))
    return pose


def return_goal(release_sim, home_sim):
    """Return the middle finger and thumb to their prepared motor positions."""
    goal = np.asarray(release_sim, dtype=float).copy()
    home = np.asarray(home_sim, dtype=float)
    if (goal.shape != (16,) or home.shape != (16,) or
            not np.isfinite(goal).all() or not np.isfinite(home).all()):
        raise ValueError("拇指返回关节目标无效")
    goal[ACTIVE_SIM] = home[ACTIVE_SIM]
    return goal


class ThumbReturnPlanner(CubeAvoidancePlanner):
    """Reuse the existing cube checker, limiting cube checks to the thumb."""

    def __init__(self, model, hand, limits, start_raw, cube, interrupt=None):
        super().__init__(model, hand, limits, start_raw, cube, interrupt,
                         cube_margin=THUMB_RETURN_MARGIN_M, reuse_model=True,
                         active_fingers=("finger1", "thumb"))
        self._active_links = tuple(self.links)
        names = {obj.name: i for i, obj in enumerate(self.geometry.geometryObjects)}
        self.links = [names[name] for name in FINGER_MESH_LINKS["thumb"]]
        self._thumb_links = set(self.links)
        self._active_pairs = (self.pair_first.copy(), self.pair_second.copy())
        self.use_active_pairs(False)

    def use_active_pairs(self, enabled):
        # The ordinary return retains its existing finger checks. A detour
        # also checks the middle/thumb pair while moving the thumb alone.
        if enabled:
            self.pair_first, self.pair_second = self._active_pairs
        else:
            self.pair_first = np.empty(0, dtype=int)
            self.pair_second = np.empty(0, dtype=int)

    def clear(self, joints):
        """Check the thumb against the cube and enabled active-finger pairs."""
        pin.updateGeometryPlacements(self.model, self.data, self.geometry, self.geometry_data, joints)
        centers = np.zeros((len(self.geometry.geometryObjects), 3))
        halves = np.zeros_like(centers)
        for index in self._active_links:
            pose = self.geometry_data.oMg[index]
            origin = pose.rotation @ self.checker.local_centers[index] + pose.translation
            half = np.abs(pose.rotation) @ self.checker.local_half_sizes[index]
            centers[index], halves[index] = origin, half
            if index not in self._thumb_links:
                continue
            separation = np.maximum(np.abs(origin - self.center) - half - self.box_half, 0.)
            if np.linalg.norm(separation) > max(0., self.cube_margin):
                continue
            self.distance_result.clear()
            distance = fcl.distance(self.geometry.geometryObjects[index].geometry,
                                    fcl.Transform3f(pose.rotation, pose.translation),
                                    self.box, self.box_transform, self.distance_request,
                                    self.distance_result)
            if not np.isfinite(distance) or distance <= self.cube_margin:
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

    def update_cube(self, cube):
        pose = np.asarray(cube, dtype=float)
        if (pose.shape != (7,) or not np.isfinite(pose).all() or
                np.linalg.norm(pose[3:]) < 1e-6):
            raise ValueError("拇指返回阶段方块位姿无效")
        self.center = pose[:3].copy()
        self.rotation = Rotation.from_quat(pose[3:]).as_matrix()
        self.box_transform = fcl.Transform3f(self.rotation, self.center)
        self.box_half = np.abs(self.rotation) @ np.full(3, .025)

    def return_clear(self, start, home, iterations=None):
        return self.segment_clear(start, return_goal(start, home), HELD_MOTORS, iterations)

    def plan_return(self, start, home, *, direct_clear=None, detour_clear=None):
        """Keep the original return when clear; otherwise route the thumb first."""
        start = np.asarray(start, dtype=float)
        goal = return_goal(start, home)
        self.use_active_pairs(False)
        if self.segment_clear(start, goal, HELD_MOTORS, extra_clear=direct_clear):
            return [{"q": goal, "held_sim": HELD_SIM, "held_motors": HELD_MOTORS,
                     "hold_raw": self.start_raw.copy(), "returning": True, "detour": False}]

        thumb_motors = np.arange(12, 16)
        thumb_sim = np.asarray([i for i, motor in enumerate(self.hand.real_to_sim_indices)
                                if motor in thumb_motors], dtype=int)
        if len(thumb_sim) != 4:
            raise ValueError("拇指电机顺序无效")
        held_sim = np.setdiff1d(np.arange(16), thumb_sim)
        held_motors = np.setdiff1d(np.arange(16), thumb_motors)
        hold_raw = middle_thumb_raw_target(start, self.hand, self.start_raw, HELD_MOTORS)
        thumb_goal = start.copy()
        thumb_goal[thumb_sim] = goal[thumb_sim]
        self.start_raw = hold_raw
        self.use_active_pairs(True)
        path = self.plan(start, thumb_goal, held_sim, held_motors, extra_clear=detour_clear)
        if path is None or not self.segment_clear(thumb_goal, goal, HELD_MOTORS, extra_clear=detour_clear):
            return None
        stages = [{"q": point, "held_sim": held_sim, "held_motors": held_motors,
                   "hold_raw": hold_raw.copy(), "returning": False, "detour": True}
                  for point in path]
        stages.append({"q": goal, "held_sim": HELD_SIM, "held_motors": HELD_MOTORS,
                       "hold_raw": hold_raw.copy(), "returning": True, "detour": True})
        return stages
