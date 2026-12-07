"""Run the two full-flow reset searches in isolated, persistent processes."""
import atexit
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import traceback
from multiprocessing import Pipe
from multiprocessing.connection import Connection, wait

# Workers execute this snapshot directly, so make the shared hardware modules
# available without importing the original parallel planner.
sys.path.insert(1, str(Path(__file__).resolve().parent.parent))

import numpy as np

from cube_avoidance import CubeAvoidancePlanner, CubeAvoidanceUnavailable
from four_finger_collision import prepare_four_finger_collision
from four_finger_reset_planner import FIXED_OFFSET_PAIRS_MM, FOLLOWERS, FOLLOW_WAYPOINTS, FingertipIK
from leap_task_B.leap_grasp_cube import LeapGraspCommander
from middle_thumb_trial import (ACTIVE_MOTORS, CENTER_IK_TOLERANCE, HELD_MOTORS, HELD_SIM, RAD_PER_TICK,
                                CenteredPlanUnreachable, fixed_avoidance_pose,
                                middle_thumb_raw_target)
from ring_thumb_trial_planner import full_flow_ring_limits, ring_thumb_plan
from worldx_reset_trial_planner import centered_plan
from thumb_return_clearance import ThumbReturnPlanner, predicted_return_cube

MIDDLE_CONTACT_MARGIN_M = .009


class PlanningHand:
    """Only the immutable conversion data needed by the existing planners."""

    def __init__(self, snapshot):
        self.real_to_sim_indices = snapshot["real_to_sim_indices"]
        self.sim_to_real_indices = snapshot["sim_to_real_indices"]
        self.leap_dof_lower = np.asarray(snapshot["lower"], dtype=float)
        self.leap_dof_upper = np.asarray(snapshot["upper"], dtype=float)

    def sim_to_real(self, values):
        return values[self.sim_to_real_indices]


def _raw_target(goal, hand, start_raw, held):
    raw = middle_thumb_raw_target(goal, hand, start_raw, held)
    return np.trunc(raw / RAD_PER_TICK) * RAD_PER_TICK


def _four_finger_variant(commander, snapshot, plan, start, checker):
    """Add fixed-offset followers to an already checked middle/thumb path."""
    collision = prepare_four_finger_collision(commander.leap_kin.model)
    ik = getattr(commander, "_full_flow_follower_ik", None)
    if ik is None:
        ik = {name: FingertipIK(commander.leap_kin, name) for name in FOLLOWERS}
        commander._full_flow_follower_ik = ik
    cube = np.asarray(snapshot["cube"], dtype=float)
    centers = np.linspace(np.r_[cube[:2], snapshot["reset_cube_z"]],
                          np.r_[snapshot["goal_xy"], snapshot["reset_cube_z"]], 5)
    for offsets in FIXED_OFFSET_PAIRS_MM:
        profiles = []
        for name, offset in zip(FOLLOWERS, offsets):
            solver = ik[name]
            targets = centers + np.asarray(offset, dtype=float) / 1000.
            selected = None
            for profile in solver.paths(targets, start[solver.indices]):
                valid = True
                for joints in profile:
                    point = start.copy()
                    point[solver.indices] = joints
                    if checker.quantize(point, ()) is None:
                        valid = False
                        break
                if valid:
                    selected = profile
                    break
            if selected is None:
                break
            profiles.append(selected)
        if len(profiles) != len(FOLLOWERS):
            continue
        approach = []
        for i, point in enumerate(plan["approach_path"]):
            target = np.asarray(point, dtype=float).copy()
            fraction = (i + 1.) / len(plan["approach_path"])
            for name, profile in zip(FOLLOWERS, profiles):
                indices = ik[name].indices
                target[indices] = (1. - fraction) * start[indices] + fraction * profile[0]
            approach.append(target)
        points = []
        for point, index in zip(plan["q"], FOLLOW_WAYPOINTS):
            target = np.asarray(point, dtype=float).copy()
            for name, profile in zip(FOLLOWERS, profiles):
                target[ik[name].indices] = profile[index]
            points.append(target)
        if (len(points) == len(FOLLOW_WAYPOINTS) and approach and
                all(checker.quantize(point, ()) is not None for point in approach + points)):
            variant = {"q": points, "approach_path": approach, "follow_offsets_mm": offsets}
            if collision.trajectory_clear(checker, start, variant):
                return variant
    return None


def _middle_plan(commander, hand, snapshot):
    cube = np.asarray(snapshot["cube"], dtype=float)
    original_raw = np.asarray(snapshot["raw"], dtype=float)
    original_sim = (original_raw - 3.14159)[hand.real_to_sim_indices]
    limits = snapshot["limits"]
    enabled = {"middle": snapshot.get("middle_enabled", True),
               "four": snapshot.get("four_enabled", False)}
    preparation = np.clip(snapshot["init_pose"], hand.leap_dof_lower, hand.leap_dof_upper)
    retaining = snapshot["retaining_middle_avoidance"]
    home_held = HELD_MOTORS if snapshot.get("retaining_home_pose", False) else ()
    home_raw = _raw_target(preparation, hand, original_raw, home_held)
    predicted_raw = home_raw
    if enabled["middle"]:
        try:
            fixed_avoidance_pose(original_sim, hand, limits)
            predicted_raw = _raw_target(preparation, hand, original_raw, HELD_MOTORS if retaining else ())
            if not retaining:
                predicted_sim = (predicted_raw - 3.14159)[hand.real_to_sim_indices]
                fixed = fixed_avoidance_pose(predicted_sim, hand, limits)
                predicted_raw = _raw_target(fixed, hand, predicted_raw, ACTIVE_MOTORS)
        except CenteredPlanUnreachable:
            if not enabled["four"]:
                raise
            enabled["middle"] = False
            predicted_raw = home_raw
    predicted_sim = (predicted_raw - 3.14159)[hand.real_to_sim_indices]
    planning_cube = cube.copy()
    planning_cube[2] = snapshot["reset_cube_z"]
    checker = CubeAvoidancePlanner(
        commander.leap_kin.model, hand, limits, predicted_raw, cube,
        cube_margin=snapshot["cube_margin"], reuse_model=True, simplify_path=True,
        active_fingers=("finger1", "thumb"))
    selected = {"middle": None, "four": None}
    checked = set()
    collision = prepare_four_finger_collision(commander.leap_kin.model)
    if enabled["four"]:
        home_sim = (home_raw - 3.14159)[hand.real_to_sim_indices]
        home_checker = CubeAvoidancePlanner(
            commander.leap_kin.model, hand, limits, home_raw, cube,
            cube_margin=snapshot["cube_margin"], reuse_model=True, simplify_path=True,
            active_fingers=("finger1", "thumb"))

    def check_plan(plan):
        key = id(plan)
        if key in checked:
            return
        checked.add(key)
        return_cube = predicted_return_cube(cube, snapshot["goal_xy"], snapshot["reset_cube_z"], plan)

        def return_clear(raw, sim, passive_reset_hand):
            planner = ThumbReturnPlanner(commander.leap_kin.model, hand, limits, raw, return_cube)
            direct = collision.clear if passive_reset_hand else None
            release = np.asarray(plan["q"][-1], dtype=float).copy()
            release[HELD_SIM] = sim[HELD_SIM]
            return planner.plan_return(release, sim, direct_clear=direct,
                                       detour_clear=collision.clear) is not None

        if enabled["middle"] and selected["middle"] is None:
            path = checker.plan(predicted_sim, plan["q"][0], HELD_SIM, HELD_MOTORS)
            if path is not None and return_clear(predicted_raw, predicted_sim, False):
                selected["middle"] = dict(plan, approach_path=path)
        if enabled["four"] and selected["four"] is None:
            points = [np.asarray(q, dtype=float).copy() for q in plan["q"]]
            for point in points:
                point[HELD_SIM] = home_sim[HELD_SIM]
            path = home_checker.plan(home_sim, points[0], HELD_SIM, HELD_MOTORS,
                                     collision.clear)
            if path is not None:
                home_plan = dict(plan, q=points, approach_path=path, passive_reset_hand=True)
                if (collision.trajectory_clear(home_checker, home_sim, home_plan) and
                        return_clear(home_raw, home_sim, True)):
                    selected["four"] = home_plan

    def first_strict_path(plan):
        if plan["max_ik_error_mm"] <= CENTER_IK_TOLERANCE * 1000.:
            check_plan(plan)
        return all(not enabled[kind] or selected[kind] is not None for kind in selected)

    plans = centered_plan(
        commander, planning_cube, snapshot["goal_xy"], predicted_sim, hand, predicted_raw,
        return_all=True, thumb_precontact_gap=snapshot["thumb_precontact_gap"],
        world_x_precontact_offset=.027, middle_contact_margin=MIDDLE_CONTACT_MARGIN_M,
        thumb_contact_margin=0., middle_contact_offset=(0., 0., 0.),
        thumb_contact_offset=(0., 0., 0.), ik_tolerance=.004,
        yaw_adjust_rad=snapshot["yaw_adjust_rad"], stop_on_plan=first_strict_path,
        horizontal=True)
    for plan in sorted(plans, key=lambda item: item["max_ik_error_mm"]):
        check_plan(plan)
        if all(not enabled[kind] or selected[kind] is not None for kind in selected):
            break
    return selected if any(selected.values()) else None


def _ring_plan(commander, hand, snapshot):
    cube = np.asarray(snapshot["cube"], dtype=float)
    original_raw = np.asarray(snapshot["raw"], dtype=float)
    limits = full_flow_ring_limits(snapshot["limits"])
    preparation = np.clip(snapshot["init_pose"], hand.leap_dof_lower, hand.leap_dof_upper)
    ticks = np.trunc(middle_thumb_raw_target(preparation, hand, original_raw, ()) / RAD_PER_TICK)
    ticks[:8] = snapshot["ring_avoidance_ticks"]
    for motor, tick in enumerate(ticks):
        degrees = (tick - 2048.) * 360. / 4096.
        if not 0 <= tick <= 4095 or not limits[motor][0] <= degrees <= limits[motor][1]:
            raise CenteredPlanUnreachable("{} 号电机准备目标超出软件范围".format(motor))
    preparation_raw = ticks * RAD_PER_TICK
    preparation_sim = (preparation_raw - 3.14159)[hand.real_to_sim_indices]
    plans = ring_thumb_plan(
        commander.leap_kin, cube, preparation_sim, hand, preparation_raw, limits,
        snapshot["goal_xy"], reset_sim=preparation_sim, ik_tolerance=.004, return_all=True,
        cube_margin=snapshot["cube_margin"], full_flow=True,
        yaw_adjust_rad=snapshot["yaw_adjust_rad"])
    return min(plans, key=lambda item: item["max_ik_error_mm"]) if plans else None


def _worker(kind, descriptor):
    connection = Connection(descriptor)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            commander = LeapGraspCommander(visualize=False)
            CubeAvoidancePlanner.prepare_model(commander.leap_kin.model)
            if kind == "middle":
                prepare_four_finger_collision(commander.leap_kin.model)
        while True:
            try:
                snapshot = connection.recv()
            except EOFError:
                return
            try:
                hand = PlanningHand(snapshot)
                plan = (_middle_plan(commander, hand, snapshot) if kind == "middle" else
                        _ring_plan(commander, hand, snapshot))
                connection.send(("ok", plan))
            except CenteredPlanUnreachable as exc:
                connection.send(("unreachable", str(exc)))
            except Exception:
                connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()


class ParallelResetPlanners:
    """Separate native solvers and collision data; only the parent controls ROS."""

    def __init__(self):
        self.workers = {}
        atexit.register(self.close)
        self._start()

    def _start(self):
        environment = os.environ.copy()
        environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        try:
            for kind in ("middle", "ring"):
                parent, child = Pipe()
                try:
                    process = subprocess.Popen(
                        [sys.executable, "-u", str(Path(__file__).resolve()), kind, str(child.fileno())],
                        pass_fds=(child.fileno(),), env=environment, start_new_session=True)
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.workers[kind] = (parent, process)
        except BaseException:
            self.close()
            raise

    def solve(self, snapshot, kinds, interrupt):
        if not self.workers:
            self._start()
        pending = {}
        try:
            for kind in kinds:
                connection, _ = self.workers[kind]
                connection.send(snapshot)
                pending[connection] = kind
            results = {}
            while pending:
                interrupt()
                for connection in wait(tuple(pending), timeout=.05):
                    kind = pending.pop(connection)
                    results[kind] = connection.recv()
            return results
        except BaseException:
            # Discard unfinished work and its pipes before another request.
            self.close()
            raise

    def close(self):
        workers, self.workers = self.workers, {}
        for connection, process in workers.values():
            connection.close()
            if process.poll() is None:
                process.terminate()
        for _, process in workers.values():
            try:
                process.wait(timeout=1.)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    _worker(sys.argv[1], int(sys.argv[2]))
