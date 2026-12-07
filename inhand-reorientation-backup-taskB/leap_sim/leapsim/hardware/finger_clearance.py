"""Model-based clearance for the index and ring fingers during the two-finger trial."""
from pathlib import Path
import math

import numpy as np
import pinocchio as pin
import rospkg
from scipy.stats import qmc

from middle_thumb_trial import ACTIVE_MOTORS, HELD_SIM, RAD_PER_TICK, middle_thumb_raw_target

MIN_CLEARANCE = .005
ADJUSTED_CLEARANCE = .006
TRANSITION_CLEARANCE = .001
SAMPLES_PER_SEGMENT = 6
SEARCH_SAMPLES = 256
FINGER_MESH_LINKS = {
    "finger0": ("mcp_joint_0", "pip_0", "dip_0", "fingertip_0", "fingertip_new_0"),
    "finger1": ("mcp_joint_2_0", "pip_2_0", "dip_2_0", "fingertip_2_0", "fingertip_2_new_0"),
    "finger2": ("mcp_joint_3_0", "pip_3_0", "dip_3_0", "fingertip_3_0", "fingertip_3_new_0"),
    "thumb": ("pip_4_0", "thumb_pip_0", "thumb_dip_0", "thumb_fingertip_0", "thumb_fingertip_new_0"),
}


class ClearanceUnavailable(Exception):
    """The sampled model could not find a suitable neighboring-finger pose."""


def select_centered_plan(plans, checker, q0, start_raw, allow_search=True,
                         interrupt=None, progress=None):
    """Try each face priority with the current pose before searching avoidance."""
    plans = [plan for plan in plans if plan.get("thumb_side_world") in ("-X", "-Y")]
    failures = []
    for priority in sorted({plan.get("priority", 0) for plan in plans}):
        group = [plan for plan in plans if plan.get("priority", 0) == priority]
        # select(allow_move=True) already keeps the current pose when clear.
        # Avoid checking the same path twice for a single candidate.
        attempts = ((True,) if allow_search and len(group) == 1 else
                    ((False, True) if allow_search else (False,)))
        for allow_move in attempts:
            for plan in group:
                try:
                    pose, moved, distances = checker.select(
                        q0, plan["q"], allow_move=allow_move, start_raw=start_raw,
                        interrupt=interrupt, progress=progress)
                    return plan, pose, moved, distances
                except ClearanceUnavailable as exc:
                    failures.append("面{}: {}".format(plan["normal"], exc))
    raise ClearanceUnavailable("；".join(failures) or "没有可用的拇指负侧接触面")


class FingerClearance:
    def __init__(self, model, hand=None, motor_limits=None, *, ring_trial=False, cube_margin=None):
        package = Path(rospkg.RosPack().get_path("my_robot_description"))
        urdf = package / "urdf/leaphand.urdf"
        self.model = model
        self.strict_cube_margin = cube_margin is not None
        self.hand = hand
        self.motor_limits = motor_limits
        self.data = model.createData()
        self.geometry = pin.buildGeomFromUrdf(model, str(urdf), pin.COLLISION,
                                              package_dirs=[str(package.parent)])
        names = {item.name: i for i, item in enumerate(self.geometry.geometryObjects)}
        thumb = FINGER_MESH_LINKS["thumb"]
        middle = FINGER_MESH_LINKS["finger1"]
        ring = FINGER_MESH_LINKS["finger2"]
        active = thumb + (ring if ring_trial else middle)
        passive = {"食指": FINGER_MESH_LINKS["finger0"]}
        if ring_trial:
            passive["中指"] = middle
        else:
            passive["无名指"] = ring
        link_pairs = {finger: (active, links) for finger, links in passive.items()}
        if ring_trial:
            link_pairs["无名指和拇指"] = (ring, thumb)
        self.pair_ids = {}
        for finger, (active_links, other_links) in link_pairs.items():
            self.pair_ids[finger] = []
            for active_name in active_links:
                for other_name in other_links:
                    if active_name not in names or other_name not in names:
                        raise ClearanceUnavailable("机械手碰撞模型缺少指节")
                    self.geometry.addCollisionPair(pin.CollisionPair(names[active_name], names[other_name]))
                    self.pair_ids[finger].append(len(self.geometry.collisionPairs) - 1)
        if ring_trial:
            # The approach intentionally brings the compliant tips close to the cube.
            self.active_cube_links = [(names[name], -.001 if name.endswith("_new_0") else 0.)
                                      for name in active]
            self.passive_cube_links = [(names[name], 0.) for links in passive.values() for name in links]
            if cube_margin is not None:
                if not math.isfinite(cube_margin):
                    raise ValueError("方块间隙阈值无效")
                self.active_cube_links = [(index, cube_margin) for index, _ in self.active_cube_links]
                self.passive_cube_links = [(index, cube_margin) for index, _ in self.passive_cube_links]
        self.geometry_data = pin.GeometryData(self.geometry)
        centers, half_sizes = [], []
        for item in self.geometry.geometryObjects:
            item.geometry.computeLocalAABB()
            box = item.geometry.aabb_local
            lower, upper = np.asarray(box.min_), np.asarray(box.max_)
            centers.append((lower + upper) / 2)
            half_sizes.append((upper - lower) / 2)
        self.local_centers = np.asarray(centers)
        self.local_half_sizes = np.asarray(half_sizes)
        self.pair_first = np.array([pair.first for pair in self.geometry.collisionPairs])
        self.pair_second = np.array([pair.second for pair in self.geometry.collisionPairs])

    def distances(self, q):
        pin.updateGeometryPlacements(self.model, self.data, self.geometry, self.geometry_data, q)
        centers, half_sizes = [], []
        for i, placement in enumerate(self.geometry_data.oMg):
            centers.append(placement.rotation @ self.local_centers[i] + placement.translation)
            half_sizes.append(np.abs(placement.rotation) @ self.local_half_sizes[i])
        centers, half_sizes = np.asarray(centers), np.asarray(half_sizes)
        # AABB distance is a conservative lower bound. Only run expensive mesh
        # distance queries where a pair could improve the current minimum.
        gap = np.maximum(np.abs(centers[self.pair_first] - centers[self.pair_second]) -
                         half_sizes[self.pair_first] - half_sizes[self.pair_second], 0.)
        lower_bounds = np.linalg.norm(gap, axis=1)
        result = {}
        for finger, indices in self.pair_ids.items():
            nearest = float("inf")
            for i in sorted(indices, key=lambda index: lower_bounds[index]):
                if lower_bounds[i] >= nearest:
                    break
                distance = float(pin.computeDistance(self.geometry, self.geometry_data, i).min_distance)
                if not np.isfinite(distance):
                    raise ClearanceUnavailable("机械手碰撞模型距离计算失败")
                nearest = min(nearest, distance)
            if not np.isfinite(nearest):
                raise ClearanceUnavailable("机械手碰撞模型距离计算失败")
            result[finger] = nearest
        return result

    def cube_clear(self, q, center, yaw, *, approach=False):
        """Check a modeled 50 mm cube against resting fingers or fingers approaching it."""
        import hppfcl as fcl

        pin.updateGeometryPlacements(self.model, self.data, self.geometry, self.geometry_data, q)
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        cube_half_size = np.abs(rotation) @ np.full(3, .025)
        cube_transform = fcl.Transform3f(rotation, center)
        cube = fcl.Box(.05, .05, .05)
        request = fcl.DistanceRequest()
        result = fcl.DistanceResult()
        links = self.active_cube_links if approach else self.passive_cube_links
        for index, min_distance in links:
            pose = self.geometry_data.oMg[index]
            origin = pose.rotation @ self.local_centers[index] + pose.translation
            half_size = np.abs(pose.rotation) @ self.local_half_sizes[index]
            if np.any(np.abs(origin - center) > half_size + cube_half_size):
                continue
            result.clear()
            distance = fcl.distance(self.geometry.geometryObjects[index].geometry,
                                    fcl.Transform3f(pose.rotation, pose.translation),
                                    cube, cube_transform, request, result)
            if (not np.isfinite(distance) or distance < min_distance or
                    (self.strict_cube_margin and distance == min_distance)):
                return False
        return True

    def trajectory_clearance(self, q0, targets, interrupt=None, with_samples=False, stop_below=None):
        points = [q0] + list(targets) + [q0]
        minimum = {}
        samples = []
        for left, right in zip(points, points[1:]):
            for fraction in np.linspace(0., 1., SAMPLES_PER_SEGMENT):
                if interrupt is not None:
                    interrupt()
                position = (1 - fraction) * left + fraction * right
                distances = self.distances(position)
                for finger, distance in distances.items():
                    minimum[finger] = min(minimum.get(finger, distance), distance)
                if with_samples:
                    samples.append((distances, position.copy()))
                if stop_below is not None and min(minimum.values()) < stop_below:
                    return (minimum, samples) if with_samples else minimum
        return (minimum, samples) if with_samples else minimum

    @staticmethod
    def _held_targets(q, targets):
        adjusted = []
        for target in targets:
            point = np.asarray(target, dtype=float).copy()
            point[HELD_SIM] = q[HELD_SIM]
            adjusted.append(point)
        return adjusted

    def _bounds(self, indices):
        if self.hand is None or self.motor_limits is None:
            return (self.model.lowerPositionLimit[indices].copy(),
                    self.model.upperPositionLimit[indices].copy())
        lower, upper = [], []
        for index in indices:
            motor_id = self.hand.real_to_sim_indices[index]
            low, high = self.motor_limits[motor_id]
            # GuardedFT sends 0..4095 encoder ticks, in addition to configured limits.
            low = max(low, -180.)
            high = min(high, (4095 - 2048) * 360. / 4096.)
            lower.append(math.radians(low) + math.pi - 3.14159 + RAD_PER_TICK)
            upper.append(math.radians(high) + math.pi - 3.14159 - RAD_PER_TICK)
        lower, upper = np.asarray(lower), np.asarray(upper)
        if np.any(lower >= upper):
            raise ClearanceUnavailable("避让关节配置范围无效")
        return lower, upper

    def _quantize(self, candidate, reference, start_raw, changed_indices=HELD_SIM):
        if self.hand is None:
            return candidate
        if start_raw is None:
            raise ClearanceUnavailable("避让搜索缺少电机起点")
        command = middle_thumb_raw_target(candidate, self.hand, start_raw, ACTIVE_MOTORS)
        ticks = np.trunc(command / RAD_PER_TICK)
        result = reference.copy()
        # Keep the command inside each selected tick; re-encoding an exact
        # floating-point tick boundary can otherwise truncate one tick lower.
        converted = ((ticks + .25) * RAD_PER_TICK - 3.14159)[self.hand.real_to_sim_indices]
        result[changed_indices] = converted[changed_indices]
        return result

    def _search_finger(self, reference, q0, targets, finger, indices, start_raw, interrupt, progress):
        adjusted = self._held_targets(q0, targets)
        _, samples = self.trajectory_clearance(q0, adjusted, interrupt, with_samples=True)
        # Prefilter against distinct, most constrained poses. Every accepted
        # candidate is checked against every sampled pose again below.
        witnesses = []
        for distances, point in sorted(samples, key=lambda sample: sample[0][finger]):
            if all(np.linalg.norm(point - previous) > .05 for previous in witnesses):
                witnesses.append(point)
            if len(witnesses) == 6:
                break
        lower, upper = self._bounds(indices)
        origin = np.clip(q0[indices], lower, upper)
        radius = np.array([1.3, .7, 1.1, 1.1])
        generator = qmc.Sobol(d=4, scramble=True, seed=19 if finger == "食指" else 23)
        samples01 = generator.random_base2(int(math.log2(SEARCH_SAMPLES)))
        # Prefer poses inside the kinematic model's ranges, then continue
        # through the full range configured for the guarded driver.
        model_lower = np.maximum(lower, self.model.lowerPositionLimit[indices])
        model_upper = np.minimum(upper, self.model.upperPositionLimit[indices])
        groups = []
        if np.all(model_lower < model_upper):
            # Small single-joint changes often clear a neighboring finger and
            # avoid a full Sobol search in the common case.
            center = np.clip(origin, model_lower, model_upper)
            local = []
            for delta in np.deg2rad([5., -5., 10., -10., 15., -15., 25., -25.]):
                for index in range(len(indices)):
                    trial = center.copy()
                    trial[index] += delta
                    if model_lower[index] <= trial[index] <= model_upper[index]:
                        local.append(trial)
            if local:
                groups.append(np.asarray(local))
        for low, high in ((model_lower, model_upper), (lower, upper)):
            if np.any(low >= high):
                continue
            center = np.clip(origin, low, high)
            local_lower, local_upper = np.maximum(low, center - radius), np.minimum(high, center + radius)
            candidates = np.concatenate((local_lower + samples01 * (local_upper - local_lower),
                                         low + samples01 * (high - low)), axis=0)
            candidates = candidates[np.argsort(np.linalg.norm(candidates - q0[indices], axis=1))]
            groups.append(candidates)
        candidates = np.concatenate(groups, axis=0)
        checked = 0

        def valid(position):
            position = self._quantize(position, q0, start_raw, indices)
            if np.any(position[indices] < lower) or np.any(position[indices] > upper):
                return None
            full = self.trajectory_clearance(position, self._held_targets(position, targets), interrupt)
            if full[finger] < ADJUSTED_CLEARANCE:
                return None
            transition = self.trajectory_clearance(reference, [position], interrupt)
            if min(transition.values()) < TRANSITION_CLEARANCE:
                return None
            return position, full

        for values in candidates:
            if interrupt is not None:
                interrupt()
            checked += 1
            if progress is not None and (checked == 1 or checked % 64 == 0):
                progress(finger, checked, len(candidates))
            candidate = q0.copy()
            candidate[indices] = values
            candidate = self._quantize(candidate, q0, start_raw, indices)
            if np.any(candidate[indices] < lower) or np.any(candidate[indices] > upper):
                continue
            for point in witnesses:
                sample = point.copy()
                sample[HELD_SIM] = candidate[HELD_SIM]
                if self.distances(sample)[finger] < ADJUSTED_CLEARANCE + .0005:
                    break
            else:
                accepted = valid(candidate)
                if accepted is None:
                    continue
                pose, minimum = accepted
                return pose, minimum, checked
        raise ClearanceUnavailable("{}搜索了 {} 组连续关节候选，未找到符合间距的姿态".format(finger, checked))

    def select(self, q0, targets, allow_move=True, start_raw=None, interrupt=None, progress=None):
        """Hold the reset pose unless sampled space is insufficient."""
        q0 = np.asarray(q0, dtype=float).copy()
        q_clear = q0.copy()
        moved = []
        minimum = self.trajectory_clearance(q_clear, self._held_targets(q_clear, targets), interrupt)
        for finger, indices in (("食指", np.arange(0, 4)), ("无名指", np.arange(12, 16))):
            if minimum[finger] >= MIN_CLEARANCE:
                continue
            if not allow_move:
                raise ClearanceUnavailable("{}反馈姿态下空间不足".format(finger))
            q_clear, minimum, _ = self._search_finger(q0, q_clear, targets, finger, indices,
                                                       start_raw, interrupt, progress)
            moved.append(finger)
        adjusted = self._held_targets(q_clear, targets)
        if moved:
            minimum = self.trajectory_clearance(q_clear, adjusted, interrupt)
        if min(minimum.values()) < MIN_CLEARANCE:
            raise ClearanceUnavailable("食指或无名指的模型间距不足")
        return q_clear, moved, minimum


class FollowingFingerClearance(FingerClearance):
    """Check the moving index/ring against the other fingers and a moving cube."""

    def __init__(self, model, margin=TRANSITION_CLEARANCE, cube_margin=None):
        super().__init__(model)
        import hppfcl as fcl
        from scipy.spatial import ConvexHull

        self.fcl = fcl
        self.margin = margin
        self.cube_margin = margin if cube_margin is None else cube_margin
        objects = self.geometry.geometryObjects
        names = {obj.name: i for i, obj in enumerate(objects)}
        links = {finger: [names[name] for name in mesh]
                 for finger, mesh in FINGER_MESH_LINKS.items()}
        self.shapes = [obj.geometry for obj in objects] + [fcl.Box(.05, .05, .05)]
        self.hulls = []
        for mesh in self.shapes[:-1]:
            vertices = mesh.vertices()
            hull = ConvexHull(vertices)
            points, triangles = fcl.StdVec_Vec3f(), fcl.StdVec_Triangle()
            remap = {index: i for i, index in enumerate(hull.vertices)}
            for index in hull.vertices:
                points.append(vertices[index])
            for face, plane in zip(hull.simplices, hull.equations):
                a, b, c = vertices[face]
                if np.dot(np.cross(b - a, c - a), plane[:3]) < 0:
                    face = face[[0, 2, 1]]
                triangles.append(fcl.Triangle(*(remap[i] for i in face)))
            self.hulls.append(fcl.Convex(points, triangles))
        self.hulls.append(self.shapes[-1])
        cube = len(objects)
        self.cube_index = cube
        self.follow_pairs = {}
        for finger in ("finger0", "finger2"):
            obstacles = links["thumb"] + links["finger1"] + [cube]
            self.follow_pairs[finger] = [(a, b) for a in links[finger] for b in obstacles]
        mutual = [(a, b) for a in links["finger0"] for b in links["finger2"]]
        self.follow_pairs[None] = self.follow_pairs["finger0"] + self.follow_pairs["finger2"] + mutual
        self.follow_pairs = {finger: np.asarray(pairs).T for finger, pairs in self.follow_pairs.items()}
        self.distance_request, self.distance_result = fcl.DistanceRequest(), fcl.DistanceResult()
        self.collision_request, self.collision_result = fcl.CollisionRequest(), fcl.CollisionResult()
        self.collision_request.security_margin = margin
        self.collision_request.break_distance = margin

    def clear(self, q, center, rotation, finger=None, *, exact=False):
        pin.updateGeometryPlacements(self.model, self.data, self.geometry, self.geometry_data, q)
        placements = self.geometry_data.oMg
        rotations = np.asarray([pose.rotation for pose in placements])
        translations = np.asarray([pose.translation for pose in placements])
        centers = np.vstack((np.einsum("nij,nj->ni", rotations, self.local_centers) + translations,
                             center))
        half_sizes = np.vstack((np.einsum("nij,nj->ni", np.abs(rotations), self.local_half_sizes),
                                np.abs(rotation) @ np.full(3, .025)))
        first, second = self.follow_pairs[finger]
        separation = np.abs(centers[first] - centers[second]) - half_sizes[first] - half_sizes[second]
        margins = np.where(second == self.cube_index, self.cube_margin, self.margin)
        nearby = np.linalg.norm(np.maximum(separation, 0.), axis=1) <= margins
        rotations = np.concatenate((rotations, rotation[None]))
        translations = np.vstack((translations, center))
        fcl = self.fcl
        for a, b in zip(first[nearby], second[nearby]):
            margin = self.cube_margin if b == self.cube_index else self.margin
            ta = fcl.Transform3f(rotations[a], translations[a])
            tb = fcl.Transform3f(rotations[b], translations[b])
            self.distance_result.clear()
            lower = fcl.distance(self.hulls[a], ta, self.hulls[b], tb,
                                 self.distance_request, self.distance_result)
            if not math.isfinite(lower):
                raise ClearanceUnavailable("四指网格距离计算失败")
            if lower >= margin:
                continue
            if exact or b == self.cube_index:
                self.distance_result.clear()
                distance = fcl.distance(self.shapes[a], ta, self.shapes[b], tb,
                                        self.distance_request, self.distance_result)
                if not math.isfinite(distance):
                    raise ClearanceUnavailable("四指网格距离计算失败")
                if distance < margin:
                    return False
            else:
                self.collision_result.clear()
                if fcl.collide(self.shapes[a], ta, self.shapes[b], tb,
                               self.collision_request, self.collision_result):
                    return False
        return True

