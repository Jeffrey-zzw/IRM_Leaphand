#!/usr/bin/env python3
"""Create a mirrored copy of the training hand, without touching the source assets.

All link frames are reflected across local Y. We choose left joint axes S*a,
so the left joint coordinate is the negative of the corresponding right one.
The actual motor ID, direction, and offset mapping must be measured separately.
"""
import argparse
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve()
SIM_ROOT = HERE.parents[3]
SOURCE = SIM_ROOT / "assets/leap_hand"
DEST = SIM_ROOT / "assets/leap_hand_mirror_paired"
CACHE = Path.home() / ".isaacgym/vhacd"
MIRROR = np.diag([1.0, -1.0, 1.0])
MIRROR4 = np.diag([1.0, -1.0, 1.0, 1.0])
STL_TRIANGLE = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])


def numbers(value, default):
    return np.array([float(x) for x in value.split()] if value else default, dtype=float)


def fmt(values):
    return " ".join(f"{x:.15g}" for x in values)


def mirror_stl(source, target):
    raw = source.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"Invalid binary STL: {source}")
    count = struct.unpack("<I", raw[80:84])[0]
    if len(raw) != 84 + 50 * count:
        raise ValueError(f"Only binary STL is supported: {source}")
    triangles = np.frombuffer(raw, dtype=STL_TRIANGLE, count=count, offset=84).copy()
    triangles["normal"][:, 1] *= -1
    triangles["vertices"][:, :, 1] *= -1
    triangles["vertices"][:, [1, 2]] = triangles["vertices"][:, [2, 1]].copy()
    target.write_bytes(raw[:84] + triangles.tobytes())


def cache_file(mesh):
    # Isaac Gym Preview 4 uses the resolved absolute path as its cache key.
    key = str(mesh.resolve()).lstrip("/").replace("/", "_").replace(".", "_")
    return CACHE / f"{key}.vhacd"


def mirror_cached_hulls(source, target):
    """Reflect right-hand PhysX hulls, including their triangle winding.

    This experiment only creates cache entries for its own generated mesh paths;
    it does not replace any existing cache entry.
    """
    source_cache, target_cache = cache_file(source), cache_file(target)
    if not source_cache.is_file():
        raise FileNotFoundError(f"Run one right-hand evaluation first to create {source_cache}")
    data = bytearray(source_cache.read_bytes())
    if len(data) < 80:
        raise ValueError(f"Invalid V-HACD cache: {source_cache}")
    hulls = struct.unpack_from("<I", data, 76)[0]
    offset = 80
    for _ in range(hulls):
        num_vertices, num_faces = struct.unpack_from("<II", data, offset)
        offset += 8
        vertex_bytes = 12 * num_vertices
        face_bytes = 12 * num_faces
        if offset + vertex_bytes + face_bytes > len(data):
            raise ValueError(f"Invalid V-HACD hull data: {source_cache}")
        vertices = np.frombuffer(data, dtype="<f4", count=num_vertices * 3, offset=offset).reshape(-1, 3)
        vertices[:, 1] *= -1
        offset += vertex_bytes
        faces = np.frombuffer(data, dtype="<u4", count=num_faces * 3, offset=offset).reshape(-1, 3)
        if np.any(faces >= num_vertices):
            raise ValueError(f"Invalid V-HACD face indices: {source_cache}")
        faces[:, [1, 2]] = faces[:, [2, 1]].copy()
        offset += face_bytes
    if offset != len(data):
        raise ValueError(f"Unexpected V-HACD cache layout: {source_cache}")
    if target_cache.exists():
        if target_cache.read_bytes() != data:
            raise FileExistsError(f"Refusing to replace existing cache: {target_cache}")
    else:
        target_cache.write_bytes(data)
    return hulls


def make_mirrored_urdf(source, target):
    tree = ET.parse(source)
    root = tree.getroot()
    for origin in root.iter("origin"):
        pos = numbers(origin.get("xyz"), [0, 0, 0])
        rpy = numbers(origin.get("rpy"), [0, 0, 0])
        origin.set("xyz", fmt(MIRROR @ pos))
        # For URDF's Rz(yaw) Ry(pitch) Rx(roll), S R S is represented by
        # (-roll, pitch, -yaw). This also avoids Euler gimbal-lock ambiguity.
        origin.set("rpy", fmt(rpy * [-1, 1, -1]))
    for joint in root.findall("joint"):
        axis = joint.find("axis")
        if axis is None:
            continue
        vec = numbers(axis.get("xyz"), [1, 0, 0])
        kind = joint.get("type")
        if kind in ("revolute", "continuous"):
            # Using S*a as the native left axis makes q_left = -q_right.
            axis.set("xyz", fmt(MIRROR @ vec))
            limit = joint.find("limit")
            if limit is not None and limit.get("lower") is not None and limit.get("upper") is not None:
                lower, upper = float(limit.get("lower")), float(limit.get("upper"))
                limit.set("lower", f"{-upper:.15g}")
                limit.set("upper", f"{-lower:.15g}")
        elif kind == "prismatic":
            axis.set("xyz", fmt(MIRROR @ vec))
        else:
            raise ValueError(f"Unsupported joint with axis: {joint.get('name')} ({kind})")
    for inertia in root.iter("inertia"):
        a = {k: float(inertia.get(k)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
        matrix = np.array([[a["ixx"], a["ixy"], a["ixz"]],
                           [a["ixy"], a["iyy"], a["iyz"]],
                           [a["ixz"], a["iyz"], a["izz"]]])
        matrix = MIRROR @ matrix @ MIRROR
        for name, value in {"ixx": matrix[0, 0], "ixy": matrix[0, 1], "ixz": matrix[0, 2],
                            "iyy": matrix[1, 1], "iyz": matrix[1, 2], "izz": matrix[2, 2]}.items():
            inertia.set(name, f"{value:.15g}")
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return {mesh.get("filename") for mesh in root.iter("mesh")}


def forward_kinematics(root, positions):
    links = {link.get("name") for link in root.findall("link")}
    joints = root.findall("joint")
    children = {j.find("child").get("link") for j in joints}
    roots = links - children
    if len(roots) != 1:
        raise ValueError(f"Expected one root, got {roots}")
    transforms = {next(iter(roots)): np.eye(4)}
    pending = list(joints)
    while pending:
        remaining = []
        for joint in pending:
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if parent not in transforms:
                remaining.append(joint)
                continue
            origin = joint.find("origin")
            matrix = np.eye(4)
            if origin is not None:
                matrix[:3, 3] = numbers(origin.get("xyz"), [0, 0, 0])
                matrix[:3, :3] = Rotation.from_euler("xyz", numbers(origin.get("rpy"), [0, 0, 0])).as_matrix()
            if joint.get("type") in ("revolute", "continuous"):
                axis = numbers(joint.find("axis").get("xyz"), [1, 0, 0])
                rotation = np.eye(4)
                rotation[:3, :3] = Rotation.from_rotvec(axis * positions[joint.get("name")]).as_matrix()
                matrix = matrix @ rotation
            transforms[child] = transforms[parent] @ matrix
        if len(remaining) == len(pending):
            raise ValueError("URDF is not a connected tree")
        pending = remaining
    return transforms


def verify_kinematics(original, mirrored, seed=42, samples=25):
    right = ET.parse(original).getroot()
    left = ET.parse(mirrored).getroot()
    rng = np.random.default_rng(seed)
    joints = [j for j in right.findall("joint") if j.get("type") in ("revolute", "continuous")]
    worst = 0.0
    for _ in range(samples):
        positions = {j.get("name"): rng.uniform(float(j.find("limit").get("lower")),
                                                float(j.find("limit").get("upper"))) for j in joints}
        a = forward_kinematics(right, positions)
        b = forward_kinematics(left, {key: -value for key, value in positions.items()})
        if a.keys() != b.keys():
            raise ValueError("Left and right link names differ")
        worst = max(worst, *(np.max(np.abs(b[k] - MIRROR4 @ a[k] @ MIRROR4)) for k in a))
    if worst > 1e-7:
        raise ValueError(f"Kinematic reflection check failed: max error {worst}")
    return worst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    original = SOURCE / "leaphand_high_palm.urdf"
    mirrored = args.output / original.name
    meshes = make_mirrored_urdf(original, mirrored)
    for name in sorted(meshes):
        if Path(name).name != name:
            raise ValueError(f"Unexpected mesh path: {name}")
        mirror_stl(SOURCE / name, args.output / name)
    source_root = ET.parse(original).getroot()
    collisions = {mesh.get("filename") for mesh in source_root.findall(".//collision//mesh")}
    hull_count = sum(mirror_cached_hulls(SOURCE / name, args.output / name) for name in sorted(collisions))
    worst = verify_kinematics(original, mirrored)
    print(f"Mirrored model: {mirrored}")
    print(f"Mirrored meshes: {len(meshes)}; mirrored collision hulls: {hull_count}; max FK matrix error: {worst:.3g}")


if __name__ == "__main__":
    main()
