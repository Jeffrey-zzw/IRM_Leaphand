"""Pose planning and fixed-reference validation for automatic hand-eye calibration."""

import json
import math

import numpy as np

from .calibration_quality import _angle_degrees, _matrix


MOTOR_IDS = (8, 9, 10, 11)
SCALE = 360.0 / 4096.0


def load_plan(path):
    with open(path, encoding="utf-8") as stream:
        document = json.load(stream)
    if document.get("motor_ids") != list(MOTOR_IDS):
        raise ValueError("The pose plan must use motor IDs 8, 9, 10, 11")
    poses = document.get("poses", [])
    if not poses:
        raise ValueError("The pose plan is empty")
    for pose in poses:
        ticks = pose.get("ticks")
        if (pose.get("group") not in ("fit", "validation") or
                not isinstance(ticks, list) or len(ticks) != len(MOTOR_IDS)):
            raise ValueError("Invalid pose entry")
        for motor_id, value in zip(MOTOR_IDS, ticks):
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 4095:
                raise ValueError("Invalid encoder target for motor {}".format(motor_id))
    return document


def nearest_pose(poses, current):
    """Pick the nearest remaining recorded pose without changing its group."""
    return min(poses, key=lambda p: sum((a - b) ** 2 for a, b in zip(p["ticks"], current)))


def interpolate_ticks(start, end, max_step_deg):
    if (len(start) != len(MOTOR_IDS) or len(end) != len(MOTOR_IDS) or
            not math.isfinite(max_step_deg) or max_step_deg <= 0):
        raise ValueError("Invalid interpolation input")
    count = max(1, int(math.ceil(max(abs(a - b) for a, b in zip(start, end)) * SCALE /
                                 max_step_deg)))
    return [[int(round(a + (b - a) * index / count)) for a, b in zip(start, end)]
            for index in range(1, count + 1)]


def _reference_pose(poses):
    position = np.mean([pose[:3, 3] for pose in poses], axis=0)
    u, _, vh = np.linalg.svd(sum(pose[:3, :3] for pose in poses))
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vh)
    return position, u @ correction @ vh


def evaluate_validation(fit_samples, validation_samples, palm_from_camera):
    """Evaluate new samples against the fixed marker mount estimated from the fit set."""
    if len(fit_samples) < 3 or len(validation_samples) < 1:
        raise ValueError("Insufficient fitting or validation samples")
    camera = _matrix(palm_from_camera)
    def poses(samples):
        return [_matrix(s["robot"].transform) @ camera @ _matrix(s["optical"].transform)
                for s in samples]
    position, rotation = _reference_pose(poses(fit_samples))
    values = poses(validation_samples)
    distances = np.array([np.linalg.norm(p[:3, 3] - position) * 1000.0 for p in values])
    angles = np.array([_angle_degrees(rotation, p[:3, :3]) for p in values])
    return {
        "sample_count": len(values),
        "position_rms_mm": float(np.sqrt(np.mean(distances ** 2))),
        "position_max_mm": float(np.max(distances)),
        "orientation_rms_deg": float(np.sqrt(np.mean(angles ** 2))),
        "orientation_max_deg": float(np.max(angles)),
    }
