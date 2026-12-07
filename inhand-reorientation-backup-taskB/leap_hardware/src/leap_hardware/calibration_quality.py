"""Internal consistency of eye-on-base hand-eye calibration samples."""

import math

import numpy as np
from transforms3d.quaternions import quat2mat


def _matrix(transform):
    p, q = transform.translation, transform.rotation
    xyz = np.array([p.x, p.y, p.z], dtype=float)
    wxyz = np.array([q.w, q.x, q.y, q.z], dtype=float)
    if not np.isfinite(xyz).all() or not np.isfinite(wxyz).all():
        raise ValueError("non-finite calibration transform")
    if abs(np.linalg.norm(wxyz) - 1.0) > 1e-3:
        raise ValueError("invalid calibration rotation")
    result = np.eye(4)
    result[:3, :3] = quat2mat(wxyz)
    result[:3, 3] = xyz
    return result


def _angle_degrees(first, second):
    cosine = np.clip((np.trace(first.T @ second) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(float(cosine)))


def evaluate_eye_on_base(samples, palm_from_camera):
    """Measure scatter, not absolute error: fingertip<-palm<-camera<-tag."""
    if len(samples) < 3:
        raise ValueError("at least three samples are required")
    camera = _matrix(palm_from_camera)
    poses = [_matrix(sample["robot"].transform) @ camera @ _matrix(sample["optical"].transform)
             for sample in samples]
    positions = np.array([pose[:3, 3] for pose in poses])
    distances = np.linalg.norm(positions - positions.mean(axis=0), axis=1) * 1000.0
    u, _, vh = np.linalg.svd(sum(pose[:3, :3] for pose in poses))
    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vh)
    mean_rotation = u @ correction @ vh
    angles = np.array([_angle_degrees(mean_rotation, pose[:3, :3]) for pose in poses])
    return {
        "sample_count": len(poses),
        "position_rms_mm": float(np.sqrt(np.mean(distances ** 2))),
        "position_max_mm": float(np.max(distances)),
        "orientation_rms_deg": float(np.sqrt(np.mean(angles ** 2))),
        "orientation_max_deg": float(np.max(angles)),
    }
