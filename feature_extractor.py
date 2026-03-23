"""
feature_extractor.py
Extracts a fixed-length feature vector from a Threat's trajectory and raw attributes.
"""

import numpy as np
from typing import List, Tuple, Dict
from threat_generator import Threat


def _compute_speeds(trajectory: List[Tuple[float, float, float]], dt: float = 1.0) -> np.ndarray:
    """Compute speed at each step from trajectory positions."""
    if len(trajectory) < 2:
        return np.array([0.0])
    pts = np.array(trajectory)
    deltas = np.diff(pts, axis=0)
    speeds = np.linalg.norm(deltas, axis=1) / dt
    return speeds


def _compute_accelerations(speeds: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Compute acceleration sequence from speed sequence."""
    if len(speeds) < 2:
        return np.array([0.0])
    return np.diff(speeds) / dt


def _compute_curvature(trajectory: List[Tuple[float, float, float]]) -> float:
    """
    Approximate average curvature of the trajectory path.
    Uses finite difference of heading changes.
    """
    if len(trajectory) < 3:
        return 0.0
    pts = np.array(trajectory)
    v1 = np.diff(pts[:-1], axis=0)
    v2 = np.diff(pts[1:], axis=0)
    norms1 = np.linalg.norm(v1, axis=1, keepdims=True) + 1e-9
    norms2 = np.linalg.norm(v2, axis=1, keepdims=True) + 1e-9
    cos_theta = np.clip(
        np.sum((v1 / norms1) * (v2 / norms2), axis=1), -1.0, 1.0
    )
    angles = np.arccos(cos_theta)
    return float(np.mean(angles))


def _compute_descent_angle(trajectory: List[Tuple[float, float, float]]) -> float:
    """
    Compute average descent angle (radians) over the trajectory.
    Positive = descending toward ground.
    """
    if len(trajectory) < 2:
        return 0.0
    pts = np.array(trajectory)
    horizontal = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1) + 1e-9
    vertical = -np.diff(pts[:, 2])  # positive when descending
    angles = np.arctan2(vertical, horizontal)
    return float(np.mean(angles))


def _directional_threat(trajectory: List[Tuple[float, float, float]]) -> float:
    """
    Fraction of steps where x-distance to target is decreasing.
    1.0 = always approaching, 0.0 = always retreating.
    """
    if len(trajectory) < 2:
        return 1.0
    xs = [p[0] for p in trajectory]
    approaching = sum(1 for i in range(1, len(xs)) if xs[i] < xs[i - 1])
    return approaching / (len(xs) - 1)


class FeatureExtractor:
    """
    Extracts a fixed-dimension feature vector from a Threat object.

    Feature vector (10 dimensions):
        0: avg_speed
        1: max_speed
        2: acceleration_variance
        3: avg_acceleration
        4: curvature
        5: descent_angle
        6: radar_cross_section
        7: altitude (initial)
        8: maneuverability
        9: directional_threat_ratio
    """

    FEATURE_NAMES = [
        "avg_speed",
        "max_speed",
        "acceleration_variance",
        "avg_acceleration",
        "curvature",
        "descent_angle",
        "radar_cross_section",
        "altitude",
        "maneuverability",
        "directional_threat_ratio",
    ]

    def __init__(self, dt: float = 1.0):
        self.dt = dt

    def extract(self, threat: Threat) -> np.ndarray:
        """
        Extract feature vector from a Threat.

        Args:
            threat: Threat object with populated trajectory.

        Returns:
            np.ndarray of shape (10,).
        """
        traj = threat.trajectory if threat.trajectory else [(threat.distance, 0, threat.altitude)]
        speeds = _compute_speeds(traj, self.dt)
        accels = _compute_accelerations(speeds, self.dt)

        features = np.array([
            float(np.mean(speeds)),
            float(np.max(speeds)),
            float(np.var(accels)),
            float(np.mean(np.abs(accels))),
            _compute_curvature(traj),
            _compute_descent_angle(traj),
            threat.radar_cross_section,
            threat.altitude,
            threat.maneuverability,
            _directional_threat(traj),
        ], dtype=np.float32)

        return features

    def extract_batch(self, threats: List[Threat]) -> np.ndarray:
        """
        Extract features for a list of threats.

        Returns:
            np.ndarray of shape (n_threats, 10).
        """
        return np.stack([self.extract(t) for t in threats])

    def feature_dict(self, threat: Threat) -> Dict[str, float]:
        """Return features as a named dictionary."""
        vec = self.extract(threat)
        return dict(zip(self.FEATURE_NAMES, vec.tolist()))
