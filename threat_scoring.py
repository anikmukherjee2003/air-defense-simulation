"""
threat_scoring.py
Computes a dynamic threat severity score in [0, 1] for each threat.
"""

import numpy as np
from typing import Tuple
from threat_generator import Threat

# Danger weights per threat type (ground truth not needed — this uses predicted type)
TYPE_DANGER_WEIGHTS = {
    "ballistic_missile": 1.0,
    "cruise_missile": 0.8,
    "fighter_jet": 0.7,
    "drone": 0.4,
}
DEFAULT_DANGER_WEIGHT = 0.5

MAX_SPEED_REFERENCE = 4000.0      # m/s (ballistic at max)
MAX_DISTANCE_REFERENCE = 200000.0  # m


class ThreatScoringEngine:
    """
    Computes a normalized [0, 1] severity score for a threat given:
    - physical parameters (speed, distance, altitude)
    - classifier output (predicted type, confidence)
    - trajectory characteristics (approaching or not)
    """

    def __init__(
        self,
        weight_speed: float = 0.20,
        weight_proximity: float = 0.30,
        weight_direction: float = 0.20,
        weight_type: float = 0.20,
        weight_confidence: float = 0.10,
    ):
        """
        Args:
            weight_*: Relative weight of each scoring factor (must sum to ~1.0).
        """
        total = weight_speed + weight_proximity + weight_direction + weight_type + weight_confidence
        self.w_speed = weight_speed / total
        self.w_prox = weight_proximity / total
        self.w_dir = weight_direction / total
        self.w_type = weight_type / total
        self.w_conf = weight_confidence / total

    def _speed_score(self, threat: Threat) -> float:
        """Normalized speed contribution."""
        return min(threat.speed / MAX_SPEED_REFERENCE, 1.0)

    def _proximity_score(self, threat: Threat) -> float:
        """Inverse distance — closer = more dangerous."""
        return 1.0 - min(threat.distance / MAX_DISTANCE_REFERENCE, 1.0)

    def _direction_score(self, threat: Threat) -> float:
        """Fraction of trajectory steps where threat is approaching target."""
        traj = threat.trajectory
        if len(traj) < 2:
            return 1.0
        xs = [p[0] for p in traj]
        approaching = sum(1 for i in range(1, len(xs)) if xs[i] < xs[i - 1])
        return approaching / (len(xs) - 1)

    def _type_score(self, predicted_type: str) -> float:
        """Danger weight based on predicted threat type."""
        return TYPE_DANGER_WEIGHTS.get(predicted_type, DEFAULT_DANGER_WEIGHT)

    def _confidence_penalty(self, confidence: float) -> float:
        """
        Low classifier confidence → slight upward adjustment (uncertainty bias).
        High confidence → pass through as-is (no boost needed).
        Returns a multiplier on the base score.
        """
        uncertainty = 1.0 - confidence
        return 1.0 + 0.25 * uncertainty  # boost score when uncertain (conservative)

    def score(self, threat: Threat, predicted_type: str, confidence: float) -> float:
        """
        Compute final threat severity score ∈ [0, 1].

        Args:
            threat: The Threat object.
            predicted_type: ML-predicted threat class.
            confidence: Classifier confidence ∈ [0, 1].

        Returns:
            score ∈ [0, 1]
        """
        s_speed = self._speed_score(threat)
        s_prox = self._proximity_score(threat)
        s_dir = self._direction_score(threat)
        s_type = self._type_score(predicted_type)
        s_conf_mult = self._confidence_penalty(confidence)

        base_score = (
            self.w_speed * s_speed
            + self.w_prox * s_prox
            + self.w_dir * s_dir
            + self.w_type * s_type
            + self.w_conf * confidence  # high confidence treated as slightly more reliable
        )
        final_score = float(np.clip(base_score * s_conf_mult, 0.0, 1.0))
        return final_score

    def score_batch(self, threats, predicted_types, confidences) -> list:
        """Score a batch of threats."""
        return [
            self.score(t, pt, c)
            for t, pt, c in zip(threats, predicted_types, confidences)
        ]
