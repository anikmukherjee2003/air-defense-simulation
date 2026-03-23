"""
decision_engine.py
Core decision logic: assigns defense systems to threats under cost + constraint optimization.
Supports multiple strategies: naive, rule-based, cost-optimized, and RL-guided.
"""

import logging
import numpy as np
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass

from threat_generator import Threat
from resource_manager import ResourceManager, DefenseSystem

logger = logging.getLogger(__name__)

# Minimum success probability thresholds mapped to threat score ranges
THREAT_SCORE_THRESHOLDS = [
    (0.85, 0.90),  # very high threat → need ≥ 90% success
    (0.65, 0.80),  # high threat
    (0.45, 0.70),  # medium threat
    (0.00, 0.50),  # low threat
]


def _required_success_prob(threat_score: float) -> float:
    """
    Compute minimum acceptable interception probability based on threat severity.
    """
    for threshold, min_prob in THREAT_SCORE_THRESHOLDS:
        if threat_score >= threshold:
            return min_prob
    return 0.50


@dataclass
class DefenseDecision:
    """Represents a single defense assignment."""
    threat_id: str
    system_name: Optional[str]    # None = no suitable system found
    cost: float
    success_probability: float
    threat_score: float
    predicted_type: str
    confidence: float
    strategy: str
    reason: str


class DecisionEngine:
    """
    Assigns defense systems to threats using configurable strategies.
    All strategies share the same interface; swap by setting `strategy`.
    """

    STRATEGIES = ("naive", "rule_based", "cost_optimized", "rl_guided")

    def __init__(self, resource_manager: ResourceManager, strategy: str = "cost_optimized"):
        """
        Args:
            resource_manager: Shared ResourceManager instance.
            strategy: One of STRATEGIES.
        """
        assert strategy in self.STRATEGIES, f"Unknown strategy: {strategy}"
        self.resource_manager = resource_manager
        self.strategy = strategy

    def decide(
        self,
        threat: Threat,
        predicted_type: str,
        confidence: float,
        threat_score: float,
        timestep: int,
        rl_action: Optional[str] = None,
    ) -> DefenseDecision:
        """
        Make a defense assignment for a single threat.

        Args:
            threat: The Threat object.
            predicted_type: ML-predicted type.
            confidence: Classifier confidence.
            threat_score: Severity score ∈ [0, 1].
            timestep: Current simulation step.
            rl_action: Optional system name from RL agent (used in 'rl_guided' strategy).

        Returns:
            DefenseDecision
        """
        available = self.resource_manager.get_available_systems(predicted_type, threat.distance)

        if self.strategy == "naive":
            return self._naive(threat, predicted_type, confidence, threat_score, available, timestep)
        elif self.strategy == "rule_based":
            return self._rule_based(threat, predicted_type, confidence, threat_score, available, timestep)
        elif self.strategy == "cost_optimized":
            return self._cost_optimized(threat, predicted_type, confidence, threat_score, available, timestep)
        elif self.strategy == "rl_guided":
            return self._rl_guided(threat, predicted_type, confidence, threat_score, available, timestep, rl_action)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    # ------------------------------------------------------------------
    # Strategy implementations
    # ------------------------------------------------------------------

    def _no_system_decision(self, threat, predicted_type, confidence, threat_score, strategy, reason):
        return DefenseDecision(
            threat_id=threat.threat_id,
            system_name=None,
            cost=0.0,
            success_probability=0.0,
            threat_score=threat_score,
            predicted_type=predicted_type,
            confidence=confidence,
            strategy=strategy,
            reason=reason,
        )

    def _make_decision(self, threat, system, predicted_type, confidence,
                       threat_score, strategy, reason, timestep) -> DefenseDecision:
        self.resource_manager.consume(system.name, threat.threat_id, timestep)
        return DefenseDecision(
            threat_id=threat.threat_id,
            system_name=system.name,
            cost=system.cost,
            success_probability=system.success_probability,
            threat_score=threat_score,
            predicted_type=predicted_type,
            confidence=confidence,
            strategy=strategy,
            reason=reason,
        )

    def _naive(self, threat, predicted_type, confidence, threat_score, available, timestep) -> DefenseDecision:
        """Always choose the highest success probability system."""
        if not available:
            return self._no_system_decision(threat, predicted_type, confidence, threat_score,
                                             "naive", "no_available_system")
        best = max(available, key=lambda s: s.success_probability)
        return self._make_decision(threat, best, predicted_type, confidence,
                                   threat_score, "naive", "highest_success", timestep)

    def _rule_based(self, threat, predicted_type, confidence, threat_score, available, timestep) -> DefenseDecision:
        """
        Rule-based strategy:
        - ballistic → always use long-range if possible
        - high threat score → use at least medium range
        - low threat → use cheapest
        """
        if not available:
            return self._no_system_decision(threat, predicted_type, confidence, threat_score,
                                             "rule_based", "no_available_system")

        system = None

        if predicted_type == "ballistic_missile":
            # Prefer long-range
            lrm = next((s for s in available if s.name == "long_range_missile"), None)
            system = lrm or available[-1]  # fallback to strongest available
        elif threat_score >= 0.70:
            # High threat: at least medium-range
            candidates = [s for s in available if s.success_probability >= 0.80]
            system = candidates[0] if candidates else available[-1]
        else:
            # Low threat: cheapest option
            system = available[0]

        return self._make_decision(threat, system, predicted_type, confidence,
                                   threat_score, "rule_based", "rule_match", timestep)

    def _cost_optimized(self, threat, predicted_type, confidence, threat_score, available, timestep) -> DefenseDecision:
        """
        Cost-optimized strategy (default):
        - Determine minimum required success probability from threat score.
        - Among all systems meeting the threshold, pick the cheapest.
        - If confidence is low (uncertainty), raise the required threshold.
        - Fallback to safest if nothing qualifies.
        """
        if not available:
            return self._no_system_decision(threat, predicted_type, confidence, threat_score,
                                             "cost_optimized", "no_available_system")

        min_prob = _required_success_prob(threat_score)

        # Uncertainty bias: low confidence → require higher success probability
        if confidence < 0.60:
            min_prob = min(min_prob + 0.15, 0.95)

        # Filter systems meeting the threshold
        qualifying = [s for s in available if s.success_probability >= min_prob]

        if qualifying:
            # Cheapest qualifying system
            system = min(qualifying, key=lambda s: s.cost)
            reason = f"cost_opt_min_prob_{min_prob:.2f}"
        else:
            # No qualifying system → choose safest available
            system = max(available, key=lambda s: s.success_probability)
            reason = "fallback_safest"

        return self._make_decision(threat, system, predicted_type, confidence,
                                   threat_score, "cost_optimized", reason, timestep)

    def _rl_guided(self, threat, predicted_type, confidence, threat_score,
                   available, timestep, rl_action) -> DefenseDecision:
        """
        RL-guided strategy: use the RL agent's chosen action if valid;
        fall back to cost_optimized if the action is invalid or exhausted.
        """
        if rl_action is not None:
            system = next((s for s in available if s.name == rl_action), None)
            if system is not None:
                return self._make_decision(threat, system, predicted_type, confidence,
                                           threat_score, "rl_guided", "rl_action", timestep)
            else:
                logger.debug(f"RL action '{rl_action}' unavailable, falling back to cost_optimized")

        # Fallback
        return self._cost_optimized(threat, predicted_type, confidence, threat_score, available, timestep)

    def decide_batch(
        self,
        threats: List[Threat],
        predicted_types: List[str],
        confidences: List[float],
        threat_scores: List[float],
        timestep: int,
        rl_agent = None,
    ) -> List[DefenseDecision]:
        """Assign defense systems to a batch of threats."""
        decisions = []
        for threat, ptype, conf, score in zip(
            threats, predicted_types, confidences, threat_scores
        ):
            rl_act = None
            if rl_agent is not None:
                is_eval = getattr(rl_agent, 'is_eval', False)
                rl_act_raw = rl_agent.select_action(score, self.resource_manager.get_inventory_snapshot(), is_eval=is_eval)
                rl_act = None if rl_act_raw == "no_action" else rl_act_raw
            
            dec = self.decide(threat, ptype, conf, score, timestep, rl_act)
            decisions.append(dec)
        return decisions
