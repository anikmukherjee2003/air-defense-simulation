"""
simulation_env.py
Core simulation environment: manages timesteps, resolves intercepts,
tracks metrics, and serves as the RL environment interface.
"""

import numpy as np
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from threat_generator import Threat, ThreatGenerator
from feature_extractor import FeatureExtractor
from ml_classifier import ThreatClassifier
from threat_scoring import ThreatScoringEngine
from resource_manager import ResourceManager
from decision_engine import DecisionEngine, DefenseDecision

logger = logging.getLogger(__name__)

DEFENSE_SYSTEM_NAMES = [
    "long_range_missile",
    "medium_range_missile",
    "short_range_missile",
    "laser_system",
    "anti_aircraft_gun",
]


@dataclass
class StepResult:
    """Outcome of a single simulation timestep."""
    timestep: int
    threats: List[Threat]
    decisions: List[DefenseDecision]
    intercepts: List[bool]         # per-threat: True if intercepted
    cost: float
    missed_threats: int
    reward: float                  # for RL


@dataclass
class SimulationMetrics:
    """Accumulated metrics across a simulation run."""
    total_cost: float = 0.0
    total_intercepts: int = 0
    total_threats: int = 0
    missed_threats: int = 0
    step_results: List[StepResult] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        if self.total_threats == 0:
            return 0.0
        return self.total_intercepts / self.total_threats

    @property
    def cost_per_intercept(self) -> float:
        if self.total_intercepts == 0:
            return float("inf")
        return self.total_cost / self.total_intercepts


class SimulationEnv:
    """
    Full simulation environment for the air defense system.
    Can be used in standalone simulation mode or as an RL environment.
    """

    def __init__(
        self,
        classifier: ThreatClassifier,
        strategy: str = "cost_optimized",
        n_timesteps: int = 20,
        threats_per_step: Optional[int] = None,
        swarm_timestep: Optional[int] = None,
        seed: int = 42,
        intercept_value: float = 1_000_000,
        miss_penalty: float = 500_000,
    ):
        """
        Args:
            classifier: Pre-trained ThreatClassifier.
            strategy: Defense decision strategy.
            n_timesteps: Total simulation timesteps.
            threats_per_step: Fixed threats per step (random if None).
            swarm_timestep: Optional timestep at which a swarm attack occurs.
            seed: RNG seed.
            intercept_value: Reward value for each successful intercept.
            miss_penalty: Penalty for each missed threat.
        """
        self.classifier = classifier
        self.strategy = strategy
        self.n_timesteps = n_timesteps
        self.threats_per_step = threats_per_step
        self.swarm_timestep = swarm_timestep
        self.seed = seed
        self.intercept_value = intercept_value
        self.miss_penalty = miss_penalty

        self.feature_extractor = FeatureExtractor()
        self.scoring_engine = ThreatScoringEngine()
        self.threat_generator = ThreatGenerator(seed=seed)

        self._reset_state()

    def _reset_state(self):
        self.resource_manager = ResourceManager()
        self.decision_engine = DecisionEngine(self.resource_manager, self.strategy)
        self.metrics = SimulationMetrics()
        self.current_timestep = 0

    def reset(self) -> Dict:
        """Reset environment to initial state (RL interface)."""
        self._reset_state()
        return self._get_state()

    def _get_state(self) -> Dict:
        """Return current environment state as a dict (for RL agent)."""
        inventory = self.resource_manager.get_inventory_snapshot()
        return {
            "timestep": self.current_timestep,
            "inventory": inventory,
            "total_cost": self.metrics.total_cost,
            "success_rate": self.metrics.success_rate,
        }

    def _resolve_intercepts(
        self,
        decisions: List[DefenseDecision],
        rng: np.random.Generator,
    ) -> List[bool]:
        """
        Stochastically resolve each interception attempt.

        Returns:
            List of booleans: True = threat intercepted.
        """
        results = []
        for dec in decisions:
            if dec.system_name is None:
                results.append(False)
            else:
                intercepted = rng.random() < dec.success_probability
                results.append(bool(intercepted))
        return results

    def _compute_reward(self, decisions: List[DefenseDecision], intercepts: List[bool]) -> float:
        """Compute RL reward for a timestep."""
        total_cost = sum(d.cost for d in decisions if d.system_name)
        successful = sum(1 for i in intercepts if i)
        missed = sum(1 for i in intercepts if not i)
        reward = (successful * self.intercept_value) - total_cost - (missed * self.miss_penalty)
        return reward

    def step(self, rl_agent=None) -> StepResult:
        """
        Simulate one timestep.

        Args:
            rl_agent: Optional RL agent instance to make decisions dynamically.

        Returns:
            StepResult
        """
        seed_val = self.seed + self.current_timestep if self.seed is not None else None
        rng = np.random.default_rng(seed_val)

        # Generate threats
        if self.swarm_timestep is not None and self.current_timestep == self.swarm_timestep:
            n_swarm = int(rng.integers(10, 25))
            threats = self.threat_generator.generate_swarm(n_drones=n_swarm, timestep=self.current_timestep)
            logger.info(f"[t={self.current_timestep}] SWARM ATTACK: {len(threats)} drones")
        else:
            n_wave = int(rng.integers(1, 5))
            threats = self.threat_generator.generate_wave(n_threats=n_wave, timestep=self.current_timestep)

        # Feature extraction
        features_matrix = self.feature_extractor.extract_batch(threats)

        # ML Classification
        classifications = self.classifier.predict_batch(features_matrix)
        predicted_types = [c[0] for c in classifications]
        confidences = [c[1] for c in classifications]

        # Threat scoring
        threat_scores = self.scoring_engine.score_batch(threats, predicted_types, confidences)

        # Decision making
        decisions = self.decision_engine.decide_batch(
            threats, predicted_types, confidences, threat_scores,
            self.current_timestep, rl_agent
        )

        # Resolve intercepts
        intercepts = self._resolve_intercepts(decisions, rng)

        # Compute metrics
        step_cost = sum(d.cost for d in decisions if d.system_name)
        missed = sum(1 for i in intercepts if not i)
        reward = self._compute_reward(decisions, intercepts)

        self.metrics.total_cost += step_cost
        self.metrics.total_intercepts += sum(intercepts)
        self.metrics.total_threats += len(threats)
        self.metrics.missed_threats += missed

        result = StepResult(
            timestep=self.current_timestep,
            threats=threats,
            decisions=decisions,
            intercepts=intercepts,
            cost=step_cost,
            missed_threats=missed,
            reward=reward,
        )
        self.metrics.step_results.append(result)
        self.current_timestep += 1

        return result

    def run(self, rl_agent=None) -> SimulationMetrics:
        """
        Run the full simulation.

        Args:
            rl_agent: Optional RLAgent instance for RL-guided strategy.

        Returns:
            SimulationMetrics
        """
        self.reset()
        for t in range(self.n_timesteps):
            result = self.step(rl_agent)

            n_threats = len(result.threats)
            n_intercepts = sum(result.intercepts)
            logger.info(
                f"[t={t:03d}] threats={n_threats} | "
                f"intercepts={n_intercepts}/{n_threats} | "
                f"cost=${result.cost:,.0f} | "
                f"reward={result.reward:,.0f}"
            )

        return self.metrics
