"""
rl_agent.py
Q-learning based Reinforcement Learning agent for defense resource allocation.
State: (threat_score_bucket, inventory_level) → encoded as integer.
Action: one of the 5 defense system choices + "no_action".
"""

import numpy as np
import logging
import pickle
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

SYSTEM_NAMES = [
    "long_range_missile",
    "medium_range_missile",
    "short_range_missile",
    "laser_system",
    "anti_aircraft_gun",
    "no_action",
]

N_ACTIONS = len(SYSTEM_NAMES)

# State bucketing
THREAT_SCORE_BUCKETS = 5     # [0-0.2, 0.2-0.4, 0.4-0.6, 0.6-0.8, 0.8-1.0]
INVENTORY_BUCKETS = 16       # 4 bits (has_lrm, has_mrm, has_srm, has_laser)


def _bucket_threat_score(score: float) -> int:
    return min(int(score * THREAT_SCORE_BUCKETS), THREAT_SCORE_BUCKETS - 1)


def _bucket_inventory(inventory: Dict[str, int]) -> int:
    """Summarize full inventory as a discrete level."""
    h_lrm = inventory.get("long_range_missile", 0) != 0
    h_mrm = inventory.get("medium_range_missile", 0) != 0
    h_srm = inventory.get("short_range_missile", 0) != 0
    h_lsr = inventory.get("laser_system", 0) != 0
    return (h_lrm << 3) | (h_mrm << 2) | (h_srm << 1) | h_lsr


def _encode_state(threat_score: float, inventory: Dict[str, int]) -> Tuple[int, int]:
    """Encode continuous state into a discrete (score_bucket, inventory_bucket) pair."""
    return (_bucket_threat_score(threat_score), _bucket_inventory(inventory))


class QLearningAgent:
    """
    Tabular Q-learning agent for defense allocation.
    State = (threat_score_bucket, inventory_bucket)
    Action = index into SYSTEM_NAMES
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        discount: float = 0.9,
        epsilon: float = 0.3,
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.05,
        seed: int = 42,
    ):
        self.lr = learning_rate
        self.gamma = discount
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.rng = np.random.default_rng(seed)

        n_states = THREAT_SCORE_BUCKETS * INVENTORY_BUCKETS
        self.q_table = np.zeros((n_states, N_ACTIONS))
        self._episode_rewards: List[float] = []

    def _state_index(self, threat_score: float, inventory: Dict[str, int]) -> int:
        score_b, inv_b = _encode_state(threat_score, inventory)
        return score_b * INVENTORY_BUCKETS + inv_b

    def select_action(self, threat_score: float, inventory: Dict[str, int], is_eval: bool = False) -> str:
        """
        Epsilon-greedy action selection.

        Returns:
            System name string.
        """
        state_idx = self._state_index(threat_score, inventory)
        if not is_eval and self.rng.random() < self.epsilon:
            action_idx = int(self.rng.integers(0, N_ACTIONS))
        else:
            action_idx = int(np.argmax(self.q_table[state_idx]))
        return SYSTEM_NAMES[action_idx]

    def select_actions(self, state: Dict, n_threats: int = 3) -> List[Optional[str]]:
        """
        Select actions for a batch of threats.

        Args:
            state: Environment state dict (contains inventory and any threat info).
            n_threats: Number of threats to assign actions for.

        Returns:
            List of system name strings (or None for no_action).
        """
        inventory = state.get("inventory", {})
        # Use a uniform threat score estimate since we don't have per-threat info here
        avg_score = 0.5
        actions = []
        for _ in range(n_threats):
            action = self.select_action(avg_score, inventory)
            actions.append(None if action == "no_action" else action)
        return actions

    def update(
        self,
        threat_score: float,
        inventory: Dict[str, int],
        action: str,
        reward: float,
        next_threat_score: float,
        next_inventory: Dict[str, int],
    ):
        """Perform a Q-table update."""
        state_idx = self._state_index(threat_score, inventory)
        next_state_idx = self._state_index(next_threat_score, next_inventory)
        action_idx = SYSTEM_NAMES.index(action) if action in SYSTEM_NAMES else N_ACTIONS - 1

        best_next_q = float(np.max(self.q_table[next_state_idx]))
        current_q = self.q_table[state_idx, action_idx]
        td_target = reward + self.gamma * best_next_q
        self.q_table[state_idx, action_idx] += self.lr * (td_target - current_q)

    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def record_episode_reward(self, total_reward: float):
        self._episode_rewards.append(total_reward)

    def get_training_curve(self) -> List[float]:
        return list(self._episode_rewards)

    def save(self, path: str = "rl_agent.pkl"):
        with open(path, "wb") as f:
            pickle.dump({
                "q_table": self.q_table,
                "epsilon": self.epsilon,
                "lr": self.lr,
                "gamma": self.gamma,
            }, f)
        logger.info(f"RL agent saved to {path}")

    def load(self, path: str = "rl_agent.pkl"):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = data["q_table"]
        self.epsilon = data["epsilon"]
        self.lr = data["lr"]
        self.gamma = data["gamma"]
        logger.info(f"RL agent loaded from {path}")


class RLTrainer:
    """
    Trains the QLearningAgent against the SimulationEnv over many episodes.
    """

    def __init__(self, agent: QLearningAgent, env_factory, n_episodes: int = 100):
        """
        Args:
            agent: QLearningAgent instance.
            env_factory: Callable that returns a fresh SimulationEnv (strategy="rl_guided").
            n_episodes: Number of training episodes.
        """
        self.agent = agent
        self.env_factory = env_factory
        self.n_episodes = n_episodes

    def train(self, verbose: bool = True) -> List[float]:
        """
        Run training loop.

        Returns:
            List of total rewards per episode.
        """
        episode_rewards = []
        for ep in range(self.n_episodes):
            env = self.env_factory()
            state = env.reset()
            total_reward = 0.0

            for t in range(env.n_timesteps):
                inventory_before = env.resource_manager.get_inventory_snapshot()

                result = env.step(rl_agent=self.agent)
                next_state = env._get_state()
                inventory_after = next_state["inventory"]

                # Update Q-table for each threat in this step
                for dec, intercepted in zip(result.decisions, result.intercepts):
                    step_reward = (
                        env.intercept_value * int(intercepted)
                        - dec.cost
                        - (env.miss_penalty * int(not intercepted))
                    )
                    action_str = dec.system_name if dec.system_name else "no_action"
                    self.agent.update(
                        dec.threat_score, inventory_before,
                        action_str,
                        step_reward,
                        dec.threat_score, inventory_after,
                    )

                total_reward += result.reward
                state = next_state

            self.agent.decay_epsilon()
            self.agent.record_episode_reward(total_reward)
            episode_rewards.append(total_reward)

            if verbose and (ep % 10 == 0 or ep == self.n_episodes - 1):
                avg = np.mean(episode_rewards[-10:])
                print(f"  Episode {ep+1:4d}/{self.n_episodes} | "
                      f"reward={total_reward:,.0f} | "
                      f"avg10={avg:,.0f} | "
                      f"ε={self.agent.epsilon:.3f}")

        return episode_rewards
