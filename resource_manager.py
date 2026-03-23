"""
resource_manager.py
Manages the inventory of defensive weapon systems with constraint enforcement.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class DefenseSystem:
    """
    Represents a single defensive weapon system layer.

    Attributes:
        name: Unique identifier string.
        cost: Cost in abstract units per use.
        success_probability: Base probability of successful interception.
        valid_target_types: Set of threat types this system can engage.
        max_range: Maximum engagement range in meters.
        inventory: Available units (-1 = unlimited).
    """
    name: str
    cost: float
    success_probability: float
    valid_target_types: Set[str]
    max_range: float
    inventory: int = -1   # -1 = unlimited

    def is_available(self) -> bool:
        """Returns True if this system has remaining inventory."""
        return self.inventory == -1 or self.inventory > 0

    def consume(self) -> bool:
        """
        Attempt to consume one unit of this system.

        Returns:
            True if consumption was successful, False if exhausted.
        """
        if self.inventory == -1:
            return True
        if self.inventory > 0:
            self.inventory -= 1
            return True
        return False

    def can_engage(self, threat_type: str, threat_distance: float) -> bool:
        """Returns True if this system can engage the given threat."""
        return (
            self.is_available()
            and threat_type in self.valid_target_types
            and threat_distance <= self.max_range
        )

    def __repr__(self):
        inv = "∞" if self.inventory == -1 else str(self.inventory)
        return (f"DefenseSystem({self.name}, cost={self.cost}, "
                f"p_success={self.success_probability:.2f}, inv={inv})")


class ResourceManager:
    """
    Manages the full defense arsenal: tracks inventory, enforces constraints,
    and provides fallback logic when preferred systems are exhausted.
    """

    def __init__(self):
        self.systems: Dict[str, DefenseSystem] = {}
        self._usage_log: List[Dict] = []
        self._initialize_default_arsenal()

    def _initialize_default_arsenal(self):
        """
        Configure default layered defense systems.
        Each layer is distinct in cost, capability, and targeting.
        """
        default_systems = [
            DefenseSystem(
                name="long_range_missile",
                cost=500_000,
                success_probability=0.95,
                valid_target_types={"ballistic_missile", "cruise_missile", "fighter_jet", "drone"},
                max_range=200_000,
                inventory=-1,
            ),
            DefenseSystem(
                name="medium_range_missile",
                cost=150_000,
                success_probability=0.85,
                valid_target_types={"cruise_missile", "fighter_jet", "drone"},
                max_range=80_000,
                inventory=-1,
            ),
            DefenseSystem(
                name="short_range_missile",
                cost=50_000,
                success_probability=0.78,
                valid_target_types={"cruise_missile", "fighter_jet", "drone"},
                max_range=30_000,
                inventory=-1,
            ),
            DefenseSystem(
                name="laser_system",
                cost=10_000,
                success_probability=0.70,
                valid_target_types={"drone", "cruise_missile"},
                max_range=10_000,
                inventory=-1,
            ),
            DefenseSystem(
                name="anti_aircraft_gun",
                cost=1_000,
                success_probability=0.50,
                valid_target_types={"drone", "fighter_jet"},
                max_range=5_000,
                inventory=-1,  # unlimited
            ),
        ]
        for system in default_systems:
            self.systems[system.name] = system

    def get_available_systems(self, threat_type: str, threat_distance: float) -> List[DefenseSystem]:
        """
        Return all defense systems that can currently engage this threat.

        Args:
            threat_type: Predicted or actual threat type string.
            threat_distance: Current threat distance in meters.

        Returns:
            List of eligible DefenseSystem objects, sorted by cost ascending.
        """
        eligible = [
            s for s in self.systems.values()
            if s.can_engage(threat_type, threat_distance)
        ]
        return sorted(eligible, key=lambda s: s.cost)

    def consume(self, system_name: str, threat_id: str, timestep: int) -> bool:
        """
        Consume one unit of the named defense system and log the usage.

        Returns:
            True if successful, False if exhausted.
        """
        system = self.systems.get(system_name)
        if system is None:
            logger.warning(f"Unknown defense system: {system_name}")
            return False

        success = system.consume()
        if success:
            self._usage_log.append({
                "timestep": timestep,
                "system": system_name,
                "threat_id": threat_id,
                "cost": system.cost,
            })
            logger.debug(f"Consumed {system_name} for threat {threat_id[:8]}")
        else:
            logger.warning(f"System {system_name} is exhausted for threat {threat_id[:8]}")
        return success

    def get_inventory_snapshot(self) -> Dict[str, int]:
        """Return current inventory counts per system."""
        return {
            name: (s.inventory if s.inventory != -1 else -1)
            for name, s in self.systems.items()
        }

    def get_total_cost(self) -> float:
        """Return total cost expended so far."""
        return sum(entry["cost"] for entry in self._usage_log)

    def get_usage_log(self) -> List[Dict]:
        """Return a copy of the usage log."""
        return list(self._usage_log)

    def reset(self):
        """Reset inventory and usage log to initial state."""
        self._usage_log.clear()
        self._initialize_default_arsenal()
