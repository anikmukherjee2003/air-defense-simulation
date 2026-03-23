"""
threat_generator.py
Generates realistic aerial threat objects with trajectory simulation.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import uuid


THREAT_PROFILES = {
    "drone": {
        "speed_range": (30, 120),
        "altitude_range": (50, 500),
        "radar_cross_section": (0.01, 0.1),
        "maneuverability": (0.6, 1.0),
        "initial_distance_range": (2000, 8000),
    },
    "cruise_missile": {
        "speed_range": (200, 700),
        "altitude_range": (50, 200),
        "radar_cross_section": (0.1, 0.5),
        "maneuverability": (0.2, 0.5),
        "initial_distance_range": (5000, 15000),
    },
    "ballistic_missile": {
        "speed_range": (1500, 4000),
        "altitude_range": (5000, 30000),
        "radar_cross_section": (0.3, 1.0),
        "maneuverability": (0.0, 0.1),
        "initial_distance_range": (15000, 40000),
    },
    "fighter_jet": {
        "speed_range": (300, 700),
        "altitude_range": (1000, 12000),
        "radar_cross_section": (1.0, 5.0),
        "maneuverability": (0.3, 0.7),
        "initial_distance_range": (8000, 25000),
    },
}


@dataclass
class Threat:
    """Represents a single aerial threat entity."""
    threat_id: str
    threat_type: str
    speed: float
    altitude: float
    distance: float
    radar_cross_section: float
    maneuverability: float
    trajectory: List[Tuple[float, float, float]] = field(default_factory=list)
    active: bool = True
    timestep_created: int = 0

    def __repr__(self):
        return (f"Threat({self.threat_id[:8]}, type={self.threat_type}, "
                f"speed={self.speed:.1f}m/s, alt={self.altitude:.0f}m, "
                f"dist={self.distance:.0f}m)")


class ThreatGenerator:
    """
    Generates and simulates realistic aerial threats including swarm scenarios.
    Trajectory: list of (x, y, z) positions over time (target is at origin).
    """

    def __init__(self, dt: float = 1.0, seed: Optional[int] = None):
        self.dt = dt
        self.rng = np.random.default_rng(seed)

    def _sample_profile(self, threat_type: str) -> dict:
        profile = THREAT_PROFILES[threat_type]
        return {
            "speed": float(self.rng.uniform(*profile["speed_range"])),
            "altitude": float(self.rng.uniform(*profile["altitude_range"])),
            "radar_cross_section": float(self.rng.uniform(*profile["radar_cross_section"])),
            "maneuverability": float(self.rng.uniform(*profile["maneuverability"])),
            "distance": float(self.rng.uniform(*profile["initial_distance_range"])),
        }

    def generate_trajectory(self, threat: Threat, n_steps: int = 30) -> List[Tuple[float, float, float]]:
        """Simulate a time-series trajectory toward target with maneuverability noise."""
        traj = []
        x = float(threat.distance)
        y = float(self.rng.uniform(-500, 500))
        z = float(threat.altitude)

        for _ in range(n_steps):
            noise_x = float(self.rng.normal(0, threat.maneuverability * 20))
            noise_y = float(self.rng.normal(0, threat.maneuverability * 30))
            noise_z = float(self.rng.normal(0, threat.maneuverability * 15))

            dx = -threat.speed * self.dt + noise_x
            dy = noise_y
            dz = (-z / max(x, 1)) * threat.speed * self.dt * 0.1 + noise_z

            x = max(0.0, x + dx)
            y = y + dy
            z = max(0.0, z + dz)
            traj.append((x, y, z))

            if x <= 0:
                break

        return traj

    def generate_threat(self, threat_type: Optional[str] = None, timestep: int = 0) -> Threat:
        """Generate a single threat of given type (random if None)."""
        if threat_type is None:
            threat_type = str(self.rng.choice(list(THREAT_PROFILES.keys())))

        params = self._sample_profile(threat_type)
        threat = Threat(
            threat_id=str(uuid.uuid4()),
            threat_type=threat_type,
            timestep_created=timestep,
            **params,
        )
        threat.trajectory = self.generate_trajectory(threat)
        return threat

    def generate_wave(self, n_threats: Optional[int] = None, timestep: int = 0,
                      swarm: bool = False) -> List[Threat]:
        """Generate a wave of threats. Swarm mode generates many drones."""
        if n_threats is None:
            n_threats = int(self.rng.integers(1, 6))

        threats = []
        for _ in range(n_threats):
            t_type = "drone" if swarm else None
            threats.append(self.generate_threat(t_type, timestep))
        return threats

    def generate_swarm(self, n_drones: int = 20, timestep: int = 0) -> List[Threat]:
        """Generate a large coordinated drone swarm."""
        return self.generate_wave(n_threats=n_drones, timestep=timestep, swarm=True)
