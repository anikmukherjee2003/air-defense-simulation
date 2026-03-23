# Cost-Aware Layered Air Defense Simulation System

A production-quality AI simulation system for multi-threat aerial defense with ML classification, dynamic scoring, and Reinforcement Learning.

---

## Architecture

```
air_defense/
├── threat_generator.py   # Simulates drones, cruise missiles, ballistic missiles, jets
├── feature_extractor.py  # Extracts 10-dim feature vectors from threat trajectories
├── ml_classifier.py      # RandomForest classifier (auto-trains on synthetic data)
├── threat_scoring.py     # Dynamic severity score ∈ [0,1] per threat
├── resource_manager.py   # Inventory management for 5 layered defense systems
├── decision_engine.py    # 4 strategies: naive, rule_based, cost_optimized, rl_guided
├── simulation_env.py     # Full simulation loop + RL environment interface
├── rl_agent.py           # Q-learning agent + trainer
├── visualization.py      # All matplotlib plots
├── main.py               # Entry point
└── requirements.txt
```

## Defense Layers

| System               | Cost ($)  | P(success) | Range (m)  | Inventory |
|----------------------|-----------|------------|------------|-----------|
| long_range_missile   | 500,000   | 95%        | 200,000    | 5         |
| medium_range_missile | 150,000   | 85%        | 80,000     | 10        |
| short_range_missile  | 50,000    | 78%        | 30,000     | 20        |
| laser_system         | 10,000    | 70%        | 10,000     | 50        |
| anti_aircraft_gun    | 1,000     | 50%        | 5,000      | ∞         |

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

## Options

```
--no-rl           Skip RL training
--timesteps N     Number of simulation timesteps (default: 20)
--seed N          Random seed (default: 42)
--rl-episodes N   RL training episodes (default: 50)
--swarm-at N      Timestep to trigger swarm attack (default: 10)
--output-dir DIR  Output folder for plots (default: output/)
```

## Outputs

- `output/dashboard_{strategy}.png` — per-strategy dashboard
- `output/strategy_comparison.png` — side-by-side comparison
- `output/trajectories.png` — threat path visualization
- `output/rl_training_curve.png` — RL learning curve
- `simulation.log` — structured run log
