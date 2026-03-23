"""
main.py
Entry point for the Cost-Aware Layered Air Defense Simulation System.

Usage:
    python main.py [--no-rl] [--timesteps N] [--seed N]
"""

import argparse
import logging
import os
import sys
import numpy as np

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("simulation.log"),
    ],
)
logger = logging.getLogger("main")


def banner():
    print("\n" + "=" * 65)
    print("   COST-AWARE LAYERED AIR DEFENSE SIMULATION SYSTEM")
    print("   Advanced AI + Reinforcement Learning Edition")
    print("=" * 65 + "\n")


def print_metrics(name: str, metrics):
    print(f"\n  [{name.upper()}]")
    print(f"    Total Cost:           ${metrics.total_cost:>15,.0f}")
    print(f"    Total Threats:        {metrics.total_threats:>15}")
    print(f"    Intercepted:          {metrics.total_intercepts:>15}")
    print(f"    Missed:               {metrics.missed_threats:>15}")
    print(f"    Success Rate:         {metrics.success_rate:>15.1%}")
    print(f"    Cost per Intercept:   ${metrics.cost_per_intercept:>15,.0f}")


def compute_efficiency_gain(baseline_metrics, optimized_metrics) -> dict:
    """Compute efficiency improvement of optimized over baseline."""
    cost_reduction = (baseline_metrics.total_cost - optimized_metrics.total_cost) / max(baseline_metrics.total_cost, 1)
    success_gain = optimized_metrics.success_rate - baseline_metrics.success_rate
    cpi_reduction = (baseline_metrics.cost_per_intercept - optimized_metrics.cost_per_intercept) / max(baseline_metrics.cost_per_intercept, 1)
    return {
        "cost_reduction_pct": cost_reduction * 100,
        "success_gain_pct": success_gain * 100,
        "cpi_reduction_pct": cpi_reduction * 100,
    }


def main():
    parser = argparse.ArgumentParser(description="Air Defense Simulation")
    parser.add_argument("--no-rl", action="store_true", help="Skip RL training")
    parser.add_argument("--timesteps", type=int, default=20, help="Simulation timesteps")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: random)")
    parser.add_argument("--rl-episodes", type=int, default=50, help="RL training episodes")
    parser.add_argument("--swarm-at", type=int, default=10, help="Timestep for swarm attack (default: 10)")
    parser.add_argument("--output-dir", type=str, default="output", help="Output directory for plots")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    banner()


    # Step 1: Train ML Classifier

    print("[ 1/5 ] Training ML threat classifier...")
    from ml_classifier import ThreatClassifier
    classifier = ThreatClassifier(model_type="random_forest")
    clf_metrics = classifier.train(n_samples_per_class=300, verbose=True)
    print(f"        Classifier accuracy: {clf_metrics['accuracy']:.3f}")

    # Step 2: Run Baseline Simulations

    from simulation_env import SimulationEnv

    # Ensure a shared seed is used across the comparison, even if randomly generated
    run_seed = args.seed if args.seed is not None else int(np.random.randint(0, 1000000))

    strategies = ["naive", "rule_based", "cost_optimized"]
    results = {}

    print("\n[ 2/5 ] Running strategy simulations...")
    for strat in strategies:
        print(f"        → {strat}...")
        env = SimulationEnv(
            classifier=classifier,
            strategy=strat,
            n_timesteps=args.timesteps,
            threats_per_step=3,
            swarm_timestep=args.swarm_at,
            seed=run_seed,
        )
        metrics = env.run()
        results[strat] = metrics

    # Step 3: RL Training (optional)

    if not args.no_rl:
        print(f"\n[ 3/5 ] Training RL agent ({args.rl_episodes} episodes)...")
        from rl_agent import QLearningAgent, RLTrainer

        rl_agent = QLearningAgent(
            learning_rate=0.15,
            discount=0.9,
            epsilon=0.5,
            epsilon_decay=0.97,
            min_epsilon=0.05,
            seed=run_seed,
        )

        def env_factory():
            return SimulationEnv(
                classifier=classifier,
                strategy="rl_guided",
                n_timesteps=args.timesteps,
                threats_per_step=3,
                swarm_timestep=args.swarm_at,
                seed=None,
            )

        trainer = RLTrainer(rl_agent, env_factory, n_episodes=args.rl_episodes)
        episode_rewards = trainer.train(verbose=True)

        # Evaluate trained RL agent
        print("\n        Evaluating trained RL agent...")
        eval_env = SimulationEnv(
            classifier=classifier,
            strategy="rl_guided",
            n_timesteps=args.timesteps,
            threats_per_step=3,
            swarm_timestep=args.swarm_at,
            seed=run_seed,
        )
        
        rl_agent.is_eval = True
        rl_metrics = eval_env.run(rl_agent=rl_agent)
        results["rl_guided"] = rl_metrics
    else:
        print("\n[ 3/5 ] Skipping RL training (--no-rl flag set).")
        episode_rewards = None


    # Step 4: Print Metrics Summary

    print("\n[ 4/5 ] Simulation Results Summary")
    print("=" * 65)
    for name, metrics in results.items():
        print_metrics(name, metrics)

    print("\n  Efficiency Gains (cost_optimized vs naive):")
    gain = compute_efficiency_gain(results["naive"], results["cost_optimized"])
    print(f"    Cost Reduction:       {gain['cost_reduction_pct']:>+.1f}%")
    print(f"    Success Rate Change:  {gain['success_gain_pct']:>+.1f}%")
    print(f"    Cost/Intercept Drop:  {gain['cpi_reduction_pct']:>+.1f}%")

    if "rl_guided" in results:
        print("\n  RL vs Cost-Optimized:")
        rl_gain = compute_efficiency_gain(results["cost_optimized"], results["rl_guided"])
        print(f"    Cost Change:          {rl_gain['cost_reduction_pct']:>+.1f}%")
        print(f"    Success Change:       {rl_gain['success_gain_pct']:>+.1f}%")

 
    print("\n[ 5/5 ] Generating visualizations...")
    from visualization import (
        plot_single_run,
        plot_strategy_comparison,
        plot_rl_training_curve,
        plot_threat_trajectories,
    )

    # Per-strategy dashboards
    for name, metrics in results.items():
        plot_single_run(
            metrics, name,
            save_path=os.path.join(args.output_dir, f"dashboard_{name}.png")
        )

    # Cross-strategy comparison
    plot_strategy_comparison(
        results,
        save_path=os.path.join(args.output_dir, "strategy_comparison.png")
    )

    # Threat trajectories for cost_optimized run
    plot_threat_trajectories(
        results["cost_optimized"],
        max_threats=15,
        save_path=os.path.join(args.output_dir, "trajectories.png")
    )

    # RL training curve
    if episode_rewards is not None:
        plot_rl_training_curve(
            episode_rewards,
            save_path=os.path.join(args.output_dir, "rl_training_curve.png")
        )

    print(f"\n  All plots saved to: ./{args.output_dir}/")
    print("\n✓ Simulation complete.\n")


if __name__ == "__main__":
    main()
