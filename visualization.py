"""
visualization.py
Generates all analysis plots for the simulation results.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, List, Optional
from simulation_env import SimulationMetrics, StepResult


STRATEGY_COLORS = {
    "naive": "#e74c3c",
    "rule_based": "#f39c12",
    "cost_optimized": "#2ecc71",
    "rl_guided": "#3498db",
}

THREAT_COLORS = {
    "drone": "#9b59b6",
    "cruise_missile": "#e67e22",
    "ballistic_missile": "#c0392b",
    "fighter_jet": "#1abc9c",
}


def _step_costs(metrics: SimulationMetrics) -> List[float]:
    return [r.cost for r in metrics.step_results]


def _cumulative_costs(metrics: SimulationMetrics) -> List[float]:
    costs = _step_costs(metrics)
    return list(np.cumsum(costs))


def _step_success_rates(metrics: SimulationMetrics) -> List[float]:
    rates = []
    for r in metrics.step_results:
        n = len(r.intercepts)
        rates.append(sum(r.intercepts) / n if n else 0.0)
    return rates


def _threat_type_counts(metrics: SimulationMetrics) -> Dict[str, int]:
    counts = {}
    for r in metrics.step_results:
        for d in r.decisions:
            t = d.predicted_type
            counts[t] = counts.get(t, 0) + 1
    return counts


def _system_usage_counts(metrics: SimulationMetrics) -> Dict[str, int]:
    counts = {}
    for r in metrics.step_results:
        for d in r.decisions:
            s = d.system_name or "no_system"
            counts[s] = counts.get(s, 0) + 1
    return counts


def plot_single_run(metrics: SimulationMetrics, strategy: str,
                    save_path: Optional[str] = None):
    """
    Generate a 2x2 dashboard for a single strategy run.
    """
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f"Air Defense Simulation — Strategy: {strategy.upper()}", fontsize=14, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    timesteps = list(range(len(metrics.step_results)))

    # --- 1. Cumulative Cost ---
    ax1 = fig.add_subplot(gs[0, 0])
    cum_costs = _cumulative_costs(metrics)
    ax1.plot(timesteps, [c / 1e6 for c in cum_costs],
             color=STRATEGY_COLORS.get(strategy, "#555"), linewidth=2)
    ax1.fill_between(timesteps, [c / 1e6 for c in cum_costs], alpha=0.15,
                     color=STRATEGY_COLORS.get(strategy, "#555"))
    ax1.set_title("Cumulative Defense Cost")
    ax1.set_xlabel("Timestep")
    ax1.set_ylabel("Cost ($M)")
    ax1.grid(True, alpha=0.3)

    # --- 2. Per-Step Success Rate ---
    ax2 = fig.add_subplot(gs[0, 1])
    step_rates = _step_success_rates(metrics)
    ax2.bar(timesteps, step_rates, color=STRATEGY_COLORS.get(strategy, "#555"), alpha=0.75)
    ax2.axhline(metrics.success_rate, color="black", linestyle="--", linewidth=1.5,
                label=f"Overall: {metrics.success_rate:.1%}")
    ax2.set_ylim(0, 1.1)
    ax2.set_title("Per-Step Interception Success Rate")
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("Success Rate")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    # --- 3. Threat Type Distribution ---
    ax3 = fig.add_subplot(gs[1, 0])
    type_counts = _threat_type_counts(metrics)
    labels = list(type_counts.keys())
    values = list(type_counts.values())
    colors = [THREAT_COLORS.get(l, "#aaa") for l in labels]
    ax3.pie(values, labels=labels, colors=colors, autopct="%1.0f%%", startangle=140)
    ax3.set_title("Threat Type Distribution")

    # --- 4. Defense System Usage ---
    ax4 = fig.add_subplot(gs[1, 1])
    sys_counts = _system_usage_counts(metrics)
    s_labels = list(sys_counts.keys())
    s_values = list(sys_counts.values())
    ax4.barh(s_labels, s_values, color="#34495e", alpha=0.8)
    ax4.set_title("Defense System Usage")
    ax4.set_xlabel("Times Used")
    ax4.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"Plot saved: {save_path}")
    else:
        plt.show()


def plot_strategy_comparison(results: Dict[str, SimulationMetrics],
                              save_path: Optional[str] = None):
    """
    Compare multiple strategies side by side.
    """
    strategies = list(results.keys())
    n = len(strategies)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Strategy Comparison", fontsize=14, fontweight="bold")

    # --- Metric 1: Total Cost ---
    costs = [results[s].total_cost / 1e6 for s in strategies]
    bars1 = axes[0].bar(strategies, costs,
                        color=[STRATEGY_COLORS.get(s, "#aaa") for s in strategies], alpha=0.85)
    axes[0].set_title("Total Cost ($M)")
    axes[0].set_ylabel("Million $")
    axes[0].grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars1, costs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                     f"${val:.1f}M", ha="center", va="bottom", fontsize=9)

    # --- Metric 2: Success Rate ---
    rates = [results[s].success_rate for s in strategies]
    bars2 = axes[1].bar(strategies, [r * 100 for r in rates],
                        color=[STRATEGY_COLORS.get(s, "#aaa") for s in strategies], alpha=0.85)
    axes[1].set_title("Interception Success Rate (%)")
    axes[1].set_ylabel("Success (%)")
    axes[1].set_ylim(0, 110)
    axes[1].grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars2, rates):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f"{val:.1%}", ha="center", va="bottom", fontsize=9)

    # --- Metric 3: Cost per Interception ---
    cpi = [results[s].cost_per_intercept / 1e3 for s in strategies]
    bars3 = axes[2].bar(strategies, cpi,
                        color=[STRATEGY_COLORS.get(s, "#aaa") for s in strategies], alpha=0.85)
    axes[2].set_title("Cost per Interception ($K)")
    axes[2].set_ylabel("Thousand $")
    axes[2].grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars3, cpi):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f"${val:.0f}K", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"Comparison plot saved: {save_path}")
    else:
        plt.show()


def plot_rl_training_curve(episode_rewards: List[float], save_path: Optional[str] = None):
    """Plot RL agent training curve with smoothed reward."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(episode_rewards, alpha=0.4, color="#3498db", label="Episode Reward")

    window = min(10, len(episode_rewards))
    smoothed = np.convolve(episode_rewards, np.ones(window) / window, mode="valid")
    ax.plot(range(window - 1, len(episode_rewards)), smoothed,
            color="#e74c3c", linewidth=2, label=f"Smoothed (window={window})")

    ax.set_title("RL Agent Training Curve")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"RL curve saved: {save_path}")
    else:
        plt.show()


def plot_threat_trajectories(metrics: SimulationMetrics, max_threats: int = 10,
                              save_path: Optional[str] = None):
    """
    Plot 2D top-down view of threat trajectories for the first N threats.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_title("Threat Trajectories (Top-Down View)")
    ax.set_xlabel("X Distance to Target (m)")
    ax.set_ylabel("Y Offset (m)")
    ax.axvline(0, color="red", linewidth=2, linestyle="--", label="Target")

    count = 0
    for result in metrics.step_results:
        for threat, dec, intercepted in zip(result.threats, result.decisions, result.intercepts):
            if count >= max_threats:
                break
            if not threat.trajectory:
                continue
            xs = [p[0] for p in threat.trajectory]
            ys = [p[1] for p in threat.trajectory]
            color = THREAT_COLORS.get(threat.threat_type, "#555")
            linestyle = "-" if intercepted else "--"
            ax.plot(xs, ys, color=color, linestyle=linestyle, alpha=0.7, linewidth=1.5)
            ax.scatter(xs[0], ys[0], color=color, s=40, zorder=5)
            count += 1
        if count >= max_threats:
            break

    # Legend for threat types
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color=c, linewidth=2, label=t)
                       for t, c in THREAT_COLORS.items()]
    legend_elements.append(Line2D([0], [0], color="black", linewidth=1.5, linestyle="-", label="Intercepted"))
    legend_elements.append(Line2D([0], [0], color="black", linewidth=1.5, linestyle="--", label="Missed"))
    ax.legend(handles=legend_elements, loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"Trajectory plot saved: {save_path}")
    else:
        plt.show()
