"""
mab_plot_utils.py
=================
Plotting functions specific to the Multi-Armed Bandit project.
All functions return (fig, ax/axes) for saving or display.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mtick
from scipy import stats

# ── Palette (consistent with AB project) ────────────────────────────────────
ALGO_COLORS = {
    "Classic A/B"      : "#378ADD",
    "Epsilon-Greedy"   : "#D85A30",
    "UCB1"             : "#7F77DD",
    "Thompson Sampling": "#1D9E75",
}
CTRL  = "#378ADD"
TRT   = "#1D9E75"
NEUT  = "#888780"
ALERT = "#D85A30"
PURP  = "#7F77DD"

plt.rcParams.update({
    "font.family"      : "DejaVu Sans",
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "axes.grid"        : True,
    "grid.alpha"       : 0.25,
    "grid.linestyle"   : "--",
    "figure.dpi"       : 130,
    "savefig.dpi"      : 150,
    "savefig.bbox"     : "tight",
})


# ── 1. Cumulative regret comparison ─────────────────────────────────────────

def plot_cumulative_regret(results: dict, title="Cumulative Regret by Algorithm"):
    """
    Line chart of cumulative regret over time for all algorithms.
    Lower is better.
    """
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, res in results.items():
        color = ALGO_COLORS.get(name, NEUT)
        ax.plot(res["cumulative_regret"], color=color, lw=2.2,
                label=f"{name}  (total={res['total_regret']:.1f})")

    ax.set_xlabel("Users served (steps)", fontsize=11)
    ax.set_ylabel("Cumulative regret", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    ax.legend(fontsize=9, title="Algorithm  (total regret)")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(
        lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    return fig, ax


# ── 2. Cumulative reward comparison ─────────────────────────────────────────

def plot_cumulative_reward(results: dict, title="Cumulative Reward (Clicks) by Algorithm"):
    """Line chart of cumulative rewards. Higher is better."""
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, res in results.items():
        color = ALGO_COLORS.get(name, NEUT)
        ax.plot(res["cumulative_rewards"], color=color, lw=2.2,
                label=f"{name}  (total={res['total_reward']:,})")

    ax.set_xlabel("Users served (steps)", fontsize=11)
    ax.set_ylabel("Cumulative clicks", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    ax.legend(fontsize=9, title="Algorithm  (total clicks)")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(
        lambda x, _: f"{int(x):,}"))
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(
        lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    return fig, ax


# ── 3. Arm allocation over time ──────────────────────────────────────────────

def plot_arm_allocation(results: dict, arm_names: list,
                        title="Arm Allocation Over Time"):
    """
    2×2 grid showing the rolling fraction of pulls on each arm per algorithm.
    """
    algos = list(results.keys())
    n_cols = 2
    n_rows = (len(algos) + 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(13, n_rows * 3.8), sharey=True)
    axes = axes.flatten()
    arm_colors = [CTRL, TRT, PURP, ALERT]
    window = 500

    for idx, (name, res) in enumerate(results.items()):
        ax   = axes[idx]
        arms = res["arms_chosen"]
        n    = len(arms)

        for k, aname in enumerate(arm_names):
            pulled = (arms == k).astype(float)
            roll   = np.convolve(pulled,
                                 np.ones(window)/window, mode='valid')
            x = np.arange(window//2, n - window//2)
            ax.plot(x, roll * 100,
                    color=arm_colors[k % len(arm_colors)],
                    lw=1.8, label=aname)

        ax.axhline(50, color=NEUT, ls='--', lw=1, alpha=0.6,
                   label="50 % baseline")
        ax.set_title(name, fontsize=11, color=ALGO_COLORS.get(name, NEUT),
                     fontweight='bold')
        ax.set_xlabel("Users served", fontsize=9)
        ax.set_ylabel("% traffic to arm", fontsize=9)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.legend(fontsize=8)
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(
            lambda x, _: f"{int(x):,}"))

    for idx in range(len(algos), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(title, fontsize=13, y=1.01)
    fig.tight_layout()
    return fig, axes


# ── 4. Final arm distribution bar chart ─────────────────────────────────────

def plot_final_arm_distribution(results: dict, arm_names: list,
                                 true_rates: np.ndarray,
                                 title="Final Traffic Allocation per Algorithm"):
    """
    Grouped bar chart: % traffic sent to each arm at end of simulation.
    """
    algos = list(results.keys())
    n     = len(algos)
    x     = np.arange(len(arm_names))
    w     = 0.18
    colors = [ALGO_COLORS.get(a, NEUT) for a in algos]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (name, res) in enumerate(results.items()):
        total  = res["arm_counts"].sum()
        fracs  = res["arm_counts"] / total * 100
        offset = (i - n/2 + 0.5) * w
        bars   = ax.bar(x + offset, fracs, width=w,
                        color=colors[i], alpha=0.85, label=name)

    # True rate annotations on x-axis
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{aname}\n(true CTR={r*100:.1f}%)"
         for aname, r in zip(arm_names, true_rates)],
        fontsize=9)
    ax.set_ylabel("% of total traffic", fontsize=10)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_title(title, fontsize=12, pad=10)
    ax.axhline(50, color=NEUT, ls='--', lw=1, alpha=0.7,
               label="50 % (Classic A/B baseline)")
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    return fig, ax


# ── 5. Monte Carlo regret with uncertainty bands ─────────────────────────────

def plot_mc_regret(mc_summary: dict,
                   title="Cumulative Regret — Monte Carlo Average (200 trials)"):
    """
    Mean ± 1 std band for cumulative regret across many simulation runs.
    """
    fig, ax = plt.subplots(figsize=(11, 5))
    n = len(next(iter(mc_summary.values()))["mean_regret"])
    x = np.arange(n)

    for name, data in mc_summary.items():
        color = ALGO_COLORS.get(name, NEUT)
        mean  = data["mean_regret"]
        std   = data["std_regret"]
        ax.plot(x, mean, color=color, lw=2.2,
                label=f"{name}  (μ={mean[-1]:.1f})")
        ax.fill_between(x, mean - std, mean + std,
                        color=color, alpha=0.12)

    ax.set_xlabel("Users served (steps)", fontsize=11)
    ax.set_ylabel("Cumulative regret", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    ax.legend(fontsize=9, title="Algorithm  (mean final regret)")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(
        lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    return fig, ax


# ── 6. Reward distribution boxplot ──────────────────────────────────────────

def plot_reward_distribution(mc_summary: dict,
                              title="Total Reward Distribution (200 Monte Carlo Trials)"):
    """
    Boxplot of total rewards achieved per algorithm across MC trials.
    """
    algos  = list(mc_summary.keys())
    data   = [mc_summary[a]["total_rewards"] for a in algos]
    colors = [ALGO_COLORS.get(a, NEUT) for a in algos]

    fig, ax = plt.subplots(figsize=(9, 5))
    bp = ax.boxplot(data, patch_artist=True, notch=True,
                    medianprops=dict(color='white', lw=2))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for element in ['whiskers','caps','fliers']:
        for item, color in zip(bp[element],
                               [c for c in colors for _ in range(2
                                if element != 'fliers' else 1)]):
            item.set_color(color)

    means = [np.mean(d) for d in data]
    ax.plot(range(1, len(algos)+1), means, 'D',
            color='#2C2C2A', ms=6, zorder=5, label='Mean')

    ax.set_xticklabels(algos, fontsize=10, rotation=15, ha='right')
    ax.set_ylabel("Total clicks in simulation", fontsize=10)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(
        lambda x, _: f"{int(x):,}"))
    ax.set_title(title, fontsize=12, pad=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig, ax


# ── 7. Thompson Sampling posterior evolution ─────────────────────────────────

def plot_thompson_posteriors(alphas: np.ndarray, betas: np.ndarray,
                              arm_names: list, true_rates: np.ndarray,
                              title="Thompson Sampling — Beta Posteriors at End of Simulation"):
    """
    Overlaid Beta posterior PDFs for each arm at the end of a TS run.
    Shows how the algorithm has learned the true rates.
    """
    theta = np.linspace(0, 0.20, 2000)
    arm_colors = [CTRL, TRT, PURP, ALERT]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k, (a, b, name, rate) in enumerate(
            zip(alphas, betas, arm_names, true_rates)):
        color = arm_colors[k % len(arm_colors)]
        pdf   = stats.beta.pdf(theta, a, b)
        ax.plot(theta*100, pdf/pdf.max(), color=color, lw=2.5,
                label=f"{name}  (true={rate*100:.1f}%, "
                      f"posterior mode≈{((a-1)/(a+b-2))*100:.1f}%)")
        ax.axvline(rate*100, color=color, lw=1, ls='--', alpha=0.5)

    ax.set_xlabel("CTR (%)", fontsize=11)
    ax.set_ylabel("Normalised posterior density", fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig, ax


# ── 8. UCB bounds snapshot ────────────────────────────────────────────────────

def plot_ucb_bounds(counts: np.ndarray, successes: np.ndarray,
                    arm_names: list, true_rates: np.ndarray,
                    c: float = 2.0,
                    title="UCB1 — Confidence Bounds at End of Simulation"):
    """
    Show empirical mean + UCB upper bound for each arm at end of UCB simulation.
    """
    rates    = np.where(counts > 0, successes/counts, 0.0)
    total    = counts.sum()
    ucb_vals = rates + c * np.sqrt(np.log(total) / np.maximum(counts, 1))

    x      = np.arange(len(arm_names))
    arm_colors = [CTRL, TRT, PURP, ALERT]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k in range(len(arm_names)):
        color = arm_colors[k % len(arm_colors)]
        ax.bar(k, rates[k]*100, width=0.45,
               color=color, alpha=0.75, label=f"{arm_names[k]}")
        ax.errorbar(k, rates[k]*100,
                    yerr=[(0,), ((ucb_vals[k] - rates[k])*100,)],
                    fmt='none', color=color,
                    capsize=6, capthick=2, lw=2)
        ax.plot(k, true_rates[k]*100, 'D',
                color='#2C2C2A', ms=7, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(arm_names, fontsize=10)
    ax.set_ylabel("CTR (%)", fontsize=10)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_title(title + f"\n(c={c}, error bar = UCB bonus, ◆ = true rate)",
                 fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig, ax


# ── 9. Explore-exploit trade-off ─────────────────────────────────────────────

def plot_explore_exploit(results: dict, optimal_arm: int,
                          title="% Pulls on Optimal Arm Over Time (Rolling 500-step window)"):
    """
    Rolling fraction of time each algorithm chooses the optimal arm.
    Shows how quickly each strategy converges to the best arm.
    """
    fig, ax = plt.subplots(figsize=(11, 5))
    window = 500

    for name, res in results.items():
        color   = ALGO_COLORS.get(name, NEUT)
        is_opt  = (res["arms_chosen"] == optimal_arm).astype(float)
        roll    = np.convolve(is_opt, np.ones(window)/window, mode='valid')
        x       = np.arange(window//2, len(is_opt) - window//2)
        pct_end = res["pct_optimal"] * 100
        ax.plot(x, roll*100, color=color, lw=2.0,
                label=f"{name}  ({pct_end:.1f}% overall)")

    ax.axhline(50, color=NEUT, ls='--', lw=1.2, alpha=0.7,
               label="50% (random baseline)")
    ax.axhline(100, color=NEUT, ls=':', lw=1, alpha=0.4,
               label="100% (oracle)")
    ax.set_xlabel("Users served (steps)", fontsize=11)
    ax.set_ylabel("% pulls on optimal arm", fontsize=11)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_title(title, fontsize=12, pad=10)
    ax.legend(fontsize=9, title="Algorithm  (overall % on optimal)")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(
        lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    return fig, ax


# ── 10. Epsilon decay curve ──────────────────────────────────────────────────

def plot_epsilon_decay(epsilon0: float = 0.10, decay: float = 0.999,
                        n_steps: int = 20000):
    """Visualise how epsilon anneals over the course of the simulation."""
    eps_vals = [max(epsilon0 * (decay**t), 0.01) for t in range(n_steps)]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(eps_vals, color=ALERT, lw=2.2)
    ax.axhline(0.01, color=NEUT, ls='--', lw=1.2, label='Floor (ε_min = 0.01)')
    ax.set_xlabel("Step (users served)", fontsize=11)
    ax.set_ylabel("ε (exploration probability)", fontsize=11)
    ax.set_title(f"Epsilon Decay  (ε₀={epsilon0}, decay={decay} per step)",
                 fontsize=12)
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(
        lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    return fig, ax


# ── 11. Summary comparison bar chart ────────────────────────────────────────

def plot_summary_comparison(results: dict, true_rates: np.ndarray,
                             title="Algorithm Performance Summary"):
    """
    Three-panel bar chart: total reward, total regret, % time on optimal arm.
    """
    algos  = list(results.keys())
    colors = [ALGO_COLORS.get(a, NEUT) for a in algos]
    x      = np.arange(len(algos))

    total_rewards  = [r["total_reward"]    for r in results.values()]
    total_regrets  = [r["total_regret"]    for r in results.values()]
    pct_optimals   = [r["pct_optimal"]*100 for r in results.values()]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    for ax, values, ylabel, fmt, higher_better in [
        (axes[0], total_rewards,  "Total clicks",         "{:,.0f}", True),
        (axes[1], total_regrets,  "Total regret",         "{:.1f}",  False),
        (axes[2], pct_optimals,   "% time on best arm",   "{:.1f}%", True),
    ]:
        bars = ax.bar(x, values, color=colors, alpha=0.85, zorder=3)
        best = max(values) if higher_better else min(values)
        for bar, val in zip(bars, values):
            is_best = (val == best)
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(values)*0.01,
                    fmt.format(val),
                    ha='center', fontsize=9,
                    fontweight='bold' if is_best else 'normal',
                    color=TRT if is_best else '#444441')
        ax.set_xticks(x)
        ax.set_xticklabels([a.replace(' ', '\n') for a in algos], fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(ylabel, fontsize=11)
        if "%" in ylabel:
            ax.yaxis.set_major_formatter(mtick.PercentFormatter())

    fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()
    return fig, axes


# ── 12. Regret rate (instantaneous) ─────────────────────────────────────────

def plot_instantaneous_regret(results: dict, window: int = 200,
                               title="Instantaneous Regret Rate (Rolling Average)"):
    """
    Rolling mean of per-step regret. Shows how quickly algorithms learn.
    """
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for name, res in results.items():
        color = ALGO_COLORS.get(name, NEUT)
        cum_r = res["cumulative_regret"]
        inst  = np.diff(cum_r, prepend=0)
        roll  = np.convolve(inst, np.ones(window)/window, mode='valid')
        x     = np.arange(window//2, len(inst) - window//2)
        ax.plot(x, roll, color=color, lw=2.0, label=name)

    ax.set_xlabel("Users served (steps)", fontsize=11)
    ax.set_ylabel("Regret per step (rolling avg)", fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(
        lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    return fig, ax
