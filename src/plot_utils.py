"""
plot_utils.py
-------------
Publication-quality plotting functions for the email A/B test project.
Every function accepts the minimum necessary arguments, applies a consistent
house style, and returns a (fig, axes) tuple so the caller can save or show.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mtick
from scipy import stats

# ── House style ──────────────────────────────────────────────────────────────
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


# ── 1. CTR bar chart ─────────────────────────────────────────────────────────

def plot_ctr_comparison(p_ctrl, p_trt, ci_ctrl=None, ci_trt=None,
                         labels=("Control\n(Generic)", "Treatment\n(Personalized)"),
                         title="Click-Through Rate by Variant"):
    """Bar chart with optional 95 % error bars and lift annotation."""
    fig, ax = plt.subplots(figsize=(7, 4.8))
    x      = [0, 1]
    rates  = [p_ctrl*100, p_trt*100]
    colors = [CTRL, TRT]
    bars   = ax.bar(x, rates, width=0.45, color=colors, alpha=0.88, zorder=3)

    if ci_ctrl and ci_trt:
        err = [[p_ctrl*100 - ci_ctrl[0]*100, p_trt*100 - ci_trt[0]*100],
               [ci_ctrl[1]*100 - p_ctrl*100, ci_trt[1]*100 - p_trt*100]]
        ax.errorbar(x, rates, yerr=err,
                    fmt="none", color="#2C2C2A",
                    capsize=5, capthick=1.5, linewidth=1.5, zorder=4)

    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.1,
                f"{rate:.2f}%", ha="center", va="bottom",
                fontsize=12, fontweight="bold")

    lift = (p_trt - p_ctrl)*100
    ax.annotate(f"+{lift:.2f} pp lift",
                xy=(1, p_trt*100),
                xytext=(1.38, (p_ctrl + p_trt)/2*100),
                arrowprops=dict(arrowstyle="->", color=ALERT, lw=1.5),
                fontsize=10, color=ALERT, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Click-through rate (%)", fontsize=11)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax.set_ylim(0, max(rates)*1.4)
    ax.set_title(title, fontsize=13, pad=12)
    fig.tight_layout()
    return fig, ax


# ── 2. Confidence interval plot ──────────────────────────────────────────────

def plot_confidence_interval(diff, ci_lo, ci_hi, alpha=0.05,
                              title="95 % Confidence Interval — Absolute CTR Lift"):
    """Horizontal CI plot for the difference in proportions."""
    fig, ax = plt.subplots(figsize=(9, 3))
    color = TRT if ci_lo > 0 else (ALERT if ci_hi < 0 else NEUT)

    ax.barh(0, (ci_hi - ci_lo)*100, left=ci_lo*100,
            height=0.30, color=color, alpha=0.22, zorder=2)
    ax.plot([ci_lo*100, ci_hi*100], [0, 0],
            color=color, linewidth=3.5, zorder=3, solid_capstyle="round")
    ax.plot(diff*100, 0, "o", ms=11, color=color, zorder=5)
    ax.plot(ci_lo*100, 0, "|", ms=18, mew=2, color=color, zorder=4)
    ax.plot(ci_hi*100, 0, "|", ms=18, mew=2, color=color, zorder=4)

    ax.axvline(0, color="#A32D2D", lw=1.3, ls="--", label="No effect (H₀)")

    for val, label in [(ci_lo*100, f"{ci_lo*100:.2f} pp"),
                       (diff*100,  f"Δ = {diff*100:.2f} pp"),
                       (ci_hi*100, f"{ci_hi*100:.2f} pp")]:
        yoff = 0.22 if label.startswith("Δ") else 0.20
        ax.text(val, yoff, label, ha="center", fontsize=9,
                color="#444441", fontweight="bold" if label.startswith("Δ") else "normal")

    ax.set_yticks([])
    ax.set_xlabel("Absolute CTR lift (percentage points)", fontsize=10)
    ax.set_title(title, fontsize=12, pad=10)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    return fig, ax


# ── 3. Funnel chart ──────────────────────────────────────────────────────────

def plot_funnel(sent_c, opened_c, clicked_c,
                sent_t, opened_t, clicked_t):
    """Side-by-side conversion funnels."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, sent, opened, clicked, color, label in [
        (axes[0], sent_c, opened_c, clicked_c, CTRL, "Control (Generic)"),
        (axes[1], sent_t, opened_t, clicked_t, TRT,  "Treatment (Personalized)"),
    ]:
        stages = ["Sent", "Opened", "Clicked"]
        vals   = [sent, opened, clicked]
        rates  = [1.0, opened/sent, clicked/sent]
        alphas = [0.35, 0.60, 0.90]

        for i, (s, v, r, a) in enumerate(zip(stages[::-1], vals[::-1],
                                              rates[::-1], alphas[::-1])):
            ax.barh(i, r*100, color=color, alpha=a, height=0.5, zorder=3)
            ax.text(r*100 + 0.5, i, f"{v:,}  ({r*100:.1f}%)",
                    va="center", fontsize=9)

        ax.set_yticks(range(3))
        ax.set_yticklabels(stages[::-1], fontsize=10)
        ax.set_xlim(0, 115)
        ax.set_xlabel("Conversion rate (%)", fontsize=10)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter())
        ax.set_title(label, fontsize=11, color=color, fontweight="bold")

    fig.suptitle("Email Conversion Funnel", fontsize=13, y=1.02)
    fig.tight_layout()
    return fig, axes


# ── 4. Null distribution ─────────────────────────────────────────────────────

def plot_null_distribution(z_stat, alpha=0.05,
                            title="Null Distribution — Two-Tailed Z-Test"):
    """Standard normal with rejection regions and observed z marked."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.linspace(-5, 5, 600)
    y = stats.norm.pdf(x)

    ax.plot(x, y, color="#2C2C2A", lw=2)
    z_crit = stats.norm.ppf(1 - alpha/2)

    ax.fill_between(x, y, where=(x <= -z_crit), color=ALERT, alpha=0.25,
                    label=f"Rejection region (α/2 = {alpha/2})")
    ax.fill_between(x, y, where=(x >=  z_crit), color=ALERT, alpha=0.25)
    ax.axvline(-z_crit, color=ALERT, ls="--", lw=1.2)
    ax.axvline( z_crit, color=ALERT, ls="--", lw=1.2,
                label=f"Critical z = ±{z_crit:.2f}")
    ax.axvline(z_stat, color=TRT, lw=2.2,
               label=f"Observed z = {z_stat:.3f}")

    # Shade p-value area
    ax.fill_between(x, y, where=(x >= abs(z_stat)), color=TRT, alpha=0.15)
    ax.fill_between(x, y, where=(x <= -abs(z_stat)), color=TRT, alpha=0.15)

    p_val = 2*(1 - stats.norm.cdf(abs(z_stat)))
    ax.annotate(f"p = {p_val:.5f}",
                xy=(z_stat, stats.norm.pdf(z_stat)),
                xytext=(z_stat + 0.3, stats.norm.pdf(z_stat) + 0.03),
                arrowprops=dict(arrowstyle="->", color=TRT),
                fontsize=9, color=TRT)

    ax.set_xlabel("Z-score", fontsize=11)
    ax.set_ylabel("Probability density", fontsize=11)
    ax.set_title(title, fontsize=12, pad=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig, ax


# ── 5. Power curves ──────────────────────────────────────────────────────────

def plot_power_curve(baseline_rate=0.065, alpha=0.05):
    """Power vs n for several MDEs."""
    from statsmodels.stats.power import NormalIndPower
    from statsmodels.stats.proportion import proportion_effectsize

    analysis = NormalIndPower()
    n_range  = np.arange(200, 25001, 100)
    mdes     = [0.01, 0.015, 0.02, 0.03, 0.05]
    colors_  = [PURP, CTRL, TRT, "#EF9F27", ALERT]

    fig, ax = plt.subplots(figsize=(9, 5))
    for mde, color in zip(mdes, colors_):
        h   = proportion_effectsize(baseline_rate + mde, baseline_rate)
        pws = [min(analysis.solve_power(
                   effect_size=h, nobs1=n, alpha=alpha, ratio=1.0), 1.0)*100
               for n in n_range]
        ax.plot(n_range, pws, color=color, lw=2,
                label=f"MDE = {mde*100:.0f} pp")

    ax.axhline(80, color=NEUT, ls="--", lw=1.4, label="80 % threshold")
    ax.set_xlabel("Sample size per group", fontsize=11)
    ax.set_ylabel("Statistical power (%)", fontsize=11)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_ylim(0, 105)
    ax.set_title(f"Power Curves  (baseline CTR = {baseline_rate*100:.1f} %, α = {alpha})",
                 fontsize=12)
    ax.legend(fontsize=9, title="Min detectable effect")
    fig.tight_layout()
    return fig, ax


# ── 6. Segmentation lift bars ────────────────────────────────────────────────

def plot_segmentation_lifts(seg_df, title="CTR Lift by Segment (pp)"):
    """Horizontal bar chart of per-segment lifts, significant ones highlighted."""
    if seg_df.empty:
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.text(0.5, 0.5, "No segments to display",
                ha="center", transform=ax.transAxes)
        return fig, ax

    df = seg_df.copy().sort_values("lift_pp")
    colors = [TRT if s else NEUT for s in df["significant"]]

    fig, ax = plt.subplots(figsize=(8, max(3.5, len(df)*0.48 + 1.5)))
    bars = ax.barh(df["value"].astype(str), df["lift_pp"],
                   color=colors, alpha=0.85, zorder=3)

    for bar, sig, p in zip(bars, df["significant"], df["p_adjusted"]):
        x = bar.get_width()
        xoff = 0.05 if x >= 0 else -0.05
        ha   = "left" if x >= 0 else "right"
        label = f"★ p_adj={p:.4f}" if sig else f"p_adj={p:.4f}"
        ax.text(x + xoff, bar.get_y() + bar.get_height()/2,
                label, va="center", ha=ha, fontsize=8,
                color=TRT if sig else NEUT)

    ax.axvline(0, color=ALERT, ls="--", lw=1.1)
    ax.set_xlabel("CTR lift (percentage points)", fontsize=10)
    ax.set_title(title, fontsize=12, pad=10)

    patches = [
        mpatches.Patch(color=TRT,  alpha=0.85, label="Significant (adj. p < 0.05)"),
        mpatches.Patch(color=NEUT, alpha=0.85, label="Not significant"),
    ]
    ax.legend(handles=patches, fontsize=9)
    fig.tight_layout()
    return fig, ax


# ── 7. Grouped CTR bars by segment ───────────────────────────────────────────

def plot_ctr_by_segment(df, segment_col, group_col="email_version",
                         outcome_col="clicked", max_cats=10, title=None):
    """Grouped bar chart: CTR by segment × variant."""
    pivot = (df.groupby([segment_col, group_col])[outcome_col]
               .mean().unstack(group_col).dropna()
               .head(max_cats))

    fig, ax = plt.subplots(figsize=(max(7, len(pivot)*1.3), 4.8))
    x = np.arange(len(pivot))
    w = 0.38

    ax.bar(x - w/2, pivot.get("generic", 0)*100,
           width=w, color=CTRL, alpha=0.85, label="Control (generic)", zorder=3)
    ax.bar(x + w/2, pivot.get("personalized", 0)*100,
           width=w, color=TRT,  alpha=0.85, label="Treatment (personalized)", zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("CTR (%)", fontsize=10)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_title(title or f"CTR by {segment_col}", fontsize=12)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig, ax


# ── 8. HTE bar chart ─────────────────────────────────────────────────────────

def plot_hte(lift_series, xlabel, title):
    """Bar chart of treatment effect heterogeneity across an ordered factor."""
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [TRT if v >= 0 else ALERT for v in lift_series.values]
    bars = ax.bar(lift_series.index.astype(str), lift_series.values,
                  color=colors, alpha=0.85, zorder=3)
    for bar, val in zip(bars, lift_series.values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + (0.04 if val >= 0 else -0.12),
                f"{val:.2f} pp", ha="center", fontsize=9)
    ax.axhline(0, color="#2C2C2A", lw=1, ls="--")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("CTR lift (pp)", fontsize=10)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    return fig, ax
