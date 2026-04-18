"""
stats_utils.py
--------------
Reusable statistical functions for A/B testing.
Every function returns a plain dict so results are easy to log, display, or pass downstream.
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_effectsize
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.multitest import multipletests


# ── Sample size & power ──────────────────────────────────────────────────────

def required_sample_size(baseline_rate, mde, alpha=0.05, power=0.80,
                          alternative="two-sided"):
    """
    Minimum sample size per group via Cohen's h (arcsine-transformed effect size).

    Parameters
    ----------
    baseline_rate : float  — control conversion rate, e.g. 0.065
    mde           : float  — minimum detectable effect (absolute), e.g. 0.02
    alpha         : float  — Type I error rate (default 0.05)
    power         : float  — desired power, 1 - Type II error (default 0.80)
    alternative   : str    — 'two-sided' | 'larger' | 'smaller'

    Returns
    -------
    dict
    """
    p2 = baseline_rate + mde
    h  = proportion_effectsize(p2, baseline_rate)
    n  = NormalIndPower().solve_power(
            effect_size=h, alpha=alpha, power=power, alternative=alternative)
    return {
        "baseline_rate" : baseline_rate,
        "treatment_rate": round(p2, 6),
        "mde_absolute"  : mde,
        "cohens_h"      : round(h, 6),
        "alpha"         : alpha,
        "power"         : power,
        "n_per_group"   : int(np.ceil(n)),
        "n_total"       : int(np.ceil(n)) * 2,
    }


def achieved_power(p_ctrl, p_trt, n_ctrl, n_trt, alpha=0.05):
    """Post-hoc (achieved) power given actual sample sizes and observed rates."""
    h    = proportion_effectsize(p_trt, p_ctrl)
    n_eff = 2 / (1/n_ctrl + 1/n_trt)          # harmonic mean for unequal n
    pwr  = NormalIndPower().solve_power(
               effect_size=h, nobs1=n_eff, alpha=alpha, ratio=1.0)
    return round(float(pwr), 6)


# ── Sample Ratio Mismatch ────────────────────────────────────────────────────

def check_srm(counts, alpha=0.05):
    """
    Chi-square goodness-of-fit test for equal group sizes.

    Parameters
    ----------
    counts : dict  — {group_name: n}

    Returns
    -------
    dict
    """
    observed = list(counts.values())
    total    = sum(observed)
    expected = [total / len(observed)] * len(observed)
    chi2, p  = stats.chisquare(observed, f_exp=expected)
    srm      = p < alpha
    return {
        "counts"      : counts,
        "chi2"        : round(chi2, 6),
        "p_value"     : round(p, 6),
        "srm_detected": srm,
        "verdict"     : "⚠ SRM DETECTED — do not proceed" if srm
                        else "✓ No SRM — randomisation OK",
    }


# ── Two-proportion z-test ────────────────────────────────────────────────────

def two_proportion_ztest(n_ctrl, x_ctrl, n_trt, x_trt,
                          alpha=0.05, alternative="two-sided"):
    """
    Two-proportion z-test with 95 % CI on the difference and Cohen's h.

    Parameters
    ----------
    n_ctrl, x_ctrl : int — size and successes in control group
    n_trt,  x_trt  : int — size and successes in treatment group

    Returns
    -------
    dict
    """
    p_ctrl = x_ctrl / n_ctrl
    p_trt  = x_trt  / n_trt
    diff   = p_trt - p_ctrl

    z_stat, p_value = proportions_ztest(
        np.array([x_trt, x_ctrl]),
        np.array([n_trt, n_ctrl]),
        alternative=alternative
    )

    z_crit = stats.norm.ppf(1 - alpha / 2)
    se     = np.sqrt(p_ctrl*(1-p_ctrl)/n_ctrl + p_trt*(1-p_trt)/n_trt)
    ci_lo, ci_hi = diff - z_crit*se, diff + z_crit*se

    h = proportion_effectsize(p_trt, p_ctrl)

    return {
        "n_ctrl"          : n_ctrl,
        "n_trt"           : n_trt,
        "x_ctrl"          : x_ctrl,
        "x_trt"           : x_trt,
        "p_ctrl"          : round(p_ctrl, 6),
        "p_trt"           : round(p_trt,  6),
        "absolute_lift"   : round(diff,   6),
        "relative_lift"   : round(diff / p_ctrl, 6) if p_ctrl else np.nan,
        "z_statistic"     : round(z_stat, 4),
        "p_value"         : round(p_value, 6),
        "ci_lower"        : round(ci_lo,  6),
        "ci_upper"        : round(ci_hi,  6),
        "ci_level"        : f"{int((1-alpha)*100)}%",
        "cohens_h"        : round(h, 6),
        "effect_magnitude": ("small" if abs(h)<0.2 else
                             "medium" if abs(h)<0.5 else "large"),
        "alpha"           : alpha,
        "significant"     : bool(p_value < alpha),
    }


# ── Chi-square contingency ───────────────────────────────────────────────────

def chi_square_test(contingency_df, alpha=0.05):
    """Chi-square test of independence on a 2×2 contingency table."""
    chi2, p, dof, expected = stats.chi2_contingency(contingency_df)
    return {
        "chi2"       : round(chi2, 4),
        "p_value"    : round(p,    6),
        "dof"        : dof,
        "significant": bool(p < alpha),
        "expected"   : np.round(expected, 2).tolist(),
    }


# ── Normal approximation check ───────────────────────────────────────────────

def check_normal_approximation(n, p):
    np_ = n * p
    nq  = n * (1 - p)
    ok  = (np_ >= 10) and (nq >= 10)
    return {"n": n, "p": round(p,4), "np": round(np_,2),
            "n(1-p)": round(nq,2), "valid": ok,
            "verdict": "✓ Valid" if ok else "✗ Invalid — use exact test"}


# ── Business impact ──────────────────────────────────────────────────────────

def business_impact(absolute_lift, monthly_volume,
                    revenue_per_click, cost_of_rollout=0.0):
    """Translate CTR lift into revenue figures."""
    monthly  = monthly_volume * absolute_lift * revenue_per_click
    annual   = monthly * 12
    breakeven = cost_of_rollout / monthly if monthly > 0 else np.nan
    return {
        "incremental_clicks_monthly"  : round(monthly_volume * absolute_lift),
        "incremental_revenue_monthly" : round(monthly, 2),
        "incremental_revenue_annual"  : round(annual,  2),
        "cost_of_rollout"             : cost_of_rollout,
        "breakeven_months"            : round(breakeven, 2) if not np.isnan(breakeven) else "N/A",
    }


# ── Segmentation with multiple-testing correction ────────────────────────────

def segmentation_analysis(df, segment_col,
                           group_col="email_version",
                           control_label="generic",
                           treatment_label="personalized",
                           outcome_col="clicked",
                           min_n=50, alpha=0.05,
                           correction="bonferroni"):
    """
    Sub-group z-tests across all levels of segment_col.
    Returns a DataFrame sorted by adjusted p-value.
    """
    records = []
    for val in df[segment_col].dropna().unique():
        sub  = df[df[segment_col] == val]
        ctrl = sub[sub[group_col] == control_label][outcome_col]
        trt  = sub[sub[group_col] == treatment_label][outcome_col]
        if len(ctrl) < min_n or len(trt) < min_n:
            continue
        n_c, x_c = len(ctrl), int(ctrl.sum())
        n_t, x_t = len(trt),  int(trt.sum())
        _, p = proportions_ztest(
            np.array([x_t, x_c]), np.array([n_t, n_c]),
            alternative="two-sided")
        records.append({
            "segment"       : segment_col,
            "value"         : val,
            "n_control"     : n_c,
            "n_treatment"   : n_t,
            "ctr_control"   : round(x_c/n_c, 4),
            "ctr_treatment" : round(x_t/n_t, 4),
            "lift_pp"       : round((x_t/n_t - x_c/n_c)*100, 3),
            "p_raw"         : round(p, 6),
        })
    if not records:
        return pd.DataFrame()
    res = pd.DataFrame(records)
    _, p_adj, _, _ = multipletests(res["p_raw"], method=correction)
    res["p_adjusted"] = p_adj.round(6)
    res["significant"] = res["p_adjusted"] < alpha
    return res.sort_values("p_adjusted").reset_index(drop=True)


# ── Pretty printer ───────────────────────────────────────────────────────────

def print_test_results(r):
    """Print a formatted summary of two_proportion_ztest() output."""
    sep = "=" * 56
    print(sep)
    print("  A/B TEST RESULTS")
    print(sep)
    print(f"  Control   CTR : {r['p_ctrl']*100:.2f}%"
          f"  (n={r['n_ctrl']:,}, clicks={r['x_ctrl']:,})")
    print(f"  Treatment CTR : {r['p_trt']*100:.2f}%"
          f"  (n={r['n_trt']:,}, clicks={r['x_trt']:,})")
    print("-" * 56)
    print(f"  Absolute lift : {r['absolute_lift']*100:+.2f} pp")
    print(f"  Relative lift : {r['relative_lift']*100:+.1f} %")
    print(f"  {r['ci_level']} CI      : "
          f"[{r['ci_lower']*100:.2f} pp, {r['ci_upper']*100:.2f} pp]")
    print(f"  Z-statistic   : {r['z_statistic']}")
    print(f"  P-value       : {r['p_value']}")
    print(f"  Cohen's h     : {r['cohens_h']}  ({r['effect_magnitude']})")
    print("-" * 56)
    verdict = ("✓ SIGNIFICANT — Reject H₀" if r["significant"]
               else "✗ NOT SIGNIFICANT — Fail to reject H₀")
    print(f"  Verdict       : {verdict}")
    print(sep)
