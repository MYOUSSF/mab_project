"""
generate_data.py
----------------
Generates a synthetic email marketing campaign dataset that mirrors
the statistical properties of the UCI / Kaggle Email Marketing dataset.

Run:
    python data/generate_data.py
"""

import numpy as np
import pandas as pd
import os

RANDOM_SEED = 42
N_TOTAL = 41_740


def _hour_weights():
    w = np.ones(24) * 0.02
    w[8:12]  += 0.03
    w[12:14] += 0.015
    w[18:21] += 0.02
    w /= w.sum()
    return w


def _hour_ctr_boost(hour_array):
    boost = np.zeros(len(hour_array))
    boost += np.where((hour_array >= 10) & (hour_array <= 12),  0.025, 0)
    boost += np.where((hour_array >= 19) & (hour_array <= 21),  0.018, 0)
    boost += np.where((hour_array >= 2)  & (hour_array <= 5),  -0.020, 0)
    return boost


def generate_dataset(n=N_TOTAL, seed=RANDOM_SEED):
    np.random.seed(seed)

    email_ids = np.arange(1, n + 1)
    user_ids  = np.random.randint(10_000, 99_999, size=n)

    # 50/50 random assignment
    email_version = np.where(np.random.rand(n) < 0.5, "generic", "personalized")
    email_text    = np.random.choice(["short_email", "long_email"], size=n, p=[0.5, 0.5])

    hour    = np.random.choice(range(24), size=n, p=_hour_weights())
    weekday = np.random.choice(
        ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"],
        size=n, p=[0.17,0.17,0.17,0.17,0.17,0.075,0.075]
    )

    countries = ["US","UK","FR","DE","ES","IT","CA","AU","BR","NL"]
    user_country = np.random.choice(
        countries, size=n,
        p=[0.35,0.20,0.10,0.08,0.06,0.05,0.05,0.04,0.04,0.03]
    )
    user_past_purchases = np.random.negative_binomial(2, 0.4, size=n)

    # Outcome model
    base_open_ctrl           = 0.205
    base_open_trt            = 0.246
    base_click_given_open_ctrl = 0.317
    base_click_given_open_trt  = 0.358

    open_prob  = np.where(email_version == "personalized", base_open_trt, base_open_ctrl)
    click_base = np.where(email_version == "personalized",
                          base_click_given_open_trt, base_click_given_open_ctrl)

    click_base += np.where(email_text == "long_email", -0.02, 0.0)
    click_base += np.clip(np.log1p(user_past_purchases) * 0.012, 0, 0.08)
    click_base += _hour_ctr_boost(hour)
    click_base += np.where(np.isin(weekday, ["Saturday","Sunday"]), -0.015, 0.0)

    country_boost_map = {
        "US":0.0,"UK":0.005,"FR":-0.01,"DE":0.008,"ES":-0.005,
        "IT":-0.008,"CA":0.003,"AU":0.002,"BR":-0.015,"NL":0.01
    }
    click_base += np.array([country_boost_map[c] for c in user_country])

    open_prob  = np.clip(open_prob  + np.random.normal(0, 0.01, n), 0.05, 0.60)
    click_base = np.clip(click_base + np.random.normal(0, 0.01, n), 0.01, 0.80)

    opened  = (np.random.rand(n) < open_prob).astype(int)
    clicked = ((opened == 1) & (np.random.rand(n) < click_base)).astype(int)

    df = pd.DataFrame({
        "email_id"           : email_ids,
        "user_id"            : user_ids,
        "email_version"      : email_version,
        "email_text"         : email_text,
        "hour"               : hour,
        "weekday"            : weekday,
        "user_country"       : user_country,
        "user_past_purchases": user_past_purchases,
        "opened"             : opened,
        "clicked"            : clicked,
    })
    return df


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "email_campaign.csv")
    print("Generating dataset...")
    df = generate_dataset()
    summary = df.groupby("email_version")["clicked"].agg(["count","sum","mean"])
    summary.columns = ["sent","clicks","ctr"]
    print(summary.round(4))
    assert ((df["clicked"]==1)&(df["opened"]==0)).sum()==0, "Logical inconsistency!"
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows → {out}")
